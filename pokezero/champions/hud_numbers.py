"""Read the HUD's italic digits directly from their stroke shapes."""

from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


def glyph_shape(pixels):
    return cv2.resize(pixels.astype(np.uint8) * 255, (16, 22), interpolation=cv2.INTER_AREA) >= 128


@lru_cache(maxsize=4)
def templates(alphabet):
    path = Path(__file__).with_name("hud_digits.json")
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    samples = [(label, aspect, np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8)))
               for label, entries in data.items() if label in alphabet for aspect, bits in entries]
    labels, aspects, masks = zip(*samples)
    masks = np.stack(masks).astype(bool)
    return np.array(labels), np.array(aspects), masks, masks.sum(axis=1)


def stroke_mask(hsv, threshold, *, red=False):
    hue, saturation, value = np.moveaxis(hsv, 2, 0)
    mask = (saturation < 112) & (value >= threshold)
    if red:
        mask |= ((hue <= 12) | (hue >= 153)) & (saturation >= 120) & (value >= threshold - 95)
    return mask


def components(mask, min_height):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    parts = []
    for identifier, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if h < min_height or area < max(4, h * .85):
            continue
        bounds = int(x), int(y), int(w), int(h)
        parts.append((bounds, labels[y:y + h, x:x + w] == identifier))
    return sorted(parts, key=lambda part: part[0][0])


def classify(part, alphabet):
    (_, _, w, h), pixels = part
    mask = glyph_shape(pixels).ravel()
    if not mask.any():
        return None
    labels, aspects, samples, counts = templates(alphabet)
    scores = 2 * np.count_nonzero(samples & mask, axis=1) / (counts + np.count_nonzero(mask))
    scores -= .18 * np.abs(aspects - w / h)
    best = int(scores.argmax())
    other = scores[labels != labels[best]]
    if scores[best] < .71 or (other.size and scores[best] - other.max() < .045):
        return None
    return labels[best], scores[best]


DIGITS = "0123456789"


def read_parts(parts, alphabets):
    if len(parts) != len(alphabets):
        return None
    readings = [classify(part, alphabet) for part, alphabet in zip(parts, alphabets)]
    if any(item is None for item in readings):
        return None
    return "".join(item[0] for item in readings), min(item[1] for item in readings)


def read_layout(parts, kind, height, width):
    # Curving edges of the move button and neighboring labels touch the crop border.
    parts = [part for part in parts if part[0][0] > 0 and part[0][1] > 0
             and part[0][0] + part[0][2] < width and part[0][3] <= height * .9]
    pp = kind in {"pp", "pp_current", "pp_max"}
    if pp:
        current = [part for part in parts if part[0][1] < height * .48 and part[0][3] >= height * .28
                   and part[0][0] < width * .79]
        tail = [part for part in parts if part[0][1] >= height * .52 and part[0][0] >= width * .42]
    else:
        cut = .59 if kind.startswith("percent") else .48
        current = [part for part in parts if part[0][3] >= height * cut]
        tail = [part for part in parts if part[0][3] < height * cut
                and current and part[0][0] > current[-1][0][0]]
    if kind == "pp_max":
        current = [part for part in tail if part[0][0] >= width * .58]
    if not 1 <= len(current) <= (2 if pp else 3):
        return None
    if kind == "percent":
        if len(tail) != 1:
            return None
        return read_parts(current + tail, [DIGITS] * len(current) + ["%"])
    if kind in {"pp_current", "pp_max", "percent_digits"}:
        return read_parts(current, [DIGITS] * len(current))
    if kind == "current":
        if tail:
            return None
        return read_parts(current, [DIGITS] * len(current))
    if not 2 <= len(tail) <= (3 if kind == "pp" else 4):
        return None
    return read_parts(current + tail, [DIGITS] * len(current) + ["/"] + [DIGITS] * (len(tail) - 1))


def hud_number(image, kind):
    height, width = image.shape[:2]
    if height < 12 or width < 12:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    scores = {}
    pp = kind in {"pp", "pp_current", "pp_max"}
    for threshold in (149, 165, 183, 201, 219):
        mask = stroke_mask(hsv, threshold, red=pp)
        parts = components(mask, max(4, round(height * (.14 if pp else .27))))
        if reading := read_layout(parts, kind, height, width):
            text, score = reading
            scores.setdefault(text, []).append(score)
    if not scores:
        return None
    ranked = sorted(scores, key=lambda text: (len(scores[text]), max(scores[text])), reverse=True)
    best = ranked[0]
    if len(ranked) > 1 and len(scores[best]) == len(scores[ranked[1]]):
        return None
    if len(scores[best]) < 2 and max(scores[best]) < .79:
        return None
    return best

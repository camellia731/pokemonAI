"""Frame normalization, calibrated scene recognition, and Japanese OCR."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from hashlib import blake2b
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
from threading import Lock, Thread
import unicodedata

import cv2
import numpy as np

from .hud_numbers import hud_number


SCENES = ("preview", "preview_done", "vs", "command", "moves", "switch", "forced", "animation",
          "history", "result", "continue", "disconnect")
FIELD_TYPES = ("species", "move", "item", "ability", "hp", "bar", "number", "rating", "pp", "flag", "status", "message")
POST_MATCH = {"result", "continue"}
STANDBY = {"preview", "preview_done"}


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().lower()
    return re.sub(r"[\s・。!！、,:：]", "", text).translate(str.maketrans(
        {chr(i): chr(i + 0x60) for i in range(0x3041, 0x3097)}
    ))


def unvoiced(text: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text).replace("\u3099", "").replace("\u309a", ""))


def battle_text(text: str) -> str:
    text = normalized(text).replace("/", "").replace("|", "").replace("一", "ー")
    return text.replace("上カッタ", "上ガッタ").replace("下カッタ", "下ガッタ").replace("タアレタ", "タオレタ")


def critical_caption(text):
    return re.fullmatch(r"(?:急所|キュウショ)[ニ二][当ア]タ[ッツ]タ", text) is not None


def move_result_caption(text):
    text = text.rstrip(".…")
    if match := re.fullmatch(r"(?:(.{2,28}?)ニハ)?効果[ガカ](?:ナイ|無イ)ヨウ[ダタ]", text):
        return "immune", match[1]
    if match := re.fullmatch(r"(?:シカシ)?(?:(.{2,28}?)ニハ)?[当ア]タラナカ[ッツ]タ", text):
        return "miss", match[1]
    if re.fullmatch(r"(?:シカシ)?(?:.{2,28}?ノ)?(?:攻撃|コウゲキ)[ガカハ](?:外|ハズ)レタ", text):
        return "miss", None
    if match := re.fullmatch(r"(?:(.{2,28}?)ハ)?(?:攻撃|コウゲキ)ヲ(?:カワシタ|躱シタ|避ケタ)", text):
        return "miss", match[1]
    if match := re.fullmatch(r"(?:合計)?(10|[1-9])(?:回|カイ)[当ア]タ[ッツ]タ", text):
        return "hitcount", int(match[1])
    return None


def mega_caption(text):
    match = re.fullmatch(r"(.{2,28}?)ハ(.{3,24}?)ニメ[ガカ]シンカシタ", text)
    return match.groups() if match else None


SENDOUT_BODY = re.compile(r"(.{2,24}?)ヲ(?:繰リ出|クリ出)シタ")


def opponent_sendout(raw):
    first, separator, second = raw.partition("\n")
    subject = battle_text(first)
    if separator and 2 <= len(subject) <= 24 and subject.endswith("ハ") and not subject.startswith("ユケッ"):
        if match := SENDOUT_BODY.fullmatch(battle_text(second)):
            return match[1]
    if match := re.fullmatch(r"相手(?:ノ.{1,24}?)?ハ(.{2,24}?)ヲ(?:繰リ出|クリ出)シタ", battle_text(raw)):
        return match[1]
    return None


@dataclass(frozen=True)
class MoveCaption:
    actor: str
    name: str
    move: str | None
    score: float

    @property
    def confirmed(self):
        return self.move is not None and self.score >= .86


def caption_move(raw, lexicon):
    """Keep the two printed fields independent, including an unreadable field."""
    first, separator, second = raw.partition("\n")
    if separator:
        actor = battle_text(first).removesuffix("ノ")
        body = battle_text(second)
    else:
        match = re.fullmatch(r"((?:相手ノ|味方ノ)?.+?)ノ(.+)", battle_text(raw))
        if not match:
            return None
        actor, body = match.groups()
    if boost_caption(body):
        return None
    name = body.partition("シカシ")[0].removesuffix("ヲツカッタ")
    move, score = lexicon.move_name(name)
    if score < .86 and name.startswith("ノ"):
        retry, confidence = lexicon.move_name(name[1:])
        if confidence > score:
            move, score = retry, confidence
    if move or body.endswith("ヲツカッタ") or separator and battle_text(first).endswith("ノ"):
        return MoveCaption(actor, name, move, score)
    return None


RESULT_SUBJECTS = ("勝負ニ", "ショウブニ", "対戦ニ", "タイセンニ")
RESULT_WORDS = {"勝ッタ": "勝ち", "カッタ": "勝ち", "勝利シタ": "勝ち", "負ケタ": "負け", "マケタ": "負け",
                "敗北シタ": "負け", "引キ分ケ": "引き分け", "ヒキワケ": "引き分け"}


def result_caption(text):
    # The trainer's name can occupy the first line ("Dとの / 勝負に勝った").
    text = text.rsplit("トノ", 1)[-1].lstrip("ー")
    subject = next((prefix for prefix in RESULT_SUBJECTS if text.startswith(prefix)), None)
    if subject:
        return RESULT_WORDS.get(text.removeprefix(subject).removesuffix("ダッタ"))
    if text in ("引キ分ケ", "ヒキワケ"):
        return "引き分け"
    return None


REVIVE_ENDINGS = ("生キ返ッタ", "イキカエッタ", "元気ヲ取リ戻シタ", "復活シテ戦エルヨウニナッタ")


STATS = {
    "atk": ("攻撃", "コウゲキ"), "def": ("防御", "ボウギョ"),
    "spa": ("特攻", "トクコウ"), "spd": ("特防", "トクボウ"), "spe": ("素早サ", "スバヤサ"),
    "accuracy": ("命中率", "命中", "メイチュウリツ", "メイチュウ"),
    "evasion": ("回避率", "回避", "カイヒリツ", "カイヒ"),
}
STAT_WORDS = {word: stat for stat, words in STATS.items() for word in words}
STAT_TOKEN = "|".join(sorted(STAT_WORDS, key=len, reverse=True))
BOOST_TEXT = re.compile(rf"((?:{STAT_TOKEN})(?:ト?(?:{STAT_TOKEN}))*)[ガカ](.*?)(上ガッタ|アガッタ|下ガッタ|サガッタ)")


def boost_caption(body):
    match = BOOST_TEXT.fullmatch(body)
    if not match:
        return None
    stats, degree, ending = match.groups()
    rising = ending in {"上ガッタ", "アガッタ"}
    amount = None
    strong = "グーント" if rising else "ガクット"
    if degree in ("", strong, unvoiced(strong)):
        amount = (2 if degree else 1) * (1 if rising else -1)
    return tuple(dict.fromkeys(STAT_WORDS[word] for word in re.findall(STAT_TOKEN, stats))), amount


def similar_kana(text: str) -> str:
    return unvoiced(text).translate(str.maketrans("ァィゥェォャュョッヮ", "アイウエオヤユヨツワ"))


class Lexicon:
    def __init__(self, entries: dict):
        self.entries = entries
        self.labels = {
            kind: {identifier: (names[0] if names else identifier) for identifier, names in values.items()}
            for kind, values in entries.items()
        }
        self.lookup = {
            kind: {identifier: tuple(dict.fromkeys(normalized(s) for s in [identifier, *names]))
                   for identifier, names in values.items()}
            for kind, values in entries.items()
        }
        self.folded = {
            kind: {identifier: {similar_kana(name) for name in aliases} for identifier, aliases in values.items()}
            for kind, values in self.lookup.items()
        }

    def label(self, kind, identifier):
        return self.labels.get(kind, {}).get(identifier, identifier)

    @lru_cache(maxsize=512)
    def move_name(self, name):
        return self.match("move", name)

    def match(self, kind, text, allowed=None):
        key = normalized(text)
        if not key:
            return None, 0.0
        options = self.lookup.get(kind, {})
        candidates = list(options.items()) if allowed is None else [(i, options.get(i, ())) for i in allowed]
        exact = [identifier for identifier, aliases in candidates if key in aliases]
        if exact:
            return (exact[0], 1.0) if len(exact) == 1 else (None, 0.0)
        phonetic = self.folded.get(kind, {})
        folded = similar_kana(key)
        if len(key) >= 4:
            matches = [identifier for identifier, _ in candidates if folded in phonetic.get(identifier, ())]
            if len(matches) == 1:
                return matches[0], .86
            if matches:
                return None, 0.0
        scores = [
            (max(
                max(SequenceMatcher(None, key, name, autojunk=False).ratio() for name in aliases),
                max((SequenceMatcher(None, folded, name, autojunk=False).ratio()
                     for name in phonetic.get(identifier, ())), default=0.0),
            ), identifier)
            for identifier, aliases in candidates if aliases
        ]
        best = sorted(scores, reverse=True)[:2]
        if best and best[0][0] >= (1.0 if len(key) < 5 else 0.84):
            if len(best) == 1 or best[0][0] - best[1][0] >= 0.07:
                score, identifier = best[0]
                return identifier, round(score, 3)
        return None, 0.0


def crop(image, rect):
    left, top, width, height = rect
    h, w = image.shape[:2]
    return image[round(top * h):round((top + height) * h), round(left * w):round((left + width) * w)]


def valid_rect(rect):
    if not isinstance(rect, list) or len(rect) != 4 or not all(
        type(value) in (int, float) and 0 <= value <= 1 for value in rect
    ):
        return False
    x, y, w, h = rect
    return w >= .001 and h >= .001 and x + w <= 1.000001 and y + h <= 1.000001


def game_image(frame, profile):
    if profile.get("viewport"):
        frame = crop(frame, profile["viewport"])
    else:
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lit_y = np.flatnonzero(np.count_nonzero(grey > 15, axis=1) > grey.shape[1] * .04)
        lit_x = np.flatnonzero(np.count_nonzero(grey > 15, axis=0) > grey.shape[0] * .04)
        if len(lit_y) >= grey.shape[0] * .65 and len(lit_x) >= grey.shape[1] * .65:
            frame = frame[lit_y[0]:lit_y[-1]+1, lit_x[0]:lit_x[-1]+1]
    return frame


def display_viewport(frame, aspect):
    """Find the inner display when a browser share adds solid margins."""
    height, width = frame.shape[:2]
    if not aspect or min(height, width) < 150:
        return None
    # Use the middle of the image to exclude window headers and Android's dock.
    slab = frame[height // 5:height * 4 // 5:3]
    minimum = slab.min(axis=2)
    maximum = slab.max(axis=2)
    margin = ((minimum >= 232) & (maximum - minimum <= 18)).mean(axis=0) >= .94
    visible = np.flatnonzero(~margin)
    if visible.size == 0:
        return None
    left, right = int(visible[0]), int(visible[-1]) + 1
    inner_width = right - left
    inner_height = round(inner_width / aspect)
    if inner_width < width * .42 or inner_height > height + 3 or inner_height < height * .45:
        return None
    inner_height = min(height, inner_height)
    core = frame[:, left + inner_width // 5:right - inner_width // 5:3]
    minimum = core.min(axis=2)
    maximum = core.max(axis=2)
    margin_y = ((minimum >= 232) & (maximum - minimum <= 18)).mean(axis=1) >= .94
    content_y = np.flatnonzero(~margin_y)
    top = min(int(content_y[0]), height - inner_height) if content_y.size else 0
    return [left / width, top / height, inner_width / width, inner_height / height]


def hp_bar(image):
    """Return visible fill in percent, or None for an obscured/empty bar."""
    if image.size == 0:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hues, saturation, value = np.moveaxis(hsv, 2, 0)
    filled = ((hues <= 39) | ((hues >= 40) & (hues <= 95)) | (hues >= 168))
    filled &= (saturation >= 105) & (value >= 95)
    occupied = filled.mean(axis=0) >= .40
    first = np.flatnonzero(occupied)
    if first.size == 0 or first[0] > max(2, len(occupied) * .06):
        return None
    # A reflection at the left cap can be separated from the actual fill.
    runs = np.split(first, np.flatnonzero(np.diff(first) > 2) + 1)
    fill = max((run for run in runs if run[0] <= max(2, len(occupied) * .08)), key=len)
    return max(1, round(100 * (fill[-1] + 1) / len(occupied)))


def signature(image, size=(36, 20)):
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def similarity(a, b):
    return 1.0 - float(cv2.absdiff(a, b).mean()) / 255


def digit_outline(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 86


def jpeg(image):
    if image.shape[1] > 960:
        image = cv2.resize(image, (960, round(image.shape[0] * 960 / image.shape[1])))
    success, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
    return data.tobytes() if success else b""


def png_reference(image):
    return base64.b64encode(cv2.imencode(".png", signature(image))[1]).decode("ascii")


def read_reference(value):
    data = np.frombuffer(base64.b64decode(value, validate=True), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.shape != (20, 36, 3):
        raise ValueError("テンプレート画像が無効です")
    return image


def load_profile(path: Path):
    if not path.is_file():
        return {"viewport": None, "scenes": {}, "fields": {}, "icons": {}}
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def rating_value(text):
    value = normalized(text).replace(",", "")
    match = re.fullmatch(r"(?:レート)?(\d{3,4}\.\d{1,3})", value)
    return float(match[1]) if match else None


def observation(value, raw="", confidence=.9):
    return {"value": value, "raw": raw, "confidence": confidence if value is not None else 0}


def numeric_fraction(raw, limit):
    if match := re.fullmatch(r"(\d{1,3})/(\d{1,3})", normalized(raw)):
        first, second = map(int, match.groups())
        if 0 <= first <= second <= limit and second:
            return [first, second]
    return None


class MatchScreens:
    """Read the short labels separating selection, the battle and the rated result."""

    RATES = {"own.rating_before": [0, .90, .19, .08], "foe.rating": [.81, .90, .19, .08]}
    CONTINUE = {"own.rating_after": [.72, .405, .19, .074], "own.rank": [.57, .405, .16, .074],
                "own.vp": [.75, .55, .20, .095]}

    def __init__(self, ocr):
        self.ocr = ocr
        self.last_probe = (-1.0, None)

    def text(self, image, rect):
        return self.ocr.read(crop(image, rect), style="raw") if self.ocr else ""

    def detect(self, image, timestamp, in_battle, previous, forced_expected=False):
        # Long transitions can be checked less often than battle captions.
        last, found = self.last_probe
        if timestamp >= last and timestamp - last < .22 and found is None:
            return None
        scene = None
        if not in_battle:
            title = normalized(self.text(image, [.39, .035, .28, .135]))
            if "対戦準備中" in title:
                scene = "preview_done"
            else:
                vs = unicodedata.normalize("NFKC", self.text(image, [.39, .34, .22, .31]))
                if re.search(r"(?<![a-z])vs(?![a-z])", vs, re.I) and any(
                    value["value"] is not None for value in self.metadata("vs", image).values()
                ):
                    scene = "vs"
        elif previous in POST_MATCH or previous in {"unknown", "animation", "command", "moves", "forced", "switch"}:
            footer = normalized(self.text(image, [.08, .87, .84, .115]))
            if "対戦ヲ続ケル" in footer and any(word in footer for word in ("対戦ヲヤメル", "チームヲ編成")):
                scene = "continue"
            elif self.result(image)["value"] is not None:
                scene = "result"
            elif "ツヨサ" in footer and ("戻ル" in footer or forced_expected):
                heading = normalized(self.text(image, [.01, .06, .89, .15]))
                if "ポケモン" in heading or "ステータス" in heading:
                    scene = "switch" if "戻ル" in footer else "forced"
        self.last_probe = (timestamp, scene)
        return scene

    def result(self, image):
        own = self.text(image, [.025, .44, .45, .39])
        foe = self.text(image, [.525, .44, .45, .39])
        def marks(text):
            return set(re.findall(r"(?<![A-Z])(?:WIN|LOSE|DRAW)(?![A-Z])", unicodedata.normalize("NFKC", text).upper()))
        own_marks, foe_marks = marks(own), marks(foe)
        win = "WIN" in own_marks or "LOSE" in foe_marks
        loss = "LOSE" in own_marks or "WIN" in foe_marks
        draw = "DRAW" in own_marks or "DRAW" in foe_marks
        value = {"win": "勝ち", "loss": "負け", "draw": "引き分け"}.get(
            next((key for key, yes in (("win", win), ("loss", loss), ("draw", draw)) if yes), "")
        ) if sum((win, loss, draw)) == 1 else None
        return observation(value, " / ".join((own, foe)))

    def continue_result(self, image):
        raw = self.text(image, [.40, .060, .19, .060])
        stamp = re.search(r"(?<!\d)[1-9]\d{0,2}連勝中", normalized(raw))
        return observation("勝ち", raw) if stamp else observation(None)

    def metadata(self, scene, image):
        fields = {}
        for key, rect in (self.RATES if scene == "vs" else self.CONTINUE).items():
            raw = self.text(image, rect)
            text = normalized(raw).replace(",", "")
            if "rating" in key:
                match = re.search(r"(?<!\d)(\d{3,4}\.\d{1,3})(?!\d)", text)
                value = float(match[1]) if match else None
            else:
                match = re.search(r"(\d{1,7})" + ("位" if key == "own.rank" else "vp"), text)
                value = int(match[1]) if match else None
            fields[key] = observation(value, raw)
        return fields

    def picks(self, image):
        readings = {}
        for index in range(6):
            raw = self.text(image, [.15, .163 + index * .117, .044, .074])
            badge = normalized(raw)
            readings[f"pick.{index + 1}"] = observation(int(badge) if badge in ("1", "2", "3") else None, raw)
        return readings

    def command_time(self, image):
        if self.ocr is None or image.size == 0:
            return observation(None)
        height, width = image.shape[:2]
        tall_frame = height / width > .59
        box = crop(image, [.922, .232, .044, .062] if tall_frame else [.922, .277, .044, .05])
        raw = ""
        for style in ("raw", "light"):
            raw = self.ocr.read(box, numeric=True, style=style)
            value = normalized(raw)
            if re.fullmatch(r"\d{1,2}", value):
                return observation(int(value), raw)
        return observation(None, raw)

    def party(self, image):
        height, width = image.shape[:2]
        tall = height / width > .59
        for index in range(3):
            top = (.242 if tall else .214) + index * (.105 if tall else .117)
            name = self.text(image, [.055, top + .009, .148, .037])
            raw = ""
            health = None
            box = crop(image, [.061, top + .045, .081, .044])
            if reading := hud_number(box, "hp"):
                health = numeric_fraction(reading, 400)
                if health:
                    yield index + 1, name, observation(health, reading, .97)
                    continue
            if self.ocr:
                for style in ("raw", "default"):
                    raw = self.ocr.read(box, numeric=True, style=style)
                    if health := numeric_fraction(raw, 400):
                        break
            yield index + 1, name, observation(health, raw)


class OCR:
    def __init__(self, executable=None):
        self.executable = executable
        self.cache = OrderedDict()
        self.error = None
        self.windows = WindowsOCR() if not executable and os.name == "nt" else None
        self.lock = Lock()

    def close(self):
        with self.lock:
            if self.windows:
                self.windows.close()

    def read(self, image, numeric=False, multiline=False, style="default"):
        with self.lock:
            return self.read_crop(image, numeric, multiline, style)

    def read_crop(self, image, numeric, multiline, style):
        if image.size == 0 or self.error:
            return ""
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale = max(1, 46 / grey.shape[0])
        if style == "light":
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            bw = np.where((hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 115), 0, 255).astype(np.uint8)
            scale = max(scale, 3)
        elif style == "raw":
            bw = grey
            scale = max(scale, 3)
        else:
            bw = grey
        bw = cv2.resize(bw, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if style == "default":
            _, bw = cv2.threshold(bw, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            if (bw == 255).mean() < .5:
                bw = cv2.bitwise_not(bw)
        key = (bw.shape, blake2b(bw, digest_size=16).digest(), numeric, multiline)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        padded = cv2.copyMakeBorder(bw, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        try:
            value = self.windows.read(padded, numeric) if self.windows else self.tesseract(padded, numeric, multiline)
        except (OSError, ValueError) as error:
            self.error = str(error)
            return ""
        except RuntimeError:
            return ""
        self.cache[key] = value
        if len(self.cache) > 200:
            self.cache.popitem(last=False)
        return value

    def tesseract(self, image, numeric, multiline):
        import pytesseract

        if self.executable:
            pytesseract.pytesseract.tesseract_cmd = self.executable
        config = "--psm 6" if multiline else "--psm 7"
        if numeric:
            config += " -c tessedit_char_whitelist=0123456789/"
        try:
            return pytesseract.image_to_string(
                image, lang="eng" if numeric else "jpn", config=config, timeout=1
            ).strip()
        except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as error:
            raise OSError(str(error)) from error


class WindowsOCR:
    def __init__(self):
        self.process = None
        self.responses = None

    def start(self):
        script = Path(__file__).with_name("windows_ocr.ps1")
        self.process = subprocess.Popen(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW, encoding="utf-8",
        )
        self.responses = Queue()
        Thread(target=self.collect, args=(self.process, self.responses), daemon=True).start()

    @staticmethod
    def collect(process, responses):
        for line in process.stdout:
            responses.put(line)
        responses.put("")

    def read(self, image, numeric):
        startup = self.process is None
        if startup:
            self.start()
        request = {"numeric": numeric, "image": base64.b64encode(cv2.imencode(".png", image)[1]).decode("ascii")}
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            response = self.responses.get(timeout=6 if startup else 2)
        except Empty as error:
            self.close()
            raise RuntimeError("Windows OCR timed out") from error
        if not response:
            self.close()
            raise OSError("Windows標準OCRを起動できません")
        data = json.loads(response)
        if "error" in data:
            raise OSError(data["error"])
        return data["text"].strip()

    def close(self):
        if self.process:
            self.process.terminate()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None


class Vision:
    def __init__(self, profile, lexicon, ocr, preview_icons=None, battle_icons=None):
        self.profile = profile
        self.lexicon = lexicon
        self.ocr = ocr
        self.match_screens = MatchScreens(ocr)
        self.preview_icons = preview_icons
        self.battle_icons = battle_icons
        self.scenes = {}
        self.icons = {}
        self.hud_icons = {}
        self.digits = {}
        self.digit_outlines = {}
        self.flags = {}
        self.located_viewport = None
        self.load(profile)

    def load(self, profile):
        self.profile = profile
        self.scenes = {scene: [(item["rect"], read_reference(item["image"])) for item in items]
                       for scene, items in profile["scenes"].items()}
        self.icons = {identifier: [read_reference(ref) for ref in refs]
                      for identifier, refs in profile["icons"].items()}
        self.hud_icons = {identifier: [read_reference(ref) for ref in refs]
                          for identifier, refs in profile.get("hud_icons", {}).items()}
        self.digits = {int(value): read_reference(ref) for value, ref in profile.get("preview_digits", {}).items()}
        self.digit_outlines = {value: digit_outline(ref) for value, ref in self.digits.items()}
        fields = profile["fields"]
        self.fallback_hud = {
            key: spec for key, spec in (fields.get("moves", {}) | fields.get("command", {})).items()
            if key.startswith(("own.", "foe."))
        }
        self.flags = {
            (scene, key): {value: read_reference(ref) for value, ref in item.get("samples", {}).items()}
            for scene, specs in fields.items() for key, item in specs.items()
            if item["type"] == "flag"
        }
        self.reset_messages()

    def reset_messages(self):
        self.messages = self.caption_reader(self.ocr)
        self.match_screens.last_probe = (-1., None)

    def caption_reader(self, ocr):
        message = self.profile["fields"].get("animation", {}).get("message")
        return BattleMessages(self.lexicon, ocr, message["rect"] if message else None,
                              enabled=bool(self.fallback_hud))

    def scene(self, image):
        if image.size == 0:
            return "disconnect", 1.0
        if float(image.std()) < 6:
            # Flash and fade frames are still valid frames from the capture source.
            return "unknown", 0.0
        scores = []
        for scene, anchors in self.scenes.items():
            if anchors:
                matches = [self.compare(image, rect, reference) for rect, reference in anchors]
                scores.append((min(matches), scene))
        best = sorted(scores, reverse=True)[:2]
        if best and best[0][0] >= .88 and (len(best) == 1 or best[0][0] - best[1][0] >= .022):
            return best[0][1], round(best[0][0], 3)
        return "unknown", 0.0

    def frame_viewport(self, frame):
        saved = self.profile.get("viewport")
        previous = self.located_viewport
        if previous and previous[0] == frame.shape[:2]:
            saved = previous[1]
        return saved

    def locate(self, frame):
        """Keep the calibrated crop when it works, and re-find it after a resize."""
        saved = self.frame_viewport(frame)
        image = crop(frame, saved) if saved else game_image(frame, self.profile)
        scene, confidence = self.scene(image)
        aspect = self.profile.get("game_aspect")
        if not aspect or not self.scenes:
            return image, scene, confidence
        fits = image.shape[0] > 0 and abs(image.shape[1] / image.shape[0] / aspect - 1) <= .025
        if fits and scene not in ("unknown", "disconnect") and confidence >= .93:
            return image, scene, confidence
        rect = display_viewport(frame, aspect)
        if rect and rect != saved:
            alternative = crop(frame, rect)
            name, score = self.scene(alternative)
            anchored = name not in ("unknown", "disconnect")
            old_anchored = scene not in ("unknown", "disconnect")
            framed = rect[0] > .004 and rect[0] + rect[2] < .996
            fills_source = rect[2] >= .99 and rect[3] >= .99
            if (anchored and (not fits or not old_anchored or score > confidence)) or (
                (framed or fills_source) and not old_anchored and name != "disconnect"
            ):
                self.located_viewport = (frame.shape[:2], rect)
                return alternative, name, score
        return image, scene, confidence

    @staticmethod
    def compare(image, rect, reference):
        roi = crop(image, rect)
        return similarity(signature(roi), reference) if roi.size else 0.0

    def field(self, scene, key, spec, image):
        roi = crop(image, spec["rect"])
        if roi.size == 0:
            return None, 0, ""
        kind = spec["type"]
        if kind == "bar":
            # The outline above the player's bar stays bright even when HP drops.
            core = roi[max(1, round(roi.shape[0] / 3)):] if key == "own.hp_bar" and roi.shape[0] >= 3 else roi
            value = hp_bar(core)
            if spec.get("percent_rect"):
                x, y, w, h = spec["percent_rect"]
                percent = crop(image, [x, y, w, h])
                if digits := hud_number(percent, "percent"):
                    number = int(digits[:-1])
                    if number <= 100:
                        agrees = value is None or 0 < number and abs(number - value) <= 7
                        return (number, .97, digits) if agrees else (None, 0, digits)
                if value is not None and (digits := hud_number(percent, "percent_digits")):
                    number = int(digits)
                    if 0 < number <= 100 and abs(number - value) <= 7:
                        return number, .96, digits
                width = percent.shape[1]
                # The percent sign can derail OCR even when the digits are clear.
                digits = percent[:, round(width * .11):round(width * .75)]
                regions = [(percent, ("light", "raw"), False)]
                if key == "foe.hp" and (value is None or value <= 20):
                    # The one-digit percentage is right-aligned. Keep the entire percent sign.
                    top = max(0, y - h * .12)
                    right = crop(image, [x + w * .20, top, w * .93, y + h * 1.05 - top])
                    regions.append((right, ("raw",), True))
                regions.append((digits, ("light", "raw"), False))
                for region, styles, require_sign in regions:
                    for style in styles:
                        raw = self.ocr.read(region, numeric=True, style=style)
                        match = re.fullmatch(r"(\d{1,3})([%*])?", normalized(raw))
                        if not match:
                            continue
                        number = int(match[1])
                        explicit = region is not digits and match[2] == "%"
                        if require_sign and not explicit:
                            continue
                        if number == 0 and key == "foe.hp" and value is None and explicit:
                            return 0, .94, raw
                        agrees = value is not None and abs(number - value) <= (12 if explicit else 8)
                        if 0 < number <= 100 and (agrees or explicit and value is None):
                            return number, .94, raw
            return value, .9 if value is not None else 0, ""
        if kind == "flag":
            samples = self.flags[(scene, key)]
            current = signature(roi)
            if scene == "moves" and key.endswith(".enabled") and key.startswith("move.") and set(samples) == {"on"}:
                # The left edge shows the button state. Its type icon changes with the move.
                button = current[:, :14]
                score = similarity(button, samples["on"][:, :14])
                if score >= .94:
                    return True, round(score, 3), ""
                hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
                hue, saturation, value = np.moveaxis(hsv, 2, 0)
                highlighted = (hue >= 24) & (hue <= 44) & (saturation >= 110) & (value >= 200)
                if highlighted.mean() >= .75:
                    return True, .9, ""
            if set(samples) != {"on", "off"}:
                return None, 0, ""
            on, off = (similarity(current, samples[k]) for k in ("on", "off"))
            if max(on, off) >= .89 and abs(on - off) >= .025:
                return on > off, round(max(on, off), 3), ""
            return None, 0, ""
        if kind == "species" and spec.get("icons"):
            current = signature(roi)
            hud = spec.get("icon_set") == "hud"
            library = self.hud_icons if hud else self.icons
            options = sorted(((max(similarity(current, ref) for ref in refs), name)
                              for name, refs in library.items() if refs), reverse=True)
            if options and options[0][0] >= (.94 if hud else .90) and (
                len(options) < 2 or options[0][0] - options[1][0] >= .025
            ):
                score, value = options[0]
                return value, round(score, 3), ""
            if not hud or "text_rect" not in spec:
                return None, 0, ""
            roi = crop(image, spec["text_rect"])
        if kind == "number" and spec.get("preview_digit"):
            current = signature(roi)
            options = sorted(((similarity(current, ref), value) for value, ref in self.digits.items()), reverse=True)
            if options and options[0][0] >= .97 and (len(options) == 1 or options[0][0] - options[1][0] >= .025):
                return options[0][1], round(options[0][0], 3), ""
            # Focus changes the card colors. Compare the dark edges of the numeral.
            outline = digit_outline(current)
            if outline.any() and self.digit_outlines:
                matches = sorted(
                    ((np.count_nonzero(outline & ref) / np.count_nonzero(outline | ref), value)
                     for value, ref in self.digit_outlines.items()), reverse=True
                )
                score, value = matches[0]
                if score >= .40 and (len(matches) == 1 or score - matches[1][0] >= .15):
                    return value, round(.8 + .15 * score, 3), ""
            return None, 0, ""
        if kind in ("hp", "pp"):
            if digits := hud_number(roi, kind):
                if fraction := numeric_fraction(digits, 400 if kind == "hp" else 64):
                    return fraction, .97, digits
            if kind == "pp" and (digits := self.split_pp(roi)):
                return numeric_fraction(digits, 64), .92, digits
        elif key in {"own.current_hp", "own.current_hp_alt"}:
            if digits := hud_number(roi, "current"):
                return int(digits), .96, digits
        style = spec.get("style", "default")
        raw = self.ocr.read(roi, numeric=kind in ("hp", "pp", "number"),
                            multiline=kind == "message" and scene == "history", style=style)
        if kind == "message":
            return raw or None, .8 if raw else 0, raw
        if kind == "rating":
            value = rating_value(raw)
            return value, .9 if value is not None else 0, raw
        if kind == "number":
            value = normalized(raw)
            if re.fullmatch(r"\d{1,7}", value):
                return int(value), .9, raw
            if key == "own.current_hp":
                x, y, w, h = spec["rect"]
                top = max(0, y - h * .25)
                retry = self.ocr.read(crop(image, [x, top, w, y + h - top]), numeric=True, style="light")
                value = normalized(retry)
                if re.fullmatch(r"\d{1,3}", value):
                    return int(value), .9, retry
        elif kind in ("hp", "pp"):
            if fraction := numeric_fraction(raw, 400 if kind == "hp" else 64):
                return fraction, .9, raw
            if key == "own.hp":
                readings = []
                for retry_style in ("raw", "light"):
                    alternate = self.ocr.read(roi, numeric=True, style=retry_style)
                    fraction = re.fullmatch(r"(\d{1,3})/([\dftil]{1,3})", normalized(alternate))
                    if fraction:
                        current = int(fraction[1])
                        maximum = int(fraction[2].translate(str.maketrans("ftil", "1111")))
                        if 0 <= current <= maximum <= 400 and maximum:
                            if fraction[2].isdigit():
                                return [current, maximum], .9, alternate
                            readings.append((current, maximum))
                    if raw == "":
                        raw = alternate
                if len(readings) == 2 and readings[0] == readings[1]:
                    return list(readings[0]), .87, raw
        else:
            value, confidence = self.lexicon.match(kind, raw)
            if value is None and style == "raw":
                retry = self.ocr.read(roi, style="light")
                value, confidence = self.lexicon.match(kind, retry)
                raw = retry or raw
            return value, confidence, raw
        return None, 0, raw

    def split_pp(self, image):
        current = hud_number(image, "pp_current")
        if current is None:
            return None
        if maximum := hud_number(image, "pp_max"):
            fraction = f"{current}/{maximum}"
            if numeric_fraction(fraction, 64):
                return fraction
        if self.ocr is None:
            return None
        # The smaller denominator begins to the right of the slash on the lower line.
        roi = crop(image, [.58, .54, .37, .42])
        for style in ("raw", "light"):
            raw = normalized(self.ocr.read(roi, numeric=True, style=style))
            if re.fullmatch(r"\d{1,2}", raw):
                fraction = f"{current}/{raw}"
                if numeric_fraction(fraction, 64):
                    return fraction
        return None

    def banners(self, image):
        result = {}
        for side, x, edge in (("own", .065, .08), ("foe", .65, .89)):
            rows = [[x, y, .28, .045] for y in (.358, .406)]
            edges = [crop(image, [edge, y, .037, .044]) for y in (.358, .406)]
            if any(not roi.size or (roi.min(axis=2) > 200).mean() < .05 for roi in edges):
                continue
            actor, label = (self.match_screens.text(image, rect) for rect in rows)
            if not normalized(actor).endswith("ノ") or len(normalized(label)) < 2:
                continue
            matches = [(kind, identifier, score) for kind in ("ability", "item")
                       for identifier, score in [self.lexicon.match(kind, label)] if identifier and score >= .86]
            if len(matches) == 1:
                kind, identifier, score = matches[0]
                result[f"{side}.{kind}"] = observation(identifier, actor + " " + label, score)
        return result

    def observe(self, scene, image, *, foe_slot=None):
        fields = self.fallback_hud if scene == "unknown" else self.profile["fields"].get(scene, {})
        defaults = {}
        if scene == "preview_done":
            defaults = self.match_screens.picks(image)
            if self.preview_icons is not None:
                inferred = {f"{side}_preview.{index + 1}": {"type": "species", "icons": True,
                             "rect": [x, .149 + index * .117, .071, .101]}
                            for side, x in (("own", .180), ("foe", .716)) for index in range(6)}
                fields = {**inferred, **fields}
        if scene in {"vs", "continue"}:
            defaults = self.match_screens.metadata(scene, image)
        if scene == "continue":
            defaults["result"] = self.match_screens.continue_result(image)
        if scene in {"command", "moves"} and "command.seconds" not in fields:
            defaults["command.seconds"] = self.match_screens.command_time(image)
        if scene == "result" and "result" not in fields:
            defaults["result"] = self.match_screens.result(image)
        if scene in {"switch", "forced"} and not all(
            f"bench.{index}.{key}" in fields for index in range(1, 4) for key in ("id", "hp")
        ):
            for index, name, health in self.match_screens.party(image):
                mon, score = self.lexicon.match("species", name)
                defaults[f"bench.{index}.id"] = observation(mon if score >= .86 else None, name, score)
                defaults[f"bench.{index}.hp"] = health
        if scene in {"switch", "forced"} and foe_slot and "foe.hp" not in fields:
            identifier, slot = foe_slot
            height, width = image.shape[:2]
            if height / width > .59:
                top = .238 + slot * .105
                spec = {"type": "bar", "rect": [.910, top + .077, .048, .013],
                        "percent_rect": [.908, top + .050, .056, .033]}
                hp, confidence, raw = self.field(scene, "foe.hp", spec, image)
                if hp is not None and raw:
                    defaults["foe.active"] = observation(identifier)
                    defaults["foe.hp"] = {**observation(hp, raw, confidence),
                                          "gauge": hp_bar(crop(image, spec["rect"]))}
        if scene == "animation":
            fields = {key: spec for key, spec in fields.items() if key != "message"}
            fields = {**{key: spec for key, spec in self.fallback_hud.items() if key in {"foe.active", "foe.hp"}}, **fields}
            defaults = self.banners(image)
        matched = {}
        if scene in STANDBY and self.preview_icons is not None:
            boxes = {key: spec.get("catalog_rect", spec["rect"]) for key, spec in fields.items()
                     if key.startswith(("own_preview.", "foe_preview."))
                     and spec["type"] == "species" and spec.get("icons")}
            matched = self.preview_icons.match(image, boxes)
            # Registered own-team samples can resolve portraits with a display effect.
            matched = {key: result for key, result in matched.items() if result[0] or key.startswith("foe_preview.")}
        if self.battle_icons is not None:
            boxes = {}
            for key in ("own.active", "foe.active"):
                spec = fields.get(key, {})
                if not spec.get("icons") or spec.get("icon_set") != "hud":
                    continue
                rect = spec.get("catalog_rect")
                if rect is None:
                    rect = spec["rect"]
                    if key == "own.active":
                        # The own-side HUD crop sits slightly below the sprite canvas.
                        x, y, w, h = rect
                        rect = [x + w / 54, y - h * (3.5 / 48), w, h * (49 / 48)]
                boxes[key] = rect
            matched.update({key: result for key, result in self.battle_icons.match(image, boxes).items() if result[0]})
        # Without a calibrated scene, require both portraits before reading the HUD.
        if scene == "unknown" and not {"own.active", "foe.active"} <= matched.keys():
            return {}
        data = {**defaults, **{
            key: {"value": value, "confidence": confidence, "raw": raw}
            for key, spec in fields.items() if key not in matched
            for value, confidence, raw in [self.field(scene, key, spec, image)]
        }}
        data.update({key: {"value": value, "confidence": confidence, "raw": ""}
                     for key, (value, confidence) in matched.items()})
        if "foe.hp" in data and fields.get("foe.hp", {}).get("type") == "bar":
            data["foe.hp"]["gauge"] = hp_bar(crop(image, fields["foe.hp"]["rect"]))
        if health := data.get("own.hp", {}).get("value"):
            for key in ("own.current_hp", "own.current_hp_alt"):
                number = data.get(key)
                if number and number["value"] is not None and number["value"] != health[0]:
                    data[key] = observation(None, number["raw"])
        if scene == "moves":
            for row in range(1, 5):
                pp = data.get(f"move.{row}.pp", {})
                enabled = data.get(f"move.{row}.enabled", {})
                if pp.get("value") is not None:
                    if pp["value"][0] == 0:
                        data[f"move.{row}.enabled"] = observation(False, pp["raw"], pp["confidence"])
                    continue
                if enabled.get("value") is not True:
                    continue
                spec = fields.get(f"move.{row}.pp")
                if spec is None:
                    continue
                x, y, w, h = spec["rect"]
                # Current PP occupies the large upper line. Maximum PP sits below it.
                current_pp = crop(image, (max(0, x - w * .08), y + h * .04, w * .90, h * .48))
                if hud_number(crop(image, spec["rect"]), "pp_current") == "0" or any(
                    normalized(self.ocr.read(current_pp, numeric=True, style=style)) == "0"
                    for style in ("raw", "light")
                ):
                    enabled.update(value=False, raw="0")
        return data


@dataclass(frozen=True)
class CaptionCrop:
    rows: list
    mask: np.ndarray
    coarse: bool = False
    highlight: np.ndarray | None = None


class BattleMessages:
    """Read a caption once as it appears in the Android battle display."""

    LINES = ((149 / 960, 456 / 600, 480 / 960, 25 / 600),
             (149 / 960, 488 / 600, 414 / 960, 26 / 600))
    GLYPH_KERNEL = np.ones((5, 5), dtype=np.uint8)
    EFFECT_ENDINGS = ("上ガッタ", "アガッタ", "下ガッタ", "サガッタ", "ヲツカッタ")
    EVENT_ENDINGS = REVIVE_ENDINGS + ("発動シタ", "消エタ", "治ッタ", "降リ始メタ", "フリハジメタ",
                                     "吹キ始メタ", "広ガッタ", "元ニ戻ッタ", "ガ解ケタ")

    def __init__(self, lexicon, ocr, rect=None, *, enabled=True):
        self.lexicon = lexicon
        self.ocr = ocr
        self.rect = rect
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.mask = None
        self.visible = False
        self.last = None
        self.blank = 0

    def absent(self):
        self.blank += 1
        if self.blank >= 2:
            self.last = None
        return False, None

    def capture(self, image, *, calibrated_animation=False, isolate=False):
        height, width = image.shape[:2]
        if not self.ocr or not height or (not self.rect and (
            not self.enabled or abs(width / height - 1.6) > .06
        )):
            return None
        if self.rect:
            x, y, w, h = self.rect
            rects = ((x, y, w, h * .46), (x, y + h * .54, w, h * .46))
        else:
            rects = self.LINES
            if isolate:
                rects = tuple((x, y + 2 / 600, w, h - 4 / 600) for x, y, w, h in rects)
        rows = [crop(image, rect) for rect in rects]
        if any(not row.size for row in rows):
            return None
        coarse_read = self.rect is not None and calibrated_animation
        if isolate and not self.rect:
            white = self.isolate_rows(rows)
            width = 480
        else:
            # Ignore the clock and other text away from the beginning of the line.
            width = 384
            masks = []
            for row in rows:
                hsv = cv2.cvtColor(cv2.resize(row, (width, 22)), cv2.COLOR_BGR2HSV)
                masks.append((hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 115))
            white = CaptionCrop(rows, np.stack(masks), coarse_read) if (
                np.count_nonzero(masks[0][:, :25]) >= 18 or coarse_read
            ) else None
        first = rows[0]
        right = min(first.shape[1], max(1, round(image.shape[1] * .22)))
        highlight = first[:, :right]
        yellow = cv2.inRange(cv2.cvtColor(highlight, cv2.COLOR_BGR2HSV), (20, 110, 145), (40, 255, 255))
        scaled_width = max(1, round(right * width / first.shape[1]))
        yellow_mask = cv2.resize(yellow, (scaled_width, 22), interpolation=cv2.INTER_AREA) >= 110
        if np.count_nonzero(yellow_mask[:, :26]) < 28:
            return white
        mask = white.mask.copy() if white else np.zeros((2, 22, width), dtype=bool)
        mask[0, :, :scaled_width] |= yellow_mask
        isolated_yellow = cv2.cvtColor(cv2.bitwise_not(yellow), cv2.COLOR_GRAY2BGR)
        return CaptionCrop(white.rows if white else [], mask, coarse_read, isolated_yellow)

    def isolate_rows(self, rows):
        cropped, masks = [], []
        for row, width in zip(rows, (480, 414)):
            hsv = cv2.cvtColor(cv2.resize(row, (width, 22)), cv2.COLOR_BGR2HSV)
            value = hsv[:, :, 2]
            strokes = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, self.GLYPH_KERNEL)
            pixels = ((value > 140) & (strokes > 26) & (hsv[:, :, 1] < 100)).astype(np.uint8)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(pixels)
            glyph = (stats[:, cv2.CC_STAT_AREA] >= 2) & (stats[:, cv2.CC_STAT_WIDTH] < 26) & (
                stats[:, cv2.CC_STAT_HEIGHT] < 21
            )
            glyph[0] = False
            mask = glyph[labels]
            if np.count_nonzero(mask[:, :26]) < 28:
                if not masks:
                    return None
                mask[:] = False
            column = np.flatnonzero(mask.any(axis=0))
            if column.size:
                ends = np.flatnonzero(np.diff(column) > 30)
                right = column[ends[0]] + 1 if ends.size else column[-1] + 1
                mask[:, right:] = False
                cropped.append(row[:, :round(min(width, right + 8) * row.shape[1] / width)])
            else:
                cropped.append(row[:, :0])
            masks.append(np.pad(mask, ((0, 0), (0, 480 - width))))
        return CaptionCrop(cropped, np.stack(masks))

    def read_capture(self, image, captured, *, isolated=False, calibrated_animation=False):
        if captured.highlight is not None:
            raw = self.ocr.read(captured.highlight, style="raw")
            if critical_caption(battle_text(raw)):
                return raw
        message = self.read(captured.rows) if captured.rows else None
        if not message and (captured.coarse or (self.rect and calibrated_animation)):
            message = self.ocr.read(crop(image, self.rect), multiline=True)
        if message and isolated and not self.rect:
            actor, separator, raw = message.partition("\n")
            body = battle_text(raw)
            if separator and (boost := boost_caption(body)) and boost[1] is None:
                wider = crop(image, self.LINES[1])
                rising = body.endswith(("上ガッタ", "アガッタ"))
                for style in ("light", "raw"):
                    retry = self.ocr.read(wider, style=style)
                    stats = boost_caption(battle_text(retry))
                    if stats and stats[0] == boost[0] and stats[1] and (stats[1] > 0) == rising:
                        return actor + separator + retry
        return message

    def scan(self, image, *, calibrated_animation=False):
        captured = self.capture(image, calibrated_animation=calibrated_animation)
        if captured is None:
            self.mask = None
            self.visible = False
            return self.absent()
        mask = captured.mask
        if self.mask is not None:
            delta = np.count_nonzero(mask ^ self.mask) / max(1, np.count_nonzero(mask | self.mask))
            if delta <= .16:
                return (True, None) if self.visible else self.absent()
        self.mask = mask
        message = self.read_capture(image, captured)
        if not message:
            self.visible = False
            return self.absent()
        self.blank = 0
        self.visible = True
        identity = unvoiced(battle_text(message))
        if identity == self.last:
            return True, None
        self.last = identity
        return True, message

    def read(self, rows):
        first, second = rows
        actor = None
        first_reading = ""
        subject = None
        result_subject = None
        for style in ("raw", "light"):
            raw = self.ocr.read(first, style=style)
            if raw and not first_reading:
                first_reading = raw
            line = battle_text(raw)
            if (result_caption(line) or critical_caption(line) or move_result_caption(line) or mega_caption(line)
                    or re.search(r"[ハガ](?:倒レタ|タオレタ)$", line)
                    or line.startswith("ユケッ")):
                return raw
            if line in RESULT_SUBJECTS or line.endswith("トノ"):
                result_subject = raw
            if len(line) >= 6 and line.endswith(self.EVENT_ENDINGS):
                return raw
            if line.startswith("相手") and any(word in line for word in ("クリ出シタ", "繰リ出シタ", "交代シタ")):
                return raw
            if "ノ" in line and line.endswith(self.EFFECT_ENDINGS):
                return raw
            if 2 <= len(line) <= 24 and line.endswith(("ハ", "ガ")):
                subject = raw
            if 2 <= len(line) <= 24 and line.endswith("ノ"):
                actor = raw
                break
        if not self.rect and (actor is None or len(battle_text(actor)) <= 8):
            # A short nickname needs a tighter crop when the background is busy.
            tight = round(max(first.shape[1] * .28, first.shape[0] * 5.3))
            raw = self.ocr.read(first[:, :tight], style="light")
            line = battle_text(raw)
            if critical_caption(line):
                return raw
            if 3 <= len(line) <= 8 and line.endswith("ノ"):
                actor = raw
        # A broken actor line can still accompany a completely legible move.
        if actor is None and subject is None and result_subject is None and not second.size:
            return None
        uncertain = None
        for row in (second, second[:, :round(second.shape[1] * .74)]) if not self.rect else (second,):
            for style in ("light", "raw", "default"):
                raw = self.ocr.read(row, style=style)
                body = battle_text(raw)
                if result_subject and result_caption(battle_text(result_subject) + body):
                    return result_subject + "\n" + raw
                if subject and body in REVIVE_ENDINGS:
                    return subject + "\n" + raw
                if subject and SENDOUT_BODY.fullmatch(body):
                    return subject + "\n" + raw
                if subject and (mega_caption(battle_text(subject) + body) or move_result_caption(battle_text(subject) + body)):
                    return subject + "\n" + raw
                if move_result_caption(body):
                    return raw
                if critical_caption(body):
                    return raw
                boost = boost_caption(body)
                if boost and boost[1] is None:
                    if actor and uncertain is None:
                        uncertain = actor + "\n" + raw
                    continue
                if actor and (boost or body.endswith(self.EVENT_ENDINGS)):
                    return actor + "\n" + raw
                reading = (actor or first_reading) + "\n" + raw
                if subject and body and uncertain is None:
                    uncertain = subject + "\n" + raw
                candidate = caption_move(reading, self.lexicon)
                if candidate and candidate.confirmed:
                    return reading
                if candidate and (uncertain is None or candidate.move):
                    uncertain = reading
            if uncertain is None:
                break
        return uncertain

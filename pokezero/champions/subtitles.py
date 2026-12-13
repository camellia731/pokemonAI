"""Collect battle subtitles before the board reader can drop a frame."""

from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
import logging
from threading import Condition, Thread

import numpy as np

from .battle import CHOICE_SCENES
from .vision import (CaptionCrop, OCR, STANDBY, battle_text, boost_caption, caption_move, crop, game_image, jpeg,
                     result_caption, unvoiced)


HOLD_SECONDS = .55
MAX_PENDING = 24
NON_CAPTION_SCENES = CHOICE_SCENES | STANDBY | {"continue", "disconnect", "history", "vs"}
UNREADABLE = "字幕を読み取れませんでした"
LOGGER = logging.getLogger(__name__)


@dataclass
class SubtitleFrame:
    id: int
    episode: int
    timestamp: float
    image: np.ndarray
    captured: CaptionCrop


@dataclass
class Subtitle:
    timestamp: float
    text: str
    result: str | None
    evidence: bytes
    alternatives: tuple["Subtitle", ...] = ()


def mask_difference(left, right):
    return np.count_nonzero(left ^ right) / max(1, np.count_nonzero(left | right))


def growing_text(previous, current):
    if np.count_nonzero(previous & ~current) > np.count_nonzero(previous) * .12:
        return False
    for old, new in zip(previous, current):
        columns = np.flatnonzero(new.any(axis=0))
        if columns.size and columns[-1] >= 12 and not old[:, columns[-1] - 12:].any():
            return True
    return False


def same_subtitle(previous, text, previous_mask, mask, lexicon):
    left, right = battle_text(previous), battle_text(text)
    if unvoiced(left) == unvoiced(right):
        return True
    if mask_difference(previous_mask, mask) > .42 or (
        boost_caption(left.rsplit("ノ", 1)[-1]) != boost_caption(right.rsplit("ノ", 1)[-1])
    ):
        return False
    if result_caption(left) != result_caption(right):
        return False
    moves = [candidate.move for line in (previous, text) if (candidate := caption_move(line, lexicon))]
    if len(set(filter(None, moves))) > 1:
        return False
    left, right = [unvoiced(line.removeprefix("相手ノ")) for line in (left, right)]
    return SequenceMatcher(None, left, right).ratio() >= .85


class SubtitleStream:
    def __init__(self, vision, tesseract=None):
        self.ocr = OCR(tesseract)
        self.condition = Condition()
        self.vision = vision
        self.reader = vision.caption_reader(self.ocr)
        self.jobs = deque()
        self.ready = deque()
        self.visible = deque(maxlen=2 * MAX_PENDING)
        self.closed = False
        self.generation = 0
        self.id = self.episode = self.blanks = 0
        self.timestamp = 0.
        self.candidate = None
        self.alternates = deque(maxlen=2)
        self.since = 0.
        self.submitted = False
        self.in_flight = None
        self.thread = Thread(target=self.run, name="champions-subtitles", daemon=True)
        self.thread.start()

    def reset(self, vision):
        with self.condition:
            if self.vision is not vision:
                self.vision = vision
                self.reader = vision.caption_reader(self.ocr)
            self.generation += 1
            self.episode += 1
            self.candidate = None
            self.alternates.clear()
            self.jobs.clear()
            self.ready.clear()
            self.visible.clear()
            self.condition.notify_all()

    def seal(self, timestamp):
        if self.candidate is None or self.submitted or self.candidate.timestamp > timestamp:
            return
        self.submitted = True
        generation = self.generation
        alternates = tuple(frame for frame in self.alternates if frame.timestamp <= timestamp)
        job = (timestamp, generation, self.candidate, alternates, self.vision, self.reader)
        self.alternates.clear()
        self.condition.wait_for(lambda: self.closed or len(self.jobs) < MAX_PENDING)
        if self.closed or generation != self.generation:
            return
        self.jobs.append(job)
        self.condition.notify_all()

    def offer(self, timestamp, frame):
        with self.condition:
            self.timestamp = timestamp
            saved = self.vision.frame_viewport(frame)
            image = crop(frame, saved) if saved else game_image(frame, self.vision.profile)
            captured = self.reader.capture(image, isolate=True)
            if captured is None and self.reader.rect and self.vision.scene(image)[0] == "animation":
                captured = self.reader.capture(image, calibrated_animation=True)
            if captured is None:
                self.seal(timestamp)
                self.candidate = None
                self.blanks += 1
                if self.blanks == 2:
                    self.episode += 1
                return None
            self.blanks = 0
            mask = captured.mask
            previous = self.candidate
            threshold = .16 if self.reader.rect else .39
            growing = (previous is not None and not self.submitted and timestamp - self.since < HOLD_SECONDS
                       and growing_text(previous.captured.mask, mask))
            if growing:
                self.candidate = SubtitleFrame(previous.id, self.episode, timestamp, image, captured)
                self.alternates.clear()
                self.since = timestamp
                return previous.id
            if (previous is not None and mask_difference(previous.captured.mask, mask) <= threshold
                    and mask_difference(previous.captured.mask[1], mask[1]) <= .55):
                if not self.submitted:
                    self.alternates.append(SubtitleFrame(previous.id, self.episode, timestamp, image, captured))
                    if timestamp - self.since >= HOLD_SECONDS:
                        self.seal(timestamp)
                return previous.id
            self.seal(timestamp)
            self.id += 1
            self.candidate = SubtitleFrame(self.id, self.episode, timestamp, image, captured)
            self.alternates.clear()
            self.since, self.submitted = timestamp, False
            return self.id

    def flush(self, timestamp, *, clear=False):
        with self.condition:
            self.seal(timestamp)
            if clear:
                self.candidate = None
                self.episode += 1

    def wait(self, timestamp):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or not (
                self.in_flight is not None and self.in_flight[1] == self.generation and self.in_flight[0] <= timestamp
                or self.jobs and self.jobs[0][0] <= timestamp
            ))

    def take(self, timestamp, frame_id=None):
        with self.condition:
            subtitles = []
            while self.ready and self.ready[0][0] <= timestamp:
                _, subtitle = self.ready.popleft()
                subtitles.append(subtitle)
            scene = next((scene for id_, scene in reversed(self.visible) if id_ == frame_id), None)
            return subtitles, scene

    def close(self):
        with self.condition:
            self.closed = True
            self.jobs.clear()
            self.ready.clear()
            self.candidate = None
            self.alternates.clear()
            self.condition.notify_all()

    def run(self):
        previous = None
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.jobs)
                    if self.closed:
                        return
                    timestamp, generation, frame, alternates, vision, reader = self.jobs.popleft()
                    self.in_flight = timestamp, generation
                    self.condition.notify_all()
                subtitle = scene = None
                try:
                    screen, _ = vision.scene(frame.image)
                    if screen not in NON_CAPTION_SCENES:
                        reading = self.read_group(frame, alternates, vision, reader, screen)
                        if reading:
                            text, result = reading.text, reading.result
                            if result or screen != "result":
                                scene = "result" if result else "animation"
                                if text == UNREADABLE:
                                    scene = None
                                mask = frame.captured.mask
                                if (not previous or previous[:2] != (generation, frame.episode)
                                        or not same_subtitle(previous[2], text, previous[3], mask, reader.lexicon)):
                                    subtitle = reading
                                    previous = generation, frame.episode, text, mask
                    else:
                        previous = None
                except Exception:
                    LOGGER.exception("Subtitle OCR failed")
                    subtitle = Subtitle(frame.timestamp, UNREADABLE, None, jpeg(frame.image))
                with self.condition:
                    if not self.closed and self.generation == generation:
                        if scene:
                            self.visible.append((frame.id, scene))
                        if subtitle:
                            self.ready.append((timestamp, subtitle))
                    self.in_flight = None
                    self.condition.notify_all()
        finally:
            self.ocr.close()

    @staticmethod
    def read_group(frame, alternates, vision, reader, screen):
        readings = {}
        for other in (frame, *alternates):
            scene = screen if other is frame else vision.scene(other.image)[0]
            if scene in NON_CAPTION_SCENES:
                continue
            text = reader.read_capture(other.image, other.captured, isolated=True,
                                       calibrated_animation=scene == "animation")
            if not text:
                continue
            result = result_caption(battle_text(text))
            if scene == "result" and not result:
                continue
            evidence = jpeg(other.image)
            reading = Subtitle(other.timestamp, text, result, evidence)
            move = caption_move(text, reader.lexicon)
            if result:
                return reading
            readings.setdefault(text, reading)
            if move and other.captured.rows and "\n" in text:
                first = reader.ocr.read(other.captured.rows[0], style="light")
                if battle_text(first).endswith("ノ"):
                    option = first + "\n" + text.partition("\n")[2]
                    readings.setdefault(option, Subtitle(other.timestamp, option, None, evidence))
        if not readings:
            # A steady two-line region is evidence even when every OCR pass fails.
            two_lines = all(row.any() for row in frame.captured.mask)
            if two_lines and (screen == "animation" or alternates and screen == "unknown"):
                return Subtitle(frame.timestamp, UNREADABLE, None, jpeg(frame.image))
            return None
        reading, *others = readings.values()
        reading.alternatives = tuple(others)
        return reading

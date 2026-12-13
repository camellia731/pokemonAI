"""Live/replay sources, ordered observations and the local application state."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4


from .battle import CHOICE_SCENES, tidy
from .battle_log import BattleLog
from .engine import Analysis, FORMAT
from .preview_icons import PreviewIcons
from .recording import OUTCOMES, MatchRecording, RecordingStore, edit
from .subtitles import NON_CAPTION_SCENES, UNREADABLE, SubtitleStream
from .vision import (POST_MATCH, SCENES, STANDBY, OCR, Vision, battle_text, crop, game_image, jpeg, load_profile,
                     observation, png_reference, rating_value, result_caption, valid_rect)


SAMPLE_INTERVAL = .125
HP_STABLE_SECONDS = .30
HP_FIELDS = {"own.hp", "own.current_hp", "own.current_hp_alt", "own.hp_bar", "foe.hp"}
IDLE = object()
LOGGER = logging.getLogger(__name__)
BATTLE_SCENES = (CHOICE_SCENES - {"preview"}) | {"animation"}
PROFILE_KEYS = {
    "preview": {**{f"{side}_preview.{i}": ("species", f"{label}の選出枠 {i}")
                   for side, label in (("own", "自分"), ("foe", "相手")) for i in range(1, 7)},
                **{f"pick.{i}": ("number", f"自分の枠 {i} の選出順") for i in range(1, 7)}},
    "history": {"message": ("message", "対戦ログ")},
    "subtitle": {"message": ("message", "未判読の対戦字幕")},
    "vs": {"own.rating_before": ("rating", "対戦前の自分のレート"), "foe.rating": ("rating", "相手のレート")},
    "result": {"result": ("message", "対戦結果"),
               "result.own_lost": ("flag", "左側に LOSE が表示"),
               "result.foe_lost": ("flag", "右側に LOSE が表示")},
    "continue": {"own.rating_after": ("rating", "対戦後の自分のレート"), "own.rank": ("number", "順位"),
                 "own.vp": ("number", "獲得VP"), "result": ("message", "対戦結果")},
    "disconnect": {},
}
HUD = {
    "own.active": ("species", "場の自分のポケモン"), "foe.active": ("species", "場の相手ポケモン"),
    "own.hp": ("hp", "自分の現在HP / 最大HP"), "own.current_hp": ("number", "自分の現在HP"),
    "own.current_hp_alt": ("number", "自分の現在HP（別の範囲）"),
    "own.hp_bar": ("bar", "自分のHPバー全幅"), "foe.hp": ("bar", "相手のHPバー全幅"),
    "own.status": ("status", "自分の状態異常"), "foe.status": ("status", "相手の状態異常"),
    "turn": ("number", "ターン番号"),
}
MOVE_FIELDS = {
    "mega.enabled": ("flag", "メガシンカ可能"),
    **{f"move.{i}.{key}": (kind, f"技 {i} · {label}")
       for i in range(1, 5) for key, kind, label in (
           ("id", "move", "名前"), ("pp", "pp", "PP"), ("enabled", "flag", "使用可能")
       )},
}
SWITCH_FIELDS = {
    f"bench.{i}.{key}": (kind, f"交代枠 {i} · {label}")
    for i in range(1, 4) for key, kind, label in (
        ("id", "species", "名前"), ("hp", "hp", "HP"),
        ("enabled", "flag", "交代可能"), ("fainted", "flag", "ひんし")
    )
}
COMMAND_TIMER = {"command.seconds": ("number", "操作の残り秒数")}
PROFILE_KEYS.update(command={**HUD, **COMMAND_TIMER, **MOVE_FIELDS, **SWITCH_FIELDS},
                    moves={**HUD, **COMMAND_TIMER, **MOVE_FIELDS},
                    switch={**HUD, **SWITCH_FIELDS}, forced={**HUD, **SWITCH_FIELDS},
                    preview_done=PROFILE_KEYS["preview"].copy(),
                    animation={**HUD, "message": ("message", "対戦メッセージ"),
                               **{f"{side}.{kind}": (kind, f"{label}の{caption}バナー")
                                  for side, label in (("own", "自分"), ("foe", "相手"))
                                  for kind, caption in (("ability", "特性"), ("item", "持ち物"))}})


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class Party:
    id: str
    name: str
    paste: str
    team: list
    error: str = ""
    revision: str = field(default_factory=lambda: uuid4().hex)


def replay_frames(path, cancel, paused, start):
    import av

    with av.open(str(path)) as media:
        if not media.streams.video:
            raise ValueError("動画トラックがありません")
        stream = media.streams.video[0]
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0
        if start:
            media.seek(int((start + origin) / stream.time_base), stream=stream)
        deadline = monotonic()
        last = None
        for frame in media.decode(video=0):
            if cancel.is_set():
                return
            timestamp = max(0, frame.time - origin) if frame.time is not None else None
            if timestamp is None or timestamp < start or last is not None and timestamp - last < SAMPLE_INTERVAL:
                continue
            if last is not None:
                deadline += min(timestamp - last, 1)
            if paused.is_set():
                while paused.is_set() and not cancel.wait(.05):
                    pass
                deadline = monotonic()
            if cancel.wait(max(0, deadline - monotonic())):
                return
            last = timestamp
            yield timestamp, frame.to_ndarray(format="bgr24")


class BrowserFrames:
    def __init__(self):
        self.token = uuid4().hex
        self.origin = monotonic()
        self.last_received = self.origin
        self.queue = Queue(maxsize=4)

    def put(self, frame, subtitles):
        self.last_received = monotonic()
        timestamp = self.last_received - self.origin
        caption = subtitles.offer(timestamp, frame)
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except Empty:
                pass
        try:
            self.queue.put_nowait((timestamp, frame, caption))
        except Full:
            pass

    def frames(self, cancel):
        while not cancel.is_set():
            try:
                yield self.queue.get(timeout=.2)
            except Empty:
                if monotonic() - self.last_received > 3:
                    yield monotonic() - self.origin, None, None
                else:
                    yield self.last_received - self.origin, IDLE, None


class Session:
    def __init__(self, directory: Path, tesseract=None, *, checkpoint: Path | None = None):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.worker_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pokezero")
        self.analysis = Analysis(directory, checkpoint=checkpoint)
        self.profile_path = directory / "profile.json"
        self.ocr = OCR(tesseract)
        species = self.analysis.rules.species if self.analysis.rules else {}
        sprites = directory / "champions-sprites" / "sprites"
        shiny = directory / "shiny-icons"
        self.preview_icons = PreviewIcons(sprites, species, shiny_directory=shiny)
        self.battle_icons = PreviewIcons(sprites, species, include_battle=True, shiny_directory=shiny)
        self.vision = Vision(load_profile(self.profile_path), self.analysis.lexicon, self.ocr,
                             self.preview_icons, self.battle_icons)
        self.parties_path = directory / "parties.json"
        self.parties, self.selected_party, self.parties_error = self.load_parties()
        self.battle_party = self.parties.get(self.selected_party)
        self.battle_party_locked = False
        self.source = None
        self.subtitles = None
        self.source_message = "ブラウザで画面を共有するか、録画を選んでください"
        self.cancel = Event()
        self.paused = Event()
        self.frame = None
        self.frame_jpg = b""
        self.frame_number = 0
        self.frozen = None
        self.frozen_jpg = b""
        self.frozen_number = 0
        self.timestamp = 0.0
        self.ui_scene = "unknown"
        self.match = None
        self.recordings = RecordingStore(directory, self.analysis)
        self.recording = None
        self.version = ""
        self.records = []
        self.corrections = {}
        self.gap_resolutions = set()
        self.state = self.analysis.state(self.team)
        self.live_log = BattleLog(self.analysis)
        self.ranking = []
        self.reason = ""
        self.partial = False
        self.revision = 0
        self.ready_at = None
        self.latency_ms = None
        self.future = None
        self.submitted_revision = None
        self.held_scene = ("unknown", 0)
        self.held_fields = {}
        self.scene_confidence = 0.0

    @property
    def team(self):
        return self.battle_party.team if self.battle_party else []

    def load_parties(self):
        try:
            if self.parties_path.is_file():
                saved = json.loads(self.parties_path.read_text(encoding="utf-8"))
                rows, selected = saved["parties"], saved["selected"]
                if not isinstance(rows, list):
                    raise ValueError("パーティ一覧を確認してください")
            else:
                legacy = self.directory / "team.txt"
                if not legacy.is_file():
                    return {}, None, ""
                selected = "legacy"
                rows = [{"id": selected, "name": "登録済みパーティ", "paste": legacy.read_text(encoding="utf-8")}]
            parties = {}
            for row in rows:
                id_, name, paste = row["id"], row["name"], row["paste"]
                if not all(isinstance(value, str) for value in (id_, name, paste)) or not id_ or id_ in parties:
                    raise ValueError("パーティ一覧を確認してください")
                try:
                    parties[id_] = Party(id_, name, paste, self.analysis.parse_team(paste))
                except ValueError as error:
                    parties[id_] = Party(id_, name, paste, [], str(error))
            if selected is not None and selected not in parties:
                raise ValueError("使用するパーティを確認してください")
            return parties, selected, ""
        except (KeyError, ValueError, TypeError, OSError) as error:
            return {}, None, f"保存したパーティを読み込めません · {error}"

    def party_is_locked(self):
        return self.battle_party_locked and self.source is not None

    def party_status(self):
        selected = self.parties.get(self.selected_party)
        active = self.battle_party if self.source is not None else selected
        return {"active": {"id": active.id, "name": active.name} if active else None,
                "selected": {"id": selected.id, "name": selected.name} if selected else None,
                "pending": active is not selected, "locked": self.party_is_locked(),
                "count": len(self.parties), "error": self.parties_error}

    def get_parties(self, id_=None):
        with self.lock:
            if id_ is not None:
                party = self.parties.get(id_)
                if party is None:
                    raise ValueError("パーティが見つかりません")
                return {"id": party.id, "name": party.name, "paste": party.paste, "revision": party.revision}
            return {"party": self.party_status(), "parties": [
                {"id": item.id, "name": item.name, "error": item.error, "revision": item.revision,
                 "team": [self.mon("species", mon.species) for mon in item.team]} for item in self.parties.values()
            ]}

    def commit_parties(self, parties, selected):
        if self.parties_error:
            raise ValueError(self.parties_error)
        atomic_json(self.parties_path, {"selected": selected, "parties": [
            {"id": item.id, "name": item.name, "paste": item.paste} for item in parties.values()
        ]})
        self.parties, self.selected_party = parties, selected
        active = parties.get(selected)
        if not self.battle_party_locked and active is not self.battle_party:
            self.battle_party = active
            self.rebuild()

    def save_party(self, name, paste, current, *, select=False):
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 60:
            raise ValueError("パーティ名を1〜60文字で入力してください")
        if not isinstance(paste, str) or not paste.strip():
            raise ValueError("Showdown形式の6体を入力してください")
        name = name.strip()
        if current and not current.error and (name, paste) == (current.name, current.paste):
            return
        team = self.analysis.parse_team(paste)
        party = Party(current.id if current else uuid4().hex, name, paste, team)
        selected = party.id if select or not self.parties else self.selected_party
        self.commit_parties({**self.parties, party.id: party}, selected)

    def register(self, paste):
        with self.lock:
            current = self.parties.get(self.selected_party)
            self.save_party(current.name if current else "登録済みパーティ", paste, current, select=True)

    def update_parties(self, body):
        with self.lock:
            action = body.get("action")
            if action == "create":
                self.save_party(body.get("name"), body.get("paste"), None)
            elif action in ("edit", "select", "delete"):
                party = self.parties.get(body.get("id"))
                if party is None:
                    raise ValueError("パーティが見つかりません")
                if action != "select" and body.get("revision") != party.revision:
                    raise ValueError("パーティが更新されています。一覧を開き直してください")
                if action == "edit":
                    self.save_party(body.get("name"), body.get("paste"), party)
                elif action == "select":
                    if party.error:
                        raise ValueError(party.error)
                    if self.selected_party != party.id:
                        self.commit_parties(self.parties, party.id)
                else:
                    remaining = {id_: item for id_, item in self.parties.items() if id_ != party.id}
                    self.commit_parties(remaining, self.selected_party if self.selected_party != party.id else None)
            else:
                raise ValueError("パーティの操作を選んでください")
            return self.party_status()

    def start(self, source, version, timestamp=0):
        if not version.strip():
            raise ValueError("ゲームのバージョンを入力してください")
        if timestamp < 0:
            raise ValueError("再生時刻は0秒以上にしてください")
        with self.lock:
            self.cancel.set()
            if self.subtitles:
                self.subtitles.close()
                self.subtitles = None
            self.cancel, self.paused = Event(), Event()
            self.source, self.version = source, version.strip()
            self.source_message = "映像を開いています"
            self.frame = None
            self.frame_jpg = b""
            self.frozen = None
            self.frozen_jpg = b""
            self.ui_scene = "unknown"
            self.timestamp = timestamp
            self.new_match()
            self.subtitles = SubtitleStream(self.vision, self.ocr.executable)
            Thread(target=self.run, args=(source, self.cancel, self.paused, timestamp, self.subtitles),
                   daemon=True).start()

    def browser_frame(self, token, frame):
        with self.lock:
            if not self.source or self.source[0] != "browser" or self.source[1].token != token:
                raise ValueError("この画面共有は終了しました")
            self.source[1].put(frame, self.subtitles)

    def new_match(self):
        self.close_recording()
        self.match = uuid4().hex
        self.recording = MatchRecording(self.match)
        self.records, self.corrections, self.gap_resolutions = [], {}, set()
        self.battle_party = self.parties.get(self.selected_party)
        self.battle_party_locked = False
        self.state = self.analysis.state(self.team)
        self.live_log = BattleLog(self.analysis)
        self.held_scene = ("unknown", 0)
        self.held_fields = {}
        self.vision.reset_messages()
        if self.subtitles:
            self.subtitles.reset(self.vision)
        self.invalidate()

    def stop(self, token=None):
        self.end_source("end", "映像を停止しました", capture=token)

    def end_source(self, scene, message, *, capture=None, reader=None):
        with self.lock:
            if capture and (not self.source or self.source[0] != "browser" or self.source[1].token != capture):
                return
            if reader is not None and (reader is not self.cancel or reader.is_set()):
                return
            if self.source is None and self.cancel.is_set():
                return
            reader = self.cancel
            reader.set()
            self.source = None
            self.source_message = message
            subtitles = self.subtitles
            timestamp = max(self.timestamp, subtitles.timestamp) if subtitles else self.timestamp
        if subtitles:
            subtitles.flush(timestamp)
            subtitles.wait(timestamp)
        with self.lock:
            if reader is self.cancel:
                self.subtitles = None
                try:
                    if subtitles:
                        self.apply_subtitles(subtitles, timestamp)
                    self.timestamp = timestamp
                    self.finish(scene)
                    if scene == "disconnect":
                        self.close_recording()
                except OSError as error:
                    self.ui_scene = "disconnect"
                    self.source_message = f"対戦記録を保存できませんでした · {error}"
                    self.invalidate()
                    LOGGER.exception("対戦記録の終了処理に失敗しました")
        if subtitles:
            subtitles.close()
            subtitles.thread.join()

    def finish(self, scene):
        if self.ui_scene == scene and self.records and self.records[-1]["scene"] == scene:
            return
        self.ui_scene = scene
        if self.records and self.records[-1]["scene"] not in ("end", "result"):
            self.add_record(scene, {}, 1)
        if scene == "end":
            self.close_recording()
        self.invalidate()

    def run(self, source, cancel, paused, start, subtitles):
        mode, target = source
        try:
            if mode == "browser":
                for timestamp, frame, caption in target.frames(cancel):
                    if cancel.is_set():
                        break
                    if frame is IDLE:
                        with self.lock:
                            if cancel is self.cancel and not cancel.is_set():
                                subtitles.flush(timestamp)
                                self.apply_subtitles(subtitles, timestamp)
                    else:
                        self.process(timestamp, frame, cancel, subtitles, caption)
            else:
                for timestamp, frame in replay_frames(target, cancel, paused, start):
                    if cancel.is_set():
                        break
                    caption = subtitles.offer(timestamp, frame)
                    self.process(timestamp, frame, cancel, subtitles, caption)
        except Exception as error:
            self.end_source("disconnect", f"映像処理エラー · {error}", reader=cancel)
        else:
            self.end_source("end", "録画の再生が終了しました", reader=cancel)

    def apply_subtitles(self, subtitles, timestamp, caption=None):
        pending, scene = subtitles.take(timestamp, caption)
        for item in pending:
            if item.text == UNREADABLE and not self.state.started:
                continue
            if item.result and not self.battle_party_locked:
                continue
            if not item.result and (self.state.result or self.state.scene in POST_MATCH):
                continue
            readings = (item, *item.alternatives)
            name, field, value = "animation", "message", item.text
            raw, confidence = item.text, .8
            if item.result:
                name, field, value, confidence = "result", "result", item.result, .9
            elif item.text == UNREADABLE:
                name, raw, confidence = "subtitle", "", 0
            entry = observation(value, raw, confidence)
            entry["observed_ms"] = round(item.timestamp * 1000)
            if len(readings) > 1:
                entry["readings"] = [
                    {"text": reading.text, "video_ms": round(reading.timestamp * 1000)} for reading in readings
                ]
            # A subtitle is confirmed after the frame it was read from.
            last = self.records[-1]["video_ms"] / 1000 if self.records else 0
            self.add_record(name, {field: entry}, confidence, monotonic(),
                            video_timestamp=max(last, item.timestamp), readings=readings)
        if scene == "result" and not self.battle_party_locked:
            return None
        return scene

    def process(self, timestamp, frame, token, subtitles=None, caption=None):
        observed_at = monotonic()
        with self.lock:
            if token is not self.cancel or token.is_set():
                return
            self.timestamp = timestamp
            vision = self.vision
            messages = vision.messages
        if frame is None:
            if subtitles:
                subtitles.flush(timestamp, clear=True)
                subtitles.wait(timestamp)
            with self.lock:
                if token is not self.cancel or token.is_set():
                    return
                if subtitles:
                    self.apply_subtitles(subtitles, timestamp)
                self.source_message = "映像を再接続しています"
                self.finish("disconnect")
            return
        image, scene, confidence = vision.locate(frame)
        if subtitles:
            if scene in NON_CAPTION_SCENES | POST_MATCH:
                subtitles.flush(timestamp)
            subtitles.wait(timestamp)
        with self.lock:
            if token is not self.cancel or token.is_set() or vision is not self.vision:
                return
            subtitle_scene = self.apply_subtitles(subtitles, timestamp, caption) if subtitles else None
            previous_scene = self.state.scene
            in_battle = self.battle_party_locked
            forced_expected = self.state.is_fainted("own", self.state.active["own"])
            foe = self.state.active["foe"]
            preview = self.state.foe_preview
            foe_slot = None
            if foe and len(preview) == 6 and all(preview) and len(set(preview)) == 6:
                matches = [index for index, sid in enumerate(preview) if self.state.base(sid) == self.state.base(foe)]
                if len(matches) == 1:
                    foe_slot = (foe, matches[0])
            self.frame = frame
            self.frame_number += 1
        has_message, message = (bool(subtitle_scene), None) if subtitles else messages.scan(
            image, calibrated_animation=scene == "animation"
        )
        if scene == "unknown" and not has_message and (in_battle or vision.scenes):
            if found := vision.match_screens.detect(image, timestamp, in_battle, previous_scene, forced_expected):
                scene, confidence = found, .9
            elif in_battle and vision.banners(image):
                scene, confidence = "animation", .8
        message_fields = {}
        caption_result = result_caption(battle_text(message)) if message and in_battle else None
        if subtitle_scene == "result" and scene == "unknown":
            scene, confidence = "result", .9
        elif caption_result and scene not in STANDBY | {"vs", "disconnect"}:
            scene, confidence = "result", .9
            message_fields["result"] = observation(caption_result, message)
        elif has_message and scene not in POST_MATCH | STANDBY | {"history", "vs", "disconnect"} and (
            not subtitles or scene == "unknown"
        ):
            scene, confidence = "animation", .8
            if message:
                message_fields["message"] = {"value": message, "confidence": .8, "raw": message}
        if subtitles and scene in NON_CAPTION_SCENES | POST_MATCH:
            subtitles.flush(timestamp)
            subtitles.wait(timestamp)
        view = jpeg(image)
        with self.lock:
            if token is not self.cancel or token.is_set() or vision is not self.vision:
                return
            if subtitles:
                self.apply_subtitles(subtitles, timestamp)
            self.frame_jpg = view
            self.source_message = "映像を取得中"
            self.scene_confidence = confidence
            previous, count = self.held_scene
            if previous != scene:
                self.held_fields.clear()
                self.ui_scene = scene
                self.invalidate()
            self.held_scene = (scene, count + 1 if previous == scene else 1)
            if "result" in message_fields:
                self.add_record(scene, message_fields, confidence, observed_at)
                return
            if self.held_scene[1] < 2:
                if message_fields:
                    self.add_record(scene, message_fields, confidence, observed_at)
                return
        observations = vision.observe(scene, image, foe_slot=foe_slot) if scene in {"switch", "forced"} else vision.observe(scene, image)
        with self.lock:
            if token is not self.cancel or token.is_set() or vision is not self.vision:
                return
            fields = message_fields
            if scene == "unknown" and not observations:
                self.held_fields.clear()
            for key, item in observations.items():
                if key == "command.seconds":
                    fields[key] = item
                    continue
                before, seen, was_exact, since, prior_gauge = self.held_fields.get(
                    key, (None, 0, False, timestamp, None)
                )
                value = item["value"]
                exact = key == "foe.hp" and bool(item["raw"])
                gauge = item.get("gauge") if key == "foe.hp" else None
                if (key.endswith(".hp") and type(value) is int and type(before) is int
                        and not exact and not was_exact
                        and min(value, before) > 0 and abs(before - value) <= 1):
                    value = before
                same_gauge = gauge == prior_gauge or (
                    gauge is not None and prior_gauge is not None and abs(gauge - prior_gauge) <= 1
                )
                if before == value and same_gauge and was_exact == exact:
                    seen += 1
                else:
                    seen, since, prior_gauge = 1, timestamp, gauge
                self.held_fields[key] = value, seen, exact, since, prior_gauge
                stable = seen >= 2 and (key not in HP_FIELDS or timestamp - since >= HP_STABLE_SECONDS)
                fields[key] = observation(value if stable else None, item["raw"], item["confidence"])
            old_values = self.records[-1]["fields"] if self.records and self.records[-1]["scene"] == scene else None
            transient = {"message", "command.seconds"}
            timer_added = (old_values is not None and old_values.get("command.seconds", {}).get("value") is None
                           and fields.get("command.seconds", {}).get("value") is not None)
            if old_values is not None and not timer_added and {k: x["value"] for k, x in fields.items() if k not in transient} == {
                k: x["value"] for k, x in old_values.items() if k not in transient
            } and not fields.get("message", {}).get("value") and (
                bool(fields.get("foe.hp", {}).get("raw")) == bool(old_values.get("foe.hp", {}).get("raw"))
            ):
                self.schedule()
                return
            if scene in STANDBY and self.battle_party_locked and self.state.scene not in STANDBY:
                self.new_match()
            self.add_record(scene, fields, confidence, observed_at)

    def add_record(self, scene, fields, confidence, observed_at=None, *, video_timestamp=None, readings=()):
        fields = {
            key: {**entry, "source": (
                None if entry["value"] is None
                else "unreadable" if scene == "subtitle"
                else "estimated" if key == "own.hp_bar" or (key == "foe.hp" and not entry["raw"])
                else "screen"
            )}
            for key, entry in fields.items()
        }
        timestamp = self.timestamp if video_timestamp is None else video_timestamp
        record = {"id": len(self.records) + 1, "match": self.match, "format": FORMAT,
                  "game_version": self.version, "video_ms": round(timestamp * 1000),
                  "scene": scene, "confidence": confidence, "fields": fields}
        record, action = self.live_log.apply(self.state, record, {}, self.gap_resolutions)
        frame = self.frame_jpg
        if self.recording and readings:
            frame = self.recording.subtitle_image(self.recordings, record, readings, action)
        try:
            self.log(record)
        except OSError:
            self.rebuild()
            raise
        self.records.append(record)
        if scene in BATTLE_SCENES:
            self.battle_party_locked = True
        if self.recording:
            self.recording.observe(self.recordings, record, self.state, self.analysis, self.battle_party, frame)
            if scene in POST_MATCH | {"end"}:
                self.save_completed_log(self.recording.data, team=self.team)
        self.invalidate()
        self.ready_at = observed_at
        self.schedule()

    def log(self, record):
        output = self.directory / "logs"
        output.mkdir(exist_ok=True)
        record = {**record, "saved_at": datetime.now(timezone.utc).isoformat()}
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        with (output / f"{self.match}.jsonl").open("a+b") as file:
            if file.tell():
                file.seek(-1, 2)
                if file.read(1) != b"\n":
                    line = b"\n" + line  # Preserve a torn final row for review.
            file.write(line)

    def invalidate(self):
        self.revision += 1
        self.ranking = []
        self.partial = False
        self.reason = "選択画面を確認中"
        self.latency_ms = None
        self.ready_at = None

    def schedule(self):
        if self.ui_scene not in CHOICE_SCENES or self.state.scene != self.ui_scene:
            if self.source and not self.vision.scenes:
                self.reason = "映像を受信しています。選出画面を開いて画面を校正してください"
            else:
                self.reason = "選択画面を待っています"
            return
        choices, complete, reason = self.state.candidates()
        if reason or self.analysis.model is None:
            self.reason = reason or "学習済みモデルを確認してください"
            return
        if self.submitted_revision == self.revision:
            return
        if self.ready_at is None:
            self.ready_at = monotonic()
        if self.future and not self.future.done():
            return
        self.partial = not complete
        self.reason = "候補を計算中"
        revision = self.revision
        self.submitted_revision = revision
        state = self.state.snapshot()
        self.future = self.worker_pool.submit(self.score, state, choices, revision)

    def score(self, state, choices, revision):
        try:
            ranking = self.analysis.rank(state, choices)
            error = ""
        except (ValueError, TypeError, KeyError, RuntimeError, AttributeError) as problem:
            ranking = []
            error = f"推論エラー · {problem}"
        with self.lock:
            if revision != self.revision:
                return
            self.ranking, self.reason = ranking, error
            self.latency_ms = round((monotonic() - self.ready_at) * 1000)
            self.log({"match": self.match, "decision": self.records[-1]["id"], "candidates": len(choices),
                      "decision_id": self.recording.current["id"] if self.recording and self.recording.current else None,
                      "partial": self.partial, "latency_ms": self.latency_ms, "ranking": ranking, "error": error})

    def get_recordings(self, identifier=None):
        with self.lock:
            if not identifier:
                return self.recordings.list()
            return self.recordings.details(identifier, team=self.team if identifier == self.match else None)

    def close_recording(self):
        if self.recording and self.recording.close(self.recordings):
            self.save_completed_log(self.recording.data, team=self.team)

    def save_completed_log(self, data, *, team=None):
        if data and data["ended_at"]:
            try:
                self.recordings.save_battle_log(data, team=team)
            except (OSError, KeyError, TypeError, ValueError):
                LOGGER.exception("対戦ログを保存できませんでした (%s)", data["id"])

    def edit_recording(self, body):
        identifier = body.get("id")
        with self.lock:
            if self.recording and identifier == self.match and self.recording.data:
                data = self.recording.data
            else:
                data = self.recordings.get(identifier)
            evidence = None
            if body.get("action") == "result" and body.get("capture"):
                if body.get("value") not in OUTCOMES:
                    raise ValueError("画像を保存するには勝敗を選んでください")
                if identifier != self.match or not self.frame_jpg:
                    raise ValueError("今の試合の映像を開いてください")
                image = self.recordings.save_image(identifier, "manual-result.jpg", self.frame_jpg)
                evidence = {"evidence": image, "evidence_ms": round(self.timestamp * 1000)}
            if edit(data, body, evidence):
                self.recordings.save(data)
                self.save_completed_log(data, team=self.team if identifier == self.match else None)
            return data

    def recording_attachment(self, identifier, name=None):
        with self.lock:
            if name is not None:
                return self.recordings.image(identifier, name)
            return self.recordings.archive(identifier, team=self.team if identifier == self.match else None)

    def recording_log(self, identifier, format_):
        with self.lock:
            data = self.recordings.get(identifier)
            team = self.team if identifier == self.match else None
            return self.recordings.battle_log(data, team=team)[format_]

    def rebuild(self):
        state = self.analysis.state(self.team)
        report = BattleLog(self.analysis)
        for record in self.records:
            report.apply(state, record, self.corrections.get(record["id"], {}), self.gap_resolutions)
        for key in self.gap_resolutions:
            state.gaps.pop(key, None)
        self.state, self.live_log = state, report
        self.invalidate()
        self.schedule()

    def correction(self, id_, key, value, *, match=None):
        with self.lock:
            if match is not None and match != self.match:
                raise ValueError("表示中の試合が切り替わりました")
            item = next((row for row in self.records if row["id"] == id_), None)
            if item is None or key not in PROFILE_KEYS.get(item["scene"], {}):
                raise ValueError("訂正対象の観測がありません")
            kind, _ = PROFILE_KEYS[item["scene"]][key]
            value = self.correction_value(kind, value)
            self.log({"match": self.match,
                      "correction": {"id": id_, "field": key, "value": value, "source": "manual"}})
            self.corrections.setdefault(id_, {})[key] = value
            self.rebuild()
            self.save_completed_log(self.recording.data, team=self.team)

    def correction_value(self, kind, value):
        if value in ("", None):
            return None
        if kind in self.analysis.lexicon.entries:
            resolved, _ = self.analysis.lexicon.match(kind, str(value))
            if not resolved:
                raise ValueError("辞書から一致する候補を選んでください")
            return resolved
        if kind == "flag" and str(value).lower() in ("true", "false"):
            return str(value).lower() == "true"
        if kind == "message" and isinstance(value, str):
            return value[:2000]
        if kind == "rating" and (rate := rating_value(str(value))) is not None:
            return rate
        if kind in ("bar", "number") and str(value).isdigit():
            if 0 <= int(value) <= (100 if kind == "bar" else 9_999_999):
                return int(value)
        if kind in ("hp", "pp") and str(value).count("/") == 1:
            values = str(value).split("/")
            if all(part.isdigit() for part in values):
                current, maximum = map(int, values)
                if 0 <= current <= maximum <= (400 if kind == "hp" else 64) and maximum > 0:
                    return [current, maximum]
        raise ValueError("値の形式を確認してください")

    def resolve_gap(self, key, *, match=None):
        with self.lock:
            if match is not None and match != self.match:
                raise ValueError("表示中の試合が切り替わりました")
            if key not in self.state.gaps:
                raise ValueError("この確認項目はすでに解消されています")
            self.log({"match": self.match, "confirmed_gap": key})
            self.gap_resolutions.add(key)
            self.rebuild()
            self.save_completed_log(self.recording.data, team=self.team)

    def freeze(self, raw=False):
        with self.lock:
            if self.frame is None:
                raise ValueError("校正する映像を開いてください")
            self.frozen_number += 1
            if raw:
                self.frozen = self.frame.copy()
            else:
                located = self.vision.located_viewport
                self.frozen = (crop(self.frame, located[1]) if located and located[0] == self.frame.shape[:2]
                               else game_image(self.frame, self.vision.profile)).copy()
            self.frozen_jpg = jpeg(self.frozen)
            return self.frozen_number

    def calibration(self, payload):
        mode, scene, key = (payload.get(k) for k in ("mode", "scene", "key"))
        rect = payload.get("rect")
        if not valid_rect(rect):
            raise ValueError("映像内をドラッグして範囲を指定してください")
        with self.lock:
            if self.frozen is None or payload.get("frame") != self.frozen_number:
                raise ValueError("校正するフレームを再取得してください")
            profile = json.loads(json.dumps(self.vision.profile))
            roi = crop(self.frozen, rect)
            if min(roi.shape[:2]) < 3:
                raise ValueError("校正範囲が小さすぎます")
            if mode == "viewport":
                profile["viewport"] = rect
                profile["game_aspect"] = roi.shape[1] / roi.shape[0]
            elif mode == "anchor" and scene in SCENES:
                anchors = profile["scenes"].setdefault(scene, [])
                if payload.get("replace"):
                    anchors.clear()
                if len(anchors) >= 4:
                    raise ValueError("シーンの基準枠は4個までです")
                anchors.append({"rect": rect, "image": png_reference(roi)})
            elif mode == "icon":
                identifier, _ = self.analysis.lexicon.match("species", str(payload.get("value", "")))
                if not identifier:
                    raise ValueError("アイコンのポケモンを辞書から選んでください")
                samples = profile["icons"].setdefault(identifier, [])
                samples.append(png_reference(roi))
                del samples[:-8]
            elif mode == "field" and key in PROFILE_KEYS.get(scene, {}):
                field_type = PROFILE_KEYS[scene][key][0]
                fields = profile["fields"].setdefault(scene, {})
                if field_type == "flag":
                    value = payload.get("value")
                    if value not in ("on", "off"):
                        raise ValueError("この画像が使用可能かどうかを選んでください")
                    spec = fields.setdefault(key, {"rect": rect, "type": field_type, "samples": {}})
                    spec["rect"] = rect
                    spec["samples"][value] = png_reference(roi)
                else:
                    fields[key] = {"rect": rect, "type": field_type,
                                   "icons": field_type == "species" and bool(payload.get("icons"))}
            else:
                raise ValueError("校正先を選んでください")
            self.vision = Vision(profile, self.analysis.lexicon, self.ocr, self.preview_icons, self.battle_icons)
            if self.subtitles:
                self.subtitles.reset(self.vision)
            atomic_json(self.profile_path, profile)
            self.held_scene = ("unknown", 0)
            self.held_fields.clear()
            self.invalidate()

    def status(self):
        with self.lock:
            self.schedule()
            state = self.state
            party = self.battle_party if self.source is not None else self.parties.get(self.selected_party)
            profiles = self.vision.profile
            review = [record for record in reversed(self.records) if record["scene"] in PROFILE_KEYS]
            flagged = {key.split(":")[-1].split(".")[0] for key in state.gaps}
            recent = review[:24] + [record for record in review[24:] if str(record["id"]) in flagged]
            evidence = {event["observation"]: event["evidence"] for event in self.recording.data["events"]
                        if event.get("evidence")} if self.recording and self.recording.data else {}
            turns = sorted(self.live_log.turns.values(), key=lambda turn: turn["turn"], reverse=True)[:8]
            return {
                "running": bool(self.source),
                "mode": self.source[0] if self.source else None, "paused": self.paused.is_set(),
                "source_message": self.source_message, "scene": self.ui_scene, "version": self.version,
                "missing_images": len(self.recording.data.get("image_errors", {}))
                                  if self.recording and self.recording.data else 0,
                "scene_confidence": self.scene_confidence,
                "frame": self.frame_number if self.frame_jpg else None, "video_ms": round(self.timestamp * 1000),
                "model_loaded": self.analysis.model is not None, "model_error": self.analysis.error,
                "model_checkpoint": str(self.analysis.checkpoint),
                "ocr_error": self.ocr.error or (self.subtitles.ocr.error if self.subtitles else None),
                "team_error": party.error if party else "",
                "party": self.party_status(),
                "team": [self.mon("species", mon.species) for mon in party.team] if party else [],
                "foe_preview": [self.mon("species", sid) for sid in state.foe_preview],
                "picked": [self.mon("species", sid) for sid in state.picked],
                "pivot": {
                    "move": self.mon("move", state.pending_pivot[0]),
                    "choices": [self.mon("species", sid) for sid in state.pivot_choices()],
                } if state.pending_pivot else None,
                "turn": state.turn,
                "active": {side: self.mon("species", sid) for side, sid in state.visible_active.items()},
                "hp": state.visible_hp.copy(),
                "foe_hp_exact": state.foe_hp_exact,
                "fainted": {side: state.is_fainted(side, sid) for side, sid in state.visible_active.items()},
                "status": {side: self.mon("status", state.status[side].get(sid))
                           for side, sid in state.visible_active.items()},
                "ranking": self.ranking, "reason": self.reason, "partial": self.partial, "latency_ms": self.latency_ms,
                "gaps": state.gaps, "events": list(reversed(state.event_labels[-20:])),
                "timeline": [{**turn, "events": turn["events"][-24:]} for turn in turns],
                "switch_options": [self.mon("species", sid) for sid in state.switch_targets()]
                                  if self.ui_scene == state.scene and self.ui_scene in {"switch", "forced"} else [],
                "recent": [{"id": r["id"], "scene": r["scene"], "time": r["video_ms"],
                            "evidence": evidence.get(r["id"]),
                            "readings": r["fields"].get("message", {}).get("readings", []),
                            "fields": {**tidy(r["fields"]), **self.corrections.get(r["id"], {})}}
                           for r in recent],
                "profile": {"scenes": list(profiles["scenes"]), "fields": sum(map(len, profiles["fields"].values())),
                            "icons": len(profiles["icons"]), "viewport": bool(profiles["viewport"]),
                            "catalog_icons": len(self.preview_icons.names),
                            "catalog_shiny_icons": len(self.preview_icons.shiny_names)},
                "result": state.result,
                "recording": {"id": self.match, "decisions": len(self.recording.data["decisions"])}
                             if self.recording and self.recording.data else None,
            }

    def mon(self, kind, identifier):
        return {"id": identifier, "name": self.analysis.lexicon.label(kind, identifier)} if identifier else None

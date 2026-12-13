from http.server import ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from .__main__ import Handler
from .battle import BattleState, apply_observation
from .engine import Analysis
from .preview_icons import PreviewIcons
from .session import BrowserFrames, Party, Session
from .subtitles import SubtitleFrame, SubtitleStream
from .vision import BattleMessages, CaptionCrop, Lexicon, MatchScreens, Vision, battle_text, hp_bar, png_reference, result_caption


def test_hp_and_voicing():
    image = np.full((10, 100, 3), 28, dtype=np.uint8)
    image[:, :63] = (22, 190, 32)
    assert hp_bar(image) == 63
    assert hp_bar(image[:, 63:]) is None
    image[:, 3:7] = 28
    assert hp_bar(image) == 63
    lexicon = Lexicon({"species": {"garchomp": ["ガブリアス"]}, "move": {"flamethrower": ["かえんほうしゃ"]}})
    assert lexicon.match("species", "カ ブ リ ア ス")[0] == "garchomp"
    assert lexicon.match("move", "か え ん ほ う し や")[0] == "flamethrower"
    assert lexicon.match("move", "か え ん は う し や")[0] == "flamethrower"


def test_decision_hp_survives_a_broken_gauge_when_digits_agree():
    mon = SimpleNamespace(species="lucario", item=None, ability=None, points=[0], nature=None)
    rules = SimpleNamespace(species={"lucario": {"name": "Lucario"}}, stat=lambda *_: 147)
    state = BattleState(rules, [mon], Lexicon({}))
    state.apply("command", {"own.active": "lucario", "own.hp": [147, 147]}, 1)
    state.apply("animation", {}, 2)
    state.apply("moves", {"own.active": "lucario", "own.hp": [138, 147], "own.current_hp_alt": 138,
                          "own.hp_bar": 3}, 3)
    assert state.visible_hp["own"] == [138, 147] and state.condition("own", "lucario") == "138/147"
    assert "own" in state.confirmed_hud


def test_later_frame_can_supply_the_whole_subtitle_or_a_result():
    shape = (2, 22, 480)
    region = CaptionCrop([], np.ones(shape, dtype=bool))
    frames = [SubtitleFrame(1, 1, i / 5, np.full((8, 8, 3), i, np.uint8), region) for i in range(3)]
    texts = [None, "ルカリオの\nラスヲーカノン", "ルカリオの\nラスターカノン"]
    reader = SimpleNamespace(lexicon=Lexicon({"move": {"flashcannon": ["ラスターカノン"]}}),
                             read_capture=lambda image, *_, **__: texts[image[0, 0, 0]])
    vision = SimpleNamespace(scene=lambda _: ("unknown", 0))
    def read():
        return SubtitleStream.read_group(frames[0], frames[1:], vision, reader, "unknown")
    group = read()
    assert group.text == texts[1] and group.alternatives[0].text == texts[2]
    texts[2] = "D と の\nー 勝 負 に 勝 っ た /"
    assert read().result == "勝ち"
    assert result_caption(battle_text("Dとの\n勝負に負けた！")) == "負け"


def test_move_fields_survive_low_confidence_and_conflicting_actors():
    rules = SimpleNamespace(species={"lucario": {"name": "Lucario"}, "salamence": {"name": "Salamence"}},
                            moves={"flashcannon": {"target": "normal"}, "roost": {"target": "self"}})
    lexicon = Lexicon({"species": {"lucario": ["ルカリオ"], "salamence": ["ボーマンダ"]},
                       "move": {"flashcannon": ["ラスターカノン"], "roost": ["はねやすめ"]}})
    state = BattleState(rules, [], lexicon)
    board = {"own.active": "lucario", "own.hp": [147, 147], "foe.active": "salamence", "foe.hp": 100}
    state.apply("moves", {**board, "move.1.id": "flashcannon", "move.1.pp": [12, 12]}, 1)
    state.apply("animation", {"message": "ルカリオの\nラスヲーカノン"}, 2)
    candidate = state.event_labels[-1]["candidate"]
    assert candidate["move"] == "flashcannon" and not candidate["move_confirmed"]
    assert candidate["missing"] == ["move"]
    assert candidate["pokemon"] == "lucario" and "ocr:2" in state.gaps
    state.apply("moves", {**board, "move.1.id": "flashcannon", "move.1.pp": [11, 12]}, 3)
    assert candidate["pp_evidence"]["observation"] == 3
    assert not any(line.startswith("|move|") for line in state.lines)

    state.apply("animation", {"message": "不明の\nはねやすめ"}, 4)
    candidate = state.event_labels[-1]["candidate"]
    assert candidate["move_confirmed"] and candidate["pokemon"] is None and not state.foe_used_pp
    state.apply("animation", {"message": "手のボーマンダの\nはねやすめ"}, 5)
    assert state.lines[-1] == "|move|p2a: salamence|roost|p2a: salamence"
    state.apply("animation", {"message": "ルカリオの\nラスターカノン",
                              "message_readings": ["ルカリオの\nラスターカノン", "ボーマンダの\nラスターカノン"]}, 6)
    assert "ocr:6" in state.gaps and "flashcannon" not in state.foe_used_pp["salamence"]

    field = {"value": "不明の\nはねやすめ", "raw": "", "readings": [
        {"text": "不明の\nはねやすめ"}, {"text": "ボーマンダの\nはねやすめ"}]}
    row = {"scene": "animation", "id": 7, "video_ms": 8000, "fields": {"message": field}}
    apply_observation(state, row, {"message": "ルカリオの\nラスターカノン"})
    assert state.lines[-1] == "|move|p1a: lucario|flashcannon|p2a: salamence"
    corrected = state.event_labels[-1]["action"]
    assert corrected["source"] == "manual" and corrected["move_frame"] is corrected["actor_frame"] is None
    assert state.foe_used_pp["salamence"]["roost"] == 1


def test_foe_hp_recovers_digits_when_percent_sign_breaks_ocr():
    frame = np.full((50, 100, 3), 28, dtype=np.uint8)
    frame[:25, :31] = (22, 190, 32)
    field = {"type": "bar", "rect": [0, 0, 1, .5], "percent_rect": [.45, .5, .55, .5]}
    profile = {"fields": {"moves": {"foe.hp": field}}, "scenes": {}, "icons": {}}

    def read(image, **_):
        return "27" if image.shape[1] < 55 else "27?"

    vision = Vision(profile, Lexicon({}), SimpleNamespace(read=read))
    assert vision.field("moves", "foe.hp", field, frame) == (27, .94, "27")
    vision.ocr.read = lambda image, **_: "7" if image.shape[1] < 55 else "7?"
    assert vision.field("moves", "foe.hp", field, frame) == (31, .9, "")


def test_foe_hp_retries_low_percent_with_room_for_percent_sign():
    frame = np.full((600, 960, 3), 28, dtype=np.uint8)
    frame[56:63, 806:817] = (17, 25, 210)
    frame[72, 920] = 250
    field = {"type": "bar", "rect": [806 / 960, 56 / 600, 115 / 960, 7 / 600],
             "percent_rect": [862 / 960, 62 / 600, 55 / 960, 21 / 600]}
    profile = {"fields": {"moves": {"foe.hp": field}}, "scenes": {}, "icons": {}}
    ocr = SimpleNamespace(read=lambda box, **_: "5%" if np.any(box == 250) else "")
    vision = Vision(profile, Lexicon({}), ocr)
    assert vision.field("moves", "foe.hp", field, frame) == (5, .94, "5%")


def test_foe_bar_does_not_replace_read_percent_during_same_choice():
    state = BattleState(SimpleNamespace(species={"liepard": {"name": "Liepard"}}), [], Lexicon({}))
    hud = {"foe.active": "liepard"}
    state.apply("command", hud | {"foe.hp": 5}, 1, foe_hp_exact=True)
    state.apply("command", hud | {"foe.hp": 10}, 2)
    state.apply("moves", hud | {"foe.hp": 9}, 3)
    assert state.visible_hp["foe"] == 5 and state.foe_hp_exact
    assert state.condition("foe", "liepard") == "5/100"
    assert not any(line.startswith("|-sethp|") for line in state.lines)

    state.apply("animation", {}, 4)
    state.apply("command", hud | {"foe.hp": 10}, 5)
    assert state.visible_hp["foe"] == 10 and not state.foe_hp_exact
    assert state.lines[-1] == "|-sethp|p2a: liepard|10/100"


def test_opening_sendout_registers_own_pokemon_before_the_hp_hud():
    team = [SimpleNamespace(species=sid, item=None, ability=None, nickname=None) for sid in ("sneasler", "lucario")]
    rules = SimpleNamespace(species={"sneasler": {"name": "Sneasler"}, "lucario": {"name": "Lucario"}})
    lexicon = Lexicon({"species": {"sneasler": ["オオニューラ"], "lucario": ["ルカリオ"]}})
    state = BattleState(rules, team, lexicon)
    state.apply("animation", {"message": "ゆ け っ / オ オ ニ ュ ー ラ /"}, 1)
    state.apply("animation", {"message": "オ オ ニ ュ ー ラ の\n攻 撃 か 下 が っ た /"}, 2)
    state.apply("animation", {"message": "ゆけっ！ ルカリオ！"}, 3)
    assert state.active["own"] == state.visible_active["own"] == "sneasler"
    assert state.visible_hp["own"] is None and not state.gaps
    assert state.lines == ["|switch|p1a: sneasler|Sneasler, L50|", "|-unboost|p1a: sneasler|atk|1"]


def test_confirmed_selection_supplies_the_lead_even_with_a_nickname():
    ids = ("lucario", "sneasler", "pawmot", "indeedee", "salamence", "basculegion")
    team = [SimpleNamespace(species=sid, item=None, ability=None, nickname=None) for sid in ids]
    rules = SimpleNamespace(species={sid: {"name": sid.title()} for sid in ids})
    state = BattleState(rules, team, Lexicon({}))
    state.apply("preview", {f"own_preview.{i}": sid for i, sid in enumerate(ids, 1)}, 1)
    state.apply("preview_done", {"pick.2": 1, "pick.3": 2, "pick.1": 3}, 2)
    assert state.picked[0] == "sneasler" and state.visible_active["own"] is None
    state.apply("animation", {"message": "ゆけっ！ とびまる！"}, 3)
    assert state.active["own"] == state.visible_active["own"] == "sneasler"
    assert state.visible_hp["own"] is None
    assert state.lines == ["|switch|p1a: sneasler|Sneasler, L50|"]

    state = BattleState(rules, team, Lexicon({}))
    state.apply("preview", {f"own_preview.{i}": sid for i, sid in enumerate(ids, 1)}, 1)
    state.apply("preview_done", {"pick.2": 1, "pick.3": 2, "pick.1": 3}, 2)
    state.apply("command", {"own.active": "lucario", "own.hp": [120, 120]}, 3)
    assert state.active["own"] == "lucario" and all("sneasler" not in line for line in state.lines)


def test_critical_caption_updates_live_move_and_export(tmp_path):
    session = Session(tmp_path)
    session.analysis.rules = SimpleNamespace(species={"lucario": {"name": "Lucario"},
                                                       "eelektross": {"name": "Eelektross"}},
                                             moves={"aurasphere": {"category": "Special", "target": "normal"}})
    session.analysis.lexicon = Lexicon({"species": {"lucario": ["ルカリオ"], "eelektross": ["シビルドン"]},
                                       "move": {"aurasphere": ["はどうだん"]}})
    image = np.zeros((600, 960, 3), dtype=np.uint8)
    image[456:476, 149:165] = 255
    reader = BattleMessages(session.analysis.lexicon, SimpleNamespace(read=lambda *a, **k: "急所に 当たった！"))
    visible, caption = reader.scan(image)
    assert visible and caption == "急所に 当たった！"

    def add(scene, **values):
        session.timestamp += .8
        session.add_record(scene, {key: {"value": value, "raw": str(value), "confidence": 1}
                                   for key, value in values.items()}, 1)

    try:
        session.new_match()
        add("command", **{"own.active": "lucario", "own.hp": [147, 147], "foe.active": "eelektross", "foe.hp": 100})
        add("animation", message="ルカリオの\nはどうだん！")
        add("animation", message=caption)
        add("animation", message="急 所 二 当 た っ た / ")
        add("command")
        add("animation", message=caption)
        timeline = session.status()["timeline"]
        move, = [event for event in timeline[1]["events"] if event["kind"] == "move"]
        assert move["move"]["id"] == "aurasphere" and move["critical"] and move["critical_observation"] == 3
        assert [event["kind"] for event in timeline[0]["events"]] == ["critical"]
        assert session.state.lines.count("|-crit|p2a: eelektross") == 1
        session.stop()
        text = (session.recordings.folder(session.match) / "battle-log.txt").read_text(encoding="utf-8")
        assert "はどうだん（急所）" in text
    finally:
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_move_outcome_captions_attach_to_the_last_move_and_export(tmp_path):
    session = Session(tmp_path)
    session.analysis.rules = SimpleNamespace(
        species={"lucario": {"name": "Lucario"}, "gholdengo": {"name": "Gholdengo"}},
        moves={"aurasphere": {"category": "Special", "target": "normal"},
               "tripleaxel": {"category": "Physical", "target": "normal", "multihit": 3}},
    )
    session.analysis.lexicon = Lexicon({
        "species": {"lucario": ["ルカリオ"], "gholdengo": ["サーフゴー"]},
        "move": {"aurasphere": ["はどうだん"], "tripleaxel": ["トリプルアクセル"]},
    })

    def observe(scene, **values):
        session.timestamp += 1.
        session.add_record(scene, {key: {"value": value, "raw": str(value), "confidence": 1}
                                   for key, value in values.items()}, 1)

    try:
        session.new_match()
        observe("command", **{"own.active": "lucario", "own.hp": [147, 147], "foe.active": "gholdengo", "foe.hp": 100})
        observe("animation", message="ルカリオの\nはどうだん！")
        observe("animation", message="相手の サーフゴーには\n効果が ないようだ…")
        observe("command")
        observe("animation", message="ルカリオの\nトリプルアクセル！")
        observe("animation", message="３回 当たった！")
        observe("animation", message="3 回 あ た っ た /")
        observe("command")
        observe("animation", message="ルカリオの\nトリプルアクセル！")
        observe("animation", message="相手の サーフゴーには\n当たらなかった！")
        observe("command")
        observe("animation", message="２回 当たった！")

        assert session.state.lines.count("|-hitcount|p2a: gholdengo|3") == 1
        assert session.state.event_labels[-1]["kind"] == "unknown"
        actions = {number: next(event for event in turn["events"] if event["kind"] == "move")
                   for number, turn in session.live_log.turns.items() if any(e["kind"] == "move" for e in turn["events"])}
        assert actions[1]["outcome"] == "immune"
        assert actions[2]["hit_count"] == 3 and "outcome" not in actions[2]
        assert actions[3]["outcome"] == "miss"
        session.stop()
        exported = (session.recordings.folder(session.match) / "battle-log.txt").read_text(encoding="utf-8")
        assert "はどうだん（無効）" in exported and "トリプルアクセル（3回命中）" in exported
        assert "トリプルアクセル（外れ）" in exported
    finally:
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_hp_with_changing_gauge_is_held_until_it_settles(tmp_path, monkeypatch):
    session = Session(tmp_path)
    session.analysis.rules = SimpleNamespace(species={"liepard": {"name": "Liepard"}})
    session.new_match()
    monkeypatch.setattr(session.vision, "locate", lambda frame: (frame, "command", 1.))
    monkeypatch.setattr(session.vision, "observe", lambda _scene, frame: {
        "foe.active": {"value": "liepard", "raw": "レパルダス", "confidence": 1},
        "foe.hp": {"value": 5, "raw": "5%", "confidence": 1, "gauge": int(frame[0, 0, 0])},
    })
    try:
        for i, gauge in enumerate((16, 16, 14, 12, 10, 10, 10)):
            session.process(i / 8, np.full((60, 96, 3), gauge, np.uint8), session.cancel)
        assert session.state.hp["foe"].get("liepard") is None
        session.process(7 / 8, np.full((60, 96, 3), 10, np.uint8), session.cancel)
        assert session.state.hp["foe"]["liepard"] == 5 and session.state.foe_hp_exact
    finally:
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_flash_and_fade_frames_do_not_mark_capture_loss(tmp_path, monkeypatch):
    session = Session(tmp_path)
    monkeypatch.setattr(session.vision.match_screens, "detect", lambda *args: None)
    monkeypatch.setattr(session.vision, "banners", lambda image: {})
    try:
        session.new_match()
        session.add_record("command", {}, 1)
        for start, level in ((1, 253), (2, 0)):
            image = np.full((180, 320, 3), level, dtype=np.uint8)
            for frame in range(3):
                session.process(start + frame / 8, image, session.cancel)
            assert session.ui_scene == "unknown" and not session.state.gaps
        assert not any(record["scene"] == "disconnect" for record in session.records)

        session.process(6, None, session.cancel)
        assert session.ui_scene == session.records[-1]["scene"] == "disconnect"
        assert list(session.state.gaps) == [f"capture:{session.records[-1]['id']}"]
    finally:
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_match_screen_labels_and_ratings_are_read_separately(monkeypatch):
    reader = MatchScreens(None)
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    fields = {(0.39, .035, .28, .135): "対戦 準備中"}
    monkeypatch.setattr(reader, "text", lambda img, rect: fields.get(tuple(rect), ""))
    assert reader.detect(image, 1, False, "preview") == "preview_done"
    fields.clear()
    fields[(.39, .34, .22, .31)] = "ＶＳ"
    for key, value in (("own.rating_before", "レート 1520.123"), ("foe.rating", "レート 1,618.002")):
        fields[tuple(reader.RATES[key])] = value
    assert reader.detect(image, 2, False, "preview_done") == "vs"
    assert reader.metadata("vs", image)["foe.rating"]["value"] == 1618.002
    fields.clear()
    fields[(.025, .44, .45, .39)] = "WIN"
    fields[(.525, .44, .45, .39)] = "LOSE"
    assert reader.detect(image, 3, True, "animation") == "result"
    assert reader.result(image)["value"] == "勝ち"
    fields[(.08, .87, .84, .115)] = "対戦をやめる　チームを編成する　対戦を続ける"
    fields[tuple(reader.CONTINUE["own.rank"])] = "順位 19,412位"
    fields[tuple(reader.CONTINUE["own.vp"])] = "0 VP"
    assert reader.detect(image, 4, True, "result") == "continue"
    assert reader.metadata("continue", image)["own.rank"]["value"] == 19412
    assert reader.metadata("continue", image)["own.vp"]["value"] == 0
    streak = (.40, .060, .19, .060)
    assert reader.continue_result(image)["value"] is None
    fields[streak] = "ー 6 連 勝 中 /"
    assert reader.continue_result(image)["value"] == "勝ち"


def test_outcome_caption_and_continue_save_results_with_evidence(tmp_path, monkeypatch):
    session = Session(tmp_path)
    image = np.full((600, 960, 3), 48, np.uint8)
    try:
        session.new_match()
        session.add_record("command", {}, 1)
        monkeypatch.setattr(session.vision.messages, "scan", lambda *a, **kw: (True, "しょうぶに 負けた！"))
        session.process(1, image, session.cancel)
        data = session.recordings.get(session.match)
        assert session.status()["result"] == "負け" and data["result"]["value"] == "loss"
        assert data["result"]["raw"] == "しょうぶに 負けた！" and data["result"]["evidence"] == "result.jpg"
        session.add_record("result", {"result": {"value": None, "raw": "しょうぶ", "confidence": 0}}, 1)
        assert session.recordings.get(session.match)["result"] == data["result"]
        assert session.recordings.battle_report(data)["result"] == data["result"]
        session.add_record("continue", {"result": {"value": "勝ち", "raw": "6連勝中", "confidence": .9}}, 1)
        assert session.state.result == "負け" and session.recordings.get(session.match)["result"]["value"] == "loss"

        session.new_match()
        session.add_record("command", {}, 1)
        session.add_record("continue", {"result": {"value": "勝ち", "raw": "6連勝中", "confidence": .9}}, 1)
        data = session.recordings.get(session.match)
        assert data["result"]["value"] == "win" and data["result"]["raw"] == "6連勝中"
        report = session.recordings.battle_report(data)
        assert report["result"] == data["result"] and "勝敗　勝ち" in session.recordings.log_files(report)["txt"].decode()
    finally:
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_pivot_choices_and_illusion_reveal_follow_the_observed_turn():
    selected = ("basculegion", "pawmot", "lucario")
    team_ids = (*selected, "indeedee", "sneasler", "salamence")
    team = [SimpleNamespace(species=sid, item="", ability="", nickname="") for sid in team_ids]
    species = {sid: {"name": sid.title()} for sid in (*team_ids, "kingambit")}
    species.update(zoroark={"name": "Zoroark", "baseSpecies": "Zoroark", "abilities": {"0": "Illusion"}},
                   zoroarkhisui={"name": "Zoroark-Hisui", "baseSpecies": "Zoroark", "abilities": {"0": "Illusion"}})
    rules = SimpleNamespace(species=species, moves={"flipturn": {"category": "Physical", "target": "normal",
                                                                "selfSwitch": True}})
    lexicon = Lexicon({
        "species": {"basculegion": ["イダイトウ"], "lucario": ["ルカリオ"], "zoroark": ["ゾロアーク"]},
        "move": {"flipturn": ["クイックターン"], "grassknot": ["くさむすび"]},
    })

    def begin(foe_form):
        state = BattleState(rules, team, lexicon)
        state.apply("preview", {**{f"own_preview.{i}": sid for i, sid in enumerate(team_ids, 1)},
                                "foe_preview.1": "kingambit", "foe_preview.2": "zoroarkhisui",
                                "foe_preview.3": foe_form}, 1)
        state.apply("preview", {"pick.1": 1, "pick.2": 2, "pick.3": 3}, 2)
        state.hp["foe"]["kingambit"] = 65
        state.apply("moves", {"own.active": "basculegion", "own.hp": [140, 150],
                              "foe.active": "kingambit", "foe.hp": 100}, 3)
        state.apply("animation", {"message": "イ タ イ ト ウ の\nク イ ッ ク タ ー ン /"}, 4, 4000)
        return state

    state = begin("salamence")
    state.apply("unknown", {}, 5, 5000)
    assert state.picked == list(selected)
    assert state.pivot_choices() == ["pawmot", "lucario"]
    state.apply("switch", {"bench.2.id": "pawmot", "bench.2.enabled": False}, 6, 6000)
    assert state.forced_switch() and state.turn == 1 and state.pivot_choices() == ["lucario"]
    state.apply("animation", {"message": "ゆ け っ / ル カ リ オ /"}, 7, 7000)
    assert not state.pivot_choices() and state.active["own"] == "lucario"
    caption = "相 手 の 一 、 ソ ロ ア ー ク の\nく さ む す ひ /"
    state.apply("animation", {"message": caption}, 8, 8000)
    assert state.lines[-4:] == ["|switch|p1a: lucario|Lucario, L50|",
                               "|replace|p2a: zoroarkhisui|Zoroark-Hisui, L50",
                               "|-end|p2a: zoroarkhisui|Illusion",
                               "|move|p2a: zoroarkhisui|grassknot|p1a: lucario"]
    assert state.hp["foe"]["kingambit"] == 65
    state.apply("animation", {"message": caption}, 9, 8500)
    assert state.lines.count("|move|p2a: zoroarkhisui|grassknot|p1a: lucario") == 1

    ambiguous = begin("zoroark")
    ambiguous.apply("animation", {"message": caption}, 5, 5000)
    assert ambiguous.active["foe"] == "kingambit"
    assert not any("grassknot" in line or line.startswith("|replace|") for line in ambiguous.lines)
    ambiguous.apply("animation", {"message": caption}, 6, 5500)
    assert list(ambiguous.gaps) == ["ocr:5"]


def test_battle_caption_rearms_only_after_the_display_clears():
    calls = []

    def read(roi, **_):
        calls.append(roi.shape)
        return "相手の カバルドンの" if roi.shape[1] >= 470 else "攻撃が ぐーんと 上がった！"

    reader = BattleMessages(Lexicon({}), SimpleNamespace(read=read))
    blank = np.zeros((600, 960, 3), dtype=np.uint8)
    caption = blank.copy()
    caption[459:478, 152:170] = 245
    caption[491:510, 152:170] = 245
    assert reader.scan(caption) == (True, "相手の カバルドンの\n攻撃が ぐーんと 上がった！")
    read_count = len(calls)
    assert reader.scan(caption) == (True, None)
    assert len(calls) == read_count
    assert reader.scan(blank) == (False, None)
    assert reader.scan(caption) == (True, None)
    assert reader.scan(blank) == reader.scan(blank) == (False, None)
    assert reader.scan(caption)[1]


def test_trainer_sendout_precedes_the_attack_and_unknown_switch_clears_target():
    species = {name: {"name": label} for name, label in (
        ("lucario", "Lucario"), ("meowscarada", "Meowscarada"), ("gholdengo", "Gholdengo")
    )}
    rules = SimpleNamespace(species=species, moves={"aurasphere": {"category": "Special", "target": "normal"}})
    lexicon = Lexicon({"species": {"lucario": ["ルカリオ"], "meowscarada": ["マスカーニャ"],
                                   "gholdengo": ["サーフゴー"]}, "move": {"aurasphere": ["はどうだん"]}})
    state = BattleState(rules, [], lexicon)
    state.apply("preview", {"foe_preview.1": "meowscarada", "foe_preview.2": "gholdengo"}, 1)
    state.apply("command", {"own.active": "lucario", "own.hp": [147, 147],
                            "foe.active": "meowscarada", "foe.hp": 100}, 2)

    reader = BattleMessages(lexicon, SimpleNamespace(read=lambda image, **_: (
        "D は" if not image[0, 0, 0] else "サ ー フ コ ー を 繰 り 出 し た /"
    )))
    message = reader.read([np.zeros((22, 100, 3), np.uint8), np.ones((22, 100, 3), np.uint8)])
    state.apply("animation", {"message": message}, 3, 1000)
    state.apply("animation", {"message": "ルカリオの\nはどうだん！"}, 4, 2000)
    assert state.lines[-2:] == ["|switch|p2a: gholdengo|Gholdengo, L50|",
                                "|move|p1a: lucario|aurasphere|p2a: gholdengo"]

    state.apply("animation", {"message": "Dは\nポケモンを繰り出した！"}, 5, 3000)
    state.apply("animation", {"message": "ルカリオの\nはどうだん！"}, 6, 4000)
    assert state.lines[-1] == "|move|p1a: lucario|aurasphere|"
    assert "target:6" in state.gaps
    assert state.event_labels[-2]["kind"] == "unknown" and "ocr:5" in state.gaps
    state.apply("command", {"foe.active": "meowscarada", "foe.hp": 100}, 7, 5000)
    assert not state.foe_switch_pending and state.active["foe"] == "meowscarada"


def test_yellow_caption_is_only_accepted_as_critical():
    text = "急所に 当たった！"
    reader = BattleMessages(Lexicon({}), SimpleNamespace(read=lambda *args, **kwargs: text))
    image = np.full((600, 960, 3), 48, np.uint8)
    cv2.putText(image, "CRITICAL!", (153, 475), cv2.FONT_HERSHEY_SIMPLEX, .65, (32, 225, 245), 1)
    captured = reader.capture(image, isolate=True)
    assert captured.highlight is not None and not captured.rows
    assert reader.read_capture(image, captured, isolated=True) == text
    text = "まったく別の文字"
    assert reader.read_capture(image, captured, isolated=True) is None


@pytest.mark.parametrize("failed_image", [None, "event-2.jpg", "event-2-move.jpg"])
def test_move_actor_can_be_recovered_from_another_frame_of_the_same_caption(tmp_path, monkeypatch, failed_image):
    session = Session(tmp_path)
    session.analysis.rules = SimpleNamespace(
        species={"pawmot": {"name": "Pawmot"}, "meowscarada": {"name": "Meowscarada"}},
        moves={"revivalblessing": {"category": "Status"}, "aurasphere": {"category": "Special"}},
    )
    session.analysis.lexicon = session.vision.lexicon = Lexicon({
        "species": {"pawmot": ["パーモット"], "meowscarada": ["マスカーニャ"]},
        "move": {"revivalblessing": ["さいきのいのり"], "aurasphere": ["はどうだん"]},
    })
    session.vision.fallback_hud["own.hp"] = {}
    session.new_match()
    subtitles = SubtitleStream(session.vision)
    calls = []
    resolve = BattleState.resolve_move

    def count_moves(state, texts):
        calls.append(texts)
        return resolve(state, texts)

    monkeypatch.setattr(BattleState, "resolve_move", count_moves)
    if failed_image:
        save_image = session.recordings.save_image

        def fail_one_image(match, name, picture):
            if name == failed_image:
                raise OSError("image unavailable")
            return save_image(match, name, picture)

        monkeypatch.setattr(session.recordings, "save_image", fail_one_image)
    monkeypatch.setattr(subtitles.ocr, "read", lambda *args, **kwargs: "")
    monkeypatch.setattr(BattleMessages, "read_capture", lambda _reader, image, *_args, **_kwargs: {
        16: "八一モットの\nさいきのいのり！",
        32: "パーモットの\nさいきのいのり！",
        64: "パーモットの\nはどうだん！",
    }[int(image[0, 0, 0])])
    try:
        session.add_record("command", {
            key: {"value": value, "raw": str(value), "confidence": 1}
            for key, value in {"own.active": "pawmot", "own.hp": [147, 147],
                               "foe.active": "meowscarada", "foe.hp": 100}.items()
        }, 1)
        for timestamp, marker in ((1., 16), (1.4, 32), (1.6, 64), (1.8, 64)):
            frame = np.full((600, 960, 3), 48, np.uint8)
            frame[:8, :8] = marker
            cv2.putText(frame, "ACTOR", (153, 475), cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1)
            subtitles.offer(timestamp, frame)
        subtitles.wait(1.8)
        session.apply_subtitles(subtitles, 1.8)
        assert session.state.lines[-1] == "|move|p1a: pawmot|revivalblessing|"
        moves = [row for row in session.records if any(line.startswith("|move|") for line in row.get("protocol", []))]
        assert len(moves) == 1 and moves[0]["video_ms"] == 1400
        assert moves[0]["fields"]["message"]["raw"] == "パーモットの\nさいきのいのり！"
        event = next(e for e in session.live_log.turns[1]["events"] if e["kind"] == "move")
        action = event["action"]
        assert action["pokemon"] == "pawmot" and action["target_type"] == "bench" and not action["missing"]
        for (field, ms, marker) in (("move_frame", 1000, 16), ("actor_frame", 1400, 32)):
            reading = event["readings"][action[field]]
            expected = "event-2-move.jpg" if field == "move_frame" else "event-2.jpg"
            if failed_image == expected:
                assert reading["video_ms"] == ms and not reading.get("evidence")
                continue
            picture = session.recordings.image(session.match, reading["evidence"])
            image = cv2.imdecode(np.frombuffer(picture, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert reading["video_ms"] == ms and abs(int(image[2, 2, 0]) - marker) < 5
        snapshot = session.state.snapshot()
        assert snapshot.lines == session.state.lines and snapshot.rules is session.state.rules
        snapshot.pending_revival.clear()
        assert session.state.pending_revival == {"own"} and len(calls) == 1
        data = session.recordings.get(session.match)
        assert set(data.get("image_errors", {})) == ({failed_image} if failed_image else set())
        assert bool(session.status()["missing_images"]) == bool(failed_image)
        archive = session.recordings.battle_report(data)
        replayed = next(e for t in archive["turns"] for e in t["events"] if e["kind"] == "move")
        assert replayed["action"] == action and replayed["readings"] == event["readings"]
        assert bool(replayed.get("evidence")) == (failed_image != "event-2.jpg")
        assert len(calls) == 2
    finally:
        subtitles.close()
        subtitles.thread.join()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_failed_log_write_leaves_the_committed_battle_and_corrections_intact(tmp_path, monkeypatch):
    session = Session(tmp_path)
    session.analysis.rules = SimpleNamespace(species={}, moves={})
    session.new_match()

    def fail(_record):
        raise OSError("disk full")

    try:
        session.add_record("command", {}, 1)
        session.add_record("animation", {"message": {"value": "判読不能", "raw": "判読不能"}}, 1)
        before = session.state.snapshot()
        with monkeypatch.context() as patch:
            patch.setattr(session, "log", fail)
            with pytest.raises(OSError):
                session.correction(2, "message", "訂正")
            with pytest.raises(OSError):
                session.resolve_gap("ocr:2")
            with pytest.raises(OSError):
                session.add_record("command", {}, 1)
            assert not session.corrections and not session.gap_resolutions
            assert len(session.records) == 2 and session.state.turn == before.turn
            assert session.state.lines == before.lines and session.state.gaps == before.gaps
            assert 2 not in session.live_log.turns

        path = tmp_path / "logs" / f"{session.match}.jsonl"
        with path.open("ab") as log:
            log.write(b'{"text":"' + "技".encode("utf-8")[:1])
        session.add_record("command", {}, 1)
        rows = session.recordings.observations(session.match)
        assert [r.get("id") for r in rows] == [1, 2, None, 3]
        report = session.recordings.battle_report(session.recordings.get(session.match))
        assert report["unreadable_observation_rows"] == 1 and report["turns"][-1]["turn"] == 2

        worker = session.subtitles = SubtitleStream(session.vision)
        monkeypatch.setattr(session, "log", fail)
        session.stop()
        status = session.status()
        assert status["scene"] == "disconnect" and "保存できませんでした" in status["source_message"]
        assert not worker.thread.is_alive()
    finally:
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_browser_subtitle_survives_dropped_frame_and_precedes_next_choice(tmp_path, monkeypatch):
    session = Session(tmp_path)
    session.analysis.rules = SimpleNamespace(species={"lucario": {"name": "Lucario"},
                                                       "eelektross": {"name": "Eelektross"}},
                                             moves={"aurasphere": {"category": "Special", "target": "normal"}})
    session.analysis.lexicon = session.vision.lexicon = Lexicon({
        "species": {"lucario": ["ルカリオ"], "eelektross": ["シビルドン"]},
        "move": {"aurasphere": ["はどうだん"]},
    })
    session.vision.fallback_hud["own.hp"] = {}
    entered, release = Event(), Event()
    seen = []

    def scene(image):
        return ("command", 1) if image[0, 0, 0] == 80 else ("unknown", 0)

    def locate(image):
        code = int(image[0, 0, 0])
        seen.append(code)
        if code == 16:
            entered.set()
            assert release.wait(3)
        return image, *scene(image)

    def frame(code, subtitle=""):
        image = np.full((600, 960, 3), 48, dtype=np.uint8)
        image[:8, :8] = code
        if subtitle:
            cv2.putText(image, subtitle, (153, 475), cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1)
        return image

    def read(_reader, image, _captured, **_):
        return {120: "急所に 当たった！", 200: "しょうぶに 勝った！"}[int(image[0, 0, 0])]

    monkeypatch.setattr(session.vision, "scene", scene)
    monkeypatch.setattr(session.vision, "locate", locate)
    monkeypatch.setattr(session.vision, "observe", lambda *args, **kwargs: {})
    monkeypatch.setattr(session.vision, "banners", lambda *args: {})
    monkeypatch.setattr(session.vision.match_screens, "detect", lambda *args: None)
    monkeypatch.setattr(BattleMessages, "read_capture", read)
    browser = BrowserFrames()
    session.start(("browser", browser), "fixture")
    try:
        with session.lock:
            session.add_record("command", {
                key: {"value": value, "raw": str(value), "confidence": 1}
                for key, value in {"own.active": "lucario", "own.hp": [147, 147],
                                   "foe.active": "eelektross", "foe.hp": 100}.items()
            }, 1)
            session.add_record("animation", {
                "message": {"value": "ルカリオの\nはどうだん！", "raw": "はどうだん！", "confidence": 1},
            }, 1)
        session.browser_frame(browser.token, frame(16))
        assert entered.wait(3)
        session.browser_frame(browser.token, frame(120, "CRITICAL!"))
        for code in (48, 48, 48, 80, 80):
            session.browser_frame(browser.token, frame(code))
        release.set()
        deadline = monotonic() + 3
        while monotonic() < deadline:
            with session.lock:
                if session.state.turn == 2:
                    break
            sleep(.01)
        with session.lock:
            assert session.state.turn == 2 and 120 not in seen
            critical = next(r for r in session.records if r["fields"].get("message", {}).get("raw") == "急所に 当たった！")
            assert critical["turn"] == 1 and critical["protocol"] == ["|-crit|p2a: eelektross"]
        saved = cv2.imread(str(session.recordings.folder(session.match) / f"event-{critical['id']}.jpg"))
        assert saved is not None and abs(int(saved[2, 2, 0]) - 120) < 5

        session.browser_frame(browser.token, frame(200, "VICTORY!"))
        session.stop(browser.token)
        data = session.recordings.get(session.match)
        assert data["result"]["value"] == "win" and data["result"]["evidence"] == "result.jpg"
    finally:
        release.set()
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_one_caption_records_each_boost_stage_and_target():
    species = {"primarina": {"name": "Primarina"}, "hippowdon": {"name": "Hippowdon"}}
    lexicon = Lexicon({"species": {"primarina": ["アシレーヌ"], "hippowdon": ["カバルドン"]}})
    state = BattleState(SimpleNamespace(species=species), [], lexicon)
    state.apply("moves", {"own.active": "primarina", "own.hp": [176, 187],
                          "foe.active": "hippowdon", "foe.hp": 100}, 1)
    state.apply("animation", {"message": "アシレーヌの\n特攻・特防が上かった /"}, 2)
    assert state.lines[-2:] == ["|-boost|p1a: primarina|spa|1", "|-boost|p1a: primarina|spd|1"]
    assert [change["stages"] for change in state.event_labels[-1]["changes"]] == [1, 1]

    state.apply("animation", {"message": "相手のカバルドンの 攻撃がぐーんと上がった！"}, 3)
    assert state.lines[-1] == "|-boost|p2a: hippowdon|atk|2"
    state.apply("animation", {"message": "相手のカバルドンの 防御ががくっと下がった！"}, 4)
    assert state.lines[-1] == "|-unboost|p2a: hippowdon|def|2"
    state.apply("animation", {"message": "相手のカバルドンの 素早さがぐぐーんと上がった！"}, 5)
    assert state.event_labels[-1]["kind"] == "unknown" and "ocr:5" in state.gaps

    before = state.lines.copy()
    state.apply("animation", {"message": "そーーぶの\n特攻・特防が上かった /"}, 6)
    assert state.lines == before and "ocr:6" in state.gaps


def test_intimidate_caption_without_opponent_prefix_keeps_the_same_target():
    rules = SimpleNamespace(species={"salamence": {"name": "Salamence"}, "meowscarada": {"name": "Meowscarada"}})
    lexicon = Lexicon({"species": {"salamence": ["ボーマンダ"], "meowscarada": ["マスカーニャ"]}})
    state = BattleState(rules, [], lexicon)
    state.apply("command", {"own.active": "salamence", "own.hp": [170, 170],
                            "foe.active": "meowscarada", "foe.hp": 100}, 1)
    state.apply("animation", {"message": "相 手 の マ ス カ ー ニ ヤ の\n攻 撃 か 下 か っ た /"}, 2, 110625)
    state.apply("animation", {"message": "マ ス カ ー\r\nニ ヤ の\n攻 撃 か 下 か っ た /"}, 3, 111256)
    assert [line for line in state.lines if line.startswith("|-unboost|")] == ["|-unboost|p2a: meowscarada|atk|1"]
    assert not state.gaps


@pytest.mark.parametrize("seen_in_party", [False, True])
def test_revival_blessing_restores_both_names_of_a_fainted_mega(seen_in_party):
    species = {"pawmot": {"name": "Pawmot"}, "salamence": {"name": "Salamence"},
               "salamencemega": {"name": "Salamence-Mega", "baseSpecies": "Salamence", "isMega": True}}
    team = [SimpleNamespace(species=sid, item=None, ability=None, nickname=None) for sid in ("pawmot", "salamence")]
    state = BattleState(SimpleNamespace(species=species, moves={"revivalblessing": {"category": "Status"}}), team,
                        Lexicon({"species": {"pawmot": ["パーモット"], "salamence": ["ボーマンダ"]},
                                 "move": {"revivalblessing": ["さいきのいのり"]}}))
    state.apply("command", {"own.active": "salamencemega", "own.hp": [0, 171]}, 1)
    state.apply("forced", {"bench.3.id": "salamence", "bench.3.hp": [0, 171]}, 1)
    state.apply("command", {"own.active": "pawmot", "own.hp": [147, 147]}, 2)
    state.apply("animation", {"message": "パーモットの さいきのいのり！"}, 3)
    assert state.fainted["own"] == {"salamence"}
    assert state.lines.count("|faint|p1a: salamence") == 1
    if seen_in_party:
        state.apply("forced", {"bench.3.id": "salamence", "bench.3.hp": [85, 171]}, 4)
    else:
        state.apply("animation", {"message": "ボーマンダは 復活して 戦えるようになった！"}, 4)
    assert state.hp["own"]["salamencemega"] == [85, 171] and not state.fainted["own"]
    assert state.lines[-1] == "|-heal|p1: salamence|85/171|[from] move: Revival Blessing"
    state.apply("animation", {"message": "ゆけっ！ ボーマンダ！"}, 5)
    assert state.visible_active["own"] == "salamencemega"


def test_intimidate_before_hud_and_faint_then_opponent_replacement():
    species = {name: {"name": name.title()} for name in ("salamence", "primarina", "pawmot")}
    lexicon = Lexicon({
        "species": {"salamence": ["ボーマンダ"], "primarina": ["アシレーヌ"], "pawmot": ["パーモット"]},
        "move": {"doubleshock": ["でんこうそうげき"]},
    })
    state = BattleState(SimpleNamespace(species=species), [], lexicon)
    state.apply("preview", {"foe_preview.1": "primarina", "foe_preview.2": "pawmot"}, 1, 100)
    for index, line in enumerate((
        "相手の アシレーヌの\n攻 撃 か\n下 か っ た /",
        "相手の アシレーヌの\n攻 か 下 か っ た /",
        "相手の アシレーヌの\n攻 撃 が 下 が っ た /",
        "相手の アシレーヌの\n攻 か 下 か っ た /",
    ), 2):
        state.apply("animation", {"message": line}, index, 1000 + 400 * (index - 2))
    assert state.lines == ["|switch|p2a: primarina|Primarina, L50|", "|-unboost|p2a: primarina|atk|1"]
    assert not state.gaps and len(state.event_labels) == 1
    assert state.visible_active["foe"] == "primarina" and state.visible_hp["foe"] is None

    active = {"own.active": "salamence", "own.hp": [171, 171], "foe.active": "primarina", "foe.hp": 100}
    state.apply("command", active, 6, 3000)
    assert state.lines[-1] == "|-sethp|p2a: primarina|100/100"
    state.apply("animation", {"message": "相手のアシレーヌは たおれた！"}, 7, 4000)
    state.apply("unknown", active, 8, 4400)
    state.apply("animation", {"message": "相手のアシレーヌは・たあれた /"}, 9, 5000)
    assert state.visible_hp["foe"] == 0 and state.condition("foe", "primarina") == "0 fnt"
    assert state.lines.count("|faint|p2a: primarina") == 1
    assert [event["kind"] for event in state.event_labels] == ["unboost", "faint"]

    for index, text in enumerate((
        "相手の バーモットの\nてんこうそうけき /",
        "相手の 一バモットの\nノ でんこうそうけき /",
    ), 10):
        state.apply("animation", {"message": text}, index, 6000 + 400 * (index - 10))
    assert state.lines[-2:] == ["|switch|p2a: pawmot|Pawmot, L50|",
                               "|move|p2a: pawmot|doubleshock|p1a: salamence"]
    assert state.visible_active["foe"] == "pawmot" and state.visible_hp["foe"] is None
    assert not state.gaps


def test_move_button_and_low_hp_readings():
    on = np.full((20, 36, 3), (210, 114, 115), dtype=np.uint8)
    image = np.full((40, 100, 3), 45, dtype=np.uint8)
    image[:20, :36] = on
    image[:20, 14:36] = (30, 30, 235)
    fields = {
        "move.1.enabled": {"rect": [0, 0, .36, .5], "type": "flag", "samples": {"on": png_reference(on)}},
        "move.1.pp": {"rect": [.45, 0, .3, 1], "type": "pp"},
        "own.hp": {"rect": [.75, 0, .25, 1], "type": "hp"},
    }

    def read(roi, *, numeric, style, **_):
        if roi.shape[1] == 25 and roi.shape[0] == 40:
            return {"raw": "1 /t47", "light": "1 /f47"}.get(style, "")
        return "0" if roi.shape[0] < 25 else ""

    vision = Vision({"fields": {"moves": fields}, "icons": {}, "scenes": {}},
                    Lexicon({}), SimpleNamespace(read=read))
    assert vision.field("moves", "move.1.enabled", fields["move.1.enabled"], image)[0] is True
    values = vision.observe("moves", image)
    assert values["own.hp"]["value"] == [1, 147]
    assert values["move.1.enabled"]["value"] is False
    image[:20, :36] = 97
    assert vision.observe("moves", image)["move.1.enabled"]["value"] is None


def test_preview_catalog_identifies_new_species_and_rejects_empty_card(tmp_path):
    templates = {}
    for i, (name, color) in enumerate((("first", (30, 210, 180)), ("second", (194, 160, 249)),
                                       ("third", (252, 240, 30)))):
        tile = np.zeros((120, 120, 4), dtype=np.uint8)
        cv2.ellipse(tile, (60, 53), (35 - i * 4, 47 - i * 3), 0, 0, 360, (*color, 255), -1)
        cv2.rectangle(tile, (45 + i * 8, 24), (60 + i * 8, 41), (24, 20, 19, 255), -1)
        assert cv2.imwrite(str(tmp_path / f"{name}.png"), tile)
        templates[name] = tile
    shiny_dir = tmp_path / "shiny"
    shiny_dir.mkdir()
    shiny = templates["first"].copy()
    shiny[np.all(shiny == (30, 210, 180, 255), axis=2)] = (38, 203, 188, 255)
    assert cv2.imwrite(str(shiny_dir / "first.png"), shiny)
    catalog = PreviewIcons(tmp_path, {name: {"id": name} for name in templates}, shiny_directory=shiny_dir)
    assert catalog.names == ["first", "second", "third"] and catalog.shiny_names == {"first"}
    frame = np.full((150, 300, 3), (70, 14, 160), dtype=np.uint8)
    boxes = {}
    for key, center, sprite in (("one", 40, templates["second"]), ("two", 112, templates["first"]),
                                ("shiny", 184, shiny), ("empty", 256, None)):
        boxes[key] = [(center - 35) / 300, (75 - 24.5) / 150, 70 / 300, 49 / 150]
        if sprite is not None:
            scaled = cv2.resize(sprite, (52, 52), interpolation=cv2.INTER_AREA)
            part = frame[49:101, center - 26:center + 26]
            alpha = scaled[:, :, 3:4] / 255
            part[:] = scaled[:, :, :3] * alpha + part * (1 - alpha)
    assert {key: value[0] for key, value in catalog.match(frame, boxes).items()} == {
        "one": "second", "two": "first", "shiny": "first", "empty": None,
    }


def test_preview_crop_recovers_when_white_tab_margins_appear_or_disappear():
    inner = np.full((300, 480, 3), (48, 22, 70), dtype=np.uint8)
    cv2.rectangle(inner, (142, 70), (259, 103), (32, 140, 240), -1)
    cv2.putText(inner, "Preview", (145, 96), cv2.FONT_HERSHEY_SIMPLEX, .85, (235, 240, 240), 2)
    anchor = [140 / 480, 70 / 300, 120 / 480, 36 / 300]
    profile = {
        "viewport": [0, 0, 1, 1], "game_aspect": 1.6,
        "scenes": {"preview": [{"rect": anchor, "image": png_reference(inner[70:106, 140:260])}]},
        "fields": {}, "icons": {},
    }
    vision = Vision(profile, Lexicon({}), None)
    shared = cv2.copyMakeBorder(inner, 0, 7, 106, 104, cv2.BORDER_CONSTANT, value=(247, 247, 247))
    for frame in (inner, shared, inner):
        located, scene, _ = vision.locate(frame)
        assert scene == "preview"
        assert np.array_equal(located, inner)
    moving = np.full_like(inner, (90, 45, 16))
    cv2.circle(moving, (335, 177), 53, (130, 210, 252), -1)
    shared = cv2.copyMakeBorder(moving, 0, 7, 106, 104, cv2.BORDER_CONSTANT, value=(247, 247, 247))
    located, scene, _ = vision.locate(shared)
    assert scene == "unknown"
    assert np.array_equal(located, moving)


def test_battle_portrait_can_be_shown_before_hp_is_verified(tmp_path):
    species = {"examplemega": {"id": "examplemega", "name": "Example-Mega", "isMega": True,
                               "baseSpecies": "Example", "battleOnly": True},
               "example": {"id": "example", "name": "Example"}}
    tile = np.zeros((52, 52, 4), dtype=np.uint8)
    tile[7:44, 12:41] = (243, 204, 38, 255)
    cv2.circle(tile, (28, 18), 6, (11, 43, 70, 255), -1)
    assert cv2.imwrite(str(tmp_path / "examplemega.png"), tile)
    base = np.zeros_like(tile)
    base[9:36, 7:38] = (10, 69, 220, 255)
    assert cv2.imwrite(str(tmp_path / "example.png"), base)
    assert PreviewIcons(tmp_path, species).names == ["example"]
    catalog = PreviewIcons(tmp_path, species, include_battle=True)
    frame = np.full((120, 260, 3), 66, dtype=np.uint8)
    part = frame[34:86, 54:106]
    np.copyto(part, tile[:, :, :3], where=tile[:, :, 3:4] == 255)
    part = frame[34:86, 154:206]
    np.copyto(part, base[:, :, :3], where=base[:, :, 3:4] == 255)
    frame[10:18, 140:200] = (22, 190, 32)
    rect = [54 / 260, 35.5 / 120, 52 / 260, 49 / 120]
    foe_rect = [154 / 260, 35.5 / 120, 52 / 260, 49 / 120]
    profile = {"scenes": {}, "icons": {}, "fields": {"moves": {
        "own.active": {"type": "species", "rect": rect, "catalog_rect": rect,
                       "icons": True, "icon_set": "hud"},
        "foe.active": {"type": "species", "rect": foe_rect, "icons": True, "icon_set": "hud"},
        "foe.hp": {"type": "bar", "rect": [140 / 260, 10 / 120, 100 / 260, 8 / 120]},
    }}}
    lexicon = Lexicon({})
    vision = Vision(profile, lexicon, None, battle_icons=catalog)
    values = vision.observe("moves", frame)
    assert values["own.active"]["value"] == "examplemega"
    state = BattleState(SimpleNamespace(species=species), [], lexicon)
    state.apply("moves", {"own.active": "examplemega"}, 1)
    assert state.visible_active["own"] == "examplemega"
    assert state.active["own"] is None and "own" not in state.confirmed_hud
    state.apply("moves", {"own.active": "examplemega", "own.hp": [80, 120]}, 2)
    assert state.active["own"] == "examplemega" and "own" in state.confirmed_hud
    assert state.visible_hp["own"] == [80, 120]
    lines = state.lines[:]
    state.apply("unknown", {"own.active": "example"}, 3)
    assert state.visible_active["own"] == "example"
    assert state.visible_hp["own"] is None
    assert state.active["own"] == "examplemega" and "own" not in state.confirmed_hud
    assert state.lines == lines

    values = vision.observe("unknown", frame)
    assert values["own.active"]["value"] == "examplemega"
    assert values["foe.active"]["value"] == "example"
    assert values["foe.hp"]["value"] == 60
    state.apply("unknown", {key: item["value"] for key, item in values.items()}, 4)
    assert state.visible_active == {"own": "examplemega", "foe": "example"}
    assert state.visible_hp == {"own": None, "foe": 60}
    assert state.active["foe"] is None and state.lines == lines
    assert state.candidates()[0] == []
    frame[34:86, 154:206] = 66
    assert vision.observe("unknown", frame) == {}


def test_browser_frame_and_calibration(tmp_path):
    session = Session(tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.session = session
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"

        def post(path, body, kind="application/json", headers=None):
            encoded = json.dumps(body).encode() if kind == "application/json" else body
            request = Request(origin + path, data=encoded, headers={
                "Origin": origin, "Content-Type": kind, **(headers or {}),
            })
            with urlopen(request) as response:
                return json.load(response)

        def state_when(predicate):
            deadline = monotonic() + 3
            while monotonic() < deadline:
                with urlopen(origin + "/api/state") as response:
                    state = json.load(response)
                if predicate(state):
                    return state
                sleep(.025)
            raise AssertionError(state)

        try:
            token = post("/api/start", {"mode": "browser", "version": "fixture"})["capture"]
            image = np.full((90, 160, 3), (50, 170, 210), dtype=np.uint8)
            image[4:24, 4:34] = (220, 20, 120)
            frame = cv2.imencode(".jpg", image)[1].tobytes()
            headers = {"X-Champions-Capture": token}
            with pytest.raises(HTTPError, match="400"):
                post("/api/browser-frame", frame, "image/jpeg", {"X-Champions-Capture": "old"})
            post("/api/browser-frame", frame, "image/jpeg", headers)
            state_when(lambda state: state["frame"] is not None)
            frozen = post("/api/freeze", {})["frame"]
            post("/api/calibrate", {
                "mode": "anchor", "scene": "preview", "frame": frozen,
                "rect": [.025, .0444, .1875, .2222],
            })
            for _ in range(3):
                post("/api/browser-frame", frame, "image/jpeg", headers)
                sleep(.08)
            state = state_when(lambda state: bool(state["recent"]))
            assert state["scene"] == "preview" and state["ranking"] == []
            assert state["profile"]["scenes"] == ["preview"]
            post("/api/stop", {"capture": token})
            assert not state_when(lambda state: not state["running"])["ranking"]
            log = next((tmp_path / "logs").glob("*.jsonl"))
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            assert rows[0]["game_version"] == "fixture"

            clip = tmp_path / "fixture.mp4"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 8, (160, 90))
            assert writer.isOpened()
            for _ in range(10):
                writer.write(image)
            writer.release()
            uploaded = post("/api/upload?type=mp4", clip.read_bytes(), "video/mp4")["file"]
            post("/api/start", {"mode": "replay", "file": uploaded, "version": "fixture"})
            assert state_when(lambda state: state["scene"] == "preview" and state["recent"])["mode"] == "replay"
            post("/api/pause", {})
            assert state_when(lambda state: state["paused"])["frame"]
        finally:
            session.stop()
            session.ocr.close()
            session.worker_pool.shutdown(cancel_futures=True)
            server.shutdown()
            thread.join()


def test_recording_keeps_actual_choice_separate_from_observed_execution(tmp_path):
    session = Session(tmp_path)
    species = {key: {"name": key} for key in ("first", "bench", "other", "foe")}
    team = [SimpleNamespace(species=key, item=None, ability=None, nickname=key, moves=["tackle", "protect"])
            for key in ("first", "bench", "other")]
    session.analysis.rules = SimpleNamespace(species=species, items={}, learnset=lambda _: ["tackle", "protect"])
    session.analysis.lexicon = Lexicon({"species": {"first": ["先発"]},
                                       "move": {"tackle": ["たいあたり"], "protect": ["まもる"]}})
    session.selected_party = "fixture"
    session.parties["fixture"] = Party("fixture", "Fixture", "registered paste", team)
    session.new_match()
    session.frame_jpg = cv2.imencode(".jpg", np.zeros((30, 60, 3), dtype=np.uint8))[1].tobytes()

    def add(scene, **fields):
        session.timestamp += .25
        session.add_record(scene, {key: {"value": value, "confidence": 1, "raw": ""}
                                   for key, value in fields.items()}, 1)

    try:
        hud = {"own.active": "first", "own.hp": [80, 100], "foe.active": "foe", "foe.hp": 70}
        add("command", **hud)
        add("moves", **hud, **{"move.1.id": "tackle", "move.1.enabled": True})
        add("animation", message="先発の たいあたり！")
        add("animation", message="先発は たおれた！")
        add("disconnect")
        add("forced", **{"bench.2.id": "bench", "bench.2.enabled": True})
        add("result", result="You win!")
        identifier = session.match
        data = session.get_recordings(identifier)
        assert data["party"]["paste"] == "registered paste"
        normal, forced = data["decisions"]
        assert (normal["phase"], forced["phase"], normal["turn"], forced["turn"]) == ("turn", "forced", 1, 1)
        assert normal["evidence"] == "decision-1.jpg" and normal["observation"] == 2
        assert normal["actions"][0]["key"] == "move:tackle" and not normal["actions_complete"]
        assert normal["actual_action"] is None and forced["actual_action"] is None
        assert normal["executed"][0]["key"] == "move:tackle"
        assert normal["executed"][0]["source"] == "inferred"
        assert data["result"]["value"] == "win" and data["result"]["source"] == "screen"
        folder = session.recordings.folder(identifier)
        saved_log = json.loads((folder / "battle-log.json").read_text(encoding="utf-8"))
        assert saved_log["result"]["value"] == "win"
        session.correction(3, "message", "先発の まもる！")
        saved_log = json.loads((folder / "battle-log.json").read_text(encoding="utf-8"))
        events = saved_log["turns"][0]["events"]
        assert [event["move"]["id"] for event in events if event["kind"] == "move"] == ["protect"]
        assert {"switch", "hp", "faint", "capture_gap"} <= {event["kind"] for event in events}
        assert any(event.get("hp") == {"percent": 70} and event["source"] == "estimated" for event in events)
        assert "HP 約70%" in (folder / "battle-log.txt").read_text(encoding="utf-8")
        choice = {"id": identifier, "action": "choice", "decision": 1, "value": "move:protect"}
        session.edit_recording(choice)
        session.edit_recording(choice)
        session.edit_recording({"id": identifier, "action": "result", "value": "draw", "capture": True})
    finally:
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)

    reopened = Session(tmp_path)
    try:
        data = reopened.get_recordings(identifier)
        assert len(data["edits"]) == 2 and data["result"]["source"] == "manual"
        assert data["observed_result"]["value"] == "win" and data["result"]["value"] == "draw"
        assert data["decisions"][0]["actual_action"]["action"]["key"] == "move:protect"
        assert data["decisions"][1]["actual_action"] is None
        with ZipFile(BytesIO(reopened.recording_attachment(identifier))) as exported:
            assert {"match.json", "observations.jsonl", "battle-log.json", "battle-log.txt",
                    "evidence/decision-1.jpg", "evidence/result.jpg",
                    "evidence/manual-result.jpg"} <= set(exported.namelist())
            assert all(name.endswith((".json", ".jsonl", ".jpg", ".txt")) for name in exported.namelist())
            saved_log = json.loads(exported.read("battle-log.json"))
            assert saved_log["result"]["value"] == "draw"
            assert saved_log["turns"][0]["confirmed_choices"][0]["action"]["key"] == "move:protect"
            observations = [json.loads(line) for line in exported.read("observations.jsonl").splitlines()]
            assert observations[1]["fields"]["own.hp"]["source"] == "screen"
            assert observations[2]["protocol"][0].startswith("|move|p1a: first|")
        with pytest.raises(ValueError):
            reopened.recording_attachment(identifier, "../match.json")
    finally:
        reopened.ocr.close()
        reopened.worker_pool.shutdown(cancel_futures=True)


def test_confirmed_picks_animation_hp_and_ratings_survive_export(tmp_path):
    session = Session(tmp_path)
    ids = ("lucario", "backup", "third", "fourth", "fifth", "sixth")
    foes = ("opponent", "foetwo", "foethree", "foefour", "foefive", "foesix")
    team = [SimpleNamespace(species=sid, item=None, ability=None, nickname=None, moves=["vacuumwave"])
            for sid in ids]
    session.analysis.rules = SimpleNamespace(
        species={**{sid: {"name": sid} for sid in (*ids, *foes)},
                 "opponentmega": {"name": "Opponent-Mega", "baseSpecies": "opponent", "isMega": True},
                 "lucariomega": {"name": "Lucario-Mega", "baseSpecies": "lucario", "isMega": True}},
        items={}, moves={"vacuumwave": {"pp": 20, "target": "normal"}, "tackle": {"pp": 35, "target": "normal"}},
    )
    session.analysis.lexicon = Lexicon({"species": {"lucario": ["ルカリオ"], "lucariomega": ["メガルカリオ"],
                                                   "opponent": ["相手役"]},
                                       "move": {"vacuumwave": ["しんくうは"], "tackle": ["たいあたり"]},
                                       "ability": {"pressure": ["プレッシャー"]}})
    session.selected_party = "fixture"
    session.parties["fixture"] = Party("fixture", "Fixture", "registered paste", team)
    session.new_match()

    def add(scene, **fields):
        session.timestamp += .5
        session.add_record(scene, {key: {"value": value, "confidence": 1, "raw": str(value)}
                                   for key, value in fields.items()}, 1)

    try:
        add("preview", **{f"own_preview.{index}": sid for index, sid in enumerate(ids, 1)},
            **{f"foe_preview.{index}": sid for index, sid in enumerate(foes, 1)})
        add("preview_done", **{"pick.1": 1, "pick.2": 3, "pick.3": 2})
        add("vs", **{"own.rating_before": 1500.25, "foe.rating": 1510.75})
        add("command", **{"own.active": "lucariomega", "own.hp": [100, 100], "foe.active": "opponent",
                          "foe.hp": 100, "command.seconds": 29})
        add("animation", **{"message": "ルカリオの しんくうは！", "foe.active": "opponent", "foe.hp": 14,
                            "foe.ability": "pressure", "foe.item": "lifeorb"})
        add("animation", message="相手の 相手役の たいあたり！")
        add("animation", **{"own.active": "lucariomega", "own.hp": [0, 100]})
        add("forced", **{"bench.2.id": "third", "bench.2.hp": [50, 100]})
        assert session.state.visible_hp["foe"] == 14
        assert session.state.candidates()[0] == [("switch", [1], False)]
        add("command", **{"own.active": "third", "own.hp": [50, 100], "foe.active": "opponentmega", "foe.hp": 14})
        add("command", **{"foe.active": "opponentmega", "foe.hp": 0})
        add("command", **{"foe.active": "foetwo", "foe.hp": 100})
        add("result", **{"result.own_lost": False, "result.foe_lost": True})
        add("continue", **{"own.rating_after": 1512.375, "own.rank": 40016, "own.vp": 300})
        folder = session.recordings.folder(session.match)
        report = json.loads((folder / "battle-log.json").read_bytes())
        assert [mon["id"] for mon in report["own_selected"]] == ["lucario", "third", "backup"]
        assert report["own_selection_source"] == "preview_done"
        assert report["result"]["value"] == "win"
        assert report["match_stats"]["own.rating_delta"] == 12.125
        assert report["match_stats"]["own.rank"] == 40016
        assert report["foe_revealed"][0]["moves"][0]["pp_remaining"] == 19
        assert report["foe_revealed"][0]["ability"]["id"] == "pressure"
        opponent = report["opponent_team"]
        assert opponent == session.recordings.get(session.match)["opponent_team"]
        assert opponent["preview_complete"] and opponent["rating"] == 1510.75
        assert [slot["pokemon"]["id"] for slot in opponent["roster"]] == list(foes)
        lead, second, third, *_ = opponent["roster"]
        assert lead["brought"] is True and lead["lead"] and lead["fainted"]
        assert lead["mega"]["id"] == "opponentmega" and lead["item"]["id"] == "lifeorb"
        assert second["order"] == 2 and third["brought"] is None
        assert any(choice.get("command_seconds") == 29 for turn in report["turns"]
                   for choice in turn.get("choice_screens", ()))
        events = [event for turn in report["turns"] for event in turn["events"]]
        assert any(event.get("move", {}).get("id") == "vacuumwave" for event in events)
        assert any(event["source"] == "animation" and event["hp"] == {"percent": 14} for event in events)
    finally:
        session.stop()
        session.ocr.close()
        session.worker_pool.shutdown(cancel_futures=True)


def test_party_library_keeps_the_current_match_and_migrates_legacy_team(tmp_path, monkeypatch):
    def parse_team(_, text):
        if text == "invalid":
            raise ValueError("invalid paste")
        return [SimpleNamespace(species=f"{text}{i}", item=None, ability=None) for i in range(6)]

    monkeypatch.setattr(Analysis, "parse_team", parse_team)
    (tmp_path / "team.txt").write_text("legacy", encoding="utf-8")
    session = Session(tmp_path)
    reopened = None
    try:
        library = session.get_parties()
        legacy, = library["parties"]
        assert session.get_parties(legacy["id"])["paste"] == "legacy"
        assert library["party"]["active"]["id"] == legacy["id"]
        session.update_parties({"action": "create", "name": "Rain", "paste": "rain"})
        rain = session.get_parties()["parties"][1]
        with pytest.raises(ValueError, match="invalid paste"):
            session.update_parties({"action": "edit", "id": rain["id"], "revision": rain["revision"],
                                    "name": "Rain", "paste": "invalid"})
        assert session.get_parties(rain["id"])["paste"] == "rain"

        session.source = ("replay", None)
        session.new_match()
        session.add_record("preview", {}, 1)
        status = session.update_parties({"action": "select", "id": rain["id"]})
        assert not status["pending"] and session.state.team[0].species == "rain0"

        session.add_record("moves", {}, 1)
        match = session.match
        status = session.update_parties({"action": "edit", "id": rain["id"], "revision": rain["revision"],
                                         "name": "Revised rain", "paste": "revised"})
        assert status["locked"] and status["pending"]
        assert status["active"]["name"] == "Rain" and status["selected"]["name"] == "Revised rain"
        session.rebuild()
        assert session.state.team[0].species == "rain0"
        status = session.update_parties({"action": "select", "id": legacy["id"]})
        assert status["active"]["id"] == rain["id"] and status["selected"]["id"] == legacy["id"]
        session.update_parties({"action": "select", "id": rain["id"]})
        with pytest.raises(ValueError, match="更新されています"):
            session.update_parties({"action": "delete", "id": rain["id"], "revision": rain["revision"]})

        monkeypatch.setattr(session.vision, "locate", lambda frame: (frame, "preview", 1))
        monkeypatch.setattr(session.vision, "observe", lambda scene, frame: {})
        sample = np.zeros((30, 60, 3), dtype=np.uint8)
        for timestamp in (2, 2.2):
            session.process(timestamp, sample, session.cancel)
        assert session.match != match and not session.party_status()["pending"]
        assert session.state.team[0].species == "revised0"

        session.add_record("moves", {}, 1)
        for party in session.get_parties()["parties"]:
            status = session.update_parties({"action": "delete", "id": party["id"], "revision": party["revision"]})
        assert status["active"]["id"] == rain["id"] and status["pending"] and status["selected"] is None
        assert session.state.team[0].species == "revised0"
        reopened = Session(tmp_path)
        assert reopened.get_parties()["parties"] == []
        assert (tmp_path / "team.txt").read_text(encoding="utf-8") == "legacy"
    finally:
        for instance in (session, reopened):
            if instance:
                instance.stop()
                instance.ocr.close()
                instance.worker_pool.shutdown(cancel_futures=True)


def test_trained_model_preview_move_and_forced_switch():
    here = Path(__file__).resolve().parent
    if not (here / "local" / "ema_best.pt").is_file():
        pytest.skip("requires the trained M-C checkpoint")
    engine = Analysis(here / "local")
    assert engine.model is not None, engine.error
    project = here.parents[1]
    teams = []
    for file in sorted((project / "pokecamp_pastes").glob("*.txt")):
        try:
            teams.append(engine.parse_team(file.read_text(encoding="utf-8")))
        except ValueError:
            continue
        if len(teams) == 2:
            break
    if len(teams) < 2:
        pytest.skip("requires example team pastes")
    own, foe = teams
    state = engine.state(own)
    preview = {
        **{f"own_preview.{i}": mon.species for i, mon in enumerate(own, 1)},
        **{f"foe_preview.{i}": mon.species for i, mon in enumerate(foe, 1)},
        "pick.1": 1, "pick.2": 2, "pick.3": 3,
    }
    state.apply("preview", preview, 1)
    candidates, _, _ = state.candidates()
    assert len(candidates) == 60
    assert engine.rank(state, candidates)[0]["kind"] == "選出"
    state.apply("preview", {}, 2)
    assert len(state.candidates()[0]) == 60
    state.apply("moves", {}, 3)
    assert state.candidates()[2] == "場にいるポケモンを確認してください"

    state.apply("moves", {
        "own.active": own[0].species, "own.hp": [100, 180],
        "foe.active": foe[0].species, "foe.hp": 75,
        "move.1.id": own[0].moves[0], "move.1.enabled": True, "move.1.pp": [6, 8],
        "move.2.id": own[0].moves[1], "move.2.enabled": False,
    }, 4)
    picked = state.picked
    state.picked = []
    moves_only, complete, reason = state.candidates()
    assert moves_only == [("move", [0], False)] and not complete and not reason
    assert engine.rank(state, moves_only)[0]["detail"] == "技欄の上から1番目"
    state.picked = picked
    candidates, complete, _ = state.candidates()
    assert candidates == [("move", [0], False)] and not complete
    assert engine.rank(state, candidates)[0]["kind"] == "技"

    state.apply("unknown", {}, 5)
    state.apply("switch", {
        "foe.active": foe[0].species, "foe.hp": 75,
        "bench.1.id": own[0].species, "bench.1.hp": [100, 180],
        "bench.2.id": own[1].species, "bench.2.hp": [100, 100],
    }, 6)
    candidates, _, reason = state.candidates()
    assert candidates == [("switch", [1], False)] and not reason

    state.apply("animation", {"own.active": own[0].species, "own.hp": [0, 180]}, 7)
    assert not state.candidates()[0]
    state.apply("disconnect", {}, 8)
    state.apply("forced", {
        "foe.active": foe[0].species, "foe.hp": 70,
        "bench.2.id": own[1].species, "bench.2.enabled": True,
    }, 9)
    state.apply("forced", {"bench.2.id": None, "bench.2.enabled": None}, 10)
    candidates, complete, reason = state.candidates()
    assert candidates == [("switch", [1], False)]
    assert state.switch_choices() == candidates and not complete and not reason
    assert engine.rank(state, candidates)[0]["kind"] == "交代"

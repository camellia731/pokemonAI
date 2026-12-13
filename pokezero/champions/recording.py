"""Save a match, its decision windows, and selected evidence frames."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from itertools import permutations
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from .battle import observed_board
from .battle_log import build_battle_log, text_log
from .vision import POST_MATCH, normalized


PHASES = {"preview": "preview", "command": "turn", "moves": "turn", "switch": "turn", "forced": "forced"}
OUTCOMES = {
    "win": ("勝ち", "勝利", "あなたの勝ち", "あなたの勝利", "対戦に勝利した", "勝利しました", "win", "you win", "victory"),
    "loss": ("負け", "敗北", "あなたの負け", "あなたの敗北", "対戦に敗北した", "敗北しました", "lose", "you lose", "defeat"),
    "draw": ("引き分け", "ひきわけ", "draw", "tie"),
}
OUTCOME_TEXT = {normalized(text): key for key, values in OUTCOMES.items() for text in values}
EVIDENCE = re.compile(r"(?:decision-\d+|event-\d+(?:-move)?|result|manual-result|preview-done|versus|rating)\.jpg")
LOG_FORMATS = {"json": "application/json; charset=utf-8", "txt": "text/plain; charset=utf-8"}


def now():
    return datetime.now(timezone.utc).isoformat()


def action(lexicon, kind, *ids):
    if kind == "team":
        label = " → ".join(lexicon.label("species", sid) for sid in ids)
    elif kind == "switch":
        label = "交代 · " + lexicon.label("species", ids[0])
    else:
        label = lexicon.label("move", ids[0])
        if kind == "mega":
            label = "メガシンカ＋" + label
    return {"key": kind + ":" + ",".join(ids), "kind": kind, "ids": ids, "label": label}


def options(state, analysis, phase):
    lexicon = analysis.lexicon
    choices, complete, reason = state.candidates()
    known, manual = {}, {}
    for kind, positions, mega in choices:
        if kind == "team":
            item = action(lexicon, kind, *(state.team[i].species for i in positions))
        elif kind == "switch":
            item = action(lexicon, kind, state.own_order()[positions[0]])
        elif kind == "struggle":
            item = action(lexicon, "move", "struggle")
        else:
            own = state.team_by_species[state.team_member(state.active["own"])]
            item = action(lexicon, "mega" if mega else "move", own.moves[positions[0]])
        known[item["key"]] = {**item, "source": "inferred" if kind == "team" else "screen"}
    ranked_keys = set(known)

    if phase == "preview":
        for order in permutations(state.team_by_species, 3):
            item = action(lexicon, "team", *order)
            manual[item["key"]] = item
    else:
        active = state.visible_active["own"]
        current = state.team_member(active) if active else None
        mon = state.team_by_species.get(current)
        if phase == "turn":
            for move, enabled, pp in state.moves.values():
                if move and enabled is True and (not pp or pp[0]):
                    item = action(lexicon, "move", move)
                    known.setdefault(item["key"], {**item, "source": "screen"})
            for team_mon in (mon,) if mon else state.team:
                for move in getattr(team_mon, "moves", ()):
                    item = action(lexicon, "move", move)
                    manual[item["key"]] = item
                    if analysis.rules.items.get(team_mon.item, {}).get("megaStone"):
                        item = action(lexicon, "mega", move)
                        manual[item["key"]] = item
            item = action(lexicon, "move", "struggle")
            manual[item["key"]] = item
        for sid, enabled in state.switches.values():
            if sid and enabled is True and state.team_member(sid) != current:
                item = action(lexicon, "switch", state.team_member(sid))
                known.setdefault(item["key"], {**item, "source": "screen"})
        for sid in state.picked or state.team_by_species:
            if sid != current:
                item = action(lexicon, "switch", sid)
                manual[item["key"]] = item
    complete = bool(known) and complete and ranked_keys == known.keys()
    return list(known.values()), list((manual | known).values()), complete, reason


def snapshot(state, analysis):
    tracker = None
    if analysis.dex is not None:
        own = state.team_member(state.active["own"])
        has_request = own in state.team_by_species and state.condition("own", state.active["own"]) is not None
        tracker = json.loads(analysis.tracker(state, include_live_request=has_request).view())
    return {
        **observed_board(state),
        "picked": state.picked.copy(), "foe_preview": state.foe_preview.copy(),
        "own_hp_source": ("screen_or_reconciled" if isinstance(state.visible_hp["own"], list)
                          else "estimated" if state.visible_hp["own"] is not None else None),
        "foe_hp_source": ("screen" if state.foe_hp_exact else "estimated")
                         if state.visible_hp["foe"] is not None else None,
        "hp_confirmed_this_screen": sorted(state.confirmed_hud),
        "gaps": state.gaps.copy(),
        "tracker": tracker,
    }


class RecordingStore:
    def __init__(self, directory: Path, analysis):
        self.directory = directory
        self.analysis = analysis

    def folder(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("対戦記録を選んでください")
        return self.directory / "records" / identifier

    def save(self, data):
        folder = self.folder(data["id"])
        folder.mkdir(parents=True, exist_ok=True)
        temp = folder / "match.tmp"
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(folder / "match.json")

    def get(self, identifier):
        path = self.folder(identifier) / "match.json"
        if not path.is_file():
            raise ValueError("対戦記録が見つかりません")
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self):
        matches = []
        for path in (self.directory / "records").glob("*/match.json"):
            try:
                data = self.get(path.parent.name)
                matches.append({
                    "id": data["id"], "started_at": data["started_at"],
                    "party": data["party"]["name"] if data["party"] else None,
                    "decisions": len(data["decisions"]), "result": data["result"],
                })
            except (OSError, ValueError, KeyError):
                continue
        return sorted(matches, key=lambda row: row["started_at"], reverse=True)

    def image(self, identifier, name):
        if not isinstance(name, str) or not EVIDENCE.fullmatch(name):
            raise ValueError("根拠画像を選んでください")
        return (self.folder(identifier) / name).read_bytes()

    def save_image(self, identifier, name, picture):
        folder = self.folder(identifier)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        temp = path.with_suffix(".tmp")
        temp.write_bytes(picture)
        temp.replace(path)
        return name

    def observations(self, identifier):
        path = self.directory / "logs" / f"{identifier}.jsonl"
        if not path.is_file():
            return []
        rows = []
        with path.open("rb") as file:
            for line in file:
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    value = None
                rows.append(value if isinstance(value, dict) else {"unreadable_observation": True})
        return rows

    def battle_report(self, data, *, team=None):
        identifier = data["id"]
        self.folder(identifier)
        return build_battle_log(data, self.observations(identifier), self.analysis, OUTCOME_TEXT, team=team)

    @staticmethod
    def log_files(report):
        return {"json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                "txt": text_log(report).encode("utf-8")}

    def battle_log(self, data, *, team=None):
        return self.log_files(self.battle_report(data, team=team))

    def details(self, identifier, *, team=None):
        data = self.get(identifier)
        if data["ended_at"]:
            rows = self.observations(identifier)
            if "opponent_team" not in data or self.analysis.rules and any("fields" in row for row in rows):
                data["opponent_team"] = build_battle_log(data, rows, self.analysis, OUTCOME_TEXT, team=team)["opponent_team"]
        return data

    def save_battle_log(self, data, *, team=None):
        folder = self.folder(data["id"])
        report = self.battle_report(data, team=team)
        for format_, content in self.log_files(report).items():
            path = folder / f"battle-log.{format_}"
            temp = path.with_suffix(f".{format_}.tmp")
            temp.write_bytes(content)
            temp.replace(path)
        if data["ended_at"] and data.get("opponent_team") != report["opponent_team"]:
            updated = {**data, "opponent_team": report["opponent_team"]}
            self.save(updated)
            data.update(opponent_team=updated["opponent_team"])

    def archive(self, identifier, *, team=None):
        data = self.get(identifier)
        log = self.directory / "logs" / f"{identifier}.jsonl"
        report = self.battle_report(data, team=team)
        if data["ended_at"]:
            data["opponent_team"] = report["opponent_team"]
        output = BytesIO()
        with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
            bundle.writestr("match.json", json.dumps(data, ensure_ascii=False, indent=2))
            for format_, content in self.log_files(report).items():
                bundle.writestr(f"battle-log.{format_}", content)
            if log.is_file():
                bundle.write(log, "observations.jsonl")
            for image in sorted(self.folder(identifier).glob("*.jpg")):
                if EVIDENCE.fullmatch(image.name):
                    bundle.write(image, "evidence/" + image.name)
        return output.getvalue()


class MatchRecording:
    def __init__(self, identifier):
        self.id = identifier
        self.data = None
        self.current = None
        self.pending = None
        self.quality = None

    def save_image(self, store, name, picture):
        """An unavailable evidence image must not interrupt observation logging."""
        try:
            store.save_image(self.id, name, picture)
        except OSError as error:
            self.data.setdefault("image_errors", {})[name] = str(error)
            return None
        self.data.get("image_errors", {}).pop(name, None)
        return name

    def subtitle_image(self, store, record, readings, action):
        main = readings[action.evidence_frame if action else 0]
        if self.data and action and len(readings) > 1:
            message = record["fields"]["message"]
            sources = message["readings"]
            stem = f"event-{record['id']}"
            name = message["evidence"] = self.save_image(store, stem + ".jpg", main.evidence)
            sources[action.evidence_frame]["evidence"] = name
            move = readings[action.move_frame]
            if move.timestamp != main.timestamp:
                name = self.save_image(store, stem + "-move.jpg", move.evidence)
            sources[action.move_frame]["evidence"] = name
        return main.evidence

    def observe(self, store, record, state, analysis, party, frame):
        scene = record["scene"]
        phase = "forced" if state.forced_switch() else PHASES.get(scene)
        if self.data is None:
            if not phase and scene not in POST_MATCH | {"preview_done", "vs"}:
                return
            self.data = {"schema": 1, "id": self.id, "format": record["format"],
                         "game_version": record["game_version"], "started_at": now(),
                         "ended_at": None, "party": None, "decisions": [], "events": [],
                         "result": None, "observed_result": None, "edits": []}

        data = self.data
        dirty = False
        setup = {"id": party.id, "name": party.name, "paste": party.paste,
                 "species": list(state.team_by_species)} if party else None
        if setup != data["party"]:
            data["party"] = setup
            dirty = True
        if state.picked and data.get("selection") != {"species": state.picked, "source": state.selection_source}:
            data["selection"] = {"species": state.picked.copy(), "source": state.selection_source}
            if frame and scene == "preview_done":
                self.save_image(store, "preview-done.jpg", frame)
            dirty = True
        if state.match_stats and state.match_stats != data.get("match_stats"):
            data["match_stats"] = state.match_stats.copy()
            if frame and scene in {"vs", "continue"}:
                self.save_image(store, "versus.jpg" if scene == "vs" else "rating.jpg", frame)
            dirty = True
        if self.current and (
            scene in POST_MATCH | {"animation", "end"}
            or phase and (self.current["phase"], self.current["turn"]) != (phase, record["turn"])
        ):
            self.pending, self.current = self.current, None
            self.pending["closed_ms"] = record["video_ms"]
            dirty = True
            if self.pending["phase"] == "preview" and len(state.picked) == 3:
                self.pending["executed"].append({
                    **action(analysis.lexicon, "team", *state.picked),
                    "source": "inferred", "observation": record["id"],
                })
                dirty = True

        event = self.event(store, record, state, analysis, frame)
        dirty |= event
        if phase:
            if self.current is None:
                self.current = {"id": len(data["decisions"]) + 1, "phase": phase, "turn": record["turn"],
                                "opened_ms": record["video_ms"], "actual_action": None, "executed": [],
                                "evidence": None}
                data["decisions"].append(self.current)
                self.quality = None
                self.pending = None
            available, manual, complete, reason = options(state, analysis, phase)
            quality = (len(state.confirmed_hud), complete, len(available), sum(bool(value) for value in state.visible_active.values()),
                       sum(value is not None for value in state.visible_hp.values()),
                       len(state.picked) + sum(bool(sid) for sid in state.foe_preview))
            if self.quality is None or quality >= self.quality:
                self.quality = quality
                entry = self.current
                entry.update(observation=record["id"], video_ms=record["video_ms"], scene=scene,
                             state=snapshot(state, analysis), actions=available, manual_options=manual,
                             actions_complete=complete, proposal_blocker=reason or None)
                if (seconds := record["fields"].get("command.seconds", {}).get("value")) is not None:
                    entry["state"]["command_seconds"] = seconds
                if frame:
                    entry["evidence"] = self.save_image(store, f"decision-{entry['id']}.jpg", frame)
                dirty = True
        elif scene == "result" or (
            scene == "continue" and record["fields"].get("result", {}).get("value")
            and not (data["observed_result"] or {}).get("value")
        ):
            value = OUTCOME_TEXT.get(normalized(state.result or ""))
            if not data["observed_result"] or value and value != data["observed_result"].get("value"):
                reading = record["fields"].get("result", {}).get("raw") or state.result
                observed = {"value": value, "source": "screen", "raw": reading, "observation": record["id"]}
                if frame:
                    observed["evidence"] = self.save_image(store, "result.jpg", frame)
                data["observed_result"] = observed
                if not data["result"] or data["result"]["source"] != "manual":
                    data["result"] = observed
                dirty = True
        if scene in POST_MATCH | {"end"} and data["ended_at"] is None:
            data["ended_at"] = now()
            dirty = True
        if dirty:
            store.save(data)

    def event(self, store, record, state, analysis, frame):
        protocol = record.get("protocol", [])
        label = next((entry for entry in reversed(state.event_labels) if entry["id"] == record["id"]), None)
        gap = any(key.split(":", 1)[-1] == str(record["id"]) for key in state.gaps)
        field = record["fields"].get("message", {})
        message = field.get("value")
        if not (protocol or label or gap or message):
            return False
        event = {"observation": record["id"], "turn": record["turn"], "video_ms": record["video_ms"],
                 "protocol": protocol, "message": message, "parsed": label,
                 "source": "screen" if message else "inferred",
                 "protocol_source": "inferred" if protocol else None}
        if "evidence" in field:
            event["evidence"] = field["evidence"]
        elif frame and (gap or message):
            event["evidence"] = self.save_image(store, f"event-{record['id']}.jpg", frame)
        self.data["events"].append(event)
        if self.pending and self.pending["phase"] != "preview":
            for line in protocol:
                parts = line.split("|")
                kind, actor = parts[1:3] if len(parts) >= 4 else ("", "")
                if actor.startswith("p1a: ") and kind in {"move", "switch"}:
                    if kind == "move":
                        sid = parts[3]
                    else:
                        sid = state.team_member(actor.split(": ", 1)[1])
                    self.pending["executed"].append({
                        **action(analysis.lexicon, kind, sid),
                        "source": "inferred", "observation": record["id"],
                    })
        return True

    def close(self, store):
        if self.data and not self.data["ended_at"]:
            self.data["ended_at"] = now()
            store.save(self.data)
            return True
        return False


def edit(data, body, evidence=None):
    operation = body.get("action")
    if operation == "choice":
        target = next((row for row in data["decisions"] if row["id"] == body.get("decision")), None)
        if target is None:
            raise ValueError("選択場面が見つかりません")
        key = body.get("value")
        item = next((item for item in target["manual_options"] if item["key"] == key), None)
        if key is not None and item is None:
            raise ValueError("実際に選んだ手を一覧から選んでください")
        if target["actual_action"] and (target["actual_action"]["action"] or {}).get("key") == key:
            return False
        value = {"action": item, "source": "manual", "saved_at": now()}
        target["actual_action"] = value
        change = {"field": "actual_action", "decision": target["id"], **value}
    elif operation == "result":
        result = body.get("value")
        if result is not None and result not in OUTCOMES:
            raise ValueError("勝敗を一覧から選んでください")
        old = data["result"]
        if old and old["source"] == "manual" and old["value"] == result and not evidence:
            return False
        value = {"value": result, "source": "manual", "saved_at": now()}
        if evidence:
            value.update(evidence)
        elif old and old["source"] == "manual" and old.get("evidence"):
            value.update(evidence=old["evidence"], evidence_ms=old["evidence_ms"])
        data["result"] = value
        change = {"field": "result", **value}
    else:
        raise ValueError("記録の操作を選んでください")
    data["edits"].append(change)
    return True

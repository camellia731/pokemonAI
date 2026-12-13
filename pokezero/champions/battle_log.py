"""Export the observed battle as a chronological, turn-by-turn log."""

import json
from collections import Counter

from pokezero.teams import to_id

from .battle import apply_observation, move_target_type, observed_board
from .vision import STANDBY, STATS, normalized


SIDES = {"own": "自分", "foe": "相手"}
RESULTS = {"win": "勝ち", "loss": "負け", "draw": "引き分け"}
MOVE_RESULTS = {"miss": "外れ", "immune": "無効"}
FIELD_TURNS = {"Trick Room": 5, "Wonder Room": 5, "Gravity": 5, "Electric Terrain": 5,
               "Grassy Terrain": 5, "Misty Terrain": 5, "Psychic Terrain": 5, "Reflect": 5,
               "Light Screen": 5, "Aurora Veil": 5, "Tailwind": 4, "RainDance": 5, "SunnyDay": 5,
               "Snow": 5, "Sandstorm": 5}


class BattleLog:
    def __init__(self, analysis):
        self.analysis = analysis
        self.turns = {}
        self.active = dict.fromkeys(SIDES)
        self.appeared = {side: [] for side in SIDES}
        self.last_hp = {}
        self.last_move = None
        self.field = {}
        self.opening_preview = False
        self.foe_lead_known = False

    def label(self, kind, identifier):
        return self.analysis.lexicon.label(kind, identifier)

    def named(self, kind, identifier):
        return {"id": identifier, "name": self.label(kind, identifier)} if identifier else None

    def turn(self, number):
        return self.turns.setdefault(number, {"turn": number, "events": [], "confirmed_choices": []})

    def add(self, record, kind, text, *, source="reconstructed", **fields):
        entry = {"kind": kind, "video_ms": record["video_ms"], "observation": record["id"],
                 "source": source, "text": text, **fields}
        message = record.get("fields", {}).get("message", {})
        if "observed_ms" in message:
            entry["observed_ms"] = message["observed_ms"]
        if kind in {"move", "unresolved_text"} and "readings" in message:
            entry["readings"] = message["readings"]
        self.turn(record["turn"])["events"].append(entry)
        return entry

    def save_hp(self, record, side, identifier, health, source):
        key = (side, identifier)
        previous, previous_source = self.last_hp.get(key, ({}, None))
        if previous == health or (
            source == "estimated" and "max" in previous and previous["max"]
            and round(100 * previous["current"] / previous["max"]) == health.get("percent")
        ):
            return
        self.last_hp[key] = (health, source)
        value = f"{health['current']}/{health['max']}" if "max" in health else f"{health['percent']}%"
        if source == "estimated":
            value = "約" + value
        self.add(record, "hp", f"{SIDES[side]}の{self.label('species', identifier)}　HP {value}",
                 source=source, side=side, pokemon=self.named("species", identifier), hp=health,
                 hp_before=previous or None, hp_before_source=previous_source)

    def protocol(self, record, lines, actions=(), *, fallback_hp=False):
        actions = iter(actions)
        for line in lines:
            parts = line.split("|")
            if len(parts) < 3:
                continue
            _, kind, actor, *args = parts
            if kind == "turn" and actor.isdecimal():
                self.turn(int(actor))
                self.last_move = None
                continue
            side = {"p1": "own", "p2": "foe"}.get(actor[:2])
            actor_id = actor.partition(": ")[2]
            identifier = actor_id if actor.startswith(("p1:", "p2:")) else self.active.get(side) or actor_id
            if kind == "-crit":
                if actor and self.last_move and self.last_move[:2] == (record["turn"], actor):
                    self.last_move[2].update(critical=True, critical_observation=record["id"],
                                             critical_video_ms=record["video_ms"])
                else:
                    self.add(record, "critical", "急所に当たった", source="screen")
            elif kind in {"-miss", "-immune", "-hitcount"}:
                self.move_result(record, kind[1:], actor, args)
            elif side and kind in {"switch", "replace", "detailschange"} and args:
                previous = self.active[side]
                identifier = to_id(args[0].partition(",")[0]) or identifier
                self.active[side] = identifier
                if kind in {"switch", "replace"}:
                    self.last_move = None
                if side == "foe" and not self.appeared[side]:
                    self.foe_lead_known = self.opening_preview and record["turn"] <= 1
                if kind == "switch" or not self.appeared[side]:
                    self.appeared[side].append(identifier)
                    self.last_hp.pop((side, identifier), None)
                elif kind == "replace":
                    self.appeared[side][-1] = identifier
                name = self.label("species", identifier)
                action = {"switch": "登場", "replace": "正体判明", "detailschange": "フォルム変化"}[kind]
                if kind == "detailschange" and getattr(self.analysis.rules, "species", {}).get(identifier, {}).get("isMega"):
                    action = "メガシンカ"
                if kind == "switch" and previous:
                    action = f"{self.label('species', previous)}から交代"
                self.add(record, kind, f"{SIDES[side]}の{name}　{action}", side=side,
                         pokemon=self.named("species", identifier), previous=self.named("species", previous))
            elif side and identifier and kind == "move" and args:
                observed = next(actions, None)
                if observed:
                    identifier = observed["pokemon"]
                move = self.named("move", args[0])
                info = getattr(self.analysis.rules, "moves", {}).get(args[0], {})
                move.update({key: info[key] for key in ("type", "basePower", "accuracy") if key in info})
                entry = self.add(record, "move", f"{SIDES[side]}の{self.label('species', identifier)}　{move['name']}",
                                 side=side, pokemon=self.named("species", identifier), move=move)
                target = args[1] if len(args) > 1 else ""
                if observed:
                    entry["action"] = observed
                    target_side, recipient = observed["target_side"], observed["target"]
                    entry["target_type"] = observed["target_type"]
                else:  # Older recordings may contain only protocol lines.
                    target_side = {"p1": "own", "p2": "foe"}.get(target[:2])
                    recipient = self.active.get(target_side)
                    entry["target_type"] = move_target_type(args[0], info)
                entry["target"] = ({"side": target_side, "pokemon": self.named("species", recipient)}
                                   if target_side else None)
                self.last_move = (record["turn"], target, entry, actor)
            elif side and identifier and kind == "faint":
                self.add(record, "faint", f"{SIDES[side]}の{self.label('species', identifier)}　ひんし",
                         side=side, pokemon=self.named("species", identifier))
            elif side and identifier and kind == "-heal" and "[from] move: Revival Blessing" in args:
                self.add(record, "revive", f"{SIDES[side]}の{self.label('species', identifier)}　復活",
                         side=side, pokemon=self.named("species", identifier))
            elif side and identifier and kind in {"-boost", "-unboost"} and len(args) >= 2 and args[1].isdigit():
                stat, amount = args[:2]
                stages = int(amount) * (-1 if kind == "-unboost" else 1)
                label = STATS.get(stat, (stat,))[0]
                self.add(record, "stat_change", f"{SIDES[side]}の{self.label('species', identifier)}　{label} {stages:+d}",
                         side=side, pokemon=self.named("species", identifier), stat=stat, stages=stages)
            elif side and identifier and args and kind in {"-status", "-curestatus", "-ability", "-item", "-enditem"}:
                category, action = {"-status": ("status", "状態異常"), "-curestatus": ("status", "状態異常が回復"),
                                    "-ability": ("ability", "特性"), "-item": ("item", "持ち物"),
                                    "-enditem": ("item", "持ち物を消費・喪失")}[kind]
                value = self.named(category, args[0])
                self.add(record, kind[1:], f"{SIDES[side]}の{self.label('species', identifier)}　{action} {value['name']}",
                         side=side, pokemon=self.named("species", identifier), **{category: value})
            elif kind == "-weather":
                self.field.pop((None, "weather"), None)
                if actor != "none":
                    self.field[(None, "weather")] = (actor, record["turn"])
                self.add(record, "weather", f"天候　{actor}", effect=actor)
            elif kind in {"-fieldstart", "-fieldend", "-sidestart", "-sideend"}:
                effect = (args[0] if side and args else actor).removeprefix("move: ")
                action = "終了" if kind.endswith("end") else "開始"
                field_key = (side, "terrain" if effect.endswith("Terrain") else effect)
                if kind.endswith("end"):
                    self.field.pop(field_key, None)
                else:
                    if field_key not in self.field or self.field[field_key][0] != effect:
                        self.field[field_key] = (effect, record["turn"])
                self.add(record, kind[1:], f"場の効果　{effect} {action}", side=side, effect=effect)
            if fallback_hp and side and identifier and kind in {"switch", "-sethp"} and args:
                current, _, maximum = args[-1].partition(" ")[0].partition("/")
                reading = record.get("fields", {}).get(f"{side}.hp", {}).get("value")
                if reading is None and current.isdecimal() and maximum.isdecimal():
                    health = ({"percent": int(current)} if side == "foe" else
                              {"current": int(current), "max": int(maximum)})
                    self.save_hp(record, side, identifier, health, "estimated" if side == "foe" else "reconstructed")

    def move_result(self, record, kind, actor, args):
        hit_count = int(args[0]) if kind == "hitcount" and args and args[0].isdecimal() else None
        if kind == "hitcount" and hit_count is None:
            return
        if self.last_move:
            turn, target, event, attacker = self.last_move
            matches = actor == attacker if kind == "miss" else actor and (not target or actor == target)
            if turn == record["turn"] and matches:
                if kind == "hitcount":
                    event.update(hit_count=hit_count, hit_count_observation=record["id"],
                                 hit_count_video_ms=record["video_ms"])
                else:
                    event.update(outcome=kind, outcome_observation=record["id"], outcome_video_ms=record["video_ms"])
                return
        label = f"{hit_count}回命中" if kind == "hitcount" else MOVE_RESULTS[kind]
        self.add(record, kind, label, source="screen")

    def field_state(self, turn):
        active = []
        for (side, _), (name, started) in self.field.items():
            remaining = FIELD_TURNS.get(name)
            if remaining is not None:
                remaining -= turn - started
            if remaining is None or remaining > 0:
                active.append({"name": name, "side": side, "started_turn": started, "remaining_turns": remaining,
                               "source": "standard_duration" if remaining is not None else "screen_event"})
        return active

    def hud(self, record, state, edits):
        fields = record.get("fields", {})
        for side in SIDES:
            hp_key = f"{side}.hp"
            reading = fields.get(hp_key, {})
            identifier = state.visible_active[side] if state else fields.get(f"{side}.active", {}).get("value")
            value = state.visible_hp[side] if state else edits.get(hp_key, reading.get("value"))
            if (side == "foe" and state and record.get("scene") in {"switch", "forced"}
                    and identifier and not fields.get("foe.active", {}).get("value")
                    and state.animation_foe_hp == (identifier, value) and value is not None):
                self.save_hp(record, side, identifier, {"percent": value}, "animation")
                continue
            if not identifier or value is None:
                continue
            if state and state.is_fainted(side, identifier):
                continue
            if not (type(value) is int or isinstance(value, list) and len(value) == 2):
                continue
            if state and not (edits.get(f"{side}.active") or fields.get(f"{side}.active", {}).get("value")):
                continue
            health = {"current": value[0], "max": value[1]} if isinstance(value, list) else {"percent": value}
            source = "screen"
            if hp_key in edits and edits[hp_key] == value:
                source = "manual"
            elif (side == "own" and isinstance(value, int)) or (
                side == "foe" and not (state.foe_hp_exact if state else reading.get("source") == "screen")
            ):
                source = "estimated"
            elif side == "own" and value != reading.get("value"):
                if not any(fields.get(key, {}).get("value") == value[0]
                           for key in ("own.current_hp", "own.current_hp_alt")):
                    continue
                source = "reconciled"
            # An unchanged HUD reading can be carried through frames that contain no HP evidence.
            if hp_key not in edits and reading.get("value") is None:
                if side != "own" or fields.get("own.hp_bar", {}).get("value") is None:
                    continue
            self.save_hp(record, side, identifier, health, source)

    def apply(self, state, record, edits, confirmed):
        first_line, first_label = len(state.lines), len(state.event_labels)
        previous_gaps = set(state.gaps)
        before_fainted = {side: ids.copy() for side, ids in state.fainted.items()}
        record, action = apply_observation(state, record, edits)
        lines = state.lines[first_line:]
        if lines:
            record["protocol"] = lines
        else:
            record.pop("protocol", None)
        gaps = {key: state.gaps[key] for key in state.gaps.keys() - previous_gaps - confirmed}
        self.observe(record, state, lines, state.event_labels[first_label:], edits, gaps, confirmed)
        active_faints = {(line.split("|")[2][:2], line.split(": ", 1)[-1])
                         for line in lines if line.startswith("|faint|")}
        for side, previous in before_fainted.items():
            for sid in sorted(state.fainted[side] - previous):
                code = "p1" if side == "own" else "p2"
                if (code, state.base(sid)) not in active_faints and (code, sid) not in active_faints:
                    name = self.label("species", sid)
                    self.add(record, "faint", f"{SIDES[side]}の{name}　ひんし", side=side,
                               pokemon=self.named("species", sid))
        return record, action

    def observe(self, record, state, lines, labels, edits, gaps, confirmed):
        number = record["turn"]
        scene = record.get("scene")
        if state is not None and scene in STANDBY and any(state.foe_preview):
            self.turn(number)["foe_preview"] = [self.named("species", sid) for sid in state.foe_preview]
            if len(set(state.foe_preview)) == 6 and all(state.foe_preview):
                self.opening_preview = True
        if scene == "disconnect" or any(key.startswith("turn:") for key in gaps):
            self.opening_preview = False
        self.protocol(record, lines, (label.get("action") for label in labels if label["kind"] == "move"),
                      fallback_hp=state is None)
        target_gap = f"target:{record['id']}"
        if target_gap in gaps:
            move_event = self.last_move[2]
            move_event["gap_key"] = target_gap
            move_event["target_status"] = "unconfirmed"
        self.hud(record, state, edits)
        if scene == "forced" or state is not None and state.forced_switch():
            self.turn(number)["forced_switch"] = True
        if number in self.turns:
            self.turns[number]["field_effects"] = self.field_state(number)
        if scene == "disconnect" or f"capture:{record['id']}" in gaps:
            self.add(record, "capture_gap", "映像断。この間の行動は未確認", source="capture",
                     gap_key=f"capture:{record['id']}")
        for key, reason in sorted(gaps.items()):
            if key.startswith("turn:"):
                self.add(record, "turn_gap", reason, source="capture", gap_key=key)
        for label in labels:
            if label["kind"] == "unknown" and f"ocr:{label['id']}" not in confirmed:
                item = self.add(record, "unresolved_text", gaps.get(f"ocr:{label['id']}", label["text"]), source="ocr_unverified",
                                gap_key=f"ocr:{label['id']}")
                if "candidate" in label:
                    item["candidate"] = label["candidate"]
                    item["raw"] = label["text"]
                    self.last_move = None

    def foe_reveals(self, state):
        if state is None:
            return []
        counts = Counter((state.slot_id(event["pokemon"]["id"]), event["move"]["id"])
                         for turn in self.turns.values() for event in turn["events"]
                         if event["kind"] == "move" and event["side"] == "foe")
        knowledge = {}
        for sid, uses in state.foe_used_pp.items():
            entry = knowledge.setdefault(state.slot_id(sid), {"moves": {}})
            for move, count in uses.items():
                entry["moves"][move] = entry["moves"].get(move, 0) + count
        for kind, fields in (("item", state.known_items), ("ability", state.known_abilities)):
            for sid, value in fields["foe"].items():
                knowledge.setdefault(state.slot_id(sid), {"moves": {}})[kind] = self.named(kind, value)
        for sid, row in knowledge.items():
            row["pokemon"] = self.named("species", sid)
            moves = []
            for move, used in row["moves"].items():
                info = getattr(self.analysis.rules, "moves", {}).get(move, {})
                base = info.get("pp")
                maximum = (base if info.get("noPPBoosts") else (min(base, 20) // 5 + 1) * 4) if base else None
                moves.append({**self.named("move", move), "uses": counts[sid, move], "pp_spent": used, "max_pp": maximum,
                              "pp_remaining": max(0, maximum - used) if maximum is not None else None,
                              "source": "observed_move_count"})
            row["moves"] = moves
        return list(knowledge.values())

    def speed_bounds(self, state, saved_states):
        if state is not None and getattr(self.analysis, "dex", None) is not None:
            tracker = self.analysis.tracker(state, include_live_request=False)
            view = json.loads(tracker.view())
        else:
            view = next((entry["tracker"] for entry in saved_states if entry.get("tracker")), {})
        sides = view.get("sides", [])
        if len(sides) < 2:
            return []
        return [{"pokemon": self.named("species", mon["species"]),
                 "lower": mon.get("obsSpeLo"), "upper": mon.get("obsSpeHi"),
                 "source": "observed_move_order"}
                for mon in sides[1].get("pokemon", ()) if mon.get("species") and
                (mon.get("obsSpeLo") is not None or mon.get("obsSpeHi") is not None)]

    def opponent_team(self, preview, revealed, bounds, rating, state):
        species = getattr(self.analysis.rules, "species", {})

        def base(sid):
            return to_id(species.get(sid, {}).get("baseSpecies") or sid)

        def roster_id(sid):
            if sid in preview:
                return sid
            matches = [other for other in preview if other and base(other) == base(sid)]
            if len(matches) == 1:
                return matches[0]
            return base(sid) if species.get(sid, {}).get("isMega") else sid

        seen = list(dict.fromkeys(roster_id(sid) for sid in self.appeared["foe"]))
        order = {sid: i for i, sid in enumerate(seen, 1)}
        known = {roster_id(row["pokemon"]["id"]): row for row in revealed}
        speed = {roster_id(row["pokemon"]["id"]): {"lower": row["lower"], "upper": row["upper"]}
                 for row in bounds}
        megas = {}
        fainted = set()
        for turn in sorted(self.turns):
            for event in self.turns[turn]["events"]:
                if event.get("side") != "foe" or not event.get("pokemon"):
                    continue
                sid = event["pokemon"]["id"]
                key = roster_id(sid)
                if event["kind"] in {"switch", "detailschange"} and species.get(sid, {}).get("isMega"):
                    megas[key] = event["pokemon"]
                elif event["kind"] == "faint":
                    fainted.add(key)
                elif event["kind"] == "revive":
                    fainted.discard(key)
        if state is not None:
            fainted = {roster_id(sid) for sid in state.fainted["foe"]}

        roster = []
        slots = list(enumerate(preview, 1)) + [(None, sid) for sid in seen if sid not in preview]
        for slot, sid in slots:
            appearance = order.get(sid)
            details = known.get(sid, {})
            roster.append({"slot": slot, "pokemon": self.named("species", sid),
                           "brought": True if appearance else False if sid and len(seen) == 3 else None,
                           "order": appearance, "lead": appearance == 1 and self.foe_lead_known,
                           "moves": details.get("moves", []), "item": details.get("item"),
                           "ability": details.get("ability"), "mega": megas.get(sid),
                           "fainted": sid in fainted if appearance else None, "speed_bounds": speed.get(sid)})
        return {"preview_complete": len(preview) == len(set(preview)) == 6 and all(preview),
                "rating": rating, "roster": roster}


def build_battle_log(data, rows, analysis, outcome_text, *, team=None):
    report = BattleLog(analysis)
    party = data.get("party") or {}
    if team is None and party.get("paste") and analysis.rules is not None:
        try:
            team = analysis.parse_team(party["paste"])
        except ValueError:
            pass
    observations = [row for row in rows if "id" in row and "fields" in row and "scene" in row]
    replayed = bool(observations and analysis.rules is not None and (team is not None or not party))
    state = analysis.state(team or []) if replayed else None
    edits = {}
    confirmed = {row["confirmed_gap"] for row in rows if "confirmed_gap" in row}
    for row in rows:
        if correction := row.get("correction"):
            edits.setdefault(correction["id"], {})[correction["field"]] = correction["value"]
    saved_events = {event["observation"]: event for event in data.get("events", [])}
    if not observations:
        observations = [{**event, "id": event["observation"], "fields": {}} for event in saved_events.values()]

    result = data.get("result")
    match_stats = data.get("match_stats", {}).copy()
    decisions = data.get("decisions", [])
    choice_ids = {decision.get("observation") for decision in decisions}
    choice_boards = {}
    for record in observations:
        event_id = record["id"]
        corrections = edits.get(event_id, {})
        if state is not None:
            previous_result = state.result
            record, _ = report.apply(state, record, corrections, confirmed)
            if event_id in choice_ids:
                board = observed_board(state)
                seconds = corrections.get("command.seconds", record["fields"].get("command.seconds", {}).get("value"))
                if type(seconds) is int and 0 <= seconds <= 99:
                    board["command_seconds"] = seconds
                choice_boards[event_id] = (state.turn, board)
            if record["scene"] in {"vs", "continue"}:
                match_stats.update(state.match_stats)
                for key, value in corrections.items():
                    if value is None:
                        match_stats.pop(key, None)
            from_continue = (record["scene"] == "continue" and record["fields"].get("result", {}).get("value")
                             and not (result or {}).get("value"))
            if (state.scene == "result" or from_continue) and (not result or result.get("source") != "manual"):
                outcome = outcome_text.get(normalized(state.result or ""))
                corrected = any(key in corrections for key in ("result", "result.own_lost", "result.foe_lost", "message"))
                if state.result != previous_result or corrected or not (result and result.get("value")):
                    raw = (record["fields"].get("result", {}).get("raw")
                           or record["fields"].get("message", {}).get("raw") or state.result)
                    if (corrected or not result or result.get("value") != outcome
                            or result.get("observation") != event_id):
                        result = {"value": outcome, "raw": state.result if corrected else raw,
                                  "observation": event_id, "source": "manual" if corrected else "screen"}
        else:
            lines = record.get("protocol", [])
            label = saved_events.get(event_id, {}).get("parsed")
            labels = [label] if label else []
            report.observe(record, None, lines, labels, corrections, {}, confirmed)

    last_states = [decision["state"] for decision in reversed(decisions) if "state" in decision]
    picked = (state.picked if state else data.get("selection", {}).get("species") or
              next((entry["picked"] for entry in last_states if entry.get("picked")), []))
    preview = state.foe_preview if state else next((entry["foe_preview"] for entry in last_states if entry.get("foe_preview")), [])
    for decision in decisions:
        number, projection = choice_boards.get(decision.get("observation"),
                                              (decision["turn"], decision.get("state") or {}))
        if decision["phase"] != "preview":
            turn = report.turn(number)
            turn.setdefault("choice_screens", []).append({
                "scene": decision["scene"], "video_ms": decision["video_ms"], "observation": decision.get("observation"),
                **{key: projection[key] for key in ("active", "hp", "status", "fainted", "moves", "switches",
                                                   "mega_available", "command_seconds")
                   if key in projection},
            })
        if action := (decision.get("actual_action") or {}).get("action"):
            report.turn(number)["confirmed_choices"].append({
                "video_ms": decision["video_ms"], "phase": decision["phase"], "action": action, "source": "manual",
            })
    def species(ids):
        return [report.named("species", sid) for sid in ids]

    if {"own.rating_before", "own.rating_after"} <= match_stats.keys():
        match_stats["own.rating_delta"] = round(match_stats["own.rating_after"] - match_stats["own.rating_before"], 3)
    revealed = report.foe_reveals(state)
    bounds = report.speed_bounds(state, last_states)
    opponent = report.opponent_team(preview, revealed, bounds, match_stats.get("foe.rating"), state)
    for turn in report.turns.values():
        for event in turn["events"]:
            if evidence := saved_events.get(event["observation"], {}).get("evidence"):
                event["evidence"] = evidence
    return {"schema": 1, "match_id": data["id"], "format": data["format"], "game_version": data["game_version"],
            "started_at": data["started_at"], "ended_at": data["ended_at"], "party": party.get("name"),
            "result": result or {"value": None, "source": None}, "own_selected": species(picked),
            "own_selection_source": state.selection_source if state else data.get("selection", {}).get("source"),
            "match_stats": match_stats, "foe_revealed": revealed, "foe_speed_bounds": bounds,
            "opponent_team": opponent,
            "foe_preview": species(preview), "appeared": {side: species(dict.fromkeys(ids))
                                                          for side, ids in report.appeared.items()},
            "unreadable_observation_rows": sum(row.get("unreadable_observation", False) for row in rows),
            "turns": [turn for _, turn in sorted(report.turns.items())]}


def text_log(report):
    def names(species):
        return "、".join(mon["name"] if mon else "未確認" for mon in species) or "未確認"

    result = report["result"]
    outcome = RESULTS.get(result["value"], "未確認")
    if result.get("source") == "manual" and result["value"]:
        outcome += "（手入力）"
    lines = ["対戦ログ", f"勝敗　{outcome}", f"ゲーム版　{report['game_version'] or '未設定'}",
             f"構築　{report['party'] or '未登録'}", f"自分の選出　{names(report['own_selected'])}",
             f"相手の見せ合い　{names(report['foe_preview'])}",
             f"相手の出場を観測　{names(report['appeared']['foe'])}"]
    if not report["own_selected"] and report["appeared"]["own"]:
        lines.insert(5, f"自分の出場を観測　{names(report['appeared']['own'])}")
    lead = next((row["pokemon"] for row in report["opponent_team"]["roster"] if row["lead"]), None)
    if lead:
        lines.append(f"相手の先発　{lead['name']}")
    for key, label in (("own.rating_before", "対戦前レート"), ("foe.rating", "相手レート"),
                       ("own.rating_after", "対戦後レート"), ("own.rating_delta", "レート増減"),
                       ("own.rank", "順位"), ("own.vp", "獲得VP")):
        if key in report["match_stats"]:
            value = report["match_stats"][key]
            lines.append(f"{label}　{value:+.3f}" if key.endswith("delta") else f"{label}　{value}")
    if report["unreadable_observation_rows"]:
        lines.append(f"読み取れない観測行　{report['unreadable_observation_rows']}件")
    for mon in report["foe_revealed"]:
        details = [mon[key]["name"] for key in ("ability", "item") if key in mon]
        for move in mon["moves"]:
            pp = move["pp_remaining"]
            suffix = f"（残り推定 PP {pp}/{move['max_pp']}）" if pp is not None else ""
            details.append(f"{move['name']} {move['uses']}回{suffix}" if "uses" in move else f"{move['name']}{suffix}")
        lines.append(f"相手の{mon['pokemon']['name']}　{'、'.join(details)}")
    for mon in report["foe_speed_bounds"]:
        bounds = []
        if mon["lower"] is not None:
            bounds.append(f"{mon['lower']}以上")
        if mon["upper"] is not None:
            bounds.append(f"{mon['upper']}以下")
        lines.append(f"相手の{mon['pokemon']['name']}　行動順から推定した素早さ {'、'.join(bounds)}")
    for turn in report["turns"]:
        title = f"ターン {turn['turn']}" if turn["turn"] else "対戦開始前"
        lines.extend(("", f"【{title}】"))
        for effect in turn.get("field_effects", ()):
            remaining = effect["remaining_turns"]
            scope = SIDES.get(effect["side"], "全体")
            suffix = f"（残り推定 {remaining} ターン）" if remaining is not None else ""
            lines.append(f"場　{scope}の{effect['name']}{suffix}")
        for item in turn["confirmed_choices"]:
            lines.append(f"手入力した選択　{item['action']['label']}")
        for event in turn["events"]:
            minutes, milliseconds = divmod(event["video_ms"], 60_000)
            seconds, millis = divmod(milliseconds, 1_000)
            message = "判読要確認　" if event["kind"] == "unresolved_text" else ""
            message += " ".join(event["text"].splitlines())
            if pp := event.get("candidate", {}).get("pp_evidence"):
                message += f"（自分のPP {pp['before'][0]}→{pp['after'][0]}）"
            if event.get("critical"):
                message += "（急所）"
            if event.get("outcome") in MOVE_RESULTS:
                message += f"（{MOVE_RESULTS[event['outcome']]}）"
            if event.get("target_status") == "unconfirmed":
                message += "（対象を確認）"
            if event.get("hit_count"):
                message += f"（{event['hit_count']}回命中）"
            lines.append(f"{minutes:02d}:{seconds:02d}.{millis:03d}　{message}")
        if not turn["events"]:
            lines.append("行動の記録なし")
    return "\n".join(lines) + "\n"

"""Rebuild the player's visible battle state from timestamped observations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import re

from .vision import (POST_MATCH, REVIVE_ENDINGS, STANDBY, STATS, battle_text, boost_caption, caption_move, critical_caption,
                     mega_caption, move_result_caption, normalized, opponent_sendout, result_caption, similar_kana,
                     unvoiced)


CHOICE_SCENES = {"preview", "command", "moves", "switch", "forced"}
SLOTS = range(1, 7)
MATCH_STATS = ("own.rating_before", "foe.rating", "own.rating_after", "own.rank", "own.vp")
STATUS = {
    "まひ": "par", "やけど": "brn", "どく": "psn", "もうどく": "tox",
    "ねむり": "slp", "こおり": "frz",
}
WEATHER = {"あめ": "RainDance", "ひざし": "SunnyDay", "すなあらし": "Sandstorm", "ゆき": "Snow"}
EFFECTS = {
    "エレキフィールド": ("field", "Electric Terrain"),
    "グラスフィールド": ("field", "Grassy Terrain"),
    "サイコフィールド": ("field", "Psychic Terrain"),
    "ミストフィールド": ("field", "Misty Terrain"),
    "トリックルーム": ("field", "Trick Room"),
    "ワンダールーム": ("field", "Wonder Room"),
    "じゅうりょく": ("field", "Gravity"),
    "リフレクター": ("side", "Reflect"),
    "ひかりのかべ": ("side", "Light Screen"),
    "オーロラベール": ("side", "Aurora Veil"),
    "ステルスロック": ("side", "Stealth Rock"),
    "どくびし": ("side", "Toxic Spikes"),
    "まきびし": ("side", "Spikes"),
    "ねばねばネット": ("side", "Sticky Web"),
    "おいかぜ": ("side", "Tailwind"),
}
STATUS = {normalized(jp): code for jp, code in STATUS.items()}
WEATHER = {normalized(jp): code for jp, code in WEATHER.items()}
EFFECTS = {normalized(jp): code for jp, code in EFFECTS.items()}


def tidy(values):
    return {key: item["value"] for key, item in values.items() if item["value"] is not None}


def move_target_type(move, info):
    # The format lists Revival Blessing as "self"; the recipient is chosen on the bench.
    return "bench" if move == "revivalblessing" else info.get("target")


FOE_TARGETS = {"normal", "any", "adjacentFoe", "allAdjacentFoes", "randomNormal", "allAdjacent"}


@dataclass(frozen=True)
class ObservedMove:
    move: str | None
    move_confirmed: bool
    move_text: str
    actor_text: str
    side: str | None
    pokemon: str | None
    target_type: str | None
    target_side: str | None
    target: str | None
    move_frame: int
    actor_frame: int | None

    @property
    def evidence_frame(self):
        return self.actor_frame if self.actor_frame is not None else self.move_frame

    def details(self, edited=False):
        missing = []
        if not self.move_confirmed:
            missing.append("move")
        if not self.pokemon:
            missing.append("actor")
        if self.target_type in FOE_TARGETS | {"self", "adjacentAllyOrSelf"} and not self.target:
            missing.append("target")
        details = {**asdict(self), "missing": missing}
        if edited:
            details.update(source="manual", move_frame=None, actor_frame=None)
        return details


def apply_observation(state, record, edits):
    fields = record["fields"]
    values = {key: item["value"] for key, item in fields.items()} | edits
    readings = fields.get("message", {}).get("readings")
    if "message" in edits:
        readings = None
        values["message_edited"] = True
    if readings:
        values["message_readings"] = readings
    scene = record["scene"]
    if scene == "subtitle":
        if "message" not in edits:
            state.message(values["message"], record["id"], record["video_ms"])
            return {**record, "turn": state.turn}, None
        scene = "animation"
    if scene == "animation" and (result := result_caption(battle_text(values.get("message") or ""))):
        scene = "result"
        values["result"] = result
    if isinstance(edits.get("own.hp"), list):
        values.pop("own.hp_bar", None)
    if record["scene"] == "result" and "result" not in edits:
        own_lost, foe_lost = (values.get(f"result.{side}_lost") is True for side in ("own", "foe"))
        if own_lost != foe_lost:
            values["result"] = "負け" if own_lost else "勝ち"
        elif own_lost or values.get("result") is None:
            values.pop("result", None)
    exact = "foe.hp" in edits or fields.get("foe.hp", {}).get("source") == "screen"
    for key in MATCH_STATS:
        if key in edits and edits[key] is None:
            state.match_stats.pop(key, None)
    action = state.apply(scene, values, record["id"], record["video_ms"], foe_hp_exact=exact)
    if action and readings:
        reading = readings[action.evidence_frame]
        observed_ms = reading.get("video_ms", record["video_ms"])
        message = {**fields["message"], "value": reading["text"], "raw": reading["text"], "observed_ms": observed_ms}
        record = {**record, "fields": {**fields, "message": message}, "video_ms": max(record["video_ms"], observed_ms)}
    return {**record, "turn": state.turn}, action


def observed_board(state):
    return {
        "active": state.visible_active.copy(), "hp": state.visible_hp.copy(),
        "status": {side: values.copy() for side, values in state.status.items()},
        "fainted": {side: sorted(ids) for side, ids in state.fainted.items()},
        "moves": [{"slot": slot, "id": move, "enabled": enabled, "pp": pp}
                  for slot, (move, enabled, pp) in state.moves.items()],
        "switches": [{"slot": slot, "id": sid, "enabled": enabled}
                     for slot, (sid, enabled) in state.switches.items()],
        "mega_available": state.mega,
    }


@dataclass
class BattleState:
    rules: object
    team: list
    lexicon: object
    scene: str = "unknown"
    turn: int = 0
    picked: list[str] = field(default_factory=list)
    foe_preview: list[str] = field(default_factory=list)
    own_preview: list[str] = field(default_factory=list)
    own_verified: bool = False
    active: dict = field(default_factory=lambda: {"own": None, "foe": None})
    visible_active: dict = field(default_factory=lambda: {"own": None, "foe": None})
    visible_hp: dict = field(default_factory=lambda: {"own": None, "foe": None})
    foe_hp_exact: bool = False
    verified_foe_hp: tuple[str, int] | None = None
    hp: dict = field(default_factory=lambda: {"own": {}, "foe": {}})
    status: dict = field(default_factory=lambda: {"own": {}, "foe": {}})
    fainted: dict = field(default_factory=lambda: {"own": set(), "foe": set()})
    lines: list = field(default_factory=list)
    gaps: dict = field(default_factory=dict)
    moves: dict = field(default_factory=dict)
    switches: dict = field(default_factory=dict)
    mega: bool | None = None
    pp: dict = field(default_factory=dict)
    pp_turn: dict = field(default_factory=dict)
    own_items: dict = field(default_factory=dict)
    own_abilities: dict = field(default_factory=dict)
    foe_used_pp: dict = field(default_factory=dict)
    known_items: dict = field(default_factory=lambda: {"own": {}, "foe": {}})
    known_abilities: dict = field(default_factory=lambda: {"own": {}, "foe": {}})
    own_forms: dict = field(default_factory=dict)
    event_labels: list = field(default_factory=list)
    seen_history: list = field(default_factory=list)
    last_caption: tuple | None = None
    own_mega: bool = False
    confirmed_hud: set = field(default_factory=set)
    started: bool = False
    resolving: bool = False
    pending_pivot: tuple[str, str] | None = None
    pending_revival: set[str] = field(default_factory=set)
    illusion_hit: str | None = None
    foe_switch_pending: bool = False
    foe_entry_health: tuple | None = None
    result: str | None = None
    match_stats: dict = field(default_factory=dict)
    selection_source: str | None = None
    animation_foe_hp: tuple | None = None
    source_ended: bool = False

    def __post_init__(self):
        self.team_by_species = {mon.species: mon for mon in self.team}
        self.own_items = {mon.species: mon.item for mon in self.team}
        self.own_abilities = {mon.species: mon.ability for mon in self.team}

    def snapshot(self):
        """Isolate the live battle for the AI worker. The loaded rules, names and team are read-only."""
        shared = (self.rules, self.lexicon, self.team, self.team_by_species)
        return deepcopy(self, {id(value): value for value in shared})

    def species_name(self, identifier):
        return self.rules.species[identifier]["name"]

    def ref(self, side, identifier=None):
        identifier = self.slot_id(identifier or self.active[side])
        return f"{'p1' if side == 'own' else 'p2'}a: {identifier}"

    def side_for(self, actor):
        if actor.startswith(normalized("相手の")):
            current = self.active["foe"]
            species = self.foe_caption_species(actor)
            if species is None and self.zoroark_caption(actor) and self.base(current) != "zoroark":
                return None
            return "foe" if current and (species is None or self.base(species) == self.base(current)) else None
        actor = actor.removeprefix(normalized("味方の"))
        matches = []
        for side, sid in self.active.items():
            if sid is None:
                continue
            lexicon = self.lexicon.lookup.get("species", {})
            names = (*lexicon.get(sid, ()), *lexicon.get(self.base(sid), ()))
            mon = self.team_by_species.get(self.team_member(sid)) if side == "own" else None
            if mon and mon.nickname:
                names = (*names, battle_text(mon.nickname))
            if actor in names or (
                len(actor) >= 3 and any(unvoiced(actor) == unvoiced(name) for name in names)
            ):
                matches.append(side)
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def zoroark_caption(actor):
        return unvoiced(actor.removeprefix("相手ノ").strip("ー")) == unvoiced(normalized("ゾロアーク"))

    def has_illusion(self, sid):
        return "Illusion" in self.rules.species.get(sid, {}).get("abilities", {}).values()

    def foe_caption_species(self, actor, *, faint=False):
        name = actor.removeprefix("相手ノ").lstrip("ー")
        current = self.active["foe"]
        roster = list(dict.fromkeys(sid for sid in self.foe_preview if sid))
        if self.zoroark_caption(actor) and roster:
            forms = [sid for sid in roster if self.base(sid) == "zoroark"]
            if len(forms) == 1:
                return forms[0]
            if len(forms) > 1:
                return current if current in forms else None
        sid, score = self.match_caption_species(name, roster or None)
        if not sid and faint:
            # Short names are normally exact-only. For a faint announcement use
            # a single OCR substitution only when the preview has a unique match.
            targets = [current] if self.is_fainted("foe", current) else []
            if len(name) >= 4:
                targets = roster
            aliases = self.lexicon.lookup.get("species", {})
            matches = []
            for candidate in targets:
                text = similar_kana(name)
                names = (*aliases.get(candidate, ()), *aliases.get(self.base(candidate), ()))
                for alias in map(similar_kana, names):
                    if self.is_fainted("foe", candidate) and not name.endswith("ー"):
                        alias = alias.rstrip("ー")
                    if len(text) >= 3 and len(text) == len(alias) and sum(a != b for a, b in zip(text, alias)) <= 1:
                        matches.append(candidate)
                        break
            if len(matches) == 1:
                sid, score = matches[0], .86
        if score < .86 or sid not in self.rules.species:
            return None
        if current and self.base(current) == self.base(sid):
            return current
        return self.hud_species("foe", sid)

    def match_caption_species(self, name, roster):
        sid, score = self.lexicon.match("species", name, roster)
        if sid or not roster:
            return sid, score
        base, score = self.lexicon.match("species", name, {self.base(sid) for sid in roster})
        forms = [sid for sid in roster if self.base(sid) == base]
        return (forms[0], score) if len(forms) == 1 else (None, 0)

    def resolve_caption_side(self, actor, *, named=False, known_foe=None):
        if not actor.startswith("相手ノ"):
            return self.confirmed_move_actor(actor)
        side = self.side_for(actor)
        current = self.active["foe"]
        sid = known_foe or self.foe_caption_species(actor)
        if not sid and named:
            return None
        if self.reveal_illusion(sid):
            return "foe"
        if current and not self.is_fainted("foe", current) and (
            not named or sid not in self.foe_preview or self.has_illusion(sid)
        ):
            return side
        if not sid or sid == current or self.is_fainted("foe", sid):
            return side if not self.is_fainted("foe", current) else None
        self.record_switch("foe", sid)
        return "foe"

    def active_caption_side(self, actor):
        side = self.side_for(actor)
        if side:
            return side
        # OCR can drop 「相手の」. Resolve the name against both active Pokémon.
        by_side = {side: {sid, self.base(sid)} for side, sid in self.active.items() if sid}
        if actor.startswith("味方ノ"):
            by_side.pop("foe", None)
            actor = actor.removeprefix("味方ノ")
        candidates = set().union(*by_side.values())
        sid, score = self.lexicon.match("species", actor, candidates)
        if not sid and "ノ" in actor and not actor.startswith(("相手ノ", "味方ノ")):
            # OCR can leave only part of a qualifier; the printed name must
            # still identify exactly one of the active Pokémon.
            sid, score = self.lexicon.match("species", actor.rsplit("ノ", 1)[1], candidates)
        matches = [side for side, ids in by_side.items() if sid in ids]
        return matches[0] if score >= .86 and len(matches) == 1 else None

    def confirmed_move_actor(self, actor):
        if not actor.startswith("相手ノ"):
            side = self.active_caption_side(actor)
            return None if side == "foe" and self.foe_switch_pending else side
        current = self.active["foe"]
        if current and not self.foe_switch_pending:
            sid, confidence = self.match_caption_species(actor.removeprefix("相手ノ"), {current})
            if sid and confidence >= .86:
                return "foe"
        return None

    def resolve_move(self, texts):
        """Resolve one subtitle against the current board and retain each supporting reading."""
        options = [(i, option) for i, text in enumerate(texts) if (option := caption_move(text, self.lexicon))]
        if not options:
            return None
        _, first = options[0]
        known = {option.move for _, option in options if option.confirmed}
        if not first.confirmed and len(known) > 1:
            options = options[:1]
        move = first.move
        if not first.confirmed and len(known) == 1:
            move = next(iter(known))
        compatible = [(i, option) for i, option in options if not option.move or option.move == move]
        actors = [(i, option.actor, side) for i, option in compatible
                  if (side := self.confirmed_move_actor(option.actor))]
        index, best = max(compatible, key=lambda pair: pair[1].score)
        sides = {side for _, _, side in actors}
        actor_index, actor, side = index, best.actor, None
        if len(sides) == 1:
            actor_index, actor, side = next((entry for entry in actors if entry[0] == index), actors[0])
        elif len(sides) > 1:
            actor = ""
        if best.confirmed and actor.startswith("相手ノ"):
            side = self.resolve_caption_side(actor, named=True)
        info = getattr(self.rules, "moves", {}).get(best.move, {})
        target_type = (move_target_type(best.move, info) or "normal") if best.confirmed else None
        target_side = None
        if side and target_type in {"self", "adjacentAllyOrSelf"}:
            target_side = side
        elif side and target_type in FOE_TARGETS:
            other = "foe" if side == "own" else "own"
            if self.active[other] and (other == "own" or not self.foe_switch_pending):
                target_side = other
        return ObservedMove(
            move=best.move, move_confirmed=best.confirmed, move_text=best.name, move_frame=index,
            actor_text=actor, side=side, pokemon=self.active.get(side), actor_frame=actor_index if side else None,
            target_type=target_type, target_side=target_side, target=self.active.get(target_side),
        )

    def foe_entering(self, sid):
        self.illusion_hit = None
        self.foe_entry_health = (sid, self.hp["foe"].get(sid), self.status["foe"].get(sid))

    def reveal_illusion(self, sid):
        current = self.active["foe"]
        if (not current or not sid or current == sid or self.illusion_hit != current
                or self.is_fainted("foe", current) or self.is_fainted("foe", sid)
                or sid not in self.foe_preview or not self.has_illusion(sid)):
            return False
        snapshot = self.foe_entry_health
        if snapshot and snapshot[0] == current:
            for table, previous in zip((self.hp["foe"], self.status["foe"]), snapshot[1:]):
                if previous is None:
                    table.pop(current, None)
                else:
                    table[current] = previous
        self.foe_entering(sid)
        self.active["foe"] = self.visible_active["foe"] = sid
        self.visible_hp["foe"] = None
        self.foe_hp_exact = False
        self.verified_foe_hp = None
        self.confirmed_hud.discard("foe")
        ref = self.ref("foe")
        self.lines.extend((f"|replace|{ref}|{self.species_name(sid)}, L50", f"|-end|{ref}|Illusion"))
        return True

    def record_switch(self, side, sid):
        if side == "foe":
            self.foe_switch_pending = False
            self.foe_entering(sid)
            self.foe_hp_exact = False
            self.verified_foe_hp = None
        else:
            self.pending_pivot = None
            self.own_forms[self.team_member(sid)] = sid
            self.moves.clear()
            self.mega = None
        self.active[side] = self.visible_active[side] = sid
        self.visible_hp[side] = self.hp[side].get(sid)
        self.confirmed_hud.discard(side)
        self.lines.append(f"|switch|{self.ref(side)}|{self.species_name(sid)}, L50|{self.condition(side, sid) or ''}")

    def record_mega(self, side, sid):
        previous = self.active[side]
        for values in (self.hp[side], self.status[side]):
            if previous in values:
                values.setdefault(sid, values[previous])
        self.lines.append(f"|detailschange|{self.ref(side, previous)}|{self.species_name(sid)}, L50")
        self.active[side] = self.visible_active[side] = sid
        if side == "own":
            self.own_mega = True
            self.own_forms[self.team_member(sid)] = sid
            self.moves.clear()
            self.mega = None

    def base(self, sid):
        info = self.rules.species.get(sid, {})
        return next((key for key, entry in self.rules.species.items()
                     if entry["name"] == info.get("baseSpecies")), sid)

    def slot_id(self, sid):
        return self.base(sid) if getattr(self.rules, "species", {}).get(sid, {}).get("isMega") else sid

    def is_fainted(self, side, sid):
        return self.slot_id(sid) in self.fainted[side]

    def team_member(self, sid):
        return sid if sid in self.team_by_species else self.base(sid)

    def hud_species(self, side, sid):
        if self.rules.species[sid].get("isMega"):
            return sid
        roster = self.team_by_species if side == "own" else self.foe_preview
        if sid in roster:
            return sid
        matches = [item for item in roster if item and self.base(item) == self.base(sid)]
        return matches[0] if len(matches) == 1 else sid

    def condition(self, side, sid):
        if self.is_fainted(side, sid):
            return "0 fnt"
        hp = self.hp[side].get(sid)
        if side == "own" and isinstance(hp, list):
            numerator, denominator = hp
        elif side == "foe" and isinstance(hp, int):
            numerator, denominator = max(1, hp), 100
        else:
            return None
        status = self.status[side].get(sid)
        return f"{numerator}/{denominator}" + (f" {status}" if status and status != "none" else "")

    def apply(self, scene, values, event_id, video_ms=None, *, foe_hp_exact=False):
        previous = self.scene
        was_forced = self.forced_switch()
        self.scene = scene
        if scene in {"vs", "continue"}:
            self.match_stats.update({key: values[key] for key in MATCH_STATS if values.get(key) is not None})
            if scene == "vs":
                return
        if scene in POST_MATCH | {"disconnect", "end"}:
            self.source_ended = True
            self.pending_pivot = self.illusion_hit = None
            if scene == "disconnect":
                self.verified_foe_hp = None
            if self.started and scene == "disconnect":
                self.gaps[f"capture:{event_id}"] = "映像断の間に起きた行動を確認してください"
                self.lines.append("|-pokezero|protect_unknown")
            if scene == "result" and "result" in values:
                self.result = values.get("result")
            elif scene == "continue" and self.result is None:
                self.result = values.get("result")
            return
        self.source_ended = False
        if scene == "unknown":
            self.confirmed_hud.clear()
            self.read_hud(values, display_only=True, foe_hp_exact=foe_hp_exact)
            return
        if scene in STANDBY:
            foe = [values.get(f"foe_preview.{i}") for i in SLOTS]
            own = [values.get(f"own_preview.{i}") for i in SLOTS]
            if all(foe) and len(set(foe)) == 6:
                self.foe_preview = foe
            elif len(self.foe_preview) != 6 or not all(self.foe_preview):
                previous_foe = self.foe_preview or [None] * len(foe)
                self.foe_preview = [seen or prior for seen, prior in zip(foe, previous_foe)]
            if all(own):
                verified = len(set(own)) == 6 and set(own) == set(self.team_by_species)
                if verified or scene == "preview":
                    self.own_verified = verified
                    self.own_preview = own if verified else []
                elif self.own_preview:
                    own = self.own_preview
            if self.own_preview and all(sid is None or sid == registered for sid, registered in zip(own, self.own_preview)):
                own = self.own_preview
            ordered = [(values.get(f"pick.{i}"), sid) for i, sid in enumerate(own, 1)
                       if values.get(f"pick.{i}") in (1, 2, 3)]
            indexed = dict(ordered)
            if (len(ordered) == len(indexed) == 3 and len(set(indexed.values())) == 3
                    and set(indexed.values()) <= self.team_by_species.keys()
                    and (scene == "preview_done" or self.selection_source != "preview_done")):
                self.picked = [indexed[i] for i in (1, 2, 3)]
                self.selection_source = scene
            return
        if scene == "history":
            self.recover_history(values.get("message", ""), event_id)
            return
        if (scene in CHOICE_SCENES | {"animation"} and not self.started and self.active["own"] is None
                and self.own_verified and self.picked and self.selection_source in STANDBY):
            lead = self.picked[0]
            visible = values.get("own.active")
            if visible is None or self.team_member(visible) == lead:
                self.record_switch("own", lead)
        if scene == "animation":
            self.verified_foe_hp = None
            if not self.resolving or previous in {"switch", "forced"}:
                self.moves.clear()
                self.switches.clear()
                self.mega = None
                self.confirmed_hud.clear()
                self.animation_foe_hp = None
            self.resolving = True
            self.read_hud({key: value for key, value in values.items() if key.startswith("own.")})
            self.observe_animation(values, foe_hp_exact)
            if values.get("message"):
                return self.message(values["message"], event_id, video_ms, values.get("message_readings", ()),
                                    edited=values.get("message_edited", False))
            return
        elif scene in CHOICE_SCENES:
            if not self.forced_switch() and (not self.started or self.resolving and not was_forced):
                number = values.get("turn")
                self.turn = max(self.turn + 1, number or 0)
                self.verified_foe_hp = None
                self.switches.clear()
                self.lines.extend(["|upkeep|", f"|turn|{self.turn}"] if self.started else [f"|turn|{self.turn}"])
                self.started = True
                self.resolving = False
                self.last_caption = None
            if not self.forced_switch():
                self.pending_pivot = self.illusion_hit = None
            if (values.get("turn") or 0) > self.turn and not self.forced_switch():
                self.gaps[f"turn:{event_id}"] = "ターン番号が飛んだため、行動履歴を確認してください"
                self.turn = values["turn"]
                self.verified_foe_hp = None
                self.lines.append(f"|turn|{self.turn}")
                self.lines.append("|-pokezero|protect_unknown")
            if self.forced_switch():
                self.moves.clear()
                self.mega = None
            if scene in {"switch", "forced"} and previous in {"command", "moves"}:
                self.switches.clear()
        if scene in {"switch", "forced"} and not values.get("foe.active") and self.animation_foe_hp:
            sid, hp = self.animation_foe_hp
            if sid == self.active["foe"] and not self.is_fainted("foe", sid):
                self.read_hud({"foe.active": sid, "foe.hp": hp}, foe_hp_exact=True)
        elif scene in {"command", "moves"}:
            self.animation_foe_hp = None
        self.read_hud(values, foe_hp_exact=foe_hp_exact)
        if scene in {"moves", "command"}:
            self.read_moves(values, event_id)
        if scene in {"switch", "forced", "command"}:
            self.read_switches(values)

    def observe_animation(self, values, foe_hp_exact):
        sid = values.get("foe.active")
        hp = values.get("foe.hp")
        if (sid and sid == self.active["foe"] and hp and foe_hp_exact
                and not self.is_fainted("foe", sid)):
            self.animation_foe_hp = (sid, hp)
        for side in ("own", "foe"):
            sid = self.active[side]
            if sid is None or self.is_fainted(side, sid):
                continue
            if ability := values.get(f"{side}.ability"):
                self.reveal(side, sid, "ability", ability)
            if item := values.get(f"{side}.item"):
                self.reveal(side, sid, "item", item)

    def reveal(self, side, sid, kind, value, *, consumed=False):
        table = self.known_items if kind == "item" else self.known_abilities
        if table[side].get(sid) == value and not consumed:
            return
        table[side][sid] = value
        command = "enditem" if consumed else kind
        self.lines.append(f"|-{command}|{self.ref(side, sid)}|{value}")
        if side == "own":
            own = self.own_items if kind == "item" else self.own_abilities
            own[self.team_member(sid)] = "" if consumed else value

    def read_hud(self, values, *, display_only=False, foe_hp_exact=False):
        for side in ("own", "foe"):
            sid = values.get(f"{side}.active")
            if not sid or sid not in self.rules.species:
                continue
            sid = self.hud_species(side, sid)
            previous = self.active[side]
            if not display_only and self.rules.species.get(previous, {}).get("isMega") and sid == self.base(previous):
                sid = previous
            if self.is_fainted(side, sid):
                reading = values.get(f"{side}.hp")
                alive = (reading[0] > 0 if isinstance(reading, list) else type(reading) is int and reading > 0)
                if display_only or side not in self.pending_revival or not alive:
                    continue
                self.revive(side, sid, reading)
            if side == "foe":
                if not display_only:
                    self.foe_switch_pending = False
                self.reveal_illusion(sid)
            changed = self.visible_active[side] != sid
            if changed:
                self.visible_active[side] = sid
                self.confirmed_hud.discard(side)
            hp_before = self.condition(side, sid)
            hp = values.get(f"{side}.hp")
            if side == "foe":
                if changed:
                    self.verified_foe_hp = None
                if type(hp) is int:
                    if foe_hp_exact:
                        self.verified_foe_hp = (sid, hp)
                    elif self.verified_foe_hp is not None:
                        verified_sid, verified_hp = self.verified_foe_hp
                        # Small changes in gauge width during the same choice can be OCR fallback noise.
                        if sid == verified_sid and hp > 0 and abs(hp - verified_hp) <= 6:
                            hp, foe_hp_exact = verified_hp, True
                        else:
                            self.verified_foe_hp = None
            bar = values.get("own.hp_bar") if side == "own" else None
            if side == "own" and bar is not None:
                hp = self.own_hud_hp(sid, hp, bar, values)
            displayed = self.visible_hp[side]
            bar_disagrees = bar is not None and isinstance(displayed, list) and abs(
                100 * displayed[0] / displayed[1] - bar
            ) > 6
            if hp is not None:
                self.visible_hp[side] = hp
                if side == "foe":
                    self.foe_hp_exact = foe_hp_exact
            elif changed or (bar is not None and not isinstance(displayed, list)):
                self.visible_hp[side] = bar
                if side == "foe":
                    self.foe_hp_exact = False
            if hp is None and bar_disagrees:
                self.visible_hp[side] = bar
                self.confirmed_hud.discard(side)
            zero_hp = (side == "own" and isinstance(hp, list) and hp[0] == 0) or (side == "foe" and hp == 0)
            if display_only:
                if zero_hp:
                    self.faint(side, sid)
                continue
            if side == "foe" and previous != sid and hp is not None:
                self.foe_entering(sid)
            if hp is not None:
                self.hp[side][sid] = hp
                if self.scene in CHOICE_SCENES:
                    self.confirmed_hud.add(side)
            if (status := values.get(f"{side}.status")) is not None:
                self.status[side][sid] = status
            hp_after = self.condition(side, sid)
            if previous != sid and hp is not None and hp_after is not None:
                if previous and self.base(previous) == self.base(sid) and self.base(sid) != sid:
                    self.record_mega(side, sid)
                else:
                    self.active[side] = sid
                    self.lines.append(f"|switch|{self.ref(side)}|{self.species_name(sid)}, L50|{hp_after}")
                if side == "own":
                    self.pending_pivot = None
                    self.own_forms[self.team_member(sid)] = sid
                    self.moves.clear()
                    self.mega = None
            elif previous == sid and hp_after and hp_before != hp_after and not zero_hp:
                self.lines.append(f"|-sethp|{self.ref(side)}|{hp_after}")
            if zero_hp:
                self.faint(side, sid)

    def own_hud_hp(self, sid, hp, bar, values):
        if hp is not None and not isinstance(hp, list):
            return hp
        if hp and abs(100 * hp[0] / hp[1] - bar) <= 8:
            return hp
        mon = self.team_by_species.get(self.team_member(sid))
        if mon is None:
            return None
        maximum = self.rules.stat(mon.species, "hp", mon.points[0], mon.nature)
        digits = {values.get(key) for key in ("own.current_hp", "own.current_hp_alt")}
        if hp and hp[1] == maximum and hp[0] in digits:
            return hp
        plausible = {n for n in digits if type(n) is int and 0 <= n <= maximum
                     and abs(100 * n / maximum - bar) <= 4}
        return [plausible.pop(), maximum] if len(plausible) == 1 else None

    def read_moves(self, values, event_id):
        for i in range(1, 5):
            if f"move.{i}.id" not in values and f"move.{i}.enabled" not in values:
                continue
            sid = values.get(f"move.{i}.id")
            enabled = values.get(f"move.{i}.enabled")
            pp = values.get(f"move.{i}.pp")
            self.moves[i] = (sid, enabled, pp)
            if sid and pp and self.active["own"] and self.active["own"] == self.visible_active["own"]:
                slot = self.team_member(self.active["own"])
                key = slot, sid
                before = self.pp.get(key)
                if (self.pp_turn.get(key) == self.turn - 1 and before and before[1] == pp[1]
                        and pp[0] < before[0]):
                    self.note_pp_change(slot, sid, before, pp, event_id)
                self.pp[key], self.pp_turn[key] = pp, self.turn
        if "mega.enabled" in values:
            self.mega = values["mega.enabled"]

    def note_pp_change(self, slot, move, before, after, event_id):
        for label in reversed(self.event_labels):
            if label["turn"] < self.turn - 1:
                break
            candidate = label.get("candidate")
            if not candidate or label["turn"] != self.turn - 1 or candidate["move"] != move:
                continue
            if candidate["side"] == "foe" or (candidate["pokemon"] and self.team_member(candidate["pokemon"]) != slot):
                continue
            candidate["pp_evidence"] = {"pokemon": slot, "before": before, "after": after, "observation": event_id}
            key = f"ocr:{label['id']}"
            if key in self.gaps:
                self.gaps[key] += f" · 自分のPP {before[0]}→{after[0]}"

    def read_switches(self, values):
        menu = self.scene in {"switch", "forced"}
        reported = {i: self.team_member(values[f"bench.{i}.id"]) for i in range(1, 4) if values.get(f"bench.{i}.id")}
        max_hp = {}
        for i in range(1, 4):
            species = reported.get(i)
            hp = values.get(f"bench.{i}.hp")
            enabled = values.get(f"bench.{i}.enabled")
            faint = values.get(f"bench.{i}.fainted")
            if menu and species is None and hp is not None and len(self.picked) == 3:
                if not max_hp and hasattr(self.rules, "stat"):
                    max_hp = {sid: self.rules.stat(mon.species, "hp", mon.points[0], mon.nature)
                              for sid in self.picked if (mon := self.team_by_species.get(sid)) is not None}
                candidates = [sid for sid, maximum in max_hp.items() if maximum == hp[1] and sid not in reported.values()]
                if len(candidates) == 1:
                    species = reported[i] = candidates[0]
            if menu and i in self.switches:
                prior, prior_enabled = self.switches[i]
                if species is None and prior and prior not in reported.values():
                    species = prior
                if species == prior and hp is None and faint is None and enabled is None:
                    enabled = prior_enabled
            if not species and enabled is None and f"bench.{i}.id" not in values:
                continue
            if species:
                if hp is not None:
                    if menu and hp[0] and "own" in self.pending_revival:
                        self.revive("own", species, hp)
                    active = self.active["own"]
                    if menu and hp[0] and species == self.team_member(active):
                        self.read_hud({"own.active": active, "own.hp": hp})
                    else:
                        self.hp["own"][species] = hp
                fainted = faint is True or (hp is not None and hp[0] == 0)
                if fainted:
                    self.faint("own", species)
                    enabled = False
                elif enabled is None and menu and hp is not None:
                    enabled = not fainted and species != self.team_member(self.active["own"])
            self.switches[i] = (species, enabled)
        seen = [sid for sid, _ in self.switches.values() if sid]
        if len(seen) == 3 and len(set(seen)) == 3 and all(s in self.team_by_species for s in seen):
            if set(self.picked) != set(seen):
                self.picked = seen
                self.selection_source = "switch"

    def faint(self, side, sid):
        if self.is_fainted(side, sid):
            return False
        self.fainted[side].add(self.slot_id(sid))
        last_hp = self.hp[side].get(sid)
        self.hp[side][sid] = [0, last_hp[1]] if side == "own" and isinstance(last_hp, list) else 0
        if self.slot_id(self.visible_active[side]) == self.slot_id(sid):
            self.visible_hp[side] = self.hp[side][sid]
            self.confirmed_hud.discard(side)
        if self.slot_id(self.active[side]) == self.slot_id(sid):
            if side == "own":
                self.pending_pivot = None
            else:
                self.illusion_hit = None
            self.lines.append(f"|faint|{self.ref(side)}")
        return True

    def revive(self, side, sid, hp=None):
        base = self.slot_id(sid)
        if base not in self.fainted[side]:
            return False
        form = self.own_forms.get(base, sid) if side == "own" else self.active[side]
        related = {base, sid, form} if self.slot_id(form) == base else {base, sid}
        if hp is None:
            known = next((self.hp[side][mon] for mon in related
                          if isinstance(self.hp[side].get(mon), list)), None)
            hp = [known[1] // 2, known[1]] if known else 50 if side == "foe" else None
        self.pending_revival.discard(side)
        self.fainted[side].remove(base)
        for mon in related:
            self.hp[side][mon] = hp
        health = self.condition(side, sid) or ""
        who = "p1" if side == "own" else "p2"
        self.lines.append(f"|-heal|{who}: {base}|{health}|[from] move: Revival Blessing")
        return True

    def message(self, raw, event_id, video_ms=None, readings=(), *, edited=False):
        if not raw or not battle_text(raw):
            return None
        entering = opponent_sendout(raw)
        texts = [r if isinstance(r, str) else r["text"] for r in readings]
        action = None if entering else self.resolve_move(texts or [raw])
        if action and readings:
            frame = action.evidence_frame
            raw = texts[frame]
            reading = readings[frame]
            if isinstance(reading, dict) and reading.get("video_ms") is not None:
                video_ms = max(video_ms or 0, reading["video_ms"])

        text = battle_text(raw)
        self.seen_history.append(text)
        before = len(self.lines)
        if entering:
            event = self.foe_sendout(entering)
        elif action and action.move_confirmed:
            event = self.record_move(action, text, event_id, video_ms)
        else:
            event = self.parse_message(text, video_ms)
        if event == "duplicate":
            return action

        if not event or event == "unknown":
            reason = raw
            if action:
                if self.repeated_caption(("unresolved_move", action.actor_text, action.move_text), video_ms):
                    return action
                who = self.lexicon.label("species", action.pokemon) if action.pokemon else "使用者を確認"
                name = self.lexicon.label("move", action.move) if action.move else action.move_text or "判読不能"
                reason = f"{who} · {name}" + ("" if action.move_confirmed else "（技名を確認）")
                self.lines.append("|-pokezero|protect_unknown")
            self.gaps[f"ocr:{event_id}"] = reason
            event = "unknown"
        elif event not in {"move", "boost", "unboost"}:
            self.last_caption = None

        label = {"id": event_id, "turn": self.turn, "text": raw, "kind": event}
        if action and event in {"move", "unknown"}:
            label["candidate" if event == "unknown" else "action"] = action.details(edited)
        if event in {"boost", "unboost"}:
            sign = 1 if event == "boost" else -1
            label["changes"] = [
                {"stat": stat, "label": STATS[stat][0], "stages": sign * int(amount)}
                for _, _, _, stat, amount in (line.split("|") for line in self.lines[before:]
                                               if line.startswith(("|-boost|", "|-unboost|")))
            ]
        self.event_labels.append(label)
        return action

    def foe_sendout(self, name):
        self.illusion_hit = None
        roster = {sid for sid in self.foe_preview if sid}
        sid, score = self.match_caption_species(name, roster) if roster else (None, 0.)
        if not sid or score < .86 or sid not in self.rules.species or self.is_fainted("foe", sid):
            self.foe_switch_pending = True
            self.last_caption = None
            self.confirmed_hud.discard("foe")
            return "unknown"
        if sid == self.active["foe"]:
            self.foe_switch_pending = False
            return "duplicate"
        self.record_switch("foe", sid)
        return "switch_notice"

    def repeated_caption(self, key, video_ms):
        previous = self.last_caption
        self.last_caption = (key, video_ms)
        return (previous is not None and previous[0] == key and previous[1] is not None and video_ms is not None
                and 0 <= video_ms - previous[1] <= 2000)

    def mega_message(self, actor, name):
        side = self.active_caption_side(actor)
        if not side:
            return "unknown"
        current = self.active[side]
        base = self.base(current)
        forms = {sid for sid, data in self.rules.species.items() if data.get("isMega") and self.base(sid) == base}
        sid, score = self.lexicon.match("species", name, forms)
        item_id = self.own_items.get(self.team_member(base)) if side == "own" else self.known_items["foe"].get(base)
        stones = getattr(self.rules, "items", {}).get(item_id, {}).get("megaStone") or {}
        expected = stones.get(self.species_name(base)) if isinstance(stones, dict) else None
        folded_name = similar_kana(name)
        variants = {form for form in forms if any(similar_kana(alias) in (
            folded_name + "x", folded_name + "y", folded_name + "z"
        ) for alias in self.lexicon.lookup.get("species", {}).get(form, ()))}
        if current == sid or current in variants:
            return "duplicate"
        if variants and score >= .86:
            # Some layouts/OCR omit the suffix. The confirmed stone resolves that ambiguity.
            sid = next((form for form in variants | {sid} if self.species_name(form) == expected), None)
        if not sid or score < .86:
            return "unknown"
        if self.rules.species.get(current, {}).get("isMega"):
            return "unknown"
        self.record_mega(side, sid)
        return "mega"

    def apply_move_result(self, kind, value):
        for line in reversed(self.lines):
            if line.startswith(("|turn|", "|switch|", "|replace|", "|-pokezero|protect_unknown")):
                break
            if line.startswith(f"|-{kind}|"):
                return "duplicate"
            if not line.startswith("|move|"):
                continue
            _, _, actor, move, target = line.split("|")
            if kind == "hitcount":
                hits = getattr(self.rules, "moves", {}).get(move, {}).get("multihit")
                maximum = hits[-1] if isinstance(hits, list) and hits else hits
                if not target or type(maximum) is not int or value > maximum:
                    return "unknown"
                self.lines.append(f"|-hitcount|{target}|{value}")
            else:
                if value:
                    side = self.active_caption_side(value)
                    if not side or target and self.ref(side) != target:
                        return "unknown"
                    if not target:
                        target = self.ref(side)
                if kind == "immune" and not target:
                    return "unknown"
                self.lines.append(f"|-miss|{actor}|{target}" if kind == "miss" else f"|-immune|{target}")
            return kind
        return "unknown"

    def record_move(self, action, text, event_id, video_ms):
        side, move = action.side, action.move
        if not side:
            if action.actor_text.startswith("相手ノ") and self.last_caption and video_ms is not None:
                key, previous_ms = self.last_caption
                if (key == ("move", self.ref("foe"), move) and previous_ms is not None
                        and 0 <= video_ms - previous_ms <= 2000):
                    return "duplicate"
            return "unknown"
        ref = self.ref(side, action.pokemon)
        if self.repeated_caption(("move", ref, move), video_ms):
            return "duplicate"
        info = getattr(self.rules, "moves", {}).get(move, {})
        targets_foe = action.target_type in FOE_TARGETS
        target = self.ref(action.target_side, action.target) if action.target else ""
        if targets_foe and not target:
            self.gaps[f"target:{event_id}"] = f"{self.lexicon.label('move', move)}の対象を確認"
        self.lines.append(f"|move|{ref}|{move}|{target}")
        if side == "foe":
            uses = self.foe_used_pp.setdefault(self.active[side], {})
            pressure = self.own_abilities.get(self.team_member(self.active["own"])) == "pressure"
            uses[move] = uses.get(move, 0) + 1 + int(pressure and targets_foe)
        failed = "シカシ" in text or "失敗" in text
        if move == "revivalblessing" and not failed:
            self.pending_revival.add(side)
        if side == "own":
            if not failed and info.get("selfSwitch") is True:
                self.pending_pivot = (move, self.team_member(self.active["own"]))
            if not failed and targets_foe and not self.foe_switch_pending and info.get("category") in {"Physical", "Special"}:
                self.illusion_hit = self.active["foe"]
        elif self.pending_pivot:
            self.pending_pivot = None
        if move in {"protect", "detect", "spikyshield", "banefulbunker", "kingsshield", "silktrap", "obstruct", "burningbulwark"}:
            self.lines.append(f"|-fail|{ref}" if failed else f"|-singleturn|{ref}|Protect")
        elif move == "endure":
            self.lines.append(f"|-fail|{ref}" if failed else f"|-singleturn|{ref}|move: Endure")
        elif move in {"wideguard", "quickguard"}:
            cond = "Wide Guard" if move == "wideguard" else "Quick Guard"
            self.lines.append(f"|-fail|{ref}" if failed else f"|-singleturn|{ref}|{cond}")
        return "move"

    def parse_message(self, text, video_ms=None):
        if mega := mega_caption(text):
            return self.mega_message(*mega)
        if result := move_result_caption(text):
            return self.apply_move_result(*result)
        if critical_caption(text):
            target = ""
            for line in reversed(self.lines):
                if line.startswith("|-crit|"):
                    return "duplicate"
                if line.startswith(("|turn|", "|switch|", "|replace|", "|-pokezero|protect_unknown")):
                    break
                if line.startswith("|move|"):
                    _, _, _, move, recipient = line.split("|")
                    category = getattr(self.rules, "moves", {}).get(move, {}).get("category")
                    if category in {"Physical", "Special"}:
                        target = recipient
                    break
            self.lines.append(f"|-crit|{target}")
            return "critical"
        if text.startswith("ユケッ"):
            name = text.removeprefix("ユケッ").strip("ー")
            active = self.active["own"]
            if active is None or self.started or self.pending_pivot or self.is_fainted("own", active):
                roster = self.picked or self.team_by_species
                nicknames = [sid for sid in roster if (mon := self.team_by_species.get(sid))
                             and mon.nickname and battle_text(mon.nickname) == name]
                sid, score = self.match_caption_species(name, roster)
                if len(nicknames) == 1:
                    sid, score = nicknames[0], 1
                elif score < .86 and "ノ" in name:
                    sid, score = self.match_caption_species(name.rsplit("ノ", 1)[-1], roster)
                form = self.own_forms.get(sid, sid)
                if (sid and score >= .86 and sid != self.team_member(active)
                        and not self.is_fainted("own", sid)):
                    self.record_switch("own", form)
            return "switch_notice"
        if text.startswith("相手") and any(token in text for token in ("クリ出シタ", "繰リ出シタ", "交代シタ")):
            self.illusion_hit = None
            return "switch_notice"
        prefixed = re.fullmatch(r"(相手ノ|味方ノ)?(.+?)ノ(.+?)(?:$|シカシ.+)", text)
        if prefixed:
            prefix, actor, body = prefixed.groups()
            actor_name = (prefix or "") + actor
            boost = boost_caption(body)
            side = self.resolve_caption_side(actor_name, named=True) if boost else self.active_caption_side(actor_name)
            if boost:
                stats, amount = boost
                if not side or amount is None:
                    return "unknown"
                ref = self.ref(side)
                if self.repeated_caption(("stat", ref, stats, amount), video_ms):
                    return "duplicate"
                direction = "boost" if amount > 0 else "unboost"
                for stat in stats:
                    self.lines.append(f"|-{direction}|{ref}|{stat}|{abs(amount)}")
                return direction
            if side and self.last_caption and (partial := re.fullmatch(r"(攻|防)[カガ](上ガッタ|下ガッタ)", body)):
                previous, previous_ms = self.last_caption
                sign = 1 if partial[2] == "上ガッタ" else -1
                stats = ("atk", "spa") if partial[1] == "攻" else ("def", "spd")
                if (video_ms is not None and previous_ms is not None and 0 <= video_ms - previous_ms <= 2000
                        and any(previous == ("stat", self.ref(side), (stat,), sign) for stat in stats)):
                    return "duplicate"
            if side:
                ref = self.ref(side)
                if ability := self.lexicon.match("ability", body)[0]:
                    self.reveal(side, self.active[side], "ability", ability)
                    return "ability"
                if item_match := re.fullmatch(r"(.+?)(ヲ食ベタ|ヲツカッタ|ガ発動シタ|ヲ失ッタ)", body):
                    name, action = item_match.groups()
                    if item := self.lexicon.match("item", name)[0]:
                        consumed = action in {"ヲ食ベタ", "ヲ失ッタ"}
                        self.reveal(side, self.active[side], "item", item, consumed=consumed)
                        return "item"
        for suffix in ("ハ倒レタ", "ガ倒レタ", "ハタオレタ", "ガタオレタ"):
            if text.endswith(suffix):
                actor = text.removesuffix(suffix)
                foe = self.foe_caption_species(actor, faint=True) if actor.startswith("相手ノ") else None
                if self.is_fainted("foe", foe):
                    return "duplicate"
                side = self.resolve_caption_side(actor, named=True, known_foe=foe)
                if side:
                    return "faint" if self.faint(side, self.active[side]) else "duplicate"
                return "unknown"
        if revived := re.fullmatch(rf"(相手ノ)?(.+?)[ハガ](?:{'|'.join(REVIVE_ENDINGS)})", text):
            side = "foe" if revived[1] else "own"
            roster = (self.picked or self.team_by_species) if side == "own" else (self.foe_preview or self.fainted[side])
            sid, confidence = self.match_caption_species(revived[2], roster)
            if sid and confidence >= .86 and self.revive(side, sid):
                return "revive"
            if sid and self.condition(side, sid):
                return "duplicate"
            return "unknown"
        if match := re.fullmatch(r"(.+?)[ハガ](.+)", text):
            actor, body = match.groups()
            if side := self.side_for(actor):
                for alias, status in STATUS.items():
                    if body.startswith(alias) and ("ニナッタ" in body or "治ッタ" in body or "ガ解ケタ" in body):
                        cured = "治ッタ" in body or "ガ解ケタ" in body
                        self.status[side][self.active[side]] = "none" if cured else status
                        self.lines.append(f"|-{'curestatus' if cured else 'status'}|{self.ref(side)}|{status}")
                        return "status"
        ended = any(word in text for word in ("止ンダ", "ヤンダ", "弱マッタ", "消エタ", "元ニ戻ッタ", "オサマッタ", "ナクナッタ"))
        started = any(word in text for word in ("降リ始", "フリハジ", "吹キ始", "強クナッタ", "広ガッタ", "張", "展開", "吹キ出", "マキビシ"))
        if ended or started:
            for alias, weather in WEATHER.items():
                if alias in text:
                    self.lines.append(f"|-weather|{'none' if ended else weather}")
                    return "weather"
            for alias, (kind, name) in EFFECTS.items():
                if alias not in text:
                    continue
                suffix = "end" if ended else "start"
                if kind == "field":
                    self.lines.append(f"|-field{suffix}|move: {name}")
                elif any(normalized(token) in text for token in ("相手", "味方", "自分")):
                    side = "p2" if normalized("相手") in text else "p1"
                    self.lines.append(f"|-side{suffix}|{side}: {side}|move: {name}")
                else:
                    return None
                return kind
        if any(token in text for token in ("クリ出シタ", "繰リ出シタ", "ユケッ", "交代シタ")):
            return "switch_notice"
        return None

    def recover_history(self, raw, event_id):
        rows = [line.strip() for line in raw.splitlines() if battle_text(line)]
        if not rows or not self.seen_history:
            return
        names = [battle_text(row) for row in rows]
        for count in range(min(len(names), len(self.seen_history), 6), 0, -1):
            suffix = self.seen_history[-count:]
            starts = [i for i in range(len(names) - count + 1) if names[i:i + count] == suffix]
            if len(starts) == 1:
                for i in range(starts[0] + count, len(rows)):
                    self.message(rows[i], f"{event_id}.{i}")
                break

    def forced_switch(self):
        return self.scene == "forced" or (self.scene == "switch" and self.pending_pivot is not None)

    def pivot_choices(self):
        if self.pending_pivot is None or len(self.picked) != 3:
            return []
        _, outgoing = self.pending_pivot
        unavailable = {self.team_member(sid) for sid, enabled in self.switches.values() if sid and enabled is False}
        unavailable.update(self.fainted["own"])
        return [sid for sid in self.picked if sid != outgoing and sid not in unavailable]

    def switch_targets(self):
        active = self.team_member(self.active["own"])
        if active is None:
            return []
        roster = self.picked or self.team_by_species
        return list(dict.fromkeys(sid for sid, enabled in self.switches.values()
                                  if enabled is True and sid in roster and sid != active and not self.is_fainted("own", sid)))

    def switch_choices(self):
        targets = set(self.switch_targets())
        return [("switch", [index], False) for index, sid in enumerate(self.own_order()) if sid in targets]

    def candidates(self):
        if self.scene not in CHOICE_SCENES:
            return [], False, "選択画面を待っています"
        if not self.own_verified or not self.team:
            return [], False, "自分のチームと画面の6体を確認してください"
        if self.scene == "preview":
            if len(self.foe_preview) != 6 or not all(self.foe_preview) or len(set(self.foe_preview)) != 6:
                unresolved = [str(i) for i, sid in enumerate(self.foe_preview, 1)
                              if not sid or self.foe_preview.count(sid) > 1]
                if unresolved:
                    return [], False, f"相手の上から {'・'.join(unresolved)} 枠目を認識できませんでした"
                return [], False, "相手の6枠が画面に入るまで待っています"
            from ninjask.choices import team_preview_choices
            request = {"side": {"pokemon": [{} for _ in self.team]}, "maxChosenTeamSize": 3}
            return [("team", [int(i) - 1 for i in choice.split()[1]], False)
                    for choice in team_preview_choices(request, game_type="singles")], True, ""
        switch_menu = self.scene in {"switch", "forced"}
        if not switch_menu and any(key.startswith(("capture:", "turn:")) for key in self.gaps):
            return [], False, "見逃した行動を確認してください"
        if not all(self.visible_active.values()):
            return [], False, "場にいるポケモンを確認してください"
        if len(self.picked) != 3 and self.scene != "moves":
            return [], False, "自分が選出した3体を確認してください"
        active, foe = self.active["own"], self.active["foe"]
        if self.is_fainted("foe", foe):
            return [], False, "相手の交代先を確認してください"
        forced = self.forced_switch()
        required_hud = {"foe"} if forced and self.is_fainted("own", active) else {"own", "foe"}
        if (
            required_hud - self.confirmed_hud
            or any(self.active[side] != self.visible_active[side] for side in required_hud)
            or not self.condition("own", active) or not self.condition("foe", foe)
        ):
            return [], False, "場にいるポケモンのHPを確認してください"
        if self.picked and self.team_member(active) not in self.picked:
            return [], False, "場のポケモンと選出した3体を照合できません"
        if not forced and self.is_fainted("own", active):
            return [], False, "交代先のポケモンを確認してください"
        mon = self.team_by_species.get(self.team_member(active))
        if mon is None:
            return [], False, "場にいるポケモンと登録チームを照合できません"
        options = []
        if not switch_menu and not forced:
            for move, enabled, pp in self.moves.values():
                if enabled is not True or pp and not pp[0]:
                    continue
                if move in mon.moves:
                    options.append(("move", [mon.moves.index(move)], False))
                    if self.mega is True and not self.own_mega:
                        options.append(("move", [mon.moves.index(move)], True))
                elif move == "struggle":
                    options.append(("struggle", [], False))
        if len(self.picked) == 3:
            options.extend(self.switch_choices())
        mega_item = bool(self.rules.items.get(mon.item, {}).get("megaStone"))
        complete = (not self.gaps and len(self.picked) == 3 and len(self.switches) == 3
                    and all(sid and enabled is not None for sid, enabled in self.switches.values())
                    and (switch_menu or forced or (len(self.moves) == len(mon.moves)
                         and all(move and enabled is not None for move, enabled, _ in self.moves.values())
                         and (not mega_item or self.mega is not None or self.own_mega))))
        if not options:
            return [], False, "使用可能な技か交代先を画面で確認してください"
        unique = list(dict.fromkeys((kind, tuple(args), mega) for kind, args, mega in options))
        return [(kind, list(args), mega) for kind, args, mega in unique], complete, ""

    def own_order(self):
        active = self.team_member(self.active["own"])
        known = self.picked or self.own_forms
        return [active, *[sid for sid in known if sid != active and sid in self.team_by_species]]

    def request(self, preview, revealed=None):
        order = list(self.team_by_species) if preview else self.own_order()
        pokemon = []
        for i, base in enumerate(order):
            mon = self.team_by_species[base]
            current = self.own_forms.get(base, base) if not preview else base
            view = (revealed or {}).get(current, {})
            maxhp = self.rules.stat(base, "hp", mon.points[0], mon.nature)
            stats = {stat: self.rules.stat(current, stat, mon.points[k], mon.nature)
                     for k, stat in enumerate(("hp", "atk", "def", "spa", "spd", "spe")) if k}
            condition = self.condition("own", base) or self.condition("own", current)
            if current != base and self.condition("own", current):
                condition = self.condition("own", current)
            pokemon.append({
                "ident": f"p1: {current}" if not view.get("name") else f"p1: {view['name']}",
                "details": f"{self.species_name(current)}, L50" + (f", {mon.gender}" if mon.gender else ""),
                "stats": stats, "condition": condition or f"{maxhp}/{maxhp}",
                "active": not preview and i == 0, "moves": mon.moves,
                "item": self.own_items[base], "ability": self.own_abilities[base], "baseAbility": mon.ability,
            })
        active = []
        if not preview:
            visible = []
            for move in self.team_by_species[order[0]].moves:
                if (pp := self.pp.get((order[0], move))) is not None:
                    visible.append({"id": move, "pp": pp[0], "maxpp": pp[1]})
            active = [{"moves": visible}]
        return json.dumps({"side": {"pokemon": pokemon}, "teamPreview": preview, "active": active})

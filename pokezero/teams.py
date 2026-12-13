"""Champions Singles (Reg M-C) team parsing, sanitization, and pool builder.

Supports:
- Packing/unpacking Showdown packed team strings
- Importing human-readable Showdown / Pokepaste / Champions stat-point pastes
- Splitting validated train/validation team pools via CLI (``python -m pokezero.teams``)
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import random
import re
from pathlib import Path
from typing import Any

from pokezero.catalog import load_format_json

DOUBLES_ONLY_MOVES: frozenset[str] = frozenset(
    {
        "followme",
        "ragepowder",
        "helpinghand",
        "wideguard",
        "quickguard",
        "allyswitch",
        "instruct",
        "coaching",
        "afteryou",
        "quash",
        "healpulse",
        "lifedew",
        "decorate",
        "spotlight",
        "craftyshield",
        "matblock",
        "aromaticmist",
        "holdhands",
        "gearup",
        "magneticflux",
        "floralhealing",
        "speedswap",
    }
)

_PASTE_STAT_MAP: dict[str, int] = {
    "hp": 0,
    "atk": 1,
    "def": 2,
    "spa": 3,
    "spd": 4,
    "spe": 5,
}
SPECIES_ALIASES: dict[str, tuple[str, ...]] = {
    "aegislashshield": ("aegislash",),
    "basculegionmale": ("basculegion",),
    "basculegionfemale": ("basculegionf",),
    "indeedeemale": ("indeedee",),
    "indeedeefemale": ("indeedeef",),
    "meowsticmale": ("meowstic",),
    "meowsticfemale": ("meowsticf",),
    "meowsticfemalemega": ("meowsticfmega", "meowsticf"),
    "meowsticmalemega": ("meowsticmmega", "meowsticmega", "meowstic"),
    "mimikyudisguised": ("mimikyu",),
    "morpekofullbelly": ("morpeko",),
    "palafinzero": ("palafin",),
    "taurospaldeaaquabreed": ("taurospaldeaaqua",),
    "taurospaldeablazebreed": ("taurospaldeablaze",),
    "taurospaldeacombatbreed": ("taurospaldeacombat",),
    "toxtricityamped": ("toxtricity",),
    "eiscueice": ("eiscue",),
    "lycanrocmidday": ("lycanroc",),
    "wishiwashisolo": ("wishiwashi",),
    "urshifusinglestrike": ("urshifu",),
    "oinkolognemale": ("oinkologne",),
    "oinkolognefemale": ("oinkolognef",),
    "dudunsparcetwosegment": ("dudunsparce",),
    "tatsugiricurly": ("tatsugiri",),
    "mausholdfamilyoffour": ("maushold",),
    "mausholdfour": ("maushold",),
    "polteageistphony": ("polteageist",),
    "sinistchaunremarkable": ("sinistcha",),
}
_TEAM_HEADER_RE = re.compile(r"^\s*===\s*\[?.*?\]?\s*===\s*$")
_NATURE_LINE_RE = re.compile(r"^\s*([A-Za-z]+)\s+Nature\s*$", re.IGNORECASE)
_EV_PAIR_RE = re.compile(r"(\d+)\s+(HP|Atk|Def|SpA|SpD|Spe)", re.IGNORECASE)


def _dex_team_problems(dex: Any, packed: str) -> list[str]:
    """Call ``dex.team_problems`` safely, catching ValueError on unknown entities."""
    if dex is None:
        return []
    try:
        return list(dex.team_problems(packed))
    except Exception as exc:
        return [str(exc)]


@functools.lru_cache(maxsize=8192)
def to_id(text: str) -> str:
    """Convert any Showdown entity name into lowercase alphanumeric ID."""
    return "".join(ch for ch in text.lower() if ch.isascii() and ch.isalnum())


@dataclasses.dataclass
class ParsedMon:
    """One Pokemon slot in a packed team."""

    nickname: str
    species: str
    item: str = ""
    ability: str = ""
    moves: list[str] = dataclasses.field(default_factory=list)
    nature: str = "Serious"
    points: list[int] = dataclasses.field(default_factory=lambda: [0, 0, 0, 0, 0, 0])
    gender: str = ""
    ivs: str = ""
    shiny: str = ""
    level: str = "50"
    misc: str = ""


def parse_packed_team(packed: str) -> list[ParsedMon]:
    """Parse a Showdown packed team string into ``ParsedMon`` objects."""
    mons: list[ParsedMon] = []
    for chunk in (c for c in packed.strip().split("]") if c.strip()):
        fields = chunk.split("|")
        while len(fields) < 12:
            fields.append("")
        nickname = fields[0]
        species = fields[1] if fields[1] else fields[0]
        item = fields[2]
        ability = fields[3]
        moves = [m for m in fields[4].split(",") if m]
        nature = fields[5] or "Serious"
        points = [0, 0, 0, 0, 0, 0]
        if fields[6]:
            for i, val in enumerate(fields[6].split(",")[:6]):
                if val.strip():
                    points[i] = int(val)
        mons.append(
            ParsedMon(
                nickname=nickname,
                species=species,
                item=item,
                ability=ability,
                moves=moves,
                nature=nature,
                points=points,
                gender=fields[7],
                ivs=fields[8],
                shiny=fields[9],
                level=fields[10] or "50",
                misc=fields[11],
            )
        )
    return mons


def serialize_packed_team(mons: list[ParsedMon]) -> str:
    """Serialize ``ParsedMon`` objects back to a Showdown packed team string."""
    chunks: list[str] = []
    for m in mons:
        sp = m.species or m.nickname
        if not m.nickname or to_id(m.nickname) == to_id(sp):
            nick_field, sp_field = sp, ""
        else:
            nick_field, sp_field = m.nickname, sp
        pts = ",".join(str(p) if p else "" for p in m.points[:6])
        if all(p == 0 for p in m.points[:6]):
            pts = ""
        moves_str = ",".join(m.moves[:4])
        lvl = m.level or "50"
        chunks.append(
            "|".join(
                [
                    nick_field,
                    sp_field,
                    m.item,
                    m.ability,
                    moves_str,
                    m.nature,
                    pts,
                    m.gender,
                    m.ivs,
                    m.shiny,
                    lvl,
                    m.misc,
                ]
            )
        )
    return "]".join(chunks)


class TeamSetAugmentor:
    """Legal train-only human-set shuffle + light 1-slot swap for Belief de-memorization."""

    def __init__(
        self,
        human_teams: list[str],
        format_data: dict[str, Any] | None = None,
        extra_mons: list[ParsedMon] | None = None,
    ) -> None:
        self.base_species_map: dict[str, str] = {}
        if isinstance(format_data, dict):
            sp_obj = format_data.get("species")
            entries = sp_obj.values() if isinstance(sp_obj, dict) else (sp_obj or [])
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                sid = to_id(str(entry.get("id") or entry.get("name") or ""))
                if not sid:
                    continue
                bsp = to_id(str(entry.get("baseSpecies") or sid))
                self.base_species_map[sid] = bsp or sid

        self.sets_by_species: dict[str, list[ParsedMon]] = collections.defaultdict(list)
        self.all_mons: list[ParsedMon] = []
        seen_sigs: set[tuple[str, tuple[str, str, tuple[str, ...]]]] = set()
        for packed in human_teams:
            for mon in parse_packed_team(packed):
                sid = to_id(mon.species)
                if not sid:
                    continue
                self.sets_by_species[sid].append(mon)
                self.all_mons.append(mon)
                seen_sigs.add((sid, self._set_sig(mon)))
        for mon in extra_mons or ():
            sid = to_id(mon.species)
            if not sid:
                continue
            key_m = (sid, self._set_sig(mon))
            if key_m in seen_sigs:
                continue
            seen_sigs.add(key_m)
            cloned = self._clone_mon(mon)
            self.sets_by_species[sid].append(cloned)
            self.all_mons.append(cloned)

    def _base_sp(self, species: str) -> str:
        sid = to_id(species)
        return self.base_species_map.get(sid, sid)

    @staticmethod
    def _set_sig(mon: ParsedMon) -> tuple[str, str, tuple[str, ...]]:
        return (
            to_id(mon.item),
            to_id(mon.ability),
            tuple(sorted(to_id(mv) for mv in mon.moves)),
        )

    @staticmethod
    def _clone_mon(mon: ParsedMon) -> ParsedMon:
        return dataclasses.replace(mon, moves=list(mon.moves), points=list(mon.points))

    def augment_team(
        self,
        packed_team: str,
        rng: Any,
        *,
        set_shuffle_prob: float = 0.50,
        slot_swap_prob: float = 0.25,
        dex: Any | None = None,
    ) -> tuple[str, int, int, bool]:
        """Return ``(augmented_packed, n_shuffled, n_swapped, fell_back)``."""
        if (float(set_shuffle_prob) <= 0.0 and float(slot_swap_prob) <= 0.0) or not self.all_mons:
            return packed_team, 0, 0, False
        mons = parse_packed_team(packed_team)
        if len(mons) < 3:
            return packed_team, 0, 0, False

        used_items: collections.Counter[str] = collections.Counter(
            to_id(m.item) for m in mons if to_id(m.item)
        )
        used_base_sp = {self._base_sp(m.species) for m in mons}

        n_shuffled = 0
        if float(set_shuffle_prob) > 0.0:
            for i_np in rng.permutation(len(mons)):
                i = int(i_np)
                if rng.random() >= float(set_shuffle_prob):
                    continue
                cur = mons[i]
                sid = to_id(cur.species)
                cands = self.sets_by_species.get(sid)
                if not cands or len(cands) < 2:
                    continue
                old_item = to_id(cur.item)
                old_sig = self._set_sig(cur)
                if old_item and used_items[old_item] > 0:
                    used_items[old_item] -= 1
                picked: ParsedMon | None = None
                for _attempt in range(16):
                    cand = cands[int(rng.integers(len(cands)))]
                    cand_item = to_id(cand.item)
                    if not cand_item or used_items[cand_item] == 0:
                        picked = cand
                        break
                if picked is not None:
                    new_mon = self._clone_mon(picked)
                    mons[i] = new_mon
                    new_item = to_id(new_mon.item)
                    if new_item:
                        used_items[new_item] += 1
                    if self._set_sig(new_mon) != old_sig:
                        n_shuffled += 1
                elif old_item:
                    used_items[old_item] += 1

        n_swapped = 0
        if float(slot_swap_prob) > 0.0 and rng.random() < float(slot_swap_prob):
            k = int(rng.integers(len(mons)))
            cur = mons[k]
            old_item = to_id(cur.item)
            old_bsp = self._base_sp(cur.species)
            if old_item and used_items[old_item] > 0:
                used_items[old_item] -= 1
            used_base_sp.discard(old_bsp)
            picked_swap: ParsedMon | None = None
            for _attempt in range(24):
                cand = self.all_mons[int(rng.integers(len(self.all_mons)))]
                cand_bsp = self._base_sp(cand.species)
                cand_item = to_id(cand.item)
                if cand_bsp in used_base_sp:
                    continue
                if cand_item and used_items[cand_item] > 0:
                    continue
                picked_swap = cand
                break
            if picked_swap is not None:
                new_mon = self._clone_mon(picked_swap)
                mons[k] = new_mon
                new_item = to_id(new_mon.item)
                if new_item:
                    used_items[new_item] += 1
                used_base_sp.add(self._base_sp(new_mon.species))
                n_swapped = 1
            else:
                if old_item:
                    used_items[old_item] += 1
                used_base_sp.add(old_bsp)

        if n_shuffled == 0 and n_swapped == 0:
            return packed_team, 0, 0, False

        out = serialize_packed_team(mons)
        if dex is not None and _dex_team_problems(dex, out):
            return packed_team, 0, 0, True
        return out, n_shuffled, n_swapped, False


def _normalize_champions_points(raw: list[int], max_single: int = 32, max_total: int = 66) -> list[int]:
    """Accept Champions stat points directly or convert Gen 9 EVs (0..252, sum<=510)."""
    pts = [max(0, int(x)) for x in raw[:6]]
    while len(pts) < 6:
        pts.append(0)
    if all(p <= max_single for p in pts) and sum(pts) <= max_total:
        return pts
    # Standard Gen 9 EVs -> Champions stat points (approx ev / 8).
    scaled = [min(max_single, (p + 4) // 8) if p > 0 else 0 for p in pts]
    while sum(scaled) > max_total:
        idx = max(range(6), key=lambda k: scaled[k])
        scaled[idx] -= 1
    return scaled


class FormatHelper:
    """Fast lookup index over exported Showdown format JSON (+ optional ``ninjask.Dex``)."""

    def __init__(self, format_data: dict[str, Any], dex: Any = None) -> None:
        self.format_data = format_data
        self.dex = dex
        self.species_by_id: dict[str, dict[str, Any]] = {}
        self.species_name_map: dict[str, str] = {}
        self.base_legal_species: list[str] = []
        for s in format_data.get("species") or []:
            sid = to_id(str(s.get("id") or ""))
            self.species_by_id[sid] = s
            self.species_name_map[sid] = sid
            self.species_name_map[to_id(str(s.get("name") or sid))] = sid
            if not s.get("battleOnly"):
                self.base_legal_species.append(sid)

        self.moves_by_id: dict[str, dict[str, Any]] = {}
        self.move_name_map: dict[str, str] = {}
        for m in format_data.get("moves") or []:
            mid = to_id(str(m.get("id") or ""))
            self.moves_by_id[mid] = m
            self.move_name_map[mid] = mid
            self.move_name_map[to_id(str(m.get("name") or mid))] = mid

        self.abilities_by_id: dict[str, dict[str, Any]] = {}
        self.ability_name_map: dict[str, str] = {}
        for a in format_data.get("abilities") or []:
            aid = to_id(str(a.get("id") or ""))
            self.abilities_by_id[aid] = a
            self.ability_name_map[aid] = aid
            self.ability_name_map[to_id(str(a.get("name") or aid))] = aid

        self.items_by_id: dict[str, dict[str, Any]] = {}
        self.item_name_map: dict[str, str] = {}
        self.mega_stones_by_base: dict[str, list[str]] = collections.defaultdict(list)
        for it in format_data.get("items") or []:
            iid = to_id(str(it.get("id") or ""))
            self.items_by_id[iid] = it
            self.item_name_map[iid] = iid
            self.item_name_map[to_id(str(it.get("name") or iid))] = iid
            ms = it.get("megaStone")
            if isinstance(ms, dict):
                for base_sp in ms.keys():
                    self.mega_stones_by_base[to_id(str(base_sp))].append(iid)

        self.natures: dict[str, dict[str, Any]] = {
            to_id(k): v for k, v in (format_data.get("natures") or {}).items()
        }
        self.learnsets: dict[str, list[str]] = {
            to_id(sp): [to_id(m) for m in mvs]
            for sp, mvs in (format_data.get("learnsets") or {}).items()
        }

        if dex is not None:
            self.supported_moves: set[str] | None = set(dex.generic_moves()) | set(
                dex.implemented_moves()
            )
            self.supported_abilities: set[str] | None = set(dex.supported_abilities())
            self.supported_items: set[str] | None = set(dex.supported_items())
        else:
            self.supported_moves = None
            self.supported_abilities = None
            self.supported_items = None

    def resolve_species(self, raw: str) -> str:
        k = to_id(raw)
        if k in self.species_name_map:
            return self.species_name_map[k]
        if k in SPECIES_ALIASES:
            for cand in SPECIES_ALIASES[k]:
                if cand in self.species_by_id:
                    return cand
            return SPECIES_ALIASES[k][0]
        return k

    def resolve_move(self, raw: str) -> str:
        k = to_id(raw)
        return self.move_name_map.get(k, k)

    def resolve_ability(self, raw: str) -> str:
        k = to_id(raw)
        return self.ability_name_map.get(k, k)

    def resolve_item(self, raw: str) -> str:
        k = to_id(raw)
        return self.item_name_map.get(k, k)

    def base_species_key(self, species_raw: str) -> str:
        sid = self.resolve_species(species_raw)
        sp = self.species_by_id.get(sid)
        if sp and sp.get("baseSpecies"):
            return to_id(str(sp["baseSpecies"]))
        return sid

    def move_supported(self, mid: str) -> bool:
        if self.supported_moves is not None and mid not in self.supported_moves:
            return False
        if mid in DOUBLES_ONLY_MOVES:
            return False
        m = self.moves_by_id.get(mid)
        if m is None:
            return False
        target = str(m.get("target") or "normal")
        if target in ("adjacentAlly", "adjacentAllyOrSelf", "allies", "allyTeam"):
            return False
        return True


def _infer_mega_base_from_stone(
    raw_id: str,
    mega_map: dict[str, Any],
    helper: FormatHelper,
) -> str | None:
    """Infer base species ID from an item's ``megaStone`` map when mega species ID is absent."""
    cands = [helper.resolve_species(str(b)) for b in mega_map.keys()]
    cands = [c for c in cands if c in helper.species_by_id]
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    wants_female = "female" in raw_id or raw_id.endswith(("fmega", "fmegax", "fmegay", "fmegaz"))
    if wants_female:
        fem = [c for c in cands if c.endswith("f")]
        if fem:
            return fem[0]
    non_fem = [c for c in cands if not c.endswith("f")]
    return non_fem[0] if non_fem else cands[0]


def _normalize_battle_only_mon(mon: ParsedMon, helper: FormatHelper) -> ParsedMon:
    """Convert battle-only Mega Pokepastes (e.g. ``Lucario-Mega-Z``) to legal base sets."""
    raw_id = to_id(mon.species)
    sid = helper.resolve_species(mon.species)
    item_id = helper.resolve_item(mon.item) if mon.item else ""
    ab_id = helper.resolve_ability(mon.ability) if mon.ability else "noability"

    out = dataclasses.replace(
        mon,
        moves=[helper.resolve_move(mv) for mv in mon.moves],
        points=_normalize_champions_points(mon.points),
    )
    out.item = item_id
    out.ability = ab_id

    base_sid = sid
    sp = helper.species_by_id.get(sid)
    if sp and sp.get("battleOnly"):
        battle_only = sp["battleOnly"]
        base_raw = battle_only[0] if isinstance(battle_only, list) else battle_only
        cand_base = helper.resolve_species(str(base_raw))
        if cand_base in helper.species_by_id:
            base_sid = cand_base

        req_items_raw: list[str] = []
        if sp.get("requiredItem"):
            req_items_raw.append(str(sp["requiredItem"]))
        for x in sp.get("requiredItems") or []:
            req_items_raw.append(str(x))
        req_items = [
            helper.resolve_item(x)
            for x in req_items_raw
            if helper.resolve_item(x) in helper.items_by_id
        ]
        if req_items and out.item not in req_items:
            out.item = req_items[0]
    elif sid not in helper.species_by_id and item_id in helper.items_by_id:
        mega_map = helper.items_by_id[item_id].get("megaStone")
        if isinstance(mega_map, dict):
            inferred = _infer_mega_base_from_stone(raw_id, mega_map, helper)
            if inferred is not None:
                base_sid = inferred

    if base_sid in helper.species_by_id:
        if not out.nickname or to_id(out.nickname) in (raw_id, sid, base_sid):
            out.nickname = base_sid
        out.species = base_sid

        base_sp = helper.species_by_id[base_sid]
        base_abs = [
            helper.resolve_ability(str(v))
            for v in (base_sp.get("abilities") or {}).values()
            if v
        ]
        if helper.supported_abilities is not None:
            sup_abs = [a for a in base_abs if a in helper.supported_abilities]
            legal_abs = sup_abs if sup_abs else base_abs
        else:
            legal_abs = base_abs
        if legal_abs and out.ability not in legal_abs:
            out.ability = legal_abs[0]
    return out


def parse_showdown_paste(
    text: str,
    format_data: dict[str, Any] | None = None,
) -> list[ParsedMon]:
    """Parse one human-readable Showdown Pokepaste team into ``ParsedMon`` objects."""
    helper = FormatHelper(format_data) if format_data is not None else None
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", text.strip()) if b.strip()]
    mons: list[ParsedMon] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines or _TEAM_HEADER_RE.match(lines[0]):
            continue
        header = lines[0]
        if "@" in header:
            left, right = header.split("@", 1)
            item_raw = right.strip()
        else:
            left, item_raw = header, ""

        left = left.strip()
        gender = ""
        gm = re.search(r"\((M|F)\)\s*$", left, re.IGNORECASE)
        if gm:
            gender = gm.group(1).upper()
            left = left[: gm.start()].strip()

        sm = re.search(r"\(([^()]+)\)\s*$", left)
        if sm and left[: sm.start()].strip():
            nickname = left[: sm.start()].strip()
            species_raw = sm.group(1).strip()
        else:
            nickname = left
            species_raw = left

        ability_raw = "noability"
        level = "50"
        nature = "Serious"
        points = [0, 0, 0, 0, 0, 0]
        shiny = ""
        moves: list[str] = []

        for ln in lines[1:]:
            low = ln.lower()
            if low.startswith("ability:"):
                ability_raw = ln.split(":", 1)[1].strip()
            elif low.startswith("level:"):
                lvl = ln.split(":", 1)[1].strip()
                if lvl.isdigit():
                    level = lvl
            elif low.startswith("shiny:") and "yes" in low:
                shiny = "S"
            elif low.startswith("evs:") or low.startswith("stats:") or low.startswith("points:"):
                raw_pts = [0, 0, 0, 0, 0, 0]
                for val_str, key_str in _EV_PAIR_RE.findall(ln.split(":", 1)[1]):
                    idx = _PASTE_STAT_MAP[key_str.lower()]
                    raw_pts[idx] = int(val_str)
                points = _normalize_champions_points(raw_pts)
            elif low.startswith("ivs:") or low.startswith("tera type:"):
                continue
            elif m_nat := _NATURE_LINE_RE.match(ln):
                nature = m_nat.group(1).capitalize()
            elif ln.startswith("-") or ln.startswith("*"):
                mv_raw = ln[1:].strip()
                if mv_raw:
                    moves.append(helper.resolve_move(mv_raw) if helper else to_id(mv_raw))

        species_id = helper.resolve_species(species_raw) if helper else to_id(species_raw)
        item_id = (helper.resolve_item(item_raw) if helper else to_id(item_raw)) if item_raw else ""
        ability_id = helper.resolve_ability(ability_raw) if helper else to_id(ability_raw)

        mon = ParsedMon(
            nickname=species_id if to_id(nickname) == to_id(species_id) else nickname,
            species=species_id,
            item=item_id,
            ability=ability_id,
            moves=moves[:4],
            nature=nature,
            points=points,
            gender=gender,
            shiny=shiny,
            level=level,
        )
        if helper is not None:
            mon = _normalize_battle_only_mon(mon, helper)
        mons.append(mon)
    return mons


def parse_showdown_multi_paste(
    text: str,
    format_data: dict[str, Any] | None = None,
) -> list[list[ParsedMon]]:
    """Split a file containing one or more Pokepaste teams (``=== [...] ===`` or 6-mon chunks)."""
    sections: list[str] = []
    cur: list[str] = []
    for line in text.splitlines():
        if _TEAM_HEADER_RE.match(line):
            if any(x.strip() for x in cur):
                sections.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    if any(x.strip() for x in cur):
        sections.append("\n".join(cur))

    teams: list[list[ParsedMon]] = []
    for sec in sections:
        parsed = parse_showdown_paste(sec, format_data=format_data)
        if not parsed:
            continue
        if len(parsed) > 6 and len(parsed) % 6 == 0:
            for start in range(0, len(parsed), 6):
                teams.append(parsed[start : start + 6])
        else:
            teams.append(parsed)
    return teams


def _mega_ability_supported(sid: str, item_id: str, helper: FormatHelper) -> bool:
    """Return False if ``item_id`` Mega-evolves ``sid`` into a form with an unsupported ability."""
    if not item_id or helper.supported_abilities is None:
        return True
    it = helper.items_by_id.get(item_id)
    mega_map = it.get("megaStone") if it else None
    if not isinstance(mega_map, dict):
        return True
    mega_name = None
    for base_raw, target_raw in mega_map.items():
        if helper.resolve_species(str(base_raw)) == sid:
            mega_name = str(target_raw)
            break
    if not mega_name:
        return True
    mega_sp = helper.species_by_id.get(helper.resolve_species(mega_name))
    if not mega_sp:
        return True
    abilities = [
        helper.resolve_ability(str(v))
        for v in (mega_sp.get("abilities") or {}).values()
        if v
    ]
    if abilities and abilities[0] not in helper.supported_abilities:
        return False
    return True


def sanitize_singles_team(
    packed: str,
    helper: FormatHelper,
) -> str | None:
    """Resolve aliases, enforce legality/item clause, and strip unsupported entities on a team."""
    mons = parse_packed_team(packed)
    if len(mons) != 6:
        return None

    seen_base: set[str] = set()
    seen_items: set[str] = set()
    sanitized: list[ParsedMon] = []

    for orig in mons:
        mon = _normalize_battle_only_mon(orig, helper)
        sid = helper.resolve_species(mon.species)
        if sid not in helper.species_by_id or helper.species_by_id[sid].get("battleOnly"):
            return None
        base_k = helper.base_species_key(sid)
        if base_k in seen_base:
            return None
        seen_base.add(base_k)
        mon.species = sid
        if not mon.nickname or to_id(mon.nickname) in (to_id(orig.species), sid):
            mon.nickname = sid

        item_id = helper.resolve_item(mon.item) if mon.item else ""
        if item_id and (
            item_id not in helper.items_by_id
            or (helper.supported_items is not None and item_id not in helper.supported_items)
            or item_id in seen_items
            or not _mega_ability_supported(sid, item_id, helper)
        ):
            item_id = ""
        if item_id:
            seen_items.add(item_id)
        mon.item = item_id

        ab_id = helper.resolve_ability(mon.ability) if mon.ability else "noability"
        if helper.supported_abilities is not None and ab_id not in helper.supported_abilities:
            sp_abs = [
                helper.resolve_ability(str(v))
                for v in (helper.species_by_id[sid].get("abilities") or {}).values()
                if v
            ]
            legal_abs = [a for a in sp_abs if a in helper.supported_abilities]
            ab_id = legal_abs[0] if legal_abs else "noability"
        mon.ability = ab_id

        learn_set = set(helper.learnsets.get(sid) or [])
        kept: list[str] = []
        for m_raw in mon.moves:
            mid = helper.resolve_move(m_raw)
            if mid in kept or mid not in learn_set or not helper.move_supported(mid):
                continue
            if item_id == "assaultvest" and (helper.moves_by_id.get(mid) or {}).get("category") == "Status":
                continue
            kept.append(mid)
            if len(kept) >= 4:
                break
        if not kept:
            return None
        mon.moves = kept
        mon.points = _normalize_champions_points(mon.points)
        sanitized.append(mon)

    out_packed = serialize_packed_team(sanitized)
    if _dex_team_problems(helper.dex, out_packed):
        return None
    return out_packed


def import_pastes_file(
    path: str | Path,
    format_data: dict[str, Any],
    dex: Any = None,
) -> list[str]:
    """Import Showdown Pokepastes from a file or directory of ``*.txt`` files."""
    p = Path(path)
    files = sorted(p.rglob("*.txt")) if p.is_dir() else [p]
    helper = FormatHelper(format_data, dex=dex)
    out: list[str] = []
    parsed_n = 0
    clean_n = 0
    sanitized_n = 0
    dropped_n = 0
    reasons: collections.Counter[str] = collections.Counter()

    for fpath in files:
        text = fpath.read_text(encoding="utf-8")
        parsed_teams = parse_showdown_multi_paste(text, format_data=format_data)
        for team in parsed_teams:
            parsed_n += 1
            norm_team = [_normalize_battle_only_mon(m, helper) for m in team]
            packed = serialize_packed_team(norm_team)
            probs = _dex_team_problems(dex, packed)
            if not probs:
                out.append(packed)
                clean_n += 1
                continue
            for r in probs:
                reasons[r] += 1
            conv = sanitize_singles_team(packed, helper)
            if conv is not None:
                out.append(conv)
                sanitized_n += 1
            else:
                dropped_n += 1

    msg = (
        f"Imported {p}: parsed={parsed_n}, clean={clean_n}, "
        f"sanitized={sanitized_n}, dropped={dropped_n}"
    )
    if (sanitized_n or dropped_n) and reasons:
        msg += f" | top_reasons={reasons.most_common(5)}"
    print(msg)
    return out


def build_singles_pool(
    format_data: dict[str, Any],
    extra_teams: list[str] | None = None,
    val_ratio: float = 0.15,
    seed: int = 2026,
    dex: Any = None,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Build deduplicated, validated train & val Champions Singles team pools."""
    rng = random.Random(seed)
    helper = FormatHelper(format_data, dex=dex)
    pool: list[str] = []
    seen: set[str] = set()
    counts = {"imported": 0, "rejected": 0}

    for raw in extra_teams or []:
        raw = raw.strip()
        if not raw:
            continue
        if _dex_team_problems(dex, raw):
            counts["rejected"] += 1
            continue
        if raw in seen:
            continue
        seen.add(raw)
        pool.append(raw)
        counts["imported"] += 1

    shuffled = list(pool)
    rng.shuffle(shuffled)
    if len(shuffled) >= 2 and val_ratio > 0.0:
        val_n = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
    else:
        val_n = 0
    val_teams = shuffled[:val_n]
    train_teams = shuffled[val_n:]

    sp_counter: collections.Counter[str] = collections.Counter()
    mv_counter: collections.Counter[str] = collections.Counter()
    mega_teams = 0
    for t in pool:
        mons = parse_packed_team(t)
        has_mega = False
        for m in mons:
            sp_counter[m.species] += 1
            mv_counter.update(m.moves)
            it = helper.items_by_id.get(helper.resolve_item(m.item))
            if it and it.get("megaStone"):
                has_mega = True
        if has_mega:
            mega_teams += 1

    summary = {
        "total": len(pool),
        "train": len(train_teams),
        "val": len(val_teams),
        "counts": counts,
        "mega_teams": mega_teams,
        "unique_species": len(sp_counter),
        "unique_moves": len(mv_counter),
        "top_species": sp_counter.most_common(10),
        "top_moves": mv_counter.most_common(10),
    }
    return train_teams, val_teams, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build validated Champions Singles (Reg M-C) train/val team pools."
    )
    parser.add_argument("--format-json", required=True, help="Path to format JSON")
    parser.add_argument(
        "--extra-pastes",
        action="append",
        default=[],
        help="Optional Pokepaste text file(s) or directory to import",
    )
    parser.add_argument(
        "--extra-packed",
        action="append",
        default=[],
        help="Optional packed singles team file(s) to include",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-train", default="singles_pool_train.txt")
    parser.add_argument("--out-val", default="singles_pool_val.txt")
    parser.add_argument(
        "--verify-ninjask",
        action="store_true",
        help="Validate all teams using ninjask.Dex.team_problems",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fmt_path = Path(args.format_json)
    format_data = load_format_json(fmt_path)
    dex = None
    if args.verify_ninjask:
        import ninjask

        dex = ninjask.Dex.load(str(fmt_path))

    extra_teams: list[str] = []
    for p_path in args.extra_pastes:
        if Path(p_path).exists():
            extra_teams.extend(import_pastes_file(p_path, format_data, dex=dex))
    for p_path in args.extra_packed:
        if Path(p_path).exists():
            extra_teams.extend(
                ln.strip()
                for ln in Path(p_path).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            )

    train_teams, val_teams, summary = build_singles_pool(
        format_data=format_data,
        extra_teams=extra_teams,
        val_ratio=args.val_ratio,
        seed=args.seed,
        dex=dex,
    )
    if summary["total"] == 0:
        raise SystemExit(
            "ERROR: Singles team pool is empty! Check --extra-pastes or --extra-packed paths."
        )

    out_train = Path(args.out_train)
    out_val = Path(args.out_val)
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)
    out_train.write_text("\n".join(train_teams) + ("\n" if train_teams else ""), encoding="utf-8")
    out_val.write_text("\n".join(val_teams) + ("\n" if val_teams else ""), encoding="utf-8")

    print(
        f"Singles pool built: total={summary['total']} "
        f"(train={summary['train']}, val={summary['val']}) | "
        f"sources={summary['counts']} | mega_teams={summary['mega_teams']} | "
        f"unique_species={summary['unique_species']}, unique_moves={summary['unique_moves']}"
    )
    print("Top 10 species:", summary["top_species"])
    print("Top 10 moves:", summary["top_moves"])


if __name__ == "__main__":
    main()

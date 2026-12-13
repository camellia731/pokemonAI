"""Dex-index-aligned factual stat vectors and structured text for Poke-Zero.

Reads format JSON produced by ``Ninjask/refsim/export_format.js`` and constructs
four entity tables (``species``, ``move``, ``ability``, ``item``) whose indices
match ``ninjask.Dex`` and ``Tracker.encode_ids()`` 1-to-1:

- ``species``: ``0 = <unknown>``, ``1.. = dex.species_ids()``
- ``move``:    ``0 = <unknown>``, ``1.. = dex.move_ids()`` (appends ``struggle`` if absent)
- ``ability``: ``0 = <unknown>``, ``1.. = dex.ability_ids()`` (appends ``noability`` if absent)
- ``item``:    ``0 = <unknown>``, ``1 = <none>``, ``2.. = dex.item_ids()``
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

UNIVERSAL_SPECIES_COLS: tuple[int, ...] = (*range(6), *range(8, 26))
UNIVERSAL_MOVE_COLS: tuple[int, ...] = tuple(range(27))

CANONICAL_TYPES_18: tuple[str, ...] = (
    "Normal",
    "Fire",
    "Water",
    "Electric",
    "Grass",
    "Ice",
    "Fighting",
    "Poison",
    "Ground",
    "Flying",
    "Psychic",
    "Bug",
    "Rock",
    "Ghost",
    "Dragon",
    "Dark",
    "Steel",
    "Fairy",
)
_TYPE_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(CANONICAL_TYPES_18)}

SPECIES_STAT_DIM: int = 29
MOVE_STAT_DIM: int = 45
ABILITY_STAT_DIM: int = 6
ITEM_STAT_DIM: int = 8

SPECIAL_COUNTS: dict[str, int] = {
    "species": 1,
    "move": 1,
    "ability": 1,
    "item": 2,
}

_SYNTHETIC_STRUGGLE: dict[str, Any] = {
    "id": "struggle",
    "name": "Struggle",
    "type": "Normal",
    "category": "Physical",
    "basePower": 50,
    "accuracy": True,
    "pp": 1,
    "priority": 0,
    "target": "randomNormal",
    "flags": {"contact": 1, "protect": 1},
    "recoil": [1, 4],
    "shortDesc": "User loses 1/4 of its max HP as recoil. Deals typeless damage that ignores type immunities.",
}

_SYNTHETIC_NOABILITY: dict[str, Any] = {
    "id": "noability",
    "name": "No Ability",
    "rating": 0.0,
    "flags": {},
    "callbacks": [],
    "shortDesc": "Does nothing.",
}

_STAT_KEYS_ORDER: tuple[str, ...] = ("hp", "atk", "def", "spa", "spd", "spe")
_ABILITY_SWITCH_CALLBACKS: frozenset[str] = frozenset(
    {"onStart", "onSwitchIn", "onSwitchOut", "onPreStart"}
)
_ITEM_OFFENSE_CALLBACKS: frozenset[str] = frozenset(
    {
        "onBasePower",
        "onModifyAtk",
        "onModifySpA",
        "onModifySpe",
        "onModifyDef",
        "onModifySpD",
        "onModifyDamage",
    }
)
_ITEM_SURVIVAL_CALLBACKS: frozenset[str] = frozenset(
    {"onEat", "onAfterSetStatus", "onDamage", "onDamagingHit", "onTryHit"}
)


def _ratio_value(val: Any) -> float:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        num, den = val[0], val[1]
        if isinstance(num, (int, float)) and isinstance(den, (int, float)) and den > 0:
            r = float(num) / float(den)
            return r if math.isfinite(r) else 0.0
    return 0.0


def _collect_secondaries(entry: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    sec = entry.get("secondary")
    if isinstance(sec, dict):
        out.append(sec)
    secs = entry.get("secondaries")
    if isinstance(secs, list):
        out.extend(s for s in secs if isinstance(s, dict))
    return out


def _clean_desc(entry: dict[str, Any]) -> str:
    desc = entry.get("desc")
    short_desc = entry.get("shortDesc")
    desc_str = " ".join(desc.split()) if isinstance(desc, str) else ""
    short_str = " ".join(short_desc.split()) if isinstance(short_desc, str) else ""
    if desc_str and (len(desc_str) >= 12 or not short_str):
        return desc_str
    return short_str or desc_str


def encode_species_stats(entry: dict[str, Any]) -> np.ndarray:
    """Build a 29-dim float32 stat vector for one Pokémon species entry."""
    vec = np.zeros(SPECIES_STAT_DIM, dtype=np.float32)
    bs = entry.get("baseStats")
    if not isinstance(bs, dict):
        bs = {}
    bst = 0.0
    for i, key in enumerate(_STAT_KEYS_ORDER):
        val = float(bs.get(key) or 0.0)
        vec[i] = val / 255.0
        bst += val
    vec[6] = bst / 720.0
    weight = max(float(entry.get("weightkg") or 0.0), 0.0)
    vec[7] = math.log1p(weight) / 7.0

    types = entry.get("types") or []
    for t in types:
        idx = _TYPE_TO_IDX.get(str(t))
        if idx is not None:
            vec[8 + idx] = 1.0

    vec[26] = 1.0 if entry.get("isMega") else 0.0
    vec[27] = 1.0 if entry.get("battleOnly") else 0.0
    vec[28] = 1.0 if len(types) >= 2 else 0.0
    return vec


def format_species_text(entry: dict[str, Any]) -> str:
    """Format structured descriptive text for a species embedding."""
    name = str(entry.get("name") or entry.get("id") or "")
    types = [str(t) for t in (entry.get("types") or []) if t]
    type_str = "/".join(types) if types else "Unknown"

    bs = entry.get("baseStats")
    if not isinstance(bs, dict):
        bs = {}
    hp = int(bs.get("hp") or 0)
    atk = int(bs.get("atk") or 0)
    dfn = int(bs.get("def") or 0)
    spa = int(bs.get("spa") or 0)
    spd = int(bs.get("spd") or 0)
    spe = int(bs.get("spe") or 0)
    bst = hp + atk + dfn + spa + spd + spe

    ab_obj = entry.get("abilities")
    ab_list = [str(v) for v in ab_obj.values() if v] if isinstance(ab_obj, dict) else []
    ab_str = ", ".join(ab_list) if ab_list else "None"

    tags: list[str] = []
    if entry.get("isMega"):
        tags.append("Mega Evolution")
    elif entry.get("battleOnly"):
        tags.append(f"Battle-only forme of {entry['battleOnly']}")
    if entry.get("requiredItem"):
        tags.append(f"Requires {entry['requiredItem']}")
    elif entry.get("requiredItems"):
        tags.append(f"Requires {'/'.join(str(x) for x in entry['requiredItems'])}")
    for t in entry.get("tags") or []:
        tags.append(str(t))

    weight = float(entry.get("weightkg") or 0.0)
    parts = [
        f"Pokemon Species: {name}.",
        f"Types: {type_str}.",
        f"Base Stats: HP {hp}, Atk {atk}, Def {dfn}, SpA {spa}, SpD {spd}, Spe {spe} (BST {bst}).",
        f"Weight: {weight:.1f} kg.",
        f"Abilities: {ab_str}.",
    ]
    if tags:
        parts.append(f"Tags: {', '.join(tags)}.")
    return " ".join(parts)


def encode_move_stats(entry: dict[str, Any]) -> np.ndarray:
    """Build a 45-dim float32 stat vector for one Pokémon move entry."""
    vec = np.zeros(MOVE_STAT_DIM, dtype=np.float32)

    mtype = str(entry.get("type") or "")
    t_idx = _TYPE_TO_IDX.get(mtype, 18)
    vec[t_idx] = 1.0

    cat = str(entry.get("category") or "Status")
    if cat == "Physical":
        vec[19] = 1.0
    elif cat == "Special":
        vec[20] = 1.0
    else:
        vec[21] = 1.0

    bp = float(entry.get("basePower") or 0.0)
    vec[22] = min(max(bp, 0.0), 250.0) / 150.0

    acc = entry.get("accuracy")
    if acc is True or acc is None:
        vec[23] = 1.0
    else:
        vec[23] = min(max(float(acc) / 100.0, 0.0), 1.0)
    vec[24] = 1.0 if acc is True else 0.0

    prio = float(entry.get("priority") or 0.0)
    vec[25] = min(max(prio / 5.0, -1.5), 1.5)

    pp = float(entry.get("pp") or 0.0)
    vec[26] = min(max(pp, 0.0), 40.0) / 40.0

    crit_ratio = float(entry.get("critRatio") or 1.0)
    will_crit = bool(entry.get("willCrit"))
    vec[27] = 1.0 if (crit_ratio > 1.0 or will_crit) else 0.0
    vec[28] = 1.0 if will_crit else 0.0

    vec[29] = _ratio_value(entry.get("drain"))
    recoil_val = _ratio_value(entry.get("recoil"))
    if recoil_val == 0.0 and entry.get("id") == "struggle":
        recoil_val = 0.25
    vec[30] = recoil_val
    vec[31] = _ratio_value(entry.get("heal"))

    vec[32] = 1.0 if entry.get("multihit") else 0.0
    vec[33] = 1.0 if entry.get("selfSwitch") else 0.0
    vec[34] = 1.0 if entry.get("forceSwitch") else 0.0

    secs = _collect_secondaries(entry)
    has_status = bool(entry.get("status")) or any(bool(s.get("status")) for s in secs)
    has_volatile = (
        bool(entry.get("volatileStatus"))
        or bool(entry.get("sideCondition"))
        or bool(entry.get("weather"))
        or bool(entry.get("terrain"))
        or bool(entry.get("pseudoWeather"))
        or any(bool(s.get("volatileStatus")) for s in secs)
    )
    self_block = entry.get("self") if isinstance(entry.get("self"), dict) else {}
    self_boost_block = entry.get("selfBoost") if isinstance(entry.get("selfBoost"), dict) else {}
    has_boosts = (
        bool(entry.get("boosts"))
        or bool(self_block.get("boosts"))
        or bool(self_boost_block.get("boosts"))
        or any(
            bool(s.get("boosts"))
            or (isinstance(s.get("self"), dict) and bool(s["self"].get("boosts")))
            for s in secs
        )
    )
    vec[35] = 1.0 if has_status else 0.0
    vec[36] = 1.0 if has_volatile else 0.0
    vec[37] = 1.0 if has_boosts else 0.0

    flags = entry.get("flags")
    if not isinstance(flags, dict):
        flags = {}
    vec[38] = 1.0 if flags.get("contact") else 0.0
    vec[39] = 1.0 if flags.get("protect") else 0.0
    vec[40] = 1.0 if flags.get("sound") else 0.0
    vec[41] = (
        1.0
        if any(flags.get(k) for k in ("slicing", "punch", "bite", "pulse", "bullet"))
        else 0.0
    )
    vec[42] = 1.0 if (flags.get("bypasssub") or flags.get("sound")) else 0.0
    vec[43] = (
        1.0
        if (
            entry.get("breaksProtect")
            or entry.get("ignoreDefensive")
            or entry.get("ohko")
            or entry.get("damage")
        )
        else 0.0
    )
    vec[44] = (
        1.0
        if entry.get("target")
        in ("allAdjacentFoes", "allAdjacent", "all", "foeSide", "allySide")
        else 0.0
    )
    return vec


def format_move_text(entry: dict[str, Any]) -> str:
    """Format structured descriptive text for a move embedding."""
    name = str(entry.get("name") or entry.get("id") or "")
    mtype = str(entry.get("type") or "Normal")
    cat = str(entry.get("category") or "Status")
    bp = int(entry.get("basePower") or 0)
    acc = entry.get("accuracy")
    acc_str = "Never misses" if acc is True else (f"{acc}%" if acc is not None else "-")
    prio = int(entry.get("priority") or 0)
    pp = int(entry.get("pp") or 0)
    target = str(entry.get("target") or "normal")

    flags = entry.get("flags")
    flag_names = (
        [str(k) for k, v in flags.items() if v] if isinstance(flags, dict) else []
    )
    mech_tags: list[str] = []
    if entry.get("selfSwitch"):
        mech_tags.append("pivot self-switch")
    if entry.get("forceSwitch"):
        mech_tags.append("force switch phaze")
    if entry.get("multihit"):
        mech_tags.append(f"multi-hit {entry['multihit']}")
    if entry.get("willCrit"):
        mech_tags.append("always crits")
    elif (entry.get("critRatio") or 1) > 1:
        mech_tags.append("high crit ratio")
    if entry.get("breaksProtect"):
        mech_tags.append("breaks protect")
    if entry.get("drain"):
        mech_tags.append(f"drains HP {entry['drain']}")
    if entry.get("recoil"):
        mech_tags.append(f"recoil {entry['recoil']}")
    if entry.get("heal"):
        mech_tags.append(f"heals HP {entry['heal']}")
    if entry.get("sideCondition"):
        mech_tags.append(f"side condition {entry['sideCondition']}")
    if entry.get("weather"):
        mech_tags.append(f"sets weather {entry['weather']}")
    if entry.get("terrain"):
        mech_tags.append(f"sets terrain {entry['terrain']}")

    parts = [
        f"Move: {name}.",
        f"Type: {mtype}. Category: {cat}.",
        f"Base Power: {bp}. Accuracy: {acc_str}. Priority: {prio:+d}. PP: {pp}. Target: {target}.",
    ]
    if flag_names:
        parts.append(f"Flags: {', '.join(flag_names)}.")
    if mech_tags:
        parts.append(f"Mechanics: {', '.join(mech_tags)}.")
    desc = _clean_desc(entry)
    if desc:
        parts.append(f"Effect: {desc}")
    return " ".join(parts)


def encode_ability_stats(entry: dict[str, Any]) -> np.ndarray:
    """Build a 6-dim float32 stat vector for one Pokémon ability entry."""
    vec = np.zeros(ABILITY_STAT_DIM, dtype=np.float32)
    rating = float(entry.get("rating") or 0.0)
    vec[0] = min(max(rating / 5.0, -0.5), 1.0)

    flags = entry.get("flags")
    if not isinstance(flags, dict):
        flags = {}
    vec[1] = 1.0 if flags.get("breakable") else 0.0
    vec[2] = 1.0 if flags.get("cantsuppress") else 0.0
    vec[3] = 1.0 if flags.get("notransform") else 0.0

    callbacks = [str(c) for c in (entry.get("callbacks") or [])]
    vec[4] = 1.0 if any(c in _ABILITY_SWITCH_CALLBACKS for c in callbacks) else 0.0
    vec[5] = min(len(callbacks), 6) / 6.0
    return vec


def format_ability_text(entry: dict[str, Any]) -> str:
    """Format structured descriptive text for an ability embedding."""
    name = str(entry.get("name") or entry.get("id") or "")
    flags = entry.get("flags")
    flag_names = (
        [str(k) for k, v in flags.items() if v] if isinstance(flags, dict) else []
    )
    callbacks = [str(c) for c in (entry.get("callbacks") or [])]
    parts = [f"Ability: {name}."]
    if flag_names:
        parts.append(f"Flags: {', '.join(flag_names)}.")
    if callbacks:
        parts.append(f"Triggers: {', '.join(callbacks[:8])}.")
    desc = _clean_desc(entry)
    if desc:
        parts.append(f"Effect: {desc}")
    return " ".join(parts)


def encode_item_stats(entry: dict[str, Any]) -> np.ndarray:
    """Build an 8-dim float32 stat vector for one Pokémon item entry."""
    vec = np.zeros(ITEM_STAT_DIM, dtype=np.float32)
    is_berry = bool(entry.get("isBerry"))
    vec[0] = 1.0 if is_berry else 0.0
    vec[1] = 1.0 if entry.get("megaStone") else 0.0
    vec[2] = 1.0 if entry.get("isChoice") else 0.0
    vec[3] = 1.0 if entry.get("isGem") else 0.0

    fling = entry.get("fling")
    fling_bp = float(fling.get("basePower") or 0.0) if isinstance(fling, dict) else 0.0
    vec[4] = min(max(fling_bp, 0.0), 130.0) / 130.0

    callbacks = [str(c) for c in (entry.get("callbacks") or [])]
    vec[5] = (
        1.0
        if (bool(entry.get("boosts")) or any(c in _ITEM_OFFENSE_CALLBACKS for c in callbacks))
        else 0.0
    )
    vec[6] = (
        1.0
        if (is_berry or any(c in _ITEM_SURVIVAL_CALLBACKS for c in callbacks))
        else 0.0
    )
    vec[7] = min(len(callbacks), 6) / 6.0
    return vec


def format_item_text(entry: dict[str, Any]) -> str:
    """Format structured descriptive text for an item embedding."""
    name = str(entry.get("name") or entry.get("id") or "")
    tags: list[str] = []
    if entry.get("isBerry"):
        tags.append("Berry")
    if entry.get("isChoice"):
        tags.append("Choice item")
    if entry.get("isGem"):
        tags.append("Type Gem")
    mega_stone = entry.get("megaStone")
    if isinstance(mega_stone, dict) and mega_stone:
        pairs = [f"{base} -> {mega}" for base, mega in mega_stone.items()]
        tags.append(f"Mega Stone ({', '.join(pairs)})")
    elif mega_stone:
        tags.append("Mega Stone")

    parts = [f"Held Item: {name}."]
    if tags:
        parts.append(f"Category: {', '.join(tags)}.")
    desc = _clean_desc(entry)
    if desc:
        parts.append(f"Effect: {desc}")
    return " ".join(parts)


def load_format_json(path: str | Path) -> dict[str, Any]:
    """Load an exported Showdown format JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_text_json(path: str | Path) -> dict[str, dict[str, dict[str, str]]]:
    """Load Showdown English text descriptions exported by ``export_showdown_text.js``."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {
        "moves": dict(raw.get("moves") or {}),
        "abilities": dict(raw.get("abilities") or {}),
        "items": dict(raw.get("items") or {}),
    }


def _enrich_entries(
    entries: list[dict[str, Any]],
    text_map: dict[str, dict[str, str]] | None,
) -> tuple[list[dict[str, Any]], tuple[int, int]]:
    out: list[dict[str, Any]] = []
    covered = 0
    for entry in entries:
        eid = str(entry.get("id") or "")
        ext = text_map.get(eid) if text_map else None
        if ext and (not entry.get("desc") or not entry.get("shortDesc")):
            enriched = dict(entry)
            if not enriched.get("desc") and ext.get("desc"):
                enriched["desc"] = ext["desc"]
            if not enriched.get("shortDesc") and ext.get("shortDesc"):
                enriched["shortDesc"] = ext["shortDesc"]
        else:
            enriched = entry
        if _clean_desc(enriched):
            covered += 1
        out.append(enriched)
    return out, (covered, len(out))


def build_catalog(
    format_data: dict[str, Any],
    text_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Dex-aligned ID, stat, and text tables from exported format data."""
    fmt_meta = format_data.get("format") or {}
    format_id = str(fmt_meta.get("id") or "")

    # Species: 0 = <unknown>, 1.. = species
    raw_species = list(format_data.get("species") or [])
    species_ids = ["<unknown>"] + [str(e.get("id") or "") for e in raw_species]
    species_names = ["<unknown>"] + [str(e.get("name") or e.get("id") or "") for e in raw_species]
    species_texts = [""] + [format_species_text(e) for e in raw_species]
    species_stats = np.zeros((len(species_ids), SPECIES_STAT_DIM), dtype=np.float32)
    for i, e in enumerate(raw_species, start=1):
        species_stats[i] = encode_species_stats(e)

    # Moves: 0 = <unknown>, 1.. = moves (+ synthetic "struggle" if absent)
    raw_moves = list(format_data.get("moves") or [])
    if not any(str(m.get("id") or "") == "struggle" for m in raw_moves):
        raw_moves.append(_SYNTHETIC_STRUGGLE)
    raw_moves, move_cov = _enrich_entries(raw_moves, (text_data or {}).get("moves"))
    move_ids = ["<unknown>"] + [str(e.get("id") or "") for e in raw_moves]
    move_names = ["<unknown>"] + [str(e.get("name") or e.get("id") or "") for e in raw_moves]
    move_texts = [""] + [format_move_text(e) for e in raw_moves]
    move_stats = np.zeros((len(move_ids), MOVE_STAT_DIM), dtype=np.float32)
    for i, e in enumerate(raw_moves, start=1):
        move_stats[i] = encode_move_stats(e)

    # Abilities: 0 = <unknown>, 1.. = abilities (+ synthetic "noability" if absent)
    raw_abilities = list(format_data.get("abilities") or [])
    if not any(str(a.get("id") or "") == "noability" for a in raw_abilities):
        raw_abilities.append(_SYNTHETIC_NOABILITY)
    raw_abilities, ability_cov = _enrich_entries(
        raw_abilities, (text_data or {}).get("abilities")
    )
    ability_ids = ["<unknown>"] + [str(e.get("id") or "") for e in raw_abilities]
    ability_names = ["<unknown>"] + [
        str(e.get("name") or e.get("id") or "") for e in raw_abilities
    ]
    ability_texts = [""] + [format_ability_text(e) for e in raw_abilities]
    ability_stats = np.zeros((len(ability_ids), ABILITY_STAT_DIM), dtype=np.float32)
    for i, e in enumerate(raw_abilities, start=1):
        ability_stats[i] = encode_ability_stats(e)

    # Items: 0 = <unknown>, 1 = <none>, 2.. = items
    raw_items = list(format_data.get("items") or [])
    raw_items, item_cov = _enrich_entries(raw_items, (text_data or {}).get("items"))
    item_ids = ["<unknown>", "<none>"] + [str(e.get("id") or "") for e in raw_items]
    item_names = ["<unknown>", "<none>"] + [
        str(e.get("name") or e.get("id") or "") for e in raw_items
    ]
    item_texts = ["", ""] + [format_item_text(e) for e in raw_items]
    item_stats = np.zeros((len(item_ids), ITEM_STAT_DIM), dtype=np.float32)
    for i, e in enumerate(raw_items, start=2):
        item_stats[i] = encode_item_stats(e)

    for arr_name, arr in (
        ("species_stats", species_stats),
        ("move_stats", move_stats),
        ("ability_stats", ability_stats),
        ("item_stats", item_stats),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"{arr_name} contains non-finite values")

    return {
        "format_id": format_id,
        "special_counts": dict(SPECIAL_COUNTS),
        "text_coverage": {
            "move": move_cov,
            "ability": ability_cov,
            "item": item_cov,
        },
        "species_ids": species_ids,
        "species_names": species_names,
        "species_stats": species_stats,
        "species_texts": species_texts,
        "move_ids": move_ids,
        "move_names": move_names,
        "move_stats": move_stats,
        "move_texts": move_texts,
        "ability_ids": ability_ids,
        "ability_names": ability_names,
        "ability_stats": ability_stats,
        "ability_texts": ability_texts,
        "item_ids": item_ids,
        "item_names": item_names,
        "item_stats": item_stats,
        "item_texts": item_texts,
    }


def verify_against_dex(catalog: dict[str, Any], dex: Any) -> None:
    """Assert 1-to-1 vocab and ID ordering alignment against a ``ninjask.Dex``."""
    vocab = dex.vocab()
    checks = (
        ("species", "species", list(dex.species_ids()), 1),
        ("move", "moves", list(dex.move_ids()), 1),
        ("ability", "abilities", list(dex.ability_ids()), 1),
        ("item", "items", list(dex.item_ids()), 2),
    )
    for prefix, vocab_key, dex_ids, special_count in checks:
        cat_ids: list[str] = catalog[f"{prefix}_ids"]
        expected_vocab = int(vocab[vocab_key])
        if len(cat_ids) != expected_vocab:
            raise ValueError(
                f"{prefix}_ids length {len(cat_ids)} != dex.vocab()[{vocab_key!r}] ({expected_vocab})"
            )
        if cat_ids[special_count:] != dex_ids:
            for idx, (cid, did) in enumerate(zip(cat_ids[special_count:], dex_ids)):
                if cid != did:
                    raise ValueError(
                        f"{prefix}_ids mismatch at dex index {idx}: catalog={cid!r} != dex={did!r}"
                    )
            raise ValueError(f"{prefix}_ids mismatch against dex.{prefix}_ids()")

"""Catalog-free Sequential Bayesian Opponent Belief Filter using Ninjask physics."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from typing import Any

import numpy as np

from pokezero.teams import FormatHelper, ParsedMon, parse_packed_team, to_id

# Exact 25 Pokémon natures: id -> (plus_stat_idx, minus_stat_idx) in (hp, atk, def, spa, spd, spe)
_NATURE_MODS: dict[str, tuple[int | None, int | None]] = {
    "hardy": (None, None),
    "lonely": (1, 2),
    "brave": (1, 5),
    "adamant": (1, 3),
    "naughty": (1, 4),
    "bold": (2, 1),
    "docile": (None, None),
    "relaxed": (2, 5),
    "impish": (2, 3),
    "lax": (2, 4),
    "timid": (5, 1),
    "hasty": (5, 2),
    "serious": (None, None),
    "jolly": (5, 3),
    "naive": (5, 4),
    "modest": (3, 1),
    "mild": (3, 2),
    "quiet": (3, 5),
    "bashful": (None, None),
    "rash": (3, 4),
    "calm": (4, 1),
    "gentle": (4, 2),
    "sassy": (4, 5),
    "careful": (4, 3),
    "quirky": (None, None),
}

_PRIORITY_ITEMS: tuple[str, ...] = (
    "choicescarf",
    "choiceband",
    "choicespecs",
    "assaultvest",
    "weaknesspolicy",
    "lifeorb",
    "focussash",
    "leftovers",
    "sitrusberry",
    "rockyhelmet",
)

_CHOICE_ITEMS: frozenset[str] = frozenset({"choicescarf", "choiceband", "choicespecs"})

# Fixed/reactive/variable moves whose damage doesn't reflect standard Atk/SpA/Def/SpD rolls
_SKIP_DMG_MOVES: frozenset[str] = frozenset(
    {
        "counter",
        "mirrorcoat",
        "metalburst",
        "bide",
        "comeuppance",
        "endeavor",
        "superfang",
        "naturesmadness",
        "ruination",
        "nightshade",
        "seismictoss",
        "finalgambit",
        "ficklebeam",
        "psywave",
        "dragonrage",
        "sonicboom",
        "sheercold",
        "fissure",
        "guillotine",
        "horndrill",
        "revenge",
        "avalanche",
        "payback",
        "assurance",
        "gyroball",
        "electroball",
        "lowkick",
        "grassknot",
        "heavyslam",
        "heatcrash",
        "bodypress",  # uses Def; actually Ninjask Battle.damage DOES model bodypress/gyroball/foulplay accurately!
        "foulplay",
    }
)
# Note: Ninjask calc models bodypress, foulplay, gyroball, lowkick, grassknot, heavyslam, heatcrash accurately;
# keep only counter/reactive/fixed/OHKO/ficklebeam in _SKIP_DMG_MOVES!
_SKIP_DMG_MOVES = frozenset(
    {
        "counter",
        "mirrorcoat",
        "metalburst",
        "bide",
        "comeuppance",
        "endeavor",
        "superfang",
        "naturesmadness",
        "ruination",
        "nightshade",
        "seismictoss",
        "finalgambit",
        "ficklebeam",
        "psywave",
        "dragonrage",
        "sonicboom",
        "sheercold",
        "fissure",
        "guillotine",
        "horndrill",
        "beatup",
        "ragefist",
        "lastrespects",
    }
)

_REDIRECT_MOVES: frozenset[str] = frozenset(
    {"sleeptalk", "metronome", "assist", "copycat", "mirrormove", "naturepower"}
)

_REACTION_SKIP_TAGS: frozenset[str] = frozenset(
    {"recoil", "drain", "confusion", "leechseed", "psn", "tox", "brn", "hail", "sandstorm", "weather", "stealthrock", "spikes", "rockyhelmet", "roughskin", "ironbarbs", "aftermath", "innardsout", "lifeorb", "blacksludge", "baddreams", "nightmare", "curse", "saltcure", "partiallytrapped", "perish", "bind", "wrap", "firespin", "whirlpool", "sandtomb", "magmastorm", "infestation", "snaptrap", "thundercage", "clangoroussoul", "bellydrum", "substitute", "bellydrum", "filletaway"}
)


def champions_all_stats(
    base_stats: dict[str, int],
    pts: tuple[int, int, int, int, int, int],
    nature: str,
) -> tuple[int, int, int, int, int, int]:
    """Compute exact Champions Lv50 stats matching ``Ninjask/src/dex/team.rs``."""
    hp = int(base_stats.get("hp", 80)) + int(pts[0]) + 75
    plus_idx, minus_idx = _NATURE_MODS.get(to_id(nature), (None, None))
    keys = ("atk", "def", "spa", "spd", "spe")
    out: list[int] = [hp]
    for st_i, k in enumerate(keys, start=1):
        v = int(base_stats.get(k, 80)) + int(pts[st_i]) + 20
        if plus_idx == st_i:
            v = ((v * 110) & 0xFFFF) // 100
        elif minus_idx == st_i:
            v = ((v * 90) & 0xFFFF) // 100
        out.append(int(v))
    return (out[0], out[1], out[2], out[3], out[4], out[5])


def _shown_pct(hp: int, maxhp: int) -> int:
    """Exact Showdown/Ninjask integer HP percentage matching ``Ninjask/src/battle/log.rs``."""
    if hp <= 0:
        return 0
    return max(1, (100 * int(hp)) // max(1, int(maxhp)))


def _possible_hp_for_pct(pct: int, maxhp: int) -> list[int]:
    """Return all integer HP values in `[1, maxhp]` whose shown percentage equals `pct`."""
    if pct <= 0:
        return [0]
    if pct >= 100:
        return [int(maxhp)]
    m = max(1, int(maxhp))
    lo = 1 if pct == 1 else (pct * m + 99) // 100
    hi = ((pct + 1) * m + 99) // 100 - 1
    lo = max(1, lo)
    hi = min(m - 1, hi)
    if lo > hi:
        lo = hi = max(1, min(m - 1, (pct * m) // 100))
    return list(range(lo, hi + 1))


def _parse_hp_token(tok: str) -> tuple[int, int, bool]:
    """Parse Showdown HP token like `'167/197'`, `'45/100'`, `'0 fnt'` -> `(hp, denom, is_fnt)`."""
    s = tok.strip().split()[0]
    is_fnt = "fnt" in tok
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            return int(float(a)), max(1, int(float(b))), (is_fnt or int(float(a)) <= 0)
        except ValueError:
            return 0, 100, is_fnt
    try:
        v = int(float(s))
        return v, 100, (is_fnt or v <= 0)
    except ValueError:
        return 0, 100, True


@dataclasses.dataclass(frozen=True)
class SetParticle:
    """One complete latent opponent Pokémon hypothesis."""

    item: str
    ability: str
    nature: str
    evs: tuple[int, int, int, int, int, int]  # hp, atk, def, spa, spd, spe
    spread_tag: str = "generic"

    def evs_dict(self) -> dict[str, int]:
        return {
            "hp": int(self.evs[0]),
            "atk": int(self.evs[1]),
            "def": int(self.evs[2]),
            "spa": int(self.evs[3]),
            "spd": int(self.evs[4]),
            "spe": int(self.evs[5]),
        }


@dataclasses.dataclass
class BeliefFilterConfig:
    """Configuration for sequential Bayesian particle filtering."""

    enable_order: bool = True
    enable_damage: bool = True
    enable_neg_evidence: bool = True
    enable_rejuvenation: bool = True
    dmg_eps: float = 0.02
    dmg_sigma_frac: float = 0.025
    order_eps: float = 1e-3
    neg_decay: float = 0.02
    min_item_prior: float = 0.015
    top_items_from_belief: int = 6
    second_ability_min_prob: float = 0.05
    max_rejuv_particles: int = 120
    posterior_prior_mix: float = 0.0
    # None keeps top-k in every world. Set to SearchConfig.belief_temp to
    # sample the unrevealed moves after the first (greedy) world.
    move_temperature: float | None = None


class FormatBeliefIndex:
    """Precomputed Champions format lookup tables for particle generation & negative evidence."""

    def __init__(self, format_data: dict[str, Any], catalog: dict[str, Any]) -> None:
        self.helper = FormatHelper(format_data)
        self.species_ids: list[str] = list(catalog["species_ids"])
        self.move_ids: list[str] = list(catalog["move_ids"])
        self.ability_ids: list[str] = list(catalog["ability_ids"])
        self.item_ids: list[str] = list(catalog["item_ids"])
        self.sp_id_to_cat = {to_id(s): i for i, s in enumerate(self.species_ids)}
        self.mv_id_to_cat = {to_id(m): i for i, m in enumerate(self.move_ids)}
        self.ab_id_to_cat = {to_id(a): i for i, a in enumerate(self.ability_ids)}
        self.it_id_to_cat = {to_id(it): i for i, it in enumerate(self.item_ids)}

        self.species_base_stats: dict[str, dict[str, int]] = {}
        self.legal_abilities: dict[str, list[str]] = {}
        self.mega_form_by_stone: dict[str, str] = {}
        self.compatible_mega_stones: dict[str, list[str]] = {}
        self.mega_stones_set: set[str] = set()
        self.non_mega_items: list[str] = []
        self.resist_berry_types: dict[str, str] = {}
        self.move_info: dict[str, dict[str, Any]] = {}
        self.learnsets: dict[str, list[str]] = {}

        for sp_entry in format_data.get("species") or []:
            if not isinstance(sp_entry, dict):
                continue
            sid = to_id(str(sp_entry.get("id") or sp_entry.get("name") or ""))
            if not sid:
                continue
            bs = sp_entry.get("baseStats") or {}
            self.species_base_stats[sid] = {
                k: int(bs.get(k, 80)) for k in ("hp", "atk", "def", "spa", "spd", "spe")
            }
            ab_list: list[str] = []
            for ab_raw in (sp_entry.get("abilities") or {}).values():
                aid = self.helper.resolve_ability(str(ab_raw or ""))
                if aid and aid != "noability" and aid not in ab_list and aid in self.ab_id_to_cat:
                    ab_list.append(aid)
            if ab_list:
                self.legal_abilities[sid] = ab_list

        stone_targets: dict[str, set[str]] = {}
        for it_entry in format_data.get("items") or []:
            if not isinstance(it_entry, dict):
                continue
            iid = to_id(str(it_entry.get("id") or it_entry.get("name") or ""))
            if not iid or iid not in self.it_id_to_cat:
                continue
            ms = it_entry.get("megaStone")
            if isinstance(ms, dict) and ms:
                self.mega_stones_set.add(iid)
                tgts: set[str] = set()
                for k_raw, v_raw in ms.items():
                    ks = to_id(str(k_raw))
                    vs = to_id(str(v_raw))
                    tgts.add(ks)
                    tgts.add(vs)
                    self.mega_form_by_stone[f"{ks}:{iid}"] = vs
                stone_targets[iid] = tgts
            else:
                self.non_mega_items.append(iid)
                if it_entry.get("isBerry") and "onSourceModifyDamage" in (it_entry.get("callbacks") or []):
                    ng_type = (it_entry.get("naturalGift") or {}).get("type")
                    if ng_type:
                        self.resist_berry_types[iid] = str(ng_type)

        for sp_cat in range(1, len(self.species_ids)):
            raw_sid = to_id(self.species_ids[sp_cat])
            sid = self.helper.resolve_species(raw_sid)
            base_sid = self.helper.base_species_key(sid)
            sp_keys = {raw_sid, sid, base_sid}
            stones = sorted(iid for iid, tgts in stone_targets.items() if sp_keys & tgts)
            if stones:
                self.compatible_mega_stones[raw_sid] = stones
                self.compatible_mega_stones[sid] = stones
                self.compatible_mega_stones[base_sid] = stones
            learn = list(self.helper.learnsets.get(sid) or self.helper.learnsets.get(base_sid) or [])
            clean_mvs: list[str] = []
            seen_m: set[str] = set()
            for m_raw in learn:
                mid = self.helper.resolve_move(m_raw)
                if mid and mid != "struggle" and mid in self.mv_id_to_cat and mid not in seen_m:
                    seen_m.add(mid)
                    clean_mvs.append(mid)
            self.learnsets[sid] = clean_mvs
            self.learnsets[raw_sid] = clean_mvs

        for mv_entry in format_data.get("moves") or []:
            if not isinstance(mv_entry, dict):
                continue
            mid = to_id(str(mv_entry.get("id") or mv_entry.get("name") or ""))
            if not mid:
                continue
            has_sec = bool(mv_entry.get("secondary")) or bool(mv_entry.get("secondaries"))
            self.move_info[mid] = {
                "type": str(mv_entry.get("type") or "Normal"),
                "category": str(mv_entry.get("category") or "Status"),
                "has_secondary": has_sec,
                "base_power": int(mv_entry.get("basePower") or 0),
                "priority": int(mv_entry.get("priority") or 0),
            }


def _patch_own_mega_world(
    wb: Any,
    side: str,
    own_mons: tuple[ParsedMon, ...],
    fmt_index: FormatBeliefIndex,
    dex: Any,
    seed: int,
) -> Any:
    """Patch ``storedStats`` inside ``wb`` when our own Pokémon just Mega-evolved mid-turn."""
    try:
        proj = json.loads(wb.projection())
        my_idx = 0 if side == "p1" else 1
        mons_list = proj["sides"][my_idx]["pokemon"]
        by_sp = {to_id(pm.species): pm for pm in own_mons}
        by_nk = {to_id(pm.nickname): pm for pm in own_mons if pm.nickname}
        changed = False
        for m_obj in mons_list:
            sp_now = to_id(str(m_obj.get("species") or ""))
            sp_set = to_id(str(m_obj.get("setSpecies") or m_obj.get("baseSpecies") or ""))
            if not sp_now or sp_now == sp_set:
                continue
            bs = fmt_index.species_base_stats.get(sp_now)
            if bs is None:
                continue
            pm = by_sp.get(sp_set) or by_nk.get(to_id(str(m_obj.get("name") or "")))
            if pm is None or len(pm.points) != 6:
                continue
            pts = (
                int(pm.points[0]),
                int(pm.points[1]),
                int(pm.points[2]),
                int(pm.points[3]),
                int(pm.points[4]),
                int(pm.points[5]),
            )
            st = champions_all_stats(bs, pts, pm.nature or "Serious")
            new_st = {"atk": st[1], "def": st[2], "spa": st[3], "spd": st[4], "spe": st[5]}
            if "storedStats" in m_obj and m_obj["storedStats"] is not None:
                m_obj["storedStats"] = dict(new_st)
                changed = True
            if "stats" in m_obj and m_obj["stats"] is not None:
                m_obj["stats"] = dict(new_st)
                changed = True
        if not changed:
            return wb
        patched = type(wb).from_projection(dex, json.dumps(proj, ensure_ascii=False), int(seed))
        if hasattr(patched, "set_logging"):
            patched.set_logging(False)
        return patched
    except Exception:
        return wb


def _softmax_masked(logits: np.ndarray, allowed_idx: list[int], temp: float = 1.0) -> np.ndarray:
    if not allowed_idx:
        return np.zeros(0, dtype=np.float64)
    idx_arr = np.asarray(allowed_idx, dtype=np.int64)
    sub = logits[idx_arr].astype(np.float64) / max(1e-6, float(temp))
    sub -= np.max(sub)
    ex = np.exp(np.clip(sub, -40.0, 0.0))
    s = float(ex.sum())
    return ex / s if (math.isfinite(s) and s > 0.0) else np.full(len(idx_arr), 1.0 / len(idx_arr), dtype=np.float64)


def _generate_spread_archetypes(
    base_stats: dict[str, int],
    *,
    mv_probs: dict[str, float] | None,
    move_info: dict[str, dict[str, Any]],
) -> tuple[list[tuple[str, str, tuple[int, int, int, int, int, int]]], str]:
    """Return 7-9 canonical Champions spread archetypes `(tag, nature, pts)` for a species."""
    b_atk = float(base_stats.get("atk", 80))
    b_spa = float(base_stats.get("spa", 80))
    b_spe = float(base_stats.get("spe", 80))

    phys_score = 0.0
    spec_score = 0.0
    if mv_probs:
        for mid, p in mv_probs.items():
            cat = (move_info.get(mid) or {}).get("category", "Status")
            if cat == "Physical":
                phys_score += float(p)
            elif cat == "Special":
                spec_score += float(p)

    if phys_score + spec_score > 0.15:
        is_phys = (phys_score * (0.9 + 0.002 * b_atk)) >= (spec_score * (0.9 + 0.002 * b_spa))
        is_mixed = min(phys_score, spec_score) >= 0.45 * max(phys_score, spec_score) and min(b_atk, b_spa) >= 75.0
    else:
        is_phys = b_atk >= b_spa
        is_mixed = min(b_atk, b_spa) >= 0.80 * max(b_atk, b_spa) and min(b_atk, b_spa) >= 85.0

    prim = "atk" if is_phys else "spa"
    a_i, unused_i = (1, 3) if prim == "atk" else (3, 1)
    fast_nat = "Jolly" if prim == "atk" else "Timid"
    pow_nat = "Adamant" if prim == "atk" else "Modest"
    tr_nat = "Brave" if prim == "atk" else "Quiet"
    alt_fast = "Timid" if prim == "atk" else "Jolly"
    alt_pow = "Modest" if prim == "atk" else "Adamant"
    alt_i = unused_i

    def _pts(hp: int = 0, atk: int = 0, deff: int = 0, spa: int = 0, spd: int = 0, spe: int = 0) -> tuple[int, int, int, int, int, int]:
        return (hp, atk, deff, spa, spd, spe)

    def _off_pts(hp: int, atk_v: int, def_v: int, spd_v: int, spe_v: int, idx_a: int) -> tuple[int, int, int, int, int, int]:
        arr = [hp, 0, def_v, 0, spd_v, spe_v]
        arr[idx_a] = atk_v
        return (arr[0], arr[1], arr[2], arr[3], arr[4], arr[5])

    spreads: list[tuple[str, str, tuple[int, int, int, int, int, int]]] = [
        ("fast_max", fast_nat, _off_pts(2, 32, 0, 0, 32, a_i)),
        ("fast_pow", pow_nat, _off_pts(2, 32, 0, 0, 32, a_i)),
        ("midspe_off", pow_nat, _off_pts(18, 32, 0, 0, 16, a_i)),
        ("bulky_off", pow_nat, _off_pts(32, 32, 0, 0, 2, a_i)),
        ("wall_hb", "Impish" if prim == "atk" else "Bold", _pts(32, 0, 32, 0, 2, 0)),
        ("wall_hb_spe", "Impish" if prim == "atk" else "Bold", _pts(32, 0, 10, 0, 0, 24)),
        ("wall_hd", "Careful" if prim == "atk" else "Calm", _pts(32, 0, 2, 0, 32, 0)),
    ]
    if b_spe <= 75.0:
        spreads.append(("slow_tr", tr_nat, _off_pts(32, 32, 1, 1, 0, a_i)))
    else:
        spreads.append(("fast_bulk", fast_nat, _off_pts(18, 16, 0, 0, 32, a_i)))

    if is_mixed:
        spreads.append(("fast_max_alt", alt_fast, _off_pts(2, 32, 0, 0, 32, alt_i)))
        spreads.append(("bulky_off_alt", alt_pow, _off_pts(32, 32, 0, 0, 2, alt_i)))

    return spreads, prim


def _spread_compatibility_weight(
    spread_tag: str,
    item_id: str,
    base_stats: dict[str, int],
    *,
    is_mega_stone: bool,
) -> float:
    """Smooth domain prior P(spread | item, base_stats) with positive floor."""
    b_spe = float(base_stats.get("spe", 80))
    b_atk = max(float(base_stats.get("atk", 80)), float(base_stats.get("spa", 80)))
    b_bulk = float(base_stats.get("hp", 80)) + 0.5 * (float(base_stats.get("def", 80)) + float(base_stats.get("spd", 80)))

    w = 1.0
    if item_id == "choicescarf":
        if spread_tag in ("fast_max", "fast_max_alt"):
            w = 3.2
        elif spread_tag == "fast_pow":
            w = 2.6
        elif spread_tag in ("fast_bulk", "midspe_off"):
            w = 1.6
        elif spread_tag == "slow_tr":
            w = 0.05
        else:
            w = 0.25
    elif item_id in ("choiceband", "choicespecs"):
        if spread_tag in ("fast_max", "fast_pow", "fast_max_alt"):
            w = 2.5 if b_spe >= 80.0 else 1.1
        elif spread_tag in ("midspe_off", "bulky_off", "bulky_off_alt"):
            w = 2.2
        elif spread_tag == "slow_tr":
            w = 1.8 if b_spe <= 60.0 else 0.1
        elif spread_tag == "fast_bulk":
            w = 0.7
        else:
            w = 0.15
    elif item_id == "assaultvest":
        if spread_tag in ("bulky_off", "bulky_off_alt"):
            w = 2.8
        elif spread_tag == "midspe_off":
            w = 2.3
        elif spread_tag in ("fast_bulk", "fast_pow"):
            w = 1.6
        elif spread_tag == "slow_tr":
            w = 1.5 if b_spe <= 60.0 else 0.2
        elif spread_tag in ("fast_max", "fast_max_alt"):
            w = 0.9
        elif spread_tag == "wall_hd":
            w = 1.0
        else:
            w = 0.3
    elif item_id == "weaknesspolicy":
        if spread_tag in ("bulky_off", "bulky_off_alt", "midspe_off"):
            w = 2.3
        elif spread_tag in ("fast_max", "fast_pow", "fast_max_alt"):
            w = 1.8 if b_spe >= 75.0 else 1.0
        elif spread_tag == "slow_tr":
            w = 1.6 if b_spe <= 60.0 else 0.15
        else:
            w = 0.5
    elif item_id in ("focussash", "lifeorb") or is_mega_stone:
        if spread_tag in ("fast_max", "fast_pow", "fast_max_alt"):
            w = 2.4 if b_spe >= 75.0 else 1.1
        elif spread_tag in ("midspe_off", "bulky_off", "bulky_off_alt"):
            w = 2.0
        elif spread_tag == "slow_tr":
            w = 1.2 if b_spe <= 60.0 else 0.15
        elif spread_tag in ("wall_hb", "wall_hd"):
            w = 0.25 if item_id in ("focussash", "lifeorb") else 0.7
    elif item_id in ("leftovers", "sitrusberry", "rockyhelmet"):
        if spread_tag in ("wall_hb", "wall_hd"):
            w = 2.4 if b_bulk >= 175.0 else 1.2
        elif spread_tag == "wall_hb_spe":
            w = 1.4 if b_bulk >= 175.0 else 0.7
        elif spread_tag in ("bulky_off", "bulky_off_alt", "midspe_off"):
            w = 2.0
        elif spread_tag in ("fast_max", "fast_pow"):
            w = 0.8 if b_spe >= 95.0 else 0.35
    else:
        if spread_tag in ("fast_max", "fast_pow", "bulky_off", "midspe_off"):
            w = 1.4
        elif spread_tag in ("wall_hb", "wall_hd"):
            w = 1.1 if b_bulk >= 175.0 or b_atk < 90.0 else 0.5
        elif spread_tag == "wall_hb_spe":
            w = 0.65 if b_bulk >= 175.0 or b_atk < 90.0 else 0.35

    # Speed suitability tweak
    if b_spe >= 100.0 and spread_tag in ("fast_max", "fast_max_alt"):
        w *= 1.35
    elif b_spe <= 55.0 and spread_tag in ("bulky_off", "wall_hb", "wall_hd", "slow_tr"):
        w *= 1.35
    return max(0.03, float(w))


class OpponentBeliefFilter:
    """Persistent per-battle Sequential Bayesian Particle Filter using Ninjask physics.

    All inference runs strictly from public protocol observations + own team state (zero leak).
    """

    def __init__(
        self,
        *,
        side: str,
        dex: Any,
        format_index: FormatBeliefIndex,
        own_packed_team: str,
        cfg: BeliefFilterConfig | None = None,
    ) -> None:
        assert side in ("p1", "p2")
        self.side = side
        self.foe_side = "p2" if side == "p1" else "p1"
        self.dex = dex
        self.fmt_idx = format_index
        self.own_packed_team = own_packed_team
        self.own_mons: tuple[ParsedMon, ...] = tuple(parse_packed_team(own_packed_team))
        self.cfg = cfg or BeliefFilterConfig()

        # Per foe slot k=0..5 persistent state
        self.initialized = False
        self.foe_species: list[str] = [""] * 6
        self.particles: list[list[SetParticle]] = [[] for _ in range(6)]
        self.log_w: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(6)]
        self.spread_priors: list[list[tuple[str, str, tuple[int, int, int, int, int, int]]]] = [[] for _ in range(6)]
        self.item_priors: list[dict[str, float]] = [{} for _ in range(6)]
        self.ability_priors: list[dict[str, float]] = [{} for _ in range(6)]
        self.belief_move_probs: list[dict[str, float]] = [{} for _ in range(6)]
        self._move_logits: np.ndarray | None = None

        # Revealed public constraints per foe slot k=0..5
        self.orig_item: list[str | None] = [None] * 6
        self.item_tampered: list[bool] = [False] * 6
        self.revealed_ability: list[str | None] = [None] * 6
        self.ability_swapped: list[bool] = [False] * 6
        self.revealed_moves: list[list[str]] = [[] for _ in range(6)]
        self.non_choice: list[bool] = [False] * 6
        self.mega_evolved: list[bool] = [False] * 6
        self.used_status_move: list[bool] = [False] * 6
        self.used_status_move_no_klutz: list[bool] = [False] * 6
        self.obs_counts: list[int] = [0] * 6  # physics updates (order / damage / neg) per foe slot
        self.rejuvenations: int = 0
        self.events: list[list[dict[str, Any]]] = [[] for _ in range(6)]

        # Incremental protocol parser state
        self._own_hp: dict[str, tuple[int, int]] = {}  # active slot e.g. 'p1a' -> (hp, maxhp)
        self._foe_pct: dict[str, int] = {}  # active slot e.g. 'p2a' -> shown_pct
        self._slot_to_foe_idx: dict[str, int] = {}  # 'p2a' -> 0..5
        self._foe_key_to_idx: dict[str, int] = {}  # base species id / name lookup queue fallback
        self._turn_moves: list[dict[str, Any]] = []
        self._saw_switch_this_turn: bool = False
        self._turn_order_invalid: bool = False
        self._entered_this_turn: set[str] = set()
        self._own_mega_this_turn: bool = False
        self._active_move: dict[str, Any] | None = None
        self._pending_crit: bool = False
        self._awaiting_leftovers_check: dict[str, Any] | None = None
        self._in_upkeep: bool = False

    def init_from_preview(
        self,
        ids_row: np.ndarray,
        belief_logits: tuple[np.ndarray, ...] | None,
        tracker_view: dict[str, Any] | None = None,
    ) -> None:
        """Initialize prior particle clouds for all 6 foe slots from public Team Preview info."""
        mv_l = it_l = ab_l = None
        if belief_logits is not None:
            mv_raw, it_raw, ab_raw = belief_logits[:3]
            mv_l = mv_raw[0] if mv_raw.ndim == 3 else mv_raw
            it_l = it_raw[0] if it_raw.ndim == 3 else it_raw
            ab_l = ab_raw[0] if ab_raw.ndim == 3 else ab_raw
        # Keep only this battle's preview slice, never the whole inference batch.
        self._move_logits = None if mv_l is None else mv_l.copy()

        view_mons: list[dict[str, Any]] = []
        if isinstance(tracker_view, dict):
            foe_i = 1 if self.side == "p1" else 0
            sides = tracker_view.get("sides") or []
            if len(sides) > foe_i and isinstance(sides[foe_i], dict):
                view_mons = list(sides[foe_i].get("pokemon") or [])

        for k in range(6):
            sp_cat = int(ids_row[6 + k, 0])
            sp_id = ""
            if 0 < sp_cat < len(self.fmt_idx.species_ids):
                sp_id = to_id(self.fmt_idx.species_ids[sp_cat])
            elif k < len(view_mons):
                sp_id = to_id(str(view_mons[k].get("species") or view_mons[k].get("preview") or "").rstrip("-*"))
            if not sp_id or sp_id == "<unknown>":
                continue
            sp_id = self.fmt_idx.helper.resolve_species(sp_id)
            self.foe_species[k] = sp_id

            # Conditional move probs (Rao-Blackwellization)
            legal_mvs = self.fmt_idx.learnsets.get(sp_id, [])
            mv_probs: dict[str, float] = {}
            if mv_l is not None and legal_mvs:
                for mid in legal_mvs:
                    mc = self.fmt_idx.mv_id_to_cat.get(mid)
                    if mc is not None and 0 < mc < len(mv_l[k]):
                        val = float(mv_l[k, mc])
                        mv_probs[mid] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, val))))
            self.belief_move_probs[k] = mv_probs

            # Keep the top legal abilities and any Assault Vest exception.
            legal_abs = self.fmt_idx.legal_abilities.get(sp_id, [])
            ab_prior: dict[str, float] = {}
            if len(legal_abs) == 1:
                ab_prior[legal_abs[0]] = 1.0
            elif legal_abs:
                if ab_l is not None:
                    ab_cats = [self.fmt_idx.ab_id_to_cat[a] for a in legal_abs]
                    probs = _softmax_masked(ab_l[k], ab_cats, temp=1.0)
                    order = np.argsort(probs)[::-1]
                    ab_prior[legal_abs[int(order[0])]] = float(probs[int(order[0])])
                    if len(order) > 1 and float(probs[int(order[1])]) >= self.cfg.second_ability_min_prob:
                        ab_prior[legal_abs[int(order[1])]] = float(probs[int(order[1])])
                    # A later status move can distinguish Klutz from all other abilities.
                    if "klutz" in legal_abs and "assaultvest" in self.fmt_idx.non_mega_items:
                        ab_prior["klutz"] = float(probs[legal_abs.index("klutz")])
                    s_ab = sum(ab_prior.values())
                    ab_prior = {a: v / s_ab for a, v in ab_prior.items()}
                else:
                    ab_prior = {a: 1.0 / len(legal_abs) for a in legal_abs}
            else:
                ab_prior = {"": 1.0}
            self.ability_priors[k] = ab_prior

            # Items: top Belief Head items + guaranteed Champions stones & behavioral items with minority floor
            stones = self.fmt_idx.compatible_mega_stones.get(sp_id, [])
            legal_it_ids = list(self.fmt_idx.non_mega_items) + list(stones)
            raw_it_probs: dict[str, float] = {}
            if it_l is not None:
                it_cats = [self.fmt_idx.it_id_to_cat[it] for it in legal_it_ids if it in self.fmt_idx.it_id_to_cat]
                valid_names = [it for it in legal_it_ids if it in self.fmt_idx.it_id_to_cat]
                probs = _softmax_masked(it_l[k], it_cats, temp=1.0)
                for nm, pr in zip(valid_names, probs):
                    raw_it_probs[nm] = float(pr)
                top_sorted = [nm for nm, _ in sorted(raw_it_probs.items(), key=lambda x: -x[1])[: self.cfg.top_items_from_belief]]
            else:
                top_sorted = list(_PRIORITY_ITEMS)
                for nm in legal_it_ids:
                    raw_it_probs[nm] = 1.0 / max(1, len(legal_it_ids))

            keep_items: list[str] = []
            for nm in list(top_sorted) + list(stones) + list(_PRIORITY_ITEMS):
                if nm in raw_it_probs and nm not in keep_items:
                    keep_items.append(nm)

            guarantee_set = set(stones) | set(_PRIORITY_ITEMS)
            it_prior: dict[str, float] = {}
            for nm in keep_items:
                p = raw_it_probs.get(nm, self.cfg.min_item_prior)
                if nm in guarantee_set:
                    p = max(p, self.cfg.min_item_prior)
                it_prior[nm] = p
            s_it = max(1e-12, sum(it_prior.values()))
            self.item_priors[k] = {nm: v / s_it for nm, v in it_prior.items()}

            # Spreads
            bs = self.fmt_idx.species_base_stats.get(sp_id, {x: 80 for x in ("hp", "atk", "def", "spa", "spd", "spe")})
            spreads, _ = _generate_spread_archetypes(bs, mv_probs=mv_probs, move_info=self.fmt_idx.move_info)
            self.spread_priors[k] = spreads

            # Build particle product item x ability x spread
            parts: list[SetParticle] = []
            lws: list[float] = []
            for it_id, p_it in self.item_priors[k].items():
                is_stone = it_id in self.fmt_idx.mega_stones_set
                eff_bs = bs
                if is_stone:
                    mf = self.fmt_idx.mega_form_by_stone.get(f"{sp_id}:{it_id}")
                    if mf and mf in self.fmt_idx.species_base_stats:
                        eff_bs = self.fmt_idx.species_base_stats[mf]
                for ab_id, p_ab in ab_prior.items():
                    for tag, nat, pts in spreads:
                        p_sp = _spread_compatibility_weight(tag, it_id, eff_bs, is_mega_stone=is_stone)
                        parts.append(SetParticle(item=it_id, ability=ab_id, nature=nat, evs=pts, spread_tag=tag))
                        lws.append(math.log(max(1e-12, p_it * p_ab * p_sp)))

            lw_arr = np.asarray(lws, dtype=np.float64)
            lw_arr -= float(np.max(lw_arr))
            self.particles[k] = parts
            self.log_w[k] = lw_arr
            self._normalize_slot_inplace(k)

        self.initialized = True

    def _normalize_slot_inplace(self, k: int) -> None:
        lw = self.log_w[k]
        if len(lw) == 0:
            return
        m = float(np.max(lw))
        if not math.isfinite(m):
            self.log_w[k] = np.full(len(lw), -math.log(len(lw)), dtype=np.float64)
            return
        w = np.exp(np.clip(lw - m, -60.0, 0.0))
        s = float(w.sum())
        if s <= 0.0 or not math.isfinite(s):
            self.log_w[k] = np.full(len(lw), -math.log(len(lw)), dtype=np.float64)
        else:
            self.log_w[k] = np.log(np.clip(w / s, 1e-30, None))

    def slot_probs(self, k: int) -> np.ndarray:
        lw = self.log_w[k]
        if len(lw) == 0:
            return np.zeros(0, dtype=np.float64)
        m = float(np.max(lw))
        w = np.exp(np.clip(lw - m, -60.0, 0.0))
        s = float(w.sum())
        post = w / s if s > 0.0 else np.full(len(lw), 1.0 / len(lw), dtype=np.float64)
        alpha = float(getattr(self.cfg, "posterior_prior_mix", 0.0))
        if alpha > 0.0:
            prior = np.ones(len(lw), dtype=np.float64) / float(len(lw))
            post = (1.0 - alpha) * post + alpha * prior
        return post

    def _slot_from_who(self, tracker: Any, who: str) -> tuple[bool, str, int | None]:
        """Parse Showdown actor string like `'p2a: Garchomp'` -> `(is_foe, slot_str, foe_idx)`."""
        head = who.split(":", 1)[0].strip()
        is_foe = head.startswith(self.foe_side)
        slot_str = head[:3]
        if not is_foe:
            return False, slot_str, None
        idx = self._slot_to_foe_idx.get(slot_str)
        if idx is None:
            self._sync_foe_slot_map(tracker)
            idx = self._slot_to_foe_idx.get(slot_str)
        return True, slot_str, idx

    def _sync_foe_slot_map(self, tracker: Any) -> None:
        try:
            tv = json.loads(tracker.view())
        except Exception:
            return
        foe_i = 1 if self.side == "p1" else 0
        own_i = 1 - foe_i
        sides = tv.get("sides") or []
        if len(sides) > foe_i:
            for idx, m in enumerate(sides[foe_i].get("pokemon") or []):
                if m.get("slot") is not None:
                    sname = f"{self.foe_side}{['a', 'b'][min(1, int(m['slot']))]}"
                    self._slot_to_foe_idx[sname] = idx
                    self._foe_pct[sname] = int(m.get("hp") or 0)
                if idx < 6 and m.get("nonChoiceProven") and not self.non_choice[idx]:
                    self.non_choice[idx] = True
                    if self.initialized and self.orig_item[idx] is None:
                        self._filter_slot(idx, lambda p: p.item not in _CHOICE_ITEMS)
        if len(sides) > own_i:
            for m in sides[own_i].get("pokemon") or []:
                if m.get("slot") is not None:
                    sname = f"{self.side}{['a', 'b'][min(1, int(m['slot']))]}"
                    self._own_hp[sname] = (int(m.get("hp") or 0), max(1, int(m.get("maxhp") or 1)))

    def observe_lines(self, tracker: Any, lines: list[str]) -> None:
        """Feed `lines` one-by-one into `tracker` and run Sequential Bayesian updates."""
        for ln in lines:
            self._process_single_line(tracker, ln)
        self._flush_active_move(tracker)
        self._sync_foe_slot_map(tracker)

    def _process_single_line(self, tracker: Any, ln: str) -> None:
        s = ln.strip()
        if not s.startswith("|"):
            tracker.feed([ln])
            return
        parts = s.split("|")
        tag = parts[1] if len(parts) > 1 else ""

        # Check upkeep leftovers non-trigger if a new turn or switch starts after upkeep
        if self._in_upkeep and tag in ("turn", "switch", "drag"):
            if self._awaiting_leftovers_check is not None:
                ev = self._awaiting_leftovers_check
                self._awaiting_leftovers_check = None
                self._apply_and_record_neg(ev["foe_idx"], {"kind": "no_leftovers"})
            self._in_upkeep = False

        if tag == "turn":
            self._flush_active_move(tracker)
            self._turn_moves.clear()
            self._saw_switch_this_turn = False
            self._turn_order_invalid = False
            self._entered_this_turn.clear()
            self._own_mega_this_turn = False
            self._pending_crit = False
            tracker.feed([ln])
            self._sync_foe_slot_map(tracker)
            return

        if tag == "upkeep":
            self._flush_active_move(tracker)
            self._in_upkeep = True
            tracker.feed([ln])
            self._sync_foe_slot_map(tracker)
            self._schedule_leftovers_check(tracker)
            return

        if tag in ("switch", "drag", "replace"):
            self._flush_active_move(tracker)
            who = parts[2] if len(parts) > 2 else ""
            if tag in ("switch", "drag"):
                head = who.split(":", 1)[0].strip()
                if head.startswith(self.foe_side):
                    prev_idx = self._slot_to_foe_idx.get(head[:3])
                    if prev_idx is not None:
                        self.ability_swapped[prev_idx] = False
            tracker.feed([ln])
            self._sync_foe_slot_map(tracker)
            is_foe, slot_str, f_idx = self._slot_from_who(tracker, who)
            if tag in ("switch", "drag") and is_foe and f_idx is not None:
                self.ability_swapped[f_idx] = False
            self._entered_this_turn.add(slot_str)
            if self._turn_moves:
                self._saw_switch_this_turn = True
            return

        if tag == "detailschange":
            who = parts[2] if len(parts) > 2 else ""
            if who.split(":", 1)[0].strip().startswith(self.side):
                self._own_mega_this_turn = True
            tracker.feed([ln])
            self._sync_foe_slot_map(tracker)
            return

        if tag == "-mega":
            tracker.feed([ln])
            who = parts[2] if len(parts) > 2 else ""
            stone_raw = parts[4] if len(parts) > 4 else ""
            is_foe, _, f_idx = self._slot_from_who(tracker, who)
            if is_foe and f_idx is not None and stone_raw:
                self.mega_evolved[f_idx] = True
                self._lock_orig_item(f_idx, to_id(stone_raw))
            return

        if tag == "move":
            self._flush_active_move(tracker)
            pre_tracker = tracker.copy()
            pre_own_mega = bool(self._own_mega_this_turn)
            self._sync_foe_slot_map(tracker)
            pre_own_hp = dict(self._own_hp)
            pre_foe_pct = dict(self._foe_pct)

            user = parts[2] if len(parts) > 2 else ""
            mv_name = parts[3] if len(parts) > 3 else ""
            target = parts[4] if len(parts) > 4 else ""
            mv_id = self.fmt_idx.helper.resolve_move(mv_name)
            is_foe_user, u_slot, f_idx_u = self._slot_from_who(tracker, user)
            is_foe_tgt, t_slot, f_idx_t = self._slot_from_who(tracker, target)

            tracker.feed([ln])
            self._pending_crit = False

            from_called = "[from]" in s
            if is_foe_user and f_idx_u is not None and mv_id:
                if mv_id not in self.revealed_moves[f_idx_u]:
                    self.revealed_moves[f_idx_u].append(mv_id)
                mv_cat = (self.fmt_idx.move_info.get(mv_id) or {}).get("category")
                if not from_called and mv_cat == "Status" and not self.item_tampered[f_idx_u]:
                    magic_room, has_embargo, has_gastro, active_ab = self._foe_item_status_context(pre_tracker, f_idx_u)
                    if not magic_room and not has_embargo:
                        if self.ability_swapped[f_idx_u]:
                            if active_ab is not None and active_ab != "klutz":
                                need_strict = not self.used_status_move_no_klutz[f_idx_u]
                                self.used_status_move[f_idx_u] = True
                                self.used_status_move_no_klutz[f_idx_u] = True
                                if need_strict and self.initialized and self.orig_item[f_idx_u] is None:
                                    self._filter_slot(f_idx_u, lambda p: p.item != "assaultvest")
                        elif has_gastro:
                            need_strict = not self.used_status_move_no_klutz[f_idx_u]
                            self.used_status_move[f_idx_u] = True
                            self.used_status_move_no_klutz[f_idx_u] = True
                            if need_strict and self.initialized and self.orig_item[f_idx_u] is None:
                                self._filter_slot(f_idx_u, lambda p: p.item != "assaultvest")
                        else:
                            need_filter = not self.used_status_move[f_idx_u]
                            self.used_status_move[f_idx_u] = True
                            if need_filter and self.initialized:
                                self._filter_slot(
                                    f_idx_u,
                                    lambda p: p.item != "assaultvest" or p.ability == "klutz",
                                )
                self._sync_foe_slot_map(tracker)

            # Trick / Switcheroo tracking for target/user
            if mv_id in ("trick", "switcheroo"):
                # Don't accidentally mark before -activate; mark right when -activate trick appears
                pass

            # Record turn move for order likelihood
            is_still_flag = "[still]" in s
            if not is_still_flag and not from_called and mv_id and mv_id != "struggle":
                self._turn_moves.append(
                    {
                        "is_foe": is_foe_user,
                        "slot_str": u_slot,
                        "foe_idx": f_idx_u,
                        "move_id": mv_id,
                        "pre_tracker": pre_tracker,
                        "own_mega": pre_own_mega,
                        "entered": (u_slot in self._entered_this_turn),
                    }
                )
                if len(self._turn_moves) == 2:
                    self._maybe_score_turn_order()

            # Initialize active_move for damage & negative item tracking
            if not from_called and mv_id:
                self._active_move = {
                    "user": user,
                    "user_is_foe": is_foe_user,
                    "user_slot": u_slot,
                    "user_foe_idx": f_idx_u,
                    "move_id": mv_id,
                    "target": target,
                    "target_is_foe": is_foe_tgt,
                    "target_slot": t_slot,
                    "target_foe_idx": f_idx_t,
                    "pre_tracker": pre_tracker,
                    "own_mega": pre_own_mega,
                    "pre_own_hp": pre_own_hp,
                    "pre_foe_pct": pre_foe_pct,
                    "hits": [],
                    "skip_dmg": False,
                    "saw_lo_recoil": False,
                    "saw_se": False,
                    "se_type": (self.fmt_idx.move_info.get(mv_id) or {}).get("type"),
                    "saw_resist_berry": False,
                    "saw_sitrus": False,
                    "saw_sash": False,
                    "magic_room": self._is_magic_room(pre_tracker),
                }
            return

        # Lines inside active_move
        tracker.feed([ln])

        if tag == "-crit":
            self._pending_crit = True
            return

        if tag == "-supereffective" and self._active_move is not None:
            self._active_move["saw_se"] = True
            return

        if tag in ("-immune", "-miss", "-fail") and self._active_move is not None:
            self._active_move["skip_dmg"] = True
            return

        if tag == "-transform":
            who = parts[2] if len(parts) > 2 else ""
            is_foe, _, f_idx = self._slot_from_who(tracker, who)
            if is_foe and f_idx is not None:
                self.ability_swapped[f_idx] = True
            return

        if tag == "-endability":
            who = parts[2] if len(parts) > 2 else ""
            old_raw = parts[3].strip() if len(parts) > 3 else ""
            is_foe, _, f_idx = self._slot_from_who(tracker, who)
            if (
                is_foe
                and f_idx is not None
                and old_raw
                and not old_raw.startswith("[")
                and not self.ability_swapped[f_idx]
                and not self.mega_evolved[f_idx]
            ):
                self._lock_ability(f_idx, self.fmt_idx.helper.resolve_ability(old_raw))
            return

        if tag == "-activate":
            if "Substitute" in s or "Disguise" in s or "Ice Face" in s:
                if self._active_move is not None:
                    self._active_move["skip_dmg"] = True
            if "item: Quick Claw" in s or "item: Custap Berry" in s:
                self._turn_order_invalid = True
            if "ability: Sturdy" in s or "move: Endure" in s:
                if self._active_move is not None and self._active_move["hits"]:
                    self._active_move["hits"][-1]["survived"] = True
            effect = parts[3].strip() if len(parts) > 3 else ""
            if effect == "ability: Mummy":
                holder = parts[2] if len(parts) > 2 else ""
                h_foe, _, h_idx = self._slot_from_who(tracker, holder)
                if h_foe and h_idx is not None and not self.ability_swapped[h_idx] and not self.mega_evolved[h_idx]:
                    self._lock_ability(h_idx, "mummy")
                attacker = parts[4].strip() if len(parts) > 4 else ""
                old_ab = next((p[10:].strip() for p in parts[5:] if p.strip().startswith("[ability] ")), "")
                a_foe, _, a_idx = self._slot_from_who(tracker, attacker)
                if a_foe and a_idx is not None:
                    if old_ab and not self.ability_swapped[a_idx] and not self.mega_evolved[a_idx]:
                        self._lock_ability(a_idx, self.fmt_idx.helper.resolve_ability(old_ab))
                    self.ability_swapped[a_idx] = True
            elif effect == "Skill Swap":
                target_old = parts[4].strip() if len(parts) > 4 and not parts[4].strip().startswith("[") else ""
                user_old = parts[5].strip() if len(parts) > 5 and not parts[5].strip().startswith("[") else ""
                of_val = next((p.strip()[5:].strip() for p in parts[4:] if p.strip().startswith("[of] ")), "")
                u_who = parts[2] if len(parts) > 2 else ""
                u_foe, _, u_idx = self._slot_from_who(tracker, u_who)
                if u_foe and u_idx is not None:
                    if user_old and not self.ability_swapped[u_idx] and not self.mega_evolved[u_idx]:
                        self._lock_ability(u_idx, self.fmt_idx.helper.resolve_ability(user_old))
                    self.ability_swapped[u_idx] = True
                if of_val:
                    t_foe, _, t_idx = self._slot_from_who(tracker, of_val)
                    if t_foe and t_idx is not None:
                        if target_old and not self.ability_swapped[t_idx] and not self.mega_evolved[t_idx]:
                            self._lock_ability(t_idx, self.fmt_idx.helper.resolve_ability(target_old))
                        self.ability_swapped[t_idx] = True
            return

        if tag in ("-enditem", "-item"):
            who = parts[2] if len(parts) > 2 else ""
            item_raw = parts[3] if len(parts) > 3 else ""
            it_id = to_id(item_raw)
            is_foe, _, f_idx = self._slot_from_who(tracker, who)
            if "move: Trick" in s or "move: Switcheroo" in s:
                # In |-item|p1a|ItemX|[from] move: Trick, p1a receives foe's original item!
                if not is_foe:
                    foe_slot_idx = self._slot_to_foe_idx.get(f"{self.foe_side}a")
                    if foe_slot_idx is not None and it_id and not self.item_tampered[foe_slot_idx]:
                        self._lock_orig_item(foe_slot_idx, it_id)
                        self.item_tampered[foe_slot_idx] = True
                elif f_idx is not None:
                    self.item_tampered[f_idx] = True
            elif is_foe and f_idx is not None and it_id and not self.item_tampered[f_idx]:
                self._lock_orig_item(f_idx, it_id)
                if tag == "-enditem" and self._active_move is not None:
                    if it_id == "focussash" and self._active_move["hits"]:
                        self._active_move["hits"][-1]["survived"] = True
                        self._active_move["saw_sash"] = True
                    elif it_id in self.fmt_idx.resist_berry_types:
                        self._active_move["saw_resist_berry"] = True
                    elif it_id == "sitrusberry":
                        self._active_move["saw_sitrus"] = True
            return

        if tag == "-ability":
            who = parts[2] if len(parts) > 2 else ""
            ab_raw = parts[3].strip() if len(parts) > 3 else ""
            extra = [p.strip() for p in parts[4:] if p.strip()]
            from_val = next((p[7:].strip() for p in extra if p.startswith("[from] ")), None)
            of_val = next((p[5:].strip() for p in extra if p.startswith("[of] ")), None)
            p4 = parts[4].strip() if len(parts) > 4 else ""
            is_boost_tag = p4 == "boost"
            old_ab_raw = p4 if (p4 and not p4.startswith("[") and not is_boost_tag) else ""
            is_foe, _, f_idx = self._slot_from_who(tracker, who)
            if from_val is not None:
                if is_foe and f_idx is not None:
                    if not self.ability_swapped[f_idx] and not self.mega_evolved[f_idx]:
                        if old_ab_raw:
                            self._lock_ability(f_idx, self.fmt_idx.helper.resolve_ability(old_ab_raw))
                        elif from_val in ("ability: Trace", "ability: Receiver", "ability: Power of Alchemy"):
                            self._lock_ability(f_idx, self.fmt_idx.helper.resolve_ability(from_val.split(":", 1)[1].strip()))
                    self.ability_swapped[f_idx] = True
                if of_val and ab_raw and from_val in (
                    "ability: Trace",
                    "ability: Receiver",
                    "ability: Power of Alchemy",
                    "move: Role Play",
                    "move: Entrainment",
                    "move: Doodle",
                ):
                    of_foe, _, of_idx = self._slot_from_who(tracker, of_val)
                    if of_foe and of_idx is not None and not self.ability_swapped[of_idx] and not self.mega_evolved[of_idx]:
                        self._lock_ability(of_idx, self.fmt_idx.helper.resolve_ability(ab_raw))
            else:
                if to_id(ab_raw) == "mirrorarmor" and is_boost_tag:
                    return
                if is_foe and f_idx is not None and ab_raw and not self.ability_swapped[f_idx]:
                    if not self.mega_evolved[f_idx]:
                        self._lock_ability(f_idx, self.fmt_idx.helper.resolve_ability(ab_raw))
            return

        if tag == "-heal":
            who = parts[2] if len(parts) > 2 else ""
            is_foe, _, f_idx = self._slot_from_who(tracker, who)
            if is_foe and f_idx is not None:
                if "[from] item: Leftovers" in s:
                    if not self.item_tampered[f_idx]:
                        self._lock_orig_item(f_idx, "leftovers")
                    if self._awaiting_leftovers_check is not None and self._awaiting_leftovers_check["foe_idx"] == f_idx:
                        self._awaiting_leftovers_check = None
                elif "[from] item: Sitrus Berry" in s and self._active_move is not None:
                    self._active_move["saw_sitrus"] = True
            self._sync_foe_slot_map(tracker)
            return

        if tag == "-status":
            who = parts[2] if len(parts) > 2 else ""
            is_foe, _, f_idx = self._slot_from_who(tracker, who)
            if is_foe and f_idx is not None and not self.item_tampered[f_idx]:
                if "[from] item: Flame Orb" in s:
                    self._lock_orig_item(f_idx, "flameorb")
                elif "[from] item: Toxic Orb" in s:
                    self._lock_orig_item(f_idx, "toxicorb")
            self._sync_foe_slot_map(tracker)
            return

        if tag == "-damage":
            who = parts[2] if len(parts) > 2 else ""
            hp_tok = parts[3] if len(parts) > 3 else ""
            has_from = "[from]" in s
            if "[from] item: Life Orb" in s:
                is_foe, _, f_idx = self._slot_from_who(tracker, who)
                if self._active_move is not None and self._active_move["user_is_foe"] and is_foe:
                    self._active_move["saw_lo_recoil"] = True
                if is_foe and f_idx is not None and not self.item_tampered[f_idx]:
                    self._lock_orig_item(f_idx, "lifeorb")
                self._sync_foe_slot_map(tracker)
                return

            if has_from:
                self._sync_foe_slot_map(tracker)
                return

            # Direct hit damage from active_move
            if self._active_move is not None:
                am = self._active_move
                who_head = who.split(":", 1)[0].strip()
                user_head = am["user"].split(":", 1)[0].strip()
                if who_head != user_head and who_head in (am["target_slot"], f"{self.side}a", f"{self.foe_side}a"):
                    hp_val, hp_denom, is_ko = _parse_hp_token(hp_tok)
                    # Resolve dynamic target slot if Redirect/empty target
                    t_is_foe = who_head.startswith(self.foe_side)
                    t_slot = who_head[:3]
                    _, _, t_f_idx = self._slot_from_who(tracker, who)
                    if len(am["hits"]) == 0 and t_slot != am["target_slot"]:
                        am["target_is_foe"] = t_is_foe
                        am["target_slot"] = t_slot
                        am["target_foe_idx"] = t_f_idx
                    am["hits"].append(
                        {
                            "post_val": hp_val,
                            "denom": hp_denom,
                            "is_ko": is_ko,
                            "crit": bool(self._pending_crit),
                            "survived": False,
                        }
                    )
                    self._pending_crit = False
            self._sync_foe_slot_map(tracker)
            return

    def _is_magic_room(self, tracker: Any) -> bool:
        try:
            tv = json.loads(tracker.view())
            return bool((tv.get("field") or {}).get("magicRoom"))
        except Exception:
            return False

    def _foe_item_status_context(self, tracker: Any, foe_idx: int) -> tuple[bool, bool, bool, str | None]:
        """Return `(magic_room, has_embargo, has_gastro_acid, active_ability_id)` for a foe slot."""
        try:
            tv = json.loads(tracker.view())
            magic_room = bool((tv.get("field") or {}).get("magicRoom"))
            foe_i = 1 if self.side == "p1" else 0
            sides = tv.get("sides") or []
            if len(sides) > foe_i:
                mons = sides[foe_i].get("pokemon") or []
                if 0 <= foe_idx < len(mons):
                    m = mons[foe_idx]
                    vols = set(m.get("volatiles") or [])
                    ab_raw = m.get("ability")
                    active_ab = to_id(str(ab_raw)) if ab_raw else None
                    return magic_room, ("embargo" in vols), ("gastroacid" in vols), active_ab
            return magic_room, False, False, None
        except Exception:
            return False, False, False, None

    def _schedule_leftovers_check(self, tracker: Any) -> None:
        if not self.cfg.enable_neg_evidence:
            return
        try:
            tv = json.loads(tracker.view())
            field = tv.get("field") or {}
            if field.get("magicRoom"):
                return
            foe_i = 1 if self.side == "p1" else 0
            for idx, m in enumerate(tv["sides"][foe_i]["pokemon"]):
                if m.get("slot") is not None and not m.get("fainted"):
                    hp_pct = int(m.get("hp") or 0)
                    vols = set(m.get("volatiles") or [])
                    if 0 < hp_pct < 100 and "healblock" not in vols and not self.item_tampered[idx]:
                        self._awaiting_leftovers_check = {"foe_idx": idx}
                    break
        except Exception:
            pass

    def _build_world_for_slot(self, tracker: Any, foe_idx: int, part: SetParticle, own_mega: bool, seed: int) -> Any:
        foe_list: list[dict[str, Any] | None] = [None] * 6
        asm_entry: dict[str, Any] = {
            "item": part.item,
            "nature": part.nature,
            "evs": part.evs_dict(),
        }
        if part.ability:
            asm_entry["ability"] = part.ability
        while len(foe_list) <= foe_idx:
            foe_list.append(None)
        foe_list[foe_idx] = asm_entry
        wb = tracker.world(json.dumps({"foe": foe_list}, ensure_ascii=False), seed)
        if own_mega:
            wb = _patch_own_mega_world(wb, self.side, self.own_mons, self.fmt_idx, self.dex, seed)
        return wb

    def _lock_orig_item(self, foe_idx: int, item_id: str) -> None:
        it = to_id(item_id)
        if not it or not self.initialized:
            return
        prev = self.orig_item[foe_idx]
        if prev is not None and prev != it:
            return
        self.orig_item[foe_idx] = it
        self._filter_slot(foe_idx, lambda p: p.item == it)
        # Item Clause across other slots
        for other in range(6):
            if other != foe_idx and self.initialized and len(self.particles[other]) > 0:
                if self.orig_item[other] is None and any(p.item != it for p in self.particles[other]):
                    self._filter_slot(other, lambda p, blocked=it: p.item != blocked)

    def _lock_ability(self, foe_idx: int, ab_id: str) -> None:
        ab = to_id(ab_id)
        if not ab or not self.initialized:
            return
        self.revealed_ability[foe_idx] = ab
        self._filter_slot(foe_idx, lambda p: p.ability == ab)

    def _filter_slot(self, foe_idx: int, pred: Any) -> None:
        parts = self.particles[foe_idx]
        lw = self.log_w[foe_idx]
        keep_idx = [i for i, p in enumerate(parts) if pred(p)]
        if keep_idx:
            if len(keep_idx) < len(parts):
                self.particles[foe_idx] = [parts[i] for i in keep_idx]
                self.log_w[foe_idx] = lw[keep_idx].copy()
                self._normalize_slot_inplace(foe_idx)
        elif self.cfg.enable_rejuvenation:
            self._rejuvenate_slot(foe_idx)

    def _rejuvenate_slot(self, foe_idx: int) -> None:
        """Respawn spread archetypes for revealed item/ability and replay recorded physics events."""
        sp_id = self.foe_species[foe_idx]
        if not sp_id:
            return
        self.rejuvenations += 1
        items = [self.orig_item[foe_idx]] if self.orig_item[foe_idx] else [
            it for it in (list(self.item_priors[foe_idx].keys()) or [""])
            if not (self.non_choice[foe_idx] and it in _CHOICE_ITEMS)
        ]
        if not items:
            items = [""]
        ab = self.revealed_ability[foe_idx]
        abs_list = [ab] if ab else list(self.ability_priors[foe_idx].keys()) or [""]
        bs = self.fmt_idx.species_base_stats.get(sp_id, {x: 80 for x in ("hp", "atk", "def", "spa", "spd", "spe")})
        spreads = self.spread_priors[foe_idx]
        if not spreads:
            spreads, _ = _generate_spread_archetypes(bs, mv_probs=self.belief_move_probs[foe_idx], move_info=self.fmt_idx.move_info)

        parts: list[SetParticle] = []
        lws: list[float] = []
        for it_id in items:
            is_stone = it_id in self.fmt_idx.mega_stones_set
            eff_bs = bs
            if is_stone:
                mf = self.fmt_idx.mega_form_by_stone.get(f"{sp_id}:{it_id}")
                if mf and mf in self.fmt_idx.species_base_stats:
                    eff_bs = self.fmt_idx.species_base_stats[mf]
            p_it = self.item_priors[foe_idx].get(it_id, 0.01)
            for ab_id in abs_list:
                if (
                    self.used_status_move[foe_idx]
                    and it_id == "assaultvest"
                    and (self.used_status_move_no_klutz[foe_idx] or ab_id != "klutz")
                ):
                    continue
                p_ab = self.ability_priors[foe_idx].get(ab_id, 0.2)
                for tag, nat, pts in spreads:
                    p_sp = _spread_compatibility_weight(tag, it_id, eff_bs, is_mega_stone=is_stone)
                    parts.append(SetParticle(item=it_id, ability=ab_id, nature=nat, evs=pts, spread_tag=tag))
                    lws.append(math.log(max(1e-12, p_it * p_ab * p_sp)))

        if not parts:
            fallback_items = [self.orig_item[foe_idx]] if self.orig_item[foe_idx] else [""]
            for it_id in fallback_items:
                for ab_id in abs_list:
                    for tag, nat, pts in spreads:
                        parts.append(SetParticle(item=it_id, ability=ab_id, nature=nat, evs=pts, spread_tag=tag))
                        lws.append(0.0)

        self.particles[foe_idx] = parts
        self.log_w[foe_idx] = np.asarray(lws, dtype=np.float64)
        self._normalize_slot_inplace(foe_idx)

        # Replay physics history cleanly on respawned cloud
        for ev in self.events[foe_idx]:
            if ev["kind"] == "order" and self.cfg.enable_order:
                self._score_order_event(foe_idx, ev, record=False)
            elif ev["kind"] == "damage" and self.cfg.enable_damage:
                self._score_damage_event(foe_idx, ev, record=False)
            elif ev["kind"] == "neg" and self.cfg.enable_neg_evidence:
                self._score_neg_event(foe_idx, ev, record=False)

    def _maybe_score_turn_order(self) -> None:
        if not self.cfg.enable_order or self._saw_switch_this_turn or self._turn_order_invalid:
            return
        if len(self._turn_moves) != 2:
            return
        m0, m1 = self._turn_moves[0], self._turn_moves[1]
        if m0["is_foe"] == m1["is_foe"]:
            return
        if m0["entered"] or m1["entered"]:
            return
        foe_ev = m0 if m0["is_foe"] else m1
        my_ev = m1 if m0["is_foe"] else m0
        f_idx = foe_ev["foe_idx"]
        if f_idx is None or not self.initialized or not self.particles[f_idx]:
            return
        foe_first = bool(m0["is_foe"])
        ev = {
            "kind": "order",
            "pre_tracker": m0["pre_tracker"],
            "own_mega": bool(m0["own_mega"] or m1["own_mega"]),
            "foe_slot_name": foe_ev["slot_str"],
            "my_slot_name": my_ev["slot_str"],
            "foe_move": foe_ev["move_id"],
            "my_move": my_ev["move_id"],
            "foe_first": foe_first,
        }
        self._score_order_event(f_idx, ev, record=True)

    def _score_order_event(self, foe_idx: int, ev: dict[str, Any], *, record: bool) -> None:
        parts = self.particles[foe_idx]
        if not parts:
            return
        pre_tr = ev["pre_tracker"]
        own_mega = ev["own_mega"]
        f_sn = ev["foe_slot_name"]
        m_sn = ev["my_slot_name"]
        f_mv = ev["foe_move"]
        m_mv = ev["my_move"]
        foe_first = ev["foe_first"]

        probs = np.zeros(len(parts), dtype=np.float64)
        for i, p in enumerate(parts):
            try:
                wb = self._build_world_for_slot(pre_tr, foe_idx, p, own_mega, seed=9100 + i)
                p_first, _ = wb.order(f_sn, f_mv, m_sn, m_mv)
                lk = float(p_first) if foe_first else (1.0 - float(p_first))
                probs[i] = max(self.cfg.order_eps, min(1.0, lk))
            except Exception:
                probs[i] = 1.0

        # Skip if uninformative (e.g. different move priority brackets)
        if float(np.max(probs) - np.min(probs)) < 1e-6:
            return

        # Adaptive speed-rejuvenation: if all surviving particles strongly disagree with observed order
        # (e.g. an unrepresented fast-wall / mid-speed spread like 25 Spe Bold Primarina),
        # spawn speed-shifted variants from top-3 particles, replay prior history, and score all together.
        if (
            record
            and self.cfg.enable_rejuvenation
            and len(parts) < int(self.cfg.max_rejuv_particles)
        ):
            w_cur = self.slot_probs(foe_idx)
            p_marg = float(np.sum(w_cur * probs))
            if p_marg < 0.05:
                added_probs = self._adaptive_speed_rejuvenation(foe_idx, ev, probs)
                if added_probs is not None:
                    probs = added_probs
                    parts = self.particles[foe_idx]

        self.log_w[foe_idx] = self.log_w[foe_idx] + np.log(probs)
        self._normalize_slot_inplace(foe_idx)
        if record:
            self.events[foe_idx].append(ev)
            self.obs_counts[foe_idx] += 1

    @staticmethod
    def _shift_evs_to_spe(evs: tuple[int, int, int, int, int, int], target_spe: int) -> tuple[int, int, int, int, int, int] | None:
        arr = [int(x) for x in evs]
        if arr[5] >= target_spe or target_spe > 32:
            return None
        need = target_spe - arr[5]
        for st_idx in (2, 4, 0, 1, 3):
            take = min(arr[st_idx], need)
            arr[st_idx] -= take
            need -= take
            if need <= 0:
                break
        if need > 0:
            return None
        arr[5] = target_spe
        return (arr[0], arr[1], arr[2], arr[3], arr[4], arr[5])

    def _adaptive_speed_rejuvenation(
        self, foe_idx: int, cur_ev: dict[str, Any], cur_probs: np.ndarray
    ) -> np.ndarray | None:
        """Spawn speed-shifted particles from top-3 surviving sets and replay past physics."""
        parts = self.particles[foe_idx]
        w_cur = self.slot_probs(foe_idx)
        top_idx = np.argsort(w_cur)[::-1][:3]
        existing = {(p.item, p.ability, p.nature, p.evs) for p in parts}
        new_keys: set[tuple[str, str, str, tuple[int, int, int, int, int, int]]] = set()
        budget = max(0, int(self.cfg.max_rejuv_particles) - len(parts))
        if budget <= 0:
            return None

        new_parts: list[SetParticle] = []
        new_lws: list[float] = []
        for idx_np in top_idx:
            base_p = parts[int(idx_np)]
            fast_nat = "Jolly" if base_p.evs[1] >= base_p.evs[3] else "Timid"
            cands: list[tuple[str, tuple[int, int, int, int, int, int]]] = []
            for t_spe in (24, 32):
                shifted = self._shift_evs_to_spe(base_p.evs, t_spe)
                if shifted is not None:
                    cands.append((base_p.nature, shifted))
                    if base_p.nature != fast_nat:
                        cands.append((fast_nat, shifted))
            if base_p.nature != fast_nat:
                cands.append((fast_nat, base_p.evs))
            for nat, pts in cands:
                key = (base_p.item, base_p.ability, nat, pts)
                if key in existing or key in new_keys:
                    continue
                new_keys.add(key)
                np_p = SetParticle(
                    item=base_p.item,
                    ability=base_p.ability,
                    nature=nat,
                    evs=pts,
                    spread_tag="rejuv_spe",
                )
                p_it = self.item_priors[foe_idx].get(np_p.item, 0.01)
                p_ab = self.ability_priors[foe_idx].get(np_p.ability, 0.2)
                new_parts.append(np_p)
                new_lws.append(math.log(max(1e-12, p_it * p_ab * 0.20)))
                if len(new_parts) >= budget:
                    break
            if len(new_parts) >= budget:
                break

        if not new_parts:
            return None

        # Replay past physics events strictly onto `new_parts` only, then append to main cloud
        self.rejuvenations += 1
        old_n = len(parts)
        sub_lws = np.asarray(new_lws, dtype=np.float64)
        for ev in self.events[foe_idx]:
            if ev["kind"] == "order" and self.cfg.enable_order:
                ev_p = np.ones(len(new_parts), dtype=np.float64)
                for i, p in enumerate(new_parts):
                    try:
                        wb = self._build_world_for_slot(ev["pre_tracker"], foe_idx, p, ev["own_mega"], seed=9300 + i)
                        pf, _ = wb.order(ev["foe_slot_name"], ev["foe_move"], ev["my_slot_name"], ev["my_move"])
                        lk = float(pf) if ev["foe_first"] else (1.0 - float(pf))
                        ev_p[i] = max(self.cfg.order_eps, min(1.0, lk))
                    except Exception:
                        ev_p[i] = 1.0
                sub_lws = sub_lws + np.log(ev_p)
            elif ev["kind"] == "damage" and self.cfg.enable_damage:
                # Temporarily evaluate damage on sub-cloud without touching main cloud
                ev_p = self._eval_damage_lks_for_particles(foe_idx, ev, new_parts)
                sub_lws = sub_lws + np.log(ev_p)
            elif ev["kind"] == "neg" and self.cfg.enable_neg_evidence:
                ev_p = self._eval_neg_mults_for_particles(ev, new_parts)
                sub_lws = sub_lws + np.log(ev_p)

        # Anchor sub_lws relative to prior scale and append
        cur_p_new = np.ones(len(new_parts), dtype=np.float64)
        for i, p in enumerate(new_parts):
            try:
                wb = self._build_world_for_slot(cur_ev["pre_tracker"], foe_idx, p, cur_ev["own_mega"], seed=9400 + i)
                pf, _ = wb.order(cur_ev["foe_slot_name"], cur_ev["foe_move"], cur_ev["my_slot_name"], cur_ev["my_move"])
                lk = float(pf) if cur_ev["foe_first"] else (1.0 - float(pf))
                cur_p_new[i] = max(self.cfg.order_eps, min(1.0, lk))
            except Exception:
                cur_p_new[i] = 1.0

        self.particles[foe_idx].extend(new_parts)
        # Put new particles at a modest un-normalized offset matching prior scale relative to old log_w
        anchor = float(np.median(self.log_w[foe_idx])) if old_n > 0 else 0.0
        sub_lws = sub_lws - float(np.max(sub_lws)) + anchor - 0.5
        self.log_w[foe_idx] = np.concatenate([self.log_w[foe_idx], sub_lws])
        self._normalize_slot_inplace(foe_idx)
        return np.concatenate([cur_probs, cur_p_new])

    def _flush_active_move(self, tracker: Any) -> None:
        am = self._active_move
        self._active_move = None
        if am is None:
            return
        hits = am["hits"]
        if not hits or am["skip_dmg"]:
            return
        mv_id = am["move_id"]
        if mv_id in _SKIP_DMG_MOVES:
            return

        # Identify which foe slot was involved
        if am["user_is_foe"] and not am["target_is_foe"]:
            foe_idx = am["user_foe_idx"]
            atk_is_foe = True
            pre_hp = am["pre_own_hp"].get(am["target_slot"])
            if pre_hp is None:
                return
            pre_val, max_hp = pre_hp
        elif not am["user_is_foe"] and am["target_is_foe"]:
            foe_idx = am["target_foe_idx"]
            atk_is_foe = False
            pre_val = am["pre_foe_pct"].get(am["target_slot"])
            if pre_val is None or pre_val <= 0:
                return
            max_hp = 100
        else:
            return

        if foe_idx is None or not self.initialized or not self.particles[foe_idx]:
            return

        if self.cfg.enable_damage:
            ev = {
                "kind": "damage",
                "pre_tracker": am["pre_tracker"],
                "own_mega": am["own_mega"],
                "atk_slot_name": am["user_slot"],
                "tgt_slot_name": am["target_slot"],
                "atk_is_foe": atk_is_foe,
                "move_id": mv_id,
                "pre_val": int(pre_val),
                "max_hp": int(max_hp),
                "hits": hits,
            }
            self._score_damage_event(foe_idx, ev, record=True)

        if self.cfg.enable_neg_evidence:
            self._check_move_negative_evidence(foe_idx, am, atk_is_foe, hits, pre_val, max_hp)

    def _eval_damage_lks_for_particles(
        self, foe_idx: int, ev: dict[str, Any], parts: list[SetParticle]
    ) -> np.ndarray:
        """Compute damage likelihoods for every particle in `parts` without mutating state."""
        pre_tr = ev["pre_tracker"]
        own_mega = ev["own_mega"]
        atk_sn = ev["atk_slot_name"]
        tgt_sn = ev["tgt_slot_name"]
        atk_is_foe = ev["atk_is_foe"]
        mv_id = ev["move_id"]
        pre_val = int(ev["pre_val"])
        max_hp_own = int(ev["max_hp"])
        hits = ev["hits"]

        lks = np.ones(len(parts), dtype=np.float64)
        for i, p in enumerate(parts):
            try:
                wb = self._build_world_for_slot(pre_tr, foe_idx, p, own_mega, seed=9200 + i)
                dc = json.loads(wb.damage(atk_sn, mv_id, tgt_sn))
                if not dc.get("damaging") or dc.get("immune"):
                    continue
                dc_hits = dc.get("hits") or []
                if not dc_hits:
                    continue

                if atk_is_foe:
                    n_eval = min(len(hits), len(dc_hits))
                    cur_hp = pre_val
                    prod_lk = 1.0
                    sigma = max(2.0, self.cfg.dmg_sigma_frac * float(max_hp_own))
                    for h_i in range(n_eval):
                        h_obs = hits[h_i]
                        if cur_hp <= 0:
                            break
                        roll_key = "crit" if h_obs["crit"] else "normal"
                        rolls = [int(x) for x in dc_hits[h_i].get(roll_key) or []]
                        if not rolls:
                            continue
                        r_min, r_max = min(rolls), max(rolls)
                        if h_obs["is_ko"] or h_obs["survived"]:
                            p_ex = sum(1 for r in rolls if r >= cur_hp) / float(len(rolls))
                            dist = 0.0 if r_max >= cur_hp else float(cur_hp - r_max)
                        else:
                            d_obs = cur_hp - int(h_obs["post_val"])
                            if d_obs < 0:
                                continue
                            p_ex = sum(1 for r in rolls if r == d_obs) / float(len(rolls))
                            if r_min <= d_obs <= r_max:
                                dist = 0.0
                            else:
                                dist = float(min(abs(d_obs - r_min), abs(d_obs - r_max)))
                        cur_hp = int(h_obs["post_val"])
                        lk_h = (1.0 - self.cfg.dmg_eps) * p_ex + self.cfg.dmg_eps * math.exp(-0.5 * (dist / sigma) ** 2)
                        prod_lk *= max(1e-6, lk_h)
                    lks[i] = prod_lk
                else:
                    foe_maxhp = max(1, int(dc.get("targetMaxhp") or 150))
                    h_obs = hits[0]
                    roll_key = "crit" if h_obs["crit"] else "normal"
                    rolls = [int(x) for x in dc_hits[0].get(roll_key) or []]
                    if not rolls:
                        continue
                    cand_h_pre = _possible_hp_for_pct(pre_val, foe_maxhp)
                    if not cand_h_pre:
                        continue
                    total_trials = len(cand_h_pre) * len(rolls)
                    matches = 0
                    pred_pcts: list[int] = []
                    post_pct = int(h_obs["post_val"])
                    multi_hit_ko = len(hits) > 1 and hits[-1]["is_ko"] and not h_obs["is_ko"]
                    for h0 in cand_h_pre:
                        for r in rolls:
                            if h_obs["is_ko"] or h_obs["survived"]:
                                if r >= h0:
                                    matches += 1
                                pred_pcts.append(0 if r >= h0 else _shown_pct(h0 - r, foe_maxhp))
                            else:
                                h1 = h0 - r
                                p1 = _shown_pct(h1, foe_maxhp)
                                pred_pcts.append(p1)
                                if h1 > 0 and p1 == post_pct:
                                    matches += 1
                    p_ex = matches / float(total_trials)
                    p_lo, p_hi = min(pred_pcts), max(pred_pcts)
                    if h_obs["is_ko"] or h_obs["survived"]:
                        if multi_hit_ko:
                            continue
                        dist_pct = 0.0 if max(rolls) >= min(cand_h_pre) else 100.0 * float(min(cand_h_pre) - max(rolls)) / float(foe_maxhp)
                    elif p_lo <= post_pct <= p_hi:
                        dist_pct = 0.0
                    else:
                        dist_pct = float(min(abs(post_pct - p_lo), abs(post_pct - p_hi)))
                    sigma_pct = max(2.5, self.cfg.dmg_sigma_frac * 100.0)
                    lk = (1.0 - self.cfg.dmg_eps) * p_ex + self.cfg.dmg_eps * math.exp(-0.5 * (dist_pct / sigma_pct) ** 2)
                    lks[i] = max(1e-6, lk)
            except Exception:
                lks[i] = 1.0
        return lks

    def _score_damage_event(self, foe_idx: int, ev: dict[str, Any], *, record: bool) -> None:
        parts = self.particles[foe_idx]
        if not parts:
            return
        lks = self._eval_damage_lks_for_particles(foe_idx, ev, parts)
        if float(np.max(lks) - np.min(lks)) < 1e-6:
            return
        self.log_w[foe_idx] = self.log_w[foe_idx] + np.log(lks)
        self._normalize_slot_inplace(foe_idx)
        if record:
            self.events[foe_idx].append(ev)
            self.obs_counts[foe_idx] += 1

    def _check_move_negative_evidence(
        self,
        foe_idx: int,
        am: dict[str, Any],
        atk_is_foe: bool,
        hits: list[dict[str, Any]],
        pre_val: int,
        max_hp: int,
    ) -> None:
        if am["magic_room"] or self.item_tampered[foe_idx] or self.orig_item[foe_idx] is not None:
            return
        mv_id = am["move_id"]
        mv_meta = self.fmt_idx.move_info.get(mv_id) or {}
        if atk_is_foe:
            # Foe attacked directly and dealt damage, yet no Life Orb recoil observed
            if not am["saw_lo_recoil"] and mv_meta.get("category") in ("Physical", "Special"):
                if not mv_meta.get("has_secondary"):
                    self._apply_and_record_neg(foe_idx, {"kind": "no_lifeorb_plain"})
                else:
                    self._apply_and_record_neg(foe_idx, {"kind": "no_lifeorb_secondary"})
        else:
            # We attacked foe
            if len(hits) == 1 and pre_val == 100 and hits[0]["is_ko"] and not am["saw_sash"]:
                self._apply_and_record_neg(foe_idx, {"kind": "no_focussash"})
            last_hit = hits[-1]
            if not last_hit["is_ko"] and 1 <= int(last_hit["post_val"]) <= 50 and not am["saw_sitrus"]:
                self._apply_and_record_neg(foe_idx, {"kind": "no_sitrus"})
            if am["saw_se"] and am["se_type"] and not am["saw_resist_berry"]:
                self._apply_and_record_neg(foe_idx, {"kind": "no_resist_berry", "se_type": str(am["se_type"])})

    def _apply_and_record_neg(self, foe_idx: int, ev: dict[str, Any]) -> None:
        if not self.initialized or not self.particles[foe_idx] or self.item_tampered[foe_idx]:
            return
        if self.orig_item[foe_idx] is not None:
            return
        changed = self._score_neg_event(foe_idx, ev, record=True)
        if changed:
            self.obs_counts[foe_idx] += 1

    def _eval_neg_mults_for_particles(
        self, ev: dict[str, Any], parts: list[SetParticle]
    ) -> np.ndarray:
        """Compute non-trigger negative evidence multipliers for every particle in `parts`."""
        kind = ev["kind"]
        decay = self.cfg.neg_decay
        mults = np.ones(len(parts), dtype=np.float64)
        for i, p in enumerate(parts):
            if kind == "no_lifeorb_plain":
                if p.item == "lifeorb" and p.ability != "magicguard":
                    mults[i] = decay
            elif kind == "no_lifeorb_secondary":
                if p.item == "lifeorb" and p.ability not in ("magicguard", "sheerforce"):
                    mults[i] = decay
            elif kind == "no_leftovers":
                if p.item == "leftovers":
                    mults[i] = decay
            elif kind == "no_sitrus":
                if p.item == "sitrusberry":
                    mults[i] = decay
            elif kind == "no_focussash":
                if p.item == "focussash":
                    mults[i] = decay
            elif kind == "no_resist_berry":
                se_type = ev.get("se_type")
                if self.fmt_idx.resist_berry_types.get(p.item) == se_type:
                    mults[i] = decay
        return mults

    def _score_neg_event(self, foe_idx: int, ev: dict[str, Any], *, record: bool) -> bool:
        parts = self.particles[foe_idx]
        if not parts:
            return False
        mults = self._eval_neg_mults_for_particles(ev, parts)
        if float(np.max(mults) - np.min(mults)) < 1e-6:
            return False
        self.log_w[foe_idx] = self.log_w[foe_idx] + np.log(mults)
        self._normalize_slot_inplace(foe_idx)
        if record:
            self.events[foe_idx].append(ev)
        return True

    def _world_moves(self, slot: int, count: int, rng: np.random.Generator | None) -> list[list[str]]:
        """Prepare the legal pool once per slot. Sets may repeat across worlds."""
        revealed = self.revealed_moves[slot][:4]
        need = 4 - len(revealed)
        if not need:
            return [revealed] * count
        legal = self.fmt_idx.learnsets.get(self.foe_species[slot], [])
        pool = [m for m in legal if m not in revealed and m not in _REDIRECT_MOVES]
        probs = self.belief_move_probs[slot]
        if probs:
            pool.sort(key=lambda m: probs.get(m, 0.0), reverse=True)
        greedy = revealed + pool[:need]
        temp = self.cfg.move_temperature
        if rng is None or self._move_logits is None or temp is None:
            return [greedy] * count

        from pokezero.search_belief import BeliefSampler

        candidates = np.asarray([self.fmt_idx.mv_id_to_cat[m] for m in pool if m in probs], dtype=np.int64)
        if len(candidates) <= need:
            return [greedy] * count
        result = [greedy]
        for _ in range(1, count):
            picked = BeliefSampler._pick_top_k_moves(
                self._move_logits[slot], candidates, set(), need, greedy=False, temp=temp, rng=rng
            )
            result.append(revealed + [self.fmt_idx.move_ids[i] for i in picked])
        return result

    def sample_world_assumptions(
        self,
        tracker: Any,
        n_worlds: int,
        rng: np.random.Generator,
        *,
        brought_per_world: list[list[int] | None] | None = None,
    ) -> list[str]:
        """Generate `W` Ninjask `Assumptions` JSONs via systematic (stratified) sampling across particles."""
        n_w = max(1, int(n_worlds))
        if not self.initialized:
            return [json.dumps({"brought": b}, ensure_ascii=False) if b is not None else "{}" for b in (brought_per_world or [None] * n_w)]

        self._sync_foe_slot_map(tracker)
        active_indices = set(self._slot_to_foe_idx.values())
        slot_order = sorted(range(6), key=lambda k: (0 if k in active_indices else 1, k))

        # World-by-world slot picks with systematic resampling + cross-slot Item Clause
        chosen_per_world: list[list[SetParticle | None]] = [[None] * 6 for _ in range(n_w)]
        used_items_per_world: list[set[str]] = [set() for _ in range(n_w)]
        used_mega_per_world: list[bool] = [False for _ in range(n_w)]
        for k in range(6):
            if self.orig_item[k] and not self.item_tampered[k]:
                for wi in range(n_w):
                    used_items_per_world[wi].add(self.orig_item[k])
                    if self.orig_item[k] in self.fmt_idx.mega_stones_set:
                        used_mega_per_world[wi] = True

        for k in slot_order:
            parts = self.particles[k]
            if not parts:
                continue
            w = self.slot_probs(k)
            # Systematic stratified sample order, shuffled across worlds so active slots don't correlate artificially
            u0 = float(rng.random()) / float(n_w)
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            picks: list[int] = []
            for wi in range(n_w):
                target = min(1.0 - 1e-12, u0 + float(wi) / float(n_w))
                picks.append(int(np.searchsorted(cdf, target, side="right")))
            perm = rng.permutation(n_w) if k not in active_indices else np.arange(n_w)

            for wi in range(n_w):
                p_idx = picks[int(perm[wi])]
                cand = parts[min(p_idx, len(parts) - 1)]
                # Enforce cross-slot Item Clause & single Mega Stone when slot item isn't already locked
                if self.orig_item[k] is None:
                    it = cand.item
                    conflict = (it and it in used_items_per_world[wi]) or (
                        it in self.fmt_idx.mega_stones_set and used_mega_per_world[wi]
                    )
                    if conflict:
                        # Pick highest-weight compatible particle
                        valid_i = [
                            idx_p
                            for idx_p, cp in enumerate(parts)
                            if (not cp.item or cp.item not in used_items_per_world[wi])
                            and not (cp.item in self.fmt_idx.mega_stones_set and used_mega_per_world[wi])
                        ]
                        if valid_i:
                            sub_w = w[valid_i]
                            s_w = float(sub_w.sum())
                            if s_w > 0.0:
                                p_idx = int(rng.choice(valid_i, p=sub_w / s_w))
                            else:
                                p_idx = valid_i[0]
                            cand = parts[p_idx]
                    if cand.item:
                        used_items_per_world[wi].add(cand.item)
                        if cand.item in self.fmt_idx.mega_stones_set:
                            used_mega_per_world[wi] = True
                chosen_per_world[wi][k] = cand

        # A separate stream leaves subsequent Search seeds paired with the greedy arm.
        move_rng = None
        if n_w > 1 and self._move_logits is not None and (self.cfg.move_temperature or 0) > 0:
            move_rng = np.random.default_rng(copy.deepcopy(rng.bit_generator).random_raw())
        moves = [self._world_moves(k, n_w, move_rng) for k in range(6)]
        out_jsons: list[str] = []
        for wi in range(n_w):
            foe_payload: list[dict[str, Any] | None] = []
            for k in range(6):
                part = chosen_per_world[wi][k]
                if part is None:
                    foe_payload.append(None)
                    continue
                entry: dict[str, Any] = {
                    "item": part.item,
                    "nature": part.nature,
                    "evs": part.evs_dict(),
                }
                if part.ability:
                    entry["ability"] = part.ability
                mvs = moves[k][wi]
                if mvs:
                    entry["moves"] = mvs
                foe_payload.append(entry)
            payload: dict[str, Any] = {"foe": foe_payload}
            if brought_per_world is not None and wi < len(brought_per_world) and brought_per_world[wi] is not None:
                payload["brought"] = [int(x) for x in brought_per_world[wi]]
            out_jsons.append(json.dumps(payload, ensure_ascii=False))
        return out_jsons



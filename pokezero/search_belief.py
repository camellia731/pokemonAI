"""Opponent set catalog, hidden team sampling and public preview evidence."""
from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import math
from typing import Any

import numpy as np

from pokezero.model import NUM_MON_SLOTS
from pokezero.teams import FormatHelper, ParsedMon, parse_packed_team, serialize_packed_team, to_id


@functools.lru_cache(maxsize=512)
def _parse_packed_team_cached(packed: str) -> tuple[ParsedMon, ...]:
    """Cached ``parse_packed_team`` for repeated reads of the same own team."""
    return tuple(parse_packed_team(packed))


_PLUS_SPE_NATURES: frozenset[str] = frozenset({"timid", "hasty", "jolly", "naive"})
_MINUS_SPE_NATURES: frozenset[str] = frozenset({"brave", "relaxed", "quiet", "sassy"})


def champions_spe_stat(base_spe: int, spe_points: int, nature: str) -> int:
    """Compute exact Champions Level-50 Speed stat matching ``Ninjask/src/team.rs``."""
    v = int(base_spe) + int(spe_points) + 20
    nl = nature.strip().lower()
    if nl in _PLUS_SPE_NATURES:
        v = ((v * 110) & 0xFFFF) // 100
    elif nl in _MINUS_SPE_NATURES:
        v = ((v * 90) & 0xFFFF) // 100
    return int(v)


def effective_spe_for_obs_bounds(
    raw_spe: int,
    item_id: str,
    ability_id: str,
    *,
    magic_room: bool = False,
) -> float:
    """Apply item multipliers matching ``Ninjask/src/tracker.rs`` ``obsSpeLo``/``obsSpeHi``."""
    if not magic_room and ability_id != "klutz":
        if item_id == "choicescarf":
            return float(raw_spe) * 1.5
        if item_id == "ironball":
            return float(raw_spe) * 0.5
    return float(raw_spe)


def _masked_log_softmax(logits: np.ndarray, valid_idx: np.ndarray) -> np.ndarray:
    """Compute masked log-softmax over ``valid_idx`` entries, returning ``-1e9`` elsewhere."""
    out = np.full(len(logits), -1e9, dtype=np.float64)
    cands = valid_idx[valid_idx < len(logits)]
    if len(cands) == 0:
        return out
    sub = logits[cands].astype(np.float64)
    mmax = float(sub.max())
    shifted = sub - mmax
    lse = math.log(max(1e-12, float(np.exp(np.clip(shifted, -40.0, 0.0)).sum())))
    out[cands] = shifted - lse
    return out


@functools.lru_cache(maxsize=8192)
def canonical_team_key(packed: str) -> str:
    """Order-invariant canonical team key (normalizes both move order and 6-mon slot order)."""
    mons = parse_packed_team(packed)
    if not mons:
        return packed
    mon_keys = sorted(
        "|".join(
            [
                str(m.species),
                str(m.item),
                str(m.ability),
                ",".join(sorted(str(mv) for mv in m.moves[:4])),
                str(m.nature),
                ",".join(str(int(p)) for p in m.points[:6]),
            ]
        )
        for m in mons
    )
    return "]".join(mon_keys)


@dataclasses.dataclass(frozen=True)
class CandidateSet:
    """Complete correlated opponent Pokemon set (moves + item + ability + nature + EVs)."""

    sp_cat: int
    item_cat: int
    item_id: str
    ability_cat: int
    ability_id: str
    move_cats: tuple[int, ...]
    move_ids: tuple[str, ...]
    nature: str
    evs: tuple[int, int, int, int, int, int]
    prior_weight: float
    human_count: int
    ai_count: int
    has_status_move: bool
    team_contribs: dict[str, tuple[int, int]] = dataclasses.field(
        default_factory=dict, compare=False, repr=False
    )

    def evs_dict(self) -> dict[str, int]:
        return {
            "hp": int(self.evs[0]),
            "atk": int(self.evs[1]),
            "def": int(self.evs[2]),
            "spa": int(self.evs[3]),
            "spd": int(self.evs[4]),
            "spe": int(self.evs[5]),
        }

    def raw_speed(self, base_spe: int) -> int:
        return champions_spe_stat(base_spe, self.evs[5], self.nature)

    def effective_speed(self, base_spe: int, *, magic_room: bool = False) -> float:
        return effective_spe_for_obs_bounds(
            self.raw_speed(base_spe),
            self.item_id,
            self.ability_id,
            magic_room=magic_room,
        )


class OpponentSetCatalog:
    """Per-species correlated set catalog separating human-meta and AI-ladder priors."""

    def __init__(
        self,
        *,
        sets_by_sp_cat: dict[int, list[CandidateSet]],
        base_spe_by_sp_cat: dict[int, int],
        human_totals: dict[int, int] | None = None,
        ai_totals: dict[int, int] | None = None,
        human_weight: float = 1.0,
        ai_weight: float = 0.0,
    ) -> None:
        self.sets_by_sp_cat = sets_by_sp_cat
        self.base_spe_by_sp_cat = base_spe_by_sp_cat
        self.human_totals = dict(human_totals or {})
        self.ai_totals = dict(ai_totals or {})
        self.human_weight = float(human_weight)
        self.ai_weight = float(ai_weight)
        self.total_sets = sum(len(v) for v in sets_by_sp_cat.values())

    @classmethod
    def from_team_pools(
        cls,
        catalog: dict[str, Any],
        format_data: dict[str, Any],
        *,
        human_teams: tuple[str, ...] | list[str] = (),
        ai_teams: tuple[str, ...] | list[str] = (),
        human_weight: float = 1.0,
        ai_weight: float = 0.0,
    ) -> "OpponentSetCatalog":
        """Build deduplicated per-species ``CandidateSet`` pools with independent human/AI priors."""
        helper = FormatHelper(format_data)
        species_ids = list(catalog["species_ids"])
        move_ids = list(catalog["move_ids"])
        ability_ids = list(catalog["ability_ids"])
        item_ids = list(catalog["item_ids"])
        move_stats = np.asarray(catalog["move_stats"], dtype=np.float32)

        sp_to_cat = {to_id(s): i for i, s in enumerate(species_ids)}
        mv_to_cat = {to_id(m): i for i, m in enumerate(move_ids)}
        ab_to_cat = {to_id(a): i for i, a in enumerate(ability_ids)}
        it_to_cat = {to_id(it): i for i, it in enumerate(item_ids)}
        is_status = (
            move_stats[:, 21] > 0.5
            if move_stats.ndim == 2 and move_stats.shape[1] > 21
            else np.zeros((len(move_ids),), dtype=bool)
        )

        base_spe_by_sp_cat: dict[int, int] = {}
        for sp_entry in format_data.get("species") or []:
            if not isinstance(sp_entry, dict):
                continue
            sid = to_id(str(sp_entry.get("id") or sp_entry.get("name") or ""))
            sc = sp_to_cat.get(sid)
            if sc is None:
                continue
            bs = sp_entry.get("baseStats") or {}
            if "spe" in bs:
                base_spe_by_sp_cat[sc] = int(bs["spe"])

        # Map (base_sp_cat, item_cat) -> mega_sp_cat when an item Mega-evolves that species.
        mega_target_by_stone: dict[tuple[int, int], int] = {}
        for it_entry in format_data.get("items") or []:
            if not isinstance(it_entry, dict):
                continue
            ms = it_entry.get("megaStone")
            if not isinstance(ms, dict):
                continue
            it_c = it_to_cat.get(to_id(str(it_entry.get("id") or "")))
            if it_c is None or it_c <= 1:
                continue
            for src_name, dst_name in ms.items():
                src_c = sp_to_cat.get(helper.resolve_species(to_id(str(src_name))))
                dst_c = sp_to_cat.get(helper.resolve_species(to_id(str(dst_name))))
                if src_c is not None and dst_c is not None:
                    mega_target_by_stone[(src_c, it_c)] = dst_c

        # Accumulate per (base_sp_cat, set_key) counts separately for human and AI sources.
        counts: dict[int, dict[tuple[Any, ...], list[int]]] = {}
        contribs: dict[int, dict[tuple[Any, ...], dict[str, list[int]]]] = {}
        meta_payload: dict[tuple[int, tuple[Any, ...]], tuple[Any, ...]] = {}
        human_totals: dict[int, int] = {}
        ai_totals: dict[int, int] = {}

        def _ingest(teams: tuple[str, ...] | list[str], is_human: bool) -> None:
            for packed in teams:
                if not packed:
                    continue
                tkey = canonical_team_key(packed)
                for mon in _parse_packed_team_cached(packed):
                    sid = helper.resolve_species(to_id(mon.species))
                    base_sid = helper.base_species_key(sid)
                    sc = sp_to_cat.get(sid) or sp_to_cat.get(base_sid)
                    if sc is None or sc <= 0:
                        continue
                    it_raw = to_id(mon.item or "")
                    it_id = helper.resolve_item(it_raw) if it_raw else ""
                    it_c = it_to_cat.get(it_id, -1) if it_id else 1
                    if it_c < 1:
                        it_c = 1
                        it_id = ""
                    it_str = item_ids[it_c] if 2 <= it_c < len(item_ids) else ""

                    ab_id = helper.resolve_ability(to_id(mon.ability or "")) if mon.ability else ""
                    ab_c = ab_to_cat.get(ab_id, 0) if ab_id else 0
                    if ab_c <= 0:
                        sp_e = helper.species_by_id.get(sid) or helper.species_by_id.get(base_sid) or {}
                        first_ab = str((sp_e.get("abilities") or {}).get("0") or "")
                        ab_id = helper.resolve_ability(to_id(first_ab)) if first_ab else ""
                        ab_c = ab_to_cat.get(ab_id, 0) if ab_id else 0
                    ab_str = ability_ids[ab_c] if 0 < ab_c < len(ability_ids) else ""

                    mv_cats: list[int] = []
                    seen_m: set[int] = set()
                    for m_raw in mon.moves[:4]:
                        mid = helper.resolve_move(to_id(m_raw))
                        mc = mv_to_cat.get(mid)
                        if mc is not None and mc > 0 and mc not in seen_m:
                            seen_m.add(mc)
                            mv_cats.append(mc)
                    if not mv_cats:
                        continue
                    mv_cats_t = tuple(mv_cats)
                    mv_strs_t = tuple(move_ids[m] for m in mv_cats_t)
                    nat = (mon.nature or "Serious").strip() or "Serious"
                    pts = tuple(int(x) for x in (mon.points[:6] if len(mon.points) >= 6 else [0] * 6))
                    has_st = any(m < len(is_status) and bool(is_status[m]) for m in mv_cats_t)

                    s_key = (it_c, ab_c, tuple(sorted(mv_cats_t)), nat, pts)
                    sp_bucket = counts.setdefault(sc, {})
                    pair = sp_bucket.get(s_key)
                    if pair is None:
                        pair = [0, 0]
                        sp_bucket[s_key] = pair
                        meta_payload[(sc, s_key)] = (
                            it_c,
                            it_str,
                            ab_c,
                            ab_str,
                            mv_cats_t,
                            mv_strs_t,
                            nat,
                            pts,
                            has_st,
                        )
                    tc_bucket = contribs.setdefault(sc, {}).setdefault(s_key, {})
                    tc_pair = tc_bucket.get(tkey)
                    if tc_pair is None:
                        tc_pair = [0, 0]
                        tc_bucket[tkey] = tc_pair
                    if is_human:
                        pair[0] += 1
                        tc_pair[0] += 1
                        human_totals[sc] = human_totals.get(sc, 0) + 1
                    else:
                        pair[1] += 1
                        tc_pair[1] += 1
                        ai_totals[sc] = ai_totals.get(sc, 0) + 1

        _ingest(human_teams, True)
        _ingest(ai_teams, False)

        hw = max(0.0, float(human_weight))
        aw = max(0.0, float(ai_weight))
        sets_by_sp: dict[int, list[CandidateSet]] = {}
        for sc, sp_bucket in counts.items():
            h_tot = human_totals.get(sc, 0)
            a_tot = ai_totals.get(sc, 0)
            sc_contribs = contribs.get(sc, {})
            raw_entries: list[tuple[float, CandidateSet]] = []
            for s_key, (hc, ac) in sp_bucket.items():
                w = 0.0
                if h_tot > 0 and hw > 0.0:
                    w += hw * (float(hc) / float(h_tot))
                if a_tot > 0 and aw > 0.0:
                    w += aw * (float(ac) / float(a_tot))
                if w <= 0.0:
                    # Fallback if both active weights are 0 for the only present source
                    w = float(hc + ac)
                it_c, it_str, ab_c, ab_str, mv_cats_t, mv_strs_t, nat, pts, has_st = meta_payload[(sc, s_key)]
                tc_map = {k: (int(v[0]), int(v[1])) for k, v in sc_contribs.get(s_key, {}).items()}
                cset = CandidateSet(
                    sp_cat=sc,
                    item_cat=it_c,
                    item_id=it_str,
                    ability_cat=ab_c,
                    ability_id=ab_str,
                    move_cats=mv_cats_t,
                    move_ids=mv_strs_t,
                    nature=nat,
                    evs=pts,
                    prior_weight=w,
                    human_count=hc,
                    ai_count=ac,
                    has_status_move=has_st,
                    team_contribs=tc_map,
                )
                raw_entries.append((w, cset))
            w_sum = sum(w for w, _ in raw_entries)
            if w_sum > 0.0:
                norm_sets = [
                    dataclasses.replace(cs, prior_weight=float(w / w_sum))
                    for w, cs in sorted(raw_entries, key=lambda x: x[0], reverse=True)
                ]
                sets_by_sp[sc] = norm_sets

        # Also index Mega species -> sets holding the matching Mega Stone so active Megas match cleanly.
        mega_buckets: dict[int, list[CandidateSet]] = {}
        mega_h_totals: dict[int, int] = {}
        mega_a_totals: dict[int, int] = {}
        for sc, csets in list(sets_by_sp.items()):
            for cs in csets:
                mega_sc = mega_target_by_stone.get((sc, cs.item_cat))
                if mega_sc is not None:
                    mega_buckets.setdefault(mega_sc, []).append(cs)
                    mega_h_totals[mega_sc] = mega_h_totals.get(mega_sc, 0) + int(cs.human_count)
                    mega_a_totals[mega_sc] = mega_a_totals.get(mega_sc, 0) + int(cs.ai_count)
        for mega_sc, mcsets in mega_buckets.items():
            mw_sum = sum(cs.prior_weight for cs in mcsets)
            if mw_sum > 0.0 and mega_sc not in sets_by_sp:
                sets_by_sp[mega_sc] = [
                    dataclasses.replace(cs, prior_weight=float(cs.prior_weight / mw_sum))
                    for cs in mcsets
                ]
                human_totals[mega_sc] = mega_h_totals.get(mega_sc, 0)
                ai_totals[mega_sc] = mega_a_totals.get(mega_sc, 0)

        return cls(
            sets_by_sp_cat=sets_by_sp,
            base_spe_by_sp_cat=base_spe_by_sp_cat,
            human_totals=human_totals,
            ai_totals=ai_totals,
            human_weight=hw,
            ai_weight=aw,
        )

    def sets_for_species(self, sp_cat: int) -> list[CandidateSet]:
        return self.sets_by_sp_cat.get(int(sp_cat), ())

    def sets_for_species_with_weights(
        self, sp_cat: int, *, exclude_team_key: str | None = None
    ) -> list[tuple[CandidateSet, float]]:
        """Return ``(CandidateSet, effective_prior_weight)`` with optional exact Leave-One-Team-Out filtering."""
        all_sets = self.sets_by_sp_cat.get(int(sp_cat), ())
        if not all_sets:
            return []
        if not exclude_team_key or not any(exclude_team_key in cs.team_contribs for cs in all_sets):
            return [(cs, float(cs.prior_weight)) for cs in all_sets]

        rem_h_tot = 0
        rem_a_tot = 0
        surviving: list[tuple[CandidateSet, int, int]] = []
        for cs in all_sets:
            eh, ea = cs.team_contribs.get(exclude_team_key, (0, 0))
            hc = max(0, int(cs.human_count) - int(eh))
            ac = max(0, int(cs.ai_count) - int(ea))
            if hc + ac > 0:
                surviving.append((cs, hc, ac))
                rem_h_tot += hc
                rem_a_tot += ac
        if not surviving:
            return []

        hw = self.human_weight
        aw = self.ai_weight
        raw_out: list[tuple[CandidateSet, float]] = []
        w_sum = 0.0
        for cs, hc, ac in surviving:
            w = 0.0
            if rem_h_tot > 0 and hw > 0.0:
                w += hw * (float(hc) / float(rem_h_tot))
            if rem_a_tot > 0 and aw > 0.0:
                w += aw * (float(ac) / float(rem_a_tot))
            if w <= 0.0:
                w = float(hc + ac)
            raw_out.append((cs, w))
            w_sum += w
        if w_sum <= 0.0:
            inv_n = 1.0 / float(len(raw_out))
            return [(cs, inv_n) for cs, _ in raw_out]
        return [(cs, float(w / w_sum)) for cs, w in raw_out]

    def base_spe(self, sp_cat: int) -> int | None:
        return self.base_spe_by_sp_cat.get(int(sp_cat))


class BeliefSampler:
    """Samples Ninjask ``Assumptions`` JSON strings from Poke-Zero's Opponent Belief Head."""

    def __init__(
        self,
        catalog: dict[str, Any] | None,
        format_data: dict[str, Any] | None = None,
        *,
        set_catalog: OpponentSetCatalog | None = None,
        set_world_ratio: float = 0.75,
        set_prior_weight: float = 0.35,
        use_speed_obs: bool | None = None,
    ) -> None:
        self.catalog = catalog
        self.available = catalog is not None
        self.set_catalog = set_catalog
        self.set_world_ratio = float(np.clip(set_world_ratio, 0.0, 1.0))
        self.set_prior_weight = max(0.0, float(set_prior_weight))
        self.spread_attempts = 0
        self.spread_fallbacks = 0
        self.use_speed_obs = bool((set_catalog is not None) if use_speed_obs is None else use_speed_obs)
        if catalog is None:
            return

        self.species_ids: list[str] = list(catalog["species_ids"])
        self.move_ids: list[str] = list(catalog["move_ids"])
        self.ability_ids: list[str] = list(catalog["ability_ids"])
        self.item_ids: list[str] = list(catalog["item_ids"])
        self.species_stats: np.ndarray = np.asarray(catalog["species_stats"], dtype=np.float32)
        self.move_stats: np.ndarray = np.asarray(catalog["move_stats"], dtype=np.float32)

        self.move_id_to_cat: dict[str, int] = {to_id(m): i for i, m in enumerate(self.move_ids)}
        self.ability_id_to_cat: dict[str, int] = {to_id(a): i for i, a in enumerate(self.ability_ids)}
        self.item_id_to_cat: dict[str, int] = {to_id(it): i for i, it in enumerate(self.item_ids)}

        self.struggle_cat: int = self.move_id_to_cat.get("struggle", -1)
        self.noability_cat: int = self.ability_id_to_cat.get("noability", -1)
        self.assault_vest_cat: int = self.item_id_to_cat.get("assaultvest", -1)
        self.scarf_cat: int = self.item_id_to_cat.get("choicescarf", -1)
        self.choice_item_cats: frozenset[int] = frozenset(
            c
            for name in ("choiceband", "choicespecs", "choicescarf")
            if (c := self.item_id_to_cat.get(name, -1)) > 0
        )
        self.base_spe_by_sp_cat: dict[int, int] = {}
        if format_data is not None:
            sp_to_cat = {to_id(s): i for i, s in enumerate(self.species_ids)}
            for sp_entry in format_data.get("species") or []:
                if not isinstance(sp_entry, dict):
                    continue
                sid = to_id(str(sp_entry.get("id") or sp_entry.get("name") or ""))
                sc = sp_to_cat.get(sid)
                bs = sp_entry.get("baseStats") or {}
                if sc is not None and "spe" in bs:
                    self.base_spe_by_sp_cat[sc] = int(bs["spe"])
        elif set_catalog is not None:
            self.base_spe_by_sp_cat = dict(set_catalog.base_spe_by_sp_cat)
        self.is_status_move: np.ndarray = (
            self.move_stats[:, 21] > 0.5
            if self.move_stats.ndim == 2 and self.move_stats.shape[1] > 21
            else np.zeros((len(self.move_ids),), dtype=bool)
        )
        if len(self.is_status_move) > 0:
            self.is_status_move[0] = False

        all_mv = [i for i in range(1, len(self.move_ids)) if i != self.struggle_cat]
        self.all_legal_moves = np.asarray(all_mv, dtype=np.int64)
        all_ab = [i for i in range(1, len(self.ability_ids)) if i != self.noability_cat]
        self.all_legal_abilities = np.asarray(
            all_ab if all_ab else list(range(1, len(self.ability_ids))),
            dtype=np.int64,
        )
        self.all_legal_items = np.arange(1, len(self.item_ids), dtype=np.int64)

        self.legal_moves_by_sp: dict[int, np.ndarray] = {}
        self.legal_abilities_by_sp: dict[int, np.ndarray] = {}
        self.legal_items_by_sp: dict[int, np.ndarray] = {}
        self.mega_stones_by_sp: dict[int, np.ndarray] = {}

        if format_data is not None:
            helper = FormatHelper(format_data)
            mega_stone_targets: dict[int, set[str]] = {}
            for it_entry in format_data.get("items") or []:
                it_id = to_id(str(it_entry.get("id") or ""))
                it_cat = self.item_id_to_cat.get(it_id)
                if it_cat is None:
                    continue
                ms = it_entry.get("megaStone")
                if isinstance(ms, dict) and ms:
                    mega_stone_targets[it_cat] = {to_id(str(k)) for k in ms.keys()} | {
                        to_id(str(v)) for v in ms.values()
                    }

            base_non_mega_items = [
                i for i in range(1, len(self.item_ids)) if i not in mega_stone_targets
            ]

            for sp_cat in range(1, len(self.species_ids)):
                raw_sid = to_id(self.species_ids[sp_cat])
                sid = helper.resolve_species(raw_sid)
                base_sid = helper.base_species_key(sid)

                # Learnset lookup (Mega forms inherit base species learnsets)
                learn = list(helper.learnsets.get(sid) or [])
                if not learn and base_sid != sid:
                    learn = list(helper.learnsets.get(base_sid) or [])
                mv_cats: list[int] = []
                seen_m: set[int] = set()
                for m_raw in learn:
                    mid = helper.resolve_move(m_raw)
                    mc = self.move_id_to_cat.get(mid)
                    if mc is not None and mc > 0 and mc != self.struggle_cat and mc not in seen_m:
                        seen_m.add(mc)
                        mv_cats.append(mc)
                if mv_cats:
                    self.legal_moves_by_sp[sp_cat] = np.asarray(mv_cats, dtype=np.int64)

                # Legal abilities lookup
                sp_entry = helper.species_by_id.get(sid) or helper.species_by_id.get(base_sid) or {}
                ab_cats: list[int] = []
                seen_a: set[int] = set()
                for v in (sp_entry.get("abilities") or {}).values():
                    if not v:
                        continue
                    aid = helper.resolve_ability(str(v))
                    ac = self.ability_id_to_cat.get(aid)
                    if ac is not None and ac > 0 and ac != self.noability_cat and ac not in seen_a:
                        seen_a.add(ac)
                        ab_cats.append(ac)
                if ab_cats:
                    self.legal_abilities_by_sp[sp_cat] = np.asarray(ab_cats, dtype=np.int64)

                # Legal items (exclude incompatible Mega Stones of other species)
                if mega_stone_targets:
                    sp_keys = {raw_sid, sid, base_sid}
                    allowed_it = list(base_non_mega_items)
                    compatible_stones: list[int] = []
                    for it_cat, tgts in mega_stone_targets.items():
                        if sp_keys & tgts:
                            allowed_it.append(it_cat)
                            compatible_stones.append(it_cat)
                    self.legal_items_by_sp[sp_cat] = np.asarray(sorted(allowed_it), dtype=np.int64)
                    if compatible_stones:
                        self.mega_stones_by_sp[sp_cat] = np.asarray(
                            sorted(compatible_stones), dtype=np.int64
                        )

    def _pick_categorical(
        self,
        logits: np.ndarray,
        candidates: np.ndarray,
        greedy: bool,
        temp: float,
        rng: np.random.Generator,
    ) -> int:
        cands = candidates[candidates < len(logits)]
        if len(cands) == 0:
            return 0
        sub = logits[cands].astype(np.float64)
        if greedy or temp <= 1e-4 or len(cands) == 1:
            return int(cands[int(np.argmax(sub))])
        scaled = np.clip((sub - float(sub.max())) / temp, -40.0, 0.0)
        probs = np.exp(scaled)
        s = float(probs.sum())
        if not math.isfinite(s) or s <= 0.0:
            return int(cands[int(np.argmax(sub))])
        probs /= s
        return int(cands[int(rng.choice(len(cands), p=probs))])

    @staticmethod
    def _pick_top_k_moves(
        logits: np.ndarray,
        candidates: np.ndarray,
        already_known: set[int],
        need: int,
        greedy: bool,
        temp: float,
        rng: np.random.Generator,
    ) -> list[int]:
        if need <= 0:
            return []
        avail = [int(c) for c in candidates if int(c) not in already_known and int(c) < len(logits)]
        if not avail:
            return []
        cand_arr = np.asarray(avail, dtype=np.int64)
        sub = logits[cand_arr].astype(np.float64)
        k = min(need, len(cand_arr))
        if greedy or temp <= 1e-4 or len(cand_arr) <= k:
            order = np.argsort(sub)[::-1][:k]
            return [int(cand_arr[int(i)]) for i in order]

        chosen: list[int] = []
        pool = list(avail)
        scores = sub.copy()
        for _ in range(k):
            scaled = np.clip((scores - float(scores.max())) / temp, -40.0, 0.0)
            p = np.exp(scaled)
            s = float(p.sum())
            if not math.isfinite(s) or s <= 0.0:
                idx = int(np.argmax(scores))
            else:
                p /= s
                idx = int(rng.choice(len(pool), p=p))
            chosen.append(int(pool[idx]))
            pool.pop(idx)
            scores = np.delete(scores, idx)
        return chosen

    def apply_filtered_spreads(self, assumptions, ids, belief, view, world, rng):
        payload = json.loads(assumptions)
        bounds, _, _, magic = self._extract_foe_extended_view(ids, view)
        for slot, entry in enumerate(payload.get("foe", [])):
            if entry is None or not ids[slot + 6, 0]:
                continue
            sp, item, ability = map(int, ids[slot + 6, :3])
            moves = [int(x) for x in ids[slot + 6, 3:7] if x]
            item = self.item_id_to_cat.get(to_id(entry.get("item") or ""), item)
            ability = self.ability_id_to_cat.get(to_id(entry.get("ability") or ""), ability)
            moves.extend(self.move_id_to_cat.get(to_id(m), 0) for m in entry.get("moves", []))
            entry["nature"], entry["evs"] = self._world_spread(belief, slot, sp, moves, item,
                ability, bounds.get(slot), magic, world, rng)
        return json.dumps(payload)

    def _world_spread(self, belief, slot, sp_cat, moves, item, ability, bounds, magic_room, world_idx, rng):
        from pokezero.draft_catalog import _NATURES_21, _normalize_to_66
        self.spread_attempts += 1
        logits, points = (np.asarray(x).reshape(6, -1)[slot].astype(float) for x in belief[3:5])
        nature_p = np.exp(logits - logits.max())
        nature_p /= nature_p.sum()
        weights = points.copy()
        attacks = self.move_stats[[i for i in moves if 0 < i < len(self.move_stats)], 19:21]
        if len(attacks):
            phys, spec = attacks.sum(axis=0)
            if phys and not spec:
                weights[3] = 0
            if spec and not phys:
                weights[1] = 0
        weights /= weights.sum()
        lo, hi = bounds or (None, None)
        for trial in range(16):
            greedy = world_idx == 0 and trial == 0
            nature = _NATURES_21[int(nature_p.argmax() if greedy else rng.choice(21, p=nature_p))][0]
            raw = np.rint(66 * weights) if greedy else rng.multinomial(66, weights)
            pts = _normalize_to_66(raw.astype(int).tolist())
            if lo is not None or hi is not None:
                base = self.base_spe_by_sp_cat.get(sp_cat)
                if base is None:
                    break
                speed = effective_spe_for_obs_bounds(champions_spe_stat(base, pts[5], nature),
                    self.item_ids[item] if item >= 2 else "", self.ability_ids[ability] if ability > 0 else "",
                    magic_room=magic_room)
                if (lo is not None and speed < lo) or (hi is not None and speed > hi):
                    continue
            return nature, dict(zip(("hp","atk","def","spa","spd","spe"), pts))
        self.spread_fallbacks += 1
        return self._infer_nature_and_evs(sp_cat, moves, world_idx, True, effective_item_cat=item,
                                         spe_bounds=bounds, magic_room=magic_room)

    def _infer_nature_and_evs(
        self,
        sp_cat: int,
        all_move_cats: list[int],
        world_idx: int,
        used_belief: bool,
        *,
        effective_item_cat: int = 0,
        spe_bounds: tuple[int | None, int | None] | None = None,
        magic_room: bool = False,
    ) -> tuple[str, dict[str, int]]:
        phys = 0
        spec = 0
        for mc in all_move_cats:
            if 0 < mc < len(self.move_stats):
                if self.move_stats[mc, 19] > 0.5:
                    phys += 1
                elif self.move_stats[mc, 20] > 0.5:
                    spec += 1

        if 0 < sp_cat < len(self.species_stats):
            base_atk = float(self.species_stats[sp_cat, 1]) * 255.0
            base_def = float(self.species_stats[sp_cat, 2]) * 255.0
            base_spa = float(self.species_stats[sp_cat, 3]) * 255.0
            base_spd = float(self.species_stats[sp_cat, 4]) * 255.0
            base_spe = float(self.species_stats[sp_cat, 5]) * 255.0
        else:
            base_atk = base_def = base_spa = base_spd = base_spe = 80.0

        # True pure-support sets (known/sampled 0 attacking moves when moves are populated)
        if phys == 0 and spec == 0 and (len(all_move_cats) > 0 and used_belief):
            nature = "Calm" if base_spd >= base_def else "Bold"
            evs = {"hp": 32, "atk": 0, "def": 17, "spa": 0, "spd": 17, "spe": 0}
            return nature, evs

        if phys > spec or (phys == spec and (phys > 0 or base_atk >= base_spa)):
            atk_key = "atk"
        else:
            atk_key = "spa"

        fast_spread = (world_idx % 2 == 0 and base_spe >= 65.0) or (
            world_idx % 2 == 1 and base_spe >= 95.0
        )
        if self.use_speed_obs and spe_bounds is not None and sp_cat in self.base_spe_by_sp_cat:
            lo, hi = spe_bounds
            if lo is not None or hi is not None:
                b_spe = self.base_spe_by_sp_cat[sp_cat]
                it_str = self.item_ids[effective_item_cat] if 2 <= effective_item_cat < len(self.item_ids) else ""
                fast_nat = "Jolly" if atk_key == "atk" else "Timid"
                bulky_nat = "Adamant" if atk_key == "atk" else "Modest"
                s_fast = effective_spe_for_obs_bounds(
                    champions_spe_stat(b_spe, 32, fast_nat), it_str, "", magic_room=magic_room
                )
                s_bulky = effective_spe_for_obs_bounds(
                    champions_spe_stat(b_spe, 2, bulky_nat), it_str, "", magic_room=magic_room
                )
                fast_ok = (lo is None or s_fast >= lo - 1.0) and (hi is None or s_fast <= hi + 1.0)
                bulky_ok = (lo is None or s_bulky >= lo - 1.0) and (hi is None or s_bulky <= hi + 1.0)
                if fast_ok and not bulky_ok:
                    fast_spread = True
                elif bulky_ok and not fast_ok:
                    fast_spread = False
                elif lo is not None and lo > s_bulky + 1.0:
                    fast_spread = True
                elif hi is not None and hi < s_fast - 1.0:
                    fast_spread = False

        evs = {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
        if fast_spread:
            evs["hp"] = 2
            evs[atk_key] = 32
            evs["spe"] = 32
            nature = "Jolly" if atk_key == "atk" else "Timid"
        else:
            evs["hp"] = 32
            evs[atk_key] = 32
            evs["spe"] = 2
            nature = "Adamant" if atk_key == "atk" else "Modest"
        return nature, evs

    @staticmethod
    def _unpack_belief_logits(
        belief_logits: tuple[np.ndarray, ...] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if belief_logits is None:
            return None, None, None
        mv_raw, it_raw, ab_raw = belief_logits[:3]
        mv_l = mv_raw[0] if mv_raw.ndim == 3 else mv_raw
        it_l = it_raw[0] if it_raw.ndim == 3 else it_raw
        ab_l = ab_raw[0] if ab_raw.ndim == 3 else ab_raw
        return mv_l, it_l, ab_l

    def _extract_foe_view_constraints(
        self,
        ids_row: np.ndarray,
        tracker_view: dict[str, Any] | None,
    ) -> tuple[set[int], set[int], set[int]]:
        """Derive provable Item Clause and Choice/Assault Vest exclusions from public state."""
        pre_used_items: set[int] = set()
        for slot in range(6):
            rev_item = int(ids_row[6 + slot, 1])
            if 2 <= rev_item < len(self.item_ids):
                pre_used_items.add(rev_item)

        non_choice_slots: set[int] = set()
        mega_slots: set[int] = set()
        if not isinstance(tracker_view, dict):
            return pre_used_items, non_choice_slots, mega_slots

        sides = tracker_view.get("sides")
        if not isinstance(sides, list) or len(sides) < 2:
            return pre_used_items, non_choice_slots, mega_slots
        foe_idx = 1 - (0 if tracker_view.get("me") == "p1" else 1)
        foe_side = sides[foe_idx] if isinstance(sides[foe_idx], dict) else {}
        foe_mons = foe_side.get("pokemon")
        if not isinstance(foe_mons, list):
            return pre_used_items, non_choice_slots, mega_slots

        for slot, m in enumerate(foe_mons[:6]):
            if not isinstance(m, dict):
                continue
            prev_it = m.get("prevItem")
            if isinstance(prev_it, str) and prev_it:
                it_c = self.item_id_to_cat.get(to_id(prev_it), -1)
                if 2 <= it_c < len(self.item_ids):
                    pre_used_items.add(it_c)
            if bool(m.get("mega")):
                mega_slots.add(slot)
                non_choice_slots.add(slot)
            if bool(m.get("nonChoiceProven")):
                non_choice_slots.add(slot)

        return pre_used_items, non_choice_slots, mega_slots

    def _extract_foe_extended_view(
        self,
        ids_row: np.ndarray,
        tracker_view: dict[str, Any] | None,
    ) -> tuple[
        dict[int, tuple[int | None, int | None]],
        dict[int, int],
        dict[int, int],
        bool,
    ]:
        """Extract speed bounds, consumed ``prevItem``, Mega ``baseAbility``, and Magic Room state."""
        spe_bounds: dict[int, tuple[int | None, int | None]] = {}
        prev_items: dict[int, int] = {}
        base_abilities: dict[int, int] = {}
        magic_room = False
        if not isinstance(tracker_view, dict):
            return spe_bounds, prev_items, base_abilities, magic_room

        field = tracker_view.get("field")
        if isinstance(field, dict):
            magic_room = field.get("magicRoom") is not None

        sides = tracker_view.get("sides")
        if not isinstance(sides, list) or len(sides) < 2:
            return spe_bounds, prev_items, base_abilities, magic_room
        foe_idx = 1 - (0 if tracker_view.get("me") == "p1" else 1)
        foe_side = sides[foe_idx] if isinstance(sides[foe_idx], dict) else {}
        foe_mons = foe_side.get("pokemon")
        if not isinstance(foe_mons, list):
            return spe_bounds, prev_items, base_abilities, magic_room

        for slot, m in enumerate(foe_mons[:6]):
            if not isinstance(m, dict):
                continue
            lo = m.get("obsSpeLo")
            hi = m.get("obsSpeHi")
            if lo is not None or hi is not None:
                spe_bounds[slot] = (
                    int(lo) if lo is not None else None,
                    int(hi) if hi is not None else None,
                )
            prev_it = m.get("prevItem")
            if isinstance(prev_it, str) and prev_it:
                it_c = self.item_id_to_cat.get(to_id(prev_it), -1)
                if 2 <= it_c < len(self.item_ids):
                    prev_items[slot] = it_c
            base_ab = m.get("baseAbility")
            if isinstance(base_ab, str) and base_ab:
                ab_c = self.ability_id_to_cat.get(to_id(base_ab), -1)
                if 0 < ab_c < len(self.ability_ids) and ab_c != self.noability_cat:
                    base_abilities[slot] = ab_c
        return spe_bounds, prev_items, base_abilities, magic_room

    def _use_set_catalog_for_world(self, world_idx: int) -> bool:
        """Use correlated set sampling on ``world_idx == 0`` + ~``set_world_ratio`` of worlds (exact Pure Belief floor)."""
        r = float(self.set_world_ratio)
        if self.set_catalog is None or r <= 0.0:
            return False
        if r >= 1.0 or world_idx == 0:
            return True
        if r >= 0.74:
            return (world_idx % 4) != 3
        p_pure = 1.0 - r
        return not (math.ceil(float(world_idx) * p_pure) > math.ceil(float(world_idx - 1) * p_pure))

    def _score_and_pick_candidate_set(
        self,
        *,
        sp_cat: int,
        slot: int,
        rev_item: int,
        rev_ab: int,
        rev_moves: list[int],
        has_rev_status: bool,
        used_items: set[int],
        non_choice_slots: set[int],
        mega_slots: set[int],
        spe_bounds: tuple[int | None, int | None] | None,
        prev_item_cat: int | None,
        base_ability_cat: int | None,
        magic_room: bool,
        mv_l_slot: np.ndarray | None,
        it_l_slot: np.ndarray | None,
        ab_l_slot: np.ndarray | None,
        greedy: bool,
        belief_temp: float,
        rng: np.random.Generator,
        exclude_team_key: str | None = None,
    ) -> CandidateSet | None:
        """Filter and score correlated ``CandidateSet`` entries against Belief Head and public state."""
        if self.set_catalog is None:
            return None
        all_sets_weighted = self.set_catalog.sets_for_species_with_weights(
            sp_cat, exclude_team_key=exclude_team_key
        )
        if not all_sets_weighted:
            return None

        is_mega = slot in mega_slots
        base_spe = self.base_spe_by_sp_cat.get(sp_cat)
        lo_spe, hi_spe = spe_bounds if (self.use_speed_obs and spe_bounds is not None) else (None, None)

        hard_ok: list[tuple[CandidateSet, float]] = []
        for cs, p_w in all_sets_weighted:
            # 1. Item compatibility
            if rev_item >= 2:
                if cs.item_cat != rev_item:
                    continue
            elif rev_item == 1:
                if prev_item_cat is not None and cs.item_cat != prev_item_cat:
                    continue
            else:
                if cs.item_cat >= 2 and cs.item_cat in used_items:
                    continue
                if is_mega:
                    stones = self.mega_stones_by_sp.get(sp_cat)
                    if stones is not None and cs.item_cat not in stones:
                        continue
                if slot in non_choice_slots and cs.item_cat in self.choice_item_cats:
                    continue
                if (has_rev_status or is_mega) and self.assault_vest_cat > 0 and cs.item_cat == self.assault_vest_cat:
                    continue

            # 2. Ability compatibility (for Mega mons check pre-Mega baseAbility when known)
            if is_mega:
                if base_ability_cat is not None and cs.ability_cat != base_ability_cat:
                    continue
            elif rev_ab > 0 and cs.ability_cat != rev_ab:
                continue

            # 3. Observed speed bounds (strictly zero-leak Tracker.view() obsSpeLo/obsSpeHi)
            if base_spe is not None and (lo_spe is not None or hi_spe is not None):
                eff_s = cs.effective_speed(base_spe, magic_room=magic_room)
                if lo_spe is not None and eff_s < float(lo_spe) - 1.0:
                    continue
                if hi_spe is not None and eff_s > float(hi_spe) + 1.0:
                    continue

            hard_ok.append((cs, p_w))

        if not hard_ok:
            return None

        rev_set = set(rev_moves)
        if rev_set:
            exact = [(cs, pw) for cs, pw in hard_ok if rev_set.issubset(cs.move_cats)]
            if exact:
                pool = exact
            else:
                # Keep maximum-overlap sets rather than discarding known item/speed info
                overlaps = [len(rev_set & set(cs.move_cats)) for cs, _ in hard_ok]
                best_ov = max(overlaps)
                if best_ov <= 0:
                    return None
                pool = [(cs, pw) for (cs, pw), ov in zip(hard_ok, overlaps) if ov == best_ov]
        else:
            pool = hard_ok

        lp_it = None
        if rev_item == 0 and it_l_slot is not None:
            cands_it = self._select_constrained_item_candidates(
                sp_cat=sp_cat,
                slot=slot,
                has_rev_status=has_rev_status,
                used_items=used_items,
                non_choice_slots=non_choice_slots,
                mega_slots=mega_slots,
                spe_bounds=spe_bounds,
                magic_room=magic_room,
            )
            lp_it = _masked_log_softmax(it_l_slot, cands_it)

        lp_ab = None
        if rev_ab == 0 and not is_mega and ab_l_slot is not None:
            cands_ab = self.legal_abilities_by_sp.get(sp_cat, self.all_legal_abilities)
            lp_ab = _masked_log_softmax(ab_l_slot, cands_ab)

        lp_mv = None
        if mv_l_slot is not None:
            cands_mv = self.legal_moves_by_sp.get(sp_cat, self.all_legal_moves)
            avail_mv = np.asarray([int(m) for m in cands_mv if int(m) not in rev_set], dtype=np.int64)
            if len(avail_mv) > 0:
                lp_mv = _masked_log_softmax(mv_l_slot, avail_mv)

        scores = np.zeros(len(pool), dtype=np.float64)
        for idx, (cs, p_w) in enumerate(pool):
            sc = self.set_prior_weight * math.log(max(1e-6, p_w))
            if lp_it is not None and cs.item_cat < len(lp_it):
                sc += float(lp_it[cs.item_cat])
            if lp_ab is not None and 0 < cs.ability_cat < len(lp_ab):
                sc += float(lp_ab[cs.ability_cat])
            if lp_mv is not None:
                unrev_cs = [m for m in cs.move_cats if m not in rev_set and m < len(lp_mv)]
                if unrev_cs:
                    sc += float(sum(float(lp_mv[m]) for m in unrev_cs)) / float(len(unrev_cs))
            scores[idx] = sc

        if greedy or belief_temp <= 1e-4 or len(pool) == 1:
            return pool[int(np.argmax(scores))][0]
        scaled = np.clip((scores - float(scores.max())) / belief_temp, -40.0, 0.0)
        probs = np.exp(scaled)
        s = float(probs.sum())
        if not math.isfinite(s) or s <= 0.0:
            return pool[int(np.argmax(scores))][0]
        probs /= s
        return pool[int(rng.choice(len(pool), p=probs))][0]

    def _select_constrained_item_candidates(
        self,
        *,
        sp_cat: int,
        slot: int,
        has_rev_status: bool,
        used_items: set[int],
        non_choice_slots: set[int],
        mega_slots: set[int],
        spe_bounds: tuple[int | None, int | None] | None = None,
        magic_room: bool = False,
    ) -> np.ndarray:
        """Filter legal item candidates by Mega lock, Assault Vest, Choice lock, Speed bounds, and Item Clause."""
        cands_it = self.legal_items_by_sp.get(sp_cat, self.all_legal_items)
        if slot in mega_slots:
            stones = self.mega_stones_by_sp.get(sp_cat)
            if stones is not None and len(stones) > 0:
                return stones

        hard_excl: set[int] = set()
        if (has_rev_status or slot in mega_slots) and self.assault_vest_cat > 0:
            hard_excl.add(self.assault_vest_cat)
        if slot in non_choice_slots and self.choice_item_cats:
            hard_excl.update(self.choice_item_cats)

        if (
            self.use_speed_obs
            and spe_bounds is not None
            and not magic_room
            and self.scarf_cat > 0
            and sp_cat in self.base_spe_by_sp_cat
        ):
            lo, hi = spe_bounds
            b_spe = self.base_spe_by_sp_cat[sp_cat]
            max_no_scarf = float(champions_spe_stat(b_spe, 32, "Jolly"))
            min_scarf = float(champions_spe_stat(b_spe, 0, "Brave")) * 1.5
            if hi is not None and min_scarf > float(hi) + 1.0:
                hard_excl.add(self.scarf_cat)
            elif (
                lo is not None
                and float(lo) > max_no_scarf + 1.0
                and self.scarf_cat not in hard_excl
                and self.scarf_cat not in used_items
                and self.scarf_cat in cands_it
            ):
                return np.asarray([self.scarf_cat], dtype=np.int64)

        all_excl = used_items | hard_excl
        if all_excl:
            filtered = cands_it[(cands_it <= 1) | (~np.isin(cands_it, list(all_excl)))]
            if len(filtered) > 0:
                return filtered
        if hard_excl:
            filtered_hard = cands_it[(cands_it <= 1) | (~np.isin(cands_it, list(hard_excl)))]
            if len(filtered_hard) > 0:
                return filtered_hard
        return cands_it

    def _select_constrained_move_candidates(
        self,
        *,
        sp_cat: int,
        rev_moves: list[int],
        need_m: int,
        effective_item_cat: int,
        has_rev_status: bool,
    ) -> np.ndarray:
        """Filter move candidates for unrevealed slots (excluding Status moves on Assault Vest)."""
        cands_mv = self.legal_moves_by_sp.get(sp_cat, self.all_legal_moves)
        if (
            need_m > 0
            and self.assault_vest_cat > 0
            and effective_item_cat == self.assault_vest_cat
            and not has_rev_status
        ):
            in_bounds = cands_mv[cands_mv < len(self.is_status_move)]
            non_st = in_bounds[~self.is_status_move[in_bounds]]
            rev_set = set(rev_moves)
            if sum(1 for c in non_st if int(c) not in rev_set) >= need_m:
                return non_st
        return cands_mv

    def _sample_slot_set(
        self,
        *,
        sp_cat: int,
        slot: int,
        rev_item: int,
        rev_ab: int,
        rev_moves: list[int],
        has_rev_status: bool,
        used_items: set[int],
        non_choice_slots: set[int],
        mega_slots: set[int],
        spe_bounds: tuple[int | None, int | None] | None,
        prev_item_cat: int | None,
        base_ability_cat: int | None,
        magic_room: bool,
        mv_l_slot: np.ndarray | None,
        it_l_slot: np.ndarray | None,
        ab_l_slot: np.ndarray | None,
        spread_belief: tuple | None = None,
        world_idx: int,
        greedy: bool,
        belief_temp: float,
        rng: np.random.Generator,
        use_set_catalog: bool,
        exclude_team_key: str | None = None,
    ) -> tuple[int, int, list[int], str, dict[str, int]]:
        """Sample or predict ``(item_cat, ability_cat, unrev_moves, nature, evs_dict)`` for one foe slot."""
        need_m = max(0, 4 - len(rev_moves))
        rev_set = set(rev_moves)
        if use_set_catalog:
            cs = self._score_and_pick_candidate_set(
                sp_cat=sp_cat,
                slot=slot,
                rev_item=rev_item,
                rev_ab=rev_ab,
                rev_moves=rev_moves,
                has_rev_status=has_rev_status,
                used_items=used_items,
                non_choice_slots=non_choice_slots,
                mega_slots=mega_slots,
                spe_bounds=spe_bounds,
                prev_item_cat=prev_item_cat,
                base_ability_cat=base_ability_cat,
                magic_room=magic_room,
                mv_l_slot=mv_l_slot,
                it_l_slot=it_l_slot,
                ab_l_slot=ab_l_slot,
                greedy=greedy,
                belief_temp=belief_temp,
                rng=rng,
                exclude_team_key=exclude_team_key,
            )
            if cs is not None:
                eff_it = rev_item if rev_item != 0 else cs.item_cat
                if rev_item == 0 and cs.item_cat >= 2:
                    used_items.add(cs.item_cat)
                eff_ab = rev_ab if rev_ab > 0 else cs.ability_cat
                unrev_moves = [m for m in cs.move_cats if m not in rev_set][:need_m]
                if len(unrev_moves) < need_m:
                    cands_mv = self._select_constrained_move_candidates(
                        sp_cat=sp_cat,
                        rev_moves=rev_moves + unrev_moves,
                        need_m=need_m - len(unrev_moves),
                        effective_item_cat=eff_it,
                        has_rev_status=has_rev_status,
                    )
                    already = rev_set | set(unrev_moves)
                    if mv_l_slot is not None:
                        unrev_moves.extend(
                            self._pick_top_k_moves(
                                mv_l_slot, cands_mv, already, need=need_m - len(unrev_moves),
                                greedy=greedy, temp=belief_temp, rng=rng,
                            )
                        )
                    else:
                        avail = [int(c) for c in cands_mv if int(c) not in already]
                        unrev_moves.extend(avail[: need_m - len(unrev_moves)])
                if spread_belief is not None:
                    nature, evs = self._world_spread(spread_belief, slot, sp_cat, rev_moves + unrev_moves,
                        eff_it, eff_ab, spe_bounds, magic_room, world_idx, rng)
                    return eff_it, eff_ab, unrev_moves, nature, evs
                return eff_it, eff_ab, unrev_moves, cs.nature, cs.evs_dict()

        # Factorized Belief Head + logical/speed constraints fallback
        effective_item_cat = rev_item
        if rev_item == 0 and it_l_slot is not None:
            cands_it = self._select_constrained_item_candidates(
                sp_cat=sp_cat,
                slot=slot,
                has_rev_status=has_rev_status,
                used_items=used_items,
                non_choice_slots=non_choice_slots,
                mega_slots=mega_slots,
                spe_bounds=spe_bounds,
                magic_room=magic_room,
            )
            picked_it = self._pick_categorical(it_l_slot, cands_it, greedy, belief_temp, rng)
            if 2 <= picked_it < len(self.item_ids):
                used_items.add(picked_it)
            effective_item_cat = picked_it

        unrev_moves = []
        if need_m > 0:
            cands_mv = self._select_constrained_move_candidates(
                sp_cat=sp_cat,
                rev_moves=rev_moves,
                need_m=need_m,
                effective_item_cat=effective_item_cat,
                has_rev_status=has_rev_status,
            )
            if mv_l_slot is not None:
                unrev_moves = self._pick_top_k_moves(
                    mv_l_slot,
                    cands_mv,
                    rev_set,
                    need=need_m,
                    greedy=greedy,
                    temp=belief_temp,
                    rng=rng,
                )
            else:
                avail = [int(c) for c in cands_mv if int(c) not in rev_set]
                if greedy or len(avail) <= need_m:
                    unrev_moves = avail[:need_m]
                elif avail:
                    picks = rng.choice(len(avail), size=need_m, replace=False)
                    unrev_moves = [avail[int(p)] for p in picks]

        effective_ab = rev_ab
        if rev_ab == 0:
            cands_ab = self.legal_abilities_by_sp.get(sp_cat, self.all_legal_abilities)
            if ab_l_slot is not None:
                effective_ab = self._pick_categorical(ab_l_slot, cands_ab, greedy, belief_temp, rng)
            elif len(cands_ab) > 0:
                effective_ab = int(cands_ab[0]) if greedy else int(rng.choice(cands_ab))

        all_mvs = rev_moves + unrev_moves
        if spread_belief is not None:
            nature, evs = self._world_spread(spread_belief, slot, sp_cat, all_mvs, effective_item_cat,
                                             effective_ab, spe_bounds, magic_room, world_idx, rng)
            return effective_item_cat, effective_ab, unrev_moves, nature, evs
        nature, evs = self._infer_nature_and_evs(
            sp_cat=sp_cat,
            all_move_cats=all_mvs,
            world_idx=world_idx,
            used_belief=(mv_l_slot is not None),
            effective_item_cat=effective_item_cat,
            spe_bounds=spe_bounds,
            magic_room=magic_room,
        )
        return effective_item_cat, effective_ab, unrev_moves, nature, evs

    def predict_slot_unrevealed(
        self,
        ids_row: np.ndarray,
        belief_logits: tuple[np.ndarray, ...] | None,
        tracker_view: dict[str, Any] | None = None,
    ) -> list[dict[str, Any] | None]:
        """Return deterministic MAP predictions per foe slot for unrevealed evaluation."""
        if not self.available:
            return [None] * 6
        mv_l, it_l, ab_l = self._unpack_belief_logits(belief_logits)
        used_items, non_choice_slots, mega_slots = self._extract_foe_view_constraints(ids_row, tracker_view)
        spe_bounds, prev_items, base_abilities, magic_room = self._extract_foe_extended_view(
            ids_row, tracker_view
        )
        use_sets = self._use_set_catalog_for_world(0)
        rng = np.random.default_rng(0)
        out: list[dict[str, Any] | None] = []
        for slot in range(6):
            sp_cat = int(ids_row[6 + slot, 0])
            if sp_cat <= 0 or sp_cat >= len(self.species_ids):
                out.append(None)
                continue
            rev_item = int(ids_row[6 + slot, 1])
            rev_ab = int(ids_row[6 + slot, 2])
            rev_moves = [int(x) for x in ids_row[6 + slot, 3:7] if 0 < int(x) < len(self.move_ids)]
            has_rev_status = any(
                0 < m < len(self.is_status_move) and bool(self.is_status_move[m])
                for m in rev_moves
            )
            eff_it, eff_ab, unrev_mvs, nat, evs = self._sample_slot_set(
                sp_cat=sp_cat,
                slot=slot,
                rev_item=rev_item,
                rev_ab=rev_ab,
                rev_moves=rev_moves,
                has_rev_status=has_rev_status,
                used_items=used_items,
                non_choice_slots=non_choice_slots,
                mega_slots=mega_slots,
                spe_bounds=spe_bounds.get(slot),
                prev_item_cat=prev_items.get(slot),
                base_ability_cat=base_abilities.get(slot),
                magic_room=magic_room,
                mv_l_slot=(mv_l[slot] if mv_l is not None else None),
                it_l_slot=(it_l[slot] if it_l is not None else None),
                ab_l_slot=(ab_l[slot] if ab_l is not None else None),
                spread_belief=belief_logits if belief_logits is not None and len(belief_logits) == 5 else None,
                world_idx=0,
                greedy=True,
                belief_temp=0.8,
                rng=rng,
                use_set_catalog=use_sets,
            )
            out.append(
                {
                    "sp_cat": sp_cat,
                    "item_cat": eff_it,
                    "ability_cat": eff_ab,
                    "unrev_moves": unrev_mvs,
                    "nature": nat,
                    "evs": evs,
                }
            )
        return out

    def sample_assumptions_json(
        self,
        ids_row: np.ndarray,
        belief_logits: tuple[np.ndarray, ...] | None,
        world_idx: int,
        rng: np.random.Generator,
        belief_temp: float = 0.8,
        brought: list[int] | None = None,
        tracker_view: dict[str, Any] | None = None,
        exclude_team_key: str | None = None,
    ) -> str | None:
        """Build a Ninjask ``Assumptions::from_json`` string for one determinized world."""
        if not self.available:
            return None

        greedy = world_idx == 0
        use_sets = self._use_set_catalog_for_world(world_idx)
        mv_l, it_l, ab_l = self._unpack_belief_logits(belief_logits)
        used_items, non_choice_slots, mega_slots = self._extract_foe_view_constraints(
            ids_row, tracker_view
        )
        spe_bounds, prev_items, base_abilities, magic_room = self._extract_foe_extended_view(
            ids_row, tracker_view
        )

        foe_list: list[dict[str, Any] | None] = []
        for slot in range(6):
            sp_cat = int(ids_row[6 + slot, 0])
            if sp_cat <= 0 or sp_cat >= len(self.species_ids):
                foe_list.append(None)
                continue

            entry: dict[str, Any] = {}
            rev_item = int(ids_row[6 + slot, 1])
            rev_ab = int(ids_row[6 + slot, 2])
            rev_moves = [
                int(x) for x in ids_row[6 + slot, 3:7] if 0 < int(x) < len(self.move_ids)
            ]
            has_rev_status = any(
                0 < m < len(self.is_status_move) and bool(self.is_status_move[m])
                for m in rev_moves
            )

            eff_it, eff_ab, unrev_moves, nature, evs = self._sample_slot_set(
                sp_cat=sp_cat,
                slot=slot,
                rev_item=rev_item,
                rev_ab=rev_ab,
                rev_moves=rev_moves,
                has_rev_status=has_rev_status,
                used_items=used_items,
                non_choice_slots=non_choice_slots,
                mega_slots=mega_slots,
                spe_bounds=spe_bounds.get(slot),
                prev_item_cat=prev_items.get(slot),
                base_ability_cat=base_abilities.get(slot),
                magic_room=magic_room,
                mv_l_slot=(mv_l[slot] if mv_l is not None else None),
                it_l_slot=(it_l[slot] if it_l is not None else None),
                ab_l_slot=(ab_l[slot] if ab_l is not None else None),
                spread_belief=belief_logits if belief_logits is not None and len(belief_logits) == 5 else None,
                world_idx=world_idx,
                greedy=greedy,
                belief_temp=belief_temp,
                rng=rng,
                use_set_catalog=use_sets,
                exclude_team_key=exclude_team_key,
            )

            if rev_item == 0 and (it_l is not None or use_sets):
                if eff_it == 1:
                    entry["item"] = ""
                elif 2 <= eff_it < len(self.item_ids):
                    entry["item"] = self.item_ids[eff_it]
            if unrev_moves:
                entry["moves"] = [self.move_ids[m] for m in unrev_moves]
            if rev_ab == 0 and (ab_l is not None or use_sets) and 0 < eff_ab < len(self.ability_ids):
                ab_name = self.ability_ids[eff_ab]
                if ab_name and ab_name not in ("<unknown>", "noability"):
                    entry["ability"] = ab_name
            entry["nature"] = nature
            entry["evs"] = evs
            foe_list.append(entry)

        payload: dict[str, Any] = {"foe": foe_list}
        if brought is not None:
            payload["brought"] = [int(x) for x in brought]
        return json.dumps(payload, ensure_ascii=False)

    def sample_foe_packed_team(
        self,
        ids_row: np.ndarray,
        belief_logits: tuple[np.ndarray, ...] | None,
        world_idx: int,
        rng: np.random.Generator,
        belief_temp: float = 0.8,
        tracker_view: dict[str, Any] | None = None,
        exclude_team_key: str | None = None,
    ) -> str | None:
        """Build a Showdown packed team for the opponent from Team Preview view + Belief."""
        if not self.available:
            return None

        greedy = world_idx == 0
        use_sets = self._use_set_catalog_for_world(world_idx)
        mv_l, it_l, ab_l = self._unpack_belief_logits(belief_logits)

        used_items, non_choice_slots, mega_slots = self._extract_foe_view_constraints(
            ids_row, tracker_view
        )
        spe_bounds, prev_items, base_abilities, magic_room = self._extract_foe_extended_view(
            ids_row, tracker_view
        )
        parsed: list[ParsedMon] = []
        for slot in range(6):
            sp_cat = int(ids_row[6 + slot, 0])
            if sp_cat <= 0 or sp_cat >= len(self.species_ids):
                continue
            sp_id = self.species_ids[sp_cat]
            if not sp_id or sp_id == "<unknown>":
                continue

            rev_item = int(ids_row[6 + slot, 1])
            rev_ab = int(ids_row[6 + slot, 2])
            rev_moves = [
                int(x) for x in ids_row[6 + slot, 3:7] if 0 < int(x) < len(self.move_ids)
            ]
            has_rev_status = any(
                0 < m < len(self.is_status_move) and bool(self.is_status_move[m])
                for m in rev_moves
            )
            if 2 <= rev_item < len(self.item_ids):
                used_items.add(rev_item)

            eff_it, eff_ab, unrev_moves, nature, evs = self._sample_slot_set(
                sp_cat=sp_cat,
                slot=slot,
                rev_item=rev_item,
                rev_ab=rev_ab,
                rev_moves=rev_moves,
                has_rev_status=has_rev_status,
                used_items=used_items,
                non_choice_slots=non_choice_slots,
                mega_slots=mega_slots,
                spe_bounds=spe_bounds.get(slot),
                prev_item_cat=prev_items.get(slot),
                base_ability_cat=base_abilities.get(slot),
                magic_room=magic_room,
                mv_l_slot=(mv_l[slot] if mv_l is not None else None),
                it_l_slot=(it_l[slot] if it_l is not None else None),
                ab_l_slot=(ab_l[slot] if ab_l is not None else None),
                spread_belief=belief_logits if belief_logits is not None and len(belief_logits) == 5 else None,
                world_idx=world_idx,
                greedy=greedy,
                belief_temp=belief_temp,
                rng=rng,
                use_set_catalog=use_sets,
                exclude_team_key=exclude_team_key,
            )

            item_str = ""
            if 2 <= eff_it < len(self.item_ids):
                raw_it = self.item_ids[eff_it]
                if raw_it and raw_it != "<unknown>":
                    item_str = raw_it

            all_mvs = (rev_moves + unrev_moves)[:4]
            if not all_mvs and len(self.all_legal_moves) > 0:
                all_mvs = [int(self.all_legal_moves[0])]
            mv_strs = [
                self.move_ids[m]
                for m in all_mvs
                if 0 < m < len(self.move_ids) and self.move_ids[m] != "<unknown>"
            ]

            ab_raw = self.ability_ids[eff_ab] if 0 < eff_ab < len(self.ability_ids) else ""
            ab_str = "" if ab_raw in ("", "<unknown>", "noability") else ab_raw

            parsed.append(
                ParsedMon(
                    nickname=sp_id,
                    species=sp_id,
                    item=item_str,
                    ability=ab_str,
                    moves=mv_strs,
                    nature=nature,
                    points=[int(evs[k]) for k in ("hp", "atk", "def", "spa", "spd", "spe")],
                    level="50",
                )
            )

        return serialize_packed_team(parsed) if parsed else None


def _parse_preview_choice_indices(choice_str: str) -> tuple[int, tuple[int, ...]] | None:
    """Parse a Showdown/Ninjask team preview string like ``'team 416'`` into ``(lead_0idx, sorted_brought_0idx)``."""
    parts = str(choice_str).strip().lower().split()
    tok = parts[1] if len(parts) >= 2 else (parts[0] if parts else "")
    digits = [int(ch) - 1 for ch in tok if ch.isdigit()]
    if not digits or any(d < 0 or d >= NUM_MON_SLOTS for d in digits):
        return None
    if len(set(digits)) != len(digits):
        # Keep order-preserving deduplication just in case
        seen_d: list[int] = []
        for d in digits:
            if d not in seen_d:
                seen_d.append(d)
        digits = seen_d
    return int(digits[0]), tuple(sorted(digits))


def _aggregate_opp_preview_orders(
    world_opp_all: list[list[str]],
    world_opp_raw_p: list[np.ndarray | None],
    *,
    opp_temp: float = 0.5,
    world_opp_indices: list[list[int]] | list[np.ndarray] | None = None,
    world_opp_eq: list[np.ndarray] | None = None,
    eq_blend: float = 0.60,
) -> dict[tuple[int, tuple[int, ...]], float] | None:
    """Average T=1.0 opponent Team Preview priors blended with Preview search equilibrium."""
    raw_accum: dict[tuple[int, tuple[int, ...]], float] = {}
    eq_accum: dict[tuple[int, tuple[int, ...]], float] = {}
    t_pow = max(1e-4, float(opp_temp))
    used_raw_worlds = 0
    used_eq_worlds = 0

    for w_i, (all_och, w_p) in enumerate(zip(world_opp_all, world_opp_raw_p)):
        if w_p is None or not all_och or len(w_p) != len(all_och):
            continue
        p_arr = np.clip(np.asarray(w_p, dtype=np.float64), 0.0, None)
        s = float(p_arr.sum())
        if not math.isfinite(s) or s <= 0.0:
            continue
        p_arr /= s
        # Undo opp_temp sharpening back to T=1.0 soft prior without extra NN pass
        p_t1 = np.power(np.clip(p_arr, 1e-12, 1.0), t_pow)
        p_t1 /= float(p_t1.sum())
        used_raw_worlds += 1
        for ch_str, p_val in zip(all_och, p_t1):
            if float(p_val) <= 0.0:
                continue
            parsed = _parse_preview_choice_indices(ch_str)
            if parsed is not None:
                raw_accum[parsed] = raw_accum.get(parsed, 0.0) + float(p_val)

        if (
            world_opp_indices is not None
            and world_opp_eq is not None
            and w_i < len(world_opp_indices)
            and w_i < len(world_opp_eq)
        ):
            idxs = world_opp_indices[w_i]
            eq_w = np.clip(np.asarray(world_opp_eq[w_i], dtype=np.float64), 0.0, None)
            eq_s = float(eq_w.sum())
            if len(idxs) == len(eq_w) and math.isfinite(eq_s) and eq_s > 0.0:
                eq_w /= eq_s
                used_eq_worlds += 1
                for j_idx, eq_val in zip(idxs, eq_w):
                    jj = int(j_idx)
                    if float(eq_val) <= 0.0 or not (0 <= jj < len(all_och)):
                        continue
                    parsed = _parse_preview_choice_indices(all_och[jj])
                    if parsed is not None:
                        eq_accum[parsed] = eq_accum.get(parsed, 0.0) + float(eq_val)

    if used_raw_worlds <= 0 or not raw_accum:
        return None
    raw_tot = float(sum(raw_accum.values()))
    if not math.isfinite(raw_tot) or raw_tot <= 0.0:
        return None
    raw_dist = {k: float(v / raw_tot) for k, v in raw_accum.items()}

    b = float(np.clip(eq_blend, 0.0, 1.0))
    if b > 0.0 and used_eq_worlds > 0 and eq_accum:
        eq_tot = float(sum(eq_accum.values()))
        if math.isfinite(eq_tot) and eq_tot > 0.0:
            eq_dist = {k: float(v / eq_tot) for k, v in eq_accum.items()}
            out: dict[tuple[int, tuple[int, ...]], float] = {}
            for k in set(raw_dist) | set(eq_dist):
                out[k] = (1.0 - b) * raw_dist.get(k, 0.0) + b * eq_dist.get(k, 0.0)
            tot_out = float(sum(out.values()))
            if tot_out > 0.0:
                return {k: float(v / tot_out) for k, v in out.items()}

    return raw_dist


def detect_foe_lead_idx(
    tracker: Any,
    tracker_view: dict[str, Any] | None = None,
) -> int | None:
    """Return 0-based foe team index of opponent's Turn-1 lead from public ``tracker.view()``."""
    v = tracker_view if isinstance(tracker_view, dict) else _read_tracker_view(tracker)
    if v is None:
        return None
    sides = v.get("sides")
    if not isinstance(sides, list) or len(sides) < 2:
        return None
    me_idx = 0 if v.get("me") == "p1" else 1
    foe_idx = 1 - me_idx
    foe_mons = (sides[foe_idx] or {}).get("pokemon")
    if not isinstance(foe_mons, list):
        return None
    seen_list: list[int] = []
    for idx, m in enumerate(foe_mons):
        if not isinstance(m, dict):
            continue
        if m.get("slot") == 0:
            return int(idx)
        if bool(m.get("seen")) or bool(m.get("fainted")):
            seen_list.append(int(idx))
    if len(seen_list) == 1:
        return seen_list[0]
    return None


def build_conditioned_foe_brought_weights(
    opp_preview_orders: dict[tuple[int, tuple[int, ...]], float] | None,
    tracker: Any,
    *,
    foe_lead_idx: int | None = None,
    uniform_floor: float = 0.30,
    tracker_view: dict[str, Any] | None = None,
) -> dict[tuple[int, ...], float] | None:
    """Condition opponent Team Preview distribution on observed foe Pokémon + Turn-1 lead.

    Returns ``{unseen_combo_tuple: weight}`` matching ``_sample_foe_brought_sets``.
    """
    if not opp_preview_orders:
        return None
    b_info = _extract_foe_brought_info(tracker, tracker_view=tracker_view)
    if b_info is None:
        return None
    seen_indices, unseen_indices, team_size = b_info
    need = max(0, int(team_size) - len(seen_indices))
    if need <= 0 or len(unseen_indices) <= need:
        return None
    if math.comb(len(unseen_indices), need) > 128:
        return None

    all_combos = [tuple(sorted(c)) for c in itertools.combinations(unseen_indices, need)]
    if not all_combos:
        return None

    seen_set = set(seen_indices)
    # 1. Exact brought-set + Turn-1 lead conditioning
    by_full_any: dict[tuple[int, ...], float] = {}
    by_full_lead: dict[tuple[int, ...], float] = {}
    for (lead_i, bset), p in opp_preview_orders.items():
        if not seen_set.issubset(bset):
            continue
        by_full_any[bset] = by_full_any.get(bset, 0.0) + float(p)
        if foe_lead_idx is not None and int(lead_i) == int(foe_lead_idx):
            by_full_lead[bset] = by_full_lead.get(bset, 0.0) + float(p)

    scores = np.zeros(len(all_combos), dtype=np.float64)
    if foe_lead_idx is not None and by_full_lead:
        for i, c in enumerate(all_combos):
            full_set = tuple(sorted(seen_set | set(c)))
            scores[i] = float(by_full_lead.get(full_set, 0.0))

    if not math.isfinite(float(scores.sum())) or float(scores.sum()) <= 1e-12:
        if not by_full_any:
            return None
        for i, c in enumerate(all_combos):
            full_set = tuple(sorted(seen_set | set(c)))
            scores[i] = float(by_full_any.get(full_set, 0.0))

    tot = float(scores.sum())
    if not math.isfinite(tot) or tot <= 1e-12:
        return None
    p_cond = scores / tot
    u = float(np.clip(uniform_floor, 0.0, 1.0))
    p_blend = (1.0 - u) * p_cond + u * (1.0 / len(all_combos))
    return {c: float(p_blend[i]) for i, c in enumerate(all_combos)}


def _read_tracker_view(tracker: Any) -> dict[str, Any] | None:
    """Safely parse ``tracker.view()`` JSON once so callers can reuse it."""
    view_fn = getattr(tracker, "view", None)
    if view_fn is None:
        return None
    try:
        v = json.loads(view_fn())
    except Exception:
        return None
    return v if isinstance(v, dict) else None


def _extract_foe_brought_info(
    tracker: Any,
    tracker_view: dict[str, Any] | None = None,
) -> tuple[list[int], list[int], int] | None:
    """Inspect ``tracker.view()`` strictly from public knowledge for foe brought selection."""
    v = tracker_view if isinstance(tracker_view, dict) else _read_tracker_view(tracker)
    if v is None:
        return None
    sides = v.get("sides")
    if not isinstance(sides, list) or len(sides) < 2:
        return None
    me_idx = 0 if v.get("me") == "p1" else 1
    foe_idx = 1 - me_idx
    own_side = sides[me_idx] if isinstance(sides[me_idx], dict) else {}
    foe_side = sides[foe_idx] if isinstance(sides[foe_idx], dict) else {}
    foe_mons = foe_side.get("pokemon")
    if not isinstance(foe_mons, list) or not foe_mons:
        return None

    team_size = int(foe_side.get("teamSize") or 0)
    if team_size <= 0:
        own_mons = own_side.get("pokemon")
        if isinstance(own_mons, list):
            team_size = sum(
                1 for m in own_mons if isinstance(m, dict) and m.get("teamPos") is not None
            )
    if team_size <= 0:
        team_size = len(foe_mons)
    team_size = min(team_size, len(foe_mons))

    seen_indices: list[int] = []
    unseen_indices: list[int] = []
    for idx, m in enumerate(foe_mons):
        if isinstance(m, dict) and (
            bool(m.get("seen")) or m.get("slot") is not None or bool(m.get("fainted"))
        ):
            seen_indices.append(idx)
        else:
            unseen_indices.append(idx)

    need = team_size - len(seen_indices)
    if need <= 0 or len(unseen_indices) <= need:
        return None
    return seen_indices, unseen_indices, team_size


def _sample_foe_brought_sets(
    seen_indices: list[int],
    unseen_indices: list[int],
    team_size: int,
    n_worlds: int,
    rng: np.random.Generator,
    combo_weights: dict[tuple[int, ...], float] | None = None,
) -> list[list[int]]:
    """Sample distinct unrevealed foe bench combinations across ``n_worlds`` (stratified if weighted)."""
    need = max(0, int(team_size) - len(seen_indices))
    count = max(1, int(n_worlds))
    if need == 0 or len(unseen_indices) <= need:
        base = list(seen_indices) + list(unseen_indices[:need])
        return [list(base) for _ in range(count)]

    if math.comb(len(unseen_indices), need) <= 128:
        all_combos = list(itertools.combinations(unseen_indices, need))
        total_combos = len(all_combos)
        if combo_weights:
            ws = np.asarray(
                [max(0.0, float(combo_weights.get(tuple(sorted(c)), 0.0))) for c in all_combos],
                dtype=np.float64,
            )
            s = float(ws.sum())
            if math.isfinite(s) and s > 0.0:
                ws /= s
                u0 = float(rng.random()) / float(count)
                cdf = np.cumsum(ws)
                cdf[-1] = 1.0
                picks = [
                    all_combos[min(total_combos - 1, int(np.searchsorted(cdf, min(1.0 - 1e-12, u0 + float(wi) / float(count)), side="right")))]
                    for wi in range(count)
                ]
                perm = rng.permutation(count)
                return [list(seen_indices) + list(picks[int(perm[wi])]) for wi in range(count)]
        out: list[list[int]] = []
        while len(out) < count:
            perm = rng.permutation(total_combos)
            for p_idx in perm:
                out.append(list(seen_indices) + list(all_combos[int(p_idx)]))
                if len(out) >= count:
                    break
        return out

    pool = np.asarray(unseen_indices, dtype=np.int64)
    return [
        list(seen_indices) + [int(x) for x in rng.choice(pool, size=need, replace=False)]
        for _ in range(count)
    ]

"""Drafter domain data: legal choices, Champions stat allocation and recorded builds."""

from __future__ import annotations

import collections
import dataclasses
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from pokezero.catalog import build_catalog
from pokezero.teams import (
    FormatHelper, ParsedMon, _mega_ability_supported, _normalize_champions_points, to_id,
)

_MAX_NEMESIS_MONS = 6

# Stat order everywhere in Showdown/Ninjask/ParsedMon: HP(0), Atk(1), Def(2), SpA(3), SpD(4), Spe(5)
_MAX_STAT_PT = 32
_TOTAL_STAT_PTS = 66

# All 20 stat-modifying natures + 1 neutral canonical ("Serious") at index 20
_NATURES_21: tuple[tuple[str, int, int], ...] = (
    ("Adamant", 1, 3),
    ("Lonely", 1, 2),
    ("Naughty", 1, 4),
    ("Brave", 1, 5),
    ("Bold", 2, 1),
    ("Impish", 2, 3),
    ("Lax", 2, 4),
    ("Relaxed", 2, 5),
    ("Modest", 3, 1),
    ("Mild", 3, 2),
    ("Rash", 3, 4),
    ("Quiet", 3, 5),
    ("Calm", 4, 1),
    ("Gentle", 4, 2),
    ("Careful", 4, 3),
    ("Sassy", 4, 5),
    ("Timid", 5, 1),
    ("Hasty", 5, 2),
    ("Jolly", 5, 3),
    ("Naive", 5, 4),
    ("Serious", -1, -1),
)
_NATURE_NAME_TO_IDX: dict[str, int] = {
    name.lower(): idx for idx, (name, _, _) in enumerate(_NATURES_21)
}
_NATURE_MODS_21: np.ndarray = np.zeros((len(_NATURES_21), 6), dtype=np.float32)
for _ni, (_nname, _plus, _minus) in enumerate(_NATURES_21):
    if _plus >= 0:
        _NATURE_MODS_21[_ni, _plus] = 1.0
    if _minus >= 0:
        _NATURE_MODS_21[_ni, _minus] = -1.0


def _nature_to_idx(name: str) -> int:
    return _NATURE_NAME_TO_IDX.get((name or "").strip().lower(), len(_NATURES_21) - 1)


def _feasible_pt_bounds(step: int, rem: int) -> tuple[int, int]:
    """Return inclusive ``[lo, hi]`` feasible bin bounds at allocation step ``0..4``."""
    rem_slots = 5 - step
    lo = max(0, rem - rem_slots * _MAX_STAT_PT)
    hi = min(_MAX_STAT_PT, rem)
    if lo > hi:
        lo = hi = max(0, min(_MAX_STAT_PT, rem))
    return lo, hi


def _feasible_step_bounds(step: int, rem: int, ev_step: int) -> tuple[int, int]:
    """Return inclusive ``[eff_lo, hi]`` non-zero point bounds for symmetric allocation."""
    lo, hi = _feasible_pt_bounds(step, rem)
    if rem <= 0:
        return 0, 0
    step_u = max(1, int(ev_step))
    min_nz = step_u if (step_u > 1 and (rem % step_u == 0) and rem >= step_u) else 1
    eff_lo = max(lo, min(hi, min_nz))
    return eff_lo, hi


def _feasible_step_pt_mask_np(step: int, rem: int, ev_step: int) -> tuple[np.ndarray, int, int]:
    """Legal nonzero point bins respecting the remaining allocation and step."""
    eff_lo, hi = _feasible_step_bounds(step, rem, ev_step)
    bins = np.arange(_MAX_STAT_PT + 1, dtype=np.int64)
    mask = (bins >= eff_lo) & (bins <= hi)
    if ev_step > 1 and (rem % ev_step == 0):
        stepped = mask & ((bins % ev_step) == 0)
        if bool(stepped.any()):
            mask = stepped
    return mask, eff_lo, hi


def _normalize_to_66(raw_pts: list[int], ev_step: int = 1) -> list[int]:
    """Normalize Champions points or Gen-9 EVs to exact ``sum == 66, 0 <= p <= 32``."""
    pts = list(_normalize_champions_points(raw_pts, max_single=_MAX_STAT_PT, max_total=_TOTAL_STAT_PTS))
    step = max(1, int(ev_step))
    if step > 1 and (_TOTAL_STAT_PTS % step == 0):
        pts = [min(_MAX_STAT_PT, ((p + step // 2) // step) * step) for p in pts]
    while sum(pts) > _TOTAL_STAT_PTS:
        pos = [i for i in range(6) if pts[i] >= step]
        if not pos:
            pos = [i for i in range(6) if pts[i] > 0]
        if not pos:
            break
        idx = min(pos, key=lambda k: pts[k])
        pts[idx] -= min(step, pts[idx])
    while sum(pts) < _TOTAL_STAT_PTS:
        rem = _TOTAL_STAT_PTS - sum(pts)
        add_unit = step if (rem >= step and (_TOTAL_STAT_PTS % step == 0)) else 1
        cands = [i for i in (0, 1, 3, 2, 4, 5) if 0 < pts[i] <= _MAX_STAT_PT - add_unit]
        if not cands:
            cands = [i for i in (0, 1, 3, 2, 4, 5) if pts[i] <= _MAX_STAT_PT - add_unit]
        if not cands:
            cands = [i for i in (0, 1, 3, 2, 4, 5) if pts[i] < _MAX_STAT_PT]
            add_unit = min(rem, 1)
        if not cands:
            break
        idx = max(cands, key=lambda k: (pts[k], k == 0))
        pts[idx] += min(add_unit, _MAX_STAT_PT - pts[idx], rem)
    return pts


def summarize_mon_set(mon: ParsedMon) -> str:
    """Format one Pokémon's build concisely including item, ability, nature, spread, and moves."""
    item_s = f"@{mon.item}" if mon.item else ""
    pts_s = "/".join(str(p) for p in mon.points[:6])
    mv_s = ",".join(mon.moves[:4])
    return f"{mon.species}{item_s}[{mon.ability}|{mon.nature} {pts_s}|{mv_s}]"


def compute_lv50_effective_stats_norm(
    base_stats_raw: np.ndarray | Sequence[float],
    points: Sequence[int],
    nature_idx: int,
    item_id: str,
    has_evos: bool = False,
) -> tuple[float, float, float, float, float, float]:
    """Compute exact Champions Lv.50 stats (plus static item multipliers) normalized by ``/ 250.0``."""
    pts = [max(0, min(_MAX_STAT_PT, int(points[i]))) if i < len(points) else 0 for i in range(6)]
    b0 = float(base_stats_raw[0])
    hp = 1.0 if round(b0) == 1 else (b0 + 75.0 + float(pts[0]))
    nat_i = max(0, min(len(_NATURES_21) - 1, int(nature_idx)))
    _, plus_idx, minus_idx = _NATURES_21[nat_i]
    vals = [hp, 0.0, 0.0, 0.0, 0.0, 0.0]
    for k in range(1, 6):
        mult = 1.1 if k == plus_idx else (0.9 if k == minus_idx else 1.0)
        vals[k] = float(math.floor((float(base_stats_raw[k]) + 20.0 + float(pts[k])) * mult))

    it = to_id(item_id) if item_id else ""
    if it == "choicescarf":
        vals[5] *= 1.5
    elif it == "choiceband":
        vals[1] *= 1.5
    elif it == "choicespecs":
        vals[3] *= 1.5
    elif it == "assaultvest":
        vals[4] *= 1.5
    elif it == "eviolite" and has_evos:
        vals[2] *= 1.5
        vals[4] *= 1.5

    return tuple(max(0.0, min(2.5, float(v) / 250.0)) for v in vals)  # type: ignore[return-value]


def order_mons_core_first(
    mons: Sequence[ParsedMon],
    slot_bring: Sequence[float] | None = None,
    slot_wr: Sequence[float] | None = None,
) -> tuple[list[ParsedMon], list[int]]:
    """Order team slots so highest-bring (Core) mons occupy Slot 0..2 and Complement occupies 3..5."""
    n = len(mons)
    if (
        n <= 1
        or slot_bring is None
        or len(slot_bring) != n
        or sum(max(0.0, float(x)) for x in slot_bring) <= 0.01
    ):
        return list(mons), list(range(n))

    def _key(j: int) -> tuple[float, float, int]:
        br = max(0.0, float(slot_bring[j]))
        sw = float(slot_wr[j]) if (slot_wr is not None and j < len(slot_wr)) else 0.5
        return (br, sw, -j)

    perm = sorted(range(n), key=_key, reverse=True)
    return [mons[j] for j in perm], perm


class TeamCatalogIndex:
    """Dex/npz-aligned entity index opening ALL supported non-Mega battle items to AI discovery."""

    def __init__(
        self,
        format_data: dict[str, Any],
        dex: Any = None,
        npz_path: str | Path | None = None,
        *,
        allow_single_move: bool = False,
    ) -> None:
        self.helper = FormatHelper(format_data, dex=dex)
        self.catalog = build_catalog(format_data)
        self.item_ids: list[str] = list(self.catalog["item_ids"])

        if npz_path is not None and Path(npz_path).exists():
            with np.load(str(npz_path), allow_pickle=False) as z:
                self.species_stats = np.asarray(z["species_stats"], dtype=np.float32)
                self.move_stats = np.asarray(z["move_stats"], dtype=np.float32)
                self.ability_stats = (
                    np.asarray(z["ability_stats"], dtype=np.float32)
                    if "ability_stats" in z
                    else np.asarray(self.catalog["ability_stats"], dtype=np.float32)
                )
                self.item_stats = np.asarray(z["item_stats"], dtype=np.float32)
                stats_only = bool(z["stats_only"][0]) if "stats_only" in z else False

                def _opt_emb(key: str) -> np.ndarray | None:
                    if stats_only or key not in z or z[key].shape[1] == 0:
                        return None
                    return np.asarray(z[key], dtype=np.float32)

                self.species_text = _opt_emb("species_embeddings")
                self.move_text = _opt_emb("move_embeddings")
                self.ability_text = _opt_emb("ability_embeddings")
                self.item_text = _opt_emb("item_embeddings")
        else:
            self.species_stats = np.asarray(self.catalog["species_stats"], dtype=np.float32)
            self.move_stats = np.asarray(self.catalog["move_stats"], dtype=np.float32)
            self.ability_stats = np.asarray(self.catalog["ability_stats"], dtype=np.float32)
            self.item_stats = np.asarray(self.catalog["item_stats"], dtype=np.float32)
            self.species_text = None
            self.move_text = None
            self.ability_text = None
            self.item_text = None

        self.sp_id_to_cat: dict[str, int] = {
            to_id(str(s)): i for i, s in enumerate(self.catalog["species_ids"])
        }
        self.mv_id_to_cat: dict[str, int] = {
            to_id(str(m)): i for i, m in enumerate(self.catalog["move_ids"])
        }
        self.ab_id_to_cat: dict[str, int] = {
            to_id(str(a)): i for i, a in enumerate(self.catalog["ability_ids"])
        }
        self.it_id_to_cat: dict[str, int] = {
            to_id(str(it)): i for i, it in enumerate(self.catalog["item_ids"])
        }
        self.it_cat_to_id: list[str] = [to_id(str(x)) for x in self.catalog["item_ids"]]
        self.no_item_cat_idx: int = 1  # <none> at index 1 in catalog.py
        self.assault_vest_cat_id: int = int(self.it_id_to_cat.get("assaultvest", -1))

        # Precompute exact raw base stats, evolution status (for Eviolite), and Status-move mask per catalog ID
        self.species_cat_base_stats_raw: np.ndarray = (
            np.asarray(self.species_stats[:, :6], dtype=np.float32) * 255.0
        )
        self.species_cat_has_evos: np.ndarray = np.zeros(
            (len(self.catalog["species_ids"]),), dtype=bool
        )
        for ci, raw_sid in enumerate(self.catalog["species_ids"]):
            sp_entry = self.helper.species_by_id.get(to_id(str(raw_sid))) or {}
            if sp_entry.get("evos"):
                self.species_cat_has_evos[ci] = True

        self.move_cat_is_status: np.ndarray = np.zeros(
            (len(self.catalog["move_ids"]),), dtype=bool
        )
        for ci, raw_mid in enumerate(self.catalog["move_ids"]):
            mv_entry = self.helper.moves_by_id.get(to_id(str(raw_mid))) or {}
            if str(mv_entry.get("category") or "") == "Status":
                self.move_cat_is_status[ci] = True

        # Open ALL Ninjask-supported non-Mega battle items with zero manual competitive whitelists
        self.legal_non_mega_items: list[str] = []
        for iid, entry in self.helper.items_by_id.items():
            if not iid or iid in ("unknown", "none"):
                continue
            if entry.get("megaStone") or entry.get("zMove"):
                continue
            if self.helper.supported_items is not None and iid not in self.helper.supported_items:
                continue
            cat_i = self.it_id_to_cat.get(iid)
            if cat_i is not None and cat_i >= 2:
                self.legal_non_mega_items.append(iid)
        self.legal_non_mega_item_cats: list[int] = [
            self.it_id_to_cat[it] for it in self.legal_non_mega_items
        ]

        self.legal_species: list[str] = []
        self.legal_species_cat_idx: list[int] = []
        self.legal_species_base_key: list[str] = []
        self.mega_species_cat_id: dict[tuple[str, str], int] = {}
        self.mega_ability_cat_id: dict[tuple[str, str], int] = {}
        self.species_abilities: dict[str, list[str]] = {}
        self.species_mega_stones: dict[str, list[str]] = {}
        self.species_moves: dict[str, list[str]] = {}

        for sid in self.helper.base_legal_species:
            cat_idx = self.sp_id_to_cat.get(sid)
            if cat_idx is None or cat_idx <= 0:
                continue

            raw_learn = self.helper.learnsets.get(sid) or []
            seen_mv: set[str] = set()
            learn: list[str] = []
            for m_raw in raw_learn:
                mid = self.helper.resolve_move(m_raw)
                if mid in seen_mv:
                    continue
                if self.helper.move_supported(mid) and mid in self.mv_id_to_cat:
                    seen_mv.add(mid)
                    learn.append(mid)
            # Older drafter checkpoints exclude single-move species. New
            # callers can opt in when loading with name-based remapping.
            if not learn or (len(learn) == 1 and not allow_single_move):
                continue

            sp = self.helper.species_by_id[sid]
            sp_abs = [
                self.helper.resolve_ability(str(v))
                for v in (sp.get("abilities") or {}).values()
                if v
            ]
            uniq_abs: list[str] = []
            for a in sp_abs:
                if a not in uniq_abs and a in self.ab_id_to_cat:
                    if self.helper.supported_abilities is None or a in self.helper.supported_abilities:
                        uniq_abs.append(a)
            if not uniq_abs:
                uniq_abs = ["noability"]

            stones = [
                s
                for s in self.helper.mega_stones_by_base.get(sid, [])
                if (self.helper.supported_items is None or s in self.helper.supported_items)
                and s in self.it_id_to_cat
                and _mega_ability_supported(sid, s, self.helper)
            ]

            self.legal_species.append(sid)
            self.legal_species_cat_idx.append(cat_idx)
            self.legal_species_base_key.append(self.helper.base_species_key(sid))
            for stone_id in stones:
                mega_map = (self.helper.items_by_id.get(stone_id) or {}).get("megaStone")
                if not isinstance(mega_map, dict):
                    continue
                for base_raw, target_raw in mega_map.items():
                    if self.helper.resolve_species(str(base_raw)) == sid:
                        mega_sid = self.helper.resolve_species(str(target_raw))
                        mega_cat_i = self.sp_id_to_cat.get(mega_sid)
                        if mega_cat_i is not None and mega_cat_i > 0:
                            self.mega_species_cat_id[(sid, stone_id)] = mega_cat_i
                        mega_sp = self.helper.species_by_id.get(mega_sid)
                        m_abs = [
                            self.helper.resolve_ability(str(v))
                            for v in ((mega_sp or {}).get("abilities") or {}).values()
                            if v
                        ]
                        if m_abs and m_abs[0] in self.ab_id_to_cat:
                            self.mega_ability_cat_id[(sid, stone_id)] = self.ab_id_to_cat[m_abs[0]]
                        break
            self.species_abilities[sid] = uniq_abs
            self.species_mega_stones[sid] = stones
            self.species_moves[sid] = learn

        if len(self.legal_species) < 6:
            raise ValueError(
                f"Need at least 6 legal species in TeamCatalogIndex, got {len(self.legal_species)}"
            )

        self.species_to_legal_idx: dict[str, int] = {
            sid: i for i, sid in enumerate(self.legal_species)
        }
        self.base_key_to_legal_indices: dict[str, list[int]] = collections.defaultdict(list)
        for i, bk in enumerate(self.legal_species_base_key):
            self.base_key_to_legal_indices[bk].append(i)

        self.sp_cand_mega_items: list[list[str]] = []
        self.sp_cand_mega_it_cats: list[list[int]] = []
        self.sp_cand_mega_sp_cats: list[list[int]] = []
        self.sp_cand_ab_ids: list[list[str]] = []
        self.sp_cand_ab_cats: list[list[int]] = []
        self.sp_cand_mv_ids: list[list[str]] = []
        self.sp_cand_mv_cats: list[list[int]] = []
        for sid, sp_cat in zip(self.legal_species, self.legal_species_cat_idx):
            stones = list(self.species_mega_stones.get(sid, []))
            self.sp_cand_mega_items.append([""] + stones)
            self.sp_cand_mega_it_cats.append([self.no_item_cat_idx] + [self.it_id_to_cat[s] for s in stones])
            self.sp_cand_mega_sp_cats.append([sp_cat] + [self.effective_species_cat_id(sid, s) for s in stones])
            abs_l = list(self.species_abilities[sid])
            self.sp_cand_ab_ids.append(abs_l)
            self.sp_cand_ab_cats.append([self.ab_id_to_cat[a] for a in abs_l])
            mvs_l = list(self.species_moves[sid])
            self.sp_cand_mv_ids.append(mvs_l)
            self.sp_cand_mv_cats.append([self.mv_id_to_cat[m] for m in mvs_l])

        self.non_mega_item_to_pos: dict[str, int] = {
            it: i for i, it in enumerate(self.legal_non_mega_items)
        }

        num_sp = len(self.legal_species)
        max_mega = max(1, max(len(x) for x in self.sp_cand_mega_sp_cats))
        max_ab = max(1, max(len(x) for x in self.sp_cand_ab_cats))
        max_mv = max(1, max(len(x) for x in self.sp_cand_mv_cats))
        self._np_mega_sp_cats = np.zeros((num_sp, max_mega), dtype=np.int64)
        self._np_mega_it_cats = np.zeros((num_sp, max_mega), dtype=np.int64)
        self._np_mega_valid = np.zeros((num_sp, max_mega), dtype=bool)
        self._np_ab_cats = np.zeros((num_sp, max_ab), dtype=np.int64)
        self._np_ab_valid = np.zeros((num_sp, max_ab), dtype=bool)
        self._np_mv_cats = np.zeros((num_sp, max_mv), dtype=np.int64)
        self._np_mv_valid = np.zeros((num_sp, max_mv), dtype=bool)
        self._np_mv_is_status = np.zeros((num_sp, max_mv), dtype=bool)
        for si in range(num_sp):
            ms = self.sp_cand_mega_sp_cats[si]
            mi = self.sp_cand_mega_it_cats[si]
            self._np_mega_sp_cats[si, : len(ms)] = ms
            self._np_mega_it_cats[si, : len(mi)] = mi
            self._np_mega_valid[si, : len(ms)] = True
            ac = self.sp_cand_ab_cats[si]
            self._np_ab_cats[si, : len(ac)] = ac
            self._np_ab_valid[si, : len(ac)] = True
            mc = self.sp_cand_mv_cats[si]
            self._np_mv_cats[si, : len(mc)] = mc
            self._np_mv_valid[si, : len(mc)] = True
            self._np_mv_is_status[si, : len(mc)] = [
                bool(self.move_cat_is_status[c]) for c in mc
            ]
        self._device_batch_cache: dict[str, dict[str, torch.Tensor]] = {}

    def batch_index_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        """Return device-resident rectangular species candidate tables (cached per device)."""
        key = str(device)
        cached = self._device_batch_cache.get(key)
        if cached is not None:
            return cached
        tensors = {
            "mega_sp_cats": torch.as_tensor(self._np_mega_sp_cats, dtype=torch.long, device=device),
            "mega_it_cats": torch.as_tensor(self._np_mega_it_cats, dtype=torch.long, device=device),
            "mega_valid": torch.as_tensor(self._np_mega_valid, dtype=torch.bool, device=device),
            "ab_cats": torch.as_tensor(self._np_ab_cats, dtype=torch.long, device=device),
            "ab_valid": torch.as_tensor(self._np_ab_valid, dtype=torch.bool, device=device),
            "mv_cats": torch.as_tensor(self._np_mv_cats, dtype=torch.long, device=device),
            "mv_valid": torch.as_tensor(self._np_mv_valid, dtype=torch.bool, device=device),
            "mv_is_status": torch.as_tensor(self._np_mv_is_status, dtype=torch.bool, device=device),
        }
        self._device_batch_cache[key] = tensors
        return tensors

    def compute_mon_eff_stats(
        self,
        eff_sp_cat_id: int,
        points: Sequence[int],
        nature_idx: int,
        item_cat_id: int,
    ) -> tuple[float, float, float, float, float, float]:
        """Compute exact Lv.50 effective stats normalized by ``/ 250.0`` using catalog indices."""
        sp_c = max(0, min(len(self.species_cat_base_stats_raw) - 1, int(eff_sp_cat_id)))
        it_c = int(item_cat_id)
        it_id = self.it_cat_to_id[it_c] if 0 <= it_c < len(self.it_cat_to_id) else ""
        has_evos = bool(self.species_cat_has_evos[sp_c]) if sp_c < len(self.species_cat_has_evos) else False
        return compute_lv50_effective_stats_norm(
            self.species_cat_base_stats_raw[sp_c],
            points,
            nature_idx,
            it_id,
            has_evos=has_evos,
        )

    def effective_species_cat_id(self, sid: str, mega_item_id: str = "") -> int:
        """Return catalog species index for ``sid`` (post-Mega forme if ``mega_item_id`` Mega-evolves ``sid``)."""
        if mega_item_id:
            mcid = self.mega_species_cat_id.get((sid, mega_item_id))
            if mcid is not None:
                return mcid
        return self.sp_id_to_cat[sid]

    def effective_ability_cat_id(self, sid: str, base_ab_cat_id: int, mega_item_id: str = "") -> int:
        """Return catalog ability index for ``sid`` (post-Mega ability if ``mega_item_id`` Mega-evolves ``sid``)."""
        if mega_item_id:
            mab = self.mega_ability_cat_id.get((sid, mega_item_id))
            if mab is not None:
                return mab
        return base_ab_cat_id

    def encode_parsed_mon_ally(self, mon: ParsedMon) -> AllyMonState | None:
        """Convert a teammate ``ParsedMon`` into an immutable ``AllyMonState`` build token descriptor."""
        sid = self.helper.resolve_species(mon.species)
        if sid not in self.sp_id_to_cat:
            return None
        oit = self.helper.resolve_item(mon.item) if mon.item else ""
        eff_sp_cat = self.effective_species_cat_id(sid, oit)
        if eff_sp_cat <= 0:
            return None
        ab_id = self.helper.resolve_ability(mon.ability) if mon.ability else "noability"
        ab_cat = self.ab_id_to_cat.get(ab_id, self.ab_id_to_cat.get("noability", 0))
        eff_ab_cat = self.effective_ability_cat_id(sid, ab_cat, oit)
        it_cat = self.it_id_to_cat.get(oit, self.no_item_cat_idx)
        mv_cats: list[int] = []
        for mv in mon.moves[:4]:
            mid = self.helper.resolve_move(mv)
            mc = self.mv_id_to_cat.get(mid)
            if mc is not None:
                mv_cats.append(mc)
        nat_idx = _nature_to_idx(mon.nature)
        raw_pts = list(mon.points or ()) + [0] * 6
        pts = tuple(max(0, min(_MAX_STAT_PT, int(raw_pts[i]))) for i in range(6))
        eff_st = self.compute_mon_eff_stats(eff_sp_cat, pts, nat_idx, self.no_item_cat_idx)
        return AllyMonState(
            eff_sp_cat_id=int(eff_sp_cat),
            ab_cat_id=int(ab_cat),
            eff_ab_cat_id=int(eff_ab_cat),
            it_cat_id=int(it_cat),
            mv_cat_ids=tuple(mv_cats),
            nature_idx=int(nat_idx),
            points=pts,
            eff_stats=eff_st,
        )

    def non_mega_items(self) -> tuple[list[str], list[int]]:
        """Return all supported non-Mega battle items (fallback ``[""]``)."""
        if not self.legal_non_mega_items:
            return [""], [self.no_item_cat_idx]
        return self.legal_non_mega_items, self.legal_non_mega_item_cats


@dataclasses.dataclass(frozen=True)
class AllyMonState:
    eff_sp_cat_id: int
    ab_cat_id: int
    eff_ab_cat_id: int
    it_cat_id: int
    mv_cat_ids: tuple[int, ...]
    nature_idx: int
    points: tuple[int, ...]
    eff_stats: tuple[float, ...] = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)


@dataclasses.dataclass
class DraftSlotRecord:
    slot_idx: int
    prev_allies: list[AllyMonState]
    mega_count_before: int
    chosen_sp_legal_idx: int
    chosen_sp_cat_id: int
    eff_sp_cat_id: int
    avail_sp_mask: list[bool]
    cand_mega_it_cat_ids: list[int]
    cand_mega_sp_cat_ids: list[int]
    avail_mega_mask: list[bool]
    chosen_mega_pos: int
    is_mega: bool
    mega_ab_cat_id: int
    cand_ab_cat_ids: list[int]
    chosen_ab_pos: int
    cand_mv_cat_ids: list[int]
    chosen_mv_positions: list[int]
    cand_it_cat_ids: list[int]
    avail_it_mask: list[bool]
    chosen_it_pos: int
    chosen_nature_idx: int
    chosen_points: list[int]
    chosen_stat_order: list[int] = dataclasses.field(default_factory=list)
    ev_step: int = 2
    free_species: bool = True
    free_mega: bool = True
    free_ability: bool = True
    free_moves: bool = True
    free_item: bool = True
    free_spread: bool = True
    team_slot_idx: int = -1
    nemesis_mons: list[AllyMonState] = dataclasses.field(default_factory=list)
    slot_bc_weight: float = 1.0
    av_mask_status: bool = False
    cand_mv_is_status: list[bool] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class DraftResult:
    packed: str
    slots: list[DraftSlotRecord]
    source: str  # "free", "theme", "set_lab"
    theme_species: str | None = None
    old_norm_logp: float | None = None
    # Older direct-cycle JSON records pass these fields to DraftResult on restore.
    set_lab_group: int = -1
    set_lab_note: str = ""
    set_lab_axis: str = ""
    train_ppo: bool = True

"""Build immutable input tensors for replay and reconstruct BC teachers."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from pokezero.draft_catalog import (
    AllyMonState, DraftResult, DraftSlotRecord, TeamCatalogIndex, _MAX_NEMESIS_MONS,
    _MAX_STAT_PT, _TOTAL_STAT_PTS, _feasible_step_pt_mask_np, _nature_to_idx,
    _normalize_to_66, order_mons_core_first,
)
from pokezero.teams import parse_packed_team, serialize_packed_team


def pack_builds(
    groups: Sequence[Sequence[AllyMonState]], width: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """Pack the same build features for allies and opponents in generation and replay."""
    shape = (len(groups), width)
    arrays = {key: np.zeros(shape, dtype=np.int64) for key in ("sp", "ab", "eff_ab", "it", "nat")}
    arrays["mask"] = np.zeros(shape, dtype=bool)
    arrays["mv"] = np.zeros((*shape, 4), dtype=np.int64)
    arrays["mv_mask"] = np.zeros((*shape, 4), dtype=bool)
    arrays["pts"] = np.zeros((*shape, 12), dtype=np.float32)
    for i, group in enumerate(groups):
        if len(group) > width:
            raise ValueError(f"Cannot encode more than {width} builds in this context")
        for j, mon in enumerate(group):
            arrays["mask"][i, j] = True
            arrays["sp"][i, j] = mon.eff_sp_cat_id
            arrays["ab"][i, j] = mon.ab_cat_id
            arrays["eff_ab"][i, j] = mon.eff_ab_cat_id
            arrays["it"][i, j] = mon.it_cat_id
            arrays["nat"][i, j] = mon.nature_idx
            moves = mon.mv_cat_ids[:4]
            arrays["mv"][i, j, :len(moves)] = moves
            arrays["mv_mask"][i, j, :len(moves)] = True
            arrays["pts"][i, j, :6] = [p / _MAX_STAT_PT for p in mon.points[:6]]
            arrays["pts"][i, j, 6:] = mon.eff_stats[:6] if len(mon.eff_stats) >= 6 else 0.5
    return {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}


def prepare_replay_batch(
    draft_results: list[DraftResult], device: torch.device, num_legal_species: int
) -> dict[str, Any]:
    """Flatten records and preserve the masks in force at each sampled decision."""
    n_batch = len(draft_results)
    slot_idx_l: list[int] = []
    mega_cnt_l: list[int] = []
    base_sp_cat_l: list[int] = []
    eff_sp_cat_l: list[int] = []
    is_mega_l: list[bool] = []
    mega_ab_cat_l: list[int] = []
    has_mega_ab_l: list[bool] = []
    ab_chosen_cat_l: list[int] = []
    final_mv_cats_l: list[list[int]] = []
    final_mv_mask_l: list[list[bool]] = []
    chosen_it_cat_l: list[int] = []
    chosen_nat_l: list[int] = []

    sp_rows: list[int] = []
    sp_dr_idx: list[int] = []
    sp_avail_masks: list[list[bool]] = []
    sp_targets: list[int] = []

    mega_rows: list[int] = []
    mega_dr_idx: list[int] = []
    mega_sp_cats_l: list[list[int]] = []
    mega_it_cats_l: list[list[int]] = []
    mega_masks_l: list[list[bool]] = []
    mega_targets: list[int] = []

    ab_rows: list[int] = []
    ab_dr_idx: list[int] = []
    ab_cats_l: list[list[int]] = []
    ab_targets: list[int] = []

    mv_rows: list[int] = []
    mv_dr_idx: list[int] = []
    mv_step_idx_l: list[int] = []
    mv_cand_cats_l: list[list[int]] = []
    mv_masks_l: list[list[bool]] = []
    mv_targets: list[int] = []
    mv_weights: list[float] = []
    mv_cat_dr_idx: list[int] = []
    mv_cat_rows: list[int] = []

    it_rows: list[int] = []
    it_dr_idx: list[int] = []
    it_cats_l: list[list[int]] = []
    it_masks_l: list[list[bool]] = []
    it_targets: list[int] = []

    nat_rows: list[int] = []
    nat_dr_idx: list[int] = []
    nat_targets: list[int] = []

    sel_nat_row: list[int] = []
    sel_dr_idx: list[int] = []
    sel_state_13: list[np.ndarray] = []
    sel_avail_masks: list[list[bool]] = []
    sel_targets: list[int] = []
    sel_weights: list[float] = []

    pt_nat_row: list[int] = []
    pt_dr_idx: list[int] = []
    pt_state_19: list[np.ndarray] = []
    pt_valid_masks: list[np.ndarray] = []
    pt_targets: list[int] = []
    pt_weights: list[float] = []
    ev_cat_dr_idx: list[int] = []
    ev_cat_rows: list[int] = []

    for dr_i, record in enumerate(draft_results):
        for sr in record.slots:
            s_i = len(slot_idx_l)
            slot_idx_l.append(max(0, min(5, int(sr.slot_idx))))
            mega_cnt_l.append(max(0, min(2, int(sr.mega_count_before))))
            base_sp_cat_l.append(int(sr.chosen_sp_cat_id))
            eff_sp_cat_l.append(int(sr.eff_sp_cat_id))
            is_mega_l.append(bool(sr.is_mega))
            mega_ab_cat_l.append(int(sr.mega_ab_cat_id))
            has_mega_ab_l.append(bool(sr.is_mega and sr.mega_ab_cat_id > 0))
            ab_chosen_cat_l.append(int(sr.cand_ab_cat_ids[sr.chosen_ab_pos]))

            fm_cats = [0, 0, 0, 0]
            fm_mask = [False, False, False, False]
            for j, mpos in enumerate(sr.chosen_mv_positions[:4]):
                fm_cats[j] = int(sr.cand_mv_cat_ids[mpos])
                fm_mask[j] = True
            final_mv_cats_l.append(fm_cats)
            final_mv_mask_l.append(fm_mask)
            chosen_it_cat_l.append(int(sr.cand_it_cat_ids[sr.chosen_it_pos]))
            chosen_nat_l.append(int(sr.chosen_nature_idx))

            if sr.free_species:
                sp_rows.append(s_i)
                sp_dr_idx.append(dr_i)
                sp_avail_masks.append(list(sr.avail_sp_mask))
                sp_targets.append(int(sr.chosen_sp_legal_idx))

            if sr.free_mega and sum(sr.avail_mega_mask) > 1:
                mega_rows.append(s_i)
                mega_dr_idx.append(dr_i)
                mega_sp_cats_l.append(list(sr.cand_mega_sp_cat_ids))
                mega_it_cats_l.append(list(sr.cand_mega_it_cat_ids))
                mega_masks_l.append(list(sr.avail_mega_mask))
                mega_targets.append(int(sr.chosen_mega_pos))

            if sr.free_ability and len(sr.cand_ab_cat_ids) > 1:
                ab_rows.append(s_i)
                ab_dr_idx.append(dr_i)
                ab_cats_l.append(list(sr.cand_ab_cat_ids))
                ab_targets.append(int(sr.chosen_ab_pos))

            if sr.free_moves and sr.chosen_mv_positions:
                used_pos: set[int] = set()
                n_c_mv = len(sr.cand_mv_cat_ids)
                w_mv = 1.0 / float(len(sr.chosen_mv_positions))
                has_st_flags = sr.av_mask_status and len(sr.cand_mv_is_status) == n_c_mv
                mv_cat_dr_idx.append(dr_i)
                mv_cat_rows.append(s_i)
                for step_m, m_pos in enumerate(sr.chosen_mv_positions):
                    mv_rows.append(s_i)
                    mv_dr_idx.append(dr_i)
                    mv_step_idx_l.append(int(step_m))
                    mv_cand_cats_l.append(list(sr.cand_mv_cat_ids))
                    mv_mask_b = [j not in used_pos for j in range(n_c_mv)]
                    if has_st_flags:
                        non_st_b = [mv_mask_b[j] and (not sr.cand_mv_is_status[j]) for j in range(n_c_mv)]
                        if any(non_st_b):
                            mv_mask_b = non_st_b
                    mv_mask_b[m_pos] = True
                    mv_masks_l.append(mv_mask_b)
                    mv_targets.append(int(m_pos))
                    mv_weights.append(w_mv)
                    used_pos.add(m_pos)

            if (not sr.is_mega) and sr.free_item and sum(sr.avail_it_mask) > 1:
                it_rows.append(s_i)
                it_dr_idx.append(dr_i)
                it_cats_l.append(list(sr.cand_it_cat_ids))
                it_masks_l.append(list(sr.avail_it_mask))
                it_targets.append(int(sr.chosen_it_pos))

            if sr.free_spread:
                nat_r = len(nat_rows)
                nat_rows.append(s_i)
                nat_dr_idx.append(dr_i)
                nat_targets.append(int(sr.chosen_nature_idx))

                pts = [0, 0, 0, 0, 0, 0]
                used_stats: set[int] = set()
                rem = _TOTAL_STAT_PTS
                ev_start = len(sel_targets)
                for step_i, stat_idx in enumerate(sr.chosen_stat_order):
                    if rem <= 0:
                        break
                    used_f = np.array([1.0 if i in used_stats else 0.0 for i in range(6)], dtype=np.float32)
                    avail_s = [i not in used_stats for i in range(6)]
                    alloc_norm = np.array([p / float(_MAX_STAT_PT) for p in pts], dtype=np.float32)
                    rem_arr = np.array([rem / float(_TOTAL_STAT_PTS)], dtype=np.float32)

                    sel_nat_row.append(nat_r)
                    sel_dr_idx.append(dr_i)
                    sel_state_13.append(np.concatenate([alloc_norm, used_f, rem_arr]))
                    sel_avail_masks.append(avail_s)
                    sel_targets.append(int(stat_idx))

                    vmask, lo, hi = _feasible_step_pt_mask_np(step_i, rem, sr.ev_step)
                    stat_oh = np.zeros(6, dtype=np.float32)
                    stat_oh[int(stat_idx)] = 1.0
                    pt_nat_row.append(nat_r)
                    pt_dr_idx.append(dr_i)
                    pt_state_19.append(np.concatenate([alloc_norm, used_f, stat_oh, rem_arr]))
                    pt_valid_masks.append(vmask)
                    t_bin = max(lo, min(hi, int(sr.chosen_points[stat_idx])))
                    pt_targets.append(t_bin)
                    pts[stat_idx] = t_bin
                    used_stats.add(int(stat_idx))
                    rem -= t_bin
                n_ev_pairs = len(sel_targets) - ev_start
                if n_ev_pairs > 0:
                    w_ev = 1.0 / float(2 * n_ev_pairs)
                    sel_weights.extend([w_ev] * n_ev_pairs)
                    pt_weights.extend([w_ev] * n_ev_pairs)
                    ev_cat_dr_idx.append(dr_i)
                    ev_cat_rows.append(s_i)

    def _pad_cat_mask(
        rows: list[list[int]], masks: list[list[bool]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(1, max(map(len, rows), default=0))
        arr = np.zeros((len(rows), width), dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=bool)
        for i, row in enumerate(rows):
            arr[i, :len(row)] = row
            mask[i, :len(row)] = True if masks is None else masks[i]
        return torch.as_tensor(arr, device=device), torch.as_tensor(mask, device=device)

    def _tensor(rows, dtype=np.int64, width=None):
        arr = np.asarray(rows, dtype=dtype)
        if width is not None:
            arr = arr.reshape(len(rows), width)
        return torch.as_tensor(arr, device=device)

    slots = [s for record in draft_results for s in record.slots]
    allies = pack_builds([s.prev_allies for s in slots], 5, device)
    opponents = pack_builds([s.nemesis_mons for s in slots], _MAX_NEMESIS_MONS, device)
    n_slots = len(slot_idx_l)
    mega_sp_cats_t, mega_mask_t = _pad_cat_mask(mega_sp_cats_l, mega_masks_l)
    mega_it_cats_t, _ = _pad_cat_mask(mega_it_cats_l, mega_masks_l)
    ab_cats_t, ab_mask_t = _pad_cat_mask(ab_cats_l)
    mv_cand_cats_t, mv_cand_mask_t = _pad_cat_mask(mv_cand_cats_l, mv_masks_l)
    it_cats_t, it_mask_t = _pad_cat_mask(it_cats_l, it_masks_l)

    return {
        "n_batch": n_batch,
        "n_slots": n_slots,
        "slot_idx": _tensor(slot_idx_l),
        "mega_cnt": _tensor(mega_cnt_l),
        **{f"ally_{k}": v for k, v in allies.items()},
        **{f"nem_{k}": v for k, v in opponents.items()},
        "base_sp_cat": _tensor(base_sp_cat_l),
        "eff_sp_cat": _tensor(eff_sp_cat_l),
        "is_mega": _tensor(is_mega_l, bool),
        "mega_ab_cat": _tensor(mega_ab_cat_l),
        "has_mega_ab": _tensor(has_mega_ab_l, bool),
        "ab_chosen_cat": _tensor(ab_chosen_cat_l),
        "final_mv_cats": _tensor(final_mv_cats_l, np.int64, 4),
        "final_mv_mask": _tensor(final_mv_mask_l, bool, 4),
        "chosen_it_cat": _tensor(chosen_it_cat_l),
        "chosen_nat_idx": _tensor(chosen_nat_l),
        "sp_rows": _tensor(sp_rows),
        "sp_dr_idx": _tensor(sp_dr_idx),
        "sp_avail_mask": _tensor(sp_avail_masks, bool, num_legal_species),
        "sp_targets": _tensor(sp_targets),
        "mega_rows": _tensor(mega_rows),
        "mega_dr_idx": _tensor(mega_dr_idx),
        "mega_sp_cats": mega_sp_cats_t,
        "mega_it_cats": mega_it_cats_t,
        "mega_mask": mega_mask_t,
        "mega_targets": _tensor(mega_targets),
        "ab_rows": _tensor(ab_rows),
        "ab_dr_idx": _tensor(ab_dr_idx),
        "ab_cats": ab_cats_t,
        "ab_mask": ab_mask_t,
        "ab_targets": _tensor(ab_targets),
        "mv_rows": _tensor(mv_rows),
        "mv_dr_idx": _tensor(mv_dr_idx),
        "mv_step_idx": _tensor(mv_step_idx_l),
        "mv_cand_cats": mv_cand_cats_t,
        "mv_cand_mask": mv_cand_mask_t,
        "mv_targets": _tensor(mv_targets),
        "mv_weights": _tensor(mv_weights, np.float32),
        "mv_cat_dr_idx": _tensor(mv_cat_dr_idx),
        "mv_cat_rows": _tensor(mv_cat_rows),
        "it_rows": _tensor(it_rows),
        "it_dr_idx": _tensor(it_dr_idx),
        "it_cats": it_cats_t,
        "it_mask": it_mask_t,
        "it_targets": _tensor(it_targets),
        "nat_rows": _tensor(nat_rows),
        "nat_dr_idx": _tensor(nat_dr_idx),
        "nat_targets": _tensor(nat_targets),
        "sel_nat_row": _tensor(sel_nat_row),
        "sel_dr_idx": _tensor(sel_dr_idx),
        "sel_state_13": _tensor(sel_state_13, np.float32, 13),
        "sel_avail_mask": _tensor(sel_avail_masks, bool, 6),
        "sel_targets": _tensor(sel_targets),
        "sel_weights": _tensor(sel_weights, np.float32),
        "pt_nat_row": _tensor(pt_nat_row),
        "pt_dr_idx": _tensor(pt_dr_idx),
        "pt_state_19": _tensor(pt_state_19, np.float32, 19),
        "pt_valid_mask": _tensor(pt_valid_masks, bool, _MAX_STAT_PT + 1),
        "pt_targets": _tensor(pt_targets),
        "pt_weights": _tensor(pt_weights, np.float32),
        "ev_cat_dr_idx": _tensor(ev_cat_dr_idx),
        "ev_cat_rows": _tensor(ev_cat_rows),
    }


def encode_team_as_draft_result(
    packed: str,
    index: TeamCatalogIndex,
    rng: np.random.Generator,
    ev_step: int = 1,
    *,
    slot_bring: Sequence[float] | None = None,
    slot_weights: Sequence[float] | None = None,
    keep_core_order: bool = False,
    nemesis_mons: list[AllyMonState] | None = None,
    target_slot_indices: Sequence[int] | None = None,
) -> DraftResult | None:
    """Convert a legal 6-mon packed team into a Core-first / Nemesis-conditioned ``DraftResult``."""
    mons = parse_packed_team(packed)
    if len(mons) != 6:
        return None

    non_mega_items, non_mega_cats = index.non_mega_items()
    nm_pos_map = index.non_mega_item_to_pos
    num_legal_sp = len(index.legal_species)
    req_ev_step = max(1, int(ev_step))

    sb_arr = list(slot_bring[:6]) if (slot_bring is not None and len(slot_bring) == 6) else None
    sw_arr = list(slot_weights[:6]) if (slot_weights is not None and len(slot_weights) == 6) else None

    if keep_core_order and sb_arr is not None and sum(max(0.0, float(x)) for x in sb_arr) > 0.01:
        mons, order_perm = order_mons_core_first(mons, sb_arr)
        sb_arr = [sb_arr[j] for j in order_perm]
        if sw_arr is not None:
            sw_arr = [sw_arr[j] for j in order_perm]
        if target_slot_indices is not None:
            inv_perm = {orig_j: new_j for new_j, orig_j in enumerate(order_perm)}
            target_slot_indices = [inv_perm[int(s)] for s in target_slot_indices if int(s) in inv_perm]

    if target_slot_indices is not None:
        t_set = {int(s) for s in target_slot_indices if 0 <= int(s) < 6}
        if not t_set:
            return None
        ctx_indices = [j for j in range(6) if j not in t_set]
        emit_indices = [j for j in range(6) if j in t_set]
        slot_seq = ctx_indices + emit_indices
        emit_set = set(emit_indices)
    elif keep_core_order:
        slot_seq = rng.permutation(3).tolist() + [3 + int(k) for k in rng.permutation(3)]
        emit_set = set(range(6))
    else:
        slot_seq = rng.permutation(6).tolist()
        emit_set = set(range(6))

    prev_allies: list[AllyMonState] = []
    used_base_keys: set[str] = set()
    used_items: set[str] = set()
    mega_count = 0
    slots: list[DraftSlotRecord] = []

    for draft_pos, orig_i in enumerate(slot_seq):
        mon = mons[int(orig_i)]
        sid = index.helper.resolve_species(mon.species)
        if sid not in index.species_to_legal_idx or sid not in index.sp_id_to_cat:
            return None
        bk = index.helper.base_species_key(sid)
        if bk in used_base_keys:
            return None

        avail_sp_mask = [index.legal_species_base_key[j] not in used_base_keys for j in range(num_legal_sp)]
        sp_li = int(index.species_to_legal_idx[sid])
        sp_cat = int(index.sp_id_to_cat[sid])
        if not avail_sp_mask[sp_li]:
            return None

        cand_mega_items = list(index.sp_cand_mega_items[sp_li])
        cand_mega_it_cats = list(index.sp_cand_mega_it_cats[sp_li])
        cand_mega_sp_cats = list(index.sp_cand_mega_sp_cats[sp_li])
        avail_mega_mask: list[bool] = [True]
        for st_id in cand_mega_items[1:]:
            avail_mega_mask.append(mega_count < 2 and bool(st_id) and (st_id not in used_items))

        item_id = index.helper.resolve_item(mon.item) if mon.item else ""
        chosen_mega_pos = 0
        is_mega = False
        eff_sp_cat = cand_mega_sp_cats[0]
        mega_ab_cat = 0
        if item_id and item_id in cand_mega_items[1:]:
            m_pos = cand_mega_items.index(item_id)
            if avail_mega_mask[m_pos]:
                chosen_mega_pos = m_pos
                is_mega = True
                eff_sp_cat = int(cand_mega_sp_cats[m_pos])
                mega_ab_cat = int(index.mega_ability_cat_id.get((sid, item_id), 0))
            else:
                return None

        free_mega = sum(avail_mega_mask) > 1

        cand_ab_ids = list(index.sp_cand_ab_ids[sp_li])
        cand_ab_cats = list(index.sp_cand_ab_cats[sp_li])
        ab_id = index.helper.resolve_ability(mon.ability) if mon.ability else ""
        if ab_id in cand_ab_ids:
            chosen_ab_pos = cand_ab_ids.index(ab_id)
            free_ab = len(cand_ab_ids) > 1
        else:
            chosen_ab_pos = 0
            free_ab = False
        ab_cat = int(cand_ab_cats[chosen_ab_pos])
        eff_ab_cat = mega_ab_cat if (is_mega and mega_ab_cat > 0) else ab_cat

        cand_mv_ids = list(index.sp_cand_mv_ids[sp_li])
        cand_mv_cats = list(index.sp_cand_mv_cats[sp_li])
        mv_pos_map = {m: i for i, m in enumerate(cand_mv_ids)}
        valid_mpos: list[int] = []
        seen_mp: set[int] = set()
        for m_raw in mon.moves[:4]:
            mp = mv_pos_map.get(index.helper.resolve_move(m_raw))
            if mp is not None and mp not in seen_mp:
                seen_mp.add(mp)
                valid_mpos.append(int(mp))
        if not valid_mpos:
            return None
        chosen_mv_positions = [valid_mpos[int(k)] for k in rng.permutation(len(valid_mpos))]
        free_mv = True

        avail_it_mask = [it not in used_items for it in non_mega_items]
        if is_mega:
            chosen_it_pos = 0
            free_it = False
            chosen_it_cat = int(cand_mega_it_cats[chosen_mega_pos])
            used_items.add(item_id)
            mega_count += 1
        elif item_id and item_id in nm_pos_map and avail_it_mask[nm_pos_map[item_id]]:
            chosen_it_pos = int(nm_pos_map[item_id])
            free_it = sum(avail_it_mask) > 1
            chosen_it_cat = int(non_mega_cats[chosen_it_pos])
            used_items.add(item_id)
        else:
            chosen_it_pos = 0
            free_it = False
            chosen_it_cat = int(index.no_item_cat_idx)

        nat_idx = _nature_to_idx(mon.nature)
        raw_pts = [max(0, min(_MAX_STAT_PT, int(p))) for p in (list(mon.points) + [0] * 6)[:6]]
        pts = _normalize_to_66(raw_pts, ev_step=1) if sum(raw_pts) != _TOTAL_STAT_PTS else raw_pts
        slot_ev_step = (
            req_ev_step
            if (req_ev_step > 1 and (_TOTAL_STAT_PTS % req_ev_step == 0) and all(p % req_ev_step == 0 for p in pts))
            else 1
        )
        nz_stats = [si for si in range(6) if pts[si] > 0]
        if nz_stats and sum(pts) == _TOTAL_STAT_PTS:
            perm_nz = [int(nz_stats[k]) for k in rng.permutation(len(nz_stats))]
            perm_nz.sort(key=lambda si: pts[si], reverse=True)
            stat_order = perm_nz[:5]
            free_spread = True
        else:
            stat_order = []
            free_spread = False

        cand_it_cats_rec = (
            [int(cand_mega_it_cats[chosen_mega_pos])] if is_mega else list(non_mega_cats)
        )
        avail_it_rec = [True] if is_mega else avail_it_mask
        chosen_it_pos_rec = 0 if is_mega else chosen_it_pos

        if orig_i in emit_set:
            if sw_arr is not None:
                s_bc_w = max(0.0, float(sw_arr[orig_i]))
            elif sb_arr is not None:
                s_bc_w = 0.0 if float(sb_arr[orig_i]) < 0.05 else 1.0
            else:
                s_bc_w = 1.0
            av_mask_st = (not is_mega) and (chosen_it_cat == index.assault_vest_cat_id)
            cand_mv_st = (
                [bool(index.move_cat_is_status[mc]) for mc in cand_mv_cats] if av_mask_st else []
            )
            slot_rec = DraftSlotRecord(
                slot_idx=draft_pos,
                prev_allies=list(prev_allies),
                mega_count_before=mega_count - (1 if is_mega else 0),
                chosen_sp_legal_idx=sp_li,
                chosen_sp_cat_id=sp_cat,
                eff_sp_cat_id=eff_sp_cat,
                avail_sp_mask=avail_sp_mask,
                cand_mega_it_cat_ids=cand_mega_it_cats,
                cand_mega_sp_cat_ids=cand_mega_sp_cats,
                avail_mega_mask=avail_mega_mask,
                chosen_mega_pos=chosen_mega_pos,
                is_mega=is_mega,
                mega_ab_cat_id=mega_ab_cat,
                cand_ab_cat_ids=cand_ab_cats,
                chosen_ab_pos=chosen_ab_pos,
                cand_mv_cat_ids=cand_mv_cats,
                chosen_mv_positions=chosen_mv_positions,
                cand_it_cat_ids=cand_it_cats_rec,
                avail_it_mask=avail_it_rec,
                chosen_it_pos=chosen_it_pos_rec,
                chosen_nature_idx=nat_idx,
                chosen_points=pts,
                chosen_stat_order=stat_order,
                ev_step=slot_ev_step,
                free_species=True,
                free_mega=free_mega,
                free_ability=free_ab,
                free_moves=free_mv,
                free_item=free_it,
                free_spread=free_spread,
                team_slot_idx=int(orig_i),
                nemesis_mons=(list(nemesis_mons) if nemesis_mons is not None else []),
                slot_bc_weight=s_bc_w,
                av_mask_status=av_mask_st,
                cand_mv_is_status=cand_mv_st,
            )
            slots.append(slot_rec)

        eff_st = index.compute_mon_eff_stats(eff_sp_cat, pts, nat_idx, index.no_item_cat_idx)
        prev_allies.append(
            AllyMonState(
                eff_sp_cat_id=eff_sp_cat,
                ab_cat_id=ab_cat,
                eff_ab_cat_id=eff_ab_cat,
                it_cat_id=chosen_it_cat,
                mv_cat_ids=tuple(int(cand_mv_cats[mp]) for mp in chosen_mv_positions),
                nature_idx=nat_idx,
                points=tuple(pts),
                eff_stats=eff_st,
            )
        )
        used_base_keys.add(bk)

    return DraftResult(packed=serialize_packed_team(mons), slots=slots, source="elite")

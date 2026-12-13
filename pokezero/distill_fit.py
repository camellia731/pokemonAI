"""Fit a player to recorded Search decisions and frozen teacher predictions."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pokezero.distill_buffer import SearchDistillBuffer
from pokezero.model import PokeZeroNet
from pokezero.train import _select_amp_dtype, compute_belief_loss, padded_logits_stats


def _precompute_teacher_cache(
    *,
    teacher: PokeZeroNet,
    buf: SearchDistillBuffer,
    device: torch.device,
    base_teacher_temp: float = 1.0,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Compute fixed teacher values, probs, and log-probs once for the whole distillation buffer."""
    teacher.eval()
    use_amp, amp_dtype = _select_amp_dtype(device)
    n = buf.size
    assert buf.action_len is not None and buf.action_start is not None
    total_actions = int(buf.action_len.sum())
    use_soft_temp = abs(float(base_teacher_temp) - 1.0) > 1e-6 and float(base_teacher_temp) > 0.0

    t_val_all = torch.empty((n,), dtype=torch.float32, device=device)
    t_probs_flat = torch.empty((total_actions,), dtype=torch.float32, device=device)
    t_log_probs_flat = torch.empty((total_actions,), dtype=torch.float32, device=device)
    if use_soft_temp:
        t_soft_probs_flat = torch.empty((total_actions,), dtype=torch.float32, device=device)
        t_soft_log_probs_flat = torch.empty((total_actions,), dtype=torch.float32, device=device)
    else:
        t_soft_probs_flat = t_probs_flat
        t_soft_log_probs_flat = t_log_probs_flat

    step = max(1, int(chunk_size))
    use_cached_cross = (
        buf.teacher_logits_flat is not None and buf.teacher_value is not None
    )
    if not use_cached_cross and int(buf.obs_version) != int(teacher.config.obs_version):
        raise ValueError(
            f"SearchDistillBuffer obs_version={buf.obs_version} does not match teacher.config.obs_version={teacher.config.obs_version} without cached teacher logits"
        )
    with torch.no_grad():
        teacher_tables = None if use_cached_cross else teacher.compute_entity_tables()
        stored_logits_dev = (
            torch.as_tensor(buf.teacher_logits_flat, dtype=torch.float32, device=device)
            if use_cached_cross and buf.teacher_logits_flat is not None
            else None
        )
        stored_vals_dev = (
            torch.as_tensor(buf.teacher_value, dtype=torch.float32, device=device)
            if use_cached_cross and buf.teacher_value is not None
            else None
        )
        for s in range(0, n, step):
            e = min(n, s + step)
            chunk_idx = np.arange(s, e, dtype=np.int64)
            mb = buf.gather_minibatch(chunk_idx, device)
            valid_flat = mb["valid_flat"]
            group_idx = mb["group_idx"]
            cand_col = mb["cand_col"]
            cand_len = mb["cand_len"]
            max_k = int(mb["max_k"])
            assert isinstance(valid_flat, torch.Tensor)
            assert isinstance(group_idx, torch.Tensor)
            assert isinstance(cand_col, torch.Tensor)
            assert isinstance(cand_len, torch.Tensor)

            r0 = int(buf.action_start[s])
            r1 = r0 + int(buf.action_len[s:e].sum())
            if use_cached_cross and stored_logits_dev is not None and stored_vals_dev is not None:
                t_val = stored_vals_dev[s:e]
                t_flat_logits = stored_logits_dev[r0:r1]
            else:
                assert teacher_tables is not None
                ids_t = mb["ids"]
                mon_t = mb["mon_feat"]
                glob_t = mb["global_feat"]
                meta_t = mb["action_meta"]
                calc_t = mb["action_calc"]
                assert isinstance(ids_t, torch.Tensor)
                assert isinstance(mon_t, torch.Tensor)
                assert isinstance(glob_t, torch.Tensor)
                assert isinstance(meta_t, torch.Tensor)
                assert isinstance(calc_t, torch.Tensor)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    t_val, _, t_h_sp, t_mon_toks, t_own_act = teacher.encode_state(
                        ids_t, mon_t, glob_t, teacher_tables
                    )
                    t_flat_logits = teacher.score_actions(
                        ids=ids_t,
                        mv_tab=teacher_tables[1],
                        h_sp=t_h_sp,
                        mon_tokens=t_mon_toks,
                        own_active=t_own_act,
                        action_meta=meta_t,
                        action_calc=calc_t,
                        group_idx=group_idx,
                        cand_len=cand_len,
                    )
            assert t_val is not None
            _, t_lp, t_p, _ = padded_logits_stats(
                t_flat_logits.float(),
                group_idx,
                cand_col,
                valid_flat,
                e - s,
                max_k,
            )
            t_val_all[s:e] = t_val.float()
            t_probs_flat[r0:r1] = t_p[group_idx, cand_col]
            t_log_probs_flat[r0:r1] = t_lp[group_idx, cand_col]
            if use_soft_temp:
                _, t_slp, t_sp, _ = padded_logits_stats(
                    t_flat_logits.float() / float(base_teacher_temp),
                    group_idx,
                    cand_col,
                    valid_flat,
                    e - s,
                    max_k,
                )
                t_soft_probs_flat[r0:r1] = t_sp[group_idx, cand_col]
                t_soft_log_probs_flat[r0:r1] = t_slp[group_idx, cand_col]

    return {
        "val": t_val_all,
        "probs_flat": t_probs_flat,
        "log_probs_flat": t_log_probs_flat,
        "soft_probs_flat": t_soft_probs_flat,
        "soft_log_probs_flat": t_soft_log_probs_flat,
        "has_soft": use_soft_temp,
    }


def train_search_distill(
    *,
    student: PokeZeroNet,
    teacher: PokeZeroNet,
    optimizer: torch.optim.Optimizer,
    buf: SearchDistillBuffer,
    epochs: int,
    batch_size: int,
    examples_per_epoch: int = 0,
    anchor_kl_coef: float = 0.10,
    non_search_weight: float = 2.0,
    base_teacher_temp: float = 1.0,
    search_loss_weight: float = 1.0,
    preview_loss_weight: float = 1.0,
    override_loss_weight: float = 1.0,
    lr_min: float = 0.0,
    warmup_epochs: int = 0,
    value_coef: float = 0.5,
    aux_coef: float = 0.25,
    belief_coef: float = 0.06,
    belief_bench_drop: float = 0.0,
    id_l2_coef: float = 1e-5,
    max_grad_norm: float = 0.5,
    max_kl: float = 0.10,
    rng: np.random.Generator,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Distill 1-ply search policy + value targets into ``student`` with non-searched anchoring."""
    if int(buf.obs_version) != int(student.config.obs_version):
        raise ValueError(
            f"SearchDistillBuffer obs_version={buf.obs_version} does not match student.config.obs_version={student.config.obs_version}"
        )
    student.train()
    teacher.eval()
    n = buf.size
    use_amp, amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    n_epochs = max(1, int(epochs))
    epoch_size = min(n, examples_per_epoch) if examples_per_epoch > 0 else n
    starts = [s for s in range(0, epoch_size, batch_size) if epoch_size - s >= 4]
    steps_per_epoch = max(1, len(starts))
    total_steps = max(1, n_epochs * steps_per_epoch)
    warmup_steps = int(round(max(0, int(warmup_epochs)) * steps_per_epoch))
    use_lr_sched = bool(float(lr_min) > 0.0 or int(warmup_epochs) > 0)
    step_idx = 0

    acc_keys = (
        "policy_loss",
        "value_loss",
        "aux_loss",
        "kl_from_teacher",
        "teacher_top1_agree",
        "search_ce",
        "search_kl",
        "search_top1_agree",
        "non_search_kl",
        "override_top1_agree",
        "preview_override_top1_agree",
        "pv_entropy",
        "bt_entropy",
        "belief_loss",
        "belief_top4_recall",
        "belief_item_acc",
        "belief_ability_acc",
    )
    cnt_keys = (
        "search",
        "non_search",
        "override",
        "pv_override",
        "pv",
        "bt",
        "belief_loss_n",
        "belief_top4_recall_n",
        "belief_item_acc_n",
        "belief_ability_acc_n",
    )

    epoch_logs: list[dict[str, Any]] = []
    buf.to_device(device)
    t_cache: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    if float(max_kl) > 0.0:
        best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tc_t0 = time.perf_counter()
        t_cache = _precompute_teacher_cache(
            teacher=teacher,
            buf=buf,
            device=device,
            base_teacher_temp=base_teacher_temp,
            chunk_size=max(int(batch_size), 2048),
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        teacher_cache_sec = time.perf_counter() - tc_t0
        assert buf.action_len is not None
        print(
            f"[distill] Cached teacher outputs: steps={n}, actions={int(buf.action_len.sum())} "
            f"in {teacher_cache_sec:.2f}s",
            flush=True,
        )

        t_val_cache = t_cache["val"]
        t_probs_cache = t_cache["probs_flat"]
        t_log_probs_cache = t_cache["log_probs_flat"]
        has_soft_cache = bool(t_cache["has_soft"])
        t_soft_probs_cache = t_cache["soft_probs_flat"]
        t_soft_log_probs_cache = t_cache["soft_log_probs_flat"]

        for epoch_idx in range(1, n_epochs + 1):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ep_t0 = time.perf_counter()

            perm = rng.permutation(n)[:epoch_size]
            batches = [perm[s : s + batch_size] for s in starts] if starts else [perm]

            gpu_totals = {k: torch.zeros((), dtype=torch.float64, device=device) for k in acc_keys}
            gpu_counts = {k: torch.zeros((), dtype=torch.float64, device=device) for k in cnt_keys}
            samples_count = 0.0

            for mb_idx in batches:
                if use_lr_sched:
                    step_idx += 1
                    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                        if warmup_steps > 0 and step_idx <= warmup_steps:
                            lr_now = base_lr * (step_idx / warmup_steps)
                            if float(lr_min) > 0.0:
                                lr_now = max(float(lr_min), lr_now)
                        elif float(lr_min) > 0.0:
                            decay_steps = max(1, total_steps - warmup_steps)
                            prog = min(1.0, max(0.0, (step_idx - warmup_steps) / decay_steps))
                            lr_now = float(lr_min) + 0.5 * (base_lr - float(lr_min)) * (
                                1.0 + math.cos(math.pi * prog)
                            )
                        else:
                            lr_now = base_lr
                        pg["lr"] = float(lr_now)

                mb = buf.gather_minibatch(mb_idx, device)
                bsz_mb = int(len(mb_idx))
                ids_t = mb["ids"]
                mon_t = mb["mon_feat"]
                glob_t = mb["global_feat"]
                meta_t = mb["action_meta"]
                calc_t = mb["action_calc"]
                valid_flat = mb["valid_flat"]
                group_idx = mb["group_idx"]
                cand_col = mb["cand_col"]
                cand_len = mb["cand_len"]
                idx_t = mb["idx_t"]
                row_offsets = mb["row_offsets"]
                max_k = int(mb["max_k"])
                assert isinstance(ids_t, torch.Tensor)
                assert isinstance(mon_t, torch.Tensor)
                assert isinstance(glob_t, torch.Tensor)
                assert isinstance(meta_t, torch.Tensor)
                assert isinstance(calc_t, torch.Tensor)
                assert isinstance(valid_flat, torch.Tensor)
                assert isinstance(group_idx, torch.Tensor)
                assert isinstance(cand_col, torch.Tensor)
                assert isinstance(cand_len, torch.Tensor)
                assert isinstance(idx_t, torch.Tensor)
                assert isinstance(row_offsets, torch.Tensor)

                t_val_f = t_val_cache[idx_t]
                t_p_flat = t_probs_cache[row_offsets]
                t_lp_flat = t_log_probs_cache[row_offsets]

                use_belief = belief_coef > 0.0 and student.config.use_belief_head
                drop_p = float(belief_bench_drop)
                optimizer.zero_grad(set_to_none=True)
                if use_belief and drop_p > 0.0:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        tables_s = student.compute_entity_tables()
                        s_val, s_aux, s_h_sp, s_mon_toks, s_own_act = student.encode_state(
                            ids_t, mon_t, glob_t, tables_s
                        )
                        s_flat_logits = student.score_actions(
                            ids=ids_t,
                            mv_tab=tables_s[1],
                            h_sp=s_h_sp,
                            mon_tokens=s_mon_toks,
                            own_active=s_own_act,
                            action_meta=meta_t,
                            action_calc=calc_t,
                            group_idx=group_idx,
                            cand_len=cand_len,
                        )
                        foe_present = mon_t[:, 6:12, 0] > 0.5
                        foe_unseen = (
                            foe_present
                            & (mon_t[:, 6:12, 2] < 0.5)
                            & (mon_t[:, 6:12, 3] < 0.5)
                            & (mon_t[:, 6:12, 4] < 0.5)
                        )
                        drop_foe = foe_unseen & (torch.rand(foe_unseen.shape, device=device) < drop_p)
                        rem_cnt = (foe_present & (~drop_foe)).sum(dim=1, keepdim=True)
                        drop_foe = torch.where(rem_cnt >= 2, drop_foe, torch.zeros_like(drop_foe))
                        ids_b = ids_t.clone()
                        mon_b = mon_t.clone()
                        ids_b[:, 6:12, :] = ids_b[:, 6:12, :].masked_fill(drop_foe.unsqueeze(-1), 0)
                        mon_b[:, 6:12, :] = mon_b[:, 6:12, :].masked_fill(drop_foe.unsqueeze(-1), 0.0)
                        _, _, _, b_mon_toks, _ = student.encode_state(
                            ids_b, mon_b, glob_t, tables_s, need_value=False, need_aux=False
                        )
                        s_belief_out = student.predict_opponent_belief(b_mon_toks, tables_s)
                    belief_ids_for_loss = ids_b
                else:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        s_fwd = student(
                            ids=ids_t,
                            mon_feat=mon_t,
                            global_feat=glob_t,
                            action_meta=meta_t,
                            action_calc=calc_t,
                            group_idx=group_idx,
                            cand_len=cand_len,
                            use_id_residual=True,
                            return_belief=use_belief,
                        )
                    if use_belief:
                        s_val, s_aux, s_flat_logits, s_belief_out = s_fwd
                    else:
                        s_val, s_aux, s_flat_logits = s_fwd
                        s_belief_out = None
                    belief_ids_for_loss = ids_t

                s_val_f = s_val.float()
                s_aux_f = s_aux.float()
                s_masked, s_log_probs, _, s_ent = padded_logits_stats(
                    s_flat_logits.float(),
                    group_idx,
                    cand_col,
                    valid_flat,
                    bsz_mb,
                    max_k,
                )

                target_probs = mb["target_probs"]
                used_search = mb["used_search"]
                overrode_prior = mb["overrode_prior"]
                search_top1 = mb["search_top1"]
                teacher_top1 = mb["teacher_top1"]
                preview_t = mb["preview"]
                val_target = mb["value_target"]
                aux_target = mb["aux_target"]
                assert isinstance(target_probs, torch.Tensor)
                assert isinstance(used_search, torch.Tensor)
                assert isinstance(overrode_prior, torch.Tensor)
                assert isinstance(search_top1, torch.Tensor)
                assert isinstance(teacher_top1, torch.Tensor)
                assert isinstance(preview_t, torch.Tensor)
                assert isinstance(val_target, torch.Tensor)
                assert isinstance(aux_target, torch.Tensor)

                s_lp_flat = s_log_probs[group_idx, cand_col]
                ce_search = -(target_probs * s_log_probs).sum(dim=-1)
                kl_teacher = (
                    torch.zeros(bsz_mb, dtype=torch.float32, device=device)
                    .scatter_add(0, group_idx, t_p_flat * (t_lp_flat - s_lp_flat))
                    .clamp(min=0.0)
                )
                if not has_soft_cache:
                    kl_teacher_soft = kl_teacher
                else:
                    t_sp_flat = t_soft_probs_cache[row_offsets]
                    t_slp_flat = t_soft_log_probs_cache[row_offsets]
                    kl_teacher_soft = (
                        torch.zeros(bsz_mb, dtype=torch.float32, device=device)
                        .scatter_add(0, group_idx, t_sp_flat * (t_slp_flat - s_lp_flat))
                        .clamp(min=0.0)
                    )

                sr_mask = used_search == 1
                ns_mask = ~sr_mask
                pv_sr_mask = sr_mask & (preview_t == 1)

                raw_pol = torch.where(
                    sr_mask,
                    ce_search + float(anchor_kl_coef) * kl_teacher,
                    kl_teacher_soft,
                )
                sample_w = torch.where(
                    sr_mask,
                    raw_pol.new_full(raw_pol.shape, float(search_loss_weight)),
                    raw_pol.new_full(raw_pol.shape, float(non_search_weight)),
                )
                if float(preview_loss_weight) != 1.0:
                    sample_w = torch.where(pv_sr_mask, sample_w * float(preview_loss_weight), sample_w)
                if float(override_loss_weight) != 1.0:
                    sample_w = torch.where(
                        sr_mask & (overrode_prior == 1),
                        sample_w * float(override_loss_weight),
                        sample_w,
                    )
                if (
                    float(search_loss_weight) == 1.0
                    and float(preview_loss_weight) == 1.0
                    and float(override_loss_weight) == 1.0
                ):
                    policy_loss = (raw_pol * sample_w).mean()
                else:
                    policy_loss = (raw_pol * sample_w).sum() / sample_w.sum().clamp(min=1e-6)

                val_loss = (
                    0.75 * F.smooth_l1_loss(s_val_f, val_target, beta=0.25)
                    + 0.25 * F.smooth_l1_loss(s_val_f, t_val_f, beta=0.25)
                )
                aux_loss = F.mse_loss(s_aux_f, aux_target)
                id_l2 = student.id_l2_loss().float()
                mb_belief = {
                    k: v
                    for k, v in mb.items()
                    if isinstance(v, torch.Tensor)
                }
                mb_belief["ids"] = belief_ids_for_loss
                b_loss, b_metrics = (
                    compute_belief_loss(
                        s_belief_out,
                        mb_belief,
                        return_tensors=True,
                        label_smoothing=float(student.config.belief_label_smoothing),
                    )
                    if s_belief_out is not None
                    else (s_val_f.new_zeros(()), {})
                )
                loss = (
                    policy_loss
                    + float(value_coef) * val_loss
                    + float(aux_coef) * aux_loss
                    + float(id_l2_coef) * id_l2
                    + (float(belief_coef) * b_loss if s_belief_out is not None else 0.0)
                )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()

                with torch.no_grad():
                    s_top1 = torch.argmax(s_masked, dim=-1)
                    sr_f = sr_mask.to(torch.float64)
                    ns_f = ns_mask.to(torch.float64)
                    ov_mask = overrode_prior == 1
                    ov_f = ov_mask.to(torch.float64)
                    pv_mask = preview_t == 1
                    pv_f = pv_mask.to(torch.float64)
                    pv_ov_f = (ov_mask & pv_mask).to(torch.float64)
                    bt_f = (preview_t == 0).to(torch.float64)

                    ce_f64 = ce_search.detach().to(torch.float64)
                    kl_f64 = kl_teacher.detach().to(torch.float64)
                    s_ent_f64 = s_ent.detach().to(torch.float64)
                    match_s = (s_top1 == search_top1).to(torch.float64)
                    match_t = (s_top1 == teacher_top1).to(torch.float64)

                    gpu_totals["policy_loss"] += policy_loss.detach().to(torch.float64) * float(bsz_mb)
                    gpu_totals["value_loss"] += val_loss.detach().to(torch.float64) * float(bsz_mb)
                    gpu_totals["aux_loss"] += aux_loss.detach().to(torch.float64) * float(bsz_mb)
                    gpu_totals["kl_from_teacher"] += kl_f64.sum()
                    gpu_totals["teacher_top1_agree"] += match_t.sum()
                    samples_count += float(bsz_mb)

                    gpu_totals["search_ce"] += (ce_f64 * sr_f).sum()
                    gpu_totals["search_kl"] += (kl_f64 * sr_f).sum()
                    gpu_totals["search_top1_agree"] += (match_s * sr_f).sum()
                    gpu_counts["search"] += sr_f.sum()

                    gpu_totals["non_search_kl"] += (kl_f64 * ns_f).sum()
                    gpu_counts["non_search"] += ns_f.sum()

                    gpu_totals["override_top1_agree"] += (match_s * ov_f).sum()
                    gpu_counts["override"] += ov_f.sum()

                    gpu_totals["preview_override_top1_agree"] += (match_s * pv_ov_f).sum()
                    gpu_counts["pv_override"] += pv_ov_f.sum()

                    gpu_totals["pv_entropy"] += (s_ent_f64 * pv_f).sum()
                    gpu_counts["pv"] += pv_f.sum()

                    gpu_totals["bt_entropy"] += (s_ent_f64 * bt_f).sum()
                    gpu_counts["bt"] += bt_f.sum()

                    for bk, (bv_t, bv_valid) in b_metrics.items():
                        vf64 = bv_valid.to(torch.float64)
                        gpu_totals[bk] += bv_t.to(torch.float64) * vf64
                        gpu_counts[f"{bk}_n"] += vf64

            packed = torch.stack(
                [gpu_totals[k] for k in acc_keys] + [gpu_counts[k] for k in cnt_keys]
            ).tolist()
            epoch_sec = time.perf_counter() - ep_t0

            totals = {k: float(packed[i]) for i, k in enumerate(acc_keys)}
            cnt_off = len(acc_keys)
            counts = {k: float(packed[cnt_off + i]) for i, k in enumerate(cnt_keys)}
            counts["samples"] = samples_count

            n_samp = max(1.0, counts["samples"])
            mean_kl = totals["kl_from_teacher"] / n_samp
            early_stopped_kl = bool(max_kl > 0.0 and mean_kl > float(max_kl))
            rolled_back_to: int | None = None
            if early_stopped_kl:
                if best_state is not None:
                    student.load_state_dict(
                        {k: v.to(device=device) for k, v in best_state.items()},
                        strict=True,
                    )
                    rolled_back_to = best_epoch
            elif float(max_kl) > 0.0:
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                best_epoch = epoch_idx

            rec: dict[str, Any] = {
                "epoch": epoch_idx,
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
                "epoch_sec": round(epoch_sec, 2),
                "policy_loss": round(totals["policy_loss"] / n_samp, 4),
                "search_ce": (
                    round(totals["search_ce"] / counts["search"], 4)
                    if counts["search"] > 0
                    else None
                ),
                "kl_from_teacher": round(mean_kl, 5),
                "search_kl": (
                    round(totals["search_kl"] / counts["search"], 5)
                    if counts["search"] > 0
                    else None
                ),
                "non_search_kl": (
                    round(totals["non_search_kl"] / counts["non_search"], 5)
                    if counts["non_search"] > 0
                    else None
                ),
                "value_loss": round(totals["value_loss"] / n_samp, 4),
                "aux_loss": round(totals["aux_loss"] / n_samp, 4),
                "search_top1_agree": (
                    round(totals["search_top1_agree"] / counts["search"], 4)
                    if counts["search"] > 0
                    else None
                ),
                "override_top1_agree": (
                    round(totals["override_top1_agree"] / counts["override"], 4)
                    if counts["override"] > 0
                    else None
                ),
                "preview_override_top1_agree": (
                    round(totals["preview_override_top1_agree"] / counts["pv_override"], 4)
                    if counts["pv_override"] > 0
                    else None
                ),
                "teacher_top1_agree": round(totals["teacher_top1_agree"] / n_samp, 4),
                "pv_entropy": (
                    round(totals["pv_entropy"] / counts["pv"], 4) if counts["pv"] > 0 else None
                ),
                "bt_entropy": (
                    round(totals["bt_entropy"] / counts["bt"], 4) if counts["bt"] > 0 else None
                ),
                "early_stopped_kl": early_stopped_kl,
            }
            if rolled_back_to is not None:
                rec["rolled_back_to_epoch"] = rolled_back_to
            for bk in ("belief_loss", "belief_top4_recall", "belief_item_acc", "belief_ability_acc"):
                if counts[f"{bk}_n"] > 0:
                    rec[bk] = round(totals[bk] / counts[f"{bk}_n"], 4)

            epoch_logs.append(rec)
            print(json.dumps(rec), flush=True)
            if early_stopped_kl:
                break
    finally:
        best_state = None
        t_cache = None
        buf.clear_device()

    return epoch_logs

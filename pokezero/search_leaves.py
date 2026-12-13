"""Terminal, value-only and greedy continuation evaluation for Ninjask leaves."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from pokezero.model import (
    ACTION_CALC_DIM, ACTION_META_DIM, NUM_MON_SLOTS, PokeZeroNet, RICH_MON_DIM,
    encode_tracker_battle_obs, encode_tracker_state, model_obs_version, obs_dims,
)
from pokezero.policies import CalcHeuristicPolicy
from pokezero.search_network import _amp_settings, _is_force_switch_choices, _np_to_device

_HEURISTIC_POLICY = CalcHeuristicPolicy()


def _resolve_opp_force_switch(
    sim: Any,
    opp_side: str,
    opp_public_tracker: Any | None,
    log_start: int,
) -> None:
    """Bring an in-distribution opponent replacement onto the field after a KO."""
    sw_choices = list(sim.legal_choices(opp_side))
    if not sw_choices:
        return
    if opp_public_tracker is not None and len(sw_choices) > 1:
        try:
            opp_t = opp_public_tracker.copy()
            lines = sim.log(opp_side, log_start)
            if lines:
                opp_t.feed(lines)
            opp_t.feed_battle(sim)
            mon_b, _ = opp_t.encode_rich(False, True)
            _, meta_b, calc_b = opp_t.encode_battle_actions(sim, include_calc=True)
            k_sw = len(sw_choices)
            mon_f = np.frombuffer(mon_b, dtype=np.float32).reshape(NUM_MON_SLOTS, RICH_MON_DIM)
            meta_f = np.frombuffer(meta_b, dtype=np.int8).reshape(k_sw, ACTION_META_DIM)
            calc_f = np.frombuffer(calc_b, dtype=np.float32).reshape(k_sw, ACTION_CALC_DIM)
            scores = _HEURISTIC_POLICY.score_decision_rows(mon_f, meta_f, calc_f)
            order = [int(i) for i in np.argsort(scores)[::-1]]
        except Exception:
            order = list(range(len(sw_choices)))
    else:
        order = list(range(len(sw_choices)))

    for idx in order:
        try:
            sim.choose(opp_side, sw_choices[idx])
            if not sim.needs_choice(opp_side):
                return
        except ValueError:
            continue


@torch.no_grad()
def _eval_leaf_values_from_arrays(
    ids_np: np.ndarray,
    mon_np: np.ndarray,
    glob_np: np.ndarray,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Evaluate contiguous ``(N, ...)`` leaf observation arrays in chunked GPU batches."""
    n = int(ids_np.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    use_amp, amp_dtype = _amp_settings(device)
    vals_chunks: list[np.ndarray] = []
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        end = min(n, start + step)
        l_ids_t = _np_to_device(ids_np[start:end], torch.long, device)
        l_mon_t = _np_to_device(mon_np[start:end], torch.float32, device)
        l_glob_t = _np_to_device(glob_np[start:end], torch.float32, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            leaf_vals_t, _, _, _, _ = model.encode_state(
                l_ids_t,
                l_mon_t,
                l_glob_t,
                tables,
                need_value=True,
                need_aux=False,
            )
        assert leaf_vals_t is not None
        vals_chunks.append(leaf_vals_t.float().cpu().numpy())
    return np.concatenate(vals_chunks, axis=0) if len(vals_chunks) > 1 else vals_chunks[0]


@torch.no_grad()
def _run_leaf_batch_settle_and_eval(
    lb: Any,
    obs_v: int,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    chunk_size: int = 4096,
    profile: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Rust Rayon settle loop with batched GPU logits and final Value eval."""
    id_fields, mon_dim, glob_dim, calc_dim = obs_dims(obs_v)
    use_amp, amp_dtype = _amp_settings(device)
    step = max(1, int(chunk_size))

    while lb.active_count() > 0:
        if profile is not None:
            _tp = time.perf_counter()
        obs = lb.observe_pending(include_calc=True, obs_version=obs_v)
        n_dec = int(obs["n"])
        if n_dec == 0:
            if profile is not None:
                profile["bt_leaf_obs_s"] = profile.get("bt_leaf_obs_s", 0.0) + (time.perf_counter() - _tp)
            break
        offsets = np.frombuffer(obs["offsets"], dtype=np.uint32)
        total_rows = int(offsets[-1])
        ids_np = np.frombuffer(obs["ids"], dtype=np.int16).reshape(n_dec, NUM_MON_SLOTS, id_fields)
        mon_np = np.frombuffer(obs["mon_feat"], dtype=np.float32).reshape(n_dec, NUM_MON_SLOTS, mon_dim)
        glob_np = np.frombuffer(obs["global_feat"], dtype=np.float32).reshape(n_dec, glob_dim)
        meta_np = np.frombuffer(obs["action_meta"], dtype=np.int8).reshape(total_rows, ACTION_META_DIM)
        calc_np = np.frombuffer(obs["action_calc"], dtype=np.float32).reshape(total_rows, calc_dim)
        if profile is not None:
            _tg = time.perf_counter()
            profile["bt_leaf_obs_s"] = profile.get("bt_leaf_obs_s", 0.0) + (_tg - _tp)

        logit_parts: list[np.ndarray] = []
        for start in range(0, n_dec, step):
            end = min(n_dec, start + step)
            ch_offs = offsets[start : end + 1]
            ch_lens = (ch_offs[1:] - ch_offs[:-1]).astype(np.int64)
            r0 = int(ch_offs[0])
            r1 = int(ch_offs[-1])
            ch_grp = np.repeat(np.arange(end - start, dtype=np.int64), ch_lens)

            ids_t = _np_to_device(ids_np[start:end], torch.long, device)
            mon_t = _np_to_device(mon_np[start:end], torch.float32, device)
            glob_t = _np_to_device(glob_np[start:end], torch.float32, device)
            meta_t = _np_to_device(meta_np[r0:r1], torch.long, device)
            calc_t = _np_to_device(calc_np[r0:r1], torch.float32, device)
            grp_t = _np_to_device(ch_grp, torch.long, device)
            len_t = _np_to_device(ch_lens, torch.long, device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, _, h_sp, mon_toks, own_act = model.encode_state(
                    ids_t,
                    mon_t,
                    glob_t,
                    tables,
                    need_value=False,
                    need_aux=False,
                )
                flat_logits = model.score_actions(
                    ids=ids_t,
                    mv_tab=tables[1],
                    h_sp=h_sp,
                    mon_tokens=mon_toks,
                    own_active=own_act,
                    action_meta=meta_t,
                    action_calc=calc_t,
                    group_idx=grp_t,
                    cand_len=len_t,
                )
            logit_parts.append(flat_logits.float().cpu().numpy())

        flat_f32 = (
            np.concatenate(logit_parts, axis=0)
            if len(logit_parts) > 1
            else (logit_parts[0] if logit_parts else np.zeros(0, dtype=np.float32))
        ).astype(np.float32, copy=False)
        if profile is not None:
            _ts = time.perf_counter()
            profile["bt_leaf_gpu_s"] = profile.get("bt_leaf_gpu_s", 0.0) + (_ts - _tg)
            profile["bt_leaf_gpu_states"] = profile.get("bt_leaf_gpu_states", 0.0) + float(n_dec)
        lb.step_from_logits(flat_f32.tobytes())
        if profile is not None:
            profile["bt_leaf_step_s"] = profile.get("bt_leaf_step_s", 0.0) + (time.perf_counter() - _ts)

    if profile is not None:
        _to = time.perf_counter()
    settled = lb.observe_settled(obs_version=obs_v)
    status_np = np.frombuffer(settled["status"], dtype=np.uint8)
    term_np = np.frombuffer(settled["terminal_vals"], dtype=np.float32)
    eval_idx_np = np.frombuffer(settled["eval_indices"], dtype=np.uint32)
    n_eval = len(eval_idx_np)
    if profile is not None:
        _tev = time.perf_counter()
        profile["bt_leaf_obs_s"] = profile.get("bt_leaf_obs_s", 0.0) + (_tev - _to)
    if n_eval > 0:
        e_ids_np = np.frombuffer(settled["ids"], dtype=np.int16).reshape(n_eval, NUM_MON_SLOTS, id_fields)
        e_mon_np = np.frombuffer(settled["mon_feat"], dtype=np.float32).reshape(n_eval, NUM_MON_SLOTS, mon_dim)
        e_glob_np = np.frombuffer(settled["global_feat"], dtype=np.float32).reshape(n_eval, glob_dim)
        eval_vals_np = _eval_leaf_values_from_arrays(
            e_ids_np, e_mon_np, e_glob_np, model, tables, device, chunk_size=step
        )
        if profile is not None:
            profile["bt_leaf_gpu_s"] = profile.get("bt_leaf_gpu_s", 0.0) + (time.perf_counter() - _tev)
            profile["bt_leaf_gpu_states"] = profile.get("bt_leaf_gpu_states", 0.0) + float(n_eval)
    else:
        eval_vals_np = np.zeros(0, dtype=np.float32)
    return status_np, term_np, eval_idx_np, eval_vals_np


@torch.no_grad()
def _eval_leaf_values_batched(
    leaf_ids: list[np.ndarray],
    leaf_mons: list[np.ndarray],
    leaf_globs: list[np.ndarray],
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Evaluate all non-terminal 1-ply leaf observations in chunked BF16 AMP GPU batches."""
    n = len(leaf_ids)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    use_amp, amp_dtype = _amp_settings(device)
    vals_chunks: list[np.ndarray] = []
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        end = min(n, start + step)
        l_ids_t = torch.as_tensor(np.stack(leaf_ids[start:end], axis=0), dtype=torch.long, device=device)
        l_mon_t = torch.as_tensor(np.stack(leaf_mons[start:end], axis=0), dtype=torch.float32, device=device)
        l_glob_t = torch.as_tensor(np.stack(leaf_globs[start:end], axis=0), dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            leaf_vals_t, _, _, _, _ = model.encode_state(
                l_ids_t,
                l_mon_t,
                l_glob_t,
                tables,
                need_value=True,
                need_aux=False,
            )
        assert leaf_vals_t is not None
        vals_chunks.append(leaf_vals_t.float().cpu().numpy())
    return np.concatenate(vals_chunks, axis=0) if len(vals_chunks) > 1 else vals_chunks[0]


def _sync_leaf_tracker(tr: Any, sim: Any, p_side: str, cursor: int) -> int:
    """Feed new ``sim`` protocol lines since ``cursor`` into ``tr`` and return updated cursor."""
    lines = sim.log(p_side, cursor)
    if lines:
        tr.feed(lines)
    tr.feed_battle(sim)
    return int(sim.log_len())


@torch.no_grad()
def _settle_and_eval_leaves_batched(
    leaves: list[dict[str, Any]],
    *,
    settle_turns: int,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    chunk_size: int = 2048,
) -> dict[Any, float]:
    """Roll non-terminal 1-ply leaves forward via greedy policy play, then batch-eval Values."""
    if not leaves:
        return {}

    out_vals: dict[Any, float] = {}
    active: list[dict[str, Any]] = list(leaves)
    settled: list[dict[str, Any]] = []
    n_settle = max(0, int(settle_turns))
    max_ticks = max(1, n_settle * 4 + 2) if n_settle > 0 else 0
    obs_v = model_obs_version(model)
    use_amp, amp_dtype = _amp_settings(device)

    for _tick in range(max_ticks):
        if not active:
            break

        still_active: list[dict[str, Any]] = []
        for lf in active:
            sim = lf["sim"]
            side = lf["side"]
            opp_side = lf["opp_side"]
            if sim.ended:
                w_side = sim.winner_side
                out_vals[lf["ref"]] = 1.0 if w_side == side else (-1.0 if w_side == opp_side else 0.0)
            elif int(getattr(sim, "turn", 0)) >= int(lf["target_turn"]) and not (
                sim.needs_choice(opp_side) and not sim.needs_choice(side)
            ):
                settled.append(lf)
            else:
                still_active.append(lf)

        if not still_active:
            active = []
            break

        progressed = [False] * len(still_active)
        dec_meta: list[tuple[int, str, list[str]]] = []
        dec_ids: list[np.ndarray] = []
        dec_mons: list[np.ndarray] = []
        dec_globs: list[np.ndarray] = []
        dec_metas: list[np.ndarray] = []
        dec_calcs: list[np.ndarray] = []
        dec_lens: list[int] = []

        for l_idx, lf in enumerate(still_active):
            sim = lf["sim"]
            for p_side in (lf["side"], lf["opp_side"]):
                if sim.ended or not sim.needs_choice(p_side):
                    continue
                legal = list(sim.legal_choices(p_side))
                if not legal:
                    continue
                if len(legal) == 1:
                    try:
                        sim.choose(p_side, legal[0])
                        progressed[l_idx] = True
                    except ValueError:
                        pass
                    continue

                is_me = p_side == lf["side"]
                tr = lf["t_me"] if is_me else lf["t_opp"]
                if tr is None:
                    try:
                        sim.choose(p_side, legal[0])
                        progressed[l_idx] = True
                    except ValueError:
                        pass
                    continue

                cur_key = "seen_me" if is_me else "seen_opp"
                lf[cur_key] = _sync_leaf_tracker(tr, sim, p_side, int(lf[cur_key]))
                is_fs = _is_force_switch_choices(legal)
                k_d = len(legal)
                try:
                    d_ids, d_mon, d_glob, d_meta, d_calc = encode_tracker_battle_obs(
                        tr, sim, False, is_fs, obs_v, include_calc=True
                    )
                except Exception:
                    try:
                        sim.choose(p_side, legal[0])
                        progressed[l_idx] = True
                    except ValueError:
                        pass
                    continue

                dec_meta.append((l_idx, p_side, legal))
                dec_ids.append(d_ids)
                dec_mons.append(d_mon)
                dec_globs.append(d_glob)
                dec_metas.append(d_meta)
                dec_calcs.append(d_calc)
                dec_lens.append(k_d)

        n_dec = len(dec_meta)
        if n_dec > 0:
            step = max(1, int(chunk_size))
            for start in range(0, n_dec, step):
                end = min(n_dec, start + step)
                ch_lens = dec_lens[start:end]
                ch_grp = np.repeat(np.arange(end - start, dtype=np.int64), ch_lens)
                ids_t = torch.as_tensor(np.stack(dec_ids[start:end], axis=0), dtype=torch.long, device=device)
                mon_t = torch.as_tensor(np.stack(dec_mons[start:end], axis=0), dtype=torch.float32, device=device)
                glob_t = torch.as_tensor(np.stack(dec_globs[start:end], axis=0), dtype=torch.float32, device=device)
                meta_t = torch.as_tensor(np.concatenate(dec_metas[start:end], axis=0), dtype=torch.long, device=device)
                calc_t = torch.as_tensor(np.concatenate(dec_calcs[start:end], axis=0), dtype=torch.float32, device=device)
                grp_t = torch.as_tensor(ch_grp, dtype=torch.long, device=device)
                len_t = torch.as_tensor(ch_lens, dtype=torch.long, device=device)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    _, _, h_sp, mon_toks, own_act = model.encode_state(
                        ids_t,
                        mon_t,
                        glob_t,
                        tables,
                        need_value=False,
                        need_aux=False,
                    )
                    flat_logits = model.score_actions(
                        ids=ids_t,
                        mv_tab=tables[1],
                        h_sp=h_sp,
                        mon_tokens=mon_toks,
                        own_active=own_act,
                        action_meta=meta_t,
                        action_calc=calc_t,
                        group_idx=grp_t,
                        cand_len=len_t,
                    )

                logits_np = flat_logits.float().cpu().numpy()
                offset = 0
                for local_pos, g_pos in enumerate(range(start, end)):
                    k_d = ch_lens[local_pos]
                    w_logits = logits_np[offset : offset + k_d]
                    offset += k_d
                    l_idx, p_side, legal = dec_meta[g_pos]
                    sim = still_active[l_idx]["sim"]
                    if sim.ended or not sim.needs_choice(p_side):
                        continue
                    for c_i in np.argsort(w_logits)[::-1]:
                        try:
                            sim.choose(p_side, legal[int(c_i)])
                            progressed[l_idx] = True
                            break
                        except ValueError:
                            continue

        next_active: list[dict[str, Any]] = []
        for l_idx, lf in enumerate(still_active):
            if progressed[l_idx]:
                next_active.append(lf)
            else:
                settled.append(lf)
        active = next_active

    settled.extend(active)

    eval_ids: list[np.ndarray] = []
    eval_mons: list[np.ndarray] = []
    eval_globs: list[np.ndarray] = []
    eval_refs: list[Any] = []

    for lf in settled:
        sim = lf["sim"]
        side = lf["side"]
        opp_side = lf["opp_side"]
        ref = lf["ref"]
        if sim.ended:
            w_side = sim.winner_side
            out_vals[ref] = 1.0 if w_side == side else (-1.0 if w_side == opp_side else 0.0)
            continue

        if not sim.needs_choice(side) and sim.needs_choice(opp_side):
            opp_fallback_tr = lf["t_opp"] if lf["t_opp"] is not None else lf["opp_pub_tr"]
            _resolve_opp_force_switch(sim, opp_side, opp_fallback_tr, int(lf["seen_opp"]))
            if sim.ended:
                w_side = sim.winner_side
                out_vals[ref] = 1.0 if w_side == side else (-1.0 if w_side == opp_side else 0.0)
                continue

        t_me = lf["t_me"]
        lf["seen_me"] = _sync_leaf_tracker(t_me, sim, side, int(lf["seen_me"]))
        leaf_fs = _is_force_switch_choices(sim.legal_choices(side))
        l_ids, l_mon, l_glob = encode_tracker_state(
            t_me, False, leaf_fs, obs_v
        )
        eval_ids.append(l_ids)
        eval_mons.append(l_mon)
        eval_globs.append(l_glob)
        eval_refs.append(ref)

    if eval_refs:
        leaf_vals_np = _eval_leaf_values_batched(
            eval_ids, eval_mons, eval_globs, model, tables, device, chunk_size=max(2048, int(chunk_size))
        )
        for ref, v in zip(eval_refs, leaf_vals_np):
            out_vals[ref] = float(v)

    return out_vals

"""Batched neural priors for a player's observed position or a sampled opponent."""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import torch

from pokezero.model import (
    ACTION_META_DIM, NUM_MON_SLOTS, PokeZeroNet, encode_tracker_battle_obs,
    model_obs_version, obs_dims,
)


def _np_to_device(arr: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Single-copy host-to-device tensor transfer via pinned memory when on CUDA."""
    if arr.size == 0:
        return torch.empty(arr.shape, dtype=dtype, device=device)
    if device.type == "cuda":
        t_cpu = torch.empty(arr.shape, dtype=dtype, pin_memory=True)
        np.copyto(t_cpu.numpy(), arr, casting="same_kind")
        return t_cpu.to(device, non_blocking=True)
    t_cpu = torch.empty(arr.shape, dtype=dtype)
    np.copyto(t_cpu.numpy(), arr, casting="same_kind")
    return t_cpu


def _amp_settings(device: torch.device) -> tuple[bool, torch.dtype]:
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    return use_amp, amp_dtype


def _req_is_force_switch(raw_req: str | None) -> bool:
    if not raw_req or '"forceSwitch"' not in raw_req:
        return False
    try:
        return bool(json.loads(raw_req).get("forceSwitch"))
    except ValueError:
        return False


def _is_force_switch_choices(legal: Any) -> bool:
    """Fast exact singles forceSwitch check without serializing/parsing Battle.request JSON."""
    return bool(legal) and all(isinstance(ch, str) and ch.startswith("switch ") for ch in legal)


def _softmax_masked(logits: np.ndarray, valid: np.ndarray, temp: float = 1.0) -> np.ndarray:
    n = len(logits)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    t = max(float(temp), 1e-4)
    if not valid.any():
        return np.full(n, 1.0 / n, dtype=np.float32)
    masked = np.where(valid, logits.astype(np.float64), -1e9)
    mmax = float(masked[valid].max())
    scaled = np.clip((masked - mmax) / t, -40.0, 0.0)
    exps = np.where(valid, np.exp(scaled), 0.0)
    s = float(exps.sum())
    if not math.isfinite(s) or s <= 0.0:
        cnt = int(valid.sum())
        return np.where(valid, 1.0 / max(1, cnt), 0.0).astype(np.float32)
    return (exps / s).astype(np.float32)


def _native_encoder(sims, trackers):
    if not sims:
        return None
    try:
        import ninjask
    except ImportError:
        return None
    if isinstance(sims[0], ninjask.Battle) and any(isinstance(t, ninjask.Tracker) for t in trackers):
        return getattr(ninjask, "encode_tracker_obs_batch", None)
    return None


def _native_rows(enc, obs_v):
    indices = np.frombuffer(enc["valid_indices"], dtype=np.uint32)
    n = len(indices)
    if not n:
        return None
    id_fields, mon_dim, glob_dim, calc_dim = obs_dims(obs_v)
    offsets = np.frombuffer(enc["offsets"], dtype=np.uint32)
    rows = int(offsets[-1])
    return (
        indices, offsets,
        np.frombuffer(enc["ids"], dtype=np.int16).reshape(n, NUM_MON_SLOTS, id_fields),
        np.frombuffer(enc["mon_feat"], dtype=np.float32).reshape(n, NUM_MON_SLOTS, mon_dim),
        np.frombuffer(enc["global_feat"], dtype=np.float32).reshape(n, glob_dim),
        np.frombuffer(enc["action_meta"], dtype=np.int8).reshape(rows, ACTION_META_DIM),
        np.frombuffer(enc["action_calc"], dtype=np.float32).reshape(rows, calc_dim),
    )


def _python_rows(sims, trackers, sides, forced, preview, include_calc, obs_v):
    choices, indices, offsets, rows = [], [], [0], []
    for i, (sim, tracker, side) in enumerate(zip(sims, trackers, sides, strict=True)):
        legal = list(sim.legal_choices(side)) if not sim.ended and sim.needs_choice(side) else []
        choices.append(legal)
        if not legal or tracker is None:
            continue
        try:
            if forced is None:
                tracker = tracker.copy()
                tracker.feed_battle(sim)
                is_fs = not preview and _req_is_force_switch(sim.request(side))
            else:
                is_fs = bool(forced[i])
            row = encode_tracker_battle_obs(
                tracker, sim, preview, is_fs, obs_v, include_calc=include_calc
            )
        except (ValueError, RuntimeError):
            continue
        if len(row[3]) != len(legal):
            continue
        indices.append(i)
        offsets.append(offsets[-1] + len(legal))
        rows.append(row)
    if not rows:
        return choices, None
    ids, mons, globs, meta, calc = zip(*rows, strict=True)
    return choices, (
        indices, np.asarray(offsets), np.stack(ids), np.stack(mons), np.stack(globs),
        np.concatenate(meta), np.concatenate(calc),
    )


@torch.no_grad()
def _priors(sims, trackers, sides, model, tables, device, chunk_size, use_rust,
            *, forced=None, preview=False, include_calc=True, temperature=1.0):
    """Public opponents need a tracker copy fed from their hypothetical world.
    Own child trackers have already seen their log and request and also need a value.
    """
    own = forced is not None
    obs_v = model_obs_version(model)
    encoder = _native_encoder(sims, trackers) if use_rust else None
    if encoder is not None:
        enc = encoder(
            sims, trackers, [0 if s == "p1" else 1 for s in sides], bool(preview),
            include_calc=bool(include_calc), obs_version=obs_v, feed_battle=not own,
        )
        choices = None if own else [list(ch) for ch in enc["all_choices"]]
        rows = _native_rows(enc, obs_v)
    else:
        choices, rows = _python_rows(sims, trackers, sides, forced, preview, include_calc, obs_v)

    n = len(sims)
    probs, values, metas, calcs = [None] * n, [0.0] * n, [None] * n, [None] * n
    if rows is None:
        return choices, probs, values, metas, calcs

    indices, offsets, ids, mons, globs, meta, calc = rows
    use_amp, amp_dtype = _amp_settings(device)
    step = max(1, int(chunk_size))
    for start in range(0, len(indices), step):
        end = min(len(indices), start + step)
        lens = np.diff(offsets[start:end + 1]).astype(np.int64)
        r0, r1 = int(offsets[start]), int(offsets[end])
        group = np.repeat(np.arange(end - start, dtype=np.int64), lens)
        ids_t = _np_to_device(ids[start:end], torch.long, device)
        mons_t = _np_to_device(mons[start:end], torch.float32, device)
        globs_t = _np_to_device(globs[start:end], torch.float32, device)
        meta_t = _np_to_device(meta[r0:r1], torch.long, device)
        calc_t = _np_to_device(calc[r0:r1], torch.float32, device)
        group_t = _np_to_device(group, torch.long, device)
        lens_t = _np_to_device(lens, torch.long, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            value, _, h_sp, tokens, active = model.encode_state(
                ids_t, mons_t, globs_t, tables, need_value=own, need_aux=False
            )
            logits = model.score_actions(
                ids=ids_t, mv_tab=tables[1], h_sp=h_sp, mon_tokens=tokens, own_active=active,
                action_meta=meta_t, action_calc=calc_t, group_idx=group_t, cand_len=lens_t,
            )
        predictions = value.float().cpu().numpy() if own else None
        scores = logits.float().cpu().numpy()
        for k in range(start, end):
            i = int(indices[k])
            lo, hi = int(offsets[k]), int(offsets[k + 1])
            probs[i] = _softmax_masked(
                scores[lo - r0:hi - r0], np.ones(hi - lo, dtype=bool), temp=temperature
            )
            if own:
                values[i] = float(predictions[k - start])
            metas[i] = meta[lo:hi].copy()
            calcs[i] = calc[lo:hi].copy()
    return choices, probs, values, metas, calcs


def _batch_opp_priors_multi(
    *,
    worlds: list[Any],
    opp_sides: list[str],
    opp_public_trackers: list[Any | None],
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    opp_temp: float,
    is_preview: bool,
    include_calc: bool,
    use_rust: bool,
    chunk_size: int = 2048,
) -> tuple[
    list[list[str]],
    list[np.ndarray | None],
    list[np.ndarray | None],
    list[np.ndarray | None],
]:
    choices, probs, _, meta, calc = _priors(
        worlds, opp_public_trackers, opp_sides, model, tables, device, chunk_size, use_rust,
        preview=is_preview, include_calc=include_calc, temperature=opp_temp,
    )
    return choices, probs, meta, calc


def _batch_me_priors_multi(
    *,
    sims: list[Any],
    me_trackers: list[Any],
    sides: list[str],
    is_fs_list: list[bool],
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    use_rust: bool,
    chunk_size: int = 2048,
) -> tuple[
    list[np.ndarray | None],
    list[float],
    list[np.ndarray | None],
    list[np.ndarray | None],
]:
    _, probs, values, meta, calc = _priors(
        sims, me_trackers, sides, model, tables, device, chunk_size, use_rust, forced=is_fs_list,
    )
    return probs, values, meta, calc

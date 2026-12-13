"""Preview candidates and independently seeded 3v3 rollouts."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pokezero.model import PokeZeroNet, model_obs_version, observe_batch, unpack_rich_obs
from pokezero.search_network import _amp_settings, _np_to_device

_PREVIEW_BATCH_CACHE: dict[tuple[int, int], Any] = {}


def select_preview_candidates(
    valid_mask: np.ndarray,
    prior_probs: np.ndarray,
    legal_choices: list[str],
    max_actions: int = 6,
) -> np.ndarray:
    """Select diverse high-prior Team Preview orders without hand-crafted Pokémon priors."""
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return valid_idx
    prior_order = valid_idx[np.argsort(prior_probs[valid_idx])[::-1]]
    if max_actions <= 0 or len(prior_order) <= max_actions:
        return prior_order.astype(np.int64)

    selected: list[int] = []
    seen: set[int] = set()
    covered_leads: set[str] = set()

    def _order_key(idx: int) -> str:
        ch = legal_choices[int(idx)].strip() if 0 <= int(idx) < len(legal_choices) else ""
        parts = ch.split()
        order_tok = parts[1] if len(parts) >= 2 else ch
        return order_tok

    def _add(idx: int) -> None:
        if idx not in seen and len(selected) < max_actions:
            seen.add(idx)
            selected.append(idx)
            lk = _order_key(idx)[:1]
            if lk:
                covered_leads.add(lk)

    top_direct = min(2, max(1, max_actions // 3))
    for idx in prior_order[:top_direct]:
        _add(int(idx))

    # Diversity slots: highest-prior valid lineups whose lead slot hasn't appeared yet
    for idx in prior_order:
        if len(selected) >= max_actions:
            break
        lk = _order_key(int(idx))[:1]
        if lk and lk not in covered_leads:
            _add(int(idx))

    covered_slots = {slot for idx in selected for slot in _order_key(idx)}
    for idx in prior_order:
        if len(selected) >= max_actions:
            break
        order = _order_key(int(idx))
        if set(order) - covered_slots:
            _add(int(idx))
            covered_slots.update(order)

    for idx in prior_order:
        if len(selected) >= max_actions:
            break
        _add(int(idx))

    return np.asarray(selected, dtype=np.int64)


def validate_preview_anchor(slots: list[int]) -> tuple[int, ...]:
    """Check zero-based slots in a six-member singles team, ignoring lead order."""
    if (
        not isinstance(slots, list) or len(slots) != 3
        or any(type(i) is not int or not 0 <= i < 6 for i in slots)
        or len(set(slots)) != 3
    ):
        raise ValueError("Expected three distinct preview slots in [0, 5]")
    return tuple(sorted(slots))


def _include_preview_anchor(
    selected: np.ndarray, item: dict[str, Any]
) -> tuple[np.ndarray, bool]:
    """Offer the best valid order for a missing trio without changing the rollout budget."""
    slots = validate_preview_anchor(item["preview_anchor"])
    meta = item["action_meta"]
    matches = (meta[:, 0] == 4) & (np.sort(meta[:, 1:4], axis=1) == slots).all(axis=1)
    options = np.flatnonzero(matches & item["valid_mask"])
    if not len(options) or not len(selected):
        raise ValueError("No legal preview action for the requested trio")
    if matches[selected].any():
        return selected, False
    result = selected.copy()
    result[-1] = options[np.argmax(item["prior_probs"][options])]
    return result, True


def _preview_policy_uniforms(seeds: np.ndarray, seats: np.ndarray, decisions: np.ndarray) -> np.ndarray:
    """One uniform [0, 1) draw per (rollout seed, seat, decision), independent of batch order."""
    # SplitMix64 output permutation applied to the counter. A world with preview_crn
    # intentionally shares draws across alternative lineups, just as it shares engine seeds.
    counter = decisions * np.uint64(2) + seats.astype(np.uint64) + np.uint64(1)
    x = seeds + counter * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    x ^= x >> 31
    return (x >> 40).astype(np.float32) * np.float32(2.0**-24)


@torch.no_grad()
def _run_preview_rollouts_batched(
    rollouts: list[tuple[str, str, int, int, int]],
    *,
    side: list[str],
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_cls: Any,
    dex: Any,
    device: torch.device,
    temperature: float,
    turn_limit: int,
    n_env: int = 1536,

    profile: dict[str, float] | None = None,
) -> list[float]:
    """Run batched 3v3 rollouts in a persistent refilling Batch queue; return values in [-1, 1]."""
    m = len(rollouts)
    if m == 0:
        return []
    if len(side) != m:
        raise ValueError(f"side list length {len(side)} != rollouts length {m}")

    use_amp, amp_dtype = _amp_settings(device)
    inv_temp = 1.0 / max(1e-4, float(temperature))
    rollout_seeds = np.asarray([r[4] for r in rollouts], dtype=np.uint64)
    decision_counts = np.zeros((m, 2), dtype=np.uint64)

    n_slots = min(m, max(1, int(n_env)))
    cache_key = (id(batch_cls), id(dex))
    b = _PREVIEW_BATCH_CACHE.get(cache_key)
    reused_batch = False
    if b is not None and hasattr(b, "clear") and len(b) >= n_slots:
        b.clear()
        reused_batch = True
    else:
        b = batch_cls(dex, n_slots)
        if hasattr(b, "clear"):
            if len(_PREVIEW_BATCH_CACHE) >= 4:
                _PREVIEW_BATCH_CACHE.clear()
            _PREVIEW_BATCH_CACHE[cache_key] = b
    b.turn_limit = max(1, int(turn_limit))
    use_fast_pv = hasattr(b, "reset_many_with_preview")
    try:
        if profile is not None:
            _tr0 = time.perf_counter()
        if use_fast_pv:
            b.reset_many_with_preview(
                list(range(n_slots)),
                [rollouts[j][0] for j in range(n_slots)],
                [rollouts[j][1] for j in range(n_slots)],
                [rollouts[j][4] for j in range(n_slots)],
                [max(0, int(rollouts[j][2])) for j in range(n_slots)],
                [max(0, int(rollouts[j][3])) for j in range(n_slots)],
            )
        else:
            b.reset_many(
                list(range(n_slots)),
                [rollouts[j][0] for j in range(n_slots)],
                [rollouts[j][1] for j in range(n_slots)],
                [rollouts[j][4] for j in range(n_slots)],
            )
        if profile is not None:
            profile["pv_reset_s"] = profile.get("pv_reset_s", 0.0) + (time.perf_counter() - _tr0)

        slot_job = np.arange(n_slots)
        next_job = n_slots
        refused_masks: dict[tuple[int, int], np.ndarray] = {}
        active_slots = np.zeros(len(b), dtype=bool)
        active_slots[:n_slots] = True
        scores = [0.0] * m
        step_idx = 0
        obs_v = model_obs_version(model)

        while active_slots.any():
            if profile is not None:
                _to0 = time.perf_counter()
            raw_obs = observe_batch(b, use_fast_pv or (step_idx > 0), obs_v)
            n = int(raw_obs["n"])
            if n == 0:
                if profile is not None:
                    profile["pv_obs_s"] = profile.get("pv_obs_s", 0.0) + (time.perf_counter() - _to0)
                break
            unpacked = unpack_rich_obs(raw_obs, obs_v)
            if profile is not None:
                profile["pv_obs_s"] = profile.get("pv_obs_s", 0.0) + (time.perf_counter() - _to0)
            who = unpacked["who"]
            off = unpacked["offsets"]
            lens = (off[1:] - off[:-1]).astype(np.int64)
            pv_flags = unpacked["preview"] if "preview" in raw_obs else None

            if pv_flags is not None and bool((pv_flags == 1).all()):
                picks_list: list[int] = []
                for d in range(n):
                    ei, si = int(who[d, 0]), int(who[d, 1])
                    job = rollouts[slot_job[ei]]
                    pv_i = job[2] if si == 0 else job[3]
                    picks_list.append(max(0, min(int(lens[d]) - 1, int(pv_i))))
            else:
                picks_list = [0] * n
                eval_mask = np.ones(n, dtype=bool)
                if pv_flags is not None and bool((pv_flags == 1).any()):
                    for d_np in np.flatnonzero(pv_flags == 1):
                        d = int(d_np)
                        ei, si = int(who[d, 0]), int(who[d, 1])
                        rmask = refused_masks.get((ei, si))
                        job = rollouts[slot_job[ei]]
                        pv_i = job[2] if si == 0 else job[3]
                        pv_i = max(0, min(int(lens[d]) - 1, int(pv_i)))
                        if rmask is None or not rmask[pv_i]:
                            picks_list[d] = int(pv_i)
                            eval_mask[d] = False

                eval_idx = np.flatnonzero(eval_mask)
                if len(eval_idx) > 0:
                    if profile is not None:
                        _tg0 = time.perf_counter()
                    sub_n = len(eval_idx)
                    sub_lens = lens[eval_idx]
                    sub_total_rows = int(sub_lens.sum())
                    sub_max_k = int(sub_lens.max())
                    valid_t: torch.Tensor | None = None
                    if refused_masks:
                        valid_slices: list[np.ndarray] = []
                        has_any_refused = False
                        for d_np in eval_idx:
                            d = int(d_np)
                            rmask = refused_masks.get((int(who[d, 0]), int(who[d, 1])))
                            l_d = int(lens[d])
                            if rmask is not None and len(rmask) == l_d and (~rmask).any():
                                valid_slices.append(~rmask)
                                has_any_refused = True
                            else:
                                valid_slices.append(np.ones(l_d, dtype=bool))
                        if has_any_refused:
                            valid_t = _np_to_device(
                                np.concatenate(valid_slices, axis=0), torch.bool, device
                            )

                    sub_group_np = np.repeat(np.arange(sub_n, dtype=np.int64), sub_lens)
                    sub_prefix = np.zeros(sub_n, dtype=np.int64)
                    if sub_n > 1:
                        sub_prefix[1:] = np.cumsum(sub_lens[:-1])
                    sub_col_np = np.arange(sub_total_rows, dtype=np.int64) - np.repeat(sub_prefix, sub_lens)

                    if sub_n == n:
                        s_ids = unpacked["ids"]
                        s_mon = unpacked["mon_feat"]
                        s_glob = unpacked["global_feat"]
                        s_meta = unpacked["action_meta"]
                        s_calc = unpacked["action_calc"]
                    else:
                        row_dec = np.repeat(np.arange(n, dtype=np.int64), lens)
                        keep_rows = eval_mask[row_dec]
                        s_ids = unpacked["ids"][eval_idx]
                        s_mon = unpacked["mon_feat"][eval_idx]
                        s_glob = unpacked["global_feat"][eval_idx]
                        s_meta = unpacked["action_meta"][keep_rows]
                        s_calc = unpacked["action_calc"][keep_rows]

                    ids_t = _np_to_device(s_ids, torch.long, device)
                    mon_t = _np_to_device(s_mon, torch.float32, device)
                    glob_t = _np_to_device(s_glob, torch.float32, device)
                    meta_t = _np_to_device(s_meta, torch.long, device)
                    calc_t = _np_to_device(s_calc, torch.float32, device)
                    group_t = _np_to_device(sub_group_np, torch.long, device)
                    col_t = _np_to_device(sub_col_np, torch.long, device)
                    cand_len_t = _np_to_device(sub_lens, torch.long, device)

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        _, _, h_sp, mon_toks, own_act = model.encode_state(
                            ids_t, mon_t, glob_t, tables, need_value=False, need_aux=False
                        )
                        flat_logits = model.score_actions(
                            ids=ids_t,
                            mv_tab=tables[1],
                            h_sp=h_sp,
                            mon_tokens=mon_toks,
                            own_active=own_act,
                            action_meta=meta_t,
                            action_calc=calc_t,
                            group_idx=group_t,
                            cand_len=cand_len_t,
                        )

                    logits_pad = flat_logits.new_full((sub_n, sub_max_k), -1e9, dtype=torch.float32)
                    mask_pad = torch.zeros((sub_n, sub_max_k), dtype=torch.bool, device=device)
                    if valid_t is not None:
                        logits_pad[group_t, col_t] = flat_logits.float().masked_fill(~valid_t, -1e9)
                        mask_pad[group_t, col_t] = valid_t
                    else:
                        logits_pad[group_t, col_t] = flat_logits.float()
                        mask_pad[group_t, col_t] = True
                    any_v = mask_pad.any(dim=1, keepdim=True)
                    safe_m = torch.where(
                        any_v, mask_pad, F.one_hot(torch.zeros(sub_n, dtype=torch.long, device=device), sub_max_k).bool()
                    )
                    logits_pad = logits_pad.masked_fill(~safe_m, -1e9)
                    if temperature <= 1e-4:
                        sub_picks = torch.argmax(logits_pad, dim=-1).cpu().tolist()
                    else:
                        probs = F.softmax(logits_pad * inv_temp, dim=-1)
                        jobs = slot_job[who[eval_idx, 0]]
                        seats = who[eval_idx, 1]
                        uniforms = _preview_policy_uniforms(rollout_seeds[jobs], seats, decision_counts[jobs, seats])
                        decision_counts[jobs, seats] += 1
                        draws = _np_to_device(uniforms, torch.float32, device).unsqueeze(1)
                        cdf = probs.cumsum(dim=-1)
                        cdf = cdf / cdf[:, -1:]
                        sub_picks = (cdf <= draws).sum(dim=-1).cpu().tolist()
                    for pos_i, d_np in enumerate(eval_idx):
                        picks_list[int(d_np)] = int(sub_picks[pos_i])
                    if profile is not None:
                        profile["pv_gpu_s"] = profile.get("pv_gpu_s", 0.0) + (time.perf_counter() - _tg0)
                        profile["pv_gpu_states"] = profile.get("pv_gpu_states", 0.0) + float(sub_n)

            if profile is not None:
                _ts0 = time.perf_counter()
            step_flags = np.frombuffer(b.step(picks_list), dtype=np.uint8)
            for d in range(n):
                key = (int(who[d, 0]), int(who[d, 1]))
                if step_flags[d] & 1:
                    s0, s1 = int(off[d]), int(off[d + 1])
                    rmask = refused_masks.get(key)
                    if rmask is None or len(rmask) != (s1 - s0):
                        rmask = np.zeros(s1 - s0, dtype=bool)
                    rmask[int(picks_list[d])] = True
                    refused_masks[key] = rmask
                else:
                    refused_masks.pop(key, None)

            dones = np.frombuffer(b.dones(), dtype=np.uint8)
            done_envs = np.flatnonzero((dones != 0) & active_slots)
            if profile is not None:
                profile["pv_step_s"] = profile.get("pv_step_s", 0.0) + (time.perf_counter() - _ts0)
            if len(done_envs) > 0:
                refill_slots: list[int] = []
                refill_t1: list[str] = []
                refill_t2: list[str] = []
                refill_seeds: list[int] = []
                refill_p1: list[int] = []
                refill_p2: list[int] = []
                for env_i_np in done_envs:
                    env_i = int(env_i_np)
                    j = slot_job[env_i]
                    if j >= 0:
                        w_str = b.winner(env_i)
                        my_s = side[j]
                        opp_s = "p2" if my_s == "p1" else "p1"
                        scores[j] = 1.0 if w_str == my_s else (-1.0 if w_str == opp_s else 0.0)
                    refused_masks.pop((env_i, 0), None)
                    refused_masks.pop((env_i, 1), None)
                    if next_job < m:
                        rj = rollouts[next_job]
                        slot_job[env_i] = next_job
                        refill_slots.append(env_i)
                        refill_t1.append(rj[0])
                        refill_t2.append(rj[1])
                        refill_seeds.append(rj[4])
                        refill_p1.append(max(0, int(rj[2])))
                        refill_p2.append(max(0, int(rj[3])))
                        next_job += 1
                    else:
                        active_slots[env_i] = False
                        slot_job[env_i] = -1
                if refill_slots:
                    if profile is not None:
                        _tr1 = time.perf_counter()
                    if use_fast_pv:
                        b.reset_many_with_preview(
                            refill_slots, refill_t1, refill_t2, refill_seeds, refill_p1, refill_p2
                        )
                    else:
                        b.reset_many(refill_slots, refill_t1, refill_t2, refill_seeds)
                    if profile is not None:
                        profile["pv_reset_s"] = profile.get("pv_reset_s", 0.0) + (time.perf_counter() - _tr1)
            step_idx += 1

        return scores
    except Exception:
        if reused_batch:
            _PREVIEW_BATCH_CACHE.pop(cache_key, None)
        raise


def _build_preview_opp_cands(
    world_opp_all: list[list[str]],
    world_opp_raw_p: list[np.ndarray | None],
    preview_max_opp: int,
) -> tuple[list[list[int]], list[np.ndarray]]:
    world_opp_indices: list[list[int]] = []
    world_opp_priors: list[np.ndarray] = []
    for w_i, all_och in enumerate(world_opp_all):
        k_o = len(all_och)
        if k_o == 0:
            world_opp_indices.append([0])
            world_opp_priors.append(np.ones(1, dtype=np.float32))
            continue
        w_p = world_opp_raw_p[w_i]
        if w_p is None:
            keep_n = min(k_o, max(1, int(preview_max_opp)))
            world_opp_indices.append(list(range(keep_n)))
            world_opp_priors.append(np.full(keep_n, 1.0 / keep_n, dtype=np.float32))
        else:
            sel = select_preview_candidates(
                np.ones(k_o, dtype=bool),
                w_p,
                all_och,
                max_actions=preview_max_opp,
            )
            sub_p = np.clip(w_p[sel].astype(np.float64), 0.0, None)
            s = float(sub_p.sum())
            norm_p = (
                (sub_p / s).astype(np.float32)
                if math.isfinite(s) and s > 0.0
                else np.full(len(sel), 1.0 / len(sel), dtype=np.float32)
            )
            world_opp_indices.append([int(x) for x in sel])
            world_opp_priors.append(norm_p)
    return world_opp_indices, world_opp_priors

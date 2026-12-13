"""Fixed production benchmark: Raw + Search-ON (piKL + B3) paired crossover + Val-120 Belief.

Evaluates a candidate ``PokeZeroNet`` checkpoint (Model A) against a baseline
checkpoint (Model B, or Model A Raw self-comparison) on held-out validation
teams using:
1. Raw policy evaluation (greedy & T=0.35) on Val-Full and Val-Legacy32.
2. Full-Sheet Opponent Belief accuracy (Preview vs Battle) on Val-120.
3. Paired crossover Search-ON matches (fair 1-ply piKL + B3 OpponentBeliefFilter
   + 3v3 Preview rollout search + Train-only OpponentSetCatalog) with paired
   t-stats, 95% Wilson CI, Legacy32/New88 breakdown, and Tactic Health metrics.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pokezero.belief_filter import FormatBeliefIndex, OpponentBeliefFilter
from pokezero.catalog import build_catalog, load_format_json
from pokezero.model import (
    PokeZeroNet,
    encode_tracker_battle_obs,
    load_checkpoint,
    model_obs_version,
    observe_batch,
    unpack_rich_obs,
)
from pokezero.search import (
    BeliefSampler,
    OpponentSetCatalog,
    SearchConfig,
    _softmax_masked,
    build_conditioned_foe_brought_weights,
    canonical_team_key,
    detect_foe_lead_idx,
    search_1ply_decisions_batch,
    search_preview_decisions_batch,
)
from pokezero.teams import FormatHelper, parse_packed_team, to_id
from pokezero.train import (
    TeamTargetEncoder,
    _configure_cuda_perf,
    _load_teams,
    _select_amp_dtype,
    compute_belief_loss,
    evaluate_agent,
    wilson_interval,
)


@torch.no_grad()
def evaluate_full_sheet_belief(
    *,
    model: PokeZeroNet,
    val_teams: list[str],
    format_data: dict[str, Any],
    dex: Any,
    device: torch.device,
    n_games: int = 240,
    seed: int = 8100,
) -> dict[str, Any]:
    """Measure Preview, Battle, and Overall Full-Sheet Belief accuracy on held-out Val teams."""
    if not model.config.use_belief_head:
        return {}
    import ninjask

    model.eval()
    obs_v = model_obs_version(model)
    tables = model.compute_entity_tables()
    target_encoder = TeamTargetEncoder(format_data)
    rng = np.random.default_rng(seed)

    active_n = min(64, max(2, int(n_games)))
    b = ninjask.Batch(dex, active_n)
    b.turn_limit = 60

    slot_teams = [
        (val_teams[int(rng.integers(len(val_teams)))], val_teams[int(rng.integers(len(val_teams)))])
        for _ in range(active_n)
    ]
    b.reset_many(
        list(range(active_n)),
        [p[0] for p in slot_teams],
        [p[1] for p in slot_teams],
        [seed + 100 + i for i in range(active_n)],
    )
    games_started = active_n
    active_slots = np.ones(active_n, dtype=bool)
    refused: dict[tuple[int, int], np.ndarray] = {}

    sums = {st: collections.defaultdict(float) for st in ("preview", "battle", "overall")}
    cnts = {st: 0 for st in ("preview", "battle", "overall")}

    ticks = 0
    while active_slots.any() and ticks < max(400, n_games * 80):
        ticks += 1
        raw_obs = observe_batch(b, False, obs_v)
        n = int(raw_obs["n"])
        if n == 0:
            break
        unp = unpack_rich_obs(raw_obs, obs_v)
        who = unp["who"]
        off = unp["offsets"]
        picks = np.array([int(rng.integers(max(1, int(off[d + 1] - off[d])))) for d in range(n)], dtype=np.int64)

        eval_idx = [d for d in range(n) if int(unp["preview"][d]) == 1 or ((ticks + d) % 4 == 0)]
        if eval_idx:
            e_arr = np.asarray(eval_idx, dtype=np.int64)
            ids_t = torch.as_tensor(unp["ids"][e_arr], dtype=torch.long, device=device)
            mf_t = torch.as_tensor(unp["mon_feat"][e_arr], dtype=torch.float32, device=device)
            gf_t = torch.as_tensor(unp["global_feat"][e_arr], dtype=torch.float32, device=device)
            _, _, _, mtok, _ = model.encode_state(ids_t, mf_t, gf_t, tables, need_value=False, need_aux=False)
            b_out = model.predict_opponent_belief(mtok, tables)
            if b_out is not None:
                f_its, f_abs, f_mvs = [], [], []
                for d in eval_idx:
                    ei, si = int(who[d, 0]), int(who[d, 1])
                    fi, fa, fm = target_encoder.extract_foe_targets(unp["ids"][d], slot_teams[ei][1 - si])
                    f_its.append(fi)
                    f_abs.append(fa)
                    f_mvs.append(fm)
                mb_full = {
                    "ids": ids_t,
                    "foe_item": torch.as_tensor(np.stack(f_its), dtype=torch.long, device=device),
                    "foe_ability": torch.as_tensor(np.stack(f_abs), dtype=torch.long, device=device),
                    "foe_moves": torch.as_tensor(np.stack(f_mvs), dtype=torch.long, device=device),
                }
                pv_mask = unp["preview"][e_arr] == 1
                for st_name, mask_np in (
                    ("preview", pv_mask),
                    ("battle", ~pv_mask),
                    ("overall", np.ones(len(eval_idx), dtype=bool)),
                ):
                    sub_pos = np.flatnonzero(mask_np)
                    if len(sub_pos) == 0:
                        continue
                    pos_t = torch.as_tensor(sub_pos, dtype=torch.long, device=device)
                    sub_bout = (b_out[0][pos_t], b_out[1][pos_t], b_out[2][pos_t])
                    sub_mb = {k: v[pos_t] for k, v in mb_full.items()}
                    _, bm = compute_belief_loss(sub_bout, sub_mb, label_smoothing=0.0)
                    sz = len(sub_pos)
                    for k, v in bm.items():
                        sums[st_name][k] += float(v) * sz
                    cnts[st_name] += sz

        flags = np.frombuffer(b.step(picks.tolist()), dtype=np.uint8)
        for d in range(n):
            key = (int(who[d, 0]), int(who[d, 1]))
            if flags[d] & 1:
                k_d = int(off[d + 1] - off[d])
                rm = refused.get(key)
                if rm is None or len(rm) != k_d:
                    rm = np.zeros(k_d, dtype=bool)
                rm[int(picks[d])] = True
                refused[key] = rm
            else:
                refused.pop(key, None)

        dones = np.frombuffer(b.dones(), dtype=np.uint8)
        done_envs = np.flatnonzero((dones != 0) & active_slots)
        if len(done_envs) > 0:
            to_reset = []
            for ei_np in done_envs:
                ei = int(ei_np)
                refused.pop((ei, 0), None)
                refused.pop((ei, 1), None)
                if games_started < n_games:
                    slot_teams[ei] = (
                        val_teams[int(rng.integers(len(val_teams)))],
                        val_teams[int(rng.integers(len(val_teams)))],
                    )
                    to_reset.append(ei)
                    games_started += 1
                else:
                    active_slots[ei] = False
            if to_reset:
                b.reset_many(
                    to_reset,
                    [slot_teams[ei][0] for ei in to_reset],
                    [slot_teams[ei][1] for ei in to_reset],
                    [seed + 50000 + games_started + j for j, _ in enumerate(to_reset)],
                )

    out: dict[str, Any] = {}
    for st_name in ("preview", "battle", "overall"):
        if cnts[st_name] > 0:
            out[st_name] = {k: round(v / cnts[st_name], 4) for k, v in sums[st_name].items()}
            out[st_name]["samples"] = cnts[st_name]
    return out


def _team_has_move(packed: str, move_id: str, helper: FormatHelper) -> bool:
    for mon in parse_packed_team(packed):
        for mv in mon.moves:
            if helper.resolve_move(mv) == move_id:
                return True
    return False


@torch.no_grad()
def evaluate_tactic_health_raw(
    *,
    model: PokeZeroNet,
    val_teams: list[str],
    format_data: dict[str, Any],
    dex: Any,
    device: torch.device,
    n_games: int = 48,
    seed: int = 7777,
    smoke: bool = False,
) -> dict[str, Any]:
    """Measure dedicated raw prior prob & deploy rate on holder teams for key tactics."""
    import ninjask

    helper = FormatHelper(format_data)
    cat = build_catalog(format_data)
    mv_ids = list(cat["move_ids"])
    tracked = ("stealthrock", "trickroom", "toxicspikes", "protect", "recover")
    tracked_teams: dict[str, list[str]] = {mv: [] for mv in tracked}
    for pk in val_teams:
        mvs = {helper.resolve_move(m) for mon in parse_packed_team(pk) for m in mon.moves}
        for mv in tracked:
            if mv in mvs:
                tracked_teams[mv].append(pk)

    model.eval()
    obs_v = model_obs_version(model)
    tables = model.compute_entity_tables()
    use_amp, amp_dtype = _select_amp_dtype(device)
    rng = np.random.default_rng(seed)

    res: dict[str, Any] = {}
    for mv in tracked:
        holders = tracked_teams[mv]
        if not holders:
            continue
        target_games = min(8, len(holders) * 2) if smoke else min(32, max(12, min(n_games, len(holders) * 4)))
        active_n = max(2, target_games)
        b = ninjask.Batch(dex, active_n)
        b.turn_limit = 50
        p1s = [holders[i % len(holders)] for i in range(active_n)]
        p2s = [val_teams[int(rng.integers(len(val_teams)))] for _ in range(active_n)]
        b.reset_many(list(range(active_n)), p1s, p2s, [seed + 100 + i for i in range(active_n)])
        active_slots = np.ones(active_n, dtype=bool)
        refused: dict[tuple[int, int], np.ndarray] = {}

        prior_sum = 0.0
        can_use_decisions = 0
        seen_can: set[int] = set()
        seen_used: set[int] = set()
        ticks = 0
        while active_slots.any() and ticks < 120:
            ticks += 1
            raw_obs = observe_batch(b, True, obs_v)
            n = int(raw_obs["n"])
            if n == 0:
                break
            unp = unpack_rich_obs(raw_obs, obs_v)
            who = unp["who"]
            off = unp["offsets"]
            lens = (off[1:] - off[:-1]).astype(np.int64)
            ids_t = torch.as_tensor(np.array(unp["ids"], copy=True), dtype=torch.long, device=device)
            mf_t = torch.as_tensor(np.array(unp["mon_feat"], copy=True), dtype=torch.float32, device=device)
            gf_t = torch.as_tensor(np.array(unp["global_feat"], copy=True), dtype=torch.float32, device=device)
            am_t = torch.as_tensor(np.array(unp["action_meta"], copy=True), dtype=torch.long, device=device)
            ac_t = torch.as_tensor(np.array(unp["action_calc"], copy=True), dtype=torch.float32, device=device)
            g_t = torch.as_tensor(np.repeat(np.arange(n, dtype=np.int64), lens), dtype=torch.long, device=device)
            cl_t = torch.as_tensor(lens, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, _, h_sp, mtok, oact = model.encode_state(
                    ids_t, mf_t, gf_t, tables, need_value=False, need_aux=False
                )
                fl_t = model.score_actions(ids_t, tables[1], h_sp, mtok, oact, am_t, ac_t, g_t, cl_t)
            fl = fl_t.float().cpu().numpy()

            picks = np.zeros(n, dtype=np.int64)
            for d in range(n):
                ei, si = int(who[d, 0]), int(who[d, 1])
                s0, s1 = int(off[d]), int(off[d + 1])
                kd = s1 - s0
                rm = refused.get((ei, si))
                valid = ~rm if (rm is not None and len(rm) == kd and (~rm).any()) else np.ones(kd, dtype=bool)
                p = _softmax_masked(fl[s0:s1], valid, temp=1.0)
                picks[d] = int(np.argmax(np.where(valid, p, -1.0)))
                if si == 0 and int(unp["preview"][d]) == 0:
                    am_d = unp["action_meta"][s0:s1]
                    for ci in range(kd):
                        if int(am_d[ci, 0]) == 1 and 0 <= int(am_d[ci, 3]) < 4 and valid[ci]:
                            mid_c = int(unp["ids"][d, int(am_d[ci, 1]), 3 + int(am_d[ci, 3])])
                            if 0 < mid_c < len(mv_ids) and to_id(mv_ids[mid_c]) == mv:
                                can_use_decisions += 1
                                seen_can.add(ei)
                                prior_sum += float(p[ci])
                                if picks[d] == ci:
                                    seen_used.add(ei)
                                break

            flags = np.frombuffer(b.step(picks.tolist()), dtype=np.uint8)
            for d in range(n):
                key = (int(who[d, 0]), int(who[d, 1]))
                if flags[d] & 1:
                    kd = int(off[d + 1] - off[d])
                    rm = refused.get(key)
                    if rm is None or len(rm) != kd:
                        rm = np.zeros(kd, dtype=bool)
                    rm[int(picks[d])] = True
                    refused[key] = rm
                else:
                    refused.pop(key, None)
            dones = np.frombuffer(b.dones(), dtype=np.uint8)
            active_slots &= dones == 0

        res[mv] = {
            "holder_teams": len(holders),
            "can_use_games": len(seen_can),
            "can_use_decisions": can_use_decisions,
            "mean_raw_prob": round(prior_sum / max(1, can_use_decisions), 4),
            "deploy_rate_games": round(len(seen_used) / max(1, len(seen_can)), 4),
        }
    return res


def _build_pair_specs(
    val_teams: list[str],
    n_pairs: int,
    legacy_val_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n_leg = min(max(0, int(legacy_val_count)), len(val_teams))
    n_new = max(0, len(val_teams) - n_leg)
    n_leg_pairs = min(n_pairs // 3, n_pairs) if (n_leg >= 2 and n_new >= 1) else (n_pairs if n_new == 0 else 0)
    n_new_pairs = n_pairs - n_leg_pairs

    pair_specs: list[dict[str, Any]] = []
    for _ in range(n_leg_pairs):
        i1 = int(rng.integers(n_leg))
        i2 = int(rng.integers(n_leg))
        pair_specs.append(
            {
                "pair_id": len(pair_specs),
                "bucket": "legacy32",
                "t1": val_teams[i1],
                "t2": val_teams[i2],
                "seed": seed + 1000 + len(pair_specs),
            }
        )
    for _ in range(n_new_pairs):
        i1 = n_leg + int(rng.integers(max(1, n_new)))
        i2 = int(rng.integers(len(val_teams)))
        pair_specs.append(
            {
                "pair_id": len(pair_specs),
                "bucket": "new88",
                "t1": val_teams[i1],
                "t2": val_teams[i2],
                "seed": seed + 1000 + len(pair_specs),
            }
        )
    return pair_specs


def _summarize_crossover_results(
    pair_scores: dict[int, list[float]],
    pair_buckets: dict[int, str],
    m_stats: dict[str, dict[str, Any]],
    *,
    raw_self_baseline: bool,
    wall_s: float,
    workers: int = 1,
) -> dict[str, Any]:
    def _paired_summary(deltas: list[float], scores_list: list[list[float]]) -> dict[str, Any]:
        if not deltas:
            return {"pairs": 0}
        arr = np.asarray(deltas, dtype=np.float64)
        n_p = len(arr)
        wr = float((arr + 1.0).mean() * 0.5)
        lo, hi = wilson_interval(wr * (2 * n_p), 2 * n_p)
        mean_d = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(n_p)) if n_p > 1 else 0.0
        t_st = mean_d / se if se > 1e-12 else 0.0
        leg0_wr = float(np.mean([sc[0] for sc in scores_list]))
        leg1_wr = float(np.mean([sc[1] for sc in scores_list]))
        return {
            "pairs": n_p,
            "games": 2 * n_p,
            "a_win_rate": round(wr, 4),
            "leg0_a_as_p1_wr": round(leg0_wr, 4),
            "leg1_a_as_p2_wr": round(leg1_wr, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "paired_delta": round(mean_d, 4),
            "paired_se": round(se, 4),
            "paired_t": round(t_st, 2),
            "pair_2_0": int((arr == 1.0).sum()),
            "pair_split": int((np.abs(arr) < 0.75).sum()),
            "pair_0_2": int((arr == -1.0).sum()),
        }

    all_deltas = []
    all_scores: list[list[float]] = []
    leg_deltas = []
    leg_scores: list[list[float]] = []
    new_deltas = []
    new_scores: list[list[float]] = []
    for pid in sorted(pair_scores.keys()):
        scores = pair_scores[pid]
        if len(scores) != 2:
            continue
        delta = (scores[0] + scores[1]) - 1.0
        all_deltas.append(delta)
        all_scores.append(scores)
        if pair_buckets[pid] == "legacy32":
            leg_deltas.append(delta)
            leg_scores.append(scores)
        else:
            new_deltas.append(delta)
            new_scores.append(scores)

    def _health(st: dict[str, Any]) -> dict[str, Any]:
        g = max(1, st["games"])
        bd = max(1, st["bt_decs"])
        fs_s = int(st.get("fs_searched", 0))
        tot_bt_s = int(st["bt_searched"]) + fs_s
        return {
            "games": st["games"],
            "win_rate": round(st["wins"] / g, 4),
            "avg_turns": round(st["turns_sum"] / g, 2),
            "switch_rate": round(st["bt_switch"] / bd, 4),
            "status_rate": round(st["bt_status"] / bd, 4),
            "pv_override_rate": round(st["pv_overrides"] / max(1, st["pv_searched"]), 4),
            "bt_override_rate": round(st["bt_overrides"] / max(1, st["bt_searched"]), 4),
            "fs_decs": int(st.get("fs_decs", 0)),
            "fs_searched": fs_s,
            "fs_override_rate": round(int(st.get("fs_overrides", 0)) / max(1, fs_s), 4),
            "ply2_triggered": int(st.get("ply2_triggered", 0)),
            "ply2_trigger_rate": round(int(st.get("ply2_triggered", 0)) / max(1, tot_bt_s), 4),
            "ply3_triggered": int(st.get("ply3_triggered", 0)),
            "ply3_trigger_rate": round(int(st.get("ply3_triggered", 0)) / max(1, tot_bt_s), 4),
            "sr_deploy": round(st["sr_used_games"] / max(1, st["sr_can_games"]), 4),
            "sr_can_games": st["sr_can_games"],
            "tr_deploy": round(st["tr_used_games"] / max(1, st["tr_can_games"]), 4),
            "tr_can_games": st["tr_can_games"],
            "tspikes_deploy": round(st["tsp_used_games"] / max(1, st["tsp_can_games"]), 4),
        }

    return {
        "raw_self_baseline": raw_self_baseline,
        "workers": int(workers),
        "wall_s": round(wall_s, 2),
        "overall": _paired_summary(all_deltas, all_scores),
        "legacy32": _paired_summary(leg_deltas, leg_scores),
        "new88": _paired_summary(new_deltas, new_scores),
        "health_a": _health(m_stats["A"]),
        "health_b": _health(m_stats["B"]),
    }


@torch.no_grad()
def _run_crossover_pairs(
    *,
    pair_specs: list[dict[str, Any]],
    model_a: PokeZeroNet,
    model_b: PokeZeroNet | None,
    tables_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tables_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    obs_v_a: int,
    obs_v_b: int,
    cfg_a: SearchConfig,
    cfg_b: SearchConfig,
    catalog: dict[str, Any],
    belief_sampler: BeliefSampler,
    fmt_belief_idx: FormatBeliefIndex | None,
    dex: Any,
    device: torch.device,
    wave_games: int = 48,
    turn_limit: int = 120,
    play_temp: float = 0.0,
    seed: int = 9200,
    log_progress: bool = True,
    preview_trace: list[dict[str, Any]] | None = None,
    opponent_preview_trace: list[dict[str, Any]] | None = None,
    paired_search_rng: bool = False,
    keep_team_with_model: bool = False,
    game_trace: list[dict[str, Any]] | None = None,
) -> tuple[dict[int, list[float]], dict[int, str], dict[str, dict[str, Any]]]:
    import ninjask

    t0 = time.perf_counter()
    use_amp, amp_dtype = _select_amp_dtype(device)
    b_model = model_a if model_b is None else model_b
    mv_ids = list(catalog["move_ids"])
    rng = np.random.default_rng(seed)

    # Expand each pair into 2 crossover games (leg=0: A=p1,B=p2; leg=1: A=p2,B=p1)
    games_sched: list[dict[str, Any]] = []
    preview_anchors = {}
    for ps in pair_specs:
        if "preview_anchor" in ps:
            if not keep_team_with_model or ps["bucket"] != "screen":
                raise ValueError("Preview anchors are only for candidate screening")
            preview_anchors[ps["pair_id"]] = ps["preview_anchor"]
        games_sched.append(
            {
                "pair_id": ps["pair_id"],
                "bucket": ps["bucket"],
                "leg": 0,
                "p1_team": ps["t1"],
                "p2_team": ps["t2"],
                "side_models": {"p1": "A", "p2": "B"},
                "seed": ps["seed"],
            }
        )
        games_sched.append(
            {
                "pair_id": ps["pair_id"],
                "bucket": ps["bucket"],
                "leg": 1,
                "p1_team": ps["t2"] if keep_team_with_model else ps["t1"],
                "p2_team": ps["t1"] if keep_team_with_model else ps["t2"],
                "side_models": {"p1": "B", "p2": "A"},
                "seed": ps["seed"],
            }
        )

    pair_scores: dict[int, list[float]] = collections.defaultdict(list)
    pair_buckets: dict[int, str] = {ps["pair_id"]: ps["bucket"] for ps in pair_specs}
    m_stats: dict[str, dict[str, Any]] = {
        tag: {
            "games": 0,
            "wins": 0.0,
            "draws": 0,
            "turns_sum": 0,
            "bt_decs": 0,
            "bt_status": 0,
            "bt_switch": 0,
            "bt_searched": 0,
            "bt_overrides": 0,
            "fs_decs": 0,
            "fs_searched": 0,
            "fs_overrides": 0,
            "ply2_triggered": 0,
            "ply3_triggered": 0,
            "pv_searched": 0,
            "pv_overrides": 0,
            "sr_can_games": 0,
            "sr_used_games": 0,
            "tr_can_games": 0,
            "tr_used_games": 0,
            "tsp_can_games": 0,
            "tsp_used_games": 0,
        }
        for tag in ("A", "B")
    }

    for ws in range(0, len(games_sched), max(2, int(wave_games))):
        wave_items = games_sched[ws : ws + max(2, int(wave_games))]
        wave_games_st: list[dict[str, Any]] = []
        for gs in wave_items:
            b = ninjask.Battle(dex, gs["p1_team"], gs["p2_team"], gs["seed"])
            b.set_logging(True)
            wave_games_st.append(
                {
                    "spec": gs,
                    "b": b,
                    "trackers": {"p1": ninjask.Tracker(dex, "p1"), "p2": ninjask.Tracker(dex, "p2")},
                    "search_rng": {
                        side: np.random.default_rng([seed, gs["seed"], seat]) if paired_search_rng else None
                        for seat, side in enumerate(("p1", "p2"))
                    },
                    "opp_pub": {"p1": ninjask.Tracker(dex, "p2"), "p2": ninjask.Tracker(dex, "p1")},
                    "seen": {"p1": 0, "p2": 0},
                    "spec_cur": {"p1": 0, "p2": 0},
                    "filters": (
                        {
                            s: OpponentBeliefFilter(
                                side=s,
                                dex=dex,
                                format_index=fmt_belief_idx,
                                own_packed_team=(gs["p1_team"] if s == "p1" else gs["p2_team"]),
                            )
                            for s in ("p1", "p2")
                        }
                        if fmt_belief_idx is not None
                        else {}
                    ),
                    "refused": {"p1": None, "p2": None},
                    "attempts": {"p1": 0, "p2": 0},
                    "tac_seen_can": {"p1": set(), "p2": set()},
                    "tac_seen_used": {"p1": set(), "p2": set()},
                    "opp_preview_orders": {"p1": None, "p2": None},
                    "foe_lead_idx": {"p1": None, "p2": None},
                    "opp_canon_key": {
                        "p1": canonical_team_key(gs["p2_team"]),
                        "p2": canonical_team_key(gs["p1_team"]),
                    },
                    "active": True,
                }
            )

        while True:
            pending_by_tag: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
            for g in wave_games_st:
                if not g["active"]:
                    continue
                b = g["b"]
                if b.ended or b.turn >= turn_limit:
                    g["active"] = False
                    continue
                any_need = False
                for side in ("p1", "p2"):
                    if not b.needs_choice(side):
                        continue
                    tag = g["spec"]["side_models"][side]
                    m_obj = model_a if tag == "A" else b_model
                    obs_v = obs_v_a if tag == "A" else obs_v_b
                    cfg_s = cfg_a if tag == "A" else cfg_b

                    spec_lines = b.log("spectator", g["spec_cur"][side])
                    g["spec_cur"][side] = b.log_len()
                    if spec_lines:
                        g["opp_pub"][side].feed(spec_lines)

                    lines = b.log(side, g["seen"][side])
                    g["seen"][side] = b.log_len()
                    if lines:
                        flt = g["filters"].get(side)
                        if flt is not None and cfg_s.ply > 0:
                            flt.observe_lines(g["trackers"][side], lines)
                        else:
                            g["trackers"][side].feed(lines)
                    g["trackers"][side].feed_battle(b)

                    req = json.loads(b.request(side) or "{}")
                    is_pv = bool(req.get("teamPreview"))
                    is_fs = bool(req.get("forceSwitch"))
                    legal = b.legal_choices(side)
                    k = len(legal)
                    if k == 0:
                        continue
                    any_need = True
                    ids, mf, gf, am, ac = encode_tracker_battle_obs(
                        g["trackers"][side], b, is_pv, is_fs, obs_v, include_calc=True
                    )
                    valid = np.ones(k, dtype=bool)
                    rm = g["refused"][side]
                    if rm is not None and len(rm) == k and (~rm).any():
                        valid = ~rm
                    pending_by_tag[tag].append(
                        {
                            "game": g,
                            "side": side,
                            "tag": tag,
                            "model": m_obj,
                            "cfg": cfg_s,
                            "own_team": g["spec"]["p1_team"] if side == "p1" else g["spec"]["p2_team"],
                            "is_pv": is_pv,
                            "is_fs": is_fs,
                            "legal": legal,
                            "k": k,
                            "ids": ids,
                            "mf": mf,
                            "gf": gf,
                            "am": am,
                            "ac": ac,
                            "valid": valid,
                            "belief_logits_np": None,
                        }
                    )
                if not any_need:
                    g["active"] = False

            if not pending_by_tag["A"] and not pending_by_tag["B"]:
                break

            for tag in ("A", "B"):
                decs = pending_by_tag[tag]
                if not decs:
                    continue
                m_obj = model_a if tag == "A" else b_model
                tables = tables_a if tag == "A" else tables_b
                cfg_s = cfg_a if tag == "A" else cfg_b

                lens_np = np.asarray([d["k"] for d in decs], dtype=np.int64)
                ids_t = torch.as_tensor(np.stack([d["ids"] for d in decs]), dtype=torch.long, device=device)
                mf_t = torch.as_tensor(np.stack([d["mf"] for d in decs]), dtype=torch.float32, device=device)
                gf_t = torch.as_tensor(np.stack([d["gf"] for d in decs]), dtype=torch.float32, device=device)
                am_t = torch.as_tensor(np.concatenate([d["am"] for d in decs]), dtype=torch.long, device=device)
                ac_t = torch.as_tensor(np.concatenate([d["ac"] for d in decs]), dtype=torch.float32, device=device)
                g_t = torch.as_tensor(np.repeat(np.arange(len(decs), dtype=np.int64), lens_np), dtype=torch.long, device=device)
                cl_t = torch.as_tensor(lens_np, dtype=torch.long, device=device)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    val_t, _, h_sp, mtok, oact = m_obj.encode_state(
                        ids_t, mf_t, gf_t, tables, need_value=True, need_aux=False
                    )
                    logits_t = m_obj.score_actions(
                        ids=ids_t, mv_tab=tables[1], h_sp=h_sp, mon_tokens=mtok, own_active=oact,
                        action_meta=am_t, action_calc=ac_t, group_idx=g_t, cand_len=cl_t,
                    )
                flat_np = logits_t.float().cpu().numpy()
                vals_np = val_t.float().cpu().numpy()

                pv_idx, bt_idx, bel_need = [], [], []
                off = 0
                for di, d in enumerate(decs):
                    kd = d["k"]
                    wl = flat_np[off : off + kd]
                    off += kd
                    p_t1 = _softmax_masked(wl, d["valid"], temp=1.0)
                    d["wl"] = wl
                    d["prior_p"] = p_t1
                    d["prior_val"] = float(vals_np[di])
                    d["prior_top1"] = int(np.argmax(np.where(d["valid"], p_t1, -1.0)))
                    should_s = (
                        cfg_s.ply > 0
                        and ((not d["is_pv"]) or cfg_s.preview_search)
                        and ((not d["is_fs"]) or cfg_s.search_force_switch)
                        and int(d["valid"].sum()) > 1
                    )
                    if (not d["is_pv"]) and d["game"]["foe_lead_idx"][d["side"]] is None:
                        d["game"]["foe_lead_idx"][d["side"]] = detect_foe_lead_idx(
                            d["game"]["trackers"][d["side"]]
                        )
                    d["should_search"] = should_s
                    need_init = (
                        d["is_pv"]
                        and cfg_s.ply > 0
                        and (flt := d["game"]["filters"].get(d["side"])) is not None
                        and not flt.initialized
                    )
                    if should_s or need_init:
                        bel_need.append(di)
                    if should_s:
                        if d["is_pv"]:
                            pv_idx.append(di)
                        else:
                            bt_idx.append(di)

                if bel_need and cfg_s.use_belief and m_obj.config.use_belief_head:
                    s_t = torch.as_tensor(bel_need, dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        b_out = m_obj.predict_opponent_belief(mtok[s_t], tables)
                    if b_out is not None:
                        belief_arrays = tuple(x.float().cpu().numpy() for x in b_out)
                        for pb, di in enumerate(bel_need):
                            decs[di]["belief_logits_np"] = tuple(x[pb] for x in belief_arrays)

                for di in bel_need:
                    d = decs[di]
                    flt = d["game"]["filters"].get(d["side"])
                    if flt is not None and not flt.initialized:
                        flt.init_from_preview(d["ids"], d["belief_logits_np"], json.loads(d["game"]["trackers"][d["side"]].view()))

                s_res: dict[int, Any] = {}
                if pv_idx:
                    pv_items = [
                        {
                            "rng": decs[di]["game"]["search_rng"][decs[di]["side"]],
                            "tracker": decs[di]["game"]["trackers"][decs[di]["side"]],
                            "opp_public_tracker": decs[di]["game"]["opp_pub"][decs[di]["side"]],
                            "side": decs[di]["side"],
                            "legal_choices": decs[di]["legal"],
                            "valid_mask": decs[di]["valid"],
                            "prior_probs": decs[di]["prior_p"],
                            "prior_value": decs[di]["prior_val"],
                            "action_meta": decs[di]["am"],
                            "ids_row": decs[di]["ids"],
                            "mon_tokens": mtok[di : di + 1],
                            "belief_logits_np": decs[di]["belief_logits_np"],
                            "own_packed_team": decs[di]["own_team"],
                            "exclude_team_key": decs[di]["game"]["opp_canon_key"][decs[di]["side"]],
                        }
                        for di in pv_idx
                    ]
                    # The nominated team follows model A across both seats.
                    if preview_anchors and tag == "A":
                        for di, item in zip(pv_idx, pv_items, strict=True):
                            pid = decs[di]["game"]["spec"]["pair_id"]
                            if pid in preview_anchors:
                                item["preview_anchor"] = preview_anchors[pid]
                    pv_out = search_preview_decisions_batch(
                        pv_items, model=m_obj, tables=tables, device=device, cfg=cfg_s,
                        belief_sampler=belief_sampler, rng=rng, temperature=play_temp,
                        battle_cls=ninjask.Battle, batch_cls=ninjask.Batch, dex=dex,
                        rollout_n_env=(1536 if device.type == "cuda" else 512),
                    )
                    for di, r in zip(pv_idx, pv_out):
                        s_res[di] = r

                if bt_idx:
                    bt_items = []
                    for di in bt_idx:
                        d_item = decs[di]
                        d_game = d_item["game"]
                        d_side = d_item["side"]
                        d_cfg = d_item["cfg"]
                        brought_w = (
                            build_conditioned_foe_brought_weights(
                                d_game["opp_preview_orders"].get(d_side),
                                d_game["trackers"][d_side],
                                foe_lead_idx=d_game["foe_lead_idx"].get(d_side),
                                uniform_floor=float(d_cfg.foe_brought_uniform_floor),
                            )
                            if d_cfg.use_preview_brought_prior
                            else None
                        )
                        bt_items.append(
                            {
                                "rng": d_game["search_rng"][d_side],
                                "tracker": d_game["trackers"][d_side],
                                "opp_public_tracker": d_game["opp_pub"][d_side],
                                "side": d_side,
                                "legal_choices": d_item["legal"],
                                "valid_mask": d_item["valid"],
                                "prior_probs": d_item["prior_p"],
                                "prior_value": d_item["prior_val"],
                                "action_meta": d_item["am"],
                                "action_calc": d_item["ac"],
                                "ids_row": d_item["ids"],
                                "mon_tokens": mtok[di : di + 1],
                                "belief_logits_np": d_item["belief_logits_np"],
                                "own_packed_team": d_item["own_team"],
                                "exclude_team_key": d_game["opp_canon_key"][d_side],
                                "belief_filter": d_game["filters"].get(d_side),
                                "foe_brought_weights": brought_w,
                                "is_force_switch": d_item["is_fs"],
                            }
                        )
                    bt_out = search_1ply_decisions_batch(
                        bt_items, model=m_obj, tables=tables, device=device, cfg=cfg_s,
                        belief_sampler=belief_sampler, rng=rng, temperature=play_temp,
                        battle_cls=ninjask.Battle, dex=dex,
                    )
                    for di, r in zip(bt_idx, bt_out):
                        s_res[di] = r

                for di, d in enumerate(decs):
                    g = d["game"]
                    side = d["side"]
                    b = g["b"]
                    r = s_res.get(di)
                    chosen = r.chosen_idx if r is not None else d["prior_top1"]
                    try:
                        b.choose_index(side, chosen)
                    except ValueError:
                        rm = g["refused"][side]
                        if rm is None or len(rm) != d["k"]:
                            rm = np.zeros(d["k"], dtype=bool)
                        rm[chosen] = True
                        g["refused"][side] = rm
                        g["attempts"][side] += 1
                        if g["attempts"][side] >= 20:
                            g["active"] = False
                        continue

                    g["refused"][side] = None
                    g["attempts"][side] = 0
                    st = m_stats[tag]
                    if d["is_pv"]:
                        trace = preview_trace if tag == "A" else opponent_preview_trace
                        if trace is not None:
                            action = d["am"][chosen]
                            if int(action[0]) == 4:
                                trace.append({
                                    "pair_id": g["spec"]["pair_id"], "leg": g["spec"]["leg"],
                                    "slots": [int(v) for v in action[1:4]],
                                })
                                if tag == "A" and g["spec"]["pair_id"] in preview_anchors:
                                    if r is None or not r.used_search or r.anchor_added is None:
                                        raise RuntimeError("Missing candidate preview anchor result")
                                    trace[-1]["anchor_added"] = r.anchor_added
                        if r is not None and r.opp_preview_orders:
                            g["opp_preview_orders"][side] = r.opp_preview_orders
                        if r is not None and r.used_search:
                            st["pv_searched"] += 1
                            st["pv_overrides"] += int(r.overrode_prior)
                    elif d["is_fs"]:
                        st["fs_decs"] += 1
                        if r is not None and r.used_search:
                            st["fs_searched"] += 1
                            st["fs_overrides"] += int(r.overrode_prior)
                            st["ply2_triggered"] += int(getattr(r, "used_ply2", False))
                            st["ply3_triggered"] += int(getattr(r, "used_ply3", False))
                    else:
                        st["bt_decs"] += 1
                        kind_c = int(d["am"][chosen, 0])
                        if kind_c == 2:
                            st["bt_switch"] += 1
                        elif kind_c == 1 and int(d["ac"][chosen, 14]) > 0.5:
                            st["bt_status"] += 1
                        if r is not None and r.used_search:
                            st["bt_searched"] += 1
                            st["bt_overrides"] += int(r.overrode_prior)
                            st["ply2_triggered"] += int(getattr(r, "used_ply2", False))
                            st["ply3_triggered"] += int(getattr(r, "used_ply3", False))

                        # Check tactical availability & click for SR / TR / TSpikes
                        for ci in range(d["k"]):
                            if int(d["am"][ci, 0]) == 1 and 0 <= int(d["am"][ci, 3]) < 4:
                                mid_c = int(d["ids"][int(d["am"][ci, 1]), 3 + int(d["am"][ci, 3])])
                                if 0 < mid_c < len(mv_ids):
                                    m_str = to_id(mv_ids[mid_c])
                                    if m_str in ("stealthrock", "trickroom", "toxicspikes"):
                                        g["tac_seen_can"][side].add(m_str)
                                        if chosen == ci:
                                            g["tac_seen_used"][side].add(m_str)

        for g in wave_games_st:
            b = g["b"]
            w_side = b.winner_side
            sp = g["spec"]
            if game_trace is not None:
                game_trace.append({
                    "pair_id": sp["pair_id"], "leg": sp["leg"], "seed": sp["seed"],
                    "winner_side": w_side, "turns": int(b.turn), "completed": bool(b.ended),
                })
            for side in ("p1", "p2"):
                tag = sp["side_models"][side]
                st = m_stats[tag]
                st["games"] += 1
                st["turns_sum"] += int(b.turn)
                if w_side is None:
                    st["draws"] += 1
                    st["wins"] += 0.5
                    s_val = 0.5
                elif w_side == side:
                    st["wins"] += 1.0
                    s_val = 1.0
                else:
                    s_val = 0.0
                if tag == "A":
                    pair_scores[sp["pair_id"]].append(s_val)

                for mv_tag, ck, uk in (
                    ("stealthrock", "sr_can_games", "sr_used_games"),
                    ("trickroom", "tr_can_games", "tr_used_games"),
                    ("toxicspikes", "tsp_can_games", "tsp_used_games"),
                ):
                    if mv_tag in g["tac_seen_can"][side]:
                        st[ck] += 1
                        if mv_tag in g["tac_seen_used"][side]:
                            st[uk] += 1

        if log_progress:
            done_g = int(m_stats["A"]["games"])
            print(
                json.dumps(
                    {
                        "eval_search_games": done_g,
                        "worker_pid": os.getpid(),
                        "total_games": len(games_sched),
                        "a_wr_so_far": round(m_stats["A"]["wins"] / max(1, done_g), 4),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                ),
                flush=True,
            )

    return dict(pair_scores), pair_buckets, m_stats


@torch.no_grad()
def evaluate_search_paired_crossover(
    *,
    model_a: PokeZeroNet,
    model_b: PokeZeroNet | None,
    val_teams: list[str],
    train_teams: list[str],
    format_data: dict[str, Any],
    dex: Any,
    device: torch.device,
    search_cfg: SearchConfig,
    search_cfg_b: SearchConfig | None = None,
    use_set_catalog: bool = True,
    pair_specs: list[dict[str, Any]] | None = None,
    n_pairs: int = 60,
    legacy_val_count: int = 32,
    wave_games: int = 48,
    turn_limit: int = 120,
    play_temp: float = 0.0,
    seed: int = 9200,
) -> dict[str, Any]:
    """Run strict paired crossover Search-ON H2H evaluation (``piKL + B3`` + 3v3 Preview).

    If ``model_b`` is ``None``, compares ``model_a + Search`` against ``model_a + Raw``
    (``ply=0``) so single-model runs directly verify Search lift.
    """
    t0 = time.perf_counter()
    model_a.eval()
    tables_a = model_a.compute_entity_tables()
    obs_v_a = model_obs_version(model_a)

    raw_self_baseline = model_b is None
    b_model = model_a if model_b is None else model_b
    b_model.eval()
    tables_b = tables_a if raw_self_baseline else b_model.compute_entity_tables()
    obs_v_b = model_obs_version(b_model)

    cfg_a = search_cfg
    if raw_self_baseline:
        cfg_b = dataclasses.replace(search_cfg, ply=0, preview_search=False)
    else:
        cfg_b = search_cfg_b if search_cfg_b is not None else search_cfg

    catalog = build_catalog(format_data)
    set_catalog = (
        OpponentSetCatalog.from_team_pools(
            catalog, format_data, human_teams=train_teams, ai_teams=(), human_weight=1.0, ai_weight=0.0
        )
        if (use_set_catalog and train_teams)
        else None
    )
    belief_sampler = BeliefSampler(catalog=catalog, format_data=format_data, set_catalog=set_catalog)
    fmt_belief_idx = (
        FormatBeliefIndex(format_data, catalog)
        if (cfg_a.use_belief_filter or cfg_b.use_belief_filter)
        else None
    )
    if pair_specs is None:
        pair_specs = _build_pair_specs(val_teams, n_pairs, legacy_val_count, seed)

    pair_scores, pair_buckets, m_stats = _run_crossover_pairs(
        pair_specs=pair_specs,
        model_a=model_a,
        model_b=model_b,
        tables_a=tables_a,
        tables_b=tables_b,
        obs_v_a=obs_v_a,
        obs_v_b=obs_v_b,
        cfg_a=cfg_a,
        cfg_b=cfg_b,
        catalog=catalog,
        belief_sampler=belief_sampler,
        fmt_belief_idx=fmt_belief_idx,
        dex=dex,
        device=device,
        wave_games=wave_games,
        turn_limit=turn_limit,
        play_temp=play_temp,
        seed=seed,
        log_progress=True,
    )
    return _summarize_crossover_results(
        pair_scores,
        pair_buckets,
        m_stats,
        raw_self_baseline=raw_self_baseline,
        wall_s=time.perf_counter() - t0,
        workers=1,
    )


_EVAL_WORKER_CTX: dict[str, Any] = {}


def _eval_worker_init(cfg: dict[str, Any]) -> None:
    """Initialize one spawned evaluation worker process."""
    os.environ["RAYON_NUM_THREADS"] = str(max(1, int(cfg["rayon_threads"])))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    import ninjask

    device = torch.device(cfg["device_str"])
    _configure_cuda_perf(device)
    dex = ninjask.Dex.load(cfg["format_json"])
    format_data = load_format_json(cfg["format_json"])

    model_a, _ = load_checkpoint(
        cfg["model_a_path"],
        map_location=device,
        npz_path=cfg["embeddings_path"],
        source_npz_path=cfg.get("source_embeddings_path"),
    )
    model_a.to(device)
    model_a.eval()
    tables_a = model_a.compute_entity_tables()
    obs_v_a = model_obs_version(model_a)

    raw_self_baseline = cfg["model_b_path"] is None
    if raw_self_baseline:
        model_b = None
        tables_b = tables_a
        obs_v_b = obs_v_a
    elif cfg["model_b_path"] == cfg["model_a_path"]:
        model_b = model_a
        tables_b = tables_a
        obs_v_b = obs_v_a
    else:
        model_b, _ = load_checkpoint(
            cfg["model_b_path"],
            map_location=device,
            npz_path=cfg["embeddings_path"],
            source_npz_path=cfg.get("source_embeddings_path"),
        )
        model_b.to(device)
        model_b.eval()
        tables_b = model_b.compute_entity_tables()
        obs_v_b = model_obs_version(model_b)

    search_cfg: SearchConfig = cfg["search_cfg"]
    search_cfg_b: SearchConfig | None = cfg.get("search_cfg_b")
    cfg_a = search_cfg
    if raw_self_baseline:
        cfg_b = dataclasses.replace(search_cfg, ply=0, preview_search=False)
    else:
        cfg_b = search_cfg_b if search_cfg_b is not None else search_cfg

    catalog = build_catalog(format_data)
    train_teams = cfg["train_teams"]
    use_set_catalog = bool(cfg.get("use_set_catalog", True))
    set_catalog = (
        OpponentSetCatalog.from_team_pools(
            catalog, format_data, human_teams=train_teams, ai_teams=(), human_weight=1.0, ai_weight=0.0
        )
        if (use_set_catalog and train_teams)
        else None
    )
    belief_sampler = BeliefSampler(catalog=catalog, format_data=format_data, set_catalog=set_catalog)
    fmt_belief_idx = (
        FormatBeliefIndex(format_data, catalog)
        if (cfg_a.use_belief_filter or cfg_b.use_belief_filter)
        else None
    )

    _EVAL_WORKER_CTX.clear()
    _EVAL_WORKER_CTX.update(
        {
            "device": device,
            "dex": dex,
            "model_a": model_a,
            "model_b": model_b,
            "tables_a": tables_a,
            "tables_b": tables_b,
            "obs_v_a": obs_v_a,
            "obs_v_b": obs_v_b,
            "cfg_a": cfg_a,
            "cfg_b": cfg_b,
            "catalog": catalog,
            "belief_sampler": belief_sampler,
            "fmt_belief_idx": fmt_belief_idx,
            "wave_games": int(cfg["wave_games"]),
            "turn_limit": int(cfg["turn_limit"]),
            "play_temp": float(cfg["play_temp"]),
        }
    )


def _eval_worker_run_chunk(task: dict[str, Any]) -> dict[str, Any]:
    ctx = _EVAL_WORKER_CTX
    pair_scores, pair_buckets, m_stats = _run_crossover_pairs(
        pair_specs=task["pair_specs"],
        model_a=ctx["model_a"],
        model_b=ctx["model_b"],
        tables_a=ctx["tables_a"],
        tables_b=ctx["tables_b"],
        obs_v_a=ctx["obs_v_a"],
        obs_v_b=ctx["obs_v_b"],
        cfg_a=ctx["cfg_a"],
        cfg_b=ctx["cfg_b"],
        catalog=ctx["catalog"],
        belief_sampler=ctx["belief_sampler"],
        fmt_belief_idx=ctx["fmt_belief_idx"],
        dex=ctx["dex"],
        device=ctx["device"],
        wave_games=ctx["wave_games"],
        turn_limit=ctx["turn_limit"],
        play_temp=ctx["play_temp"],
        seed=int(task["seed"]),
        log_progress=False,
    )
    return {
        "pair_scores": pair_scores,
        "pair_buckets": pair_buckets,
        "m_stats": m_stats,
    }


def evaluate_search_paired_crossover_multiprocess(
    *,
    model_a_path: Path,
    model_b_path: Path | None,
    format_json_path: Path,
    embeddings_path: Path,
    source_embeddings_path: Path | None = None,
    val_teams: list[str],
    train_teams: list[str],
    device: torch.device,
    search_cfg: SearchConfig,
    search_cfg_b: SearchConfig | None = None,
    use_set_catalog: bool = True,
    pair_specs: list[dict[str, Any]] | None = None,
    n_pairs: int = 60,
    legacy_val_count: int = 32,
    wave_games: int = 48,
    turn_limit: int = 120,
    play_temp: float = 0.0,
    seed: int = 9200,
    n_workers: int = 2,
) -> dict[str, Any]:
    """Parallelize Search-ON paired crossover evaluation across spawned worker processes."""
    t0 = time.perf_counter()
    if pair_specs is None:
        pair_specs = _build_pair_specs(val_teams, n_pairs, legacy_val_count, seed)
    workers = max(1, min(int(n_workers), max(1, len(pair_specs))))
    target_chunks = max(workers, min(len(pair_specs), workers * 2))
    chunk_sz = max(1, math.ceil(len(pair_specs) / target_chunks))
    tasks = [
        {
            "pair_specs": pair_specs[s : s + chunk_sz],
            "seed": int(seed + ci * 10007),
        }
        for ci, s in enumerate(range(0, len(pair_specs), chunk_sz))
    ]

    rayon_threads = max(1, int(os.environ.get("SEARCH_WORKER_RAYON_THREADS") or ((os.cpu_count() or 1) // workers)))
    worker_cfg = {
        "model_a_path": str(model_a_path),
        "model_b_path": str(model_b_path) if model_b_path is not None else None,
        "format_json": str(format_json_path),
        "embeddings_path": str(embeddings_path),
        "source_embeddings_path": (str(source_embeddings_path) if source_embeddings_path else None),
        "device_str": str(device),
        "rayon_threads": rayon_threads,
        "train_teams": train_teams,
        "search_cfg": search_cfg,
        "search_cfg_b": search_cfg_b,
        "use_set_catalog": bool(use_set_catalog),
        "wave_games": int(wave_games),
        "turn_limit": int(turn_limit),
        "play_temp": float(play_temp),
    }

    agg_pair_scores: dict[int, list[float]] = {}
    agg_pair_buckets: dict[int, str] = {}
    agg_m_stats: dict[str, dict[str, Any]] = {
        tag: {
            "games": 0,
            "wins": 0.0,
            "draws": 0,
            "turns_sum": 0,
            "bt_decs": 0,
            "bt_status": 0,
            "bt_switch": 0,
            "bt_searched": 0,
            "bt_overrides": 0,
            "fs_decs": 0,
            "fs_searched": 0,
            "fs_overrides": 0,
            "ply2_triggered": 0,
            "ply3_triggered": 0,
            "pv_searched": 0,
            "pv_overrides": 0,
            "sr_can_games": 0,
            "sr_used_games": 0,
            "tr_can_games": 0,
            "tr_used_games": 0,
            "tsp_can_games": 0,
            "tsp_used_games": 0,
        }
        for tag in ("A", "B")
    }

    ctx = mp.get_context("spawn")
    done_pairs = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_eval_worker_init,
        initargs=(worker_cfg,),
    ) as pool:
        futs = [pool.submit(_eval_worker_run_chunk, tk) for tk in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            agg_pair_scores.update(res["pair_scores"])
            agg_pair_buckets.update(res["pair_buckets"])
            for tag in ("A", "B"):
                for k, v in res["m_stats"][tag].items():
                    agg_m_stats[tag][k] += v
            done_pairs += len(res["pair_scores"])
            done_g = int(agg_m_stats["A"]["games"])
            print(
                json.dumps(
                    {
                        "eval_search_pairs": done_pairs,
                        "total_pairs": len(pair_specs),
                        "a_wr_so_far": round(agg_m_stats["A"]["wins"] / max(1, done_g), 4),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "workers": workers,
                    }
                ),
                flush=True,
            )

    return _summarize_crossover_results(
        agg_pair_scores,
        agg_pair_buckets,
        agg_m_stats,
        raw_self_baseline=(model_b_path is None),
        wall_s=time.perf_counter() - t0,
        workers=workers,
    )


def run_eval_suite(
    *,
    model_a_path: Path,
    model_b_path: Path | None,
    format_json_path: Path,
    embeddings_path: Path,
    source_embeddings_path: Path | None = None,
    train_pool_path: Path | None,
    val_pool_path: Path,
    legacy_val_count: int = 32,
    mode: str = "both",
    raw_games: int = 400,
    search_pairs: int = 60,
    search_worlds: int = 6,
    search_settle_turns: int = 4,
    use_belief_filter: bool = True,
    use_set_catalog: bool = True,
    search_cfg: SearchConfig | None = None,
    search_cfg_b: SearchConfig | None = None,
    eval_workers: int = 0,
    seed: int = 9200,
    device_str: str = "auto",
    smoke: bool = False,
) -> dict[str, Any]:
    """Run full benchmark suite (Raw + Val-120 Belief + Search-ON Paired Crossover)."""
    import ninjask
    from pokezero.search_distill import resolve_collect_workers

    if smoke:
        raw_games = min(raw_games, 16)
        search_pairs = min(search_pairs, 2)
        search_worlds = min(search_worlds, 2)
        search_settle_turns = min(search_settle_turns, 1)
        eval_workers = 1

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    _configure_cuda_perf(device)

    dex = ninjask.Dex.load(str(format_json_path))
    format_data = load_format_json(str(format_json_path))
    train_teams = _load_teams(str(train_pool_path)) if train_pool_path and train_pool_path.is_file() else []
    val_teams = _load_teams(str(val_pool_path))
    legacy_teams = val_teams[: min(legacy_val_count, len(val_teams))]

    src_emb_arg = str(source_embeddings_path) if source_embeddings_path else None
    model_a, _ = load_checkpoint(
        model_a_path,
        map_location=device,
        npz_path=str(embeddings_path),
        source_npz_path=src_emb_arg,
    )
    model_a.to(device)
    model_b: PokeZeroNet | None = None
    if model_b_path is not None and str(model_b_path):
        if model_b_path == model_a_path:
            model_b = model_a
        else:
            model_b, _ = load_checkpoint(
                model_b_path,
                map_location=device,
                npz_path=str(embeddings_path),
                source_npz_path=src_emb_arg,
            )
            model_b.to(device)

    out: dict[str, Any] = {
        "model_a": str(model_a_path),
        "model_b": str(model_b_path) if model_b_path else None,
        "val_teams": len(val_teams),
        "train_teams": len(train_teams),
    }

    if mode in ("raw", "both"):
        n_env_ev = min(100, max(2, raw_games))
        raw_d: dict[str, Any] = {}
        raw_d["val_full_vs_heuristic_greedy"] = evaluate_agent(
            batch_cls=ninjask.Batch, dex=dex, model=model_a, teams=val_teams,
            opponent_kind="heuristic", opponent_model=None, n_games=raw_games,
            n_env=n_env_ev, seed=seed + 10, device=device, greedy=True, turn_limit=120,
        )
        if model_b is not None:
            raw_d["val_full_vs_b_greedy"] = evaluate_agent(
                batch_cls=ninjask.Batch, dex=dex, model=model_a, teams=val_teams,
                opponent_kind="snapshot", opponent_model=model_b, n_games=raw_games,
                n_env=n_env_ev, seed=seed + 20, device=device, greedy=True, turn_limit=120,
            )
            raw_d["val_full_vs_b_t035"] = evaluate_agent(
                batch_cls=ninjask.Batch, dex=dex, model=model_a, teams=val_teams,
                opponent_kind="snapshot", opponent_model=model_b, n_games=raw_games,
                n_env=n_env_ev, seed=seed + 30, device=device, greedy=False, temperature=0.35, turn_limit=120,
            )
            if len(legacy_teams) >= 2:
                raw_d["val_legacy32_vs_b_greedy"] = evaluate_agent(
                    batch_cls=ninjask.Batch, dex=dex, model=model_a, teams=legacy_teams,
                    opponent_kind="snapshot", opponent_model=model_b, n_games=max(4, raw_games // 2),
                    n_env=min(n_env_ev, max(2, raw_games // 2)), seed=seed + 40, device=device, greedy=True, turn_limit=120,
                )
        out["raw"] = raw_d

    if mode in ("raw", "both"):
        out["belief_val120_a"] = evaluate_full_sheet_belief(
            model=model_a, val_teams=val_teams, format_data=format_data, dex=dex,
            device=device, n_games=(24 if smoke else 240), seed=seed + 50,
        )
        out["tactic_health_raw_a"] = evaluate_tactic_health_raw(
            model=model_a, val_teams=val_teams, format_data=format_data, dex=dex,
            device=device, n_games=(8 if smoke else 32), seed=seed + 70, smoke=smoke,
        )

    if mode in ("search", "both") and search_pairs > 0:
        if search_cfg is None:
            search_cfg = SearchConfig(
                ply=1,
                worlds=search_worlds,
                max_me_actions=8,
                max_opp_actions=4,
                me_kl=0.08,
                opp_kl=0.50,
                opp_temp=0.5,
                use_belief=True,
                belief_temp=0.8,
                preview_search=True,
                preview_max_me=8,
                preview_max_opp=8,
                preview_worlds=min(search_worlds, 6),
                preview_rollout_temp=0.25,
                settle_turns=search_settle_turns,
                sample_foe_brought=True,
                use_belief_filter=bool(use_belief_filter),
            )
        elif smoke:
            min_s = 2 if int(search_cfg.ply3_endgame_max_alive) > 0 else 1
            search_cfg = dataclasses.replace(
                search_cfg,
                worlds=min(int(search_cfg.worlds), 2),
                preview_worlds=min(int(search_cfg.preview_worlds), 2),
                settle_turns=min(int(search_cfg.settle_turns), min_s),
            )
        if search_cfg_b is not None and smoke:
            search_cfg_b = dataclasses.replace(
                search_cfg_b,
                worlds=min(int(search_cfg_b.worlds), 2),
                preview_worlds=min(int(search_cfg_b.preview_worlds), 2),
                settle_turns=min(int(search_cfg_b.settle_turns), 1),
            )
        resolved_workers = (
            1
            if search_pairs < 4
            else resolve_collect_workers(eval_workers, 2 * search_pairs, device)
        )
        if resolved_workers > 1:
            if device.type == "cuda":
                auto_cap = 4096 if resolved_workers <= 4 else 2048
                if int(search_cfg.leaf_eval_chunk_size) > auto_cap:
                    search_cfg = dataclasses.replace(search_cfg, leaf_eval_chunk_size=auto_cap)
                if search_cfg_b is not None and int(search_cfg_b.leaf_eval_chunk_size) > auto_cap:
                    search_cfg_b = dataclasses.replace(search_cfg_b, leaf_eval_chunk_size=auto_cap)
            del model_a, model_b
            if device.type == "cuda":
                torch.cuda.empty_cache()
            out["search_h2h"] = evaluate_search_paired_crossover_multiprocess(
                model_a_path=model_a_path,
                model_b_path=model_b_path,
                format_json_path=format_json_path,
                embeddings_path=embeddings_path,
                source_embeddings_path=source_embeddings_path,
                val_teams=val_teams,
                train_teams=train_teams,
                device=device,
                search_cfg=search_cfg,
                search_cfg_b=search_cfg_b,
                use_set_catalog=use_set_catalog,
                n_pairs=search_pairs,
                legacy_val_count=legacy_val_count,
                wave_games=48,
                seed=seed + 100,
                n_workers=resolved_workers,
            )
        else:
            out["search_h2h"] = evaluate_search_paired_crossover(
                model_a=model_a,
                model_b=model_b,
                val_teams=val_teams,
                train_teams=train_teams,
                format_data=format_data,
                dex=dex,
                device=device,
                search_cfg=search_cfg,
                search_cfg_b=search_cfg_b,
                use_set_catalog=use_set_catalog,
                n_pairs=search_pairs,
                legacy_val_count=legacy_val_count,
                wave_games=(4 if smoke else (min(128, max(16, 2 * search_pairs)) if device.type == "cuda" else 48)),
                seed=seed + 100,
            )

    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Fixed Layer-1 Benchmark: Raw + piKL/B3 Paired Crossover + Belief.")
    p.add_argument("--model-a", required=True)
    p.add_argument("--model-b", default="")
    p.add_argument("--format-json", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--train-pool", required=True)
    p.add_argument("--val-pool", required=True)
    p.add_argument("--legacy-val-count", type=int, default=32)
    p.add_argument("--mode", choices=["raw", "search", "both"], default="both")
    p.add_argument("--raw-games", type=int, default=400)
    p.add_argument("--search-pairs", type=int, default=60)
    p.add_argument("--search-worlds", type=int, default=6)
    p.add_argument("--search-settle-turns", type=int, default=4)
    p.add_argument("--search-ply", type=int, default=1)
    p.add_argument("--preview-crn", action="store_true")
    p.add_argument("--preview-opp-eq-blend", type=float, default=0.60)
    p.add_argument("--use-preview-brought-prior", action="store_true")
    p.add_argument("--foe-brought-floor", type=float, default=0.30)
    p.add_argument("--search-force-switch", action="store_true")
    p.add_argument("--ply2-max-me-root", type=int, default=3)
    p.add_argument("--ply2-max-opp-root", type=int, default=2)
    p.add_argument("--ply2-max-me-child", type=int, default=4)
    p.add_argument("--ply2-max-opp-child", type=int, default=3)
    p.add_argument("--ply2-q-margin", type=float, default=0.12)
    p.add_argument("--ply2-tactical-q-margin", type=float, default=0.28)
    p.add_argument("--ply3-endgame-max-alive", type=int, default=0)
    p.add_argument("--no-belief-filter", action="store_true")
    p.add_argument("--no-set-catalog", action="store_true")
    p.add_argument("--ab-baseline-1ply", action="store_true", help="Compare upgraded search config A vs baseline 1-ply config B")
    p.add_argument("--workers", type=int, default=0, help="Worker processes for Search-ON eval (0=auto)")
    p.add_argument("--out-json", default="")
    p.add_argument("--seed", type=int, default=9200)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    cfg_a = SearchConfig(
        ply=int(args.search_ply),
        worlds=int(args.search_worlds),
        max_me_actions=8,
        max_opp_actions=4,
        me_kl=0.08,
        opp_kl=0.50,
        opp_temp=0.5,
        use_belief=True,
        belief_temp=0.8,
        preview_search=True,
        preview_max_me=8,
        preview_max_opp=8,
        preview_worlds=min(int(args.search_worlds), 6),
        preview_rollout_temp=0.25,
        preview_crn=bool(args.preview_crn),
        preview_opp_eq_blend=float(args.preview_opp_eq_blend),
        settle_turns=int(args.search_settle_turns),
        sample_foe_brought=True,
        use_belief_filter=not args.no_belief_filter,
        use_preview_brought_prior=bool(args.use_preview_brought_prior),
        foe_brought_uniform_floor=float(args.foe_brought_floor),
        search_force_switch=bool(args.search_force_switch),
        ply2_max_me_root=int(args.ply2_max_me_root),
        ply2_max_opp_root=int(args.ply2_max_opp_root),
        ply2_max_me_child=int(args.ply2_max_me_child),
        ply2_max_opp_child=int(args.ply2_max_opp_child),
        ply2_q_margin=float(args.ply2_q_margin),
        ply2_tactical_q_margin=float(args.ply2_tactical_q_margin),
        ply3_endgame_max_alive=int(args.ply3_endgame_max_alive),
    )
    cfg_b = (
        dataclasses.replace(
            cfg_a,
            ply=1,
            preview_crn=False,
            use_preview_brought_prior=False,
            search_force_switch=False,
            ply3_endgame_max_alive=0,
        )
        if args.ab_baseline_1ply
        else None
    )
    model_b_path = Path(args.model_b) if args.model_b else (Path(args.model_a) if args.ab_baseline_1ply else None)

    res = run_eval_suite(
        model_a_path=Path(args.model_a),
        model_b_path=model_b_path,
        format_json_path=Path(args.format_json),
        embeddings_path=Path(args.embeddings),
        train_pool_path=Path(args.train_pool),
        val_pool_path=Path(args.val_pool),
        legacy_val_count=args.legacy_val_count,
        mode=args.mode,
        raw_games=args.raw_games,
        search_pairs=args.search_pairs,
        search_worlds=args.search_worlds,
        search_settle_turns=args.search_settle_turns,
        use_belief_filter=not args.no_belief_filter,
        use_set_catalog=not args.no_set_catalog,
        search_cfg=cfg_a,
        search_cfg_b=cfg_b,
        eval_workers=args.workers,
        seed=args.seed,
        device_str=args.device,
        smoke=bool(args.smoke),
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

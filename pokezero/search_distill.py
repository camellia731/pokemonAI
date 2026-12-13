"""Collect Search teaching games and run standalone checkpoint distillation."""

from __future__ import annotations

import argparse
import concurrent.futures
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
    encode_tracker_state,
    load_checkpoint,
    model_obs_version,
    save_checkpoint,
)
from pokezero.search import (
    BeliefSampler,
    OpponentSetCatalog,
    SearchConfig,
    _power_sharpen,
    _sample_action_index,
    _softmax_masked,
    build_conditioned_foe_brought_weights,
    canonical_team_key,
    detect_foe_lead_idx,
    search_1ply_decisions_batch,
    search_preview_decisions_batch,
    validate_preview_anchor,
)
from pokezero.train import (
    TeamTargetEncoder,
    _configure_cuda_perf,
    _load_teams,
    _make_adamw,
    _select_amp_dtype,
    evaluate_agent,
)
from pokezero.teams import TeamSetAugmentor
from pokezero.distill_buffer import SearchDistillBuffer, SearchDistillStep
from pokezero.distill_fit import train_search_distill


def build_distill_target(
    prior_probs: np.ndarray,
    search_probs: np.ndarray,
    action_q: np.ndarray,
    valid_mask: np.ndarray,
    *,
    target_temp: float = 0.35,
    q_gain_scale: float = 0.15,
    min_search_weight: float = 0.05,
) -> tuple[np.ndarray, float, float]:
    """Blend teacher prior and sharpened search policy proportional to search Q-gain."""
    n = len(prior_probs)
    if n == 0:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0

    valid = np.asarray(valid_mask, dtype=bool)
    if not valid.any():
        return np.full(n, 1.0 / n, dtype=np.float32), 0.0, 0.0

    p_raw = np.where(valid, np.clip(np.asarray(prior_probs, dtype=np.float64), 0.0, None), 0.0)
    p_sum = float(p_raw.sum())
    if math.isfinite(p_sum) and p_sum > 0.0:
        prior_clean = p_raw / p_sum
    else:
        cnt = int(valid.sum())
        prior_clean = np.where(valid, 1.0 / max(1, cnt), 0.0)

    sharp_s = _power_sharpen(search_probs, valid, temp=target_temp).astype(np.float64)
    teacher_top1 = int(np.argmax(np.where(valid, prior_clean, -1.0)))
    search_top1 = int(np.argmax(np.where(valid, sharp_s, -1.0)))

    q_gain = 0.0
    if (
        len(action_q) == n
        and np.isfinite(action_q[search_top1])
        and np.isfinite(action_q[teacher_top1])
    ):
        q_gain = max(0.0, float(action_q[search_top1] - action_q[teacher_top1]))

    min_w = float(np.clip(min_search_weight, 0.0, 1.0))
    if search_top1 == teacher_top1 and q_gain <= 0.02:
        w = min_w
    else:
        w = float(np.clip(q_gain / max(1e-6, float(q_gain_scale)), min_w, 1.0))

    blended = np.where(valid, (1.0 - w) * prior_clean + w * sharp_s, 0.0)
    b_sum = float(blended.sum())
    if not math.isfinite(b_sum) or b_sum <= 0.0:
        return prior_clean.astype(np.float32), w, q_gain
    return (blended / b_sum).astype(np.float32), w, q_gain


def load_mixed_team_pools(
    train_pool_path: str | Path,
    ladder_dir: str | Path = "",
) -> tuple[list[str], list[str]]:
    """Load human teams (optional for Day-1 new reg) and optional AI Co-Evolution teams."""
    human_teams = (
        _load_teams(train_pool_path)
        if (train_pool_path and Path(train_pool_path).is_file())
        else []
    )
    ai_teams: list[str] = []
    if ladder_dir:
        ladder_path = Path(ladder_dir) / "ladder_state.json"
        if ladder_path.exists():
            raw = json.loads(ladder_path.read_text(encoding="utf-8"))
            entries = sorted(
                raw.get("ai_entries", []),
                key=lambda e: float(e.get("elo", 0.0)),
                reverse=True,
            )
            ai_teams = [str(e["packed"]).strip() for e in entries if e.get("packed")]
    return human_teams, ai_teams


def _resolve_catalog_ai_weight(
    human_teams: list[str],
    ai_teams: list[str],
    catalog_ai_weight: float = -1.0,
) -> float:
    if not ai_teams:
        return 0.0
    if float(catalog_ai_weight) >= 0.0:
        return float(catalog_ai_weight)
    return 0.50 if human_teams else 1.0


def _sample_match_teams(
    human_teams: list[str],
    ai_teams: list[str],
    human_anchor_ratio: float,
    same_team_ratio: float,
    rng: np.random.Generator,
) -> tuple[str, str]:
    if not human_teams and not ai_teams:
        raise ValueError("No teams available for self-play")

    def sample() -> str:
        use_ai = not human_teams or (ai_teams and rng.random() >= human_anchor_ratio)
        pool = ai_teams if use_ai else human_teams
        return pool[int(rng.integers(len(pool)))]

    first = sample()
    return first, first if rng.random() < same_team_ratio else sample()


def _collection_helpers(
    format_data, human_teams, ai_teams, search_cfg,
    use_set_catalog, catalog_ai_weight, set_shuffle_prob, slot_swap_prob,
):
    """Initialize the same helpers once per worker or local collection."""
    catalog = build_catalog(format_data)
    set_catalog = None
    if use_set_catalog and (human_teams or ai_teams):
        set_catalog = OpponentSetCatalog.from_team_pools(
            catalog, format_data, human_teams=human_teams, ai_teams=ai_teams,
            human_weight=1.0 if human_teams else 0.0,
            ai_weight=_resolve_catalog_ai_weight(human_teams, ai_teams, catalog_ai_weight),
        )
    sampler = BeliefSampler(catalog=catalog, format_data=format_data, set_catalog=set_catalog)
    index = FormatBeliefIndex(format_data, catalog) if search_cfg.use_belief_filter else None
    augmentor = None
    if (set_shuffle_prob > 0 or slot_swap_prob > 0) and (human_teams or ai_teams):
        augmentor = TeamSetAugmentor([*human_teams, *ai_teams], format_data)
    return sampler, TeamTargetEncoder(format_data), index, augmentor


def resolve_collect_workers(
    requested: int,
    n_games: int,
    device: torch.device,
    cpu_count: int | None = None,
    vram_gb: float | None = None,
) -> int:
    """Resolve worker process count for search distillation collection."""
    n_g = max(1, int(n_games))
    if int(requested) > 0:
        return max(1, min(int(requested), n_g))
    if device.type == "cuda":
        try:
            import ninjask
            if hasattr(ninjask, "LeafBatch"):
                return 1
        except Exception:
            pass
    n_cpu = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    if n_cpu < 4 or n_g < 32:
        return 1
    if device.type == "cuda":
        if vram_gb is None:
            try:
                idx = device.index if device.index is not None else torch.cuda.current_device()
                vram_gb = float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)
            except Exception:
                vram_gb = 8.0
        vram_cap = 6 if vram_gb >= 14.0 else (4 if vram_gb >= 8.0 else 2)
        cpu_cap = max(1, min(6, n_cpu - 2))
        return max(1, min(vram_cap, cpu_cap, n_g // 16))
    return max(1, min(4, n_cpu // 2, n_g // 16))


def _format_collect_stats(
    raw: dict[str, Any],
    wall_s: float,
    collect_workers: int = 1,
    use_belief_filter: bool = False,
) -> dict[str, Any]:
    """Build standard collection summary dict from unrounded counters and sums."""
    n_games = int(raw["games"])
    searched_decisions = int(raw["searched_steps"])
    preview_searched = int(raw["preview_searched"])
    search_vs_raw_games = int(raw["search_vs_raw_games"])
    search_vs_raw_wins = float(raw["search_vs_raw_wins"])
    search_vs_raw_losses = int(raw["search_vs_raw_losses"])
    search_vs_raw_draws = int(raw["search_vs_raw_draws"])
    search_overrides = int(raw["search_overrides"])
    out = {
        "games": n_games,
        "collect_workers": int(collect_workers),
        "use_belief_filter": bool(use_belief_filter),
        "both_search_games": int(raw["both_search_games"]),
        "search_vs_raw_games": search_vs_raw_games,
        "search_vs_raw_wr": (
            round(search_vs_raw_wins / search_vs_raw_games, 4)
            if search_vs_raw_games > 0
            else None
        ),
        "search_vs_raw_record": (
            f"{int(round(search_vs_raw_wins - 0.5 * search_vs_raw_draws))}W-"
            f"{search_vs_raw_losses}L-{search_vs_raw_draws}D"
            if search_vs_raw_games > 0
            else None
        ),
        "total_steps": int(raw["total_steps"]),
        "searched_steps": searched_decisions,
        "preview_steps": int(raw["preview_steps"]),
        "preview_searched": preview_searched,
        "preview_overrides": int(raw["preview_overrides"]),
        "avg_preview_search_ms": round(float(raw["total_preview_search_ms"]) / max(1, preview_searched), 2),
        "force_switch_steps": int(raw["force_switch_steps"]),
        "force_switch_searched": int(raw.get("force_switch_searched", 0)),
        "force_switch_overrides": int(raw.get("force_switch_overrides", 0)),
        "ply2_triggered": int(raw.get("ply2_triggered", 0)),
        "ply3_triggered": int(raw.get("ply3_triggered", 0)),
        "search_overrides": search_overrides,
        "override_rate": round(search_overrides / max(1, searched_decisions), 4),
        "avg_search_ms": round(float(raw["total_search_ms"]) / max(1, searched_decisions), 2),
        "avg_leaf_evals": round(int(raw["total_leaf_evals"]) / max(1, searched_decisions), 2),
        "avg_worlds_built": round(int(raw["total_worlds_built"]) / max(1, searched_decisions), 2),
        "mean_q_gain": round(float(raw["total_q_gain"]) / max(1, searched_decisions), 4),
        "mean_search_weight": round(float(raw["total_search_weight"]) / max(1, searched_decisions), 4),
        "avg_turns": round(int(raw["total_turns"]) / max(1, n_games), 2),
        "augmented_teams": int(raw.get("augmented_teams", 0)),
        "intact_games": int(raw.get("intact_games", 0)),
        "slots_shuffled": int(raw.get("slots_shuffled", 0)),
        "slots_swapped": int(raw.get("slots_swapped", 0)),
        "augment_fallbacks": int(raw.get("augment_fallbacks", 0)),
        # Retain the metrics schema for readers of older league reports.
        "niche_games": 0,
        "niche_vs_1st_games": 0,
        "niche_vs_niche_games": 0,
        "niche_piloted_games": 0,
        "niche_piloted_steps": 0,
        "niche_intact_sides": 0,
        "wall_s": round(float(wall_s), 2),
    }
    if "scheduled_results" in raw:
        out["scheduled_results"] = raw["scheduled_results"]
    flt_ms = float(raw.get("total_filter_ms", 0.0))
    flt_ev = int(raw.get("total_filter_events", 0))
    if use_belief_filter or flt_ms > 0.0 or flt_ev > 0:
        out["avg_filter_ms"] = round(flt_ms / max(1, searched_decisions - preview_searched), 2)
        out["avg_filter_events_per_game"] = round(flt_ev / max(1, n_games), 2)
    return out


def _validate_match_schedule(
    matches: list[tuple[str, str, int]], n_games: int, cfg: SearchConfig, turn_limit: int,
    opponent_search_ratio: float, use_set_catalog: bool, set_shuffle_prob: float, slot_swap_prob: float,
) -> None:
    if not matches or len(matches) != n_games:
        raise ValueError("match_schedule must contain exactly n_games positive entries")
    if opponent_search_ratio != 1.0 or cfg.ply < 1 or not cfg.preview_search:
        raise ValueError("match_schedule requires opponent_search_ratio=1 and preview and battle Search")
    if use_set_catalog or set_shuffle_prob or slot_swap_prob:
        raise ValueError("match_schedule requires no set catalog, set shuffle or slot swap")
    if turn_limit < 1:
        raise ValueError("match_schedule requires a positive turn_limit")
    for p1, p2, seed in matches:
        if not all(isinstance(team, str) and team.strip() for team in (p1, p2)):
            raise ValueError("match_schedule requires two packed teams per game")
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or not 0 <= int(seed) < 2**64:
            raise ValueError("Scheduled battle seed must be an unsigned 64-bit integer")


def _validate_preview_anchors(
    anchors: dict[str, list[int]] | None, matches: list[tuple[str, str, int]] | None,
) -> None:
    if anchors is None:
        return
    if not isinstance(anchors, dict) or not matches:
        raise ValueError("preview_anchors requires a packed team map and match_schedule")
    if not anchors.keys() <= {team for a, b, _ in matches for team in (a, b)}:
        raise ValueError("Anchor team is not in match_schedule")
    for slots in anchors.values():
        validate_preview_anchor(slots)


@torch.no_grad()
def collect_search_distill_data(
    *,
    battle_cls: Any,
    tracker_cls: Any,
    dex: Any,
    teacher_model: PokeZeroNet,
    human_teams: list[str],
    ai_teams: list[str],
    format_data: dict[str, Any],
    device: torch.device,
    search_cfg: SearchConfig,
    n_games: int,
    seed: int,
    batch_cls: Any | None = None,
    human_anchor_ratio: float = 0.20,
    same_team_ratio: float = 0.15,
    opponent_search_ratio: float = 0.5,
    play_temp: float = 0.35,
    target_temp: float = 0.35,
    q_gain_scale: float = 0.15,
    min_search_weight: float = 0.05,
    value_z_blend: float = 0.5,
    turn_limit: int = 120,
    log_every: int = 50,
    parallel_games: int = 128,
    preview_n_env: int = 2048,
    use_set_catalog: bool = False,
    catalog_ai_weight: float = -1.0,
    set_shuffle_prob: float = 0.0,
    slot_swap_prob: float = 0.0,
    intact_team_prob: float = 0.0,
    _helpers: tuple[BeliefSampler, TeamTargetEncoder, FormatBeliefIndex | None, TeamSetAugmentor | None] | None = None,
    _raw_totals_out: dict[str, Any] | None = None,
    match_schedule: list[tuple[str, str, int]] | None = None,
    preview_anchors: dict[str, list[int]] | None = None,
) -> tuple[SearchDistillBuffer, dict[str, Any]]:
    """Collect Search trajectories, optionally locking (p1, p2, battle_seed) in order.

    A schedule requires opponent_search_ratio=1, disables team sampling and keeps
    each side intact. Seat swaps may reuse a battle seed for paired comparisons.
    Optional preview anchors map packed teams to three slots to include in Search.
    """
    _validate_preview_anchors(preview_anchors, match_schedule)
    if match_schedule is not None:
        _validate_match_schedule(
            match_schedule, n_games, search_cfg, turn_limit, opponent_search_ratio,
            use_set_catalog, set_shuffle_prob, slot_swap_prob,
        )
        if batch_cls is None:
            raise ValueError("match_schedule requires batch_cls for preview Search")
    scheduled_results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    teacher_model.eval()
    teacher_tables = teacher_model.compute_entity_tables()
    teacher_v = model_obs_version(teacher_model)
    use_amp, amp_dtype = _select_amp_dtype(device)
    belief_sampler, target_encoder, fmt_belief_idx, team_augmentor = _helpers or _collection_helpers(
        format_data, human_teams, ai_teams, search_cfg,
        use_set_catalog, catalog_ai_weight, set_shuffle_prob, slot_swap_prob,
    )
    if match_schedule is not None and belief_sampler.set_catalog is not None:
        raise ValueError("match_schedule cannot use a prebuilt set catalog")

    buf = SearchDistillBuffer(obs_version=teacher_v)
    rng = np.random.default_rng(seed)

    searched_decisions = 0
    preview_decisions = 0
    force_switch_decisions = 0
    force_switch_searched = 0
    force_switch_overrides = 0
    ply2_triggered = 0
    ply3_triggered = 0
    search_overrides = 0
    preview_searched = 0
    preview_overrides = 0
    total_preview_search_ms = 0.0
    total_search_ms = 0.0
    total_filter_ms = 0.0
    total_filter_events = 0
    total_leaf_evals = 0
    total_worlds_built = 0
    total_q_gain = 0.0
    total_search_weight = 0.0
    total_turns = 0
    augmented_teams = 0
    intact_games = 0
    slots_shuffled = 0
    slots_swapped = 0
    augment_fallbacks = 0

    search_vs_raw_games = 0
    search_vs_raw_wins = 0.0
    search_vs_raw_losses = 0
    search_vs_raw_draws = 0
    both_search_games = 0

    wave_size = max(1, min(int(parallel_games), max(1, int(n_games))))
    for wave_start in range(0, n_games, wave_size):
        wave_end = min(n_games, wave_start + wave_size)
        wave_games: list[dict[str, Any]] = []
        for g_idx in range(wave_start, wave_end):
            if match_schedule is not None:
                team1, team2, game_seed = match_schedule[g_idx]
                game_seed = int(game_seed)
            else:
                team1, team2 = _sample_match_teams(
                    human_teams, ai_teams, human_anchor_ratio, same_team_ratio, rng
                )
                game_seed = int(seed + 10000 + g_idx)

            is_intact = match_schedule is not None or (
                float(intact_team_prob) > 0.0 and rng.random() < float(intact_team_prob)
            )
            if is_intact:
                intact_games += 1
            elif team_augmentor is not None:
                teams = []
                for team in (team1, team2):
                    packed, shuffled, swapped, fallback = team_augmentor.augment_team(
                        team, rng, set_shuffle_prob=set_shuffle_prob, slot_swap_prob=slot_swap_prob, dex=dex,
                    )
                    teams.append(packed)
                    augmented_teams += int(shuffled + swapped > 0)
                    slots_shuffled += int(shuffled)
                    slots_swapped += int(swapped)
                    augment_fallbacks += int(fallback)
                team1, team2 = teams
            both_search = match_schedule is not None or bool(rng.random() < float(opponent_search_ratio))
            if both_search:
                searching_sides = {"p1", "p2"}
                both_search_games += 1
                single_search_side = None
            else:
                single_search_side = "p1" if (g_idx % 2 == 0) else "p2"
                searching_sides = {single_search_side}

            b = battle_cls(dex, team1, team2, game_seed)
            b.set_logging(True)
            trackers = {
                "p1": tracker_cls(dex, "p1"),
                "p2": tracker_cls(dex, "p2"),
            }
            wave_games.append(
                {
                    "g_idx": g_idx,
                    "b": b,
                    "team1": team1,
                    "team2": team2,
                    # Scheduled chunks share one base seed. Only the battle seed and seat vary.
                    "policy_rng": {s: np.random.default_rng([seed, game_seed, seat])
                                   for seat, s in enumerate(("p1", "p2"))},
                    "opp_canon_key": {
                        "p1": canonical_team_key(team2),
                        "p2": canonical_team_key(team1),
                    },
                    "searching_sides": searching_sides,
                    "single_search_side": single_search_side,
                    "trackers": trackers,
                    "seen": {"p1": 0, "p2": 0},
                    "opp_pub_trackers": {
                        s: tracker_cls(dex, "p2" if s == "p1" else "p1") for s in searching_sides
                    },
                    "belief_filters": (
                        {
                            s: OpponentBeliefFilter(
                                side=s,
                                dex=dex,
                                format_index=fmt_belief_idx,
                                own_packed_team=(team1 if s == "p1" else team2),
                            )
                            for s in searching_sides
                        }
                        if fmt_belief_idx is not None
                        else {}
                    ),
                    "spec_cursor": {s: 0 for s in searching_sides},
                    "opp_preview_orders": {s: None for s in searching_sides},
                    "foe_lead_idx": {s: None for s in searching_sides},
                    "side_steps": {s: [] for s in searching_sides},
                    "refused": {"p1": None, "p2": None},
                    "attempts": {"p1": 0, "p2": 0},
                    "active": True,
                }
            )

        while True:
            pending_decs: list[dict[str, Any]] = []
            for g in wave_games:
                if not g["active"]:
                    continue
                b = g["b"]
                if b.ended or b.turn >= turn_limit:
                    g["active"] = False
                    continue

                any_side_needed = False
                for side in ("p1", "p2"):
                    if not b.needs_choice(side):
                        continue
                    is_search_side = side in g["searching_sides"]
                    if is_search_side:
                        spec_lines = b.log("spectator", g["spec_cursor"][side])
                        g["spec_cursor"][side] = b.log_len()
                        if spec_lines:
                            g["opp_pub_trackers"][side].feed(spec_lines)

                    lines = b.log(side, g["seen"][side])
                    g["seen"][side] = b.log_len()
                    if lines:
                        flt = g["belief_filters"].get(side)
                        if flt is not None:
                            t0_f = time.perf_counter()
                            flt.observe_lines(g["trackers"][side], lines)
                            total_filter_ms += (time.perf_counter() - t0_f) * 1000.0
                        else:
                            g["trackers"][side].feed(lines)
                    g["trackers"][side].feed_battle(b)

                    req = json.loads(b.request(side) or "{}")
                    is_preview = bool(req.get("teamPreview"))
                    is_force_switch = bool(req.get("forceSwitch"))
                    legal_choices = b.legal_choices(side)
                    k = len(legal_choices)
                    if k == 0:
                        continue

                    any_side_needed = True
                    ids, mon_feat, global_feat, action_meta, action_calc = encode_tracker_battle_obs(
                        g["trackers"][side],
                        b,
                        is_preview,
                        is_force_switch,
                        teacher_v,
                        include_calc=True,
                    )
                    valid = np.ones(k, dtype=bool)
                    ref_arr = g["refused"][side]
                    if ref_arr is not None and len(ref_arr) == k and (~ref_arr).any():
                        valid = ~ref_arr

                    pending_decs.append(
                        {
                            "game": g,
                            "side": side,
                            "is_search_side": is_search_side,
                            "own_team": g["team1"] if side == "p1" else g["team2"],
                            "opp_team": g["team2"] if side == "p1" else g["team1"],
                            "is_preview": is_preview,
                            "is_force_switch": is_force_switch,
                            "legal_choices": legal_choices,
                            "k": k,
                            "ids": ids,
                            "mon_feat": mon_feat,
                            "global_feat": global_feat,
                            "action_meta": action_meta,
                            "action_calc": action_calc,
                            "valid": valid,
                            "belief_logits_np": None,
                        }
                    )
                if not any_side_needed:
                    g["active"] = False

            if not pending_decs:
                break

            n_dec = len(pending_decs)
            lens_np = np.asarray([d["k"] for d in pending_decs], dtype=np.int64)
            ids_t = torch.as_tensor(np.stack([d["ids"] for d in pending_decs], axis=0), dtype=torch.long, device=device)
            mon_t = torch.as_tensor(np.stack([d["mon_feat"] for d in pending_decs], axis=0), dtype=torch.float32, device=device)
            glob_t = torch.as_tensor(np.stack([d["global_feat"] for d in pending_decs], axis=0), dtype=torch.float32, device=device)
            meta_t = torch.as_tensor(np.concatenate([d["action_meta"] for d in pending_decs], axis=0), dtype=torch.long, device=device)
            calc_t = torch.as_tensor(np.concatenate([d["action_calc"] for d in pending_decs], axis=0), dtype=torch.float32, device=device)
            g_idx_t = torch.as_tensor(np.repeat(np.arange(n_dec, dtype=np.int64), lens_np), dtype=torch.long, device=device)
            c_len_t = torch.as_tensor(lens_np, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                val_t, _, h_sp, mon_toks, own_act = teacher_model.encode_state(
                    ids_t,
                    mon_t,
                    glob_t,
                    teacher_tables,
                    need_value=True,
                    need_aux=False,
                )
                assert val_t is not None
                logits_t = teacher_model.score_actions(
                    ids=ids_t,
                    mv_tab=teacher_tables[1],
                    h_sp=h_sp,
                    mon_tokens=mon_toks,
                    own_active=own_act,
                    action_meta=meta_t,
                    action_calc=calc_t,
                    group_idx=g_idx_t,
                    cand_len=c_len_t,
                )

            flat_logits_np = logits_t.float().cpu().numpy()
            vals_np = val_t.float().cpu().numpy()

            pv_search_idx: list[int] = []
            bt_search_idx: list[int] = []
            all_search_idx: list[int] = []
            offset = 0
            for di, dec in enumerate(pending_decs):
                k_d = int(dec["k"])
                w_logits = flat_logits_np[offset : offset + k_d]
                offset += k_d
                raw_probs_t1 = _softmax_masked(w_logits, dec["valid"], temp=1.0)
                raw_value = float(vals_np[di])
                teacher_top1 = int(np.argmax(np.where(dec["valid"], raw_probs_t1, -1.0)))
                should_search = (
                    dec["is_search_side"]
                    and search_cfg.ply > 0
                    and ((not dec["is_preview"]) or (search_cfg.preview_search and batch_cls is not None))
                    and ((not dec["is_force_switch"]) or search_cfg.search_force_switch)
                    and int(dec["valid"].sum()) > 1
                )
                if dec["is_search_side"] and (not dec["is_preview"]) and dec["game"]["foe_lead_idx"].get(dec["side"]) is None:
                    dec["game"]["foe_lead_idx"][dec["side"]] = detect_foe_lead_idx(
                        dec["game"]["trackers"][dec["side"]]
                    )
                dec["logits_np"] = w_logits
                dec["raw_probs_t1"] = raw_probs_t1
                dec["raw_value"] = raw_value
                dec["teacher_top1"] = teacher_top1
                dec["should_search"] = should_search
                if should_search:
                    all_search_idx.append(di)
                    if dec["is_preview"]:
                        pv_search_idx.append(di)
                    else:
                        bt_search_idx.append(di)

            belief_init_idx = [
                di
                for di, dec in enumerate(pending_decs)
                if dec["is_preview"]
                and dec["is_search_side"]
                and (flt := dec["game"]["belief_filters"].get(dec["side"])) is not None
                and not flt.initialized
            ]
            belief_req_idx = sorted(set(all_search_idx) | set(belief_init_idx))
            if belief_req_idx and search_cfg.use_belief and teacher_model.config.use_belief_head:
                s_idx_t = torch.as_tensor(belief_req_idx, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    b_out = teacher_model.predict_opponent_belief(mon_toks[s_idx_t], teacher_tables)
                if b_out is not None:
                    belief_arrays = tuple(x.float().cpu().numpy() for x in b_out)
                    for pos_b, di in enumerate(belief_req_idx):
                        pending_decs[di]["belief_logits_np"] = tuple(x[pos_b] for x in belief_arrays)

            for di in belief_init_idx:
                dec = pending_decs[di]
                flt = dec["game"]["belief_filters"].get(dec["side"])
                if flt is not None and not flt.initialized:
                    t0_f = time.perf_counter()
                    flt.init_from_preview(
                        dec["ids"],
                        dec["belief_logits_np"],
                        json.loads(dec["game"]["trackers"][dec["side"]].view()),
                    )
                    total_filter_ms += (time.perf_counter() - t0_f) * 1000.0

            search_results: dict[int, Any] = {}
            if pv_search_idx:
                pv_items = [
                    {
                        "rng": pending_decs[di]["game"]["policy_rng"][pending_decs[di]["side"]],
                        "tracker": pending_decs[di]["game"]["trackers"][pending_decs[di]["side"]],
                        "opp_public_tracker": pending_decs[di]["game"]["opp_pub_trackers"][pending_decs[di]["side"]],
                        "side": pending_decs[di]["side"],
                        "legal_choices": pending_decs[di]["legal_choices"],
                        "valid_mask": pending_decs[di]["valid"],
                        "prior_probs": pending_decs[di]["raw_probs_t1"],
                        "prior_value": pending_decs[di]["raw_value"],
                        "action_meta": pending_decs[di]["action_meta"],
                        "ids_row": pending_decs[di]["ids"],
                        "mon_tokens": mon_toks[di : di + 1],
                        "belief_logits_np": pending_decs[di]["belief_logits_np"],
                        "own_packed_team": pending_decs[di]["own_team"],
                        "exclude_team_key": pending_decs[di]["game"]["opp_canon_key"][pending_decs[di]["side"]],
                    }
                    for di in pv_search_idx
                ]
                if preview_anchors:
                    for item in pv_items:
                        own = item["own_packed_team"]
                        if own in preview_anchors:
                            item["preview_anchor"] = preview_anchors[own]
                pv_res = search_preview_decisions_batch(
                    pv_items,
                    model=teacher_model,
                    tables=teacher_tables,
                    device=device,
                    cfg=search_cfg,
                    belief_sampler=belief_sampler,
                    rng=rng,
                    temperature=play_temp,
                    battle_cls=battle_cls,
                    batch_cls=batch_cls,
                    dex=dex,
                    rollout_n_env=preview_n_env,
                )
                for di, r in zip(pv_search_idx, pv_res):
                    search_results[di] = r
                    if r is not None and r.opp_preview_orders:
                        pending_decs[di]["game"]["opp_preview_orders"][pending_decs[di]["side"]] = (
                            r.opp_preview_orders
                        )

            if bt_search_idx:
                bt_items = []
                for di in bt_search_idx:
                    dec_i = pending_decs[di]
                    g_i = dec_i["game"]
                    s_i = dec_i["side"]
                    brought_w = (
                        build_conditioned_foe_brought_weights(
                            g_i["opp_preview_orders"].get(s_i),
                            g_i["trackers"][s_i],
                            foe_lead_idx=g_i["foe_lead_idx"].get(s_i),
                            uniform_floor=float(search_cfg.foe_brought_uniform_floor),
                        )
                        if search_cfg.use_preview_brought_prior
                        else None
                    )
                    bt_items.append(
                        {
                            "rng": g_i["policy_rng"][s_i],
                            "tracker": g_i["trackers"][s_i],
                            "opp_public_tracker": g_i["opp_pub_trackers"][s_i],
                            "side": s_i,
                            "legal_choices": dec_i["legal_choices"],
                            "valid_mask": dec_i["valid"],
                            "prior_probs": dec_i["raw_probs_t1"],
                            "prior_value": dec_i["raw_value"],
                            "action_meta": dec_i["action_meta"],
                            "action_calc": dec_i["action_calc"],
                            "ids_row": dec_i["ids"],
                            "mon_tokens": mon_toks[di : di + 1],
                            "belief_logits_np": dec_i["belief_logits_np"],
                            "own_packed_team": dec_i["own_team"],
                            "exclude_team_key": g_i["opp_canon_key"][s_i],
                            "belief_filter": g_i["belief_filters"].get(s_i),
                            "foe_brought_weights": brought_w,
                            "is_force_switch": dec_i["is_force_switch"],
                        }
                    )
                bt_res = search_1ply_decisions_batch(
                    bt_items,
                    model=teacher_model,
                    tables=teacher_tables,
                    device=device,
                    cfg=search_cfg,
                    belief_sampler=belief_sampler,
                    rng=rng,
                    temperature=play_temp,
                    battle_cls=battle_cls,
                    dex=dex,
                )
                for di, r in zip(bt_search_idx, bt_res):
                    search_results[di] = r

            for di, dec in enumerate(pending_decs):
                g = dec["game"]
                side = dec["side"]
                b = g["b"]
                valid = dec["valid"]
                raw_probs_t1 = dec["raw_probs_t1"]
                raw_value = dec["raw_value"]
                teacher_top1 = dec["teacher_top1"]

                step_sres = search_results.get(di)
                if step_sres is not None:
                    chosen_idx = step_sres.chosen_idx
                    used_search = bool(step_sres.used_search)
                else:
                    used_search = False
                    if play_temp > 1e-6:
                        sample_p = _softmax_masked(dec["logits_np"], valid, temp=play_temp)
                        chosen_idx = _sample_action_index(sample_p, valid, play_temp, g["policy_rng"][side])
                    else:
                        chosen_idx = teacher_top1

                try:
                    b.choose_index(side, chosen_idx)
                except ValueError:
                    ref_arr = g["refused"][side]
                    if ref_arr is None or len(ref_arr) != dec["k"]:
                        ref_arr = np.zeros(dec["k"], dtype=bool)
                    ref_arr[chosen_idx] = True
                    g["refused"][side] = ref_arr
                    g["attempts"][side] += 1
                    if g["attempts"][side] >= 25:
                        g["active"] = False
                    continue

                g["refused"][side] = None
                g["attempts"][side] = 0
                if dec["is_preview"] and match_schedule is not None:
                    g[side + "_brought"] = [int(i) for i in dec["action_meta"][chosen_idx][1:4]]
                    if preview_anchors and dec["own_team"] in preview_anchors:
                        if not used_search or step_sres is None or step_sres.anchor_added is None:
                            raise RuntimeError("Missing scheduled preview anchor result")
                        g[side + "_anchor_added"] = step_sres.anchor_added
                if dec["is_search_side"]:
                    step_w = 0.0
                    step_q_gain = 0.0
                    if used_search and step_sres is not None:
                        tgt_probs, step_w, step_q_gain = build_distill_target(
                            raw_probs_t1,
                            step_sres.probs,
                            step_sres.action_q,
                            valid,
                            target_temp=target_temp,
                            q_gain_scale=q_gain_scale,
                            min_search_weight=min_search_weight,
                        )
                        step_root_val = float(step_sres.root_value)
                    else:
                        tgt_probs = raw_probs_t1
                        step_root_val = raw_value

                    search_top1 = int(np.argmax(np.where(valid, tgt_probs, -1.0)))
                    overrode = int(used_search and (search_top1 != teacher_top1))
                    f_it, f_ab, f_mv = target_encoder.extract_foe_targets(dec["ids"], dec["opp_team"])
                    g["side_steps"][side].append(
                        SearchDistillStep(
                            ids=dec["ids"],
                            mon_feat=dec["mon_feat"].astype(np.float16),
                            global_feat=dec["global_feat"].astype(np.float16),
                            action_meta=dec["action_meta"],
                            action_calc=dec["action_calc"].astype(np.float16),
                            valid_mask=valid,
                            target_probs=tgt_probs,
                            teacher_top1=teacher_top1,
                            search_top1=search_top1,
                            used_search=int(used_search),
                            overrode_prior=overrode,
                            preview=int(dec["is_preview"]),
                            root_value=step_root_val,
                            foe_item=f_it,
                            foe_spread=target_encoder.extract_spread_targets(dec["ids"], dec["opp_team"]),
                            foe_ability=f_ab,
                            foe_moves=f_mv,
                        )
                    )
                    if dec["is_preview"]:
                        preview_decisions += 1
                    elif dec["is_force_switch"]:
                        force_switch_decisions += 1
                    if used_search and step_sres is not None:
                        searched_decisions += 1
                        search_overrides += overrode
                        total_search_ms += float(step_sres.elapsed_ms)
                        total_leaf_evals += int(step_sres.leaf_evals)
                        total_worlds_built += int(step_sres.worlds_built)
                        total_q_gain += float(step_q_gain)
                        total_search_weight += float(step_w)
                        if dec["is_preview"]:
                            preview_searched += 1
                            preview_overrides += overrode
                            total_preview_search_ms += float(step_sres.elapsed_ms)
                        else:
                            if dec["is_force_switch"]:
                                force_switch_searched += 1
                                force_switch_overrides += overrode
                            if getattr(step_sres, "used_ply2", False):
                                ply2_triggered += 1
                            if getattr(step_sres, "used_ply3", False):
                                ply3_triggered += 1

        for g in wave_games:
            g_idx = g["g_idx"]
            b = g["b"]
            w_side = b.winner_side
            winner_side_int = 0 if w_side == "p1" else (1 if w_side == "p2" else None)
            if match_schedule is not None:
                if not b.ended and b.turn < turn_limit:
                    raise RuntimeError(f"Scheduled game {g_idx} stopped before completion or turn limit")
                scheduled_results.append({
                    "seed": int(match_schedule[g_idx][2]),
                    "p1_brought": g["p1_brought"],
                    "p2_brought": g["p2_brought"],
                    "winner_side": w_side,
                    "turns": int(b.turn),
                    "completed": bool(b.ended),
                    "status": "finished" if b.ended else "turn_limit",
                })
                if preview_anchors:
                    for key in ("p1_anchor_added", "p2_anchor_added"):
                        if key in g:
                            scheduled_results[-1][key] = g[key]
            total_turns += int(b.turn)
            total_filter_events += sum(int(sum(flt.obs_counts)) for flt in g["belief_filters"].values())

            single_search_side = g["single_search_side"]
            if single_search_side is not None:
                search_vs_raw_games += 1
                if w_side is None:
                    search_vs_raw_draws += 1
                    search_vs_raw_wins += 0.5
                elif w_side == single_search_side:
                    search_vs_raw_wins += 1.0
                else:
                    search_vs_raw_losses += 1

            for side in sorted(g["searching_sides"]):
                steps = g["side_steps"][side]
                if not steps:
                    continue
                final_gf: np.ndarray | None = None
                try:
                    tail_lines = b.log(side, g["seen"][side])
                    g["seen"][side] = b.log_len()
                    if tail_lines:
                        g["trackers"][side].feed(tail_lines)
                    g["trackers"][side].feed_battle(b)
                    _, _, final_gf = encode_tracker_state(
                        g["trackers"][side], False, False, teacher_v
                    )
                except Exception:
                    final_gf = None

                # At a scheduled cutoff no terminal result is available. Keep the Search value.
                blend = 0.0 if match_schedule is not None and not b.ended else value_z_blend
                buf.add_episode(
                    steps=steps,
                    winner_side_int=winner_side_int,
                    my_side_int=(0 if side == "p1" else 1),
                    final_global_feat=final_gf,
                    value_z_blend=blend,
                )

            if log_every > 0 and ((g_idx + 1) % log_every == 0 or g_idx + 1 == n_games):
                elapsed_now = round(time.perf_counter() - t_start, 2)
                prog = {
                    "collect_game": g_idx + 1,
                    "n_games": n_games,
                    "steps": buf.size,
                    "searched_steps": searched_decisions,
                    "override_rate": round(search_overrides / max(1, searched_decisions), 4),
                    "avg_search_ms": round(total_search_ms / max(1, searched_decisions), 2),
                    "elapsed_s": elapsed_now,
                }
                if search_vs_raw_games > 0:
                    prog["search_vs_raw_wr"] = round(search_vs_raw_wins / search_vs_raw_games, 4)
                print(json.dumps(prog), flush=True)

    if buf.size > 0:
        buf.finalize()
    wall_s = time.perf_counter() - t_start
    raw_totals: dict[str, Any] = {
        "games": int(n_games),
        "both_search_games": int(both_search_games),
        "search_vs_raw_games": int(search_vs_raw_games),
        "search_vs_raw_wins": float(search_vs_raw_wins),
        "search_vs_raw_losses": int(search_vs_raw_losses),
        "search_vs_raw_draws": int(search_vs_raw_draws),
        "total_steps": int(buf.size),
        "searched_steps": int(searched_decisions),
        "preview_steps": int(preview_decisions),
        "preview_searched": int(preview_searched),
        "preview_overrides": int(preview_overrides),
        "total_preview_search_ms": float(total_preview_search_ms),
        "force_switch_steps": int(force_switch_decisions),
        "force_switch_searched": int(force_switch_searched),
        "force_switch_overrides": int(force_switch_overrides),
        "ply2_triggered": int(ply2_triggered),
        "ply3_triggered": int(ply3_triggered),
        "search_overrides": int(search_overrides),
        "total_search_ms": float(total_search_ms),
        "total_filter_ms": float(total_filter_ms),
        "total_filter_events": int(total_filter_events),
        "total_leaf_evals": int(total_leaf_evals),
        "total_worlds_built": int(total_worlds_built),
        "total_q_gain": float(total_q_gain),
        "total_search_weight": float(total_search_weight),
        "total_turns": int(total_turns),
        "augmented_teams": int(augmented_teams),
        "intact_games": int(intact_games),
        "slots_shuffled": int(slots_shuffled),
        "slots_swapped": int(slots_swapped),
        "augment_fallbacks": int(augment_fallbacks),
    }
    if match_schedule is not None:
        raw_totals["scheduled_results"] = scheduled_results
    if _raw_totals_out is not None:
        _raw_totals_out.update(raw_totals)
    return buf, _format_collect_stats(
        raw_totals,
        wall_s,
        collect_workers=1,
        use_belief_filter=bool(search_cfg.use_belief_filter),
    )


_WORKER_STATE: dict[str, Any] = {}


def _distill_worker_init(cfg: dict[str, Any]) -> None:
    """Initialize one spawned collection worker process."""
    os.environ["RAYON_NUM_THREADS"] = str(max(1, int(cfg["rayon_threads"])))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    device = torch.device(cfg["device_str"])
    _configure_cuda_perf(device)

    import ninjask

    format_data = load_format_json(cfg["format_json"])
    teacher, _ = load_checkpoint(
        cfg["checkpoint"],
        map_location=device,
        npz_path=cfg["embeddings"],
        source_npz_path=cfg.get("source_embeddings"),
    )
    teacher.to(device)
    teacher.eval()

    options = cfg["options"]
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        options,
        device=device,
        battle_cls=ninjask.Battle,
        tracker_cls=ninjask.Tracker,
        batch_cls=ninjask.Batch,
        dex=ninjask.Dex.load(cfg["format_json"]),
        format_data=format_data,
        teacher_model=teacher,
        _helpers=_collection_helpers(
            format_data, options["human_teams"], options["ai_teams"], options["search_cfg"],
            options["use_set_catalog"], options["catalog_ai_weight"],
            options["set_shuffle_prob"], options["slot_swap_prob"],
        ),
    )


def _distill_worker_run_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one game chunk inside a spawned collection worker."""
    raw_out: dict[str, Any] = {}
    chunk_id = task.pop("chunk_id")
    buf, _ = collect_search_distill_data(
        **_WORKER_STATE, **task, log_every=0, _raw_totals_out=raw_out,
    )
    return {"chunk_id": chunk_id, "buf": buf.to_numpy_dict(), "raw": raw_out}


def collect_search_distill_data_multiprocess(
    *,
    checkpoint_path: str | Path,
    format_json_path: str | Path,
    embeddings_path: str | Path,
    source_embeddings_path: str | Path | None = None,
    human_teams: list[str],
    ai_teams: list[str],
    device: torch.device,
    search_cfg: SearchConfig,
    n_games: int,
    seed: int,
    n_workers: int,
    human_anchor_ratio: float = 0.20,
    same_team_ratio: float = 0.15,
    opponent_search_ratio: float = 0.5,
    play_temp: float = 0.35,
    target_temp: float = 0.35,
    q_gain_scale: float = 0.15,
    min_search_weight: float = 0.05,
    value_z_blend: float = 0.5,
    turn_limit: int = 120,
    log_every: int = 50,
    parallel_games: int = 128,
    preview_n_env: int = 2048,
    use_set_catalog: bool = False,
    catalog_ai_weight: float = -1.0,
    set_shuffle_prob: float = 0.0,
    slot_swap_prob: float = 0.0,
    intact_team_prob: float = 0.0,
    match_schedule: list[tuple[str, str, int]] | None = None,
    preview_anchors: dict[str, list[int]] | None = None,
) -> tuple[SearchDistillBuffer, dict[str, Any]]:
    """Collect search-distillation data in parallel across spawned worker processes."""
    _validate_preview_anchors(preview_anchors, match_schedule)
    if match_schedule is not None:
        _validate_match_schedule(
            match_schedule, n_games, search_cfg, turn_limit, opponent_search_ratio,
            use_set_catalog, set_shuffle_prob, slot_swap_prob,
        )
    t_start = time.perf_counter()
    workers = max(1, min(int(n_workers), max(1, int(n_games))))
    target_chunks = max(workers, min(int(n_games), workers * 2))
    chunk_size = max(1, min(int(parallel_games), math.ceil(int(n_games) / target_chunks)))

    tasks: list[dict[str, Any]] = []
    worker_preview_env = max(
        256, min(int(preview_n_env), int(math.ceil(int(preview_n_env) / workers)) * 2)
    )
    rem = int(n_games)
    chunk_id = 0
    while rem > 0:
        cnt = min(chunk_size, rem)
        tasks.append(
            {
                "chunk_id": chunk_id,
                "n_games": cnt,
                "seed": int(seed if match_schedule is not None else seed + chunk_id * 100003),
                "parallel_games": min(int(parallel_games), cnt),
                "preview_n_env": worker_preview_env,
            }
        )
        if match_schedule is not None:
            start = n_games - rem
            tasks[-1]["match_schedule"] = match_schedule[start:start + cnt]
            if preview_anchors:
                tasks[-1]["preview_anchors"] = {
                    t: preview_anchors[t] for a, b, _ in tasks[-1]["match_schedule"]
                    for t in (a, b) if t in preview_anchors
                }
        rem -= cnt
        chunk_id += 1

    rayon_threads = max(1, int(os.environ.get("SEARCH_WORKER_RAYON_THREADS") or ((os.cpu_count() or 1) // workers)))
    worker_cfg: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "format_json": str(format_json_path),
        "embeddings": str(embeddings_path),
        "source_embeddings": (str(source_embeddings_path) if source_embeddings_path else None),
        "device_str": str(device),
        "rayon_threads": rayon_threads,
        "options": {
            "human_teams": human_teams,
            "ai_teams": ai_teams,
            "search_cfg": search_cfg,
            "human_anchor_ratio": float(human_anchor_ratio),
            "same_team_ratio": float(same_team_ratio),
            "opponent_search_ratio": float(opponent_search_ratio),
            "play_temp": float(play_temp),
            "target_temp": float(target_temp),
            "q_gain_scale": float(q_gain_scale),
            "min_search_weight": float(min_search_weight),
            "value_z_blend": float(value_z_blend),
            "turn_limit": int(turn_limit),
            "use_set_catalog": bool(use_set_catalog),
            "catalog_ai_weight": float(catalog_ai_weight),
            "set_shuffle_prob": float(set_shuffle_prob),
            "slot_swap_prob": float(slot_swap_prob),
            "intact_team_prob": float(intact_team_prob),
        },
    }

    agg_raw: dict[str, Any] = {}
    chunk_bufs: list[dict[str, np.ndarray] | None] = [None] * len(tasks)
    chunk_results: dict[int, list[dict[str, Any]]] = {}
    next_log_at = int(log_every) if log_every > 0 else int(n_games) + 1

    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_distill_worker_init,
        initargs=(worker_cfg,),
    ) as pool:
        futs = [pool.submit(_distill_worker_run_chunk, tk) for tk in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            chunk_bufs[int(res["chunk_id"])] = res["buf"]
            rw = res["raw"]
            if match_schedule is not None:
                chunk_results[int(res["chunk_id"])] = rw["scheduled_results"]
            for k, value in rw.items():
                if k != "scheduled_results":
                    agg_raw[k] = agg_raw.get(k, 0) + value

            done_g = int(agg_raw["games"])
            if log_every > 0 and (done_g >= next_log_at or done_g == int(n_games)):
                while next_log_at <= done_g:
                    next_log_at += int(log_every)
                s_steps = int(agg_raw["searched_steps"])
                prog = {
                    "collect_game": done_g,
                    "n_games": int(n_games),
                    "steps": int(agg_raw["total_steps"]),
                    "searched_steps": s_steps,
                    "override_rate": round(int(agg_raw["search_overrides"]) / max(1, s_steps), 4),
                    "avg_search_ms": round(float(agg_raw["total_search_ms"]) / max(1, s_steps), 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                    "workers": workers,
                }
                if int(agg_raw["search_vs_raw_games"]) > 0:
                    prog["search_vs_raw_wr"] = round(
                        float(agg_raw["search_vs_raw_wins"]) / int(agg_raw["search_vs_raw_games"]), 4
                    )
                print(json.dumps(prog), flush=True)

    merged_buf = SearchDistillBuffer.from_numpy_dicts([b for b in chunk_bufs if b is not None])
    if match_schedule is not None:
        agg_raw["scheduled_results"] = [
            row for i in range(len(tasks)) for row in chunk_results[i]
        ]
    wall_s = time.perf_counter() - t_start
    return merged_buf, _format_collect_stats(
        agg_raw,
        wall_s,
        collect_workers=workers,
        use_belief_filter=bool(search_cfg.use_belief_filter),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Distill fair 1-ply lookahead search policies and values into a Poke-Zero network."
    )
    p.add_argument("--checkpoint", required=True, help="Teacher .pt checkpoint to search with & initialize student")
    p.add_argument("--format-json", required=True, help="Path to format JSON (e.g. gen9championsbssregmc.json)")
    p.add_argument("--embeddings", required=True, help="Path to pokezero-embeddings-*.npz")
    p.add_argument("--train-pool", required=True, help="Path to human teams pool (.txt)")
    p.add_argument("--save-dir", required=True, help="Directory for distilled.pt and distill_metrics.json")
    p.add_argument("--val-pool", default="", help="Optional validation teams pool (.txt) for post-distill eval")
    p.add_argument("--ladder-dir", default="", help="Optional Co-Evolution directory providing ladder_state.json")
    p.add_argument("--human-anchor-ratio", type=float, default=0.10, help="Human team fraction when ladder_dir is set")
    p.add_argument("--same-team-ratio", type=float, default=0.15, help="Mirror-match probability during search self-play")

    # Search collection
    p.add_argument("--games", type=int, default=500, help="Number of self-play games to collect")
    p.add_argument("--opponent-search-ratio", type=float, default=0.5, help="Fraction of games where both sides search")
    p.add_argument("--play-temp", type=float, default=0.35, help="Sampling temperature while playing distillation games")
    p.add_argument("--turn-limit", type=int, default=120)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--parallel-games", type=int, default=128, help="Number of concurrent self-play games per batched collection wave")
    p.add_argument("--preview-n-env", type=int, default=2048, help="Persistent Ninjask Batch env count for pooled Team Preview rollouts")
    p.add_argument(
        "--collect-workers",
        type=int,
        default=0,
        help="Worker processes for parallel search collection (0=auto, 1=single process)",
    )

    p.add_argument("--search-ply", type=int, default=1)
    p.add_argument("--search-worlds", type=int, default=8)
    p.add_argument("--preview-crn", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--preview-opp-eq-blend", type=float, default=0.60)
    p.add_argument("--use-preview-brought-prior", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--foe-brought-floor", type=float, default=0.30)
    p.add_argument("--search-force-switch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--set-shuffle-prob", type=float, default=0.0)
    p.add_argument("--slot-swap-prob", type=float, default=0.0)
    p.add_argument("--intact-team-prob", type=float, default=0.0)
    p.add_argument("--catalog-ai-weight", type=float, default=-1.0)
    p.add_argument("--ply2-max-me-root", type=int, default=3)
    p.add_argument("--ply2-max-opp-root", type=int, default=2)
    p.add_argument("--ply2-max-me-child", type=int, default=4)
    p.add_argument("--ply2-max-opp-child", type=int, default=3)
    p.add_argument("--ply2-q-margin", type=float, default=0.12)
    p.add_argument("--ply2-tactical-q-margin", type=float, default=0.28)
    p.add_argument("--ply3-endgame-max-alive", type=int, default=0)
    p.add_argument("--search-max-me", type=int, default=8)
    p.add_argument("--search-max-opp", type=int, default=4)
    p.add_argument(
        "--search-settle-turns",
        type=int,
        default=0,
        help="Extra greedy policy settling turns after 1-ply branch (Card-Zero leaf settling; 0=pure 1-ply)",
    )
    p.add_argument("--no-preview-search", action="store_true", help="Disable 3v3 rollout Team Preview search")
    p.add_argument("--search-preview-worlds", type=int, default=8, help="Determinized worlds for Team Preview search")
    p.add_argument("--search-preview-max-me", type=int, default=6, help="Candidate Team Preview orders kept for self")
    p.add_argument("--search-preview-max-opp", type=int, default=6, help="Candidate Team Preview orders kept for foe")
    p.add_argument("--search-preview-temp", type=float, default=0.25, help="Action temperature inside 3v3 preview rollouts")
    p.add_argument(
        "--search-me-kl",
        type=float,
        default=0.08,
        help="KL anchor weight on acting side toward policy prior (piKL-Hedge; 0.0 = unregularized)",
    )
    p.add_argument(
        "--search-opp-kl",
        type=float,
        default=0.50,
        help="KL anchor weight on opponent response toward opp prior (piKL-Hedge; 0.0 = worst-case minimax)",
    )
    p.add_argument("--search-opp-temp", type=float, default=0.5)
    p.add_argument("--search-belief-temp", type=float, default=0.8)
    p.add_argument("--no-search-belief", action="store_true")
    p.add_argument(
        "--use-belief-filter",
        action="store_true",
        help="Enable Sequential Bayesian OpponentBeliefFilter (B3) during 1-ply battle search",
    )
    p.add_argument(
        "--no-sample-foe-brought",
        action="store_true",
        help="Keep Ninjask preview-order fallback for unrevealed opponent bench in battle search",
    )
    p.add_argument(
        "--use-set-catalog",
        action="store_true",
        help="Sample realistic correlated opponent sets from OpponentSetCatalog built on train pools",
    )

    # Distillation optimization
    p.add_argument("--target-temp", type=float, default=0.35, help="Target sharpening temperature (<1 trims Hedge tail)")
    p.add_argument("--q-gain-scale", type=float, default=0.15, help="Q-gain scale mapped to full search trust-region weight")
    p.add_argument("--min-search-weight", type=float, default=0.05, help="Minimum search blend weight on routine turns")
    p.add_argument("--anchor-kl-coef", type=float, default=0.10, help="Teacher KL anchor on searched battle turns")
    p.add_argument("--non-search-weight", type=float, default=2.0, help="Teacher KL anchor weight on non-searched turns")
    p.add_argument("--value-z-blend", type=float, default=0.5, help="Blend between game outcome z and search root value")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--aux-coef", type=float, default=0.25)
    p.add_argument("--belief-coef", type=float, default=0.06)
    p.add_argument("--belief-bench-drop", type=float, default=0.0)
    p.add_argument("--id-l2-coef", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--max-kl", type=float, default=0.14, help="Stop early if epoch mean teacher-student KL exceeds this")

    p.add_argument(
        "--base-teacher-temp",
        type=float,
        default=1.0,
        help="Temperature applied to teacher target logits on non-searched steps (>1 softens crushed logits)",
    )
    p.add_argument(
        "--search-loss-weight",
        type=float,
        default=1.0,
        help="Loss weight applied to searched steps",
    )
    p.add_argument(
        "--preview-loss-weight",
        type=float,
        default=1.0,
        help="Extra loss multiplier applied to searched Team Preview steps",
    )
    p.add_argument(
        "--override-loss-weight",
        type=float,
        default=1.0,
        help="Extra policy loss multiplier on searched steps where search overrode teacher prior",
    )
    p.add_argument(
        "--lr-min",
        type=float,
        default=0.0,
        help="Cosine learning-rate floor (>0 enables cosine decay during distillation)",
    )
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Linear LR warmup epochs at the start of distillation",
    )

    p.add_argument("--hidden-dropout", type=float, default=None)
    p.add_argument("--text-dropout", type=float, default=None)
    p.add_argument("--id-dropout", type=float, default=None)

    # Optional fast post-distill eval
    p.add_argument("--eval-games", type=int, default=200)
    p.add_argument("--eval-temp", type=float, default=0.35)
    p.add_argument("--eval-n-env", type=int, default=200)

    p.add_argument("--seed", type=int, default=2028)
    p.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    tf32_enabled = _configure_cuda_perf(device)

    import ninjask

    if args.games <= 0:
        raise ValueError("--games must be positive")

    human_teams, ai_teams = load_mixed_team_pools(args.train_pool, args.ladder_dir)
    collect_workers = resolve_collect_workers(args.collect_workers, args.games, device)

    search_cfg = SearchConfig(
        ply=int(args.search_ply),
        worlds=args.search_worlds,
        samples_per_pair=1,
        max_me_actions=args.search_max_me,
        max_opp_actions=args.search_max_opp,
        me_kl=args.search_me_kl,
        opp_kl=args.search_opp_kl,
        opp_temp=args.search_opp_temp,
        use_belief=not args.no_search_belief,
        belief_temp=args.search_belief_temp,
        preview_search=not args.no_preview_search,
        preview_max_me=args.search_preview_max_me,
        preview_max_opp=args.search_preview_max_opp,
        preview_worlds=args.search_preview_worlds,
        preview_rollout_temp=args.search_preview_temp,
        preview_crn=bool(args.preview_crn),
        preview_opp_eq_blend=float(args.preview_opp_eq_blend),
        settle_turns=args.search_settle_turns,
        sample_foe_brought=not args.no_sample_foe_brought,
        use_belief_filter=bool(args.use_belief_filter),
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

    print(
        f"Search Distillation ready on {device}: teacher={args.checkpoint}, "
        f"human_teams={len(human_teams)}, ai_ladder_teams={len(ai_teams)}, games={args.games}, "
        f"worlds={search_cfg.worlds}, settle_turns={search_cfg.settle_turns}, "
        f"belief_filter={search_cfg.use_belief_filter}, "
        f"sample_foe_brought={search_cfg.sample_foe_brought}, "
        f"preview_search={search_cfg.preview_search} "
        f"(pw={search_cfg.preview_worlds}, {search_cfg.preview_max_me}x{search_cfg.preview_max_opp}), "
        f"me_kl={search_cfg.me_kl}, opp_kl={search_cfg.opp_kl}, "
        f"target_temp={args.target_temp}, workers={collect_workers}, tf32={tf32_enabled}",
        flush=True,
    )

    options = dict(
        human_teams=human_teams,
        ai_teams=ai_teams,
        device=device,
        search_cfg=search_cfg,
        n_games=args.games,
        seed=args.seed,
        human_anchor_ratio=args.human_anchor_ratio,
        same_team_ratio=args.same_team_ratio,
        opponent_search_ratio=args.opponent_search_ratio,
        play_temp=args.play_temp,
        target_temp=args.target_temp,
        q_gain_scale=args.q_gain_scale,
        min_search_weight=args.min_search_weight,
        value_z_blend=args.value_z_blend,
        turn_limit=args.turn_limit,
        log_every=args.log_every,
        parallel_games=args.parallel_games,
        preview_n_env=args.preview_n_env,
        use_set_catalog=bool(args.use_set_catalog),
        catalog_ai_weight=float(args.catalog_ai_weight),
        set_shuffle_prob=float(args.set_shuffle_prob),
        slot_swap_prob=float(args.slot_swap_prob),
        intact_team_prob=float(args.intact_team_prob),
    )
    teacher, _ = load_checkpoint(args.checkpoint, map_location="cpu", npz_path=args.embeddings)
    teacher.eval()
    if collect_workers > 1:
        buf, collect_stats = collect_search_distill_data_multiprocess(
            checkpoint_path=args.checkpoint,
            format_json_path=args.format_json,
            embeddings_path=args.embeddings,
            n_workers=collect_workers,
            **options,
        )
    else:
        buf, collect_stats = collect_search_distill_data(
            battle_cls=ninjask.Battle,
            tracker_cls=ninjask.Tracker,
            batch_cls=ninjask.Batch,
            dex=ninjask.Dex.load(args.format_json),
            format_data=load_format_json(args.format_json),
            teacher_model=teacher.to(device),
            **options,
        )
    if not buf.size:
        raise ValueError("No distillation samples collected")

    teacher.to(device)
    student, _ = load_checkpoint(args.checkpoint, map_location=device, npz_path=args.embeddings)
    student.to(device)

    if any(x is not None for x in (args.hidden_dropout, args.text_dropout, args.id_dropout)):
        student.set_dropout(
            hidden_dropout=args.hidden_dropout,
            text_dropout=args.text_dropout,
            id_dropout=args.id_dropout,
        )

    optimizer, _ = _make_adamw(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay, device=device
    )

    rng = np.random.default_rng(args.seed + 1)
    epoch_logs = train_search_distill(
        student=student,
        teacher=teacher,
        optimizer=optimizer,
        buf=buf,
        epochs=args.epochs,
        batch_size=args.batch_size,
        anchor_kl_coef=args.anchor_kl_coef,
        non_search_weight=args.non_search_weight,
        base_teacher_temp=args.base_teacher_temp,
        search_loss_weight=args.search_loss_weight,
        preview_loss_weight=args.preview_loss_weight,
        override_loss_weight=args.override_loss_weight,
        lr_min=args.lr_min,
        warmup_epochs=args.warmup_epochs,
        value_coef=args.value_coef,
        aux_coef=args.aux_coef,
        belief_coef=args.belief_coef,
        belief_bench_drop=float(args.belief_bench_drop),
        id_l2_coef=args.id_l2_coef,
        max_grad_norm=args.max_grad_norm,
        max_kl=args.max_kl,
        rng=rng,
        device=device,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    distilled_path = save_dir / "distilled.pt"

    post_eval: dict[str, Any] = {}
    if args.val_pool and Path(args.val_pool).is_file() and args.eval_games > 0:
        val_teams = _load_teams(args.val_pool)
        n_env_ev = min(int(args.eval_n_env), max(2, int(args.eval_games)))
        dex = ninjask.Dex.load(args.format_json)
        for name, kind, greedy, offset in (
            ("vs_teacher_greedy", "snapshot", True, 50000),
            ("vs_teacher_temp", "snapshot", False, 60000),
            ("vs_heuristic_greedy", "heuristic", True, 70000),
        ):
            post_eval[name] = evaluate_agent(
                batch_cls=ninjask.Batch,
                dex=dex,
                model=student,
                teams=val_teams,
                opponent_kind=kind,
                opponent_model=teacher if kind == "snapshot" else None,
                n_games=args.eval_games,
                n_env=n_env_ev,
                seed=args.seed + offset,
                device=device,
                greedy=greedy,
                temperature=args.eval_temp,
                turn_limit=args.turn_limit,
            )
    # Keep earlier checkpoint and metrics keys readable by existing consumers.
    metrics = {
        "fresh_student": False,
        "base_collect": {"games": 0, "total_steps": 0},
        "collect": collect_stats,
        "epochs": epoch_logs,
        "post_eval": post_eval,
    }
    save_checkpoint(
        distilled_path, student,
        extra={"source_teacher": args.checkpoint, "ladder_dir": args.ladder_dir, **metrics},
    )
    summary = {"checkpoint": str(distilled_path), "teacher": args.checkpoint, **metrics}
    (save_dir / "distill_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Inference-time simultaneous-move search from public tracker information.

Single decisions enter the same preview or turn pipeline as batched matches.
World construction, model priors, rollout evaluation and equilibrium solving
live in the corresponding search_* modules. No live opponent state is read.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
import warnings
from typing import Any

import numpy as np
import torch

from pokezero import search_payoff
from pokezero.model import PokeZeroNet, encode_tracker_state, model_obs_version
from pokezero.search_belief import (
    BeliefSampler, CandidateSet as CandidateSet, OpponentSetCatalog as OpponentSetCatalog,
    _aggregate_opp_preview_orders, _extract_foe_brought_info, _parse_packed_team_cached,
    _parse_preview_choice_indices as _parse_preview_choice_indices, _read_tracker_view,
    _sample_foe_brought_sets,
    build_conditioned_foe_brought_weights as build_conditioned_foe_brought_weights,
    canonical_team_key as canonical_team_key, champions_spe_stat as champions_spe_stat,
    detect_foe_lead_idx as detect_foe_lead_idx,
)
from pokezero.search_leaves import (
    _eval_leaf_values_batched, _resolve_opp_force_switch, _run_leaf_batch_settle_and_eval,
    _settle_and_eval_leaves_batched,
)
from pokezero.search_network import (
    _amp_settings, _batch_me_priors_multi, _batch_opp_priors_multi,
    _is_force_switch_choices, _softmax_masked as _softmax_masked,
)
from pokezero.search_payoff import (
    _finalize_1ply_payoff_mats, _pack_payoff_solve_spec, _unpack_payoff_solve_result,
)
from pokezero.search_preview import (
    _PREVIEW_BATCH_CACHE as _PREVIEW_BATCH_CACHE, _build_preview_opp_cands,
    _include_preview_anchor, _preview_policy_uniforms as _preview_policy_uniforms,
    _run_preview_rollouts_batched, select_preview_candidates,
    validate_preview_anchor as validate_preview_anchor,
)
from pokezero.teams import ParsedMon, to_id

_USE_RUST_LEAF_BATCH = True


_PIVOT_MOVE_IDS = frozenset(
    {"uturn", "voltswitch", "flipturn", "partingshot", "teleport", "batonpass", "chillyreception", "shedtail"}
)
_PLY2_TACTICAL_MOVES = _PIVOT_MOVE_IDS | frozenset(
    {
        # Protection / stall
        "protect",
        "detect",
        "kingsshield",
        "spikyshield",
        "banefulbunker",
        "obstruct",
        "silktrap",
        "burningbulwark",
        "endure",
        # Trick Room & field control
        "trickroom",
        "tailwind",
        # Disruption / lock / mindgames
        "encore",
        "taunt",
        "substitute",
        "yawn",
        "disable",
        "destinybond",
        "perishsong",
        "painsplit",
        "leechseed",
        "trick",
        "switcheroo",
        "suckerpunch",
        "fakeout",
        "thunderclap",
        "upperhand",
        # Setup boosting moves
        "swordsdance",
        "nastyplot",
        "dragondance",
        "calmmind",
        "bulkup",
        "quiverdance",
        "shellsmash",
        "irondefense",
        "acidarmor",
        "amnesia",
        "curse",
        "bellydrum",
        "agility",
        "rockpolish",
        "coil",
        "shiftgear",
        "tidyup",
        "cosmicpower",
        "cottonguard",
        "workup",
        "growth",
        "honeclaws",
        "howl",
        "tailglow",
        "geomancy",
        "clangoroussoul",
        "victorydance",
        "takeheart",
        "shelter",
        "trailblaze",
        "flamecharge",
    }
)


@dataclasses.dataclass
class SearchConfig:
    """Configuration for fair 1-ply / selective k-ply lookahead & 3v3 Team Preview search."""

    ply: int = 1
    worlds: int = 8
    samples_per_pair: int = 1
    max_me_actions: int = 8
    max_opp_actions: int = 4
    me_kl: float = 0.08
    opp_kl: float = 0.50
    opp_temp: float = 0.5
    use_belief: bool = True
    belief_temp: float = 0.8
    preview_search: bool = True
    preview_max_me: int = 6
    preview_max_opp: int = 6
    preview_worlds: int = 8
    preview_rollout_temp: float = 0.25
    preview_rollout_turns: int = 80
    preview_crn: bool = False
    preview_opp_eq_blend: float = 0.60
    settle_turns: int = 0
    sample_foe_brought: bool = True
    use_belief_filter: bool = False
    use_preview_brought_prior: bool = False
    foe_brought_uniform_floor: float = 0.30
    search_force_switch: bool = False
    ply2_max_me_root: int = 3
    ply2_max_opp_root: int = 2
    ply2_max_me_child: int = 4
    ply2_max_opp_child: int = 3
    ply2_q_margin: float = 0.12
    ply2_tactical_q_margin: float = 0.28
    ply2_me_kl: float = 0.12
    ply2_group_by_public_obs: bool = True
    ply3_endgame_max_alive: int = 0
    ply3_max_me: int = 2
    ply3_max_opp: int = 2
    ply3_max_me_child: int = 3
    ply3_max_opp_child: int = 2
    ply3_me_kl: float = 0.15
    leaf_eval_chunk_size: int = 8192


@dataclasses.dataclass
class SearchResult:
    """Output of a single ``search_1ply_decision`` / batch search call."""

    chosen_idx: int
    probs: np.ndarray
    root_value: float
    action_q: np.ndarray
    used_search: bool
    overrode_prior: bool
    worlds_built: int
    leaf_evals: int
    elapsed_ms: float
    used_ply2: bool = False
    used_ply3: bool = False
    opp_preview_orders: dict[tuple[int, tuple[int, ...]], float] | None = None
    anchor_added: bool | None = None


def _power_sharpen(probs: np.ndarray, valid: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Sharpen an existing probability distribution ``p^(1/temp)`` strictly over ``valid``."""
    n = len(probs)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    valid_b = np.asarray(valid, dtype=bool)
    if not valid_b.any():
        return np.full(n, 1.0 / n, dtype=np.float32)

    p = np.where(valid_b, np.clip(np.asarray(probs, dtype=np.float64), 0.0, None), 0.0)
    t = float(temp)
    if t <= 1e-6:
        best = int(np.argmax(np.where(valid_b, p, -1.0)))
        out = np.zeros(n, dtype=np.float32)
        out[best] = 1.0
        return out

    pos = valid_b & (p > 1e-12)
    if not pos.any():
        cnt = int(valid_b.sum())
        return np.where(valid_b, 1.0 / max(1, cnt), 0.0).astype(np.float32)

    if abs(t - 1.0) <= 1e-6:
        s = float(p.sum())
        if not math.isfinite(s) or s <= 0.0:
            cnt = int(valid_b.sum())
            return np.where(valid_b, 1.0 / max(1, cnt), 0.0).astype(np.float32)
        return (p / s).astype(np.float32)

    inv_t = 1.0 / t
    log_p = np.full(n, -1e9, dtype=np.float64)
    log_p[pos] = np.log(p[pos]) * inv_t
    max_lp = float(log_p[pos].max())
    exps = np.where(pos, np.exp(np.clip(log_p - max_lp, -40.0, 0.0)), 0.0)
    s = float(exps.sum())
    if not math.isfinite(s) or s <= 0.0:
        cnt = int(valid_b.sum())
        return np.where(valid_b, 1.0 / max(1, cnt), 0.0).astype(np.float32)
    return (exps / s).astype(np.float32)


def _sample_action_index(
    probs: np.ndarray,
    valid: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
    tie_scores: np.ndarray | None = None,
) -> int:
    if temperature <= 1e-6:
        p_valid = np.where(valid, probs, -1.0)
        p_max = float(p_valid.max())
        if tie_scores is not None:
            near_best = np.flatnonzero(valid & (p_valid >= p_max - 1e-4))
            if len(near_best) > 1:
                q_sub = np.where(np.isfinite(tie_scores[near_best]), tie_scores[near_best], -1e9)
                return int(near_best[int(np.argmax(q_sub))])
        return int(np.argmax(p_valid))

    p = np.where(valid, np.clip(probs.astype(np.float64), 0.0, None), 0.0)
    s = float(p.sum())
    if not math.isfinite(s) or s <= 0.0:
        valid_idx = np.flatnonzero(valid)
        return int(rng.choice(valid_idx))
    p /= s
    return int(rng.choice(len(p), p=p))


def select_me_candidates(
    valid_mask: np.ndarray,
    prior_probs: np.ndarray,
    action_meta: np.ndarray,
    action_calc: np.ndarray,
    max_actions: int,
) -> np.ndarray:
    """Select candidate root actions, always preserving lethal/KO attacks & top switch."""
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return valid_idx
    if max_actions <= 0 or len(valid_idx) <= max_actions:
        order = np.argsort(prior_probs[valid_idx])[::-1]
        return valid_idx[order]

    selected: list[int] = []
    seen: set[int] = set()

    def add_idx(idx: int) -> None:
        if idx not in seen and len(selected) < max_actions:
            seen.add(idx)
            selected.append(idx)

    # 1. Always preserve non-immune damaging attacks with high KO probability (>= 0.50),
    #    max damaging attack, top switch, and top distinct status moves (Card-Zero diversity).
    ko_attacks: list[tuple[float, float, float, int]] = []
    best_dmg_att: tuple[float, float, int] | None = None
    switches: list[tuple[float, int]] = []
    status_by_slot: dict[int, tuple[float, int, int]] = {}
    for idx in valid_idx:
        i = int(idx)
        k = int(action_meta[i, 0])
        if k in (1, 3) and action_calc[i, 3] > 0.5 and action_calc[i, 4] < 0.5:
            ko_p = float(action_calc[i, 9])
            dmg_e = float(action_calc[i, 6])
            if ko_p >= 0.50:
                ko_attacks.append((ko_p, dmg_e, float(prior_probs[i]), i))
            cand_dmg = (dmg_e, float(prior_probs[i]), i)
            if best_dmg_att is None or cand_dmg > best_dmg_att:
                best_dmg_att = cand_dmg
        elif k == 1 and action_calc[i, 3] < 0.5:
            mslot = int(action_meta[i, 3])
            is_mega = 1 if int(action_meta[i, 4]) > 0 else 0
            st_cand = (float(prior_probs[i]), is_mega, i)
            prev_st = status_by_slot.get(mslot)
            if prev_st is None or st_cand > prev_st:
                status_by_slot[mslot] = st_cand
        elif k == 2:
            switches.append((float(prior_probs[i]), i))

    ko_attacks.sort(reverse=True)
    status_moves = sorted(status_by_slot.values(), reverse=True)
    if ko_attacks:
        add_idx(ko_attacks[0][3])
    if best_dmg_att is not None:
        add_idx(best_dmg_att[2])
    if switches:
        switches.sort(reverse=True)
        add_idx(switches[0][1])
    if status_moves:
        add_idx(status_moves[0][2])

    max_ko_slots = max(1, max_actions // 2)
    for _, _, _, i in ko_attacks[1:max_ko_slots]:
        add_idx(i)
    if max_actions >= 6 and len(status_moves) > 1:
        add_idx(status_moves[1][2])

    # Fill remaining budget strictly by policy prior descending
    prior_order = valid_idx[np.argsort(prior_probs[valid_idx])[::-1]]
    for idx in prior_order:
        if len(selected) >= max_actions:
            break
        add_idx(int(idx))

    return np.asarray(selected, dtype=np.int64)


def select_opp_candidates(
    opp_probs: np.ndarray,
    opp_meta: np.ndarray | None,
    opp_calc: np.ndarray | None,
    max_opp_actions: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select top opponent responses while preserving likely-KO attacks."""
    n = len(opp_probs)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    valid = np.ones(n, dtype=bool)
    if max_opp_actions <= 0 or n <= max_opp_actions:
        idx = np.argsort(opp_probs)[::-1]
    elif opp_meta is not None and opp_calc is not None:
        idx = select_me_candidates(valid, opp_probs, opp_meta, opp_calc, max_opp_actions)
    else:
        idx = np.argsort(opp_probs)[::-1][:max_opp_actions]

    sub_p = np.clip(opp_probs[idx].astype(np.float64), 0.0, None)
    s = float(sub_p.sum())
    if not math.isfinite(s) or s <= 0.0:
        sub_p = np.full(len(idx), 1.0 / len(idx), dtype=np.float32)
    else:
        sub_p = (sub_p / s).astype(np.float32)
    return idx.astype(np.int64), sub_p


def _prepare_root_pairs(
    choices: list[list[str]],
    probs: list[np.ndarray | None],
    meta: list[np.ndarray | None],
    calc: list[np.ndarray | None],
    *,
    n_me: int,
    max_opp_actions: int,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[list[list[str | None]], list[np.ndarray], list[list[int]], list[np.ndarray], list[np.ndarray]]:
    """Prepare opponent responses and common rollout seeds for one decision."""
    candidates: list[list[str | None]] = []
    priors: list[np.ndarray] = []
    for actions, p, m, c in zip(choices, probs, meta, calc, strict=True):
        choices_i, prior = _responses(actions, p, m, c, max_opp_actions)
        candidates.append(choices_i)
        priors.append(prior)

    seeds = [
        [int(rng.integers(1, 2**31 - 1)) for _ in range(n_samples)]
        for _ in candidates
    ]
    sums = [np.zeros((n_me, len(row)), dtype=np.float64) for row in candidates]
    counts = [np.zeros((n_me, len(row)), dtype=np.int32) for row in candidates]
    return candidates, priors, seeds, sums, counts


def solve_payoff_matrix_full(
    world_matrices: list[np.ndarray],
    world_opp_priors: list[np.ndarray],
    me_prior: np.ndarray,
    n_iters: int = 120,
    me_kl: float = 0.0,
    opp_kl: float = 0.0,
    prior_eps: float = 0.01,
    world_weights: np.ndarray | list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, list[np.ndarray], np.ndarray]:
    """Solve a weighted Bayesian W-world 2-player zero-sum game via piKL-OMWU.

    Returns ``(pi_nash, q_nash, root_val, world_opp_eq, world_vals)``.
    """
    return search_payoff.solve(
        world_matrices, world_opp_priors, me_prior, n_iters, me_kl, opp_kl,
        prior_eps, world_weights, use_rust=_USE_RUST_LEAF_BATCH,
    )


@dataclasses.dataclass
class _Root:
    """One simultaneous-move payoff game, indexed by world, own and opposing move."""
    index: int
    item: dict[str, Any]
    candidates: np.ndarray
    matrices: list[np.ndarray]
    opp_priors: list[np.ndarray]
    leaves: int
    preview: tuple | None = None
    anchor_added: bool | None = None
    used_ply2: bool = False
    used_ply3: bool = False

    def solve_args(self):
        return self.matrices, self.opp_priors, self.item["prior_probs"][self.candidates]

    def sample(self, solution, cfg, temperature, rng):
        pi, q, value, opp_eq, _ = solution
        orders = None
        if self.preview is not None:
            choices, priors, indices = self.preview
            orders = _aggregate_opp_preview_orders(
                choices, priors, opp_temp=cfg.opp_temp, world_opp_indices=indices,
                world_opp_eq=opp_eq, eq_blend=cfg.preview_opp_eq_blend,
            )
        n = len(self.item["legal_choices"])
        probs = np.zeros(n, dtype=np.float32)
        scores = np.full(n, np.nan, dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        probs[self.candidates] = pi
        scores[self.candidates] = q
        mask[self.candidates] = True
        p = _power_sharpen(probs, mask, temp=temperature) if temperature > 1e-6 else probs
        chosen = _sample_action_index(p, mask, temperature, self.item.get("rng") or rng, tie_scores=scores)
        best = np.argmax(np.where(self.item["valid_mask"], self.item["prior_probs"], -1.0))
        return SearchResult(
            chosen_idx=chosen, probs=probs, root_value=float(value), action_q=scores,
            used_search=True, overrode_prior=chosen != int(best), worlds_built=len(self.matrices),
            leaf_evals=self.leaves, elapsed_ms=0.0, used_ply2=self.used_ply2, used_ply3=self.used_ply3,
            opp_preview_orders=orders, anchor_added=self.anchor_added,
        )


def _solve_roots(roots, cfg):
    """Finish all solves before sampling, so a backend retry cannot advance the RNG."""
    if _USE_RUST_LEAF_BATCH and len(roots) > 1:
        try:
            import ninjask

            specs = [
                _pack_payoff_solve_spec(*r.solve_args(), me_kl=cfg.me_kl, opp_kl=cfg.opp_kl)
                for r in roots
            ]
            return [_unpack_payoff_solve_result(row) for row in ninjask.solve_payoff_matrices_batch(specs)]
        except (ImportError, AttributeError, RuntimeError, ValueError):
            pass
    return [
        solve_payoff_matrix_full(
            world_matrices=r.matrices, world_opp_priors=r.opp_priors,
            me_prior=r.item["prior_probs"][r.candidates], me_kl=cfg.me_kl, opp_kl=cfg.opp_kl,
        ) for r in roots
    ]


def _finish_batch(results, items, fallback, t0):
    elapsed = (time.perf_counter() - t0) * 1000.0
    per_search = elapsed / max(1, sum(r is not None and r.used_search for r in results))
    for i, r in enumerate(results):
        if r is None:
            results[i] = fallback(items[i])
        elif r.used_search:
            r.elapsed_ms = per_search
    return results


def _patch_world_own_sets(
    w_b: Any,
    side: str,
    own_mons: list[ParsedMon],
    battle_cls: Any,
    dex: Any,
    seed: int,
) -> Any:
    """Restore own side's true EVs and nature in ``w_b`` so simulated Mega Evolution preserves stats."""
    if not own_mons or battle_cls is None or dex is None or not hasattr(w_b, "projection") or not hasattr(battle_cls, "from_projection"):
        return w_b
    try:
        proj = json.loads(w_b.projection())
        my_idx = 0 if side == "p1" else 1
        sides = proj.get("sides")
        if not isinstance(sides, list) or len(sides) < 2:
            return w_b
        changed = False
        mons_list = sides[my_idx].get("pokemon")
        if isinstance(mons_list, list):
            by_sp: dict[str, ParsedMon] = {}
            by_nick: dict[str, ParsedMon] = {}
            for pm in own_mons:
                sp_k = to_id(pm.species)
                if sp_k and sp_k not in by_sp:
                    by_sp[sp_k] = pm
                nk_k = to_id(pm.nickname)
                if nk_k and nk_k not in by_nick:
                    by_nick[nk_k] = pm

            for mon_obj in mons_list:
                if not isinstance(mon_obj, dict):
                    continue
                matched: ParsedMon | None = None
                for key in (mon_obj.get("species"), mon_obj.get("baseSpecies"), mon_obj.get("setSpecies")):
                    if key:
                        matched = by_sp.get(to_id(str(key)))
                        if matched is not None:
                            break
                if matched is None and mon_obj.get("name"):
                    matched = by_nick.get(to_id(str(mon_obj["name"])))
                if matched is None or len(matched.points) != 6:
                    continue

                set_obj = mon_obj.setdefault("set", {})
                set_obj["nature"] = matched.nature or "Serious"
                pts = matched.points
                set_obj["evs"] = {
                    "hp": int(pts[0]),
                    "atk": int(pts[1]),
                    "def": int(pts[2]),
                    "spa": int(pts[3]),
                    "spd": int(pts[4]),
                    "spe": int(pts[5]),
                }
                changed = True

        if not changed:
            return w_b
        patched = battle_cls.from_projection(dex, json.dumps(proj, ensure_ascii=False), int(seed))
        patched.set_logging(False)
        return patched
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        return w_b


@torch.no_grad()
def _prepare_world_build_specs(
    *,
    tracker: Any,
    side: str,
    ids_row: np.ndarray,
    mon_tokens: torch.Tensor,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cfg: SearchConfig,
    belief_sampler: BeliefSampler | None,
    rng: np.random.Generator,
    n_worlds: int,
    belief_logits_np: tuple[np.ndarray, ...] | None = None,
    own_packed_team: str | None = None,
    patch_own_mega: bool = True,
    belief_filter: Any | None = None,
    foe_brought_weights: dict[tuple[int, ...], float] | None = None,
    is_force_switch: bool = False,
    expected_legal_choices: list[str] | None = None,
    exclude_team_key: str | None = None,
) -> tuple[
    list[tuple[str | None, list[int] | None, int, bool, list[str] | None]],
    tuple[np.ndarray, ...] | None,
    bool,
]:
    """Prepare determinized world assumptions & RNG seeds cleanly for Rust or Python building."""
    if (
        belief_logits_np is None
        and cfg.use_belief
        and belief_sampler is not None
        and belief_sampler.available
        and model.config.use_belief_head
    ):
        use_amp, amp_dtype = _amp_settings(mon_tokens.device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            b_out = model.predict_opponent_belief(mon_tokens, tables)
        if b_out is not None:
            belief_logits_np = tuple(x.float().cpu().numpy() for x in b_out)

    should_patch_own = bool(patch_own_mega and own_packed_team)

    use_belief_sampling = bool(cfg.use_belief and belief_sampler is not None and belief_sampler.available)
    need_view = cfg.sample_foe_brought or use_belief_sampling
    tracker_view = _read_tracker_view(tracker) if need_view else None

    n_w = max(1, int(n_worlds))
    brought_per_world: list[list[int] | None] = [None] * n_w
    if cfg.sample_foe_brought:
        b_info = _extract_foe_brought_info(tracker, tracker_view=tracker_view)
        if b_info is not None:
            seen_idx, unseen_idx, foe_team_size = b_info
            brought_per_world = _sample_foe_brought_sets(
                seen_idx, unseen_idx, foe_team_size, n_w, rng, combo_weights=foe_brought_weights
            )

    filter_asms: list[str] | None = None
    if belief_filter is not None and getattr(belief_filter, "initialized", False):
        filter_asms = belief_filter.sample_world_assumptions(
            tracker, n_w, rng, brought_per_world=brought_per_world
        )

    exp_legal = list(expected_legal_choices) if expected_legal_choices is not None else None
    specs: list[tuple[str | None, list[int] | None, int, bool, list[str] | None]] = []
    for w_idx in range(n_w):
        w_seed = int(rng.integers(1, 2**31 - 1))
        w_brought = brought_per_world[w_idx]
        asm_json: str | None = None
        if filter_asms is not None and w_idx < len(filter_asms):
            asm_json = filter_asms[w_idx]
            if belief_logits_np is not None and len(belief_logits_np) == 5 and belief_sampler is not None:
                asm_json = belief_sampler.apply_filtered_spreads(asm_json, ids_row, belief_logits_np,
                                                                tracker_view, w_idx, rng)
        elif use_belief_sampling and belief_sampler is not None:
            asm_json = belief_sampler.sample_assumptions_json(
                ids_row=ids_row,
                belief_logits=belief_logits_np,
                world_idx=w_idx,
                rng=rng,
                belief_temp=cfg.belief_temp,
                brought=w_brought,
                tracker_view=tracker_view,
                exclude_team_key=exclude_team_key,
            )
        elif w_brought is not None:
            asm_json = json.dumps({"brought": [int(x) for x in w_brought]}, ensure_ascii=False)
        specs.append((asm_json, w_brought, w_seed, bool(is_force_switch), exp_legal if is_force_switch else None))

    return specs, belief_logits_np, should_patch_own


@torch.no_grad()
def _sample_search_worlds(
    *,
    tracker: Any,
    side: str,
    ids_row: np.ndarray,
    mon_tokens: torch.Tensor,
    action_meta: np.ndarray,
    valid_mask: np.ndarray,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cfg: SearchConfig,
    belief_sampler: BeliefSampler | None,
    rng: np.random.Generator,
    n_worlds: int,
    belief_logits_np: tuple[np.ndarray, ...] | None = None,
    own_packed_team: str | None = None,
    battle_cls: Any | None = None,
    dex: Any | None = None,
    patch_own_mega: bool = True,
    belief_filter: Any | None = None,
    foe_brought_weights: dict[tuple[int, ...], float] | None = None,
    is_force_switch: bool = False,
    expected_legal_choices: list[str] | None = None,
    exclude_team_key: str | None = None,
) -> tuple[list[Any], tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Sample determinized ``Tracker.world`` instances strictly from ``tracker``'s view."""
    use_rust_build = False
    # A switch interrupt needs the remaining action queue. The JSON
    # projection used by the Python leaf evaluator cannot encode that queue.
    if _USE_RUST_LEAF_BATCH or is_force_switch:
        try:
            import ninjask

            use_rust_build = (
                hasattr(ninjask, "build_worlds_batch")
                and isinstance(tracker, ninjask.Tracker)
                and (battle_cls is None or battle_cls is ninjask.Battle)
            )
        except Exception:
            use_rust_build = False

    if is_force_switch and not use_rust_build:
        # JSON projections lose pending commands. Fall back to the policy
        # instead of evaluating a switch in an impossible, empty turn.
        return [], belief_logits_np

    specs, belief_logits_np, should_patch_own = _prepare_world_build_specs(
        tracker=tracker,
        side=side,
        ids_row=ids_row,
        mon_tokens=mon_tokens,
        model=model,
        tables=tables,
        cfg=cfg,
        belief_sampler=belief_sampler,
        rng=rng,
        n_worlds=n_worlds,
        belief_logits_np=belief_logits_np,
        own_packed_team=own_packed_team,
        patch_own_mega=patch_own_mega,
        belief_filter=belief_filter,
        foe_brought_weights=foe_brought_weights,
        is_force_switch=is_force_switch,
        expected_legal_choices=expected_legal_choices,
        exclude_team_key=exclude_team_key,
    )

    if use_rust_build:
        import ninjask

        own_team_arg = [own_packed_team if should_patch_own else None]
        rust_specs = [
            (0, 0 if should_patch_own else None, asm_json, w_brought, w_seed, fs_flag, exp_l)
            for (asm_json, w_brought, w_seed, fs_flag, exp_l) in specs
        ]
        built = ninjask.build_worlds_batch([tracker], own_team_arg, rust_specs)
        return [w for w in built if w is not None], belief_logits_np

    own_mons = list(_parse_packed_team_cached(own_packed_team)) if should_patch_own else []
    worlds: list[Any] = []
    for asm_json, w_brought, w_seed, _fs_flag, _exp_l in specs:
        w_b = None
        used_belief_json = asm_json is not None and (
            belief_filter is not None and getattr(belief_filter, "initialized", False)
            or bool(cfg.use_belief and belief_sampler is not None and belief_sampler.available)
        )
        if asm_json is not None:
            try:
                w_b = tracker.world(asm_json, w_seed)
            except (ValueError, RuntimeError):
                w_b = None
        if w_b is None and w_brought is not None and used_belief_json:
            try:
                w_b = tracker.world(
                    json.dumps({"brought": [int(x) for x in w_brought]}, ensure_ascii=False),
                    w_seed,
                )
            except (ValueError, RuntimeError):
                w_b = None
        if w_b is None:
            try:
                w_b = tracker.world(None, w_seed)
            except (ValueError, RuntimeError):
                w_b = None
        if w_b is not None and not w_b.ended:
            if own_mons:
                w_b = _patch_world_own_sets(w_b, side, own_mons, battle_cls, dex, w_seed)
            if not w_b.ended and w_b.needs_choice(side):
                worlds.append(w_b)
    return worlds, belief_logits_np


def _batch_fallback(
    it: dict[str, Any],
    temperature: float,
    rng: np.random.Generator,
    worlds_built: int = 0,
    leaf_evals: int = 0,
) -> SearchResult:
    """Use the item's policy and RNG when a batched search has no usable result."""
    legal_choices = it["legal_choices"]
    valid_mask = it["valid_mask"]
    prior_probs = it["prior_probs"]
    prior_value = float(it["prior_value"])
    k_all = len(legal_choices)
    prior_best = int(np.argmax(np.where(valid_mask, prior_probs, -1.0))) if k_all > 0 else 0
    nan_q = np.full((k_all,), np.nan, dtype=np.float32)
    chosen = _sample_action_index(prior_probs, valid_mask, temperature, it.get("rng") or rng) if k_all > 0 else 0
    return SearchResult(
        chosen_idx=chosen,
        probs=prior_probs.astype(np.float32, copy=False),
        root_value=prior_value,
        action_q=nan_q,
        used_search=False,
        overrode_prior=(chosen != prior_best),
        worlds_built=worlds_built,
        leaf_evals=leaf_evals,
        elapsed_ms=0.0,
    )


@torch.no_grad()
def search_1ply_decision(
    *,
    tracker: Any,
    opp_public_tracker: Any | None,
    side: str,
    legal_choices: list[str],
    valid_mask: np.ndarray,
    prior_probs: np.ndarray,
    prior_value: float,
    action_meta: np.ndarray,
    action_calc: np.ndarray,
    ids_row: np.ndarray,
    mon_tokens: torch.Tensor,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    cfg: SearchConfig,
    belief_sampler: BeliefSampler | None,
    rng: np.random.Generator,
    temperature: float = 0.0,
    is_preview: bool = False,
    is_force_switch: bool = False,
    belief_logits_np: tuple[np.ndarray, ...] | None = None,
    own_packed_team: str | None = None,
    battle_cls: Any | None = None,
    dex: Any | None = None,
    batch_cls: Any | None = None,
    belief_filter: Any | None = None,
    foe_brought_weights: dict[tuple[int, ...], float] | None = None,
    exclude_team_key: str | None = None,
) -> SearchResult:
    """Run one search, sharing the batched decision logic and its information constraints."""
    item = dict(
        tracker=tracker, opp_public_tracker=opp_public_tracker, side=side,
        legal_choices=legal_choices, valid_mask=valid_mask, prior_probs=prior_probs,
        prior_value=prior_value, action_meta=action_meta, action_calc=action_calc,
        ids_row=ids_row, mon_tokens=mon_tokens, belief_logits_np=belief_logits_np,
        own_packed_team=own_packed_team, belief_filter=belief_filter,
        foe_brought_weights=foe_brought_weights, is_force_switch=is_force_switch,
        exclude_team_key=exclude_team_key,
    )
    options = dict(
        model=model, tables=tables, device=device, cfg=cfg, belief_sampler=belief_sampler,
        rng=rng, temperature=temperature, battle_cls=battle_cls, dex=dex,
    )
    if is_preview:
        return search_preview_decisions_batch([item], batch_cls=batch_cls, **options)[0]
    # Interactive 1-ply counted nonterminal leaves before settling and evaluated
    # them in Python. Keep that convention (and exact floating-point decisions).
    return search_1ply_decisions_batch([item], **options, _python_leaves=cfg.ply == 1)[0]


@torch.no_grad()
def search_preview_decisions_batch(
    items: list[dict[str, Any]],
    *,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    cfg: SearchConfig,
    belief_sampler: BeliefSampler | None,
    rng: np.random.Generator,
    temperature: float = 0.0,
    battle_cls: Any | None = None,
    batch_cls: Any | None = None,
    dex: Any | None = None,
    rollout_n_env: int = 1536,
    profile: dict[str, float] | None = None,
) -> list[SearchResult]:
    """Batch-run Team Preview 3v3 rollouts & piKL-OMWU across many concurrent games."""
    n_items = len(items)
    if n_items == 0:
        return []
    if profile is not None:
        profile["pv_decisions"] = profile.get("pv_decisions", 0.0) + float(n_items)

    t0 = time.perf_counter()
    results: list[SearchResult | None] = [None] * n_items

    def _make_fallback(it: dict[str, Any], worlds_built: int = 0) -> SearchResult:
        if it.get("preview_anchor") is not None:
            raise RuntimeError("Anchored preview requires a successful Search")
        return _batch_fallback(it, temperature, rng, worlds_built)

    use_amp, amp_dtype = _amp_settings(device)
    n_worlds = min(max(1, int(cfg.worlds)), max(1, int(cfg.preview_worlds)))

    eligible: list[dict[str, Any]] = []
    all_worlds: list[Any] = []
    all_opp_sides: list[str] = []
    all_opp_trackers: list[Any | None] = []

    for idx_i, it in enumerate(items):
        legal_choices = it["legal_choices"]
        valid_mask = it["valid_mask"]
        prior_probs = it["prior_probs"]
        own_packed_team = it.get("own_packed_team")
        k_all = len(legal_choices)
        if (
            cfg.ply <= 0
            or not cfg.preview_search
            or not own_packed_team
            or battle_cls is None
            or batch_cls is None
            or dex is None
            or belief_sampler is None
            or not belief_sampler.available
            or k_all == 0
            or int(valid_mask.sum()) <= 1
        ):
            results[idx_i] = _make_fallback(it)
            continue

        me_cands = select_preview_candidates(
            valid_mask=valid_mask,
            prior_probs=prior_probs,
            legal_choices=legal_choices,
            max_actions=cfg.preview_max_me,
        )
        if len(me_cands) == 0:
            results[idx_i] = _make_fallback(it)
            continue

        anchor_added = None
        if it.get("preview_anchor") is not None:
            me_cands, anchor_added = _include_preview_anchor(me_cands, it)

        belief_logits_np = it.get("belief_logits_np")
        if belief_logits_np is None and cfg.use_belief and model.config.use_belief_head:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                b_out = model.predict_opponent_belief(it["mon_tokens"], tables)
            if b_out is not None:
                belief_logits_np = tuple(x.float().cpu().numpy() for x in b_out)

        side = it["side"]
        opp_side = "p2" if side == "p1" else "p1"
        valid_worlds: list[Any] = []
        world_teams: list[tuple[str, str]] = []
        b_logits_for_sample = belief_logits_np if cfg.use_belief else None
        ex_key = it.get("exclude_team_key")
        item_rng = it.get("rng") or rng
        for w_idx in range(n_worlds):
            opp_pk = belief_sampler.sample_foe_packed_team(
                ids_row=it["ids_row"],
                belief_logits=b_logits_for_sample,
                world_idx=w_idx,
                rng=item_rng,
                belief_temp=cfg.belief_temp,
                exclude_team_key=ex_key,
            )
            if not opp_pk:
                continue
            w_seed = int(item_rng.integers(1, 2**31 - 1))
            t1, t2 = (own_packed_team, opp_pk) if side == "p1" else (opp_pk, own_packed_team)
            try:
                w_b = battle_cls(dex, t1, t2, w_seed)
                if hasattr(w_b, "set_logging"):
                    w_b.set_logging(False)
            except (ValueError, RuntimeError):
                continue
            if not w_b.ended and w_b.needs_choice(opp_side):
                valid_worlds.append(w_b)
                world_teams.append((own_packed_team, opp_pk))

        if not valid_worlds:
            warnings.warn(
                "search_preview_decisions_batch: no valid Team Preview worlds built",
                RuntimeWarning,
                stacklevel=2,
            )
            results[idx_i] = _make_fallback(it)
            continue

        w_start = len(all_worlds)
        all_worlds.extend(valid_worlds)
        all_opp_sides.extend([opp_side] * len(valid_worlds))
        all_opp_trackers.extend([it.get("opp_public_tracker")] * len(valid_worlds))
        w_end = len(all_worlds)

        eligible.append(
            {
                "idx": idx_i,
                "item": it,
                "side": side,
                "me_cands": me_cands,
                "anchor_added": anchor_added,
                "world_teams": world_teams,
                "w_start": w_start,
                "w_end": w_end,
                "n_worlds": len(valid_worlds),
            }
        )

    if eligible and all_worlds:
        if profile is not None:
            _tpw = time.perf_counter()
            profile["pv_world_build_s"] = profile.get("pv_world_build_s", 0.0) + (_tpw - t0)
        world_opp_all, world_opp_raw_p, _, _ = _batch_opp_priors_multi(
            worlds=all_worlds,
            opp_sides=all_opp_sides,
            opp_public_trackers=all_opp_trackers,
            model=model,
            tables=tables,
            device=device,
            opp_temp=cfg.opp_temp,
            is_preview=True,
            include_calc=False, use_rust=_USE_RUST_LEAF_BATCH,
        )
        if profile is not None:
            profile["pv_opp_prior_s"] = profile.get("pv_opp_prior_s", 0.0) + (time.perf_counter() - _tpw)

        all_rollouts: list[tuple[str, str, int, int, int]] = []
        all_rollout_sides: list[str] = []
        all_rollout_refs: list[tuple[int, int, int, int]] = []
        item_payoffs: list[list[np.ndarray]] = []
        item_opp_priors: list[list[np.ndarray]] = []
        item_opp_indices: list[list[list[int]]] = []
        item_leaf_counts: list[int] = []

        for e_pos, el in enumerate(eligible):
            ws, we = el["w_start"], el["w_end"]
            w_opp_idx, w_opp_pri = _build_preview_opp_cands(
                world_opp_all[ws:we], world_opp_raw_p[ws:we], cfg.preview_max_opp
            )
            item_opp_indices.append(w_opp_idx)
            me_cands = el["me_cands"]
            side = el["side"]
            prior_val = float(el["item"]["prior_value"])
            item_rng = el["item"].get("rng") or rng
            payoff_mats: list[np.ndarray] = []
            ro_count = 0
            for w_i, (my_pk, opp_pk) in enumerate(el["world_teams"]):
                n_o = len(w_opp_idx[w_i])
                payoff_mats.append(np.full((len(me_cands), n_o), prior_val, dtype=np.float64))
                world_r_seed = int(item_rng.integers(1, 2**31 - 1)) if cfg.preview_crn else None
                for ci, me_idx_np in enumerate(me_cands):
                    me_pv_idx = int(me_idx_np)
                    for oj, opp_pv_idx in enumerate(w_opp_idx[w_i]):
                        r_seed = world_r_seed if world_r_seed is not None else int(item_rng.integers(1, 2**31 - 1))
                        if side == "p1":
                            all_rollouts.append((my_pk, opp_pk, me_pv_idx, opp_pv_idx, r_seed))
                        else:
                            all_rollouts.append((opp_pk, my_pk, opp_pv_idx, me_pv_idx, r_seed))
                        all_rollout_sides.append(side)
                        all_rollout_refs.append((e_pos, w_i, ci, oj))
                        ro_count += 1
            item_payoffs.append(payoff_mats)
            item_opp_priors.append(w_opp_pri)
            item_leaf_counts.append(ro_count)

        if all_rollouts:
            if profile is not None:
                profile["pv_rollouts"] = profile.get("pv_rollouts", 0.0) + float(len(all_rollouts))
            try:
                rollout_scores = _run_preview_rollouts_batched(
                    all_rollouts,
                    side=all_rollout_sides,
                    model=model,
                    tables=tables,
                    batch_cls=batch_cls,
                    dex=dex,
                    device=device,
                    temperature=cfg.preview_rollout_temp,
                    turn_limit=cfg.preview_rollout_turns,
                    n_env=rollout_n_env,
                    profile=profile,
                )
            except Exception as exc:
                warnings.warn(
                    f"search_preview_decisions_batch rollouts failed: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                for el in eligible:
                    results[el["idx"]] = _make_fallback(el["item"], el["n_worlds"])
                eligible = []
            else:
                for (e_pos, w_i, ci, oj), sc in zip(all_rollout_refs, rollout_scores):
                    item_payoffs[e_pos][w_i][ci, oj] = float(sc)

        roots = []
        for pos, el in enumerate(eligible):
            if not item_leaf_counts[pos]:
                results[el["idx"]] = _make_fallback(el["item"], el["n_worlds"])
                continue
            rows = slice(el["w_start"], el["w_end"])
            roots.append(_Root(
                el["idx"], el["item"], el["me_cands"], item_payoffs[pos],
                item_opp_priors[pos], item_leaf_counts[pos],
                preview=(world_opp_all[rows], world_opp_raw_p[rows], item_opp_indices[pos]),
                anchor_added=el["anchor_added"],
            ))
        if roots:
            start = time.perf_counter()
            for root, solved in zip(roots, _solve_roots(roots, cfg), strict=True):
                results[root.index] = root.sample(solved, cfg, temperature, rng)
            if profile is not None:
                profile["pv_omwu_s"] = profile.get("pv_omwu_s", 0.0) + (time.perf_counter() - start)

    return _finish_batch(results, items, _make_fallback, t0)


def _hp_band_4(mon: dict[str, Any]) -> int:
    """Coarse 4-band HP state aligned with Focus Sash/Multiscale (100%) & pinch items (<=25%)."""
    hp = float(mon.get("hp") or 0)
    maxhp = float(mon.get("maxhp") or 0)
    if bool(mon.get("fainted")) or hp <= 0.0:
        return 0
    if maxhp > 0.0:
        if hp >= maxhp:
            return 3
        if (100.0 * hp / maxhp) <= 25.0:
            return 1
    return 2


def _extract_public_turn_sig(
    me_lines: list[str] | str | None,
    t_me: Any,
    side: str,
    is_fs_2: bool,
    me_legal_2: list[str],
) -> tuple[Any, ...]:
    """Build a strictly public Turn-2/3 observation key (move order + 4-band HP + foe reveals)."""
    me_prefix = str(side)
    opp_prefix = "p2" if side == "p1" else "p1"
    own_sig: Any = None
    foe_sig: Any = None
    tv = _read_tracker_view(t_me)
    if isinstance(tv, dict):
        tv_sides = tv.get("sides")
        if isinstance(tv_sides, list) and len(tv_sides) >= 2:
            tv_me_idx = 0 if tv.get("me") == "p1" else 1
            tv_foe_idx = 1 - tv_me_idx
            for m in (tv_sides[tv_me_idx] or {}).get("pokemon") or ():
                if isinstance(m, dict) and m.get("slot") == 0:
                    own_sig = (str(m.get("species") or ""), bool(m.get("fainted")), _hp_band_4(m))
                    break
            for m in (tv_sides[tv_foe_idx] or {}).get("pokemon") or ():
                if isinstance(m, dict) and m.get("slot") == 0:
                    foe_sig = (str(m.get("species") or ""), bool(m.get("fainted")), _hp_band_4(m))
                    break

    events: list[tuple[str, ...]] = []
    if isinstance(me_lines, str):
        lines_iter = me_lines.splitlines()
    else:
        lines_iter = list(me_lines or ())
    for raw_line in lines_iter:
        if not raw_line.startswith("|"):
            continue
        parts = raw_line.split("|")
        if len(parts) < 3:
            continue
        tag = parts[1]
        if tag in ("move", "switch", "drag", "faint", "-item", "-enditem", "-ability", "-activate"):
            actor = parts[2].strip()
            if actor.startswith(me_prefix):
                if tag == "move":
                    events.append(("me_move",))
                elif tag == "faint":
                    events.append(("me_faint",))
            elif actor.startswith(opp_prefix):
                if tag == "move" and len(parts) >= 4:
                    events.append(("move", to_id(parts[3])))
                elif tag in ("switch", "drag") and len(parts) >= 4:
                    events.append((tag, to_id(parts[3].split(",")[0])))
                elif tag == "faint":
                    events.append(("faint",))
                elif len(parts) >= 4:
                    events.append((tag, to_id(parts[3])))

    return (own_sig, foe_sig, tuple(events), bool(is_fs_2), tuple(me_legal_2))


def _count_public_total_alive(tracker: Any) -> int | None:
    """Count total remaining alive Pokemon across both sides from public ``tracker.view()``."""
    tv = _read_tracker_view(tracker)
    if not isinstance(tv, dict):
        return None
    tv_sides = tv.get("sides")
    if not isinstance(tv_sides, list) or len(tv_sides) < 2:
        return None
    total = 0
    for s_obj in tv_sides[:2]:
        if not isinstance(s_obj, dict):
            return None
        mons = s_obj.get("pokemon")
        if not isinstance(mons, list):
            return None
        t_size = int(s_obj.get("teamSize") or 0)
        if t_size <= 0:
            t_size = 3 if len(mons) >= 3 else len(mons)
        fainted = sum(1 for m in mons if isinstance(m, dict) and bool(m.get("fainted")))
        total += max(0, t_size - fainted)
    return int(total)


def _has_tactical_top_cand(
    top_me_local: np.ndarray,
    me_cands: np.ndarray,
    q_1: np.ndarray,
    action_meta: np.ndarray,
    action_calc: np.ndarray,
    world0: Any,
    side: str,
    tac_q_margin: float,
) -> bool:
    """Return True if a true 2-turn-coupled tactical move sits within ``tac_q_margin`` of Q_best."""
    if len(top_me_local) == 0:
        return False
    q_best = float(q_1[int(top_me_local[0])])
    act_moves: list[dict[str, Any]] = []
    try:
        req = json.loads(world0.request(side) or "{}")
        active_arr = req.get("active")
        if isinstance(active_arr, list) and active_arr and isinstance(active_arr[0], dict):
            mvs = active_arr[0].get("moves")
            if isinstance(mvs, list):
                act_moves = mvs
    except Exception:
        act_moves = []

    for ci_np in top_me_local:
        ci = int(ci_np)
        if (q_best - float(q_1[ci])) > float(tac_q_margin):
            continue
        orig_i = int(me_cands[ci])
        kind = int(action_meta[orig_i, 0])
        if kind == 2:
            # Never trigger 2-ply solely on a routine switch outside the Q-gap gate
            continue
        if kind in (1, 3):
            m_slot = int(action_meta[orig_i, 3])
            if 0 <= m_slot < len(act_moves):
                m_id = to_id(str((act_moves[m_slot] or {}).get("id") or ""))
                if m_id in _PLY2_TACTICAL_MOVES:
                    return True
    return False


def _turn_worlds(items, cfg, model, tables, belief_sampler, rng, battle_cls, dex, results, fallback):
    """Generate the same assumptions for native and Python worlds in input order."""
    native = False
    if _USE_RUST_LEAF_BATCH:
        try:
            import ninjask
            native = (
                hasattr(ninjask, "build_worlds_batch")
                and (battle_cls is None or battle_cls is ninjask.Battle)
                and all(isinstance(it["tracker"], ninjask.Tracker) for it in items)
            )
        except ImportError:
            pass

    entries, trackers, specs, team_ids = [], [], [], {}
    for index, it in enumerate(items):
        forced = bool(it.get("is_force_switch"))
        legal = it["legal_choices"]
        mask = it["valid_mask"]
        if cfg.ply <= 0 or (forced and not cfg.search_force_switch) or not legal or int(mask.sum()) <= 1:
            results[index] = fallback(it)
            continue
        candidates = select_me_candidates(
            valid_mask=mask, prior_probs=it["prior_probs"], action_meta=it["action_meta"],
            action_calc=it["action_calc"], max_actions=cfg.max_me_actions,
        )
        side, own = it["side"], it.get("own_packed_team")
        args = dict(
            tracker=it["tracker"], side=side, ids_row=it["ids_row"], mon_tokens=it["mon_tokens"],
            model=model, tables=tables, cfg=cfg, belief_sampler=belief_sampler, rng=it.get("rng") or rng,
            n_worlds=cfg.worlds, belief_logits_np=it.get("belief_logits_np"), own_packed_team=own,
            belief_filter=it.get("belief_filter"), foe_brought_weights=it.get("foe_brought_weights"),
            is_force_switch=forced, expected_legal_choices=legal, exclude_team_key=it.get("exclude_team_key"),
        )
        entry = dict(idx=index, item=it, side=side, opp_side="p2" if side == "p1" else "p1",
                     is_fs=forced, me_cands=candidates)
        if native:
            prepared, _, patch_own = _prepare_world_build_specs(**args)
            team = team_ids.setdefault(own, len(team_ids)) if patch_own and own else None
            start = len(specs)
            specs.extend((len(trackers), team, *spec) for spec in prepared)
            trackers.append(it["tracker"])
            entry["rows"] = slice(start, len(specs))
        else:
            worlds, _ = _sample_search_worlds(
                **args, action_meta=it["action_meta"], valid_mask=mask, battle_cls=battle_cls, dex=dex,
            )
            if not worlds or not len(candidates):
                results[index] = fallback(it)
                continue
            entry["worlds"] = worlds
        entries.append(entry)

    if native and specs:
        built = ninjask.build_worlds_batch(trackers, list(team_ids), specs)
        for el in entries:
            el["worlds"] = [w for w in built[el.pop("rows")] if w is not None]
            if not el["worlds"] or not len(el["me_cands"]):
                results[el["idx"]] = fallback(el["item"])
        entries = [el for el in entries if results[el["idx"]] is None]
    elif native:
        entries = []

    all_worlds, all_sides, all_trackers = [], [], []
    for el in entries:
        worlds = el["worlds"]
        el["w_start"] = len(all_worlds)
        all_worlds.extend(worlds)
        el["w_end"] = len(all_worlds)
        all_sides.extend([el["opp_side"]] * len(worlds))
        all_trackers.extend([el["item"].get("opp_public_tracker")] * len(worlds))
    return entries, all_worlds, all_sides, all_trackers


def _evaluate_native_roots(
    eligible, all_worlds, settle_turns, obs_v, model, tables, device, profile, leaf_chunk,
    item_sum_mats, item_cnt_mats, item_leaf_counts,
):
    import ninjask

    me_trackers_pool = [el["item"]["tracker"] for el in eligible]
    opp_trackers_pool = [el["item"].get("opp_public_tracker") for el in eligible]
    specs: list[tuple[int, int, int | None, int, str, str | None, int, int]] = []
    spec_refs: list[tuple[int, int, int, int]] = []

    for e_pos, el in enumerate(eligible):
        it = el["item"]
        side = el["side"]
        side_int = 0 if side == "p1" else 1
        opp_pub_tr = opp_trackers_pool[e_pos]
        opp_tr_idx = e_pos if isinstance(opp_pub_tr, ninjask.Tracker) else None
        legal_choices = it["legal_choices"]
        me_cands = el["me_cands"]
        worlds = el["worlds"]
        ws = el["w_start"]
        world_sample_seeds = el["world_sample_seeds"]
        w_opp_cands = el["w_opp_cands"]

        for w_i in range(len(worlds)):
            g_w = ws + w_i
            och_cands = w_opp_cands[w_i]
            for ci, me_idx_np in enumerate(me_cands):
                me_choice = legal_choices[int(me_idx_np)]
                for oj, opp_choice in enumerate(och_cands):
                    for seed in world_sample_seeds[w_i]:
                        specs.append(
                            (
                                g_w,
                                e_pos,
                                opp_tr_idx,
                                side_int,
                                me_choice,
                                opp_choice,
                                int(seed),
                                settle_turns,
                            )
                        )
                        spec_refs.append((e_pos, w_i, ci, oj))

    if specs:
        if profile is not None:
            _t_fork = time.perf_counter()
        lb = ninjask.LeafBatch.fork_and_step(
            all_worlds, me_trackers_pool, opp_trackers_pool, specs
        )
        if profile is not None:
            profile["bt_leaf_fork_s"] = profile.get("bt_leaf_fork_s", 0.0) + (time.perf_counter() - _t_fork)
        status_np, term_np, eval_idx_np, eval_vals_np = _run_leaf_batch_settle_and_eval(
            lb, obs_v, model, tables, device, chunk_size=leaf_chunk, profile=profile
        )
        for l_i_np in np.flatnonzero(status_np == 1):
            l_i = int(l_i_np)
            e_pos, w_i, ci, oj = spec_refs[l_i]
            item_sum_mats[e_pos][w_i][ci, oj] += float(term_np[l_i])
            item_cnt_mats[e_pos][w_i][ci, oj] += 1
        for pos_k, l_i_np in enumerate(eval_idx_np):
            l_i = int(l_i_np)
            e_pos, w_i, ci, oj = spec_refs[l_i]
            item_sum_mats[e_pos][w_i][ci, oj] += float(eval_vals_np[pos_k])
            item_cnt_mats[e_pos][w_i][ci, oj] += 1
            item_leaf_counts[e_pos] += 1


@dataclasses.dataclass
class _Position:
    """One sampled battle with two distinct public information histories."""
    sim: Any
    side: str
    tracker: Any
    opp_tracker: Any
    opp_public: Any
    legal: list[str]
    opp_actions: list[str | None]
    seeds: list[int]

    @property
    def opp_side(self):
        return "p2" if self.side == "p1" else "p1"

    def step(self, own, opp, seed, resolve_switch):
        sim = self.sim.copy()
        sim.reseed(seed)
        sim.set_logging(True)
        start = int(sim.log_len())
        try:
            sim.choose(self.side, own)
            if opp is not None and not sim.ended and sim.needs_choice(self.opp_side):
                sim.choose(self.opp_side, opp)
        except ValueError:
            return None, start
        if resolve_switch and not sim.ended and not sim.needs_choice(self.side) and sim.needs_choice(self.opp_side):
            _resolve_opp_force_switch(sim, self.opp_side, self.opp_public, start)
        return sim, start

    def value(self, sim):
        winner = sim.winner_side
        return 1.0 if winner == self.side else (-1.0 if winner == self.opp_side else 0.0)


def _advance(tracker, sim, side, start):
    if tracker is None:
        return None, []
    tr = tracker.copy()
    lines = sim.log(side, start)
    if lines:
        tr.feed(lines)
    tr.feed_battle(sim)
    return tr, lines


def _root_positions(el):
    it = el["item"]
    public = it.get("opp_public_tracker")
    for world, choices, seeds in zip(el["worlds"], el["w_opp_cands"], el["world_sample_seeds"], strict=True):
        yield _Position(world, el["side"], it["tracker"], public, public, it["legal_choices"], choices, seeds)


def _evaluate_positions(groups, settle_turns, model, tables, device):
    """Shared Python leaf backend. Each sample has a unique reference, even under CRN."""
    obs_v = model_obs_version(model)
    refs, leaves, ids, mons, globs = [], [], [], [], []
    evaluated = []
    for positions, candidates, sums, counts in groups:
        before = len(refs)
        for pos, total, count in zip(positions, sums, counts, strict=True):
            for i, action in enumerate(candidates):
                for j, opp in enumerate(pos.opp_actions):
                    for seed in pos.seeds:
                        sim, start = pos.step(pos.legal[int(action)], opp, seed, settle_turns <= 0)
                        if sim is None:
                            continue
                        if sim.ended:
                            total[i, j] += pos.value(sim)
                            count[i, j] += 1
                            continue
                        tracker, _ = _advance(pos.tracker, sim, pos.side, start)
                        if settle_turns > 0:
                            public, _ = _advance(pos.opp_tracker, sim, pos.opp_side, start)
                            cursor = int(sim.log_len())
                            leaves.append(dict(
                                ref=len(refs), sim=sim, side=pos.side, opp_side=pos.opp_side,
                                t_me=tracker, t_opp=public, seen_me=cursor, seen_opp=cursor,
                                opp_pub_tr=pos.opp_public, target_turn=int(getattr(sim, "turn", 0)) + settle_turns,
                            ))
                        else:
                            forced = _is_force_switch_choices(sim.legal_choices(pos.side))
                            row = encode_tracker_state(tracker, False, forced, obs_v)
                            ids.append(row[0])
                            mons.append(row[1])
                            globs.append(row[2])
                        refs.append((total, count, i, j))
        evaluated.append(len(refs) - before)
    if not refs:
        return evaluated
    if settle_turns > 0:
        values = _settle_and_eval_leaves_batched(
            leaves, settle_turns=settle_turns, model=model, tables=tables, device=device,
        ).items()
    else:
        values = enumerate(_eval_leaf_values_batched(ids, mons, globs, model, tables, device))
    for key, v in values:
        total, count, i, j = refs[key]
        total[i, j] += float(v)
        count[i, j] += 1
    return evaluated


@dataclasses.dataclass
class _Child:
    """One observation after stepping a specific parent payoff cell."""
    parent: int
    world: int
    row: int
    col: int
    pos: _Position
    signature: tuple
    weight: float
    forced: bool
    prior: np.ndarray | None = None
    value: float = 0.0
    meta: np.ndarray | None = None
    calc: np.ndarray | None = None
    opp_prior: np.ndarray | None = None


def _expand(parent, positions, candidates, rows, response, priors, matrices, max_opp, weights):
    """Revisit the first common seed of each promising cell and preserve public histories."""
    for w, pos in enumerate(positions):
        eq = response[w] if w < len(response) else priors[w]
        actions = pos.opp_actions
        cols = np.argsort(eq)[::-1][:min(len(actions), max(1, int(max_opp)))]
        for row in rows:
            i = int(row)
            own = pos.legal[int(candidates[i])]
            for col in cols:
                j = int(col)
                sim, start = pos.step(own, actions[j], pos.seeds[0], True)
                if sim is None:
                    continue
                if sim.ended:
                    matrices[w][i, j] = pos.value(sim)
                    continue
                if not sim.needs_choice(pos.side):
                    continue
                legal = list(sim.legal_choices(pos.side))
                if not legal:
                    continue
                tracker, lines = _advance(pos.tracker, sim, pos.side, start)
                public, _ = _advance(pos.opp_tracker, sim, pos.opp_side, start)
                forced = _is_force_switch_choices(legal)
                sig = _extract_public_turn_sig(lines, tracker, pos.side, forced, legal)
                probability = float(eq[j]) if j < len(eq) else 1.0 / len(actions)
                # Roots carry a uniform world distribution. Below them we inherit
                # the parent's reach probability, including its previous response.
                weight = probability / len(matrices) if weights is None else probability * weights[w]
                child = _Position(sim, pos.side, tracker, public, pos.opp_public, legal, [], [])
                yield _Child(parent, w, i, j, child, sig, max(1e-6, weight), forced)


def _responses(actions, probs, meta, calc, limit):
    if probs is None:
        # A pending switch can leave the opponent with no decision.
        choices = list(actions[:max(1, limit)]) or [None]
        return choices, np.full(len(choices), 1.0 / len(choices), dtype=np.float32)
    indices, prior = select_opp_candidates(probs, meta, calc, limit)
    return [actions[int(j)] for j in indices], prior


def _group_children(children, cfg, max_opp, model, tables, device):
    """Only indistinguishable worlds with the same own history may share a decision."""
    positions = [ch.pos for ch in children]
    sims = [pos.sim for pos in positions]
    prior, value, meta, calc = _batch_me_priors_multi(
        sims=sims, me_trackers=[p.tracker for p in positions], sides=[p.side for p in positions],
        is_fs_list=[ch.forced for ch in children], model=model, tables=tables,
        device=device, use_rust=_USE_RUST_LEAF_BATCH,
    )
    actions, prob, opp_meta, opp_calc = _batch_opp_priors_multi(
        worlds=sims, opp_sides=[p.opp_side for p in positions],
        opp_public_trackers=[p.opp_tracker for p in positions],
        model=model, tables=tables, device=device, opp_temp=cfg.opp_temp, is_preview=False,
        include_calc=True, use_rust=_USE_RUST_LEAF_BATCH,
    )
    groups = {}
    for i, ch in enumerate(children):
        if prior[i] is None or meta[i] is None or calc[i] is None:
            continue
        ch.prior, ch.value, ch.meta, ch.calc = prior[i], float(value[i]), meta[i], calc[i]
        ch.pos.opp_actions, ch.opp_prior = _responses(actions[i], prob[i], opp_meta[i], opp_calc[i], max_opp)
        key = (ch.parent, ch.row, ch.signature) if cfg.ply2_group_by_public_obs else i
        groups.setdefault(key, []).append(ch)
    return list(groups.values())


@dataclasses.dataclass
class _Group:
    """Simultaneous subgame over worlds compatible with one observation."""
    children: list[_Child]
    root: int
    candidates: np.ndarray
    prior: np.ndarray
    sums: list[np.ndarray]
    counts: list[np.ndarray]
    matrices: list[np.ndarray] | None = None
    solution: tuple | None = None

    @classmethod
    def prepare(cls, children, root, limit, rng):
        first = children[0]
        n = len(first.pos.legal)
        prior = np.zeros(n, dtype=np.float64)
        calc = np.zeros_like(first.calc, dtype=np.float64)
        mass = 0.0
        for ch in children:
            mass += ch.weight
            prior += ch.weight * np.asarray(ch.prior, dtype=np.float64)
            if ch.calc.shape == calc.shape:
                calc += ch.weight * np.asarray(ch.calc, dtype=np.float64)
            ch.pos.seeds = [int(rng.integers(1, 2**31 - 1))]
        prior /= mass
        calc /= mass
        actions = select_me_candidates(
            valid_mask=np.ones(n, dtype=bool), prior_probs=prior.astype(np.float32),
            action_meta=first.meta, action_calc=calc.astype(np.float32), max_actions=limit,
        )
        shapes = [(len(actions), len(ch.pos.opp_actions)) for ch in children]
        return cls(children, root, actions, prior[actions].astype(np.float32),
                   [np.zeros(shape, np.float64) for shape in shapes],
                   [np.zeros(shape, np.int32) for shape in shapes])

    def solve(self, me_kl, opp_kl):
        self.solution = solve_payoff_matrix_full(
            world_matrices=self.matrices, world_opp_priors=[c.opp_prior for c in self.children],
            me_prior=self.prior, n_iters=60, me_kl=me_kl, opp_kl=opp_kl,
            world_weights=[c.weight for c in self.children],
        )


def _refine(children, parents, roots, cfg, model, tables, device, rng, *, third=False):
    """Batch one frontier, optionally refine the endgame, then back up each world's value."""
    if not children:
        return
    if third:
        me_limit, opp_limit, kl = cfg.ply3_max_me_child, cfg.ply3_max_opp_child, cfg.ply3_me_kl
    else:
        me_limit, opp_limit, kl = cfg.ply2_max_me_child, cfg.ply2_max_opp_child, cfg.ply2_me_kl

    groups = []
    for members in _group_children(children, cfg, opp_limit, model, tables, device):
        parent = members[0].parent
        root = parents[parent].root if third else parent
        stream = roots[root].item.get("rng") or rng
        groups.append(_Group.prepare(members, root, me_limit, stream))

    settle = max(0, int(cfg.settle_turns) - (2 if third else 1))
    jobs = [([ch.pos for ch in g.children], g.candidates, g.sums, g.counts) for g in groups]
    evaluations = _evaluate_positions(jobs, settle, model, tables, device)
    next_children = []
    for idx, (group, count) in enumerate(zip(groups, evaluations, strict=True)):
        root = roots[group.root]
        root.leaves += count
        group.matrices, valid = _finalize_1ply_payoff_mats(group.sums, group.counts, group.children[0].value)
        if not valid:
            continue
        group.solve(kl, cfg.opp_kl)
        if third or cfg.ply3_endgame_max_alive <= 0 or settle < 1 or root.item.get("is_force_switch"):
            continue
        alive = _count_public_total_alive(root.item["tracker"])
        if alive is None or alive > cfg.ply3_endgame_max_alive:
            continue
        _, q, _, eq, _ = group.solution
        if len(group.candidates) < 2 or len(q) != len(group.candidates):
            continue
        rows = np.argsort(q)[::-1][:max(1, int(cfg.ply3_max_me))]
        next_children.extend(_expand(
            idx, jobs[idx][0], group.candidates, rows, eq, [ch.opp_prior for ch in group.children],
            group.matrices, cfg.ply3_max_opp, [ch.weight for ch in group.children],
        ))

    if next_children:
        _refine(next_children, groups, roots, cfg, model, tables, device, rng, third=True)
    touched = set()
    for group in groups:
        if group.solution is None:
            continue
        for ch, value in zip(group.children, group.solution[4], strict=True):
            parents[ch.parent].matrices[ch.world][ch.row, ch.col] = float(value)
            if third:
                roots[group.root].used_ply3 = True
                touched.add(ch.parent)
    for parent in touched:
        parents[parent].solve(cfg.ply2_me_kl, cfg.opp_kl)


def _expand_root(root, el, cfg, solution):
    """Choose which first moves need the next public decision evaluated."""
    _, q, _, eq, _ = solution
    order = np.argsort(q)[::-1]
    if el["is_fs"]:
        rows = order
    else:
        rows = order[:max(1, int(cfg.ply2_max_me_root))]
        close = len(order) >= 2 and float(q[order[0]] - q[order[1]]) <= cfg.ply2_q_margin
        if not close and not _has_tactical_top_cand(
            rows, root.candidates, q, root.item["action_meta"], root.item["action_calc"],
            el["worlds"][0], el["side"], cfg.ply2_tactical_q_margin,
        ):
            return []
    root.used_ply2 = True
    return _expand(root.index, _root_positions(el), root.candidates, rows, eq, root.opp_priors,
                   root.matrices, cfg.ply2_max_opp_root, None)


def _choose_turns(eligible, results, sums, counts, priors, leaves, fallback, cfg,
                  model, tables, device, temperature, rng, profile):
    roots, children = {}, []
    for i, el in enumerate(eligible):
        index, it = el["idx"], el["item"]
        mats, valid = _finalize_1ply_payoff_mats(sums[i], counts[i], float(it["prior_value"]))
        if not valid:
            results[index] = fallback(it, len(el["worlds"]), leaves[i])
            continue
        root = _Root(index, it, el["me_cands"], mats, priors[i], leaves[i])
        if cfg.ply >= 2:
            solution = _solve_roots([root], cfg)[0]
            children.extend(_expand_root(root, el, cfg, solution))
            if not root.used_ply2:
                # Sample now, in the original stream order, without re-solving.
                results[index] = root.sample(solution, cfg, temperature, rng)
                continue
        roots[index] = root

    if children:
        _refine(children, roots, roots, cfg, model, tables, device, rng)
    start = time.perf_counter()
    jobs = list(roots.values())
    for root, solution in zip(jobs, _solve_roots(jobs, cfg), strict=True):
        results[root.index] = root.sample(solution, cfg, temperature, rng)
    if profile is not None and jobs and cfg.ply < 2:
        profile["bt_omwu_s"] = profile.get("bt_omwu_s", 0.0) + (time.perf_counter() - start)
        profile["bt_decisions"] = profile.get("bt_decisions", 0.0) + float(len(jobs))


@torch.no_grad()
def search_1ply_decisions_batch(
    items: list[dict[str, Any]],
    *,
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    cfg: SearchConfig,
    belief_sampler: BeliefSampler | None,
    rng: np.random.Generator,
    temperature: float = 0.0,
    battle_cls: Any | None = None,
    dex: Any | None = None,
    profile: dict[str, float] | None = None,
    _python_leaves: bool = False,
) -> list[SearchResult]:
    """Batch-run fair 1-ply / selective 2-ply tactical search across many concurrent games."""
    n_items = len(items)
    if n_items == 0:
        return []

    t0 = time.perf_counter()
    results: list[SearchResult | None] = [None] * n_items
    leaf_chunk = max(256, int(getattr(cfg, "leaf_eval_chunk_size", 8192)))

    def _make_fallback(it: dict[str, Any], worlds_built: int = 0, leaf_evals: int = 0) -> SearchResult:
        return _batch_fallback(it, temperature, rng, worlds_built, leaf_evals)

    eligible, all_worlds, all_opp_sides, all_opp_trackers = _turn_worlds(
        items, cfg, model, tables, belief_sampler, rng, battle_cls, dex, results, _make_fallback,
    )
    if profile is not None:
        profile["bt_world_build_s"] = profile.get("bt_world_build_s", 0.0) + (time.perf_counter() - t0)

    if eligible and all_worlds:
        if profile is not None:
            _t_opp = time.perf_counter()
        world_opp_all_choices, world_opp_raw_p, opp_meta_list, opp_calc_list = _batch_opp_priors_multi(
            worlds=all_worlds,
            opp_sides=all_opp_sides,
            opp_public_trackers=all_opp_trackers,
            model=model,
            tables=tables,
            device=device,
            opp_temp=cfg.opp_temp,
            is_preview=False,
            include_calc=True, use_rust=_USE_RUST_LEAF_BATCH,
        )
        if profile is not None:
            profile["bt_opp_prior_s"] = profile.get("bt_opp_prior_s", 0.0) + (time.perf_counter() - _t_opp)

        n_samples = max(1, int(cfg.samples_per_pair))
        settle_turns = max(0, int(cfg.settle_turns))
        obs_v = model_obs_version(model)
        item_sum_mats: list[list[np.ndarray]] = []
        item_cnt_mats: list[list[np.ndarray]] = []
        item_opp_priors: list[list[np.ndarray]] = []
        item_leaf_counts: list[int] = [0] * len(eligible)

        # Prepare both leaf backends in the same item, world, sample order.
        # Selective deeper searches reuse these candidates and seeds.
        for el in eligible:
            rows = slice(el["w_start"], el["w_end"])
            cands, priors, seeds, sums, counts = _prepare_root_pairs(
                world_opp_all_choices[rows], world_opp_raw_p[rows],
                opp_meta_list[rows], opp_calc_list[rows],
                n_me=len(el["me_cands"]), max_opp_actions=cfg.max_opp_actions,
                n_samples=n_samples, rng=el["item"].get("rng") or rng,
            )
            el["world_sample_seeds"] = seeds
            el["w_opp_cands"] = cands
            item_sum_mats.append(sums)
            item_cnt_mats.append(counts)
            item_opp_priors.append(priors)

        use_rust_leaves = _USE_RUST_LEAF_BATCH and not _python_leaves and settle_turns > 0
        if use_rust_leaves:
            try:
                import ninjask

                use_rust_leaves = (
                    hasattr(ninjask, "LeafBatch")
                    and hasattr(ninjask, "Battle")
                    and isinstance(all_worlds[0], ninjask.Battle)
                    and all(isinstance(el["item"]["tracker"], ninjask.Tracker) for el in eligible)
                )
            except Exception:
                use_rust_leaves = False

        if use_rust_leaves:
            _evaluate_native_roots(
                eligible, all_worlds, settle_turns, obs_v, model, tables, device, profile, leaf_chunk,
                item_sum_mats, item_cnt_mats, item_leaf_counts,
            )
        else:
            jobs = [
                (_root_positions(el), el["me_cands"], sums, counts)
                for el, sums, counts in zip(eligible, item_sum_mats, item_cnt_mats, strict=True)
            ]
            item_leaf_counts = _evaluate_positions(jobs, settle_turns, model, tables, device)
        _choose_turns(
            eligible, results, item_sum_mats, item_cnt_mats, item_opp_priors, item_leaf_counts,
            _make_fallback, cfg, model, tables, device, temperature, rng, profile,
        )
    return _finish_batch(results, items, _make_fallback, t0)

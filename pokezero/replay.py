"""Battle replay inspector and behavioral diagnostic tool for Poke-Zero."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from pokezero.belief_filter import FormatBeliefIndex, OpponentBeliefFilter
from pokezero.catalog import build_catalog, load_format_json
from pokezero.model import (
    NUM_MON_SLOTS,
    PokeZeroNet,
    encode_tracker_battle_obs,
    load_checkpoint,
    model_obs_version,
)
from pokezero.policies import CalcHeuristicPolicy, RandomPolicy, masked_pick_from_scores
from pokezero.search import (
    BeliefSampler,
    OpponentSetCatalog,
    SearchConfig,
    champions_spe_stat,
    search_1ply_decision,
)
from pokezero.teams import parse_packed_team, to_id
from pokezero.train import TeamTargetEncoder, wilson_interval

_IMPORTANT_TAGS: tuple[str, ...] = (
    "|switch|",
    "|drag|",
    "|replace|",
    "|move|",
    "|-damage|",
    "|-supereffective|",
    "|-resisted|",
    "|-immune|",
    "|-crit|",
    "|-miss|",
    "|-fail|",
    "|faint|",
    "|-mega|",
    "|-sidestart|",
    "|-sideend|",
    "|-boost|",
    "|-unboost|",
    "|-setboost|",
    "|-status|",
    "|-curestatus|",
    "|-heal|",
    "|-weather|",
    "|-fieldstart|",
    "|-item|",
    "|-ability|",
    "|-activate|",
)


@dataclasses.dataclass
class ReplayTraceTurn:
    turn: int
    is_preview: bool
    is_force_switch: bool
    active_summary: str
    value_pred: float | None
    chosen_idx: int
    chosen_text: str
    opp_choice_text: str
    top_choices: list[str]
    protocol_lines: list[str]
    search_value_pred: float | None = None


@dataclasses.dataclass
class DiagnosticGameResult:
    game_idx: int
    seed: int
    learner_side: str
    outcome: str  # "win", "loss", "draw"
    turns: int
    battle_decisions: int
    attack_moves: int
    status_moves: int
    switches: int
    mega_available: bool
    mega_used: bool
    immune_clicks: int
    free_ohko_opps: int
    missed_free_ohko: int
    switch_haz_sum: float
    preview_entropy: float | None
    preview_lead_species: str
    value_samples: dict[str, float]
    p1_roster: list[str]
    p2_roster: list[str]
    trace: list[ReplayTraceTurn]
    search_decisions: int = 0
    search_overrides: int = 0
    search_time_ms: float = 0.0
    search_leaf_evals: int = 0
    preview_search_decisions: int = 0
    preview_search_overrides: int = 0
    preview_search_time_ms: float = 0.0
    belief_pv_unrev_mv_hits: float = 0.0
    belief_pv_unrev_mv_total: int = 0
    belief_bt_unrev_mv_hits: float = 0.0
    belief_bt_unrev_mv_total: int = 0
    belief_unrev_it_hits: int = 0
    belief_unrev_it_total: int = 0
    belief_unrev_ab_hits: int = 0
    belief_unrev_ab_total: int = 0
    sampler_pv_unrev_mv_hits: float = 0.0
    sampler_pv_unrev_mv_total: int = 0
    sampler_bt_unrev_mv_hits: float = 0.0
    sampler_bt_unrev_mv_total: int = 0
    sampler_unrev_it_hits: int = 0
    sampler_unrev_it_total: int = 0
    sampler_unrev_ab_hits: int = 0
    sampler_unrev_ab_total: int = 0
    sampler_nature_hits: int = 0
    sampler_nature_total: int = 0
    sampler_spe_abs_err_sum: float = 0.0
    sampler_spe_total: int = 0
    search_value_samples: dict[str, float] = dataclasses.field(default_factory=dict)
    belief_filter_ms: float = 0.0
    belief_filter_events: int = 0


def _format_action_label(
    choice_text: str,
    meta: np.ndarray,
    calc: np.ndarray,
    ids_row: np.ndarray,
    catalog: dict[str, Any] | None,
) -> str:
    kind = int(meta[0])
    m1 = int(meta[1])
    m2 = int(meta[2])
    m3 = int(meta[3])
    mega = int(meta[4]) > 0
    sp_names = catalog["species_names"] if catalog else None
    mv_names = catalog["move_names"] if catalog else None

    if kind == 4:
        if sp_names and all(0 <= p < 6 for p in (m1, m2, m3)):
            names = [
                sp_names[int(ids_row[p, 0])] if 0 < int(ids_row[p, 0]) < len(sp_names) else f"#{p+1}"
                for p in (m1, m2, m3)
            ]
            return f"{choice_text} ({' -> '.join(names)})"
        return choice_text

    if kind in (1, 3):
        mv_name = None
        if mv_names and 0 <= m1 < NUM_MON_SLOTS and 0 <= m3 < 4:
            mv_id = int(ids_row[m1, 3 + m3])
            if 0 < mv_id < len(mv_names):
                mv_name = mv_names[mv_id]
        name_part = f" [{mv_name}]" if mv_name else (" [Struggle/Recharge]" if kind == 3 else "")
        mega_part = "+Mega" if mega else ""
        if calc[3] > 0.5:
            imm = " IMMUNE!" if calc[4] > 0.5 else ""
            detail = f"dmg={calc[8]*100:.0f}% ko={calc[9]*100:.0f}% spd={calc[14]*100:.0f}%{imm}"
        else:
            detail = f"status retal={calc[16]*100:.0f}%"
        return f"{choice_text}{name_part}{mega_part} ({detail})"

    if kind == 2:
        sp_name = None
        if sp_names and 0 <= m1 < NUM_MON_SLOTS:
            sp_id = int(ids_row[m1, 0])
            if 0 < sp_id < len(sp_names):
                sp_name = sp_names[sp_id]
        name_part = f" [{sp_name}]" if sp_name else ""
        detail = f"haz={calc[3]*100:.0f}% off={calc[6]*100:.0f}% retal={calc[12]*100:.0f}%"
        return f"{choice_text}{name_part} ({detail})"

    return choice_text


def _active_mon_summary(mon_feat: np.ndarray, ids: np.ndarray, catalog: dict[str, Any] | None) -> str:
    sp_names = catalog["species_names"] if catalog else None
    status_names = ("", "BRN", "PAR", "PSN", "TOX", "SLP", "FRZ")

    def side_str(start: int, tag: str) -> str:
        for i in range(start, start + 6):
            if mon_feat[i, 0] > 0.5 and mon_feat[i, 2] > 0.5:
                sp_id = int(ids[i, 0])
                name = sp_names[sp_id] if (sp_names and 0 < sp_id < len(sp_names)) else f"slot{i}"
                hp = mon_feat[i, 6] * 100.0
                st_idx = int(np.argmax(mon_feat[i, 14:21]))
                st_s = f" {status_names[st_idx]}" if st_idx > 0 else ""
                mega_s = " [Mega]" if mon_feat[i, 5] > 0.5 else ""
                return f"{tag}:{name}{mega_s} {hp:.0f}%{st_s}"
        return f"{tag}:none"

    return f"{side_str(0, 'Me')} vs {side_str(6, 'Foe')}"


@torch.no_grad()
def decide_single(
    battle: Any,
    side: str,
    tracker: Any,
    seen_cursor: int,
    actor: Any,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    device: torch.device,
    temperature: float,
    refused_mask: np.ndarray | None,
    rng: np.random.Generator,
    *,
    opp_public_tracker: Any | None = None,
    search_cfg: SearchConfig | None = None,
    belief_sampler: BeliefSampler | None = None,
    belief_filter: OpponentBeliefFilter | None = None,
    extras_out: dict[str, Any] | None = None,
    own_packed_team: str | None = None,
    battle_cls: Any | None = None,
    dex: Any | None = None,
    batch_cls: Any | None = None,
) -> tuple[
    int,
    int,
    np.ndarray,
    float | None,
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
    bool,
]:
    """Run one fair Tracker-only decision for ``side`` on ``battle``."""
    lines = battle.log(side, seen_cursor)
    new_cursor = battle.log_len()
    bf_ms = 0.0
    if lines:
        if belief_filter is not None:
            t0_bf = time.perf_counter()
            belief_filter.observe_lines(tracker, lines)
            bf_ms += (time.perf_counter() - t0_bf) * 1000.0
        else:
            tracker.feed(lines)
    tracker.feed_battle(battle)

    req = json.loads(battle.request(side) or "{}")
    is_preview = bool(req.get("teamPreview"))
    is_force_switch = bool(req.get("forceSwitch"))

    legal_choices = battle.legal_choices(side)
    k = len(legal_choices)
    obs_v = model_obs_version(actor) if isinstance(actor, PokeZeroNet) else 1
    ids, mon_feat, global_feat, action_meta, action_calc = encode_tracker_battle_obs(
        tracker, battle, is_preview, is_force_switch, obs_v, include_calc=True
    )

    valid = np.ones(k, dtype=bool)
    if refused_mask is not None and len(refused_mask) == k and (~refused_mask).any():
        valid = ~refused_mask

    if isinstance(actor, PokeZeroNet):
        assert tables is not None
        ids_t = torch.as_tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        mon_t = torch.as_tensor(mon_feat, dtype=torch.float32, device=device).unsqueeze(0)
        glob_t = torch.as_tensor(global_feat, dtype=torch.float32, device=device).unsqueeze(0)
        meta_t = torch.as_tensor(action_meta, dtype=torch.long, device=device)
        calc_t = torch.as_tensor(action_calc, dtype=torch.float32, device=device)
        g_idx = torch.zeros((k,), dtype=torch.long, device=device)
        c_len = torch.tensor([k], dtype=torch.long, device=device)

        val_t, _, h_sp, mon_toks, own_act = actor.encode_state(
            ids_t,
            mon_t,
            glob_t,
            tables,
            need_value=True,
            need_aux=False,
        )
        assert val_t is not None
        logits_t = actor.score_actions(
            ids=ids_t,
            mv_tab=tables[1],
            h_sp=h_sp,
            mon_tokens=mon_toks,
            own_active=own_act,
            action_meta=meta_t,
            action_calc=calc_t,
            group_idx=g_idx,
            cand_len=c_len,
        )
        logits_np = logits_t.float().cpu().numpy()
        masked_logits = np.where(valid, logits_np, -1e9)
        if temperature > 1e-6:
            scaled = (masked_logits - masked_logits[valid].max()) / temperature
            exps = np.where(valid, np.exp(np.clip(scaled, -40.0, 0.0)), 0.0)
            raw_probs = (exps / max(1e-12, float(exps.sum()))).astype(np.float32)
            raw_chosen = int(rng.choice(k, p=raw_probs))
        else:
            exps = np.where(
                valid, np.exp(np.clip(masked_logits - masked_logits[valid].max(), -40.0, 0.0)), 0.0
            )
            raw_probs = (exps / max(1e-12, float(exps.sum()))).astype(np.float32)
            raw_chosen = int(np.argmax(masked_logits))
        raw_value = float(val_t[0].item())

        belief_logits_np: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        need_belief_for_search = (
            search_cfg is not None
            and search_cfg.ply > 0
            and search_cfg.use_belief
            and (
                (not is_force_switch and (not is_preview or search_cfg.preview_search))
                or (is_preview and belief_filter is not None and not belief_filter.initialized)
            )
        )
        if actor.config.use_belief_head and (extras_out is not None or need_belief_for_search):
            b_out = actor.predict_opponent_belief(mon_toks, tables)
            if b_out is not None:
                belief_logits_np = tuple(x[0].float().cpu().numpy() for x in b_out)
                if extras_out is not None:
                    extras_out["belief_logits"] = belief_logits_np

        if is_preview and belief_filter is not None and not belief_filter.initialized:
            t0_bf = time.perf_counter()
            belief_filter.init_from_preview(ids, belief_logits_np, json.loads(tracker.view()))
            bf_ms += (time.perf_counter() - t0_bf) * 1000.0
        if extras_out is not None and bf_ms > 0.0:
            extras_out["belief_filter_ms"] = bf_ms

        if extras_out is not None:
            extras_out["raw_probs"] = raw_probs
            extras_out["raw_value"] = raw_value

        if search_cfg is not None and search_cfg.ply > 0:
            sres = search_1ply_decision(
                tracker=tracker,
                opp_public_tracker=opp_public_tracker,
                side=side,
                legal_choices=legal_choices,
                valid_mask=valid,
                prior_probs=raw_probs,
                prior_value=raw_value,
                action_meta=action_meta,
                action_calc=action_calc,
                ids_row=ids,
                mon_tokens=mon_toks,
                model=actor,
                tables=tables,
                device=device,
                cfg=search_cfg,
                belief_sampler=belief_sampler,
                rng=rng,
                temperature=temperature,
                is_preview=is_preview,
                is_force_switch=is_force_switch,
                belief_logits_np=belief_logits_np,
                own_packed_team=own_packed_team,
                battle_cls=battle_cls,
                dex=dex,
                batch_cls=batch_cls,
                belief_filter=belief_filter,
            )
            chosen_idx = sres.chosen_idx
            probs = sres.probs
            value = sres.root_value if sres.used_search else raw_value
            if extras_out is not None:
                extras_out["search_res"] = sres
        else:
            chosen_idx = raw_chosen
            probs = raw_probs
            value = raw_value
    elif isinstance(actor, CalcHeuristicPolicy):
        scores = actor.score_decision_rows(mon_feat, action_meta, action_calc)
        masked_sc = np.where(valid, scores, -1e9)
        exps = np.where(valid, np.exp(np.clip(masked_sc - masked_sc[valid].max(), -40.0, 0.0)), 0.0)
        probs = (exps / max(1e-12, float(exps.sum()))).astype(np.float32)
        chosen_idx = masked_pick_from_scores(scores, refused_mask, rng, temperature=0.0, epsilon=0.0)
        value = None
    else:
        probs = np.where(valid, 1.0 / max(1, int(valid.sum())), 0.0).astype(np.float32)
        chosen_idx = int(rng.choice(np.flatnonzero(valid)))
        value = None

    return (
        chosen_idx,
        new_cursor,
        probs,
        value,
        legal_choices,
        action_meta,
        action_calc,
        ids,
        mon_feat,
        is_preview,
        is_force_switch,
    )


def run_diagnostic_game(
    battle_cls: Any,
    tracker_cls: Any,
    dex: Any,
    learner_model: PokeZeroNet,
    learner_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    opponent: Any,
    opp_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    team1: str,
    team2: str,
    learner_side: str,
    game_idx: int,
    seed: int,
    catalog: dict[str, Any] | None,
    device: torch.device,
    temperature: float = 0.0,
    turn_limit: int = 120,
    record_trace: bool = True,
    *,
    search_cfg: SearchConfig | None = None,
    belief_sampler: BeliefSampler | None = None,
    target_encoder: TeamTargetEncoder | None = None,
    batch_cls: Any | None = None,
    format_belief_index: FormatBeliefIndex | None = None,
) -> DiagnosticGameResult:
    """Play one complete battle and return metrics + structured turn trace."""
    b = battle_cls(dex, team1, team2, seed)
    b.set_logging(True)
    opp_side = "p2" if learner_side == "p1" else "p1"
    trackers = {
        learner_side: tracker_cls(dex, learner_side),
        opp_side: tracker_cls(dex, opp_side),
    }
    opp_public_tracker = tracker_cls(dex, opp_side) if (search_cfg is not None and search_cfg.ply > 0) else None
    seen = {"p1": 0, "p2": 0}
    spec_cursor = 0
    omni_cursor = 0
    rng = np.random.default_rng(seed)

    p1_roster = [m.species for m in parse_packed_team(team1)]
    p2_roster = [m.species for m in parse_packed_team(team2)]
    own_packed_team = team1 if learner_side == "p1" else team2
    opp_packed_team = team2 if learner_side == "p1" else team1
    belief_filter = (
        OpponentBeliefFilter(
            side=learner_side,
            dex=dex,
            format_index=format_belief_index,
            own_packed_team=own_packed_team,
        )
        if (
            search_cfg is not None
            and search_cfg.ply > 0
            and search_cfg.use_belief_filter
            and format_belief_index is not None
        )
        else None
    )
    belief_filter_ms = 0.0

    battle_decisions = 0
    attack_moves = 0
    status_moves = 0
    switches = 0
    mega_available = False
    mega_used = False
    immune_clicks = 0
    free_ohko_opps = 0
    missed_free_ohko = 0
    switch_haz_sum = 0.0
    preview_entropy: float | None = None
    preview_lead_species = ""
    value_samples: dict[str, float] = {}
    search_value_samples: dict[str, float] = {}
    trace: list[ReplayTraceTurn] = []

    search_decisions = 0
    search_overrides = 0
    search_time_ms = 0.0
    search_leaf_evals = 0
    preview_search_decisions = 0
    preview_search_overrides = 0
    preview_search_time_ms = 0.0

    belief_pv_unrev_mv_hits = 0.0
    belief_pv_unrev_mv_total = 0
    belief_bt_unrev_mv_hits = 0.0
    belief_bt_unrev_mv_total = 0
    belief_unrev_it_hits = 0
    belief_unrev_it_total = 0
    belief_unrev_ab_hits = 0
    belief_unrev_ab_total = 0
    sampler_pv_unrev_mv_hits = 0.0
    sampler_pv_unrev_mv_total = 0
    sampler_bt_unrev_mv_hits = 0.0
    sampler_bt_unrev_mv_total = 0
    sampler_unrev_it_hits = 0
    sampler_unrev_it_total = 0
    sampler_unrev_ab_hits = 0
    sampler_unrev_ab_total = 0
    sampler_nature_hits = 0
    sampler_nature_total = 0
    sampler_spe_abs_err_sum = 0.0
    sampler_spe_total = 0
    opp_parsed_mons = parse_packed_team(opp_packed_team) if opp_packed_team else []

    pending_trace_turn: ReplayTraceTurn | None = None
    last_opp_text = ""

    while not b.ended and b.turn < turn_limit:
        acted = False
        for side in ("p1", "p2"):
            if not b.needs_choice(side):
                continue
            is_learner = side == learner_side
            actor = learner_model if is_learner else opponent
            tables = learner_tables if is_learner else opp_tables
            temp = temperature if is_learner else 0.0
            refused: np.ndarray | None = None

            if is_learner and opp_public_tracker is not None:
                spec_lines = b.log("spectator", spec_cursor)
                spec_cursor = b.log_len()
                if spec_lines:
                    opp_public_tracker.feed(spec_lines)

            for _attempt in range(25):
                extras: dict[str, Any] = {} if is_learner else {}
                (
                    idx,
                    new_cur,
                    probs,
                    val,
                    legal_choices,
                    action_meta,
                    action_calc,
                    ids_row,
                    mon_feat,
                    is_preview,
                    is_force_switch,
                ) = decide_single(
                    b,
                    side,
                    trackers[side],
                    seen[side],
                    actor,
                    tables,
                    device,
                    temp,
                    refused,
                    rng,
                    opp_public_tracker=opp_public_tracker if is_learner else None,
                    search_cfg=search_cfg if is_learner else None,
                    belief_sampler=belief_sampler if is_learner else None,
                    belief_filter=belief_filter if is_learner else None,
                    extras_out=extras if is_learner else None,
                    own_packed_team=own_packed_team if is_learner else None,
                    battle_cls=battle_cls if is_learner else None,
                    dex=dex if is_learner else None,
                    batch_cls=batch_cls if is_learner else None,
                )
                seen[side] = new_cur
                decision_turn = int(b.turn)
                try:
                    b.choose_index(side, idx)
                except ValueError:
                    if refused is None:
                        refused = np.zeros(len(legal_choices), dtype=bool)
                    refused[idx] = True
                    continue

                chosen_text = legal_choices[idx]
                if side == opp_side:
                    last_opp_text = _format_action_label(
                        chosen_text, action_meta[idx], action_calc[idx], ids_row, catalog
                    )
                else:
                    # Collect learner metrics from this accepted decision
                    belief_filter_ms += float(extras.get("belief_filter_ms", 0.0))
                    sres = extras.get("search_res")
                    raw_probs = extras.get("raw_probs")
                    raw_val_used = extras.get("raw_value", val)
                    search_val_used = (
                        float(sres.root_value) if (sres is not None and sres.used_search) else None
                    )
                    if sres is not None and sres.used_search:
                        search_decisions += 1
                        if sres.overrode_prior:
                            search_overrides += 1
                        search_time_ms += float(sres.elapsed_ms)
                        search_leaf_evals += int(sres.leaf_evals)
                        if is_preview:
                            preview_search_decisions += 1
                            if sres.overrode_prior:
                                preview_search_overrides += 1
                            preview_search_time_ms += float(sres.elapsed_ms)

                    b_logits = extras.get("belief_logits")
                    if target_encoder is not None and b_logits is not None and opp_packed_team:
                        mv_l, it_l, ab_l = b_logits[:3]
                        f_it, f_ab, f_mv = target_encoder.extract_foe_targets(ids_row, opp_packed_team)
                        tr_view_now = None
                        if belief_sampler is not None and belief_sampler.available:
                            try:
                                tr_view_now = json.loads(trackers[side].view())
                            except Exception:
                                tr_view_now = None
                        sampler_preds = (
                            belief_sampler.predict_slot_unrevealed(ids_row, b_logits, tracker_view=tr_view_now)
                            if (belief_sampler is not None and belief_sampler.available)
                            else None
                        )
                        opp_mon_by_sp = {
                            to_id(om.species): om
                            for om in opp_parsed_mons
                        }
                        for f_slot in range(6):
                            sp_cat_s = int(ids_row[6 + f_slot, 0])
                            if sp_cat_s <= 0:
                                continue
                            rev_mvs = {
                                int(x)
                                for x in ids_row[6 + f_slot, 3:7]
                                if 0 < int(x) < mv_l.shape[1]
                            }
                            true_mvs = {
                                int(x) for x in f_mv[f_slot] if 0 < int(x) < mv_l.shape[1]
                            }
                            unrev_mvs = true_mvs - rev_mvs
                            if unrev_mvs:
                                l_m = mv_l[f_slot].astype(np.float64, copy=True)
                                l_m[0] = -1e9
                                for rm in rev_mvs:
                                    l_m[rm] = -1e9
                                k_top = min(4, max(0, len(l_m) - 1))
                                top_m = np.argsort(l_m)[::-1][:k_top]
                                hits_m = sum(1 for m in top_m if int(m) in unrev_mvs)
                                rec_m = hits_m / float(len(unrev_mvs))
                                if is_preview:
                                    belief_pv_unrev_mv_hits += rec_m
                                    belief_pv_unrev_mv_total += 1
                                else:
                                    belief_bt_unrev_mv_hits += rec_m
                                    belief_bt_unrev_mv_total += 1

                            if (
                                not is_preview
                                and int(ids_row[6 + f_slot, 1]) == 0
                                and 0 < int(f_it[f_slot]) < it_l.shape[1]
                            ):
                                pred_it = int(np.argmax(it_l[f_slot, 1:])) + 1
                                belief_unrev_it_total += 1
                                if pred_it == int(f_it[f_slot]):
                                    belief_unrev_it_hits += 1

                            if (
                                not is_preview
                                and int(ids_row[6 + f_slot, 2]) == 0
                                and 0 < int(f_ab[f_slot]) < ab_l.shape[1]
                            ):
                                pred_ab = int(np.argmax(ab_l[f_slot, 1:])) + 1
                                belief_unrev_ab_total += 1
                                if pred_ab == int(f_ab[f_slot]):
                                    belief_unrev_ab_hits += 1

                            sp_pred = sampler_preds[f_slot] if sampler_preds is not None else None
                            if sp_pred is not None:
                                if unrev_mvs:
                                    s_mvs = {int(m) for m in sp_pred.get("unrev_moves") or ()}
                                    s_rec = sum(1 for m in s_mvs if m in unrev_mvs) / float(len(unrev_mvs))
                                    if is_preview:
                                        sampler_pv_unrev_mv_hits += s_rec
                                        sampler_pv_unrev_mv_total += 1
                                    else:
                                        sampler_bt_unrev_mv_hits += s_rec
                                        sampler_bt_unrev_mv_total += 1
                                if (
                                    not is_preview
                                    and int(ids_row[6 + f_slot, 1]) == 0
                                    and 0 < int(f_it[f_slot]) < it_l.shape[1]
                                ):
                                    sampler_unrev_it_total += 1
                                    if int(sp_pred.get("item_cat", 0)) == int(f_it[f_slot]):
                                        sampler_unrev_it_hits += 1
                                if (
                                    not is_preview
                                    and int(ids_row[6 + f_slot, 2]) == 0
                                    and 0 < int(f_ab[f_slot]) < ab_l.shape[1]
                                ):
                                    sampler_unrev_ab_total += 1
                                    if int(sp_pred.get("ability_cat", 0)) == int(f_ab[f_slot]):
                                        sampler_unrev_ab_hits += 1
                                if not is_preview and catalog and 0 < sp_cat_s < len(catalog["species_ids"]):
                                    sp_id_str = to_id(catalog["species_ids"][sp_cat_s])
                                    true_om = opp_mon_by_sp.get(sp_id_str)
                                    if true_om is None and sp_id_str in opp_mon_by_sp:
                                        true_om = opp_mon_by_sp[sp_id_str]
                                    elif true_om is None and "mega" in sp_id_str:
                                        for cand_k, cand_om in opp_mon_by_sp.items():
                                            if sp_id_str.startswith(cand_k):
                                                true_om = cand_om
                                                break
                                    if true_om is not None:
                                        sampler_nature_total += 1
                                        if to_id(str(sp_pred.get("nature", ""))) == to_id(true_om.nature or "Serious"):
                                            sampler_nature_hits += 1
                                        assert belief_sampler is not None
                                        b_spe = belief_sampler.base_spe_by_sp_cat.get(sp_cat_s)
                                        if b_spe is not None:
                                            t_spe = champions_spe_stat(
                                                b_spe,
                                                int(true_om.points[5]) if len(true_om.points) >= 6 else 0,
                                                true_om.nature or "Serious",
                                            )
                                            p_evs = sp_pred.get("evs") or {}
                                            p_spe = champions_spe_stat(
                                                b_spe,
                                                int(p_evs.get("spe", 0)),
                                                str(sp_pred.get("nature", "Serious")),
                                            )
                                            sampler_spe_abs_err_sum += abs(float(p_spe) - float(t_spe))
                                            sampler_spe_total += 1

                    valid_mask = ~refused if refused is not None else np.ones(len(legal_choices), dtype=bool)
                    if is_preview:
                        p_pos = np.clip(probs[valid_mask], 1e-12, 1.0)
                        preview_entropy = float(-(p_pos * np.log(p_pos)).sum())
                        lead_idx = int(action_meta[idx, 1])
                        sp_id = int(ids_row[lead_idx, 0]) if 0 <= lead_idx < 6 else 0
                        if catalog and 0 < sp_id < len(catalog["species_names"]):
                            preview_lead_species = catalog["species_names"][sp_id]
                        if raw_val_used is not None:
                            value_samples["preview"] = float(raw_val_used)
                        if search_val_used is not None:
                            search_value_samples["preview"] = float(search_val_used)
                    else:
                        battle_decisions += 1
                        if (
                            not is_force_switch
                            and decision_turn in (1, 3, 5)
                        ):
                            t_key = f"turn_{decision_turn}"
                            if raw_val_used is not None and t_key not in value_samples:
                                value_samples[t_key] = float(raw_val_used)
                            if search_val_used is not None and t_key not in search_value_samples:
                                search_value_samples[t_key] = float(search_val_used)

                        if (action_meta[valid_mask, 4] > 0).any():
                            mega_available = True
                        if int(action_meta[idx, 4]) > 0:
                            mega_used = True

                        k_chosen = int(action_meta[idx, 0])
                        if k_chosen in (1, 3):
                            if action_calc[idx, 3] > 0.5:
                                attack_moves += 1
                                if action_calc[idx, 4] > 0.5:
                                    # Did a non-immune valid option exist?
                                    non_imm_exists = False
                                    for j in np.flatnonzero(valid_mask):
                                        kj = int(action_meta[j, 0])
                                        if kj == 2 or (kj in (1, 3) and action_calc[j, 4] < 0.5):
                                            non_imm_exists = True
                                            break
                                    if non_imm_exists:
                                        immune_clicks += 1
                            else:
                                status_moves += 1
                        elif k_chosen == 2:
                            switches += 1
                            switch_haz_sum += float(action_calc[idx, 3])

                        # Detect obvious fast OHKO missed
                        has_free_ohko = any(
                            int(action_meta[j, 0]) in (1, 3)
                            and action_calc[j, 3] > 0.5
                            and action_calc[j, 4] < 0.5
                            and action_calc[j, 9] >= 0.95
                            and action_calc[j, 14] >= 0.95
                            for j in np.flatnonzero(valid_mask)
                        )
                        if has_free_ohko:
                            free_ohko_opps += 1
                            chosen_is_ohko = (
                                k_chosen in (1, 3)
                                and action_calc[idx, 4] < 0.5
                                and action_calc[idx, 9] >= 0.95
                            )
                            if not chosen_is_ohko:
                                missed_free_ohko += 1

                    if record_trace:
                        order = np.argsort(probs)[::-1]
                        top3: list[str] = []
                        used_sr = sres is not None and sres.used_search
                        for r_i in order[:3]:
                            r = int(r_i)
                            mark = "*" if r == idx else " "
                            lbl = _format_action_label(
                                legal_choices[r], action_meta[r], action_calc[r], ids_row, catalog
                            )
                            if used_sr and raw_probs is not None:
                                q_val = float(sres.action_q[r])
                                q_str = f"Q={q_val:+.3f}" if np.isfinite(q_val) else "Q=pruned"
                                top3.append(
                                    f"[Search] {mark} {probs[r]*100:5.1f}% ({q_str}, prior={raw_probs[r]*100:4.1f}%) {lbl}"
                                )
                            else:
                                top3.append(f"{mark} {probs[r]*100:5.1f}% {lbl}")
                        pending_trace_turn = ReplayTraceTurn(
                            turn=decision_turn,
                            is_preview=is_preview,
                            is_force_switch=is_force_switch,
                            active_summary="Team Preview"
                            if is_preview
                            else _active_mon_summary(mon_feat, ids_row, catalog),
                            value_pred=float(raw_val_used) if raw_val_used is not None else None,
                            chosen_idx=idx,
                            chosen_text=_format_action_label(
                                chosen_text, action_meta[idx], action_calc[idx], ids_row, catalog
                            ),
                            opp_choice_text="",
                            top_choices=top3,
                            protocol_lines=[],
                            search_value_pred=search_val_used,
                        )
                acted = True
                break

            if pending_trace_turn is not None and not b.needs_choice(opp_side):
                raw_omni = b.log("omniscient", omni_cursor)
                omni_cursor = b.log_len()
                filtered = [ln for ln in raw_omni if ln.startswith(_IMPORTANT_TAGS)]
                pending_trace_turn.opp_choice_text = last_opp_text
                pending_trace_turn.protocol_lines = filtered
                trace.append(pending_trace_turn)
                pending_trace_turn = None
                last_opp_text = ""

            if b.ended:
                break

        if pending_trace_turn is not None:
            raw_omni = b.log("omniscient", omni_cursor)
            omni_cursor = b.log_len()
            pending_trace_turn.opp_choice_text = last_opp_text
            pending_trace_turn.protocol_lines = [ln for ln in raw_omni if ln.startswith(_IMPORTANT_TAGS)]
            trace.append(pending_trace_turn)
            pending_trace_turn = None
            last_opp_text = ""

        if not acted:
            break

    w_side = b.winner_side
    if w_side is None:
        outcome = "draw"
    elif w_side == learner_side:
        outcome = "win"
    else:
        outcome = "loss"

    return DiagnosticGameResult(
        game_idx=game_idx,
        seed=seed,
        learner_side=learner_side,
        outcome=outcome,
        turns=int(b.turn),
        battle_decisions=battle_decisions,
        attack_moves=attack_moves,
        status_moves=status_moves,
        switches=switches,
        mega_available=mega_available,
        mega_used=mega_used,
        immune_clicks=immune_clicks,
        free_ohko_opps=free_ohko_opps,
        missed_free_ohko=missed_free_ohko,
        switch_haz_sum=switch_haz_sum,
        preview_entropy=preview_entropy,
        preview_lead_species=preview_lead_species,
        value_samples=value_samples,
        p1_roster=p1_roster,
        p2_roster=p2_roster,
        trace=trace,
        search_decisions=search_decisions,
        search_overrides=search_overrides,
        search_time_ms=search_time_ms,
        search_leaf_evals=search_leaf_evals,
        preview_search_decisions=preview_search_decisions,
        preview_search_overrides=preview_search_overrides,
        preview_search_time_ms=preview_search_time_ms,
        belief_pv_unrev_mv_hits=belief_pv_unrev_mv_hits,
        belief_pv_unrev_mv_total=belief_pv_unrev_mv_total,
        belief_bt_unrev_mv_hits=belief_bt_unrev_mv_hits,
        belief_bt_unrev_mv_total=belief_bt_unrev_mv_total,
        belief_unrev_it_hits=belief_unrev_it_hits,
        belief_unrev_it_total=belief_unrev_it_total,
        belief_unrev_ab_hits=belief_unrev_ab_hits,
        belief_unrev_ab_total=belief_unrev_ab_total,
        sampler_pv_unrev_mv_hits=sampler_pv_unrev_mv_hits,
        sampler_pv_unrev_mv_total=sampler_pv_unrev_mv_total,
        sampler_bt_unrev_mv_hits=sampler_bt_unrev_mv_hits,
        sampler_bt_unrev_mv_total=sampler_bt_unrev_mv_total,
        sampler_unrev_it_hits=sampler_unrev_it_hits,
        sampler_unrev_it_total=sampler_unrev_it_total,
        sampler_unrev_ab_hits=sampler_unrev_ab_hits,
        sampler_unrev_ab_total=sampler_unrev_ab_total,
        sampler_nature_hits=sampler_nature_hits,
        sampler_nature_total=sampler_nature_total,
        sampler_spe_abs_err_sum=sampler_spe_abs_err_sum,
        sampler_spe_total=sampler_spe_total,
        search_value_samples=search_value_samples,
        belief_filter_ms=belief_filter_ms,
        belief_filter_events=(int(sum(belief_filter.obs_counts)) if belief_filter is not None else 0),
    )


def format_game_replay(res: DiagnosticGameResult) -> str:
    """Format one ``DiagnosticGameResult`` into a concise human-readable turn trace."""
    lines: list[str] = [
        f"=== Game #{res.game_idx} | outcome={res.outcome.upper()} | side={res.learner_side} | turns={res.turns} | seed={res.seed} ===",
        f"  P1 Roster: {', '.join(res.p1_roster)}",
        f"  P2 Roster: {', '.join(res.p2_roster)}",
    ]
    for step in res.trace:
        v_raw = f"{step.value_pred:+.3f}" if step.value_pred is not None else "n/a"
        v_part = f"V={v_raw}"
        if step.search_value_pred is not None:
            v_part += f" V_search={step.search_value_pred:+.3f}"
        if step.is_preview:
            lines.append(f"  [Preview] {v_part} | Opp: {step.opp_choice_text}")
        else:
            tag = " [ForceSwitch]" if step.is_force_switch else ""
            lines.append(f"  [Turn {step.turn}{tag}] {step.active_summary} | {v_part}")
            if step.opp_choice_text:
                lines.append(f"    Opp choice: {step.opp_choice_text}")
        for tc in step.top_choices:
            if tc.startswith("[Search] "):
                lines.append(f"    Search {tc[len('[Search] '):]}")
            else:
                lines.append(f"    Model {tc}")
        for pl in step.protocol_lines:
            lines.append(f"      {pl}")
    return "\n".join(lines)


def _summarize_value_calib(
    results: list[DiagnosticGameResult],
    attr_name: str,
) -> dict[str, dict[str, Any]]:
    calib: dict[str, dict[str, Any]] = {}
    for key in ("preview", "turn_1", "turn_3", "turn_5"):
        w_vals: list[float] = []
        l_vals: list[float] = []
        sign_hits: list[bool] = []
        sq_errs: list[float] = []
        for r in results:
            samples = getattr(r, attr_name, {})
            if key not in samples:
                continue
            v = float(samples[key])
            if r.outcome == "win":
                w_vals.append(v)
                sign_hits.append(v >= 0.0)
                sq_errs.append((v - 1.0) ** 2)
            elif r.outcome == "loss":
                l_vals.append(v)
                sign_hits.append(v < 0.0)
                sq_errs.append((v + 1.0) ** 2)
        calib[key] = {
            "mean_win_v": round(float(np.mean(w_vals)), 3) if w_vals else None,
            "mean_loss_v": round(float(np.mean(l_vals)), 3) if l_vals else None,
            "sign_acc": round(float(np.mean(sign_hits)), 3) if sign_hits else None,
            "mse": round(float(np.mean(sq_errs)), 4) if sq_errs else None,
            "n": len(sign_hits),
        }
    return calib


def summarize_diagnostics(results: list[DiagnosticGameResult]) -> dict[str, Any]:
    """Compute aggregate win-rate, tactical error, and value calibration statistics."""
    n = len(results)
    wins = sum(1 for r in results if r.outcome == "win")
    losses = sum(1 for r in results if r.outcome == "loss")
    draws = sum(1 for r in results if r.outcome == "draw")
    score = wins + 0.5 * draws
    ci_lo, ci_hi = wilson_interval(score, n)

    p1_res = [r for r in results if r.learner_side == "p1"]
    p2_res = [r for r in results if r.learner_side == "p2"]
    p1_wr = (sum(1 for r in p1_res if r.outcome == "win") + 0.5 * sum(1 for r in p1_res if r.outcome == "draw")) / max(1, len(p1_res))
    p2_wr = (sum(1 for r in p2_res if r.outcome == "win") + 0.5 * sum(1 for r in p2_res if r.outcome == "draw")) / max(1, len(p2_res))

    tot_att = sum(r.attack_moves for r in results)
    tot_sta = sum(r.status_moves for r in results)
    tot_sw = sum(r.switches for r in results)
    tot_act = max(1, tot_att + tot_sta + tot_sw)

    mega_avail = sum(1 for r in results if r.mega_available)
    mega_used = sum(1 for r in results if r.mega_available and r.mega_used)
    imm_clicks = sum(r.immune_clicks for r in results)
    ohko_opps = sum(r.free_ohko_opps for r in results)
    ohko_miss = sum(r.missed_free_ohko for r in results)
    sw_haz = sum(r.switch_haz_sum for r in results) / max(1, tot_sw)

    pv_ents = [r.preview_entropy for r in results if r.preview_entropy is not None]
    leads = collections.Counter(r.preview_lead_species for r in results if r.preview_lead_species)

    calib = _summarize_value_calib(results, "value_samples")
    search_calib = (
        _summarize_value_calib(results, "search_value_samples")
        if any(r.search_value_samples for r in results)
        else None
    )

    loss_list = [r for r in results if r.outcome == "loss"]
    out: dict[str, Any] = {
        "games": n,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(score / max(1, n), 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p1_win_rate": round(p1_wr, 4),
        "p2_win_rate": round(p2_wr, 4),
        "avg_turns_all": round(float(np.mean([r.turns for r in results])) if results else 0.0, 2),
        "avg_turns_win": round(float(np.mean([r.turns for r in results if r.outcome == "win"])) if wins else 0.0, 2),
        "avg_turns_loss": round(float(np.mean([r.turns for r in loss_list])) if loss_list else 0.0, 2),
        "action_share": {
            "attack_pct": round(100.0 * tot_att / tot_act, 1),
            "status_pct": round(100.0 * tot_sta / tot_act, 1),
            "switch_pct": round(100.0 * tot_sw / tot_act, 1),
        },
        "mega_usage": f"{mega_used}/{mega_avail} ({100.0 * mega_used / max(1, mega_avail):.1f}%)",
        "immune_clicks": imm_clicks,
        "immune_click_rate_pct": round(100.0 * imm_clicks / max(1, tot_att), 2),
        "missed_free_ohko": f"{ohko_miss}/{ohko_opps}",
        "avg_switch_hazard_pct": round(100.0 * sw_haz, 1),
        "mean_preview_entropy": round(float(np.mean(pv_ents)), 3) if pv_ents else None,
        "top_leads": leads.most_common(6),
        "value_calibration": calib,
        **({"search_value_calibration": search_calib} if search_calib is not None else {}),
        "loss_breakdown": {
            "total_losses": len(loss_list),
            "fast_losses_le_6_turns": sum(1 for r in loss_list if r.turns <= 6),
            "losses_unused_mega": sum(1 for r in loss_list if r.mega_available and not r.mega_used),
            "losses_with_immune_click": sum(1 for r in loss_list if r.immune_clicks > 0),
            "losses_with_missed_ohko": sum(1 for r in loss_list if r.missed_free_ohko > 0),
        },
    }

    s_dec = sum(r.search_decisions for r in results)
    if s_dec > 0:
        s_ovr = sum(r.search_overrides for r in results)
        s_ms = sum(r.search_time_ms for r in results)
        s_leaves = sum(r.search_leaf_evals for r in results)
        pv_dec = sum(r.preview_search_decisions for r in results)
        pv_ovr = sum(r.preview_search_overrides for r in results)
        pv_ms = sum(r.preview_search_time_ms for r in results)
        bt_dec = max(0, s_dec - pv_dec)
        bt_ovr = max(0, s_ovr - pv_ovr)
        bt_ms = max(0.0, s_ms - pv_ms)
        out["search"] = {
            "decisions": s_dec,
            "override_rate_pct": round(100.0 * s_ovr / s_dec, 1),
            "avg_search_ms": round(s_ms / s_dec, 2),
            "avg_leaf_evals": round(s_leaves / s_dec, 1),
            "battle_decisions": bt_dec,
            "battle_override_rate_pct": round(100.0 * bt_ovr / bt_dec, 1) if bt_dec > 0 else 0.0,
            "avg_battle_ms": round(bt_ms / bt_dec, 2) if bt_dec > 0 else 0.0,
            "preview_decisions": pv_dec,
            "preview_override_rate_pct": round(100.0 * pv_ovr / pv_dec, 1) if pv_dec > 0 else 0.0,
            "avg_preview_ms": round(pv_ms / pv_dec, 2) if pv_dec > 0 else 0.0,
        }
        bf_ms = sum(r.belief_filter_ms for r in results)
        bf_ev = sum(r.belief_filter_events for r in results)
        if bf_ms > 0.0 or bf_ev > 0:
            out["search"]["belief_filter"] = True
            out["search"]["avg_belief_filter_ms"] = round(bf_ms / max(1, bt_dec), 2)
            out["search"]["avg_belief_filter_events_per_game"] = round(bf_ev / max(1, n), 2)

    pv_mv_n = sum(r.belief_pv_unrev_mv_total for r in results)
    bt_mv_n = sum(r.belief_bt_unrev_mv_total for r in results)
    it_n = sum(r.belief_unrev_it_total for r in results)
    ab_n = sum(r.belief_unrev_ab_total for r in results)
    if pv_mv_n > 0 or bt_mv_n > 0 or it_n > 0 or ab_n > 0:
        out["belief_unrevealed"] = {
            "preview_move_top4_recall": (
                round(sum(r.belief_pv_unrev_mv_hits for r in results) / pv_mv_n, 4)
                if pv_mv_n > 0
                else None
            ),
            "preview_move_n": pv_mv_n,
            "battle_move_top4_recall": (
                round(sum(r.belief_bt_unrev_mv_hits for r in results) / bt_mv_n, 4)
                if bt_mv_n > 0
                else None
            ),
            "battle_move_n": bt_mv_n,
            "unrevealed_item_acc": (
                round(sum(r.belief_unrev_it_hits for r in results) / it_n, 4)
                if it_n > 0
                else None
            ),
            "item_n": it_n,
            "unrevealed_ability_acc": (
                round(sum(r.belief_unrev_ab_hits for r in results) / ab_n, 4)
                if ab_n > 0
                else None
            ),
            "ability_n": ab_n,
        }

    sp_pv_mv_n = sum(r.sampler_pv_unrev_mv_total for r in results)
    sp_bt_mv_n = sum(r.sampler_bt_unrev_mv_total for r in results)
    sp_it_n = sum(r.sampler_unrev_it_total for r in results)
    sp_ab_n = sum(r.sampler_unrev_ab_total for r in results)
    sp_nat_n = sum(r.sampler_nature_total for r in results)
    sp_spe_n = sum(r.sampler_spe_total for r in results)
    if sp_pv_mv_n > 0 or sp_bt_mv_n > 0 or sp_it_n > 0 or sp_ab_n > 0:
        out["belief_sampler_unrevealed"] = {
            "preview_move_top4_recall": (
                round(sum(r.sampler_pv_unrev_mv_hits for r in results) / sp_pv_mv_n, 4)
                if sp_pv_mv_n > 0
                else None
            ),
            "battle_move_top4_recall": (
                round(sum(r.sampler_bt_unrev_mv_hits for r in results) / sp_bt_mv_n, 4)
                if sp_bt_mv_n > 0
                else None
            ),
            "unrevealed_item_acc": (
                round(sum(r.sampler_unrev_it_hits for r in results) / sp_it_n, 4)
                if sp_it_n > 0
                else None
            ),
            "unrevealed_ability_acc": (
                round(sum(r.sampler_unrev_ab_hits for r in results) / sp_ab_n, 4)
                if sp_ab_n > 0
                else None
            ),
            "nature_acc": (
                round(sum(r.sampler_nature_hits for r in results) / sp_nat_n, 4)
                if sp_nat_n > 0
                else None
            ),
            "spe_mae": (
                round(sum(r.sampler_spe_abs_err_sum for r in results) / sp_spe_n, 2)
                if sp_spe_n > 0
                else None
            ),
        }

    return out


def run_diagnostics(
    battle_cls: Any,
    tracker_cls: Any,
    dex: Any,
    learner_model: PokeZeroNet,
    opponent: Any,
    teams: list[str],
    n_games: int,
    seed: int,
    catalog: dict[str, Any] | None,
    device: torch.device,
    temperature: float = 0.0,
    turn_limit: int = 120,
    show_wins: int = 2,
    show_losses: int = 3,
    *,
    search_cfg: SearchConfig | None = None,
    format_data: dict[str, Any] | None = None,
    batch_cls: Any | None = None,
    set_catalog: OpponentSetCatalog | None = None,
    set_world_ratio: float = 0.75,
    use_speed_obs: bool | None = None,
) -> tuple[dict[str, Any], list[DiagnosticGameResult]]:
    """Evaluate and collect behavioral diagnostics across ``n_games`` swapped-side games."""
    learner_model.eval()
    learner_tables = learner_model.compute_entity_tables()
    opp_tables = (
        opponent.compute_entity_tables()
        if isinstance(opponent, PokeZeroNet)
        else None
    )
    if isinstance(opponent, PokeZeroNet):
        opponent.eval()

    belief_sampler = (
        BeliefSampler(
            catalog=catalog,
            format_data=format_data,
            set_catalog=set_catalog,
            set_world_ratio=set_world_ratio,
            use_speed_obs=use_speed_obs,
        )
        if (search_cfg is not None and search_cfg.ply > 0)
        else None
    )
    target_encoder = (
        TeamTargetEncoder(format_data)
        if (format_data is not None and learner_model.config.use_belief_head)
        else None
    )
    format_belief_index = None
    if search_cfg is not None and search_cfg.ply > 0 and search_cfg.use_belief_filter:
        if format_data is None or catalog is None:
            raise ValueError("format_data and catalog are required when use_belief_filter=True")
        format_belief_index = FormatBeliefIndex(format_data, catalog)

    rng = np.random.default_rng(seed)
    n_pairs = max(1, n_games // 2)
    schedule: list[tuple[str, str, str, int]] = []
    for k in range(n_pairs):
        t1 = teams[int(rng.integers(len(teams)))]
        t2 = teams[int(rng.integers(len(teams)))]
        schedule.append((t1, t2, "p1", seed + 100 + 2 * k))
        schedule.append((t2, t1, "p2", seed + 100 + 2 * k + 1))
    schedule = schedule[:n_games]

    results: list[DiagnosticGameResult] = []
    kept_wins = 0
    kept_losses = 0
    for idx, (t1, t2, side, gseed) in enumerate(schedule):
        res = run_diagnostic_game(
            battle_cls=battle_cls,
            tracker_cls=tracker_cls,
            dex=dex,
            learner_model=learner_model,
            learner_tables=learner_tables,
            opponent=opponent,
            opp_tables=opp_tables,
            team1=t1,
            team2=t2,
            learner_side=side,
            game_idx=idx,
            seed=gseed,
            catalog=catalog,
            device=device,
            temperature=temperature,
            turn_limit=turn_limit,
            record_trace=(kept_wins < show_wins or kept_losses < show_losses),
            search_cfg=search_cfg,
            belief_sampler=belief_sampler,
            target_encoder=target_encoder,
            batch_cls=batch_cls,
            format_belief_index=format_belief_index,
        )
        if res.outcome == "win" and kept_wins < show_wins:
            kept_wins += 1
        elif res.outcome == "loss" and kept_losses < show_losses:
            kept_losses += 1
        else:
            res.trace = []
        results.append(res)

    return summarize_diagnostics(results), results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect Poke-Zero battle replays and diagnostics.")
    p.add_argument("--checkpoint", required=True, help="Path to Poke-Zero .pt checkpoint")
    p.add_argument("--format-json", required=True, help="Path to gen9championsbssregmc.json")
    p.add_argument("--val-pool", required=True, help="Path to validation packed teams")
    p.add_argument("--opponent", choices=["heuristic", "random", "snapshot"], default="heuristic")
    p.add_argument("--opponent-checkpoint", default="", help="Required when --opponent snapshot")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--show-wins", type=int, default=2)
    p.add_argument("--show-losses", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    p.add_argument("--search-ply", type=int, choices=[0, 1], default=0, help="Inference lookahead depth (0=off, 1=1-ply)")
    p.add_argument("--search-worlds", type=int, default=8, help="Determinized worlds per 1-ply search")
    p.add_argument(
        "--search-settle-turns",
        type=int,
        default=0,
        help="Extra greedy policy settling turns after 1-ply branch (0=pure 1-ply)",
    )
    p.add_argument("--search-samples", type=int, default=1, help="RNG rollout samples per (me, opp) pair per world")
    p.add_argument("--search-max-me", type=int, default=8, help="Max candidate actions kept for acting side")
    p.add_argument("--search-max-opp", type=int, default=4, help="Max candidate opponent actions per world")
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
    p.add_argument("--no-search-belief", action="store_true", help="Disable Opponent Belief Head in Tracker.world")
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
    p.add_argument("--set-catalog-pool", default="", help="Optional human teams .txt pool for set-level BeliefSampler")
    p.add_argument("--set-catalog-ai-pool", default="", help="Optional AI ladder .txt pool (separate prior weight)")
    p.add_argument("--set-catalog-ai-weight", type=float, default=0.0, help="AI ladder prior weight relative to human pool (0.0=human only)")
    p.add_argument("--set-world-ratio", type=float, default=0.75, help="Fraction of search worlds using correlated set catalog")
    p.add_argument("--use-speed-obs", action="store_true", help="Enable Tracker obsSpeLo/obsSpeHi filtering in BeliefSampler")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    import ninjask

    dex = ninjask.Dex.load(args.format_json)
    format_data = load_format_json(args.format_json)
    catalog = build_catalog(format_data)
    teams = [ln.strip() for ln in Path(args.val_pool).read_text(encoding="utf-8").splitlines() if ln.strip()]

    learner, _ = load_checkpoint(args.checkpoint, map_location=device)
    learner.to(device)

    if args.opponent == "random":
        opp: Any = RandomPolicy()
    elif args.opponent == "snapshot":
        if not args.opponent_checkpoint:
            raise ValueError("--opponent-checkpoint is required with --opponent snapshot")
        opp, _ = load_checkpoint(args.opponent_checkpoint, map_location=device)
        opp.to(device)
    else:
        opp = CalcHeuristicPolicy()

    search_cfg = (
        SearchConfig(
            ply=args.search_ply,
            worlds=args.search_worlds,
            samples_per_pair=args.search_samples,
            max_me_actions=args.search_max_me,
            max_opp_actions=args.search_max_opp,
            me_kl=args.search_me_kl,
            opp_kl=args.search_opp_kl,
            opp_temp=args.search_opp_temp,
            use_belief=not args.no_search_belief,
            preview_search=not args.no_preview_search,
            preview_max_me=args.search_preview_max_me,
            preview_max_opp=args.search_preview_max_opp,
            preview_worlds=args.search_preview_worlds,
            preview_rollout_temp=args.search_preview_temp,
            settle_turns=args.search_settle_turns,
            sample_foe_brought=not args.no_sample_foe_brought,
            use_belief_filter=bool(args.use_belief_filter),
        )
        if args.search_ply > 0
        else None
    )

    set_catalog = None
    if args.set_catalog_pool or args.set_catalog_ai_pool:
        h_pool = [ln.strip() for ln in Path(args.set_catalog_pool).read_text(encoding="utf-8").splitlines() if ln.strip()] if args.set_catalog_pool else []
        a_pool = [ln.strip() for ln in Path(args.set_catalog_ai_pool).read_text(encoding="utf-8").splitlines() if ln.strip()] if args.set_catalog_ai_pool else []
        set_catalog = OpponentSetCatalog.from_team_pools(
            catalog,
            format_data,
            human_teams=h_pool,
            ai_teams=a_pool,
            human_weight=(1.0 if h_pool else 0.0),
            ai_weight=float(args.set_catalog_ai_weight),
        )

    summary, results = run_diagnostics(
        battle_cls=ninjask.Battle,
        tracker_cls=ninjask.Tracker,
        dex=dex,
        learner_model=learner,
        opponent=opp,
        teams=teams,
        n_games=args.games,
        seed=args.seed,
        catalog=catalog,
        device=device,
        temperature=args.temperature,
        show_wins=args.show_wins,
        show_losses=args.show_losses,
        search_cfg=search_cfg,
        format_data=format_data,
        batch_cls=ninjask.Batch,
        set_catalog=set_catalog,
        set_world_ratio=float(args.set_world_ratio),
        use_speed_obs=(True if (args.use_speed_obs or set_catalog is not None) else False),
    )

    print("=== Poke-Zero Replay Diagnostic Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    shown_wins = [r for r in results if r.outcome == "win" and r.trace][: args.show_wins]
    shown_losses = [r for r in results if r.outcome == "loss" and r.trace][: args.show_losses]

    if shown_wins:
        print(f"\n=== Sample Wins ({len(shown_wins)}) ===")
        for r in shown_wins:
            print(format_game_replay(r))
            print()

    if shown_losses:
        print(f"\n=== Sample Losses ({len(shown_losses)}) ===")
        for r in shown_losses:
            print(format_game_replay(r))
            print()


if __name__ == "__main__":
    main()

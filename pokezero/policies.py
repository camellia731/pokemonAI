"""Fair baseline policies operating strictly on ``Batch.observe_rich`` buffers."""

from __future__ import annotations

from typing import Any

import numpy as np


def masked_pick_from_scores(
    scores: np.ndarray,
    refused: np.ndarray | None,
    rng: np.random.Generator,
    temperature: float = 0.0,
    epsilon: float = 0.0,
) -> int:
    """Pick one legal choice index respecting ``refused`` mask."""
    n = len(scores)
    if n == 0:
        raise ValueError("No legal choices to pick from")
    valid = np.ones(n, dtype=bool)
    if refused is not None and len(refused) == n:
        cand_valid = ~refused
        if cand_valid.any():
            valid = cand_valid

    valid_idx = np.flatnonzero(valid)
    if epsilon > 0.0 and rng.random() < epsilon:
        return int(rng.choice(valid_idx))

    masked = np.where(valid, scores, -1e9)
    if temperature <= 1e-6:
        max_val = masked.max()
        ties = np.flatnonzero(valid & (masked >= max_val - 1e-6))
        if len(ties) == 1:
            return int(ties[0])
        return int(rng.choice(ties))

    scaled = (masked - masked[valid_idx].max()) / temperature
    probs = np.where(valid, np.exp(np.clip(scaled, -40.0, 0.0)), 0.0)
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        return int(rng.choice(valid_idx))
    probs /= total
    return int(rng.choice(n, p=probs))


class RandomPolicy:
    """Uniform random legal policy (respecting refused-choice masks)."""

    def choose(
        self,
        obs_dict: dict[str, Any],
        decision_indices: np.ndarray,
        refused_masks: list[np.ndarray] | None,
        rng: np.random.Generator,
        greedy: bool = False,
    ) -> np.ndarray:
        off = np.frombuffer(obs_dict["offsets"], dtype=np.uint32)
        picks = np.zeros(len(decision_indices), dtype=np.int64)
        for pos, d_idx in enumerate(decision_indices):
            s = int(off[d_idx])
            e = int(off[d_idx + 1])
            n = e - s
            rmask = refused_masks[pos] if refused_masks is not None else None
            valid = ~rmask if (rmask is not None and len(rmask) == n and (~rmask).any()) else np.ones(n, dtype=bool)
            picks[pos] = int(rng.choice(np.flatnonzero(valid)))
        return picks


class CalcHeuristicPolicy:
    """Strong fair heuristic using ``Batch.observe_rich(include_calc=True)`` features.

    Reads only Tracker-derived ``action_meta``, ``action_calc``, and ``mon_feat``:
    - Picks highest-damage / KO / speed-favored moves, switches out of lethal hazards/retaliations
      into stronger offensive matchups, and picks strong diverse trios at team preview.
    """

    def __init__(self, temperature: float = 0.0, epsilon: float = 0.0) -> None:
        self.temperature = temperature
        self.epsilon = epsilon

    def score_decision_rows(
        self,
        mon_feat_d: np.ndarray,
        meta_rows: np.ndarray,
        calc_rows: np.ndarray,
    ) -> np.ndarray:
        """Compute scalar heuristic score for every legal action row of one decision."""
        n = len(meta_rows)
        kinds = meta_rows[:, 0]
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        # Team preview (kind == 4)
        if kinds[0] == 4:
            # Own mon summary: active strength from non-zero mon_feat + type diversity
            own_present = mon_feat_d[:6, 0] > 0.5
            own_mega = mon_feat_d[:6, 5]
            own_types = mon_feat_d[:6, 32:50]  # (6, 18)
            mon_scores = own_present.astype(np.float32) * (1.0 + 0.35 * own_mega)
            scores = np.zeros(n, dtype=np.float32)
            for i in range(n):
                p0, p1, p2 = int(meta_rows[i, 1]), int(meta_rows[i, 2]), int(meta_rows[i, 3])
                if not (0 <= p0 < 6 and 0 <= p1 < 6 and 0 <= p2 < 6):
                    continue
                trio_cov = np.clip(own_types[p0] + own_types[p1] + own_types[p2], 0.0, 1.0).sum()
                scores[i] = 1.2 * mon_scores[p0] + mon_scores[p1] + mon_scores[p2] + 0.25 * float(trio_cov)
            return scores

        scores = np.zeros(n, dtype=np.float32)
        for i in range(n):
            k = int(kinds[i])
            c = calc_rows[i]
            if k in (1, 3):  # Move or Struggle/Recharge
                damaging = float(c[3])
                immune = float(c[4])
                acc = float(c[5])
                exp_fast = float(c[8])
                ko_fast = float(c[9])
                ko2_fast = float(c[10])
                exp_bulk = float(c[11])
                ko_bulk = float(c[12])
                ord_fast = float(c[14])
                foe_retal_ko = float(c[17])
                prio = float(c[18])
                mega = float(c[2])
                if damaging > 0.5:
                    dmg_score = (
                        1.8 * ko_fast
                        + 1.0 * ko_bulk
                        + 0.45 * ko2_fast
                        + 1.15 * exp_fast
                        + 0.75 * exp_bulk
                        + 0.35 * ord_fast * (ko_fast + 0.4 * exp_fast)
                        + 0.25 * prio
                        - 2.5 * immune
                        + 0.15 * acc
                    )
                    if ko_fast > 0.5 and foe_retal_ko > 0.5 and ord_fast > 0.6:
                        dmg_score += 0.8
                    scores[i] = dmg_score + 0.22 * mega - (0.3 if k == 3 else 0.0)
                else:
                    # Non-damaging status move (setup, hazard, recovery, Protect, status)
                    scores[i] = 0.58 + 0.20 * mega - 0.30 * foe_retal_ko
            elif k == 2:  # Switch
                haz_dmg = float(c[3])
                tspikes = float(c[4])
                web = float(c[5])
                off_dmg_f = float(c[6])
                off_ko_f = float(c[7])
                ord_f = float(c[10])
                retal_dmg = float(c[12])
                retal_ko = float(c[13])
                foe_stab = float(c[14]) * 4.0
                sw_stab = float(c[15]) * 4.0

                # Active mon's estimated danger approximated from first move row if present, else baseline
                sw_score = (
                    0.55 * off_dmg_f
                    + 0.70 * off_ko_f
                    + 0.18 * ord_f
                    + 0.12 * sw_stab
                    - 0.90 * retal_dmg
                    - 1.35 * retal_ko
                    - 1.60 * haz_dmg
                    - 0.25 * max(tspikes, 0.0)
                    - 0.15 * web
                    - 0.15 * foe_stab
                )
                # Penalize optional switching slightly so we do not loop endlessly
                scores[i] = sw_score - 0.35
            else:  # Pass
                scores[i] = -0.50
        return scores

    def choose(
        self,
        obs_dict: dict[str, Any],
        decision_indices: np.ndarray,
        refused_masks: list[np.ndarray] | None,
        rng: np.random.Generator,
        greedy: bool = False,
    ) -> np.ndarray:
        off = np.frombuffer(obs_dict["offsets"], dtype=np.uint32)
        rows_total = int(off[-1])
        m_total = obs_dict["n"]
        mon_feat = np.frombuffer(obs_dict["mon_feat"], dtype=np.float32).reshape(m_total, 12, -1)
        action_meta = np.frombuffer(obs_dict["action_meta"], dtype=np.int8).reshape(rows_total, -1)
        action_calc = np.frombuffer(obs_dict["action_calc"], dtype=np.float32).reshape(rows_total, -1)

        temp = 0.0 if greedy else self.temperature
        eps = 0.0 if greedy else self.epsilon
        picks = np.zeros(len(decision_indices), dtype=np.int64)
        for pos, d_idx in enumerate(decision_indices):
            s = int(off[d_idx])
            e = int(off[d_idx + 1])
            sc = self.score_decision_rows(mon_feat[d_idx], action_meta[s:e], action_calc[s:e])
            rmask = refused_masks[pos] if refused_masks is not None else None
            picks[pos] = masked_pick_from_scores(sc, rmask, rng, temperature=temp, epsilon=eps)
        return picks

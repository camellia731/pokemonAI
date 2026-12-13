"""Pure decisions for one frozen six-world league trial and one player crossover."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np


def _length(row, n):
    return isinstance(row, (list, tuple)) and len(row) == n


def _lineups(brought):
    return _length(brought, 2) and all(
        _length(side, 2)
        and all(
            _length(trio, 3)
            and all(type(i) is int and 0 <= i < 6 for i in trio)
            and len(set(trio)) == 3
            for trio in side
        )
        for side in brought
    )


def validate(spec, records) -> list[float]:
    """Return two-leg points in frozen card order, without discarding draws.

    Scores follow the evaluated team (selection/confirm) or the candidate
    pilot (player) across seats. A cutoff must be recorded as a half point.
    """
    teams, cards = spec.get("teams"), spec.get("cards")
    if (
        spec.get("worlds") != 6
        or not spec.get("phase")
        or not isinstance(teams, dict)
        or not teams
        or not all(isinstance(x, str) and x.strip() for kv in teams.items() for x in kv)
        or len(set(teams.values())) != len(teams)
        or not isinstance(cards, (list, tuple))
        or not cards
        or not _length(records, len(cards))
    ):
        raise ValueError("Invalid or incomplete six-world schedule")
    seen, owners, totals = set(), {}, []
    for i, (card, record) in enumerate(zip(cards, records, strict=True)):
        if not _length(card, 3) or not isinstance(record, dict):
            raise ValueError(f"Invalid card or record at {i}")
        a, b, seed = card
        if (
            not all(isinstance(x, str) and x in teams for x in (a, b))
            or type(seed) is not int
            or not 0 <= seed < 2**31
            or type(record.get("id")) is not int
            or record["id"] != i
            or type(record.get("seed")) is not int
            or record["seed"] != seed
        ):
            raise ValueError(f"Card, index or seed mismatch at {i}")
        # The only shared randomness is across entrants facing one fixed target.
        owner = i if spec["phase"] == "player" else b
        if (a, b, seed) in seen or owners.setdefault(seed, owner) != owner:
            raise ValueError(f"Duplicate card or unrelated reuse of seed at {i}")
        seen.add((a, b, seed))
        scores, done = record.get("scores"), record.get("completed")
        if (
            not _length(scores, 2)
            or not _length(done, 2)
            or not _lineups(record.get("brought"))
            or any(
                type(x) not in (int, float)
                or x not in (0, 0.5, 1)
                or type(finished) is not bool
                or (not finished and x != 0.5)
                for x, finished in zip(scores, done, strict=True)
            )
        ):
            raise ValueError(f"Missing or inconsistent seat results at {i}")
        totals.append(float(sum(scores)))
    return totals


def _panel(spec, records, phase):
    if spec.get("phase") != phase:
        raise ValueError(f"Expected {phase} trials")
    totals = validate(spec, records)
    panel = defaultdict(dict)
    for (a, b, seed), value in zip(spec["cards"], totals, strict=True):
        if not re.fullmatch(r"league(?:0|[1-9][0-9]*)", b):
            raise ValueError("Expected a league opponent")
        panel[a][b, seed] = value
    keys = next(iter(panel.values())).keys()
    if any(row.keys() != keys for row in panel.values()):
        raise ValueError("Every entrant must face the same opponents and seeds")
    return panel


def _number(tag, prefix):
    if not isinstance(tag, str) or not re.fullmatch(prefix + r"(?:0|[1-9][0-9]*)", tag):
        raise ValueError(f"Expected {prefix} followed by a numeric ID")
    return int(tag[len(prefix) :])


def _sign_flip(diffs):
    """Exact inclusive upper tail, using twice the points for integer support."""
    distribution = Counter({0: 1})
    for x in diffs:
        if x:
            step = int(2 * x)
            updated = Counter()
            for total, n in distribution.items():
                updated[total + step] += n
                updated[total - step] += n
            distribution = updated
    threshold = 2 * sum(diffs)
    return (
        sum(n for total, n in distribution.items() if total >= threshold)
        / distribution.total()
    )


def _outcome(records, diffs, alpha):
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ValueError("Expected a significance level in (0, 1)")
    p = _sign_flip(diffs)
    cutoffs = sum(r["completed"].count(False) for r in records)
    return {
        "ties": sum(r["scores"].count(0.5) for r in records),
        "cutoffs": cutoffs,
        "p": p,
        "promote": not cutoffs and sum(diffs) > 0 and p <= alpha,
    }


def admission(spec, records, *, candidate, incumbent, alpha) -> dict:
    """Run one preselected challenger against one incumbent on fresh paired trials."""
    _number(candidate, "c")
    _number(incumbent, "league")
    panel = _panel(spec, records, "confirm")
    if panel.keys() != {candidate, incumbent}:
        raise ValueError("Confirmation must contain exactly the two selected entrants")
    left, right = panel[candidate], panel[incumbent]
    diffs = [value - right[key] for key, value in left.items()]
    games_each = 2 * len(diffs)
    points = sum(left.values())
    decision = _outcome(records, diffs, alpha)
    # No promotion on ambiguous team outcomes, including completed draws.
    decision["promote"] &= decision["ties"] == 0 and 2 * points >= games_each
    return {
        **decision,
        "candidate": candidate,
        "incumbent": incumbent,
        "games_each": games_each,
        "candidate_points": points,
        "incumbent_points": sum(right.values()),
        "pair_diffs": diffs,
        "rate": points / games_each,
        "delta": sum(diffs) / games_each,
    }


def player_decision(spec, records, *, alpha) -> dict:
    """Keep the teams fixed and flip pilot advantages once per matchup, not per seed."""
    if spec.get("phase") != "player":
        raise ValueError("Expected player crossover trials")
    totals = validate(spec, records)
    groups, counts = Counter(), Counter()
    for (a, b, _), points in zip(spec["cards"], totals, strict=True):
        key = tuple(sorted((a, b)))
        groups[key] += int(2 * points - 2)
        counts[key] += 1
    if len(set(counts.values())) != 1:
        raise ValueError("Uneven player crossover coverage")
    diffs = list(groups.values())
    n = 2 * len(totals)
    return {
        **_outcome(records, diffs, alpha),
        "games": n,
        "points": sum(totals),
        "rate": sum(totals) / n,
        "wins_minus_losses_by_matchup": diffs,
    }


def solve_cfr_plus_nash(
    win_mat: np.ndarray,
    *,
    uniform_mix: float = 0.15,
    n_iters: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate a symmetric zero-sum equilibrium with regret matching+.

    Antisymmetrizes ``win_mat`` to zero-sum ``A = 0.5 * (W - W.T)`` with ``A_ii = 0`` and
    returns the iteration-weighted average strategy and its uniform exploration mixture.
    Noisy empirical payoffs and a finite iteration budget can leave mass on inferior teams.
    """
    m = int(win_mat.shape[0])
    if m == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    if m == 1:
        one = np.ones(1, dtype=np.float64)
        return one, one.copy()

    w_clean = np.asarray(win_mat, dtype=np.float64)
    w_clean = np.where(np.isfinite(w_clean), w_clean, 0.5)
    a_mat = 0.5 * (w_clean - w_clean.T)
    np.fill_diagonal(a_mat, 0.0)

    u = np.full(m, 1.0 / float(m), dtype=np.float64)
    p = u.copy()
    regrets = np.zeros(m, dtype=np.float64)
    p_avg = np.zeros(m, dtype=np.float64)
    w_sum = 0.0

    for t in range(1, max(10, int(n_iters)) + 1):
        v = a_mat @ p
        cur_u = float(p @ v)
        regrets = np.maximum(0.0, regrets + (v - cur_u))
        r_sum = float(regrets.sum())
        if r_sum > 1e-12:
            p = regrets / r_sum
        else:
            p = u.copy()
        wt = float(t)
        p_avg += wt * p
        w_sum += wt

    p_nash = (p_avg / w_sum) if w_sum > 0.0 else u.copy()
    p_nash = np.where(p_nash >= 1e-5, p_nash, 0.0)
    s_n = float(p_nash.sum())
    p_nash = (p_nash / s_n) if s_n > 0.0 else u.copy()

    mix = float(np.clip(uniform_mix, 0.0, 1.0))
    p_eval = (1.0 - mix) * p_nash + mix * u
    p_eval /= float(p_eval.sum())
    return p_nash, p_eval

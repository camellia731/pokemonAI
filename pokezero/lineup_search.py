"""Offline team-preview research with frozen pilots and simultaneous choices.

A lineup is e.g. "134": lead in slot 1, reserves in slots 3 and 4.
Payoffs belong to the first roster, even in games where it plays as p2.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import chain, product

import numpy as np

import ninjask
from pokezero.model import observe_batch, unpack_rich_obs
from pokezero.pilot_replay import play

# Same CPU inference wave as the original all-lineup study, counted in seat pairs.
_BATCH_PAIRS = 192 // 2


def strategy(matrix):
    """Maximin mixture and value for a finite rectangular zero-sum game."""
    from scipy.optimize import linprog

    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite payoff matrix")
    n, m = a.shape
    result = linprog(
        [0] * n + [-1],
        A_ub=np.column_stack([-a.T, np.ones(m)]),
        b_ub=np.zeros(m),
        A_eq=[[1] * n + [0]],
        b_eq=[1],
        bounds=[(0, 1)] * n + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Cannot solve preview game: {result.message}")
    return result.x[:n], float(result.x[-1])


def preview_orders(dex, pilot, team, foe):
    """Engine indices and separate Raw rankings, each based on its own observation."""
    batch = ninjask.Batch(dex, 1)
    batch.reset_many([0], [team], [foe], [1])
    obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
    battle = batch.battle(0)
    commands = battle.legal_choices("p1")
    orders = [c.split()[1] for c in commands]
    if (
        obs["who"].tolist() != [[0, 0], [0, 1]]
        or not obs["preview"].all()
        or obs["offsets"].tolist() != [0, 60, 120]
        or len(orders) != 60
        or len(set(orders)) != 60
        or commands != battle.legal_choices("p2")
    ):
        raise ValueError("Expected 60 common singles preview choices")
    scores = pilot.forward(obs)[0].reshape(2, 60)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid preview logits")
    return orders, [[orders[i] for i in np.argsort(-v, kind="stable")] for v in scores]


def _integer(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.bool_))


class LineupSearch:
    """One measurement cache per fixed pair of complete rosters and frozen pilot."""

    def __init__(self, dex, pilot, team, foe):
        self._dex, self._pilot = dex, pilot
        self._team, self._foe = team, foe
        self.orders, self._prior = preview_orders(dex, pilot, team, foe)
        self.raw, self.reply = (p[0] for p in self._prior)
        self._indices = {order: i for i, order in enumerate(self.orders)}
        # One entry stores both legs for this exact seed, never an estimated score.
        self._cache = {}
        self._searches = []

    @property
    def ranked_rows(self):
        return list(self._prior[0])

    @property
    def games(self):
        return 2 * len(self._cache)

    @property
    def unfinished(self):
        return sum(pair.count("X") for pair in self._cache.values())

    def record(self):
        return {
            "team": self._team,
            "foe": self._foe,
            "orders": self.orders.copy(),
            "prior": deepcopy(self._prior),
            "raw": self.raw,
            "reply": self.reply,
            "games": self.games,
            "unfinished": self.unfinished,
            "cards": [[*key, pair] for key, pair in self._cache.items()],
            "searches": deepcopy(self._searches),
        }

    def _fill(self, cards, seeds):
        pending = {}
        for row, col in cards:
            for seed in seeds:
                key = row, col, seed
                if key not in self._cache:
                    pending[key] = None
        # Keep each seat pair together so play() always scores our roster.
        keys = list(pending)
        for start in range(0, len(keys), _BATCH_PAIRS):
            block = keys[start : start + _BATCH_PAIRS]
            cases = []
            for row, col, seed in block:
                a, b = self._indices[row], self._indices[col]
                cases.extend(
                    [
                        (self._team, self._foe, seed, a, b),
                        (self._foe, self._team, seed, b, a),
                    ]
                )
            scores, _ = play(self._dex, cases, self._pilot)
            if len(scores) != len(cases) or set(scores) - set("WLDX"):
                raise RuntimeError("Missing or invalid battle results")
            for i, key in enumerate(block):
                self._cache[key] = scores[2 * i : 2 * i + 2]

    def _matrix(self, rows, cols, seeds):
        games = [
            "".join(self._cache[r, c, s] for s in seeds) for r, c in product(rows, cols)
        ]
        low = np.array([g.count("W") + 0.5 * g.count("D") for g in games])
        width = np.array([g.count("X") for g in games])
        shape = (len(rows), len(cols))
        return (
            games,
            low.reshape(shape) / (2 * len(seeds)),
            width.reshape(shape) / (2 * len(seeds)),
        )

    def measure(self, rows, cols, *, seed, pairs):
        """Measure a grid on [seed, seed+pairs), once per seat and seed.

        X is an unresolved game. Show the two equilibrium extremes as well as
        the midpoint convention used to nominate responses during research.
        """
        if not _integer(seed) or not _integer(pairs) or seed < 0 or pairs < 1:
            raise ValueError("Expected a nonnegative seed and positive pair count")
        seeds = range(int(seed), int(seed) + int(pairs))
        rows, cols = list(rows), list(cols)
        for lines in (rows, cols):
            if (
                not lines
                or len(set(lines)) != len(lines)
                or any(line not in self._indices for line in lines)
            ):
                raise ValueError("Expected nonempty, distinct legal lineups")
        self._fill(product(rows, cols), seeds)
        games, lower, width = self._matrix(rows, cols, seeds)
        matrix = lower + width / 2
        own, value = strategy(matrix)
        foe, opposite = strategy(-matrix.T)
        if not np.isclose(value, -opposite):
            raise RuntimeError("Inconsistent preview game dual values")
        low = high = value
        if width.any():
            low = strategy(lower)[1]
            high = strategy(lower + width)[1]
        return {
            "rows": rows,
            "cols": cols,
            "seed": seeds.start,
            "pairs": len(seeds),
            "games": games,
            "matrix": matrix.tolist(),
            "own": own.tolist(),
            "foe": foe.tolist(),
            "value": value,
            "low": low,
            "high": high,
        }

    def _responses(self, table, seeds):
        # Evaluate both responses against the SAME pre-expansion mixtures.
        # Only positive-mass opposing actions contribute to the expectation.
        x, y = np.asarray(table["own"]), np.asarray(table["foe"])
        rows = [a for a, w in zip(table["rows"], x, strict=True) if w > 0]
        cols = [a for a, w in zip(table["cols"], y, strict=True) if w > 0]
        own, opp = self._prior
        self._fill(chain(product(own, cols), product(rows, opp)), seeds)
        _, low, width = self._matrix(own, cols, seeds)
        row_scores = (low + width / 2) @ y[y > 0]
        _, low, width = self._matrix(rows, opp, seeds)
        col_scores = x[x > 0] @ (low + width / 2)
        i, j = int(row_scores.argmax()), int(col_scores.argmin())
        return own[i], opp[j], float(row_scores[i]), float(col_scores[j])

    def best_reply(self, fit, *, seed, pairs):
        """Attack a locked policy, including lineups that never entered the grid."""
        rows = [r for r, w in zip(fit["rows"], fit["own"], strict=True) if w > 0]
        weights = [w for w in fit["own"] if w > 0]
        t = self.measure(rows, self._prior[1], seed=seed, pairs=pairs)
        score = np.asarray(weights) @ t["matrix"]
        j = int(score.argmin())
        return {
            "col": t["cols"][j],
            "score": float(score[j]),
            "seed": seed,
            "pairs": pairs,
        }

    def solve(self, *, seed, pairs, rounds, rows=(), cols=()):
        """Bounded double oracle. Keep every historical row and counterexample.

        The same finite seed panel defines the empirical game in all rounds.
        For confirmation, freeze the two mixtures and measure on fresh seeds.
        """
        if not _integer(rounds) or rounds < 0:
            raise ValueError("Expected a nonnegative number of rounds")
        rows = list(dict.fromkeys([*rows, self.raw]))
        cols = list(dict.fromkeys([*cols, self.reply]))
        table = self.measure(rows, cols, seed=seed, pairs=pairs)
        seeds = range(table["seed"], table["seed"] + table["pairs"])
        log = {"seed": table["seed"], "pairs": table["pairs"], "steps": []}
        for _ in range(rounds):
            row, col, upper, lower = self._responses(table, seeds)
            v = table["value"]
            log["steps"].append(
                {
                    "rows": table["rows"],
                    "cols": table["cols"],
                    "own": table["own"],
                    "foe": table["foe"],
                    "value": v,
                    "row": row,
                    "col": col,
                    "response_high": upper,
                    "response_low": lower,
                }
            )
            if row not in rows and upper > v and not np.isclose(upper, v):
                rows.append(row)
            if col not in cols and lower < v and not np.isclose(lower, v):
                cols.append(col)
            if rows == table["rows"] and cols == table["cols"]:
                break
            table = self.measure(rows, cols, seed=seed, pairs=pairs)
        log["rows"], log["cols"] = table["rows"].copy(), table["cols"].copy()
        self._searches.append(log)
        return table

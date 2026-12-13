"""Frozen six-world cards and versioned league payoff updates."""

import itertools

import numpy as np

from pokezero.cycle_decision import solve_cfr_plus_nash
from pokezero.cycle_runner import SEARCH_REVISION, freeze, read


def spec(phase, files_hash, teams, cards):
    return {
        "phase": phase,
        "worlds": 6,
        "hashes": files_hash,
        "teams": teams,
        "cards": cards,
    }


def reuse(cache, before, league, target_hashes, k, *, revision=SEARCH_REVISION):
    """Only reuse unaltered opponents in the same seats under the same player."""
    if not cache or target_hashes != before["hashes"]:
        return {}
    if (
        cache["worlds"] != 6
        or cache["hashes"] != target_hashes
        or cache["history"] != before["history"]
    ):
        raise ValueError("Prior is from a different league, format or player")
    retained = {}
    tags = list(league)
    for (i, j), row in zip(
        itertools.combinations(range(len(tags)), 2), cache["series"], strict=True
    ):
        if [i, j] != [row["i"], row["j"]] or any(
            x is not None and (type(x) not in (int, float) or x not in (0, 0.5, 1))
            for x in row["scores"]
        ):
            raise ValueError("Invalid payoff cache")
        if (
            all(league[tags[t]] == cache["history"][t] for t in (i, j))
            and len(row["scores"]) == k * 2
            and None not in row["scores"]
        ):
            retained[tags[i], tags[j]] = row["scores"]
    return retained if cache.get("search_revision") == revision else {}


def posterior(table, budget):
    """Draw one reciprocal payoff per unordered pair, average the resulting CFR+ strategies."""
    n = len(table["history"])
    # A turn-limit cutoff contributes no information. A completed draw is half a point.
    scores = np.asarray([row["scores"] for row in table["series"]], dtype=float)
    wins = np.nansum(scores, axis=1)
    counts = np.isfinite(scores).sum(axis=1)
    rng = np.random.default_rng([budget["seed"], budget["posterior_draws"]])
    samples = rng.beta(
        1 + wins, 1 + counts - wins, size=(budget["posterior_draws"], len(wins))
    )
    i, j = np.triu_indices(n, 1)
    m = np.full((n, n), 0.5)
    weights = []
    for row in samples:
        m[i, j], m[j, i] = row, 1 - row
        weights.append(solve_cfr_plus_nash(m, uniform_mix=0)[0])
    return np.mean(weights, axis=0).tolist()


def refresh(runner, before, league, inputs, source, budget):
    cache_path = runner.path / "prior.json"
    cache = read(cache_path) if cache_path.exists() else None
    k = budget["payoff_pairs"]
    rows = reuse(cache, before, league, inputs, k, revision=runner.search_revision)
    kept = len(rows)
    cards = [
        c
        for c in read(runner.path / "draws.json")["payoff"]
        if tuple(c[:2]) not in rows
    ]
    if cards:
        doc = spec("payoff", inputs, league, cards)
        results = runner.job(doc, source=source)
        for (a, b, _), r in zip(cards, results, strict=True):
            rows.setdefault((a, b), []).extend(
                score if done else None
                for score, done in zip(r["scores"], r["completed"], strict=True)
            )
    series = []
    tags = list(league)
    for i, j in itertools.combinations(range(len(league)), 2):
        scores = rows[tags[i], tags[j]]
        if len(scores) != 2 * k:
            raise ValueError("Incomplete payoff table")
        series.append({"i": i, "j": j, "scores": scores})
    table = {
        "history": list(league.values()),
        "worlds": 6,
        "hashes": inputs,
        "series": series,
    }
    if runner.search_revision is not None:
        table["search_revision"] = runner.search_revision
    freeze(runner.path / "payoffs.json", table)
    return posterior(table, budget), kept

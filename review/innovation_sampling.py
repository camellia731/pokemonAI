"""Audit only, no new games. Run python -m review.innovation_sampling from the root."""

import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from review.mixed_reply_probe import COLS, FILE, ORDERS, ROWS, game

DATA = Path("review/innovation_results.json")
FOES = ("156", "625")
WEIGHTS = np.array([9, 43])  # Exact ratio recovered from the prior game, checked below.


def history():
    d = json.loads(FILE.read_bytes())
    columns = list(d["lead_report"]["mixed"]["scores"])
    rows = ROWS + ["146", "236", "634"]

    def matrix(stage, rs, cs):
        s = d[stage]
        return np.array([[game.score(s["games"][r + c]) for c in cs] for r in rs]) / (
            2 * s["pairs"]
        )

    fit = matrix("check", ROWS, COLS)
    new_col = matrix("last_holdout", ROWS, ["625"])
    before, _ = game.strategy(fit)
    after, _ = game.strategy(np.column_stack((fit, new_col)))
    panel = matrix("lead_test", rows, columns)
    x, v = game.strategy(panel)
    y, negv = game.strategy(-panel.T)
    assert np.isclose(v, -negv)
    assert np.allclose(y[[columns.index(c) for c in FOES]], WEIGHTS / WEIGHTS.sum())
    assert np.allclose(x, np.array([25, 0, 27, 0, 0, 0]) / 52)
    print(
        "check + 625",
        after,
        "minima",
        (before @ panel[:3]).min(),
        (after @ panel[:3]).min(),
        "lead_test",
        v,
        x,
        y,
    )


def evaluate(rank, held):
    """Integrate random breaking of selection ties and of held-out winner ties."""
    winner = held == held.max(axis=1, keepdims=True)
    metrics = []
    propensities = []
    for k in (1, 8):
        cut = np.partition(rank, -k, axis=1)[:, -k, None]
        higher, ties = rank > cut, rank == cut
        fraction = (k - higher.sum(axis=1)) / ties.sum(axis=1)
        selected = higher + fraction[:, None] * ties
        assert np.allclose(selected.sum(axis=1), k)
        propensities.append(selected.mean(axis=0))
        metrics.append((selected * held).sum(axis=1).mean() / k)
        if k == 8:
            metrics.append(
                ((selected * winner).sum(axis=1) / winner.sum(axis=1)).mean()
            )
    return np.concatenate([metrics, *propensities])


def read_seats(stage, arm):
    n = stage["pairs"]
    seats = np.empty((n, 2, len(ORDERS), 2))
    for i, order in enumerate(ORDERS):
        key = f"{arm}{i:02}" if arm else order
        for c, foe in enumerate(FOES):
            s = stage["games"][f"{key}:{foe}"]
            assert len(s) == 2 * n and set(s) <= set("WLD")
            seats[:, c, i] = np.array([game.score(t) for t in s]).reshape(n, 2)
    return seats


def separate_seeds(seats):
    """Eight distinct seeds; one game per seed, balanced seats within both columns."""
    rng = np.random.default_rng(73000)
    estimates = []
    n = len(seats)
    cols = np.repeat([0, 1], [2, 6])
    positions = np.arange(8) % 2
    paired = seats.mean(axis=-1)
    for _ in range(20):
        order = rng.random((500, n)).argsort(axis=1)
        test = paired[order[:, 8:]].mean(axis=1)
        held = np.einsum("ncr,c->nr", test, WEIGHTS) / WEIGHTS.sum()
        for side in (positions, 1 - positions):
            outcomes = seats[order[:, :8], cols, :, side]
            rank = 3 * WEIGHTS[0] * outcomes[:, :2].sum(axis=1) + WEIGHTS[1] * outcomes[
                :, 2:
            ].sum(axis=1)
            estimates.append(evaluate(rank, held))
    return np.mean(estimates, axis=0)


def comparison(pool, arm):
    seats = read_seats(pool, arm)
    points = seats.mean(axis=-1)
    print(arm, "paired agreement", (seats[..., 0] == seats[..., 1]).mean())
    n = len(points)
    assert n == 16 and len(ORDERS) == 60
    # Four unique screening seeds, shared across methods and all candidate rows.
    j = np.array(list(combinations(range(n), 4)))
    trials = points[j]
    rest = (points.sum(axis=0) - trials.sum(axis=1)) / (n - 4)
    held = np.einsum("ncr,c->nr", rest, WEIGHTS) / WEIGHTS.sum()
    p = WEIGHTS / WEIGHTS.sum()
    results = {name: [] for name in ("balanced", "stratified", "random", "reference")}
    results["distinct"] = [(1.0, separate_seeds(seats))]
    results["reference"].append(
        (1.0, evaluate(np.einsum("ntcr,c->nr", trials, WEIGHTS), held))
    )
    for cols in product(range(2), repeat=4):
        mask = np.array(cols) == 0
        a = trials[:, mask, 0].sum(axis=1)
        b = trials[:, ~mask, 1].sum(axis=1)
        # Draws from y receive unit weight. Fixed splits use y times each column mean.
        results["random"].append((p[list(cols)].prod(), evaluate(a + b, held)))
        k = int(mask.sum())
        if k in (1, 2):
            rank = WEIGHTS[0] * (4 - k) * a + WEIGHTS[1] * k * b
            name = "stratified" if k == 1 else "balanced"
            results[name].append((1.0, evaluate(rank, held)))
    summary = {}
    for name, entries in results.items():
        weights, values = zip(*entries, strict=True)
        scores = np.average(values, axis=0, weights=weights)
        print(arm, name, "top 1 / mean top 8 / retention", scores[:3])
        summary[name] = scores[3:].reshape(2, len(ORDERS))
    return summary


def independent(summary, stage, arm):
    # Fixed selection frequencies from the screening data only.
    seats = read_seats(stage, arm)
    print("paired agreement", (seats[..., 0] == seats[..., 1]).mean())
    held = np.einsum("ncr,c->nr", seats.mean(axis=-1), WEIGHTS) / WEIGHTS.sum()
    means = held.mean(axis=0)
    best = means == means.max()
    per_seed = {}
    print(
        "independent",
        stage["seed"],
        "highest",
        [(r, means[i]) for i, r in enumerate(ORDERS) if best[i]],
    )
    for name, (first, eight) in summary.items():
        assert np.allclose([first.sum(), eight.sum()], [1, 8])
        per_seed[name] = held @ first
        print(
            name,
            "top 1 / mean top 8 / retention",
            first @ means,
            eight @ means / 8,
            eight[best].mean(),
        )
    if len(held) >= 32:
        n = len(held)
        rng = np.random.default_rng(stage["seed"])
        freq = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
        for name, row in per_seed.items():
            if name != "stratified":
                delta = per_seed["stratified"] - row
                print(
                    "stratified minus",
                    name,
                    delta.mean(),
                    np.quantile(freq @ delta, [0.025, 0.975]),
                )


def shortlist_trial(pool, independent_stage):
    """Paired Monte Carlo splits. Keep final judging seeds out of the two selections."""
    rng = np.random.default_rng(76000)
    seats = read_seats(pool, "B")
    first = seats.mean(axis=-1)
    second = read_seats(independent_stage, "B").mean(axis=-1)
    assert len(first) == 16 and len(second) == 32
    w156, w625 = WEIGHTS
    full = np.einsum("ncr,c->nr", second, WEIGHTS)
    runs = {}
    for _ in range(20):
        order = rng.random((500, 16)).argsort(axis=1)
        split = rng.random((500, 32)).argsort(axis=1)
        tie = rng.random((500, len(ORDERS)))
        rerank = full[split[:, :16]].sum(axis=1) + rng.random(tie.shape) / 8
        test = full[split[:, 16:]].mean(axis=1) / WEIGHTS.sum()
        data = first[order[:, :4]]
        low = rng.random((500, 4, 1)) < WEIGHTS[0] / WEIGHTS.sum()
        separate = seats[order[:, :8], np.repeat([0, 1], [2, 6]), :, np.arange(8) % 2]
        # Form weighted column means up to a common factor, keeping exact ties.
        choices = {
            "balanced": w156 * data[:, :2, 0].sum(axis=1)
            + w625 * data[:, 2:, 1].sum(axis=1),
            "stratified": 3 * w156 * data[:, 0, 0] + w625 * data[:, 1:, 1].sum(axis=1),
            "random": np.where(low, data[:, :, 0], data[:, :, 1]).sum(axis=1),
            "reference": np.einsum("ntcr,c->nr", data, WEIGHTS),
            "distinct": 3 * w156 * separate[:, :2].sum(axis=1)
            + w625 * separate[:, 2:].sum(axis=1),
        }
        for name, rank in choices.items():
            # All non-tied ranks differ by at least 1/4 point.
            ids = np.argpartition(rank + tie / 8, -8, axis=1)[:, -8:]
            top = np.take_along_axis(rerank, ids, axis=1).argmax(axis=1)
            rows = np.arange(len(ids))
            winners = ids[rows, top]
            runs.setdefault(name, []).append((test[rows, winners], winners))
    for name, chunks in runs.items():
        scores, ids = zip(*chunks, strict=True)
        print(
            "two-stage",
            name,
            "mean",
            np.mean(scores),
            "P(435)",
            np.mean(np.array(ids) == ORDERS.index("435")),
        )


if __name__ == "__main__":
    history()
    data = json.loads(DATA.read_bytes())
    assert np.allclose(data["source"]["y"], WEIGHTS / WEIGHTS.sum())
    print("probability of missing 156", (WEIGHTS[1] / WEIGHTS.sum()) ** 4)
    summary = comparison(data["pool"], "B")
    for key, arm in [("existing", None), ("sampling_holdout", "B")]:
        if key in data:
            assert data[key]["seed"] >= data["pool"]["seed"] + data["pool"]["pairs"]
            independent(summary, data[key], arm)
    for arm in "CDE":
        if arm + "59:625" in data["pool"]["games"]:
            comparison(data["pool"], arm)
    if "sampling_holdout" in data:
        shortlist_trial(data["pool"], data["sampling_holdout"])

"""CPU-only local review. Run from the repository root with python -m review.mixed_reply_probe."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from review import preview_reply_probe as game

FILE = Path("review/mixed_reply_results.json")
PREV = json.loads(game.OUT.read_bytes())
NAME = "bellibolt"
ORDERS = list(PREV["initial"][0]["first"])
ROWS = ["346", "645", "436"]
COLS = PREV["cols"] + ["512", "526"]
TARGET = ["156", "215"]
OLD = np.array([7 / 12, 5 / 12, 0])
NEW = np.array([0.434, 0.256, 0.310])
assert len(ORDERS) == 60
assert COLS == ["214", "125", "156", "215", "124", "425", "512", "526"]


def simulate(job):
    keys, offset, pairs = job
    cards = [(k[:3], k[3:]) for k in keys]
    return dict(
        zip(keys, game.play(game.teams[NAME], cards, offset, pairs), strict=True)
    )


def save(data):
    FILE.write_text(json.dumps(data, indent=2), encoding="utf8")


def measure(pool, data, label, rows, cols, seed, pairs):
    stage = data.setdefault(label, {"seed": seed, "pairs": pairs, "games": {}})
    assert (stage["seed"], stage["pairs"]) == (seed, pairs)
    games = stage["games"]
    keys = list(
        dict.fromkeys(r + c for r, c in product(rows, cols) if r + c not in games)
    )
    width = max(1, 64 // pairs)
    if keys:
        jobs = [(keys[i : i + width], seed, pairs) for i in range(0, len(keys), width)]
        for out in pool.map(simulate, jobs):
            games.update(out)
        save(data)
        print(label, "+", len(keys) * 2 * pairs, "games", flush=True)
    return np.array(
        [[game.score(games[r + c]) / (pairs * 2) for c in cols] for r in rows]
    )


def first(pool, data):
    screen = measure(pool, data, "targets", ORDERS, TARGET, 71000, 4)
    order = lambda v: np.argsort(-v, kind="stable")[:8].tolist()
    tops = [order(screen[:, j]) for j in range(2)]
    mix = order(screen.mean(axis=1))
    print("shortlists", [[ORDERS[i] for i in ids] for ids in tops + [mix]], flush=True)
    # Same 60x2 screen, 16 card repeats per method. Overlapping cards are replayed once.
    shortlist = [ORDERS[i] for i in sorted(set(tops[0] + tops[1] + mix))]
    follow = measure(pool, data, "repeat", shortlist, TARGET, 71100, 16)
    best = []
    for j in range(2):
        top = [ORDERS[i] for i in tops[j]]
        best.append(max(top, key=lambda o: follow[shortlist.index(o), j]))
    best_mix = max(
        [ORDERS[i] for i in mix], key=lambda o: follow[shortlist.index(o)].mean()
    )
    print("selected", best, best_mix, flush=True)
    data["picks"] = {"individual": best, "mixed": best_mix}
    save(data)
    check = measure(pool, data, "check", ROWS, COLS, 71200, 32)
    print("check", check * 64, "old", OLD @ check, "new", NEW @ check, flush=True)
    opp = measure(pool, data, "opponents", ROWS, ORDERS, 71300, 4)
    groups = []
    for w in (OLD, NEW):
        groups.append([ORDERS[i] for i in np.argsort(w @ opp, kind="stable")[:8]])
    print("counter shortlists", groups, flush=True)
    union = list(dict.fromkeys(groups[0] + groups[1]))
    replies = measure(pool, data, "replies", ROWS, union, 71400, 16)
    extra = [
        min(g, key=lambda c: (w @ replies)[union.index(c)])
        for w, g in zip((OLD, NEW), groups, strict=True)
    ]
    print("replies", extra, flush=True)
    data["extra"] = extra
    save(data)
    final_cols = list(dict.fromkeys(COLS + extra))
    final_rows = list(dict.fromkeys(ROWS + best + [best_mix]))
    matrix = measure(pool, data, "audit", final_rows, final_cols, 71500, 32)
    print(
        "audit",
        final_rows,
        final_cols,
        matrix * 64,
        OLD @ matrix[:3],
        NEW @ matrix[:3],
        flush=True,
    )


def from_note():
    # Cell fractions from 64 past games per cell for 346,645 and 32 quoted in the note for 436.
    a = (
        np.array(
            [
                [62, 62, 16, 48, 64, 62, 39, 47],
                [34, 1, 64, 5, 14, 13, 8, 20],
                [52, 42, 46, 56, 20, 64, 60, 48],
            ],
            dtype=float,
        )
        / 64
    )
    assert np.allclose(game.strategy(a)[0], NEW, atol=0.0005)
    return a


def second(pool, data):
    y, neg = game.strategy(-from_note().T)
    active = [c for c, w in zip(COLS, y, strict=True) if w > 0]
    print("new restricted foe", active, y, "value", -neg, flush=True)
    t = measure(pool, data, "response2", ORDERS, active, 71600, 4)
    top = [ORDERS[i] for i in np.argsort(-(t @ y[y > 0]), kind="stable")[:8]]
    f = measure(pool, data, "second_repeat", top, active, 71700, 16)
    winner = top[int((f @ y[y > 0]).argmax())]
    data["winner2"] = winner
    print("response 2", winner, "shortlist", top, "scores", f @ y[y > 0], flush=True)
    extended = list(
        dict.fromkeys(
            ROWS + data["picks"]["individual"] + [data["picks"]["mixed"], winner]
        )
    )
    train = measure(pool, data, "check", extended, COLS, 71200, 32)
    confirm = measure(pool, data, "audit", extended, COLS, 71500, 32)
    print("exploratory arms", extended, flush=True)
    for subset in [ROWS[:2], ROWS, ROWS[:2] + data["picks"]["individual"], extended]:
        ix = [extended.index(r) for r in subset]
        mix, val = game.strategy(train[ix])
        print(
            "rows",
            subset,
            "train",
            val,
            "mix",
            mix,
            "audit",
            mix @ confirm[ix],
            flush=True,
        )
    # Freeze the final mixed policy before challenging it from outside the eight columns.
    x, _ = game.strategy(train)
    ix = np.flatnonzero(x > 1e-10)
    support = [extended[i] for i in ix]
    weights = x[ix]
    table = measure(pool, data, "last_screen", support, ORDERS, 71800, 4)
    top = [ORDERS[i] for i in np.argsort(weights @ table, kind="stable")[:8]]
    res = measure(pool, data, "last_repeat", support, top, 71900, 16)
    candidates = [top[i] for i in np.argsort(weights @ res, kind="stable")[:3]]
    print("stress", support, weights, candidates, flush=True)
    # Keep common seats and seeds across the two previous policies and the challenger.
    shared = list(dict.fromkeys(ROWS + support))
    z = measure(pool, data, "last_holdout", shared, candidates, 72000, 32)
    scores = weights @ z[[shared.index(r) for r in support]]
    data["last"] = {
        "support": support,
        "weights": weights.tolist(),
        "opponents": candidates,
        "rows": shared,
        "scores": scores.tolist(),
    }
    print(
        "test", z * 64, "old", OLD @ z[:3], "proposed", NEW @ z[:3], "expanded", scores
    )
    save(data)


def lead_check(pool, data):
    # The opponent's 625 and 526 use the same three. Test every lead of
    # the original eight columns' trios, without tuning either policy on them.
    trios = {tuple(sorted(c)) for c in COLS}
    columns = [c for c in ORDERS if tuple(sorted(c)) in trios]
    assert len(columns) == 15
    single = ROWS[:2] + data["picks"]["individual"]
    mixed = ROWS[:2] + [data["picks"]["mixed"]]
    rows = list(dict.fromkeys(ROWS + single + mixed + [data["winner2"]]))
    fitted = measure(pool, data, "check", rows, COLS, 71200, 32)
    policies = {"old": (ROWS, OLD), "note": (ROWS, NEW)}
    for name, subset in [
        ("refit", ROWS[:2]),
        ("individual", single),
        ("mixed", mixed),
        ("extended", rows),
    ]:
        ix = [rows.index(r) for r in subset]
        policies[name] = (subset, game.strategy(fitted[ix])[0])
    result = measure(pool, data, "lead_test", rows, columns, 72100, 32)
    report = {}
    for name, (subset, weights) in policies.items():
        scores = weights @ result[[rows.index(r) for r in subset]]
        original = min(scores[columns.index(c)] for c in COLS)
        worst = columns[scores.argmin()]
        print(name, "8 vs 15", original, scores.min(), worst, flush=True)
        report[name] = {
            "mix": dict(zip(subset, weights.tolist(), strict=True)),
            "scores": dict(zip(columns, scores.tolist(), strict=True)),
        }
    data["lead_report"] = report
    # Resample seeds jointly across all cells, preserving both seats per seed.
    stage = data["lead_test"]
    pairs = stage["pairs"]
    samples = np.array(
        [
            [
                [game.score(s[i : i + 2]) / 2 for i in range(0, 2 * pairs, 2)]
                for s in (stage["games"][r + c] for c in columns)
            ]
            for r in rows
        ]
    )
    assert np.allclose(samples.mean(axis=2), result)
    rng = np.random.default_rng(72100)
    freq = rng.multinomial(pairs, np.full(pairs, 1 / pairs), size=10000) / pairs
    minima = {}
    for name, (subset, weights) in policies.items():
        cell = np.einsum("r,rcs->cs", weights, samples[[rows.index(r) for r in subset]])
        minima[name] = (freq @ cell.T).min(axis=1)
    intervals = {}
    for a, b in [("note", "old"), ("mixed", "individual"), ("extended", "mixed")]:
        delta = minima[a] - minima[b]
        intervals[a + "-" + b] = np.quantile(delta, [0.025, 0.975]).tolist()
    data["lead_bootstrap"] = intervals
    print("paired seed bootstrap, 15 columns", intervals, flush=True)
    save(data)


if __name__ == "__main__":
    report = json.loads(FILE.read_bytes()) if FILE.exists() else {}
    with ProcessPoolExecutor(max_workers=4, initializer=game.init) as executor:
        first(executor, report)
        second(executor, report)
        lead_check(executor, report)

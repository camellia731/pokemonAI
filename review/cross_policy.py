"""Offline Raw pilot comparison. Run from the repository root with python -m review.cross_policy."""

import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from pokezero.pilot_replay import play as raw_play
from review import bench_probe as bp

g = bp.g
OUT = Path("review/cross_policy.json")
PACK = json.loads(Path("review/innovation_pack.json").read_bytes())
ROWS = ["345", "435", "534", "346", "436", "634", "124", "214", "412"]
COLS = ["156", "625", "526", "214", "412", "425", "512"]
TRAIN = ["main", "trial1", "trial2"]
HELD = ["trial3", "phase2_r41_A"]
bp.MODELS["phase2_r41_A"] = Path("artifacts/phase2_r41/A/best.pt")
SEEDS = {"train": (87000, 8), "test": (87100, 16)}


def play(cards, foe, seed, pairs):
    team = PACK["packed"]
    cases = []
    for r, c in cards:
        for s in range(seed, seed + pairs):
            cases.extend(
                [
                    (team, g.FOE, s, g.ids[r], g.ids[c]),
                    (g.FOE, team, s, g.ids[c], g.ids[r]),
                ]
            )
    text = raw_play(g.pp.DECK, cases, g.pilot, foe=foe)[0].replace("X", "D")
    k = 2 * pairs
    return {r + c: text[j * k : (j + 1) * k] for j, (r, c) in enumerate(cards)}


def measure(d, split, models):
    seed, pairs = SEEDS[split]
    data = d.setdefault(split, {})
    width = 128 // pairs
    for model in models:
        if model in data:
            continue
        t = time.monotonic()
        foe = bp.controller(model)
        cards = list(product(ROWS, COLS))
        scores = {}
        for j in range(0, len(cards), width):
            scores.update(play(cards[j : j + width], foe, seed, pairs))
        data[model] = scores
        save(d)
        print(
            split,
            model,
            len(scores) * pairs * 2,
            round(time.monotonic() - t, 1),
            flush=True,
        )


def save(d):
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2), encoding="utf8")
    tmp.replace(OUT)


def matrix(d, split, models):
    return np.array(
        [
            [
                g.score(d[split][m][r + c]) / (2 * SEEDS[split][1])
                for m in models
                for c in COLS
            ]
            for r in ROWS
        ]
    )


def policies(d):
    result = {}
    for group, models in (("single", ["main"]), ("multiple", TRAIN)):
        for n in [6, 9]:
            x, value = g.strategy(matrix(d, "train", models)[:n])
            p = {r: float(w) for r, w in zip(ROWS[:n], x, strict=True) if w > 1e-10}
            result[group + str(n)] = {"p": p, "value": float(value)}
    return result


def check(d):
    panels = {"fit_models": TRAIN, "held_models": HELD}
    a, b = SEEDS["train"]
    c, n = SEEDS["test"]
    assert not set(range(a, a + b)).intersection(range(c, c + n))
    for split, models in (("train", TRAIN), ("test", TRAIN + HELD)):
        assert set(models) == set(d[split])
        for model in models:
            records = d[split][model]
            assert set(records) == {r + j for r, j in product(ROWS, COLS)}
            assert all(
                len(v) == SEEDS[split][1] * 2 and set(v) <= set("WLD")
                for v in records.values()
            )
    freq = np.random.default_rng(c).multinomial(n, [1 / n] * n, size=10000) / n
    result = {}
    for panel, models in panels.items():
        cols = [(m, j) for m, j in product(models, COLS)]
        world = np.array(
            [
                [
                    [
                        g.score(d["test"][m][r + j][2 * i : 2 * i + 2]) / 2
                        for i in range(n)
                    ]
                    for m, j in cols
                ]
                for r in ROWS
            ]
        )
        assert np.allclose(world.mean(axis=2), matrix(d, "test", models))
        sims = {}
        scores = {}
        for name, q in d["policies"].items():
            x = np.array([q["p"].get(r, 0) for r in ROWS])
            assert np.isclose(x.sum(), 1) and x.min() >= 0
            per_seed = np.einsum("r,rci->ic", x, world)
            v = per_seed.mean(axis=0)
            sims[name] = (freq @ per_seed).min(axis=1)
            scores[name] = {
                "min": float(v.min()),
                "mean": float(v.mean()),
                "worst": cols[v.argmin()],
                "table": {
                    m: {j: float(v[cols.index((m, j))]) for j in COLS} for m in models
                },
            }
            print(
                panel,
                name,
                float(v.min()),
                float(v.mean()),
                cols[v.argmin()],
                v.reshape(len(models), -1).min(axis=1),
            )
        ranges = {}
        for left, right in [
            ("multiple9", "multiple6"),
            ("multiple9", "single9"),
            ("single9", "single6"),
            ("multiple6", "single6"),
        ]:
            delta = sims[left] - sims[right]
            ranges[left + "-" + right] = np.quantile(delta, [0.025, 0.975]).tolist()
        print(panel, ranges)
        result[panel] = {"scores": scores, "ranges": ranges}
    Path("review/cross_policy_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


def main():
    spec = {
        "rows": ROWS,
        "cols": COLS,
        "train": TRAIN,
        "held": HELD,
        "seeds": {k: list(v) for k, v in SEEDS.items()},
        "team": PACK["packed"],
        "foe": g.FOE,
    }
    d = json.loads(OUT.read_bytes()) if OUT.exists() else {"spec": spec}
    assert d["spec"] == spec
    if len(d.get("test", {})) < len(TRAIN + HELD):
        g.init()
        assert not g.pp.DECK.team_problems(PACK["packed"])
        assert bp.rosters()["gar_swap"] == (PACK["packed"], "124")
    measure(d, "train", TRAIN)
    frozen = policies(d)
    if "policies" not in d:
        d["policies"] = frozen
        save(d)
    assert frozen == d["policies"]
    print(frozen, flush=True)
    measure(d, "test", TRAIN + HELD)
    check(d)


if __name__ == "__main__":
    main()

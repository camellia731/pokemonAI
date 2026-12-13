"""Eight-team value-only editing trial. Keep evaluation opponents out of the loop."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from random import Random

import numpy as np

from .cover import edit
from .play import equilibrium, lab, match, write


def rate(pair):
    return (2 + pair[0]["score"] - pair[1]["score"]) / 4


def trial(pool, path, teams, seed, root, r):
    rng = Random(seed)
    n = len(teams)
    mat = np.zeros((n, n))
    games = {}
    pairs = list(combinations(range(n), 2))
    tasks = [(path, teams[i], teams[j], rng.randrange(2**31)) for i, j in pairs]
    for (i, j), pair in zip(pairs, pool.map(match, tasks), strict=True):
        mat[i, j] = 2 * rate(pair) - 1
        mat[j, i] = -mat[i, j]
        games[f"{i}-{j}"] = pair
    mix = equilibrium(mat)[0]
    practice = rng.choices(teams, weights=mix, k=8)
    tasks = [(path, team, practice, rng.randrange(2**31)) for team in teams]
    edits = list(pool.map(edit, tasks))
    # Independent draws from the same mixture. Gate on the proposed edit alone.
    rivals = rng.choices(teams, weights=mix, k=8)
    seeds = [rng.randrange(2**31) for _ in rivals]
    tasks = [
        (path, change["tuned"], t, s) for change in edits for t, s in zip(rivals, seeds)
    ]
    gate = list(pool.map(match, tasks))
    scores = np.array([rate(pair) for pair in gate]).reshape(n, -1).mean(1)
    after = [
        row["tuned"] if s > 0.5 else parent
        for s, row, parent in zip(scores, edits, teams)
    ]
    write(
        root / f"round-{r}.json",
        {
            "seed": seed,
            "before": teams,
            "games": games,
            "mix": mix.tolist(),
            "practice": practice,
            "edits": edits,
            "rivals": rivals,
            "gate": gate,
            "scores": scores.tolist(),
            "after": after,
        },
    )
    print(
        r,
        "gate",
        scores,
        "changed",
        sum(a != b for a, b in zip(teams, after)),
        flush=True,
    )
    return after, edits


def evaluate(root, pool, path, arms, seed, foes):
    n = len(foes)
    results = {}
    for name, teams in arms.items():
        tasks = [
            (path, t, f, seed + i) for i, (t, f) in enumerate(product(teams, foes))
        ]
        scores = list(pool.map(match, tasks))
        write(
            root / f"test-{name}.json", {"teams": teams, "foes": foes, "games": scores}
        )
        results[name] = np.array([rate(pair) for pair in scores]).reshape(len(teams), n)
        print(name, results[name].mean(), results[name].mean(1), flush=True)
    write(root / "rates.json", {k: v.tolist() for k, v in results.items()})


def run(root, path, seed, workers, n):
    rng = Random(seed)
    teams = [lab().team(rng) for _ in range(8)]
    arms = {"original": teams}
    with ProcessPoolExecutor(workers) as pool:
        for r in range(1, 4):
            teams, edits = trial(pool, path, teams, seed + r, root, r)
            if r == 1:
                for key in ("mean", "cover", "tuned"):
                    arms[key] = [row[key] for row in edits]
        write(root / "pool.json", {"seed": seed, "teams": teams, "model": str(path)})
        rng = Random(seed + 50000)
        foes = [lab().team(rng) for _ in range(n)]
        evaluate(root, pool, path, arms | {"final": teams}, seed + 50000, foes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--seed", type=int, default=620012)
    cli.add_argument("--foes", type=int, default=24)
    args = cli.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    if any(args.root.glob("round-*.json")):
        raise FileExistsError("Use a fresh output folder")
    run(
        args.root,
        args.weights or args.root / "value-2.pt",
        args.seed,
        args.workers,
        args.foes,
    )

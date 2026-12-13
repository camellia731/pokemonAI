"""Hide six unseen species' sets only during our simultaneous preview."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

import ninjask
from pokezero.search_payoff import solve

from .play import SIDES, actions, branch, game, lab, model, write
from .roster import HOLDOUT


@cache
def _rentals():
    pool = {sid: set() for sid in HOLDOUT}
    for split in ("train", "val"):
        path = Path(f"artifacts/singles_pool_{split}_v2.txt")
        for team in path.read_text(encoding="utf8").splitlines():
            for raw in team.split("]"):
                nick, sid, item, *_ = raw.split("|")
                if (sid or nick) in pool and item in lab().items:
                    pool[sid or nick].add(raw)
    return {sid: sorted(sets) for sid, sets in pool.items()}


def _opponent(species, rng):
    pool = _rentals()
    for _ in range(1000):
        sets = [rng.choice(pool[sid]) for sid in species]
        if len({s.split("|")[2] for s in sets}) == 4:
            return lab().validate("]".join(sets))
    raise ValueError("Could not draw a legal rental team")


def _solve(mats):
    n, m = mats[0].shape
    return solve(
        mats, [np.full(m, 1 / m)] * len(mats), np.full(n, 1 / n), use_rust=True
    )


def _grid(b, value, seed):
    a, c = (actions(b, s) for s in SIDES)
    leaves = [branch(b, x, y, seed) for x, y in product(a, c)]
    return value(leaves).reshape(len(a), len(c))


def _previews(team, species, value, rng):
    """Rank the same 12 synthetic worlds with no access to the actual rental sets."""
    drafts = [lab().team(rng, species) for _ in range(12)]
    # Four common matchups, each lead on either side appears once.
    sides = [rng.sample("1234", 4) for _ in SIDES]
    pairs = [[f"team {r[i]}{r[i - 1]}" for r in sides] for i in range(4)]
    base = rng.getrandbits(48)
    matrices, costs = [], []
    for guess in drafts:
        b = ninjask.Battle(lab().dex, team, guess, base)
        matrices.append(_grid(b, value, base))
        # Low p1 value after one simultaneous turn means high opponent threat.
        cost = 0
        for i, (a, c) in enumerate(pairs):
            opening = branch(b, a, c, base)
            cost += _solve([_grid(opening, value, base + 1 + i)])[2]
        costs.append(cost)
    groups = {
        "random": list(range(6)),
        "threat": sorted(range(12), key=costs.__getitem__)[:6],
    }
    policies = {k: _solve([matrices[j] for j in ix])[0] for k, ix in groups.items()}
    return policies, {k: [drafts[i] for i in ix] for k, ix in groups.items()}


def blind(task):
    path, team, seed = task
    species = Random(f"species-{seed}").sample(HOLDOUT, 4)
    value = model(path).evaluate
    policies, guesses = _previews(team, species, value, Random(f"belief-{seed}"))
    # Draw the actual hidden opponent only after both policies are fixed.
    foe = _opponent(species, Random(f"rental-{seed}"))
    row = {"team": team, "seed": seed, "foe": foe}
    for arm, policy in {**policies, "open": None}.items():
        run = game(team, foe, seed, value, preview=policy)
        pick, enemy = run["history"][0]
        if row.setdefault("enemy_pick", enemy) != enemy:
            raise ValueError("Opponent preview changed across arms")
        result = {"pick": pick, "score": run["score"], "timeout": run["timeout"]}
        if arm in guesses:
            hits = 0
            for guess in guesses[arm]:
                for x, y in zip(guess.split("]"), foe.split("]"), strict=True):
                    hits += len(
                        set(x.split("|")[4].split(","))
                        & set(y.split("|")[4].split(","))
                    )
            result["move_hits"] = hits  # 6 worlds × 4 members × 4 moves
        row[arm] = result
    return row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--n", type=int, default=96)
    cli.add_argument("--seed", type=int, default=3290773)
    args = cli.parse_args()
    teams = json.loads((args.root / "pool.json").read_bytes())["teams"]
    tasks = [
        (args.root / "value-2.pt", teams[i % len(teams)], args.seed + i)
        for i in range(args.n)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(blind, tasks))
    summary = {}
    for arm in ("random", "threat", "open"):
        scores = [r[arm]["score"] for r in rows]
        summary[arm] = {
            "wins": scores.count(1),
            "losses": scores.count(-1),
            "draws": scores.count(0),
            "timeouts": sum(r[arm]["timeout"] for r in rows),
        }
        if arm != "open":
            summary[arm]["move_recall"] = sum(r[arm]["move_hits"] for r in rows) / (
                96 * len(rows)
            )
    summary["changed"] = sum(r["random"]["pick"] != r["threat"]["pick"] for r in rows)
    print(summary, flush=True)
    write(args.root / "blind.json", {"summary": summary, "rows": rows})

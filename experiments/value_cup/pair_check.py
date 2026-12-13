"""Rank two-turn pair proposals once and check unrestricted usage against fresh teams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from pokezero.teams import to_id

from .pairs import probe
from .play import lab, match, model, write


def review(rows, info):
    out = {
        "games": 0,
        "points": 0,
        "both": 0,
        "ordered": 0,
        "fired": 0,
        "linked": 0,
        "timeouts": 0,
    }
    for pair in rows:
        for side, g in enumerate(pair):
            preview = g["history"][0][side]
            both = preview in ("team 12", "team 21")
            fired = any(
                actor == f"p{side + 1}a: " + info["receiver"]
                and to_id(move) == info["move"]
                for actor, move in g["moves"]
            )
            out["games"] += 1
            out["points"] += (1 + (1 - 2 * side) * g["score"]) / 2
            out["timeouts"] += g["timeout"]
            out["both"] += both
            out["ordered"] += preview == "team 12"
            out["fired"] += fired
            out["linked"] += fired and preview == "team 12"
    return out


def run(root, workers, seed, n):
    path = root / "value-2.pt"
    data = probe(lab(), model(path).evaluate, seed)
    print(data["n_probes"], data["diagnostic"], data["ranked"][:2], flush=True)
    rng = Random(seed + 1)
    panel = [lab().team(rng) for _ in range(n)]
    write(root / "pairs.json", data | {"panel": panel, "seed": seed})
    with ProcessPoolExecutor(workers) as pool:
        for key in ("teams", "controls"):
            tasks = [
                (path, t, f, seed + 1000 + i)
                for t in data[key]
                for i, f in enumerate(panel)
            ]
            scores = list(pool.map(match, tasks))
            rows = [
                review(scores[n * i : n * (i + 1)], info)
                for i, info in enumerate(data["ranked"])
            ]
            print(key, rows, flush=True)
            write(root / f"pairs-{key}.json", {"rows": rows, "games": scores})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--seed", type=int, default=516041)
    cli.add_argument("--foes", type=int, default=16)
    args = cli.parse_args()
    run(args.root, args.workers, args.seed, args.foes)

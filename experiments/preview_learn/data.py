"""Matched team blocks. The learner only observes the player's own preview."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.attribution.prepare import OUT as PREVIOUS
from experiments.condition_search.discover import INPUT, Lab, player, read
from pokezero import direct_draft
from pokezero.cycle_runner import files_at
from pokezero.direct_player import _public
from pokezero.lineup_search import preview_orders
from pokezero.pilot_replay import play

OUT = Path(__file__).parent / "results"


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


def groups(teams, n):
    if len(teams) < 4 * n:
        raise ValueError("Not enough teams")
    return [
        [list(p) for p in product(teams[i : i + 2], teams[i + 2 : i + 4])]
        for i in range(0, 4 * n, 4)
    ]


def design(*, followup=False):
    torch.set_num_threads(2)
    data = read(INPUT.parent / "prepared" / "plan.json")
    seen = {_public(t) for t in data["history"]}
    seen.update(_public(r[k]) for r in read(PREVIOUS / "panel.json") for k in ("team", "foe"))
    first_seed = 900000 if followup else 880000
    rng = np.random.default_rng(first_seed)

    def unique(pool):
        teams = []
        for i in rng.permutation(len(pool)):
            t = pool[i]
            if _public(t) not in seen:
                teams.append(t)
                seen.add(_public(t))
        return teams

    base = groups(unique(data["pool"]), 76)
    # New held-out teams have no public six in common with the original candidate pool.
    if followup:
        seen.update(
            _public(t) for b in read(OUT / "split.json")["test"] for pair in b for t in pair
        )
    fresh = []
    for seed in range(first_seed + 1, first_seed + 5):
        teams, origins, _ = direct_draft.generate(
            data["history"],
            files_at(INPUT),
            INPUT / "drafter.pt",
            seed=seed,
            proposals=20,
            counts=read(INPUT.parent / "report.json")["counts"],
        )
        fresh.extend(
            unique([t for t, o in zip(teams, origins, strict=True) if o["kind"] == "explore"])
        )
        if len(fresh) >= 192:
            break
    rng.shuffle(fresh)
    if followup:
        return groups(fresh, 48)
    return {
        "train": base[:60],
        "dev": base[60:],
        "test": groups(fresh, 48),
        "league": groups(data["history"], len(data["history"]) // 4),
    }


def play_all(lab, pilot, cases, foe=None):
    scores = []
    for i in range(0, len(cases), 192):
        block = cases[i : i + 192]
        s = play(lab.dex, block, pilot, foe=foe)[0]
        if "X" in s:
            s = play(lab.dex, block, pilot, foe=foe, turn_limit=1000)[0]
        if len(s) != len(block) or set(s) - set("WLD"):
            raise ValueError("Unfinished game")
        scores.extend(s)
    return "".join(scores)


def scout(lab, pilot, pairs, idx):
    cards = []
    seed = 881000 + idx * 4
    for i, (team, foe) in enumerate(pairs):
        orders, (_, opp) = preview_orders(lab.dex, pilot, team, foe)
        b = orders.index(opp[0])
        for a in range(len(orders)):
            cards.extend([(team, foe, seed + i, a, b), (foe, team, seed + i, b, a)])
    results = play_all(lab, pilot, cards)
    return {
        "block": idx,
        "orders": orders,
        "scores": [results[i : i + 120] for i in range(0, len(results), 120)],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", nargs="?", type=int, choices=range(4))
    shard = ap.parse_args().shard
    if shard is None:
        split = design()
        print({k: len(v) for k, v in split.items()})
        save("split", split)
    else:
        split = read(OUT / "split.json")
        blocks = split["train"] + split["dev"]
        lab, pilot = Lab(), player()
        batch = []
        for i in range(shard, len(blocks), 4):
            batch.append(scout(lab, pilot, blocks[i], i))
            print(i, flush=True)
        save(f"scout{shard}", batch)

"""Change just the opponent's preview. Freeze its response, then retest the alternatives."""

import argparse
from itertools import product

from experiments.condition_search.discover import Lab, player, read
from experiments.hindsight.play import play
from pokezero.lineup_search import preview_orders

from .paired import factorial
from .prepare import OUT, save


def against(lab, pilot, r, plans, orders, draws):
    cards = [
        (t, r["foe"], seed, seat, script)
        for t, script in plans.values()
        for _ in orders
        for seed, seat in draws
    ]
    replies = [[[0, "", False, "team " + order]] for _ in plans for order in orders for _ in draws]
    runs = []
    for start in range(0, len(cards), 128):
        runs.extend(
            play(lab.dex, pilot, cards[start : start + 128], replies=replies[start : start + 128])
        )
    for game, reply in zip(runs, replies, strict=True):
        if game["steps"][0][1] != reply[0] or game["score"] is None:
            raise ValueError("Invalid response trial")
    return runs


def challenge(lab, pilot, r, paired):
    i = paired["id"]
    proposed = paired["best"]
    plans = factorial(r, paired["picks"])
    _, (_, rank) = preview_orders(lab.dex, pilot, r["team"], r["foe"])
    seed = 871000 + i * 100
    # Do not use any confirmation scores to find or break ties between replies.
    rows = against(lab, pilot, r, {proposed: plans[proposed]}, rank[1:], [(seed, 0), (seed + 1, 0)])
    scores = {
        order: sum(t["score"] for t in rows[j * 2 : j * 2 + 2]) for j, order in enumerate(rank[1:])
    }
    reply = min(scores, key=scores.get)
    frozen = {k: plans[k] for k in ("", "P", "A", "T", proposed)}
    # Same independent seeds for ordinary and targeted opponent preview.
    draws = list(product(range(seed + 2, seed + 18), (0, 1)))
    rows = against(lab, pilot, r, frozen, [rank[0], reply], draws)
    cells = {}
    for j, (key, (_, script)) in enumerate(frozen.items()):
        cells[key] = {}
        for z, opponent in enumerate(("ordinary", "counter")):
            start = (2 * j + z) * len(draws)
            group = rows[start : start + len(draws)]
            cells[key][opponent] = {
                "scores": [g["score"] for g in group],
                "joint": sum(len(g["matched"]) == len(script) for g in group),
            }
    print(
        i,
        proposed,
        rank[0],
        reply,
        [sum(r["counter"]["scores"]) for r in cells.values()],
        flush=True,
    )
    return {
        "id": i,
        "best": proposed,
        "prior": rank[0],
        "reply": reply,
        "screen": scores,
        "cells": cells,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int, choices=range(4))
    shard = ap.parse_args().shard
    panel = read(OUT / "panel.json")
    lab, pilot = Lab(), player()
    rows = []
    for i in range(shard, len(panel), 4):
        pair = read(OUT / f"paired{i:02}.json")
        if pair["best"]:
            rows.append(challenge(lab, pilot, panel[i], pair))
    save(f"counter{shard}", rows)

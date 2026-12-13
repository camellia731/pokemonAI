"""Nominate one set, preview and in-game decision per matchup. No confirmation scores here."""

import argparse

import numpy as np

from experiments.condition_search.discover import Lab, player, read
from experiments.hindsight.play import options, play
from experiments.hindsight.replay import replay

from .prepare import OUT, save


def run_cards(lab, pilot, cards):
    rows = []
    for i in range(0, len(cards), 128):
        rows.extend(play(lab.dex, pilot, cards[i : i + 128]))
    if any(r["score"] is None for r in rows):
        raise ValueError("Unfinished game")
    return rows


def propose(lab, pilot, r, i):
    rng = np.random.default_rng(861000 + i)
    team, foe = r["team"], r["foe"]
    base = 862000 + 100 * i
    logs = run_cards(lab, pilot, [(team, foe, base + j, 0, []) for j in range(2)])
    usable = [j for j, g in enumerate(logs) if g["replayable"]]
    if not usable:
        raise ValueError("No replayable trace")
    j = min(usable, key=lambda m: logs[m]["score"])
    g = {**logs[j], "seed": base + j, "seat": 0, "team": team, "foe": foe}
    root = replay(lab.dex, g, target=0)
    decisions = replay(lab.dex, g)
    if not decisions:
        raise ValueError("No alternatives")
    preview = [e for e in options(root.b, "p1") if e != g["steps"][0][0]]
    moves = [e for n in decisions for e in n.labels if e != g["steps"][n.step][0]]
    proposals = {"T": list(range(len(r["variants"]))), "P": preview, "A": moves}
    for k, v in proposals.items():
        rng.shuffle(v)
        proposals[k] = v[: len(preview) + 1]
        if not v:
            raise ValueError("No proposals: " + k)
    # Spend the same per-proposal budget, break ties by the seeded order above.
    scores = {k: [[] for _ in v] for k, v in proposals.items()}
    active = {k: list(range(len(v))) for k, v in proposals.items()}
    for start, stop, remain in ((2, 4, 4), (4, 10, 1)):
        tasks = [(k, m) for k, ids in active.items() for m in ids]
        cards = []
        for k, m in tasks:
            v = proposals[k][m]
            t, s = (r["variants"][v], []) if k == "T" else (team, [v])
            cards.extend((t, foe, base + a, 0, s) for a in range(start, stop))
        results = run_cards(lab, pilot, cards)
        for p, (k, m) in enumerate(tasks):
            trial = results[p * (stop - start) : (p + 1) * (stop - start)]
            scores[k][m].extend(x["score"] for x in trial)
        for k, ids in active.items():
            active[k] = sorted(ids, key=lambda m: -sum(scores[k][m]))[:remain]
    picks = {k: proposals[k][ids[0]] for k, ids in active.items()}
    print(i, len(proposals["T"]), len(proposals["A"]), picks, flush=True)
    return {
        "id": i,
        "seed": g["seed"],
        "trace": g["steps"],
        "picks": picks,
        "choices": proposals,
        "scores": scores,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int, choices=range(4))
    shard = ap.parse_args().shard
    rows = read(OUT / "panel.json")
    lab, pilot = Lab(), player()
    batch = [propose(lab, pilot, rows[i], i) for i in range(shard, len(rows), 4)]
    save(f"screen{shard}", batch)

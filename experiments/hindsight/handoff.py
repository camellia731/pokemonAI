"""Inspect the next actor at the later decision under every intermediate command."""

import json
from collections import Counter

from experiments.condition_search.discover import Lab, player

from .ablate import ROOT, games_for, summarize
from .challenge import experiments
from .replay import replay


def inspect(lab, pilot, g, c, branch, seeds):
    n = replay(lab.dex, g, target=branch["step"])
    panel = {entry[-1]: (g["team"], [entry]) for entry in n.labels}
    runs = games_for(lab, pilot, g, panel, seeds)
    cells = summarize(panel, runs)
    later = g["steps"][c["step"]][0]
    for cmd, rows in runs.items():
        states = Counter()
        for j, r in enumerate(rows):
            target = next(
                (i for i, (p, _) in enumerate(r["steps"]) if p and p[:3] == later[:3]), None
            )
            if target is None or not r["replayable"]:
                continue
            game = {**g, **r, "seat": j % 2, "seed": seeds[j // 2]}
            x = replay(lab.dex, game, target=target)
            if not x:
                continue
            sides = json.loads(x.b.projection())["sides"]
            us, opp = [
                next(p for p in sides[x.seat ^ k]["pokemon"] if p["isActive"]) for k in (0, 1)
            ]
            boosts = {k: v for k, v in opp["boosts"].items() if v}
            earlier_fainted = any(
                line.split("|")[:3] == ["", "faint", f"p{x.seat + 1}a: " + branch["left"][1]]
                for line in x.b.log(f"p{x.seat + 1}", 0)
            )
            key = (us["hp"] == us["maxhp"], earlier_fainted, tuple(sorted(boosts.items())))
            states[key] += 1
        cells[cmd]["states"] = [
            {"full": k[0], "fainted": k[1], "opponent_boosts": dict(k[2]), "count": v}
            for k, v in states.items()
        ]
        print(cmd, sum(cells[cmd]["scores"]), states, flush=True)
    return {"game": c["game"], "later": later, "cells": cells}


if __name__ == "__main__":
    lab, pilot = Lab(), player()
    rows = [inspect(lab, pilot, g, c, br, range(851000, 851064)) for g, c, br in experiments()]
    (ROOT / "handoff.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")

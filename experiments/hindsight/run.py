"""Run from the repository root with python -m experiments.hindsight.run."""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.condition_search.discover import Lab, player, read

from .mine import research
from .play import play
from .transfer import new_followups, other_species, transfer
from .verify import diagnose, retest, trials

SOURCE = Path("experiments/pilot_study/results/fresh.json")


def record(lab, pilot):
    source = read(SOURCE)
    cards = [
        (t, f, 841000 + i, 0, [])
        for i, (t, f) in enumerate(zip(source["teams"], source["opponents"]))
    ]
    return [
        dict(team=t, foe=f, seed=seed, seat=seat, **row)
        for (t, f, seed, seat, _), row in zip(cards, play(lab.dex, pilot, cards), strict=True)
    ]


def finalists(tables):
    """Fix candidates before confirmation, including transfer attempts for promising originals."""
    seen = set()
    for group, rows in tables.items():
        for row in rows:
            c = row["case"]
            promising = (
                row.get("gain", 0) > 0
                and row.get("interaction", 0) > 0
                and all(row["cells"][k]["joint"] for k in ["00", "01", "10", "11"])
            )
            if promising or (group in ("transfer", "other_species") and c["game"] in seen):
                if group == "primary":
                    seen.add(c["game"])
                yield dict(group=group, **c)


def run(lab, pilot, games, out, opponents=()):
    out.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

    save("games", games)
    stats = Counter()
    cases = []
    seeds = range(842000, 842003)
    for i, game in enumerate(games):
        if game["replayable"]:
            rows = research(lab, pilot, game, seeds, stats)
            cases.extend(dict(game=i, **r) for r in rows)
    save("pairs", {"stats": stats, "cases": cases})
    top = {}
    for c in sorted(cases, key=lambda r: -r["gain"]):
        top.setdefault(c["game"], c)
    print(stats, len(top), "selected traces", flush=True)
    others = {}
    for fn in (transfer, new_followups, other_species):
        stats = Counter()
        data = []
        for i, c in top.items():
            rows = fn(lab, pilot, games[i], c, seeds, stats)
            if rows:
                data.append(max(rows, key=lambda row: row["gain"]))
        others[fn.__name__] = {"stats": stats, "cases": data}
    save("alternatives", others)
    tables = {"primary": trials(lab, pilot, games, list(top.values()), range(843000, 843016))}
    for group, panel in others.items():
        tables[group] = trials(lab, pilot, games, panel["cases"], range(844000, 844016))
    for group, rows in tables.items():
        save(group, rows)
    result = trials(lab, pilot, games, list(finalists(tables)), range(845000, 845064), confirm=True)
    save("confirm", result)
    save("diagnostics", diagnose(lab, pilot, games, result, range(846000, 846064)))
    save("retest", retest(lab, pilot, games, result, opponents, range(847000, 847016)))
    # A missed trigger cannot establish whether the substitute works once selected.
    missed = [
        {"case": dict(group="other_species", **r["case"]), "cells": r["cells"]}
        for r in tables["other_species"]
        if not r["cells"]["11"]["joint"]
    ]
    save("species_check", diagnose(lab, pilot, games, missed, range(848000, 848016)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, help="Replay a recorded games.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lab = Lab()
    pilot = player()
    games = read(args.logs) if args.logs else record(lab, pilot)
    opponents = () if args.logs else read(SOURCE)["opponents"][len(games) :]
    out = args.out or Path(__file__).parent / ("replayed" if args.logs else "results")
    run(lab, pilot, games, out, opponents)

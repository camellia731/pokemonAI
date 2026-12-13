"""Cross T (one set), P (one preview), A (one action) and replay the first decision changed by T."""

import argparse
from collections import Counter
from itertools import combinations

from experiments.condition_search.discover import Lab, player, read
from experiments.hindsight.ablate import first_change, games_for, summarize

from .prepare import OUT, save


def factorial(row, picks):
    plans = {}
    for n in range(4):
        for subset in combinations("APT", n):
            team = row["variants"][picks["T"]] if "T" in subset else row["team"]
            script = [picks[k] for k in ("P", "A") if k in subset]
            plans["".join(subset)] = (team, script)
    return plans


def first_swap(runs):
    # Use a single representative difference, never one instruction per future.
    diffs = Counter(
        first_change(a, b)
        for a, b in zip(runs[""], runs["T"], strict=True)
        if a["replayable"] and b["replayable"]
    )
    diffs.pop(None, None)
    if not diffs:
        return None
    (i, left, right), n = diffs.most_common(1)[0]
    return {"index": i, "before": list(left), "after": list(right), "support": n}


def measure(lab, pilot, g, plans, seeds):
    runs = games_for(lab, pilot, g, plans, seeds)
    cells = summarize(plans, runs)
    for name, cell in cells.items():
        cell["joint"] = sum(len(r["matched"]) == len(cell["script"]) for r in runs[name])
        cell["first_changed"] = {}
        for letter in name:
            if letter == "T":
                continue
            without = name.replace(letter, "")
            command = cell["script"][0 if letter == "P" else -1]
            cell["first_changed"][letter] = sum(
                bool(d and list(d[2]) == command)
                for x, y in zip(runs[without], runs[name], strict=True)
                if x["replayable"] and y["replayable"]
                for d in [first_change(x, y)]
            )
    return cells, runs


def study(lab, pilot, row, proposal):
    i = proposal["id"]
    plans = factorial(row, proposal["picks"])
    base = 865000 + 100 * i
    selection, runs = measure(lab, pilot, row, plans, range(base, base + 8))
    copy = first_swap(runs)
    # Freeze the preliminary diagnosis before any confirmation games.
    best = max(selection, key=lambda k: sum(selection[k]["scores"]))
    if copy:
        plan = (row["team"], [copy["after"]])
        copy["condition"] = next((k for k, p in plans.items() if p == plan), "C")
        plans[copy["condition"]] = plan
    base = 868000 + 100 * i
    check, _ = measure(lab, pilot, row, plans, range(base, base + 64))
    print(i, best, {k: sum(v["scores"]) for k, v in check.items()}, flush=True)
    return {
        "id": i,
        "picks": proposal["picks"],
        "selection": selection,
        "best": best,
        "copy": copy,
        "check": check,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int, choices=range(4))
    shard = ap.parse_args().shard
    lab, pilot = Lab(), player()
    panel = read(OUT / "panel.json")
    for p in read(OUT / f"screen{shard}.json"):
        save(f"paired{p['id']:02}", study(lab, pilot, panel[p["id"]], p))

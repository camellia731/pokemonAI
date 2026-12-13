"""Recompute paired scores from saved games. No network or simulation required."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def audit(folders):
    data = {}
    for root in folders:
        rates = read(root / "rates.json")
        same = None
        for arm, values in rates.items():
            raw = read(root / f"test-{arm}.json")
            draws = [g["seed"] for pair in raw["games"] for g in pair]
            if same is None:
                same = raw["foes"], draws
            if same != (raw["foes"], draws) or draws[::2] != draws[1::2]:
                raise ValueError("Unmatched opponents or game seeds")
            results = np.array([[a["score"], -b["score"]] for a, b in raw["games"]])
            if results.shape != (len(raw["teams"]) * len(raw["foes"]), 2):
                raise ValueError("Missing games")
            np.testing.assert_array_equal((results.mean(1) + 1) / 2, np.ravel(values))
            data.setdefault(arm, []).append(results)
    report = {}
    for arm, blocks in data.items():
        scores = np.concatenate(blocks)
        report[arm] = {
            "games": scores.size,
            "points": float((scores + 1).sum() / 2),
            "wins": int((scores == 1).sum()),
            "draws": int((scores == 0).sum()),
            "rate": float((scores.mean() + 1) / 2),
            "per_pool": [float((b.mean() + 1) / 2) for b in blocks],
        }
    return report


def summarize(root):
    folders = [root, root / "b", root / "c"]
    first = [read(f / "round-1.json") for f in folders]
    edits = [
        entry
        for r in first
        for team in r["edits"]
        for entry in team["edits"].values()
        if entry
    ]
    answer = {
        "fresh": audit(folders),
        "cross": audit([f / "cross" for f in folders]),
        "items": audit([root / "items"]),
        "preview": read(root / "blind.json")["summary"],
        "first_edit": {
            "members": len(edits),
            "states": sum(e["opportunities"] for e in edits),
            "uniquely_best_moves": {
                k: float(np.mean([e[k][1] for e in edits]))
                for k in ("old", "mean", "cover")
            },
        },
    }
    for arm in ("teams", "controls"):
        rows = read(root / f"pairs-{arm}.json")["rows"]
        answer[arm] = {k: sum(row[k] for row in rows) for k in rows[0]} if rows else {}
    return answer


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    out = summarize(args.root)
    serialized = json.dumps(out, indent=2, allow_nan=False)
    file = args.root / "summary.json"
    if file.exists():
        if read(file) != out:
            raise ValueError("Stored summary and game logs disagree")
    else:
        file.write_text(serialized, encoding="utf8")
    print(serialized)

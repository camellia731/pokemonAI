"""Offline equal-game reallocation of the original training cells. No new battles."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from review.cross_policy import COLS, HELD, OUT, ROWS, TRAIN, g, matrix


def compare(d):
    train = np.array(
        [
            [
                [
                    [g.score(d["train"][m][r + c][i : i + 2]) / 2 for c in COLS]
                    for r in ROWS
                ]
                for i in range(0, 16, 2)
            ]
            for m in TRAIN
        ]
    )
    assert train.shape == (3, 8, 9, 7)
    verify = matrix(d, "test", HELD)
    samples = []
    for six in combinations(range(8), 6):
        single = train[0, list(six)].mean(0)
        fixed = [g.strategy(single[:n])[0] for n in (6, 9)]
        for a in combinations(six, 2):
            rest = [i for i in six if i not in a]
            for b in combinations(rest, 2):
                c = [i for i in rest if i not in b]
                cells = np.stack(
                    [train[i, list(group)].mean(0) for i, group in enumerate((a, b, c))]
                )
                # Same budget, different uncertainty sets. Pool pilots by
                # opposing lineup before solving, then still test separately.
                policies = fixed + [
                    g.strategy(payoff[:n])[0]
                    for payoff in (np.column_stack(cells), cells.mean(0))
                    for n in (6, 9)
                ]
                samples.append(
                    [
                        [
                            (p @ verify[: len(p)]).min(),
                            (p @ verify[: len(p)]).mean(),
                            p[6:].sum(),
                        ]
                        for p in policies
                    ]
                )
    values = np.array(samples)
    assert values.shape == (2520, 6, 3)
    labels = ["single6", "single9", "multiple6", "multiple9", "pooled6", "pooled9"]
    scores = {}
    for key, v in zip(labels, values.transpose(1, 0, 2), strict=True):
        scores[key] = {
            "min": v[:, 0].mean(),
            "mean": v[:, 1].mean(),
            "trio": v[:, 2].mean(),
        }
    differences = {}
    for left, right in ((2, 0), (3, 1), (3, 2), (4, 0), (5, 1), (5, 3), (5, 4)):
        delta = values[:, left, 0] - values[:, right, 0]
        differences[labels[left] + "-" + labels[right]] = {
            "mean": float(delta.mean()),
            "quantiles": np.quantile(delta, [0.1, 0.5, 0.9]).tolist(),
            "win": int((delta > 1e-9).sum()),
            "loss": int((delta < -1e-9).sum()),
        }
    return {"scores": scores, "differences": differences}


if __name__ == "__main__":
    summary = compare(json.loads(OUT.read_bytes()))
    print(summary)
    Path("review/cross_policy_budget.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )

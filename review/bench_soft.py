"""Marginalize the two opponent opening decisions, leave all later moves greedy."""

import json
from pathlib import Path

import numpy as np

from review import bench_probe as bp

FILE = Path("review/bench_soft.json")


def softmax(scores):
    z = np.asarray(scores, dtype=np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def probabilities(team, row):
    b = bp.new_batch(team, row)
    data = bp.observe(b)
    logits = bp.g.pilot.forward(data)[0]
    start = []
    picks = []
    for i, (k, seat) in enumerate(data["who"].tolist()):
        side = "p" + str(seat + 1)
        legals = b.battle(k).legal_choices(side)
        a, c = data["offsets"][i : i + 2]
        if seat == k % 2:
            chosen = int(logits[a:c].argmax())
            assert legals[chosen] == "move 1 mega"
        else:
            assert k == len(start) and legals == [
                "move 1",
                "move 2",
                "move 3",
                "move 4",
                "switch 2",
                "switch 3",
            ]
            start.append(logits[a:c])
            chosen = 3
        picks.append(chosen)
    assert not any(b.step(picks))
    data = bp.observe(b)
    logits = bp.g.pilot.forward(data)[0]
    pivot = []
    for i, (k, seat) in enumerate(data["who"].tolist()):
        assert k == len(pivot) and seat != k % 2
        assert b.battle(k).legal_choices("p" + str(seat + 1)) == [
            "switch 2",
            "switch 3",
        ]
        a, c = data["offsets"][i : i + 2]
        pivot.append(logits[a:c])
    assert len(start) == len(pivot) == bp.N * 2
    return softmax(start), softmax(pivot)


def main():
    bp.g.init()
    src = json.loads(bp.FILE.read_bytes())
    data = json.loads(FILE.read_bytes()) if FILE.exists() else {}
    results = []
    for k in ("tox", "gar"):
        team, row = bp.rosters()[k]
        v = data.setdefault(k, {})
        for m in ("s2", "s3"):
            if m not in v:
                v[m] = bp.play(bp.g.pilot, team, row, m)

        def outcome(m, v=v, k=k):
            r = v[m] if m.startswith("s") else src["games"][f"main:{k}:{m}"]
            return np.array([bp.g.score(c) for c in r["score"]])

        p, q = probabilities(team, row)
        flip = q[:, 0] * outcome("42") + q[:, 1] * outcome("43")
        soft_first = np.stack(
            [outcome(m) for m in ("1", "2", "3", "4", "s2", "s3")], axis=1
        )
        val1 = (soft_first * p).sum(axis=1)
        soft_first[:, 3] = flip
        val2 = (soft_first * p).sum(axis=1)
        vals = np.stack([outcome("free"), val1, val2])
        v.update(opening=p.tolist(), pivot=q.tolist(), means=vals.mean(axis=1).tolist())
        print(k, vals.mean(axis=1), p.mean(axis=0), q.mean(axis=0))
        results.append(vals)
    delta = (results[0] - results[1]).reshape(3, bp.N, 2).mean(axis=2)
    draws = np.random.default_rng(bp.SEED).integers(0, bp.N, (10000, bp.N))
    data["delta"] = delta.mean(axis=1).tolist()
    data["ranges"] = np.quantile(
        delta[:, draws].mean(axis=2), [0.025, 0.975], axis=1
    ).tolist()
    print(data["delta"], data["ranges"])
    FILE.write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

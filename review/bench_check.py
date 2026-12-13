"""Check bench interventions and the previously saved merged-roster policy comparison."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from review.bench_search import pivot_reconstruction
from review.preview_reply_probe import score, strategy


def read(name):
    return json.loads(Path("review", name + ".json").read_bytes())


def pack():
    orig = read("innovation_pack")
    policies = orig["policy"]
    cols = list(policies["old_only"]["scores"])
    rows = list(dict.fromkeys(k.split(":")[0] for k in orig["train"]["games"]))
    only = [i for i, r in enumerate(rows) if "1" not in r]
    all_ids = list(range(len(rows)))
    assert (len(only), len(all_ids)) == (6, 9)

    def matrix(label):
        t = orig[label]["games"]
        return np.array(
            [
                [
                    [
                        score(t[r + ":" + c][i : i + 2]) / 2
                        for i in range(0, len(t[r + ":" + c]), 2)
                    ]
                    for c in cols
                ]
                for r in rows
            ]
        )

    a = matrix("train")
    b = matrix("test")
    data = np.concatenate((a, b), axis=2)
    points = {}
    for label, ids in zip(("old_only", "with_pair"), (only, all_ids), strict=True):
        p = np.array([policies[label]["mix"].get(r, 0) for r in rows])
        v = p @ b.mean(2)
        assert np.allclose(v, [policies[label]["scores"][c] for c in cols])
        points[label] = {
            "worst": cols[v.argmin()],
            "held": float(v.min()),
            "per_column": {},
        }
        for c in ["526", "625"]:
            points[label]["per_column"][c] = [
                float(p @ x.mean(2)[:, cols.index(c)]) for x in (a, b)
            ]
        points[label]["refit_on_test"] = float(strategy(b[ids].mean(2))[1])
    rng = np.random.default_rng(79000)
    delta = []
    for _ in range(500):
        order = rng.permutation(data.shape[2])
        train = data[:, :, order[:8]].mean(2)
        test = data[:, :, order[8:]].mean(2)
        scores = []
        for ids in [only, all_ids]:
            x, v = strategy(train[ids])
            scores.append((v, (x @ test[ids]).min()))
        delta.append(np.subtract(scores[1], scores[0]))
    points["resplit_mean"] = np.mean(delta, axis=0).tolist()
    points["resplit_median"] = np.median(delta, axis=0).tolist()
    points["resplit_range"] = np.quantile(delta, [0.10, 0.90], axis=0).tolist()
    return points


def confirm():
    d = read("bench_probe")
    soft = read("bench_soft")
    x = read("bench_search")
    assert len(d["games"]) == 32
    assert all(len(v["score"]) == 128 for v in d["games"].values())
    for k in ("tox", "gar"):
        assert (
            d["games"][f"main:{k}:free"]["score"]
            == d["games"][f"main:{k}_swap:free"]["score"]
        )
        assert all(len(soft[k][s]["score"]) == 128 for s in ["s2", "s3"])
    for k in ("toxapex", "garchomp"):
        assert len(x[k]) == 48 and all(r["worlds"] == 6 and r["used"] for r in x[k])
    out = {}
    for switch in ("switch 2", "switch 3"):
        counts = Counter()
        for seed in range(85000, 85064):
            sample = pivot_reconstruction(x["teams"]["toxapex"], seed, switch)
            for name, result in sample.items():
                counts[name + "_attacked"] += int(
                    any("|Leech Life|" in event for event in result["events"])
                )
                counts[name + "_fainted"] += int(
                    any(event.startswith("|faint|p2") for event in result["events"])
                )
        out[switch] = dict(counts)
    return out


if __name__ == "__main__":
    result = {"switch": confirm(), "pack": pack()}
    print(result)
    Path("review/bench_check_rerun.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )

"""Check trial accounting and re-score frozen policies with paired seed resampling."""

import json
from pathlib import Path

import numpy as np


def load(label):
    return json.loads(Path(f"review/innovation_{label}.json").read_bytes())


def evaluate(policy, records, cols, prefix=""):
    result = np.zeros((len(cols), records["pairs"]))
    for r, w in policy.items():
        for i, c in enumerate(cols):
            s = records["games"][prefix + r + ":" + c]
            points = np.array([{"W": 1, "D": 0.5, "L": 0}[v] for v in s])
            result[i] += w * points.reshape(-1, 2).mean(axis=1)
    return result


def main():
    d = load("results")
    z = load("pack")
    other = load("role")
    ablation = load("ablation")
    free = load("free")
    stages = [
        v
        for src in (d, z, other)
        for v in src.values()
        if isinstance(v, dict) and "games" in v
    ] + [ablation]
    seeds = set()
    count = 0
    for data in stages:
        n = data["pairs"]
        current = set(range(data["seed"], data["seed"] + n))
        assert not seeds.intersection(current)
        seeds.update(current)
        for s in data["games"].values():
            assert len(s) == 2 * n and set(s) <= set("WLD")
            count += len(s)
    for entry in free["results"].values():
        assert not seeds.intersection(g[0] for g in entry["games"])
        count += len(entry["games"])
    trace = load("trace")
    for col, t in trace.items():
        assert (
            "".join(g["outcome"] for g in t["games"]) == ablation["games"]["E:" + col]
        )
    print("Games excluding trace replays", count)
    assert count == 76640
    cols = list(d["scores"]["B"])
    assert len(cols) == 19
    rng = np.random.default_rng(73700)
    draws = rng.multinomial(16, [1 / 16] * 16, 10000) / 16
    samples = {}
    for a, mix in d["policies"].items():
        assert np.isclose(sum(mix.values()), 1)
        x = evaluate(mix, d["holdout"], cols, "B" if a == "A" else a)
        assert np.allclose(x.mean(axis=1), [d["scores"][a][c] for c in cols])
        samples[a] = (draws @ x.T).min(axis=1)
    for a, v in samples.items():
        print(
            a,
            min(d["scores"][a].values()),
            "delta vs B",
            np.quantile(v - samples["B"], [0.025, 0.975]),
        )
    pack = {}
    for k, t in z["policy"].items():
        x = evaluate(t["mix"], z["test"], cols)
        assert np.allclose(x.mean(axis=1), [t["scores"][c] for c in cols])
        pack[k] = (draws @ x.T).min(axis=1)
    print(
        "pack delta", np.quantile(pack["with_pair"] - pack["old_only"], [0.025, 0.975])
    )


if __name__ == "__main__":
    main()

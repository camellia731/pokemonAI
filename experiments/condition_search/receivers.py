"""Out-of-sample receiver species for the existing two-turn experiment."""

import argparse
import json

import numpy as np

from .discover import OUT, Lab, discover, player, read


def receivers(lab, train):
    key = lab.helper.base_species_key
    seen = {key(r["actor"]) for r in train}
    seen.update(key(a) for r in train for a, _, _ in r["sources"])
    selected = []
    for k in np.random.default_rng(920000).permutation(list(lab.raw)).tolist():
        if key(k) in seen or len(lab.raw[k].split("|")[4].split(",")) != 4:
            continue
        selected.append(k)
        seen.add(key(k))
        if len(selected) == 24:
            break
    return selected


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int, choices=range(4))
    i = ap.parse_args().shard
    lab = Lab()
    actors = receivers(lab, read(OUT / "screen.json"))[i::4]
    print(actors, flush=True)
    result = discover(lab, player(), actors=actors)
    (OUT / f"receiver{i}.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")

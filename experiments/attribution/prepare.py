"""Generate a previously unused panel of private builds and opponents with frozen weights."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.condition_search.discover import INPUT, read
from pokezero import direct_draft
from pokezero.cycle_candidates import _legal, _sets
from pokezero.cycle_runner import files_at
from pokezero.direct_player import _public

OUT = Path(__file__).parent / "results"
OLD = Path("experiments/pilot_study/results")


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


@torch.no_grad()
def prepare(seed=860000):
    torch.set_num_threads(2)
    plan = read(INPUT.parent / "prepared" / "plan.json")
    fresh = read(OLD / "fresh.json")
    prior = read(OLD / "design.json")
    known = plan["history"] + plan["pool"] + fresh["teams"] + fresh["opponents"]
    known.extend(r["team"] for k in ("train", "test") for r in prior[k])
    known.extend(t for p in prior["panels"] for t in p)
    seen = set(map(_public, known))
    files = files_at(INPUT)
    ckpt = INPUT / "drafter.pt"
    pool, origins, _ = direct_draft.generate(
        plan["history"],
        files,
        ckpt,
        seed=seed,
        proposals=4,
        counts=read(INPUT.parent / "report.json")["counts"],
    )
    novel = []
    for team, o in zip(pool, origins, strict=True):
        key = _public(team)
        if o["kind"] == "explore" and key not in seen:
            seen.add(key)
            novel.append(team)
    n = len(plan["history"])
    if len(novel) < 2 * n:
        raise ValueError("Not enough distinct teams")
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(novel)
    teams = novel[:n]
    rows = [
        {"team": t, "foe": f, "variants": []} for t, f in zip(teams, novel[n : 2 * n], strict=True)
    ]
    idx, model = direct_draft._load(teams, files, ckpt, "cpu")
    tables = model.precompute_draft_tables(idx, torch.device("cpu"))
    meta = model.encode_team_summary(teams, idx, model.sp_enc())
    # Ten draws per slot matches the 60 lead+trio combinations. Drop duplicate sets.
    requests = [(t, [i], True) for t in teams for i in range(6)]
    same = [{tuple(_sets(t))} for t in teams]
    for _ in range(10):
        batch = model.redraft_slots_batch(
            requests, idx, meta, rng, torch.device("cpu"), exec_temp=0.3, precomputed=tables
        )
        for j, draft in enumerate(batch):
            if draft is None:
                continue
            k, slot = divmod(j, 6)
            t = draft.packed
            key = tuple(_sets(t))
            if key in same[k] or not _legal(idx.helper, t, key):
                continue
            old = _sets(teams[k])
            if [i for i in range(6) if old[i] != key[i]] != [slot] or old[slot][0] != key[slot][0]:
                raise ValueError("Invalid single-set edit")
            same[k].add(key)
            rows[k]["variants"].append(t)
    return rows


if __name__ == "__main__":
    rows = prepare()
    save("panel", rows)
    print(len(rows), [len(r["variants"]) for r in rows])

"""Learn what a change of opening ability enables, using the existing Drafter."""

import json
import math
from collections import defaultdict

import numpy as np
import torch

from pokezero import direct_draft
from pokezero import teambuilder as tb
from pokezero.cycle_runner import files_at
from pokezero.draft_replay import pack_builds
from pokezero.teams import parse_packed_team

from .discover import INPUT, OUT, Lab, read
from .receivers import receivers


def keys(rows):
    # Keep test values, winners and gains out of the rankers.
    return [{k: r[k] for k in ("actor", "sources", "state", "moves")} for r in rows]


def pack(lab, index, questions):
    leads, actors, candidates = [], [], []
    for r in questions:
        lead, off, on = r["sources"][0]
        for ab in (off, on):
            t = lab.team(lead, ab, r["actor"], r["moves"][0])
            a, b = parse_packed_team(t)[:2]
            leads.append([index.encode_parsed_mon_ally(a)])
            actors.append([index.encode_parsed_mon_ally(b)])
        moves = [index.mv_id_to_cat[m] for m in r["moves"]]
        if len(set(moves)) != len(moves):
            raise ValueError("Duplicate move IDs")
        candidates.append(torch.tensor(moves))
    return pack_builds(leads, 5, "cpu"), pack_builds(actors, 1, "cpu"), candidates


def predict(model, meta, batch):
    # Same fourth-move query as generation: the other three moves are already chosen.
    leads, actors, candidates = batch
    sp, ab, mv, it = model.compute_tables()
    ally = model._encode_builds(leads, "", sp, ab, mv, it, model.compute_nature_table())
    n = len(ally)
    tok, mask = model._draft_context(
        meta, [1] * n, [0] * n, ally, leads["mask"], None, None, width=18
    )
    role = model.role_emb.weight
    tok[:, 0] = model.query_emb.weight[tb._Q_MV]
    tok[:, 9] = sp[actors["sp"][:, 0]] + role[tb._R_SP]
    tok[:, 10] = it[actors["it"][:, 0]] + role[tb._R_IT]
    tok[:, 11] = ab[actors["ab"][:, 0]] + role[tb._R_AB]
    tok[:, 12:15] = mv[actors["mv"][:, 0, 1:]] + role[tb._R_MV]
    mask[:, 9:15] = True
    mask[:, 12:15] = actors["mv_mask"][:, 0, 1:]
    tok[:, 17] = ab[actors["eff_ab"][:, 0]] + role[tb._R_MEGA_AB]
    mask[:, 17] = actors["eff_ab"][:, 0] != actors["ab"][:, 0]
    q = model.mv_head(model._encode_tokens(tok, mask))
    logits = (q[1::2] - q[::2]) @ mv.T / math.sqrt(model.draft_dim)
    return [center(row[ids]) for row, ids in zip(logits, candidates, strict=True)]


def center(v):
    return v - v.mean()


def signal(r):
    off, on = torch.tensor(r["values"], dtype=torch.float32)
    return center(on - off)


def train(model, meta, batch, rows):
    # Compare the direction of the centered interaction, independent of the scores' units.
    target = torch.cat([signal(r) for r in rows])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    history = []
    for i in range(33):
        pred = torch.cat(predict(model, meta, batch))
        loss = 1 - torch.nn.functional.cosine_similarity(pred, target, dim=0)
        history.append(float(loss.detach()))
        if i == 32:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return history


def lookup(rows, test):
    table = defaultdict(list)
    for r in rows:
        state = json.dumps(r["state"], sort_keys=True)
        for m, y in zip(r["moves"], signal(r).tolist(), strict=True):
            table[state, m].append(y)
    return [
        [
            float(np.mean(table.get((json.dumps(r["state"], sort_keys=True), m), [0.0])))
            for m in r["moves"]
        ]
        for r in test
    ]


def proposals(test, methods):
    # Tie order shared by all methods. No hidden scores or response-specific information.
    rng = np.random.default_rng(920001)
    tasks = defaultdict(list)
    for i, r in enumerate(test):
        for j in range(len(r["moves"])):
            tasks[r["actor"]].append((i, j))
    for pairs in tasks.values():
        rng.shuffle(pairs)
    result = {}
    for actor, pairs in tasks.items():
        result[actor] = {}
        for method, values in methods.items():
            ranking = (
                sorted(pairs, key=lambda ij: -values[ij[0]][ij[1]]) if values is not None else pairs
            )
            result[actor][method] = ranking
    return result


def assess(rows, ranks):
    trials = []
    for actor, methods in ranks.items():
        for method, pairs in methods.items():
            gains = []
            for i, j in pairs:
                r = rows[i]
                if actor != r["actor"]:
                    raise ValueError("Misaligned actor")
                off, on = np.array(r["values"])
                base = off.argmax()
                gains.append(float(on[j] - max(off[base], on[base])))
            i, j = pairs[int(np.argmax(gains[:4]))]
            r = rows[i]
            trials.append(
                {
                    "actor": actor,
                    "method": method,
                    "count": len(gains),
                    "opportunities": sum(g > 0 for g in gains),
                    "first": next((n + 1 for n, g in enumerate(gains) if g > 0), None),
                    "hits4": sum(g > 0 for g in gains[:4]),
                    "gain4": max(gains[:4]),
                    "source": r["sources"][0],
                    "move": r["moves"][j],
                    "top4": [[rows[a]["sources"][0][0], rows[a]["moves"][b]] for a, b in pairs[:4]],
                }
            )
    return trials


def run():
    torch.set_num_threads(2)
    torch.manual_seed(920002)
    lab = Lab()
    rows = read(OUT / "screen.json")
    test = [r for i in range(4) for r in read(OUT / f"receiver{i}.json")]
    if set(receivers(lab, rows)) != {r["actor"] for r in test}:
        raise ValueError("Missing actors")
    base = read(INPUT.parent / "prepared" / "plan.json")["history"]
    index, model = direct_draft._load(base, files_at(INPUT), INPUT / "drafter.pt", "cpu")
    meta = model.encode_team_summary(base, index, model.sp_enc())
    x = pack(lab, index, keys(rows))
    z = pack(lab, index, keys(test))
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    with torch.no_grad():
        old = [s.tolist() for s in predict(model, meta, z)]
    history = train(model, meta, x, rows)
    with torch.no_grad():
        new = [s.tolist() for s in predict(model, meta, z)]
    delta = {k: p.detach() for k, p in model.named_parameters() if not torch.equal(p, before[k])}
    torch.save(delta, OUT / "interaction_weights.pt")
    methods = {"random": None, "frozen": old, "lookup": lookup(rows, keys(test)), "learned": new}
    ranks = proposals(keys(test), methods)
    trials = assess(test, ranks)
    print("changed", sum(p.numel() for p in delta.values()), history[0], history[-1])
    for method in methods:
        t = [r for r in trials if r["method"] == method]
        print(
            method,
            len(t),
            sum(r["count"] for r in t),
            sum(r["opportunities"] for r in t),
            sum(r["hits4"] for r in t),
            sum(r["hits4"] > 0 for r in t),
            [r["first"] for r in t if r["first"]],
        )
    (OUT / "interaction_fit.json").write_text(
        json.dumps(
            {
                "loss": history,
                "parameters": sum(p.numel() for p in delta.values()),
                "trials": trials,
            },
            allow_nan=False,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

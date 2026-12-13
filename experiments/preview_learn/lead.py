"""Follow-up. Hold the original trio fixed and learn which of its three members to lead."""

import argparse
from itertools import chain

import torch

from pokezero.lineup_search import preview_orders

from .audit import challenger, summarize
from .data import OUT, Lab, design, play_all, player, read, save
from .fit import fit, training_data


def rotations(orders):
    trios = {}
    for i, order in enumerate(orders):
        trios.setdefault("".join(sorted(order)), []).append(i)
    if len(trios) != 20 or any(len({orders[i][0] for i in g}) != 3 for g in trios.values()):
        raise ValueError("Expected all three leads for 20 trios")
    return torch.tensor(list(trios.values()))


def train():
    x, y, w0, n, orders = training_data()
    cols = rotations(orders)
    xx = x[:, cols]
    xx = xx - xx.mean(2, keepdim=True)
    yy = y[:, cols]
    prior = (x @ w0).argmax(1)
    group = (cols[None, :, :] == prior[:, None, None]).any(2).int().argmax(1)
    indices = torch.arange(len(x)), group
    w = fit(xx[:n].flatten(0, 1), yy[:n].flatten(0, 1), 1.0)
    w *= (xx[:n] @ w0).norm() / (xx[:n] @ w).norm()

    def score(v):
        scores = xx @ v
        points = yy.gather(2, scores.argmax(2, keepdim=True)).squeeze(2)
        return {
            name: {
                "cards": len(points[sl]),
                "all_trios_avg": float(points[sl].mean()),
                "original_trio_points": float(points[indices][sl].sum()),
                "changed": int(
                    ((scores.argmax(2)[indices]) != (xx @ w0).argmax(2)[indices])[sl].sum()
                ),
            }
            for name, sl in (("train", slice(n)), ("dev", slice(n, None)))
        }

    result = {
        "prior": score(w0),
        "candidate": score(w),
        "prior_weight": w0.tolist(),
        "weight": w.float().tolist(),
    }
    print(result["prior"], result["candidate"])
    save("lead", result)


def audit(shard):
    blocks = read(OUT / "lead_split.json")
    lab, old, new = Lab(), player(), challenger(read(OUT / "lead.json"))
    logs = []
    for i in range(shard, len(blocks), 4):
        cases = []
        rows = []
        for j, (team, foe) in enumerate(blocks[i]):
            orders, (prior, opp) = preview_orders(lab.dex, old, team, foe)
            pred = preview_orders(lab.dex, new, team, foe)[1][0]
            alt = next(k for k in pred if set(k) == set(prior[0]))
            rows.append({"old": prior[0], "new": alt, "opponent": opp[0]})
            for pick in (prior[0], alt):
                a, b = orders.index(pick), orders.index(opp[0])
                for seed in range(901000 + i * 100 + j * 10, 901008 + i * 100 + j * 10):
                    cases.extend([(team, foe, seed, a, b), (foe, team, seed, b, a)])
        scores = play_all(lab, old, cases)
        for j, r in enumerate(rows):
            r["lead"] = [scores[j * 32 + k : j * 32 + k + 16] for k in (0, 16)]
        logs.append({"index": i, "rows": rows})
        print(i, flush=True)
    save(f"lead_audit{shard}", logs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "report", "0", "1", "2", "3"])
    stage = ap.parse_args().stage
    if stage == "prepare":
        train()
        save("lead_split", design(followup=True))
    elif stage == "report":
        blocks = [r["rows"] for j in range(4) for r in read(OUT / f"lead_audit{j}.json")]
        result = summarize(blocks, "lead")
        result["changed"] = sum(r["old"] != r["new"] for r in chain.from_iterable(blocks))
        print(result)
        save("lead_summary", result)
    else:
        audit(int(stage))

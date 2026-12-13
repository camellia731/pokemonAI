"""Compare one frozen candidate with the original. No test scores feed back into fitting."""

import argparse
from itertools import chain

import numpy as np
import torch

from experiments.condition_search.discover import Lab, player, read
from pokezero.cycle_decision import _sign_flip
from pokezero.lineup_search import preview_orders

from .data import OUT, play_all, save


def challenger(fit):
    p = player()
    w = p.net.preview_head2.weight
    if w.flatten().tolist() != fit["prior_weight"]:
        raise ValueError("Different baseline")
    with torch.no_grad():
        w.copy_(w.new_tensor(fit["weight"]).view_as(w))
    return p


def points(s):
    return s.count("W") + s.count("D") / 2


def audit(lab, old, new, block, seed):
    # Main test. Both preview decisions are free, both players use the same frozen in-game policy.
    cases = []
    for i, (team, foe) in enumerate(block):
        for s in range(seed + i * 20, seed + i * 20 + 8):
            cases.extend([(team, foe, s), (foe, team, s)])
    results = [play_all(lab, p, cases, old) for p in (old, new)]
    rows = []
    for i, (team, foe) in enumerate(block):
        orders, (prior, opp) = preview_orders(lab.dex, old, team, foe)
        learned = preview_orders(lab.dex, new, team, foe)[1][0]
        rows.append(
            {
                "old": prior[:4],
                "new": learned[:4],
                "opponent": opp[:2],
                "free": [s[i * 16 : i * 16 + 16] for s in results],
            }
        )

    def fixed(tasks, start, n):
        cards = []
        for i, own, reply in tasks:
            t, f = block[i]
            a, b = orders.index(own), orders.index(reply)
            for s in range(seed + i * 20 + start, seed + i * 20 + start + n):
                cards.extend([(t, f, s, a, b), (f, t, s, b, a)])
        scores = play_all(lab, old, cards)
        return {key: scores[2 * n * j : 2 * n * (j + 1)] for j, key in enumerate(tasks)}

    # A small, equal-cost offline search for both policies using fresh seeds.
    tasks = dict.fromkeys(
        (i, a, r["opponent"][0]) for i, r in enumerate(rows) for a in r["old"] + r["new"]
    )
    scout = fixed(tasks, 8, 1)
    check = {}
    for i, r in enumerate(rows):
        a, b = r["opponent"]
        r["scout"] = {m: scout[i, m, a] for m in r["old"] + r["new"]}
        r["finalists"] = [max(r[k], key=lambda m: points(r["scout"][m])) for k in ("old", "new")]
        # Present the other opponent's public six to the selector only.
        r["swapped"] = [rows[i ^ 1][k][0] for k in ("old", "new")]
        for m in [r["old"][0], r["new"][0]]:
            check[i, m, b] = None
        for m in r["finalists"] + r["swapped"]:
            check[i, m, a] = None
    trials = fixed(check, 0, 4)
    for i, r in enumerate(rows):
        a, b = r["opponent"]
        r["runner_up"] = [trials[i, r[k][0], b] for k in ("old", "new")]
        for key, source in (("search", "finalists"), ("wrong_foe", "swapped")):
            r[key] = [trials[i, m, a] for m in r[source]]
    return rows


def summarize(blocks, key):
    scores = [[sum(points(r[key][j]) for r in block) for j in (0, 1)] for block in blocks]
    delta = [b - a for a, b in scores]
    # Resample whole 2x2 blocks. Repeated public teams in the league make that panel descriptive.
    games_per_block = sum(len(r[key][0]) for r in blocks[0])
    samples = np.random.default_rng(0).choice(sorted(delta), (10000, len(blocks))).mean(1)
    return {
        "old": sum(a for a, b in scores),
        "new": sum(b for a, b in scores),
        "games": sum(len(r[key][0]) for block in blocks for r in block),
        "gain_blocks": sum(x > 0 for x in delta),
        "loss_blocks": sum(x < 0 for x in delta),
        "one_sided_p": _sign_flip(delta),
        "interval_pt": np.percentile(samples * 100 / games_per_block, [2.5, 97.5]).tolist(),
    }


def report(split):
    logs = {r["index"]: r["rows"] for i in range(4) for r in read(OUT / f"audit{i}.json")}
    result = {}
    start = 0
    for name in ("test", "league"):
        blocks = [logs[j] for j in range(start, start + len(split[name]))]
        start += len(blocks)
        result[name] = {
            k: summarize(blocks, k) for k in ("free", "runner_up", "search", "wrong_foe")
        }
        result[name]["changed"] = sum(
            r["new"][0] != r["old"][0] for r in chain.from_iterable(blocks)
        )
    save("summary", result)
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", nargs="?", type=int, choices=range(4))
    shard = ap.parse_args().shard
    split = read(OUT / "split.json")
    if shard is None:
        report(split)
    else:
        blocks = split["test"] + split["league"]
        lab, old, new = Lab(), player(), challenger(read(OUT / "fit.json"))
        records = []
        for i in range(shard, len(blocks), 4):
            records.append({"index": i, "rows": audit(lab, old, new, blocks[i], 882000 + 100 * i)})
            print(i, flush=True)
        save(f"audit{shard}", records)

"""Local preview diagnostics only. Run with python -m review.preview_reply_probe."""

import os

os.environ["RAYON_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero.lineup_search import strategy
from pokezero.pilot_replay import play as raw_play
from review import partner_probe as pp

NAMES = ("hydreigon", "bellibolt")
FOE = pp.cp.FOE
OUT = Path("review/preview_reply_results.json")


def init():
    global pilot, teams, ids
    torch.set_num_threads(2)
    pilot = pp.Pilot()
    teams = {k: v for k, v in pp.proposals().items() if k in NAMES}
    ids = {}
    for team in teams.values():
        battle = ninjask.Battle(pp.DECK, team, FOE, 1)
        for side in ("p1", "p2"):
            idx = {a.split()[1]: i for i, a in enumerate(battle.legal_choices(side))}
            assert len(idx) == 60 and (not ids or ids == idx)
            ids = idx


def wave(cases):
    return list(raw_play(pp.DECK, cases, pilot)[0].replace("X", "D"))


def play(team, cards, offset, size):
    cases = []
    for x, y in cards:
        for k in range(offset, offset + size):
            cases.extend(
                [(team, FOE, k, ids[x], ids[y]), (FOE, team, k, ids[y], ids[x])]
            )
    raw = "".join(
        v for i in range(0, len(cases), 128) for v in wave(cases[i : i + 128])
    )
    return [raw[i : i + size * 2] for i in range(0, len(raw), size * 2)]


def score(outcome):
    return outcome.count("W") + 0.5 * outcome.count("D")


def response(spec):
    name, side, fixed, offset = spec
    lineup = list(ids)
    team = teams[name]

    def evaluate(rows, base, n):
        cards = [(x, fixed) if side == "ours" else (fixed, x) for x in rows]
        return dict(zip(rows, play(team, cards, base, n), strict=True))

    def rank(results):
        return sorted(
            results, key=lambda key: score(results[key]), reverse=(side == "ours")
        )

    first = evaluate(lineup, offset, 4)
    shortlist = rank(first)[:8]
    follow = evaluate(shortlist, offset + 10, 16)
    best = rank(follow)[0]
    print(
        name,
        side,
        fixed,
        "=>",
        best,
        "trial scores",
        [(k, score(follow[k])) for k in rank(follow)[:4]],
        flush=True,
    )
    return {
        "name": name,
        "side": side,
        "fixed": fixed,
        "offset": offset,
        "best": best,
        "first": first,
        "follow": follow,
    }


def measure(job):
    sid, col, rows = job
    # Two disjoint panels: first eight pairs for solving the restricted game,
    # then 32 new seat-swapped pairs per card for independent diagnostics.
    pairs = [(r, col) for r in rows]
    a = play(teams[sid], pairs, 53000, 8)
    b = play(teams[sid], pairs, 54000, 32)
    print(sid, col, "check", [(r, score(t)) for r, t in zip(rows, b)], flush=True)
    return sid, col, dict(zip(rows, a)), dict(zip(rows, b))


def grid(pool, data):
    rows = list(
        dict.fromkeys(
            ["346", "645"]
            + [
                r["best"]
                for r in data["initial"] + data["counter"]
                if r["side"] == "ours"
            ]
        )
    )
    cols = list(
        dict.fromkeys(
            ["214"]
            + [
                r["best"]
                for r in data["initial"] + data["counter"] + data["extra"]
                if r["side"] == "foe"
            ]
        )
    )
    data.update(rows=rows, cols=cols)
    print("union", rows, cols, flush=True)
    jobs = [(sid, c, rows) for c in cols for sid in NAMES]
    data["games"] = list(pool.map(measure, jobs))
    for sid in NAMES:

        def read(index, team_id=sid):
            return np.array(
                [
                    [
                        score(g[index][r]) / len(g[index][r])
                        for g in data["games"]
                        if g[0] == team_id
                    ]
                    for r in rows
                ]
            )

        a = read(2)
        b = read(3)
        x, v = strategy(a)
        y, neg_value = strategy(-a.T)
        assert abs(v + neg_value) < 1e-6
        print(
            sid,
            "x/y",
            x,
            y,
            "train",
            v,
            "test",
            x @ b @ y,
            "test by col",
            x @ b,
            "test by row",
            b @ y,
        )
        print("check", b * 64)
        data[sid] = {
            "train": a.tolist(),
            "check": b.tolist(),
            "ours": x.tolist(),
            "foe": y.tolist(),
            "value_train": float(v),
            "value_check": float(x @ b @ y),
        }
    OUT.write_text(json.dumps(data, indent=2), encoding="utf8")


def vs_columns(spec):
    sid, row, cols, seed, pairs = spec
    return play(teams[sid], [(row, col) for col in cols], seed, pairs)


def audit(pool, data):
    """The opponent knows our distribution, not which trio was drawn."""
    support = {
        sid: {
            r: w for r, w in zip(data["rows"], data[sid]["ours"], strict=True) if w > 0
        }
        for sid in NAMES
    }
    orders = list(data["initial"][0]["first"])
    columns = {sid: orders for sid in NAMES}
    audit_data = []
    for seed, pairs, keep in [(55000, 4, 8), (55100, 16, 1), (55200, 32, 0)]:
        jobs = [
            (sid, r, columns[sid], seed, pairs) for sid in NAMES for r in support[sid]
        ]
        responses = {sid: {} for sid in NAMES}
        for (sid, r, cols, _, _), values in zip(
            jobs, pool.map(vs_columns, jobs), strict=True
        ):
            responses[sid][r] = dict(zip(cols, values, strict=True))
        audit_data.append({"seed": seed, "pairs": pairs, "outcomes": responses})
        if not keep:
            break
        for sid in NAMES:
            scores = {
                c: sum(w * score(responses[sid][r][c]) for r, w in support[sid].items())
                for c in columns[sid]
            }
            columns[sid] = sorted(scores, key=scores.get)[:keep]
            print("stress", sid, seed, columns[sid], flush=True)
        if keep == 1:
            union = list(dict.fromkeys(c for sid in NAMES for c in columns[sid]))
            columns = {sid: union for sid in NAMES}
    for sid in NAMES:
        for c in columns[sid]:
            wins = {r: score(responses[sid][r][c]) for r in support[sid]}
            print(
                sid,
                c,
                wins,
                sum(support[sid][r] * w for r, w in wins.items()) / 64,
                flush=True,
            )
    data["audit"] = audit_data
    OUT.write_text(json.dumps(data, indent=2), encoding="utf8")


def main(resume=False, audit_only=False):
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        if audit_only:
            audit(pool, json.loads(OUT.read_text(encoding="utf8")))
            return
        jobs = [
            (sid, side, anchor, off)
            for sid in NAMES
            for side, anchor, off in [("ours", "214", 52000), ("foe", "346", 52100)]
        ]
        prev = json.loads(OUT.read_text(encoding="utf8")) if resume else {}
        first = prev.get("initial") or list(pool.map(response, jobs))
        jobs = []
        for i, sid in enumerate(NAMES):
            x = first[2 * i]["best"]
            y = first[2 * i + 1]["best"]
            jobs.extend([(sid, "ours", y, 52200), (sid, "foe", x, 52300)])
        second = prev.get("counter") or list(pool.map(response, jobs))
        jobs = [
            (sid, "foe", second[2 * i]["best"], 52400) for i, sid in enumerate(NAMES)
        ]
        extra = prev.get("extra") or list(pool.map(response, jobs))
        data = {"initial": first, "counter": second, "extra": extra}
        OUT.write_text(json.dumps(data, indent=2), encoding="utf8")
        grid(pool, data)
        audit(pool, data)


if __name__ == "__main__":
    import sys

    main("--resume" in sys.argv, "--audit" in sys.argv)

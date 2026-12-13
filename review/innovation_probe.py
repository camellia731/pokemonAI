"""Local, CPU-only evaluation. Run from the project root with python -m review.innovation_probe."""

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from review import preview_reply_probe as game
from review.mixed_reply_probe import ORDERS

OUT = Path("review/innovation_results.json")
CAND = Path("review/innovation_candidates.json")
TARGET = ["156", "625"]
PRIOR = json.loads(Path("review/mixed_reply_results.json").read_bytes())
PANEL = list(PRIOR["lead_report"]["old"]["scores"])
LEADS = ["346", "436", "634"]


def save(d, path=OUT):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def simulate(job):
    block, seed, n = job
    cases = []
    for _, packed, row, col in block:
        team = packed or game.teams["bellibolt"]
        for k in range(seed, seed + n):
            cases.extend(
                [
                    (team, game.FOE, k, game.ids[row], game.ids[col]),
                    (game.FOE, team, k, game.ids[col], game.ids[row]),
                ]
            )
    result = "".join(game.wave(cases))
    assert len(result) == len(cases)
    return {
        case[0]: result[i * 2 * n : (i + 1) * 2 * n] for i, case in enumerate(block)
    }


def measure(pool, d, label, records, cols, seed, pairs, path=OUT):
    s = d.setdefault(label, {"seed": seed, "pairs": pairs, "games": {}, "seconds": 0.0})
    assert (s["seed"], s["pairs"]) == (seed, pairs)
    results = s["games"]
    tasks = [
        (key + ":" + col, packed, row, col)
        for key, (packed, row) in records.items()
        for col in cols
        if key + ":" + col not in results
    ]
    if tasks:
        t = time.perf_counter()
        size = 64 // pairs
        jobs = [(tasks[i : i + size], seed, pairs) for i in range(0, len(tasks), size)]
        for result in pool.map(simulate, jobs):
            results.update(result)
        secs = time.perf_counter() - t
        s["seconds"] += round(secs, 2)
        save(d, path)
        print(label, len(tasks) * pairs * 2, "games in", round(secs, 2), flush=True)
    return np.array(
        [
            [game.score(results[k + ":" + c]) / (2 * pairs) for c in cols]
            for k in records
        ]
    )


def initial(pool, d):
    rows = ["346", "645", "436", "146", "236", "634"]
    prev = PRIOR["lead_test"]["games"]
    mat = np.array([[game.score(prev[r + c]) / 64 for c in PANEL] for r in rows])
    y, nv = game.strategy(-mat.T)
    y = np.array([y[PANEL.index(c)] for c in TARGET])
    assert np.isclose(y.sum(), 1)
    d["source"] = {"y": y.tolist(), "value": -nv}
    records = {f"B{i:02d}": ("", r) for i, r in enumerate(ORDERS)}
    a = measure(pool, d, "pool", records, TARGET, 73000, 16)
    rank = np.argsort(-(a @ y), kind="stable")
    print(
        "prior",
        y,
        -nv,
        "existing",
        [(ORDERS[i], (a[i] * 32).tolist()) for i in rank[:8]],
        flush=True,
    )
    return y, a


def exclude(pool, d):
    records = {r: ("", r) for r in ORDERS}
    mat = measure(pool, d, "existing", records, PANEL, 73100, 4)
    for slot in ["-", "1", "2", "3", "4", "5", "6"]:
        ix = [i for i, r in enumerate(ORDERS) if slot not in r]
        x, v = game.strategy(mat[ix])
        print(
            "without",
            slot,
            v,
            {ORDERS[ix[i]]: round(w, 3) for i, w in enumerate(x) if w > 1e-8},
            flush=True,
        )


def select(pool, d, y):
    digest = hashlib.sha256(CAND.read_bytes()).hexdigest()
    assert d.setdefault("candidate_sha256", digest) == digest
    proposal = json.loads(CAND.read_bytes())
    items = {f"B{i:02d}": ("", r) for i, r in enumerate(ORDERS)}
    for arm in "CDE":
        items.update(
            {
                f"{arm}{i:02d}": (o["packed"], o["row"])
                for i, o in enumerate(proposal[arm])
            }
        )
    top = {}
    for arm in "BCDE":
        records = {k: v for k, v in items.items() if k[0] == arm}
        assert len(records) == 60
        a = measure(pool, d, "pool", records, TARGET, 73000, 16)
        top[arm] = [list(records)[i] for i in np.argsort(-(a @ y), kind="stable")[:8]]
    repeat = {k: items[k] for keys in top.values() for k in keys}
    b = measure(pool, d, "repeat", repeat, TARGET, 73200, 16)
    winners = {}
    for arm in "BCDE":
        winner = max(top[arm], key=lambda k: b[list(repeat).index(k)] @ y)
        winners[arm] = winner
        print(
            "response",
            arm,
            winner,
            items[winner][1],
            (b[list(repeat).index(winner)] * 32).tolist(),
            flush=True,
        )
    d.update(shortlists=top, winners=winners)
    chosen = {k: items[k] for k in winners.values()}
    chosen.update({r: ("", r) for r in LEADS})
    u = measure(pool, d, "verify", chosen, TARGET, 73300, 32)
    print("target evaluation", list(chosen), u * 64, u @ y, flush=True)
    save(d)
    return {a: items[k] for a, k in winners.items()}


def resolve(pool, d, y, chosen):
    """Allow the same roster-level search after one proposal per arm has been frozen."""
    frozen = {}
    teams = {"A": "", **{a: p for a, (p, _) in chosen.items()}}
    for arm, packed in teams.items():
        label = "B" if arm == "A" else arm
        if arm == "A":
            rows = LEADS
        else:
            tri = chosen[arm][1]
            rec = {arm + r: (packed, r) for r in ORDERS}
            m = measure(pool, d, "reselect", rec, TARGET, 73400, 4)
            picks = [ORDERS[i] for i in [*m.argmax(axis=0), (m @ y).argmax()]]
            rows = list(
                dict.fromkeys(LEADS + [r for r in ORDERS if set(r) == set(tri)] + picks)
            )
        rec = {label + r: (packed, r) for r in rows}
        f = measure(pool, d, "fit", rec, PANEL, 73500, 8)
        x, v = game.strategy(f)
        frozen[arm] = {r: float(w) for r, w in zip(rows, x, strict=True) if w > 1e-8}
        print("fit", arm, round(v, 3), frozen[arm], flush=True)
    d["policies"] = frozen
    save(d)
    return teams, frozen


def challenge(pool, d, teams, policies):
    used = {
        ("B" if a == "A" else a) + r: (teams[a], r)
        for a in policies
        for r in policies[a]
    }

    def evaluate(stage, cols, seed, n):
        matrix = measure(pool, d, stage, used, cols, seed, n)
        out = {}
        for a, mix in policies.items():
            cur = np.array(list(mix.values()))
            ids = [list(used).index(("B" if a == "A" else a) + r) for r in mix]
            out[a] = cur @ matrix[ids]
        return out

    scan = evaluate("stress", ORDERS, 73600, 4)
    others = [r for r in ORDERS if r not in PANEL]
    counters = {
        a: min(others, key=lambda r: t[ORDERS.index(r)]) for a, t in scan.items()
    }
    cols = list(dict.fromkeys(PANEL + list(counters.values())))
    print("extra counters", counters, flush=True)
    d["counters"] = counters
    confirmed = evaluate("holdout", cols, 73700, 16)
    d["scores"] = {
        a: dict(zip(cols, v.tolist(), strict=True)) for a, v in confirmed.items()
    }
    for a, v in confirmed.items():
        print(
            "confirmed", a, v[: len(PANEL)].min(), v.min(), cols[v.argmin()], flush=True
        )
    save(d)


if __name__ == "__main__":
    data = json.loads(OUT.read_bytes()) if OUT.exists() else {}
    with ProcessPoolExecutor(max_workers=4, initializer=game.init) as workers:
        weights, base = initial(workers, data)
        exclude(workers, data)
        chosen = select(workers, data, weights)
        hold = {f"B{i:02d}": ("", r) for i, r in enumerate(ORDERS)}
        measure(workers, data, "sampling_holdout", hold, TARGET, 76000, 32)
        teams, policies = resolve(workers, data, weights, chosen)
        challenge(workers, data, teams, policies)

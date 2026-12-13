"""Try to preserve one winning trio and repair one difficult matchup. Offline only."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from pokezero.cycle_candidates import _sets
from pokezero.cycle_store import digest
from pokezero.direct_draft import complete_team

from .response import payoff, policy
from .run import FILES, SOURCE
from .selection import REVIEW, ROOT, freeze, init, inputs, preview, read, sample


def measure(team, foe, rows, cols, seed, n, paired=False):
    orders, _ = preview(team, foe)
    fit = sample(team, foe, orders, list(product(rows, cols)), seed, n, paired)
    return {"rows": rows, "cols": cols, "fit": fit}


def fit(task):
    team, foe, cols, keep = task
    _, (own, _) = preview(team, foe)
    scout = measure(team, foe, own, cols, 700000, 4)
    # Play the top four per opposition lineup against *every* column.
    best = np.argsort(-payoff(scout, "fit"), axis=0, kind="stable")[:4]
    rows = [t for i, t in enumerate(own) if i in best or t == keep]
    table = measure(team, foe, rows, cols, 700010, 8)
    return {"team": team, "scout": scout, **table}


def support(t):
    ix = np.flatnonzero(t["own"])
    return [t["rows"][i] for i in ix], np.array(t["own"])[ix]


def stress(task, seed=700100):
    t, foe = task
    rows, x = support(t)
    _, (_, opp) = preview(t["team"], foe)
    scout = measure(t["team"], foe, rows, opp, seed, 4)
    ranked = np.argsort(x @ payoff(scout, "fit"), kind="stable")
    follow = measure(t["team"], foe, rows, [opp[i] for i in ranked[:4]], seed + 10, 8)
    return {
        "scout": scout,
        "follow": follow,
        "best": follow["cols"][int(np.argmin(x @ payoff(follow, "fit")))],
    }


def audit(task, seed=700200):
    t, foe, cols, keep = task
    rows, x = support(t)
    table = measure(
        t["team"], foe, list(dict.fromkeys(rows + [keep])), cols, seed, 16, True
    )
    scores = payoff(table, "fit")
    return {
        "rows": table["rows"],
        "cols": cols,
        "games": table["fit"],
        "mixture": (x @ scores[: len(rows)]).tolist(),
        "kept": scores[table["rows"].index(keep)].tolist(),
    }


def combine():
    """Second round, exploratory. The previous audit is now training data."""
    snapshot = read(ROOT / "repair_fit.json")
    foe = inputs()[snapshot["id"]][1]
    keep = snapshot["keep"]
    tables = []
    for r, i in zip(
        read(ROOT / "repair_audit.json"), (0, snapshot["pick"]), strict=True
    ):
        t = {
            "team": snapshot["teams"][i]["team"],
            "rows": r["rows"],
            "cols": r["cols"],
            "fit": r["games"],
        }
        t.update(policy(t))
        tables.append(t)
    freeze(ROOT / "mix_fit.json", tables)
    with ProcessPoolExecutor(max_workers=2, initializer=init) as pool:
        replies = list(pool.map(stress, [(t, foe) for t in tables], [701000] * 2))
        freeze(ROOT / "mix_replies.json", replies)
        cols = list(dict.fromkeys(tables[0]["cols"] + [r["best"] for r in replies]))
        results = list(
            pool.map(audit, [(t, foe, cols, keep) for t in tables], [701100] * 2)
        )
        freeze(ROOT / "mix_audit.json", results)
        for r in results:
            print(cols, r["rows"], r["mixture"], r["kept"], flush=True)


def main():
    # Select by *fit* on the additional panel only. No previous audit score enters.
    tables = read(ROOT / "policies.json")
    worst = min(tables[2 * len(REVIEW) :: 2], key=lambda t: t["value"])
    j = worst["id"]
    parent, foe = inputs()[j]
    keep = read(ROOT / "selection.json")[j]["picks"]["full"]
    slots = [i for i in range(6) if str(i + 1) not in keep]
    league = read(SOURCE / "prepared/plan.json")["history"]
    ckpt = SOURCE / "inputs/drafter.pt"
    generated, _, _ = complete_team(
        league,
        FILES,
        ckpt,
        parent=league.index(parent),
        slots=slots,
        seed=700777,
        proposals=3,
    )
    for candidate in generated:
        assert [
            i
            for i, (m, n) in enumerate(
                zip(_sets(parent), _sets(candidate), strict=True)
            )
            if m != n
        ] == slots
    print(
        "case",
        j,
        "keep",
        keep,
        "fit",
        worst["value"],
        "new",
        len(generated),
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        fits = list(
            pool.map(
                fit, [(team, foe, worst["cols"], keep) for team in [parent, *generated]]
            )
        )
        for t in fits:
            t.update(policy(t))
        pick = max(range(1, len(fits)), key=lambda i: fits[i]["value"])
        freeze(
            ROOT / "repair_fit.json",
            {
                "id": j,
                "keep": keep,
                "drafter": digest(ckpt),
                "teams": fits,
                "pick": pick,
            },
        )
        both = [fits[0], fits[pick]]
        print("values", [t["value"] for t in fits], "pick", pick, flush=True)
        replies = list(pool.map(stress, [(t, foe) for t in both]))
        cols = list(dict.fromkeys(worst["cols"] + [r["best"] for r in replies]))
        freeze(ROOT / "repair_replies.json", replies)
        results = list(pool.map(audit, [(t, foe, cols, keep) for t in both]))
        freeze(ROOT / "repair_audit.json", results)
        for r in results:
            print(cols, r["rows"], r["mixture"], r["kept"], flush=True)
    combine()


if __name__ == "__main__":
    main()

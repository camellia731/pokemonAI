"""Reassemble three previously discovered plans and retest under common seeds."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ninjask
from pokezero.cycle_candidates import _sets
from pokezero.lineup_search import LineupSearch
from pokezero.team_search import integrate, transplant
from pokezero.teams import FormatHelper

from . import selection
from .repair import measure, stress
from .response import payoff
from .run import FILES, OUT, freeze, hashes, read
from .selection import ROOT, init, inputs

FIT, REPLY, AUDIT = 852000, 852100, 852200
PRIOR_REPLY, PRIOR_AUDIT = 853100, 853200
LABELS = ("parent", "child", "merged")


def setup():
    source = read(ROOT / "repair_fit.json")
    parent, foe = inputs()[source["id"]]
    assert parent == source["teams"][0]["team"]
    child = source["teams"][source["pick"]]["team"]
    before = read(ROOT / "mix_fit.json")
    assert [t["team"] for t in before] == [parent, child]
    assert before[0]["cols"] == before[1]["cols"]
    return parent, child, foe, before


def verify(task):
    old, foe = task
    engine = LineupSearch(selection.dex, selection.pilot, old["team"], foe)
    new = engine.measure(old["rows"], old["cols"], seed=700200, pairs=16)
    assert new["games"] == old["fit"]
    for k in ("value", "own", "foe"):
        np.testing.assert_allclose(new[k], old[k], atol=1e-9, rtol=0)
    return engine.games


def fit(task):
    team, foe, rows, cols = task
    engine = LineupSearch(selection.dex, selection.pilot, team, foe)
    result = engine.measure(rows, cols, seed=FIT, pairs=8)
    if engine.unfinished:
        raise ValueError("Unfinished fit")
    return {"team": team, **result}


def check(task):
    table, foe, cols, seed = task
    games = measure(table["team"], foe, table["rows"], cols, seed, 8, True)
    matrix = payoff(games, "fit")

    def score(weights):
        # Every mixture is fixed in advance. Never re-solve on audit outcomes.
        scores = np.array(weights) @ matrix
        return {"expected": scores.tolist(), "worst": float(scores.min())}

    audit = {"games": games["fit"], **score(table["own"])}
    if "refit" in table:
        audit["refit"] = score(table["refit"])
    return audit


def prior_tables(old, foe, arms):
    """Recheck the reviewer's rounded policy and old mix_fit parent/child."""
    snapshot = read(OUT / "transfer_check.json")
    assert snapshot["inputs"] == hashes(FILES) and snapshot["foe"] == foe
    assert arms[2][1] == ["134", "423", "623"]
    weights = [old[0]["own"], old[1]["own"], [0.226, 0.376, 0.398]]
    tables = []
    for key, (team, rows), x in zip(LABELS, arms, weights, strict=True):
        t = snapshot[key]["fit"]
        assert t["team"] == team and t["rows"] == rows
        tables.append({"team": team, "rows": rows, "own": x, "refit": t["own"]})
    return tables, snapshot["cols"]


def summary():
    """Pool paired runs cell by cell before taking the minimum across responses."""
    a, b = [read(OUT / name) for name in ("transfer_check.json", "transfer_prior.json")]
    assert all(a[k] == b[k] for k in ("foe", "cols", "inputs", "audit_pairs"))
    assert abs(a["audit_seed"] - b["audit_seed"]) >= a["audit_pairs"]
    report = {"cols": a["cols"]}
    for key in LABELS:
        first, second = a[key], b[key]
        assert all(first["fit"][k] == second["fit"][k] for k in ("team", "rows"))
        raw = [
            u + v
            for u, v in zip(
                first["audit"]["games"], second["audit"]["games"], strict=True
            )
        ]
        target = second["fit"]
        matrix = payoff({"rows": target["rows"], "cols": a["cols"], "fit": raw}, "fit")
        report[key] = {
            "matrix": matrix.tolist(),
            "refit": transplant(first["fit"], target, matrix),
            "prior": transplant(target, target, matrix),
        }
        if key == "merged":
            for source in ("parent", "child"):
                report[key][source] = transplant(b[source]["fit"], target, matrix)
    freeze(OUT / "transfer_scores.json", report)
    print({k: v["worst"] for k, v in report["merged"].items() if k != "matrix"})


def main(prior=False):
    parent, child, foe, old = setup()
    helper = FormatHelper(
        read(FILES["format_json"]), dex=ninjask.Dex.load(str(FILES["format_json"]))
    )
    plans = [(parent, "134"), (parent, "423"), (child, "623")]
    merged, mapped = integrate(helper, parent, plans)
    assert list(mapped) == ["134", "423", "623"]
    assert _sets(merged) == _sets(parent)[:5] + [_sets(child)[5]]
    fit_cols = old[0]["cols"]
    arms = [(parent, old[0]["rows"]), (child, old[1]["rows"]), (merged, list(mapped))]
    with ProcessPoolExecutor(max_workers=2 if prior else 3, initializer=init) as pool:
        if prior:
            output = "transfer_prior.json"
            reply_seed, audit_seed = PRIOR_REPLY, PRIOR_AUDIT
            fits, known = prior_tables(old, foe, arms)
            verified = 0
        else:
            output = "transfer_check.json"
            reply_seed, audit_seed = REPLY, AUDIT
            known = read(ROOT / "mix_audit.json")[0]["cols"]
            verified = sum(pool.map(verify, [(t, foe) for t in old]))
            print("replayed", verified, flush=True)
            fits = list(
                pool.map(fit, [(team, foe, rows, fit_cols) for team, rows in arms])
            )
        print("fixed", [r["own"] for r in fits], flush=True)
        replies = list(pool.map(stress, [(t, foe) for t in fits], [reply_seed] * 3))
        cols = list(dict.fromkeys(known + [r["best"] for r in replies]))
        print("replies", [r["best"] for r in replies], flush=True)
        audits = list(pool.map(check, [(t, foe, cols, audit_seed) for t in fits]))
    result = {
        "inputs": hashes(FILES),
        "verified_games": verified,
        "foe": foe,
        "reply_seed": reply_seed,
        "audit_seed": audit_seed,
        "audit_pairs": 8,
        "cols": cols,
        "known": known,
    }
    for label, t, response, audit in zip(LABELS, fits, replies, audits, strict=True):
        result[label] = {"fit": t, "response": response, "audit": audit}
        print(label, audit["expected"], audit["worst"], flush=True)
    freeze(OUT / output, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prior", action="store_true", help=prior_tables.__doc__)
    mode.add_argument("--summary", action="store_true", help=summary.__doc__)
    args = parser.parse_args()
    if args.summary:
        summary()
    else:
        main(prior=args.prior)

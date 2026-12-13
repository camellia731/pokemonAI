"""Freeze current nominations and disjoint opponents before the research comparison."""

import argparse
import time
from pathlib import Path

import numpy as np

from experiments.cycle_live.direct_panel import build
from pokezero.cycle_runner import digest, files_at, freeze, hashes, read
from pokezero.direct_draft import generate
from pokezero.direct_selection import nominate
from pokezero.lineup_search import LineupSearch, strategy
from pokezero.preview_grid import preview_grid
from pokezero.team_search import priorities, transplant

from . import selection
from .compare_search import schedule, summarize
from .run import FILES, OUT, SOURCE

RUN = Path("artifacts/phase4/league_cycle/runs/003")
DEST = OUT / "team_search"


def baseline():
    league = read(RUN / "next.json")
    files = files_at(RUN / "inputs")
    assert league["hashes"] == hashes(files)
    history = league["history"]
    tasks = priorities(league, read(RUN / "payoffs.json"))[:2]
    start = time.perf_counter()
    pool, origins, _ = generate(
        history,
        files,
        SOURCE / "inputs/drafter.pt",
        seed=860000,
        proposals=32,
        counts=read(SOURCE / "report.json")["counts"],
    )
    plan = league | {
        "pool": pool,
        "targets": {f"league{i}": t for i, t in enumerate(history)},
    }
    values = preview_grid(plan, **files)[:, len(history) :]
    picks = nominate(values, origins)
    elapsed = time.perf_counter() - start
    print("seconds", elapsed, "pool", len(pool), "tasks", tasks, flush=True)
    selected = [
        {k: pool[i] for k, i in zip(picks, ids, strict=True)}
        for ids in zip(*picks.values(), strict=True)
    ]
    # Keep validation teams outside the proposal and battle pipelines.
    panel = build(RUN.parent.parent, 870000, plan=plan, fmt=files["format_json"])
    info = {
        "pairs": tasks,
        "nominees": selected,
        "pool_size": len(pool),
        "opponents": panel[: len(tasks)],
        "seeds": [880000 + i for i in range(len(tasks))],
    }
    freeze(DEST / "baseline.json", info)
    for i, t in enumerate(tasks):
        arms = {"parent": history[t["parent"]], **selected[t["target"]]}
        holdout(info, i, arms, "control")
    return info


def holdout(data, i, teams, kind, other=()):
    blocked = read(RUN / "next.json")["history"] + list(other)
    freeze(
        DEST / f"{kind}{i}.json",
        {
            "teams": teams,
            "opponents": [data["opponents"][i]],
            "seeds": [data["seeds"][i]],
            "excluded": blocked,
        },
    )


def challenge(i):
    data = read(DEST / "baseline.json")
    result = read(DEST / f"verified{i}.json")
    task = data["pairs"][i]
    teams = result["teams"]
    league = read(RUN / "next.json")
    history = league["history"]
    if (
        result["task"] != task
        or teams["parent"] != history[task["parent"]]
        or result["opponent"] != history[task["target"]]
        or result["hashes"]
        != (league["hashes"] | {"drafter": digest(SOURCE / "inputs/drafter.pt")})
    ):
        raise ValueError("Mismatched research inputs")
    # Evaluate the challenger selected BEFORE the audit, even if it lost the audit.
    arms = {"parent": teams["parent"], "research": teams[result["challenger"]]}
    excluded = [p["team"] for p in result["proposals"]] + list(teams.values())
    holdout(data, i, arms, "challenge", excluded)


def compare(i):
    """Join separate jobs only if the duplicate control reproduced exactly."""
    files = files_at(RUN / "inputs")
    plans = [read(DEST / f"{k}{i}.json") for k in ("control", "challenge")]
    jobs = [read(DEST / f"{k}{i}_scores.json") for k in ("control", "challenge")]
    for p, j in zip(plans, jobs, strict=True):
        if schedule(files, p) != (j["request"], j["arms"]):
            raise ValueError("Search trial changed")
    a, b = plans
    x, y = jobs
    if (
        any(a[k] != b[k] for k in ("seeds", "opponents"))
        or a["teams"]["parent"] != b["teams"]["parent"]
        or any(x[k] != y[k] for k in ("revision", "search_seed", "device"))
        or x["records"][0] != y["records"][0]
    ):
        raise ValueError("Mismatched panels or failed parent replay")
    merged = b | {"teams": a["teams"] | b["teams"]}
    spec, arms = schedule(files, merged)
    records = [r | {"id": idx} for idx, r in enumerate(x["records"] + y["records"][1:])]
    return summarize(spec, arms, records)


def retention(d):
    """Which frozen plans still work on the combined team? No additional games."""
    if "merged" not in d["teams"] or d["unfinished"]:
        return None
    teams = d["teams"] | {"initial": d["teams"]["parent"]}
    fits = d["fits"] | {"initial": d["initial"]}
    table = next(t for t in d["measurements"] if t["team"] == teams["merged"])
    meta = d["audits"]["merged"]
    cards = {(r, c, s): pair for r, c, s, pair in table["cards"]}
    n = meta["pairs"]
    seeds = range(meta["seed"], meta["seed"] + n)
    target = fits["merged"] | {"team": teams["merged"]}
    matrix = [
        [
            selection.points("".join(cards[r, c, s] for s in seeds)) / (2 * n)
            for c in meta["cols"]
        ]
        for r in target["rows"]
    ]
    result = {
        k: transplant(fit | {"team": teams[k]}, target, matrix)
        for k, fit in fits.items()
    }
    if not np.allclose(result["merged"]["scores"], meta["scores"]):
        raise ValueError("Failed to reproduce the merged policy")
    return {"cols": meta["cols"], "on_merged": result}


def recheck(i):
    """Reuse the old audit for fitting. Only new draws count for this diagnostic."""
    d = read(DEST / f"research{i}.json")
    if any(d["hashes"][k] != v for k, v in hashes(FILES).items()):
        raise ValueError("Wrong pilot or format")
    selection.init()
    metadata = {row["team"]: row for row in d["measurements"]}
    results = {}
    for key, fit in d["fits"].items():
        team = d["teams"][key]
        rows, cols = fit["rows"], fit["cols"]
        start = fit["seed"]
        stop = d["audits"][key]["seed"] + d["audits"][key]["pairs"]
        cards = {(r, c, s): pair for r, c, s, pair in metadata[team]["cards"]}

        def estimate(r, c, saved=cards, seeds=range(start, stop)):
            games = "".join(saved[r, c, s] for s in seeds)
            return selection.points(games) / len(games)

        matrix = [[estimate(r, c) for c in cols] for r in rows]
        x, value = strategy(matrix)
        game = LineupSearch(selection.dex, selection.pilot, team, d["opponent"])
        test = game.measure(rows, cols, seed=890000 + i * 100, pairs=8)
        if game.unfinished:
            raise ValueError("Unfinished recheck")

        def score(policy, payoff=test["matrix"]):
            return float(min(np.asarray(policy) @ payoff))

        results[key] = {
            "rows": rows,
            "cols": cols,
            "train_seeds": [start, stop],
            "matrix": matrix,
            "own": x.tolist(),
            "value": value,
            "original": score(fit["own"]),
            "refit": score(x),
            "check": test,
        }
        print(
            i,
            key,
            results[key]["original"],
            results[key]["refit"],
            game.games,
            flush=True,
        )
    freeze(DEST / f"recheck{i}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--challenge", type=int, choices=[0, 1])
    mode.add_argument("--recheck", type=int, choices=[0, 1])
    mode.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.challenge is not None:
        challenge(args.challenge)
    elif args.recheck is not None:
        recheck(args.recheck)
    elif args.compare:
        for i in range(2):
            challenge(i)
        freeze(
            DEST / "retention.json",
            [retention(read(DEST / f"verified{i}.json")) for i in range(2)],
        )
        results = [compare(i) for i in range(2)]
        freeze(DEST / "comparison.json", results)
        print([r["summary"] for r in results])
    else:
        baseline()

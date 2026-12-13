"""Compare frozen rosters on shared holdouts by ordinary, free six-world Search."""

import argparse
import time
from pathlib import Path

import ninjask
from pokezero import cycle_matches
from pokezero.cycle_candidates import _legal, _sets
from pokezero.cycle_decision import validate
from pokezero.cycle_runner import SEARCH_REVISION, files_at, freeze, hashes, read
from pokezero.cycle_schedule import spec
from pokezero.teams import FormatHelper


def schedule(files, plan):
    teams, foes, seeds = (plan[k] for k in ("teams", "opponents", "seeds"))
    if "parent" not in teams or len(teams) < 2 or not foes or len(foes) != len(seeds):
        raise ValueError("Expected a parent, candidates and one seed per opponent")
    if any(type(s) is not int or not 0 <= s < 2**31 for s in seeds) or len(
        set(seeds)
    ) != len(seeds):
        raise ValueError("Expected unique evaluation seeds")
    fmt = files["format_json"]
    helper = FormatHelper(read(fmt), dex=ninjask.Dex.load(str(fmt)))

    def public(team):
        roster = _sets(team)
        if len(roster) != 6 or not _legal(helper, team, roster):
            raise ValueError("Invalid six-member roster")
        return tuple(sorted(helper.base_species_key(m[0]) for m in roster))

    # Exact repeats share a replay. Even a change to a bench slot requires a new one.
    unique = {}
    arms = {name: unique.setdefault(t, name) for name, t in teams.items()}
    used = {public(t) for t in [*unique, *plan["excluded"]]}
    rosters = {name: t for t, name in unique.items()}
    cards = []
    for i, (foe, seed) in enumerate(zip(foes, seeds, strict=True)):
        key = public(foe)
        label = f"foe{i}"
        if label in teams or key in used:
            raise ValueError(f"Repeated public roster or reserved name: {label}")
        used.add(key)
        rosters[label] = foe
        cards.extend([name, label, seed] for name in unique.values())
    return spec("selection", hashes(files), rosters, cards), arms


def summarize(request, arms, records):
    totals = validate(request, records)
    scores = {name: [] for name in arms.values()}
    cutoffs = {name: 0 for name in scores}
    for (name, _, _), row, points in zip(
        request["cards"], records, totals, strict=True
    ):
        scores[name].append(points)
        cutoffs[name] += row["completed"].count(False)
    games = 2 * len(scores[arms["parent"]])
    summary = {}
    for name, key in arms.items():
        total, missing = sum(scores[key]), cutoffs[key]
        # cycle_matches records an unfinished game as 0.5. Report both extremes.
        summary[name] = {
            "games": games,
            "points": total,
            "cutoffs": missing,
            "rate_bounds": [(total + z * missing) / games for z in (-0.5, 0.5)],
        }
    comparisons = {}
    for name, key in arms.items():
        for ref, baseline in arms.items():
            if name == ref or (name != "research" and ref != "parent"):
                continue
            diffs = [a - b for a, b in zip(scores[key], scores[baseline], strict=True)]
            missing = 0 if key == baseline else cutoffs[key] + cutoffs[baseline]
            comparisons[f"{name}-{ref}"] = {
                "paired_points": diffs,
                "better": sum(d > 0 for d in diffs),
                "equal": diffs.count(0),
                "worse": sum(d < 0 for d in diffs),
                "rate_delta_bounds": [
                    (sum(diffs) + z * missing) / games for z in (-0.5, 0.5)
                ],
            }
    return {"summary": summary, "comparisons": comparisons}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "plan", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    files = files_at(args.run / "inputs")
    plan = read(args.plan)
    request, arms = schedule(files, plan)
    start = time.perf_counter()
    records = cycle_matches.battle(files, request, device="cpu", workers=args.workers)
    seconds = time.perf_counter() - start
    report = summarize(request, arms, records)
    freeze(
        args.out,
        {
            "run": str(args.run),
            "request": request,
            "arms": arms,
            "excluded": plan["excluded"],
            "revision": SEARCH_REVISION,
            "search_seed": cycle_matches.SEARCH_SEED,
            "device": "cpu",
            "workers": min(args.workers, len(request["cards"])),
            "battle_wall_seconds": seconds,
            "records": records,
            **report,
        },
    )
    print(seconds, report)


if __name__ == "__main__":
    main()

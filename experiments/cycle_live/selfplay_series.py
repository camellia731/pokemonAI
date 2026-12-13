"""Recount paired Search results and actual lineups across self-play generations."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cycle_live import selfplay_duels as duels
from experiments.cycle_live.selfplay_report import interval
from pokezero import selfplay_eval
from pokezero.cycle_decision import validate
from pokezero.cycle_runner import digest, freeze, read
from pokezero.teams import parse_packed_team


def evidence(folder, summarize):
    receipt = read(folder / "receipt.json")
    for name in ("manifest", "teams", "scores", "summary"):
        file = folder / f"{name}.json"
        if digest(file) != receipt["outputs"][file.name]:
            raise ValueError(f"Changed results at {file}")
    data = tuple(read(folder / f"{k}.json") for k in ("manifest", "teams", "scores"))
    if summarize(*data) != read(folder / "summary.json"):
        raise ValueError(f"Inconsistent results at {folder}")
    return data


def legs(spec, rows, indices):
    """Both legs store lineups in team order even when seat order reverses."""
    validate(spec, rows)
    species = {
        k: [m.species for m in parse_packed_team(t)] for k, t in spec["teams"].items()
    }
    for i in indices:
        a, b, _ = spec["cards"][i]
        for leg, score in enumerate(rows[i]["scores"]):
            picks = rows[i]["brought"]
            left = tuple(sorted(species[a][j] for j in picks[0][leg]))
            right = tuple(sorted(species[b][j] for j in picks[1][leg]))
            yield left, right, score


def usage(games):
    trios = Counter(ours for ours, _, _ in games)
    forms = Counter(s for ours, _, _ in games for s in ours)
    summary = {}
    for ours, theirs, score in games:
        core = set(ours) <= duels.FIVE
        labels = ["all", "five" if core else "other"]
        if set(theirs) <= duels.FIVE:
            labels.append("five_vs_five" if core else "other_vs_five")
        for label in labels:
            row = summary.setdefault(label, {"games": 0, "points": 0})
            row["games"] += 1
            row["points"] += score
    return {
        "trios": len(trios),
        "forms": dict(forms.most_common()),
        "top": {"|".join(t): n for t, n in trios.most_common(8)},
        "groups": summary,
    }


def rates(games):
    return np.array([s for _, _, s in games]).reshape(-1, 2).mean(1)


def panels(run, generations):
    """Match both fixed panels across generations, including the Raw control."""
    result, baseline, previous, used = {}, {}, {}, set()
    for g in generations:
        games = {}
        for panel in (0, 1):
            tag = "cross" if (g, panel) == (2, 0) else f"cross-{g}"
            folder = run / (tag + ("-new" if panel else ""))
            plan, teams, rows = evidence(folder, selfplay_eval.summarize)
            key = (
                teams["old"],
                teams["foe"],
                plan["inputs"],
                plan["pilots"]["old"],
                plan["draft_seed"],
                plan["start"],
                plan["search_revision"],
            )
            if panel not in baseline:
                if used.intersection(teams["foe"]):
                    raise ValueError("Overlapping opponents")
                used.update(teams["foe"])
                baseline[panel] = key
            elif key != baseline[panel]:
                raise ValueError(f"Different conditions at {folder}")
            for pilot, arms in plan["arms"].items():
                spec, ix = selfplay_eval._schedule(
                    teams, arms, plan["start"], plan["inputs"]
                )
                for arm, ids in ix.items():
                    games.setdefault(arm, []).extend(legs(spec, rows[pilot], ids))
        score = {k: rates(v) for k, v in games.items()}
        stats = {
            "points": {k: float(v.sum() * 2) for k, v in score.items()},
            "lineups": {k: usage(v) for k, v in games.items()},
        }
        stats["effects"] = {
            f"joint-{arm}": interval(score["joint"] - score[arm])
            for arm in score
            if arm != "joint"
        }
        stats["effects"]["interaction"] = interval(
            (score["joint"] - score["drafter"]) - (score["player"] - score["old"])
        )
        stats["change"] = {
            str(k): interval(score["joint"] - v) for k, v in previous.items()
        }
        previous[g] = score["joint"]
        result[str(g)] = stats
    return result


def tournament(run, stages):
    roster, cells = {}, {}
    for stage in stages:
        folder = run / f"duels-{stage}"
        plan, teams, rows = evidence(folder, duels.summarize)
        for pool, group in teams.items():
            for tag, entries in group.items():
                key = (pool, tag)
                value = (
                    entries,
                    plan["pilots"][tag],
                    plan["drafters"][tag],
                    plan["start"],
                )
                if roster.setdefault(key, value) != value:
                    raise ValueError(f"Changed team draws or pilots for {key}")
        for name, g, h, pool in duels.fixtures(plan):
            if name in cells:
                raise ValueError("Repeated match")
            spec = duels.schedule(plan, teams, g, h, pool)
            matches = list(legs(spec, rows[name], range(plan["n"])))
            cells[name] = read(folder / "summary.json")[name] | {
                "lineups": usage(matches)
            }
    if any(
        f"{g}-{h}" not in cells
        for g in range(2, max(stages) + 1, 2)
        for h in range(0, g, 2)
    ):
        raise ValueError("Incomplete round robin")
    return cells


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--through", type=int, choices=(4, 6, 8), default=8)
    args = cli.parse_args()
    data = {
        "fixed": panels(args.run, range(2, args.through + 1, 2)),
        "tournament": tournament(args.run, range(4, args.through + 1, 2)),
    }
    freeze(args.run / f"series-{args.through}.json", data)
    for g, row in data["fixed"].items():
        print(g, row["points"], row["lineups"]["joint"]["groups"])
    for name, row in data["tournament"].items():
        print(name, row["wins"], row["losses"], row["draws"], row["interval"])

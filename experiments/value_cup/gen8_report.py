"""Audit legality and re-score the frozen 6-world panel with resampling by parent."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from pokezero.cycle_decision import validate
from pokezero.cycle_runner import freeze, hashes, read
from pokezero.duo_battle import validate_team
from pokezero.teams import parse_packed_team

from .panel import ARMS, schedule
from .practice import FILES
from .tune import resources


def audit(out):
    p = read(out / "plan.json")
    if p["hashes"] != hashes(FILES):
        raise ValueError("Unexpected weights")
    h, _ = resources()
    changes, added, removed = Counter(), Counter(), Counter()
    tried = Counter()
    samples, flags, changed_slots = [], [], {}
    raw_count = 0
    seeds = set(p["test_seeds"] + p["direct_seeds"])
    for i, team in enumerate(p["original"]):
        name = f"{i:03d}.json"
        row, games = (read(out / d / name) for d in ("edits", "practice"))
        if row["original"] != team or [g["foe"] for g in games] != p["training"]:
            raise ValueError("Unexpected data split")
        if any(g["seed"] in seeds for g in games):
            raise ValueError("Training seed in held-out panel")
        raw_count += sum(len(g["states"]) for g in games)
        flags.extend(row["logs"])
        sets = {}
        for key in ARMS[:-1]:
            validate_team(h.dex, h, row[key].split("]"), 6)
            sets[key] = parse_packed_team(row[key])
        for k, (a, m, b, f, log) in enumerate(
            zip(*sets.values(), row["logs"], strict=True)
        ):
            if not a.species == m.species == b.species == f.species == log["actor"]:
                raise ValueError("Species changed")
            for field in ("moves", "nature", "points", "ability", "item"):
                old, new = getattr(a, field), getattr(f, field)
                keep, edit = (b, m) if field == "moves" else (m, b)
                if getattr(keep, field) != old or getattr(edit, field) != new:
                    raise ValueError("Component mismatch")
                if old != new:
                    changes[field] += 1
            added.update(set(f.moves) - set(a.moves))
            removed.update(set(a.moves) - set(f.moves))
            for stage in ("move", "build", "item"):
                if stage in log and (
                    log[stage]["support"] < 2 or log[stage]["gain"] <= 0.02
                ):
                    raise ValueError("Insufficient evidence")
                tried[stage] += log.get(stage + "_tests", 0)
            if log["games"] >= 2:
                samples.append(log["positions"])
        for key, variant in sets.items():
            changed_slots[key, i] = [
                j for j, (a, b) in enumerate(zip(sets["original"], variant)) if a != b
            ]
    return changed_slots, {
        "parents": p["n"],
        "practice_games": p["games"] * p["n"],
        "raw_positions": raw_count,
        "used_positions": sum(samples),
        "eligible": len(samples),
        "positions_median": float(np.median(samples)),
        "no_position": sum(not s["games"] for s in flags),
        "one_game": sum(s["games"] == 1 for s in flags),
        "changes": dict(changes),
        "top_added": dict(added.most_common(10)),
        "top_removed": dict(removed.most_common(10)),
        "tested": tried,
        "slots": {
            arm: sum(len(changed_slots[arm, i]) for i in range(p["n"]))
            for arm in ARMS[:-1]
        },
    }


def contrast(d, idx):
    """d includes all repeats of each parent in one row."""
    x = d.reshape(len(d), -1).mean(1)
    return {
        "mean": float(x.mean()),
        "ci95": np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist(),
        "up": int((x > 0).sum()),
        "tied": int((x == 0).sum()),
        "down": int((x < 0).sum()),
    }


def effects(scores, idx):
    result = {"direct_vs_half": contrast(scores["direct"] - 0.5, idx)}
    for a, b in (
        ("full", "original"),
        ("moves", "original"),
        ("body", "original"),
        ("full", "moves"),
        ("full", "body"),
    ):
        result[f"{a}_minus_{b}"] = contrast(scores[a] - scores[b], idx)
    return result


def raw_check(out):
    """Secondary diagnostic. Does the edit transfer even to its own greedy pilot?"""
    from pokezero.pilot_replay import play

    h, pilot = resources()
    for arm in ARMS:
        spec = schedule(out, arm)
        rosters = spec["teams"]
        games = [
            (rosters[x], rosters[y], seed)
            for a, b, seed in spec["cards"]
            for x, y in ((a, b), (b, a))
        ]
        line = "".join(
            play(h.dex, games[j : j + 96], pilot)[0] for j in range(0, len(games), 96)
        )
        if len(line) != len(games) or set(line) - set("WLDX"):
            raise ValueError("Incomplete raw diagnostic")
        freeze(
            out / "raw" / (arm + ".json"), {"outcomes": line, "counts": Counter(line)}
        )
        print(arm, Counter(line), flush=True)


def report(out):
    slots, stats = audit(out)
    p = read(out / "plan.json")
    n, k = p["n"], p["checks"]
    idx = np.random.default_rng(870573).integers(n, size=(20000, n))
    totals, scores, lineups = {}, {}, {}
    for arm in ARMS:
        base = out / "search" / arm
        spec = schedule(out, arm)
        if read(base / "spec.json") != spec:
            raise ValueError("Saved schedule differs")
        rows = read(base / "scores.json")
        validate(spec, rows)
        s = scores[arm] = np.asarray([r["scores"] for r in rows]).reshape(n, k, 2)
        trios = lineups[arm] = np.array([r["brought"][0] for r in rows]).reshape(
            n, k, 2, 3
        )
        key = arm if arm != "direct" else "full"
        used = sum(np.isin(t, slots[key, i]).any(-1).sum() for i, t in enumerate(trios))
        totals[arm] = {
            "games": s.size,
            "wins": int((s == 1).sum()),
            "losses": int((s == 0).sum()),
            "draws": int((s == 0.5).sum()),
            "rate": float(s.mean()),
            "timeouts": sum(not v for row in rows for v in row["completed"]),
            "edited_slot_brought": int(used),
        }
        if arm != "direct":
            same = (
                np.sort(trios, axis=-1) == np.sort(lineups["original"], axis=-1)
            ).all(-1)
            totals[arm]["same_trio"] = int(same.sum())
    summary = {
        "practice": stats,
        "scores": totals,
        "effects": effects(scores, idx),
        "parent_points": {key: v.sum((1, 2)).tolist() for key, v in scores.items()},
    }
    freeze(out / "summary.json", summary)
    for key, entry in totals.items():
        print(key, entry)
    for key, entry in summary["effects"].items():
        print(key, entry)
    return summary


def combine(first, second):
    """Keep the observed panel sizes fixed when resampling parent rosters."""
    rng = np.random.default_rng(207)
    teams, seeds, sample = set(), set(), []
    points = {arm: [] for arm in ARMS}
    flags = ("wins", "losses", "draws", "games", "timeouts", "edited_slot_brought")
    totals = {arm: Counter() for arm in ARMS}
    offset = 0
    for folder in (first, second):
        plan = read(folder / "plan.json")
        summary = report(folder)
        n = plan["n"]
        entrants = set(plan["original"] + plan["held"] + plan["training"])
        streams = set(plan["direct_seeds"] + plan["test_seeds"])
        streams.update(
            g["seed"]
            for file in (folder / "practice").glob("*.json")
            for g in read(file)
        )
        if teams & entrants or seeds & streams:
            raise ValueError("Duplicate roster or seed across panels")
        teams.update(entrants)
        seeds.update(streams)
        sample.append(offset + rng.integers(n, size=(20000, n)))
        offset += n
        for arm in ARMS:
            row = summary["scores"][arm]
            totals[arm].update({k: row[k] for k in flags})
            points[arm].extend(summary["parent_points"][arm])
    games = totals["original"]["games"] / offset
    if games != 2 * plan["checks"]:
        raise ValueError("Expected equal game budgets")
    scores = {arm: np.asarray(v) / games for arm, v in points.items()}
    result = {
        "parents": offset,
        "totals": totals,
        "effects": effects(scores, np.hstack(sample)),
    }
    freeze(first / "combined.json", result)
    print("Combined", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw", action="store_true")
    mode.add_argument("--combine", type=Path)
    args = parser.parse_args()
    if args.raw:
        raw_check(args.out)
    elif args.combine:
        combine(args.out, args.combine)
    else:
        report(args.out)

"""Recount a saved series, including opposite-seat points and immutable opponents."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pokezero.cycle_decision import validate
from pokezero.cycle_runner import digest, freeze, read
from pokezero.duo_cup import K, points
from pokezero.mini_cup import INPUT
from pokezero.selfplay_cup import FORMATS, schedule, search_round, standings
from pokezero.selfplay_eval import _schedule, verify
from pokezero.teams import parse_packed_team


def trials(line):
    return np.array([points(line[j : j + 2]) for j in range(0, len(line), 2)])


def interval(scores):
    draws = np.random.default_rng(0).choice(scores, (5000, len(scores))).mean(1)
    return {"mean": float(scores.mean()), "interval": np.quantile(draws, [0.025, 0.975]).tolist()}


def compare_search(before, after):
    """Compare two checkpoints on identical opponents, grouping both seats per draw."""

    def panel(folder):
        receipt = read(folder / "receipt.json")
        if any(digest(folder / k) != v for k, v in receipt["outputs"].items()):
            raise ValueError(f"Changed Search results at {folder}")
        verify(folder)
        plan, teams, rows = (
            read(folder / f"{k}.json") for k in ("manifest", "teams", "scores")
        )
        baseline = (plan.pop("drafters")["old"], plan.pop("pilots")["old"])
        scores = {}
        for pilot, arms in plan["arms"].items():
            spec, indices = _schedule(teams, arms, plan["start"], plan["inputs"])
            points = np.asarray(validate(spec, rows[pilot])) / 2
            for arm, idx in indices.items():
                scores[arm] = points[idx]
        return (plan, baseline, teams["old"], teams["foe"]), scores

    left, a = panel(before)
    right, b = panel(after)
    if left != right:
        raise ValueError(
            "Search panels must use identical opponents, seeds and baselines"
        )
    results = {}
    for arm in a:
        delta = b[arm] - a[arm]
        results[arm] = interval(delta) | {
            "before": float(a[arm].mean()),
            "after": float(b[arm].mean()),
            "improved": int((delta > 0).sum()),
            "tied": int((delta == 0).sum()),
            "declined": int((delta < 0).sum()),
        }
    return results


def evaluation(test, initial, count):
    result = {}
    for fmt, size in FORMATS.items():
        row, control = test[fmt], initial[fmt]
        if (
            row["opponents"] != control["opponents"]
            or row["start"] != control["start"]
            or row["start"] < 2**30
            or len(row["opponents"]) != count
            or len(row["teams"]) != count
            or len(row["games"]) != 2 * count
        ):
            raise ValueError(f"Unexpected opponent or evaluation size in {fmt}")
        species = [tuple(sorted(m.species for m in parse_packed_team(t))) for t in row["teams"]]
        if any(len(t) != size for t in species):
            raise ValueError("Incorrect test team size")
        freq = Counter(s for team in species for s in team)
        scores = trials(row["games"])
        result[fmt] = {
            "score": interval(scores),
            "gain": interval(scores - trials(control["games"])),
            "games": len(row["games"]),
            "timeouts": row["games"].count("X"),
            "forms": len(freq),
            "combinations": len(set(species)),
            "common": dict(freq.most_common(8)),
        }
    return result


def _signals(line, n):
    # All teams played the same number of games. Integer margins avoid roundoff at ties.
    margins = np.array([s.count("W") - s.count("L") for s in standings(line, n)[:K]])
    best = set(np.flatnonzero(margins == margins.max()))
    return best, np.sign(K * margins - margins.sum())


def first_search(out, raw):
    """Compare update signals only while the two runs still have identical drafts."""
    plan = read(out / "plan.json")
    if not plan.pop("search_workers", 0) or plan != read(raw / "plan.json"):
        raise ValueError("Expected the same initial weights, source and training budget")
    log = Path(f"step-{plan['steps']:04d}") / "games.jsonl.gz"
    with gzip.open(out / log, "rt") as a, gzip.open(raw / log, "rt") as b:
        for left, right in zip(a, b, strict=True):
            x, y = json.loads(left), json.loads(right)
            if not x.pop("search"):
                if x != y:
                    raise ValueError("Training diverged before the first Search game")
                continue
            if any(x[k] != y[k] for k in ("step", "start", "guest", "format", "teams")):
                raise ValueError("Different teams or seeds at first Search")
            n = K + int(x["guest"] is not None)
            width = n * (n - 1)
            if any(len(r["games"]) != width * plan["batch"] for r in (x, y)):
                raise ValueError("Unexpected cup size")

            flips = disjoint = 0
            for j in range(0, len(x["games"]), width):
                u, p = _signals(x["games"][j : j + width], n)
                v, q = _signals(y["games"][j : j + width], n)
                disjoint += int(not u.intersection(v))
                flips += int((p * q < 0).sum())
            return {
                "step_index": x["step"],
                "format": x["format"],
                "games": len(x["games"]),
                "opposite_winners": sum(
                    {s, t} == {"W", "L"} for s, t in zip(x["games"], y["games"], strict=True)
                ),
                "learners": plan["batch"] * K,
                "opposite_advantages": flips,
                "cups": plan["batch"],
                "disjoint_leaders": disjoint,
            }
    raise ValueError("No Search round in first block")


def report(out, blocks):
    plan = read(out / "plan.json")
    if any(digest(INPUT / k) != v for k, v in plan["inputs"].items()):
        raise ValueError("Original weights or engine inputs changed")
    steps, batch, count = (plan[k] for k in ("steps", "batch", "test"))
    mixed = bool(plan.get("search_workers"))
    weights = ["drafter.pt", "optim.pt"]
    if mixed:
        weights.append("player.pt")
    first = read(out / f"step-{steps:04d}" / "initial.json")
    results = {"0": evaluation(first, first, count)}
    previous, totals = {}, Counter()
    by_format = {name: Counter() for name in FORMATS}
    for i in range(blocks):
        start = i * steps
        dest = out / f"step-{start + steps:04d}"
        receipt = read(dest / "receipt.json")
        if (
            receipt["previous"] != previous
            or receipt["start"] != start
            or any(digest(dest / k) != v for k, v in receipt["outputs"].items())
        ):
            raise ValueError(f"Unexpected checkpoint or parent at {dest}")
        teacher = previous.get("player.pt", plan["inputs"]["player.pt"])
        previous = {k: receipt["outputs"][k] for k in weights}
        block = Counter()
        with gzip.open(dest / "games.jsonl.gz", "rt", encoding="utf8") as log:
            for step, line in zip(range(start, start + steps), log, strict=True):
                row = json.loads(line)
                fmt, past = schedule(plan["seed"], step)
                n = K + int(past)
                width = n * (n - 1)
                games = row["games"]
                if (
                    row["format"] != fmt
                    or row.get("search", False) != (mixed and search_round(step, fmt, past))
                    or row["step"] != step
                    or row["guest"] not in ((0, start) if past else (None,))
                    or len(row["teams"]) != batch
                    or any(len(cup) != n for cup in row["teams"])
                    or len(games) != width * batch
                    or row["start"] + len(games) // 2 > 2**30
                ):
                    raise ValueError(f"Inconsistent tournament at step {step}")
                tables = [standings(games[j : j + width], n) for j in range(0, len(games), width)]
                useful = sum(len({points(s) for s in t[:K]}) > 1 for t in tables)
                if useful != row["informative"] or bool(useful) != row["updated"]:
                    raise ValueError(f"Incorrect update marker at step {step}")
                stats = {
                    "games": len(games),
                    "cups": batch,
                    "informative": useful,
                    "updates": int(row["updated"]),
                    "timeouts": games.count("X"),
                    "guest_games": 2 * K * batch if past else 0,
                }
                if mixed:
                    stats["search_games"] = len(games) if row["search"] else 0
                block.update(stats)
                by_format[fmt].update(stats)
        recorded = read(dest / "stats.json")
        if mixed:
            fit = read(dest / "distill.json")
            buffer = fit["buffer"]
            if (
                fit["inputs"]["player"] != teacher
                or receipt["outputs"]["player.pt"] == teacher
                or buffer["sha256"] != receipt["outputs"]["buffer.npz"]
                or buffer["games"] != block["search_games"]
                or buffer["games"] != recorded["search_games"]
                or buffer["preview_steps"] != 2 * buffer["games"]
                or buffer["steps"] != recorded["search_positions"]
            ):
                raise ValueError("Distillation does not match the training games or parent")
            block["search_positions"] = buffer["steps"]
            block["player_updates"] = 1
        if any(
            block[k] != recorded[k] for k in ("games", "cups", "updates", "timeouts", "informative")
        ):
            raise ValueError("Saved counts differ from game records")
        totals.update(block)
        results[str(start + steps)] = evaluation(read(dest / "eval.json"), first, count)
    return {"training": dict(totals), "by_format": by_format, "evaluation": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--blocks", type=int, default=4)
    cli.add_argument("--raw-control", type=Path)
    args = cli.parse_args()
    data = report(args.out, args.blocks)
    freeze(args.out / f"summary-{args.blocks}.json", data)
    if args.raw_control:
        report(args.raw_control, args.blocks)
        comparison = first_search(args.out, args.raw_control)
        freeze(args.out / "first-search.json", comparison)
        print(comparison)
    print(data["training"])
    for step, row in data["evaluation"].items():
        print(
            step,
            {f: round(m["score"]["mean"] * 100, 1) for f, m in row.items()},
            "open forms",
            row["open"]["forms"],
            "sixes",
            row["open"]["combinations"],
        )

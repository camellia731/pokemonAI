"""Do G8 move edits need the team's own games? Offline diagnostics with the frozen G8 pilot."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments.cycle_live.selfplay_replay import with_lineups
from experiments.value_cup.panel import ARMS, schedule
from experiments.value_cup.practice import FILES
from pokezero.cycle_decision import validate
from pokezero.cycle_runner import freeze, hashes, read
from pokezero.direct_draft import load_drafter
from pokezero.duo_battle import validate_team
from pokezero.mini_cup import engine
from pokezero.pilot_replay import play
from pokezero.selfplay_cup import draft

BASE = Path("artifacts/value_cup/gen8")
HISTORY = Path("experiments/cycle_live/inputs/validation.json.gz")
SEED, WIDTH = 8297041, 12


def source():
    plan = read(BASE / "plan.json")
    assert (plan["n"], plan["checks"]) == (48, 4)
    assert plan["hashes"] == hashes(FILES)
    rows = [read(BASE / f"edits/{i:03}.json") for i in range(plan["n"])]
    records = {}
    for arm in ARMS:
        root = BASE / "search" / arm
        spec = schedule(BASE, arm)
        assert read(root / "spec.json") == spec
        records[arm] = read(root / "scores.json")
        validate(spec, records[arm])
    for old, new in zip(records["original"], records["moves"], strict=True):
        assert old["brought"][1] == new["brought"][1]
    return plan, rows, records


def transfer(rows, i):
    """Learn a lookup table without any games or edits of the target parent."""
    counts = Counter(
        (log["actor"], log["move"]["removed"], log["move"]["added"])
        for j, row in enumerate(rows)
        if j != i
        for log in row["logs"]
        if "move" in log
    )
    result = []
    for packed in rows[i]["original"].split("]"):
        fields = packed.split("|")
        moves = fields[4].split(",")
        options = [
            (-n, out, add)
            for (species, out, add), n in counts.items()
            if n >= 3 and species == fields[0] and out in moves and add not in moves
        ]
        if options:
            _, out, add = min(options)
            moves[moves.index(out)] = add
            fields[4] = ",".join(moves)
        result.append("|".join(fields))
    return "]".join(result)


def jobs(plan, rows, records):
    index, drafter = load_drafter(FILES, FILES["drafter"], "cpu")
    helper, dex = index.helper, index.helper.dex
    entrants = {
        "original": plan["original"],
        "moves": [r["moves"] for r in rows],
        "lookup": [transfer(rows, i) for i in range(len(rows))],
    }
    history = []
    for t in json.loads(gzip.decompress(HISTORY.read_bytes()))["source"]:
        try:
            validate_team(dex, helper, t.split("]"), 6)
        except ValueError:
            continue
        history.append(t)
    assert len(set(history)) == len(history) == 139
    for teams in entrants.values():
        for t in teams:
            validate_team(dex, helper, t.split("]"), 6)
    rng = Random(SEED)
    total = len(rows) * WIDTH
    worlds = [list(index.legal_species)] * total
    fresh = draft(drafter, index, dex, worlds, 6, SEED)[0]
    assert len(set(fresh)) == total
    assert not set(fresh + history).intersection(
        plan["training"]
        + plan["held"]
        + [t for teams in entrants.values() for t in teams]
    )
    past = [t for _ in rows for t in rng.sample(history, WIDTH)]
    seeds = rng.sample(range(2**31), 2 * total)
    for panel, foes, draws in (
        ("g8", fresh, seeds[:total]),
        ("history", past, seeds[total:]),
    ):
        for key, own in entrants.items():
            yield panel + "_" + key, own, foes, draws, None
    for team in ("original", "moves"):
        for pick in ("original", "moves"):
            yield (
                team + "_" + pick,
                entrants[team],
                plan["held"],
                plan["test_seeds"],
                records[pick],
            )


def init():
    global dex, pilot
    torch.set_num_threads(2)
    dex, pilot = engine(FILES)


def score(args):
    cases, lineups = args
    if lineups:
        cases = with_lineups(dex, pilot, cases, lineups)
    result, _ = play(dex, cases, pilot, turn_limit=120)
    assert len(result) == len(cases) and not set(result) - set("WLDX")
    return result


def collect(path, workers):
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    inputs = source()
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    data = {"source": digest, "seed": SEED, "width": WIDTH, "runs": {}}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for name, teams, foes, seeds, picks in jobs(*inputs):
            width, remainder = divmod(len(foes), len(teams))
            assert not remainder
            pairs = [
                (teams[j // width], foe, seed)
                for j, (foe, seed) in enumerate(zip(foes, seeds, strict=True))
            ]
            cases = [
                leg for a, b, seed in pairs for leg in ((a, b, seed), (b, a, seed))
            ]
            blocks = [
                (cases[2 * i : 2 * i + 128], picks[i : i + 64] if picks else None)
                for i in range(0, len(pairs), 64)
            ]
            outcomes = "".join(pool.map(score, blocks))
            print(name, Counter(outcomes), flush=True)
            data["runs"][name] = {
                "schedule": hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
                "outcomes": outcomes,
            }
    freeze(path, data)


def analyze(path):
    torch.set_num_threads(2)
    inputs = source()
    _plan, rows, records = inputs
    data = read(path)
    assert (
        data["source"]
        == hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    )
    assert (data["width"], data["seed"]) == (WIDTH, SEED)
    per_parent = {}
    stats = {"raw": {}, "search": {}, "differences_pp": {}, "disagreements": {}}
    for name, teams, foes, seeds, _ in jobs(*inputs):
        width = len(foes) // len(teams)
        pairs = [
            (teams[j // width], foe, seed)
            for j, (foe, seed) in enumerate(zip(foes, seeds, strict=True))
        ]
        saved = data["runs"][name]
        assert (
            saved["schedule"] == hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
        )
        line = saved["outcomes"]
        assert len(line) == 2 * len(foes)
        points = np.array([{"W": 1, "L": 0, "D": 0.5, "X": 0.5}[v] for v in line])
        per_parent[name] = points.reshape(len(teams), -1).mean(1)
        stats["raw"][name] = {
            "n": len(line),
            "points": points.sum().item(),
            "timeouts": line.count("X"),
        }
    assert set(per_parent) == set(data["runs"])
    same = np.array(
        [
            np.equal(a["brought"][0], b["brought"][0]).all(axis=1)
            for a, b in zip(records["original"], records["moves"], strict=True)
        ]
    ).flatten()
    for arm in ("original", "moves"):
        lines = [
            np.array(list(data["runs"][arm + "_" + pick]["outcomes"]))
            for pick in ("original", "moves")
        ]
        assert (lines[0][same] == lines[1][same]).all()
    stats["identical_lineups"] = int(same.sum())
    changed = Counter()
    for i, row in enumerate(rows):
        for original, edited, other in zip(
            row["original"].split("]"),
            row["moves"].split("]"),
            transfer(rows, i).split("]"),
            strict=True,
        ):
            changed["parent"] += int(original != edited)
            changed["lookup"] += int(original != other)
            changed["both"] += int(edited != original and other != original)
            changed["identical_edit"] += int(edited == other and edited != original)
    stats["edits"] = dict(changed)
    idx = np.random.default_rng(42).integers(len(rows), size=(20000, len(rows)))

    def record(label, effects):
        low, high = np.quantile(effects[idx].mean(1), [0.025, 0.975])
        stats["differences_pp"][label] = [
            round(float(v) * 100, 3) for v in (effects.mean(), low, high)
        ]

    search = {}
    for key, games in records.items():
        pts = np.array([g["scores"] for g in games])
        search[key] = pts.reshape(len(rows), -1).mean(1)
        stats["search"][key] = {"n": pts.size, "points": pts.sum().item()}
    record("search_moves", search["moves"] - search["original"])
    record("search_body_on_moves", search["full"] - search["moves"])
    record(
        "search_interaction",
        search["full"] - search["moves"] - search["body"] + search["original"],
    )
    deltas = {}
    for panel in ("g8", "history"):
        a, b = [
            data["runs"][panel + "_" + arm]["outcomes"] for arm in ("moves", "lookup")
        ]
        stats["disagreements"][panel] = dict(
            Counter(x + y for x, y in zip(a, b, strict=True))
        )
        old, new, table = [
            per_parent[panel + "_" + key] for key in ("original", "moves", "lookup")
        ]
        record(panel + "_moves", new - old)
        record(panel + "_lookup", table - old)
        record(panel + "_moves_minus_lookup", new - table)
        deltas[panel] = new - old
    record("g8_minus_history_move_gain", deltas["g8"] - deltas["history"])
    oo, om, mo, mm = [
        per_parent[k]
        for k in (
            "original_original",
            "original_moves",
            "moves_original",
            "moves_moves",
        )
    ]
    record("moves_old_preview", mo - oo)
    record("moves_new_preview", mm - om)
    record("preview_old_moves", om - oo)
    record("preview_new_moves", mm - mo)
    record("both", mm - oo)
    record("preview_interaction", mm - mo - om + oo)
    print(json.dumps(stats, ensure_ascii=False))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        freeze(args.report, analyze(args.path))
    else:
        collect(args.path, args.workers)

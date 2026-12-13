"""Create independent team-building tasks and measure complete games in both seats."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from random import Random

import torch

import ninjask
from pokezero.cycle_candidates import _check_roster, _legal, _sets
from pokezero.cycle_runner import files_at, freeze, hashes, read
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot, play
from pokezero.teams import FormatHelper

INPUT = Path("artifacts/phase4/direct_comparison/runs/paired003/inputs")
POOL = Path("artifacts/phase4/league_cycle/runs/003/prepared/plan.json")
RENTALS = Path("artifacts/singles_pool_train_v2.txt")
TASKS = ("rental", "moves", "mix")


def catalogue(helper, teams):
    """Deduplicate complete sets, then draw species uniformly within a split."""
    groups = defaultdict(dict)
    for t in teams:
        sets = _sets(t)
        if len(sets) != 6 or not _legal(helper, t, sets):
            continue
        for raw, m in zip(t.split("]"), sets, strict=True):
            groups[helper.base_species_key(m[0])].setdefault(m, raw)
    return {k: list(v.values()) for k, v in groups.items()}


def rentals(helper):
    return catalogue(helper, read(POOL)["pool"] + RENTALS.read_text(encoding="utf8").splitlines())


def draw(rng, pool, helper, count):
    used, slots = set(), []
    for key in rng.sample(list(pool), len(pool)):
        raw = rng.choice(pool[key])
        item = raw.split("|")[2]
        if item:
            item = helper.resolve_item(item)
            if item in used:
                continue
            used.add(item)
        slots.append(raw)
        if len(slots) == count:
            return slots
    raise ValueError("Not enough compatible rentals")


def variants(rng, six, learnsets):
    """Two independent holes. Each can retain its move or learn one of two new moves."""
    options = [[raw] for raw in six]
    changed = 0
    for i in rng.sample(range(6), 6):
        parts = six[i].split("|")
        moves = parts[4].split(",")
        other = [m for m in learnsets.get(parts[1] or parts[0], []) if m not in moves]
        if len(other) < 2:
            continue
        slot = rng.randrange(len(moves))
        for move in rng.sample(other, 2):
            moves[slot] = move
            parts[4] = ",".join(moves)
            options[i].append("|".join(parts))
        changed += 1
        if changed == 2:
            return ["]".join(x) for x in product(*options)]
    raise ValueError("Not enough editable moves")


def candidates(rng, pool, helper, learnsets, task):
    if task == "rental":
        eight = draw(rng, pool, helper, 8)
        return ["]".join(x) for x in combinations(eight, 6)]
    if task == "moves":
        return variants(rng, draw(rng, pool, helper, 6), learnsets)
    if task == "mix":
        return ["]".join(draw(rng, pool, helper, 6)) for _ in range(9)]
    raise ValueError(task)


def design(files, *, seed, train, test, foes, practice, repeats):
    if min(train, test, foes, practice, repeats) < 1 or practice > 9 or seed < 0:
        raise ValueError("Positive budgets required, practice must be 1..9, seed >= 0")
    fmt = read(files["format_json"])
    helper = FormatHelper(fmt, ninjask.Dex.load(str(files["format_json"])))
    pool = rentals(helper)
    keys = sorted(pool)
    Random(f"split-{seed}").shuffle(keys)
    n = len(keys) // 5
    plan = {"hashes": hashes(files), "seed": seed, "held_out": keys[:n], "practice": practice}
    for split, allowed, count in [("train", keys[n:], train), ("test", keys[:n], test)]:
        roster = {k: pool[k] for k in allowed}
        rng = Random(f"{split}-{seed}")
        # Altering training volume must not change test cups or reuse battle seeds.
        start = 0 if split == "train" else 2**30
        width = foes * (1 + repeats)
        seeds = iter(rng.sample(range(start, start + 2**30), count * width))
        rows = []
        for i in range(count):
            task = TASKS[i % len(TASKS)]
            teams = candidates(rng, roster, helper, fmt["learnsets"], task)
            rng.shuffle(teams)
            if split == "train":
                teams = teams[:9]
            panel = ["]".join(draw(rng, roster, helper, 6)) for _ in range(foes)]
            _check_roster(teams + panel)
            if not all(_legal(helper, t, _sets(t)) for t in teams + panel):
                raise ValueError("Invalid rental or move substitution")
            rows.append(
                {
                    "task": task,
                    "teams": teams,
                    "panel": panel,
                    "seeds": [next(seeds) for _ in range(width)],
                }
            )
        plan[split] = rows
    return plan


def cards(cup, practice):
    """First the practice prefix, then all candidates on independent repeated panels."""
    foes = cup["panel"]
    for r in range(len(cup["seeds"]) // len(foes)):
        for own in cup["teams"][: practice if r == 0 else None]:
            for j, foe in enumerate(foes):
                yield own, foe, cup["seeds"][r * len(foes) + j]


def engine(files):
    net, _ = load_checkpoint(files["player"], map_location="cpu", npz_path=files["embeddings"])
    return ninjask.Dex.load(str(files["format_json"])), Pilot(net)


def _init(files):
    global _engine
    torch.set_num_threads(2)
    _engine = engine(files)


def _games(block, *, allow_timeout=False):
    return paired_games(*_engine, block, allow_timeout=allow_timeout)


def paired_games(dex, pilot, block, *, allow_timeout=False):
    cases = []
    for a, b, seed in block:
        cases.extend([(a, b, seed), (b, a, seed)])
    result, _ = play(dex, cases, pilot, turn_limit=1000)
    if len(result) != len(cases) or set(result) - set("WLDX" if allow_timeout else "WLD"):
        raise RuntimeError("Invalid or incomplete game")
    return result


def collect(plan, files, workers, out):
    if hashes(files) != plan["hashes"]:
        raise ValueError("Different pilot or format")
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(files,)) as exe:
        for split in ("train", "test"):
            fixtures = [list(cards(c, plan["practice"])) for c in plan[split]]
            flat = [card for block in fixtures for card in block]
            blocks = [flat[i : i + 96] for i in range(0, len(flat), 96)]
            path = out / f"{split}.json"
            if path.exists():
                for block, line in zip(fixtures, read(path), strict=True):
                    if len(line) != 2 * len(block) or set(line) - set("WLD"):
                        raise ValueError(f"Broken results in {path}")
                continue
            scores = ""
            for chunk in exe.map(_games, blocks):
                scores += chunk
                print(split, len(scores), "/", 2 * len(flat), flush=True)
            rows = []
            pos = 0
            for block in fixtures:
                end = pos + 2 * len(block)
                rows.append(scores[pos:end])
                pos = end
            freeze(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path, default=INPUT)
    parser.add_argument("--seed", type=int, default=7021)
    parser.add_argument("--train", type=int, default=192)
    parser.add_argument("--test", type=int, default=60)
    parser.add_argument("--foes", type=int, default=2)
    parser.add_argument("--practice", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    paths = files_at(args.inputs)
    plan = design(
        paths,
        seed=args.seed,
        train=args.train,
        test=args.test,
        foes=args.foes,
        practice=args.practice,
        repeats=args.repeats,
    )
    freeze(args.out / "plan.json", plan)
    collect(plan, paths, args.workers, args.out)

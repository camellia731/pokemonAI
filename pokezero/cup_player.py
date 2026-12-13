"""Distill a separate six-world Search player using only training cups."""

import argparse
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch

from pokezero.cycle_runner import digest, files_at, freeze, hashes, read
from pokezero.mini_cup import INPUT, TASKS, engine
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot, play
from pokezero.scheduled_player import collect, fit


def schedule(plan, pairs_per_task):
    """Pick distinct training cups per task and play one matchup in both seats."""
    if pairs_per_task < 1:
        raise ValueError("Expected at least one pair per task")
    rng = Random(f"cup-player-{plan['seed']}")
    # mini_cup reserves [0, 2**31) for its train and test games.
    seeds = iter(rng.sample(range(2**31, 2**32), pairs_per_task * len(TASKS)))
    fixtures = []
    for task in TASKS:
        cups = [cup for cup in plan["train"] if cup["task"] == task]
        if len(cups) < pairs_per_task:
            raise ValueError(f"Not enough training cups for {task}")
        for cup in rng.sample(cups, pairs_per_task):
            own, foe = rng.choice(cup["teams"]), rng.choice(cup["panel"])
            s = next(seeds)
            fixtures.extend(([own, foe, s], [foe, own, s]))
    return fixtures


def run(plan, files, out, *, pairs_per_task, device, workers, epochs, batch_size):
    if out.exists():
        raise FileExistsError(out)
    if workers < 1 or epochs < 1 or batch_size < 4:
        raise ValueError("Invalid training budget")
    if hashes(files) != plan["hashes"]:
        raise ValueError("Different player or format")
    fixtures = schedule(plan, pairs_per_task)
    seed = plan["seed"]
    buf, stats = collect(files, fixtures, seed=seed, device=device, workers=workers)
    if [row["seed"] for row in stats["scheduled_results"]] != [g[2] for g in fixtures]:
        raise RuntimeError("Search did not follow the training schedule")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        result = Path(tmp) / "result"
        freeze(result / "schedule.json", fixtures)
        info = fit(
            files,
            buf,
            result / "candidate.pt",
            seed=seed,
            device=device,
            examples=buf.size,
            epochs=epochs,
            batch_size=batch_size,
            metadata={"cup_pairs_per_task": pairs_per_task, "tasks": list(TASKS)},
        )
        if hashes(files) != plan["hashes"]:
            raise RuntimeError("Training inputs changed")
        freeze(result / "metrics.json", {"collect": stats, "fit": info})
        result.rename(out)


def evaluate(plan, files, out):
    """Frozen greedy student versus teacher. Balance both seats and both teams."""
    info = read(out / "metrics.json")["fit"]
    if hashes(files) != plan["hashes"] or info["inputs"] != plan["hashes"]:
        raise ValueError("Pilot mismatch")
    if schedule(plan, info["cup_pairs_per_task"]) != read(out / "schedule.json"):
        raise ValueError("Different training cups")
    dex, teacher = engine(files)
    path = out / "candidate.pt"
    student = Pilot(load_checkpoint(path, map_location="cpu", npz_path=files["embeddings"])[0])
    pairs = [(cup["teams"][0], foe) for cup in plan["test"] for foe in cup["panel"]]
    seeds = Random(f"cup-check-{plan['seed']}").sample(range(2**33, 2**34), len(pairs))
    cases = []
    for (a, b), s in zip(pairs, seeds, strict=True):
        cases.extend([(a, b, s), (b, a, s), (b, a, s), (a, b, s)])
    line = "".join(
        play(dex, cases[i : i + 192], student, foe=teacher, turn_limit=1000)[0]
        for i in range(0, len(cases), 192)
    )
    if len(line) != len(cases) or set(line) - set("WDL"):
        raise ValueError("Incomplete player audit")
    score = (line.count("W") + line.count("D") / 2) / len(line)
    freeze(
        out / "audit.json",
        {"student": digest(path), "seeds": seeds, "results": line, "score": score},
    )
    print(f"Raw crossover: {len(line)} games, student score {score:.3%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path, default=INPUT)
    parser.add_argument("--pairs-per-task", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=torch.device, default="cpu")
    parser.add_argument(
        "--evaluate", action="store_true", help="Only play a saved student against its teacher"
    )
    args = vars(parser.parse_args())
    torch.set_num_threads(2)
    plan = read(args.pop("plan"))
    files = files_at(args.pop("inputs"))
    if args.pop("evaluate"):
        evaluate(plan, files, args["out"])
    else:
        run(plan, files, **args)

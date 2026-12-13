"""Replay only earned draft decisions and test fresh nominations before adoption."""

import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pokezero import cycle_decision as decision
from pokezero import direct_draft as draft
from pokezero import direct_selection as select
from pokezero.cycle_runner import files_at, freeze, read
from pokezero.cycle_schedule import spec
from pokezero.cycle_store import digest
from pokezero.preview_grid import preview_grid


def examples(paths):
    records = []
    for path in paths:
        frozen = read(path / "trial.json")
        data = path / "prepared/records.json"
        if digest(data) != frozen["inputs"]["prepared/records.json"]:
            raise ValueError("Draft records changed")
        choices = read(data)
        for name, slots in read(path / "teachers.json").items():
            dr = draft.restore_record(choices[name])
            rows = [r for r in dr.slots if r.team_slot_idx in slots]
            if not rows or sorted(r.team_slot_idx for r in rows) != sorted(slots):
                raise ValueError("Teacher slot missing from draft")
            records.append(replace(dr, slots=rows))
    return records


def _fit(runner, paths, plan, budget):
    path = runner.path
    dest = path / "bc"
    base = path / "inputs/drafter.pt"
    source = {
        "teacher_hashes": [digest(p / "teachers.json") for p in paths],
        "trial_hashes": [digest(p / "trial.json") for p in paths],
        "parent": digest(base),
    }
    checkpoint = dest / "candidate.pt"
    if not dest.exists():
        if runner.backend == "verify":
            raise FileNotFoundError(dest)
        records = examples(paths)
        with TemporaryDirectory(dir=path) as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(budget["seed"])
            stage = Path(tmp) / "bc"
            metrics = None
            if records:
                metrics = draft.fit_candidate(
                    plan["history"],
                    files_at(path / "inputs"),
                    base,
                    records,
                    stage / "candidate.pt",
                    seed=budget["seed"],
                    steps=budget["bc_steps"],
                    lr=budget["bc_lr"],
                    ent_coef=0.0,
                )
            freeze(
                stage / "metrics.json",
                source
                | {
                    "fit": metrics,
                    "candidate": digest(stage / "candidate.pt") if records else None,
                },
            )
            stage.rename(dest)
    metrics = read(dest / "metrics.json")
    if (
        any(metrics[k] != v for k, v in source.items())
        or bool(metrics["fit"]) != checkpoint.exists()
        or metrics["candidate"] != (digest(checkpoint) if checkpoint.exists() else None)
    ):
        raise ValueError("Changed draft update")
    return metrics


def _propose(plan, budget, files, checkpoint, counts, seed):
    pool, origins, _ = draft.generate(
        plan["history"],
        files,
        checkpoint,
        seed=seed,
        counts=counts,
        proposals=budget["proposals"],
    )
    v = preview_grid(plan | {"pool": pool}, **files, device="cpu")[
        :, len(plan["history"]) :
    ]
    picks = select.nominate(v, origins)
    return [[pool[i] for i in picks[lane]] for lane in select.LANES]


def comparison(plan, budget, slates, used):
    """Deduplicate identical proposals, sharing seats and randomness within each target."""
    tags = list(plan["targets"])
    rng = random.Random(f"direct-gate:{budget['seed']}")
    seeds = rng.sample(range(1, 2**31), len(tags) * budget["draft_pairs"])
    if used.intersection(seeds):
        raise ValueError("Reused drafter gate seed")
    teams = plan["targets"].copy()
    names = {team: a for a, team in teams.items()}
    roles = {}
    for role, lanes in slates.items():
        if len(lanes) != len(select.LANES) or any(
            len(row) != len(tags) for row in lanes
        ):
            raise ValueError("Unequal drafter budgets")
        roles[role] = []
        for row in lanes:
            for team in row:
                tag = names.setdefault(team, f"d{len(names)}")
                teams[tag] = team
            roles[role].append([names[team] for team in row])
    cards = []
    for i, s in enumerate(seeds):
        j = i % len(tags)
        for a in dict.fromkeys(row[j] for lanes in roles.values() for row in lanes):
            cards.append([a, tags[j], s])
    return spec("drafter", plan["hashes"], teams, cards), roles


def verdict(req, rows, roles, tags, alpha):
    scores = Counter()
    for (a, b, _), points in zip(
        req["cards"], decision.validate(req, rows), strict=True
    ):
        scores[a, b] += points
    totals = {
        role: [sum(scores[lane[i], b] for lane in lanes) for i, b in enumerate(tags)]
        for role, lanes in roles.items()
    }
    gaps = [x - y for x, y in zip(totals["new"], totals["old"], strict=True)]
    gate = decision._outcome(rows, gaps, alpha)
    gate["promote"] &= gate["ties"] == 0
    return gate | {"scores": totals, "gaps_by_opponent": gaps}


def update(runner, plan, budget, previous, counts, draws):
    path = runner.path
    base = path / "inputs/drafter.pt"
    paths = [path]
    for p in reversed(previous):
        if len(paths) == budget["buffer_rounds"]:
            break
        report = read(p / "report.json")
        if report["trial"] != digest(p / "trial.json") or report["teachers"] != digest(
            p / "teachers.json"
        ):
            raise ValueError("Previous draft evidence changed")
        idx = read(p / "trial.json")["inputs"]
        if (
            idx["inputs/drafter.pt"] != digest(base)
            or idx["inputs/player.pt"] != plan["hashes"]["player"]
        ):
            break
        paths.insert(0, p)
    metrics = _fit(runner, paths, plan, budget)
    result = {
        "rounds": len(paths),
        "fit": metrics["fit"],
        "metrics": digest(path / "bc/metrics.json"),
        "promote": False,
    }
    if len(paths) < budget["buffer_rounds"] or not metrics["candidate"]:
        return result
    gate = path / "bc/eval.json"
    models = {"old": base, "new": path / "bc/candidate.pt"}
    seed = random.Random(f"direct-generate:{budget['seed']}").randrange(2**63)
    if not gate.exists():
        if runner.backend == "verify":
            raise FileNotFoundError(gate)
        slates = {
            r: _propose(plan, budget, files_at(path / "inputs"), model, counts, seed)
            for r, model in models.items()
        }
        freeze(gate, {"seed": seed, "metrics": result["metrics"], "slates": slates})
    doc = read(gate)
    if doc["metrics"] != result["metrics"] or doc["seed"] != seed:
        raise ValueError("Drafter comparison does not match update")
    used = {row[-1] for group in draws.values() for row in group}
    used.update(
        row[-1] for row in read(path / "prepared/practice.json")["training_schedule"]
    )
    req, roles = comparison(plan, budget, doc["slates"], used)
    return (
        result
        | {"evaluation": digest(gate)}
        | verdict(req, runner.job(req), roles, plan["targets"], budget["alpha"])
    )

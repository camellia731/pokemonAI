"""Opt-in direct drafting rounds, using the existing immutable league store."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pokezero import cycle_decision as decision
from pokezero import cycle_schedule, direct_draft, direct_learning, direct_player
from pokezero import cycle_store as store
from pokezero import direct_selection as select
from pokezero.cycle_candidates import _check_roster
from pokezero.cycle_checks import (
    _binding,
    _check_receipts,
    _trial_path,
    _validate_panel,
    _verify_student,
    status,
)
from pokezero.cycle_runner import (
    Runner,
    digest,
    files_at,
    freeze,
    hashes,
    read,
    snapshot,
)
from pokezero.preview_grid import preview_grid
from pokezero.teams import parse_packed_team


def validate_budget(b):
    counts = {
        "proposals",
        "screen_pairs",
        "selection_pairs",
        "confirm_pairs",
        "player_pairs",
        "payoff_pairs",
        "posterior_draws",
        "practice_repeats",
        "buffer_rounds",
        "epochs",
        "batch_size",
        "bc_steps",
        "draft_pairs",
    }
    if (
        set(b) != counts | {"seed", "alpha", "bc_lr"}
        or any(type(b[k]) is not int or b[k] <= 0 for k in counts)
        or type(b["seed"]) is not int
        or not 0 <= b["seed"] < 2**63
        or b["batch_size"] < 4
        or not 0 < b["alpha"] < 1
        or not 0 < b["bc_lr"] < 1
    ):
        raise ValueError("Invalid direct drafting budget")


def _index(path):
    files = [path / "draws.json"]
    for folder in ("inputs", "prepared"):
        files.extend(p for p in (path / folder).iterdir() if p.is_file())
    if (path / "prior.json").exists():
        files.append(path / "prior.json")
    return {p.relative_to(path).as_posix(): digest(p) for p in sorted(files)}


def _parents(root, trial):
    paths = []
    for name, sha in trial["parents"]:
        path = _trial_path(root, name)
        if (
            digest(path / "report.json") != sha
            or read(path / "applied.json")["report"] != sha
        ):
            raise ValueError("Earlier direct report changed")
        paths.append(path)
    return paths


def _lineage(root, version, *, inspect_only=False):
    # Follow the active publication, not directory names or unfinished attempts.
    revision = store._revision(root, version)
    # A rollback installs the previous snapshot under a fresh version ID.
    while not revision["evidence"] and revision["previous"]:
        version = store._revision(root, revision["previous"])["undo"]
        revision = store._revision(root, version)
    sha = revision["evidence"]
    if not sha:
        return []
    for applied in (root / "runs").glob("*/applied.json"):
        receipt = read(applied)
        if receipt["id"] != version:
            continue
        prev = applied.parent
        report = read(prev / "report.json")
        if (
            digest(prev / "report.json") != sha
            or receipt["report"] != sha
            or digest(prev / "trial.json") != report["trial"]
        ):
            raise ValueError("Active generation has changed")
        trial = read(prev / "trial.json")
        if "parents" in trial and (prev / "prepared/records.json").exists():
            return trial["parents"] + [[prev.name, sha]]
        if inspect_only and "parents" not in trial and "drafter_file" not in report:
            return None  # Historical snapshot. No direct training lineage.
    raise ValueError(
        "Unrecognized publication. Use a dedicated direct store or finish apply."
    )


def _rosters(panel):
    return {tuple(sorted(m.species for m in parse_packed_team(t))) for t in panel}


def _training_history(previous, revision):
    """Keep the parent roster and checkpoints, isolate incompatible Search labels."""
    return [
        p for p in previous if read(p / "trial.json").get("search_revision") == revision
    ]


def initialize(
    root,
    path,
    files,
    drafter,
    budget,
    *,
    source=None,
    panel=None,
    prior=None,
    panel_builder=None,
):
    """Commit all choices before requesting a Search game."""
    validate_budget(budget)
    if (path / "trial.json").exists():
        raise FileExistsError("Already prepared. Use resume.")
    if not (root / "active.json").exists():
        if (
            not source
            or not files.get("player")
            or source.get("hashes") != hashes(files)
        ):
            raise ValueError("A new store needs its source league and matching model")
        store.connect(root, files, source["history"], source["p"])
    version, player, league = store.current(root)
    if source and any(source[k] != league[k] for k in league):
        raise ValueError("Source differs from active snapshot")
    if files.get("player") and digest(files["player"]) != digest(player):
        raise ValueError("Use the active pilot")
    files = {**files, "player": player}
    if hashes(files) != league["hashes"]:
        raise ValueError("Format or embeddings changed")
    parents = _lineage(root, version)
    previous = _parents(root, {"parents": parents})
    if previous:
        prev = previous[-1]
        report = read(prev / "report.json")
        counts = report["counts"]
        old = prev / report["drafter_file"]
        if digest(old) != report["drafter"] or (
            drafter and digest(drafter) != report["drafter"]
        ):
            raise ValueError("Wrong active drafter")
        drafter = old
        if not prior and report["payoffs"]:
            prior = prev / "payoffs.json"
            if digest(prior) != report["payoffs"]:
                raise ValueError("Changed payoff cache")
    else:
        counts = {}
    if not drafter:
        raise ValueError("Provide the starting drafter")
    panel = panel or []
    ready = (
        1
        + len(
            direct_player._previous(
                _training_history(previous, cycle_schedule.SEARCH_REVISION),
                league["hashes"],
                budget["buffer_rounds"],
                budget["seed"],
            )
        )
        >= budget["buffer_rounds"]
    )
    if ready and not panel and not panel_builder:
        raise ValueError("Provide a fresh player panel for the distillation round")
    inputs = path / "inputs"
    for k, dst in files_at(inputs).items():
        snapshot(dst, files[k])
    snapshot(inputs / "drafter.pt", drafter)
    freeze(inputs / "budget.json", budget)
    if prior:
        prior_data = read(prior)
        cycle_schedule.reuse(
            prior_data,
            league,
            {f"league{i}": t for i, t in enumerate(league["history"])},
            league["hashes"],
            budget["payoff_pairs"],
        )
        if prior_data.get("search_revision") == cycle_schedule.SEARCH_REVISION:
            snapshot(path / "prior.json", prior)
    folder = path / "prepared"
    if folder.exists():
        raise FileExistsError("Use a fresh trial name")
    pool, origins, records = direct_draft.generate(
        league["history"],
        files_at(inputs),
        inputs / "drafter.pt",
        seed=budget["seed"],
        proposals=budget["proposals"],
        counts=counts,
    )
    _check_roster(league["history"] + pool)
    plan = league | {
        "pool": pool,
        "origins": origins,
        "counts": counts,
        "targets": {f"league{i}": t for i, t in enumerate(league["history"])},
    }
    if ready and not panel:
        panel = panel_builder(root, budget["seed"], plan=plan, fmt=files["format_json"])
    if panel:
        _validate_panel(panel, plan, files["format_json"])
        for p in previous:
            _validate_panel(panel, read(p / "prepared/plan.json"), files["format_json"])
    freeze(inputs / "panel.json", panel)
    v = preview_grid(plan, **files_at(inputs), device="cpu")[
        :, len(league["history"]) :
    ]
    plan["picks"] = select.nominate(v, origins)
    plan["contests"] = select.contests(plan, budget["seed"])
    draws = select.schedule(plan, budget, panel)
    practice = direct_player.manifest(plan, budget)
    if {s for _, _, s in practice["training_schedule"]}.intersection(
        row[-1] for matches in draws.values() for row in matches
    ):
        raise ValueError("Practice and trial seeds overlap")
    with TemporaryDirectory(dir=path) as tmp:
        stage = Path(tmp) / "prepared"
        freeze(stage / "plan.json", plan)
        freeze(stage / "screen.json", select.screen(plan, draws))
        freeze(stage / "practice.json", practice)
        freeze(
            stage / "records.json",
            {
                a: direct_draft.serialize_record(records[int(a[1:])])
                for a in select.entrants(plan)
            },
        )
        np.save(stage / "values.npy", v, allow_pickle=False)
        freeze(path / "draws.json", draws)
        with store._lock(root):
            for other in (root / "runs").glob("*/trial.json"):
                old = other.parent / "inputs"
                if budget["seed"] == read(old / "budget.json")["seed"] or _rosters(
                    panel
                ) & _rosters(read(old / "panel.json")):
                    raise ValueError("Reused round seed or holdout six")
            stage.rename(folder)
            freeze(
                path / "trial.json",
                {
                    "base": version,
                    "parents": parents,
                    "inputs": _index(path),
                    "search_revision": cycle_schedule.SEARCH_REVISION,
                },
            )
    return plan


def _open(root, path):
    trial = read(path / "trial.json")
    if trial["inputs"] != _index(path):
        raise ValueError("The committed trial has changed")
    plan = read(path / "prepared/plan.json")
    panel = read(path / "inputs/panel.json")
    budget = read(path / "inputs/budget.json")
    values = np.load(path / "prepared/values.npy", allow_pickle=False)
    draws = select.schedule(plan, budget, panel)
    if (
        draws != read(path / "draws.json")
        or (
            "contests" in plan
            and plan["contests"] != select.contests(plan, budget["seed"])
        )
        or plan["picks"] != select.nominate(values, plan["origins"])
        or select.screen(plan, draws) != read(path / "prepared/screen.json")
        or direct_player.manifest(plan, budget) != read(path / "prepared/practice.json")
    ):
        raise ValueError("Prepared inputs disagree")
    history = _training_history(_parents(root, trial), trial.get("search_revision"))
    return plan, budget, draws, panel, history


def evaluate(runner, plan, budget, draws, until):
    req = select.screen(plan, draws)
    rows = runner.job(req)
    first = select.stats(plan, req, rows)
    freeze(
        runner.path / "screen.json",
        {"breadth": select.breadth(plan, req, rows), "teams": first},
    )
    if until == "screen":
        return None
    fixed, req, rows = select.choose(plan, draws, runner)
    common = select.stats(plan, req, rows)
    freeze(
        runner.path / "selection.json",
        {"breadth": select.breadth(plan, req, rows), "teams": common},
    )
    freeze(runner.path / "finalist.json", fixed)
    freeze(runner.path / "teachers.json", select.teachers(first, common))
    outcome = select.confirm(plan, draws, runner, fixed, budget["alpha"])
    freeze(runner.path / "team.json", outcome)
    return outcome


def _pilot(runner, plan, budget, draws, panel, previous):
    student = direct_player.practice(runner, plan, budget, previous)
    if student is None:
        return {"promote": False, "reason": "collecting"}, None
    _verify_student(runner.path, files_at(runner.path / "inputs"))
    req = cycle_schedule.spec(
        "player",
        plan["hashes"],
        {f"test{i}": t for i, t in enumerate(panel)},
        draws["player"],
    )
    req["challenger"] = digest(student)
    rows = runner.job(req, challenger=student)
    verdict = decision.player_decision(req, rows, alpha=budget["alpha"])
    return verdict, student


def finish(runner, plan, budget, draws, team, player, student, bc, counts):
    path = runner.path
    files = files_at(path / "inputs")
    if student:
        _binding(runner)
    else:
        _check_receipts(runner)
    targets = plan["targets"].copy()
    joint = None
    p, retained = plan["p"], 0
    if team["promote"] or player["promote"]:
        if player["promote"]:
            files["player"] = student
        updated = path / "refresh"
        for k, dst in files_at(updated).items():
            snapshot(dst, files[k])
        if team["promote"] and player["promote"]:
            joint = select.confirm(
                plan,
                draws,
                runner,
                team,
                budget["alpha"],
                phase="joint",
                hashes=hashes(files),
                source=updated,
            )
        if team["promote"] and (joint is None or joint["promote"]):
            targets[team["incumbent"]] = select.entrants(plan)[team["candidate"]]
        p, retained = cycle_schedule.refresh(
            runner, plan, targets, hashes(files), updated, budget
        )
    elif (path / "prior.json").exists():
        snapshot(path / "payoffs.json", path / "prior.json")
        retained = len(
            cycle_schedule.reuse(
                read(path / "prior.json"),
                plan,
                targets,
                plan["hashes"],
                budget["payoff_pairs"],
                revision=runner.search_revision,
            )
        )
    elif (path / "payoffs.json").exists():
        raise ValueError("Unexpected payoff table")
    freeze(
        path / "next.json",
        {"history": list(targets.values()), "p": p, "hashes": hashes(files)},
    )
    drafter = "bc/candidate.pt" if bc["promote"] else "inputs/drafter.pt"
    games = {
        phase: len(read(path / "prepared/practice.json")["training_schedule"])
        if phase == "train"
        else 2 * len(read(path / "jobs" / phase / "request.json")["cards"])
        for phase in runner.receipts
    }
    report = {
        "base": read(path / "trial.json")["base"],
        "trial": digest(path / "trial.json"),
        "receipts": runner.receipts,
        "team": team,
        "player": player,
        "joint": joint,
        "replaced_team": targets != plan["targets"],
        "cached_cards": retained,
        "payoffs": digest(path / "payoffs.json")
        if (path / "payoffs.json").exists()
        else None,
        "games": games,
        "next": digest(path / "next.json"),
        "counts": dict(counts),
        "teachers": digest(path / "teachers.json"),
        "bc": bc,
        "drafter_file": drafter,
        "drafter": digest(path / drafter),
    }
    freeze(path / "report.json", report)
    return files, report


def run(root, path, *, backend, workers, until="full", publish=False):
    """Partial trials are read-only with respect to the league. Apply always rechecks all evidence."""
    frozen = read(path / "trial.json")
    if workers < 1 or until not in ("screen", "confirm", "full"):
        raise ValueError("Invalid execution budget")
    if publish and (
        backend != "verify" or until != "full" or not (path / "report.json").exists()
    ):
        raise ValueError("Complete the trial before applying")
    if backend != "verify" and store.current(root)[0] != frozen["base"]:
        raise ValueError("Active league has changed")
    plan, b, draws, panel, previous = _open(root, path)
    runner = Runner(path, backend, workers)
    team = evaluate(runner, plan, b, draws, until)
    if until != "full":
        return team or read(path / "screen.json")["breadth"]
    counts = Counter(plan["counts"])
    counts.update(plan["origins"][i]["species"] for i in plan["picks"]["explore"])
    player, student = _pilot(runner, plan, b, draws, panel, previous)
    freeze(path / "player.json", player)
    bc = direct_learning.update(runner, plan, b, previous, counts, draws)
    files, report = finish(runner, plan, b, draws, team, player, student, bc, counts)
    if _index(path) != frozen["inputs"] or read(path / "trial.json") != frozen:
        raise ValueError("Trial changed during execution")
    if publish:
        _check_receipts(runner)
        league = read(path / "next.json")
        if (
            digest(path / "next.json") != report["next"]
            or hashes(files) != league["hashes"]
            or read(path / "report.json") != report
            or digest(path / report["drafter_file"]) != report["drafter"]
            or digest(path / "bc/metrics.json") != bc["metrics"]
            or digest(path / "teachers.json") != report["teachers"]
        ):
            raise ValueError("Changed publication")
        # Even a held league advances the exploration and practice history.
        sha = digest(path / "report.json")
        version = store.publish(
            root,
            expected=frozen["base"],
            files=files,
            history=league["history"],
            p=league["p"],
            evidence=sha,
        )
        freeze(path / "applied.json", {"id": version, "report": sha})
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("rollback").add_argument("--expected", required=True)
    for op in ("prepare", "start", "resume", "verify", "apply"):
        parser = commands.add_parser(op)
        parser.add_argument("--name", required=True)
        if op in ("prepare", "start"):
            for arg in (
                "source",
                "drafter",
                "player",
                "panel",
                "budget",
                "embeddings",
                "format-json",
                "payoff-cache",
            ):
                parser.add_argument(
                    "--" + arg,
                    type=Path,
                    required=arg in ("budget", "embeddings", "format-json"),
                )
            parser.add_argument("--auto-panel", action="store_true")
        if op in ("start", "resume", "verify"):
            parser.add_argument(
                "--until", choices=("screen", "confirm", "full"), default="full"
            )
        if op in ("start", "resume"):
            parser.add_argument(
                "--backend", choices=("cpu", "cuda", "modal"), required=True
            )
            parser.add_argument("--workers", type=int, required=True)
    args = cli.parse_args(argv)
    root = args.store.resolve()
    if args.command == "rollback":
        _lineage(root, store.current(root)[0])
        store.rollback(root, expected=args.expected)
    if args.command in ("status", "rollback"):
        info = status(root)
        paths = _lineage(root, info["id"], inspect_only=True)
        if paths is None:
            info["legacy_read_only"] = True
        elif paths:
            parent = _trial_path(root, paths[-1][0])
            info["drafter"] = str(parent / read(parent / "report.json")["drafter_file"])
        print(json.dumps(info, indent=2))
        return
    path = _trial_path(root, args.name)
    if args.command in ("prepare", "start"):
        path.mkdir(parents=True, exist_ok=True)
    with store._lock(path):
        if args.command in ("prepare", "start"):
            builder = None
            if args.auto_panel:
                if args.panel:
                    cli.error("Use either --auto-panel or --panel")
                from experiments.cycle_live.direct_panel import build

                builder = build
            plan = initialize(
                root,
                path,
                {
                    "player": args.player,
                    "format_json": args.format_json,
                    "embeddings": args.embeddings,
                },
                args.drafter,
                read(args.budget),
                source=read(args.source) if args.source else None,
                prior=args.payoff_cache,
                panel=read(args.panel) if args.panel else None,
                panel_builder=builder,
            )
            if args.command == "prepare":
                print(
                    json.dumps(
                        {
                            "pool": len(plan["pool"]),
                            "entrants": len(select.entrants(plan)),
                        }
                    )
                )
                return
        result = run(
            root,
            path,
            backend=getattr(args, "backend", "verify"),
            workers=getattr(args, "workers", 1),
            until=getattr(args, "until", "full"),
            publish=args.command == "apply",
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

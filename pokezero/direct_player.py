"""Practice against the active league and distill a compatible window of Search traces."""

import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pokezero.cycle_candidates import _check_roster, _index
from pokezero.cycle_runner import Runner, digest, files_at, freeze, hashes, read
from pokezero.scheduled_player import collect, fit
from pokezero.search_distill import SearchDistillBuffer
from pokezero.teams import parse_packed_team, to_id


def _public(team):
    return tuple(sorted(to_id(m.species) for m in parse_packed_team(team)))


def manifest(plan: dict, budget: dict) -> dict:
    """Give each nominee both seats. Avoid public mirrors and rotate repeated opponents."""
    seed, repeats = budget["seed"], budget["practice_repeats"]
    if not _index(seed, 2**63) or not _index(repeats, 2**31) or not repeats:
        raise ValueError("Invalid practice budget")
    league, pool = plan["history"], plan["pool"]
    _check_roster(league)
    public = list(map(_public, league))
    nominees, anchors = [], {}
    for arm in ("exploit", "explore"):
        picks = plan["picks"][arm]
        if len(picks) != len(league) or not all(_index(i, len(pool)) for i in picks):
            raise ValueError("Need one nominee per incumbent for each arm")
        for target, i in enumerate(picks):
            team = pool[i]
            nominees.append((target, team))
            if arm == "explore":
                slots = plan["origins"][i]["slots"]
                if (
                    len(slots) != 3
                    or not all(_index(s, 6) for s in slots)
                    or len(set(slots)) != 3
                ):
                    raise ValueError("Expected three distinct exploration slots")
                anchors[team] = list(map(int, slots))
    _check_roster(league + [team for _, team in nominees])
    rng = random.Random(f"direct-practice:{seed}")
    seeds = iter(rng.sample(range(1_500_000_000, 2**31), repeats * len(nominees)))
    coverage, load = Counter(), Counter()
    games = []
    for _ in range(repeats):
        for target, team in nominees:
            roster = _public(team)
            options = [j for j, foe in enumerate(public) if foe != roster]
            if not options:
                raise ValueError("No incumbent with a different public roster")
            j = min(
                options,
                key=lambda k: (coverage[team, public[k]], k != target, load[k], k),
            )
            coverage[team, public[j]] += 1
            load[j] += 1
            s = next(seeds)
            games.extend(([team, league[j], s], [league[j], team, s]))
    return {"seed": seed, "training_schedule": games, "preview_anchors": anchors}


def _previous(paths, inputs, rounds, seed):
    """Never use a student, evaluation or an earlier merged window as a training buffer."""
    replay, seeds = [], {seed}
    for path in reversed(paths):
        if len(replay) == rounds - 1:
            break
        job = path / "jobs/train"
        request = read(job / "request.json")
        result = job / "result"
        receipt = read(result / "receipt.json")
        if receipt["inputs"]["request.json"] != digest(job / "request.json") or read(
            path / "report.json"
        )["receipts"]["train"] != digest(result / "receipt.json"):
            raise ValueError("Changed prior practice evidence")
        if "buffer_rounds" not in request or request["hashes"] != inputs:
            break
        buf = result / "buffer.npz"
        if (
            request["seed"] in seeds
            or receipt["outputs"]["buffer.npz"] != digest(buf)
            or receipt["outputs"]["metrics.json"] != digest(result / "metrics.json")
        ):
            raise ValueError("Repeated or changed practice window source")
        replay.append(buf)
        seeds.add(request["seed"])
    return replay[::-1]


def practice(
    runner: Runner, plan: dict, budget: dict, previous: list[Path]
) -> Path | None:
    """Collect the current round, returning a challenger only when the window is full."""
    rounds = budget["buffer_rounds"]
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Expected a positive practice window")
    data = manifest(plan, budget)
    path = runner.path / "prepared/practice.json"
    freeze(path, data)
    inputs = hashes(files_at(runner.path / "inputs"))
    if "hashes" in plan and any(plan["hashes"][k] != v for k, v in inputs.items()):
        raise ValueError("Practice does not match frozen inputs")
    replay = _previous(previous, inputs, rounds, budget["seed"])
    request = {
        "phase": "train",
        "manifest": digest(path),
        "hashes": inputs,
        "replay": [digest(p) for p in replay],
        "replay_steps": [
            read(p.parent / "metrics.json")["collect"]["total_steps"] for p in replay
        ],
        **{k: budget[k] for k in ("seed", "epochs", "batch_size", "buffer_rounds")},
    }
    dest = runner.job(request, practice=path, replay=replay)
    metrics = read(dest / "metrics.json")
    _check_collection(data, metrics["collect"])
    window = metrics["buffer"]
    if (
        window["rounds"] != 1 + len(replay)
        or window["required"] != rounds
        or window["steps"] != metrics["collect"]["total_steps"]
        or window["total_steps"] != window["steps"] + sum(request["replay_steps"])
        or window["replay"] != request["replay"]
    ):
        raise ValueError("Incorrect practice window")
    if len(replay) + 1 < rounds:
        return None
    info = metrics["fit"]
    if (
        len(info["epochs"]) != budget["epochs"]
        or any(e["early_stopped_kl"] for e in info["epochs"])
        or info["examples_per_epoch"] != window["total_steps"]
        or info["buffer"] != window
    ):
        raise ValueError("Distillation did not complete the requested window")
    return dest / "candidate.pt"


def _check_collection(data, stats):
    games = data["training_schedule"]
    n = len(games)
    if (
        not n
        or stats["games"] != n
        or stats["intact_games"] != n
        or stats["both_search_games"] != n
        or stats["augmented_teams"]
        or stats["preview_searched"] != 2 * n
        or stats["searched_steps"] <= 2 * n
    ):
        raise ValueError("Incomplete practice Search")
    for (a, b, s), row in zip(games, stats["scheduled_results"], strict=True):
        if s != row["seed"]:
            raise ValueError("Unexpected practice seed")
        for side, team in (("p1", a), ("p2", b)):
            if (
                team in data["preview_anchors"]
                and type(row.get(side + "_anchor_added")) is not bool
            ):
                raise ValueError("Missing anchor trace")


def stage_window(files, job, manifest_path, out, *, device, workers):
    """Persist only fresh trajectories, even when fitting on several rounds."""
    if out.exists():
        raise FileExistsError(out)
    data = read(manifest_path)
    count = len(job["replay"]) + 1
    if (
        not 1 <= count <= job["buffer_rounds"]
        or len(job["replay_steps"]) != count - 1
        or data["seed"] != job["seed"]
        or digest(manifest_path) != job["manifest"]
        or hashes(files) != job["hashes"]
    ):
        raise ValueError("Unexpected practice inputs")
    ready = count == job["buffer_rounds"]
    replay = []
    if ready:
        for i, sha in enumerate(job["replay"]):
            path = out.parent / f"replay-{i}.npz"
            if digest(path) != sha:
                raise ValueError("Changed replay buffer")
            replay.append(SearchDistillBuffer.load_npz_dict(path))
            if len(replay[-1]["used_search"]) != job["replay_steps"][i]:
                raise ValueError("Replay step count disagrees with collection")
    buf, stats = collect(
        files,
        data["training_schedule"],
        seed=job["seed"],
        device=device,
        workers=workers,
        preview_anchors=data["preview_anchors"],
    )
    _check_collection(data, stats)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)
        fresh = buf.to_numpy_dict()
        np.savez_compressed(dest / "buffer.npz", **fresh)
        window = {
            "rounds": count,
            "required": job["buffer_rounds"],
            "steps": buf.size,
            "total_steps": buf.size + sum(job["replay_steps"]),
            "replay": job["replay"],
        }
        info = None
        if ready:
            merged = SearchDistillBuffer.from_numpy_dicts([*replay, fresh])
            info = fit(
                files,
                merged,
                dest / "candidate.pt",
                seed=job["seed"],
                device=device,
                examples=merged.size,
                epochs=job["epochs"],
                batch_size=job["batch_size"],
                metadata={"manifest": job["manifest"], "buffer": window},
            )
        if hashes(files) != job["hashes"] or digest(manifest_path) != job["manifest"]:
            raise ValueError("Practice inputs changed during collection")
        (dest / "metrics.json").write_text(
            json.dumps(
                {"collect": stats, "buffer": window, "fit": info}, allow_nan=False
            ),
            encoding="utf8",
        )
        dest.rename(out)

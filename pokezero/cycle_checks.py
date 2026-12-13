"""Validate holdouts, model weights and job receipts before league updates."""

import re

import torch

import ninjask
from pokezero import cycle_store as store
from pokezero.cycle_candidates import _check_roster, _legal, _sets
from pokezero.cycle_runner import digest, read
from pokezero.model import load_checkpoint
from pokezero.teams import FormatHelper


def _trial_path(root, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Choose an alphanumeric run name")
    path = root / "runs" / name
    if path.resolve().parent != root.resolve() / "runs":
        raise ValueError("Run must be under the store")
    return path


def _validate_panel(panel, plan, fmt):
    _check_roster(panel)
    if len(panel) % 2:
        raise ValueError("The player trial requires pairs of teams")
    dex = ninjask.Dex.load(str(fmt))
    helper = FormatHelper(read(fmt), dex=dex)

    def key(mons):
        return tuple(sorted(helper.base_species_key(m[0]) for m in mons))

    used, seen = set(), set()
    for t in plan["pool"] + plan["history"]:
        mons = _sets(t)
        used.update(mons)
        seen.add(key(mons))
    for team in panel:
        mons = _sets(team)
        species = key(mons)
        if (
            species in seen
            or not used.isdisjoint(mons)
            or not _legal(helper, team, mons)
        ):
            raise ValueError("Invalid or overlapping player holdout")
        seen.add(species)


def _verify_student(path, files):
    checkpoint = path / "jobs/train/result/candidate.pt"
    model, metadata = load_checkpoint(
        checkpoint, map_location="cpu", npz_path=files["embeddings"]
    )
    if metadata["extra"] != read(checkpoint.parent / "metrics.json")["fit"] or not all(
        torch.isfinite(t).all() for t in model.parameters()
    ):
        raise ValueError("Student checkpoint does not match the trial")


def _check_receipts(runner):
    path = runner.path
    for phase, receipt in runner.receipts.items():
        job = path / "jobs" / phase
        meta = read(job / "result/receipt.json")
        if (
            digest(job / "result/receipt.json") != receipt
            or digest(job / "request.json") != meta["inputs"]["request.json"]
        ):
            raise ValueError("Evidence changed during the round")
        for key, sha in meta["outputs"].items():
            if digest(job / "result" / key) != sha:
                raise ValueError("Job output changed during the round")


def _binding(runner):
    path = runner.path
    _check_receipts(runner)
    if not (
        digest(path / "jobs/train/result/candidate.pt")
        == read(path / "jobs/player/request.json")["challenger"]
        == digest(path / "jobs/player/challenger.pt")
    ):
        raise ValueError("Evaluated player differs from student")


def status(root):
    version, player, league = store.current(root)
    return {
        "id": version,
        "player": str(player.resolve()),
        "league": str(player.with_name("league.json").resolve()),
        "teams": len(league["history"]),
    }

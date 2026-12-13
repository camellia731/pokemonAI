"""Cross the two drafters with the two pilots on a common six-world test panel."""

from pathlib import Path
from random import Random

import numpy as np
import torch

from pokezero.cycle_decision import validate
from pokezero.cycle_matches import TURN_LIMIT, battle
from pokezero.cycle_runner import SEARCH_REVISION, files_at, freeze, hashes, read
from pokezero.direct_draft import load_drafter
from pokezero.selfplay_cup import draft
from pokezero.teams import parse_packed_team


def _teams(files, checkpoint, n, seed):
    index, model = load_drafter(files, checkpoint, "cpu")
    worlds = [list(index.legal_species)] * n
    return draft(model, index, index.helper.dex, worlds, 6, seed)[0]


def _schedule(teams, arms, start, inputs):
    """One pilot per batch. Reuse identical draws within that batch."""
    ids, cards, lookup = {}, {}, {}

    def key(team):
        return ids.setdefault(team, str(len(ids)))

    for arm, source in arms.items():
        lookup[arm] = []
        for i, (left, foe) in enumerate(zip(teams[source], teams["foe"], strict=True)):
            card = (key(left), key(foe), start + i)
            lookup[arm].append(cards.setdefault(card, len(cards)))
    return {
        "phase": "cross",
        "worlds": 6,
        "hashes": inputs,
        "cards": list(cards),
        "teams": {k: team for team, k in ids.items()},
    }, lookup


def summarize(plan, teams, records):
    """Bootstrap paired score differences over matchups, keeping both seats together."""
    cells, scores = {}, {}
    games = 0
    for pilot, arms in plan["arms"].items():
        spec, lookup = _schedule(teams, arms, plan["start"], plan["inputs"])
        rows = records[pilot]
        totals = np.asarray(validate(spec, rows)) / 2
        games += 2 * len(rows)
        for arm, idx in lookup.items():
            if len(idx) != plan["n"]:
                raise ValueError("Incomplete test panel")
            scores[arm] = totals[idx]
            points = [p for pos in idx for p in rows[pos]["scores"]]
            cells[arm] = {
                "wins": points.count(1.0),
                "losses": points.count(0.0),
                "draws": points.count(0.5),
                "timeouts": sum(not d for pos in idx for d in rows[pos]["completed"]),
                "points": float(scores[arm].mean()),
            }
    effects = {}
    samples = np.random.default_rng(0).integers(plan["n"], size=(5000, plan["n"]))
    for a, b in (
        ("joint", "old"),
        ("drafter", "old"),
        ("player", "old"),
        ("joint", "drafter"),
        ("joint", "player"),
        ("control", "old"),
        ("drafter", "control"),
        ("joint", "control"),
    ):
        if a in scores and b in scores:
            delta = scores[a] - scores[b]
            effects[f"{a}-{b}"] = {
                "mean": float(delta.mean()),
                "interval": np.quantile(
                    delta[samples].mean(1), [0.025, 0.975]
                ).tolist(),
            }
    distinct = {
        tag: len(
            {tuple(sorted(m.species for m in parse_packed_team(t))) for t in group}
        )
        for tag, group in teams.items()
    }
    return {
        "games": games,
        "cells": cells,
        "effects": effects,
        "distinct_sixes": distinct,
    }


def evaluate(
    inputs: Path,
    challenger: Path,
    out: Path,
    *,
    seed: int,
    n=64,
    device="cuda",
    workers=6,
    control: Path | None = None,
):
    """Score old/new drafters and pilots against the original pilot and fresh old teams.

    The optional Raw-trained control also uses the old pilot. Every arm receives
    identical team-generation randomness, opponent teams and paired game seeds.
    """
    if n < 1:
        raise ValueError("Expected at least one test pairing")
    torch.set_num_threads(1)
    files = files_at(inputs)
    drafters = {"old": inputs / "drafter.pt", "drafter": challenger / "drafter.pt"}
    pilots = {"old": files["player"], "player": challenger / "player.pt"}
    arms = {
        "old": {"old": "old", "drafter": "drafter"},
        "player": {"player": "old", "joint": "drafter"},
    }
    if control is not None:
        drafters["control"] = control / "drafter.pt"
        arms["old"]["control"] = "control"
    rng = Random(f"cross-{seed}")
    plan = {
        "seed": seed,
        "n": n,
        "arms": arms,
        "inputs": hashes(files),
        "drafters": hashes(drafters),
        "pilots": hashes(pilots),
        "draft_seed": rng.getrandbits(62),
        "foe_seed": rng.getrandbits(62),
        "start": rng.randrange(2**30, 2**31 - n),
        "search_revision": SEARCH_REVISION,
        "worlds": 6,
        "turn_limit": TURN_LIMIT,
    }
    freeze(out / "manifest.json", plan)
    teams = {
        tag: _teams(files, path, n, plan["draft_seed"])
        for tag, path in drafters.items()
    }
    teams["foe"] = _teams(files, drafters["old"], n, plan["foe_seed"])
    freeze(out / "teams.json", teams)
    results = {}
    for pilot, group in arms.items():
        spec, _ = _schedule(teams, group, plan["start"], plan["inputs"])
        results[pilot] = battle(
            files,
            spec,
            device=device,
            workers=workers,
            keep_team_with_model=True,
            challenger=pilots[pilot] if pilot == "player" else None,
        )
    summary = summarize(plan, teams, results)
    freeze(out / "scores.json", results)
    freeze(out / "summary.json", summary)
    return summary


def verify(out: Path):
    """Reconstruct the schedule and all comparisons offline from the saved evidence."""
    summary = summarize(
        read(out / "manifest.json"), read(out / "teams.json"), read(out / "scores.json")
    )
    if summary != read(out / "summary.json"):
        raise ValueError("Mismatched crossover summary")
    return summary

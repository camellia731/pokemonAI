"""Replay the exact Search schedule with a greedy player and optionally both recorded lineups."""

import argparse
from pathlib import Path

import numpy as np
import torch

import ninjask
from experiments.cycle_live.selfplay_report import interval
from pokezero.cup_match import summarize
from pokezero.cycle_decision import validate
from pokezero.cycle_matches import TURN_LIMIT
from pokezero.cycle_runner import digest, files_at, freeze, hashes, read
from pokezero.mini_cup import INPUT, engine
from pokezero.model import observe_batch, unpack_rich_obs
from pokezero.pilot_replay import play


def with_lineups(dex, pilot, cases, records):
    """Convert saved team-relative slots to the engine's legal command indices in each seat."""
    batch = ninjask.Batch(dex, len(cases))
    batch.reset_many(list(range(len(cases))), *map(list, zip(*cases)))
    obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
    if not obs["preview"].all() or obs["n"] != 2 * len(cases):
        raise ValueError("Missing preview")
    orders = [[None, None] for _ in cases]
    for row, (game, seat) in enumerate(obs["who"].tolist()):
        lo, hi = obs["offsets"][row : row + 2]
        card, leg = divmod(game, 2)
        team = seat if leg == 0 else 1 - seat
        slots = records[card]["brought"][team][leg]
        (index,) = np.flatnonzero((obs["action_meta"][lo:hi, 1:4] == slots).all(axis=1))
        orders[game][seat] = int(index)
    return [(*c, *ab) for c, ab in zip(cases, orders, strict=True)]


def replay(out):
    torch.set_num_threads(4)
    job = out / "jobs/cup"
    spec, saved = read(job / "request.json"), read(job / "result/scores.json")
    if saved["sha256"] != digest(job / "request.json") or spec["hashes"] != hashes(files_at(INPUT)):
        raise ValueError("Different schedule or pilot")
    validate(spec, saved["records"])
    picks = read(out / "picks.json")
    dex, pilot = engine(files_at(INPUT))
    cases = []
    for a, b, seed in spec["cards"]:
        left, right = spec["teams"][a], spec["teams"][b]
        cases.extend(((left, right, seed), (right, left, seed)))
    n = len(picks["after"]["teams"])
    reference = np.array([r["scores"] for r in saved["records"][:n]])
    fixed = with_lineups(dex, pilot, cases, saved["records"])
    for name, pairs in (("raw", cases), ("search_lineups_raw", fixed)):
        line = "".join(
            play(dex, pairs[i : i + 128], pilot, turn_limit=TURN_LIMIT)[0]
            for i in range(0, len(pairs), 128)
        )
        scores = np.array([{"W": 1.0, "L": 0.0, "D": 0.5, "X": 0.5}[s] for s in line]).reshape(
            -1, 2
        )
        result = summarize(picks, [{"scores": s.tolist()} for s in scores])
        delta = reference - scores[:n]
        result["same_card_change_with_search"] = interval(delta.mean(1))
        result["switches"] = {
            "improved": int((delta > 0).sum()),
            "worse": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum()),
        }
        freeze(
            out / (name + ".json"),
            {"input": saved["sha256"], "limit": TURN_LIMIT, "results": line, "summary": result},
        )
        print(name, result["direct_after"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    replay(cli.parse_args().out)

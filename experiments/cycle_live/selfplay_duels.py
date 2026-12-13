"""Pair generation-specific teams and pilots in fresh six-world tournaments."""

import json
import sys
from pathlib import Path
from random import Random

import numpy as np
import torch

from pokezero.cycle_decision import validate
from pokezero.cycle_matches import TURN_LIMIT, battle
from pokezero.cycle_runner import SEARCH_REVISION, files_at, freeze, hashes
from pokezero.direct_draft import load_drafter
from pokezero.selfplay_cup import draft
from pokezero.selfplay_eval import _schedule
from pokezero.teams import parse_packed_team

FIVE = frozenset({"garchomp", "golisopod", "basculegion", "archaludon", "goodrahisui"})


def fixtures(config):
    """Each later generation faces every previous even one once, with both seats."""
    for g in config["duels"]:
        for h in range(0, g, 2):
            yield f"{g}-{h}", g, h, "open"
    if config["without_five"]:
        g = max(config["duels"])
        yield f"{g}-0-limited", g, 0, "limited"


def schedule(plan, teams, g, h, pool):
    left, right = teams[pool][str(g)], teams[pool][str(h)]
    if len(left) != plan["n"] or len(right) != plan["n"]:
        raise ValueError("Wrong number of team draws")
    for team in left + right:
        forms = [mon.species for mon in parse_packed_team(team)]
        if len(forms) != 6 or (pool == "limited" and FIVE.intersection(forms)):
            raise ValueError("Invalid team or excluded form")
    # Pair by draw index, holding game seeds fixed across matchups and pools.
    files = plan["inputs"] | {"player": plan["pilots"][str(h)]}
    spec, _ = _schedule(
        {"left": left, "foe": right}, {"A": "left"}, plan["start"], files
    )
    return spec


def summarize(plan, teams, records):
    cells = {}
    idx = np.random.default_rng(0).integers(plan["n"], size=(5000, plan["n"]))
    for name, g, h, pool in fixtures(plan):
        rows = records[name]
        points = np.asarray(validate(schedule(plan, teams, g, h, pool), rows)) / 2
        legs = [p for row in rows for p in row["scores"]]
        cells[name] = {
            "points": float(points.mean()),
            "interval": np.quantile(points[idx].mean(1), [0.025, 0.975]).tolist(),
            "wins": legs.count(1.0),
            "losses": legs.count(0.0),
            "draws": legs.count(0.5),
            "timeouts": sum(not ok for row in rows for ok in row["completed"]),
        }
    if records.keys() != cells.keys():
        raise ValueError("Unexpected tournament results")
    return cells


def evaluate(root, config, device="cuda"):
    torch.set_num_threads(1)
    files = files_at(root)
    pools = {"open": set(range(0, max(config["duels"]) + 1, 2))}
    if config["without_five"]:
        pools["limited"] = {0, max(config["duels"])}
    checkpoints = {g: root / f"g{g}" if g else root for g in pools["open"]}
    seed, n = config["seed"], config["n"]
    seeds = {str(g): Random(f"teams-{seed}-{g}").getrandbits(62) for g in checkpoints}
    plan = {
        "duels": config["duels"],
        "without_five": config["without_five"],
        "excluded": sorted(FIVE) if config["without_five"] else [],
        "worlds": 6,
        "turn_limit": TURN_LIMIT,
        "search_revision": SEARCH_REVISION,
        "seed": seed,
        "n": n,
        "draft_seeds": seeds,
        "start": Random(f"games-{seed}").randrange(2**30, 2**31 - n),
        "inputs": hashes(files),
        "drafters": hashes({str(g): d / "drafter.pt" for g, d in checkpoints.items()}),
        "pilots": hashes({str(g): d / "player.pt" for g, d in checkpoints.items()}),
    }
    teams = {pool: {} for pool in pools}
    for g, folder in checkpoints.items():
        index, model = load_drafter(files, folder / "drafter.pt", "cpu")
        for pool, members in pools.items():
            if g not in members:
                continue
            banned = FIVE if pool == "limited" else set()
            available = [s for s in index.legal_species if s not in banned]
            if len(available) != len(index.legal_species) - len(banned):
                raise ValueError("Missing diagnostic forms in the input catalog")
            teams[pool][str(g)] = draft(
                model, index, index.helper.dex, [available] * n, 6, seeds[str(g)]
            )[0]
    rows = {}
    for name, g, h, pool in fixtures(plan):
        print("duel", name, flush=True)
        rows[name] = battle(
            files | {"player": checkpoints[h] / "player.pt"},
            schedule(plan, teams, g, h, pool),
            device=device,
            workers=config["workers"],
            challenger=checkpoints[g] / "player.pt",
            keep_team_with_model=True,
        )
    out = root / "out"
    freeze(out / "manifest.json", plan)
    freeze(out / "teams.json", teams)
    freeze(out / "scores.json", rows)
    freeze(out / "summary.json", summarize(plan, teams, rows))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), json.loads(sys.argv[2]))

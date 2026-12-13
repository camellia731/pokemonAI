"""Freeze fresh, disjoint Gen-8 rosters and collect normal 6-pick-3 practice prefixes."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

import ninjask
from pokezero.cycle_runner import files_at, freeze, hashes, read
from pokezero.direct_draft import load_drafter
from pokezero.mini_cup import INPUT
from pokezero.model import load_checkpoint, observe_batch, unpack_rich_obs
from pokezero.pilot_replay import Pilot
from pokezero.selfplay_cup import draft

GEN = Path("artifacts/duo_cup/mixed1/step-0128")
FILES = {**files_at(INPUT), "player": GEN / "player.pt", "drafter": GEN / "drafter.pt"}
SIDES = ("p1", "p2")


def pilot():
    net, _ = load_checkpoint(
        FILES["player"], map_location="cpu", npz_path=FILES["embeddings"]
    )
    return Pilot(net)


def fingerprint(b):
    return hashlib.blake2s(b.projection().encode(), digest_size=12).hexdigest()


def active(b, side):
    return json.loads(b.request(side))["side"]["pokemon"][0]["ident"].split(": ", 1)[1]


def practice(dex, model, team, foes, seed):
    """Freeze free Raw prefixes. Sample two fresh replies *before* executing either side."""
    rng = Random(seed)
    n = len(foes)
    batch = ninjask.Batch(dex, n)
    batch.turn_limit = 120
    games = [
        {"foe": f, "seed": rng.randrange(2**31), "history": [], "states": []}
        for f in foes
    ]
    batch.reset_many(list(range(n)), [team] * n, foes, [g["seed"] for g in games])
    denied = {}
    interrupted = set()
    while not all(batch.dones()):
        obs = unpack_rich_obs(observe_batch(batch, True, model.v), model.v)
        logits, values = model.forward(obs)
        picks, boards, commands, weights = {}, {}, {}, {}
        for i, (g, seat) in enumerate(obs["who"].tolist()):
            if g not in boards:
                boards[g] = batch.battle(g)
                commands[g] = ["", ""]
            a, z = obs["offsets"][i : i + 2]
            scores = logits[a:z]
            for j in denied.get((g, seat), ()):
                if j < len(scores):
                    scores[j] = -np.inf
            if not np.isfinite(scores).any():
                raise ValueError("No playable action")
            choices = boards[g].legal_choices(SIDES[seat])
            if len(choices) != len(scores):
                raise ValueError("Action order mismatch")
            j = int(scores.argmax())
            picks[g, seat] = j
            commands[g][seat] = choices[j]
            weights[g, seat] = choices, np.exp(scores - scores[j]), float(values[i])

        for g, b in boards.items():
            if g in interrupted or not b.turn or not all(commands[g]):
                continue
            moves, _, v = weights[g, 0]
            if not (-0.6 <= v <= 0.4 and any(c.startswith("move ") for c in moves)):
                continue
            replies, w, _ = weights[g, 1]
            games[g]["states"].append(
                {
                    "at": len(games[g]["history"]),
                    "actor": active(b, "p1"),
                    "target": active(b, "p2"),
                    "board": fingerprint(b),
                    "turn": b.turn,
                    "v": v,
                    "samples": [
                        [r, rng.getrandbits(48)] for r in rng.choices(replies, w, k=2)
                    ],
                }
            )
        flags = batch.step(list(picks.values()))
        for (g, seat), flag in zip(picks, flags, strict=True):
            if flag & 1:
                denied.setdefault((g, seat), set()).add(picks[g, seat])
                interrupted.add(
                    g
                )  # Later prefixes would need to replay a private refusal.
            else:
                denied.pop((g, seat), None)
        for g, pair in commands.items():
            if g not in interrupted:
                games[g]["history"].append(pair)
    for g, row in enumerate(games):
        row.update(interrupted=g in interrupted, winner=batch.winner(g))
    return games


def collect(out, n=48, seed=42, games=24, checks=4):
    torch.set_num_threads(2)
    index, drafter = load_drafter(FILES, FILES["drafter"], "cpu")
    dex = index.helper.dex

    def generate(count, s):
        return draft(drafter, index, dex, [list(index.legal_species)] * count, 6, s)[0]

    originals = generate(n, seed)
    training = generate(games, seed + 10000)
    held = generate(n * checks, seed + 20000)
    if len(set(originals + training + held)) != n + games + len(held):
        raise ValueError("Duplicate rosters")
    rng = Random(seed + 30000)
    seeds = rng.sample(range(2**31), n * (2 * checks + 1))
    plan = {
        "hashes": hashes(FILES),
        "seed": seed,
        "n": n,
        "games": games,
        "checks": checks,
        "original": originals,
        "training": training,
        "held": held,
        "direct_seeds": seeds[: n * checks],
        "test_seeds": seeds[n * checks : -n],
        "practice_seeds": seeds[-n:],
    }
    freeze(out / "plan.json", plan)
    model = pilot()
    for i, team in enumerate(originals):
        path = out / "practice" / f"{i:03d}.json"
        if path.exists():
            continue
        rows = practice(dex, model, team, training, plan["practice_seeds"][i])
        freeze(path, rows)
        print(i, sum(len(g["states"]) for g in rows), "decisions", flush=True)
    train_seeds = {
        g["seed"] for f in (out / "practice").glob("*.json") for g in read(f)
    }
    if train_seeds.intersection(plan["direct_seeds"] + plan["test_seeds"]):
        raise ValueError("Seed reused for grading")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--n", type=int, default=48)
    cli.add_argument("--seed", type=int, default=42)
    collect(**vars(cli.parse_args()))

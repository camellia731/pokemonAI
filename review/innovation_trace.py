"""Replay the selected E17 arm from innovation_ablation with event logs."""

import json
import os
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["RAYON_NUM_THREADS"] = "2"

import numpy as np

import ninjask
from review import preview_reply_probe as game

SOURCE = Path("review/innovation_ablation.json")
OUT = Path("review/innovation_trace.json")


def simulate(cases):
    # Match the original 128-game batch, ordering, and invalid-move fallback.
    batch = ninjask.Batch(game.pp.DECK, len(cases))
    batch.turn_limit = 120
    batch.reset_many_with_preview(list(range(len(cases))), *map(list, zip(*cases)))
    refused = {}
    for _ in range(300):
        data = game.unpack_rich_obs(
            game.observe_batch(batch, True, game.pilot.v), game.pilot.v
        )
        if not data["n"]:
            break
        logits, _ = game.pilot.forward(data)
        pairs = data["who"].tolist()
        picks = []
        for r, (index, seat) in enumerate(pairs):
            lo, hi = data["offsets"][r : r + 2]
            scores = logits[lo:hi].copy()
            for j in refused.get((index, seat), ()):
                if j < len(scores):
                    scores[j] = -np.inf
            assert np.isfinite(scores).any()
            picks.append(int(scores.argmax()))
        flags = np.frombuffer(batch.step(picks), np.uint8)
        for (index, seat), choice, flag in zip(pairs, picks, flags, strict=True):
            if flag & 1:
                refused.setdefault((index, seat), set()).add(choice)
            else:
                refused.pop((index, seat), None)
    assert all(np.frombuffer(batch.dones(), np.uint8))
    games = []
    for i, (_, _, seed, _, _) in enumerate(cases):
        us = "p1" if i % 2 == 0 else "p2"
        winner = batch.winner(i)
        outcome = "D" if winner is None else "W" if winner == us else "L"
        turn = 0
        events = []
        for raw in batch.battle(i).log(us, 0):
            fields = raw.split("|")
            event = fields[1]
            if event == "turn":
                turn = int(fields[2])
            if event not in {
                "switch",
                "drag",
                "move",
                "faint",
                "cant",
                "-mega",
                "-miss",
                "-fail",
                "-crit",
            }:
                continue
            side = "us" if fields[2][:2] == us else "foe"
            mon = fields[2].split(": ")[-1]
            events.append(
                [turn, side, event, mon, fields[3] if len(fields) > 3 else ""]
            )
        games.append({"seed": seed, "seat": us, "outcome": outcome, "events": events})
    return games


def summarize(games, expected):
    moves = Counter()
    used = Counter()
    entered = Counter()
    acted = Counter()
    wins = Counter()
    sequences = Counter()
    for g in games:
        ours = [
            (event, mon, detail)
            for _, side, event, mon, detail in g["events"]
            if side == "us"
        ]
        entered.update(sorted({m for e, m, d in ours if e in {"switch", "drag"}}))
        sequence = [m + "/" + d for e, m, d in ours if e == "move"]
        moves.update(sequence)
        used.update(sorted(set(sequence)))
        acted.update(sorted({m for e, m, d in ours if e == "move"}))
        if g["outcome"] == "W":
            wins.update(sorted(set(sequence)))
            sequences[" > ".join(sequence)] += 1
    agreement = sum(g["outcome"] == e for g, e in zip(games, expected, strict=True))
    return {
        "wins": sum(g["outcome"] == "W" for g in games),
        "matched": agreement,
        "entered_games": entered,
        "acted_games": acted,
        "move_count": moves,
        "games_used": used,
        "wins_used": wins,
        "winning_sequences": sequences.most_common(),
    }


def main():
    source = json.loads(SOURCE.read_bytes())
    game.init()
    team, row = source["arms"]["E"]
    assert row == "145"
    results = {}
    for col in ("625", "156"):
        cases = []
        for seed in range(source["seed"], source["seed"] + source["pairs"]):
            cases.extend(
                [
                    (team, game.FOE, seed, game.ids[row], game.ids[col]),
                    (game.FOE, team, seed, game.ids[col], game.ids[row]),
                ]
            )
        games = simulate(cases)
        summary = summarize(games, source["games"]["E:" + col])
        results[col] = {"summary": summary, "games": games}
        print(col, {k: v for k, v in summary.items() if k != "winning_sequences"})
        print(summary["winning_sequences"][:4])
        print(games[0])
    OUT.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

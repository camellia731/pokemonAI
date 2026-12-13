"""Counterfactual replay of E17 vs 625. Reads local checkpoints only."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pokezero.model import load_checkpoint, observe_batch, unpack_rich_obs
from pokezero.pilot_replay import Pilot
from review import preview_reply_probe as g

FILE = Path("review/bench_probe.json")
INPUT = g.pp.INPUT
MODELS = {
    "main": INPUT / "player.pt",
    "cycle01": Path("artifacts/phase4/cycle01/player/gen_02/distilled.pt"),
    **{
        f"trial{k}": Path(
            f"artifacts/phase4/league_cycle/runs/00{k}/jobs/player/challenger.pt"
        )
        for k in (1, 2, 3)
    },
}
SEED = 81000
N = 64


def rosters():
    e = json.loads(Path("review/innovation_candidates.json").read_bytes())["E"][17][
        "packed"
    ]
    combined = json.loads(Path("review/innovation_pack.json").read_bytes())["packed"]
    teams = {}
    for key, m in [("tox", e.split("]")[1]), ("gar", g.pp.cp.GARCHOMP)]:
        parts = e.split("]")
        parts[1] = m
        teams[key] = ("]".join(parts), "145")
        parts[1], parts[4] = parts[4], parts[1]
        teams[key + "_swap"] = ("]".join(parts), "124")
    assert teams["gar_swap"][0] == combined
    for t, r in teams.values():
        assert not g.pp.DECK.team_problems(t)
        assert t.split("]")[0] == e.split("]")[0]
        assert {t.split("]")[int(i) - 1] for i in r} == {
            e.split("]")[int(i) - 1] for i in "145"
        }
    return teams


def controller(key):
    if key == "main":
        return g.pilot
    p = Pilot(
        load_checkpoint(MODELS[key], map_location="cpu", npz_path=INPUT / "target.npz")[
            0
        ]
    )
    assert p.v == g.pilot.v
    return p


def new_batch(team, r):
    cases = []
    for k in range(SEED, SEED + N):
        cases.extend(
            [
                (team, g.FOE, k, g.ids[r], g.ids["625"]),
                (g.FOE, team, k, g.ids["625"], g.ids[r]),
            ]
        )
    batch = g.ninjask.Batch(g.pp.DECK, len(cases))
    batch.turn_limit = 120
    batch.reset_many_with_preview(list(range(len(cases))), *map(list, zip(*cases)))
    return batch


def observe(batch):
    return unpack_rich_obs(observe_batch(batch, True, g.pilot.v), g.pilot.v)


def play(foe, team, r, mode):
    batch = new_batch(team, r)
    refused = {}
    actions = [[] for _ in range(2 * N)]
    choices = [[] for _ in range(2 * N)]
    for tick in range(300):
        obs = observe(batch)
        if not obs["n"]:
            break
        main = g.pilot.forward(obs)[0]
        other = main if foe is g.pilot else foe.forward(obs)[0]
        pairs = obs["who"].tolist()
        picks = []
        for i, (k, seat) in enumerate(pairs):
            us = seat == k % 2
            a, b = obs["offsets"][i : i + 2]
            scores = (main if us else other)[a:b].copy()
            for denied in refused.get((k, seat), ()):
                if denied < len(scores):
                    scores[denied] = -np.inf
            assert np.isfinite(scores).any()
            best = int(scores.argmax())
            if tick == 0 or (not us and tick == 1 and actions[k][-1] == "move 4"):
                options = batch.battle(k).legal_choices("p" + str(seat + 1))
                assert len(options) == len(scores)
                if us:
                    choices[k].append(options[best])
                else:
                    if tick == 0 and mode.startswith("s"):
                        best = options.index("switch " + mode[1])
                    elif tick == 0 and mode != "free":
                        best = options.index("move " + mode[0])
                    elif tick == 1 and len(mode) == 2:
                        best = options.index("switch " + mode[1])
                    actions[k].append(options[best])
            picks.append(best)
        flags = np.frombuffer(batch.step(picks), np.uint8)
        for pair, pick, flag in zip(pairs, picks, flags, strict=True):
            if flag & 1:
                assert tick > 1
                refused.setdefault(tuple(pair), set()).add(pick)
            else:
                refused.pop(tuple(pair), None)
    assert all(np.frombuffer(batch.dones(), np.uint8))
    scores = "".join(
        "D"
        if batch.winner(i) is None
        else ("W" if batch.winner(i) == "p" + str(i % 2 + 1) else "L")
        for i in range(2 * N)
    )
    return {
        "score": scores,
        "us": dict(Counter(a[0] for a in choices)),
        "foe": [",".join(a) for a in actions],
    }


def run(task):
    key, ident, team, r, mode = task
    return ident, play(controller(key), team, r, mode)


def main():
    teams = rosters()
    d = (
        json.loads(FILE.read_bytes())
        if FILE.exists()
        else {"seed": SEED, "pairs": N, "games": {}}
    )
    assert d["seed"] == SEED and d["pairs"] == N
    todo = []
    for key in MODELS:
        modes = (
            ["free", "3", "4", "42", "43", "1", "2"] if key == "main" else ["free", "4"]
        )
        runs = [(team, mode) for mode in modes for team in ("tox", "gar")]
        if key == "main":
            runs += [(t, "free") for t in ("tox_swap", "gar_swap")]
        for name, mode in runs:
            ident = f"{key}:{name}:{mode}"
            if ident not in d["games"]:
                todo.append((key, ident, *teams[name], mode))
    with ProcessPoolExecutor(max_workers=3, initializer=g.init) as pool:
        for ident, item in pool.map(run, todo):
            d["games"][ident] = item
            FILE.write_text(json.dumps(d, indent=2), encoding="utf8")
            print(
                ident,
                g.score(item["score"]),
                item["us"],
                dict(Counter(item["foe"])),
                flush=True,
            )


if __name__ == "__main__":
    main()

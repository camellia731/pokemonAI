"""Paired six-world opening decisions; nothing here updates a player or league."""

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import ninjask
from pokezero import cycle_matches as cm
from pokezero import eval_search as ev
from pokezero.cycle_candidates import _legal, _sets
from review.innovation_ablation import cases, game

BASELINE = Path("review/bench_search.json")
OUT = Path("review/bench_search_rerun.json")
SEEDS = range(84000, 84008)


def setup():
    config = cm.search_config(6)
    config.leaf_eval_chunk_size = cm._resolve_leaf_eval_chunk_size(0, 1)
    root = game.pp.INPUT
    ev._eval_worker_init(
        {
            "model_a_path": str(root / "player.pt"),
            "model_b_path": str(root / "player.pt"),
            "format_json": str(root / "fmt.json"),
            "embeddings_path": str(root / "target.npz"),
            "device_str": "cpu",
            "rayon_threads": 2,
            "search_cfg": config,
            "train_teams": [],
            "use_set_catalog": False,
            "wave_games": cm.WAVE_GAMES,
            "turn_limit": 2,
            "play_temp": 0.0,
        }
    )
    return config


def fixed_preview(items, **kwargs):
    # Belief initialization has already run, but this skips preview rollout RNG.
    return [
        SimpleNamespace(
            chosen_idx=item["legal_choices"].index(
                "team 625" if item["own_packed_team"] == game.FOE else "team 145"
            ),
            opp_preview_orders=None,
            used_search=False,
        )
        for item in items
    ]


def probe(team):
    cards = [
        {"pair_id": i, "seed": seed, "t1": team, "t2": game.FOE, "bucket": "diagnostic"}
        for i, seed in enumerate(SEEDS)
    ]
    choose = ev.search_1ply_decisions_batch
    records = []
    stream_to_seed = {}

    def opening(items, **kwargs):
        results = choose(items, **kwargs)
        for item, res in zip(items, results, strict=True):
            choices = item["legal_choices"]
            foe = item["own_packed_team"] == game.FOE
            fs = item["is_force_switch"]
            role = "pivot" if fs else ("foe" if foe else "us")
            side = item["side"]
            if not fs:
                stream_to_seed[item["rng"]] = cards[
                    sum(row["role"] == role for row in records) // 2
                ]["seed"]
            seed = stream_to_seed[item["rng"]]
            records.append(
                {
                    "seed": seed,
                    "role": role,
                    "side": side,
                    "raw": choices[int(np.argmax(item["prior_probs"]))],
                    "chosen": choices[res.chosen_idx],
                    "used": bool(res.used_search),
                    "worlds": int(res.worlds_built),
                    "leaf_evals": int(res.leaf_evals),
                    "prior": dict(
                        zip(choices, item["prior_probs"].tolist(), strict=True)
                    ),
                    "search": dict(zip(choices, res.probs.tolist(), strict=True)),
                }
            )
            if not fs:
                # Record Search before intervening to compare the same follow-up node.
                res.chosen_idx = choices.index("move 4" if foe else "move 1 mega")
            else:
                assert foe
                # We only need this first forced switch. End with the surviving
                # Archaludon to avoid a second switch if Gardevoir would faint.
                res.chosen_idx = choices.index("switch 2")
        return results

    with (
        patch.object(ev, "search_preview_decisions_batch", fixed_preview),
        patch.object(ev, "search_1ply_decisions_batch", opening),
    ):
        ev._run_crossover_pairs(
            **cm._EVAL_WORKER_CTX,
            pair_specs=cards,
            seed=cm.SEARCH_SEED,
            log_progress=False,
            paired_search_rng=True,
            keep_team_with_model=True,
        )
    for role in ("us", "foe", "pivot"):
        group = [r for r in records if r["role"] == role]
        print(
            role,
            len(group),
            Counter((r["raw"], r["chosen"], r["used"], r["worlds"]) for r in group),
            flush=True,
        )
        print(group[0], flush=True)
        assert {(r["seed"], r["side"]) for r in group} == {
            (s, p) for s in SEEDS for p in ("p1", "p2")
        }
        assert len(group) == 2 * len(SEEDS)
    return records


def pivot_reconstruction(team, seed, switch):
    """Probe the engine's forced-switch reconstruction, separate from the search trial."""
    b = ninjask.Battle(game.pp.DECK, team, game.FOE, seed)
    b.set_logging(True)
    tr = ninjask.Tracker(game.pp.DECK, "p2")
    cursor = 0

    def observe():
        nonlocal cursor
        tr.feed(b.log("p2", cursor))
        cursor = b.log_len()
        tr.feed_battle(b)

    observe()
    b.choose("p1", "team 145")
    b.choose("p2", "team 625")
    observe()
    b.choose("p1", "move 1 mega")
    b.choose("p2", "move 4")
    observe()
    # Positive control only. A mid-turn world with no known or assumed
    # moves is now rejected. The full Search draws its own hidden sets.
    assumption = json.dumps(
        {
            "brought": [0, 3, 4],
            "foe": [
                {
                    "moves": ["leechlife"],
                    "nature": "Adamant",
                    "evs": {"hp": 30, "atk": 32, "def": 4},
                }
            ],
        }
    )
    spec = (0, 0, assumption, [0, 3, 4], seed, True, b.legal_choices("p2"))
    sim = ninjask.build_worlds_batch([tr], [game.FOE], [spec])[0]
    rows = {}
    for name, branch in [("battle", b), ("rebuilt", sim)]:
        branch.set_logging(True)
        assert branch.turn == 1 and branch.legal_choices("p2") == [
            "switch 2",
            "switch 3",
        ]
        before = branch.log_len()
        branch.choose("p2", switch)
        rows[name] = {
            "turn": branch.turn,
            "events": branch.log("p2", before),
            "request": branch.legal_choices("p2"),
        }
    return rows


@torch.inference_mode()
def main():
    if "--reconstruct-only" in sys.argv:
        data = json.loads(BASELINE.read_bytes())
        data["switch_reconstruction"] = {
            switch: pivot_reconstruction(data["teams"]["toxapex"], SEEDS.start, switch)
            for switch in ("switch 2", "switch 3")
        }
        Path("review/bench_reconstruction.json").write_text(
            json.dumps(data["switch_reconstruction"], indent=2), encoding="utf8"
        )
        print(data["switch_reconstruction"])
        return
    cfg = setup()
    teams = cases()
    a = teams["E"][0]
    b = a.split("]")
    b[1] = teams["parent145"][0].split("]")[4]
    b = "]".join(b)
    pp = game.pp
    helper = pp.FormatHelper(pp.load_format_json(pp.INPUT / "fmt.json"), dex=pp.DECK)
    assert all(_legal(helper, t, _sets(t)) for t in (a, b))
    assert _sets(game.FOE)[5][0] == "basculegion"
    assert game.FOE.split("]")[5].split("|")[4].split(",")[3] == "flipturn"
    data = {
        "config": asdict(cfg),
        "teams": {"toxapex": a, "garchomp": b},
        "foe": game.FOE,
        "switch_reconstruction": {
            switch: pivot_reconstruction(a, SEEDS.start, switch)
            for switch in ("switch 2", "switch 3")
        },
    }
    for label, t in data["teams"].items():
        print(label, flush=True)
        data[label] = probe(t)
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()

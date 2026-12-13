"""Paired terminal scores for fixed lineups with unrestricted six-world play."""

import json
from pathlib import Path
from unittest.mock import patch

import torch

from review import bench_search as bs


@torch.inference_mode()
def main():
    data = json.loads(bs.BASELINE.read_bytes())
    assert bs.asdict(bs.setup()) == data["config"]
    ctx = dict(bs.cm._EVAL_WORKER_CTX, turn_limit=120)
    seeds = range(94000, 94004)
    trace = []
    cards = [
        {
            "pair_id": i * len(seeds) + k,
            "seed": seed,
            "t1": t,
            "t2": data["foe"],
            "bucket": label,
        }
        for i, (label, t) in enumerate(data["teams"].items())
        for k, seed in enumerate(seeds)
    ]
    # The two variants remain in the same batch. Match engine + Search
    # seeds by seat. No action after team preview is intervened on.
    with patch.object(bs.ev, "search_preview_decisions_batch", bs.fixed_preview):
        scores, labels, stats = bs.ev._run_crossover_pairs(
            **ctx,
            pair_specs=cards,
            seed=bs.cm.SEARCH_SEED,
            paired_search_rng=True,
            keep_team_with_model=True,
            game_trace=trace,
        )
    assert len(trace) == 2 * len(cards)
    totals = {
        name: sum(sum(v) for k, v in scores.items() if labels[k] == name)
        for name in data["teams"]
    }
    print(totals, sum(row["completed"] for row in trace), flush=True)
    result = {
        "games": trace,
        "scores": scores,
        "labels": labels,
        "totals": totals,
        "stats": stats,
    }
    Path("review/turn_games.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()

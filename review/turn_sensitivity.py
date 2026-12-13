"""How much does the switch decision depend on the assumed pending command?

The two openings are forced. Rejection sample the queue only, then restore
the rollout seed. No hidden command is ever queried from the live game.
"""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import ninjask
from review import bench_search as bs
from review.turn_search import inspect_world


def replay(team, target):
    choose = bs.ev.search_1ply_decisions_batch
    build = ninjask.build_worlds_batch
    records = []
    samples = []

    def condition(trackers, teams, specs):
        assert all(s[5] for s in specs)
        sims = build(trackers, teams, specs)
        for i, spec in enumerate(specs):
            # Use the *same* sets and public observation in every arm.
            wanted = target[i % len(target)] if target else None
            seed = spec[4]
            w = sims[i]
            for offset in range(100):
                got = inspect_world(w)[0]["move"]
                if wanted is None or got == wanted:
                    break
                trial = (*spec[:4], seed + offset + 1, *spec[5:])
                w = build(trackers, teams, [trial])[0]
            else:
                raise AssertionError("Pending hypothesis unavailable")
            samples.append((spec[2], seed, got))
            w.reseed(seed)
            sims[i] = w
        return sims

    def fixed_opening(items, **kw):
        if not items[0]["is_force_switch"]:
            assert all(not it["is_force_switch"] for it in items)
            return [
                SimpleNamespace(
                    chosen_idx=it["legal_choices"].index(
                        "move 4"
                        if it["own_packed_team"] == bs.game.FOE
                        else "move 1 mega"
                    ),
                    used_search=False,
                )
                for it in items
            ]
        assert all(it["own_packed_team"] == bs.game.FOE for it in items)
        with patch.object(ninjask, "build_worlds_batch", condition):
            decisions = choose(items, **kw)
        for it, r in zip(items, decisions, strict=True):
            assert r.used_search and r.worlds_built == 6
            choices = it["legal_choices"]
            records.append(
                {
                    "side": it["side"],
                    "choice": choices[r.chosen_idx],
                    "probs": r.probs.tolist(),
                }
            )
            r.chosen_idx = choices.index("switch 2")
        return decisions

    cards = [
        {"pair_id": i, "seed": s, "t1": team, "t2": bs.game.FOE, "bucket": "diagnostic"}
        for i, s in enumerate(range(95500, 95508))
    ]
    with (
        patch.object(bs.ev, "search_preview_decisions_batch", bs.fixed_preview),
        patch.object(bs.ev, "search_1ply_decisions_batch", fixed_opening),
    ):
        bs.ev._run_crossover_pairs(
            **bs.cm._EVAL_WORKER_CTX,
            pair_specs=cards,
            seed=bs.cm.SEARCH_SEED,
            log_progress=False,
            paired_search_rng=True,
            keep_team_with_model=True,
        )
    assert len(records) == 16 and len(samples) == 96
    return records, samples


@torch.inference_mode()
def main():
    source = json.loads(Path("review/turn_search.json").read_bytes())
    teams = json.loads(bs.BASELINE.read_bytes())["teams"]
    bs.setup()
    out = {}
    for name, team in teams.items():
        moves = sorted(source[name]["summary"]["pending"])
        out[name] = {}
        baseline = None
        for arm, target in [("sampled", []), ("balanced", moves)] + [
            (m, [m]) for m in moves
        ]:
            decisions, samples = replay(team, target)
            if baseline is None:
                baseline = samples
            assert [s[:2] for s in samples] == [s[:2] for s in baseline]
            counts = dict(Counter(d["choice"] for d in decisions))
            print(name, arm, counts, flush=True)
            out[name][arm] = {
                "counts": counts,
                "decisions": decisions,
                "pending": [s[2] for s in samples],
            }
    Path("review/turn_sensitivity.json").write_text(
        json.dumps(out, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()

"""Compare six-world move predictions on the same public histories.

Run with python -m review.belief_moves. The frozen raw policy supplies both
sides of each trajectory. Build actual Search worlds without evaluating leaves.
The predictor never sees the opposing team used to score its hypotheses.
"""

import copy
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import ninjask
from pokezero import cycle_matches as cm
from pokezero import eval_search as ev
from pokezero import search
from pokezero.teams import parse_packed_team

RUN = Path("artifacts/phase4/direct_comparison/runs/paired003")
VAL = Path("artifacts/singles_pool_val_regmd.txt")


def setup():
    root = RUN / "inputs"
    cfg = cm.search_config(6)
    cfg.preview_search = False
    ev._eval_worker_init(
        {
            "model_a_path": str(root / "player.pt"),
            "model_b_path": str(root / "player.pt"),
            "format_json": str(root / "fmt.json"),
            "embeddings_path": str(root / "target.npz"),
            "device_str": "cpu",
            "rayon_threads": 2,
            "search_cfg": cfg,
            "train_teams": [],
            "use_set_catalog": False,
            "wave_games": cm.WAVE_GAMES,
            # Two ordinary turns, including any intervening forced switches.
            "turn_limit": 3,
            "play_temp": 0.0,
        }
    )
    return cfg


def score(counts, sets, truth):
    counts["slots"] += 1
    counts["moves"] += len(truth)
    union = set.union(*sets)
    counts["union_hits"] += len(truth & union)
    counts["world_hits"] += sum(len(truth & s) for s in sets)
    counts["varied_slots"] += int(any(s != sets[0] for s in sets))
    counts["exact_in_any"] += int(truth in sets)
    # Squared error of the six-world inclusion frequency. Missing moves
    # outside this union have a zero contribution. Keep the numerator exact.
    counts["sum_squared_count_error"] += sum(
        (sum(move in s for s in sets) - len(sets) * (move in truth)) ** 2
        for move in truth | union
    )


def build(item, cfg, model, tables, sampler, rng):
    specs, *_ = search._prepare_world_build_specs(
        tracker=item["tracker"],
        side=item["side"],
        ids_row=item["ids_row"],
        mon_tokens=item["mon_tokens"],
        model=model,
        tables=tables,
        cfg=cfg,
        belief_sampler=sampler,
        rng=rng,
        n_worlds=cfg.worlds,
        belief_logits_np=item["belief_logits_np"],
        own_packed_team=item["own_packed_team"],
        belief_filter=item["belief_filter"],
        is_force_switch=item["is_force_switch"],
        expected_legal_choices=item["legal_choices"],
    )
    worlds = ninjask.build_worlds_batch(
        [item["tracker"]], [item["own_packed_team"]], [(0, 0, *s) for s in specs]
    )
    assert len(worlds) == len(specs) == cfg.worlds
    return specs, sum(w is not None for w in worlds)


def main():
    cfg = setup()
    teams = json.loads((RUN / "prior.json").read_bytes())["history"]
    val = VAL.read_text(encoding="utf8").splitlines()
    assert len(set(teams + val)) == len(teams + val)
    cards = []
    foes = {}
    for i, (a, b) in enumerate(zip(teams, val, strict=True)):
        cards.append(
            {
                "pair_id": i,
                "seed": cm.SEARCH_SEED + i,
                "t1": a,
                "t2": b,
                "bucket": "probe",
            }
        )
        foes[a] = ("validation", b)
        foes[b] = ("league", a)
    groups = {
        name: {"top": Counter(), "sample": Counter()}
        for name in ("league", "validation")
    }
    checks = Counter()
    first = {}

    def compare(items, *, model, tables, belief_sampler, **kwargs):
        decisions = []
        for it in items:
            flt = it["belief_filter"]
            assert flt.initialized and flt.cfg.move_temperature is None
            args = it, cfg, model, tables, belief_sampler
            rng = it["rng"]
            paired = copy.deepcopy(rng)
            old, n_old = build(*args, rng)
            flt.cfg.move_temperature = cfg.belief_temp
            try:
                new, n_new = build(*args, paired)
            finally:
                flt.cfg.move_temperature = None
            assert (
                old[0] == new[0]
                and rng.bit_generator.state == paired.bit_generator.state
            )
            assert [s[1:] for s in old] == [s[1:] for s in new]
            is_first = flt not in first
            group, packed = foes[flt.own_packed_team]
            truth = {m.species: set(m.moves) for m in parse_packed_team(packed)}
            checks["decisions"] += 1
            checks["forced_switch"] += int(it["is_force_switch"])
            for name, arm, n in (("top", old, n_old), ("sample", new, n_new)):
                counts = groups[group][name]
                counts["decisions"] += 1
                counts["worlds_built"] += n
                worlds = [json.loads(s[0])["foe"] for s in arm]
                for k, species in enumerate(flt.foe_species):
                    known = set(flt.revealed_moves[k])
                    sets = [set(w[k]["moves"]) for w in worlds]
                    assert all(len(m) == 4 and known <= m for m in sets)
                    assert all(
                        m - known <= set(flt.fmt_idx.learnsets[species]) for m in sets
                    )
                    counts["slots_with_reveals"] += int(bool(known))
                    if is_first:
                        assert not known
                        score(counts, sets, truth[species])
                        first.setdefault(flt, {}).setdefault(name, []).append(sets)
            decisions.append(
                SimpleNamespace(
                    chosen_idx=int(np.argmax(it["prior_probs"])), used_search=False
                )
            )
        return decisions

    with patch.object(ev, "search_1ply_decisions_batch", compare):
        ev._run_crossover_pairs(
            **ev._EVAL_WORKER_CTX,
            pair_specs=cards,
            seed=cm.SEARCH_SEED,
            log_progress=False,
            paired_search_rng=True,
            keep_team_with_model=True,
        )
    assert len(first) == 4 * len(cards)
    for flt, predictions in first.items():
        group, _ = foes[flt.own_packed_team]
        for name, slots in predictions.items():
            counts = groups[group][name]
            for observed, sets in zip(flt.revealed_moves, slots, strict=True):
                seen = set(observed)
                counts["observed_moves"] += len(seen)
                counts["observed_union_hits"] += len(seen & set.union(*sets))
                counts["observed_world_hits"] += sum(len(seen & s) for s in sets)
    for group in groups.values():
        for counts in group.values():
            counts["move_inclusion_sse_per_slot"] = counts[
                "sum_squared_count_error"
            ] / (counts["slots"] * cfg.worlds**2)
    results = {
        "model": str(RUN / "inputs/player.pt"),
        "policy": "greedy raw for both seats, no leaf evaluations",
        "validation": str(VAL),
        "paired_games": len(cards) * 2,
        "seed": cm.SEARCH_SEED,
        "worlds": cfg.worlds,
        "temperature": cfg.belief_temp,
        "checks": checks,
        "foes": groups,
    }
    output = json.dumps(results, indent=2)
    print(output)
    Path(__file__).with_suffix(".json").write_text(output + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

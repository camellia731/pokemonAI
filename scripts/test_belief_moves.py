"""Run from the repository root with python -m scripts.test_belief_moves."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pokezero.belief_filter import _REDIRECT_MOVES
from pokezero.cycle_matches import search_config
from scripts.test_belief_filter_regmd import _make_filter

FMT = ROOT / "artifacts/gen9championsbssregmd.json"
TEAM = "Alakazam|||Inner Focus|Psychic,Protect|Timid|||||50|"
CFG = search_config(6)


def sample(flt, tracker, temp=None, seed=101, count=CFG.worlds):
    flt.cfg.move_temperature = temp
    rng = np.random.default_rng(seed)
    worlds = flt.sample_world_assumptions(
        tracker, count, rng, brought_per_world=[[0, 1, 2]] * count
    )
    return [json.loads(w) for w in worlds], rng.bit_generator.state


def strip_moves(worlds):
    for w in worlds:
        for slot in w["foe"]:
            if slot:
                slot.pop("moves", None)
    return worlds


def test_public_constraints_and_seeds():
    # Equal scores give the filter many plausible sets to draw without
    # introducing dependencies on the current checkpoint.
    flt, tracker = _make_filter(FMT, TEAM, preferred_ability="roughskin")
    flt.observe_lines(tracker, ["|move|p2a: Garchomp|Earthquake|p1a: Alakazam"] * 2)
    assert flt.revealed_moves[0] == ["earthquake"]
    pool = [
        m
        for m in flt.fmt_idx.learnsets["garchomp"]
        if m != "earthquake" and m not in _REDIRECT_MOVES
    ]
    assert flt.cfg.move_temperature is None
    old, old_rng = sample(flt, tracker)
    assert all(w["foe"][0]["moves"] == ["earthquake"] + pool[:3] for w in old)
    assert sample(flt, tracker, 0.0) == (old, old_rng)
    assert sample(flt, tracker, count=1) == sample(
        flt, tracker, CFG.belief_temp, count=1
    )
    new, new_rng = sample(flt, tracker, CFG.belief_temp)
    assert sample(flt, tracker, CFG.belief_temp) == (new, new_rng)
    assert old[0] == new[0] and old_rng == new_rng
    sets = [w["foe"][0]["moves"] for w in new]
    assert len(set(map(frozenset, sets))) > 1
    for moves in sets:
        assert moves[0] == "earthquake" and set(moves[1:]) <= set(pool)
        assert len(moves) == len(set(moves)) == 4
    other, _ = sample(flt, tracker, CFG.belief_temp, seed=102)
    assert [w["foe"][0]["moves"] for w in other] != sets
    assert strip_moves(old) == strip_moves(new)
    assert flt.revealed_moves[0] == ["earthquake"]


def test_no_logits_or_no_room():
    flt, tracker = _make_filter(FMT, TEAM)
    assert sample(flt, tracker) == sample(flt, tracker, CFG.belief_temp)
    flt, tracker = _make_filter(FMT, TEAM, preferred_ability="roughskin")
    known = ["earthquake", "dragonclaw", "swordsdance", "protect"]
    flt.revealed_moves[0] = known
    full, _ = sample(flt, tracker, CFG.belief_temp)
    assert all(w["foe"][0]["moves"] == known for w in full)
    flt.revealed_moves[0] = known[:1]
    flt.fmt_idx.learnsets["garchomp"] = ["earthquake", "sleeptalk", "dragonclaw"]
    short, _ = sample(flt, tracker, CFG.belief_temp)
    assert all(w["foe"][0]["moves"] == known[:2] for w in short)


def test_confident_head_can_repeat_across_worlds():
    flt, tracker = _make_filter(FMT, TEAM)
    idx = flt.fmt_idx
    ids = np.zeros((12, 1), dtype=np.int64)
    ids[6, 0] = idx.sp_id_to_cat["garchomp"]
    head = np.zeros((1, 6, len(idx.move_ids)))
    expected = {"earthquake", "dragonclaw", "swordsdance", "protect"}
    for move in expected:
        head[0, 0, idx.mv_id_to_cat[move]] = 40.0
    head[0, 0, idx.mv_id_to_cat["struggle"]] = 80.0
    belief = (
        head,
        np.zeros((1, 6, len(idx.item_ids))),
        np.zeros((1, 6, len(idx.ability_ids))),
    )
    flt.init_from_preview(ids, belief)
    head.fill(0)  # The filter must own its preview scores.
    worlds, _ = sample(flt, tracker, CFG.belief_temp)
    assert all(set(w["foe"][0]["moves"]) == expected for w in worlds)


if __name__ == "__main__":
    test_public_constraints_and_seeds()
    test_no_logits_or_no_room()
    test_confident_head_can_repeat_across_worlds()
    print("Belief move tests passed")

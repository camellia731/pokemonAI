"""Regression cases for interrupted singles turns in Ninjask Search worlds."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ninjask

ROOT = Path(__file__).resolve().parents[1]
CASE = json.loads((ROOT / "review/bench_search.json").read_bytes())
DEX = ninjask.Dex.load(str(ROOT / "artifacts/gen9championsbssregmd.json"))


def interrupt(command="move 1 mega", *, knockout=False):
    t1 = CASE["teams"]["toxapex"]
    if knockout:
        t1 = (
            "camerupt|||solidrock|earthquake|Adamant|,,,,,||||50|]"
            + t1.split("]", 1)[1]
        )
    battle = ninjask.Battle(DEX, t1, CASE["foe"], 84000)
    battle.set_logging(True)
    tracker = ninjask.Tracker(DEX, "p2")
    cursor = 0
    for actions in (None, ("team 145", "team 625"), (command, "move 4")):
        if actions:
            battle.choose("p1", actions[0])
            battle.choose("p2", actions[1])
        tracker.feed(battle.log("p2", cursor))
        tracker.feed_battle(battle)
        cursor = battle.log_len()
    assert battle.legal_choices("p2") == ["switch 2", "switch 3"]
    return battle, tracker


def world(battle, tracker, moves=("leechlife",), seed=84000):
    hypothesis = {
        "moves": moves,
        "nature": "Adamant",
        "evs": {"hp": 30, "atk": 32, "def": 4},
    }
    asm = json.dumps({"brought": [0, 3, 4], "foe": [hypothesis]})
    spec = (0, 0, asm, [0, 3, 4], seed, True, battle.legal_choices("p2"))
    return ninjask.build_worlds_batch([tracker], [CASE["foe"]], [spec])[0]


def switch(battle, target):
    assert not battle.needs_choice("p1")
    battle.set_logging(True)
    start = battle.log_len()
    battle.choose("p2", "switch " + str(target))
    return battle.log("p2", start)


def test_same_observation_and_hypothesis_ignore_hidden_command():
    b1, t1 = interrupt("move 1 mega")
    b2, t2 = interrupt("move 4 mega")
    assert b1.log("p2", 0) == b2.log("p2", 0)
    for moves, expected in [
        (("leechlife",), "Leech Life"),
        (("swordsdance",), "Swords Dance"),
    ]:
        for target in (2, 3):
            events = switch(world(b1, t1, moves), target)
            assert events == switch(world(b2, t2, moves), target)
            assert sum(f"|{expected}|" in e for e in events) == 1
            assert any("[from] Flip Turn" in e for e in events)
            assert events.count("|upkeep") == 1
    assert any("|Leech Life|" in e for e in switch(b1, 2))
    assert any("|Swords Dance|" in e for e in switch(b2, 2))


def test_hypothesis_sampled_before_switch_and_priority_filtered():
    battle, tracker = interrupt()
    assert world(battle, tracker, ()) is None
    assert world(battle, tracker, ("suckerpunch",)) is None
    seen = set()
    for seed in range(32):
        moves = ("leechlife", "suckerpunch", "swordsdance")
        w = world(battle, tracker, moves, seed)

        def action(sim, target):
            return next(
                e.split("|")[3] for e in switch(sim, target) if e.startswith("|move|")
            )

        chosen = action(w.copy(), 2)
        assert (
            chosen
            == action(w.copy(), 3)
            == action(world(battle, tracker, moves, seed), 2)
        )
        seen.add(chosen)
    assert seen == {"Leech Life", "Swords Dance"}


@pytest.mark.parametrize("rust_leaves", [False, True])
@pytest.mark.parametrize("native_builder", [True, False])
def test_midturn_search_requires_native_queue(monkeypatch, rust_leaves, native_builder):
    from pokezero import search

    battle, tracker = interrupt()
    monkeypatch.setattr(search, "_USE_RUST_LEAF_BATCH", rust_leaves)
    if not native_builder:
        monkeypatch.delattr(ninjask, "build_worlds_batch")
    asm = json.dumps({"brought": [0, 3, 4], "foe": [{"moves": ["leechlife"]}]})
    belief = SimpleNamespace(
        initialized=True, sample_world_assumptions=lambda *a, **kw: [asm]
    )
    logits = (np.zeros(1),) * 3
    worlds, returned_logits = search._sample_search_worlds(
        tracker=tracker,
        side="p2",
        ids_row=None,
        mon_tokens=None,
        action_meta=None,
        valid_mask=None,
        model=None,
        tables=None,
        cfg=search.SearchConfig(sample_foe_brought=False),
        belief_sampler=None,
        belief_filter=belief,
        belief_logits_np=logits,
        rng=np.random.default_rng(42),
        n_worlds=1,
        own_packed_team=CASE["foe"],
        battle_cls=ninjask.Battle,
        dex=DEX,
        is_force_switch=True,
        expected_legal_choices=battle.legal_choices("p2"),
    )
    assert returned_logits is logits
    if not native_builder:
        # JSON cannot retain the remaining turn. Let Search use the policy.
        assert worlds == []
        return
    assert len(worlds) == 1
    events = switch(worlds[0], 2)
    assert sum("|Leech Life|" in e for e in events) == 1
    assert events.count("|upkeep") == 1


@pytest.mark.parametrize("command", ["move 2 mega", "switch 2"])
def test_slow_pivot_only_finishes_turn(command):
    events = switch(world(*interrupt(command)), 2)
    assert not any(e.startswith("|move|") for e in events)
    assert events.count("|upkeep") == 1
    assert events[-1] == "|turn|2"


def test_post_upkeep_replacement_does_not_repeat_residual_or_attack():
    battle, tracker = interrupt()
    events = switch(battle, 3)
    assert events[-1] == "|upkeep" and any(e.startswith("|faint|p2") for e in events)
    tracker.feed(events)
    tracker.feed_battle(battle)
    rebuilt = world(battle, tracker)
    after = switch(rebuilt, 2)
    assert after[-1] == "|turn|2"
    assert not any(
        e.startswith(("|move|", "|upkeep")) or "[from] Flip Turn" in e for e in after
    )


def test_ko_from_pivot_delays_foe_replacement_until_after_upkeep():
    battle, tracker = interrupt("move 1", knockout=True)
    assert any(e.startswith("|faint|p1") for e in battle.log("p2", 0))
    for w in (world(battle, tracker, ("earthquake",)), battle):
        events = switch(w, 2)
        assert events[-1] == "|upkeep"
        assert not w.needs_choice("p2")
        assert w.legal_choices("p1") == ["switch 2", "switch 3"]

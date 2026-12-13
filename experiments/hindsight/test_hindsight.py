"""Regressions for semantic replay and the two independent choices."""

from pathlib import Path

import pytest

from experiments.condition_search.discover import Lab, player, read, sid
from experiments.hindsight.ablate import first_change, minimal, plans
from experiments.hindsight.challenge import counterexamples, variants, view_key
from experiments.hindsight.delayed import events, evidence
from experiments.hindsight.mine import contrast, update, variant
from experiments.hindsight.play import play
from experiments.hindsight.replay import atoms, evaluate, replay
from experiments.hindsight.run import finalists
from experiments.hindsight.transfer import new_moves, substitutes
from experiments.hindsight.verify import intervention


@pytest.fixture(scope="module")
def lab():
    return Lab()


@pytest.fixture(scope="module")
def pilot():
    return player()


def example():
    directory = Path(__file__).parent / "results"
    games = read(directory / "games.json")
    c = next(r for r in read(directory / "pairs.json")["cases"] if r["game"] == 23)
    return games[c["game"]], c


def test_common_support_and_counterfactual_controls():
    x = {"state": {}, "q": {"a": 0.6, "b": 0.3, "unavailable": 0.95}}
    y = {"state": {"flag": True}, "q": {"a": 0.5, "b": 0.8}}
    pair = contrast(x, y)
    assert pair["actions"] == ["a", "b"]
    assert pair["interaction"] == pytest.approx(0.6)
    assert pair["gain"] == pytest.approx(0.2)
    for q in ({"b": 0.8}, {"a": 0.4, "b": 0.55}, {"a": 0.8, "b": 0.8}, {"a": 0.9, "b": 0.6}):
        assert contrast(x, {**y, "q": q}) is None
    assert contrast(x, {**y, "state": {}}) is None
    assert not contrast(x, y, ["unavailable", "b"])


def test_replay_identity_and_direction(lab, pilot):
    game, case = example()
    nodes = [variant(lab, game, case["step"], case[key]["edits"]) for key in ("low", "high")]
    qs = evaluate(pilot, nodes, range(842000, 842003))
    for key, node, q in zip(("low", "high"), nodes, qs, strict=True):
        assert q == pytest.approx(case[key]["q"], abs=1e-5)
        assert atoms(node.b, node.seat) == case[key]["state"]
    step = case["high"]["edits"][0]["at"]
    actor = game["steps"][step][0]
    for bad in (
        [actor[0], "wrong", *actor[2:]],
        [*actor[:2], True, actor[3]],
        [*actor[:3], "move unknown"],
    ):
        assert replay(lab.dex, game, edit=(step, bad), target=case["step"]) is None


def test_set_replacements_preserve_compared_actions(lab):
    game, case = example()
    e = case["high"]["edits"][0]
    edit = next(new_moves(lab, game, case, e["at"]))
    new = update(game["team"], edit)
    assert not lab.dex.team_problems(new)
    assert variant(lab, game, case["step"], [edit, e]) is not None
    lo, hi = next(substitutes(lab, game, case))
    assert lo[0] == hi[0]
    mon = lo[0]["to"]
    assert sid(mon) != sid(game["team"].split("]")[lo[0]["at"]])
    assert not lab.dex.team_problems(update(game["team"], lo[0]))


def test_both_seats_and_unreachable_instruction(lab, pilot):
    g, c = example()
    team, script = intervention(g, c, "high", c["actions"][1])
    cards = [
        (team, g["foe"], g["seed"], s, cmd)
        for s in (0, 1)
        for cmd in ([], [[999, *script[0][1:]]], script)
    ]
    results = play(lab.dex, pilot, cards)
    for i in (0, 3):
        free, miss, both = results[i : i + 3]
        assert free == miss
        assert both["matched"] == [0, 1]
        assert replay(lab.dex, {**g, **both, "seat": cards[i][3]})
    missed = [script[0][0], "absent", *script[0][2:]]
    card = (team, g["foe"], g["seed"], 0, [missed, script[1]])
    assert play(lab.dex, pilot, [card], ordered=True)[0] == results[0]
    assert play(lab.dex, pilot, [card])[0]["matched"] == [1]


def test_unreached_control_not_a_discovery():
    cells = {k: {"joint": 1} for k in ("00", "01", "10", "11")}
    row = {"gain": 0.1, "interaction": 0.3, "cells": cells, "case": {"game": 2}}
    assert len(list(finalists({"primary": [row]}))) == 1
    cells["00"]["joint"] = 0
    assert not list(finalists({"primary": [row]}))


def test_removal_requires_pairwise_preservation():
    cells = {
        "": {"scores": [1, 1, 0, 0]},
        "A": {"scores": [0, 1, 1, 0]},
        "AB": {"scores": [1, 0, 1, 0]},
    }
    assert minimal(cells) == "A"
    game, case = example()
    assert set(dict(plans(game, case))) == {"", "A", "B", "P", "AP", "AB", "BP", "ABP"}
    edited = next(
        r["case"]
        for r in read(Path(__file__).parent / "results" / "confirm.json")
        if r["case"]["game"] == 23 and r["case"]["group"] == "transfer"
    )
    assert all("T" in key for key, _ in plans(game, edited) if "A" in key)


def test_first_change_requires_aligned_prefix():
    left = [1, "actor", False, "move first"]
    right = [*left[:3], "move second"]

    def trace(a, b):
        return {"steps": [[a, b]]}

    assert first_change(trace(left, left), trace(right, left)) == (0, tuple(left), tuple(right))
    assert first_change(trace(left, left), trace(right, right)) is None
    assert first_change(trace(left, left), trace([2, *right[1:]], left)) is None


def test_no_future_ability_in_inputs(lab, pilot):
    game, case = example()
    worlds = list(variants(lab, game, case))
    assert len(worlds) > 1

    def keys(i):
        return {view_key(replay(lab.dex, g, target=i), pilot) for _, g in worlds}

    assert len(keys(2)) == 1 and len(keys(3)) > 1
    assert not evidence(lab, worlds, 2)
    assert evidence(lab, worlds, 3)
    assert events(["|turn|1", "|-boost|p2a: a|def|1", "|turn|2"], 0) == events(
        ["|turn|1", "|-boost|p1a: b|def|1", "|turn|2"], 1
    )


def test_reply_chosen_on_screen_only():
    def world(payoffs):
        return [
            {
                "ability": "same",
                "view": "x",
                "actions": ["a", "b"],
                "replies": ["r", "s", "t"],
                "scores": [[[0], [1], [1]], [[1], *[[x] for x in payoffs]]],
            }
        ]

    rows = counterexamples(world([0, 1]), world([1, 0]), "a", "b", "r")
    assert next(r for r in rows if r["change"] == "reply")["reply"] == "s"


def test_simultaneous_reply_hidden_from_override(lab, pilot):
    g, c = example()
    entry = c["high"]["edits"][0]["to"]
    foe = g["steps"][2][1]
    calls = []

    def deny(raw, seat, log):
        calls.append((raw, seat, log))
        return False

    card = (g["team"], g["foe"], g["seed"], 0, [entry])
    replies = [[foe], [[*foe[:3], "move earthquake"]]]
    rows = play(lab.dex, pilot, [card, card], replies=replies, permit=deny)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert not any(r["matched"] for r in rows)
    assert [r["steps"][2][1] for r in rows] == [s[0] for s in replies]

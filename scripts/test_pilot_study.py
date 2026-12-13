"""Paired offline replay and policy distillation, including a fixed Raw position."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from pokezero.pilot_replay import Pilot, play
from pokezero.pilot_study import compare_actions, describe, distill, dominated


def test_dominance_needs_one_consistent_alternative():
    # The first two moves beat the last on disjoint halves. Neither dominates it.
    assert not dominated([[1, 0, 0], [0, 1, 0]]).any()
    assert not dominated([[1, 0], [1, 0], [0, 1]]).any()
    assert not dominated(np.ones((2, 4))).any()
    for incomplete in ([[1, 0]], [[1, 0], [1, np.nan]]):
        with pytest.raises(ValueError):
            dominated(incomplete)


@pytest.fixture(scope="module")
def rotom():
    root = Path("artifacts/phase4/direct_comparison/runs/paired003/inputs")
    if not (root / "player.pt").is_file():
        pytest.skip("Requires the local paired003 player")
    from review import preview_reply_probe as g
    from review.innovation_ablation import cases

    g.init()
    pilot = Pilot(g.pilot.net)
    team, row = cases()["E_empty"]
    a, b = g.ids[row], g.ids["625"]
    pair = [(team, g.FOE, 86200, a, b), (g.FOE, team, 86200, b, a)]
    scores, traces = play(g.pp.DECK, pair, pilot, capture=True)
    assert scores == "LL"

    def switching(node):
        actor, choices = describe(node)
        return actor == "rotomfrost" and choices[node.choice] == "switch mimikyu"

    nodes = [next(n for n in trace if switching(n)) for trace in traces]
    return pilot, nodes


def test_paired_forks_preserve_snapshot_and_move_ties(rotom):
    pilot, nodes = rotom
    for seat, node in enumerate(nodes):
        assert node.seat == seat and node.reply is not None
        assert node.battle.turn == 11 and not node.battle.ended
    before = [n.battle.log("spectator", 0) for n in nodes]
    seeds = [range(301, 305)] * 2
    scores = compare_actions(pilot, nodes, seeds)
    np.testing.assert_array_equal(scores, compare_actions(pilot, nodes, seeds))
    assert before == [n.battle.log("spectator", 0) for n in nodes]
    for n, s in zip(nodes, scores, strict=True):
        assert s.shape == (4, 5)
        assert describe(n)[1][n.choice] == "switch mimikyu"
        switch = np.arange(5) == n.choice
        np.testing.assert_array_equal(s, np.tile(~switch, (4, 1)))
        np.testing.assert_array_equal(dominated(s), switch)


def test_invalid_or_unfinished_trials(rotom):
    pilot, (node, _) = rotom
    with pytest.raises(ValueError, match="distinct"):
        compare_actions(pilot, [node], [[301, 301]])
    with pytest.raises(ValueError, match="simultaneous"):
        compare_actions(pilot, [replace(node, reply=None)], [[301, 302]])
    (scores,) = compare_actions(pilot, [node], [[301, 302]], horizon=1)
    assert np.isnan(scores).all()


def test_distill_leaves_teacher_unchanged(rotom):
    pilot, nodes = rotom
    scores = compare_actions(pilot, nodes, [range(301, 305)] * 2)
    original = pilot.net.policy_head2.weight.detach().clone()
    student, stats = distill(pilot, zip(nodes, scores, strict=True))
    assert stats["removed"] == 2 and stats["after"] < stats["before"]
    assert torch.equal(pilot.net.policy_head2.weight, original)
    assert not torch.equal(student.net.policy_head2.weight, original)

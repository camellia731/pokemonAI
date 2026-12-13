"""Deterministic checks for the isolated 4-pick-2 value experiment."""

import unittest
from itertools import permutations
from pathlib import Path
from random import Random

import numpy as np
import torch

import ninjask
from experiments.value_cup.cover import greedy, replay
from experiments.value_cup.cup import rate
from experiments.value_cup.features import DIM, features
from experiments.value_cup.pairs import _scores
from experiments.value_cup.play import SIDES, Value, actions, branch, policy
from experiments.value_cup.roster import HOLDOUT, POOL, Lab


class PairScoresTest(unittest.TestCase):
    def test_greedy_covers_complementary_moves_and_accounts_for_switch(self):
        q = np.array([[0.9, 0.8, -0.4, -0.7], [-0.1, 0, 0.4, -0.2], [0, 0, 0, 1]])
        self.assertEqual(greedy(q, np.array([0, 0, 1]), k=2), [0, 2])
        self.assertEqual(greedy(q, np.zeros(3), k=2), [3, 0])
        self.assertEqual(greedy(np.zeros((1, 5)), [0]), [0, 1, 2, 3])

    def test_rate_exchanges_seats_and_counts_draw_as_half(self):
        self.assertEqual(rate([{"score": 1}, {"score": -1}]), 1)
        self.assertEqual(rate([{"score": 0}, {"score": 1}]), 0.25)

    def test_pair_requires_a_move_specific_gain(self):
        scores, control, best, change = _scores(np.array([[0.1, 0.4], [0.8, 0.2]]))
        self.assertEqual((control[1], best[1]), (0, 0))
        self.assertAlmostEqual(change[1, 0], 0.9)
        self.assertAlmostEqual(scores[1, 0], 0.4)
        # An equal lift across all moves leaves every relative margin unchanged.
        uniform, *_ = _scores(np.array([[0, 0.25], [0.5, 0.75]]))
        self.assertLessEqual(uniform.max(), 0)


@unittest.skipUnless(
    Path("artifacts/gen9championsbssregmd.json").exists(), "Requires Champions export"
)
class ValueCupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab()
        rng = Random(931)
        cls.left = cls.lab.team(rng)
        cls.right = cls.lab.team(rng, HOLDOUT[:4])

    def setUp(self):
        self.battle = ninjask.Battle(self.lab.dex, self.left, self.right, 18)

    def test_holdout_and_complete_preview(self):
        base = self.lab.helper.base_species_key
        self.assertEqual((len(POOL), len(HOLDOUT)), (24, 6))
        self.assertEqual(len(set(map(base, POOL + HOLDOUT))), 30)
        self.assertTrue(all(m.split("|")[0] in POOL for m in self.left.split("]")))
        for team in (self.left, self.right):
            self.assertEqual(len(self.lab.validate(team).split("]")), 4)
        choices = [actions(self.battle, s) for s in SIDES]
        for side in choices:
            self.assertCountEqual(
                side, [f"team {a}{b}" for a, b in permutations("1234", 2)]
            )

        def flat(leaves):
            self.assertEqual(len({b.state_key() for b in leaves}), 144)
            return np.zeros(len(leaves))

        for weights in policy(self.battle, flat, choices, seed=73):
            np.testing.assert_allclose(weights, np.full(12, 1 / 12))

    def test_side_exchange_reverses_value(self):
        opposite = ninjask.Battle(self.lab.dex, self.right, self.left, 18)
        pair = [branch(b, "team 12", "team 12", 13) for b in (self.battle, opposite)]
        x = features(pair)
        self.assertEqual(x.shape, (2, 2, DIM))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[0], x[1, ::-1])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(40)
            y = Value(DIM).evaluate(pair)
        self.assertAlmostEqual(y[0], -y[1], places=6)

    def test_replay_requires_same_actor_and_replaces_learned_move(self):
        ctx = (self.right, 18, [["team 12", "team 12"]], [("move 1", 777)])
        lead, other = [m.split("|")[0] for m in self.left.split("]")[:2]]
        self.assertIsNone(replay(self.left, other, ctx))
        moves = self.left.split("|")[4].split(",")
        moves[0] = next(m for m in self.lab.moves(lead) if m not in moves)
        changed = self.lab.edit(self.left, 0, moves=moves)
        b = replay(changed, lead, ctx)
        self.assertIn(moves[0], b.request("p1"))

    def test_search_is_independent_of_match_rng(self):
        original = branch(self.battle, "team 12", "team 12", 13)
        twin = original.copy()
        twin.reseed(93825)
        np.testing.assert_array_equal(features([original]), features([twin]))
        samples = []

        def record(leaves):
            samples.append([leaf.state_key() for leaf in leaves])
            return np.zeros(len(leaves))

        for b in (original, twin):
            before = b.state_key()
            choices = [actions(b, s) for s in SIDES]
            policy(b, record, choices, seed=545, samples=2)
            self.assertEqual(len(samples[-1]), 2 * len(choices[0]) * len(choices[1]))
            self.assertEqual(before, b.state_key())
        self.assertEqual(samples[0], samples[1])

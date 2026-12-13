"""Acceptance criteria, seat pairing and replay checks for the six-member experiment."""

import copy
import unittest
from pathlib import Path

import numpy as np

from experiments.value_cup.gen8_report import audit, contrast
from experiments.value_cup.panel import ARMS, schedule
from experiments.value_cup.practice import FILES
from experiments.value_cup.tune import (
    SPREADS,
    choose,
    positions,
    replay,
    resources,
    score,
)
from pokezero.cycle_runner import read

ROOT = Path("artifacts/value_cup/gen8")


class SelectionTest(unittest.TestCase):
    def test_independent_support_and_abstention(self):
        contexts = [(j, {}) for j in [0, 0, 0, 1, 2]]
        k, stats = choose(
            contexts,
            [
                [1, 1, 1, 0, 0],  # only one game
                [np.nan, np.nan, 1, 1, 1],  # too many divergent prefixes
                [0.2, 0.2, 0.2, 0.1, -0.6],  # net negative
                [0.1, 0.1, 0.1, 0.3, np.nan],
            ],
        )
        self.assertEqual(k, 3)
        self.assertEqual(stats["support"], 2)
        self.assertAlmostEqual(stats["gain"], 0.4 / 3)
        self.assertIsNone(choose(contexts, [[0] * 5])[0])

    def test_budget_is_not_exhausted_on_one_long_game(self):
        games = [{"states": [{"actor": "a"}] * n} for n in [55, 1, 10]]
        x = positions(games, "a")
        self.assertEqual(len(x), 24)
        self.assertEqual([i for i, _ in x[:3]], [0, 1, 2])

    def test_spreads_and_paired_resampling(self):
        self.assertEqual(len(set(SPREADS)), 12)
        for _, spread in SPREADS:
            points = [int(x or 0) for x in spread.split(",")]
            self.assertEqual((len(points), sum(points), max(points)), (6, 66, 32))
        d = np.array([[[1, -1], [0, 0]], [[1, 1], [0, 0]]])
        self.assertEqual(contrast(d, np.array([[0, 0], [1, 1]]))["tied"], 1)


@unittest.skipUnless(
    (ROOT / "edits/047.json").exists() and FILES["player"].exists(),
    "Requires the frozen six-member panel",
)
class ExperimentTest(unittest.TestCase):
    def test_pairing_and_component_consistency(self):
        slots, summary = audit(ROOT)
        self.assertEqual(summary["parents"], 48)
        self.assertTrue(all(slots["full", i] for i in range(48)))
        specs = [schedule(ROOT, arm) for arm in ARMS]
        for base, *others in zip(*(s["cards"] for s in specs), strict=True):
            original = specs[0]["teams"][base[0]]
            foe = specs[0]["teams"][base[1]]
            for arm, card in zip(specs[1:-1], others[:-1], strict=True):
                self.assertEqual((arm["teams"][card[1]], card[2]), (foe, base[2]))
            left, right, seed = others[-1]
            self.assertEqual(specs[-1]["teams"][right], original)
            self.assertEqual(
                specs[-1]["teams"][left], specs[-2]["teams"][others[-2][0]]
            )
            self.assertNotEqual(seed, base[2])

    def test_prefix_and_no_future_reply(self):
        p = read(ROOT / "plan.json")
        games = read(ROOT / "practice/000.json")
        actor = games[0]["states"][0]["actor"]
        contexts = positions(games, actor)[:1]
        original = p["original"][0]
        alt = copy.deepcopy(games)
        # Change the realized simultaneous response and all subsequent actions.
        i, state = contexts[0]
        alt[i]["history"][state["at"] :] = [["unused", "unused"]]
        before = score([original], games, contexts, used=set())
        self.assertTrue(before[0][0])
        self.assertEqual(before, score([original], alt, contexts, used=set()))
        bad = [(i, dict(state, board="mismatch"))]
        with self.assertRaisesRegex(ValueError, "diverged"):
            list(replay(resources()[0].dex, original, games, bad, verify=True))

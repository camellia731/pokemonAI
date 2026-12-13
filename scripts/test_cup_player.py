"""Scheduled player practice stays outside both mini-cup score panels."""

import unittest

from pokezero.cup_player import TASKS, schedule


class CupPlayerTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "seed": 42,
            "train": [
                {"task": task, "teams": [f"{task}-{i}"], "panel": [f"foe-{i}"], "seeds": [i]}
                for task in TASKS
                for i in range(3)
            ],
            "test": [
                {"task": task, "teams": ["held-out"], "panel": ["unseen"], "seeds": [2**30]}
                for task in TASKS
            ],
        }

    def test_balanced_pairs_from_train_only(self):
        games = schedule(self.plan, 2)
        self.assertEqual(games, schedule(self.plan | {"test": []}, 2))
        self.assertEqual(len(games), 4 * len(TASKS))
        seeds = set()
        for i, task in enumerate(TASKS):
            teams = set()
            for j in (4 * i, 4 * i + 2):
                own, foe, seed = games[j]
                self.assertEqual(games[j + 1], [foe, own, seed])
                self.assertIn((own, foe), [(f"{task}-{k}", f"foe-{k}") for k in range(3)])
                self.assertTrue(2**31 <= seed < 2**32)
                seeds.add(seed)
                teams.add(own)
            self.assertEqual(len(teams), 2)
        self.assertEqual(len(seeds), 2 * len(TASKS))

    def test_never_borrow_from_test(self):
        with self.assertRaises(ValueError):
            schedule(self.plan, 4)
        with self.assertRaises(ValueError):
            schedule(self.plan, 0)

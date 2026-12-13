"""Meta-learning invariants and public-only team encoding."""

import unittest
from random import Random

import torch

from pokezero.cup_builder import CupBuilder, adapt, audit, encode, outcomes
from pokezero.cycle_runner import files_at, read
from pokezero.mini_cup import INPUT, POOL, engine, variants


class BuilderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        self.x = torch.randn(2, 5, 6, 12)
        self.v = torch.randn(2, 5)
        self.p = torch.tensor([[1.0, -1.0], [-1.0, 0.0]])
        self.model = CupBuilder(12, width=8)

    def test_seats_repeat_and_probe_order(self):
        cup = {"panel": [1, 2], "teams": [1, 2], "seeds": list(range(6))}
        # practice: WW,LD. audit 1: LL,WW,WD,DL. audit 2: WW,WL,DD,LD.
        p, y = outcomes(cup, "WWLDLLWWWDDLWWWLDDLD", 1)
        torch.testing.assert_close(p, torch.tensor([[1.0], [-0.5]]))
        torch.testing.assert_close(y, torch.tensor([[0.0, 0.25], [0.5, -0.5]]))
        for bad in ("W" * 19, "W" * 21, "W" * 19 + "X"):
            with self.assertRaises(ValueError):
                outcomes(cup, bad, 1)

    def test_order_and_feedback(self):
        y = self.model(self.x, self.v, self.p)
        perm = [1, 0, 4, 2, 3]
        other = self.model(self.x.flip(0, 2)[:, perm], self.v.flip(0)[:, perm], self.p.flip(0, 1))
        torch.testing.assert_close(y.flip(0)[:, perm], other)
        y.sum().backward()
        self.assertGreater(float(self.model.similarity.weight.grad.abs().sum()), 0)
        self.assertFalse(torch.equal(y[:, 2:], self.model(self.x, self.v, -self.p)[:, 2:]))
        with self.assertRaises(ValueError):
            self.model(self.x, self.v, self.p[:1])

    def test_no_feedback_from_future(self):
        results = torch.rand(2, 5)

        def run(target):
            return audit(self.model, (self.x, self.v), self.p, target, all_trials=results)

        a, b = run(self.v), run(-self.v)
        self.assertEqual(a["picks"], b["picks"])
        self.assertEqual(a["trace"], b["trace"])
        self.assertNotEqual(a["scores"], b["scores"])
        self.assertEqual(len({r["tried"] for r in a["trace"]}), 2)
        self.assertEqual(a["trace"][0]["tried"], a["picks"]["builder_0"])
        self.assertEqual(a["picks"]["builder_0"], adapt(self.model, self.x, self.v, 0, None)[0])
        with self.assertRaises(ValueError):
            adapt(self.model, self.x, self.v, 6, None)

    def test_value_control_measures_only_its_leaders(self):
        v = torch.tensor([[0.0, 0.0, 1.0, -1.0, -1.0], [0.0, 1.0, 1.0, 1.0, -1.0]])
        replies = {2: torch.tensor([1.0, -1.0]), 1: torch.tensor([1.0, 1.0])}
        best, steps = adapt(None, self.x, v, 2, replies.__getitem__)
        self.assertEqual([step["tried"] for step in steps], [2, 1])
        self.assertEqual(best, 1)

    def test_private_foe_moves_do_not_reach_builder(self):
        files = files_at(INPUT)
        if not all(p.is_file() for p in (POOL, *files.values())):
            self.skipTest("Requires pilot inputs")
        own, foe = read(POOL)["history"][:2]
        changed = variants(Random(0), foe.split("]"), read(files["format_json"])["learnsets"])[-1]
        self.assertNotEqual(foe, changed)
        x, v = encode(*engine(files), [own], [foe, changed])
        torch.testing.assert_close(x[0], x[1])
        torch.testing.assert_close(v[0], v[1])

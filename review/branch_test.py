"""Unit checks of pairing and legal, one-sided edits. Run python -m unittest review.branch_test."""

import unittest

from review.branch_probe import Edit, choose, divergence


def frame(ours, foe, events=()):
    return (1, {"us": ("a", "action", ours), "foe": ("b", "action", foe)}, events)


class ReplayTest(unittest.TestCase):
    def test_decision_precedes_events(self):
        donor = [frame("move x", "move y", ["one"])]
        case = [frame("move x", "move z", ["two"])]
        self.assertEqual(
            divergence(donor, case),
            ("decision", Edit(0, 1, "foe", "b", "action", "move z", "move y")),
        )
        self.assertEqual(divergence(case, case), ("same", None))

    def test_no_intervention_on_physical_or_ambiguous_changes(self):
        donor = [frame("a", "b", ["first"])]
        self.assertEqual(divergence(donor, [frame("a", "b", ["second"])])[0], "event")
        self.assertEqual(divergence(donor, [frame("x", "y")])[0], "simultaneous")
        self.assertEqual(divergence(donor, [])[0], "flow")

    def test_reordered_moves_and_illegal_target(self):
        request = {
            "side": {"pokemon": [{"ident": "p2: a"}, {"ident": "p2: b"}]},
            "active": [{"moves": [{"id": "y"}, {"id": "x"}]}],
        }
        script = [Edit(0, 1, "foe", "a", "action", "switch b", "move x")]
        picks = ["switch 2", "move 2", "move 1"]
        action = choose(1, 0, "foe", request, picks, 0, script)
        self.assertEqual(action, (1, ("a", "action", "move x"), "applied"))
        missing = choose(1, 0, "foe", request, picks[:1], 0, script)
        self.assertEqual(missing, (0, ("a", "action", "switch b"), "unavailable"))
        for key in [(1, 0, "us"), (2, 1, "foe")]:
            self.assertEqual(choose(*key, request, picks, 0, script)[2], None)
        request["forceSwitch"] = [True]
        self.assertEqual(choose(1, 0, "foe", request, picks, 0, script)[2], None)

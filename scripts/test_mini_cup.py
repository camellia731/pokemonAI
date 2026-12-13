"""Check miniature tournament generation and fixtures without running any battles."""

import unittest
from itertools import combinations, product

import ninjask
from pokezero.cycle_candidates import _legal, _sets
from pokezero.cycle_runner import files_at, read
from pokezero.mini_cup import INPUT, POOL, RENTALS, cards, design
from pokezero.teams import FormatHelper


class MiniCupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = files_at(INPUT)
        if not all(p.is_file() for p in (POOL, RENTALS, *cls.files.values())):
            raise unittest.SkipTest("Requires local rental pools and pilot inputs")
        fmt = cls.files["format_json"]
        cls.helper = FormatHelper(read(fmt), ninjask.Dex.load(str(fmt)))
        cls.options = {"seed": 7021, "test": 3, "foes": 2, "practice": 4, "repeats": 2}
        cls.plan = design(cls.files, train=3, **cls.options)

    def test_base_species_isolation_including_opponents(self):
        held_out = set(self.plan["held_out"])
        for split in ("train", "test"):
            for cup in self.plan[split]:
                for team in cup["teams"] + cup["panel"]:
                    sets = _sets(team)
                    self.assertTrue(_legal(self.helper, team, sets))
                    for species, *_ in sets:
                        base = self.helper.base_species_key(species)
                        self.assertEqual(base in held_out, split == "test")

    def test_three_task_spaces(self):
        rental, moves, mix = self.plan["test"]
        self.assertEqual([r["task"] for r in self.plan["test"]], ["rental", "moves", "mix"])
        rosters = [frozenset(_sets(t)) for t in rental["teams"]]
        eight = set().union(*rosters)
        self.assertEqual(len(eight), 8)
        self.assertEqual(len(rosters), 28)
        self.assertEqual(set(rosters), {frozenset(six) for six in combinations(eight, 6)})

        rows = [tuple(_sets(t)) for t in moves["teams"]]
        slots = [set(column) for column in zip(*rows, strict=True)]
        self.assertEqual(sorted(map(len, slots)), [1, 1, 1, 1, 3, 3])
        self.assertEqual(set(rows), set(product(*slots)))
        for options in slots:
            for a, b in combinations(options, 2):
                self.assertEqual(a[:3] + a[4:], b[:3] + b[4:])
                self.assertEqual(len(set(a[3]) ^ set(b[3])), 2)
        self.assertEqual(len({frozenset(_sets(t)) for t in mix["teams"]}), 9)

    def test_common_seeds_within_round_only(self):
        used = set()
        for cup in self.plan["train"] + self.plan["test"]:
            self.assertEqual(len(cup["panel"]), self.options["foes"])
            schedule = iter(cards(cup, self.plan["practice"]))
            seeds = iter(cup["seeds"])
            for r in range(1 + self.options["repeats"]):
                panel = [(foe, next(seeds)) for foe in cup["panel"]]
                for _, seed in panel:
                    self.assertNotIn(seed, used)
                    used.add(seed)
                teams = cup["teams"] if r else cup["teams"][: self.plan["practice"]]
                for team in teams:
                    for foe, seed in panel:
                        self.assertEqual(next(schedule), (team, foe, seed))
            self.assertIsNone(next(seeds, None))
            self.assertIsNone(next(schedule, None))

    def test_test_cups_do_not_depend_on_training_count(self):
        larger = design(self.files, train=6, **self.options)
        self.assertEqual(larger["held_out"], self.plan["held_out"])
        self.assertEqual(larger["test"], self.plan["test"])

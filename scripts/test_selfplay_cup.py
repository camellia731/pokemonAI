"""Conservation of cup results and compatibility of self-play checkpoints."""

import gzip
import json
import unittest
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from experiments.cycle_live.selfplay_report import first_search
from pokezero import selfplay_cup as cup
from pokezero.cycle_runner import files_at, read
from pokezero.mini_cup import INPUT


class SelfPlayTests(unittest.TestCase):
    def test_balanced_shuffle(self):
        expected = list(product(cup.FORMATS, [False, True]))
        for start in range(0, 32, 8):
            self.assertCountEqual(
                [cup.schedule(11, i) for i in range(start, start + 8)], expected
            )
        for label, lower, upper in (
            ("pair", 16, 32),
            ("trio", 16, 64),
            ("limited", 24, 318),
            ("open", 319, 319),
        ):
            for pool in cup.menus(list(range(319)), label, 16, Random(12)):
                self.assertTrue(lower <= len(pool) <= upper)
                self.assertEqual(len(pool), len(set(pool)))

    def test_search_rotation(self):
        rounds = []
        for start in range(0, 32, 8):
            selected = [
                cup.schedule(91, step)
                for step in range(start, start + 8)
                if cup.search_round(step, *cup.schedule(91, step))
            ]
            self.assertEqual(len(selected), 1)
            rounds.extend(selected)
        self.assertCountEqual(rounds, list(product(["limited", "open"], [False, True])))

    def test_search_results_replace_raw_scores(self):
        def search(cards):
            self.assertEqual(len(cards), 6)
            self.assertEqual(
                [(x, y) for x, y, _ in cards],
                [
                    ("a", "b"),
                    ("a", "c"),
                    ("a", "d"),
                    ("b", "c"),
                    ("b", "d"),
                    ("c", "d"),
                ],
            )
            return "WW" * 6

        with (
            patch.object(cup, "draft", return_value=(list("abcd"), list("ABCD"))),
            patch.object(cup, "play_pairs") as raw,
            patch.object(cup, "update_policy", return_value=True) as update,
        ):
            row = cup.train_step(
                None,
                None,
                None,
                None,
                None,
                list(range(319)),
                "open",
                None,
                1,
                Random(22),
                search=search,
            )
        raw.assert_not_called()
        self.assertEqual(
            update.call_args.args[-1], [["WWWWWW", "LLWWWW", "LLLLWW", "LLLLLL"]]
        )
        self.assertEqual(row["informative"], 1)

    def test_seats_and_effect_of_opposite_side(self):
        with patch.object(cup, "play", return_value=("WLDD", [])) as play:
            line = cup.play_pairs(None, None, [("a", "b", 1), ("c", "d", 2)])
        self.assertEqual(line, "WLDD")
        self.assertEqual(
            play.call_args.args[1],
            [("a", "b", 1), ("b", "a", 1), ("c", "d", 2), ("d", "c", 2)],
        )
        # 01 02 03 12 13 23
        self.assertEqual(
            cup.standings("WWLLDXWLWLLL", 4), ["WWLLDX", "LLWLWL", "WWLWLL", "DXLWWW"]
        )
        for n in (4, 5):
            outcomes = cup.standings("WW" * (n * (n - 1) // 2), n)
            self.assertEqual(
                [r.count("W") for r in outcomes], list(range(2 * (n - 1), -1, -2))
            )
            self.assertAlmostEqual(sum(cup.points(r) for r in outcomes), n / 2)
        for bad in ("W" * 11, "W" * 13, "?" * 12):
            with self.assertRaises(ValueError):
                cup.standings(bad, 4)

    def test_matched_first_search_requires_common_teams_and_seeds(self):
        with TemporaryDirectory() as tmp:
            mixed, raw = (Path(tmp) / name for name in ("mixed", "raw"))
            for folder in (mixed, raw):
                (folder / "step-0008").mkdir(parents=True)
                plan = {"steps": 8, "batch": 1}
                if folder == mixed:
                    plan["search_workers"] = 2
                (folder / "plan.json").write_text(json.dumps(plan))
            row = {
                "teams": [list("abcd")],
                "start": 91,
                "format": "open",
                "guest": None,
                "step": 0,
            }

            def write(folder, data):
                with gzip.open(folder / "step-0008/games.jsonl.gz", "wt") as f:
                    f.write(json.dumps(data))

            write(raw, dict(row, games="L" * 12))
            write(mixed, dict(row, games="W" * 12, search=True))
            comparison = first_search(mixed, raw)
            self.assertEqual(comparison["opposite_advantages"], 4)
            self.assertEqual(comparison["opposite_winners"], 12)
            self.assertEqual(comparison["disjoint_leaders"], 1)
            write(mixed, dict(row, games="D" * 12, search=True))
            self.assertEqual(first_search(mixed, raw)["opposite_advantages"], 0)
            self.assertEqual(first_search(mixed, raw)["disjoint_leaders"], 0)
            for change in ({"start": 92}, {"teams": [list("abce")]}):
                write(raw, dict(row | change, games="L" * 12))
                with self.assertRaisesRegex(ValueError, "Different teams or seeds"):
                    first_search(mixed, raw)

    def test_guest_never_receives_gradient(self):
        # All current proposals beat the guest, and draw against each other.
        def fake_draft(model, index, dex, worlds, size, seed):
            return [model] * len(worlds), [model] * len(worlds)

        line = "DDDDDDWWDDDDWWDDWWWW"
        with (
            patch.object(cup, "draft", fake_draft),
            patch.object(cup, "play_pairs", return_value=line),
            patch.object(cup, "update_policy", return_value=False) as update,
        ):
            row = cup.train_step(
                "new",
                None,
                None,
                None,
                None,
                list(range(319)),
                "open",
                "old",
                1,
                Random(1),
            )
        self.assertEqual(row["teams"][0], ["new"] * 4 + ["old"])
        self.assertEqual(update.call_args.args[-2], ["new"] * 4)
        self.assertEqual(update.call_args.args[-1], [["DDDDDDWW"] * 4])
        self.assertEqual(row["informative"], 0)

    def test_resume_real_model(self):
        if not all(
            p.exists() for p in (*files_at(INPUT).values(), INPUT / "drafter.pt")
        ):
            self.skipTest("Requires local paired003 inputs")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        cfg = {"seed": 19320, "batch": 2, "test": 2, "steps": 8, "lr": 0.0001}
        with TemporaryDirectory() as tmp:
            parent = None
            previous_updates = 0
            for start in (0, 8):
                dest = Path(tmp) / str(start + 8)
                stats = cup.train_block(INPUT, dest, parent, cfg, start, "cpu")
                self.assertEqual((stats["cups"], stats["games"]), (16, 256))
                with gzip.open(dest / "games.jsonl.gz", "rt", encoding="utf8") as f:
                    rows = [json.loads(line) for line in f]
                self.assertEqual(
                    [r["step"] for r in rows], list(range(start, start + 8))
                )
                self.assertEqual(sum(r["guest"] is not None for r in rows), 4)
                previous_updates += stats["updates"]
                state = torch.load(
                    dest / "optim.pt", weights_only=True, map_location="cpu"
                )["state"]
                self.assertEqual(
                    {int(v["step"]) for v in state.values()}, {previous_updates}
                )
                initial = read(Path(tmp) / "8" / "initial.json")
                for fmt, report in read(dest / "eval.json").items():
                    self.assertEqual(report["opponents"], initial[fmt]["opponents"])
                    self.assertEqual(report["start"], initial[fmt]["start"])
                    self.assertGreaterEqual(report["start"], 2**30)
                    self.assertEqual(len(report["games"]), 4)
                parent = dest

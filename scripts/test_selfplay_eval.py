"""Exercise both seats, team reuse, pilot assignment and paired inference locally."""

import json
import unittest
from concurrent.futures import Future
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from experiments.cycle_live import selfplay_duels as duels
from experiments.cycle_live.selfplay_report import compare_search
from experiments.cycle_live.selfplay_series import legs, usage
from pokezero import cycle_matches, selfplay_eval
from pokezero.cycle_runner import files_at, freeze, hashes, read


class CrossoverTest(unittest.TestCase):
    def test_round_robin_and_actual_selections(self):
        plan = {
            "duels": [2, 4, 6, 8],
            "without_five": True,
            "inputs": {},
            "pilots": {"0": "base"},
            "n": 1,
            "start": 100,
        }
        pairs = list(duels.fixtures(plan))
        self.assertEqual(len(pairs), 11)
        self.assertEqual(len({(g, h) for _, g, h, mode in pairs if mode == "open"}), 10)
        self.assertEqual(pairs[-1][1:], (8, 0, "limited"))
        # Team order is stable. A takes the second seat and a different trio in leg 2.
        left = "garchomp]golisopod]archaludon]a]b]c"
        right = "d]e]f]g]h]i"
        teams = {"open": {"8": [left], "0": [right]}}
        spec = duels.schedule(plan, teams, 8, 0, "open")
        rows = [
            {
                "id": 0,
                "seed": 100,
                "scores": [1, 0.5],
                "completed": [True, False],
                "brought": [[[2, 0, 1], [3, 5, 4]], [[4, 3, 2], [0, 1, 2]]],
            }
        ]
        stats = usage(list(legs(spec, rows, [0])))
        self.assertEqual(stats["trios"], 2)
        self.assertEqual(stats["groups"]["five"], {"points": 1, "games": 1})
        self.assertEqual(stats["groups"]["other"], {"points": 0.5, "games": 1})
        self.assertNotIn("d", stats["forms"])
        for red, blue in ((left, right), (right, left)):
            with self.assertRaisesRegex(ValueError, "excluded form"):
                duels.schedule(
                    plan, {"limited": {"8": [red], "0": [blue]}}, 8, 0, "limited"
                )

    def test_paired_evidence(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old, new, control, out = [
                root / name for name in ("old", "new", "raw", "out")
            ]
            for file in [
                *files_at(old).values(),
                new / "player.pt",
                *(p / "drafter.pt" for p in (old, new, control)),
            ]:
                file.parent.mkdir(exist_ok=True)
                file.write_bytes(str(file).encode())

            def run_batch(fn, cards, keep_team):
                self.assertIs(fn, cycle_matches._run_batch)
                self.assertTrue(keep_team)
                args = executor.call_args.kwargs["initargs"][0]
                self.assertEqual(args["model_b_path"], str(old / "player.pt"))
                challenger = args["model_a_path"] == str(new / "player.pt")
                rows = []
                for c in cards:
                    self.assertEqual(c["t1"][1], c["t2"][1])
                    self.assertEqual(c["t2"][0], "F")
                    self.assertEqual(
                        c["seed"],
                        read(out / "manifest.json")["start"] + int(c["t1"][1]),
                    )
                    scores = {"A": [1, 0], "B": [1, 1], "C": [0, 0]}[c["t1"][0]]
                    rows.append(
                        {
                            "id": c["pair_id"],
                            "seed": c["seed"],
                            "scores": [1, 0] if challenger else scores,
                            "completed": [True, True],
                            "brought": [[[0, 1, 2]] * 2] * 2,
                        }
                    )
                result = Future()
                result.set_result(rows)
                return result

            with (
                patch.object(cycle_matches, "ProcessPoolExecutor") as executor,
                patch.object(
                    selfplay_eval,
                    "_teams",
                    side_effect=[
                        ["A0", "A1"],
                        ["B0", "B1"],
                        ["C0", "B1"],
                        ["F0", "F1"],
                    ],
                ) as draw,
            ):
                executor.return_value.__enter__.return_value.submit.side_effect = (
                    run_batch
                )
                result = selfplay_eval.evaluate(
                    old, new, out, seed=3, n=2, control=control
                )
                self.assertEqual(executor.call_count, 2)
                seeds = [call.args[3] for call in draw.call_args_list]
                self.assertEqual(len(set(seeds[:3])), 1)
                self.assertNotEqual(seeds[0], seeds[3])
            self.assertEqual(result, selfplay_eval.verify(out))
            self.assertEqual(result["games"], 18)  # One control pairing reused B1.
            self.assertEqual(result["effects"]["drafter-old"]["interval"], [0.5, 0.5])
            self.assertEqual(result["effects"]["drafter-control"]["mean"], 0.5)
            self.assertEqual(result["effects"]["joint-drafter"]["mean"], -0.5)
            self.assertEqual(result["effects"]["joint-old"]["mean"], 0.0)
            later = copytree(out, root / "later")
            plan, teams, scores = (
                read(later / f"{k}.json") for k in ("manifest", "teams", "scores")
            )
            scores["player"][2]["scores"] = [1, 1]
            scores["player"][3]["scores"] = [0, 0]
            for key, data in (
                ("scores", scores),
                ("summary", selfplay_eval.summarize(plan, teams, scores)),
            ):
                (later / f"{key}.json").write_text(json.dumps(data), encoding="utf8")
            for path in (out, later):
                freeze(
                    path / "receipt.json",
                    {"outputs": hashes({f.name: f for f in path.glob("*.json")})},
                )
            change = compare_search(out, later)
            self.assertEqual(change["joint"]["interval"], [-0.5, 0.5])
            self.assertEqual(change["joint"]["improved"], 1)
            self.assertEqual(change["joint"]["declined"], 1)
            self.assertEqual(change["control"]["tied"], 2)
            (out / "summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Changed Search"):
                compare_search(out, later)
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                selfplay_eval.verify(out)

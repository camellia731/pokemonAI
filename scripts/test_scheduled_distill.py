"""Locked Search teaching games, including paired seeds across worker chunks."""

import unittest
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero import search_distill as collector
from pokezero.search import SearchConfig

ROOT = Path(__file__).resolve().parents[1]
CYCLE = ROOT / "artifacts/phase4/cycle02"
FORMAT = ROOT / "artifacts/gen9championsbssregmd.json"
EMBEDDINGS = ROOT / "experiments/cycle03/inputs/target.npz"
CHECKPOINT = CYCLE / "player/gen_02/distilled.pt"
TEAMS = CYCLE / "psro/evolved_teams.txt"


class ScheduledDistillTests(unittest.TestCase):
    def setUp(self):
        self.common = {
            "human_teams": [],
            "ai_teams": [],
            "device": torch.device("cpu"),
            "seed": 200,
            "search_cfg": SearchConfig(
                worlds=1,
                preview_worlds=1,
                preview_max_me=8,
                preview_max_opp=2,
                max_me_actions=2,
                max_opp_actions=2,
                preview_rollout_turns=2,
            ),
            "opponent_search_ratio": 1.0,
            "parallel_games": 3,
            "preview_n_env": 256,
            "play_temp": 0.35,
            "turn_limit": 2,
            "log_every": 0,
        }
        self.worker = {
            "checkpoint_path": CHECKPOINT,
            "format_json_path": FORMAT,
            "embeddings_path": EMBEDDINGS,
            "n_workers": 2,
        }

    def test_invalid_schedules_rejected_before_loading(self):
        args = dict(self.common, match_schedule=[("a", "b", 42)], n_games=1)
        for change in (
            {"n_games": 2},
            {"match_schedule": []},
            {"match_schedule": [("", "b", 0)]},
            {"match_schedule": [("a", "b", -1)]},
            {"match_schedule": [("a", "b", 2**64)]},
            {"opponent_search_ratio": 0.5},
            {"set_shuffle_prob": 0.1},
            {"slot_swap_prob": 1},
            {"use_set_catalog": True},
            {"turn_limit": 0},
            {"search_cfg": SearchConfig(ply=0)},
            {"search_cfg": SearchConfig(preview_search=False)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collector.collect_search_distill_data_multiprocess(
                    **self.worker, **(args | change)
                )

    def load_single(self):
        if not all(p.is_file() for p in (FORMAT, EMBEDDINGS, CHECKPOINT, TEAMS)):
            self.skipTest(
                "Needs local Cycle 02 checkpoint, embeddings, format and teams"
            )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        teams = TEAMS.read_text(encoding="utf-8-sig").splitlines()
        teacher, _ = collector.load_checkpoint(
            CHECKPOINT, map_location="cpu", npz_path=EMBEDDINGS
        )
        return teams, {
            "battle_cls": ninjask.Battle,
            "tracker_cls": ninjask.Tracker,
            "batch_cls": ninjask.Batch,
            "dex": ninjask.Dex.load(str(FORMAT)),
            "format_data": collector.load_format_json(FORMAT),
            "teacher_model": teacher,
        }

    def test_swapped_seats_same_seed_in_multiple_workers(self):
        teams, single = self.load_single()
        a, b, c = teams[:3]
        cards = [(a, b, 601), (b, a, 601), (a, c, 602)]
        args = dict(self.common, match_schedule=cards, n_games=len(cards))
        ref_buf, ref = collector.collect_search_distill_data(**single, **args)
        buf, stats = collector.collect_search_distill_data_multiprocess(
            **self.worker, **args
        )
        self.assertGreater(buf.size, 0)
        self.assertEqual(stats["intact_games"], len(cards))
        self.assertEqual(stats["both_search_games"], len(cards))
        self.assertEqual(stats["preview_searched"], 2 * len(cards))
        self.assertEqual(stats["augmented_teams"], 0)
        self.assertEqual(stats["search_vs_raw_games"], 0)
        rows = stats["scheduled_results"]
        self.assertEqual(rows, ref["scheduled_results"])
        self.assertEqual([r["seed"] for r in rows], [601, 601, 602])
        for row in rows:
            self.assertEqual(row["status"], "turn_limit")
            self.assertFalse(row["completed"])
            self.assertIsNone(row["winner_side"])
            for side in ("p1", "p2"):
                slots = row[f"{side}_brought"]
                self.assertEqual(len(set(slots)), 3)
                self.assertTrue(set(slots) <= set(range(6)))
                self.assertNotIn(f"{side}_team", row)
        # The same games with different worker batch sizes must preserve observation order.
        np.testing.assert_array_equal(
            buf.to_numpy_dict()["ids"], ref_buf.to_numpy_dict()["ids"]
        )
        args["match_schedule"] = cards[::-1]
        _, reversed_stats = collector.collect_search_distill_data(**single, **args)
        self.assertEqual(rows, reversed_stats["scheduled_results"][::-1])

    def test_completed_game_and_unscheduled_path(self):
        teams, single = self.load_single()
        args = dict(
            self.common,
            n_games=1,
            turn_limit=120,
            match_schedule=[(teams[0], teams[1], 600)],
        )
        _, stats = collector.collect_search_distill_data(**single, **args)
        (row,) = stats["scheduled_results"]
        self.assertTrue(row["completed"])
        self.assertEqual(row["status"], "finished")
        self.assertIn(row["winner_side"], ("p1", "p2", None))
        args = dict(self.common, n_games=1, opponent_search_ratio=0.0, ai_teams=teams)
        _, stats = collector.collect_search_distill_data(**single, **args)
        self.assertNotIn("scheduled_results", stats)
        self.assertEqual(stats["search_vs_raw_games"], 1)


if __name__ == "__main__":
    unittest.main()

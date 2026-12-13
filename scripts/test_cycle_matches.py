"""Check both crossover conventions and integrity of Search traces."""

import hashlib
import json
import unittest
from pathlib import Path

from pokezero.cycle_matches import TURN_LIMIT, _records, battle

ROOT = Path(__file__).resolve().parents[1]
CYCLE = ROOT / "artifacts/phase4/cycle02"
TEAMS = CYCLE / "psro/evolved_teams.txt"
FILES = {
    "player": CYCLE / "player/gen_02/distilled.pt",
    "embeddings": ROOT / "experiments/cycle03/inputs/target.npz",
    "format_json": ROOT / "artifacts/gen9championsbssregmd.json",
}


class CycleMatchesTests(unittest.TestCase):
    def _spec(self):
        if not all(p.is_file() for p in (TEAMS, *FILES.values())):
            self.skipTest("Needs local Cycle 02 player, teams, format and embeddings")
        a, b = TEAMS.read_text(encoding="utf-8-sig").splitlines()[:2]
        return {
            "phase": "test",
            "worlds": 6,
            "teams": {"a": a, "b": b},
            "cards": [["a", "b", 601]],
            "hashes": {
                k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in FILES.items()
            },
        }

    def test_team_and_mirror_search(self):
        spec = self._spec()
        spec["cards"].append(["a", "a", 602])
        records = battle(FILES, spec, device="cpu", workers=2)
        self.assertEqual([r["id"] for r in records], [0, 1])
        self.assertEqual([r["seed"] for r in records], [601, 602])
        self.assertEqual(records, json.loads(json.dumps(records)))
        for row in records:
            self.assertEqual(row["completed"], [True, True])
            self.assertEqual(len(row["brought"]), 2)
            for traces in row["brought"]:
                self.assertEqual(len(traces), 2)
                self.assertTrue(all(len(set(s)) == 3 for s in traces))
        # Identical teams, models and seeds reproduce the same game with labels exchanged.
        self.check_identical_models(records[1])

    def check_identical_models(self, row):
        self.assertEqual(sum(row["scores"]), 1.0)
        self.assertEqual(row["brought"][0], row["brought"][1][::-1])

    def test_challenger_swaps_models_only(self):
        spec = self._spec()
        records = battle(
            FILES, spec, device="cpu", workers=1, challenger=FILES["player"]
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["completed"], [True, True])
        self.check_identical_models(records[0])

    def test_bad_plan_rejected_before_spawn(self):
        spec = self._spec()
        for change in (
            {"worlds": 2},
            {"cards": []},
            {"cards": [["a", "missing", 1]]},
            {"cards": [["a", "b", -1]]},
            {"cards": [["a", "b", 2**31]]},
            {"hashes": spec["hashes"] | {"player": "bad"}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                battle(FILES, spec | change, device="cpu", workers=1)


class MatchRecordsTests(unittest.TestCase):
    def setUp(self):
        self.cards = [{"pair_id": 8, "seed": 5}]
        self.stats = {
            k: {"games": 2, "pv_searched": 2, "bt_searched": 10} for k in ("A", "B")
        }
        self.games = [
            {
                "pair_id": 8,
                "seed": 5,
                "leg": i,
                "winner_side": "p1",
                "completed": True,
                "turns": 8,
            }
            for i in (0, 1)
        ]
        self.previews = [
            [{"pair_id": 8, "leg": i, "slots": [offset, 2, 3]} for i in (0, 1)]
            for offset in (0, 1)
        ]

    def rows(self, scores):
        return _records(self.cards, {8: scores}, self.stats, self.games, self.previews)

    def test_leg_perspective_and_scoring(self):
        (row,) = self.rows([1.0, 0.0])
        self.assertEqual(row["brought"], [[[0, 2, 3]] * 2, [[1, 2, 3]] * 2])
        with self.assertRaisesRegex(RuntimeError, "model A"):
            self.rows([1.0, 1.0])
        with self.assertRaisesRegex(RuntimeError, "Incomplete scores"):
            self.rows([1.0])

    def test_draw_and_turn_limit(self):
        self.games[0]["winner_side"] = None
        self.games[1].update(winner_side=None, completed=False, turns=TURN_LIMIT)
        (row,) = self.rows([0.5, 0.5])
        self.assertEqual(row["completed"], [True, False])
        self.games[1]["turns"] -= 1
        with self.assertRaisesRegex(RuntimeError, "battle stop"):
            self.rows([0.5, 0.5])

    def test_incomplete_search(self):
        self.stats["B"]["bt_searched"] = 0
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.rows([1.0, 0.0])
        self.stats["B"]["bt_searched"] = 5
        self.stats["A"]["pv_searched"] = 1
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.rows([1.0, 0.0])

    def test_invalid_preview(self):
        self.previews[1][0]["slots"] = [5, 5, 1]
        with self.assertRaisesRegex(RuntimeError, "Invalid preview"):
            self.rows([1.0, 0.0])
        self.previews[1].pop()
        with self.assertRaisesRegex(RuntimeError, "leg"):
            self.rows([1.0, 0.0])


if __name__ == "__main__":
    unittest.main()

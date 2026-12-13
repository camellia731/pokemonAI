"""Coverage of the singles Drafter curriculum and paired held-out tests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch

import ninjask
from pokezero import direct_draft, duo_draft
from pokezero import duo_cup as cup
from pokezero.cup_match import practice_pick, schedule, summarize
from pokezero.cycle_runner import files_at
from pokezero.duo_battle import duo_files, validate_pair, validate_team
from pokezero.mini_cup import INPUT, POOL, RENTALS
from pokezero.teams import (
    parse_packed_team,
    parse_showdown_paste,
    serialize_packed_team,
)


class DuoTests(unittest.TestCase):
    def test_practice_proposals_share_panel_and_seed(self):
        exe = Mock()
        exe.map.return_value = ["LWLL", "WWWL", "LWWW"]
        chosen, _ = practice_pick(exe, ["a", "b", "c"], ["x", "y"], 42)
        self.assertEqual(chosen, 1)
        self.assertEqual(
            exe.map.call_args.args[1],
            [[(team, "x", 42), (team, "y", 43)] for team in "abc"],
        )
        exe.map.return_value = ["WW"]
        with self.assertRaises(ValueError):
            practice_pick(exe, ["a"], ["x", "y"], 42)

    def test_direct_duel_and_representatives_preserve_orientation(self):
        data = {
            "before": {"teams": ["a", "b"], "selected": 1},
            "after": {"teams": ["c", "d"], "selected": 0},
            "league": ["e", "f"],
        }
        spec = schedule(data, {}, 58)
        t = spec["teams"]
        actual = [(t[a], t[b], seed) for a, b, seed in spec["cards"]]
        self.assertEqual(actual[:2], [("c", "a", 58), ("d", "b", 59)])
        self.assertEqual(
            actual[2:6], [("b", "e", 60), ("c", "e", 60), ("b", "e", 61), ("c", "e", 61)]
        )
        records = [{"scores": [p, p]} for p in [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]
        result = summarize(data, records)
        self.assertEqual(result["direct_after"]["wins"], 2)
        self.assertEqual(result["league_gain"]["mean"], 1.0)

    def test_timeout_scores_half(self):
        self.assertEqual(cup.points("WXDL"), 0.5)
        with self.assertRaises(ValueError):
            cup.points("W?")

    def test_policy_gradient_uses_other_proposals_only(self):
        rows = [["DDDD", "WWLL", "LLWW", "WLWL"], ["WWWW", "LLLL", "WWLL", "WWLL"]]
        torch.testing.assert_close(
            cup.advantages(rows), torch.tensor([0.0] * 4 + [2 / 3, -2 / 3, 0, 0])
        )

    def test_practice_does_not_see_final_results(self):
        def outcomes(exe, dex, helper, cups, slot, teams, *, final=False):
            if final:
                self.assertEqual(teams, [[f"{slot}0", f"{slot}1", f"{1 - slot}0"]])
                return [["WWWW", "LLLL", "DDDD"]], 12
            return [["LLLL", "WWWW", "WWWW", "DDDD"]], 16

        proposals = [([[f"{slot}{j}" for j in range(4)]], [], []) for slot in range(2)]
        with (
            patch.object(cup, "generate", side_effect=proposals),
            patch.object(cup, "games", outcomes),
        ):
            rows, n = cup.evaluate(None, Mock(), [{}], None, None, 7)
        self.assertEqual(n, 56)
        self.assertEqual([r["selected"] for r in rows[0]], [1, 1])
        self.assertEqual([r["best"] for r in rows[0]], ["LLLL", "LLLL"])


class DuoIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = files_at(INPUT)
        if not all(p.is_file() for p in (*files.values(), POOL, RENTALS, INPUT / "drafter.pt")):
            raise unittest.SkipTest("Requires paired003 inputs and legal rental pool")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.index, cls.model = direct_draft.load_drafter(files, INPUT / "drafter.pt", "cpu")
        cls.dex = ninjask.Dex.load(str(duo_files(files, Path(tmp.name))["format_json"]))
        cls.helper = cls.index.helper
        cls.plan = cup.design(cls.helper, cls.dex, seed=89, train=6, test=6)

    def test_pair_holdout_and_panel_isolation(self):
        left = set(self.plan["halves"][0])
        base = self.helper.base_species_key
        seeds = set()
        for split in ("train", "test"):
            for row in self.plan[split]:
                anchors = [parse_packed_team(a)[0] for a in row["anchors"]]
                menu = {base(s) for s in row["menu"]}
                self.assertEqual(len(menu), 15)
                self.assertTrue(menu.isdisjoint(base(a.species) for a in anchors))
                for a in anchors:
                    self.assertEqual(
                        {base(a.species) in left},
                        {((s in left) == (split == "train")) for s in menu},
                    )
                if split == "test":
                    self.assertEqual(len({base(a.species) for a in anchors}), 2)
                    self.assertEqual(anchors[0].item, anchors[1].item)
                enemy = [m.species for team in row["foes"] for m in parse_packed_team(team)]
                self.assertEqual(len(set(map(base, enemy))), 8 if split == "test" else 4)
                self.assertTrue(set(enemy) <= set(row["menu"]))
                for i in range(len(row["foes"])):
                    self.assertNotIn(row["seed"] + i, seeds)
                    seeds.add(row["seed"] + i)
        extra = cup.design(self.helper, self.dex, seed=89, train=9, test=6)
        self.assertEqual(extra["test"], self.plan["test"])

    def test_same_policy_legal_partner_and_replay(self):
        rows = self.plan["test"]
        args = (self.model, self.index, rows, 0, 12)
        partners, worlds, records = cup.generate(*args)
        self.assertEqual(partners, cup.generate(*args)[0])
        for row, sets in zip(rows, partners, strict=True):
            for p in sets:
                self.assertIn(cup.species(p), row["menu"])
                for a in row["anchors"]:
                    validate_pair(self.dex, self.helper, a, p)
        lp = duo_draft.log_probs(self.model, self.index, worlds, records)
        self.assertTrue(torch.isfinite(lp).all() and (lp <= 0).all())
        with torch.no_grad():
            single = duo_draft.log_probs(self.model, self.index, worlds[:1], records[:1])
            torch.testing.assert_close(lp[:1], single, atol=1e-4, rtol=1e-5)
        self.model.zero_grad(set_to_none=True)
        lp.mean().backward()
        for head in (self.model.sp_head, self.model.mv_head):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in head.parameters()), 0.0)
        with self.assertRaises(ValueError):
            duo_draft.log_probs(self.model, self.index, [worlds[0][:-1]], records[:1])
        with self.assertRaises(ValueError):
            duo_draft.propose(
                self.model,
                self.index,
                [rows[0]["anchors"][0]],
                [[worlds[0][0]]],
                12,
            )

    def test_complete_three_and_six_share_the_same_prefix(self):
        worlds = [c["menu"] for c in self.plan["test"]]
        args = self.model, self.index, [""] * len(worlds), worlds, 51
        triples, _ = duo_draft.propose(*args, size=3)
        teams, records = duo_draft.propose(*args, size=6)
        for team, trio, r, world in zip(teams, triples, records, worlds, strict=True):
            self.assertEqual(team, r.packed)
            self.assertEqual("]".join(team.split("]")[:3]), trio)
            validate_team(self.helper.dex, self.helper, team.split("]"), 6)
            paste = duo_draft.team_paste(self.helper, team)
            rebuilt = parse_showdown_paste(paste, self.helper.format_data)
            self.assertEqual(serialize_packed_team(rebuilt), team)
            self.assertEqual([len(slot.prev_allies) for slot in r.slots], list(range(6)))
            self.assertEqual(
                [sum(slot.avail_sp_mask) for slot in r.slots],
                list(range(len(world), len(world) - 6, -1)),
            )
        with torch.no_grad():
            lp = duo_draft.log_probs(self.model, self.index, worlds, records)
            self.assertEqual(len(lp), len(worlds))
            single = duo_draft.log_probs(self.model, self.index, worlds[1:2], records[1:2])
            torch.testing.assert_close(lp[1:2], single, rtol=1e-5, atol=1e-4)
        _, filled = duo_draft.propose(self.model, self.index, triples, worlds, 23, size=6)
        for original, record in zip(triples, filled, strict=True):
            self.assertTrue(record.packed.startswith(original + "]"))
            self.assertEqual([s.team_slot_idx for s in record.slots], [3, 4, 5])
            validate_team(self.helper.dex, self.helper, record.packed.split("]"), 6)
        self.assertTrue(
            torch.isfinite(duo_draft.log_probs(self.model, self.index, worlds, filled)).all()
        )

    def test_native_three_and_six(self):
        for size, choices in ((3, 3), (6, 60)):
            with self.subTest(size=size), TemporaryDirectory() as temp:
                files = duo_files(files_at(INPUT), Path(temp), size)
                dex = ninjask.Dex.load(str(files["format_json"]))
                plan = cup.design(self.helper, dex, seed=7, train=1, test=1, size=size)
                c = plan["test"][0]
                self.assertEqual(len(c["menu"]), 16 if size == 3 else 32)
                self.assertEqual(c["anchors"], [""])
                species = [
                    self.helper.base_species_key(m.species)
                    for foe in c["foes"]
                    for m in parse_packed_team(foe)
                ]
                self.assertEqual(len(set(species)), 4 * size)
                batch = ninjask.Batch(dex, 1)
                batch.reset_many([0], c["foes"][:1], c["foes"][1:2], [32])
                self.assertEqual(len(batch.battle(0).legal_choices("p1")), choices)

    def test_six_heads_only_preserves_backbone_and_spreads(self):
        files = files_at(INPUT)
        index, model = direct_draft.load_drafter(files, INPUT / "drafter.pt", "cpu")
        rows = cup.design(index.helper, index.helper.dex, seed=71, train=1, test=1, size=6)["train"]
        outcomes = [["WWWW", "LLLL", "WWLL", "LLWW"]]
        with TemporaryDirectory() as tmp, patch.object(cup, "games", return_value=(outcomes, 16)):
            cup.train_policy(
                model,
                index,
                rows,
                None,
                index.helper.dex,
                Path(tmp),
                batch=1,
                seed=72,
                lr=0.0001,
                heads_only=True,
            )
            _, saved = direct_draft.load_drafter(files, Path(tmp) / "drafter.pt", "cpu")
        original = self.model.state_dict()
        changed = {k for k, v in saved.state_dict().items() if not torch.equal(v, original[k])}
        expected = {head + "_head.weight" for head in ("sp", "mega", "it", "ab", "mv")}
        self.assertTrue(changed <= expected)
        self.assertIn("sp_head.weight", changed)
        self.assertIn("mv_head.weight", changed)

    def test_open_pool_changes_only_the_menu(self):
        opts = {"seed": 153, "train": 2, "test": 2, "size": 6}
        forms = list(self.index.legal_species)
        limited = cup.design(self.helper, self.helper.dex, **opts)
        full = cup.design(self.helper, self.helper.dex, open_pool=forms, **opts)
        for split in ("train", "test"):
            for c, other in zip(limited[split], full[split], strict=True):
                self.assertEqual(c | {"menu": forms}, other)

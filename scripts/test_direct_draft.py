"""CPU replay tests with the frozen Cycle 02 drafter and current format."""

import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from pokezero import cycle_store
from pokezero.cycle_candidates import _check_roster, _sets
from pokezero.direct_draft import (
    _load,
    complete_team,
    fit_candidate,
    generate,
    main,
    restore_record,
    serialize_record,
)
from pokezero.teambuilder import NeuralTeamDrafter

ROOT = Path(__file__).resolve().parents[1]
PSRO = ROOT / "artifacts/phase4/cycle02/psro"
TEAMS = PSRO / "evolved_teams.txt"
DRAFTER = PSRO / "drafter.pt"
FILES = {
    "format_json": ROOT / "artifacts/gen9championsbssregmd.json",
    "embeddings": ROOT / "experiments/cycle03/inputs/target.npz",
}


class DirectDraftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(p.is_file() for p in (TEAMS, DRAFTER, *FILES.values())):
            raise unittest.SkipTest("Needs local drafter, format, embeddings and teams")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.league = TEAMS.read_text(encoding="utf8").splitlines()[:4]
        cls.args = (cls.league, FILES, DRAFTER)
        cls.index, _ = _load(*cls.args, "cpu")

    def test_generation_and_json_replay(self):
        kwargs = {"seed": 11, "proposals": 4, "counts": {}}
        generated = generate(*self.args, **kwargs)
        self.assertEqual(generated, generate(*self.args, **kwargs))
        pool, origins, records = generated
        _check_roster(self.league + pool)
        self.assertEqual(len(pool), 2 * len(self.league) * 4)
        self.assertEqual(json.loads(json.dumps(origins)), origins)
        exploit = defaultdict(Counter)
        explore = defaultdict(list)
        for team, o, dr in zip(pool, origins, records, strict=True):
            self.assertFalse(self.index.helper.dex.team_problems(team))
            self.assertEqual(
                dr,
                restore_record(
                    json.loads(json.dumps(serialize_record(dr), allow_nan=False))
                ),
            )
            self.assertEqual(team, dr.packed)
            self.assertEqual(o["slots"], [s.team_slot_idx for s in dr.slots])
            before = _sets(self.league[o["parent"]])
            after = _sets(team)
            self.assertEqual(
                {i for i in range(6) if before[i] != after[i]}, set(o["slots"])
            )
            self.assertEqual(
                [len(s.prev_allies) for s in dr.slots],
                list(range(6 - len(dr.slots), 6)),
            )
            if o["kind"] == "exploit":
                exploit[o["parent"]][o["keep_species"]] += 1
                self.assertEqual(
                    [s.free_species for s in dr.slots], [not o["keep_species"]]
                )
            else:
                explore[o["species"]].append(o)
                self.assertEqual(o["anchor"], after[o["slots"][0]][0])
                self.assertEqual(
                    [s.free_species for s in dr.slots], [False, True, True]
                )
        self.assertEqual(len(exploit), len(self.league))
        self.assertEqual(len(explore), len(self.league))
        for counts in exploit.values():
            self.assertEqual(counts, {False: 2, True: 2})
        for rows in explore.values():
            self.assertEqual(rows, [rows[0]] * 4)

    def test_all_six_slots_use_the_same_completion_path(self):
        slots = list(range(6))
        pool, _, records = complete_team(
            *self.args, parent=0, slots=slots, anchor="pelipper", seed=37,
        )
        self.assertEqual(_sets(pool[0])[0][0], "pelipper")
        self.assertFalse(self.index.helper.dex.team_problems(pool[0]))
        self.assertEqual([slot.team_slot_idx for slot in records[0].slots], slots)
        self.assertEqual([len(slot.prev_allies) for slot in records[0].slots], slots)

    def test_rotation_and_least_tried_base(self):
        variants = defaultdict(list)
        for s in self.index.legal_species:
            variants[self.index.helper.base_species_key(s)].append(s)
        self.assertEqual(
            set(self.index.legal_species), set(self.index.helper.base_legal_species)
        )
        multi = next(k for k in variants if len(variants[k]) > 1)
        for n in [0, 1]:
            counts = dict.fromkeys(variants, 2)
            counts[multi] = n
            _, origins, _ = generate(
                self.league[:1], FILES, DRAFTER, seed=91, proposals=2, counts=counts
            )
            self.assertEqual(origins[-1]["anchor"], sorted(variants[multi])[n])

    def test_forced_species_and_selected_slot_bc(self):
        source = torch.load(DRAFTER, map_location="cpu", weights_only=True)
        self.assertNotIn("ditto", source["legal_species_ids"])
        opts = {"parent": 0, "slots": [0], "anchor": "Ditto", "seed": 37}
        pool, _, records = complete_team(*self.args, **opts)
        self.assertEqual(_sets(pool[0])[0][3], ("transform",))
        self.assertFalse(records[0].slots[0].free_species)
        records = [
            restore_record(json.loads(json.dumps(serialize_record(r)))) for r in records
        ]
        with TemporaryDirectory() as folder:
            out = Path(folder) / "unpromoted.pt"
            stats = fit_candidate(*self.args, records, out, seed=8, steps=2, lr=1e-4)
            self.assertEqual((stats["slots"], stats["fixed_species"]), (1, 1))
            self.assertLess(stats["final_nll"], stats["initial_nll"])
            candidate = torch.load(out, map_location="cpu", weights_only=True)
            self.assertIn("ditto", candidate["legal_species_ids"])
            self.assertTrue(
                torch.equal(
                    source["state_dict"]["sp_head.weight"],
                    candidate["state_dict"]["sp_head.weight"],
                )
            )
            complete_team(self.league, FILES, out, **opts)
            with self.assertRaises(FileExistsError):
                fit_candidate(*self.args, records, out, seed=8, steps=1, lr=1e-4)

    def test_bounded_failures_and_duplicate_anchor(self):
        with self.assertRaises(ValueError):
            complete_team(
                *self.args,
                parent=0,
                slots=[1],
                anchor=_sets(self.league[0])[0][0],
                seed=33,
            )
        with (
            patch.object(
                NeuralTeamDrafter, "redraft_slots_batch", return_value=[None]
            ) as fail,
            self.assertRaisesRegex(ValueError, "No legal novel"),
        ):
            complete_team(*self.args, parent=0, slots=[1], anchor="ditto", seed=33)
        self.assertEqual(fail.call_count, 6)

    def test_cli_forced_keep_and_free_leave_store_untouched(self):
        with TemporaryDirectory() as folder:
            store = Path(folder) / "league"
            player = Path(folder) / "player.pt"
            player.write_bytes(b"player is never loaded to generate teams")
            version = cycle_store.connect(
                store, {**FILES, "player": player}, self.league, [0.25] * 4
            )
            args = [
                "--store",
                str(store),
                "--format-json",
                str(FILES["format_json"]),
                "--embeddings",
                str(FILES["embeddings"]),
                "--drafter",
                str(DRAFTER),
                "--parent",
                "0",
                "--seed",
                "15",
                "--proposals",
                "2",
            ]
            for i, (slots, flags) in enumerate(
                [
                    ([0], ["--keep-species"]),
                    ([0], []),
                    ([2, 0, 4], ["--anchor", "pelipper"]),
                ]
            ):
                out = Path(folder) / f"proposals{i}.json"
                request = args + [
                    "--out",
                    str(out),
                    "--slots",
                    *map(str, slots),
                    *flags,
                ]
                main(request)
                result = json.loads(out.read_text(encoding="utf8"))
                self.assertEqual(result["active_version"], version)
                self.assertEqual(len(result["candidates"]), 2)
                for row in result["candidates"]:
                    before, after = _sets(result["parent_packed"]), _sets(row["packed"])
                    self.assertEqual(row["slots"], slots)
                    self.assertEqual([c["slot"] for c in row["changes"]], slots)
                    self.assertEqual(
                        {s for s in range(6) if before[s] != after[s]}, set(slots)
                    )
                    if "--anchor" in flags:
                        self.assertEqual(after[slots[0]][0], "pelipper")
                    if "--keep-species" in flags:
                        self.assertEqual(before[0][0], after[0][0])
                with self.assertRaises(FileExistsError):
                    main(request)
            self.assertEqual(cycle_store.current(store)[0], version)

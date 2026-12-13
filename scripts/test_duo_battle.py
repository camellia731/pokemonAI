"""Exercise native two-member singles with the local frozen checkpoint."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import ninjask
from pokezero.cycle_runner import files_at, read
from pokezero.duo_battle import duo_files, validate_pair
from pokezero.mini_cup import INPUT, engine, paired_games
from pokezero.model import observe_batch, unpack_rich_obs
from pokezero.teams import FormatHelper

FIRST = "archaludon||sitrusberry|stamina|flashcannon,thunderbolt,dracometeor,dragonpulse|Modest"
SECOND = "mimikyu||lifeorb|disguise|shadowsneak,playrough,swordsdance,shadowclaw|Adamant"
FOE = "goodrahisui||leftovers|gooey|ironhead,dracometeor,flamethrower,icebeam|Modest"


class DuoBattleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = files_at(INPUT)
        if not all(p.is_file() for p in files.values()):
            raise unittest.SkipTest("Requires local pilot inputs")
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = files
        cls.files = duo_files(files, Path(tmp.name))
        cls.dex, cls.pilot = engine(cls.files)
        cls.helper = FormatHelper(read(cls.files["format_json"]), cls.dex)

    def test_derived_format_only(self):
        self.assertEqual(self.source, files_at(INPUT))
        self.assertEqual(read(self.source["format_json"])["format"]["pickedTeamSize"], 3)
        fmt = self.helper.format_data["format"]
        self.assertEqual(fmt["gameType"], "singles")
        for size in ("minTeamSize", "maxTeamSize", "pickedTeamSize"):
            self.assertEqual(fmt[size], 2)

    def test_validate_pair(self):
        self.assertEqual(validate_pair(self.dex, self.helper, FIRST, SECOND), FIRST + "]" + SECOND)
        validate_pair(
            self.dex, self.helper, FIRST.replace("sitrusberry", ""), SECOND.replace("lifeorb", "")
        )
        for a, b in (
            ("", SECOND),
            (FIRST, SECOND + "]" + FOE),
            ("rotomwash|||levitate|thunderbolt", "rotomheat|||levitate|thunderbolt"),
            (FIRST, SECOND.replace("lifeorb", "Sitrus Berry")),
            (FIRST, SECOND.replace("shadowsneak", "shadowclaw")),
            (FIRST, SECOND.replace("shadowsneak", "electroshot")),
            (FIRST, SECOND.replace("disguise", "stamina")),
        ):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                validate_pair(self.dex, self.helper, a, b)

    def test_preview_switch_and_tracker(self):
        team = validate_pair(self.dex, self.helper, FIRST, SECOND)
        foe = validate_pair(self.dex, self.helper, FOE, SECOND)
        batch = ninjask.Batch(self.dex, 1)
        batch.reset_many([0], [team], [foe], [17])

        def observe():
            return unpack_rich_obs(observe_batch(batch, True, self.pilot.v), self.pilot.v)

        sides = ("p1", "p2")
        for side in sides:
            self.assertEqual(batch.battle(0).legal_choices(side), ["team 12", "team 21"])
        preview = observe()
        np.testing.assert_array_equal(preview["action_meta"][:, 1:4], [[0, 1, -1], [1, 0, -1]] * 2)
        np.testing.assert_array_equal(preview["mon_feat"][:, :, 0], [[1, 1, 0, 0, 0, 0] * 2] * 2)
        batch.step([0, 1])
        turn = observe()
        # Exactly one of two opponents revealed. A three-member tracker reports 1/3.
        np.testing.assert_allclose(turn["global_feat"][:, 10], 0.5)
        np.testing.assert_allclose(turn["global_feat"][:, 11], 2 / 6)
        choices = [batch.battle(0).legal_choices(side) for side in sides]
        for legal in choices:
            self.assertEqual([c for c in legal if c.startswith("switch")], ["switch 2"])
        batch.step([legal.index("switch 2") for legal in choices])
        np.testing.assert_allclose(observe()["global_feat"][:, 10], 1.0)
        self.assertEqual(len(paired_games(self.dex, self.pilot, [(team, foe, 17)])), 2)

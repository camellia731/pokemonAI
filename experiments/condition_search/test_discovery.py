"""Small regressions for the offline study. No checkpoint training."""

import numpy as np
import pytest

from experiments.condition_search.discover import Lab, condition, nominate, start
from experiments.condition_search.verify import instruction, panel


def test_preparation_alone_and_ties_do_not_count():
    for values in ([[0.6, 0.4], [0.9, 0.7]], [[0.6, 0.6], [0.8, 0.9]], [[0.6, 0.3], [0.1, 0.5]]):
        assert nominate(np.array(values))[2] <= 0
    i, j, gain = nominate(np.array([[0.6, 0.2], [0.7, 0.9]]))
    assert (i, j) == (0, 1) and gain == pytest.approx(0.2)
    with pytest.raises(ValueError):
        nominate(np.array([[0.6, 0.2], [0.7, np.nan]]))


def test_intervention_changes_only_two_fields():
    lab = Lab()
    assert not lab.team("pelipper", "drizzle", "pelipper", "roost")
    assert not lab.team("pelipper", "drizzle", "archaludon", "transform")
    assert not lab.team("pelipper", "notanability", "archaludon", "electroshot")
    teams = [
        lab.team("pelipper", a, "archaludon", m)
        for a, m in (("drizzle", "electroshot"), ("keeneye", "dragontail"))
    ]
    left, right = (t.split("]") for t in teams)
    assert left[2:] == right[2:]
    assert left[0].replace("|drizzle|", "|keeneye|") == right[0]
    assert left[1].replace("electroshot,", "dragontail,") == right[1]
    b, c = (start(lab.dex, t, lab.foes[0])[0] for t in teams)
    assert condition(b) != condition(c)
    assert instruction(b, "p1", teams[0]) == "move 1"
    assert instruction(b, "p1", teams[1]) is None


def test_separate_opponent_pools():
    lab = Lab()
    teams = lab.foes + panel(lab) + panel(lab, final=True)
    keys = [
        tuple(
            sorted(
                lab.helper.base_species_key(m.split("|")[1] or m.split("|")[0])
                for m in t.split("]")
            )
        )
        for t in teams
    ]
    assert len(set(keys)) == len(teams)

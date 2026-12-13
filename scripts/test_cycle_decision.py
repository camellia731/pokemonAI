"""Regression tests for full-panel selection and both independent promotion gates."""

import itertools

import pytest

from pokezero.cycle_decision import _panel, admission, player_decision, validate


def _trial(phase, rows):
    cards = []
    records = []
    for i, (a, b, seed, scores) in enumerate(rows):
        cards.append([a, b, seed])
        records.append(
            {
                "id": i,
                "seed": seed,
                "scores": list(scores),
                "completed": [True, True],
                "brought": [[[0, 1, 2], [3, 4, 5]], [[1, 3, 0], [2, 4, 0]]],
            }
        )
    teams = {t: f"packed-{t}" for card in cards for t in card[:2]}
    return {"phase": phase, "worlds": 6, "teams": teams, "cards": cards}, records


def _confirm(diffs):
    rows = []
    for s, d in enumerate(diffs):
        a = [int(d > 0), int(d > 1)]
        b = [int(d < 0), int(d < -1)]
        rows.extend([("c1", "league2", s, a), ("league2", "league2", s, b)])
    return _trial("confirm", rows)


def _decision(spec, records, alpha=0.05):
    return admission(spec, records, candidate="c1", incumbent="league2", alpha=alpha)


def _player(groups, repeats):
    return _trial(
        "player",
        [
            (f"a{i}", f"b{i}", i * repeats + j, [1, 1])
            for i in range(groups)
            for j in range(repeats)
        ],
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"id": 1},
        {"id": False},
        {"seed": -1},
        {"scores": [0]},
        {"scores": [1, 2]},
        {"scores": [1, True]},
        {"scores": [0.1, 0.5]},
        {"scores": [float("nan"), 0]},
        {"completed": [True]},
        {"completed": [1, 1]},
        {"completed": [False, True]},
        {"brought": []},
        {"brought": [[[1, 2, 3], [0, 0, 2]]] * 2},
        {"brought": [[[1, 6, 3], [0, 1, 2]]] * 2},
    ],
)
def test_invalid_seats(patch):
    spec, records = _confirm([1])
    records[0].update(patch)
    with pytest.raises(ValueError):
        validate(spec, records)


def test_schedule_integrity():
    spec, records = _confirm([1, -2])
    assert validate(spec, records) == [1.0, 0.0, 0.0, 2.0]
    for altered in [records[:-1], records[::-1], [*records, records[0]]]:
        with pytest.raises(ValueError):
            validate(spec, altered)
    for patch in [{"worlds": 1}, {"cards": []}, {"teams": {"c1": "x"}}]:
        with pytest.raises(ValueError):
            validate(spec | patch, records)
    spec["cards"][2][2] = records[2]["seed"] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        validate(spec, records)


def test_selection_rejects_mismatched_opponents():
    spec, records = _trial(
        "selection", [("c1", "league2", 0, [1, 0]), ("c2", "league2", 5, [0, 1])]
    )
    with pytest.raises(ValueError, match="same opponents"):
        _panel(spec, records, "selection")


def test_confirm_requires_exact_finalists_and_phase():
    spec, records = _confirm([1, 2])
    with pytest.raises(ValueError):
        _panel(spec, records, "selection")
    with pytest.raises(ValueError):
        player_decision(spec, records, alpha=0.05)
    with pytest.raises(ValueError):
        admission(spec, records, candidate="c3", incumbent="league2", alpha=0.05)
    with pytest.raises(ValueError):
        _decision(spec | {"phase": "selection"}, records)
    spec["cards"][0][-1] = records[0]["seed"] = 5
    with pytest.raises(ValueError, match="same opponents"):
        _decision(spec, records)


@pytest.mark.parametrize("diffs", [[2, -1, 0, 2, -2], [0, 0], [-1, -2], [1, 1, -2, 1]])
def test_exact_inclusive_one_sided_tail(diffs):
    distribution = [sum(s) for s in itertools.product(*[(x, -x) for x in diffs])]
    result = _decision(*_confirm(diffs))
    assert result["p"] == sum(x >= sum(diffs) for x in distribution) / len(distribution)
    assert result["pair_diffs"] == diffs
    assert result["games_each"] == 2 * len(diffs)
    assert result["delta"] == sum(diffs) / (2 * len(diffs))


def test_confirm_requires_half_score_and_inclusive_alpha():
    spec, records = _confirm([1] * 5)
    result = _decision(spec, records, alpha=1 / 32)
    assert result["rate"] == 0.5 and result["promote"]
    assert not _decision(spec, records, alpha=0.03)["promote"]
    below_half = _decision(*_confirm([1] * 5 + [0]))
    assert below_half["p"] == 1 / 32 and not below_half["promote"]
    for invalid in (True, -1, 0, 1, float("nan")):
        with pytest.raises(ValueError):
            _decision(spec, records, alpha=invalid)


@pytest.mark.parametrize("done", [True, False])
def test_no_team_promotion_with_draws_or_cutoffs(done):
    spec, records = _confirm([2] * 6)
    records[0]["scores"][0] = 0.5
    records[0]["completed"][0] = done
    result = _decision(spec, records)
    assert result["p"] == 1 / 64 and result["rate"] > 0.5
    assert not result["promote"] and result["ties"] == 1
    assert result["cutoffs"] == int(not done)


def test_player_clusters_by_matchup_and_checks_repetition():
    spec, records = _player(2, 4)
    spec["cards"][1][:2] = ["b0", "a0"]
    result = player_decision(spec, records, alpha=0.05)
    assert result["games"] == result["points"] == 16
    assert result["wins_minus_losses_by_matchup"] == [8, 8]
    assert result["p"] == 0.25 and not result["promote"]
    with pytest.raises(ValueError, match="Uneven"):
        player_decision(spec | {"cards": spec["cards"][:-1]}, records[:-1], alpha=0.05)
    spec["cards"][1][2] = records[1]["seed"] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        player_decision(spec, records, alpha=0.05)


def test_player_accepts_completed_draws_and_blocks_cutoffs():
    spec, records = _player(5, 2)
    records[0]["scores"] = [1, 0.5]
    result = player_decision(spec, records, alpha=0.05)
    assert result["points"] == 19.5 and result["ties"] == 1
    assert result["promote"] and result["p"] == 1 / 32
    records[0]["completed"][1] = False
    result = player_decision(spec, records, alpha=0.05)
    assert result["cutoffs"] == 1 and not result["promote"]

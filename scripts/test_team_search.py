"""Roster synthesis and payoff-priority contracts without model checkpoints."""

from types import SimpleNamespace

import pytest

from pokezero.team_search import (
    _audit,
    _map_orders,
    _panel,
    _recommend,
    combine,
    integrate,
    priorities,
    transplant,
)


def _team(order):
    return "]".join(f"{s}||item{s}|ability|x,y|Modest|32,,,32,,2" for s in order)


PARENT = _team("abcdef")
HELPER = SimpleNamespace(
    base_species_key=lambda s: s.removesuffix("alt"),
    resolve_item=str.lower,
    dex=SimpleNamespace(team_problems=lambda _: []),
)


def test_import_only_played_sets_remap_lead_sort_reserves_and_keep_parent_move_order():
    # The new lead is in slot 1 of the proposal, but fits into slot 6 of the parent.
    # The proposal's bench and alternate ordering of c's moves are immaterial.
    child = _team("gcbhij").replace("c||itemc|ability|x,y", "c||itemc|ability|y,x")
    plans = [(PARENT, "134"), (PARENT, "423"), (child, "123")]
    team, mapped = integrate(HELPER, PARENT, plans)
    assert team == _team("abcdeg")
    assert list(mapped) == ["134", "423", "623"]


def test_same_six_reuse_donor_slot_numbers_and_retain_compatible_alternatives():
    donor = _team("ghiabc")
    team, mapped, plans = combine(
        HELPER, PARENT, "123", ["123", "213", "456"], donor, "123"
    )
    assert team == donor and mapped == ["456", "123", "546"]
    assert plans == [(PARENT, "123"), (donor, "123"), (PARENT, "213")]


def test_saved_bench_must_be_compatible_with_transferred_set():
    # Keeping e would violate the item clause, even though e never has to play.
    child = _team("gcbhij").replace("itemg", "ITEME")
    plans = [(PARENT, "134"), (PARENT, "423"), (child, "123")]
    team, mapped = integrate(HELPER, PARENT, plans)
    assert team == _team("abcdgf").replace("itemg", "ITEME")
    assert mapped[2] == "523"
    illegal = SimpleNamespace(**vars(HELPER))
    illegal.dex = SimpleNamespace(team_problems=lambda _: ["format rule"])
    assert integrate(illegal, PARENT, plans) is None


def test_hold_selected_sets_fixed_while_changing_the_bench():
    source = {"team": PARENT, "rows": ["134", "423", "612"], "own": [0.75, 0.25, 0]}
    target = {"team": _team("gabcde"), "rows": ["534", "245"]}
    result = transplant(source, target, [[1, 0], [0, 1]])
    assert result == {"rows": ["245", "534"], "scores": [0.25, 0.75], "worst": 0.25}
    # Even one missing positive-mass set makes this comparison unavailable.
    assert (
        transplant(source | {"own": [0.75, 0.2, 0.05]}, target, [[1, 0], [0, 1]])
        is None
    )


@pytest.mark.parametrize(
    "source,replacement",
    [
        ("itema", "newitem"),
        ("ability", "newability"),
        ("x,y", "x,z"),
        ("Modest", "Timid"),
        ("32,,,32,,2", "30,,,32,,4"),
        ("a||", "aalt||"),
    ],
)
def test_distinct_sets_for_one_species_cannot_both_be_required(source, replacement):
    donor = PARENT.replace(source, replacement, 1)
    assert integrate(HELPER, PARENT, [(PARENT, "123"), (donor, "145")]) is None


def test_lineup_may_replace_a_set_if_no_existing_plan_needs_the_old_one():
    donor = PARENT.replace("Modest", "Timid", 1)
    team, mapped = integrate(HELPER, PARENT, [(PARENT, "423"), (donor, "123")])
    assert team == donor and list(mapped) == ["423", "123"]


def test_seventh_required_member_and_shared_required_item_are_infeasible():
    donor = _team("gcbhij")
    assert (
        integrate(HELPER, PARENT, [(PARENT, "123"), (PARENT, "456"), (donor, "123")])
        is None
    )
    conflict = donor.replace("itemg", "ITEMA")
    assert integrate(HELPER, PARENT, [(PARENT, "123"), (conflict, "123")]) is None


@pytest.mark.parametrize("order", [None, 123, "", "112", "023", "127", "1234", "12a"])
def test_invalid_orders_are_not_silently_repaired(order):
    with pytest.raises(ValueError):
        integrate(HELPER, PARENT, [(PARENT, order)])


@pytest.fixture
def payoffs():
    league = {
        "history": [PARENT, _team("abcdeg"), _team("abcdeh")],
        "p": [0.5, 0.3, 0.2],
        "hashes": {"player": "a"},
    }
    table = {
        "history": league["history"].copy(),
        "hashes": {"player": "a"},
        "worlds": 6,
        "series": [
            {"i": 0, "j": 1, "scores": [1, None, 0.5]},
            {"i": 0, "j": 2, "scores": [0, 0.5]},
            {"i": 1, "j": 2, "scores": [0, 0]},
        ],
    }
    return league, table


def test_priorities_weight_each_opponent_once_and_reverse_the_card(payoffs):
    ranks = priorities(*payoffs)
    assert [(r["parent"], r["target"]) for r in ranks] == [(1, 0), (1, 2), (0, 1)]
    assert [r["risk"] for r in ranks] == pytest.approx([0.375, 0.2, 0.075])
    league, table = payoffs
    for row in table["series"]:
        row["scores"] = [None, None]
    assert priorities(league, table) == []


def test_reject_stale_or_misaligned_payoffs(payoffs):
    league, table = payoffs
    for change in (
        {"history": league["history"][::-1]},
        {"hashes": {"player": "b"}},
        {"worlds": 1},
        {"series": table["series"][::-1]},
        {"series": table["series"][:-1]},
    ):
        with pytest.raises(ValueError):
            priorities(league, table | change)
    with pytest.raises(ValueError):
        priorities(league | {"p": [0.5, 0.4, 0.2]}, table)
    table["series"][0]["scores"] = [1.1]
    with pytest.raises(ValueError):
        priorities(league, table)


def test_previous_hypotheses_keep_the_lead_and_require_exact_sets_and_new_draws():
    changed = _team("fabcde").replace("Modest", "Timid", 1)
    assert list(_map_orders(PARENT, ["134", "623"], changed)) == ["245"]
    old = {"measurements": [{"cards": [["134", "123", 42, "WW"]]}]}
    assert _panel(1, 2, 3, 45, old) == 45
    for seed, check in [(39, 50), (1, 39), (1, 4), (1, 2**31 - 4)]:
        with pytest.raises(ValueError):
            _panel(seed, 2, 3, check, old)


def test_audit_scores_fixed_mixture_and_both_cutoff_extremes():
    game = SimpleNamespace(
        measure=lambda *a, **kw: {
            "matrix": [[0.75, 1], [0.5, 0.5]],
            "games": ["WX", "WW", "XX", "WL"],
        }
    )
    scores = _audit(
        game, {"rows": ["123", "456"], "own": [0.5, 0.5]}, ["123", "423"], 20, 1
    )
    assert scores["scores"] == [0.625, 0.75]
    assert (scores["low"], scores["worst"], scores["high"]) == (0.25, 0.625, 0.75)


def test_nomination_must_beat_both_parent_policies_and_cannot_switch_on_audit():
    fits = {"donor": {"value": 0.5}, "merged": {"value": 0.5}}
    changes = {"donor": 3, "merged": 1}
    audits = {
        k: {"low": v, "high": v}
        for k, v in zip(
            ["parent", "initial", "donor", "merged"], [0, 0.5, 1, 0.5], strict=True
        )
    }
    decision = _recommend(fits, audits, changes)
    assert decision == {
        "challenger": "merged",
        "audit_status": "not_improved",
        "recommendation": "parent",
    }
    audits["merged"] = {"low": 0.25, "high": 0.75}
    assert _recommend(fits, audits, changes)["audit_status"] == "unresolved"
    audits["merged"]["low"] = 0.75
    assert _recommend(fits, audits, changes)["recommendation"] == "merged"
    assert (
        _recommend(fits, audits, changes, incomplete=True)["recommendation"] == "parent"
    )

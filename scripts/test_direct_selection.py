"""Synthetic two-opponent checks for direct drafting and its independent trials."""

from itertools import combinations

import pytest

from pokezero import direct_selection as select

BUDGET = {
    "seed": 99,
    "screen_pairs": 1,
    "selection_pairs": 2,
    "confirm_pairs": 6,
    "player_pairs": 2,
    "payoff_pairs": 2,
}


def _plan():
    def proposal(slots, species=None):
        return {
            "kind": "explore" if species else "exploit",
            "species": species,
            "slots": slots,
            "parent": 0,
        }

    origins = [
        proposal([0]),
        proposal([3]),
        proposal([4]),
        proposal([0, 3, 5], "a"),
        proposal([0, 3, 5], "a"),
        proposal([3, 4, 5], "b"),
    ]
    values = [
        [0.90, 0.89],
        [0.80, 0.01],
        [0.01, 0.10],
        [0.94, 0.20],
        [0.88, 0.95],
        [0.93, 0.10],
    ]
    return {
        "targets": {"league0": "L", "league1": "R"},
        "p": [0.7, 0.3],
        "hashes": {},
        "pool": [f"team{i}" for i in range(len(origins))],
        "origins": origins,
        "picks": select.nominate(values, origins),
    }


def test_maximum_assignment_uses_each_team_and_base_species_once():
    plan = _plan()
    # The two independent column maxima would repeat c0 and species a.
    assert plan["picks"] == {"exploit": [1, 0], "explore": [5, 4]}
    assert set(select.entrants(plan)) == {"c0", "c1", "c4", "c5"}
    with pytest.raises(ValueError):
        select.nominate([[0.5, 0.5]] * 5, plan["origins"][:-1])


def test_fixed_contests_use_the_matching_six_and_ignore_candidate_index_order():
    plan = _plan()
    plan["targets"] = {"league0": "a]b]c]d]e]f", "league1": "a]b]c]d]e]z"}
    plan["pool"][0] = "f]e]d]c]b]a||berry"
    plan["pool"][1] = "a]b]c]d]e]g"
    order = select.contests(plan, BUDGET["seed"])
    assert order == select.contests(plan, BUDGET["seed"])
    assert dict(order)["c0"] == "league0"
    assert dict(order)["c1"] == "league1"
    assert len({select.contests(plan, s)[0][0] for s in range(32)}) == 4
    plan["pool"][0], plan["pool"][1] = plan["pool"][1], plan["pool"][0]
    assert select.contests(plan, BUDGET["seed"]) == [
        [{"c0": "c1", "c1": "c0"}.get(k, k), t] for k, t in order
    ]


def test_common_screen_seeds_and_disjoint_later_streams(monkeypatch):
    plan = _plan()
    panel = ["a", "b", "c", "d"]
    draws = select.schedule(plan, BUDGET, panel)
    assert draws == select.schedule(plan, BUDGET, panel)
    for left, right in zip(draws["screen"][::2], draws["screen"][1::2], strict=True):
        assert left[0] != right[0] and left[1:] == right[1:]
    streams = {k: {card[-1] for card in rows} for k, rows in draws.items()}
    assert {k: len(s) for k, s in streams.items()} == {
        "screen": 2,
        "selection": 2,
        "confirm": 6,
        "joint": 6,
        "player": 4,
        "payoff": 2,
    }
    for a, b in combinations(streams.values(), 2):
        assert a.isdisjoint(b)
    monkeypatch.setattr(
        select.random.Random,
        "sample",
        lambda self, population, k: list(range(1, k + 1)),
    )
    with pytest.raises(ValueError, match="overlap"):
        select.schedule(plan, BUDGET, panel)


class _Runner:
    def job(self, req, *, source=None):
        self.req = req
        self.source = source
        rows = []
        for i, (a, _, seed) in enumerate(req["cards"]):
            row = {
                "id": i,
                "seed": seed,
                "scores": [int(a == "c4")] * 2,
                "completed": [True, True],
                "brought": [[[0, 1, 2], [0, 1, 2]], [[3, 4, 5], [3, 4, 5]]],
            }
            if a in req.get("anchors", {}):
                row["anchor_added"] = [True, False]
            rows.append(row)
        return rows


def test_anchor_only_in_screen_and_confirmation_uses_frozen_pair():
    runner = _Runner()
    plan = _plan()
    draws = select.schedule(plan, BUDGET, [])
    screen = select.screen(plan, draws)
    assert screen["anchors"] == {"c5": [3, 4, 5], "c4": [0, 3, 5]}
    fixed, req, _ = select.choose(plan, draws, runner)
    assert "anchors" not in req
    assert fixed == {
        "candidate": "c4",
        "incumbent": "league1",
        "scores": {"c0": 0, "c1": 0, "c4": 4, "c5": 0},
    }
    for a in select.entrants(plan):
        assert [[b, s] for x, b, s in req["cards"] if x == a] == draws["selection"]
    for phase in ("confirm", "joint"):
        result = select.confirm(plan, draws, runner, fixed, 0.05, phase=phase)
        assert result["promote"] and result["games_each"] == 12
        assert "anchors" not in runner.req
        assert runner.req["cards"] == [
            [a, b, s] for b, s in draws[phase] for a in ("c4", "league1")
        ]


def test_teachers_exclude_unseen_losing_and_cutoff_slots():
    runner = _Runner()
    plan = _plan()
    draws = select.schedule(plan, BUDGET, [])
    first = select.screen(plan, draws)
    _, second, selection = select.choose(plan, draws, runner)
    screen = runner.job(first)
    for (a, _, _), r in zip(first["cards"], screen, strict=True):
        r["scores"] = [1, 1]
        if a == "c4":
            r["brought"][0][0] = [5, 0, 3]
            r["scores"] = [0, 1]
        elif a == "c0":
            r["scores"] = [0.5, 1]
            r["completed"] = [False, True]
        elif a == "c1":
            # The sole appearance was a win, but the team lost overall.
            r["brought"][0][0] = [3, 1, 2]
    for (a, _, _), r in zip(second["cards"], selection, strict=True):
        if a != "c1":
            r["scores"] = [1, 1]
    x = select.stats(plan, first, screen)
    y = select.stats(plan, second, selection)
    assert (
        x["c4"]["anchor_added"],
        x["c4"]["together"],
        x["c4"]["together_points"],
    ) == (1, 1, 0)
    assert x["c0"]["played"] == 1 and x["c0"]["cutoffs"] == 1
    assert x["c5"]["exposures"] == [2, 2, 2, 0, 0, 0]
    # c5 won every game while all new sets stayed benched. c4 only won
    # without the full trio, so only its independently successful slot qualifies.
    assert select.teachers(x, y) == {"c4": [0]}
    next(r for r in screen if "anchor_added" in r)["anchor_added"] = [1, 0]
    with pytest.raises(ValueError, match="preview trace"):
        select.stats(plan, first, screen)

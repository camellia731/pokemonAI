"""Check the frozen experiment without simulating another league."""

import pytest

from experiments.attribution.paired import factorial
from experiments.attribution.prepare import OLD, OUT
from experiments.attribution.report import classify, controls, holm, tail
from experiments.condition_search.discover import Lab, read
from pokezero.cycle_candidates import _legal, _sets
from pokezero.direct_player import _public


def test_paired_tail_and_holm():
    # One unit per seed, even if both legs win. Keep half scores and ties.
    assert tail([1, 1, 0.5, 0, 0, 0], [0] * 6) == 0.25
    assert tail([1, 0], [0, 1]) == 1
    for a, b in (([], []), ([1], [0]), ([1, 1], [0])):
        with pytest.raises(ValueError):
            tail(a, b)
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx(
        {"a": 0.03, "b": 0.06, "c": 0.06}
    )


def test_t_needs_to_beat_all_original_roster_options():
    keys = ["", "A", "P", "T", "AP", "AT", "PT", "APT", "C"]
    assert controls("AP", keys) == ["", "A", "P"]
    assert controls("T", keys) == ["", "A", "P", "AP", "C"]
    assert controls("PT", keys) == ["", "A", "P", "T", "AP", "C"]


def test_distinct_legal_panel_and_single_set_changes():
    helper = Lab().helper
    panel = read(OUT / "panel.json")
    old = read(OLD / "fresh.json")
    seen = set(map(_public, old["teams"] + old["opponents"]))
    for row in panel:
        for team in (row["team"], row["foe"]):
            assert _public(team) not in seen
            seen.add(_public(team))
            assert _legal(helper, team, _sets(team))
        original = _sets(row["team"])
        distinct = set()
        for team in row["variants"]:
            variant = _sets(team)
            assert _legal(helper, team, variant)
            assert tuple(variant) not in distinct
            distinct.add(tuple(variant))
            assert [s[0] for s in original] == [s[0] for s in variant]
            assert sum(a != b for a, b in zip(original, variant, strict=True)) == 1


def test_saved_plans_and_confirmations():
    panel = read(OUT / "panel.json")
    results = [read(OUT / f"paired{i:02}.json") for i in range(len(panel))]
    assert classify(panel, results) == read(OUT / "summary.json")
    for i, r in enumerate(results):
        assert r["id"] == i
        plans = factorial(panel[i], r["picks"])
        assert set(plans) == set(r["selection"]) == {"", "A", "P", "T", "AP", "AT", "PT", "APT"}
        assert r["best"] == max(plans, key=lambda k: sum(r["selection"][k]["scores"]))
        if r["copy"]:
            plans[r["copy"]["condition"]] = (panel[i]["team"], [r["copy"]["after"]])
        assert plans.keys() == r["check"].keys()
        for key, (team, script) in plans.items():
            assert (team == panel[i]["team"]) == ("T" not in key)
            if key != "C":
                assert script == [r["picks"][k] for k in "PA" if k in key]
            for stage, size in (("selection", 16), ("check", 128)):
                if stage == "selection" and key == "C":
                    continue
                cell = r[stage][key]
                assert cell["script"] == script
                assert len(cell["scores"]) == size and set(cell["scores"]) <= {0, 0.5, 1}
                assert 0 <= cell["joint"] <= min(cell["accepted"], default=size)


def test_opponent_response_is_frozen_on_screen_games():
    for shard in range(4):
        records = read(OUT / f"counter{shard}.json")
        traces = {s["id"]: s["trace"] for s in read(OUT / f"screen{shard}.json")}
        best = {i: read(OUT / f"paired{i:02}.json")["best"] for i in traces}
        assert [r["id"] for r in records] == [i for i, key in best.items() if key]
        for r in records:
            assert r["best"] == best[r["id"]]
            assert "team " + r["prior"] == traces[r["id"]][0][1][3]
            assert len(r["screen"]) == 59 and r["prior"] not in r["screen"]
            assert r["reply"] == min(r["screen"], key=r["screen"].get)
            assert set(r["cells"]) == {"", "A", "P", "T", r["best"]}
            for trial in r["cells"].values():
                assert set(trial) == {"ordinary", "counter"}
                for cell in trial.values():
                    assert len(cell["scores"]) == 32 and set(cell["scores"]) <= {0, 0.5, 1}
                    assert 0 <= cell["joint"] <= 32

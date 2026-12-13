"""Preview game, exact-pair cache, and reconstruction from the frozen league study."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

import ninjask
from pokezero import lineup_search as ls
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot


def test_rectangular_strategy_and_dual():
    a = np.array([[1, 0, 1], [0, 0.5, 1]])
    x, v = ls.strategy(a)
    y, dual = ls.strategy(-a.T)
    np.testing.assert_allclose(x, [1 / 3, 2 / 3])
    np.testing.assert_allclose(y, [1 / 3, 2 / 3, 0])
    assert v == pytest.approx(-dual) == pytest.approx(1 / 3)
    for bad in ([], [[]], [[np.nan]], [[np.inf]]):
        with pytest.raises(ValueError):
            ls.strategy(bad)


@pytest.fixture
def toy(monkeypatch):
    orders = ["".join(p) for p in permutations("123456", 3) if p[1] < p[2]]
    monkeypatch.setattr(ls, "preview_orders", lambda *_: (orders, [orders, orders]))

    def create(outcome):
        def play(dex, cases, pilot):
            pairs = []
            for a, b in zip(cases[::2], cases[1::2], strict=True):
                left, right, seed, i, j = a
                assert (left, right) == ("ours", "theirs")
                assert b == (right, left, seed, j, i)
                pairs.append(outcome(i, j, seed))
            return "".join(pairs), None

        monkeypatch.setattr(ls, "play", play)
        return ls.LineupSearch(None, None, "ours", "theirs")

    return create


def test_overlapping_seeds_and_cutoffs_are_never_dropped(toy):
    game = toy(lambda i, j, seed: {1: "LX", 2: "WD", 3: "XW"}[seed])
    table = game.measure([game.raw], [game.reply], seed=1, pairs=2)
    assert table["games"] == ["LXWD"]
    assert table["matrix"] == [[0.5]]
    assert (table["low"], table["value"], table["high"]) == (0.375, 0.5, 0.625)
    snapshot = game.record()
    table = game.measure([game.raw], [game.reply], seed=2, pairs=2)
    assert table["games"] == ["WDXW"]
    assert (game.games, game.unfinished) == (6, 2)
    assert len(snapshot["cards"]) == 2
    unknown = toy(lambda *_: "XX")
    table = unknown.measure([unknown.raw], [unknown.reply], seed=1, pairs=1)
    assert (table["low"], table["value"], table["high"]) == (0, 0.5, 1)
    assert (unknown.games, unknown.unfinished) == (2, 2)


def test_double_oracle_keeps_counterexamples_and_uses_the_mixture(toy):
    # Matching pennies. A third row wins 3/4 against either column.
    # It is never the best response to either pure column.
    def score(i, j, seed):
        if i > 2:
            return "LL"
        if j > 1:
            return "WW"
        if i == 2:
            return "WW" if seed % 2 == 0 else "WL"
        return "WW" if i == j else "LL"

    game = toy(score)
    a, b, c = game.orders[:3]
    fit = game.solve(seed=0, pairs=2, rounds=1, rows=[b], cols=[a, b])
    assert set(fit["rows"]) == {a, b, c} and fit["cols"] == [a, b]
    assert fit["value"] == 0.75 and fit["own"][fit["rows"].index(c)] == 1
    assert game.games == (60 * 2 + 60 * 2 - 4) * 4
    history = game.record()
    assert history["searches"][0]["steps"][0]["value"] == 0.5
    game.solve(seed=0, pairs=2, rounds=1, rows=[b], cols=[a, b])
    assert game.games == history["games"] and len(history["searches"]) == 1
    json.dumps(game.record(), allow_nan=False)


def test_both_oracles_see_the_pre_expansion_strategy(toy):
    game = toy(lambda i, j, seed: ("DD", "WW", "LL")[(i % 3 - j % 3) % 3])
    fit = game.solve(seed=4, pairs=1, rounds=1)
    assert fit["rows"] == fit["cols"] == game.orders[:2]
    assert game.games == 240
    fit = game.solve(seed=4, pairs=1, rounds=4)
    assert fit["rows"] == fit["cols"] == game.orders[:3]
    np.testing.assert_allclose(fit["own"], [1 / 3] * 3)
    assert len(game.record()["searches"][-1]["steps"]) == 3


def test_attack_the_final_mixture_on_fresh_seeds(toy):
    game = toy(lambda i, j, s: "LL" if (s == 13 and j == 59 and i == 1) else "WW")
    fit = game.solve(seed=1, pairs=1, rounds=0, rows=game.orders[:2])
    fit["own"] = [0.25, 0.75]
    reply = game.best_reply(fit, seed=13, pairs=1)
    assert reply["col"] == game.orders[-1] and reply["score"] == 0.25
    assert game.games == 4 + 2 * 60 * 2


def test_invalid_requests_fail_before_sampling(toy):
    game = toy(lambda *_: "WW")
    for rows in ([], ["000"], [game.raw, game.raw]):
        with pytest.raises(ValueError):
            game.measure(rows, [game.reply], seed=0, pairs=1)
    for seed, pairs, rounds in ((-1, 1, 1), (0, False, 1), (0, 0, 1), (0, 1, -1)):
        with pytest.raises(ValueError):
            game.solve(seed=seed, pairs=pairs, rounds=rounds)
    assert game.games == 0


def test_real_engine_matches_archived_paired_results():
    source = Path("artifacts/phase4/direct_comparison/runs/paired003/inputs")
    root = Path("experiments/pilot_study/results")
    archive = root / "selection/selection.json"
    if not archive.exists() or not (source / "player.pt").exists():
        pytest.skip("Requires the local paired003 pilot and selection records")
    saved = json.loads(archive.read_bytes())[0]
    plan = json.loads((root / "design.json").read_bytes())
    dex = ninjask.Dex.load(str(source / "fmt.json"))
    pilot = Pilot(
        load_checkpoint(
            source / "player.pt", map_location="cpu", npz_path=source / "target.npz"
        )[0]
    )
    game = ls.LineupSearch(dex, pilot, plan["train"][0]["parent"], plan["panels"][0][4])
    assert (game.raw, game.reply) == (saved["picks"]["raw"], saved["reply"])
    table = game.measure(
        list(saved["audit"]), [game.reply], seed=saved["seed"] + 100, pairs=16
    )
    assert table["games"] == list(saved["audit"].values())

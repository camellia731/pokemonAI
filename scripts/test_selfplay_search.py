"""Search self-play uses a single set of games for scoring and teaching."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pokezero import scheduled_player, selfplay_search
from pokezero.cycle_matches import SEARCH_SEED, TURN_LIMIT
from pokezero.cycle_runner import files_at
from pokezero.mini_cup import INPUT


def test_search_pairs(monkeypatch):
    a, b = ("]".join([s] * 6) for s in ("a", "b"))
    games = [(a, b, 11), (b, a, 11), (a, b, 12), (b, a, 12), (b, a, 13), (a, b, 13)]
    rows = [
        {"seed": s, "completed": i != 5, "winner_side": w, "turns": TURN_LIMIT}
        for i, ((_, _, s), w) in enumerate(
            zip(games, ["p1", "p2", "p2", "p1", None, None])
        )
    ]
    data = SimpleNamespace(size=51)

    def collect(**kw):
        assert kw["match_schedule"] == games
        assert kw["search_cfg"].worlds == kw["search_cfg"].preview_worlds == 6
        assert kw["play_temp"] == 0 and kw["target_temp"] > 0
        return data, {
            "intact_games": 6,
            "total_steps": 51,
            "scheduled_results": rows,
            "both_search_games": 6,
            "augmented_teams": 0,
            "preview_searched": 12,
            "searched_steps": 47,
        }

    monkeypatch.setattr(
        scheduled_player, "collect_search_distill_data_multiprocess", collect
    )
    args = files_at(INPUT), games[::2]
    opts = {"seed": SEARCH_SEED, "device": "cpu", "workers": 1}
    line, buf, stats = selfplay_search.search_pairs(*args, **opts)
    assert line == "WWLLDX" and buf is data and rows == stats["scheduled_results"]
    rows[-1]["turns"] -= 1
    with pytest.raises(RuntimeError, match="cutoff"):
        selfplay_search.search_pairs(*args, **opts)
    with pytest.raises(ValueError, match="six-member"):
        selfplay_search.search_pairs(args[0], [("a", b, 11)], **opts)


def test_real_search_pair(monkeypatch):
    """Keep six worlds and the actual worker, shorten both simulated and played games."""
    pool = INPUT.parents[3] / "cycle02/psro/evolved_teams.txt"
    files = files_at(INPUT)
    if not all(p.is_file() for p in (pool, *files.values())):
        pytest.skip("Requires local Cycle 02 inputs")
    a, b = pool.read_text(encoding="utf-8-sig").splitlines()[:2]
    original = scheduled_player.collect_search_distill_data_multiprocess

    def short(**kwargs):
        kwargs["search_cfg"] = replace(
            kwargs["search_cfg"],
            preview_max_me=2,
            preview_max_opp=2,
            preview_rollout_turns=2,
            max_me_actions=2,
            max_opp_actions=2,
            settle_turns=1,
        )
        return original(**kwargs, turn_limit=2, preview_n_env=256)

    monkeypatch.setenv("SEARCH_WORKER_RAYON_THREADS", "2")
    monkeypatch.setattr(selfplay_search, "TURN_LIMIT", 2)
    monkeypatch.setattr(
        scheduled_player, "collect_search_distill_data_multiprocess", short
    )
    line, buf, stats = selfplay_search.search_pairs(
        files, [(a, b, 819)], seed=SEARCH_SEED, device="cpu", workers=1
    )
    assert len(line) == 2
    assert stats["both_search_games"] == 2 and stats["preview_searched"] == 4
    assert (
        buf.preview.sum() == 4 and buf.used_search.sum() == stats["searched_steps"] > 4
    )
    json.dumps(stats, allow_nan=False)

"""Preview anchors nominate a trio for Search without forcing a decision."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from pokezero import cycle_matches
from pokezero.cycle_matches import _schedule, battle
from pokezero.search import _include_preview_anchor, validate_preview_anchor
from pokezero.search_distill import _validate_preview_anchors


def test_existing_anchor_is_unchanged_even_with_different_lead():
    item = {
        "action_meta": np.array([[4, 2, 1, 0], [4, 0, 1, 2], [4, 2, 3, 4]]),
        "valid_mask": np.ones(3, bool),
        "prior_probs": np.array([0.2, 0.3, 0.5]),
        "preview_anchor": [1, 0, 2],
    }
    current = np.array([2, 0])
    updated, added = _include_preview_anchor(current, item)
    assert updated is current and added is False


def test_missing_trio_replaces_only_tail_with_best_legal_lead():
    item = {
        "action_meta": np.array(
            [
                [4, 2, 1, 0],
                [4, 0, 1, 2],
                [4, 1, 2, 0],
                [4, 2, 3, 4],
                [4, 3, 2, 4],
            ]
        ),
        "valid_mask": np.array([True, False, True, True, True]),
        "prior_probs": np.array([0.1, 0.3, 0.2, 0.2, 0.2]),
        "preview_anchor": [1, 0, 2],
    }
    current = np.array([3, 4])
    updated, added = _include_preview_anchor(current, item)
    assert updated.tolist() == [3, 2] and added is True
    assert current.tolist() == [3, 4]
    item["preview_anchor"] = [1, 2, 5]
    with pytest.raises(ValueError, match="No legal"):
        _include_preview_anchor(current, item)


@pytest.mark.parametrize(
    "slots", [None, [], [1, 1, 2], [-1, 0, 1], [1, 2, 6], [True, 2, 3]]
)
def test_invalid_slots(slots):
    with pytest.raises(ValueError):
        validate_preview_anchor(slots)


def test_anchors_are_screen_only():
    spec = {"cards": [["c", "t", 1]], "worlds": 6}
    for phase in ("player", "confirm", "selection", "joint", "payoff", "eval"):
        with pytest.raises(ValueError, match="screening"):
            _schedule({}, spec | {"phase": phase, "anchors": {"c": [0, 1, 2]}})
    with pytest.raises(ValueError, match="Unknown"):
        _schedule({}, spec | {"phase": "screen", "anchors": {"t": [0, 1, 2]}})


def test_practice_anchors_require_unchanged_scheduled_teams():
    matches = [("a", "b", 17), ("b", "a", 17)]
    anchors = {"a": [2, 1, 0]}
    _validate_preview_anchors(anchors, matches)
    _validate_preview_anchors(None, None)
    with pytest.raises(ValueError, match="match_schedule"):
        _validate_preview_anchors(anchors, None)
    with pytest.raises(ValueError, match="match_schedule"):
        _validate_preview_anchors({"absent": [0, 1, 2]}, matches)
    with pytest.raises(ValueError, match="preview slots"):
        _validate_preview_anchors({"b": [0, 0, 2]}, matches)


def test_two_seat_cpu_search_traces_only_nominated_candidates(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    cycle = root / "artifacts/phase4/cycle02"
    teams = cycle / "psro/evolved_teams.txt"
    files = {
        "player": cycle / "player/gen_02/distilled.pt",
        "embeddings": root / "experiments/cycle03/inputs/target.npz",
        "format_json": root / "artifacts/gen9championsbssregmd.json",
    }
    if not all(path.is_file() for path in (teams, *files.values())):
        pytest.skip("Requires local Cycle 02 inputs")
    a, b = teams.read_text(encoding="utf-8-sig").splitlines()[:2]
    spec = {
        "phase": "screen",
        "worlds": 6,
        "teams": {"c": a, "control": a, "t": b},
        "cards": [["c", "t", 601], ["control", "t", 601]],
        "anchors": {"c": [3, 4, 5]},
        "hashes": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()
        },
    }
    first, second = _schedule(files, spec)
    assert first["preview_anchor"] == [3, 4, 5] and "preview_anchor" not in second
    # Keep the real paired Search implementation but reduce CPU rollout cost.
    cfg = cycle_matches.search_config(6)
    cfg.preview_rollout_turns = 2
    cfg.preview_max_opp = cfg.max_me_actions = cfg.max_opp_actions = 2
    monkeypatch.setattr(cycle_matches, "search_config", lambda worlds: cfg)
    left, right = battle(files, spec, device="cpu", workers=1)
    assert len(left["anchor_added"]) == 2 and all(
        type(x) is bool for x in left["anchor_added"]
    )
    assert "anchor_added" not in right
    assert left["brought"][1] == right["brought"][1]

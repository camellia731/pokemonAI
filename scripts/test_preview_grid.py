"""Small CPU regression tests against the frozen dual-proposal fixture."""

import json
from pathlib import Path

import numpy as np
import pytest

from pokezero import preview_grid

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "experiments/dual_proposal/results"
FILES = {
    "player": ROOT / "artifacts/phase4/cycle02/player/gen_02/distilled.pt",
    "format_json": ROOT / "artifacts/gen9championsbssregmd.json",
    "embeddings": ROOT / "experiments/cycle03/inputs/target.npz",
}
ROWS = [102, 3214, 3259, 0]


@pytest.fixture
def plan():
    data = json.loads((FIXTURE / "plan.json").read_bytes())
    return {
        "pool": [data["pool"][i] for i in ROWS],
        "history": data["history"],
        "targets": data["targets"],
        "hashes": data["hashes"],
        "p": data["p"],
    }


def test_saved_preview_matrix(tmp_path, plan):
    name, dest = tmp_path / "plan.json", tmp_path / "grid.npy"
    name.write_text(json.dumps(plan), encoding="utf8")
    args = ["--plan", str(name), "--device", "cpu", "--out", str(dest)]
    for key, path in FILES.items():
        args.extend(["--" + key.replace("_", "-"), str(path)])
    preview_grid.main(args)
    grid = np.load(dest, allow_pickle=False)
    expected = np.load(FIXTURE / "predictions.npy", allow_pickle=False)[ROWS]
    np.testing.assert_allclose(grid, expected, atol=2e-6)
    assert grid.dtype == np.float32
    with pytest.raises(FileExistsError):
        preview_grid.main(args)


def test_targets_keep_order_and_ignore_opponent_hidden_fields(plan):
    targets = list(plan["targets"].values())
    edited = []
    for raw in targets[-1].split("]"):
        mon = raw.split("|")
        mon[2:7] = ["leftovers", "pressure", "protect", "Bold", "4,4,4,4,4,4"]
        edited.append("|".join(mon))
    # Deliberately use non-alphabetical insertion order.
    plan["targets"] = {"z": targets[-1], "a": targets[0], "b": "]".join(edited)}
    grid = preview_grid.preview_grid(plan, **FILES)
    expected = np.load(FIXTURE / "predictions.npy", allow_pickle=False)[ROWS]
    np.testing.assert_allclose(
        grid[:, -3:], expected[:, [-1, len(plan["history"]), -1]], atol=2e-6
    )
    np.testing.assert_allclose(grid[:, -3], grid[:, -1], atol=2e-6)


@pytest.mark.parametrize("key", FILES)
def test_input_hashes_are_mandatory(plan, key):
    del plan["hashes"][key]
    with pytest.raises(ValueError, match=key):
        preview_grid.preview_grid(plan, **FILES)


def test_invalid_shapes_and_weights(plan):
    with pytest.raises(ValueError):
        preview_grid.preview_grid(plan | {"p": [1.0]}, **FILES)
    with pytest.raises(ValueError):
        preview_grid.preview_grid(plan | {"targets": {}}, **FILES)
    with pytest.raises(ValueError):
        preview_grid.preview_grid(plan | {"pool": plan["pool"][:1]}, **FILES)


def test_league_only_grid_reuses_history_scores(plan):
    plan["targets"] = {f"league{i}": t for i, t in enumerate(plan["history"])}
    grid = preview_grid.preview_grid(plan, **FILES)
    n = len(plan["history"])
    expected = np.load(FIXTURE / "predictions.npy", allow_pickle=False)[ROWS, :n]
    np.testing.assert_allclose(grid[:, :n], expected, atol=2e-6)
    np.testing.assert_array_equal(grid[:, :n], grid[:, n:])


def test_reordered_candidate_is_a_duplicate(plan):
    copy = "]".join(reversed(plan["pool"][0].split("]")))
    with pytest.raises(ValueError, match="Duplicate team"):
        preview_grid.preview_grid(plan | {"pool": [*plan["pool"], copy]}, **FILES)

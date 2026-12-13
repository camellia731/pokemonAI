"""Direct practice scheduling and append-only training windows."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from pokezero import direct_player as direct
from pokezero import scheduled_player
from pokezero.cycle_runner import Runner, files_at, freeze, read, snapshot
from pokezero.search_distill import SearchDistillBuffer

ROOT = Path(__file__).resolve().parents[1]
CYCLE = ROOT / "artifacts/phase4/cycle02"
FILES = {
    "player": CYCLE / "player/gen_02/distilled.pt",
    "embeddings": ROOT / "experiments/cycle03/inputs/target.npz",
    "format_json": ROOT / "artifacts/gen9championsbssregmd.json",
}
BUDGET = {
    "seed": 31,
    "practice_repeats": 2,
    "epochs": 1,
    "batch_size": 128,
    "buffer_rounds": 3,
}


def _plan(teams):
    return {
        "history": teams[:2],
        "pool": teams[2:6],
        "picks": {"exploit": [0, 1], "explore": [2, 3]},
        "origins": [
            {"slots": [0]},
            {"slots": [1]},
            {"slots": [2, 0, 5]},
            {"slots": [1, 4, 3]},
        ],
    }


def test_schedule_avoids_public_mirror_and_rotates_opponents():
    def pack(i):
        return "]".join(f"s{i}{j}||item{i}|a|tackle" for j in range(6))

    plan = _plan([pack(i) for i in range(6)])
    plan["pool"][0] = pack(0).replace("item0", "other")
    data = direct.manifest(plan, BUDGET)
    assert direct.manifest(plan, BUDGET) == data
    games = data["training_schedule"]
    assert len(games) == 16
    assert set(data["preview_anchors"]) == set(plan["pool"][2:])
    assert len({s for _, _, s in games}) == 8
    for (left, right, seed), swap in zip(games[::2], games[1::2], strict=True):
        assert [right, left, seed] == swap
        assert 1_500_000_000 <= seed < 2**31
        assert direct._public(left) != direct._public(right)
    assert {b for a, b, _ in games if a == plan["pool"][2]} == set(plan["history"])
    plan["origins"][2]["slots"] = [3, 3, 5]
    with pytest.raises(ValueError, match="slots"):
        direct.manifest(plan, BUDGET)


def test_real_cpu_rolling_window(tmp_path, monkeypatch):
    """Keep real worker, anchor, serialization, optimization and receipt code. Shrink Search."""
    pool = CYCLE / "psro/evolved_teams.txt"
    if not all(path.is_file() for path in (pool, *FILES.values())):
        pytest.skip("Needs the local Cycle 02 player, teams and format")
    teams = pool.read_text(encoding="utf-8-sig").splitlines()
    plan = _plan(list({direct._public(team): team for team in teams}.values()))
    original = scheduled_player.collect_search_distill_data_multiprocess

    def small_search(**kwargs):
        assert kwargs["search_cfg"].worlds == 6
        kwargs["search_cfg"] = replace(
            kwargs["search_cfg"],
            worlds=1,
            preview_worlds=1,
            preview_max_me=4,
            preview_max_opp=2,
            preview_rollout_turns=2,
            max_me_actions=2,
            max_opp_actions=2,
        )
        return original(**kwargs, turn_limit=2, preview_n_env=256)

    monkeypatch.setattr(
        scheduled_player, "collect_search_distill_data_multiprocess", small_search
    )
    monkeypatch.setenv("SEARCH_WORKER_RAYON_THREADS", "2")
    old = torch.get_num_threads()
    paths, sizes = [], []
    try:
        for i in range(4):
            path = tmp_path / str(i)
            opts = BUDGET | {"seed": i, "practice_repeats": 1}
            for k, dst in files_at(path / "inputs").items():
                snapshot(dst, FILES[k])
            runner = Runner(path, "cpu", 1)
            candidate = direct.practice(runner, plan, opts, paths)
            freeze(path / "report.json", {"receipts": runner.receipts})
            dest = path / "jobs/train/result"
            metrics = read(dest / "metrics.json")
            fresh = SearchDistillBuffer.load_npz_dict(dest / "buffer.npz")
            sizes.append(len(fresh["ids"]))
            assert metrics["collect"]["total_steps"] == sizes[-1] > 0
            assert metrics["buffer"]["rounds"] == min(i + 1, 3)
            assert metrics["buffer"]["total_steps"] == sum(sizes[-3:])
            assert (
                direct.practice(Runner(path, "verify", 1), plan, opts, paths)
                == candidate
            )
            if i < 2:
                assert candidate is None and metrics["fit"] is None
                assert not (dest / "candidate.pt").exists()
            else:
                assert candidate.is_file()
                assert metrics["fit"]["examples_per_epoch"] == sum(sizes[-3:])
                model, meta = scheduled_player.load_checkpoint(candidate)
                assert meta["extra"] == metrics["fit"]
                assert all(torch.isfinite(p).all() for p in model.parameters())
            paths.append(path)
        inputs = metrics["fit"]["inputs"]
        assert direct._previous(paths, inputs | {"player": "new"}, 3, 42) == []
        with pytest.raises(ValueError, match="Repeated"):
            direct._previous(paths, inputs, 3, 3)
        (dest / "buffer.npz").write_bytes(b"broken")
        with pytest.raises(ValueError, match="changed"):
            direct._previous(paths, inputs, 3, 42)
    finally:
        torch.set_num_threads(old)

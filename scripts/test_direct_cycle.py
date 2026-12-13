"""Check the production lifecycle with real drafting and deterministic battle fixtures."""

import shutil
from pathlib import Path

import pytest

from pokezero import (
    cycle_job,
    cycle_store,
)
from pokezero import direct_cycle as direct
from pokezero import direct_learning as learning
from pokezero.cycle_runner import digest, freeze, hashes, read

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/phase4/cycle02"
BASE = DATA / "psro/drafter.pt"
FILES = {
    "format_json": ROOT / "artifacts/gen9championsbssregmd.json",
    "embeddings": ROOT / "experiments/cycle03/inputs/target.npz",
    "player": DATA / "player/gen_02/distilled.pt",
}


def record(i, seed, score):
    return {
        "id": i,
        "scores": [score] * 2,
        "seed": seed,
        "completed": [True] * 2,
        "brought": [[[0, 1, 2], [3, 4, 5]]] * 2,
    }


def test_old_snapshot_is_inspectable_but_not_a_training_parent(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "003"
    freeze(run / "trial.json", {"base": "before", "inputs": {}})
    freeze(run / "report.json", {"trial": digest(run / "trial.json")})
    sha = digest(run / "report.json")
    freeze(run / "applied.json", {"id": "old", "report": sha})
    monkeypatch.setattr(cycle_store, "_revision", lambda *_: {"evidence": sha})
    assert direct._lineage(tmp_path, "old", inspect_only=True) is None
    with pytest.raises(ValueError, match="Unrecognized"):
        direct._lineage(tmp_path, "old")
    (run / "trial.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed"):
        direct._lineage(tmp_path, "old", inspect_only=True)


def test_drafter_gate():
    tags = {f"league{i}": f"opponent{i}" for i in range(5)}
    rows = [[f"{kind}{i}" for i in range(5)] for kind in "abc"]
    plan = {"targets": tags, "hashes": {}}
    args = (plan, {"seed": 15, "draft_pairs": 2}, {"old": rows[:2], "new": rows[1:]})
    req, roles = learning.comparison(*args, set())
    assert "anchors" not in req and len(req["cards"]) == 30
    with pytest.raises(ValueError, match="Reused"):
        learning.comparison(*args, {req["cards"][0][-1]})
    data = [
        record(i, s, int(req["teams"][a].startswith("c")))
        for i, (a, b, s) in enumerate(req["cards"])
    ]
    gate = learning.verdict(req, data, roles, tags, 0.05)
    assert gate["gaps_by_opponent"] == [4] * 5 and gate["promote"]
    data[0]["completed"][0] = False
    data[0]["scores"][0] = 0.5
    assert not learning.verdict(req, data, roles, tags, 0.05)["promote"]


def fake_job(files, request, out, *, device, workers, challenger=None):
    spec = read(request)
    phase = spec["phase"]
    if phase == "train":
        data = read(out.parent / "practice.json")["training_schedule"]
        n = len(data)
        steps = n * 4
        stats = {
            "games": n,
            "intact_games": n,
            "both_search_games": n,
            "augmented_teams": 0,
            "total_steps": steps,
            "preview_searched": 2 * n,
            "searched_steps": steps,
            "scheduled_results": [
                {"seed": s, "p1_anchor_added": False, "p2_anchor_added": False}
                for _, _, s in data
            ],
        }
        count = 1 + len(spec["replay"])
        window = {
            "rounds": count,
            "steps": steps,
            "required": spec["buffer_rounds"],
            "total_steps": steps + sum(spec["replay_steps"]),
            "replay": spec["replay"],
        }
        out.mkdir()
        (out / "buffer.npz").write_bytes(str(spec["seed"]).encode())
        fit = None
        if count == window["required"]:
            fit = {
                "epochs": [{"early_stopped_kl": False}],
                "buffer": window,
                "examples_per_epoch": window["total_steps"],
                "inputs": spec["hashes"],
                **{k: spec[k] for k in ("manifest", "seed", "batch_size")},
            }
            shutil.copyfile(files["player"], out / "candidate.pt")
        freeze(out / "metrics.json", {"fit": fit, "collect": stats, "buffer": window})
        return
    assert (phase == "player") == bool(challenger)
    rows = []
    for i, (a, b, seed) in enumerate(spec["cards"]):
        # Hold the first round, then change a single team under the old player.
        win = phase in ("screen", "selection") or (
            phase == "confirm" and request.parents[2].name == "2" and a.startswith("c")
        )
        row = record(i, seed, int(win))
        if a in spec.get("anchors", {}):
            row["anchor_added"] = [True, False]
        rows.append(row)
    freeze(out / "scores.json", {"sha256": digest(request), "records": rows})


def test_direct_lifecycle(tmp_path, monkeypatch):
    if not all(p.exists() for p in [*FILES.values(), BASE]):
        pytest.skip("Needs local models and format")
    league = (
        (DATA / "psro/evolved_teams.txt").read_text(encoding="utf8").splitlines()[:3]
    )
    source = {"history": league, "p": [0.5, 0.3, 0.2], "hashes": hashes(FILES)}
    budget = read(ROOT / "experiments/cycle_live/direct_budget.json") | {
        "proposals": 3,
        "practice_repeats": 1,
        "selection_pairs": 1,
        "screen_pairs": 1,
        "player_pairs": 1,
        "confirm_pairs": 5,
        "payoff_pairs": 1,
        "draft_pairs": 1,
        "bc_steps": 1,
        "epochs": 1,
        "posterior_draws": 2,
    }
    monkeypatch.setattr(cycle_job, "execute", fake_job)
    monkeypatch.setattr(direct, "_verify_student", lambda *_: None)
    versions = []
    for i in range(3):
        path = tmp_path / "runs" / str(i)
        plan = direct.initialize(
            tmp_path,
            path,
            FILES,
            BASE if not i else None,
            budget | {"seed": 567 + i},
            source=source if not i else None,
            panel=read(ROOT / "experiments/cycle_live/inputs/panel.json")[:12]
            if i == 2
            else None,
        )
        assert len(plan["counts"]) == i * 3
        assert (
            not {plan["origins"][j]["species"] for j in plan["picks"]["explore"]}
            & plan["counts"].keys()
        )
        before = cycle_store.current(tmp_path)[0]
        direct.run(tmp_path, path, backend="cpu", workers=1, until="screen")
        with pytest.raises(ValueError, match="Complete"):
            direct.run(tmp_path, path, backend="verify", workers=1, publish=True)
        result = direct.run(tmp_path, path, backend="cpu", workers=1)
        assert cycle_store.current(tmp_path)[0] == before
        assert result["bc"]["rounds"] == i + 1
        assert result["bc"]["fit"]["slots"] == 12 * (i + 1)
        assert not result["bc"]["promote"]
        assert (
            ("drafter" in result["games"]) == ("player" in result["games"]) == (i == 2)
        )
        assert result["replaced_team"] == (i == 2)
        for _ in range(2):
            assert (
                direct.run(tmp_path, path, backend="verify", workers=1, publish=True)
                == result
            )
        versions.append(cycle_store.current(tmp_path)[0])
    assert len(set(versions)) == 3
    cycle_store.rollback(tmp_path, expected=versions[-1])
    assert len(direct._lineage(tmp_path, cycle_store.current(tmp_path)[0])) == 2
    (path / "bc/candidate.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Changed draft update"):
        direct.run(tmp_path, path, backend="verify", workers=1)

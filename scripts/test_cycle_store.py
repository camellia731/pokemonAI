"""Local snapshot integrity, interrupted publication, rollback and competing writers."""

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from pokezero.cycle_store import connect, current, publish, rollback


def _team(i):
    return "]".join(
        f"mon{i}{j}||item{j}|ability|protect,tackle|Bold|||||50|" for j in range(6)
    )


TEAMS = [_team(1), _team(2)]
P = [0.25, 0.75]
REPORT = hashlib.sha256(b"report").hexdigest()


@pytest.fixture
def inputs(tmp_path):
    files = {k: tmp_path / k for k in ("player", "format_json", "embeddings")}
    for key, path in files.items():
        path.write_bytes(key.encode())
    return tmp_path / "live", files


def _publish(root, files, expected, *, report=REPORT, p=P):
    return publish(
        root, files=files, history=TEAMS, p=p, evidence=report, expected=expected
    )


def test_initial_snapshot_and_reconnect(inputs):
    root, files = inputs
    version = connect(root, files, TEAMS, P)
    assert connect(root, files, TEAMS, P) == version
    active, model, league = current(root)
    assert model == root / "versions" / version / "player.pt"
    assert active == version
    assert league == {
        "history": TEAMS,
        "p": P,
        "hashes": {
            k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()
        },
    }
    files["player"].write_bytes(b"changed")
    assert model.read_bytes() == b"player"
    with pytest.raises(ValueError):
        connect(root, files, TEAMS, P)
    with pytest.raises(ValueError):
        rollback(root, expected=version)


@pytest.mark.parametrize(
    "p",
    [
        [],
        [1],
        [0, 0],
        [0.5, 0.49],
        [-1, 2],
        [True, 0],
        [0, float("nan")],
        [float("inf"), 0],
    ],
)
def test_invalid_weights(inputs, p):
    root, files = inputs
    with pytest.raises(ValueError):
        connect(root, files, TEAMS, p)
    assert not (root / "active.json").exists()


def test_duplicate_roster_and_invalid_publication(inputs):
    root, files = inputs
    clone = "]".join(reversed(TEAMS[0].split("]"))).replace(
        "protect,tackle", "tackle,protect"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        connect(root, files, [TEAMS[0], clone], P)
    version = connect(root, files, TEAMS, P)
    with pytest.raises(ValueError):
        _publish(root, files, version, report="not a digest")
    files["embeddings"].write_bytes(b"different")
    with pytest.raises(ValueError):
        _publish(root, files, version)
    assert current(root)[0] == version


def test_publish_retry_and_rollback_do_not_reactivate_stale_ids(inputs):
    root, files = inputs
    a = connect(root, files, TEAMS, P)
    files["player"].write_bytes(b"player-b")
    b = _publish(root, files, a)
    assert _publish(root, files, a) == b
    assert _publish(root, files, b) == b
    with pytest.raises(ValueError):
        _publish(root, files, a, p=P[::-1])
    c = _publish(root, files, b, report="c" * 64, p=P[::-1])
    assert current(root)[2]["p"] == P[::-1]
    with pytest.raises(ValueError):
        rollback(root, expected=b)
    with pytest.raises(ValueError):
        _publish(root, files, a)
    d = rollback(root, expected=c)
    assert current(root)[1].read_bytes() == b"player-b"
    assert current(root)[2]["p"] == P
    e = rollback(root, expected=d)
    assert len({a, b, c, d, e}) == 5
    assert current(root)[1].read_bytes() == b"player"
    with pytest.raises(ValueError):
        _publish(root, files, a)
    with pytest.raises(ValueError):
        _publish(root, files, e)
    with pytest.raises(ValueError):
        rollback(root, expected=e)
    assert current(root)[0] == e


@pytest.mark.parametrize("filename", ["player.pt", "league.json", "revision.json"])
def test_corruption_blocks_reuse(inputs, filename):
    root, files = inputs
    version = connect(root, files, TEAMS, P)
    (root / "versions" / version / filename).write_bytes(b"tampered")
    with pytest.raises(ValueError):
        current(root)
    with pytest.raises(ValueError):
        _publish(root, files, version)


def test_reject_invalid_version_path(inputs):
    root, files = inputs
    connect(root, files, TEAMS, P)
    (root / "active.json").write_text(json.dumps({"id": "../../other"}))
    with pytest.raises(ValueError):
        current(root)


def test_interrupted_pointer_swap_is_retryable(inputs, monkeypatch):
    root, files = inputs

    def fail(*args):
        raise OSError("Interrupted before activation")

    with monkeypatch.context() as context:
        context.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            connect(root, files, TEAMS, P)
    version = connect(root, files, TEAMS, P)
    files["player"].write_bytes(b"next")
    with monkeypatch.context() as context:
        context.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            _publish(root, files, version)
    assert current(root)[0] == version
    after = _publish(root, files, version)
    assert current(root)[0] == after != version
    assert len(list((root / "versions").iterdir())) == 2


def test_compare_and_swap_one_winner(inputs):
    root, files = inputs
    version = connect(root, files, TEAMS, P)

    def compete(digest):
        try:
            return _publish(root, files, version, report=digest)
        except ValueError as exc:
            assert "Stale" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(compete, ["a" * 64, "b" * 64]))
    assert results.count(None) == 1
    assert current(root)[0] in results


def test_process_exit_releases_os_lock(inputs):
    root, files = inputs
    version = connect(root, files, TEAMS, P)
    command = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from pokezero.cycle_store import _lock\n"
        "with _lock(Path(sys.argv[1])):\n"
        "    os._exit(0)\n"
    )
    subprocess.run(
        [sys.executable, "-B", "-c", command, str(root)], check=True, timeout=20
    )
    assert _publish(root, files, version) != version

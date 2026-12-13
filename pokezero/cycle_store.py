"""Local immutable league snapshots, with a single atomic active pointer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from pokezero.cycle_candidates import _check_roster

_FILES = {"player", "format_json", "embeddings"}


@contextmanager
def _lock(root):
    # The persistent file is only a lock target. The OS releases ownership
    # when the descriptor closes, including after process termination.
    with (root / ".lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def _bytes(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _check_league(league):
    if not isinstance(league, dict) or league.keys() != {"history", "p", "hashes"}:
        raise ValueError("Invalid league snapshot")
    history, p, hashes = league["history"], league["p"], league["hashes"]
    _check_roster(history)
    if (
        not isinstance(hashes, dict)
        or hashes.keys() != _FILES
        or not isinstance(p, list)
        or len(p) != len(history)
        or not all(type(w) in (int, float) and 0 <= w <= 1 for w in p)
        or not math.isclose(math.fsum(p), 1)
    ):
        raise ValueError("Unexpected input files or league weights")
    for digest in hashes.values():
        _sha(digest)
    return league


def _league(files, history, p):
    if files.keys() != _FILES:
        raise ValueError("Unexpected input files")
    return _check_league(
        {
            "history": history,
            "p": p,
            "hashes": {k: digest(v) for k, v in files.items()},
        }
    )


def _revision(root, version):
    raw = (root / "versions" / _sha(version) / "revision.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != version:
        raise ValueError("Corrupt revision metadata")
    return json.loads(raw)


def _snapshot(root, version):
    info = _revision(root, version)
    folder = root / "versions" / version
    raw = (folder / "league.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["league"]:
        raise ValueError("Corrupt league snapshot")
    league = _check_league(json.loads(raw))
    player = folder / "player.pt"
    if digest(player) != league["hashes"]["player"]:
        raise ValueError("Corrupt player snapshot")
    return version, player, league


def _active(root):
    pointer = json.loads((root / "active.json").read_bytes())
    if not isinstance(pointer, dict) or pointer.keys() != {"id"}:
        raise ValueError("Invalid active snapshot pointer")
    return _snapshot(root, pointer["id"])


def _install(root, player, league, *, previous=None, undo=None, evidence=None):
    """Persist a complete version before replacing the only mutable pointer."""
    raw = _bytes(league)
    metadata = _bytes(
        {
            "previous": previous,
            "undo": undo,
            "evidence": evidence,
            "league": hashlib.sha256(raw).hexdigest(),
        }
    )
    version = hashlib.sha256(metadata).hexdigest()
    final = root / "versions" / version
    with TemporaryDirectory(dir=root) as tmp:
        pending = Path(tmp) / "snapshot"
        if final.exists():  # A previous attempt stopped before the pointer swap.
            _snapshot(root, version)
        else:
            pending.mkdir()
            with (
                Path(player).open("rb") as src,
                (pending / "player.pt").open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            if digest(pending / "player.pt") != league["hashes"]["player"]:
                raise ValueError("Player changed while taking snapshot")
            _write(pending / "league.json", raw)
            _write(pending / "revision.json", metadata)
            pending.rename(final)
        pointer = Path(tmp) / "active.json"
        _write(pointer, _bytes({"id": version}))
        os.replace(pointer, root / "active.json")
    return version


def connect(root: Path, files: dict, history: list[str], p: list[float]) -> str:
    """Initialize a store once, or verify the caller is using its active snapshot."""
    (root / "versions").mkdir(parents=True, exist_ok=True)
    with _lock(root):
        league = _league(files, history, p)
        if (root / "active.json").exists():
            version, _, current_league = _active(root)
            if league != current_league:
                raise ValueError("Inputs differ from the active snapshot")
            return version
        # Only a single orphaned initial commit may precede first activation.
        for path in (root / "versions").iterdir():
            if (
                _revision(root, path.name)["previous"] is not None
                or _snapshot(root, path.name)[2] != league
            ):
                raise ValueError("Missing active pointer for an existing store")
        return _install(root, files["player"], league)


def current(root: Path) -> tuple[str, Path, dict]:
    """Read one coherent version. Its player path survives subsequent publications."""
    with _lock(root):
        return _active(root)


def publish(
    root: Path,
    *,
    expected: str,
    files: dict,
    history: list[str],
    p: list[float],
    evidence: str,
) -> str:
    """Compare and swap the active snapshot, allowing only an identical immediate retry."""
    _sha(evidence)
    with _lock(root):
        version, _, before = _active(root)
        info = _revision(root, version)
        if expected != version and not (
            expected == info["previous"] and info["evidence"] == evidence
        ):
            raise ValueError("Stale expected version")
        league = _league(files, history, p)
        if any(
            before["hashes"][k] != league["hashes"][k]
            for k in ("format_json", "embeddings")
        ):
            raise ValueError("Rules or embeddings changed during the cycle")
        if info["evidence"] == evidence and league == before:
            return version
        # Include rolled-back publications in the evidence history.
        while True:
            if info["evidence"] == evidence:
                raise ValueError("Evidence already published")
            if info["previous"] is None:
                break
            info = _revision(root, info["previous"])
        return _install(
            root,
            files["player"],
            league,
            previous=version,
            undo=version,
            evidence=evidence,
        )


def rollback(root: Path, *, expected: str) -> str:
    """Restore the preceding state under a fresh ID so stale writers stay stale."""
    with _lock(root):
        version, _, _ = _active(root)
        if version != expected:
            raise ValueError("Stale expected version")
        target = _revision(root, version)["undo"]
        if target is None:
            raise ValueError("No earlier snapshot to restore")
        _, player, league = _snapshot(root, target)
        return _install(
            root, player, league, previous=version, undo=_revision(root, target)["undo"]
        )

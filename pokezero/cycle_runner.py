"""Immutable requests and recoverable jobs. No league changes in this module."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from pokezero.cycle_decision import validate
from pokezero.cycle_store import digest

NAMES = {"player": "player.pt", "format_json": "fmt.json", "embeddings": "target.npz"}
# The two Ninjask wheels both report 0.4.5 but simulate different switch turns.
SEARCH_REVISION = "singles-pending-move-v1"


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Frozen evidence changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        pending.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        pending.rename(path)


def snapshot(path, source):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            pending = Path(tmp) / path.name
            shutil.copyfile(source, pending)
            pending.rename(path)
    if digest(path) != digest(source):
        raise ValueError(f"Frozen file changed: {path}")


def files_at(folder):
    return {k: folder / v for k, v in NAMES.items()}


def hashes(files):
    return {k: digest(p) for k, p in files.items()}


class Runner:
    def __init__(self, path, backend, workers):
        self.path = path
        self.backend = backend
        self.workers = workers
        self.receipts = {}
        trial = path / "trial.json"
        self.search_revision = (
            read(trial).get("search_revision") if trial.exists() else SEARCH_REVISION
        )

    def _local(self, folder, files, challenger, replay_names):
        from pokezero.cycle_job import execute

        if (folder / "call.json").exists():
            raise ValueError("Resume this stage with the original Modal backend")
        started = time.monotonic()
        with TemporaryDirectory(dir=folder) as tmp:
            out = Path(tmp) / "output"
            if (folder / "practice.json").exists():
                snapshot(out.parent / "practice.json", folder / "practice.json")
            for name in replay_names:
                snapshot(out.parent / name, folder / name)
            execute(
                files,
                folder / "request.json",
                out,
                device=self.backend,
                workers=self.workers,
                challenger=challenger,
            )
            receipt = {
                "inputs": {"request.json": digest(folder / "request.json")},
                "outputs": {p.name: digest(p) for p in out.iterdir()},
                "seconds": time.monotonic() - started,
            }
            freeze(out / "receipt.json", receipt)
            out.rename(folder / "result")

    def job(self, request, *, challenger=None, practice=None, source=None, replay=()):
        phase = request["phase"]
        folder = self.path / "jobs" / phase
        source = source or self.path / "inputs"
        files = files_at(source)
        if request["hashes"] != hashes(files):
            raise ValueError("Unexpected inputs")
        freeze(folder / "request.json", request)
        if practice is not None:
            snapshot(folder / "practice.json", practice)
        if challenger is not None:
            snapshot(folder / "challenger.pt", challenger)
        replay_names = []
        if phase == "train":
            if not request.get("buffer_rounds"):
                raise ValueError("Expected a rolling practice window")
            if [digest(p) for p in replay] != request["replay"]:
                raise ValueError("Replay sources changed")
            ready = len(replay) + 1 == request["buffer_rounds"]
            if ready:
                for i, buf in enumerate(replay):
                    replay_names.append(f"replay-{i}.npz")
                    snapshot(folder / replay_names[-1], buf)
        dest = folder / "result"
        if not dest.exists():
            if self.backend != "verify" and self.search_revision != SEARCH_REVISION:
                raise ValueError(
                    "Search changed since this trial was prepared. Start a fresh trial."
                )
            print("Running", phase, flush=True)
            if self.backend == "modal":
                root = Path(__file__).resolve().parents[1]
                subprocess.run(
                    [
                        "uv",
                        "run",
                        "--no-project",
                        "--with",
                        "modal==1.7.0",
                        "--python",
                        "3.13",
                        "python",
                        "-u",
                        "-m",
                        "experiments.cycle_live.cloud",
                        str(folder.resolve()),
                        str(source.resolve()),
                        str(self.workers),
                    ],
                    check=True,
                    cwd=root,
                    env={**os.environ, "PYTHONPATH": str(root)},
                )
            elif self.backend in ("cpu", "cuda"):
                self._local(folder, files, challenger, replay_names)
            else:
                raise FileNotFoundError(f"Missing job result: {dest}")
        meta = read(dest / "receipt.json")
        expected = ("scores.json",)
        if phase == "train":
            expected = ("buffer.npz", "metrics.json") + (
                ("candidate.pt",) if ready else ()
            )
            if (dest / "candidate.pt").exists() != ready:
                raise ValueError("Unexpected student checkpoint status")
        if meta["inputs"]["request.json"] != digest(folder / "request.json") or meta[
            "outputs"
        ] != {name: digest(dest / name) for name in expected}:
            raise ValueError(f"Wrong request or result for {phase}")
        self.receipts[phase] = digest(dest / "receipt.json")
        if phase == "train":
            info = read(dest / "metrics.json")
            if not ready:
                if info["fit"] is not None:
                    raise ValueError("Unexpected fit before the window is full")
                return dest
            if (
                info["fit"]["manifest"] != request["manifest"]
                or info["fit"]["inputs"] != request["hashes"]
                or info["fit"]["seed"] != request["seed"]
                or info["fit"]["batch_size"] != request["batch_size"]
            ):
                raise ValueError("Wrong student inputs")
            return dest
        data = read(dest / "scores.json")
        if data["sha256"] != digest(folder / "request.json"):
            raise ValueError("Mismatched scores")
        validate(request, data["records"])
        return data["records"]

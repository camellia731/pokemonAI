"""Stateless A10 job. Only the calling workstation publishes a generation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

if modal.is_local():
    here = Path(__file__).resolve().parent.parent / "cycle03"
    root = here.parents[1]
    # Verify identity even if somebody tries the raw Modal deploy CLI.
    subprocess.run(
        [
            sys.executable,
            str(here / "account.py"),
            os.environ.get("MODAL_PROFILE", ""),
            os.environ.get("CYCLE03_MODAL_WORKSPACE", ""),
        ],
        check=True,
    )

inputs = modal.Volume.from_name("pokemonai-cycle03-inputs-v1").with_mount_options(
    read_only=True
)
wheel = "ninjask-0.4.5-cp312-abi3-manylinux_2_34_x86_64.whl"


def image_for_engine():
    """The current worker needs no legacy PSRO sources or calibration files."""
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "torch==2.12.0", index_url="https://download.pytorch.org/whl/cu130"
        )
        .uv_pip_install("numpy==2.2.6", "scipy==1.17.1")
    )
    if modal.is_local():
        image = image.add_local_file(
            Path(__file__).resolve().parent / "inputs" / wheel,
            "/tmp/" + wheel,
            copy=True,
        )
    image = image.run_commands("python -m pip install --no-deps /tmp/" + wheel).env(
        {
            "PYTHONPATH": "/bench",
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "RAYON_NUM_THREADS": "12",
            "FINALS_RAYON_NUM_THREADS": "2",
            "SEARCH_WORKER_RAYON_THREADS": "2",
            "PSRO_RAW_WORKERS": "4",
        }
    )
    if modal.is_local():
        source_dir = root / "pokezero"
        for p in sorted(source_dir.glob("*.py")):
            image = image.add_local_file(p, "/bench/pokezero/" + p.name)
        image = image.add_local_file(here / "inputs/target.npz", "/bench/target.npz")
        image = image.add_local_file(
            root / "artifacts/gen9championsbssregmd.json", "/bench/fmt.json"
        )
    return image


app = modal.App("pokemonai-league-cycle")
image = image_for_engine()
BASE = Path("/previous/cycle02/player/gen_02/distilled.pt")


def hashes(files):
    return {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}


def replay_files(files):
    request = json.loads(files["request.json"])
    count = len(request.get("replay", []))
    if request.get("buffer_rounds") == count + 1:
        return [f"replay-{i}.npz" for i in range(count)]
    return []


@app.function(
    image=image,
    gpu="A10",
    cpu=(12, 12),
    memory=(32768, 32768),
    timeout=2400,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/previous": inputs},
)
def run(files, workers):
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        replay = replay_files(files)
        for name, data in files.items():
            if (
                name
                not in {
                    "request.json",
                    "practice.json",
                    "challenger.pt",
                    "player.pt",
                    "fmt.json",
                    "target.npz",
                }
                and name not in replay
            ):
                raise ValueError("Unexpected input")
            (folder / name).write_bytes(data)
        for name, src in [
            ("player.pt", BASE),
            ("fmt.json", "/bench/fmt.json"),
            ("target.npz", "/bench/target.npz"),
        ]:
            if name not in files:
                (folder / name).symlink_to(src)
        subprocess.run(
            [sys.executable, "-u", "-m", "pokezero.cycle_job", tmp, str(workers)],
            cwd="/bench",
            check=True,
        )
        result = {p.name: p.read_bytes() for p in (folder / "output").iterdir()}
        return result, {
            "inputs": hashes(files),
            "outputs": hashes(result),
            "seconds": time.monotonic() - started,
        }


def submit(folder, src, workers):
    local = Path(__file__).resolve().parents[2]
    files = {"request.json": (folder / "request.json").read_bytes()}
    for name in ("practice.json", "challenger.pt", *replay_files(files)):
        if (folder / name).exists():
            files[name] = (folder / name).read_bytes()
    for name, path in [
        ("player.pt", "artifacts/phase4/cycle02/player/gen_02/distilled.pt"),
        ("fmt.json", "artifacts/gen9championsbssregmd.json"),
        ("target.npz", "experiments/cycle03/inputs/target.npz"),
    ]:
        if (src / name).read_bytes() != (local / path).read_bytes():
            files[name] = (src / name).read_bytes()
    payload = hashes(files)
    handle = folder / "call.json"
    dest = folder / "result"
    if dest.exists():
        raise FileExistsError(dest)
    if handle.exists():
        h = json.loads(handle.read_bytes())
        if h["inputs"] != payload or h["workers"] != workers:
            raise ValueError("Request changed")
        call = modal.FunctionCall.from_id(h["id"])
    else:
        call = run.spawn(files, workers)
        with handle.open("x") as stream:
            json.dump(
                {"id": call.object_id, "inputs": payload, "workers": workers}, stream
            )
    try:
        output, meta = call.get()
    except (
        subprocess.CalledProcessError,
        modal.exception.FunctionTimeoutError,
        modal.exception.OutputExpiredError,
    ):
        # Only a definitive failure or an expired result can authorize a new call
        # on a subsequent resume. A disconnect keeps the same handle.
        handle.rename(folder / f"failed-{time.time_ns()}.json")
        raise
    if meta["inputs"] != payload or meta["outputs"] != hashes(output):
        raise ValueError("Integrity failure")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        pending = Path(tmp)
        for name, data in output.items():
            if name not in {
                "metrics.json",
                "candidate.pt",
                "scores.json",
                "buffer.npz",
            }:
                raise ValueError(name)
            (pending / name).write_bytes(data)
        (pending / "receipt.json").write_text(json.dumps(meta), encoding="utf8")
        pending.rename(dest)
    print(folder.name, round(meta["seconds"], 1), "s")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("workers", type=int)
    a = cli.parse_args()
    with modal.enable_output(), app.run(detach=True):
        submit(a.folder, a.source, a.workers)

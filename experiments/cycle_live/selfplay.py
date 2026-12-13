"""Run bounded, resumable self-play on the same Modal account and image as the league."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from experiments.cycle_live.cloud import BASE, hashes, image, inputs

app = modal.App("pokemonai-selfplay-cup")
SOURCE = Path("artifacts/phase4/direct_comparison/runs/paired003/inputs")
WEIGHTS = ("drafter.pt", "optim.pt")
OUTPUTS = {*WEIGHTS, "stats.json", "eval.json", "games.jsonl.gz"}
PLAYER_OUTPUTS = {"player.pt", "buffer.npz", "distill.json"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.function(
    image=image,
    gpu="A10",
    cpu=(10, 12),
    memory=32768,
    timeout=1800,
    retries=0,
    max_containers=1,
    scaledown_window=30,
    volumes={"/previous": inputs},
)
def train(plan, start, initial, previous):
    began = time.monotonic()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, source in (
            ("player.pt", BASE),
            ("fmt.json", "/bench/fmt.json"),
            ("target.npz", "/bench/target.npz"),
        ):
            (folder / name).symlink_to(source)
        (folder / "drafter.pt").write_bytes(initial)
        if {k: digest(folder / k) for k in plan["inputs"]} != plan["inputs"]:
            raise ValueError("Mismatched model or format")
        if start:
            parent = folder / "previous"
            parent.mkdir()
            for name in WEIGHTS + (
                ("player.pt",) if plan.get("search_workers") else ()
            ):
                (parent / name).write_bytes(previous[name])
        out = folder / "result"
        (folder / "plan.json").write_text(json.dumps(plan))
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "pokezero.selfplay_cup",
                str(folder),
                str(start),
            ],
            cwd="/bench",
            check=True,
        )
        results = {f.name: f.read_bytes() for f in out.iterdir()}
    return results, {
        "start": start,
        "previous": hashes(previous),
        "outputs": hashes(results),
        "seconds": time.monotonic() - began,
    }


def run(out, blocks, **config):
    mixed = config.get("search_workers", 0)
    weights = WEIGHTS + (("player.pt",) if mixed else ())
    plan = config | {
        "inputs": {
            n: digest(SOURCE / n)
            for n in ("drafter.pt", "player.pt", "fmt.json", "target.npz")
        },
        "source": {p.name: digest(p) for p in sorted(Path("pokezero").glob("*.py"))},
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    if not path.exists():
        with path.open("x") as f:
            json.dump(plan, f, allow_nan=False)
    if json.loads(path.read_bytes()) != plan:
        raise ValueError("Settings, source or input changed. Use a new directory.")
    previous = {}
    for i in range(blocks):
        start = config["steps"] * i
        dest = out / f"step-{start + config['steps']:04d}"
        if not dest.exists():
            handle = out / (dest.name + ".call.json")
            if handle.exists():
                call = modal.FunctionCall.from_id(json.loads(handle.read_bytes())["id"])
            else:
                call = train.spawn(
                    plan, start, (SOURCE / "drafter.pt").read_bytes(), previous
                )
                with handle.open("x") as f:
                    json.dump({"id": call.object_id}, f)
            try:
                results, receipt = call.get()
            except (
                subprocess.CalledProcessError,
                modal.exception.FunctionTimeoutError,
                modal.exception.OutputExpiredError,
            ):
                handle.rename(out / f"{dest.name}.failed-{time.time_ns()}.json")
                raise
            expected = OUTPUTS | (PLAYER_OUTPUTS if mixed else set())
            if not start:
                expected = expected | {"initial.json"}
            if set(results) != expected or hashes(results) != receipt["outputs"]:
                raise ValueError("Incomplete checkpoint")
            with TemporaryDirectory(dir=out) as tmp:
                folder = Path(tmp) / "result"
                folder.mkdir()
                for name, data in results.items():
                    (folder / name).write_bytes(data)
                (folder / "receipt.json").write_text(
                    json.dumps(receipt), encoding="utf8"
                )
                folder.rename(dest)
        meta = json.loads((dest / "receipt.json").read_bytes())
        if (
            meta["previous"] != hashes(previous)
            or meta["start"] != start
            or any(digest(dest / name) != sha for name, sha in meta["outputs"].items())
        ):
            raise ValueError("Checkpoint or parent changed")
        previous = {name: (dest / name).read_bytes() for name in weights}
        print(dest, json.loads((dest / "stats.json").read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=19320)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--test", type=int, default=192)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument(
        "--search-workers",
        type=int,
        default=0,
        help="Use 6-world Search in one of eight updates and distill each block",
    )
    args = parser.parse_args()
    if (
        args.search_workers < 0
        or args.steps % 8
        or min(args.blocks, args.steps, args.test, args.batch, args.lr) <= 0
    ):
        parser.error("Use positive budgets and a multiple of eight steps")
    if not args.search_workers:
        del args.search_workers
    with modal.enable_output(), app.run(detach=True):
        run(**vars(args))

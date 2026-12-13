"""Run isolated Gen-8 evaluation arms on the existing Modal image."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from experiments.cycle_live.cloud import image
from experiments.value_cup.panel import ARMS, schedule
from pokezero.cycle_decision import validate
from pokezero.cycle_runner import digest, freeze, read

RUN = Path("artifacts/duo_cup/mixed1")
app = modal.App("pokemonai-gen8-repair")


@app.function(
    image=image,
    gpu="A10",
    cpu=(12, 12),
    memory=32768,
    timeout=1500,
    retries=0,
    max_containers=3,
    scaledown_window=2,
)
def evaluate(weights, spec):
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "player.pt").write_bytes(weights)
        for key in ("fmt.json", "target.npz"):
            (root / key).symlink_to("/bench/" + key)
        (root / "spec.json").write_text(json.dumps(spec))
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                """
import sys
from pathlib import Path
from pokezero.cycle_runner import files_at, freeze, read
from pokezero.cycle_matches import battle
from pokezero.cycle_decision import validate

root = Path(sys.argv[1])
spec = read(root / 'spec.json')
rows = battle(files_at(root), spec, device='cuda', workers=6)
validate(spec, rows)
freeze(root / 'scores.json', rows)
""",
                tmp,
            ],
            cwd="/bench",
            check=True,
        )
        return read(root / "scores.json"), time.monotonic() - start


def run(out, arms):
    if read(RUN / "plan.json")["source"] != {
        f.name: digest(f) for f in Path("pokezero").glob("*.py")
    }:
        raise ValueError("Gen-8 Search code changed")
    player = RUN / "step-0128" / "player.pt"
    jobs = []
    for arm in arms:
        spec = schedule(out, arm)
        if digest(player) != spec["hashes"]["player"]:
            raise ValueError("Wrong pilot")
        base = out / "search" / arm
        freeze(base / "spec.json", spec)
        path = base / "scores.json"
        if path.exists():
            validate(spec, read(path))
            continue
        handle = base / "call.json"
        if handle.exists():
            job = modal.FunctionCall.from_id(read(handle)["id"])
        else:
            job = evaluate.spawn(player.read_bytes(), spec)
            freeze(handle, {"id": job.object_id})
        jobs.append((base, job, spec))
    for base, job, spec in jobs:
        rows, seconds = job.get()
        totals = validate(spec, rows)
        freeze(base / "scores.json", rows)
        freeze(base / "time.json", seconds)
        print(base.name, sum(totals), "/", 2 * len(rows), f"{seconds:.0f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("arms", nargs="+", choices=ARMS)
    with modal.enable_output(), app.run(detach=True):
        run(**vars(cli.parse_args()))

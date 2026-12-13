"""Compare the two drafters and two pilots on one held-out Modal Search panel."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from experiments.cycle_live.cloud import BASE, hashes, image, inputs
from experiments.cycle_live.selfplay import SOURCE, digest

app = modal.App("pokemonai-selfplay-eval")
RESULTS = {"manifest.json", "teams.json", "scores.json", "summary.json"}
DUELS = Path(__file__).with_name("selfplay_duels.py")
if modal.is_local():
    image = image.add_local_file(DUELS, "/bench/selfplay_duels.py")


@app.function(
    image=image,
    gpu="A10",
    cpu=(12, 12),
    memory=32768,
    timeout=2400,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/previous": inputs},
)
def compare(payload, config):
    began = time.monotonic()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, src in (
            ("player.pt", BASE),
            ("fmt.json", "/bench/fmt.json"),
            ("target.npz", "/bench/target.npz"),
        ):
            (root / name).symlink_to(src)
        allowed = {"drafter.pt", "new/drafter.pt", "new/player.pt", "raw/drafter.pt"}
        if "duels" in config:
            if digest(Path("/bench/selfplay_duels.py")) != config["duels_sha256"]:
                raise ValueError("Different tournament code")
            for g in range(2, max(config["duels"]) + 1, 2):
                allowed.update({f"g{g}/player.pt", f"g{g}/drafter.pt"})
        for name, data in payload.items():
            if name not in allowed:
                raise ValueError("Unexpected checkpoint")
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_bytes(data)
        if any(digest(root / key) != sha for key, sha in config["weights"].items()):
            raise ValueError("Unexpected model or format")
        # A fresh interpreter lets the GPU worker pool use multiprocessing spawn.
        if "duels" in config:
            args = ["-m", "selfplay_duels", tmp, json.dumps(config)]
        else:
            args = [
                "-c",
                """from pathlib import Path
import sys
from pokezero.selfplay_eval import evaluate

root = Path(sys.argv[1])
evaluate(root, root / "new", root / "out", seed=int(sys.argv[2]),
         n=int(sys.argv[3]), workers=int(sys.argv[4]),
         control=root / "raw" if (root / "raw").exists() else None)
""",
                tmp,
                str(config["seed"]),
                str(config["n"]),
                str(config["workers"]),
            ]
        subprocess.run([sys.executable, "-u", *args], cwd="/bench", check=True)
        data = {k: (root / "out" / k).read_bytes() for k in RESULTS}
    return data, {
        "request": config,
        "outputs": hashes(data),
        "seconds": time.monotonic() - began,
    }


def run(challenger, out, control, *, seed, n, workers, duels=None, without_five=False):
    if min(n, workers) < 1:
        raise ValueError("n and workers must be positive")
    weights = {
        k: SOURCE / k for k in ("player.pt", "drafter.pt", "fmt.json", "target.npz")
    }
    if duels:
        if control or duels != sorted(set(duels)) or any(g < 2 or g % 2 for g in duels):
            raise ValueError("Supply increasing even generations without --control")
        plan = json.loads((challenger / "plan.json").read_bytes())
        for g in range(2, max(duels) + 1, 2):
            folder = challenger / f"step-{g * plan['steps']:04d}"
            weights.update(
                {f"g{g}/{k}": folder / k for k in ("drafter.pt", "player.pt")}
            )
    else:
        if without_five:
            raise ValueError("--without-five requires --duels")
        weights.update(
            {"new/" + k: challenger / k for k in ("drafter.pt", "player.pt")}
        )
    if control is not None:
        weights["raw/drafter.pt"] = control / "drafter.pt"
    config = {
        "seed": seed,
        "n": n,
        "workers": workers,
        "weights": {k: digest(v) for k, v in weights.items()},
        "source": {p.name: digest(p) for p in sorted(Path("pokezero").glob("*.py"))},
    }
    if duels:
        if plan["source"] != config["source"] or any(
            config["weights"][k] != v for k, v in plan["inputs"].items()
        ):
            raise ValueError("Changed training sources or baseline")
        config.update(
            duels=duels, without_five=without_five, duels_sha256=digest(DUELS)
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    handle = out.with_name(out.name + ".call.json")
    if not out.exists():
        if handle.exists():
            saved = json.loads(handle.read_bytes())
            if saved["request"] != config:
                raise ValueError("Existing call has different inputs")
            call = modal.FunctionCall.from_id(saved["id"])
        else:
            payload = {
                k: v.read_bytes()
                for k, v in weights.items()
                if "/" in k or k == "drafter.pt"
            }
            call = compare.spawn(payload, config)
            with handle.open("x") as f:
                json.dump({"id": call.object_id, "request": config}, f)
        try:
            results, receipt = call.get()
        except (
            subprocess.CalledProcessError,
            modal.exception.FunctionTimeoutError,
            modal.exception.OutputExpiredError,
        ):
            handle.rename(out.with_name(f"{out.name}.failed-{time.time_ns()}.json"))
            raise
        if (
            receipt["request"] != config
            or set(results) != RESULTS
            or receipt["outputs"] != hashes(results)
        ):
            raise ValueError("Unexpected evaluation response")
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "cross"
            stage.mkdir()
            for name, data in results.items():
                (stage / name).write_bytes(data)
            (stage / "receipt.json").write_text(json.dumps(receipt), encoding="utf8")
            stage.rename(out)
    receipt = json.loads((out / "receipt.json").read_bytes())
    if (
        receipt["request"] != config
        or {k: digest(out / k) for k in RESULTS} != receipt["outputs"]
    ):
        raise ValueError("Changed evaluation or checkpoints")
    print((out / "summary.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("challenger", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--control", type=Path)
    cli.add_argument(
        "--duels",
        nargs="+",
        type=int,
        help="Play these generations against each earlier even generation. Pass the run directory.",
    )
    cli.add_argument(
        "--without-five",
        action="store_true",
        help="Also face the initial model with the five common forms excluded on both sides.",
    )
    cli.add_argument("--n", type=int, default=64)
    cli.add_argument("--seed", type=int, default=30977)
    cli.add_argument("--workers", type=int, default=6)
    with modal.enable_output(), app.run(detach=True):
        run(**vars(cli.parse_args()))

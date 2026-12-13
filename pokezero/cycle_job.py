"""Single Search or distillation job, shared by the local and remote runners."""

import json
import sys
from pathlib import Path

import torch

from pokezero.cycle_matches import battle
from pokezero.cycle_store import digest


def execute(files, request, out, *, device, workers, challenger=None):
    job = json.loads(request.read_bytes())
    torch.set_num_threads(1)
    device = torch.device(device)
    if (job["phase"] == "player") != (challenger is not None):
        raise ValueError("Only the player trial takes a second model")
    if job["phase"] == "train":
        from pokezero.direct_player import stage_window

        if "buffer_rounds" not in job:
            raise ValueError("Expected a rolling practice window")
        manifest = out.parent / "practice.json"
        stage_window(files, job, manifest, out, device=device, workers=workers)
        return
    if challenger is not None and digest(challenger) != job["challenger"]:
        raise ValueError("Unexpected challenger")
    rows = battle(files, job, device=device, workers=workers, challenger=challenger)
    out.mkdir()
    (out / "scores.json").write_text(
        json.dumps({"sha256": digest(request), "records": rows}, allow_nan=False),
        encoding="utf8",
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    execute(
        {
            k: folder / v
            for k, v in (
                ("player", "player.pt"),
                ("embeddings", "target.npz"),
                ("format_json", "fmt.json"),
            )
        },
        folder / "request.json",
        folder / "output",
        device="cuda",
        workers=int(sys.argv[2]),
        challenger=folder / "challenger.pt"
        if (folder / "challenger.pt").exists()
        else None,
    )

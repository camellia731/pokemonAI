"""Distill the current block's six-world games into a separate player checkpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pokezero.cycle_runner import digest, freeze
from pokezero.distill_buffer import SearchDistillBuffer
from pokezero.scheduled_player import fit


def distill_block(files, buffers: list[SearchDistillBuffer], out: Path, *, seed, device):
    """Use the same teacher for the entire block. The next block can load player.pt."""
    names = ("buffer.npz", "player.pt", "distill.json")
    for name in names:
        if (out / name).exists():
            raise FileExistsError(out / name)
    if not buffers or any(not buf.size for buf in buffers):
        raise ValueError("Missing Search records")
    merged = SearchDistillBuffer.from_numpy_dicts([buf.to_numpy_dict() for buf in buffers])
    previews = int(merged.preview.sum())
    searched = int(merged.used_search.sum())
    # Each card has two games (both seats) and each game has two preview targets.
    if (
        not previews
        or previews % 4
        or searched <= previews
        or not merged.used_search[merged.preview == 1].all()
    ):
        raise ValueError("Incomplete paired Search targets")

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        np.savez_compressed(stage / "buffer.npz", **merged.to_numpy_dict())
        summary = {
            "games": previews // 2,
            "steps": merged.size,
            "searched_steps": searched,
            "preview_steps": previews,
            "overrides": int(merged.overrode_prior.sum()),
            "sha256": digest(stage / "buffer.npz"),
        }
        info = fit(
            files,
            merged,
            stage / "player.pt",
            seed=seed,
            device=torch.device(device),
            examples=merged.size,
            epochs=5,
            batch_size=256,
            metadata={"buffer": summary},
        )
        freeze(stage / "distill.json", info)
        for name in names:
            (stage / name).rename(out / name)
    return info

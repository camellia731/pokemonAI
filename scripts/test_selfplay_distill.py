"""Exercise block distillation with a few complete, saved Search games."""

import numpy as np
import pytest
import torch

from pokezero.cycle_runner import digest, files_at, read
from pokezero.distill_buffer import SearchDistillBuffer
from pokezero.mini_cup import INPUT
from pokezero.model import load_checkpoint
from pokezero.selfplay_distill import distill_block


def test_distill_rejects_empty_window(tmp_path):
    with pytest.raises(ValueError, match="Missing Search"):
        distill_block({}, [SearchDistillBuffer()], tmp_path, seed=1, device="cpu")
    assert not list(tmp_path.iterdir())


def test_distill_real_search(tmp_path):
    files = files_at(INPUT)
    source = INPUT.parent / "jobs/train/result/buffer.npz"
    if not all(p.is_file() for p in (source, *files.values())):
        pytest.skip("Requires local paired003 Search records")

    raw = SearchDistillBuffer.load_npz_dict(source)
    previews = np.flatnonzero(raw["preview"])

    # Rows use two different indexes. Each decision owns action_len legal candidates.
    def chunk(first, last):
        start, end = previews[[first, last]]
        a, b = (int(raw["action_len"][:i].sum()) for i in (start, end))
        piece = {}
        for key, data in raw.items():
            if key == "obs_version":
                piece[key] = data
            else:
                piece[key] = (
                    data[start:end] if len(data) == len(raw["preview"]) else data[a:b]
                )
        return SearchDistillBuffer.from_numpy_dicts([piece])

    with pytest.raises(ValueError, match="Incomplete paired"):
        distill_block(files, [chunk(0, 2)], tmp_path, seed=1, device="cpu")
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        original = digest(files["player"])
        buffers = [chunk(0, 4), chunk(4, 8)]
        info = distill_block(files, buffers, tmp_path, seed=1, device="cpu")
        model, payload = load_checkpoint(
            tmp_path / "player.pt", npz_path=files["embeddings"]
        )
        assert info == read(tmp_path / "distill.json") == payload["extra"]
        assert info["inputs"]["player"] == digest(files["player"]) == original
        assert info["buffer"]["games"] == 4
        assert info["buffer"]["sha256"] == digest(tmp_path / "buffer.npz")
        assert info["examples_per_epoch"] == previews[8]
        saved = SearchDistillBuffer.load_npz_dict(tmp_path / "buffer.npz")
        for key, data in saved.items():
            np.testing.assert_array_equal(data, raw[key][: len(data)])
        teacher, _ = load_checkpoint(files["player"], npz_path=files["embeddings"])
        assert any(
            not torch.equal(a, b)
            for a, b in zip(model.parameters(), teacher.parameters())
        )
        with pytest.raises(FileExistsError):
            distill_block(files, buffers, tmp_path, seed=1, device="cpu")
    finally:
        torch.set_num_threads(old)

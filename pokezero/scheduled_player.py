"""Distill a candidate player from explicit Search fixtures, without publishing it."""

import numpy as np
import torch

from pokezero.cycle_matches import _resolve_leaf_eval_chunk_size, search_config
from pokezero.cycle_store import digest
from pokezero.model import load_checkpoint, save_checkpoint
from pokezero.search_distill import (
    collect_search_distill_data_multiprocess,
    train_search_distill,
)
from pokezero.train import _configure_cuda_perf, _make_adamw


def collect(files, fixtures, *, seed, device, workers, preview_anchors=None, play_temp=0.40):
    """Two Search sides and unmodified teams. The fixture controls both seats and seed."""
    cfg = search_config(6)
    cfg.leaf_eval_chunk_size = _resolve_leaf_eval_chunk_size(0, workers)
    buf, stats = collect_search_distill_data_multiprocess(
        checkpoint_path=files["player"],
        format_json_path=files["format_json"],
        embeddings_path=files["embeddings"],
        human_teams=[],
        ai_teams=[],
        device=device,
        search_cfg=cfg,
        match_schedule=fixtures,
        preview_anchors=preview_anchors,
        n_games=len(fixtures),
        seed=seed,
        n_workers=workers,
        parallel_games=32,
        human_anchor_ratio=0,
        same_team_ratio=0,
        opponent_search_ratio=1,
        intact_team_prob=1,
        set_shuffle_prob=0,
        slot_swap_prob=0,
        use_set_catalog=False,
        play_temp=play_temp,
        target_temp=0.40,
        q_gain_scale=0.12,
        min_search_weight=0.40,
        value_z_blend=0.65,
        log_every=32,
    )
    if (
        stats["both_search_games"] != len(fixtures)
        or stats["augmented_teams"]
        or stats["preview_searched"] != 2 * len(fixtures)
        or stats["searched_steps"] <= stats["preview_searched"]
        or not buf.size
    ):
        raise ValueError("Incomplete scheduled Search collection")
    return buf, stats


def fit(files, buf, output, *, seed, device, examples, epochs, batch_size, metadata):
    """One generation with the expert-iteration settings, starting from the frozen teacher."""
    if not 0 < examples <= buf.size or epochs < 1 or batch_size < 4:
        raise ValueError("Invalid training budget")
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(seed)
    _configure_cuda_perf(device)

    def load():
        net, _ = load_checkpoint(files["player"], npz_path=files["embeddings"])
        return net.to(device)

    teacher = load().eval().requires_grad_(False)
    student = load()
    student.set_dropout(hidden_dropout=0.10, text_dropout=0.05, id_dropout=0.15)
    opt, _ = _make_adamw(
        student.parameters(), lr=6e-5, weight_decay=1e-4, device=device
    )
    logs = train_search_distill(
        student=student,
        teacher=teacher,
        optimizer=opt,
        buf=buf,
        examples_per_epoch=examples,
        epochs=epochs,
        batch_size=batch_size,
        anchor_kl_coef=0.03,
        non_search_weight=1.0,
        preview_loss_weight=4,
        override_loss_weight=1.5,
        lr_min=1e-5,
        warmup_epochs=1,
        belief_coef=0.1,
        belief_bench_drop=0.25,
        max_kl=0.25,
        rng=np.random.default_rng(seed + 1),
        device=device,
    )
    if any(not torch.isfinite(p).all() for p in student.parameters()):
        raise ValueError("Non-finite student")
    if all(
        torch.equal(a, b)
        for a, b in zip(teacher.parameters(), student.parameters(), strict=True)
    ):
        raise RuntimeError("No player update survived training")
    info = {
        "inputs": {k: digest(v) for k, v in files.items()},
        "seed": seed,
        "examples_per_epoch": examples,
        "batch_size": batch_size,
        "epochs": logs,
        **metadata,
    }
    save_checkpoint(output, student, extra=info)
    return info

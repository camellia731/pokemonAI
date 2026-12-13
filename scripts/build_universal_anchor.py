"""Convert a full player using dictionary alignment followed by fixed-replay distillation."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import cosine_similarity

from pokezero.model import PokeZeroNet, load_checkpoint, save_checkpoint
from pokezero.search_distill import SearchDistillBuffer


def convert(args):
    torch.manual_seed(args.seed)
    teacher, _ = load_checkpoint(args.anchor, npz_path=args.embeddings, source_npz_path=args.source)
    teacher.to(args.device).eval()
    cfg = replace(teacher.config, universal_features=True, universal_belief_bias=True,
                  force_id_residual=False, action_calc_mask="none", spread_belief=False)
    student = PokeZeroNet.from_npz(args.embeddings, config=cfg).to(args.device).eval()
    missing, extra = student.load_state_dict(teacher.state_dict(), strict=False)
    if set(missing) != {"belief_move_offset"} or set(extra) != {
        "belief_move_bias", "belief_item_bias", "belief_ability_bias"
    }:
        raise ValueError((missing, extra))
    with torch.no_grad():
        targets = teacher.compute_entity_tables(use_id_residual=True)
    encoders = (student.species_enc, student.move_enc, student.ability_enc, student.item_enc)
    opt = torch.optim.AdamW([p for enc in encoders for layer in (enc.text_proj, enc.stat_proj, enc.ln)
                             for p in layer.parameters()], lr=.002, weight_decay=.0001)
    for _ in range(500):
        opt.zero_grad(set_to_none=True)
        student.dictionary_alignment_loss(targets).backward()
        opt.step()
    with torch.no_grad():
        scores = [cosine_similarity(x[e.special_count:], y[e.special_count:]).mean().item()
                  for e,x,y in zip(encoders,student.compute_entity_tables(),targets)]
    print("Dictionary alignment", scores, flush=True)
    if any(not score >= threshold for score, threshold in zip(scores,(.98,.94,.98,.98))):
        raise ValueError("Dictionary alignment failed")
    replay = SearchDistillBuffer.from_numpy_dicts([SearchDistillBuffer.load_npz_dict(p) for p in args.buffer])
    grad_flags = {n: p.requires_grad for n, p in student.named_parameters()}
    frozen = {}
    for name, param in student.named_parameters():
        param.requires_grad_(name.startswith("belief_") and grad_flags[name])
        if not param.requires_grad:
            frozen[name] = param.detach().clone()
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=.002, weight_decay=.0001)
    with torch.no_grad():
        tables = student.compute_entity_tables()
        data = replay.gather_minibatch(np.arange(replay.size), torch.device(args.device))
        obs = [data[k] for k in ("ids", "mon_feat", "global_feat")]
        tokens = student.encode_state(*obs, tables, need_value=False, need_aux=False)[3]
        teacher_tokens = teacher.encode_state(*obs, targets, need_value=False, need_aux=False)[3]
        labels = teacher.predict_opponent_belief(teacher_tokens, targets)
        present = data["ids"][:,6:12,0] > 0
    rng = np.random.default_rng(args.seed)
    for _ in range(300):
        idx = rng.choice(replay.size, min(128, replay.size), replace=False)
        predictions = student.predict_opponent_belief(tokens[idx], tables)
        mask = present[idx]
        if not mask.any():
            raise ValueError("Empty opponent mask")
        mv, it, ab = [v[...,1:][mask] for v in predictions]
        tm, ti, ta = [v[idx][...,1:][mask] for v in labels]
        loss = (4 * F.binary_cross_entropy_with_logits(mv, tm.sigmoid())
                + .5 * F.cross_entropy(it, ti.softmax(-1))
                + .5 * F.cross_entropy(ab, ta.softmax(-1)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for name, param in student.named_parameters():
        if name in frozen and not torch.equal(param.detach(), frozen[name]):
            raise RuntimeError(f"Frozen parameter changed: {name}")
        param.requires_grad_(grad_flags[name])
    student.eval()
    with torch.no_grad():
        final_scores = [cosine_similarity(x[e.special_count:], y[e.special_count:]).mean().item()
                        for e, x, y in zip(encoders, student.compute_entity_tables(), targets)]
    save_checkpoint(args.output, student, extra={
        "alignment": scores, "final_alignment": final_scores, "belief_updates": 300,
        "positions": replay.size, "seed": args.seed, "buffers": [str(p) for p in args.buffer],
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("anchor","embeddings","source","output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--buffer", type=Path, nargs="+", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=31416)
    convert(p.parse_args())

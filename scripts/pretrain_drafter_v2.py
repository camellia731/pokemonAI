#!/usr/bin/env python3
"""Pretrain NeuralTeamDrafter (DRAFTER_VERSION=9) via Masked Completion BC.

Supports:
  - Human pool (Train-624 only; zero Val-120 leakage)
  - Optional Layer 3 PSRO v1 ``psro_state.json`` (active ``meta_teams`` with
    exact ``meta_slot_bring`` dead-slot zero weighting + ``hall_of_fame``)

Dead ornament slots (bring rate < 0.05) receive ``0.0`` BC loss weight while
still staying in the conditioned team context so the drafter never imitates
unbrought ornament builds.

Usage:
  py -3.13 scripts/pretrain_drafter_v2.py \
      --format-json artifacts/gen9championsbssregmc.json \
      --embeddings artifacts/gen9championsbssregmc_emb.npz \
      --train-teams artifacts/singles_pool_train_v2.txt \
      --v1-state checkpoints/layer3_psro_4090/psro_state.json \
      --out checkpoints/layer3_drafter_v2_init.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pokezero.catalog import load_format_json
from pokezero.draft_catalog import order_mons_core_first
from pokezero.teams import _dex_team_problems, parse_packed_team, serialize_packed_team
from pokezero.search import canonical_team_key
from pokezero.train import _load_teams
from pokezero.teambuilder import (
    DRAFTER_VERSION,
    NeuralTeamDrafter,
    TeamCatalogIndex,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretrain NeuralTeamDrafter v9 via Bring-Weighted Completion BC")
    p.add_argument("--format-json", type=str, required=True, help="Format JSON path")
    p.add_argument("--embeddings", type=str, required=True, help="Entity embeddings .npz path")
    p.add_argument("--train-teams", type=str, default="artifacts/singles_pool_train_v2.txt", help="Training packed teams path")
    p.add_argument("--v1-state", type=str, default="", help="Optional legacy psro_state.json path")
    p.add_argument("--out", type=str, required=True, help="Output pretrained drafter checkpoint path (.pt)")
    p.add_argument("--draft-dim", type=int, default=128)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--ev-step", type=int, default=2)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def _collect_dataset(
    *,
    train_teams_path: Path | None,
    v1_state_path: Path | None,
    dex: Any,
) -> tuple[list[str], list[float], list[Any], list[Any], dict[str, int]]:
    teams: list[str] = []
    weights: list[float] = []
    slot_brings: list[Any] = []
    slot_weights: list[Any] = []
    seen_keys: set[str] = set()

    n_human = 0
    n_v1_meta = 0
    n_v1_hof = 0
    n_dead_slots = 0

    if train_teams_path is not None and train_teams_path.is_file():
        for pk in _load_teams(train_teams_path):
            if _dex_team_problems(dex, pk):
                continue
            ck = canonical_team_key(pk)
            if ck in seen_keys:
                continue
            seen_keys.add(ck)
            teams.append(pk)
            weights.append(1.0)
            slot_brings.append(None)
            slot_weights.append(None)
            n_human += 1

    if v1_state_path is not None and v1_state_path.is_file():
        raw = json.loads(v1_state_path.read_text(encoding="utf-8"))
        meta_teams = list(raw.get("meta_teams") or ())
        meta_sb = list(raw.get("meta_slot_bring") or ())
        meta_sw = list(raw.get("meta_slot_wr") or ())
        for mi, pk in enumerate(meta_teams):
            if not pk or _dex_team_problems(dex, pk):
                continue
            ck = canonical_team_key(pk)
            if ck in seen_keys:
                continue
            seen_keys.add(ck)
            sb_raw = meta_sb[mi] if mi < len(meta_sb) and isinstance(meta_sb[mi], list) and len(meta_sb[mi]) == 6 else [0.5] * 6
            sw_raw = meta_sw[mi] if mi < len(meta_sw) and isinstance(meta_sw[mi], list) and len(meta_sw[mi]) == 6 else [0.5] * 6
            ord_mons, perm = order_mons_core_first(parse_packed_team(pk), sb_raw, sw_raw)
            br_ord = [float(sb_raw[j]) for j in perm]
            pk_ord = serialize_packed_team(ord_mons)
            sw_mask = [0.0 if float(b) < 0.05 else 1.0 for b in br_ord]
            n_dead_slots += sum(1 for w in sw_mask if w <= 0.0)
            if not any(w > 0.0 for w in sw_mask):
                continue
            teams.append(pk_ord)
            weights.append(1.25)
            slot_brings.append(br_ord)
            slot_weights.append(sw_mask)
            n_v1_meta += 1

        for rec in raw.get("hall_of_fame") or ():
            pk = str(rec.get("packed") or "")
            if not pk or _dex_team_problems(dex, pk):
                continue
            ck = canonical_team_key(pk)
            if ck in seen_keys:
                continue
            seen_keys.add(ck)
            sb_h = rec.get("slot_bring")
            if isinstance(sb_h, list) and len(sb_h) == 6:
                sw_h = rec.get("slot_wr") if isinstance(rec.get("slot_wr"), list) and len(rec.get("slot_wr")) == 6 else [0.5] * 6
                ord_mons, perm = order_mons_core_first(parse_packed_team(pk), sb_h, sw_h)
                br_ord = [float(sb_h[j]) for j in perm]
                pk = serialize_packed_team(ord_mons)
                sw_mask = [0.0 if float(b) < 0.05 else 1.0 for b in br_ord]
                n_dead_slots += sum(1 for w in sw_mask if w <= 0.0)
                if not any(w > 0.0 for w in sw_mask):
                    continue
                slot_brings.append(br_ord)
                slot_weights.append(sw_mask)
                weights.append(0.85)
            else:
                slot_brings.append(None)
                slot_weights.append(None)
                weights.append(0.70)
            teams.append(pk)
            n_v1_hof += 1

    counts = {
        "human_teams": n_human,
        "v1_meta_teams": n_v1_meta,
        "v1_hof_teams": n_v1_hof,
        "total_teams": len(teams),
        "dead_slots_zero_weighted": n_dead_slots,
    }
    return teams, weights, slot_brings, slot_weights, counts


def main() -> int:
    import ninjask

    args = parse_args()
    t0 = time.perf_counter()
    dev_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else str(args.device)
    device = torch.device(dev_name)
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))

    dex = ninjask.Dex.load(args.format_json)
    format_data = load_format_json(args.format_json)
    index = TeamCatalogIndex(format_data, dex=dex, npz_path=args.embeddings)

    train_p = Path(args.train_teams) if args.train_teams else None
    v1_p = Path(args.v1_state) if args.v1_state else None
    teams, weights, slot_brings, slot_weights, counts = _collect_dataset(
        train_teams_path=train_p,
        v1_state_path=v1_p,
        dex=dex,
    )
    if not teams:
        raise RuntimeError("No legal teams found for pretraining.")

    drafter = NeuralTeamDrafter(index, draft_dim=int(args.draft_dim)).to(device)
    optimizer = torch.optim.AdamW(drafter.parameters(), lr=float(args.lr), weight_decay=1e-4)

    with torch.no_grad():
        drafter.eval()
        sp_tab = drafter.sp_enc().to(device)
        meta_vec = drafter.encode_team_summary(teams[: min(128, len(teams))], index, sp_tab).detach()

    total_steps = max(1, int(args.steps))
    log_interval = max(1, min(20, total_steps // 4)) if total_steps >= 4 else total_steps
    done_steps = 0
    last_stats: dict[str, Any] = {}
    while done_steps < total_steps:
        chunk_steps = min(log_interval, total_steps - done_steps)
        st = drafter.update_completion_bc(
            index,
            meta_vec,
            teams,
            optimizer,
            device,
            rng,
            weights=weights,
            slot_bring_list=slot_brings,
            slot_weights_list=slot_weights,
            ev_step=int(args.ev_step),
            n_steps=chunk_steps,
            batch_size=int(args.batch_size),
            ent_coef=float(args.ent_coef),
        )
        done_steps += chunk_steps
        last_stats = dict(st)
        if not args.quiet:
            print(
                f"[pretrain v{DRAFTER_VERSION}] step {done_steps}/{total_steps} | "
                f"bc_loss={st['bc_loss']:.4f} | ent={st['bc_entropy']:.4f} | "
                f"zero_slots={st['bc_zero_weight_slots']}",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "drafter_version": DRAFTER_VERSION,
        "draft_dim": int(args.draft_dim),
        "legal_species_ids": list(index.legal_species),
        "item_ids": list(index.item_ids),
        "state_dict": drafter.state_dict(),
        "dataset_counts": counts,
        "pretrain_stats": last_stats,
    }
    torch.save(payload, str(out_path))
    if not args.quiet:
        print(
            f"[pretrain DONE] saved -> {out_path} ({out_path.stat().st_size:,} B) in {time.perf_counter() - t0:.1f}s | counts={counts}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

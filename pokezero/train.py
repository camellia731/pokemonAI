"""Vectorized simultaneous-move self-play PPO + PFSP trainer for Poke-Zero."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pokezero.catalog import build_catalog, load_format_json
from pokezero.model import (
    PokeZeroConfig,
    PokeZeroNet,
    load_checkpoint,
    model_obs_version,
    observe_batch,
    save_checkpoint,
    unpack_rich_obs,
)
from pokezero.policies import CalcHeuristicPolicy, RandomPolicy
from pokezero.teams import FormatHelper, import_pastes_file, parse_packed_team, to_id


def _select_amp_dtype(device: torch.device) -> tuple[bool, torch.dtype]:
    """Use BF16 on Ampere/Ada/L4+ GPUs and FP16 on Turing/T4 GPUs."""
    if device.type != "cuda":
        return False, torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return True, torch.bfloat16
    return True, torch.float16


def _configure_cuda_perf(device: torch.device) -> bool:
    """Enable TF32 matmul/cuDNN on Ampere/Ada/L4+ GPUs (safe no-op on T4/Turing & CPU)."""
    if device.type != "cuda":
        return False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
    return True


def _make_adamw(
    params: Any,
    *,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> tuple[torch.optim.AdamW, bool]:
    """Create AdamW with ``fused=True`` on CUDA when supported, falling back safely otherwise."""
    param_list = list(params)
    if device.type == "cuda":
        try:
            return (
                torch.optim.AdamW(
                    param_list,
                    lr=lr,
                    weight_decay=weight_decay,
                    fused=True,
                ),
                True,
            )
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay), False


def _config_key(cfg: PokeZeroConfig) -> tuple[Any, ...]:
    return tuple(dataclasses.astuple(cfg))


def _build_net_with_buffers(ref_model: PokeZeroNet, cfg: PokeZeroConfig) -> PokeZeroNet:
    """Instantiate a ``PokeZeroNet`` with a different ``cfg`` reusing static entity buffers."""
    return PokeZeroNet(
        species_stats=ref_model.species_enc.stats.detach().cpu().numpy(),
        species_text=(
            ref_model.species_enc.text_emb.detach().cpu().numpy()
            if ref_model.species_enc.text_emb is not None
            else None
        ),
        move_stats=ref_model.move_enc.stats.detach().cpu().numpy(),
        move_text=(
            ref_model.move_enc.text_emb.detach().cpu().numpy()
            if ref_model.move_enc.text_emb is not None
            else None
        ),
        ability_stats=ref_model.ability_enc.stats.detach().cpu().numpy(),
        ability_text=(
            ref_model.ability_enc.text_emb.detach().cpu().numpy()
            if ref_model.ability_enc.text_emb is not None
            else None
        ),
        item_stats=ref_model.item_enc.stats.detach().cpu().numpy(),
        item_text=(
            ref_model.item_enc.text_emb.detach().cpu().numpy()
            if ref_model.item_enc.text_emb is not None
            else None
        ),
        config=cfg,
    )


def wilson_interval(wins: float, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval for win rate."""
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def padded_logits_stats(
    flat_logits: torch.Tensor,
    group_idx: torch.Tensor,
    cand_col: torch.Tensor,
    valid_flat: torch.Tensor,
    n_groups: int,
    max_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build padded masked log-probs, probs, and entropy over ``(n_groups, max_k)``."""
    flat_logits = flat_logits.float()
    logits = flat_logits.new_full((n_groups, max_k), -1e9)
    mask = torch.zeros((n_groups, max_k), dtype=torch.bool, device=flat_logits.device)
    logits[group_idx, cand_col] = flat_logits.masked_fill(~valid_flat, -1e9)
    mask[group_idx, cand_col] = valid_flat

    # Guard against all-False rows (fallback to unmasked first column to avoid NaN)
    any_valid = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(any_valid, mask, F.one_hot(torch.zeros(n_groups, dtype=torch.long, device=mask.device), max_k).bool())
    logits = logits.masked_fill(~safe_mask, -1e9)
    log_probs = F.log_softmax(logits, dim=-1).masked_fill(~safe_mask, 0.0)
    probs = log_probs.exp().masked_fill(~safe_mask, 0.0)
    entropy = -(probs * log_probs).sum(dim=-1)
    return logits, log_probs, probs, entropy


def _normalized_action_entropy(
    entropy: torch.Tensor,
    group_idx: torch.Tensor,
    valid_flat: torch.Tensor,
) -> torch.Tensor:
    """Normalize per-decision entropy by ``ln(K_valid)`` into ``[0, 1]`` (0 when ``K_valid <= 1``)."""
    valid_k = torch.zeros(entropy.shape[0], dtype=entropy.dtype, device=entropy.device)
    valid_k.scatter_add_(0, group_idx, valid_flat.to(entropy.dtype))
    multi_mask = valid_k > 1.5
    log_k = torch.log(valid_k.clamp(min=2.0))
    return torch.where(multi_mask, entropy / log_k, torch.zeros_like(entropy))


class TeamTargetEncoder:
    """Maps true opponent packed teams into Dex/catalog indices for Belief Head supervision."""

    def __init__(self, format_data: dict[str, Any]) -> None:
        self.helper = FormatHelper(format_data)
        catalog = build_catalog(format_data)
        self.sp_id_to_cat: dict[str, int] = {
            to_id(str(s)): i for i, s in enumerate(catalog["species_ids"])
        }
        self.mv_id_to_cat: dict[str, int] = {
            to_id(str(m)): i for i, m in enumerate(catalog["move_ids"])
        }
        self.ab_id_to_cat: dict[str, int] = {
            to_id(str(a)): i for i, a in enumerate(catalog["ability_ids"])
        }
        self.it_id_to_cat: dict[str, int] = {
            to_id(str(it)): i for i, it in enumerate(catalog["item_ids"])
        }
        self.sp_cat_to_base_key: dict[int, str] = {}
        for i, sp_id in enumerate(catalog["species_ids"]):
            if i > 0:
                self.sp_cat_to_base_key[i] = self.helper.base_species_key(str(sp_id))
        self._spread_cache = {}
        self._cache: dict[str, dict[str, tuple[int, int, tuple[int, int, int, int]]]] = {}

    def encode_team(self, packed: str) -> dict[str, tuple[int, int, tuple[int, int, int, int]]]:
        cached = self._cache.get(packed)
        if cached is not None:
            return cached
        tmap: dict[str, tuple[int, int, tuple[int, int, int, int]]] = {}
        for mon in parse_packed_team(packed):
            bk = self.helper.base_species_key(mon.species)
            it_id = self.helper.resolve_item(mon.item) if mon.item else ""
            it_idx = self.it_id_to_cat.get(it_id, 1) if it_id else 1
            ab_id = self.helper.resolve_ability(mon.ability) if mon.ability else "noability"
            ab_idx = self.ab_id_to_cat.get(ab_id, 0)
            mvs = [
                self.mv_id_to_cat.get(self.helper.resolve_move(m), 0)
                for m in mon.moves[:4]
            ]
            while len(mvs) < 4:
                mvs.append(0)
            tmap[bk] = (it_idx, ab_idx, (mvs[0], mvs[1], mvs[2], mvs[3]))
        self._cache[packed] = tmap
        return tmap

    def extract_spread_targets(self, ids_row, packed):
        from pokezero.draft_catalog import _nature_to_idx
        if packed not in self._spread_cache:
            self._spread_cache[packed] = {
                self.helper.base_species_key(mon.species): (_nature_to_idx(mon.nature), mon.points)
                for mon in parse_packed_team(packed)
            }
        targets = np.full((6, 7), -1, dtype=np.int16)
        for slot, cat in enumerate(ids_row[6:12, 0]):
            data = self._spread_cache[packed].get(self.sp_cat_to_base_key.get(int(cat)))
            if data is not None:
                nature, points = data
                targets[slot, 0] = nature
                if len(points) == 6 and sum(points) == 66 and all(0 <= v <= 32 for v in points):
                    targets[slot, 1:] = points
        return targets

    def extract_foe_targets(
        self, ids_row: np.ndarray, opp_packed: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f_it = np.zeros(6, dtype=np.int16)
        f_ab = np.zeros(6, dtype=np.int16)
        f_mv = np.zeros((6, 4), dtype=np.int16)
        tmap = self.encode_team(opp_packed)
        for slot in range(6):
            sp_cat = int(ids_row[6 + slot, 0])
            if sp_cat <= 0:
                continue
            bk = self.sp_cat_to_base_key.get(sp_cat)
            if bk and bk in tmap:
                it_i, ab_i, mv_tup = tmap[bk]
                f_it[slot] = it_i
                f_ab[slot] = ab_i
                f_mv[slot] = mv_tup
        return f_it, f_ab, f_mv


@dataclasses.dataclass
class EpisodeStep:
    ids: np.ndarray  # (12, 7) int16
    mon_feat: np.ndarray  # (12, 72) float16
    global_feat: np.ndarray  # (53,) float16
    action_meta: np.ndarray  # (K, 5) int8
    action_calc: np.ndarray  # (K, 20) float16
    valid_mask: np.ndarray  # (K,) bool
    action_idx: int
    old_logp: float
    value: float
    preview: int
    foe_item: np.ndarray | None = None  # (6,) int16
    foe_ability: np.ndarray | None = None  # (6,) int16
    foe_moves: np.ndarray | None = None  # (6, 4) int16


class RolloutBuffer:
    """Compact CSR CPU buffer storing completed episode transitions for PPO."""

    def __init__(self, obs_version: int = 1) -> None:
        self.obs_version = int(obs_version)
        self._ids: list[np.ndarray] = []
        self._mon_feat: list[np.ndarray] = []
        self._global_feat: list[np.ndarray] = []
        self._action_meta: list[np.ndarray] = []
        self._action_calc: list[np.ndarray] = []
        self._valid_mask: list[np.ndarray] = []
        self._action_len: list[int] = []
        self._action_idx: list[int] = []
        self._old_logp: list[float] = []
        self._value: list[float] = []
        self._preview: list[int] = []
        self._advantage: list[float] = []
        self._value_target: list[float] = []
        self._aux_target: list[np.ndarray] = []
        self._foe_item: list[np.ndarray] = []
        self._foe_ability: list[np.ndarray] = []
        self._foe_moves: list[np.ndarray] = []

        # Materialized arrays
        self.ids: np.ndarray | None = None
        self.mon_feat: np.ndarray | None = None
        self.global_feat: np.ndarray | None = None
        self.action_meta: np.ndarray | None = None
        self.action_calc: np.ndarray | None = None
        self.valid_mask_flat: np.ndarray | None = None
        self.action_start: np.ndarray | None = None
        self.action_len: np.ndarray | None = None
        self.action_idx: np.ndarray | None = None
        self.old_logp: np.ndarray | None = None
        self.value: np.ndarray | None = None
        self.preview: np.ndarray | None = None
        self.advantage: np.ndarray | None = None
        self.value_target: np.ndarray | None = None
        self.aux_target: np.ndarray | None = None
        self.foe_item: np.ndarray | None = None
        self.foe_ability: np.ndarray | None = None
        self.foe_moves: np.ndarray | None = None
        self._gpu: dict[str, torch.Tensor] | None = None
        self._gpu_device: torch.device | None = None

    @property
    def size(self) -> int:
        return len(self._action_idx)

    def add_episode(
        self,
        steps: list[EpisodeStep],
        winner_side: int | None,
        my_side: int,
        final_mon_feat: np.ndarray | None,
        gamma: float,
        gae_lambda: float,
        value_z_blend: float,
        final_global_feat: np.ndarray | None = None,
    ) -> None:
        if not steps:
            return
        z = 0.0 if winner_side is None else (1.0 if winner_side == my_side else -1.0)
        n = len(steps)

        fg = (
            steps[-1].global_feat.astype(np.float32)
            if final_global_feat is None
            else final_global_feat.astype(np.float32)
        )
        own_alive_norm = float(np.clip(float(fg[6]) * 2.0 - 1.0, -1.0, 1.0))
        alive_diff = float(np.clip(float(fg[6]) - float(fg[7]), -1.0, 1.0))
        hp_diff = float(np.clip(float(fg[8]) - float(fg[9]), -1.0, 1.0))

        advs = np.zeros(n, dtype=np.float32)
        gae = 0.0
        next_value = 0.0
        for t in reversed(range(n)):
            reward = z if t == n - 1 else 0.0
            non_terminal = 0.0 if t == n - 1 else 1.0
            delta = reward + gamma * non_terminal * next_value - steps[t].value
            gae = delta + gamma * gae_lambda * non_terminal * gae
            advs[t] = gae
            next_value = steps[t].value

        for t, st in enumerate(steps):
            gae_ret = float(advs[t] + st.value)
            v_tgt = float(np.clip(value_z_blend * z + (1.0 - value_z_blend) * gae_ret, -1.0, 1.0))
            rem_norm = float(np.clip((n - 1 - t) / 20.0, 0.0, 1.0)) * 2.0 - 1.0
            aux = np.array(
                [
                    own_alive_norm,
                    alive_diff,
                    hp_diff,
                    rem_norm,
                ],
                dtype=np.float32,
            )

            self._ids.append(st.ids)
            self._mon_feat.append(st.mon_feat)
            self._global_feat.append(st.global_feat)
            self._action_meta.append(st.action_meta)
            self._action_calc.append(st.action_calc)
            self._valid_mask.append(st.valid_mask)
            self._action_len.append(len(st.valid_mask))
            self._action_idx.append(st.action_idx)
            self._old_logp.append(st.old_logp)
            self._value.append(st.value)
            self._preview.append(st.preview)
            self._advantage.append(float(advs[t]))
            self._value_target.append(v_tgt)
            self._aux_target.append(aux)
            self._foe_item.append(
                st.foe_item if st.foe_item is not None else np.zeros(6, dtype=np.int16)
            )
            self._foe_ability.append(
                st.foe_ability if st.foe_ability is not None else np.zeros(6, dtype=np.int16)
            )
            self._foe_moves.append(
                st.foe_moves if st.foe_moves is not None else np.zeros((6, 4), dtype=np.int16)
            )

    def finalize(self) -> None:
        if self.size == 0:
            raise ValueError("Cannot finalize empty RolloutBuffer")
        self.ids = np.stack(self._ids, axis=0).astype(np.int16)
        self.mon_feat = np.stack(self._mon_feat, axis=0).astype(np.float16)
        self.global_feat = np.stack(self._global_feat, axis=0).astype(np.float16)
        self.action_meta = np.concatenate(self._action_meta, axis=0).astype(np.int8)
        self.action_calc = np.concatenate(self._action_calc, axis=0).astype(np.float16)
        self.valid_mask_flat = np.concatenate(self._valid_mask, axis=0).astype(bool)
        self.action_len = np.asarray(self._action_len, dtype=np.int64)
        self.action_start = np.zeros_like(self.action_len)
        if len(self.action_len) > 1:
            self.action_start[1:] = np.cumsum(self.action_len[:-1])
        self.action_idx = np.asarray(self._action_idx, dtype=np.int64)
        self.old_logp = np.asarray(self._old_logp, dtype=np.float32)
        self.value = np.asarray(self._value, dtype=np.float32)
        self.preview = np.asarray(self._preview, dtype=np.int64)
        self.advantage = np.asarray(self._advantage, dtype=np.float32)
        self.value_target = np.asarray(self._value_target, dtype=np.float32)
        self.aux_target = np.stack(self._aux_target, axis=0).astype(np.float32)
        self.foe_item = np.stack(self._foe_item, axis=0).astype(np.int16)
        self.foe_ability = np.stack(self._foe_ability, axis=0).astype(np.int16)
        self.foe_moves = np.stack(self._foe_moves, axis=0).astype(np.int16)

    def to_device(self, device: torch.device) -> None:
        """Upload finalized buffer arrays once to ``device`` for fast GPU-side minibatch slicing."""
        assert self.ids is not None and self.action_start is not None and self.action_len is not None
        assert self.advantage is not None and self.value_target is not None and self.aux_target is not None
        assert self.foe_item is not None and self.foe_ability is not None and self.foe_moves is not None
        self._gpu = {
            "ids": torch.as_tensor(self.ids, dtype=torch.int16).to(device),
            "mon_feat": torch.as_tensor(self.mon_feat, dtype=torch.float16).to(device),
            "global_feat": torch.as_tensor(self.global_feat, dtype=torch.float16).to(device),
            "action_meta": torch.as_tensor(self.action_meta, dtype=torch.int8).to(device),
            "action_calc": torch.as_tensor(self.action_calc, dtype=torch.float16).to(device),
            "valid_mask_flat": torch.as_tensor(self.valid_mask_flat, dtype=torch.bool).to(device),
            "action_len": torch.as_tensor(self.action_len, dtype=torch.long).to(device),
            "action_start": torch.as_tensor(self.action_start, dtype=torch.long).to(device),
            "action_idx": torch.as_tensor(self.action_idx, dtype=torch.long).to(device),
            "old_logp": torch.as_tensor(self.old_logp, dtype=torch.float32).to(device),
            "value": torch.as_tensor(self.value, dtype=torch.float32).to(device),
            "preview": torch.as_tensor(self.preview, dtype=torch.long).to(device),
            "advantage": torch.as_tensor(self.advantage, dtype=torch.float32).to(device),
            "value_target": torch.as_tensor(self.value_target, dtype=torch.float32).to(device),
            "aux_target": torch.as_tensor(self.aux_target, dtype=torch.float32).to(device),
            "foe_item": torch.as_tensor(self.foe_item, dtype=torch.int16).to(device),
            "foe_ability": torch.as_tensor(self.foe_ability, dtype=torch.int16).to(device),
            "foe_moves": torch.as_tensor(self.foe_moves, dtype=torch.int16).to(device),
        }
        self._gpu_device = device

    def clear_device(self) -> None:
        """Release cached GPU buffer tensors after optimization completes."""
        self._gpu = None
        self._gpu_device = None

    def gather_minibatch(self, mb_idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
        if self._gpu is not None and self._gpu_device == device:
            g = self._gpu
            idx_t = torch.as_tensor(mb_idx, dtype=torch.long, device=device)
            bsz = int(idx_t.shape[0])
            starts_t = g["action_start"][idx_t]
            lens_t = g["action_len"][idx_t]
            group_idx = torch.repeat_interleave(
                torch.arange(bsz, dtype=torch.long, device=device), lens_t
            )
            total_rows = int(group_idx.shape[0])
            prefix = torch.cumsum(lens_t, dim=0) - lens_t
            cand_col = torch.arange(total_rows, dtype=torch.long, device=device) - prefix[group_idx]
            row_offsets = starts_t[group_idx] + cand_col
            max_k = int(lens_t.max().item())
            return {
                "ids": g["ids"][idx_t].long(),
                "mon_feat": g["mon_feat"][idx_t].float(),
                "global_feat": g["global_feat"][idx_t].float(),
                "action_meta": g["action_meta"][row_offsets].long(),
                "action_calc": g["action_calc"][row_offsets].float(),
                "valid_flat": g["valid_mask_flat"][row_offsets],
                "group_idx": group_idx,
                "cand_col": cand_col,
                "cand_len": lens_t,
                "action_idx": g["action_idx"][idx_t],
                "old_logp": g["old_logp"][idx_t],
                "old_value": g["value"][idx_t],
                "advantage": g["advantage"][idx_t],
                "value_target": g["value_target"][idx_t],
                "aux_target": g["aux_target"][idx_t],
                "preview": g["preview"][idx_t],
                "foe_item": g["foe_item"][idx_t].long(),
                "foe_ability": g["foe_ability"][idx_t].long(),
                "foe_moves": g["foe_moves"][idx_t].long(),
                "max_k": max_k,
            }

        assert self.ids is not None and self.action_start is not None and self.action_len is not None
        assert self.foe_item is not None and self.foe_ability is not None and self.foe_moves is not None
        bsz = len(mb_idx)
        starts = self.action_start[mb_idx]
        lens = self.action_len[mb_idx]
        total_rows = int(lens.sum())
        max_k = int(lens.max())

        # Contiguous slice when len > 0
        if np.all(lens == lens[0]):
            k = int(lens[0])
            row_offsets = (starts[:, None] + np.arange(k)[None, :]).reshape(-1)
        else:
            row_offsets = np.concatenate([np.arange(s, s + l) for s, l in zip(starts, lens)])

        group_idx_np = np.repeat(np.arange(bsz, dtype=np.int64), lens)
        prefix = np.zeros(bsz, dtype=np.int64)
        if bsz > 1:
            prefix[1:] = np.cumsum(lens[:-1])
        cand_col_np = np.arange(total_rows, dtype=np.int64) - np.repeat(prefix, lens)

        return {
            "ids": torch.as_tensor(self.ids[mb_idx], dtype=torch.long, device=device),
            "mon_feat": torch.as_tensor(self.mon_feat[mb_idx], dtype=torch.float32, device=device),
            "global_feat": torch.as_tensor(self.global_feat[mb_idx], dtype=torch.float32, device=device),
            "action_meta": torch.as_tensor(self.action_meta[row_offsets], dtype=torch.long, device=device),
            "action_calc": torch.as_tensor(self.action_calc[row_offsets], dtype=torch.float32, device=device),
            "valid_flat": torch.as_tensor(self.valid_mask_flat[row_offsets], dtype=torch.bool, device=device),
            "group_idx": torch.as_tensor(group_idx_np, dtype=torch.long, device=device),
            "cand_col": torch.as_tensor(cand_col_np, dtype=torch.long, device=device),
            "cand_len": torch.as_tensor(lens, dtype=torch.long, device=device),
            "action_idx": torch.as_tensor(self.action_idx[mb_idx], dtype=torch.long, device=device),
            "old_logp": torch.as_tensor(self.old_logp[mb_idx], dtype=torch.float32, device=device),
            "old_value": torch.as_tensor(self.value[mb_idx], dtype=torch.float32, device=device),
            "advantage": torch.as_tensor(self.advantage[mb_idx], dtype=torch.float32, device=device),
            "value_target": torch.as_tensor(self.value_target[mb_idx], dtype=torch.float32, device=device),
            "aux_target": torch.as_tensor(self.aux_target[mb_idx], dtype=torch.float32, device=device),
            "preview": torch.as_tensor(self.preview[mb_idx], dtype=torch.long, device=device),
            "foe_item": torch.as_tensor(self.foe_item[mb_idx], dtype=torch.long, device=device),
            "foe_ability": torch.as_tensor(self.foe_ability[mb_idx], dtype=torch.long, device=device),
            "foe_moves": torch.as_tensor(self.foe_moves[mb_idx], dtype=torch.long, device=device),
            "max_k": max_k,
        }


@dataclasses.dataclass
class SnapshotEntry:
    step_id: int
    state_dict: dict[str, torch.Tensor]
    ema_winrate: float = 0.5
    games: int = 0
    pinned: bool = False
    label: str = ""
    config: PokeZeroConfig | None = None


class OpponentPool:
    """Historical snapshot pool with Prioritized Fictitious Self-Play (PFSP) sampling."""

    def __init__(self, max_size: int = 12, pfsp_power: float = 1.5, ema_alpha: float = 0.05) -> None:
        self.max_size = max_size
        self.pfsp_power = pfsp_power
        self.ema_alpha = ema_alpha
        self.entries: list[SnapshotEntry] = []

    def __len__(self) -> int:
        return len(self.entries)

    def add_snapshot(
        self,
        step_id: int,
        model_or_sd: PokeZeroNet | dict[str, torch.Tensor],
        *,
        pinned: bool = False,
        label: str = "",
        config: PokeZeroConfig | None = None,
    ) -> None:
        if config is None and hasattr(model_or_sd, "config"):
            config = model_or_sd.config
        raw_sd = model_or_sd.state_dict() if hasattr(model_or_sd, "state_dict") else model_or_sd
        sd = {k: v.detach().cpu().clone() for k, v in raw_sd.items()}
        self.entries.append(
            SnapshotEntry(
                step_id=step_id,
                state_dict=sd,
                pinned=pinned,
                label=label,
                config=config,
            )
        )
        while len(self.entries) > self.max_size:
            cands = [i for i in range(len(self.entries) - 1) if not self.entries[i].pinned]
            if cands:
                # Evict the easiest non-pinned snapshot (highest learner winrate, oldest on ties).
                evict_i = max(cands, key=lambda i: (self.entries[i].ema_winrate, -self.entries[i].step_id))
                self.entries.pop(evict_i)
            else:
                non_pinned = [i for i, e in enumerate(self.entries) if not e.pinned]
                if non_pinned:
                    self.entries.pop(non_pinned[0])
                else:
                    break

    def _pfsp_probs(self) -> np.ndarray:
        wrs = np.array([e.ema_winrate for e in self.entries], dtype=np.float64)
        weights = np.power(np.clip(1.0 - wrs, 0.02, 1.0), self.pfsp_power)
        return weights / weights.sum()

    def sample_k_indices(self, rng: np.random.Generator, k: int) -> list[int]:
        if not self.entries or k <= 0:
            return []
        m = min(int(k), len(self.entries))
        probs = self._pfsp_probs()
        chosen = rng.choice(len(self.entries), size=m, replace=False, p=probs)
        return [int(x) for x in chosen]

    def load_from_dir(
        self,
        ckpt_dir: str | Path,
        max_load: int = 8,
        pin_best: bool = True,
    ) -> int:
        d = Path(ckpt_dir)
        if not d.exists() or max_load <= 0:
            return 0
        loaded = 0
        best_loaded = False
        best_p = d / "best.pt"
        if best_p.exists():
            payload = torch.load(str(best_p), map_location="cpu", weights_only=False)
            extra = payload.get("extra") or {}
            step_id = int(extra.get("update", 0))
            cfg = PokeZeroConfig(**payload["config"]) if "config" in payload else None
            self.add_snapshot(
                step_id,
                payload["model_state_dict"],
                pinned=pin_best,
                label=f"{d.name}/best",
                config=cfg,
            )
            loaded += 1
            best_loaded = True

        snap_budget = max(0, max_load - (1 if best_loaded else 0))
        snap_files = sorted(d.glob("snap_*.pt"))
        if snap_budget > 0 and snap_files:
            if len(snap_files) <= snap_budget:
                picked = snap_files
            elif snap_budget == 1:
                picked = [snap_files[-1]]
            else:
                idxs = [
                    int(round(i * (len(snap_files) - 1) / (snap_budget - 1)))
                    for i in range(snap_budget)
                ]
                picked = [snap_files[i] for i in idxs]
            for sp in picked:
                payload = torch.load(str(sp), map_location="cpu", weights_only=False)
                extra = payload.get("extra") or {}
                step_id = int(extra.get("update", 0))
                if step_id == 0:
                    digits = "".join(ch for ch in sp.stem if ch.isdigit())
                    step_id = int(digits) if digits else 0
                cfg = PokeZeroConfig(**payload["config"]) if "config" in payload else None
                self.add_snapshot(
                    step_id,
                    payload["model_state_dict"],
                    pinned=False,
                    label=f"{d.name}/{sp.stem}",
                    config=cfg,
                )
                loaded += 1
        return loaded

    def record_result(self, idx: int, learner_score: float) -> None:
        if 0 <= idx < len(self.entries):
            e = self.entries[idx]
            e.games += 1
            alpha = max(self.ema_alpha, 1.0 / min(e.games, 20))
            e.ema_winrate = (1.0 - alpha) * e.ema_winrate + alpha * learner_score


_ONES_BOOL_CACHE: dict[int, np.ndarray] = {}


def _ones_bool(length: int) -> np.ndarray:
    arr = _ONES_BOOL_CACHE.get(length)
    if arr is None:
        arr = np.ones(length, dtype=bool)
        arr.setflags(write=False)
        _ONES_BOOL_CACHE[length] = arr
    return arr


def _upload_tick_obs(unpacked: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Copy tick arrays once and upload once per tick for multi-subset GPU slicing."""
    nb = device.type == "cuda"
    return {
        "ids": torch.as_tensor(np.array(unpacked["ids"], copy=True), dtype=torch.int16).to(device, non_blocking=nb),
        "mon_feat": torch.as_tensor(np.array(unpacked["mon_feat"], copy=True), dtype=torch.float32).to(device, non_blocking=nb),
        "global_feat": torch.as_tensor(np.array(unpacked["global_feat"], copy=True), dtype=torch.float32).to(device, non_blocking=nb),
        "action_meta": torch.as_tensor(np.array(unpacked["action_meta"], copy=True), dtype=torch.int8).to(device, non_blocking=nb),
        "action_calc": torch.as_tensor(np.array(unpacked["action_calc"], copy=True), dtype=torch.float32).to(device, non_blocking=nb),
        "offsets": torch.as_tensor(unpacked["offsets"].astype(np.int64, copy=False), dtype=torch.long).to(device, non_blocking=nb),
    }


@torch.no_grad()
def _model_infer_subset(
    model: PokeZeroNet,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    unpacked: dict[str, Any],
    dec_indices: np.ndarray,
    refused_masks: list[np.ndarray] | None,
    device: torch.device,
    rng: np.random.Generator,
    greedy: bool = False,
    temperature: float | np.ndarray = 1.0,
    *,
    need_stats: bool = True,
    gpu_obs: dict[str, torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, list[np.ndarray] | None]:
    """Run ``PokeZeroNet`` on a subset of pending decisions from ``unpacked``."""
    m = len(dec_indices)
    off = unpacked["offsets"]
    starts = off[dec_indices].astype(np.int64)
    lens = (off[dec_indices + 1] - off[dec_indices]).astype(np.int64)
    total_rows = int(lens.sum())
    max_k = int(lens.max())

    has_refused = refused_masks is not None and any(rm is not None for rm in refused_masks)
    valid_slices: list[np.ndarray] | None = None
    valid_t: torch.Tensor | None = None
    if has_refused and refused_masks is not None:
        valid_slices = []
        for pos, l in enumerate(lens):
            rmask = refused_masks[pos]
            if rmask is not None and len(rmask) == l and (~rmask).any():
                valid_slices.append(~rmask)
            else:
                valid_slices.append(np.ones(int(l), dtype=bool))
        valid_flat_np = np.concatenate(valid_slices, axis=0)
        valid_t = torch.as_tensor(valid_flat_np, dtype=torch.bool, device=device)

    if gpu_obs is not None:
        dec_t = torch.as_tensor(dec_indices, dtype=torch.long, device=device)
        starts_t = gpu_obs["offsets"][dec_t]
        cand_len_t = gpu_obs["offsets"][dec_t + 1] - starts_t
        group_t = torch.repeat_interleave(
            torch.arange(m, dtype=torch.long, device=device), cand_len_t, output_size=total_rows
        )
        prefix_t = torch.cumsum(cand_len_t, dim=0) - cand_len_t
        col_t = torch.arange(total_rows, dtype=torch.long, device=device) - prefix_t[group_t]
        row_t = starts_t[group_t] + col_t
        ids_t = gpu_obs["ids"][dec_t].long()
        mon_t = gpu_obs["mon_feat"][dec_t]
        glob_t = gpu_obs["global_feat"][dec_t]
        meta_t = gpu_obs["action_meta"][row_t].long()
        calc_t = gpu_obs["action_calc"][row_t]
    else:
        group_idx_np = np.repeat(np.arange(m, dtype=np.int64), lens)
        prefix = np.zeros(m, dtype=np.int64)
        if m > 1:
            prefix[1:] = np.cumsum(lens[:-1])
        cand_col_np = np.arange(total_rows, dtype=np.int64) - np.repeat(prefix, lens)
        row_offsets = np.repeat(starts, lens) + cand_col_np

        ids_t = torch.as_tensor(unpacked["ids"][dec_indices], dtype=torch.long, device=device)
        mon_t = torch.as_tensor(unpacked["mon_feat"][dec_indices], dtype=torch.float32, device=device)
        glob_t = torch.as_tensor(unpacked["global_feat"][dec_indices], dtype=torch.float32, device=device)
        meta_t = torch.as_tensor(unpacked["action_meta"][row_offsets], dtype=torch.long, device=device)
        calc_t = torch.as_tensor(unpacked["action_calc"][row_offsets], dtype=torch.float32, device=device)
        group_t = torch.as_tensor(group_idx_np, dtype=torch.long, device=device)
        col_t = torch.as_tensor(cand_col_np, dtype=torch.long, device=device)
        cand_len_t = torch.as_tensor(lens, dtype=torch.long, device=device)

    use_amp, amp_dtype = _select_amp_dtype(device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        values, _, h_sp, mon_toks, own_active = model.encode_state(
            ids_t, mon_t, glob_t, tables, need_value=need_stats, need_aux=False
        )
        flat_logits = model.score_actions(
            ids=ids_t,
            mv_tab=tables[1],
            h_sp=h_sp,
            mon_tokens=mon_toks,
            own_active=own_active,
            action_meta=meta_t,
            action_calc=calc_t,
            group_idx=group_t,
            cand_len=cand_len_t,
        )

    flat_logits_f = flat_logits.float()
    if not greedy:
        if isinstance(temperature, np.ndarray):
            temp_t = torch.as_tensor(temperature, dtype=torch.float32, device=device).clamp(min=1e-6)
            scaled_flat = flat_logits_f / temp_t[group_t]
        elif abs(float(temperature) - 1.0) > 1e-6 and float(temperature) > 1e-6:
            scaled_flat = flat_logits_f / float(temperature)
        else:
            scaled_flat = flat_logits_f
    else:
        scaled_flat = flat_logits_f

    logits = scaled_flat.new_full((m, max_k), -1e9)
    mask = torch.zeros((m, max_k), dtype=torch.bool, device=device)
    if valid_t is not None:
        logits[group_t, col_t] = scaled_flat.masked_fill(~valid_t, -1e9)
        mask[group_t, col_t] = valid_t
    else:
        logits[group_t, col_t] = scaled_flat
        mask[group_t, col_t] = True

    any_valid = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(
        any_valid,
        mask,
        F.one_hot(torch.zeros(m, dtype=torch.long, device=device), max_k).bool(),
    )
    logits = logits.masked_fill(~safe_mask, -1e9)

    if not need_stats:
        if greedy:
            picks_t = torch.argmax(logits, dim=-1)
        else:
            probs = F.softmax(logits, dim=-1).masked_fill(~safe_mask, 0.0)
            picks_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return picks_t.cpu().numpy(), None, None, None

    log_probs = F.log_softmax(logits, dim=-1).masked_fill(~safe_mask, 0.0)
    probs = log_probs.exp().masked_fill(~safe_mask, 0.0)
    if greedy:
        picks_t = torch.argmax(logits, dim=-1)
    else:
        picks_t = torch.multinomial(probs, num_samples=1).squeeze(-1)

    chosen_logp_t = log_probs.gather(1, picks_t.unsqueeze(1)).squeeze(1)
    assert values is not None
    packed_out = torch.stack(
        [picks_t.to(torch.float32), chosen_logp_t.float(), values.float()], dim=0
    ).cpu().numpy()
    picks = packed_out[0].astype(np.int64)
    chosen_logp = packed_out[1]
    values_np = packed_out[2]
    return picks, chosen_logp, values_np, valid_slices


def _extract_move_holder_map(packed: str, target_move_id: str) -> dict[int, set[int]]:
    """Map original slot index -> set of move slot indices matching ``target_move_id``."""
    t_id = to_id(target_move_id)
    out: dict[int, set[int]] = {}
    for s_i, mon in enumerate(parse_packed_team(packed)[:6]):
        m_set = {m_i for m_i, mv in enumerate(mon.moves[:4]) if to_id(mv) == t_id}
        if m_set:
            out[s_i] = m_set
    return out


def _load_focus_teams(
    focus_pastes: str,
    train_teams: list[str],
    format_data: dict[str, Any] | None,
    dex: Any,
) -> list[str]:
    """Load focus/gimmick teams from ``--focus-pastes`` or extract TR/Baton teams from ``train_teams``."""
    raw_teams: list[str] = []
    if focus_pastes:
        p = Path(focus_pastes)
        if not p.exists():
            raise FileNotFoundError(f"Focus pastes path not found: {p}")
        if p.is_dir():
            assert format_data is not None
            raw_teams = import_pastes_file(p, format_data, dex=dex)
        else:
            txt = p.read_text(encoding="utf-8")
            if "Ability:" in txt or "===" in txt or "\n- " in txt:
                assert format_data is not None
                raw_teams = import_pastes_file(p, format_data, dex=dex)
            else:
                raw_teams = _load_teams(p)
    else:
        raw_teams = [
            pk
            for pk in train_teams
            if _extract_move_holder_map(pk, "trickroom")
            or _extract_move_holder_map(pk, "batonpass")
        ]
    return list(dict.fromkeys(raw_teams))


def _sample_team_pair(
    teams: list[str],
    same_team_ratio: float,
    rng: np.random.Generator,
) -> tuple[str, str]:
    t1 = teams[int(rng.integers(len(teams)))]
    if same_team_ratio > 0.0 and rng.random() < same_team_ratio:
        return t1, t1
    t2 = teams[int(rng.integers(len(teams)))]
    return t1, t2


class PersistentRolloutRunner:
    """Persistent zero-drain vectorized self-play runner with heterogeneous PFSP cache."""

    def __init__(
        self,
        batch: Any,
        n_env: int,
        teams: list[str],
        device: torch.device,
        rng: np.random.Generator,
        seed_counter: int,
        npz_path: str | Path | None = None,
        target_encoder: TeamTargetEncoder | None = None,
        focus_teams: list[str] | None = None,
        focus_team_ratio: float = 0.0,
    ) -> None:
        self.batch = batch
        self.n_env = int(n_env)
        self.teams = list(teams)
        self.device = device
        self.rng = rng
        self.seed_counter = int(seed_counter)
        self.npz_path = npz_path
        self.target_encoder = target_encoder
        self.focus_teams: list[str] = list(focus_teams or [])
        self.focus_team_ratio: float = max(0.0, min(1.0, float(focus_team_ratio)))

        self.initialized = False
        # (mode, learner_side, pool_idx, local_j, opp_temp)
        self.slot_mode: list[tuple[str, int, int, int, float]] = [
            ("mirror", 0, -1, -1, 1.0) for _ in range(self.n_env)
        ]
        self.slot_teams: list[tuple[str, str]] = [("", "") for _ in range(self.n_env)]
        self.ep_steps: dict[tuple[int, int], list[EpisodeStep]] = {
            (i, s): [] for i in range(self.n_env) for s in (0, 1)
        }
        self.last_mon_feat: dict[tuple[int, int], np.ndarray] = {}
        self.last_global_feat: dict[tuple[int, int], np.ndarray] = {}
        self.refused_masks: dict[tuple[int, int], np.ndarray] = {}
        self.pfsp_cache: dict[tuple[int, tuple[Any, ...]], PokeZeroNet] = {}
        self.pfsp_loaded_id: dict[tuple[int, tuple[Any, ...]], int] = {}
        self._foe_target_cache: dict[
            tuple[int, int], tuple[str, bytes, tuple[np.ndarray, np.ndarray, np.ndarray]]
        ] = {}

    def set_focus_teams(self, focus_teams: list[str], focus_team_ratio: float) -> None:
        """Update the learner-side focus/gimmick team pool and rollout sampling ratio."""
        self.focus_teams = list(focus_teams)
        self.focus_team_ratio = max(0.0, min(1.0, float(focus_team_ratio)))

    def _sample_pair_for_slot(
        self,
        slot_mode_entry: tuple[str, int, int, int, float],
        same_team_ratio: float,
    ) -> tuple[str, str]:
        if (
            self.focus_teams
            and self.focus_team_ratio > 0.0
            and float(self.rng.random()) < self.focus_team_ratio
        ):
            f_team = self.focus_teams[int(self.rng.integers(len(self.focus_teams)))]
            opp_team = self.teams[int(self.rng.integers(len(self.teams)))]
            mode, lside = slot_mode_entry[0], int(slot_mode_entry[1])
            f_side = int(self.rng.integers(0, 2)) if mode == "mirror" else lside
            return (f_team, opp_team) if f_side == 0 else (opp_team, f_team)
        return _sample_team_pair(self.teams, same_team_ratio, self.rng)

    def reset_state(self) -> None:
        """Drop in-flight episodes so the next ``collect()`` starts clean."""
        self.initialized = False
        for k in self.ep_steps:
            self.ep_steps[k] = []
        self.last_mon_feat.clear()
        self.last_global_feat.clear()
        self.refused_masks.clear()
        self._foe_target_cache.clear()

    def _get_pfsp_model(
        self, slot_j: int, entry: SnapshotEntry, base_model: PokeZeroNet
    ) -> PokeZeroNet:
        cfg = entry.config or base_model.config
        key = (slot_j, _config_key(cfg))
        m = self.pfsp_cache.get(key)
        if m is None:
            if self.npz_path is not None:
                m = PokeZeroNet.from_npz(self.npz_path, config=cfg).to(self.device)
            else:
                m = _build_net_with_buffers(base_model, cfg).to(self.device)
            self.pfsp_cache[key] = m
            self.pfsp_loaded_id.pop(key, None)
        sd_id = id(entry.state_dict)
        if self.pfsp_loaded_id.get(key) != sd_id:
            m.load_state_dict(entry.state_dict, strict=True)
            self.pfsp_loaded_id[key] = sd_id
        m.eval()
        return m

    def collect(
        self,
        model: PokeZeroNet,
        opp_pool: OpponentPool,
        steps_target: int,
        gamma: float,
        gae_lambda: float,
        value_z_blend: float,
        mirror_ratio: float,
        pfsp_ratio: float,
        heuristic_ratio: float,
        heuristic_eps: float,
        pfsp_active_k: int,
        pfsp_temp: float = 1.0,
        same_team_ratio: float = 0.0,
        drain: bool = False,
    ) -> tuple[RolloutBuffer, dict[str, Any]]:
        """Collect >= ``steps_target`` completed transitions with zero-drain persistent envs."""
        model.eval()
        learner_tables = model.compute_entity_tables()

        learner_v = model_obs_version(model)
        active_pool_indices: list[int] = []
        pfsp_models_list: list[PokeZeroNet] = []
        pfsp_tables_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        pfsp_versions: list[int] = []
        if pfsp_ratio > 0.0 and pfsp_active_k > 0 and len(opp_pool) > 0:
            active_pool_indices = opp_pool.sample_k_indices(self.rng, pfsp_active_k)
            for j, pool_idx in enumerate(active_pool_indices):
                pm = self._get_pfsp_model(j, opp_pool.entries[pool_idx], model)
                pfsp_models_list.append(pm)
                pfsp_tables_list.append(pm.compute_entity_tables())
                pfsp_versions.append(model_obs_version(pm))
        needed_versions = sorted({learner_v, *pfsp_versions})

        pool_to_local = {p_idx: j for j, p_idx in enumerate(active_pool_indices)}

        heuristic_opp = (
            CalcHeuristicPolicy(temperature=0.35, epsilon=heuristic_eps)
            if heuristic_ratio > 0.0
            else None
        )

        eff_pfsp = pfsp_ratio if active_pool_indices else 0.0
        eff_heur = heuristic_ratio if heuristic_opp is not None else 0.0
        total_r = mirror_ratio + eff_pfsp + eff_heur
        if total_r <= 0.0:
            p_mirror = 1.0
            p_pfsp = 0.0
        else:
            p_mirror = mirror_ratio / total_r
            p_pfsp = eff_pfsp / total_r

        def pick_slot_mode() -> tuple[str, int, int, int, float]:
            u = float(self.rng.random())
            if u < p_mirror:
                return "mirror", 0, -1, -1, 1.0
            if u < p_mirror + p_pfsp:
                local_j = int(self.rng.integers(len(active_pool_indices)))
                p_idx = active_pool_indices[local_j]
                opp_temp = pfsp_temp if (pfsp_temp < 0.999 and self.rng.random() < 0.5) else 1.0
                return "pfsp", int(self.rng.integers(0, 2)), p_idx, local_j, opp_temp
            return "heuristic", int(self.rng.integers(0, 2)), -1, -1, 1.0

        if not self.initialized or drain:
            self.reset_state()
            self.slot_mode = [pick_slot_mode() for _ in range(self.n_env)]
            init_pairs = [
                self._sample_pair_for_slot(self.slot_mode[i], same_team_ratio)
                for i in range(self.n_env)
            ]
            self.slot_teams = list(init_pairs)
            self.batch.reset_many(
                list(range(self.n_env)),
                [p[0] for p in init_pairs],
                [p[1] for p in init_pairs],
                list(range(self.seed_counter, self.seed_counter + self.n_env)),
            )
            self.seed_counter += self.n_env
            self.initialized = True
        else:
            # Remap in-flight PFSP slots cleanly to this rollout's active snapshot slots.
            for env_i in range(self.n_env):
                mode, lside, p_idx, _old_j, opp_temp = self.slot_mode[env_i]
                if mode == "pfsp":
                    if p_idx in pool_to_local:
                        self.slot_mode[env_i] = ("pfsp", lside, p_idx, pool_to_local[p_idx], opp_temp)
                    elif active_pool_indices:
                        # Fallback opponent for remaining turns; pool_idx=-1 avoids misattributing win/loss.
                        self.slot_mode[env_i] = ("pfsp", lside, -1, env_i % len(active_pool_indices), opp_temp)
                    else:
                        self.slot_mode[env_i] = ("mirror", 0, -1, -1, 1.0)

        active_slots = np.ones(self.n_env, dtype=bool)
        buf = RolloutBuffer(obs_version=learner_v)
        games_done = 0
        stats_outcomes = {
            "mirror_p1_w": 0, "pfsp_w": 0, "pfsp_g": 0,
            "heur_w": 0, "heur_g": 0, "draws": 0, "turns_sum": 0,
        }
        draining = False
        drain_iters = 0
        ticks = 0
        max_ticks = max(400, (steps_target // max(1, self.n_env)) * 40 + 400)

        while active_slots.any() and ticks < max_ticks:
            ticks += 1
            raw_obs = observe_batch(self.batch, True, learner_v)
            n = int(raw_obs["n"])
            if n == 0:
                break

            unpacked = unpack_rich_obs(raw_obs, learner_v)
            unpacked_by_v = {learner_v: unpacked}
            for v_extra in needed_versions:
                if v_extra != learner_v:
                    unpacked_by_v[v_extra] = unpack_rich_obs(
                        observe_batch(self.batch, True, v_extra), v_extra
                    )
            who = unpacked["who"]
            off = unpacked["offsets"]

            learner_idx: list[int] = []
            pfsp_groups: dict[int, tuple[list[int], list[float]]] = {}
            heur_idx_list: list[int] = []

            for d in range(n):
                env_i, side = int(who[d, 0]), int(who[d, 1])
                mode, lside, _p_idx, local_j, opp_temp = self.slot_mode[env_i]
                if mode == "mirror" or side == lside:
                    learner_idx.append(d)
                elif mode == "pfsp" and 0 <= local_j < len(pfsp_models_list):
                    grp = pfsp_groups.get(local_j)
                    if grp is None:
                        grp = ([], [])
                        pfsp_groups[local_j] = grp
                    grp[0].append(d)
                    grp[1].append(opp_temp)
                elif heuristic_opp is not None:
                    heur_idx_list.append(d)
                else:
                    learner_idx.append(d)

            picks_all = np.zeros(n, dtype=np.int64)
            learner_meta: dict[int, tuple[float, float, np.ndarray | None]] = {}
            gpu_obs_by_v: dict[int, dict[str, torch.Tensor]] = {}
            if learner_idx:
                gpu_obs_by_v[learner_v] = _upload_tick_obs(unpacked_by_v[learner_v], self.device)
            for local_j in pfsp_groups:
                pm_v = pfsp_versions[local_j]
                if pm_v not in gpu_obs_by_v:
                    gpu_obs_by_v[pm_v] = _upload_tick_obs(unpacked_by_v[pm_v], self.device)

            if learner_idx:
                l_arr = np.asarray(learner_idx, dtype=np.int64)
                l_ref = (
                    [self.refused_masks.get((int(who[d, 0]), int(who[d, 1]))) for d in l_arr]
                    if self.refused_masks
                    else None
                )
                lpicks, llogp, lval, lvalid = _model_infer_subset(
                    model,
                    learner_tables,
                    unpacked_by_v[learner_v],
                    l_arr,
                    l_ref,
                    self.device,
                    self.rng,
                    greedy=False,
                    need_stats=True,
                    gpu_obs=gpu_obs_by_v[learner_v],
                )
                assert llogp is not None and lval is not None
                picks_all[l_arr] = lpicks
                for pos, d in enumerate(learner_idx):
                    learner_meta[d] = (float(llogp[pos]), float(lval[pos]), lvalid[pos] if lvalid is not None else None)

            for local_j, (p_list, p_temps) in pfsp_groups.items():
                p_arr = np.asarray(p_list, dtype=np.int64)
                p_ref = (
                    [self.refused_masks.get((int(who[d, 0]), int(who[d, 1]))) for d in p_arr]
                    if self.refused_masks
                    else None
                )
                t_arg: float | np.ndarray = (
                    p_temps[0] if min(p_temps) == max(p_temps) else np.asarray(p_temps, dtype=np.float32)
                )
                pm_v = pfsp_versions[local_j]
                ppicks, _, _, _ = _model_infer_subset(
                    pfsp_models_list[local_j],
                    pfsp_tables_list[local_j],
                    unpacked_by_v[pm_v],
                    p_arr,
                    p_ref,
                    self.device,
                    self.rng,
                    greedy=False,
                    temperature=t_arg,
                    need_stats=False,
                    gpu_obs=gpu_obs_by_v[pm_v],
                )
                picks_all[p_arr] = ppicks

            if heur_idx_list and heuristic_opp is not None:
                h_arr = np.asarray(heur_idx_list, dtype=np.int64)
                h_ref = (
                    [self.refused_masks.get((int(who[d, 0]), int(who[d, 1]))) for d in h_arr]
                    if self.refused_masks
                    else None
                )
                h_obs = unpacked_by_v[1] if 1 in unpacked_by_v else unpacked_by_v[learner_v]
                hpicks = heuristic_opp.choose(h_obs, h_arr, h_ref, self.rng, greedy=False)
                picks_all[h_arr] = hpicks

            step_flags = np.frombuffer(self.batch.step(picks_all.tolist()), dtype=np.uint8)

            for d in range(n):
                env_i, side = int(who[d, 0]), int(who[d, 1])
                key = (env_i, side)
                refused = bool(step_flags[d] & 1)
                s0, s1 = int(off[d]), int(off[d + 1])
                if refused:
                    rmask = self.refused_masks.get(key)
                    if rmask is None or len(rmask) != (s1 - s0):
                        rmask = np.zeros(s1 - s0, dtype=bool)
                    rmask[int(picks_all[d])] = True
                    self.refused_masks[key] = rmask
                    continue

                self.refused_masks.pop(key, None)
                self.last_mon_feat[key] = unpacked["mon_feat"][d]
                self.last_global_feat[key] = unpacked["global_feat"][d]
                if d in learner_meta:
                    logp_d, val_d, valid_d = learner_meta[d]
                    f_it = f_ab = f_mv = None
                    if self.target_encoder is not None:
                        opp_pk = self.slot_teams[env_i][1 - side]
                        if opp_pk:
                            foe_key = unpacked["ids"][d, 6:12, 0].tobytes()
                            cached = self._foe_target_cache.get(key)
                            if cached is not None and cached[0] == opp_pk and cached[1] == foe_key:
                                f_it, f_ab, f_mv = cached[2]
                            else:
                                targets = self.target_encoder.extract_foe_targets(unpacked["ids"][d], opp_pk)
                                self._foe_target_cache[key] = (opp_pk, foe_key, targets)
                                f_it, f_ab, f_mv = targets
                    self.ep_steps[key].append(
                        EpisodeStep(
                            ids=unpacked["ids"][d].copy(),
                            mon_feat=unpacked["mon_feat"][d].astype(np.float16),
                            global_feat=unpacked["global_feat"][d].astype(np.float16),
                            action_meta=unpacked["action_meta"][s0:s1].copy(),
                            action_calc=unpacked["action_calc"][s0:s1].astype(np.float16),
                            valid_mask=(valid_d.copy() if valid_d is not None else _ones_bool(s1 - s0)),
                            action_idx=int(picks_all[d]),
                            old_logp=logp_d,
                            value=val_d,
                            preview=int(unpacked["preview"][d]),
                            foe_item=f_it,
                            foe_ability=f_ab,
                            foe_moves=f_mv,
                        )
                    )

            dones = np.frombuffer(self.batch.dones(), dtype=np.uint8)
            done_envs = np.flatnonzero((dones != 0) & active_slots)
            if len(done_envs) > 0:
                to_reset: list[int] = []
                for env_i_np in done_envs:
                    env_i = int(env_i_np)
                    games_done += 1
                    stats_outcomes["turns_sum"] += int(self.batch.turn(env_i))
                    w_str = self.batch.winner(env_i)
                    w_side = 0 if w_str == "p1" else (1 if w_str == "p2" else None)
                    if w_side is None:
                        stats_outcomes["draws"] += 1

                    mode, lside, pool_idx, _local_j, _opp_temp = self.slot_mode[env_i]
                    if mode == "mirror":
                        if w_side == 0:
                            stats_outcomes["mirror_p1_w"] += 1
                        for side in (0, 1):
                            buf.add_episode(
                                self.ep_steps[(env_i, side)],
                                w_side,
                                side,
                                self.last_mon_feat.pop((env_i, side), None),
                                gamma,
                                gae_lambda,
                                value_z_blend,
                                final_global_feat=self.last_global_feat.pop((env_i, side), None),
                            )
                    else:
                        score = 0.5 if w_side is None else (1.0 if w_side == lside else 0.0)
                        if mode == "pfsp":
                            stats_outcomes["pfsp_g"] += 1
                            stats_outcomes["pfsp_w"] += score
                            if pool_idx >= 0:
                                opp_pool.record_result(pool_idx, score)
                        else:
                            stats_outcomes["heur_g"] += 1
                            stats_outcomes["heur_w"] += score
                        buf.add_episode(
                            self.ep_steps[(env_i, lside)],
                            w_side,
                            lside,
                            self.last_mon_feat.pop((env_i, lside), None),
                            gamma,
                            gae_lambda,
                            value_z_blend,
                            final_global_feat=self.last_global_feat.pop((env_i, lside), None),
                        )
                        self.last_mon_feat.pop((env_i, 1 - lside), None)
                        self.last_global_feat.pop((env_i, 1 - lside), None)

                    self.ep_steps[(env_i, 0)] = []
                    self.ep_steps[(env_i, 1)] = []
                    self.refused_masks.pop((env_i, 0), None)
                    self.refused_masks.pop((env_i, 1), None)
                    self._foe_target_cache.pop((env_i, 0), None)
                    self._foe_target_cache.pop((env_i, 1), None)

                    if not drain or (not draining and buf.size < steps_target):
                        self.slot_mode[env_i] = pick_slot_mode()
                        to_reset.append(env_i)
                    else:
                        active_slots[env_i] = False

                if to_reset:
                    pairs = [
                        self._sample_pair_for_slot(self.slot_mode[env_i_r], same_team_ratio)
                        for env_i_r in to_reset
                    ]
                    for env_i_r, p_r in zip(to_reset, pairs):
                        self.slot_teams[env_i_r] = p_r
                    self.batch.reset_many(
                        to_reset,
                        [p[0] for p in pairs],
                        [p[1] for p in pairs],
                        list(range(self.seed_counter, self.seed_counter + len(to_reset))),
                    )
                    self.seed_counter += len(to_reset)

                if not drain and buf.size >= steps_target:
                    break
                if drain and buf.size >= steps_target:
                    draining = True

            if drain and draining:
                drain_iters += 1
                if drain_iters >= 200:
                    break

        if drain:
            self.reset_state()

        buf.finalize()
        in_flight_steps = sum(len(v) for v in self.ep_steps.values())
        rollout_stats = {
            "steps": buf.size,
            "games": games_done,
            "avg_turns": round(stats_outcomes["turns_sum"] / max(1, games_done), 2),
            "heur_wr": round(stats_outcomes["heur_w"] / max(1, stats_outcomes["heur_g"]), 3) if stats_outcomes["heur_g"] else None,
            "pfsp_wr": round(stats_outcomes["pfsp_w"] / max(1, stats_outcomes["pfsp_g"]), 3) if stats_outcomes["pfsp_g"] else None,
            "pfsp_active": len(active_pool_indices),
            "pool_size": len(opp_pool),
            "in_flight_steps": in_flight_steps,
        }
        return buf, rollout_stats


def compute_schedule(
    update: int,
    total_updates: int,
    lr_max: float,
    lr_min: float,
    warmup_updates: int,
    ent_start: float,
    ent_end: float,
) -> tuple[float, float]:
    """Compute (lr, ent_coef) purely from ``update`` & ``total_updates`` (resume-safe)."""
    if warmup_updates > 0 and update <= warmup_updates:
        lr_now = max(lr_min, lr_max * (update / warmup_updates))
    elif total_updates <= warmup_updates:
        lr_now = lr_max
    else:
        progress = min(1.0, max(0.0, (update - warmup_updates) / max(1, total_updates - warmup_updates)))
        lr_now = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))

    p_ent = 0.0 if total_updates <= 1 else min(1.0, max(0.0, (update - 1) / (total_updates - 1)))
    ent_now = ent_start + (ent_end - ent_start) * p_ent
    return float(lr_now), float(ent_now)


def compute_belief_loss(
    belief_out: tuple[torch.Tensor, ...] | None,
    mb: dict[str, torch.Tensor],
    *,
    return_tensors: bool = False,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute masked multi-label move + item + ability belief loss on true opponent teams."""
    ids = mb["ids"]
    zero = torch.zeros((), device=ids.device, dtype=torch.float32)
    if belief_out is None:
        return zero, {}

    eps = float(max(0.0, min(0.25, label_smoothing)))
    mv_logits, it_logits, ab_logits = belief_out[:3]
    mv_logits_f = mv_logits.float()
    it_logits_f = it_logits.float()
    ab_logits_f = ab_logits.float()

    foe_sp = ids[:, 6:12, 0] > 0  # (B, 6)
    foe_it_tgt = mb["foe_item"]  # (B, 6)
    foe_ab_tgt = mb["foe_ability"]  # (B, 6)
    foe_mv_tgt = mb["foe_moves"]  # (B, 6, 4)

    # 1. Multi-label move belief loss over classes 1..M-1 (0 is <unknown>)
    num_mv = mv_logits_f.shape[-1]
    mv_valid = foe_sp & (foe_mv_tgt > 0).any(dim=-1)
    if num_mv > 1:
        mv_valid_f = mv_valid.to(mv_logits_f.dtype)
        mv_count = mv_valid_f.sum()
        mv_multi = torch.zeros_like(mv_logits_f)
        mv_tgt_clamped = foe_mv_tgt.clamp(min=0, max=num_mv - 1)
        mv_multi.scatter_(-1, mv_tgt_clamped, 1.0)
        mv_targets = mv_multi[..., 1:]
        if eps > 0.0:
            mv_targets = mv_targets * (1.0 - eps) + eps * (4.0 / float(max(1, num_mv - 1)))
        mv_bce_per_mon = F.binary_cross_entropy_with_logits(
            mv_logits_f[..., 1:],
            mv_targets,
            reduction="none",
        ).sum(dim=-1)
        # Scale by ~4 moves per mon so move loss sits on O(1) cross-entropy scale.
        mv_loss = (mv_bce_per_mon * mv_valid_f).sum() / mv_count.clamp(min=1.0) / 4.0
        with torch.no_grad():
            k = min(4, num_mv - 1)
            top_idx = torch.topk(mv_logits_f[..., 1:], k=k, dim=-1).indices
            tgt_pos = mv_multi[..., 1:]
            hits = torch.gather(tgt_pos, -1, top_idx).sum(dim=-1)
            denom_mv = tgt_pos.sum(dim=-1).clamp(min=1.0)
            mv_recall = ((hits / denom_mv) * mv_valid_f).sum() / mv_count.clamp(min=1.0)
    else:
        mv_count = zero
        mv_loss = zero
        mv_recall = zero

    # 2. Item belief cross-entropy (0=<unknown>, 1=<none>, 2..=item)
    num_it = it_logits_f.shape[-1]
    it_valid = foe_sp & (foe_it_tgt > 0) & (foe_it_tgt < num_it)
    it_valid_f = it_valid.to(it_logits_f.dtype)
    it_count = it_valid_f.sum()
    it_tgt_safe = torch.where(it_valid, foe_it_tgt, torch.zeros_like(foe_it_tgt))
    if eps > 0.0 and num_it > 1:
        it_ce_per_mon = F.cross_entropy(
            it_logits_f[..., 1:].reshape(-1, num_it - 1),
            (it_tgt_safe - 1).clamp(min=0).reshape(-1),
            reduction="none",
            label_smoothing=eps,
        ).reshape(it_valid.shape)
    else:
        it_ce_per_mon = F.cross_entropy(
            it_logits_f.reshape(-1, num_it),
            it_tgt_safe.reshape(-1),
            reduction="none",
        ).reshape(it_valid.shape)
    it_loss = (it_ce_per_mon * it_valid_f).sum() / it_count.clamp(min=1.0)
    with torch.no_grad():
        if num_it > 1:
            pred_it_idx = it_logits_f[..., 1:].argmax(dim=-1) + 1
        else:
            pred_it_idx = torch.zeros_like(foe_it_tgt)
        it_acc = ((pred_it_idx == foe_it_tgt).to(it_logits_f.dtype) * it_valid_f).sum() / it_count.clamp(min=1.0)

    # 3. Ability belief cross-entropy (0=<unknown>, 1..=ability)
    num_ab = ab_logits_f.shape[-1]
    ab_valid = foe_sp & (foe_ab_tgt > 0) & (foe_ab_tgt < num_ab)
    ab_valid_f = ab_valid.to(ab_logits_f.dtype)
    ab_count = ab_valid_f.sum()
    ab_tgt_safe = torch.where(ab_valid, foe_ab_tgt, torch.zeros_like(foe_ab_tgt))
    if eps > 0.0 and num_ab > 1:
        ab_ce_per_mon = F.cross_entropy(
            ab_logits_f[..., 1:].reshape(-1, num_ab - 1),
            (ab_tgt_safe - 1).clamp(min=0).reshape(-1),
            reduction="none",
            label_smoothing=eps,
        ).reshape(ab_valid.shape)
    else:
        ab_ce_per_mon = F.cross_entropy(
            ab_logits_f.reshape(-1, num_ab),
            ab_tgt_safe.reshape(-1),
            reduction="none",
        ).reshape(ab_valid.shape)
    ab_loss = (ab_ce_per_mon * ab_valid_f).sum() / ab_count.clamp(min=1.0)
    with torch.no_grad():
        if num_ab > 1:
            pred_ab_idx = ab_logits_f[..., 1:].argmax(dim=-1) + 1
        else:
            pred_ab_idx = torch.zeros_like(foe_ab_tgt)
        ab_acc = ((pred_ab_idx == foe_ab_tgt).to(ab_logits_f.dtype) * ab_valid_f).sum() / ab_count.clamp(min=1.0)

    total_b = mv_loss + 0.5 * it_loss + 0.5 * ab_loss
    if len(belief_out) == 5 and "foe_spread" in mb:
        targets = mb["foe_spread"].long()
        observed = foe_sp & (targets[..., 0] >= 0)
        ce = F.cross_entropy(belief_out[3].float().transpose(1, 2), targets[..., 0].clamp_min(0), reduction="none")
        points_valid = observed & (targets[..., 1:] >= 0).all(-1)
        point_loss = F.kl_div((belief_out[4].float() / 66).clamp_min(1e-9).log(),
                              targets[..., 1:].clamp_min(0).float() / 66, reduction="none").sum(-1)
        total_b = total_b + (ce * observed).sum() / observed.sum().clamp_min(1)
        total_b = total_b + (point_loss * points_valid).sum() / points_valid.sum().clamp_min(1)
    any_valid = ((mv_count + it_count + ab_count) > 0).to(torch.float32)

    if return_tensors:
        return total_b, {
            "belief_loss": (total_b.detach(), any_valid),
            "belief_top4_recall": (mv_recall, (mv_count > 0).to(torch.float32)),
            "belief_item_acc": (it_acc, (it_count > 0).to(torch.float32)),
            "belief_ability_acc": (ab_acc, (ab_count > 0).to(torch.float32)),
        }

    vals = torch.stack(
        [mv_count, mv_recall, it_count, it_acc, ab_count, ab_acc, any_valid, total_b.detach()]
    ).tolist()
    metrics: dict[str, float] = {}
    if vals[0] > 0.0:
        metrics["belief_top4_recall"] = float(vals[1])
    if vals[2] > 0.0:
        metrics["belief_item_acc"] = float(vals[3])
    if vals[4] > 0.0:
        metrics["belief_ability_acc"] = float(vals[5])
    if vals[6] > 0.0:
        metrics["belief_loss"] = float(vals[7])
    return total_b, metrics


def ppo_update(
    model: PokeZeroNet,
    optimizer: torch.optim.Optimizer,
    buf: RolloutBuffer,
    ppo_epochs: int,
    batch_size: int,
    clip_eps: float,
    value_coef: float,
    aux_coef: float,
    ent_coef: float,
    id_l2_coef: float,
    max_grad_norm: float,
    rng: np.random.Generator,
    device: torch.device,
    target_kl: float = 0.0,
    value_clip: float = 0.0,
    belief_coef: float = 0.0,
) -> dict[str, float]:
    """Run PPO minibatch optimization over ``RolloutBuffer`` with optional KL early stop & value clip."""
    model.train()
    if int(buf.obs_version) != int(model.config.obs_version):
        raise ValueError(
            f"RolloutBuffer obs_version={buf.obs_version} does not match model.config.obs_version={model.config.obs_version}"
        )
    n = buf.size
    assert buf.advantage is not None
    adv_mean = float(buf.advantage.mean())
    adv_std = float(buf.advantage.std()) + 1e-8
    buf.advantage = (buf.advantage - adv_mean) / adv_std

    use_amp, amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    totals: dict[str, float] = collections.defaultdict(float)
    nbatches = 0
    epochs_ran = 0.0

    buf.to_device(device)
    try:
        for _epoch in range(ppo_epochs):
            perm = rng.permutation(n)
            valid_starts = [s for s in range(0, n, batch_size) if len(perm[s : s + batch_size]) >= 4]
            total_mb = max(1, len(valid_starts))
            epoch_kl_sum = 0.0
            epoch_batches = 0
            early_stopped = False

            for start in valid_starts:
                mb_idx = perm[start : start + batch_size]
                mb = buf.gather_minibatch(mb_idx, device)

                use_belief = belief_coef > 0.0 and model.config.use_belief_head
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    fwd = model(
                        ids=mb["ids"],
                        mon_feat=mb["mon_feat"],
                        global_feat=mb["global_feat"],
                        action_meta=mb["action_meta"],
                        action_calc=mb["action_calc"],
                        group_idx=mb["group_idx"],
                        cand_len=mb["cand_len"],
                        use_id_residual=True,
                        return_belief=use_belief,
                    )
                if use_belief:
                    values, aux, flat_logits, belief_out = fwd
                else:
                    values, aux, flat_logits = fwd
                    belief_out = None

                values_f = values.float()
                aux_f = aux.float()
                _, log_probs, _, entropy = padded_logits_stats(
                    flat_logits.float(),
                    mb["group_idx"],
                    mb["cand_col"],
                    mb["valid_flat"],
                    len(mb_idx),
                    mb["max_k"],
                )
                new_logp = log_probs[torch.arange(len(mb_idx), device=device), mb["action_idx"]]
                log_ratio = torch.clamp(new_logp - mb["old_logp"], -10.0, 10.0)
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                if (
                    target_kl > 0.0
                    and (epoch_batches >= 1 or _epoch >= 1)
                    and (not math.isfinite(approx_kl) or approx_kl > 3.0 * target_kl)
                ):
                    early_stopped = True
                    break

                adv = mb["advantage"]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                if value_clip > 0.0:
                    old_v = mb["old_value"]
                    v_clipped = old_v + torch.clamp(values_f - old_v, -value_clip, value_clip)
                    vl_unclipped = F.smooth_l1_loss(values_f, mb["value_target"], beta=0.25, reduction="none")
                    vl_clipped = F.smooth_l1_loss(v_clipped, mb["value_target"], beta=0.25, reduction="none")
                    value_loss = torch.maximum(vl_unclipped, vl_clipped).mean()
                else:
                    value_loss = F.smooth_l1_loss(values_f, mb["value_target"], beta=0.25)

                aux_loss = F.mse_loss(aux_f, mb["aux_target"])
                norm_entropy = _normalized_action_entropy(entropy, mb["group_idx"], mb["valid_flat"])
                mean_ent = norm_entropy.mean()
                id_l2 = model.id_l2_loss().float()
                b_loss, b_metrics = (
                    compute_belief_loss(
                        belief_out,
                        mb,
                        label_smoothing=float(model.config.belief_label_smoothing),
                    )
                    if belief_out is not None
                    else (values_f.new_zeros(()), {})
                )

                loss = (
                    policy_loss
                    + value_coef * value_loss
                    + aux_coef * aux_loss
                    - ent_coef * mean_ent
                    + id_l2_coef * id_l2
                    + (belief_coef * b_loss if belief_out is not None else 0.0)
                )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()

                with torch.no_grad():
                    clip_frac = (torch.abs(ratio - 1.0) > clip_eps).float().mean().item()
                    pv_mask = mb["preview"] == 1
                    bt_mask = mb["preview"] == 0
                    totals["policy_loss"] += float(policy_loss.item())
                    totals["value_loss"] += float(value_loss.item())
                    totals["aux_loss"] += float(aux_loss.item())
                    totals["entropy"] += float(entropy.mean().item())
                    totals["norm_entropy"] += float(mean_ent.item())
                    for bk, bv in b_metrics.items():
                        totals[bk] += bv
                        totals[f"{bk}_n"] += 1.0
                    if pv_mask.any():
                        totals["pv_entropy"] += float(entropy[pv_mask].mean().item())
                        totals["pv_batches"] += 1.0
                    if bt_mask.any():
                        totals["bt_entropy"] += float(entropy[bt_mask].mean().item())
                        totals["bt_batches"] += 1.0
                    totals["approx_kl"] += approx_kl
                    totals["clip_frac"] += clip_frac
                    totals["id_l2"] += float(id_l2.item())
                    nbatches += 1
                    epoch_kl_sum += approx_kl
                    epoch_batches += 1

                if target_kl > 0.0 and epoch_batches >= 6 and (epoch_kl_sum / epoch_batches) > 1.5 * target_kl:
                    early_stopped = True
                    break

            epochs_ran += epoch_batches / total_mb
            if early_stopped or (target_kl > 0.0 and epoch_batches > 0 and (epoch_kl_sum / epoch_batches) > target_kl):
                break
    finally:
        buf.clear_device()

    denom = max(1, nbatches)
    out_stats: dict[str, float] = {
        "policy_loss": round(totals["policy_loss"] / denom, 4),
        "value_loss": round(totals["value_loss"] / denom, 4),
        "aux_loss": round(totals["aux_loss"] / denom, 4),
        "entropy": round(totals["entropy"] / denom, 4),
        "norm_entropy": round(totals["norm_entropy"] / denom, 4),
        "pv_entropy": round(totals["pv_entropy"] / max(1.0, totals["pv_batches"]), 4),
        "bt_entropy": round(totals["bt_entropy"] / max(1.0, totals["bt_batches"]), 4),
        "approx_kl": round(totals["approx_kl"] / denom, 5),
        "clip_frac": round(totals["clip_frac"] / denom, 4),
        "id_l2": round(totals["id_l2"] / denom, 6),
        "epochs_ran": round(epochs_ran, 2),
    }
    for bk in ("belief_loss", "belief_top4_recall", "belief_item_acc", "belief_ability_acc"):
        if totals[f"{bk}_n"] > 0:
            out_stats[bk] = round(totals[bk] / totals[f"{bk}_n"], 4)
    return out_stats


@torch.no_grad()
def evaluate_agent(
    batch_cls: Any,
    dex: Any,
    model: PokeZeroNet,
    teams: list[str],
    opponent_kind: str,
    opponent_model: PokeZeroNet | None,
    n_games: int,
    n_env: int,
    seed: int,
    device: torch.device,
    greedy: bool = True,
    turn_limit: int = 120,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate ``model`` fairly (half p1, half p2) against a fixed opponent."""
    model.eval()
    eval_tables = model.compute_entity_tables()
    learner_v = model_obs_version(model)
    opp_tables = None
    opp_v = learner_v
    if opponent_kind == "snapshot" and opponent_model is not None:
        opponent_model.eval()
        opp_tables = opponent_model.compute_entity_tables()
        opp_v = model_obs_version(opponent_model)
    opp_policy = RandomPolicy() if opponent_kind == "random" else CalcHeuristicPolicy()
    needed_versions = sorted({learner_v, opp_v} if opponent_kind == "snapshot" else {learner_v})

    rng = np.random.default_rng(seed)
    n_pairs = max(1, n_games // 2)
    schedule: list[tuple[str, str, int, int]] = []
    for k in range(n_pairs):
        t1 = teams[int(rng.integers(len(teams)))]
        t2 = teams[int(rng.integers(len(teams)))]
        # Play swapped colors on the same pair & seed
        schedule.append((t1, t2, 0, seed + 1000 + 2 * k))
        schedule.append((t2, t1, 1, seed + 1000 + 2 * k + 1))

    active_n = min(n_env, len(schedule))
    b = batch_cls(dex, active_n)
    b.turn_limit = turn_limit

    next_game = active_n
    slot_learner_side = [schedule[i][2] for i in range(active_n)]
    active_slots = np.ones(active_n, dtype=bool)
    b.reset_many(
        list(range(active_n)),
        [schedule[i][0] for i in range(active_n)],
        [schedule[i][1] for i in range(active_n)],
        [schedule[i][3] for i in range(active_n)],
    )
    refused_masks: dict[tuple[int, int], np.ndarray] = {}

    wins = 0.0
    draws = 0
    turns_sum = 0
    completed = 0

    while active_slots.any():
        raw_obs = observe_batch(b, True, learner_v)
        n = int(raw_obs["n"])
        if n == 0:
            break
        unpacked = unpack_rich_obs(raw_obs, learner_v)
        unpacked_by_v = {learner_v: unpacked}
        for v_extra in needed_versions:
            if v_extra != learner_v:
                unpacked_by_v[v_extra] = unpack_rich_obs(observe_batch(b, True, v_extra), v_extra)
        who = unpacked["who"]
        off = unpacked["offsets"]

        l_idx = [d for d in range(n) if int(who[d, 1]) == slot_learner_side[int(who[d, 0])]]
        o_idx = [d for d in range(n) if int(who[d, 1]) != slot_learner_side[int(who[d, 0])]]
        picks_all = np.zeros(n, dtype=np.int64)
        use_gpu_opp = bool(o_idx and opponent_kind == "snapshot" and opponent_model is not None and opp_tables is not None)
        gpu_obs_by_v: dict[int, dict[str, torch.Tensor]] = {}
        if l_idx:
            gpu_obs_by_v[learner_v] = _upload_tick_obs(unpacked_by_v[learner_v], device)
        if use_gpu_opp and opp_v not in gpu_obs_by_v:
            gpu_obs_by_v[opp_v] = _upload_tick_obs(unpacked_by_v[opp_v], device)

        if l_idx:
            l_arr = np.asarray(l_idx, dtype=np.int64)
            l_ref = (
                [refused_masks.get((int(who[d, 0]), int(who[d, 1]))) for d in l_arr]
                if refused_masks
                else None
            )
            lpicks, _, _, _ = _model_infer_subset(
                model,
                eval_tables,
                unpacked_by_v[learner_v],
                l_arr,
                l_ref,
                device,
                rng,
                greedy=greedy,
                temperature=temperature,
                need_stats=False,
                gpu_obs=gpu_obs_by_v[learner_v],
            )
            picks_all[l_arr] = lpicks

        if o_idx:
            o_arr = np.asarray(o_idx, dtype=np.int64)
            o_ref = (
                [refused_masks.get((int(who[d, 0]), int(who[d, 1]))) for d in o_arr]
                if refused_masks
                else None
            )
            if use_gpu_opp and opponent_model is not None and opp_tables is not None:
                opicks, _, _, _ = _model_infer_subset(
                    opponent_model,
                    opp_tables,
                    unpacked_by_v[opp_v],
                    o_arr,
                    o_ref,
                    device,
                    rng,
                    greedy=greedy,
                    temperature=temperature,
                    need_stats=False,
                    gpu_obs=gpu_obs_by_v[opp_v],
                )
            else:
                opicks = opp_policy.choose(unpacked_by_v[learner_v], o_arr, o_ref, rng, greedy=greedy)
            picks_all[o_arr] = opicks

        step_flags = np.frombuffer(b.step(picks_all.tolist()), dtype=np.uint8)
        for d in range(n):
            key = (int(who[d, 0]), int(who[d, 1]))
            if step_flags[d] & 1:
                s0, s1 = int(off[d]), int(off[d + 1])
                rmask = refused_masks.get(key)
                if rmask is None or len(rmask) != (s1 - s0):
                    rmask = np.zeros(s1 - s0, dtype=bool)
                rmask[int(picks_all[d])] = True
                refused_masks[key] = rmask
            else:
                refused_masks.pop(key, None)

        dones = np.frombuffer(b.dones(), dtype=np.uint8)
        done_envs = np.flatnonzero((dones != 0) & active_slots)
        if len(done_envs) > 0:
            to_reset: list[int] = []
            for env_i_np in done_envs:
                env_i = int(env_i_np)
                completed += 1
                turns_sum += int(b.turn(env_i))
                w_str = b.winner(env_i)
                w_side = 0 if w_str == "p1" else (1 if w_str == "p2" else None)
                if w_side is None:
                    draws += 1
                    wins += 0.5
                elif w_side == slot_learner_side[env_i]:
                    wins += 1.0
                refused_masks.pop((env_i, 0), None)
                refused_masks.pop((env_i, 1), None)

                if next_game < len(schedule):
                    slot_learner_side[env_i] = schedule[next_game][2]
                    to_reset.append(env_i)
                    next_game += 1
                else:
                    active_slots[env_i] = False

            if to_reset:
                start_g = next_game - len(to_reset)
                b.reset_many(
                    to_reset,
                    [schedule[start_g + j][0] for j in range(len(to_reset))],
                    [schedule[start_g + j][1] for j in range(len(to_reset))],
                    [schedule[start_g + j][3] for j in range(len(to_reset))],
                )

    lo, hi = wilson_interval(wins, completed)
    return {
        "games": completed,
        "win_rate": round(wins / max(1, completed), 4),
        "draw_rate": round(draws / max(1, completed), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "avg_turns": round(turns_sum / max(1, completed), 2),
    }


@torch.no_grad()
def evaluate_gimmick_usage(
    batch_cls: Any,
    dex: Any,
    model: PokeZeroNet,
    gimmick_teams: list[str],
    opp_teams: list[str],
    opponent_model: PokeZeroNet | None,
    n_env: int,
    seed: int,
    device: torch.device,
    *,
    focus_teams: list[str] | None = None,
    max_opp_teams: int = 12,
    temperature: float = 0.35,
    turn_limit: int = 120,
) -> dict[str, Any]:
    """Measure bring rate, legal-state deploy rate, and win rate on Trick Room / Baton Pass / focus teams."""
    g_teams = list(dict.fromkeys(gimmick_teams))
    opps = list(opp_teams[: max(1, int(max_opp_teams))])
    if not g_teams or not opps:
        return {}

    tr_maps = [_extract_move_holder_map(pk, "trickroom") for pk in g_teams]
    bp_maps = [_extract_move_holder_map(pk, "batonpass") for pk in g_teams]

    schedule: list[tuple[str, str, int, int, int]] = []
    pair_k = 0
    for gi, g_pk in enumerate(g_teams):
        for o_pk in opps:
            schedule.append((g_pk, o_pk, 0, gi, seed + 1000 + 2 * pair_k))
            schedule.append((o_pk, g_pk, 1, gi, seed + 1000 + 2 * pair_k + 1))
            pair_k += 1

    model.eval()
    eval_tables = model.compute_entity_tables()
    learner_v = model_obs_version(model)
    opp_m = opponent_model if opponent_model is not None else model
    opp_v = model_obs_version(opp_m)
    if opp_m is model:
        opp_tables = eval_tables
    else:
        opp_m.eval()
        opp_tables = opp_m.compute_entity_tables()

    greedy = float(temperature) <= 0.0
    temp_val = 1.0 if greedy else max(1e-4, float(temperature))
    rng = np.random.default_rng(seed)

    active_n = min(max(1, int(n_env)), len(schedule))
    b = batch_cls(dex, active_n)
    b.turn_limit = turn_limit

    next_game = active_n
    slot_sched_idx = list(range(active_n))
    slot_brought_order: list[list[int]] = [[] for _ in range(active_n)]
    active_slots = np.ones(active_n, dtype=bool)
    b.reset_many(
        list(range(active_n)),
        [schedule[i][0] for i in range(active_n)],
        [schedule[i][1] for i in range(active_n)],
        [schedule[i][4] for i in range(active_n)],
    )
    refused_masks: dict[tuple[int, int], np.ndarray] = {}

    total_g = len(schedule)
    tr_brought = [False] * total_g
    tr_can = [False] * total_g
    tr_used = [False] * total_g
    bp_brought = [False] * total_g
    bp_can = [False] * total_g
    bp_used = [False] * total_g
    game_scores = [0.5] * total_g
    game_turns = [0] * total_g

    while active_slots.any():
        raw_obs = observe_batch(b, True, learner_v)
        n = int(raw_obs["n"])
        if n == 0:
            break
        unpacked = unpack_rich_obs(raw_obs, learner_v)
        unpacked_opp = (
            unpacked
            if opp_v == learner_v
            else unpack_rich_obs(observe_batch(b, True, opp_v), opp_v)
        )
        who = unpacked["who"]
        off = unpacked["offsets"]
        action_meta = unpacked["action_meta"]

        l_idx = [d for d in range(n) if int(who[d, 1]) == schedule[slot_sched_idx[int(who[d, 0])]][2]]
        o_idx = [d for d in range(n) if int(who[d, 1]) != schedule[slot_sched_idx[int(who[d, 0])]][2]]

        for d in l_idx:
            if int(unpacked["preview"][d]) != 0:
                continue
            env_i = int(who[d, 0])
            side = int(who[d, 1])
            g_idx = slot_sched_idx[env_i]
            gi = schedule[g_idx][3]
            b_ord = slot_brought_order[env_i]
            if len(b_ord) != 3:
                continue
            tr_m = tr_maps[gi]
            bp_m = bp_maps[gi]
            if not tr_m and not bp_m:
                continue
            s0, s1 = int(off[d]), int(off[d + 1])
            rmask = refused_masks.get((env_i, side))
            for r in range(s0, s1):
                c_i = r - s0
                if rmask is not None and c_i < len(rmask) and rmask[c_i]:
                    continue
                if int(action_meta[r, 0]) == 1:
                    bslot = int(action_meta[r, 1])
                    mslot = int(action_meta[r, 3])
                    if 0 <= bslot < 3:
                        orig_slot = b_ord[bslot]
                        if mslot in tr_m.get(orig_slot, ()):
                            tr_can[g_idx] = True
                        if mslot in bp_m.get(orig_slot, ()):
                            bp_can[g_idx] = True

        picks_all = np.zeros(n, dtype=np.int64)
        gpu_obs_l = _upload_tick_obs(unpacked, device) if l_idx else None
        gpu_obs_o = (
            gpu_obs_l
            if (opp_v == learner_v and gpu_obs_l is not None)
            else (_upload_tick_obs(unpacked_opp, device) if o_idx else None)
        )

        if l_idx:
            l_arr = np.asarray(l_idx, dtype=np.int64)
            l_ref = (
                [refused_masks.get((int(who[d, 0]), int(who[d, 1]))) for d in l_arr]
                if refused_masks
                else None
            )
            lpicks, _, _, _ = _model_infer_subset(
                model,
                eval_tables,
                unpacked,
                l_arr,
                l_ref,
                device,
                rng,
                greedy=greedy,
                temperature=temp_val,
                need_stats=False,
                gpu_obs=gpu_obs_l,
            )
            picks_all[l_arr] = lpicks

        if o_idx:
            o_arr = np.asarray(o_idx, dtype=np.int64)
            o_ref = (
                [refused_masks.get((int(who[d, 0]), int(who[d, 1]))) for d in o_arr]
                if refused_masks
                else None
            )
            opicks, _, _, _ = _model_infer_subset(
                opp_m,
                opp_tables,
                unpacked_opp,
                o_arr,
                o_ref,
                device,
                rng,
                greedy=greedy,
                temperature=temp_val,
                need_stats=False,
                gpu_obs=gpu_obs_o,
            )
            picks_all[o_arr] = opicks

        step_flags = np.frombuffer(b.step(picks_all.tolist()), dtype=np.uint8)
        for d in range(n):
            env_i = int(who[d, 0])
            side = int(who[d, 1])
            key = (env_i, side)
            if step_flags[d] & 1:
                s0, s1 = int(off[d]), int(off[d + 1])
                rmask = refused_masks.get(key)
                if rmask is None or len(rmask) != (s1 - s0):
                    rmask = np.zeros(s1 - s0, dtype=bool)
                rmask[int(picks_all[d])] = True
                refused_masks[key] = rmask
                continue

            refused_masks.pop(key, None)
            g_idx = slot_sched_idx[env_i]
            if side != schedule[g_idx][2]:
                continue
            s0 = int(off[d])
            picked_row = s0 + int(picks_all[d])
            akind = int(action_meta[picked_row, 0])
            gi = schedule[g_idx][3]
            if akind == 4:
                b_ord = sorted(
                    {
                        int(action_meta[picked_row, 1]),
                        int(action_meta[picked_row, 2]),
                        int(action_meta[picked_row, 3]),
                    }
                )
                slot_brought_order[env_i] = b_ord
                if any(os_i in tr_maps[gi] for os_i in b_ord):
                    tr_brought[g_idx] = True
                if any(os_i in bp_maps[gi] for os_i in b_ord):
                    bp_brought[g_idx] = True
            elif akind == 1 and len(slot_brought_order[env_i]) == 3:
                bslot = int(action_meta[picked_row, 1])
                mslot = int(action_meta[picked_row, 3])
                if 0 <= bslot < 3:
                    orig_slot = slot_brought_order[env_i][bslot]
                    if mslot in tr_maps[gi].get(orig_slot, ()):
                        tr_used[g_idx] = True
                    if mslot in bp_maps[gi].get(orig_slot, ()):
                        bp_used[g_idx] = True

        dones = np.frombuffer(b.dones(), dtype=np.uint8)
        done_envs = np.flatnonzero((dones != 0) & active_slots)
        if len(done_envs) > 0:
            to_reset: list[int] = []
            for env_i_np in done_envs:
                env_i = int(env_i_np)
                g_idx = slot_sched_idx[env_i]
                game_turns[g_idx] = int(b.turn(env_i))
                w_str = b.winner(env_i)
                w_side = 0 if w_str == "p1" else (1 if w_str == "p2" else None)
                if w_side is None:
                    game_scores[g_idx] = 0.5
                elif w_side == schedule[g_idx][2]:
                    game_scores[g_idx] = 1.0
                else:
                    game_scores[g_idx] = 0.0

                refused_masks.pop((env_i, 0), None)
                refused_masks.pop((env_i, 1), None)
                slot_brought_order[env_i] = []

                if next_game < total_g:
                    slot_sched_idx[env_i] = next_game
                    to_reset.append(env_i)
                    next_game += 1
                else:
                    active_slots[env_i] = False

            if to_reset:
                b.reset_many(
                    to_reset,
                    [schedule[slot_sched_idx[ei]][0] for ei in to_reset],
                    [schedule[slot_sched_idx[ei]][1] for ei in to_reset],
                    [schedule[slot_sched_idx[ei]][4] for ei in to_reset],
                )

    focus_set = set(focus_teams) if focus_teams else set(g_teams)
    f_indices = [idx for idx, (_, _, _, gi, _) in enumerate(schedule) if g_teams[gi] in focus_set]
    tr_indices = [idx for idx, (_, _, _, gi, _) in enumerate(schedule) if bool(tr_maps[gi])]
    bp_indices = [idx for idx, (_, _, _, gi, _) in enumerate(schedule) if bool(bp_maps[gi])]

    out: dict[str, Any] = {}
    if f_indices:
        fn = len(f_indices)
        out["focus_all"] = {
            "teams": len({schedule[i][3] for i in f_indices}),
            "games": fn,
            "win_rate": round(sum(game_scores[i] for i in f_indices) / fn, 4),
            "avg_turns": round(sum(game_turns[i] for i in f_indices) / fn, 2),
        }

    def _summarize_move(
        indices: list[int], brought: list[bool], can_u: list[bool], used: list[bool]
    ) -> dict[str, Any]:
        gn = len(indices)
        n_br = sum(1 for i in indices if brought[i])
        n_can = sum(1 for i in indices if can_u[i])
        n_used = sum(1 for i in indices if used[i])
        return {
            "teams": len({schedule[i][3] for i in indices}),
            "games": gn,
            "win_rate": round(sum(game_scores[i] for i in indices) / gn, 4),
            "holder_brought": n_br,
            "can_use_games": n_can,
            "used_games": n_used,
            "bring_rate": round(n_br / gn, 4),
            "deploy_rate": round(n_used / max(1, n_can), 4),
            "avg_turns": round(sum(game_turns[i] for i in indices) / gn, 2),
        }

    if tr_indices:
        out["trickroom"] = _summarize_move(tr_indices, tr_brought, tr_can, tr_used)
    if bp_indices:
        out["batonpass"] = _summarize_move(bp_indices, bp_brought, bp_can, bp_used)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Poke-Zero on Champions Singles via parallel self-play PPO.")
    p.add_argument("--format-json", required=True, help="Path to gen9championsbssregmc.json")
    p.add_argument("--embeddings", required=True, help="Path to pokezero-embeddings-*.npz")
    p.add_argument("--train-pool", required=True, help="Path to singles_pool_train.txt")
    p.add_argument("--val-pool", required=True, help="Path to singles_pool_val.txt")
    p.add_argument("--save-dir", default="checkpoints/pokezero", help="Directory for checkpoints & metrics")
    p.add_argument("--resume", default="", help="Optional .pt checkpoint to resume from")
    p.add_argument("--init-weights", default="", help="Optional .pt checkpoint to initialize weights at update 1")

    # Architecture
    p.add_argument("--species-dim", type=int, default=48)
    p.add_argument("--move-dim", type=int, default=48)
    p.add_argument("--ability-dim", type=int, default=32)
    p.add_argument("--item-dim", type=int, default=32)
    p.add_argument("--token-dim", type=int, default=128)
    p.add_argument("--ffn-dim", type=int, default=0, help="Defaults to 2 * token_dim when <= 0")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--policy-dim", type=int, default=128)
    p.add_argument("--num-attn-layers", type=int, default=3)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument(
        "--id-dropout",
        type=float,
        default=None,
        help="Optional EntityTable id_residual dropout override (default: 0.25 new / keep ckpt)",
    )
    p.add_argument(
        "--hidden-dropout",
        type=float,
        default=None,
        help="Optional Transformer/trunk dropout override (0.0 recommended for PPO)",
    )
    p.add_argument(
        "--text-dropout",
        type=float,
        default=None,
        help="Optional E5 text embedding dropout override (0.0 recommended for PPO)",
    )

    # Self-play & PPO
    p.add_argument("--n-env", type=int, default=128)
    p.add_argument("--persistent-envs", action=argparse.BooleanOptionalAction, default=True,
                   help="Keep parallel battle envs running across updates without drain stalls")
    p.add_argument("--steps-per-update", type=int, default=8192)
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--warmup-updates", type=int, default=3)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--value-clip", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--value-z-blend", type=float, default=0.5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--aux-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ent-coef-end", type=float, default=0.005)
    p.add_argument("--id-l2-coef", type=float, default=1e-3)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--turn-limit", type=int, default=120)

    # Opponent mix & league self-play
    p.add_argument("--mirror-ratio", type=float, default=0.50)
    p.add_argument("--pfsp-ratio", type=float, default=0.35)
    p.add_argument("--heuristic-ratio", type=float, default=0.15)
    p.add_argument("--heuristic-eps", type=float, default=0.10)
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument("--pool-size", type=int, default=12)
    p.add_argument("--seed-pool-dir", action="append", default=[], help="Checkpoint dir(s) to seed PFSP pool")
    p.add_argument("--pfsp-active-k", type=int, default=4, help="Max simultaneous PFSP opponents per rollout")
    p.add_argument("--pfsp-temp", type=float, default=0.7, help="Sharper temperature for half of PFSP envs")
    p.add_argument("--same-team-ratio", type=float, default=0.15, help="Fraction of rollouts using identical (T, T) teams")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA decay for policy averaging (e.g. 0.98)")

    # Belief head and Gen 2 options
    p.add_argument("--belief-head", action="store_true", help="Enable Opponent Belief auxiliary head predicting hidden moves/item/ability")
    p.add_argument("--belief-coef", type=float, default=0.15, help="Loss weight for Opponent Belief auxiliary head")
    p.add_argument("--gen2", action="store_true", help="Enable Gen 2 architecture & obs_version=2 defaults")
    p.add_argument("--obs-version", type=int, default=None, choices=[1, 2], help="Observation schema version (1 or 2)")
    p.add_argument("--separate-preview-head", action=argparse.BooleanOptionalAction, default=None, help="Use dedicated permutation-invariant Team Preview head")
    p.add_argument("--belief-mlp-layers", type=int, default=None, choices=[1, 2], help="Belief head MLP depth (1 or 2)")
    p.add_argument("--belief-label-smoothing", type=float, default=None, help="Label smoothing epsilon for Opponent Belief head")
    p.add_argument("--pp-aware-move-pool", action=argparse.BooleanOptionalAction, default=None, help="Weight move pooling by remaining PP and usability")
    p.add_argument("--focus-pastes", default="", help="Optional Showdown paste or packed team file/dir for learner-side focus training (e.g. my_singles_pastes.txt)")
    p.add_argument("--focus-team-ratio", type=float, default=0.0, help="Fraction of rollout games where learner pilots a team from --focus-pastes (or TR/Baton teams in --train-pool) vs normal meta opponents")
    p.add_argument("--gimmick-eval-opps", type=int, default=12, help="Fixed val-pool opponents per gimmick/focus team during eval_gimmick diagnostics")

    # Eval & misc
    p.add_argument("--anchor-checkpoint", default="", help="Optional fixed opponent .pt for self-play progress eval")
    p.add_argument("--skip-baseline-eval", action="store_true", help="Skip Random & CalcHeuristic evals during pure self-play")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=5, help="Save latest.pt & ema_latest.pt every N updates (and on final update)")
    p.add_argument("--eval-games", type=int, default=200)
    p.add_argument("--eval-temp", type=float, default=0.0, help="Optional stochastic eval temperature")
    p.add_argument("--eval-init", action="store_true", help="Also run update=0 baseline evaluation before training")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    return p.parse_args()


@torch.no_grad()
def _update_ema(ema_model: PokeZeroNet, model: PokeZeroNet, decay: float) -> None:
    """Smoothly update ``ema_model`` weights toward ``model``."""
    one_minus = 1.0 - float(decay)
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        if ep.is_floating_point():
            ep.lerp_(p.detach(), one_minus)
        else:
            ep.copy_(p.detach())
    for eb, b in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(b.detach())


def _load_teams(path: str | Path) -> list[str]:
    teams = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not teams:
        raise ValueError(f"Team pool {path} is empty")
    return teams


def _validate_loaded_obs_version(
    model: PokeZeroNet,
    *,
    gen2: bool,
    obs_version: int | None,
    source: str,
) -> None:
    """Verify loaded checkpoint obs_version matches explicit --gen2 / --obs-version flags."""
    if gen2 and obs_version is not None and int(obs_version) != 2:
        raise ValueError(f"--gen2 conflicts with --obs-version={obs_version}")
    expected = int(obs_version) if obs_version is not None else (2 if gen2 else None)
    actual = int(getattr(model.config, "obs_version", 1))
    if expected is not None and actual != expected:
        raise ValueError(
            f"Loaded checkpoint {source} has obs_version={actual}, "
            f"expected obs_version={expected} (from --gen2/--obs-version)"
        )


def _select_eval_score(
    eval_out: dict[str, Any],
    *,
    anchor_greedy_key: str,
    anchor_temp_key: str,
    heur_greedy_key: str,
    heur_temp_key: str | None = None,
) -> float | None:
    """Compute a lower-variance checkpoint selection score by averaging greedy + stochastic evals."""
    anchor_vals: list[float] = []
    for k in (anchor_greedy_key, anchor_temp_key):
        entry = eval_out.get(k)
        if isinstance(entry, dict) and "win_rate" in entry:
            anchor_vals.append(float(entry["win_rate"]))
    if anchor_vals:
        return sum(anchor_vals) / len(anchor_vals)

    heur_vals: list[float] = []
    for k in (heur_greedy_key, heur_temp_key):
        if k is None:
            continue
        entry = eval_out.get(k)
        if isinstance(entry, dict) and "win_rate" in entry:
            heur_vals.append(float(entry["win_rate"]))
    if heur_vals:
        return sum(heur_vals) / len(heur_vals)
    return None


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    tf32_enabled = _configure_cuda_perf(device)

    import ninjask

    dex = ninjask.Dex.load(args.format_json)
    train_teams = _load_teams(args.train_pool)
    val_teams = _load_teams(args.val_pool)

    if args.gen2 and args.obs_version is not None and int(args.obs_version) != 2:
        raise ValueError(f"--gen2 conflicts with --obs-version={args.obs_version}")
    obs_version = args.obs_version if args.obs_version is not None else (2 if args.gen2 else 1)
    sep_preview = (
        bool(args.separate_preview_head)
        if args.separate_preview_head is not None
        else bool(args.gen2)
    )
    belief_layers = (
        int(args.belief_mlp_layers)
        if args.belief_mlp_layers is not None
        else (2 if args.gen2 else 1)
    )
    belief_ls = (
        float(args.belief_label_smoothing)
        if args.belief_label_smoothing is not None
        else (0.05 if args.gen2 else 0.0)
    )
    pp_pool = (
        bool(args.pp_aware_move_pool)
        if args.pp_aware_move_pool is not None
        else bool(args.gen2)
    )
    use_belief = bool(args.belief_head or args.gen2 or args.belief_mlp_layers is not None)

    cfg = PokeZeroConfig(
        species_dim=args.species_dim,
        move_dim=args.move_dim,
        ability_dim=args.ability_dim,
        item_dim=args.item_dim,
        token_dim=args.token_dim,
        ffn_dim=(args.ffn_dim if args.ffn_dim > 0 else 2 * args.token_dim),
        num_heads=args.num_heads,
        num_attn_layers=args.num_attn_layers,
        hidden_dim=args.hidden_dim,
        policy_dim=args.policy_dim,
        text_dropout=(0.10 if args.text_dropout is None else args.text_dropout),
        id_dropout=(0.25 if args.id_dropout is None else args.id_dropout),
        hidden_dropout=(0.10 if args.hidden_dropout is None else args.hidden_dropout),
        use_belief_head=use_belief,
        obs_version=int(obs_version),
        separate_preview_head=sep_preview,
        belief_mlp_layers=belief_layers,
        belief_label_smoothing=belief_ls,
        pp_aware_move_pool=pp_pool,
    )

    start_update = 1
    best_metric = -1.0
    best_ema_metric = -1.0
    resume_payload: dict[str, Any] | None = None
    if args.resume and Path(args.resume).exists():
        model, resume_payload = load_checkpoint(args.resume, map_location=device, npz_path=args.embeddings)
        _validate_loaded_obs_version(
            model,
            gen2=bool(args.gen2),
            obs_version=args.obs_version,
            source=f"--resume {args.resume}",
        )
        model.to(device)
        extra = resume_payload.get("extra") or {}
        start_update = int(extra.get("update", 0)) + 1
        best_metric = float(extra.get("best_metric", extra.get("best_heur_wr", -1.0)))
        best_ema_metric = float(extra.get("best_ema_metric", -1.0))
        print(
            f"Resumed checkpoint {args.resume} at update={start_update}, "
            f"best_metric={best_metric}, best_ema_metric={best_ema_metric}"
        )
    elif args.init_weights and Path(args.init_weights).exists():
        model, _ = load_checkpoint(args.init_weights, map_location=device, npz_path=args.embeddings)
        _validate_loaded_obs_version(
            model,
            gen2=bool(args.gen2),
            obs_version=args.obs_version,
            source=f"--init-weights {args.init_weights}",
        )
        model.to(device)
        print(f"Initialized fresh training from weights in {args.init_weights}")
    else:
        model = PokeZeroNet.from_npz(args.embeddings, config=cfg).to(device)

    ema_model: PokeZeroNet | None = None
    if args.ema_decay > 0.0:
        ema_path = Path(args.resume).with_name("ema_latest.pt") if args.resume else None
        if ema_path is not None and ema_path.exists():
            ema_model, _ = load_checkpoint(ema_path, map_location=device, npz_path=args.embeddings)
            _validate_loaded_obs_version(
                ema_model,
                gen2=bool(args.gen2),
                obs_version=args.obs_version,
                source=f"EMA resume {ema_path}",
            )
            ema_model.to(device)
            print(f"Resumed EMA checkpoint {ema_path}")
        else:
            ema_model = PokeZeroNet.from_npz(args.embeddings, config=model.config).to(device)
            ema_model.load_state_dict(model.state_dict(), strict=True)

    if any(x is not None for x in (args.hidden_dropout, args.text_dropout, args.id_dropout)):
        model.set_dropout(
            hidden_dropout=args.hidden_dropout,
            text_dropout=args.text_dropout,
            id_dropout=args.id_dropout,
        )
        if ema_model is not None:
            ema_model.set_dropout(
                hidden_dropout=args.hidden_dropout,
                text_dropout=args.text_dropout,
                id_dropout=args.id_dropout,
            )

    anchor_model: PokeZeroNet | None = None
    if args.anchor_checkpoint and Path(args.anchor_checkpoint).exists():
        anchor_model, _ = load_checkpoint(args.anchor_checkpoint, map_location=device, npz_path=args.embeddings)
        anchor_model.to(device)
        print(f"Loaded fixed anchor opponent: {args.anchor_checkpoint}")

    n_pfsp_slots = max(1, args.pfsp_active_k) if args.pfsp_ratio > 0.0 else 0
    optimizer, fused_opt = _make_adamw(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, device=device
    )
    if resume_payload is not None and "optimizer_state_dict" in resume_payload:
        try:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        except (RuntimeError, ValueError) as exc:
            if fused_opt:
                print(
                    f"Notice: fused AdamW resume failed ({exc}); falling back to standard AdamW."
                )
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=args.lr, weight_decay=args.weight_decay
                )
                fused_opt = False
                optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            else:
                raise

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"PokeZeroNet initialized on {device}: obs_v={model.config.obs_version}, "
        f"gen2=(pv={model.config.separate_preview_head}, b_layers={model.config.belief_mlp_layers}, "
        f"b_ls={model.config.belief_label_smoothing}, pp_pool={model.config.pp_aware_move_pool}), "
        f"params={n_params:,}, "
        f"train_teams={len(train_teams)}, val_teams={len(val_teams)}, "
        f"persistent_envs={args.persistent_envs}, "
        f"drop=(hid={model.config.hidden_dropout}, txt={model.config.text_dropout}, id={model.config.id_dropout}), "
        f"tf32={tf32_enabled}, fused_adamw={fused_opt}"
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "metrics.jsonl"

    opp_pool = OpponentPool(max_size=args.pool_size)
    anchor_resolved = (
        str(Path(args.anchor_checkpoint).resolve())
        if args.anchor_checkpoint and Path(args.anchor_checkpoint).exists()
        else ""
    )
    seeded_n = 0
    anchor_already_pinned = False
    for sdir in args.seed_pool_dir:
        sp = Path(sdir)
        if sp.exists():
            if anchor_resolved and (sp / "best.pt").exists() and str((sp / "best.pt").resolve()) == anchor_resolved:
                anchor_already_pinned = True
            if anchor_resolved and (sp / "ema_best.pt").exists() and str((sp / "ema_best.pt").resolve()) == anchor_resolved:
                anchor_already_pinned = True
            seeded_n += opp_pool.load_from_dir(
                sp, max_load=max(4, args.pool_size // 3), pin_best=True
            )
    if resume_payload is not None:
        seeded_n += opp_pool.load_from_dir(
            save_dir, max_load=max(4, args.pool_size // 2), pin_best=False
        )
    if anchor_model is not None and not anchor_already_pinned:
        opp_pool.add_snapshot(0, anchor_model, pinned=True, label="anchor")
    if len(opp_pool) == 0 or start_update == 1:
        opp_pool.add_snapshot(max(0, start_update - 1), model, pinned=False, label="init")
    print(f"PFSP OpponentPool ready: size={len(opp_pool)} (seeded={seeded_n}, max={args.pool_size}, active_k={n_pfsp_slots})")

    format_data: dict[str, Any] | None = None
    if (
        args.belief_head
        or model.config.use_belief_head
        or args.focus_team_ratio > 0.0
        or bool(args.focus_pastes)
    ):
        format_data = load_format_json(args.format_json)
    target_encoder = (
        TeamTargetEncoder(format_data)
        if (model.config.use_belief_head and format_data is not None)
        else None
    )
    active_belief_coef = float(args.belief_coef) if model.config.use_belief_head else 0.0
    if model.config.use_belief_head:
        print(f"Opponent Belief Head enabled (belief_coef={active_belief_coef})")

    rollout_batch = ninjask.Batch(dex, args.n_env)
    rollout_batch.turn_limit = args.turn_limit
    rng = np.random.default_rng(args.seed)
    seed_counter = args.seed * 10000
    runner = PersistentRolloutRunner(
        batch=rollout_batch,
        n_env=args.n_env,
        teams=train_teams,
        device=device,
        rng=rng,
        seed_counter=seed_counter,
        npz_path=args.embeddings,
        target_encoder=target_encoder,
    )

    focus_teams: list[str] = []
    gimmick_eval_teams: list[str] = []
    if args.focus_team_ratio > 0.0 or bool(args.focus_pastes):
        focus_teams = _load_focus_teams(args.focus_pastes, train_teams, format_data, dex)
        if focus_teams and args.focus_team_ratio > 0.0:
            runner.set_focus_teams(focus_teams, args.focus_team_ratio)
        gimmick_eval_teams = list(
            dict.fromkeys(
                focus_teams
                + [
                    pk
                    for pk in train_teams
                    if _extract_move_holder_map(pk, "trickroom")
                    or _extract_move_holder_map(pk, "batonpass")
                ]
            )
        )
        n_focus_tr = sum(1 for pk in focus_teams if _extract_move_holder_map(pk, "trickroom"))
        n_focus_bp = sum(1 for pk in focus_teams if _extract_move_holder_map(pk, "batonpass"))
        print(
            f"Focus/Gimmick Pool ready: focus_teams={len(focus_teams)} "
            f"(tr={n_focus_tr}, bp={n_focus_bp}), ratio={args.focus_team_ratio:.3f}, "
            f"gimmick_eval_teams={len(gimmick_eval_teams)}"
        )

    def _run_eval_suite(seed_base: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if not args.skip_baseline_eval:
            out["eval_random"] = evaluate_agent(
                ninjask.Batch,
                dex,
                model,
                val_teams,
                "random",
                None,
                args.eval_games,
                args.n_env,
                seed=seed_base,
                device=device,
                greedy=True,
                turn_limit=args.turn_limit,
            )
            out["eval_heuristic"] = evaluate_agent(
                ninjask.Batch,
                dex,
                model,
                val_teams,
                "heuristic",
                None,
                args.eval_games,
                args.n_env,
                seed=seed_base + 20000,
                device=device,
                greedy=True,
                turn_limit=args.turn_limit,
            )
            if args.eval_temp > 0.0:
                out["eval_heuristic_t"] = evaluate_agent(
                    ninjask.Batch,
                    dex,
                    model,
                    val_teams,
                    "heuristic",
                    None,
                    args.eval_games,
                    args.n_env,
                    seed=seed_base + 40000,
                    device=device,
                    greedy=False,
                    turn_limit=args.turn_limit,
                    temperature=args.eval_temp,
                )
        if anchor_model is not None:
            out["eval_anchor"] = evaluate_agent(
                ninjask.Batch,
                dex,
                model,
                val_teams,
                "snapshot",
                anchor_model,
                args.eval_games,
                args.n_env,
                seed=seed_base + 60000,
                device=device,
                greedy=True,
                turn_limit=args.turn_limit,
            )
            if args.eval_temp > 0.0:
                out["eval_anchor_t"] = evaluate_agent(
                    ninjask.Batch,
                    dex,
                    model,
                    val_teams,
                    "snapshot",
                    anchor_model,
                    args.eval_games,
                    args.n_env,
                    seed=seed_base + 80000,
                    device=device,
                    greedy=False,
                    turn_limit=args.turn_limit,
                    temperature=args.eval_temp,
                )
            if ema_model is not None:
                out["eval_ema_anchor"] = evaluate_agent(
                    ninjask.Batch,
                    dex,
                    ema_model,
                    val_teams,
                    "snapshot",
                    anchor_model,
                    args.eval_games,
                    args.n_env,
                    seed=seed_base + 100000,
                    device=device,
                    greedy=True,
                    turn_limit=args.turn_limit,
                )
                if args.eval_temp > 0.0:
                    out["eval_ema_anchor_t"] = evaluate_agent(
                        ninjask.Batch,
                        dex,
                        ema_model,
                        val_teams,
                        "snapshot",
                        anchor_model,
                        args.eval_games,
                        args.n_env,
                        seed=seed_base + 120000,
                        device=device,
                        greedy=False,
                        turn_limit=args.turn_limit,
                        temperature=args.eval_temp,
                    )
        elif ema_model is not None and not args.skip_baseline_eval:
            out["eval_ema_heuristic"] = evaluate_agent(
                ninjask.Batch,
                dex,
                ema_model,
                val_teams,
                "heuristic",
                None,
                args.eval_games,
                args.n_env,
                seed=seed_base + 140000,
                device=device,
                greedy=(args.eval_temp <= 0.0),
                turn_limit=args.turn_limit,
                temperature=(args.eval_temp if args.eval_temp > 0.0 else 1.0),
            )
        if gimmick_eval_teams:
            eval_m = ema_model if ema_model is not None else model
            opp_m = anchor_model if anchor_model is not None else eval_m
            g_res = evaluate_gimmick_usage(
                ninjask.Batch,
                dex,
                eval_m,
                gimmick_eval_teams,
                val_teams,
                opp_m,
                n_env=args.n_env,
                seed=seed_base + 160000,
                device=device,
                focus_teams=focus_teams,
                max_opp_teams=args.gimmick_eval_opps,
                temperature=(args.eval_temp if args.eval_temp > 0.0 else 0.35),
                turn_limit=args.turn_limit,
            )
            if g_res:
                out["eval_gimmick"] = g_res
        return out

    if args.eval_init and start_update == 1:
        ev0 = _run_eval_suite(args.seed + 50000)
        if ev0:
            rec0: dict[str, Any] = {"update": 0, **ev0}
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec0) + "\n")
            print(json.dumps(rec0), flush=True)

    for update in range(start_update, args.updates + 1):
        lr_now, ent_now = compute_schedule(
            update=update,
            total_updates=args.updates,
            lr_max=args.lr,
            lr_min=args.lr_min,
            warmup_updates=args.warmup_updates,
            ent_start=args.ent_coef,
            ent_end=args.ent_coef_end,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        t0 = time.perf_counter()
        buf, r_stats = runner.collect(
            model=model,
            opp_pool=opp_pool,
            steps_target=args.steps_per_update,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            value_z_blend=args.value_z_blend,
            mirror_ratio=args.mirror_ratio,
            pfsp_ratio=args.pfsp_ratio,
            heuristic_ratio=args.heuristic_ratio,
            heuristic_eps=args.heuristic_eps,
            pfsp_active_k=n_pfsp_slots,
            pfsp_temp=args.pfsp_temp,
            same_team_ratio=args.same_team_ratio,
            drain=not args.persistent_envs,
        )
        seed_counter = runner.seed_counter
        t_roll = time.perf_counter() - t0

        t1 = time.perf_counter()
        t_stats = ppo_update(
            model=model,
            optimizer=optimizer,
            buf=buf,
            ppo_epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            clip_eps=args.clip_eps,
            value_coef=args.value_coef,
            aux_coef=args.aux_coef,
            ent_coef=ent_now,
            id_l2_coef=args.id_l2_coef,
            max_grad_norm=args.max_grad_norm,
            rng=rng,
            device=device,
            target_kl=args.target_kl,
            value_clip=args.value_clip,
            belief_coef=active_belief_coef,
        )
        if ema_model is not None:
            _update_ema(ema_model, model, args.ema_decay)
        t_opt = time.perf_counter() - t1

        rec: dict[str, Any] = {
            "update": update,
            "lr": round(lr_now, 7),
            "ent_coef": round(ent_now, 5),
            "rollout_s": round(t_roll, 2),
            "opt_s": round(t_opt, 2),
            "steps_per_s": round(buf.size / max(1e-6, t_roll), 1),
            **r_stats,
            **t_stats,
        }

        if update % args.snapshot_every == 0:
            opp_pool.add_snapshot(update, model)
            save_checkpoint(
                save_dir / f"snap_{update:04d}.pt",
                model,
                optimizer=None,
                extra={"update": update, "best_metric": best_metric, "best_heur_wr": best_metric},
            )

        if update % args.eval_every == 0 or update == args.updates:
            eval_out = _run_eval_suite(args.seed + 50000)
            rec.update(eval_out)

            live_score = _select_eval_score(
                eval_out,
                anchor_greedy_key="eval_anchor",
                anchor_temp_key="eval_anchor_t",
                heur_greedy_key="eval_heuristic",
                heur_temp_key="eval_heuristic_t",
            )
            if live_score is not None:
                rec["live_eval_score"] = round(live_score, 4)
            if live_score is not None and live_score >= best_metric:
                best_metric = live_score
                save_checkpoint(
                    save_dir / "best.pt",
                    model,
                    optimizer=optimizer,
                    extra={"update": update, "best_metric": best_metric, "best_heur_wr": best_metric, **eval_out},
                )

            if ema_model is not None:
                ema_score = _select_eval_score(
                    eval_out,
                    anchor_greedy_key="eval_ema_anchor",
                    anchor_temp_key="eval_ema_anchor_t",
                    heur_greedy_key="eval_ema_heuristic",
                )
                if ema_score is not None:
                    rec["ema_eval_score"] = round(ema_score, 4)
                if ema_score is not None and ema_score >= best_ema_metric:
                    best_ema_metric = ema_score
                    save_checkpoint(
                        save_dir / "ema_best.pt",
                        ema_model,
                        optimizer=None,
                        extra={"update": update, "best_ema_metric": best_ema_metric, **eval_out},
                    )

        if update % max(1, int(args.save_every)) == 0 or update == args.updates:
            save_checkpoint(
                save_dir / "latest.pt",
                model,
                optimizer=optimizer,
                extra={
                    "update": update,
                    "best_metric": best_metric,
                    "best_heur_wr": best_metric,
                    "best_ema_metric": best_ema_metric,
                },
            )
            if ema_model is not None:
                save_checkpoint(
                    save_dir / "ema_latest.pt",
                    ema_model,
                    optimizer=None,
                    extra={"update": update, "best_ema_metric": best_ema_metric},
                )
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

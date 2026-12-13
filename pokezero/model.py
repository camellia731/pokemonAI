"""Poke-Zero Entity Transformer architecture adapted from Card-Zero for Champions Singles."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pokezero.catalog import (
    SPECIAL_COUNTS,
    UNIVERSAL_SPECIES_COLS,
    UNIVERSAL_MOVE_COLS,
)

NUM_MON_SLOTS = 12
MON_ID_FIELDS = 7
MON_ID_FIELDS_V2 = 8
RICH_MON_DIM = 72
RICH_MON_DIM_V2 = 79
RICH_GLOBAL_DIM = 53
RICH_GLOBAL_DIM_V2 = 54
ACTION_META_DIM = 5
ACTION_CALC_DIM = 20
ACTION_CALC_DIM_V2 = 30
ACTION_KIND_COUNT = 5
AUX_DIM = 4
LAYER_NORM_EPS = 1e-5


def obs_dims(obs_version: int) -> tuple[int, int, int, int]:
    """Return ``(mon_id_fields, rich_mon_dim, rich_global_dim, action_calc_dim)`` for ``obs_version``."""
    v = int(obs_version)
    if v == 1:
        return (MON_ID_FIELDS, RICH_MON_DIM, RICH_GLOBAL_DIM, ACTION_CALC_DIM)
    if v == 2:
        return (MON_ID_FIELDS_V2, RICH_MON_DIM_V2, RICH_GLOBAL_DIM_V2, ACTION_CALC_DIM_V2)
    raise ValueError(f"Unsupported obs_version={obs_version!r}; expected 1 or 2")


def model_obs_version(model: Any) -> int:
    """Return the observation schema version expected by ``model`` (defaults to 1)."""
    if model is not None and hasattr(model, "config") and hasattr(model.config, "obs_version"):
        return int(model.config.obs_version)
    return 1


_OBSERVE_LEGACY_FALLBACK: set[tuple[type, bool]] = set()


def observe_batch(
    batch: Any,
    include_calc: bool = True,
    obs_version: int = 1,
    include_legacy: bool = False,
) -> dict[str, Any]:
    """Call ``batch.observe_rich`` or ``batch.observe_rich_v2`` for ``obs_version``."""
    v = int(obs_version)
    if v not in (1, 2):
        raise ValueError(f"Unsupported obs_version={obs_version!r}; expected 1 or 2")
    fn = batch.observe_rich if v == 1 else batch.observe_rich_v2
    b_cls = type(batch)
    if not include_legacy and (b_cls, v == 2) not in _OBSERVE_LEGACY_FALLBACK:
        try:
            return fn(include_calc, False)
        except TypeError:
            _OBSERVE_LEGACY_FALLBACK.add((b_cls, v == 2))
    return fn(include_calc)


def unpack_rich_obs(obs: dict[str, Any], obs_version: int = 1) -> dict[str, Any]:
    """Unpack ``Batch.observe_rich`` / ``Batch.observe_rich_v2`` raw byte buffers."""
    id_fields, mon_dim, glob_dim, calc_dim = obs_dims(obs_version)
    n = int(obs["n"])
    off = np.frombuffer(obs["offsets"], dtype=np.uint32)
    rows = int(off[-1]) if n > 0 else 0
    return {
        "n": n,
        "obs_version": int(obs_version),
        "who": np.frombuffer(obs["who"], dtype=np.uint32).reshape(n, 2),
        "preview": np.frombuffer(obs["preview"], dtype=np.uint8),
        "ids": np.frombuffer(obs["ids"], dtype=np.int16).reshape(n, NUM_MON_SLOTS, id_fields),
        "mon_feat": np.frombuffer(obs["mon_feat"], dtype=np.float32).reshape(n, NUM_MON_SLOTS, mon_dim),
        "global_feat": np.frombuffer(obs["global_feat"], dtype=np.float32).reshape(n, glob_dim),
        "action_meta": np.frombuffer(obs["action_meta"], dtype=np.int8).reshape(rows, ACTION_META_DIM),
        "action_calc": np.frombuffer(obs["action_calc"], dtype=np.float32).reshape(rows, calc_dim),
        "offsets": off,
    }


def encode_tracker_state(
    tracker: Any,
    is_preview: bool,
    is_force_switch: bool,
    obs_version: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode copied ``(ids, mon_feat, global_feat)`` from ``tracker`` for ``obs_version``."""
    v = int(obs_version)
    id_fields, mon_dim, glob_dim, _ = obs_dims(v)
    if v == 2:
        ids_b = tracker.encode_ids_v2()
        mon_b, glob_b = tracker.encode_rich_v2(is_preview, is_force_switch)
    else:
        ids_b = tracker.encode_ids()
        mon_b, glob_b = tracker.encode_rich(is_preview, is_force_switch)
    return (
        np.array(np.frombuffer(ids_b, dtype=np.int16).reshape(NUM_MON_SLOTS, id_fields), copy=True),
        np.array(np.frombuffer(mon_b, dtype=np.float32).reshape(NUM_MON_SLOTS, mon_dim), copy=True),
        np.array(np.frombuffer(glob_b, dtype=np.float32).reshape(glob_dim), copy=True),
    )


def encode_tracker_battle_obs(
    tracker: Any,
    battle: Any,
    is_preview: bool,
    is_force_switch: bool,
    obs_version: int = 1,
    include_calc: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode copied state and ``battle`` legal-action tensors for ``obs_version``."""
    v = int(obs_version)
    _, _, _, calc_dim = obs_dims(v)
    ids, mon_feat, global_feat = encode_tracker_state(tracker, is_preview, is_force_switch, v)
    if v == 2:
        _, meta_b, calc_b = tracker.encode_battle_actions_v2(battle, include_calc=include_calc)
    else:
        _, meta_b, calc_b = tracker.encode_battle_actions(battle, include_calc=include_calc)
    k = len(meta_b) // ACTION_META_DIM
    action_meta = np.array(np.frombuffer(meta_b, dtype=np.int8).reshape(k, ACTION_META_DIM), copy=True)
    action_calc = np.array(np.frombuffer(calc_b, dtype=np.float32).reshape(k, calc_dim), copy=True)
    return ids, mon_feat, global_feat, action_meta, action_calc


def encode_tracker_observed_obs(
    tracker: Any,
    choices: list[tuple[str, list[int], bool]],
    is_preview: bool,
    is_force_switch: bool,
    obs_version: int = 1,
    include_calc: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode copied state and observed-choice action tensors for ``obs_version``."""
    v = int(obs_version)
    _, _, _, calc_dim = obs_dims(v)
    ids, mon_feat, global_feat = encode_tracker_state(tracker, is_preview, is_force_switch, v)
    if v == 2:
        meta_b, calc_b = tracker.encode_observed_actions_v2(choices, include_calc=include_calc)
    else:
        meta_b, calc_b = tracker.encode_observed_actions(choices, include_calc=include_calc)
    k = len(meta_b) // ACTION_META_DIM
    action_meta = np.array(np.frombuffer(meta_b, dtype=np.int8).reshape(k, ACTION_META_DIM), copy=True)
    action_calc = np.array(np.frombuffer(calc_b, dtype=np.float32).reshape(k, calc_dim), copy=True)
    return ids, mon_feat, global_feat, action_meta, action_calc


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Standard tanh-approximated GELU used in Card-Zero."""
    return F.gelu(x, approximate="tanh")


@dataclasses.dataclass
class PokeZeroConfig:
    """Hyperparameters for ``PokeZeroNet``."""

    species_dim: int = 48
    move_dim: int = 48
    ability_dim: int = 32
    item_dim: int = 32
    token_dim: int = 128
    num_heads: int = 4
    ffn_dim: int = 256
    num_attn_layers: int = 3
    hidden_dim: int = 256
    policy_dim: int = 128
    text_dropout: float = 0.10
    id_dropout: float = 0.25
    hidden_dropout: float = 0.10
    use_belief_head: bool = False
    obs_version: int = 1
    separate_preview_head: bool = False
    belief_mlp_layers: int = 1
    belief_label_smoothing: float = 0.0
    pp_aware_move_pool: bool = False
    spread_belief: bool = False
    universal_belief_bias: bool = False
    universal_features: bool = False
    force_id_residual: bool | None = None
    action_calc_mask: str = "none"


class PreLnAttnBlock(nn.Module):
    """Pre-LN Transformer block with FP32-safe masked multi-head attention."""

    def __init__(self, token_dim: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        if token_dim % num_heads != 0:
            raise ValueError(f"token_dim={token_dim} must be divisible by num_heads={num_heads}")
        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads

        self.ln1 = nn.LayerNorm(token_dim, eps=LAYER_NORM_EPS)
        self.qkv = nn.Linear(token_dim, 3 * token_dim)
        self.out = nn.Linear(token_dim, token_dim)
        self.attn_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(token_dim, eps=LAYER_NORM_EPS)
        self.ff1 = nn.Linear(token_dim, ffn_dim)
        self.ff2 = nn.Linear(ffn_dim, token_dim)
        self.ff_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h1 = self.ln1(x)
        qkv = self.qkv(h1).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, L, Dh)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
        key_mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = self.attn_drop(F.softmax(scores, dim=-1).to(v.dtype))
        ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, dim)
        x = x + self.attn_drop(self.out(ctx))

        h2 = self.ln2(x)
        ff = self.ff2(self.ff_drop(gelu_tanh(self.ff1(h2))))
        x = x + self.ff_drop(ff)
        return x * mask.unsqueeze(-1).to(x.dtype)


class EntityTableEncoder(nn.Module):
    """Card-Zero-style entity encoder: ``LN(GELU(text_proj(e5) + stat_proj(stats)) + id_res)``."""

    def __init__(
        self,
        stats: np.ndarray,
        text_emb: np.ndarray | None,
        out_dim: int,
        special_count: int,
        text_dropout: float,
        id_dropout: float,
    ) -> None:
        super().__init__()
        self.num_entities = int(stats.shape[0])
        self.stat_dim = int(stats.shape[1])
        self.out_dim = int(out_dim)
        self.special_count = int(special_count)
        self.id_dropout = float(id_dropout)

        self.register_buffer("stats", torch.as_tensor(stats, dtype=torch.float32))
        self.stat_proj = nn.Linear(self.stat_dim, out_dim)
        self.register_buffer("active_cols", None, persistent=False)

        if text_emb is not None and text_emb.shape[1] > 0:
            self.text_dim = int(text_emb.shape[1])
            self.register_buffer("text_emb", torch.as_tensor(text_emb, dtype=torch.float32))
            self.text_proj: nn.Linear | None = nn.Linear(self.text_dim, out_dim)
            self.text_drop: nn.Dropout | None = nn.Dropout(text_dropout)
        else:
            self.text_dim = 0
            self.register_buffer("text_emb", None)
            self.text_proj = None
            self.text_drop = None

        self.id_residual = nn.Parameter(torch.zeros((self.num_entities, out_dim), dtype=torch.float32))
        self.special_emb = nn.Parameter(torch.zeros((self.special_count, out_dim), dtype=torch.float32))
        nn.init.normal_(self.special_emb, mean=0.0, std=0.02)
        self.ln = nn.LayerNorm(out_dim, eps=LAYER_NORM_EPS)

    def forward(self, use_id_residual: bool = True) -> torch.Tensor:
        if self.active_cols is None:
            stat_part = self.stat_proj(self.stats)
        elif self.active_cols.numel():
            stat_part = F.linear(self.stats.index_select(1, self.active_cols),
                                 self.stat_proj.weight.index_select(1, self.active_cols), self.stat_proj.bias)
        else:
            stat_part = self.stats.new_zeros((self.num_entities, self.out_dim))
        if self.text_emb is not None and self.text_proj is not None and self.text_drop is not None:
            t = self.text_drop(self.text_emb) if self.training else self.text_emb
            base = gelu_tanh(self.text_proj(t) + stat_part)
        else:
            base = gelu_tanh(stat_part)

        if use_id_residual and self.active_cols is None:
            if self.training and self.id_dropout > 0.0:
                keep = (torch.rand((self.num_entities, 1), device=base.device) >= self.id_dropout).to(base.dtype)
                res = self.id_residual.to(base.dtype) * keep / (1.0 - self.id_dropout)
            else:
                res = self.id_residual.to(base.dtype)
            base = base + res

        table = self.ln(base)
        return torch.cat(
            [self.special_emb.to(table.dtype), table[self.special_count :]],
            dim=0,
        )

    def id_l2_loss(self) -> torch.Tensor:
        if self.active_cols is not None or self.num_entities <= self.special_count:
            return self.id_residual.new_zeros(())
        tail = self.id_residual[self.special_count :]
        return (tail * tail).mean()


class PokeZeroNet(nn.Module):
    """Multi-entity Transformer + relative action head for Champions Singles."""

    def __init__(
        self,
        species_stats: np.ndarray,
        species_text: np.ndarray | None,
        move_stats: np.ndarray,
        move_text: np.ndarray | None,
        ability_stats: np.ndarray,
        ability_text: np.ndarray | None,
        item_stats: np.ndarray,
        item_text: np.ndarray | None,
        config: PokeZeroConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PokeZeroConfig()
        self.catalog_ids: dict[str, list[str]] | None = None
        c = self.config
        self.obs_version = int(c.obs_version)
        self.mon_id_fields, self.rich_mon_dim, self.rich_global_dim, self.action_calc_dim = obs_dims(
            self.obs_version
        )

        self.species_enc = EntityTableEncoder(
            species_stats,
            species_text,
            c.species_dim,
            SPECIAL_COUNTS["species"],
            c.text_dropout,
            c.id_dropout,
        )
        self.move_enc = EntityTableEncoder(
            move_stats,
            move_text,
            c.move_dim,
            SPECIAL_COUNTS["move"],
            c.text_dropout,
            c.id_dropout,
        )
        self.ability_enc = EntityTableEncoder(
            ability_stats,
            ability_text,
            c.ability_dim,
            SPECIAL_COUNTS["ability"],
            c.text_dropout,
            c.id_dropout,
        )
        self.item_enc = EntityTableEncoder(
            item_stats,
            item_text,
            c.item_dim,
            SPECIAL_COUNTS["item"],
            c.text_dropout,
            c.id_dropout,
        )

        if c.universal_features:
            for encoder, cols in ((self.species_enc, UNIVERSAL_SPECIES_COLS),
                                  (self.move_enc, UNIVERSAL_MOVE_COLS), (self.ability_enc, ()), (self.item_enc, ())):
                encoder.active_cols = torch.tensor(cols, dtype=torch.long)
                encoder.id_residual.requires_grad_(False)
        if c.action_calc_mask not in ("none", "heuristic", "all"):
            raise ValueError(f"Unknown action_calc mask: {c.action_calc_mask}")
        if c.action_calc_mask == "heuristic" and self.action_calc_dim < 23:
            raise ValueError("The heuristic action_calc mask requires rich v2 observations")

        move_slots_in = 3 * c.move_dim if self.obs_version >= 2 else 2 * c.move_dim
        mon_in_dim = (
            c.species_dim + c.item_dim + c.ability_dim + move_slots_in + self.rich_mon_dim
        )
        self.mon_in = nn.Linear(mon_in_dim, c.token_dim)
        self.mon_in_ln = nn.LayerNorm(c.token_dim, eps=LAYER_NORM_EPS)
        self.side_emb = nn.Embedding(2, c.token_dim)
        self.register_buffer(
            "side_ids",
            torch.arange(2, dtype=torch.long).repeat_interleave(6),
            persistent=False,
        )

        self.global_in = nn.Linear(self.rich_global_dim, c.token_dim)
        self.global_in_ln = nn.LayerNorm(c.token_dim, eps=LAYER_NORM_EPS)

        self.attn_layers = nn.ModuleList(
            [
                PreLnAttnBlock(c.token_dim, c.num_heads, c.ffn_dim, c.hidden_dropout)
                for _ in range(c.num_attn_layers)
            ]
        )
        self.hidden_drop = nn.Dropout(c.hidden_dropout)

        state_in_dim = 7 * c.token_dim + self.rich_global_dim
        self.state_in = nn.Linear(state_in_dim, c.hidden_dim)
        self.state_in_ln = nn.LayerNorm(c.hidden_dim, eps=LAYER_NORM_EPS)
        self.state_res1 = nn.Linear(c.hidden_dim, c.hidden_dim)
        self.state_res1_ln = nn.LayerNorm(c.hidden_dim, eps=LAYER_NORM_EPS)
        self.state_res2 = nn.Linear(c.hidden_dim, c.hidden_dim)
        self.state_res2_ln = nn.LayerNorm(c.hidden_dim, eps=LAYER_NORM_EPS)

        self.value_fc1 = nn.Linear(c.hidden_dim, c.policy_dim)
        self.value_out = nn.Linear(c.policy_dim, 1)

        self.aux_fc1 = nn.Linear(c.hidden_dim, c.policy_dim)
        self.aux_out = nn.Linear(c.policy_dim, AUX_DIM)

        self.state_pol = nn.Linear(c.hidden_dim, c.policy_dim)
        self.state_pol_ln = nn.LayerNorm(c.policy_dim, eps=LAYER_NORM_EPS)

        action_in_dim = 3 * c.token_dim + c.move_dim + ACTION_KIND_COUNT + 1 + self.action_calc_dim
        self.action_in = nn.Linear(action_in_dim, c.policy_dim)
        self.action_in_ln = nn.LayerNorm(c.policy_dim, eps=LAYER_NORM_EPS)
        self.policy_head1 = nn.Linear(4 * c.policy_dim, c.policy_dim)
        self.policy_head2 = nn.Linear(c.policy_dim, 1)

        if c.separate_preview_head:
            self.preview_state_pol = nn.Linear(c.hidden_dim, c.policy_dim)
            self.preview_state_pol_ln = nn.LayerNorm(c.policy_dim, eps=LAYER_NORM_EPS)
            self.preview_action_in = nn.Linear(3 * c.token_dim, c.policy_dim)
            self.preview_action_in_ln = nn.LayerNorm(c.policy_dim, eps=LAYER_NORM_EPS)
            self.preview_head1 = nn.Linear(4 * c.policy_dim, c.policy_dim)
            self.preview_head2 = nn.Linear(c.policy_dim, 1)

        if c.use_belief_head:
            self.belief_fc = nn.Linear(c.token_dim, c.token_dim)
            self.belief_ln = nn.LayerNorm(c.token_dim, eps=LAYER_NORM_EPS)
            if int(c.belief_mlp_layers) >= 2:
                self.belief_fc2 = nn.Linear(c.token_dim, c.token_dim)
                self.belief_ln2 = nn.LayerNorm(c.token_dim, eps=LAYER_NORM_EPS)
            if c.spread_belief:
                self.belief_nature_out = nn.Linear(c.token_dim, 21)
                self.belief_points_out = nn.Linear(c.token_dim, 6)
            self.belief_move_proj = nn.Linear(c.token_dim, c.move_dim)
            self.belief_move_bias = nn.Parameter(
                torch.full((self.move_enc.num_entities,), -4.5, dtype=torch.float32)
            )
            self.belief_item_proj = nn.Linear(c.token_dim, c.item_dim)
            self.belief_item_bias = nn.Parameter(
                torch.zeros((self.item_enc.num_entities,), dtype=torch.float32)
            )
            self.belief_ability_proj = nn.Linear(c.token_dim, c.ability_dim)
            self.belief_ability_bias = nn.Parameter(
                torch.zeros((self.ability_enc.num_entities,), dtype=torch.float32)
            )

            if c.universal_belief_bias:
                for name in ("belief_move_bias", "belief_item_bias", "belief_ability_bias"):
                    delattr(self, name)
                self.belief_move_offset = nn.Parameter(torch.tensor(-4.5))

    @classmethod
    def from_npz(cls, npz_path: str | Path, config: PokeZeroConfig | None = None) -> PokeZeroNet:
        """Instantiate ``PokeZeroNet`` from a compressed ``.npz`` generated by ``generate_embeddings.py``."""
        with np.load(str(npz_path), allow_pickle=False) as z:
            stats_only = bool(z["stats_only"][0]) if "stats_only" in z else False

            def get_text(key: str) -> np.ndarray | None:
                if stats_only or key not in z:
                    return None
                arr = np.asarray(z[key], dtype=np.float32)
                return None if arr.shape[1] == 0 else arr

            model = cls(
                species_stats=np.asarray(z["species_stats"], dtype=np.float32),
                species_text=get_text("species_embeddings"),
                move_stats=np.asarray(z["move_stats"], dtype=np.float32),
                move_text=get_text("move_embeddings"),
                ability_stats=np.asarray(z["ability_stats"], dtype=np.float32),
                ability_text=get_text("ability_embeddings"),
                item_stats=np.asarray(z["item_stats"], dtype=np.float32),
                item_text=get_text("item_embeddings"),
                config=config,
            )
            cat_keys = ("species", "move", "ability", "item")
            if all(f"{k}_ids" in z for k in cat_keys):
                model.catalog_ids = {
                    k: [str(x) for x in z[f"{k}_ids"].tolist()] for k in cat_keys
                }
            return model

    def compute_entity_tables(
        self, use_id_residual: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.config.universal_features:
            use_id_residual = False
        elif self.config.force_id_residual is not None:
            use_id_residual = self.config.force_id_residual
        return (
            self.species_enc(use_id_residual=use_id_residual),
            self.move_enc(use_id_residual=use_id_residual),
            self.ability_enc(use_id_residual=use_id_residual),
            self.item_enc(use_id_residual=use_id_residual),
        )

    def dictionary_alignment_loss(self, targets):
        losses = []
        for enc, target in zip((self.species_enc, self.move_enc, self.ability_enc, self.item_enc), targets, strict=True):
            mode = enc.training
            try:
                enc.eval()
                table = enc(use_id_residual=False)
            finally:
                enc.train(mode)
            losses.append(F.mse_loss(table[enc.special_count:], target[enc.special_count:]))
        return sum(losses)

    def id_l2_loss(self) -> torch.Tensor:
        return (
            self.species_enc.id_l2_loss()
            + self.move_enc.id_l2_loss()
            + self.ability_enc.id_l2_loss()
            + self.item_enc.id_l2_loss()
        ) * 0.25

    def set_dropout(
        self,
        *,
        hidden_dropout: float | None = None,
        text_dropout: float | None = None,
        id_dropout: float | None = None,
    ) -> None:
        """Update dropout rates in-place and in ``self.config`` (so loaded checkpoints can zero dropout for PPO)."""
        if hidden_dropout is not None:
            p = max(0.0, float(hidden_dropout))
            self.config.hidden_dropout = p
            self.hidden_drop.p = p
            for blk in self.attn_layers:
                blk.attn_drop.p = p
                blk.ff_drop.p = p
        if text_dropout is not None:
            p = max(0.0, float(text_dropout))
            self.config.text_dropout = p
            for enc in (self.species_enc, self.move_enc, self.ability_enc, self.item_enc):
                if enc.text_drop is not None:
                    enc.text_drop.p = p
        if id_dropout is not None:
            p = max(0.0, float(id_dropout))
            self.config.id_dropout = p
            for enc in (self.species_enc, self.move_enc, self.ability_enc, self.item_enc):
                enc.id_dropout = p

    def encode_state(
        self,
        ids: torch.Tensor,
        mon_feat: torch.Tensor,
        global_feat: torch.Tensor,
        tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        need_value: bool = True,
        need_aux: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        sp_tab, mv_tab, ab_tab, it_tab = tables
        if (
            int(ids.shape[-1]) != self.mon_id_fields
            or int(mon_feat.shape[-1]) != self.rich_mon_dim
            or int(global_feat.shape[-1]) != self.rich_global_dim
        ):
            raise ValueError(
                f"Observation shape mismatch for obs_version={self.obs_version}: "
                f"expected ({self.mon_id_fields}, {self.rich_mon_dim}, {self.rich_global_dim}), "
                f"got ({ids.shape[-1]}, {mon_feat.shape[-1]}, {global_feat.shape[-1]})"
            )
        bsz = int(ids.shape[0])

        sp_ids = ids[:, :, 0].clamp(0, sp_tab.shape[0] - 1)
        it_ids = ids[:, :, 1].clamp(0, it_tab.shape[0] - 1)
        ab_ids = ids[:, :, 2].clamp(0, ab_tab.shape[0] - 1)
        mv_ids = ids[:, :, 3:7].clamp(0, mv_tab.shape[0] - 1)

        sp_e = sp_tab[sp_ids]
        it_e = it_tab[it_ids]
        ab_e = ab_tab[ab_ids]

        mv_e = mv_tab[mv_ids]  # (B, 12, 4, D_mv)
        if self.config.pp_aware_move_pool:
            mv_present = mv_ids > 0
            mv_pp = mon_feat[:, :, 28:32].to(mv_e.dtype).clamp(0.0, 1.0)
            mv_usable = mv_present & (mv_pp > 1e-4)
            taunted = (mon_feat[:, :, 52] > 0.5).unsqueeze(-1)
            is_status = self.move_enc.stats[mv_ids, 21] > 0.5
            mv_usable = mv_usable & ~(taunted & is_status)
            if self.obs_version >= 2:
                last_mv_id = ids[:, :, 7:8].clamp(0, mv_tab.shape[0] - 1)
                choice_locked = (mon_feat[:, :, 74] > 0.5).unsqueeze(-1) & (last_mv_id > 0)
                matches_lock = mv_ids == last_mv_id
                has_match = matches_lock.any(dim=2, keepdim=True)
                mv_usable = torch.where(
                    choice_locked & has_match,
                    mv_usable & matches_lock,
                    mv_usable,
                )
            mv_w = torch.where(mv_usable, 0.25 + 0.75 * mv_pp, torch.zeros_like(mv_pp)).unsqueeze(-1)
            mv_has_any = mv_usable.any(dim=2, keepdim=True)
            mv_w_sum = mv_w.sum(dim=2).clamp(min=1e-6)
            mv_mean = torch.where(
                mv_has_any,
                (mv_e * mv_w).sum(dim=2) / mv_w_sum,
                torch.zeros_like(mv_e[:, :, 0, :]),
            )
            mv_max_raw = mv_e.masked_fill(~mv_usable.unsqueeze(-1), -1e9).max(dim=2).values
            mv_max = torch.where(mv_has_any, mv_max_raw, torch.zeros_like(mv_max_raw))
        else:
            mv_valid = (mv_ids > 0).unsqueeze(-1)  # (B, 12, 4, 1)
            mv_cnt = mv_valid.sum(dim=2).clamp(min=1).to(mv_e.dtype)
            mv_mean = (mv_e * mv_valid.to(mv_e.dtype)).sum(dim=2) / mv_cnt
            mv_max_raw = mv_e.masked_fill(~mv_valid, -1e9).max(dim=2).values
            mv_has_any = mv_valid.any(dim=2)
            mv_max = torch.where(mv_has_any, mv_max_raw, torch.zeros_like(mv_max_raw))

        mon_parts = [sp_e, it_e, ab_e, mv_mean, mv_max]
        if self.obs_version >= 2:
            last_mv_e = mv_tab[ids[:, :, 7].clamp(0, mv_tab.shape[0] - 1)]
            mon_parts.append(last_mv_e)
        mon_parts.append(mon_feat.to(sp_e.dtype))
        mon_raw = torch.cat(mon_parts, dim=-1)
        present = mon_feat[:, :, 0] > 0.5  # (B, 12)
        mon_toks = gelu_tanh(self.mon_in_ln(self.mon_in(mon_raw))) + self.side_emb(self.side_ids).unsqueeze(0)
        mon_toks = mon_toks * present.unsqueeze(-1).to(mon_toks.dtype)

        global_tok = gelu_tanh(self.global_in_ln(self.global_in(global_feat.to(mon_toks.dtype)))).unsqueeze(1)
        x = torch.cat([global_tok, mon_toks], dim=1)  # (B, 13, token_dim)
        seq_mask = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=ids.device), present],
            dim=1,
        )
        for block in self.attn_layers:
            x = block(x, seq_mask)

        h_global = x[:, 0, :]
        toks = x[:, 1:, :]  # (B, 12, token_dim)

        def masked_mean(t: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            cnt = m.sum(dim=1, keepdim=True).clamp(min=1).to(t.dtype)
            return (t * m.unsqueeze(-1).to(t.dtype)).sum(dim=1) / cnt

        def masked_max(t: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            has = m.any(dim=1, keepdim=True)
            vals = t.masked_fill(~m.unsqueeze(-1), -1e9).max(dim=1).values
            return torch.where(has, vals, torch.zeros_like(vals))

        active_flag = mon_feat[:, :, 2] > 0.5
        fainted_flag = mon_feat[:, :, 4] > 0.5
        alive_flag = present & (~fainted_flag)

        own_toks = toks[:, :6, :]
        foe_toks = toks[:, 6:, :]
        own_active = masked_mean(own_toks, active_flag[:, :6])
        foe_active = masked_mean(foe_toks, active_flag[:, 6:])
        own_alive_mean = masked_mean(own_toks, alive_flag[:, :6])
        own_alive_max = masked_max(own_toks, alive_flag[:, :6])
        foe_alive_mean = masked_mean(foe_toks, alive_flag[:, 6:])
        foe_alive_max = masked_max(foe_toks, alive_flag[:, 6:])

        s_in = torch.cat(
            [
                h_global,
                own_active,
                foe_active,
                own_alive_mean,
                own_alive_max,
                foe_alive_mean,
                foe_alive_max,
                global_feat.to(toks.dtype),
            ],
            dim=-1,
        )
        h0 = self.hidden_drop(gelu_tanh(self.state_in_ln(self.state_in(s_in))))
        h1 = h0 + self.hidden_drop(gelu_tanh(self.state_res1_ln(self.state_res1(h0))))
        h2 = h1 + self.hidden_drop(gelu_tanh(self.state_res2_ln(self.state_res2(h1))))

        value: torch.Tensor | None = None
        if need_value:
            val_h = self.hidden_drop(gelu_tanh(self.value_fc1(h2)))
            value = torch.tanh(self.value_out(val_h).squeeze(-1).float())

        aux: torch.Tensor | None = None
        if need_aux:
            aux_h = self.hidden_drop(gelu_tanh(self.aux_fc1(h2)))
            aux = torch.tanh(self.aux_out(aux_h).float())

        h_sp_bt = gelu_tanh(self.state_pol_ln(self.state_pol(h2)))
        if self.config.separate_preview_head:
            h_sp_pv = gelu_tanh(self.preview_state_pol_ln(self.preview_state_pol(h2)))
            is_pv_state = (global_feat[:, 1] > 0.5).unsqueeze(-1)
            h_sp = torch.where(is_pv_state, h_sp_pv, h_sp_bt)
        else:
            h_sp = h_sp_bt
        return value, aux, h_sp, toks, own_active

    def score_actions(
        self,
        ids: torch.Tensor,
        mv_tab: torch.Tensor,
        h_sp: torch.Tensor,
        mon_tokens: torch.Tensor,
        own_active: torch.Tensor,
        action_meta: torch.Tensor,
        action_calc: torch.Tensor,
        group_idx: torch.Tensor,
        cand_len: torch.Tensor,
    ) -> torch.Tensor:
        r_count = int(action_meta.shape[0])
        if r_count == 0:
            return h_sp.new_zeros((0,), dtype=torch.float32)
        if self.config.action_calc_mask == "all":
            action_calc = torch.zeros_like(action_calc)
        elif self.config.action_calc_mask == "heuristic":
            action_calc = action_calc.clone()
            action_calc[..., [11, 12, 13, 15, 22]] = 0
        if int(action_calc.shape[-1]) != self.action_calc_dim:
            raise ValueError(
                f"action_calc shape mismatch for obs_version={self.obs_version}: "
                f"expected {self.action_calc_dim}, got {action_calc.shape[-1]}"
            )

        kind = action_meta[:, 0].long().clamp(0, ACTION_KIND_COUNT - 1)
        is_preview = kind == 4

        def gather_mon_tok(slot_idx: torch.Tensor) -> torch.Tensor:
            valid = (slot_idx >= 0) & (slot_idx < NUM_MON_SLOTS)
            safe_idx = slot_idx.clamp(0, NUM_MON_SLOTS - 1)
            gathered = mon_tokens[group_idx, safe_idx]
            return gathered * valid.unsqueeze(-1).to(gathered.dtype)

        m1 = action_meta[:, 1].long()
        m2 = action_meta[:, 2].long()
        m3 = action_meta[:, 3].long()

        # Preview vectors: lead, back mean, back max
        prev_lead = gather_mon_tok(m1)
        prev_b1 = gather_mon_tok(m2)
        prev_b2 = gather_mon_tok(m3)
        prev_back_mean = 0.5 * (prev_b1 + prev_b2)
        prev_back_max = torch.maximum(prev_b1, prev_b2)

        # Battle vectors: actor, target, outgoing active mon (on switch)
        bat_actor = gather_mon_tok(m1)
        bat_target = gather_mon_tok(m2)
        zero_tok = torch.zeros_like(bat_actor)
        bat_out = torch.where((kind == 2).unsqueeze(-1), own_active[group_idx], zero_tok)

        pv_mask = is_preview.unsqueeze(-1)
        slot1 = torch.where(pv_mask, prev_lead, bat_actor)
        slot2 = torch.where(pv_mask, prev_back_mean, bat_target)
        slot3 = torch.where(pv_mask, prev_back_max, bat_out)

        # Move entity vector when battle action references an actor move slot 0..3
        valid_mv = (~is_preview) & (m1 >= 0) & (m1 < NUM_MON_SLOTS) & (m3 >= 0) & (m3 < 4)
        safe_mon = m1.clamp(0, NUM_MON_SLOTS - 1)
        safe_mslot = m3.clamp(0, 3)
        mv_id = ids[group_idx, safe_mon, 3 + safe_mslot].clamp(0, mv_tab.shape[0] - 1)
        mv_vec = mv_tab[mv_id] * valid_mv.unsqueeze(-1).to(mv_tab.dtype)

        kind_oh = F.one_hot(kind, num_classes=ACTION_KIND_COUNT).to(slot1.dtype)
        mega_col = (action_meta[:, 4] > 0).unsqueeze(-1).to(slot1.dtype)

        if self.config.separate_preview_head:
            pv_in = torch.cat([prev_lead, prev_back_mean, prev_back_max], dim=-1)
            h_a_pv = gelu_tanh(self.preview_action_in_ln(self.preview_action_in(pv_in)))
            bt_in = torch.cat(
                [bat_actor, bat_target, bat_out, mv_vec, kind_oh, mega_col, action_calc.to(bat_actor.dtype)],
                dim=-1,
            )
            h_a_bt = gelu_tanh(self.action_in_ln(self.action_in(bt_in)))
            h_a = torch.where(pv_mask, h_a_pv, h_a_bt)
        else:
            a_in = torch.cat(
                [slot1, slot2, slot3, mv_vec, kind_oh, mega_col, action_calc.to(slot1.dtype)],
                dim=-1,
            )
            h_a = gelu_tanh(self.action_in_ln(self.action_in(a_in)))

        bsz = int(h_sp.shape[0])
        h_sum = h_a.new_zeros((bsz, self.config.policy_dim)).index_add(0, group_idx, h_a)
        h_mean = h_sum / cand_len.clamp(min=1).unsqueeze(1).to(h_sum.dtype)

        h_s = h_sp[group_idx]
        h_m = h_mean[group_idx]
        inter = torch.cat([h_s, h_a, h_s * h_a, h_a - h_m], dim=-1)
        pol_h = self.hidden_drop(gelu_tanh(self.policy_head1(inter)))
        logits_bt = self.policy_head2(pol_h).squeeze(-1).float()
        if self.config.separate_preview_head:
            pv_h = self.hidden_drop(gelu_tanh(self.preview_head1(inter)))
            logits_pv = self.preview_head2(pv_h).squeeze(-1).float()
            return torch.where(is_preview, logits_pv, logits_bt)
        return logits_bt

    def predict_opponent_belief(
        self,
        mon_tokens: torch.Tensor,
        tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, ...] | None:
        """Return move, item, ability logits and, when enabled, nature logits and six point counts."""
        if not self.config.use_belief_head:
            return None
        _, mv_tab, ab_tab, it_tab = tables
        foe_toks = mon_tokens[:, 6:12, :]
        h = gelu_tanh(self.belief_ln(self.belief_fc(foe_toks)))
        if int(self.config.belief_mlp_layers) >= 2:
            h = h + self.hidden_drop(gelu_tanh(self.belief_ln2(self.belief_fc2(h))))

        q_mv = self.belief_move_proj(h).float()
        mv_logits = (
            torch.einsum("bsd,md->bsm", q_mv, mv_tab.float()) / math.sqrt(self.config.move_dim)
            + (self.belief_move_offset.float() if self.config.universal_belief_bias else self.belief_move_bias.float())
        )
        q_it = self.belief_item_proj(h).float()
        it_logits = (
            torch.einsum("bsd,id->bsi", q_it, it_tab.float()) / math.sqrt(self.config.item_dim)
            + (0.0 if self.config.universal_belief_bias else self.belief_item_bias.float())
        )
        q_ab = self.belief_ability_proj(h).float()
        ab_logits = (
            torch.einsum("bsd,ad->bsa", q_ab, ab_tab.float()) / math.sqrt(self.config.ability_dim)
            + (0.0 if self.config.universal_belief_bias else self.belief_ability_bias.float())
        )
        if self.config.spread_belief:
            points = 66.0 * self.belief_points_out(h).float().softmax(-1)
            return mv_logits, it_logits, ab_logits, self.belief_nature_out(h), points
        return mv_logits, it_logits, ab_logits

    def forward(
        self,
        ids: torch.Tensor,
        mon_feat: torch.Tensor,
        global_feat: torch.Tensor,
        action_meta: torch.Tensor,
        action_calc: torch.Tensor,
        group_idx: torch.Tensor,
        cand_len: torch.Tensor,
        use_id_residual: bool = True,
        return_belief: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]
    ):
        tables = self.compute_entity_tables(use_id_residual=use_id_residual)
        value, aux, h_sp, mon_tokens, own_active = self.encode_state(
            ids, mon_feat, global_feat, tables
        )
        logits = self.score_actions(
            ids=ids,
            mv_tab=tables[1],
            h_sp=h_sp,
            mon_tokens=mon_tokens,
            own_active=own_active,
            action_meta=action_meta,
            action_calc=action_calc,
            group_idx=group_idx,
            cand_len=cand_len,
        )
        if return_belief:
            return value, aux, logits, self.predict_opponent_belief(mon_tokens, tables)
        return value, aux, logits


def _load_catalog_ids_from_npz(npz_path: str | Path) -> dict[str, list[str]] | None:
    """Read ordered ``species_ids``/``move_ids``/``ability_ids``/``item_ids`` from an embeddings `.npz`."""
    with np.load(str(npz_path), allow_pickle=False) as z:
        keys = ("species", "move", "ability", "item")
        if not all(f"{k}_ids" in z for k in keys):
            return None
        return {k: [str(x) for x in z[f"{k}_ids"].tolist()] for k in keys}


def _remap_state_dict_for_catalog(
    old_sd: dict[str, torch.Tensor],
    new_sd: dict[str, torch.Tensor],
    old_ids: dict[str, list[str]],
    new_ids: dict[str, list[str]],
) -> dict[str, torch.Tensor]:
    """Remap catalog-indexed ``PokeZeroNet`` tensors by entity ID while keeping new ``stats``/``text_emb`` buffers."""
    out: dict[str, torch.Tensor] = {}
    id_res_keys = {f"{kind}_enc.id_residual": kind for kind in ("species", "move", "ability", "item")}
    bias_keys = {
        "belief_move_bias": "move",
        "belief_item_bias": "item",
        "belief_ability_bias": "ability",
    }
    fresh_buffer_suffixes = (".stats", ".text_emb")

    def _old_to_new_pairs(kind: str, special_cnt: int) -> list[tuple[int, int]]:
        o_list = old_ids.get(kind, ())
        n_list = new_ids.get(kind, ())
        old_pos: dict[str, int] = {}
        for i in range(special_cnt, len(o_list)):
            old_pos.setdefault(str(o_list[i]).strip().lower(), i)
        pairs: list[tuple[int, int]] = []
        for j in range(special_cnt, len(n_list)):
            oi = old_pos.get(str(n_list[j]).strip().lower())
            if oi is not None:
                pairs.append((oi, j))
        return pairs

    for k, target_t in new_sd.items():
        if k.endswith(fresh_buffer_suffixes):
            out[k] = target_t.clone()
            continue
        if k in id_res_keys:
            kind = id_res_keys[k]
            sc = int(SPECIAL_COUNTS[kind])
            old_t = old_sd.get(k)
            if old_t is None:
                out[k] = torch.zeros_like(target_t)
                continue
            remapped = torch.zeros_like(target_t)
            prefix_n = min(sc, int(old_t.shape[0]), int(remapped.shape[0]))
            if prefix_n > 0:
                remapped[:prefix_n] = old_t[:prefix_n].to(dtype=target_t.dtype, device=target_t.device)
            pairs = _old_to_new_pairs(kind, sc)
            if pairs:
                oi_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=old_t.device)
                ni_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=remapped.device)
                remapped[ni_t] = old_t[oi_t].to(dtype=target_t.dtype, device=target_t.device)
            out[k] = remapped
            continue
        if k in bias_keys:
            kind = bias_keys[k]
            sc = int(SPECIAL_COUNTS[kind])
            old_t = old_sd.get(k)
            if old_t is None:
                out[k] = target_t.clone()
                continue
            unseen_fill = (
                float(torch.median(old_t[sc:].float()).item())
                if int(old_t.numel()) > sc
                else 0.0
            )
            remapped = torch.full_like(target_t, fill_value=unseen_fill)
            prefix_n = min(sc, int(old_t.shape[0]), int(remapped.shape[0]))
            if prefix_n > 0:
                remapped[:prefix_n] = old_t[:prefix_n].to(dtype=target_t.dtype, device=target_t.device)
            pairs = _old_to_new_pairs(kind, sc)
            if pairs:
                oi_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=old_t.device)
                ni_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=remapped.device)
                remapped[ni_t] = old_t[oi_t].to(dtype=target_t.dtype, device=target_t.device)
            out[k] = remapped
            continue
        if k in old_sd and tuple(old_sd[k].shape) == tuple(target_t.shape):
            out[k] = old_sd[k].to(dtype=target_t.dtype, device=target_t.device)
        else:
            raise ValueError(
                f"Cannot remap parameter/buffer {k!r}: "
                f"old shape={tuple(old_sd[k].shape) if k in old_sd else None}, new shape={tuple(target_t.shape)}"
            )
    return out


def save_checkpoint(
    path: str | Path,
    model: PokeZeroNet,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save a self-contained Poke-Zero checkpoint (config + entity tables + weights)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "obs_version": int(model.config.obs_version),
        "config": dataclasses.asdict(model.config),
        "dims": {
            "species": (model.species_enc.num_entities, model.species_enc.stat_dim, model.species_enc.text_dim),
            "move": (model.move_enc.num_entities, model.move_enc.stat_dim, model.move_enc.text_dim),
            "ability": (model.ability_enc.num_entities, model.ability_enc.stat_dim, model.ability_enc.text_dim),
            "item": (model.item_enc.num_entities, model.item_enc.stat_dim, model.item_enc.text_dim),
        },
        "model_state_dict": model.state_dict(),
    }
    if getattr(model, "catalog_ids", None) is not None:
        payload["catalog_ids"] = model.catalog_ids
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, str(p))


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    npz_path: str | Path | None = None,
    source_npz_path: str | Path | None = None,
) -> tuple[PokeZeroNet, dict[str, Any]]:
    """Restore ``PokeZeroNet`` from a saved ``.pt`` checkpoint, with optional name-based catalog remapping."""
    payload = torch.load(str(path), map_location=map_location, weights_only=False)
    cfg = PokeZeroConfig(**payload["config"])
    if npz_path is not None:
        model = PokeZeroNet.from_npz(npz_path, config=cfg)
        old_sd = payload["model_state_dict"]
        new_sd = model.state_dict()
        old_ids = payload.get("catalog_ids")
        if old_ids is None and source_npz_path is not None:
            old_ids = _load_catalog_ids_from_npz(source_npz_path)

        shape_mismatch = any(
            k in old_sd and k in new_sd and tuple(old_sd[k].shape) != tuple(new_sd[k].shape)
            for k in new_sd
        )
        ids_differ = (
            old_ids is not None
            and model.catalog_ids is not None
            and old_ids != model.catalog_ids
        )
        if shape_mismatch or ids_differ:
            if old_ids is None or model.catalog_ids is None:
                raise ValueError(
                    "Checkpoint catalog differs from npz_path and checkpoint has no 'catalog_ids' metadata; "
                    "pass source_npz_path=... pointing to the source regulation embeddings .npz."
                )
            remapped_sd = _remap_state_dict_for_catalog(old_sd, new_sd, old_ids, model.catalog_ids)
            model.load_state_dict(remapped_sd, strict=True)
        else:
            merged_sd = dict(old_sd)
            for k, v in new_sd.items():
                if k.endswith((".stats", ".text_emb")):
                    merged_sd[k] = v
            model.load_state_dict(merged_sd, strict=True)
        return model, payload

    dims = payload["dims"]

    def dummy_pair(key: str) -> tuple[np.ndarray, np.ndarray | None]:
        n, sdim, tdim = dims[key]
        st = np.zeros((n, sdim), dtype=np.float32)
        tx = np.zeros((n, tdim), dtype=np.float32) if tdim > 0 else None
        return st, tx

    sp_s, sp_t = dummy_pair("species")
    mv_s, mv_t = dummy_pair("move")
    ab_s, ab_t = dummy_pair("ability")
    it_s, it_t = dummy_pair("item")
    model = PokeZeroNet(sp_s, sp_t, mv_s, mv_t, ab_s, ab_t, it_s, it_t, config=cfg)
    if payload.get("catalog_ids") is not None:
        model.catalog_ids = payload["catalog_ids"]
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model, payload

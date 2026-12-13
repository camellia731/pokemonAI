"""Generate and replay Champions Singles teams with the autoregressive Drafter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pokezero.catalog import UNIVERSAL_MOVE_COLS, UNIVERSAL_SPECIES_COLS
from pokezero.draft_catalog import (
    _MAX_NEMESIS_MONS,
    _MAX_STAT_PT,
    _NATURE_MODS_21,
    _NATURES_21,
    _TOTAL_STAT_PTS,
    AllyMonState,
    DraftResult,
    DraftSlotRecord,
    TeamCatalogIndex,
    _feasible_step_pt_mask_np,
    summarize_mon_set,
)
from pokezero.draft_replay import (
    encode_team_as_draft_result,
    pack_builds,
    prepare_replay_batch,
)
from pokezero.model import PreLnAttnBlock, gelu_tanh
from pokezero.teams import (
    ParsedMon,
    _dex_team_problems,
    parse_packed_team,
    serialize_packed_team,
)

DRAFTER_VERSION = 9

# Token-Transformer query & entity role indices
_Q_SP = 0
_Q_MEGA = 1
_Q_AB = 2
_Q_MV = 3
_Q_IT = 4
_Q_NAT = 5
_Q_BUILD = 6
_NUM_QUERY_ROLES = 7

_R_META = 0
_R_ALLY = 1
_R_SP = 2
_R_AB = 3
_R_MV = 4
_R_IT = 5
_R_NAT = 6
_R_MEGA_AB = 7
_R_CORE = 8
_R_NEMESIS = 9
_NUM_ENTITY_ROLES = 10


def _build_point_bin_basis() -> np.ndarray:
    """Smooth 16-dim ordinal feature basis for Champions point bins ``0..32``."""
    v = np.arange(_MAX_STAT_PT + 1, dtype=np.float32)
    x = v / float(_MAX_STAT_PT)
    cols = [
        x,
        x * x,
        1.0 - x,
        (v == 0).astype(np.float32),
        (v == _MAX_STAT_PT).astype(np.float32),
        (v >= 16).astype(np.float32),
    ]
    for freq in (1.0, 2.0, 4.0, 8.0, 12.0):
        cols.append(np.sin(math.pi * freq * x))
        cols.append(np.cos(math.pi * freq * x))
    return np.stack(cols, axis=1).astype(np.float32)


def _sample_probs_batch(
    logits: torch.Tensor,
    rng: np.random.Generator,
    valid_mask: torch.Tensor | None = None,
) -> list[int]:
    """Vectorized categorical sampling across ``(N, K)`` logits with masked uniform fallback."""
    n = int(logits.shape[0])
    if n == 0:
        return []
    if valid_mask is not None:
        probs_t = F.softmax(logits.float().masked_fill(~valid_mask, -1e9), dim=-1)
        p = probs_t.detach().cpu().numpy().astype(np.float64)
        vm = valid_mask.detach().cpu().numpy().astype(bool)
        p = np.where(vm & np.isfinite(p) & (p > 0.0), p, 0.0)
    else:
        p = F.softmax(logits.float(), dim=-1).detach().cpu().numpy().astype(np.float64)
        vm = None
        p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)

    sums = p.sum(axis=-1)
    bad = (~np.isfinite(sums)) | (sums <= 0.0)
    if np.any(bad):
        if vm is not None:
            for bi in np.flatnonzero(bad):
                vrow = vm[bi]
                cnt = int(vrow.sum())
                if cnt > 0:
                    p[bi] = vrow.astype(np.float64) / float(cnt)
                else:
                    p[bi] = 1.0 / max(1, p.shape[1])
        else:
            p[bad] = 1.0 / max(1, p.shape[1])
        sums = p.sum(axis=-1)

    p /= np.maximum(sums[:, None], 1e-30)
    cdf = np.cumsum(p, axis=-1)
    cdf /= np.maximum(cdf[:, -1:], 1e-30)
    u = rng.random(n)[:, None]
    gt = cdf > u
    choices = np.argmax(gt, axis=-1)
    has_hit = gt.any(axis=-1)
    if not np.all(has_hit):
        for bi in np.flatnonzero(~has_hit):
            nz = np.flatnonzero(p[bi] > 0.0)
            choices[bi] = int(nz[-1]) if len(nz) > 0 else 0
    return [int(x) for x in choices.tolist()]


class _DraftTables(NamedTuple):
    """Aligned entity features reused for every slot in a proposal batch."""
    sp: torch.Tensor
    ab: torch.Tensor
    mv: torch.Tensor
    it: torch.Tensor
    bins: torch.Tensor
    legal_sp: torch.Tensor
    items: list[str]
    item_cats: list[int]
    item_vectors: torch.Tensor
    nature: torch.Tensor


class _LinearEntityProjector(nn.Module):
    """Scale-balanced projector from optional stat + optional E5 text arrays to ``draft_dim``."""

    def __init__(
        self,
        stats: np.ndarray | None,
        text: np.ndarray | None,
        draft_dim: int,
        *,
        stat_cols: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.use_stats = stat_cols != ()
        stat_mask = None
        if stats is not None and stats.shape[1] > 0:
            self.register_buffer("stats", torch.as_tensor(stats, dtype=torch.float32))
            if stat_cols:
                stat_mask = torch.zeros(int(stats.shape[1]), dtype=torch.float32)
                stat_mask[list(stat_cols)] = 1.0
            self.stat_proj: nn.Linear | None = nn.Linear(int(stats.shape[1]), draft_dim)
            self.stat_ln: nn.LayerNorm | None = nn.LayerNorm(draft_dim, eps=1e-5)
        else:
            self.register_buffer("stats", None)
            self.stat_proj = None
            self.stat_ln = None
        self.register_buffer("stat_mask", stat_mask, persistent=False)
        if text is not None and text.shape[1] > 0:
            self.register_buffer("text", torch.as_tensor(text, dtype=torch.float32))
            self.text_proj: nn.Linear | None = nn.Linear(int(text.shape[1]), draft_dim)
            self.text_ln: nn.LayerNorm | None = nn.LayerNorm(draft_dim, eps=1e-5)
        else:
            self.register_buffer("text", None)
            self.text_proj = None
            self.text_ln = None
        if self.stat_proj is None and self.text_proj is None:
            raise ValueError("_LinearEntityProjector requires at least one of stats or text")
        self.out_ln = nn.LayerNorm(draft_dim, eps=1e-5)

    def forward(self) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.use_stats and self.stats is not None and self.stat_proj is not None and self.stat_ln is not None:
            stats = self.stats if self.stat_mask is None else self.stats * self.stat_mask
            parts.append(self.stat_ln(self.stat_proj(stats)))
        if self.text is not None and self.text_proj is not None and self.text_ln is not None:
            parts.append(self.text_ln(self.text_proj(self.text)))
        if not parts:
            # A text-only entity table without embeddings contributes a zero vector.
            assert self.stats is not None
            return self.stats.new_zeros((len(self.stats), self.out_ln.weight.numel()))
        out = parts[0] if len(parts) == 1 else (parts[0] + parts[1]) * (1.0 / math.sqrt(2.0))
        return self.out_ln(gelu_tanh(out))


class NeuralTeamDrafter(nn.Module):
    """Autoregressive team generation and masked completion for Champions Singles."""

    def __init__(self, index: TeamCatalogIndex, draft_dim: int = 128) -> None:
        super().__init__()
        self.version = DRAFTER_VERSION
        self.draft_dim = int(draft_dim)
        self.num_legal_species = len(index.legal_species)
        self.pt_dim = 64
        self.num_heads = 4 if self.draft_dim % 4 == 0 else (2 if self.draft_dim % 2 == 0 else 1)

        # Species and moves have universal stats. Items and abilities use text only.
        self.sp_enc = _LinearEntityProjector(
            index.species_stats, index.species_text, draft_dim, stat_cols=UNIVERSAL_SPECIES_COLS,
        )
        self.ab_enc = _LinearEntityProjector(index.ability_stats, index.ability_text, draft_dim, stat_cols=())
        self.mv_enc = _LinearEntityProjector(
            index.move_stats, index.move_text, draft_dim, stat_cols=UNIVERSAL_MOVE_COLS,
        )
        use_item_text_only = index.item_text is not None and index.item_text.shape[1] > 0
        self.it_enc = _LinearEntityProjector(
            None if use_item_text_only else index.item_stats,
            index.item_text,
            draft_dim,
            stat_cols=(),
        )
        # Keep frozen v9 checkpoint fields and the historical initialization sequence.
        # Neither item IDs nor species bias participate in forward passes.
        self.it_id_emb = nn.Embedding(index.item_stats.shape[0], draft_dim)
        nn.init.zeros_(self.it_id_emb.weight)

        # Nature & Point-Bin entity tables
        self.register_buffer("nature_mods", torch.as_tensor(_NATURE_MODS_21, dtype=torch.float32))
        self.nat_enc_fc1 = nn.Linear(6, draft_dim)
        self.nat_enc_ln1 = nn.LayerNorm(draft_dim, eps=1e-5)
        self.nat_enc_fc2 = nn.Linear(draft_dim, draft_dim)
        self.nat_enc_ln2 = nn.LayerNorm(draft_dim, eps=1e-5)

        self.register_buffer("pt_bin_basis", torch.as_tensor(_build_point_bin_basis(), dtype=torch.float32))
        self.pt_bin_proj = nn.Linear(int(self.pt_bin_basis.shape[1]), self.pt_dim)
        self.pt_bin_ln = nn.LayerNorm(self.pt_dim, eps=1e-5)

        # Unified token sequence embeddings & 2-layer Pre-LN Transformer (zero dropout for exact replay)
        self.query_emb = nn.Embedding(_NUM_QUERY_ROLES, draft_dim)
        self.role_emb = nn.Embedding(_NUM_ENTITY_ROLES, draft_dim)
        self.slot_emb = nn.Embedding(6, draft_dim)
        self.mega_cnt_emb = nn.Embedding(3, draft_dim)
        for emb in (self.query_emb, self.role_emb, self.slot_emb, self.mega_cnt_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        self.meta_ln = nn.LayerNorm(draft_dim, eps=1e-5)

        self.transformer = nn.ModuleList(
            [PreLnAttnBlock(draft_dim, self.num_heads, 2 * draft_dim, dropout=0.0) for _ in range(2)]
        )
        self.tr_out_ln = nn.LayerNorm(draft_dim, eps=1e-5)

        # Clean bias-free query projections for entity dot-product heads
        self.sp_head = nn.Linear(draft_dim, draft_dim, bias=False)
        self.sp_bias = nn.Parameter(torch.zeros((self.num_legal_species,), dtype=torch.float32))
        self.sp_bias.requires_grad_(False)
        self.it_id_emb.weight.requires_grad_(False)
        self.mega_head = nn.Linear(draft_dim, draft_dim, bias=False)
        self.ab_head = nn.Linear(draft_dim, draft_dim, bias=False)
        self.mv_head = nn.Linear(draft_dim, draft_dim, bias=False)
        self.it_head = nn.Linear(draft_dim, draft_dim, bias=False)
        self.nat_head = nn.Linear(draft_dim, draft_dim, bias=False)

        # Symmetric 6-stat spread allocator (LN-balanced state fused with Transformer build_ctx)
        self.sel_state_fc = nn.Linear(13, draft_dim)
        self.sel_state_ln = nn.LayerNorm(draft_dim, eps=1e-5)
        self.stat_sel_fc1 = nn.Linear(2 * draft_dim, draft_dim)
        self.stat_sel_ln = nn.LayerNorm(draft_dim, eps=1e-5)
        self.stat_sel_out = nn.Linear(draft_dim, 6, bias=False)

        self.pt_state_fc = nn.Linear(19, draft_dim)
        self.pt_state_ln = nn.LayerNorm(draft_dim, eps=1e-5)
        self.pt_q_fc1 = nn.Linear(2 * draft_dim, draft_dim)
        self.pt_q_ln = nn.LayerNorm(draft_dim, eps=1e-5)
        self.pt_q_fc2 = nn.Linear(draft_dim, self.pt_dim, bias=False)

        # Full Lv.50 Set Encoder phi_set(m) + Attention Pooling for CORE_Z and NEMESIS_Z
        self.ally_pts_fc = nn.Linear(12, draft_dim)
        self.ally_pts_ln = nn.LayerNorm(draft_dim, eps=1e-5)
        self.ally_mon_fc = nn.Linear(8 * draft_dim, draft_dim)
        self.ally_mon_ln = nn.LayerNorm(draft_dim, eps=1e-5)
        self.core_pool_score = nn.Linear(draft_dim, 1, bias=False)
        self.core_proj = nn.Linear(draft_dim, draft_dim)
        self.core_ln = nn.LayerNorm(draft_dim, eps=1e-5)
        self.nem_pool_score = nn.Linear(draft_dim, 1, bias=False)
        self.nem_proj = nn.Linear(draft_dim, draft_dim)
        self.nem_ln = nn.LayerNorm(draft_dim, eps=1e-5)

    def compute_tables(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        it_tab = self.it_enc()
        return self.sp_enc(), self.ab_enc(), self.mv_enc(), it_tab

    def compute_nature_table(self) -> torch.Tensor:
        h = gelu_tanh(self.nat_enc_ln1(self.nat_enc_fc1(self.nature_mods)))
        return self.nat_enc_ln2(gelu_tanh(self.nat_enc_fc2(h)))

    def compute_pt_bins(self) -> torch.Tensor:
        return self.pt_bin_ln(gelu_tanh(self.pt_bin_proj(self.pt_bin_basis)))

    def _encode_tokens(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Read the query token, splitting large replay batches to limit activation memory."""
        def encode(x, m):
            for block in self.transformer:
                x = block(x, m)
            return self.tr_out_ln(x[:, 0])

        chunk_size = 4096
        if len(tokens) <= chunk_size:
            return encode(tokens, mask)
        return torch.cat([
            encode(x, m) for x, m in zip(tokens.split(chunk_size), mask.split(chunk_size), strict=True)
        ])

    def _pool_set_tokens(
        self,
        raw_toks: torch.Tensor,
        mask: torch.Tensor,
        score_layer: nn.Linear,
        proj: nn.Linear,
        ln: nn.LayerNorm,
        role_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """NaN-safe masked attention pooling over a subset of Lv.50 set vectors."""
        bsz, k, d_dim = raw_toks.shape
        if k == 0:
            return raw_toks.new_zeros((bsz, d_dim)), torch.zeros(
                (bsz,), dtype=torch.bool, device=raw_toks.device
            )
        has_any = mask.any(dim=1)
        scores = score_layer(raw_toks).squeeze(-1).masked_fill(~mask, -1e9)
        scores = torch.where(has_any.unsqueeze(1), scores, raw_toks.new_zeros((1, 1)))
        attn = F.softmax(scores, dim=-1) * mask.to(raw_toks.dtype)
        pooled = torch.bmm(attn.unsqueeze(1), raw_toks).squeeze(1)
        tok = gelu_tanh(ln(proj(pooled))) + self.role_emb.weight[role_idx]
        tok = tok * has_any.unsqueeze(-1).to(tok.dtype)
        return tok, has_any

    def _encode_builds(
        self, features, prefix, sp_tab, ab_tab, mv_tab, it_tab, nat_tab,
    ) -> torch.Tensor:
        """Encode complete builds, either flat during sampling or padded in a replay batch."""
        valid = features[prefix + "mv_mask"].unsqueeze(-1)
        moves = mv_tab[features[prefix + "mv"]]
        counts = valid.sum(dim=-2).clamp(min=1).to(mv_tab.dtype)
        mean = (moves * valid.to(mv_tab.dtype)).sum(dim=-2) / counts
        maximum = moves.masked_fill(~valid, -1e9).max(dim=-2).values
        maximum = torch.where(valid.any(dim=-2), maximum, torch.zeros_like(mean))
        points = features[prefix + "pts"].to(sp_tab.dtype)
        raw = torch.cat([
            sp_tab[features[prefix + "sp"]],
            ab_tab[features[prefix + "ab"]],
            ab_tab[features[prefix + "eff_ab"]],
            it_tab[features[prefix + "it"]],
            mean,
            maximum,
            nat_tab[features[prefix + "nat"]],
            gelu_tanh(self.ally_pts_ln(self.ally_pts_fc(points))),
        ], dim=-1)
        return gelu_tanh(self.ally_mon_ln(self.ally_mon_fc(raw)))

    def _encode_ally_raw_batch(self, allies, sp_tab, ab_tab, mv_tab, it_tab, nat_tab):
        features = pack_builds([allies], len(allies), sp_tab.device)
        return self._encode_builds(
            {k: v[0] for k, v in features.items()}, "", sp_tab, ab_tab, mv_tab, it_tab, nat_tab,
        )

    def _draft_context(
        self, meta_vec, slot_pos, mega_counts, ally_raw_buf, ally_mask_buf,
        nem_tok_buf, nem_has_buf, *, width,
    ):
        """Shared context for species scoring (9 tokens) and generation (18 tokens)."""
        bsz, _, d_dim = ally_raw_buf.shape
        device = ally_raw_buf.device
        r_w = self.role_emb.weight
        meta_base = self.meta_ln(meta_vec).to(ally_raw_buf.dtype)
        slot_idx_t = torch.as_tensor(slot_pos, dtype=torch.long, device=device)
        mega_cnt_t = torch.as_tensor(mega_counts, dtype=torch.long, device=device)
        meta_tok = (
            meta_base.expand(bsz, -1)  # One shared environment or one per row.
            + self.slot_emb.weight[slot_idx_t]
            + self.mega_cnt_emb.weight[mega_cnt_t]
            + r_w[_R_META]
        )

        # Unified 18-slot layout:
        # 0:Q, 1:META, 2:CORE_Z, 3:NEMESIS_Z, 4..8:ALLIES(5), 9:SP, 10:IT, 11:AB, 12..15:MVS(4), 16:NAT, 17:MEGA_AB
        toks = ally_raw_buf.new_zeros((bsz, width, d_dim))
        tmask = torch.zeros((bsz, width), dtype=torch.bool, device=device)
        toks[:, 1] = meta_tok
        tmask[:, 0:2] = True
        core_tok, has_core = self._pool_set_tokens(
            ally_raw_buf[:, :3],
            ally_mask_buf[:, :3],
            self.core_pool_score,
            self.core_proj,
            self.core_ln,
            _R_CORE,
        )
        toks[:, 2] = core_tok
        tmask[:, 2] = has_core
        if nem_tok_buf is not None and nem_has_buf is not None:
            toks[:, 3] = nem_tok_buf
            tmask[:, 3] = nem_has_buf
        toks[:, 4:9] = ally_raw_buf + r_w[_R_ALLY]
        tmask[:, 4:9] = ally_mask_buf
        return toks, tmask

    def encode_team_summary(
        self, packed_teams: list[str], index: TeamCatalogIndex, sp_tab: torch.Tensor
    ) -> torch.Tensor:
        """Mean effective species embedding vector across a list of teams (no grad required)."""
        cat_ids: list[int] = []
        for pk in packed_teams:
            for mon in parse_packed_team(pk):
                sid = index.helper.resolve_species(mon.species)
                if sid in index.sp_id_to_cat:
                    oit = index.helper.resolve_item(mon.item) if mon.item else ""
                    cid = index.effective_species_cat_id(sid, oit)
                    if cid > 0:
                        cat_ids.append(cid)
        if not cat_ids:
            return sp_tab.new_zeros((self.draft_dim,))
        t = torch.tensor(cat_ids, dtype=torch.long, device=sp_tab.device)
        return sp_tab[t].mean(dim=0).detach()

    def _sample_spread_batch(
        self,
        build_ctx: torch.Tensor,
        pt_bin_tab: torch.Tensor,
        inv_temp_t: torch.Tensor,
        ev_step: int,
        rng: np.random.Generator,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Vectorized symmetric 66-pt spread sampling across ``(B, D)`` build contexts."""
        b_cnt = int(build_ctx.shape[0])
        if b_cnt == 0:
            return [], []
        dev = build_ctx.device
        dtype = build_ctx.dtype
        pts = np.zeros((b_cnt, 6), dtype=np.int64)
        used = np.zeros((b_cnt, 6), dtype=bool)
        rem = np.full((b_cnt,), _TOTAL_STAT_PTS, dtype=np.int64)
        chosen_orders: list[list[int]] = [[] for _ in range(b_cnt)]
        mask_cache: dict[tuple[int, int, int], tuple[np.ndarray, int, int]] = {}
        inv_max_pt = np.float32(1.0 / float(_MAX_STAT_PT))
        inv_tot_pt = np.float32(1.0 / float(_TOTAL_STAT_PTS))
        inv_sqrt_pt = 1.0 / math.sqrt(self.pt_dim)

        for step_i in range(5):
            active = np.flatnonzero(rem > 0)
            if len(active) == 0:
                break
            act_t = torch.as_tensor(active, dtype=torch.long, device=dev)
            bctx_a = build_ctx[act_t]
            inv_t_a = inv_temp_t[act_t]
            n_a = len(active)

            alloc_norm = pts[active].astype(np.float32) * inv_max_pt
            used_a = used[active]
            used_f = used_a.astype(np.float32)
            rem_a = rem[active]
            rem_f = (rem_a.astype(np.float32) * inv_tot_pt)[:, None]

            state_13 = torch.as_tensor(
                np.concatenate([alloc_norm, used_f, rem_f], axis=1), dtype=dtype, device=dev
            )
            st_h = gelu_tanh(self.sel_state_ln(self.sel_state_fc(state_13)))
            sel_h = gelu_tanh(self.stat_sel_ln(self.stat_sel_fc1(torch.cat([bctx_a, st_h], dim=-1))))
            sel_logits = self.stat_sel_out(sel_h) * inv_t_a
            avail_mask_t = torch.as_tensor(~used_a, dtype=torch.bool, device=dev)
            chosen_stats = _sample_probs_batch(sel_logits, rng, valid_mask=avail_mask_t)

            stat_oh = np.zeros((n_a, 6), dtype=np.float32)
            stat_oh[np.arange(n_a), chosen_stats] = 1.0
            state_19 = torch.as_tensor(
                np.concatenate([alloc_norm, used_f, stat_oh, rem_f], axis=1), dtype=dtype, device=dev
            )
            st_h2 = gelu_tanh(self.pt_state_ln(self.pt_state_fc(state_19)))
            q_h = gelu_tanh(self.pt_q_ln(self.pt_q_fc1(torch.cat([bctx_a, st_h2], dim=-1))))
            q_pt = self.pt_q_fc2(q_h)
            pt_logits = ((q_pt @ pt_bin_tab.T) * inv_sqrt_pt) * inv_t_a

            pt_masks: list[np.ndarray] = []
            lo_arr = np.empty(n_a, dtype=np.int64)
            hi_arr = np.empty(n_a, dtype=np.int64)
            for k_i, r_v in enumerate(rem_a):
                ckey = (step_i, int(r_v), int(ev_step))
                cached = mask_cache.get(ckey)
                if cached is None:
                    cached = _feasible_step_pt_mask_np(step_i, int(r_v), ev_step)
                    mask_cache[ckey] = cached
                vm, lo_v, hi_v = cached
                pt_masks.append(vm)
                lo_arr[k_i] = lo_v
                hi_arr[k_i] = hi_v

            pt_mask_t = torch.as_tensor(np.stack(pt_masks, axis=0), dtype=torch.bool, device=dev)
            chosen_vals = _sample_probs_batch(pt_logits, rng, valid_mask=pt_mask_t)

            for k_i, b_i in enumerate(active):
                s_idx = int(chosen_stats[k_i])
                val = max(int(lo_arr[k_i]), min(int(hi_arr[k_i]), int(chosen_vals[k_i])))
                pts[b_i, s_idx] = val
                used[b_i, s_idx] = True
                chosen_orders[b_i].append(s_idx)
                rem[b_i] -= val

        for b_i in range(b_cnt):
            if rem[b_i] > 0:
                unused = np.flatnonzero(~used[b_i])
                if len(unused) > 0:
                    pts[b_i, int(unused[0])] = max(0, min(_MAX_STAT_PT, int(rem[b_i])))
        return pts.tolist(), chosen_orders

    @torch.no_grad()
    def precompute_draft_tables(
        self, index: TeamCatalogIndex, device: torch.device
    ) -> _DraftTables:
        """Compute entity, bin, and nature tables once per draft batch/season."""
        self.eval()
        sp_tab, ab_tab, mv_tab, it_tab = self.compute_tables()
        pt_bin_tab = self.compute_pt_bins()
        nat_tab = self.compute_nature_table()
        legal_cat_t = torch.tensor(index.legal_species_cat_idx, dtype=torch.long, device=device)
        legal_sp_mat = sp_tab[legal_cat_t]
        non_mega_items, non_mega_cats = index.non_mega_items()
        non_mega_cat_t = torch.tensor(non_mega_cats, dtype=torch.long, device=device)
        non_mega_mat = it_tab[non_mega_cat_t]
        return _DraftTables(
            sp_tab,
            ab_tab,
            mv_tab,
            it_tab,
            pt_bin_tab,
            legal_sp_mat,
            non_mega_items,
            non_mega_cats,
            non_mega_mat,
            nat_tab,
        )

    def _draft_single_slot_batch(
        self,
        index: TeamCatalogIndex,
        meta_vec: torch.Tensor,
        prev_allies_list: list[list[AllyMonState]],
        ally_raw_buf: torch.Tensor,
        ally_mask_buf: torch.Tensor,
        mega_counts: list[int],
        used_base_keys_list: list[set[str]],
        used_items_list: list[set[str]],
        ev_step: int,
        rng: np.random.Generator,
        device: torch.device,
        tables: _DraftTables,
        idx_tensors: dict[str, torch.Tensor],
        *,
        fixed_species_reqs: list[tuple[str, int, int] | None],
        orig_mons: list[ParsedMon | None],
        inv_temp: float,
        inv_exec: float,
        species_masks: np.ndarray | None = None,
        nem_tok_buf: torch.Tensor | None = None,
        nem_has_buf: torch.Tensor | None = None,
        nemesis_mons_list: list[list[AllyMonState]] | None = None,
    ) -> list[tuple[ParsedMon, DraftSlotRecord, AllyMonState, int] | None]:
        """Sample (or conditionally complete) ``B`` Pokémon slots via Skeleton-First + CORE_Z/NEMESIS_Z."""
        sp_tab, ab_tab, mv_tab, it_tab = tables.sp, tables.ab, tables.mv, tables.it
        pt_bin_tab, legal_sp_mat, nat_tab = tables.bins, tables.legal_sp, tables.nature
        non_mega_items, non_mega_cats, non_mega_mat = tables.items, tables.item_cats, tables.item_vectors
        bsz = len(prev_allies_list)

        inv_sqrt_d = 1.0 / math.sqrt(self.draft_dim)
        inv_sqrt_2 = 1.0 / math.sqrt(2.0)
        q_w = self.query_emb.weight
        r_w = self.role_emb.weight
        slot_pos_l = [max(0, min(5, len(a))) for a in prev_allies_list]
        mega_before_l = [max(0, min(2, int(m))) for m in mega_counts]
        toks, tmask = self._draft_context(
            meta_vec, slot_pos_l, mega_before_l, ally_raw_buf, ally_mask_buf,
            nem_tok_buf, nem_has_buf, width=18,
        )
        inv_role_t = sp_tab.new_full((bsz, 1), inv_temp, dtype=torch.float32)
        inv_exec_t = sp_tab.new_full((bsz, 1), inv_exec, dtype=torch.float32)
        alive = [True] * bsz

        # 0. Species Selection (role_temp)
        avail_sp_masks_l: list[list[bool]] = [[] for _ in range(bsz)]
        chosen_sp_legal_l = [0] * bsz
        sids = [""] * bsz
        sp_cat_ids = [0] * bsz
        free_sp_l = [False] * bsz
        sp_free_indices: list[int] = []
        sp_free_masks_np: list[np.ndarray] = []

        for b in range(bsz):
            req = fixed_species_reqs[b]
            if req is not None:
                sids[b], chosen_sp_legal_l[b], sp_cat_ids[b] = req
                avail_sp_masks_l[b] = [True] * self.num_legal_species
                free_sp_l[b] = False
            else:
                mrow = (
                    np.ones(self.num_legal_species, dtype=bool)
                    if species_masks is None else species_masks[b].copy()
                )
                for ubk in used_base_keys_list[b]:
                    for li in index.base_key_to_legal_indices.get(ubk, ()):
                        mrow[li] = False
                if not bool(mrow.any()):
                    alive[b] = False
                    continue
                sp_free_indices.append(b)
                sp_free_masks_np.append(mrow)
                avail_sp_masks_l[b] = mrow.tolist()
                free_sp_l[b] = True

        if sp_free_indices:
            f_t = torch.as_tensor(sp_free_indices, dtype=torch.long, device=device)
            toks[f_t, 0] = q_w[_Q_SP]
            sp_q = self.sp_head(self._encode_tokens(toks[f_t], tmask[f_t]))
            sp_logits = ((sp_q @ legal_sp_mat.T) * inv_sqrt_d) * inv_role_t[f_t]
            sp_mask_t = torch.as_tensor(np.stack(sp_free_masks_np, axis=0), dtype=torch.bool, device=device)
            picked_sp = _sample_probs_batch(sp_logits, rng, valid_mask=sp_mask_t)
            for k_i, b in enumerate(sp_free_indices):
                sp_li = int(picked_sp[k_i])
                chosen_sp_legal_l[b] = sp_li
                sids[b] = index.legal_species[sp_li]
                sp_cat_ids[b] = index.legal_species_cat_idx[sp_li]

        alive_indices = [b for b in range(bsz) if alive[b]]
        if not alive_indices:
            return [None] * bsz
        for b in alive_indices:
            used_base_keys_list[b].add(index.legal_species_base_key[chosen_sp_legal_l[b]])

        alive_t = torch.as_tensor(alive_indices, dtype=torch.long, device=device)
        chosen_sp_li_t = torch.as_tensor(chosen_sp_legal_l, dtype=torch.long, device=device)
        sp_cat_t = torch.as_tensor(sp_cat_ids, dtype=torch.long, device=device)
        toks[alive_t, 9] = sp_tab[sp_cat_t[alive_t]] + r_w[_R_SP]
        tmask[alive_t, 9] = True

        # 1. Mega Decision (role_temp)
        max_mega = int(idx_tensors["mega_valid"].shape[1])
        avail_mega_masks_l: list[list[bool]] = [[] for _ in range(bsz)]
        free_mega_l = [False] * bsz
        chosen_mega_pos_l = [0] * bsz
        mega_active: list[int] = []
        mega_mask_rows: list[list[bool]] = []
        for b in alive_indices:
            sp_li = chosen_sp_legal_l[b]
            cm_items = index.sp_cand_mega_items[sp_li]
            avail_m = [True] + [
                s not in used_items_list[b] and mega_before_l[b] < 2 for s in cm_items[1:]
            ]
            avail_mega_masks_l[b] = avail_m
            is_free_m = sum(avail_m) > 1
            free_mega_l[b] = is_free_m
            if is_free_m:
                mega_active.append(b)
                mega_mask_rows.append(
                    [avail_m[j] if j < len(avail_m) else False for j in range(max_mega)]
                )

        if mega_active:
            m_t = torch.as_tensor(mega_active, dtype=torch.long, device=device)
            toks[m_t, 0] = q_w[_Q_MEGA]
            mega_q = self.mega_head(self._encode_tokens(toks[m_t], tmask[m_t]))
            sp_li_m = chosen_sp_li_t[m_t]
            mega_mat = (
                sp_tab[idx_tensors["mega_sp_cats"][sp_li_m]]
                + it_tab[idx_tensors["mega_it_cats"][sp_li_m]]
            ) * inv_sqrt_2
            mega_logits = (
                torch.bmm(mega_mat, mega_q.unsqueeze(-1)).squeeze(-1) * inv_sqrt_d * inv_role_t[m_t]
            )
            mega_valid_t = torch.as_tensor(np.asarray(mega_mask_rows, dtype=bool), dtype=torch.bool, device=device)
            picked_m = _sample_probs_batch(mega_logits, rng, valid_mask=mega_valid_t)
            for k_i, b in enumerate(mega_active):
                chosen_mega_pos_l[b] = int(picked_m[k_i])

        eff_sp_cat_ids_l = [0] * bsz
        is_mega_l = [False] * bsz
        mega_item_ids_l = [""] * bsz
        mega_it_cat_ids_l = [index.no_item_cat_idx] * bsz
        mega_ab_cat_ids_l = [0] * bsz
        new_mega_counts_l = list(mega_before_l)
        mega_rows_idx: list[int] = []
        mega_ab_rows_idx: list[int] = []

        for b in alive_indices:
            sp_li = chosen_sp_legal_l[b]
            pos_m = chosen_mega_pos_l[b]
            mega_item_id = index.sp_cand_mega_items[sp_li][pos_m]
            mega_it_cat_id = index.sp_cand_mega_it_cats[sp_li][pos_m]
            eff_sp_cat_id = index.sp_cand_mega_sp_cats[sp_li][pos_m]
            is_mega = pos_m > 0 and bool(mega_item_id)
            mega_ab_cat_id = index.mega_ability_cat_id.get((sids[b], mega_item_id), 0) if is_mega else 0
            eff_sp_cat_ids_l[b] = eff_sp_cat_id
            is_mega_l[b] = is_mega
            mega_item_ids_l[b] = mega_item_id
            mega_it_cat_ids_l[b] = mega_it_cat_id
            mega_ab_cat_ids_l[b] = mega_ab_cat_id
            if is_mega:
                used_items_list[b].add(mega_item_id)
                new_mega_counts_l[b] = mega_before_l[b] + 1
                mega_rows_idx.append(b)
                if mega_ab_cat_id > 0:
                    mega_ab_rows_idx.append(b)

        eff_sp_t = torch.as_tensor([eff_sp_cat_ids_l[b] for b in alive_indices], dtype=torch.long, device=device)
        toks[alive_t, 9] = sp_tab[eff_sp_t] + r_w[_R_SP]
        if mega_rows_idx:
            mr_t = torch.as_tensor(mega_rows_idx, dtype=torch.long, device=device)
            mr_it_t = torch.as_tensor([mega_it_cat_ids_l[b] for b in mega_rows_idx], dtype=torch.long, device=device)
            toks[mr_t, 10] = it_tab[mr_it_t] + r_w[_R_IT]
            tmask[mr_t, 10] = True
        if mega_ab_rows_idx:
            mab_t = torch.as_tensor(mega_ab_rows_idx, dtype=torch.long, device=device)
            mab_cat_t = torch.as_tensor([mega_ab_cat_ids_l[b] for b in mega_ab_rows_idx], dtype=torch.long, device=device)
            toks[mab_t, 17] = ab_tab[mab_cat_t] + r_w[_R_MEGA_AB]
            tmask[mab_t, 17] = True

        # 2. Held Item (Skeleton-First, BEFORE Ability & Moves, role_temp)
        nm_len = len(non_mega_items)
        nm_pos_map = (
            index.non_mega_item_to_pos
            if non_mega_items is index.legal_non_mega_items
            else {it: i for i, it in enumerate(non_mega_items)}
        )
        cand_it_cat_ids_l: list[list[int]] = [[] for _ in range(bsz)]
        avail_it_masks_l: list[list[bool]] = [[] for _ in range(bsz)]
        chosen_it_pos_l = [0] * bsz
        free_it_l = [False] * bsz
        item_ids_l = [""] * bsz
        chosen_it_cat_ids_l = [index.no_item_cat_idx] * bsz
        it_active: list[int] = []
        it_masks_rows: list[np.ndarray] = []
        nm_assign: list[int] = []

        for b in alive_indices:
            if is_mega_l[b]:
                cand_it_cat_ids_l[b] = [mega_it_cat_ids_l[b]]
                avail_it_masks_l[b] = [True]
                chosen_it_pos_l[b] = 0
                free_it_l[b] = False
                item_ids_l[b] = mega_item_ids_l[b]
                chosen_it_cat_ids_l[b] = mega_it_cat_ids_l[b]
            else:
                imask = np.ones((nm_len,), dtype=bool)
                for uit in used_items_list[b]:
                    pos_nm = nm_pos_map.get(uit)
                    if pos_nm is not None and pos_nm < nm_len:
                        imask[pos_nm] = False
                if bool(imask.any()):
                    cand_it_cat_ids_l[b] = non_mega_cats
                    avail_it_masks_l[b] = imask.tolist()
                    it_active.append(b)
                    it_masks_rows.append(imask)
                    nm_assign.append(b)
                else:
                    cand_it_cat_ids_l[b] = [index.no_item_cat_idx]
                    avail_it_masks_l[b] = [True]
                    chosen_it_pos_l[b] = 0
                    item_ids_l[b] = ""
                    free_it_l[b] = False
                    chosen_it_cat_ids_l[b] = index.no_item_cat_idx
                    nm_assign.append(b)

        if it_active:
            i_t = torch.as_tensor(it_active, dtype=torch.long, device=device)
            toks[i_t, 0] = q_w[_Q_IT]
            it_q = self.it_head(self._encode_tokens(toks[i_t], tmask[i_t]))
            it_logits = (it_q @ non_mega_mat.T) * inv_sqrt_d * inv_role_t[i_t]
            it_mask_t = torch.as_tensor(np.stack(it_masks_rows, axis=0), dtype=torch.bool, device=device)
            picked_it = _sample_probs_batch(it_logits, rng, valid_mask=it_mask_t)
            for k_i, b in enumerate(it_active):
                pos_it = int(picked_it[k_i])
                chosen_it_pos_l[b] = pos_it
                it_id = non_mega_items[pos_it]
                item_ids_l[b] = it_id
                if it_id:
                    used_items_list[b].add(it_id)
                free_it_l[b] = int(it_masks_rows[k_i].sum()) > 1
                chosen_it_cat_ids_l[b] = non_mega_cats[pos_it]

        if nm_assign:
            nm_t = torch.as_tensor(nm_assign, dtype=torch.long, device=device)
            nm_it_t = torch.as_tensor([chosen_it_cat_ids_l[b] for b in nm_assign], dtype=torch.long, device=device)
            toks[nm_t, 10] = it_tab[nm_it_t] + r_w[_R_IT]
            tmask[nm_t, 10] = True

        # 3. Ability Selection (role_temp; sees eff_sp + held item)
        chosen_ab_pos_l = [0] * bsz
        free_ab_l = [False] * bsz
        ab_active = [b for b in alive_indices if len(index.sp_cand_ab_ids[chosen_sp_legal_l[b]]) > 1]
        if ab_active:
            a_t = torch.as_tensor(ab_active, dtype=torch.long, device=device)
            toks[a_t, 0] = q_w[_Q_AB]
            ab_q = self.ab_head(self._encode_tokens(toks[a_t], tmask[a_t]))
            sp_li_a = chosen_sp_li_t[a_t]
            ab_mat = ab_tab[idx_tensors["ab_cats"][sp_li_a]]
            ab_valid_a = idx_tensors["ab_valid"][sp_li_a]
            ab_logits = torch.bmm(ab_mat, ab_q.unsqueeze(-1)).squeeze(-1) * inv_sqrt_d * inv_role_t[a_t]
            picked_a = _sample_probs_batch(ab_logits, rng, valid_mask=ab_valid_a)
            for k_i, b in enumerate(ab_active):
                chosen_ab_pos_l[b] = int(picked_a[k_i])
                free_ab_l[b] = True

        ab_ids_l = [""] * bsz
        chosen_ab_cat_ids_l = [0] * bsz
        for b in alive_indices:
            sp_li = chosen_sp_legal_l[b]
            p_ab = chosen_ab_pos_l[b]
            ab_ids_l[b] = index.sp_cand_ab_ids[sp_li][p_ab]
            chosen_ab_cat_ids_l[b] = index.sp_cand_ab_cats[sp_li][p_ab]
        ab_cat_t = torch.as_tensor([chosen_ab_cat_ids_l[b] for b in alive_indices], dtype=torch.long, device=device)
        toks[alive_t, 11] = ab_tab[ab_cat_t] + r_w[_R_AB]
        tmask[alive_t, 11] = True

        # 4. Moves (Anchor move step_m==0 uses role_temp; filler moves 1..3 use exec_temp; Assault Vest masks Status)
        all_mv_cats = idx_tensors["mv_cats"][chosen_sp_li_t]
        mv_avail_mask = idx_tensors["mv_valid"][chosen_sp_li_t].clone()
        mv_is_status_t = idx_tensors["mv_is_status"][chosen_sp_li_t]
        av_mask_status_l = [False] * bsz
        av_cat = index.assault_vest_cat_id
        if av_cat >= 0:
            for b in alive_indices:
                if (not is_mega_l[b]) and chosen_it_cat_ids_l[b] == av_cat:
                    non_st = mv_avail_mask[b] & (~mv_is_status_t[b])
                    if bool(non_st.any().item()):
                        mv_avail_mask[b] = non_st
                        av_mask_status_l[b] = True

        mv_mats = mv_tab[all_mv_cats]
        picked_mv_positions_l: list[list[int]] = [[] for _ in range(bsz)]
        picked_mv_cat_ids_l: list[list[int]] = [[] for _ in range(bsz)]
        for step_m in range(4):
            mv_active = [
                b for b in alive_indices if step_m < len(index.sp_cand_mv_cats[chosen_sp_legal_l[b]])
            ]
            if not mv_active:
                break
            m_t = torch.as_tensor(mv_active, dtype=torch.long, device=device)
            toks[m_t, 0] = q_w[_Q_MV]
            mv_q = self.mv_head(self._encode_tokens(toks[m_t], tmask[m_t]))
            step_inv_t = inv_role_t[m_t] if step_m == 0 else inv_exec_t[m_t]
            mv_logits = (
                torch.bmm(mv_mats[m_t], mv_q.unsqueeze(-1)).squeeze(-1) * inv_sqrt_d * step_inv_t
            )
            picked_mv = _sample_probs_batch(mv_logits, rng, valid_mask=mv_avail_mask[m_t])
            p_mv_t = torch.as_tensor(picked_mv, dtype=torch.long, device=device)
            mv_avail_mask[m_t, p_mv_t] = False
            picked_mcs: list[int] = []
            for k_i, b in enumerate(mv_active):
                m_pos = int(picked_mv[k_i])
                mc = index.sp_cand_mv_cats[chosen_sp_legal_l[b]][m_pos]
                picked_mv_positions_l[b].append(m_pos)
                picked_mv_cat_ids_l[b].append(mc)
                picked_mcs.append(mc)
            mc_t = torch.as_tensor(picked_mcs, dtype=torch.long, device=device)
            toks[m_t, 12 + step_m] = mv_tab[mc_t] + r_w[_R_MV]
            tmask[m_t, 12 + step_m] = True

        dropped = False
        for b in alive_indices:
            if not picked_mv_positions_l[b]:
                alive[b] = False
                dropped = True
        if dropped:
            alive_indices = [b for b in range(bsz) if alive[b]]
            if not alive_indices:
                return [None] * bsz
            alive_t = torch.as_tensor(alive_indices, dtype=torch.long, device=device)

        # 5. Nature (exec_temp)
        toks[alive_t, 0] = q_w[_Q_NAT]
        nat_q = self.nat_head(self._encode_tokens(toks[alive_t], tmask[alive_t]))
        nat_logits = (nat_q @ nat_tab.T) * inv_sqrt_d * inv_exec_t[alive_t]
        picked_nat = _sample_probs_batch(nat_logits, rng)
        nat_t = torch.as_tensor(picked_nat, dtype=torch.long, device=device)
        toks[alive_t, 16] = nat_tab[nat_t] + r_w[_R_NAT]
        tmask[alive_t, 16] = True

        # 6. Symmetric 66-pt Stat Spread (exec_temp)
        toks[alive_t, 0] = q_w[_Q_BUILD]
        build_ctx = self._encode_tokens(toks[alive_t], tmask[alive_t])
        pts_l, stat_orders_l = self._sample_spread_batch(
            build_ctx, pt_bin_tab, inv_exec_t[alive_t], ev_step, rng
        )

        results: list[tuple[ParsedMon, DraftSlotRecord, AllyMonState, int] | None] = [None] * bsz
        for k_i, b in enumerate(alive_indices):
            sid = sids[b]
            sp_li = chosen_sp_legal_l[b]
            chosen_moves = [index.sp_cand_mv_ids[sp_li][p] for p in picked_mv_positions_l[b]]
            nat_idx = int(picked_nat[k_i])
            nature_name = _NATURES_21[nat_idx][0]
            pts = pts_l[k_i]
            om = orig_mons[b]
            mon = ParsedMon(
                nickname=(om.nickname or sid) if om is not None else sid,
                species=sid,
                item=item_ids_l[b],
                ability=ab_ids_l[b],
                moves=chosen_moves,
                nature=nature_name,
                points=pts,
                gender=om.gender if om is not None else "",
                shiny=om.shiny if om is not None else "",
                level=(om.level or "50") if om is not None else "50",
            )
            slot_rec = DraftSlotRecord(
                slot_idx=slot_pos_l[b],
                prev_allies=list(prev_allies_list[b]),
                mega_count_before=mega_before_l[b],
                chosen_sp_legal_idx=sp_li,
                chosen_sp_cat_id=sp_cat_ids[b],
                eff_sp_cat_id=eff_sp_cat_ids_l[b],
                avail_sp_mask=avail_sp_masks_l[b],
                cand_mega_it_cat_ids=list(index.sp_cand_mega_it_cats[sp_li]),
                cand_mega_sp_cat_ids=list(index.sp_cand_mega_sp_cats[sp_li]),
                avail_mega_mask=avail_mega_masks_l[b],
                chosen_mega_pos=chosen_mega_pos_l[b],
                is_mega=is_mega_l[b],
                mega_ab_cat_id=int(mega_ab_cat_ids_l[b]),
                cand_ab_cat_ids=list(index.sp_cand_ab_cats[sp_li]),
                chosen_ab_pos=chosen_ab_pos_l[b],
                cand_mv_cat_ids=list(index.sp_cand_mv_cats[sp_li]),
                chosen_mv_positions=picked_mv_positions_l[b],
                cand_it_cat_ids=cand_it_cat_ids_l[b],
                avail_it_mask=avail_it_masks_l[b],
                chosen_it_pos=chosen_it_pos_l[b],
                chosen_nature_idx=nat_idx,
                chosen_points=pts,
                chosen_stat_order=stat_orders_l[k_i],
                ev_step=int(ev_step),
                free_species=free_sp_l[b],
                free_mega=free_mega_l[b],
                free_ability=free_ab_l[b],
                free_moves=True,
                free_item=free_it_l[b],
                free_spread=True,
                nemesis_mons=(list(nemesis_mons_list[b]) if nemesis_mons_list is not None else []),
                av_mask_status=av_mask_status_l[b],
                cand_mv_is_status=[
                    bool(index.move_cat_is_status[mc]) for mc in index.sp_cand_mv_cats[sp_li]
                ],
            )
            eff_ab_cat_id = (
                mega_ab_cat_ids_l[b]
                if (is_mega_l[b] and mega_ab_cat_ids_l[b] > 0)
                else chosen_ab_cat_ids_l[b]
            )
            eff_st = index.compute_mon_eff_stats(
                int(eff_sp_cat_ids_l[b]),
                pts,
                nat_idx,
                index.no_item_cat_idx,
            )
            ally_state = AllyMonState(
                eff_sp_cat_id=int(eff_sp_cat_ids_l[b]),
                ab_cat_id=int(chosen_ab_cat_ids_l[b]),
                eff_ab_cat_id=int(eff_ab_cat_id),
                it_cat_id=int(chosen_it_cat_ids_l[b]),
                mv_cat_ids=tuple(picked_mv_cat_ids_l[b]),
                nature_idx=int(nat_idx),
                points=tuple(pts),
                eff_stats=eff_st,
            )
            results[b] = (mon, slot_rec, ally_state, new_mega_counts_l[b])
        return results

    def _encode_nemesis_tokens_batch(
        self,
        bsz: int,
        nemesis_mons_list: list[list[AllyMonState]] | None,
        sp_tab: torch.Tensor,
        ab_tab: torch.Tensor,
        mv_tab: torch.Tensor,
        it_tab: torch.Tensor,
        nat_tab: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Pool up to six opponent builds per draft into one permutation-invariant token."""
        if not nemesis_mons_list:
            return None, None
        flat_mons: list[AllyMonState] = []
        flat_coords: list[tuple[int, int]] = []
        if len(nemesis_mons_list) != bsz:
            raise ValueError("Expected one opponent context per draft")
        for b, nm_l in enumerate(nemesis_mons_list):
            if not nm_l:
                continue
            if len(nm_l) > _MAX_NEMESIS_MONS:
                raise ValueError("Opponent context exceeds six team members")
            for j, a in enumerate(nm_l):
                flat_coords.append((b, j))
                flat_mons.append(a)
        if not flat_mons:
            return None, None
        nem_raw_buf = sp_tab.new_zeros((bsz, _MAX_NEMESIS_MONS, self.draft_dim))
        nem_mask_buf = torch.zeros((bsz, _MAX_NEMESIS_MONS), dtype=torch.bool, device=device)
        enc = self._encode_ally_raw_batch(flat_mons, sp_tab, ab_tab, mv_tab, it_tab, nat_tab)
        nb_t = torch.as_tensor([c[0] for c in flat_coords], dtype=torch.long, device=device)
        ns_t = torch.as_tensor([c[1] for c in flat_coords], dtype=torch.long, device=device)
        nem_raw_buf[nb_t, ns_t] = enc
        nem_mask_buf[nb_t, ns_t] = True
        return self._pool_set_tokens(
            nem_raw_buf,
            nem_mask_buf,
            self.nem_pool_score,
            self.nem_proj,
            self.nem_ln,
            _R_NEMESIS,
        )

    @torch.no_grad()
    def score_species_logits_batch(
        self,
        prev_allies_list: list[list[AllyMonState]],
        mega_counts: list[int],
        index: TeamCatalogIndex,
        meta_vec: torch.Tensor,
        device: torch.device,
        *,
        nemesis_mons_list: list[list[AllyMonState]] | None = None,
        precomputed: _DraftTables | None = None,
    ) -> np.ndarray:
        """Compute ``(B, num_legal_species)`` species logits conditioned on allies, META, CORE_Z, and NEMESIS_Z."""
        bsz = len(prev_allies_list)
        if bsz == 0:
            return np.zeros((0, self.num_legal_species), dtype=np.float32)

        self.eval()
        if precomputed is None:
            precomputed = self.precompute_draft_tables(index, device)
        sp_tab, ab_tab, mv_tab, it_tab = precomputed.sp, precomputed.ab, precomputed.mv, precomputed.it
        legal_sp_mat, nat_tab = precomputed.legal_sp, precomputed.nature

        d_dim = self.draft_dim
        inv_sqrt_d = 1.0 / math.sqrt(d_dim)
        q_w = self.query_emb.weight

        ally_raw_buf = sp_tab.new_zeros((bsz, 5, d_dim))
        ally_mask_buf = torch.zeros((bsz, 5), dtype=torch.bool, device=device)
        flat_allies: list[AllyMonState] = []
        flat_coords: list[tuple[int, int]] = []
        for b, allies in enumerate(prev_allies_list):
            for j, st in enumerate(allies[:5]):
                flat_coords.append((b, j))
                flat_allies.append(st)
        if flat_allies:
            enc = self._encode_ally_raw_batch(flat_allies, sp_tab, ab_tab, mv_tab, it_tab, nat_tab)
            ab_t = torch.as_tensor([c[0] for c in flat_coords], dtype=torch.long, device=device)
            as_t = torch.as_tensor([c[1] for c in flat_coords], dtype=torch.long, device=device)
            ally_raw_buf[ab_t, as_t] = enc
            ally_mask_buf[ab_t, as_t] = True

        nem_tok_buf, nem_has_buf = self._encode_nemesis_tokens_batch(
            bsz, nemesis_mons_list, sp_tab, ab_tab, mv_tab, it_tab, nat_tab, device
        )

        slot_pos_l = [max(0, min(5, len(a))) for a in prev_allies_list]
        mega_before_l = [max(0, min(2, int(m))) for m in mega_counts]
        toks, tmask = self._draft_context(
            meta_vec, slot_pos_l, mega_before_l, ally_raw_buf, ally_mask_buf,
            nem_tok_buf, nem_has_buf, width=9,
        )
        toks[:, 0] = q_w[_Q_SP]
        sp_q = self.sp_head(self._encode_tokens(toks, tmask))
        sp_logits = (sp_q @ legal_sp_mat.T) * inv_sqrt_d
        return sp_logits.float().cpu().numpy()

    @torch.no_grad()
    def redraft_slots_batch(
        self,
        requests: list[tuple[str, list[int], bool]],
        index: TeamCatalogIndex,
        meta_vec: torch.Tensor,
        rng: np.random.Generator,
        device: torch.device,
        *,
        temperature: float = 1.0,
        exec_temp: float | None = None,
        nemesis_mons_list: list[list[AllyMonState]] | None = None,
        forced_species_list: list[str | None] | None = None,
        ev_step: int = 2,
        precomputed: _DraftTables | None = None,
    ) -> list[DraftResult | None]:
        """Batch-redesign 1 or more slots across ``B`` requests with optional Nemesis conditioning."""
        bsz = len(requests)
        if bsz == 0:
            return []
        if precomputed is None:
            precomputed = self.precompute_draft_tables(index, device)
        sp_tab, ab_tab, mv_tab, it_tab = precomputed.sp, precomputed.ab, precomputed.mv, precomputed.it
        nat_tab = precomputed.nature
        idx_tensors = index.batch_index_tensors(device)

        orig_mons_l: list[list[ParsedMon]] = [[] for _ in range(bsz)]
        unique_slots_l: list[list[int]] = [[] for _ in range(bsz)]
        keep_sp_l = [True] * bsz
        fixed_reqs_l: list[dict[int, tuple[str, int, int]]] = [{} for _ in range(bsz)]
        cur_allies_l: list[list[AllyMonState]] = [[] for _ in range(bsz)]
        used_base_keys_l: list[set[str]] = [set() for _ in range(bsz)]
        used_items_l: list[set[str]] = [set() for _ in range(bsz)]
        mega_counts = [0] * bsz
        new_mons_by_slot_l: list[dict[int, ParsedMon]] = [{} for _ in range(bsz)]
        records_l: list[list[DraftSlotRecord]] = [[] for _ in range(bsz)]

        valid_req_ids: list[int] = []
        flat_fixed_allies: list[AllyMonState] = []
        flat_fixed_coords: list[tuple[int, int]] = []

        for b, (parent_pk, slot_indices, keep_sp) in enumerate(requests):
            orig_mons = parse_packed_team(parent_pk)
            if len(orig_mons) != 6 or not slot_indices:
                continue
            unique_slots = list(dict.fromkeys(int(s) for s in slot_indices))
            if len(unique_slots) != len(slot_indices) or any(not (0 <= s < 6) for s in unique_slots):
                continue
            slot_set = set(unique_slots)

            f_allies: list[AllyMonState] = []
            f_ubk: set[str] = set()
            f_uit: set[str] = set()
            f_mc = 0
            for j, m in enumerate(orig_mons):
                if j in slot_set:
                    continue
                osid = index.helper.resolve_species(m.species)
                f_ubk.add(index.helper.base_species_key(osid))
                if m.item:
                    oit = index.helper.resolve_item(m.item)
                    f_uit.add(oit)
                    if (index.helper.items_by_id.get(oit) or {}).get("megaStone"):
                        f_mc += 1
                ally_st = index.encode_parsed_mon_ally(m)
                if ally_st is not None and len(f_allies) < 5:
                    flat_fixed_coords.append((b, len(f_allies)))
                    flat_fixed_allies.append(ally_st)
                    f_allies.append(ally_st)

            f_reqs: dict[int, tuple[str, int, int]] = {}
            bad_req = False
            if keep_sp:
                for s_idx in unique_slots:
                    sid = index.helper.resolve_species(orig_mons[s_idx].species)
                    if sid not in index.species_to_legal_idx:
                        bad_req = True
                        break
                    sp_legal_idx = index.species_to_legal_idx[sid]
                    sp_cat_id = index.legal_species_cat_idx[sp_legal_idx]
                    f_reqs[s_idx] = (sid, sp_legal_idx, sp_cat_id)
            elif forced_species_list is not None and b < len(forced_species_list) and forced_species_list[b]:
                fsid = index.helper.resolve_species(forced_species_list[b])
                if fsid not in index.species_to_legal_idx or index.helper.base_species_key(fsid) in f_ubk:
                    bad_req = True
                else:
                    sp_legal_idx = index.species_to_legal_idx[fsid]
                    sp_cat_id = index.legal_species_cat_idx[sp_legal_idx]
                    f_reqs[unique_slots[0]] = (fsid, sp_legal_idx, sp_cat_id)
            if bad_req:
                continue

            orig_mons_l[b] = orig_mons
            unique_slots_l[b] = unique_slots
            keep_sp_l[b] = bool(keep_sp)
            fixed_reqs_l[b] = f_reqs
            cur_allies_l[b] = f_allies
            used_base_keys_l[b] = f_ubk
            used_items_l[b] = f_uit
            mega_counts[b] = f_mc
            valid_req_ids.append(b)

        if not valid_req_ids:
            return [None] * bsz

        ally_raw_buf = sp_tab.new_zeros((bsz, 5, self.draft_dim))
        ally_mask_buf = torch.zeros((bsz, 5), dtype=torch.bool, device=device)
        if flat_fixed_allies:
            fixed_enc = self._encode_ally_raw_batch(
                flat_fixed_allies, sp_tab, ab_tab, mv_tab, it_tab, nat_tab
            )
            fb_t = torch.as_tensor([c[0] for c in flat_fixed_coords], dtype=torch.long, device=device)
            fs_t = torch.as_tensor([c[1] for c in flat_fixed_coords], dtype=torch.long, device=device)
            ally_raw_buf[fb_t, fs_t] = fixed_enc
            ally_mask_buf[fb_t, fs_t] = True

        nem_tok_buf, nem_has_buf = self._encode_nemesis_tokens_batch(
            bsz, nemesis_mons_list, sp_tab, ab_tab, mv_tab, it_tab, nat_tab, device
        )

        inv_temp = 1.0 / max(1e-4, float(temperature))
        inv_exec = 1.0 / max(1e-4, float(exec_temp)) if exec_temp is not None else inv_temp
        max_steps = max(len(unique_slots_l[b]) for b in valid_req_ids)
        alive = {b: True for b in valid_req_ids}

        for step_k in range(max_steps):
            step_ids = [b for b in valid_req_ids if alive[b] and step_k < len(unique_slots_l[b])]
            if not step_ids:
                break
            st_t = torch.as_tensor(step_ids, dtype=torch.long, device=device)
            step_slots = [unique_slots_l[b][step_k] for b in step_ids]
            fixed_sp_arg = [
                fixed_reqs_l[b].get(s_idx)
                for b, s_idx in zip(step_ids, step_slots)
            ]
            orig_mons_arg = [
                orig_mons_l[b][s_idx] if keep_sp_l[b] else None
                for b, s_idx in zip(step_ids, step_slots)
            ]
            step_outs = self._draft_single_slot_batch(
                index,
                meta_vec,
                [cur_allies_l[b] for b in step_ids],
                ally_raw_buf[st_t],
                ally_mask_buf[st_t],
                [mega_counts[b] for b in step_ids],
                [used_base_keys_l[b] for b in step_ids],
                [used_items_l[b] for b in step_ids],
                ev_step,
                rng,
                device,
                precomputed,
                idx_tensors,
                fixed_species_reqs=fixed_sp_arg,
                orig_mons=orig_mons_arg,
                inv_temp=inv_temp,
                inv_exec=inv_exec,
                nem_tok_buf=(nem_tok_buf[st_t] if nem_tok_buf is not None else None),
                nem_has_buf=(nem_has_buf[st_t] if nem_has_buf is not None else None),
                nemesis_mons_list=(
                    [nemesis_mons_list[b] for b in step_ids]
                    if nemesis_mons_list is not None
                    else None
                ),
            )

            next_allies: list[AllyMonState] = []
            next_coords: list[tuple[int, int]] = []
            for b, s_idx, out in zip(step_ids, step_slots, step_outs):
                if out is None:
                    alive[b] = False
                    continue
                mon, slot_rec, ally_state, new_mc = out
                slot_rec.team_slot_idx = int(s_idx)
                new_mons_by_slot_l[b][s_idx] = mon
                records_l[b].append(slot_rec)
                mega_counts[b] = new_mc
                if step_k + 1 < len(unique_slots_l[b]):
                    pos = len(cur_allies_l[b])
                    cur_allies_l[b].append(ally_state)
                    if pos < 5:
                        next_allies.append(ally_state)
                        next_coords.append((b, pos))
            if next_allies:
                enc_next = self._encode_ally_raw_batch(
                    next_allies, sp_tab, ab_tab, mv_tab, it_tab, nat_tab
                )
                nb_t = torch.as_tensor([c[0] for c in next_coords], dtype=torch.long, device=device)
                ns_t = torch.as_tensor([c[1] for c in next_coords], dtype=torch.long, device=device)
                ally_raw_buf[nb_t, ns_t] = enc_next
                ally_mask_buf[nb_t, ns_t] = True

        out_results: list[DraftResult | None] = [None] * bsz
        for b in valid_req_ids:
            if not alive[b] or len(new_mons_by_slot_l[b]) != len(unique_slots_l[b]):
                continue
            orig_mons = orig_mons_l[b]
            mons = list(orig_mons)
            for s_idx, new_mon in new_mons_by_slot_l[b].items():
                mons[s_idx] = new_mon
            packed = serialize_packed_team(mons)
            if packed == requests[b][0] or _dex_team_problems(index.helper.dex, packed):
                continue
            note = " ; ".join(
                f"{summarize_mon_set(orig_mons[s])} -> {summarize_mon_set(mons[s])}"
                for s in unique_slots_l[b]
            )
            axis = f"{'set' if keep_sp_l[b] else 'swap'}_{len(unique_slots_l[b])}"
            dr = DraftResult(
                packed=packed,
                slots=records_l[b],
                source="set_lab",
                theme_species="+".join(mons[j].species for j in unique_slots_l[b]),
                set_lab_note=note,
                set_lab_axis=axis,
            )
            out_results[b] = dr

        return out_results

    def _prepare_replay_batch(self, draft_results: list[DraftResult], device: torch.device):
        return prepare_replay_batch(draft_results, device, self.num_legal_species)

    def _replay_batch_logp_entropy(
        self,
        batch: dict[str, Any],
        meta_vec: torch.Tensor,
        sp_tab: torch.Tensor,
        ab_tab: torch.Tensor,
        mv_tab: torch.Tensor,
        it_tab: torch.Tensor,
        legal_sp_mat: torch.Tensor,
        pt_bin_tab: torch.Tensor,
        *,
        nat_tab: torch.Tensor | None = None,
        return_detailed: bool = False,
    ) -> tuple[Any, ...]:
        """Replay the sampled decisions, their valid masks and the original ally order."""
        n_batch = int(batch["n_batch"])
        n_slots = int(batch["n_slots"])
        total_logp = sp_tab.new_zeros((n_batch,))
        ent_sum = sp_tab.new_zeros((n_batch,))
        n_decs = torch.zeros((n_batch,), dtype=torch.long, device=sp_tab.device)

        if return_detailed:
            slot_body_lp = sp_tab.new_zeros((n_slots,))
            slot_total_decs = torch.zeros((n_slots,), dtype=torch.long, device=sp_tab.device)
            mv_step_lp_out = sp_tab.new_zeros((0,))
        else:
            slot_body_lp = total_logp
            slot_total_decs = n_decs
            mv_step_lp_out = total_logp

        def _make_detail() -> dict[str, torch.Tensor]:
            return {
                "slot_body_lp": slot_body_lp,
                "slot_total_decs": slot_total_decs,
                "mv_step_lp": mv_step_lp_out,
                "mv_step_slot": batch["mv_rows"],
                "mv_step_w": batch["mv_weights"],
            }

        if n_slots == 0:
            if return_detailed:
                return total_logp, ent_sum, n_decs.clamp(min=1), _make_detail()
            return total_logp, ent_sum, n_decs.clamp(min=1)
        if nat_tab is None:
            nat_tab = self.compute_nature_table()

        inv_sqrt_d = 1.0 / math.sqrt(self.draft_dim)
        inv_sqrt_2 = 1.0 / math.sqrt(2.0)
        q_w = self.query_emb.weight
        r_w = self.role_emb.weight
        d_dim = self.draft_dim

        def _acc_ce(
            logits: torch.Tensor,
            valid_mask: torch.Tensor | None,
            targets: torch.Tensor,
            dr_idx: torch.Tensor,
            weights: torch.Tensor | None = None,
            count_dr_idx: torch.Tensor | None = None,
            slot_rows: torch.Tensor | None = None,
            count_slot_rows: torch.Tensor | None = None,
            is_move: bool = False,
        ) -> torch.Tensor:
            if valid_mask is not None:
                logits = logits.masked_fill(~valid_mask, -1e9)
            lp = F.log_softmax(logits, dim=-1)
            probs = lp.exp()
            if valid_mask is not None:
                raw_ent = -(probs * lp).masked_fill(~valid_mask, 0.0).sum(dim=-1)
                k_valid = valid_mask.sum(dim=-1).to(logits.dtype)
            else:
                raw_ent = -(probs * lp).sum(dim=-1)
                k_valid = logits.new_full((logits.shape[0],), float(logits.shape[-1]))
            ent = torch.where(
                k_valid > 1.5,
                raw_ent / torch.log(k_valid.clamp(min=2.0)),
                torch.zeros_like(raw_ent),
            )
            chosen_lp = lp.gather(1, targets.unsqueeze(1)).squeeze(1)
            if weights is not None:
                total_logp.index_add_(0, dr_idx, chosen_lp * weights)
                ent_sum.index_add_(0, dr_idx, ent * weights)
                if count_dr_idx is not None and count_dr_idx.numel() > 0:
                    n_decs.index_add_(0, count_dr_idx, torch.ones_like(count_dr_idx))
                if return_detailed and slot_rows is not None and slot_rows.numel() > 0:
                    if not is_move:
                        slot_body_lp.index_add_(0, slot_rows, chosen_lp * weights)
                    if count_slot_rows is not None and count_slot_rows.numel() > 0:
                        ones_sr = torch.ones_like(count_slot_rows)
                        slot_total_decs.index_add_(0, count_slot_rows, ones_sr)
            else:
                total_logp.index_add_(0, dr_idx, chosen_lp)
                ent_sum.index_add_(0, dr_idx, ent)
                n_decs.index_add_(0, dr_idx, torch.ones_like(dr_idx))
                if return_detailed and slot_rows is not None and slot_rows.numel() > 0:
                    ones_sr = torch.ones_like(slot_rows)
                    slot_total_decs.index_add_(0, slot_rows, ones_sr)
                    if not is_move:
                        slot_body_lp.index_add_(0, slot_rows, chosen_lp)
            return chosen_lp

        # Slot-level token bank (S, D) with fixed 18-slot positions:
        # 0:Q, 1:META, 2:CORE_Z, 3:NEMESIS_Z, 4..8:ALLIES, 9:SP, 10:IT, 11:AB, 12..15:MVS, 16:NAT, 17:MEGA_AB
        meta_tok = (
            self.meta_ln(meta_vec).to(sp_tab.dtype).expand(n_slots, -1)
            + self.slot_emb.weight[batch["slot_idx"]]
            + self.mega_cnt_emb.weight[batch["mega_cnt"]]
            + r_w[_R_META]
        )
        ally_mask = batch["ally_mask"]  # (S, 5)
        ally_raw_toks = self._encode_builds(batch, "ally_", sp_tab, ab_tab, mv_tab, it_tab, nat_tab)
        ally_toks = ally_raw_toks + r_w[_R_ALLY]
        core_tok, has_core = self._pool_set_tokens(
            ally_raw_toks[:, :3],
            ally_mask[:, :3],
            self.core_pool_score,
            self.core_proj,
            self.core_ln,
            _R_CORE,
        )

        nem_mask = batch["nem_mask"]  # (slots, team members)
        if bool(nem_mask.any().item()):
            nem_raw_toks = self._encode_builds(batch, "nem_", sp_tab, ab_tab, mv_tab, it_tab, nat_tab)
            nem_tok, has_nem = self._pool_set_tokens(
                nem_raw_toks,
                nem_mask,
                self.nem_pool_score,
                self.nem_proj,
                self.nem_ln,
                _R_NEMESIS,
            )
        else:
            nem_tok = sp_tab.new_zeros((n_slots, d_dim))
            has_nem = torch.zeros((n_slots,), dtype=torch.bool, device=sp_tab.device)

        base_sp_tok = sp_tab[batch["base_sp_cat"]] + r_w[_R_SP]
        eff_sp_tok = sp_tab[batch["eff_sp_cat"]] + r_w[_R_SP]
        ab_tok = ab_tab[batch["ab_chosen_cat"]] + r_w[_R_AB]
        mv_toks = mv_tab[batch["final_mv_cats"]] + r_w[_R_MV]  # (S, 4, D)
        fm_mask = batch["final_mv_mask"]  # (S, 4)
        it_tok = it_tab[batch["chosen_it_cat"]] + r_w[_R_IT]
        nat_tok = nat_tab[batch["chosen_nat_idx"]] + r_w[_R_NAT]
        mega_ab_tok = ab_tab[batch["mega_ab_cat"]] + r_w[_R_MEGA_AB]
        slot_has_mega_ab = batch["has_mega_ab"]

        sp_rows = batch["sp_rows"]
        mega_rows = batch["mega_rows"]
        it_rows = batch["it_rows"]
        ab_rows = batch["ab_rows"]
        mv_rows = batch["mv_rows"]
        nat_rows = batch["nat_rows"]

        # A teacher sees exactly the prefix already sampled for this query.
        # Keep this order aligned with _draft_single_slot_batch.
        chunks = {}
        for tag, role, rows in (
            ("sp", _Q_SP, sp_rows),
            ("mega", _Q_MEGA, mega_rows),
            ("it", _Q_IT, it_rows),
            ("ab", _Q_AB, ab_rows),
            ("mv", _Q_MV, mv_rows),
            ("nat", _Q_NAT, nat_rows),
            ("build", _Q_BUILD, nat_rows),
        ):
            n_g = rows.numel()
            if not n_g:
                continue
            toks = sp_tab.new_zeros((n_g, 18, d_dim))
            mask = torch.zeros((n_g, 18), dtype=torch.bool, device=sp_tab.device)
            toks[:, 0] = q_w[role]
            toks[:, 1] = meta_tok[rows]
            mask[:, 0:2] = True
            toks[:, 2] = core_tok[rows]
            mask[:, 2] = has_core[rows]
            toks[:, 3] = nem_tok[rows]
            mask[:, 3] = has_nem[rows]
            toks[:, 4:9] = ally_toks[rows]
            mask[:, 4:9] = ally_mask[rows]
            if role != _Q_SP:
                toks[:, 9] = base_sp_tok[rows] if role == _Q_MEGA else eff_sp_tok[rows]
                mask[:, 9] = True
            if role in (_Q_AB, _Q_MV, _Q_NAT, _Q_BUILD):
                toks[:, 10] = it_tok[rows]
                mask[:, 10] = True
            if role in (_Q_MV, _Q_NAT, _Q_BUILD):
                toks[:, 11] = ab_tok[rows]
                mask[:, 11] = True
                toks[:, 12:16] = mv_toks[rows]
                mask[:, 12:16] = fm_mask[rows]
                if role == _Q_MV:
                    steps = torch.arange(4, device=sp_tab.device)
                    mask[:, 12:16] &= steps < batch["mv_step_idx"].unsqueeze(1)
            if role == _Q_BUILD:
                toks[:, 16] = nat_tok[rows]
                mask[:, 16] = True
            if role in (_Q_AB, _Q_MV, _Q_NAT, _Q_BUILD):
                toks[:, 17] = mega_ab_tok[rows]
                mask[:, 17] = slot_has_mega_ab[rows]
            chunks[tag] = toks, mask

        if not chunks:
            if return_detailed:
                return total_logp, ent_sum, n_decs.clamp(min=1), _make_detail()
            return total_logp, ent_sum, n_decs.clamp(min=1)

        tok_chunks, mask_chunks = zip(*chunks.values())
        all_h = self._encode_tokens(torch.cat(tok_chunks), torch.cat(mask_chunks))
        h_by_tag = dict(zip(chunks, all_h.split([len(t) for t in tok_chunks]), strict=True))

        if "sp" in h_by_tag:
            sp_q = self.sp_head(h_by_tag["sp"])
            sp_logits = (sp_q @ legal_sp_mat.T) * inv_sqrt_d
            _acc_ce(
                sp_logits, batch["sp_avail_mask"], batch["sp_targets"], batch["sp_dr_idx"], slot_rows=sp_rows
            )

        if "mega" in h_by_tag:
            mega_q = self.mega_head(h_by_tag["mega"])
            mega_mats = (sp_tab[batch["mega_sp_cats"]] + it_tab[batch["mega_it_cats"]]) * inv_sqrt_2
            mega_logits = torch.einsum("nkd,nd->nk", mega_mats, mega_q) * inv_sqrt_d
            _acc_ce(
                mega_logits, batch["mega_mask"], batch["mega_targets"], batch["mega_dr_idx"], slot_rows=mega_rows
            )

        if "ab" in h_by_tag:
            ab_q = self.ab_head(h_by_tag["ab"])
            ab_mats = ab_tab[batch["ab_cats"]]
            ab_logits = torch.einsum("nkd,nd->nk", ab_mats, ab_q) * inv_sqrt_d
            _acc_ce(
                ab_logits, batch["ab_mask"], batch["ab_targets"], batch["ab_dr_idx"], slot_rows=ab_rows
            )

        if "mv" in h_by_tag:
            mv_q = self.mv_head(h_by_tag["mv"])
            mv_logits = ((mv_q @ mv_tab.T) * inv_sqrt_d).gather(1, batch["mv_cand_cats"])
            mv_chosen_lp = _acc_ce(
                mv_logits,
                batch["mv_cand_mask"],
                batch["mv_targets"],
                batch["mv_dr_idx"],
                weights=batch["mv_weights"],
                count_dr_idx=batch["mv_cat_dr_idx"],
                slot_rows=mv_rows,
                count_slot_rows=batch["mv_cat_rows"],
                is_move=True,
            )
            if return_detailed:
                mv_step_lp_out = mv_chosen_lp

        if "it" in h_by_tag:
            it_q = self.it_head(h_by_tag["it"])
            it_logits = ((it_q @ it_tab.T) * inv_sqrt_d).gather(1, batch["it_cats"])
            _acc_ce(
                it_logits, batch["it_mask"], batch["it_targets"], batch["it_dr_idx"], slot_rows=it_rows
            )

        if "nat" in h_by_tag:
            nat_q = self.nat_head(h_by_tag["nat"])
            nat_logits = (nat_q @ nat_tab.T) * inv_sqrt_d
            _acc_ce(
                nat_logits, None, batch["nat_targets"], batch["nat_dr_idx"], slot_rows=nat_rows
            )

            build_ctx = h_by_tag["build"]
            if batch["sel_nat_row"].numel() > 0:
                sel_st = gelu_tanh(self.sel_state_ln(self.sel_state_fc(batch["sel_state_13"])))
                sel_h = gelu_tanh(
                    self.stat_sel_ln(
                        self.stat_sel_fc1(torch.cat([build_ctx[batch["sel_nat_row"]], sel_st], dim=-1))
                    )
                )
                sel_logits = self.stat_sel_out(sel_h)
                sel_slot_rows = nat_rows[batch["sel_nat_row"]]
                _acc_ce(
                    sel_logits,
                    batch["sel_avail_mask"],
                    batch["sel_targets"],
                    batch["sel_dr_idx"],
                    weights=batch["sel_weights"],
                    count_dr_idx=batch["ev_cat_dr_idx"],
                    slot_rows=sel_slot_rows,
                    count_slot_rows=batch["ev_cat_rows"],
                )

            if batch["pt_nat_row"].numel() > 0:
                pt_st = gelu_tanh(self.pt_state_ln(self.pt_state_fc(batch["pt_state_19"])))
                q_h = gelu_tanh(
                    self.pt_q_ln(
                        self.pt_q_fc1(torch.cat([build_ctx[batch["pt_nat_row"]], pt_st], dim=-1))
                    )
                )
                q_pt = self.pt_q_fc2(q_h)
                pt_logits = (q_pt @ pt_bin_tab.T) / math.sqrt(self.pt_dim)
                pt_slot_rows = nat_rows[batch["pt_nat_row"]]
                _acc_ce(
                    pt_logits,
                    batch["pt_valid_mask"],
                    batch["pt_targets"],
                    batch["pt_dr_idx"],
                    weights=batch["pt_weights"],
                    count_dr_idx=None,
                    slot_rows=pt_slot_rows,
                    count_slot_rows=None,
                )

        decs_safe = n_decs.clamp(min=1)
        if return_detailed:
            return total_logp, ent_sum / decs_safe.to(ent_sum.dtype), decs_safe, _make_detail()
        return total_logp, ent_sum / decs_safe.to(ent_sum.dtype), decs_safe

    def update_completion_bc(
        self,
        index: TeamCatalogIndex,
        meta_vec: torch.Tensor,
        packed_teams: list[str],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        rng: np.random.Generator,
        *,
        weights: list[float] | None = None,
        slot_bring_list: list[Sequence[float]] | None = None,
        slot_weights_list: list[Sequence[float]] | None = None,
        ev_step: int = 2,
        n_steps: int = 4,
        batch_size: int = 64,
        ent_coef: float = 0.01,
    ) -> dict[str, float]:
        """Train masked team completion with optional per-team and per-slot weights."""
        drs: list[DraftResult] = []
        ws: list[float] = []
        zero_weight_slots = 0
        for idx_i, pk in enumerate(packed_teams):
            sb_i = (
                slot_bring_list[idx_i]
                if (slot_bring_list is not None and idx_i < len(slot_bring_list))
                else None
            )
            sw_i = (
                slot_weights_list[idx_i]
                if (slot_weights_list is not None and idx_i < len(slot_weights_list))
                else None
            )
            dr = encode_team_as_draft_result(
                pk,
                index,
                rng,
                ev_step=ev_step,
                slot_bring=sb_i,
                slot_weights=sw_i,
                keep_core_order=(sb_i is not None),
            )
            if dr is not None and dr.slots:
                zero_weight_slots += sum(1 for sr in dr.slots if sr.slot_bc_weight <= 0.0)
                if any(sr.slot_bc_weight > 0.0 for sr in dr.slots):
                    drs.append(dr)
                    w_i = float(weights[idx_i]) if (weights is not None and idx_i < len(weights)) else 1.0
                    ws.append(max(0.0, w_i))

        if not drs:
            return {
                "bc_loss": 0.0,
                "bc_entropy": 0.0,
                "bc_samples": 0,
                "bc_zero_weight_slots": zero_weight_slots,
            }

        total_weight = sum(ws)
        ws = [w / total_weight for w in ws] if total_weight > 0.0 else [1.0 / len(ws)] * len(ws)

        self.train()
        legal_cat_t = torch.tensor(index.legal_species_cat_idx, dtype=torch.long, device=device)
        meta_d = meta_vec.detach().to(device)
        ent_w = float(ent_coef)
        bs = max(1, min(int(batch_size), len(drs)))
        last_bc = 0.0
        last_ent = 0.0

        def _slot_nll(
            mb_drs: list[DraftResult],
            mb_team_ws: list[float],
            sp_tab: torch.Tensor,
            ab_tab: torch.Tensor,
            mv_tab: torch.Tensor,
            it_tab: torch.Tensor,
            legal_sp_mat: torch.Tensor,
            pt_bin_tab: torch.Tensor,
            nat_tab: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            mb_batch = self._prepare_replay_batch(mb_drs, device)
            _, ent_vec, _, det = self._replay_batch_logp_entropy(
                mb_batch,
                meta_d,
                sp_tab,
                ab_tab,
                mv_tab,
                it_tab,
                legal_sp_mat,
                pt_bin_tab,
                nat_tab=nat_tab,
                return_detailed=True,
            )
            s_lp = det["slot_body_lp"].clone()
            if det["mv_step_lp"].numel() > 0:
                s_lp.index_add_(0, det["mv_step_slot"], det["mv_step_lp"] * det["mv_step_w"])
            s_decs = det["slot_total_decs"].clamp(min=1).to(s_lp.dtype)
            flat_sw = [
                float(mb_team_ws[di]) * max(0.0, float(sr.slot_bc_weight))
                for di, dr in enumerate(mb_drs)
                for sr in dr.slots
            ]
            sw_t = torch.as_tensor(flat_sw, dtype=s_lp.dtype, device=device)
            sw_sum = sw_t.sum()
            if float(sw_sum.detach().item()) <= 1e-12:
                return sp_tab.new_zeros(()), ent_vec.mean()
            sw_t = sw_t / sw_sum
            tw_t = torch.as_tensor(mb_team_ws, dtype=ent_vec.dtype, device=device)
            tw_t = tw_t / tw_t.sum().clamp(min=1e-12)
            return (-(s_lp / s_decs) * sw_t).sum(), (ent_vec * tw_t).sum()

        for _ in range(max(1, int(n_steps))):
            sp_tab, ab_tab, mv_tab, it_tab = self.compute_tables()
            pt_bin_tab = self.compute_pt_bins()
            nat_tab = self.compute_nature_table()
            legal_sp_mat = sp_tab[legal_cat_t]

            if bs < len(drs):
                p_np = np.asarray(ws, dtype=np.float64)
                p_np /= p_np.sum()
                pick_idx = rng.choice(len(drs), size=bs, replace=True, p=p_np).tolist()
                mb_drs = [drs[j] for j in pick_idx]
                mb_ws = [1.0 / float(len(mb_drs))] * len(mb_drs)
            else:
                mb_drs = drs
                mb_ws = ws
            bc_loss, mean_ent = _slot_nll(
                mb_drs, mb_ws, sp_tab, ab_tab, mv_tab, it_tab, legal_sp_mat, pt_bin_tab, nat_tab
            )

            loss = bc_loss - ent_w * mean_ent

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            optimizer.step()
            last_bc = float(bc_loss.item())
            last_ent = float(mean_ent.item())

        return {
            "bc_loss": round(last_bc, 4),
            "bc_entropy": round(last_ent, 4),
            "bc_samples": len(drs),
            "bc_zero_weight_slots": zero_weight_slots,
        }


def load_drafter_state_remapped(
    drafter: NeuralTeamDrafter,
    payload: dict[str, Any],
    index: TeamCatalogIndex,
    *,
    source_legal_species: list[str] | None = None,
    source_item_ids: list[str] | None = None,
) -> bool:
    """Load ``drafter.pt`` payload with name-based remapping of ``sp_bias``/``it_id_emb`` across regulations."""
    ckpt_ver = int(payload.get("drafter_version", 1))
    if ckpt_ver != DRAFTER_VERSION:
        raise ValueError(f"Unsupported drafter checkpoint version {ckpt_ver} != {DRAFTER_VERSION}")

    old_sd = payload["state_dict"]
    new_sd = drafter.state_dict()
    old_legal = source_legal_species if source_legal_species is not None else payload.get("legal_species_ids")
    old_items = source_item_ids if source_item_ids is not None else payload.get("item_ids")
    new_legal = list(index.legal_species)
    new_items = list(getattr(index, "item_ids", index.catalog["item_ids"]))

    fresh_suffixes = (".stats", ".text", ".text_emb")
    def _is_fresh_buf(k: str) -> bool:
        return k.endswith(fresh_suffixes)

    shape_mismatch = any(
        (not _is_fresh_buf(k))
        and k in old_sd
        and k in new_sd
        and tuple(old_sd[k].shape) != tuple(new_sd[k].shape)
        for k in new_sd
    )
    ids_differ = (
        (old_legal is not None and list(old_legal) != new_legal)
        or (old_items is not None and list(old_items) != new_items)
    )

    if not shape_mismatch and not ids_differ:
        merged = dict(old_sd)
        for k, v in new_sd.items():
            if _is_fresh_buf(k):
                merged[k] = v
        drafter.load_state_dict(merged, strict=True)
        return True

    if old_legal is None or old_items is None:
        raise ValueError(
            "Drafter checkpoint catalog differs from target TeamCatalogIndex and has no "
            "'legal_species_ids'/'item_ids'; pass source_legal_species/source_item_ids explicitly."
        )

    out_sd: dict[str, torch.Tensor] = {}
    remap = {"sp_bias": (old_legal, new_legal), "it_id_emb.weight": (old_items, new_items)}
    for k, tgt in new_sd.items():
        if _is_fresh_buf(k):
            out_sd[k] = tgt.clone()
            continue
        if k in remap:
            old_ids, new_ids = remap[k]
            src = {str(name).strip().lower(): i for i, name in enumerate(old_ids)}
            old_t = old_sd.get(k)
            remapped = torch.zeros_like(tgt)
            if old_t is not None:
                pairs = [
                    (src[key], j)
                    for j, name in enumerate(new_ids)
                    if (key := str(name).strip().lower()) in src
                ]
                if pairs:
                    oi, ni = zip(*pairs)
                    remapped[list(ni)] = old_t[list(oi)].to(tgt)
            out_sd[k] = remapped
            continue
        if k in old_sd and tuple(old_sd[k].shape) == tuple(tgt.shape):
            out_sd[k] = old_sd[k].to(dtype=tgt.dtype, device=tgt.device)
        else:
            raise ValueError(
                f"Cannot remap drafter key {k!r}: "
                f"old={tuple(old_sd[k].shape) if k in old_sd else None}, new={tuple(tgt.shape)}"
            )

    drafter.load_state_dict(out_sd, strict=True)
    return True

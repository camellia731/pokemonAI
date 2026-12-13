"""Search teaching examples, compressed action rows, and replay windows."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import torch


@dataclasses.dataclass
class SearchDistillStep:
    """Single recorded decision step from fair 1-ply search self-play."""

    ids: np.ndarray  # (12, 7) int16
    mon_feat: np.ndarray  # (12, 72) float16
    global_feat: np.ndarray  # (53,) float16
    action_meta: np.ndarray  # (K, 5) int8
    action_calc: np.ndarray  # (K, 20) float16
    valid_mask: np.ndarray  # (K,) bool
    target_probs: np.ndarray  # (K,) float32
    teacher_top1: int
    search_top1: int
    used_search: int
    overrode_prior: int
    preview: int
    root_value: float
    foe_item: np.ndarray  # (6,) int16
    foe_ability: np.ndarray  # (6,) int16
    foe_moves: np.ndarray  # (6, 4) int16
    teacher_logits: np.ndarray | None = None  # (K,) float32
    teacher_value: float | None = None
    foe_spread: np.ndarray | None = None


# Each decision has one state but a variable number of actions. Keep a single
# schema for finalization, worker merging, NPZ persistence and tensor upload.
_OBS = {
    "ids": np.int16, "mon_feat": np.float16, "global_feat": np.float16,
}
_TARGET = {
    "action_len": np.int64, "teacher_top1": np.int64, "search_top1": np.int64,
    "used_search": np.int64, "overrode_prior": np.int64, "preview": np.int64,
    "value_target": np.float32, "aux_target": np.float32,
    "foe_item": np.int16, "foe_spread": np.int16, "foe_ability": np.int16, "foe_moves": np.int16,
}
_ACTION = {
    "action_meta": np.int8, "action_calc": np.float16,
    "valid_mask_flat": bool, "target_probs_flat": np.float32,
}
_FIELDS = {**_OBS, **_ACTION, **_TARGET}
# Older cross-version buffers may include complete teacher predictions.
_CACHED = ("teacher_logits_flat", "teacher_value")


class SearchDistillBuffer:
    """Build episodes on CPU, then train on immutable arrays."""

    def __init__(self, obs_version: int = 1) -> None:
        self.obs_version = int(obs_version)
        self._pending = {name: [] for name in (*_FIELDS, *_CACHED)}
        for name in self._pending:
            setattr(self, name, None)
        self.action_start: np.ndarray | None = None
        self.clear_device()

    @property
    def size(self) -> int:
        return len(self.used_search if self.used_search is not None else self._pending["used_search"])

    def add_episode(
        self,
        steps: list[SearchDistillStep],
        winner_side_int: int | None,
        my_side_int: int,
        final_global_feat: np.ndarray | None = None,
        value_z_blend: float = 0.5,
    ) -> None:
        if not steps:
            return
        if self.action_start is not None:
            raise RuntimeError("Cannot append to a finalized replay buffer")
        z = 0.0 if winner_side_int is None else (1.0 if winner_side_int == my_side_int else -1.0)
        n = len(steps)
        blend = float(np.clip(value_z_blend, 0.0, 1.0))

        fg = (
            steps[-1].global_feat.astype(np.float32)
            if final_global_feat is None
            else final_global_feat.astype(np.float32)
        )
        own_alive_norm = float(np.clip(float(fg[6]) * 2.0 - 1.0, -1.0, 1.0))
        alive_diff = float(np.clip(float(fg[6]) - float(fg[7]), -1.0, 1.0))
        hp_diff = float(np.clip(float(fg[8]) - float(fg[9]), -1.0, 1.0))

        for t, st in enumerate(steps):
            v_tgt = float(np.clip(blend * z + (1.0 - blend) * float(st.root_value), -1.0, 1.0))
            rem_norm = float(np.clip((n - 1 - t) / 20.0, 0.0, 1.0)) * 2.0 - 1.0
            aux = np.array(
                [own_alive_norm, alive_diff, hp_diff, rem_norm],
                dtype=np.float32,
            )

            rows = self._pending
            for key in ("ids", "mon_feat", "global_feat", "action_meta", "action_calc",
                        "teacher_top1", "search_top1", "used_search", "overrode_prior",
                        "preview", "foe_item", "foe_ability", "foe_moves"):
                rows[key].append(getattr(st, key))
            rows["valid_mask_flat"].append(st.valid_mask)
            rows["target_probs_flat"].append(st.target_probs)
            rows["action_len"].append(len(st.valid_mask))
            rows["value_target"].append(v_tgt)
            rows["aux_target"].append(aux)
            rows["foe_spread"].append(st.foe_spread if st.foe_spread is not None else np.full((6, 7), -1, np.int16))
            if st.teacher_logits is not None and st.teacher_value is not None:
                rows["teacher_logits_flat"].append(st.teacher_logits)
                rows["teacher_value"].append(st.teacher_value)

    def _index_actions(self) -> None:
        self.action_start = np.zeros_like(self.action_len)
        self.action_start[1:] = np.cumsum(self.action_len[:-1])

    def finalize(self) -> None:
        if self.action_start is not None:
            return
        if not self.size:
            raise ValueError("Cannot finalize empty SearchDistillBuffer")
        for key, dtype in _FIELDS.items():
            combine = np.concatenate if key in _ACTION else np.asarray
            setattr(self, key, combine(self._pending[key], dtype=dtype))
        if len(self._pending["teacher_value"]) == self.size:
            self.teacher_logits_flat = np.concatenate(self._pending["teacher_logits_flat"], dtype=np.float32)
            self.teacher_value = np.asarray(self._pending["teacher_value"], dtype=np.float32)
        self._index_actions()
        self._pending.clear()

    def to_numpy_dict(self) -> dict[str, np.ndarray]:
        if not self.size:
            return {}
        self.finalize()
        arrays = {"obs_version": np.asarray([self.obs_version], dtype=np.int16)}
        arrays.update({k: getattr(self, k) for k in _FIELDS})
        if self.teacher_value is not None:
            arrays.update({k: getattr(self, k) for k in _CACHED})
        return arrays

    @classmethod
    def from_numpy_dicts(cls, dicts: list[dict[str, np.ndarray]]) -> SearchDistillBuffer:
        """Merge finalized worker NumPy dictionaries into one contiguous ``SearchDistillBuffer``."""
        non_empty = [d for d in dicts if d and len(d.get("used_search", ())) > 0]
        if not non_empty:
            raise ValueError("Cannot merge empty SearchDistillBuffer chunks")
        obs_versions = {int(d["obs_version"][0]) if "obs_version" in d else 1 for d in non_empty}
        if len(obs_versions) != 1:
            raise ValueError(f"Cannot merge SearchDistillBuffer chunks with mixed obs_versions: {obs_versions}")
        buf = cls(obs_version=next(iter(obs_versions)))
        fields = list(_FIELDS)
        if all(all(key in d for key in _CACHED) for d in non_empty):
            fields.extend(_CACHED)
        for key in fields:
            if key == "foe_spread":
                # Buffer snapshots before spread supervision lack this column.
                parts = [d[key] if key in d else np.full((len(d["ids"]), 6, 7), -1, np.int16)
                         for d in non_empty]
            else:
                parts = [d[key] for d in non_empty]
            setattr(buf, key, parts[0] if len(parts) == 1 else np.concatenate(parts))
        buf._index_actions()
        return buf

    def save_npz(self, path: str | Path) -> None:
        """Persist finalized CSR NumPy arrays to an uncompressed ``.npz`` archive."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(p), **self.to_numpy_dict())

    @classmethod
    def load_npz_dict(cls, path: str | Path) -> dict[str, np.ndarray]:
        """Load serialized buffer NumPy dict from ``.npz`` for replay-window merging."""
        with np.load(str(path), allow_pickle=False) as z:
            return {k: np.asarray(z[k]) for k in z.files}

    def _tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        # Optional teacher logits are read once in the trainer, never by minibatch.
        return {k: torch.as_tensor(getattr(self, k), device=device)
                for k in (*_FIELDS, "action_start")}

    def to_device(self, device: torch.device) -> None:
        self._gpu = self._tensors(device)
        self._gpu_device = device

    def clear_device(self) -> None:
        self._gpu = None
        self._gpu_device = None

    def gather_minibatch(self, mb_idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor | int]:
        """Gather on the cached device or take CPU slices before uploading."""
        g = self._gpu if self._gpu_device == device else self._tensors(torch.device("cpu"))
        source = g["ids"].device
        lens_np = self.action_len[mb_idx]
        total_rows = int(lens_np.sum())
        max_k = int(lens_np.max())
        idx_t = torch.as_tensor(mb_idx, dtype=torch.long, device=source)
        bsz = int(idx_t.shape[0])
        starts_t = g["action_start"][idx_t]
        lens_t = g["action_len"][idx_t]
        group_idx = torch.repeat_interleave(
            torch.arange(bsz, dtype=torch.long, device=source),
            lens_t,
            output_size=total_rows,
        )
        prefix = torch.cumsum(lens_t, dim=0) - lens_t
        cand_col = torch.arange(total_rows, dtype=torch.long, device=source) - prefix[group_idx]
        row_offsets = starts_t[group_idx] + cand_col

        target_probs = torch.zeros((bsz, max_k), dtype=torch.float32, device=source)
        target_probs[group_idx, cand_col] = g["target_probs_flat"][row_offsets]

        batch = {
            "ids": g["ids"][idx_t].long(),
            "mon_feat": g["mon_feat"][idx_t].float(),
            "global_feat": g["global_feat"][idx_t].float(),
            "action_meta": g["action_meta"][row_offsets].long(),
            "action_calc": g["action_calc"][row_offsets].float(),
            "valid_flat": g["valid_mask_flat"][row_offsets],
            "group_idx": group_idx,
            "cand_col": cand_col,
            "cand_len": lens_t,
            "target_probs": target_probs,
            "teacher_top1": g["teacher_top1"][idx_t],
            "search_top1": g["search_top1"][idx_t],
            "used_search": g["used_search"][idx_t],
            "overrode_prior": g["overrode_prior"][idx_t],
            "preview": g["preview"][idx_t],
            "value_target": g["value_target"][idx_t],
            "aux_target": g["aux_target"][idx_t],
            "foe_item": g["foe_item"][idx_t].long(),
            "foe_spread": g["foe_spread"][idx_t],
            "foe_ability": g["foe_ability"][idx_t].long(),
            "foe_moves": g["foe_moves"][idx_t].long(),
            "idx_t": idx_t,
            "row_offsets": row_offsets,
            "max_k": max_k,
        }
        if source != device:
            return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        return batch

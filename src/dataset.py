"""RAM-safe shard storage and stateful truncated-BPTT sequence loader."""
from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .encoding import (
    CONT_MIRROR_NEGATE_INDICES,
    CSTICK_MIRROR_MAP,
    NUM_CSTICK_CLASSES,
    EncodingSpec,
)


class UltimateSequenceStore:
    """Concatenates a bounded group of ``.pt`` shards into flat CPU tensors."""

    ARRAY_KEYS = (
        "cont", "self_status", "opp_status", "self_motion", "opp_motion",
        "self_char", "opp_char", "stage_idx",
        "prev_btn", "prev_main", "prev_cstick",
        "tgt_btn", "tgt_main", "tgt_cstick",
        "valid_mask",
    )

    def __init__(self, shard_paths: Sequence[Path]):
        if not shard_paths:
            raise ValueError("UltimateSequenceStore requires at least one shard path")
        chunks: Dict[str, List[torch.Tensor]] = {k: [] for k in self.ARRAY_KEYS}
        chunks["sample_weight"] = []
        chunks["btn_weight"] = []
        starts: List[Tuple[int, int]] = []
        offset = 0
        self.model_config: Dict[str, int] = {}

        for sp in shard_paths:
            blob = torch.load(sp, map_location="cpu", weights_only=False)
            if not self.model_config and isinstance(blob.get("meta"), dict):
                self.model_config = dict(blob["meta"].get("model_config", {}))
            rs = blob["replay_starts"].to(torch.int64).tolist()
            n_sp = int(rs[-1])
            for k in self.ARRAY_KEYS:
                chunks[k].append(blob[k])
            if "sample_weight" in blob:
                chunks["sample_weight"].append(blob["sample_weight"].to(torch.float32))
            else:
                chunks["sample_weight"].append(torch.ones((n_sp,), dtype=torch.float32))
            if "btn_weight" in blob:
                chunks["btn_weight"].append(blob["btn_weight"].to(torch.float32))
            else:
                chunks["btn_weight"].append(torch.ones((n_sp,), dtype=torch.float32))
            for i in range(len(rs) - 1):
                s = offset + int(rs[i])
                e = offset + int(rs[i + 1])
                if e > s:
                    starts.append((s, e))
            offset += n_sp
            del blob

        self.data: Dict[str, torch.Tensor] = {k: torch.cat(v, dim=0) for k, v in chunks.items()}
        self.trajectories: List[Tuple[int, int]] = starts
        self.num_frames: int = offset
        self.num_trajectories: int = len(starts)

    def release(self) -> None:
        self.data.clear()
        self.trajectories.clear()
        gc.collect()


def list_shards(shard_dir: Path) -> List[Path]:
    return sorted(Path(shard_dir).glob("shard_*.pt"))


def iter_shard_groups(
    shard_paths: Sequence[Path],
    max_shards_in_ram: int = 32,
    *,
    shuffle: bool = True,
    seed: int = 0,
) -> Iterator[List[Path]]:
    """Yield bounded shard groups so training stays well under 13.8 GB RAM."""
    paths = list(shard_paths)
    if shuffle:
        random.Random(int(seed)).shuffle(paths)
    g = max(1, int(max_shards_in_ram))
    for i in range(0, len(paths), g):
        yield paths[i:i + g]


def apply_horizontal_mirror(
    batch: Dict[str, torch.Tensor],
    mirror_mask: torch.Tensor,
    main_mirror_map: torch.Tensor,
    cstick_mirror_map: torch.Tensor,
    main_pad_idx: int,
    cstick_pad_idx: int,
) -> Dict[str, torch.Tensor]:
    """Mirror selected batch rows horizontally (exact involution)."""
    if not torch.any(mirror_mask):
        return batch
    neg_idx = torch.tensor(CONT_MIRROR_NEGATE_INDICES, dtype=torch.long, device=batch["cont"].device)
    cont = batch["cont"].clone()
    rows = torch.nonzero(mirror_mask, as_tuple=False).squeeze(-1)
    cont[rows[:, None], :, neg_idx] = -cont[rows[:, None], :, neg_idx]

    out = dict(batch)
    out["cont"] = cont

    for key in ("prev_main", "tgt_main"):
        t = batch[key].clone()
        sub = t[rows]
        valid = sub < main_pad_idx
        mapped = sub.clone()
        mapped[valid] = main_mirror_map[sub[valid]]
        t[rows] = mapped
        out[key] = t

    for key in ("prev_cstick", "tgt_cstick"):
        t = batch[key].clone()
        sub = t[rows]
        valid = sub < cstick_pad_idx
        mapped = sub.clone()
        mapped[valid] = cstick_mirror_map[sub[valid]]
        t[rows] = mapped
        out[key] = t
    return out


class StatefulSequenceLoader:
    """Streams ``batch_size`` concurrent trajectories chronologically in ``seq_len`` chunks.

    Each yielded batch contains:
      * ``cont``: float32[B, L, cont_dim]
      * categorical tensors: int64[B, L]
      * ``loss_mask``: float32[B, L] (0 on padding, SD-masked frames, and post-reset burn-in)
      * ``resets``: bool[B] (True where the slot started a fresh trajectory -> zero GRU ``hx``)
      * ``mirror_mask``: bool[B] (consistent per trajectory for clean temporal continuity!)
    """

    def __init__(
        self,
        store: UltimateSequenceStore,
        spec: EncodingSpec,
        *,
        batch_size: int = 64,
        seq_len: int = 128,
        burn_in_frames: int = 16,
        mirror_prob: float = 0.5,
        opp_delay_frames: int = 0,
        shuffle: bool = True,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ):
        self.store = store
        self.spec = spec
        self.batch_size = min(int(batch_size), max(1, store.num_trajectories))
        self.seq_len = int(seq_len)
        self.burn_in_frames = int(burn_in_frames)
        self.mirror_prob = float(mirror_prob)
        self.opp_delay_frames = max(0, int(opp_delay_frames))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.device = torch.device(device)

        self._main_mirror_t = torch.tensor(spec.stick_mirror_map, dtype=torch.long, device=self.device)
        self._cstick_mirror_t = torch.tensor(CSTICK_MIRROR_MAP, dtype=torch.long, device=self.device)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        rng = random.Random(self.seed)
        order = list(self.store.trajectories)
        if not order:
            return
        if self.shuffle:
            rng.shuffle(order)

        b = self.batch_size
        L = self.seq_len
        cursor_idx = 0

        # Per-slot active trajectory state: (start, end, pos, is_new, mirrored)
        slots: List[Optional[Tuple[int, int, int, bool, bool]]] = [None] * b

        def _assign(slot: int) -> bool:
            nonlocal cursor_idx
            if cursor_idx >= len(order):
                slots[slot] = None
                return False
            s, e = order[cursor_idx]
            cursor_idx += 1
            mir = (self.mirror_prob > 0.0) and (rng.random() < self.mirror_prob)
            slots[slot] = (s, e, s, True, mir)
            return True

        for i in range(b):
            _assign(i)

        data = self.store.data
        while any(sl is not None for sl in slots):
            cont = torch.zeros((b, L, data["cont"].shape[-1]), dtype=torch.float32)
            self_status = torch.zeros((b, L), dtype=torch.long)
            opp_status = torch.zeros((b, L), dtype=torch.long)
            self_motion = torch.zeros((b, L), dtype=torch.long)
            opp_motion = torch.zeros((b, L), dtype=torch.long)
            self_char = torch.zeros((b, L), dtype=torch.long)
            opp_char = torch.zeros((b, L), dtype=torch.long)
            stage_idx = torch.zeros((b, L), dtype=torch.long)
            prev_btn = torch.full((b, L), self.spec.btn_pad_idx, dtype=torch.long)
            prev_main = torch.full((b, L), self.spec.main_pad_idx, dtype=torch.long)
            prev_cstick = torch.full((b, L), self.spec.cstick_pad_idx, dtype=torch.long)
            tgt_btn = torch.zeros((b, L), dtype=torch.long)
            tgt_main = torch.zeros((b, L), dtype=torch.long)
            tgt_cstick = torch.zeros((b, L), dtype=torch.long)
            loss_mask = torch.zeros((b, L), dtype=torch.float32)
            sample_weight = torch.ones((b, L), dtype=torch.float32)
            btn_weight = torch.ones((b, L), dtype=torch.float32)
            resets = torch.zeros((b,), dtype=torch.bool)
            mirror_mask = torch.zeros((b,), dtype=torch.bool)

            for i in range(b):
                sl = slots[i]
                if sl is None:
                    resets[i] = True
                    continue
                s, e, pos, is_new, mir = sl
                resets[i] = is_new
                mirror_mask[i] = mir
                take = min(L, e - pos)
                end_pos = pos + take

                if self.opp_delay_frames > 0:
                    ts = torch.arange(pos, end_pos, dtype=torch.long)
                    td = torch.clamp(ts - self.opp_delay_frames, min=s)
                    c_t = data["cont"][ts].to(torch.float32)
                    c_d = data["cont"][td].to(torch.float32)
                    c_out = c_t.clone()
                    # Replace opponent fighter block + opponent-relative features (exact parity with live split delay).
                    c_out[:, 20:40] = c_d[:, 20:40]
                    sx = c_t[:, 0] * 100.0
                    sy = c_t[:, 1] * 100.0
                    ox = c_d[:, 20] * 100.0
                    oy = c_d[:, 21] * 100.0
                    dx = ox - sx
                    dy = oy - sy
                    c_out[:, 40] = dx / 100.0
                    c_out[:, 41] = dy / 100.0
                    c_out[:, 42] = torch.hypot(dx, dy) / 100.0
                    c_out[:, 45] = c_d[:, 45]
                    c_out[:, 46] = c_d[:, 46]
                    if c_out.shape[-1] >= 54:
                        c_out[:, 49] = c_d[:, 49]
                        c_out[:, 52] = ((c_d[:, 49] > 0.5) & (oy > sy + 5.0)).to(torch.float32)
                    cont[i, :take] = c_out.to(torch.float16).to(torch.float32)
                    self_status[i, :take] = data["self_status"][pos:end_pos].to(torch.long)
                    opp_status[i, :take] = data["opp_status"][td].to(torch.long)
                    self_motion[i, :take] = data["self_motion"][pos:end_pos].to(torch.long)
                    opp_motion[i, :take] = data["opp_motion"][td].to(torch.long)
                else:
                    cont[i, :take] = data["cont"][pos:end_pos].to(torch.float32)
                    self_status[i, :take] = data["self_status"][pos:end_pos].to(torch.long)
                    opp_status[i, :take] = data["opp_status"][pos:end_pos].to(torch.long)
                    self_motion[i, :take] = data["self_motion"][pos:end_pos].to(torch.long)
                    opp_motion[i, :take] = data["opp_motion"][pos:end_pos].to(torch.long)
                self_char[i, :take] = data["self_char"][pos:end_pos].to(torch.long)
                opp_char[i, :take] = data["opp_char"][pos:end_pos].to(torch.long)
                stage_idx[i, :take] = data["stage_idx"][pos:end_pos].to(torch.long)
                prev_btn[i, :take] = data["prev_btn"][pos:end_pos].to(torch.long)
                prev_main[i, :take] = data["prev_main"][pos:end_pos].to(torch.long)
                prev_cstick[i, :take] = data["prev_cstick"][pos:end_pos].to(torch.long)
                tgt_btn[i, :take] = data["tgt_btn"][pos:end_pos].to(torch.long)
                tgt_main[i, :take] = data["tgt_main"][pos:end_pos].to(torch.long)
                tgt_cstick[i, :take] = data["tgt_cstick"][pos:end_pos].to(torch.long)
                vm = data["valid_mask"][pos:end_pos].to(torch.float32)
                if is_new and self.burn_in_frames > 0:
                    bi = min(take, self.burn_in_frames)
                    vm[:bi] = 0.0
                loss_mask[i, :take] = vm
                sample_weight[i, :take] = data["sample_weight"][pos:end_pos].to(torch.float32)
                btn_weight[i, :take] = data["btn_weight"][pos:end_pos].to(torch.float32)

                if end_pos >= e:
                    _assign(i)
                else:
                    slots[i] = (s, e, end_pos, False, mir)

            batch = {
                "cont": cont.to(self.device),
                "self_status": self_status.to(self.device),
                "opp_status": opp_status.to(self.device),
                "self_motion": self_motion.to(self.device),
                "opp_motion": opp_motion.to(self.device),
                "self_char": self_char.to(self.device),
                "opp_char": opp_char.to(self.device),
                "stage_idx": stage_idx.to(self.device),
                "prev_btn": prev_btn.to(self.device),
                "prev_main": prev_main.to(self.device),
                "prev_cstick": prev_cstick.to(self.device),
                "tgt_btn": tgt_btn.to(self.device),
                "tgt_main": tgt_main.to(self.device),
                "tgt_cstick": tgt_cstick.to(self.device),
                "loss_mask": loss_mask.to(self.device),
                "sample_weight": sample_weight.to(self.device),
                "btn_weight": btn_weight.to(self.device),
                "resets": resets.to(self.device),
                "mirror_mask": mirror_mask.to(self.device),
            }
            if torch.any(batch["mirror_mask"]):
                batch = apply_horizontal_mirror(
                    batch,
                    batch["mirror_mask"],
                    self._main_mirror_t,
                    self._cstick_mirror_t,
                    self.spec.main_pad_idx,
                    self.spec.cstick_pad_idx,
                )
            yield batch


__all__ = [
    "UltimateSequenceStore",
    "StatefulSequenceLoader",
    "list_shards",
    "iter_shard_groups",
    "apply_horizontal_mirror",
]

#!/usr/bin/env python3
"""Prepare 50/50 mixed Human-FT shards (cont_dim=54) for Phase C3 Branch 1A."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.replay import get_meta, load_raw_episode  # noqa: E402
from src.collect_bc import _save_shard  # noqa: E402
from src.constants import get_stage_bounds  # noqa: E402
from src.encoding import (  # noqa: E402
    BTN_ATTACK,
    BTN_GRAB,
    BTN_GUARD,
    BTN_SPECIAL,
    DEFAULT_CLUSTERS_PATH,
    SELF_OFFSTAGE_IDX,
    EncodingSpec,
    encode_episode_for_port,
)
from src.finetune_human import _cardinal_tilt_clusters  # noqa: E402


def _encode_human_wins(
    paths: List[Path],
    spec: EncodingSpec,
    *,
    mask_sd_frames: int = 120,
    sd_mask_max_percent: float = 45.0,
    offstage_grd_weight: float = 0.0,
    airborne_grd_weight: float = 0.2,
    canonicalize_grounded_cstick: bool = True,
) -> tuple[List[Dict[str, np.ndarray]], Dict[str, int]]:
    tilt_clusters = _cardinal_tilt_clusters(spec) if canonicalize_grounded_cstick else {}
    trajs: List[Dict[str, np.ndarray]] = []
    stats = {"matches": 0, "frames": 0, "end": 0, "battle_field": 0, "folded_tilts": 0, "off_grd": 0, "air_grd": 0}
    for p in paths:
        ep = load_raw_episode(p)
        meta = get_meta(ep)
        if bool(meta.get("truncated", False)):
            continue
        hp = int(meta.get("human_port", meta.get("target_port", -1)))
        wp = int(meta.get("winner_port", -1))
        if hp not in (0, 1) or wp != hp:
            continue
        fnames = [str(x).lower() for x in meta.get("fighter_names", ["", ""])]
        if fnames[hp] != "ganon":
            continue
        stg = str(meta.get("stage_name", "?"))

        disc = np.asarray(ep["discrete_i8"], dtype=np.int8)
        raw_btns = np.asarray(ep["buttons_u8"], dtype=np.uint8)
        tr = encode_episode_for_port(
            ep, hp, spec,
            mask_sd_frames=mask_sd_frames,
            sd_mask_max_percent=sd_mask_max_percent,
            include_platforms=True,
        )
        L = int(tr["cont"].shape[0])
        on_gnd_t = tr["cont"][:, 12] > 0.5
        on_gnd_tp1 = disc[1:L + 1, hp, 3] == 1
        off_t = tr["cont"][:, SELF_OFFSTAGE_IDX] > 0.5
        raw_stage_id = int(meta["raw_stage_id"])
        edge_x = float(get_stage_bounds(raw_stage_id)["edge_x"])
        x_tp1 = np.asarray(ep["state_f32"], dtype=np.float32)[1:L + 1, hp, 0]
        off_tp1 = (~on_gnd_tp1) & (np.abs(x_tp1) > edge_x)
        btns_tp1 = raw_btns[1:L + 1, hp]

        if canonicalize_grounded_cstick:
            cs_tp1 = tr["tgt_cstick"]
            fold_mask = (
                (cs_tp1 > 0)
                & on_gnd_t
                & on_gnd_tp1
                & ((btns_tp1 & (BTN_GUARD | BTN_GRAB | BTN_SPECIAL)) == 0)
            )
            for idx in np.nonzero(fold_mask)[0]:
                c_cls = int(cs_tp1[idx])
                if c_cls in tilt_clusters:
                    new_btn = spec.encode_button_mask(int(btns_tp1[idx]) | BTN_ATTACK)
                    new_main = tilt_clusters[c_cls]
                    tr["tgt_btn"][idx] = new_btn
                    tr["tgt_main"][idx] = new_main
                    if idx + 1 < L:
                        tr["prev_btn"][idx + 1] = new_btn
                        tr["prev_main"][idx + 1] = new_main
                    stats["folded_tilts"] += 1

        btn_w = np.ones((L,), dtype=np.float32)
        grd_tp1 = (btns_tp1 & BTN_GUARD) != 0
        off_grd = grd_tp1 & (off_t | off_tp1)
        air_grd = grd_tp1 & (~off_grd) & ((~on_gnd_t) | (~on_gnd_tp1))
        btn_w[off_grd] = float(offstage_grd_weight)
        btn_w[air_grd] = float(airborne_grd_weight)
        tr["btn_weight"] = btn_w
        tr["sample_weight"] = np.ones((L,), dtype=np.float32)
        stats["off_grd"] += int(off_grd.sum())
        stats["air_grd"] += int(air_grd.sum())
        stats["matches"] += 1
        stats["frames"] += L
        if stg in stats:
            stats[stg] += 1
        trajs.append(tr)
    return trajs, stats


def _encode_bcv3_balanced(
    filenames: List[str],
    bcv3_dir: Path,
    spec: EncodingSpec,
    target_frames: int,
    seed: int = 42,
) -> tuple[List[Dict[str, np.ndarray]], Dict[str, int]]:
    rng = random.Random(seed)
    cands = list(filenames)
    rng.shuffle(cands)
    per_stage_cap = target_frames // 2
    stage_frames = {"end": 0, "battle_field": 0}
    stats = {"matches": 0, "frames": 0, "end": 0, "battle_field": 0}
    trajs: List[Dict[str, np.ndarray]] = []
    for name in cands:
        if stage_frames["end"] >= per_stage_cap and stage_frames["battle_field"] >= per_stage_cap:
            break
        stem = Path(name).name
        p = bcv3_dir / (stem if stem.endswith(".npz") else f"{stem}.npz")
        if not p.is_file():
            continue
        ep = load_raw_episode(p)
        meta = get_meta(ep)
        if bool(meta.get("truncated", False)):
            continue
        stg = str(meta.get("stage_name", "?"))
        if stg not in stage_frames or stage_frames[stg] >= per_stage_cap:
            continue
        wp = int(meta.get("winner_port", -1))
        ports = [wp] if wp in (0, 1) else [0]
        for port in ports:
            tr = encode_episode_for_port(ep, port, spec, mask_sd_frames=120, sd_mask_max_percent=45.0, include_platforms=True)
            L = int(tr["cont"].shape[0])
            tr["btn_weight"] = np.ones((L,), dtype=np.float32)
            tr["sample_weight"] = np.ones((L,), dtype=np.float32)
            trajs.append(tr)
            stage_frames[stg] += L
            stats[stg] += 1
            stats["matches"] += 1
            stats["frames"] += L
    return trajs, stats


def main() -> int:
    spec_data = json.loads(Path(DEFAULT_CLUSTERS_PATH).read_text(encoding="utf-8"))
    spec = EncodingSpec(spec_data)
    out_dir = AI_ROOT / "data" / "phase_c3_hft"
    out_dir.mkdir(parents=True, exist_ok=True)

    human_paths = sorted((AI_ROOT / "data" / "human_replays").glob("human_20261224_*.npz"))
    h_trajs, h_stats = _encode_human_wins(human_paths, spec)
    h_out = out_dir / "human_win_24.pt"
    _save_shard(h_out, h_trajs, split="human_c3", shard_idx=0, spec=spec)
    print(f"[prep_hft] human shard -> {h_out}: {h_stats}", flush=True)

    split = json.loads((AI_ROOT / "state" / "bc_v3_split.json").read_text(encoding="utf-8"))
    bcv3_dir = AI_ROOT / "data" / "bc_v3_dittos"

    tr_trajs, tr_stats = _encode_bcv3_balanced(split["train"], bcv3_dir, spec, target_frames=h_stats["frames"], seed=42)
    b_out = out_dir / "bcv3_mix_bal.pt"
    _save_shard(b_out, tr_trajs, split="bcv3_mix", shard_idx=0, spec=spec)
    print(f"[prep_hft] bcv3 mix shard -> {b_out}: {tr_stats}", flush=True)

    val_trajs, val_stats = _encode_bcv3_balanced(split["val"], bcv3_dir, spec, target_frames=40_000, seed=123)
    v_out = out_dir / "bcv3_val.pt"
    _save_shard(v_out, val_trajs, split="val", shard_idx=0, spec=spec)
    print(f"[prep_hft] bcv3 val shard -> {v_out}: {val_stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

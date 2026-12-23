#!/usr/bin/env python3
"""Convert validated raw .npz replays into compact float16/int16/int8 .pt BC shards.

Locks a deterministic 90/10 match-level train/val split (``state/bc_split.json``) before
any training begins so validation matches are strictly excluded from all training and
pretraining runs.

Usage:
    python -m src.collect_bc --raw-dir data/raw_replays --clusters state/stick_clusters.json \
        --out-dir data --target ganon --shard-size-matches 50
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch

from .encoding import (
    DEFAULT_CLUSTERS_PATH,
    EncodingSpec,
    encode_episode_for_port,
)

DEFAULT_SPLIT_PATH = Path(__file__).resolve().parent.parent / "state" / "bc_split.json"


def _load_or_create_split(
    episode_paths: List[Path],
    split_path: Path,
    *,
    val_frac: float = 0.1,
    val_count: int = 0,
    seed: int = 42,
) -> Tuple[List[Path], List[Path]]:
    """Persist and reuse a locked match-level train/val split keyed by filename stem."""
    by_stem = {p.stem: p for p in episode_paths}
    if split_path.is_file():
        saved = json.loads(split_path.read_text(encoding="utf-8"))
        val_set = set(saved.get("val", []))
        train_set = set(saved.get("train", []))
        # Existing locked matches keep their split; any brand-new matches go to train
        # so the locked validation set never leaks or drifts.
        train_paths = [p for stem, p in sorted(by_stem.items()) if stem not in val_set]
        val_paths = [p for stem, p in sorted(by_stem.items()) if stem in val_set]
        new_stems = sorted(set(by_stem) - val_set - train_set)
        if new_stems:
            saved["train"] = sorted(train_set | set(new_stems))
            _atomic_write_json(split_path, saved)
        return train_paths, val_paths

    stems = sorted(by_stem.keys())
    rng = random.Random(int(seed))
    rng.shuffle(stems)
    if int(val_count) > 0 and len(stems) >= 2:
        n_val = min(len(stems) - 1, max(1, int(val_count)))
    else:
        n_val = max(1, int(round(len(stems) * float(val_frac)))) if len(stems) >= 2 else 0
    val_stems = sorted(stems[:n_val])
    train_stems = sorted(stems[n_val:])
    _atomic_write_json(split_path, {
        "seed": int(seed),
        "val_frac": float(val_frac),
        "val_count": int(n_val),
        "train": train_stems,
        "val": val_stems,
    })
    return [by_stem[s] for s in train_stems], [by_stem[s] for s in val_stems]


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_shard(
    out_path: Path,
    trajectories: List[Dict[str, np.ndarray]],
    *,
    split: str,
    shard_idx: int,
    spec: EncodingSpec,
) -> Dict[str, Any]:
    keys = list(trajectories[0].keys())
    lengths = [int(tr["cont"].shape[0]) for tr in trajectories]
    replay_starts = np.zeros((len(trajectories) + 1,), dtype=np.int64)
    replay_starts[1:] = np.cumsum(lengths, dtype=np.int64)
    total_frames = int(replay_starts[-1])

    payload: Dict[str, Any] = {}
    for k in keys:
        arr = np.concatenate([tr[k] for tr in trajectories], axis=0)
        payload[k] = torch.from_numpy(arr)
    payload["replay_starts"] = torch.from_numpy(replay_starts)
    mc = dict(spec.to_model_config())
    mc["cont_dim"] = int(payload["cont"].shape[-1])
    meta = {
        "split": split,
        "shard_idx": int(shard_idx),
        "num_trajectories": len(trajectories),
        "num_frames": total_frames,
        "valid_frames": int(payload["valid_mask"].sum().item()),
        "model_config": mc,
    }
    payload["meta"] = meta

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return meta


def convert_split(
    paths: List[Path],
    out_dir: Path,
    spec: EncodingSpec,
    *,
    split: str,
    target_fighter: Optional[str] = "ganon",
    shard_size_matches: int = 50,
    mask_sd_frames: int = 120,
    sd_mask_max_percent: float = 45.0,
    balance_opponents: bool = False,
    counterplay_weight: float = 0.30,
    include_platforms: bool = False,
) -> List[Dict[str, Any]]:
    # Clear old shards for this split before writing fresh ones.
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.pt"):
        old.unlink()

    # Pass 1 (optional): compute per-trajectory matchup-balanced sample weights so
    # counter-play (dagger) dittos don't drown out weaker non-ditto matchups.
    traj_entries: List[Tuple[Path, int, str, bool]] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as npz:
            meta = json.loads(str(np.asarray(npz["meta_json"]).item()))
        fnames = [str(x).lower() for x in meta.get("fighter_names", ["", ""])]
        dagger_port = meta.get("dagger_cpu_port")
        is_cp = dagger_port in (0, 1)
        if is_cp:
            ports = [int(dagger_port)]
        elif target_fighter:
            ports = [i for i in (0, 1) if fnames[i] == target_fighter.lower()]
        else:
            ports = [0, 1]
        for port in ports:
            opp_name = fnames[1 - port] if len(fnames) == 2 else ""
            traj_entries.append((path, port, opp_name, is_cp))

    weight_lookup: Dict[Tuple[Path, int], float] = {}
    if balance_opponents and traj_entries:
        from collections import defaultdict
        raw_sum: Dict[str, float] = defaultdict(float)
        for _p, _port, opp_name, is_cp in traj_entries:
            raw_sum[opp_name] += float(counterplay_weight) if is_cp else 1.0
        n_opps = max(1, len(raw_sum))
        target_per_opp = float(len(traj_entries)) / float(n_opps)
        eff_share: Dict[str, float] = defaultdict(float)
        cp_share = 0.0
        for p, port, opp_name, is_cp in traj_entries:
            base = float(counterplay_weight) if is_cp else 1.0
            w = base * (target_per_opp / max(1e-9, raw_sum[opp_name]))
            weight_lookup[(p, port)] = w
            eff_share[opp_name] += w
            if is_cp:
                cp_share += w
        tot_w = max(1e-9, sum(eff_share.values()))
        print(
            f"[collect_bc] balanced weights ({split}): "
            + ", ".join(f"{k}={100.0 * v / tot_w:.1f}%" for k, v in sorted(eff_share.items()))
            + f" (counterplay={100.0 * cp_share / tot_w:.1f}%)",
            flush=True,
        )
    elif float(counterplay_weight) != 1.0:
        for p, port, _opp_name, is_cp in traj_entries:
            weight_lookup[(p, port)] = float(counterplay_weight) if is_cp else 1.0

    metas: List[Dict[str, Any]] = []
    buf: List[Dict[str, np.ndarray]] = []
    match_count = 0
    shard_idx = 0

    def _flush() -> None:
        nonlocal buf, match_count, shard_idx
        if not buf:
            return
        p = out_dir / f"shard_{shard_idx:04d}.pt"
        metas.append(_save_shard(p, buf, split=split, shard_idx=shard_idx, spec=spec))
        buf = []
        match_count = 0
        shard_idx += 1

    ports_by_path: Dict[Path, List[int]] = {}
    for p, port, _opp, _cp in traj_entries:
        ports_by_path.setdefault(p, []).append(port)

    for path in paths:
        ports = ports_by_path.get(path)
        if not ports:
            continue
        with np.load(path, allow_pickle=False) as npz:
            ep = {k: npz[k] for k in npz.files}
        for port in ports:
            tr = encode_episode_for_port(
                ep, port, spec,
                mask_sd_frames=mask_sd_frames,
                sd_mask_max_percent=sd_mask_max_percent,
                include_platforms=include_platforms,
            )
            sw = float(weight_lookup.get((path, port), 1.0))
            tr["sample_weight"] = np.full((tr["cont"].shape[0],), sw, dtype=np.float32)
            buf.append(tr)
        match_count += 1
        if match_count >= int(shard_size_matches):
            _flush()
    _flush()
    return metas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw_replays"))
    ap.add_argument("--extra-dir", type=Path, action="append", default=[],
                    help="additional raw replay dirs (e.g. data/dagger_replays); new matches go to train only")
    ap.add_argument("--clusters", type=Path, default=DEFAULT_CLUSTERS_PATH)
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    ap.add_argument("--target", default="ganon")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--val-count", type=int, default=0,
                    help="if >0, lock an exact number of val matches instead of val-frac (e.g. 100)")
    ap.add_argument("--include-platforms", action="store_true",
                    help="encode 54-dim continuous features including 6 Battlefield platform columns")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-size-matches", type=int, default=50)
    ap.add_argument("--mask-sd-frames", type=int, default=120)
    ap.add_argument("--sd-mask-max-percent", type=float, default=45.0)
    ap.add_argument("--balance-opponents", action="store_true",
                    help="weight train trajectories equally per opponent (20%% each for 5 matchups)")
    ap.add_argument("--counterplay-weight", type=float, default=1.0,
                    help="relative weight for dagger counter-play trajectories (e.g. 0.30)")
    args = ap.parse_args(argv)

    spec = EncodingSpec.load(args.clusters)
    paths = sorted(args.raw_dir.glob("*.npz"))
    for extra_d in (args.extra_dir or []):
        if Path(extra_d).is_dir():
            paths.extend(sorted(Path(extra_d).glob("*.npz")))
    if not paths:
        raise FileNotFoundError(f"no .npz files found in {args.raw_dir}")

    train_paths, val_paths = _load_or_create_split(
        paths, args.split_path, val_frac=args.val_frac, val_count=int(args.val_count), seed=args.seed,
    )
    train_metas = convert_split(
        train_paths, args.out_dir / "train_shards", spec,
        split="train", target_fighter=args.target or None,
        shard_size_matches=args.shard_size_matches,
        mask_sd_frames=args.mask_sd_frames,
        sd_mask_max_percent=args.sd_mask_max_percent,
        balance_opponents=bool(args.balance_opponents),
        counterplay_weight=float(args.counterplay_weight),
        include_platforms=bool(args.include_platforms),
    )
    val_metas = convert_split(
        val_paths, args.out_dir / "val_shards", spec,
        split="val", target_fighter=args.target or None,
        shard_size_matches=args.shard_size_matches,
        mask_sd_frames=args.mask_sd_frames,
        sd_mask_max_percent=args.sd_mask_max_percent,
        include_platforms=bool(args.include_platforms),
    )
    t_frames = sum(m["num_frames"] for m in train_metas)
    v_frames = sum(m["num_frames"] for m in val_metas)
    print(
        f"[collect_bc] train: {len(train_paths)} matches -> {len(train_metas)} shards ({t_frames} frames) | "
        f"val: {len(val_paths)} matches -> {len(val_metas)} shards ({v_frames} frames)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

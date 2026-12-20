#!/usr/bin/env python3
"""Fit symmetric 37-class stick clusters, button-combo LUT, and status/motion vocabs.

Reads raw ``.npz`` episodes from ``data/raw_replays/`` (produced by ``src/collect_raw.py``)
and writes ``state/stick_clusters.json`` for ``src/encoding.py``, ``src/collect_bc.py``,
and ``src/eval_live.py``.

Usage:
    python -m src.clusters --raw-dir data/raw_replays --out state/stick_clusters.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .encoding import (
    BTN_ATTACK,
    BTN_GRAB,
    BTN_GUARD,
    BTN_JUMP,
    BTN_MASK_ALL,
    BTN_SPECIAL,
    DEFAULT_CLUSTERS_PATH,
)

# Ultimate-critical button combos forced into the LUT even if rare in calibration sample.
MUST_INCLUDE_BUTTON_MASKS: Tuple[int, ...] = (
    0,                          # NONE
    BTN_ATTACK,                 # Attack (1)
    BTN_SPECIAL,                # Special (2)
    BTN_JUMP,                   # Jump (4)
    BTN_GUARD,                  # Guard (8)
    BTN_GRAB,                   # Grab (16)
    BTN_JUMP | BTN_ATTACK,      # Short-hop aerial (5)
    BTN_GUARD | BTN_ATTACK,     # Shield-grab (9)
    BTN_JUMP | BTN_SPECIAL,     # Jump+Special (6)
)


def _kmeans_fit(points: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    if len(points) < k:
        raise ValueError(f"need at least {k} points for k-means, got {len(points)}")
    try:
        from sklearn.cluster import KMeans  # type: ignore
        km = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
        km.fit(points)
        return np.asarray(km.cluster_centers_, dtype=np.float32)
    except Exception:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(points), size=k, replace=False)
        centers = points[idx].astype(np.float32).copy()
        for _ in range(100):
            d2 = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(d2, axis=1)
            new_centers = centers.copy()
            for c in range(k):
                m = labels == c
                if np.any(m):
                    new_centers[c] = points[m].mean(axis=0)
            if np.allclose(new_centers, centers, atol=1e-5):
                break
            centers = new_centers
        return centers


def _fit_vertical_pair(y_vals: np.ndarray, default_pair: Tuple[float, float]) -> List[Tuple[float, float]]:
    if len(y_vals) < 20:
        return [(0.0, default_pair[0]), (0.0, default_pair[1])]
    c = _kmeans_fit(y_vals.reshape(-1, 1), 2, seed=42).reshape(-1)
    c_sorted = np.sort(np.abs(c)) * (1.0 if default_pair[0] > 0 else -1.0)
    return [(0.0, float(c_sorted[0])), (0.0, float(c_sorted[1]))]


def build_symmetric_stick_clusters(
    stick_xy: np.ndarray,
    *,
    k_half: int = 16,
    neutral_radius: float = 0.25,
    vert_x_eps: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, List[int]]:
    """Build ``1 + 4 + 2 * k_half`` exact horizontally symmetric stick centroids.

    Layout:
      * 0: neutral ``(0, 0)``
      * 1..2: vertical up centroids (tilt/full)
      * 3..4: vertical down centroids (tilt/full)
      * 5 .. 5+k_half-1: right half-plane centroids (``x > 0``)
      * 5+k_half .. 5+2*k_half-1: mirrored left half-plane centroids (``-x, y``)
    """
    pts = np.asarray(stick_xy, dtype=np.float32)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    r = np.hypot(pts[:, 0], pts[:, 1])
    active = pts[r >= neutral_radius]

    vert_mask = np.abs(active[:, 0]) < vert_x_eps
    vert_pts = active[vert_mask]
    off_pts = active[~vert_mask].copy()
    # Fold off-axis points into the right half-plane (x >= vert_x_eps)
    off_pts[:, 0] = np.abs(off_pts[:, 0])

    up_pair = _fit_vertical_pair(vert_pts[vert_pts[:, 1] > 0, 1], (0.55, 1.0))
    dn_pair = _fit_vertical_pair(vert_pts[vert_pts[:, 1] < 0, 1], (-0.55, -1.0))

    if len(off_pts) >= k_half:
        right = _kmeans_fit(off_pts, k_half, seed=seed)
        # Ensure strict ordering & positive x for deterministic checkpoints
        right[:, 0] = np.maximum(right[:, 0], vert_x_eps)
        order = np.lexsort((right[:, 0], right[:, 1]))
        right = right[order]
    else:
        # Fallback uniform right half-plane grid if given tiny synthetic data
        angles = np.linspace(-np.pi / 2 + 0.2, np.pi / 2 - 0.2, k_half // 2)
        inner = np.stack([0.55 * np.cos(angles), 0.55 * np.sin(angles)], axis=1)
        outer = np.stack([1.0 * np.cos(angles), 1.0 * np.sin(angles)], axis=1)
        right = np.concatenate([inner, outer], axis=0)[:k_half].astype(np.float32)

    centroids: List[List[float]] = [[0.0, 0.0]]
    for x, y in up_pair + dn_pair:
        centroids.append([float(x), float(y)])
    for x, y in right:
        centroids.append([float(x), float(y)])
    for x, y in right:
        centroids.append([float(-x), float(y)])

    arr = np.asarray(centroids, dtype=np.float32)
    n_cls = 1 + 4 + 2 * k_half
    assert arr.shape == (n_cls, 2)

    mirror_map = [0, 1, 2, 3, 4]
    for i in range(k_half):
        mirror_map.append(5 + k_half + i)
    for i in range(k_half):
        mirror_map.append(5 + i)

    # Assert exact involution and coordinate reflection
    for c in range(n_cls):
        mc = mirror_map[c]
        assert mirror_map[mc] == c, f"mirror_map not involutive at {c}"
        assert abs(float(arr[mc, 0]) + float(arr[c, 0])) < 1e-6, f"x mirror mismatch at {c}"
        assert abs(float(arr[mc, 1]) - float(arr[c, 1])) < 1e-6, f"y mirror mismatch at {c}"
    return arr, mirror_map


def build_button_combo_lut(
    button_counts: Counter,
    *,
    coverage_target: float = 0.995,
    must_include: Sequence[int] = MUST_INCLUDE_BUTTON_MASKS,
) -> Tuple[List[int], List[int], float]:
    """Select valid mutually exclusive 5-bit combos covering ``>= coverage_target`` frames."""
    total = sum(button_counts.values())
    chosen: List[int] = []
    chosen_set = set()
    for m in must_include:
        mm = int(m) & BTN_MASK_ALL
        if mm not in chosen_set:
            chosen.append(mm)
            chosen_set.add(mm)
    if 0 not in chosen_set:
        chosen.insert(0, 0)
        chosen_set.add(0)

    covered = sum(button_counts.get(m, 0) for m in chosen)
    for mask, cnt in button_counts.most_common():
        mm = int(mask) & BTN_MASK_ALL
        if mm in chosen_set:
            continue
        if total > 0 and (covered / total) >= coverage_target:
            break
        chosen.append(mm)
        chosen_set.add(mm)
        covered += cnt

    # Deterministic order: 0 first, then descending count, then ascending mask
    chosen.sort(key=lambda m: (0 if m == 0 else 1, -button_counts.get(m, 0), m))
    mask_to_idx = {m: i for i, m in enumerate(chosen)}
    coverage = (covered / total) if total > 0 else 1.0

    # Subset-fallback LUT for rare unseen 5-bit combinations
    fallback_lut: List[int] = []
    for raw in range(32):
        if raw in mask_to_idx:
            fallback_lut.append(mask_to_idx[raw])
            continue
        best_mask = 0
        best_key = (-1, -1)
        for cand in chosen:
            if (cand & raw) == cand:
                key = (bin(cand).count("1"), button_counts.get(cand, 0))
                if key > best_key:
                    best_key = key
                    best_mask = cand
        fallback_lut.append(mask_to_idx[best_mask])
    return chosen, fallback_lut, float(coverage)


def fit_from_raw_dir(
    raw_dir: Path,
    *,
    target_fighter: Optional[str] = "ganon",
    k_half: int = 16,
    coverage_target: float = 0.995,
    max_stick_samples: int = 400_000,
    seed: int = 42,
) -> Dict[str, Any]:
    paths = sorted(Path(raw_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no raw .npz episodes found in {raw_dir}")

    rng = np.random.default_rng(seed)
    stick_chunks: List[np.ndarray] = []
    button_counts: Counter = Counter()
    statuses: set[int] = set()
    motions: set[int] = set()
    total_frames = 0
    total_episodes = 0

    for p in paths:
        with np.load(p, allow_pickle=False) as npz:
            meta_raw = np.asarray(npz["meta_json"]).item()
            if isinstance(meta_raw, (bytes, bytearray)):
                meta_raw = meta_raw.decode("utf-8")
            meta = json.loads(str(meta_raw))
            stick_f16 = np.asarray(npz["stick_f16"], dtype=np.float32)
            buttons_u8 = np.asarray(npz["buttons_u8"], dtype=np.uint8)
            status_id = np.asarray(npz["status_id"], dtype=np.int16)
            motion_kind = np.asarray(npz["motion_kind"], dtype=np.uint64)

        total_episodes += 1
        # Vocabs include BOTH ports (self + opp embeddings share the vocab!)
        statuses.update(int(x) for x in np.unique(status_id))
        motions.update(int(x) for x in np.unique(motion_kind) if int(x) != 0)

        fnames = meta.get("fighter_names", ["", ""])
        ports = [0, 1]
        if target_fighter:
            matched = [idx for idx in (0, 1) if str(fnames[idx]).lower() == target_fighter.lower()]
            if matched:
                ports = matched

        for port in ports:
            xy = stick_f16[:, port, :2]
            total_frames += int(xy.shape[0])
            stick_chunks.append(xy)
            vals, cnts = np.unique(buttons_u8[:, port] & BTN_MASK_ALL, return_counts=True)
            for v, c in zip(vals, cnts):
                button_counts[int(v)] += int(c)

    all_xy = np.concatenate(stick_chunks, axis=0)
    if len(all_xy) > max_stick_samples:
        pick = rng.choice(len(all_xy), size=max_stick_samples, replace=False)
        sample_xy = all_xy[pick]
    else:
        sample_xy = all_xy

    centroids, mirror_map = build_symmetric_stick_clusters(sample_xy, k_half=k_half, seed=seed)
    combos, fallback_lut, coverage = build_button_combo_lut(button_counts, coverage_target=coverage_target)

    # Vocab index 0 is reserved for <UNK>
    status_vocab = {str(sid): i + 1 for i, sid in enumerate(sorted(statuses))}
    motion_vocab = {str(mk): i + 1 for i, mk in enumerate(sorted(motions))}

    return {
        "stick_centroids": centroids.tolist(),
        "stick_mirror_map": mirror_map,
        "button_combo_bitmasks": combos,
        "button_fallback_lut": fallback_lut,
        "button_coverage": coverage,
        "button_histogram": {str(k): int(v) for k, v in sorted(button_counts.items())},
        "status_vocab": status_vocab,
        "motion_vocab": motion_vocab,
        "meta": {
            "raw_dir": str(raw_dir),
            "target_fighter": target_fighter,
            "num_episodes": total_episodes,
            "num_frames_counted": total_frames,
            "k_half": int(k_half),
            "num_main_classes": int(centroids.shape[0]),
            "num_button_combos": len(combos),
            "num_statuses": len(status_vocab) + 1,
            "num_motions": len(motion_vocab) + 1,
            "coverage_target": float(coverage_target),
            "actual_coverage": float(coverage),
            "seed": int(seed),
        },
    }


def save_clusters(artifact: Dict[str, Any], out_path: Path = DEFAULT_CLUSTERS_PATH) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw_replays"))
    ap.add_argument("--out", type=Path, default=DEFAULT_CLUSTERS_PATH)
    ap.add_argument("--target", default="ganon", help="filter stick/button stats to target fighter (empty = both ports)")
    ap.add_argument("--k-half", type=int, default=16)
    ap.add_argument("--coverage", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    art = fit_from_raw_dir(
        args.raw_dir,
        target_fighter=args.target or None,
        k_half=int(args.k_half),
        coverage_target=float(args.coverage),
        seed=int(args.seed),
    )
    out = save_clusters(art, args.out)
    m = art["meta"]
    print(
        f"[clusters] wrote {out}: {m['num_episodes']} eps, {m['num_frames_counted']} frames | "
        f"main={m['num_main_classes']} btn_combos={m['num_button_combos']} (cov={m['actual_coverage']:.4f}) | "
        f"statuses={m['num_statuses']} motions={m['num_motions']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

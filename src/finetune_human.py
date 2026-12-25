#!/usr/bin/env python3
"""Convert recorded human-vs-AI .npz replays and fine-tune a BC/RL checkpoint safely.

Uses the EXISTING locked ``state/stick_clusters.json`` so embedding indices and action
cluster IDs stay 100% aligned with ``bc_best.pt`` / ``rl_league_best.pt``.

Anti-forgetting safeguards:
  * Mixes human trajectories (upweighted via ``--human-repeat``) with a bounded slice
    of existing CPU train shards so recovery and neutral fundamentals don't degrade.
  * Low AdamW learning rate (default ``5e-5 -> 1e-5``) and optional exact KL tether
    (``--kl-coef 0.05``) to the frozen starting checkpoint.
  * Real human C-stick inputs are supervised directly through the existing 5-class
    C-stick head (Lv.9 CPUs were 100% neutral on C-stick).

Usage:
    python -m src.finetune_human --human-dir data/human_replays \
        --init-ckpt checkpoints/rl_league_best.pt --clusters state/stick_clusters.json \
        --out checkpoints/rl_human_ft.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.replay import get_meta, load_raw_episode  # noqa: E402
from .collect_bc import _save_shard  # noqa: E402
from .dataset import StatefulSequenceLoader, UltimateSequenceStore, list_shards  # noqa: E402
from .encoding import (  # noqa: E402
    BTN_ATTACK,
    BTN_GRAB,
    BTN_GUARD,
    BTN_SPECIAL,
    CONT_DIM_PLAT,
    DEFAULT_CLUSTERS_PATH,
    SELF_OFFSTAGE_IDX,
    EncodingSpec,
    encode_episode_for_port,
)
from .model import load_bc_checkpoint, save_bc_checkpoint  # noqa: E402
from .rl_model import UltimateActorCritic, forward_bc_reference_logits  # noqa: E402
from .train import _lr_at_step, compute_bc_loss, compute_frame_weights, evaluate  # noqa: E402


def _cardinal_tilt_clusters(spec: EncodingSpec) -> Dict[int, int]:
    """Nearest half-radius cardinal stick cluster (r=0.55) for C-stick classes 1..4."""
    targets = {
        1: np.asarray([0.55, 0.0], dtype=np.float32),   # Right
        2: np.asarray([0.0, 0.55], dtype=np.float32),   # Up
        3: np.asarray([-0.55, 0.0], dtype=np.float32),  # Left
        4: np.asarray([0.0, -0.55], dtype=np.float32),  # Down
    }
    centroids = np.asarray(spec.stick_centroids, dtype=np.float32)
    return {c: int(np.argmin(np.linalg.norm(centroids - xy, axis=1))) for c, xy in targets.items()}


def build_human_shard(
    human_dir: Path,
    out_path: Path,
    spec: EncodingSpec,
    *,
    target_fighter: Optional[str] = "ganon",
    repeat: int = 1,
    mask_sd_frames: int = 120,
    sd_mask_max_percent: float = 45.0,
    offstage_grd_weight: float = 0.0,
    airborne_grd_weight: float = 0.2,
    canonicalize_grounded_cstick: bool = True,
    sample_weight: float = 1.0,
    include_platforms: bool = False,
    wins_only: bool = False,
    file_glob: str = "*.npz",
    file_prefixes: Optional[List[str]] = None,
) -> Optional[Dict]:
    """Encode human-port trajectories from ``human_dir`` matching ``file_glob`` (and optional ``file_prefixes``)."""
    paths = sorted(Path(human_dir).glob(file_glob))
    if file_prefixes:
        pfx = tuple(p.strip() for p in file_prefixes if p.strip())
        if pfx:
            paths = [p for p in paths if p.name.startswith(pfx)]
    if not paths:
        return None
    tilt_clusters = _cardinal_tilt_clusters(spec) if canonicalize_grounded_cstick else {}
    trajs: List[Dict[str, np.ndarray]] = []
    n_folded_tilts = 0
    n_off_grd_masked = 0
    n_air_grd_downw = 0
    for p in paths:
        ep = load_raw_episode(p)
        meta = get_meta(ep)
        if bool(meta.get("truncated", False)):
            continue
        hp = int(meta.get("human_port", meta.get("target_port", -1)))
        wp = int(meta.get("winner_port", -1))
        if wins_only and hp in (0, 1) and wp != hp:
            continue
        fnames = [str(x).lower() for x in meta.get("fighter_names", ["", ""])]
        if hp in (0, 1):
            if target_fighter and fnames[hp] != target_fighter.lower():
                continue
            ports = [hp]
        else:
            ports = [i for i in (0, 1) if (not target_fighter or fnames[i] == target_fighter.lower())]
        disc = np.asarray(ep["discrete_i8"], dtype=np.int8)
        raw_btns = np.asarray(ep["buttons_u8"], dtype=np.uint8)
        for port in ports:
            tr = encode_episode_for_port(
                ep, port, spec,
                mask_sd_frames=mask_sd_frames,
                sd_mask_max_percent=sd_mask_max_percent,
                include_platforms=include_platforms,
            )
            L = int(tr["cont"].shape[0])
            on_gnd_t = tr["cont"][:, 12] > 0.5
            on_gnd_tp1 = disc[1:L + 1, port, 3] == 1
            off_t = tr["cont"][:, SELF_OFFSTAGE_IDX] > 0.5
            # Check offstage at t+1 via stage bounds matching cont[t]
            raw_stage_id = int(meta["raw_stage_id"])
            from .constants import get_stage_bounds
            edge_x = float(get_stage_bounds(raw_stage_id)["edge_x"])
            x_tp1 = np.asarray(ep["state_f32"], dtype=np.float32)[1:L + 1, port, 0]
            off_tp1 = (~on_gnd_tp1) & (np.abs(x_tp1) > edge_x)
            btns_tp1 = raw_btns[1:L + 1, port]

            # Neon §5: fold grounded Tilt Stick flicks into ATTACK + cardinal tilt cluster on main_stick.
            if canonicalize_grounded_cstick:
                cs_tp1 = tr["tgt_cstick"]
                fold_mask = (
                    (cs_tp1 > 0)
                    & on_gnd_t
                    & on_gnd_tp1
                    & ((btns_tp1 & (BTN_GUARD | BTN_GRAB | BTN_SPECIAL)) == 0)
                )
                idxs = np.nonzero(fold_mask)[0]
                for idx in idxs:
                    c_cls = int(cs_tp1[idx])
                    if c_cls in tilt_clusters:
                        new_btn = spec.encode_button_mask(int(btns_tp1[idx]) | BTN_ATTACK)
                        new_main = tilt_clusters[c_cls]
                        tr["tgt_btn"][idx] = new_btn
                        tr["tgt_main"][idx] = new_main
                        # Keep prev_action causally consistent for frame idx + 1.
                        if idx + 1 < L:
                            tr["prev_btn"][idx + 1] = new_btn
                            tr["prev_main"][idx + 1] = new_main
                        n_folded_tilts += 1

            # Neon §2: mask offstage/airborne human GRD button loss while preserving grounded shield.
            btn_w = np.ones((L,), dtype=np.float32)
            grd_tp1 = (btns_tp1 & BTN_GUARD) != 0
            # Catch folded or non-folded button combos whose decoded mask holds GRD
            off_grd = grd_tp1 & (off_t | off_tp1)
            air_grd = grd_tp1 & (~off_grd) & ((~on_gnd_t) | (~on_gnd_tp1))
            btn_w[off_grd] = float(offstage_grd_weight)
            btn_w[air_grd] = float(airborne_grd_weight)
            n_off_grd_masked += int(off_grd.sum())
            n_air_grd_downw += int(air_grd.sum())

            tr["btn_weight"] = btn_w
            tr["sample_weight"] = np.full((L,), float(sample_weight), dtype=np.float32)
            for _ in range(max(1, int(repeat))):
                trajs.append({k: v.copy() for k, v in tr.items()})
    if not trajs:
        return None
    meta_out = _save_shard(out_path, trajs, split="human_ft", shard_idx=0, spec=spec)
    meta_out["folded_grounded_tilts"] = n_folded_tilts
    meta_out["offstage_grd_masked"] = n_off_grd_masked
    meta_out["airborne_grd_downweighted"] = n_air_grd_downw
    return meta_out


def finetune(args) -> Dict[str, float]:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(args.device)

    spec_data = json.loads(Path(args.clusters).read_text(encoding="utf-8"))
    spec = EncodingSpec(spec_data)
    human_shard = Path(args.human_shard_in) if getattr(args, "human_shard_in", "") else Path(args.human_shard_out)
    all_cpu_shards = list_shards(Path(args.cpu_train_dir))
    if int(args.mix_cpu_shards) < 0:
        cpu_shards = all_cpu_shards
    elif int(args.mix_cpu_shards) > 0:
        cpu_shards = all_cpu_shards[: int(args.mix_cpu_shards)]
    else:
        cpu_shards = []

    model, _, _ = load_bc_checkpoint(args.init_ckpt, device=device)
    include_platforms = int(model.encoder.cont_dim) >= CONT_DIM_PLAT
    model.encoder.span_dropout = float(args.span_dropout)
    model.encoder.input_noise_std = float(args.input_noise_std)
    if bool(getattr(args, "freeze_cstick_head", False)):
        for p in model.head.cstick_head.parameters():
            p.requires_grad_(False)
    model.train()

    if getattr(args, "human_shard_in", ""):
        hs_obj = torch.load(human_shard, map_location="cpu", weights_only=False)
        meta = dict(hs_obj.get("meta", {}))
        meta.setdefault("folded_grounded_tilts", 0)
        meta.setdefault("offstage_grd_masked", 0)
        meta.setdefault("airborne_grd_downweighted", 0)
    else:
        meta = build_human_shard(
            Path(args.human_dir),
            human_shard,
            spec,
            target_fighter=args.target or None,
            repeat=int(args.human_repeat),
            mask_sd_frames=int(args.mask_sd_frames),
            sd_mask_max_percent=float(args.sd_mask_max_percent),
            offstage_grd_weight=float(args.human_offstage_grd_weight),
            airborne_grd_weight=float(args.human_airborne_grd_weight),
            canonicalize_grounded_cstick=not bool(args.no_canonicalize_grounded_cstick),
            sample_weight=1.0,
            include_platforms=include_platforms,
            wins_only=bool(getattr(args, "wins_only", False)),
            file_glob=str(getattr(args, "human_glob", "*.npz") or "*.npz"),
            file_prefixes=[x.strip() for x in str(getattr(args, "file_prefixes", "") or "").split(",") if x.strip()] or None,
        )
    if meta is None:
        raise FileNotFoundError(f"no matching human replays found in {args.human_dir}")

    # Exact human weight fraction across the combined epoch (Neon §2: 10-20% human / 80-90% full BC v2).
    train_shards = [human_shard] + cpu_shards
    store = UltimateSequenceStore(train_shards)
    if cpu_shards and float(args.human_frac) > 0.0:
        h_frames = int(meta["num_frames"])
        cpu_w_sum = float(store.data["sample_weight"][h_frames:].sum().item())
        f = min(0.9, max(0.01, float(args.human_frac)))
        h_sw = (f / (1.0 - f)) * (cpu_w_sum / max(1, h_frames))
        store.data["sample_weight"][:h_frames] = float(h_sw)
        actual_frac = float(store.data["sample_weight"][:h_frames].sum().item()) / float(store.data["sample_weight"].sum().item())
        print(f"[human_ft] scaled human sample_weight={h_sw:.4f} (effective human share={actual_frac:.1%}, "
              f"platforms={include_platforms}, folded_tilts={meta['folded_grounded_tilts']}, "
              f"off_grd_masked={meta['offstage_grd_masked']}, air_grd_downw={meta['airborne_grd_downweighted']})", flush=True)
    else:
        print(f"[human_ft] platforms={include_platforms}, folded_tilts={meta['folded_grounded_tilts']}, "
              f"off_grd_masked={meta['offstage_grd_masked']}, air_grd_downw={meta['airborne_grd_downweighted']}", flush=True)

    val_shards = list_shards(Path(args.val_dir))

    ref_actor = None
    ac_wrap = None
    if float(args.kl_coef) > 0.0:
        ref_actor, _, _ = load_bc_checkpoint(args.init_ckpt, device=device)
        ref_actor.eval()
        ac_wrap = UltimateActorCritic(model, use_return_norm=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=float(args.weight_decay))
    b_eff = min(int(args.batch_size), max(1, store.num_trajectories))
    steps_per_epoch = max(1, math.ceil(sum(math.ceil((e - s) / args.seq_len) for s, e in store.trajectories) / b_eff))
    total_steps = steps_per_epoch * int(args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))
    min_lr = float(args.lr) * 0.2

    opp_delay_frames = max(0, int(getattr(args, "opp_delay_frames", 0)))
    ledge_loss_weight = float(getattr(args, "ledge_loss_weight", 1.0))
    no_kl_on_ledge = bool(getattr(args, "no_kl_on_ledge", False))
    # CRITICAL: shards store vocab indices in self_status (e.g. status 118 -> idx 89), NOT raw status IDs.
    ledge_status_idx = int(spec.status_to_idx.get(118, -1))
    if (ledge_loss_weight != 1.0 or no_kl_on_ledge) and ledge_status_idx < 0:
        raise ValueError("CLIFF_WAIT (118) not found in spec.status_to_idx")
    print(f"[human_ft] human_trajs={meta['num_trajectories']} frames={meta['num_frames']} "
          f"opp_delay={opp_delay_frames}f total_shards={len(train_shards)} "
          f"epochs={args.epochs} kl_coef={args.kl_coef} "
          f"ledge_w={ledge_loss_weight} no_kl_ledge={no_kl_on_ledge} ledge_idx={ledge_status_idx}", flush=True)

    global_step = 0
    step_t_sum = 0.0
    for epoch in range(1, int(args.epochs) + 1):
        t0 = time.monotonic()
        model.train()
        loader = StatefulSequenceLoader(
            store, spec,
            batch_size=int(args.batch_size), seq_len=int(args.seq_len),
            burn_in_frames=int(args.burn_in_frames), mirror_prob=float(args.mirror_prob),
            opp_delay_frames=opp_delay_frames,
            shuffle=True, seed=int(args.seed) + epoch, device=device,
        )
        hx = None
        tr_sum, tr_w = 0.0, 0.0
        for batch in loader:
            st0 = time.monotonic()
            b = int(batch["cont"].shape[0])
            hx = model.init_hidden(b, device) if (hx is None or hx.shape[1] != b) else hx.detach()
            if torch.any(batch["resets"]):
                hx = hx.clone()
                hx[:, batch["resets"], :] = 0.0

            lr = _lr_at_step(global_step, total_steps, float(args.lr), min_lr, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            btn_l, main_l, cs_l, hx_next = model(batch, hx, target_buttons=batch["tgt_btn"])
            w = compute_frame_weights(batch, offstage_weight=4.0, onset_weight=2.0, max_weight=6.0)
            if ledge_loss_weight != 1.0 and ledge_status_idx >= 0:
                is_ledge = (batch["self_status"] == ledge_status_idx)
                w = torch.where(is_ledge, w * ledge_loss_weight, w)
            if "sample_weight" in batch:
                w = w * batch["sample_weight"]
            loss, denom = compute_bc_loss(
                btn_l, main_l, cs_l, batch, w,
                cstick_loss_weight=float(args.cstick_loss_weight),
                btn_weight_mult=batch.get("btn_weight"),
            )

            if ref_actor is not None and ac_wrap is not None and denom > 0.0:
                old_noise = model.encoder.input_noise_std
                old_gru_drop = model.trunk.gru.dropout
                model.encoder.input_noise_std = 0.0
                model.trunk.gru.dropout = 0.0
                try:
                    # Keep model.train() so cuDNN RNN backward works on CUDA while noise & dropout are 0.
                    h_act, _ = model.encode_and_trunk(
                        batch["cont"], batch["self_status"], batch["opp_status"],
                        batch["self_motion"], batch["opp_motion"], batch["self_char"], batch["opp_char"],
                        batch["stage_idx"], batch["prev_btn"], batch["prev_main"], batch["prev_cstick"],
                        hx, disable_span_dropout=True,
                    )
                finally:
                    model.encoder.input_noise_std = old_noise
                    model.trunk.gru.dropout = old_gru_drop
                with torch.no_grad():
                    h_ref, _ = forward_bc_reference_logits(ref_actor, batch, hx, return_hidden_states=True)
                kl = ac_wrap.exact_kl_to_reference(h_act, h_ref, ref_actor)
                kl_mask = batch["loss_mask"]
                if no_kl_on_ledge and ledge_status_idx >= 0:
                    kl_mask = kl_mask * (batch["self_status"] != ledge_status_idx).float()
                loss = loss + float(args.kl_coef) * ((kl * kl_mask).sum() / torch.clamp(kl_mask.sum(), min=1.0))
            hx = hx_next

            if denom > 0.0:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_sum += float(loss.item()) * denom
                tr_w += denom
            global_step += 1
            step_t_sum += time.monotonic() - st0
            if global_step == 5:
                avg_s = step_t_sum / 5.0
                print(f"[human_ft] timing@5: {avg_s:.3f}s/step est_total={avg_s * total_steps / 60.0:.1f}m ({total_steps} steps)", flush=True)

        val_m = evaluate(
            model, val_shards, spec,
            batch_size=int(args.batch_size), seq_len=int(args.seq_len),
            opp_delay_frames=opp_delay_frames, device=device,
        ) if val_shards else {}
        print(f"[human_ft] ep={epoch} tr={tr_sum / max(1.0, tr_w):.4f} "
              f"val={val_m.get('val_loss', -1):.4f} ({time.monotonic() - t0:.1f}s)", flush=True)

    store.release()
    save_bc_checkpoint(args.out, model, spec_data, epoch=int(args.epochs), step=global_step, val_metrics=val_m)
    print(f"[human_ft] saved {args.out}", flush=True)
    return val_m


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--human-dir", default="data/human_replays")
    ap.add_argument("--human-glob", default="*.npz", help="filename glob inside --human-dir (e.g. human_20261224_*.npz)")
    ap.add_argument("--file-prefixes", default="", help="optional comma-separated filename prefixes (e.g. human_20261224_,human_20261225_)")
    ap.add_argument("--wins-only", action="store_true", help="keep only replays where winner_port == human_port")
    ap.add_argument("--ledge-loss-weight", type=float, default=1.0, help="loss weight multiplier on CLIFF_WAIT (118) frames via spec.status_to_idx")
    ap.add_argument("--no-kl-on-ledge", action="store_true", help="zero KL tether strictly on CLIFF_WAIT (118) frames")
    ap.add_argument("--human-shard-in", default="", help="use pre-built human shard instead of reading --human-dir")
    ap.add_argument("--human-shard-out", default="data/human_shards/shard_0000.pt")
    ap.add_argument("--cpu-train-dir", default="data/train_shards")
    ap.add_argument("--val-dir", default="data/val_shards")
    ap.add_argument("--mix-cpu-shards", type=int, default=-1,
                    help="-1 uses all CPU train shards; 0 uses human only; >0 takes first N shards")
    ap.add_argument("--human-repeat", type=int, default=6)
    ap.add_argument("--human-frac", type=float, default=0.15,
                    help="target effective share of human frames in epoch weight (e.g. 0.15 = 15%% human / 85%% CPU)")
    ap.add_argument("--human-offstage-grd-weight", type=float, default=0.0)
    ap.add_argument("--human-airborne-grd-weight", type=float, default=0.2)
    ap.add_argument("--no-canonicalize-grounded-cstick", action="store_true")
    ap.add_argument("--cstick-loss-weight", type=float, default=0.0)
    ap.add_argument("--freeze-cstick-head", action="store_true")
    ap.add_argument("--clusters", default=str(DEFAULT_CLUSTERS_PATH))
    ap.add_argument("--init-ckpt", default="checkpoints/bc_v2_best.pt")
    ap.add_argument("--out", default="checkpoints/bc_v2_human_ft.pt")
    ap.add_argument("--target", default="ganon")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--burn-in-frames", type=int, default=16)
    ap.add_argument("--mirror-prob", type=float, default=0.5)
    ap.add_argument("--opp-delay-frames", type=int, default=0,
                    help="offline split delay: shift only opponent+relative obs back by N frames (e.g. 12)")
    ap.add_argument("--span-dropout", type=float, default=0.4)
    ap.add_argument("--input-noise-std", type=float, default=0.015)
    ap.add_argument("--kl-coef", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--mask-sd-frames", type=int, default=120)
    ap.add_argument("--sd-mask-max-percent", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    finetune(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Stateful Truncated-BPTT Behavioral Cloning trainer for UltimateBCModel.

Implements all Melee Phase B / C / v3 safeguards:
  * RAM-safe shard-group streaming (``--max-shards-in-ram 32`` + ``gc.collect()``).
  * 50% on-the-fly horizontal mirroring inside ``StatefulSequenceLoader``.
  * Critical-frame weighting: ``4x`` offstage, ``2x`` button onset (capped at ``6x``).
  * Low-% SD loss masking baked into shard ``valid_mask``.
  * Honest validation with ``target_buttons=None`` (no teacher forcing).
  * Linear warmup (5%) + cosine LR decay, AdamW, grad clipping.
  * ``--overfit-shard`` gate: verifies single-shard overfit >0.85 nn stick acc & button macro F1.

Example:
    python -m src.train --train-dir data/train_shards --val-dir data/val_shards \
        --clusters state/stick_clusters.json --epochs 6 --out checkpoints/bc_best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import (
    StatefulSequenceLoader,
    UltimateSequenceStore,
    iter_shard_groups,
    list_shards,
)
from .encoding import (
    DEFAULT_CLUSTERS_PATH,
    SELF_OFFSTAGE_IDX,
    EncodingSpec,
)
from .model import UltimateBCModel, load_bc_checkpoint, save_bc_checkpoint


def compute_frame_weights(
    batch: Dict[str, torch.Tensor],
    *,
    offstage_weight: float = 4.0,
    onset_weight: float = 2.0,
    max_weight: float = 6.0,
) -> torch.Tensor:
    w = torch.ones_like(batch["loss_mask"])
    if offstage_weight > 1.0:
        off = batch["cont"][..., SELF_OFFSTAGE_IDX] > 0.5
        w = torch.where(off, w * float(offstage_weight), w)
    if onset_weight > 1.0:
        # Button onset: target button combo changed from prev button combo (and is non-neutral)
        onset = (batch["tgt_btn"] != batch["prev_btn"]) & (batch["tgt_btn"] != 0)
        w = torch.where(onset, w * float(onset_weight), w)
    w = torch.clamp(w, max=float(max_weight))
    return w * batch["loss_mask"]


def compute_bc_loss(
    btn_logits: torch.Tensor,
    main_logits: torch.Tensor,
    cstick_logits: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    weights: torch.Tensor,
    *,
    cstick_loss_weight: float = 1.0,
    btn_weight_mult: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    l_btn = F.cross_entropy(btn_logits.reshape(-1, btn_logits.shape[-1]),
                            batch["tgt_btn"].reshape(-1), reduction="none")
    if btn_weight_mult is not None:
        l_btn = l_btn * btn_weight_mult.reshape(-1)
    l_main = F.cross_entropy(main_logits.reshape(-1, main_logits.shape[-1]),
                             batch["tgt_main"].reshape(-1), reduction="none")
    l_cs = F.cross_entropy(cstick_logits.reshape(-1, cstick_logits.shape[-1]),
                           batch["tgt_cstick"].reshape(-1), reduction="none")
    wf = weights.reshape(-1)
    denom = float(wf.sum().item())
    if denom <= 0.0:
        return (l_btn.sum() * 0.0), 0.0
    total_per = l_btn + l_main
    if float(cstick_loss_weight) != 0.0:
        total_per = total_per + float(cstick_loss_weight) * l_cs
    total = (total_per * wf).sum() / wf.sum()
    return total, denom


def _macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    f1s: List[float] = []
    for c in range(num_classes):
        tp = float(np.sum((preds == c) & (targets == c)))
        fp = float(np.sum((preds == c) & (targets != c)))
        fn = float(np.sum((preds != c) & (targets == c)))
        if (tp + fn) == 0.0:
            continue
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def evaluate(
    model: UltimateBCModel,
    val_shards: List[Path],
    spec: EncodingSpec,
    *,
    batch_size: int = 64,
    seq_len: int = 128,
    burn_in_frames: int = 16,
    max_shards_in_ram: int = 32,
    opp_delay_frames: int = 0,
    device: torch.device,
) -> Dict[str, float]:
    """Honest validation with ``target_buttons=None`` (no teacher forcing)."""
    model.eval()
    total_loss_sum = 0.0
    total_weight = 0.0
    main_ok = 0
    main_tot = 0
    nn_ok = 0
    nn_tot = 0
    cs_ok = 0
    cs_tot = 0
    btn_preds_all: List[np.ndarray] = []
    btn_tgts_all: List[np.ndarray] = []

    for group in iter_shard_groups(val_shards, max_shards_in_ram, shuffle=False):
        store = UltimateSequenceStore(group)
        loader = StatefulSequenceLoader(
            store, spec,
            batch_size=batch_size, seq_len=seq_len, burn_in_frames=burn_in_frames,
            mirror_prob=0.0, opp_delay_frames=opp_delay_frames,
            shuffle=False, seed=0, device=device,
        )
        hx: Optional[torch.Tensor] = None
        for batch in loader:
            b = int(batch["cont"].shape[0])
            if hx is None or hx.shape[1] != b:
                hx = model.init_hidden(b, device)
            resets = batch["resets"]
            if torch.any(resets):
                hx = hx.clone()
                hx[:, resets, :] = 0.0
            # Honest eval: target_buttons=None -> no teacher forcing
            btn_l, main_l, cs_l, hx = model(
                batch, hx, target_buttons=None, disable_span_dropout=True,
            )
            w = batch["loss_mask"]
            loss, denom = compute_bc_loss(btn_l, main_l, cs_l, batch, w)
            total_loss_sum += float(loss.item()) * denom
            total_weight += denom

            m = w > 0.5
            if torch.any(m):
                pm = torch.argmax(main_l, dim=-1)[m]
                tm = batch["tgt_main"][m]
                main_ok += int((pm == tm).sum().item())
                main_tot += int(tm.numel())
                nn_m = tm != 0
                if torch.any(nn_m):
                    nn_ok += int((pm[nn_m] == tm[nn_m]).sum().item())
                    nn_tot += int(nn_m.sum().item())

                pc = torch.argmax(cs_l, dim=-1)[m]
                tc = batch["tgt_cstick"][m]
                cs_ok += int((pc == tc).sum().item())
                cs_tot += int(tc.numel())

                pb = torch.argmax(btn_l, dim=-1)[m].cpu().numpy()
                tb = batch["tgt_btn"][m].cpu().numpy()
                btn_preds_all.append(pb)
                btn_tgts_all.append(tb)
        store.release()

    if btn_preds_all:
        btn_f1 = _macro_f1(
            np.concatenate(btn_preds_all),
            np.concatenate(btn_tgts_all),
            spec.num_button_combos,
        )
    else:
        btn_f1 = 0.0

    return {
        "val_loss": (total_loss_sum / total_weight) if total_weight > 0.0 else float("inf"),
        "val_main_acc_all": (main_ok / main_tot) if main_tot > 0 else 0.0,
        "val_main_acc_nn": (nn_ok / nn_tot) if nn_tot > 0 else 0.0,
        "val_cstick_acc": (cs_ok / cs_tot) if cs_tot > 0 else 0.0,
        "val_button_macro_f1": btn_f1,
        "val_frames": int(total_weight),
    }


def _lr_at_step(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (float(step + 1) / float(warmup_steps))
    if total_steps <= warmup_steps:
        return max_lr
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def train(args) -> Dict[str, float]:
    if args.threads and args.threads > 0:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(args.device)

    spec_data = json.loads(Path(args.clusters).read_text(encoding="utf-8"))
    spec = EncodingSpec(spec_data)

    if args.overfit_shard:
        train_shards = [Path(args.overfit_shard)]
        val_shards = [Path(args.overfit_shard)]
        mirror_prob = 0.0
        span_dropout = 0.0
        input_noise_std = 0.0
        dropout = 0.0
    else:
        train_shards = list_shards(Path(args.train_dir))
        val_shards = list_shards(Path(args.val_dir))
        mirror_prob = float(args.mirror_prob)
        span_dropout = float(args.span_dropout)
        input_noise_std = float(args.input_noise_std)
        dropout = float(args.dropout)

    if not train_shards:
        raise FileNotFoundError(f"no train shards found")
    if not val_shards:
        raise FileNotFoundError(f"no val shards found")

    if args.init_ckpt:
        model, _old_spec, _ = load_bc_checkpoint(args.init_ckpt, device=device)
        model.encoder.span_dropout = span_dropout
        model.encoder.input_noise_std = input_noise_std
        model.train()
    else:
        mc = dict(spec.to_model_config())
        probe_blob = torch.load(train_shards[0], map_location="cpu", weights_only=False)
        mc["cont_dim"] = int(probe_blob["cont"].shape[-1])
        del probe_blob
        model = UltimateBCModel(
            mc,
            hidden_dim=int(args.hidden_dim),
            num_layers=int(args.num_layers),
            dropout=dropout,
            span_dropout=span_dropout,
            span_dropout_min=int(args.span_dropout_min),
            span_dropout_max=int(args.span_dropout_max),
            input_noise_std=input_noise_std,
        ).to(device)
    if float(args.cstick_loss_weight) == 0.0:
        # Pin unused c_stick_head strictly neutral so random logits never trigger ATTACK overrides live.
        with torch.no_grad():
            model.head.cstick_head[-1].weight.zero_()
            model.head.cstick_head[-1].bias.copy_(torch.tensor([10.0, -10.0, -10.0, -10.0, -10.0], device=device))

    opp_delay_frames = max(0, int(getattr(args, "opp_delay_frames", 0)))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] params={n_params:,} cont_dim={model.encoder.cont_dim} hidden={model.hidden_dim} "
          f"opp_delay={opp_delay_frames}f device={device} "
          f"train_shards={len(train_shards)} val_shards={len(val_shards)}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay),
    )

    # Estimate total steps cleanly for cosine schedule
    if args.est_steps_per_epoch:
        est_steps_per_epoch = max(1, int(args.est_steps_per_epoch))
    elif args.overfit_shard:
        store_tmp = UltimateSequenceStore(train_shards)
        b_eff = min(int(args.batch_size), max(1, store_tmp.num_trajectories))
        l_eff = max(1, int(args.seq_len))
        total_chunks = sum(math.ceil((e - s) / l_eff) for s, e in store_tmp.trajectories)
        est_steps_per_epoch = max(1, math.ceil(total_chunks / max(1, b_eff)))
        store_tmp.release()
    else:
        est_steps_per_epoch = max(1, len(train_shards) * 60)
    total_steps = int(args.max_steps) if args.max_steps else (est_steps_per_epoch * int(args.epochs))
    warmup_steps = int(args.warmup_steps) if args.warmup_steps is not None else max(1, int(0.05 * total_steps))
    min_lr = float(args.min_lr) if args.min_lr is not None else float(args.lr) * 0.1

    metrics_path = Path(args.metrics_csv)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not metrics_path.is_file()
    best_val_loss = float("inf")
    last_metrics: Dict[str, float] = {}
    global_step = 0

    for epoch in range(1, int(args.epochs) + 1):
        t0 = time.monotonic()
        model.train()
        tr_loss_sum = 0.0
        tr_weight_sum = 0.0

        for g_idx, group in enumerate(iter_shard_groups(
            train_shards, args.max_shards_in_ram, shuffle=not args.overfit_shard, seed=args.seed + epoch,
        )):
            store = UltimateSequenceStore(group)
            loader = StatefulSequenceLoader(
                store, spec,
                batch_size=int(args.batch_size),
                seq_len=int(args.seq_len),
                burn_in_frames=0 if args.overfit_shard else int(args.burn_in_frames),
                mirror_prob=mirror_prob,
                opp_delay_frames=opp_delay_frames,
                shuffle=not args.overfit_shard,
                seed=args.seed + epoch * 1009 + g_idx,
                device=device,
            )
            hx: Optional[torch.Tensor] = None
            for batch in loader:
                b = int(batch["cont"].shape[0])
                if hx is None or hx.shape[1] != b:
                    hx = model.init_hidden(b, device)
                else:
                    hx = hx.detach()
                resets = batch["resets"]
                if torch.any(resets):
                    hx = hx.clone()
                    hx[:, resets, :] = 0.0

                lr = _lr_at_step(global_step, total_steps, float(args.lr), min_lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                btn_l, main_l, cs_l, hx = model(
                    batch, hx, target_buttons=batch["tgt_btn"],
                    disable_span_dropout=bool(args.overfit_shard),
                )
                w = compute_frame_weights(
                    batch,
                    offstage_weight=1.0 if args.overfit_shard else float(args.offstage_loss_weight),
                    onset_weight=1.0 if args.overfit_shard else float(args.button_onset_weight),
                    max_weight=float(args.max_frame_weight),
                )
                if not args.overfit_shard and "sample_weight" in batch:
                    w = w * batch["sample_weight"]
                loss, denom = compute_bc_loss(
                    btn_l, main_l, cs_l, batch, w,
                    cstick_loss_weight=float(args.cstick_loss_weight),
                    btn_weight_mult=batch.get("btn_weight") if not args.overfit_shard else None,
                )
                if denom > 0.0:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                    optimizer.step()
                    tr_loss_sum += float(loss.item()) * denom
                    tr_weight_sum += denom
                global_step += 1
                if args.max_steps and global_step >= int(args.max_steps):
                    break
            store.release()
            if args.max_steps and global_step >= int(args.max_steps):
                break

        train_loss = (tr_loss_sum / tr_weight_sum) if tr_weight_sum > 0.0 else float("inf")
        val_metrics = evaluate(
            model, val_shards, spec,
            batch_size=int(args.batch_size), seq_len=int(args.seq_len),
            burn_in_frames=0 if args.overfit_shard else int(args.burn_in_frames),
            max_shards_in_ram=int(args.max_shards_in_ram),
            opp_delay_frames=opp_delay_frames,
            device=device,
        )
        elapsed = time.monotonic() - t0
        row = {
            "epoch": epoch,
            "step": global_step,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_main_acc_all": round(val_metrics["val_main_acc_all"], 4),
            "val_main_acc_nn": round(val_metrics["val_main_acc_nn"], 4),
            "val_cstick_acc": round(val_metrics["val_cstick_acc"], 4),
            "val_button_macro_f1": round(val_metrics["val_button_macro_f1"], 4),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "elapsed_s": round(elapsed, 2),
        }
        print(f"[train] ep={epoch} step={global_step} tr={row['train_loss']:.4f} "
              f"val={row['val_loss']:.4f} main_all={row['val_main_acc_all']:.4f} "
              f"main_nn={row['val_main_acc_nn']:.4f} btn_f1={row['val_button_macro_f1']:.4f} "
              f"cs={row['val_cstick_acc']:.4f} ({elapsed:.1f}s)", flush=True)

        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                writer.writeheader()
                write_hdr = False
            writer.writerow(row)

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            save_bc_checkpoint(
                args.out, model, spec_data,
                epoch=epoch, step=global_step, val_metrics=val_metrics,
            )
        last_metrics = val_metrics
        if args.max_steps and global_step >= int(args.max_steps):
            break

    return last_metrics


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-dir", default="data/train_shards")
    ap.add_argument("--val-dir", default="data/val_shards")
    ap.add_argument("--clusters", default=str(DEFAULT_CLUSTERS_PATH))
    ap.add_argument("--out", default="checkpoints/bc_best.pt")
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--metrics-csv", default="state/bc_metrics.csv")
    ap.add_argument("--overfit-shard", default=None, help="Gate 3 single-shard overfit check")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--burn-in-frames", type=int, default=16)
    ap.add_argument("--hidden-dim", type=int, default=384)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--span-dropout", type=float, default=0.4)
    ap.add_argument("--span-dropout-min", type=int, default=4)
    ap.add_argument("--span-dropout-max", type=int, default=16)
    ap.add_argument("--input-noise-std", type=float, default=0.015)
    ap.add_argument("--mirror-prob", type=float, default=0.5)
    ap.add_argument("--opp-delay-frames", type=int, default=0,
                    help="offline split delay: shift only opponent+relative obs back by N frames (e.g. 12)")
    ap.add_argument("--offstage-loss-weight", type=float, default=4.0)
    ap.add_argument("--button-onset-weight", type=float, default=2.0)
    ap.add_argument("--max-frame-weight", type=float, default=6.0)
    ap.add_argument("--cstick-loss-weight", type=float, default=1.0,
                    help="loss multiplier on c_stick_head (0.0 during CPU BC where C-stick is always neutral)")
    ap.add_argument("--max-shards-in-ram", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--est-steps-per-epoch", type=int, default=None)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    metrics = train(args)
    if args.overfit_shard:
        ok = metrics["val_main_acc_nn"] > 0.85 and metrics["val_button_macro_f1"] > 0.85
        print(f"[train] overfit gate: main_nn={metrics['val_main_acc_nn']:.4f} "
              f"btn_f1={metrics['val_button_macro_f1']:.4f} -> {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

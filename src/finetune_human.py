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
from .encoding import DEFAULT_CLUSTERS_PATH, EncodingSpec, encode_episode_for_port  # noqa: E402
from .model import load_bc_checkpoint, save_bc_checkpoint  # noqa: E402
from .rl_model import UltimateActorCritic, forward_bc_reference_logits  # noqa: E402
from .train import _lr_at_step, compute_bc_loss, compute_frame_weights, evaluate  # noqa: E402


def build_human_shard(
    human_dir: Path,
    out_path: Path,
    spec: EncodingSpec,
    *,
    target_fighter: Optional[str] = "ganon",
    repeat: int = 1,
    mask_sd_frames: int = 120,
    sd_mask_max_percent: float = 45.0,
) -> Optional[Dict]:
    """Encode human-port trajectories from ``human_dir/*.npz`` into one shard."""
    paths = sorted(Path(human_dir).glob("*.npz"))
    if not paths:
        return None
    trajs: List[Dict[str, np.ndarray]] = []
    for p in paths:
        ep = load_raw_episode(p)
        meta = get_meta(ep)
        hp = int(meta.get("human_port", meta.get("target_port", -1)))
        fnames = [str(x).lower() for x in meta.get("fighter_names", ["", ""])]
        if hp in (0, 1):
            if target_fighter and fnames[hp] != target_fighter.lower():
                continue
            ports = [hp]
        else:
            ports = [i for i in (0, 1) if (not target_fighter or fnames[i] == target_fighter.lower())]
        for port in ports:
            tr = encode_episode_for_port(
                ep, port, spec,
                mask_sd_frames=mask_sd_frames,
                sd_mask_max_percent=sd_mask_max_percent,
            )
            for _ in range(max(1, int(repeat))):
                trajs.append(tr)
    if not trajs:
        return None
    return _save_shard(out_path, trajs, split="human_ft", shard_idx=0, spec=spec)


def finetune(args) -> Dict[str, float]:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(args.device)

    spec_data = json.loads(Path(args.clusters).read_text(encoding="utf-8"))
    spec = EncodingSpec(spec_data)
    human_shard = Path(args.human_shard_out)
    meta = build_human_shard(
        Path(args.human_dir),
        human_shard,
        spec,
        target_fighter=args.target or None,
        repeat=int(args.human_repeat),
        mask_sd_frames=int(args.mask_sd_frames),
        sd_mask_max_percent=float(args.sd_mask_max_percent),
    )
    if meta is None:
        raise FileNotFoundError(f"no matching human replays found in {args.human_dir}")

    train_shards = [human_shard]
    if args.mix_cpu_shards > 0:
        cpu_shards = list_shards(Path(args.cpu_train_dir))[: int(args.mix_cpu_shards)]
        train_shards.extend(cpu_shards)
    val_shards = list_shards(Path(args.val_dir))

    model, _, _ = load_bc_checkpoint(args.init_ckpt, device=device)
    model.encoder.span_dropout = float(args.span_dropout)
    model.encoder.input_noise_std = float(args.input_noise_std)
    model.train()

    ref_actor = None
    ac_wrap = None
    if float(args.kl_coef) > 0.0:
        ref_actor, _, _ = load_bc_checkpoint(args.init_ckpt, device=device)
        ref_actor.eval()
        ac_wrap = UltimateActorCritic(model, use_return_norm=False)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    store = UltimateSequenceStore(train_shards)
    b_eff = min(int(args.batch_size), max(1, store.num_trajectories))
    steps_per_epoch = max(1, math.ceil(sum(math.ceil((e - s) / args.seq_len) for s, e in store.trajectories) / b_eff))
    total_steps = steps_per_epoch * int(args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))
    min_lr = float(args.lr) * 0.2

    print(f"[human_ft] human_trajs={meta['num_trajectories']} frames={meta['num_frames']} "
          f"total_shards={len(train_shards)} epochs={args.epochs} kl_coef={args.kl_coef}", flush=True)

    global_step = 0
    for epoch in range(1, int(args.epochs) + 1):
        t0 = time.monotonic()
        model.train()
        loader = StatefulSequenceLoader(
            store, spec,
            batch_size=int(args.batch_size), seq_len=int(args.seq_len),
            burn_in_frames=int(args.burn_in_frames), mirror_prob=float(args.mirror_prob),
            shuffle=True, seed=int(args.seed) + epoch, device=device,
        )
        hx = None
        tr_sum, tr_w = 0.0, 0.0
        for batch in loader:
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
            loss, denom = compute_bc_loss(btn_l, main_l, cs_l, batch, w)

            if ref_actor is not None and ac_wrap is not None and denom > 0.0:
                h_act, _ = model.encode_and_trunk(
                    batch["cont"], batch["self_status"], batch["opp_status"],
                    batch["self_motion"], batch["opp_motion"], batch["self_char"], batch["opp_char"],
                    batch["stage_idx"], batch["prev_btn"], batch["prev_main"], batch["prev_cstick"],
                    hx, disable_span_dropout=True,
                )
                with torch.no_grad():
                    h_ref, _ = forward_bc_reference_logits(ref_actor, batch, hx, return_hidden_states=True)
                kl = ac_wrap.exact_kl_to_reference(h_act, h_ref, ref_actor)
                loss = loss + float(args.kl_coef) * ((kl * batch["loss_mask"]).sum() / torch.clamp(batch["loss_mask"].sum(), min=1.0))
            hx = hx_next

            if denom > 0.0:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_sum += float(loss.item()) * denom
                tr_w += denom
            global_step += 1

        val_m = evaluate(model, val_shards, spec, batch_size=int(args.batch_size), seq_len=int(args.seq_len), device=device) if val_shards else {}
        print(f"[human_ft] ep={epoch} tr={tr_sum / max(1.0, tr_w):.4f} "
              f"val={val_m.get('val_loss', -1):.4f} ({time.monotonic() - t0:.1f}s)", flush=True)

    store.release()
    save_bc_checkpoint(args.out, model, spec_data, epoch=int(args.epochs), step=global_step, val_metrics=val_m)
    print(f"[human_ft] saved {args.out}", flush=True)
    return val_m


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--human-dir", default="data/human_replays")
    ap.add_argument("--human-shard-out", default="data/human_shards/shard_0000.pt")
    ap.add_argument("--cpu-train-dir", default="data/train_shards")
    ap.add_argument("--val-dir", default="data/val_shards")
    ap.add_argument("--mix-cpu-shards", type=int, default=1)
    ap.add_argument("--human-repeat", type=int, default=4)
    ap.add_argument("--clusters", default=str(DEFAULT_CLUSTERS_PATH))
    ap.add_argument("--init-ckpt", default="checkpoints/rl_league_best.pt")
    ap.add_argument("--out", default="checkpoints/rl_human_ft.pt")
    ap.add_argument("--target", default="ganon")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--burn-in-frames", type=int, default=16)
    ap.add_argument("--mirror-prob", type=float, default=0.5)
    ap.add_argument("--span-dropout", type=float, default=0.4)
    ap.add_argument("--input-noise-std", type=float, default=0.015)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=5e-5)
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

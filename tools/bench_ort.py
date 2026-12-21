#!/usr/bin/env python3
"""Microbenchmark & numerical parity check: PyTorch eager vs. ONNX Runtime FP32 (vs. optional INT8).

Usage:
    python -m tools.bench_ort --checkpoint checkpoints/bc_v2_best.pt --steps 10000 --parity-steps 500
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from src.model import load_bc_checkpoint  # noqa: E402
from src.onnx_policy import (  # noqa: E402
    OnnxStepPolicy,
    export_onnx_atomic,
    quantize_dynamic_int8,
)
from src.rl_model import UltimateActorCritic  # noqa: E402


def _make_enc(cont_dim: int, rng: np.random.Generator) -> dict:
    return {
        "cont": rng.standard_normal(cont_dim).astype(np.float32),
        "self_status": int(rng.integers(0, 50)),
        "opp_status": int(rng.integers(0, 50)),
        "self_motion": int(rng.integers(0, 50)),
        "opp_motion": int(rng.integers(0, 50)),
        "self_char": 24,
        "opp_char": 24,
        "stage_idx": 0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="checkpoints/bc_v2_best.pt")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--parity-steps", type=int, default=500)
    ap.add_argument("--skip-int8", action="store_true")
    args = ap.parse_args(argv)

    torch.set_num_threads(1)
    actor, spec, _ = load_bc_checkpoint(args.checkpoint, device="cpu")
    ac = UltimateActorCritic(actor, use_return_norm=False).eval()
    cont_dim = int(actor.encoder.cont_dim)
    rng = np.random.default_rng(123)

    with tempfile.TemporaryDirectory(prefix="ort_bench_") as tmp:
        fp32_path = Path(tmp) / "policy_fp32.onnx"
        t_exp = time.monotonic()
        export_onnx_atomic(ac, fp32_path)
        print(f"[bench_ort] exported FP32 ONNX ({fp32_path.stat().st_size / 1e6:.2f} MB) in {time.monotonic() - t_exp:.2f}s")

        ort_fp32 = OnnxStepPolicy(fp32_path, num_layers=actor.num_layers, hidden_dim=actor.hidden_dim, seed=0)

        # 1. Numerical parity over `parity_steps` sequential carried-hx steps
        hx_pt = ac.init_hidden(1, "cpu")
        hx_ox = ort_fp32.init_hidden()
        max_btn_diff = max_main_diff = max_cs_diff = max_val_diff = max_hx_diff = 0.0
        prev_b, prev_m, prev_c = spec.btn_pad_idx, spec.main_pad_idx, spec.cstick_pad_idx
        for i in range(int(args.parity_steps)):
            enc = _make_enc(cont_dim, rng)
            with torch.inference_mode():
                h, hx_pt = ac.actor.encode_and_trunk(
                    torch.from_numpy(enc["cont"]).view(1, 1, -1),
                    torch.tensor([[enc["self_status"]]], dtype=torch.long),
                    torch.tensor([[enc["opp_status"]]], dtype=torch.long),
                    torch.tensor([[enc["self_motion"]]], dtype=torch.long),
                    torch.tensor([[enc["opp_motion"]]], dtype=torch.long),
                    torch.tensor([[enc["self_char"]]], dtype=torch.long),
                    torch.tensor([[enc["opp_char"]]], dtype=torch.long),
                    torch.tensor([[enc["stage_idx"]]], dtype=torch.long),
                    torch.tensor([[prev_b]], dtype=torch.long),
                    torch.tensor([[prev_m]], dtype=torch.long),
                    torch.tensor([[prev_c]], dtype=torch.long),
                    hx_pt,
                    disable_span_dropout=True,
                )
                h_last = h[:, -1, :]
                pt_val = float(ac.predict_value(h_last, denorm=True).item())
                pt_btn = ac.actor.head.btn_head(h_last)[0].numpy()
                chosen = int(i % spec.num_button_combos)
                pt_main, pt_cs = ac.actor.head.forward_conditioned(
                    h_last, torch.tensor([chosen], dtype=torch.long)
                )
                pt_main = pt_main[0].numpy()
                pt_cs = pt_cs[0].numpy()

            ox_btn, ox_all_m, ox_all_c, ox_val, hx_ox = ort_fp32.forward_logits(enc, prev_b, prev_m, prev_c, hx_ox)
            max_btn_diff = max(max_btn_diff, float(np.max(np.abs(pt_btn - ox_btn))))
            max_main_diff = max(max_main_diff, float(np.max(np.abs(pt_main - ox_all_m[chosen]))))
            max_cs_diff = max(max_cs_diff, float(np.max(np.abs(pt_cs - ox_all_c[chosen]))))
            max_val_diff = max(max_val_diff, abs(pt_val - ox_val))
            max_hx_diff = max(max_hx_diff, float(np.max(np.abs(hx_pt.numpy() - hx_ox))))
            prev_b = chosen
            prev_m = int(i % spec.num_main_classes)
            prev_c = 0

        print(
            f"[bench_ort] PARITY ({args.parity_steps} steps): "
            f"btn={max_btn_diff:.2e} main={max_main_diff:.2e} cs={max_cs_diff:.2e} "
            f"val={max_val_diff:.2e} hx={max_hx_diff:.2e}"
        )

        # Pre-generate fixed inputs for clean microbenchmarking
        encs = [_make_enc(cont_dim, rng) for _ in range(256)]

        # 2. PyTorch eager baseline
        hx_pt = ac.init_hidden(1, "cpu")
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(int(args.steps)):
                e = encs[i & 255]
                obs = {
                    "cont": torch.from_numpy(e["cont"]).view(1, 1, -1),
                    "self_status": torch.tensor([[e["self_status"]]], dtype=torch.long),
                    "opp_status": torch.tensor([[e["opp_status"]]], dtype=torch.long),
                    "self_motion": torch.tensor([[e["self_motion"]]], dtype=torch.long),
                    "opp_motion": torch.tensor([[e["opp_motion"]]], dtype=torch.long),
                    "self_char": torch.tensor([[e["self_char"]]], dtype=torch.long),
                    "opp_char": torch.tensor([[e["opp_char"]]], dtype=torch.long),
                    "stage_idx": torch.tensor([[e["stage_idx"]]], dtype=torch.long),
                    "prev_btn": torch.tensor([[0]], dtype=torch.long),
                    "prev_main": torch.tensor([[0]], dtype=torch.long),
                    "prev_cstick": torch.tensor([[0]], dtype=torch.long),
                }
                _, _, _, _, _, hx_pt = ac.act_step_rl(obs, hx_pt, temperature=1.0)
        dt_pt = time.perf_counter() - t0
        print(f"[bench_ort] PyTorch eager (1 thread): {dt_pt:.3f}s ({args.steps / dt_pt:.0f} steps/s, {1e3 * dt_pt / args.steps:.3f} ms/step)")

        # 3. ORT FP32
        hx_ox = ort_fp32.init_hidden()
        t0 = time.perf_counter()
        for i in range(int(args.steps)):
            _, _, _, _, _, hx_ox = ort_fp32.act_step_rl(encs[i & 255], 0, 0, 0, hx_ox, temperature=1.0)
        dt_fp32 = time.perf_counter() - t0
        print(f"[bench_ort] ORT FP32 (1 thr, no-spin): {dt_fp32:.3f}s ({args.steps / dt_fp32:.0f} steps/s, {1e3 * dt_fp32 / args.steps:.3f} ms/step, speedup={dt_pt / dt_fp32:.2f}x)")

        # 4. Optional ORT Dynamic INT8 (frozen self-play opponents only)
        if not args.skip_int8:
            try:
                int8_path = Path(tmp) / "policy_int8.onnx"
                quantize_dynamic_int8(fp32_path, int8_path)
                ort_i8 = OnnxStepPolicy(int8_path, num_layers=actor.num_layers, hidden_dim=actor.hidden_dim, seed=0)
                hx_i8 = ort_i8.init_hidden()
                t0 = time.perf_counter()
                for i in range(int(args.steps)):
                    _, _, _, _, _, hx_i8 = ort_i8.act_step_rl(encs[i & 255], 0, 0, 0, hx_i8, temperature=1.0)
                dt_i8 = time.perf_counter() - t0
                print(f"[bench_ort] ORT INT8 (frozen opp only): {dt_i8:.3f}s ({args.steps / dt_i8:.0f} steps/s, {1e3 * dt_i8 / args.steps:.3f} ms/step, speedup={dt_pt / dt_i8:.2f}x, size={int8_path.stat().st_size / 1e6:.2f} MB)")
            except Exception as e:
                print(f"[bench_ort] INT8 skipped: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

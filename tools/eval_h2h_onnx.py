#!/usr/bin/env python3
"""Fast slot-safe ONNX head-to-head evaluator for two SSBU Ganondorf checkpoints."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import Console, MatchState  # noqa: E402
from libultimate.console import build_debug_match, default_multi_menu_sequence  # noqa: E402
from libultimate.controller import ControlMode, Controller, ControllerAction  # noqa: E402
from src.encoding import CSTICK_CLASS_TO_XY, EncodingSpec, encode_live_frame  # noqa: E402
from src.eval_live import _compute_match_stats, make_split_obs_state  # noqa: E402
from src.onnx_policy import OnnxStepPolicy  # noqa: E402


def _make_ort_runner(ckpt_path: str, onnx_path: str, seed: int):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = EncodingSpec(ck["encoding_spec"])
    arch = ck.get("arch", {}) or {}
    mcfg = ck.get("model_config", {}) or {}
    pol = OnnxStepPolicy(
        onnx_path,
        num_layers=int(arch.get("num_layers", 2)),
        hidden_dim=int(arch.get("hidden_dim", 384)),
        intra_threads=1,
        seed=seed,
    )
    return {
        "pol": pol,
        "spec": spec,
        "include_plats": int(mcfg.get("cont_dim", 48)) >= 54,
        "hx": pol.init_hidden(),
        "self_q": collections.deque(),
        "opp_q": collections.deque(),
        "prev_btn": spec.btn_pad_idx,
        "prev_main": spec.main_pad_idx,
        "prev_cs": spec.cstick_pad_idx,
    }


def _reset_runner(r: Dict[str, Any]) -> None:
    r["hx"] = r["pol"].init_hidden()
    r["self_q"].clear()
    r["opp_q"].clear()
    r["prev_btn"] = r["spec"].btn_pad_idx
    r["prev_main"] = r["spec"].main_pad_idx
    r["prev_cs"] = r["spec"].cstick_pad_idx


def _step_runner(r: Dict[str, Any], st, port: int, self_delay: int, opp_delay: int, temp: float) -> ControllerAction:
    if self_delay == opp_delay:
        r["self_q"].append(st)
        if len(r["self_q"]) <= self_delay:
            return ControllerAction(mode=int(ControlMode.OVERRIDE))
        obs_state = r["self_q"].popleft()
    else:
        if self_delay == 0:
            self_st = st
        else:
            r["self_q"].append(st)
            self_st = r["self_q"][0] if len(r["self_q"]) <= self_delay else r["self_q"].popleft()
        if opp_delay == 0:
            opp_st = st
        else:
            r["opp_q"].append(st)
            opp_st = r["opp_q"][0] if len(r["opp_q"]) <= opp_delay else r["opp_q"].popleft()
        obs_state = make_split_obs_state(self_st, opp_st, port)

    enc = encode_live_frame(obs_state, port, r["spec"], include_platforms=r["include_plats"])
    b_idx, m_idx, c_idx, _, _, r["hx"] = r["pol"].act_step_rl(
        enc, r["prev_btn"], r["prev_main"], r["prev_cs"], r["hx"], temperature=temp,
    )
    r["prev_btn"], r["prev_main"], r["prev_cs"] = b_idx, m_idx, c_idx
    sx, sy = r["spec"].decode_main_stick(m_idx)
    cx, cy = CSTICK_CLASS_TO_XY[c_idx]
    return ControllerAction(
        mode=int(ControlMode.OVERRIDE),
        buttons=r["spec"].decode_button_combo(b_idx),
        stick_x=sx, stick_y=sy, cstick_x=cx, cstick_y=cy,
    )


def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    port_a = int(task["port_a"])
    port_b = 1 - port_a
    self_d = int(task["self_delay"])
    opp_d = int(task["opp_delay"])
    temp = float(task["temperature"])
    ra = _make_ort_runner(task["ckpt_a"], task["onnx_a"], int(task["seed"]) * 31 + 1)
    rb = _make_ort_runner(task["ckpt_b"], task["onnx_b"], int(task["seed"]) * 31 + 2)

    line = build_debug_match(
        task["fighter"], task["fighter"],
        p1_type="human", p2_type="human",
        cpu=9, stage=task["stage"], stock=int(task["stock"]),
        time_minutes=int(task["time_minutes"]),
        items="off", hazards="off",
        extra={"seed": str(int(task["seed"]))},
    )
    buf = []

    def _pol(st):
        buf.append(st)
        if int(st.match_state) != int(MatchState.IN_GAME):
            _reset_runner(ra)
            _reset_runner(rb)
            return None
        c = Controller()
        c.set(port_a, _step_runner(ra, st, port_a, self_d, opp_d, temp))
        c.set(port_b, _step_runner(rb, st, port_b, self_d, opp_d, temp))
        return c

    console = Console(
        worker_id=int(task["worker_id"]),
        ssbu_ai_root=AI_ROOT,
        read_timeout=60.0, connect_timeout=180.0,
        worker_root=AI_ROOT / "data" / "workers" / f"h2h_w{task['worker_id']}",
    )
    try:
        console.serve_matches(
            _pol, matches=[line], max_matches=1,
            seq=default_multi_menu_sequence(1),
            shutdown_on_last_results=True,
            launch_kwargs={"headless": True, "fast_forward": True, "mute": True, "renderer": "null", "skip_movies": 30},
        )
    finally:
        console.close(terminate=True)

    st = _compute_match_stats(buf, port_a)
    st.update({"stage": task["stage"], "port_a": port_a, "seed": int(task["seed"])})
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--onnx-a", required=True)
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--onnx-b", required=True)
    ap.add_argument("--fighter", default="ganon")
    ap.add_argument("--stages", default="end,battle_field")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--stock", type=int, default=3)
    ap.add_argument("--time-minutes", type=int, default=4)
    ap.add_argument("--self-delay", type=int, default=0)
    ap.add_argument("--opp-delay", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--worker-base-id", type=int, default=260)
    ap.add_argument("--seed-base", type=int, default=9000)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    tasks = []
    idx = 0
    for stg in stages:
        for _ in range(int(args.repeats)):
            tasks.append({
                "ckpt_a": args.ckpt_a, "onnx_a": args.onnx_a,
                "ckpt_b": args.ckpt_b, "onnx_b": args.onnx_b,
                "fighter": args.fighter, "stage": stg,
                "stock": int(args.stock), "time_minutes": int(args.time_minutes),
                "self_delay": int(args.self_delay), "opp_delay": int(args.opp_delay),
                "temperature": float(args.temperature),
                "port_a": idx % 2, "seed": int(args.seed_base) + idx,
            })
            idx += 1

    t0 = time.monotonic()
    results: List[Dict[str, Any]] = []
    free_slots = [int(args.worker_base_id) + i for i in range(max(1, int(args.workers)))]
    pending_q = list(tasks)
    in_flight: Dict[concurrent.futures.Future, int] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        while pending_q or in_flight:
            while pending_q and free_slots:
                slot = free_slots.pop(0)
                t = pending_q.pop(0)
                t["worker_id"] = slot
                in_flight[ex.submit(_run_one, t)] = slot
            if in_flight:
                done, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done:
                    slot = in_flight.pop(fut)
                    free_slots.append(slot)
                    res = fut.result()
                    results.append(res)
                    print(
                        f"[h2h] {res['stage']:<12} pA={res['port_a']} won={int(res['won'])} "
                        f"dmg={res['dmg_dealt']:5.1f}/{res['dmg_taken']:5.1f} sd={int(res['sds'])} "
                        f"off_ad={res['offstage_ad_per_min']:.2f}",
                        flush=True,
                    )

    def _agg(rs):
        d = float(np.mean([x["dmg_dealt"] for x in rs]))
        t = float(np.mean([x["dmg_taken"] for x in rs]))
        return {
            "n": len(rs),
            "win": float(np.mean([x["won"] for x in rs])),
            "dmg_dealt": d, "dmg_taken": t, "ratio": d / max(1e-6, t),
            "sds": float(np.mean([x["sds"] for x in rs])),
            "off_ad_m": float(np.mean([x["offstage_ad_per_min"] for x in rs])),
            "on_ad_m": float(np.mean([x["onstage_ad_per_min"] for x in rs])),
            "guard_pct": float(np.mean([x.get("guard_pct", 0.0) for x in rs])),
            "atk_air_pct": float(np.mean([x.get("atk_air_pct", 0.0) for x in rs])),
            "spec_lw_pct": float(np.mean([x.get("spec_lw_pct", 0.0) for x in rs])),
            "s3_pct": float(np.mean([x.get("s3_pct", 0.0) for x in rs])),
            "whiff_smash_count": float(np.mean([x.get("whiff_smash_count", 0.0) for x in rs])),
            "max_whiff_streak": int(max((x.get("max_whiff_streak", 0) for x in rs), default=0)),
            "cliff_wait_exits": int(sum(x.get("cliff_wait_exits", 0) for x in rs)),
            "cliff_climb_exits": int(sum(x.get("cliff_climb_exits", 0) for x in rs)),
            "cliff_attack_exits": int(sum(x.get("cliff_attack_exits", 0) for x in rs)),
            "cliff_roll_exits": int(sum(x.get("cliff_roll_exits", 0) for x in rs)),
            "cliff_jump_exits": int(sum(x.get("cliff_jump_exits", 0) for x in rs)),
            "cliff_drop_exits": int(sum(x.get("cliff_drop_exits", 0) for x in rs)),
            "cliff_climb_pct": 100.0 * sum(x.get("cliff_climb_exits", 0) for x in rs) / max(1, sum(x.get("cliff_wait_exits", 0) for x in rs)),
            "cliff_attack_pct": 100.0 * sum(x.get("cliff_attack_exits", 0) for x in rs) / max(1, sum(x.get("cliff_wait_exits", 0) for x in rs)),
            "cliff_roll_pct": 100.0 * sum(x.get("cliff_roll_exits", 0) for x in rs) / max(1, sum(x.get("cliff_wait_exits", 0) for x in rs)),
            "cliff_jump_pct": 100.0 * sum(x.get("cliff_jump_exits", 0) for x in rs) / max(1, sum(x.get("cliff_wait_exits", 0) for x in rs)),
            "cliff_drop_pct": 100.0 * sum(x.get("cliff_drop_exits", 0) for x in rs) / max(1, sum(x.get("cliff_wait_exits", 0) for x in rs)),
        }

    overall = _agg(results)
    by_stage = {k: _agg([x for x in results if x["stage"] == k]) for k in stages}
    print(f"\n[h2h] OVERALL ({overall['n']} matches in {time.monotonic()-t0:.1f}s): "
          f"win={overall['win']:.1%} dmg={overall['dmg_dealt']:.1f}/{overall['dmg_taken']:.1f} ({overall['ratio']:.2f}x) "
          f"sd={overall['sds']:.2f} off_ad={overall['off_ad_m']:.2f} grd={overall['guard_pct']:.2f}% "
          f"air={overall['atk_air_pct']:.2f}% sp_lw={overall['spec_lw_pct']:.2f}% s3={overall['s3_pct']:.2f}% "
          f"whf={overall['whiff_smash_count']:.1f}(s{overall['max_whiff_streak']}) "
          f"ledge={overall['cliff_climb_pct']:.0f}/{overall['cliff_attack_pct']:.0f}/"
          f"{overall['cliff_roll_pct']:.0f}/{overall['cliff_jump_pct']:.0f}/{overall['cliff_drop_pct']:.0f}%")
    for k, a in by_stage.items():
        print(f"  {k:>12}: n={a['n']} win={a['win']:.1%} dmg={a['dmg_dealt']:.1f}/{a['dmg_taken']:.1f} ({a['ratio']:.2f}x) sd={a['sds']:.2f}")

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"overall": overall, "by_stage": by_stage, "matches": results}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

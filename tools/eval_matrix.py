#!/usr/bin/env python3
"""Parallel per-opponent x stage evaluation matrix for SSBU checkpoints."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import Console, MatchState  # noqa: E402
from libultimate.console import build_debug_match, default_multi_menu_sequence  # noqa: E402
from libultimate.controller import ControlMode, Controller, ControllerAction  # noqa: E402
from src.encoding import CSTICK_CLASS_TO_XY, EncodingSpec, encode_live_frame  # noqa: E402
from src.eval_live import LiveUltimateAgent, _compute_match_stats, make_split_obs_state  # noqa: E402
from src.model import load_bc_checkpoint  # noqa: E402


def _eval_one(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    onnx_path = task.get("onnx_path")
    use_onnx = bool(onnx_path and Path(onnx_path).is_file())
    agent_port = int(task["agent_port"])
    opp_port = 1 - agent_port
    opp_type = str(task.get("opponent_type", "cpu"))
    self_delay = int(task["delay"] if task.get("self_delay") is None else task["self_delay"])
    opp_delay = int(task["delay"] if task.get("opp_delay") is None else task["opp_delay"])
    temp = float(task["temperature"])
    patient_bot = None
    if opp_type == "patient":
        from src.patient_bot import PatientBot
        patient_bot = PatientBot(seed=int(task["seed"]) * 13 + 5)

    if use_onnx:
        import collections
        from src.onnx_policy import OnnxStepPolicy

        ck = torch.load(task["checkpoint"], map_location="cpu", weights_only=False)
        spec = EncodingSpec(ck["encoding_spec"])
        arch = ck.get("arch", {}) or {}
        mcfg = ck.get("model_config", {}) or {}
        num_layers = int(arch.get("num_layers", 2))
        hidden_dim = int(arch.get("hidden_dim", 384))
        include_plats = int(mcfg.get("cont_dim", 48)) >= 54
        ort_pol = OnnxStepPolicy(
            onnx_path,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            intra_threads=1,
            seed=int(task["seed"]) * 31 + int(task["worker_id"]),
        )
        ort_hx = ort_pol.init_hidden()
        delay_q: collections.deque = collections.deque()
        opp_q: collections.deque = collections.deque()
        prev_btn = spec.btn_pad_idx
        prev_main = spec.main_pad_idx
        prev_cs = spec.cstick_pad_idx
        agent = None
    else:
        model, spec, _ = load_bc_checkpoint(task["checkpoint"], device="cpu")
        agent = LiveUltimateAgent(
            model, spec, device="cpu",
            temperature=temp,
            sample_buttons=True, sample_main=True, sample_cstick=True,
            reaction_delay_frames=int(task["delay"]),
            self_delay_frames=task.get("self_delay"),
            opp_delay_frames=task.get("opp_delay"),
        )
        ort_pol = None
        ort_hx = None
        delay_q = None
        opp_q = None
        prev_btn = prev_main = prev_cs = 0
        include_plats = False

    p1_name = task["fighter"] if agent_port == 0 else task["opponent"]
    p2_name = task["opponent"] if agent_port == 0 else task["fighter"]
    opp_slot_type = "human" if opp_type == "patient" else "cpu"
    line = build_debug_match(
        p1_name, p2_name,
        p1_type="human" if agent_port == 0 else opp_slot_type,
        p2_type="human" if agent_port == 1 else opp_slot_type,
        cpu=int(task["cpu_level"]),
        stage=task["stage"], stock=int(task["stock"]), time_minutes=int(task.get("time_minutes", 5)),
        items="off", hazards="off",
        extra={"seed": str(int(task["seed"]))},
    )
    buf = []

    def _pol(st):
        nonlocal ort_hx, prev_btn, prev_main, prev_cs
        buf.append(st)
        if not use_onnx:
            act = agent.step(st, self_port=agent_port)
            if act is None:
                return None
            c = Controller()
            c.set(agent_port, act)
            if patient_bot is not None and int(st.match_state) == int(MatchState.IN_GAME):
                c.set(opp_port, patient_bot.step(st, self_port=opp_port))
            return c
        if int(st.match_state) != int(MatchState.IN_GAME):
            if ort_pol is not None:
                ort_hx = ort_pol.init_hidden()
                delay_q.clear()
                opp_q.clear()
                prev_btn = spec.btn_pad_idx
                prev_main = spec.main_pad_idx
                prev_cs = spec.cstick_pad_idx
            return None
        if self_delay == opp_delay:
            delay_q.append(st)
            if len(delay_q) <= self_delay:
                act = ControllerAction(mode=int(ControlMode.OVERRIDE))
                c = Controller()
                c.set(agent_port, act)
                return c
            obs_state = delay_q.popleft()
        else:
            if self_delay == 0:
                self_st = st
            else:
                delay_q.append(st)
                self_st = delay_q[0] if len(delay_q) <= self_delay else delay_q.popleft()
            if opp_delay == 0:
                opp_st = st
            else:
                opp_q.append(st)
                opp_st = opp_q[0] if len(opp_q) <= opp_delay else opp_q.popleft()
            obs_state = make_split_obs_state(self_st, opp_st, agent_port)
        enc = encode_live_frame(obs_state, agent_port, spec, include_platforms=include_plats)
        b_idx, m_idx, c_idx, _, _, ort_hx = ort_pol.act_step_rl(
            enc, prev_btn, prev_main, prev_cs, ort_hx, temperature=temp,
        )
        prev_btn, prev_main, prev_cs = b_idx, m_idx, c_idx
        btn_mask = spec.decode_button_combo(b_idx)
        sx, sy = spec.decode_main_stick(m_idx)
        cx, cy = CSTICK_CLASS_TO_XY[c_idx]
        c = Controller()
        c.set(agent_port, ControllerAction(
            mode=int(ControlMode.OVERRIDE),
            buttons=btn_mask, stick_x=sx, stick_y=sy, cstick_x=cx, cstick_y=cy,
        ))
        if patient_bot is not None:
            c.set(opp_port, patient_bot.step(st, self_port=opp_port))
        return c

    console = Console(
        worker_id=int(task["worker_id"]),
        ssbu_ai_root=AI_ROOT,
        read_timeout=60.0, connect_timeout=180.0,
        worker_root=AI_ROOT / "data" / "workers" / f"eval_w{task['worker_id']}",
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

    st = _compute_match_stats(buf, agent_port)
    st.update({
        "opponent": task["opponent"],
        "stage": task["stage"],
        "cpu_level": int(task["cpu_level"]),
        "agent_port": agent_port,
        "seed": int(task["seed"]),
    })
    return st


def run_eval_matrix(
    checkpoint: str,
    *,
    onnx_path: Optional[str] = None,
    fighter: str = "ganon",
    opponents: Optional[List[str]] = None,
    stages: Optional[List[str]] = None,
    opponent_type: str = "cpu",
    cpu_level: int = 9,
    repeats: int = 10,
    stock: int = 3,
    time_minutes: int = 5,
    delay: int = 12,
    self_delay: Optional[int] = None,
    opp_delay: Optional[int] = None,
    temperature: float = 1.0,
    workers: int = 4,
    worker_base_id: int = 200,
    seed_base: int = 8000,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run a slot-safe parallel eval matrix and return overall / by_opponent / by_stage / matches."""
    opps = opponents if opponents is not None else ["ganon"]
    stgs = stages if stages is not None else ["end", "battle_field"]
    tasks = []
    idx = 0
    for opp in opps:
        for stg in stgs:
            for _ in range(int(repeats)):
                tasks.append({
                    "checkpoint": str(checkpoint),
                    "onnx_path": str(onnx_path) if onnx_path else None,
                    "fighter": fighter,
                    "opponent": opp,
                    "opponent_type": opponent_type,
                    "stage": stg,
                    "cpu_level": int(cpu_level),
                    "stock": int(stock),
                    "time_minutes": int(time_minutes),
                    "delay": int(delay),
                    "self_delay": self_delay,
                    "opp_delay": opp_delay,
                    "temperature": float(temperature),
                    "agent_port": idx % 2,
                    "seed": int(seed_base) + idx,
                })
                idx += 1

    # Slot-safe worker pool: each active future holds a unique worker_id so named pipes & dirs never collide.
    t0 = time.monotonic()
    results: List[Dict[str, Any]] = []
    free_slots: List[int] = [int(worker_base_id) + i for i in range(max(1, int(workers)))]
    pending_q = list(tasks)
    in_flight: Dict[concurrent.futures.Future, int] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as ex:
        while pending_q or in_flight:
            while pending_q and free_slots:
                slot_id = free_slots.pop(0)
                t = pending_q.pop(0)
                t["worker_id"] = slot_id
                in_flight[ex.submit(_eval_one, t)] = slot_id
            if in_flight:
                done, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    slot_id = in_flight.pop(fut)
                    free_slots.append(slot_id)
                    res = fut.result()
                    results.append(res)
                    if not quiet:
                        end_tag = "" if res.get("end_reason", "results_valid") == "results_valid" else f" end={res.get('end_reason')}"
                        print(
                            f"[matrix] {res['opponent']:>7} @ {res['stage']:<12} lv={res['cpu_level']} "
                            f"won={int(res['won'])} dmg={res['dmg_dealt']:5.1f}/{res['dmg_taken']:5.1f} "
                            f"sd={int(res['sds'])} off_ad={res['offstage_ad_per_min']:.2f} on_ad={res['onstage_ad_per_min']:.2f} "
                            f"btn={res['btn_press_rate']:.3f}{end_tag}",
                            flush=True,
                        )

    def _agg(rs):
        d = float(np.mean([x["dmg_dealt"] for x in rs]))
        t = float(np.mean([x["dmg_taken"] for x in rs]))
        return {
            "n": len(rs),
            "win": float(np.mean([x["won"] for x in rs])),
            "dmg_dealt": d,
            "dmg_taken": t,
            "ratio": d / max(1e-6, t),
            "sds": float(np.mean([x["sds"] for x in rs])),
            "off_ad_m": float(np.mean([x["offstage_ad_per_min"] for x in rs])),
            "on_ad_m": float(np.mean([x["onstage_ad_per_min"] for x in rs])),
            "btn_rate": float(np.mean([x["btn_press_rate"] for x in rs])),
            "guard_pct": float(np.mean([x.get("guard_pct", 0.0) for x in rs])),
            "atk_air_pct": float(np.mean([x.get("atk_air_pct", 0.0) for x in rs])),
            "spec_lw_pct": float(np.mean([x.get("spec_lw_pct", 0.0) for x in rs])),
            "s3_pct": float(np.mean([x.get("s3_pct", 0.0) for x in rs])),
            "s4_pct": float(np.mean([x.get("s4_pct", 0.0) for x in rs])),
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
    by_opp = {}
    by_stage = {}
    for k in opps:
        rs = [x for x in results if x["opponent"] == k]
        if rs:
            by_opp[k] = _agg(rs)
    for k in stgs:
        rs = [x for x in results if x["stage"] == k]
        if rs:
            by_stage[k] = _agg(rs)
    return {
        "overall": overall,
        "by_opponent": by_opp,
        "by_stage": by_stage,
        "matches": results,
        "elapsed_s": time.monotonic() - t0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--onnx-path", default=None, help="optional ONNX sidecar for faster eval inference")
    ap.add_argument("--fighter", default="ganon")
    ap.add_argument("--opponents", default="ganon,captain,lucina,roy,ike")
    ap.add_argument("--opponent-type", default="cpu", choices=("cpu", "patient"))
    ap.add_argument("--stages", default="end,battle_field")
    ap.add_argument("--cpu-level", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--stock", type=int, default=3)
    ap.add_argument("--time-minutes", type=int, default=5, help="match timer (matches rl_train.py CPU default)")
    ap.add_argument("--delay", type=int, default=12)
    ap.add_argument("--self-delay", type=int, default=None)
    ap.add_argument("--opp-delay", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--worker-base-id", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=7000)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    opps = [x.strip() for x in args.opponents.split(",") if x.strip()]
    stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    out_data = run_eval_matrix(
        args.checkpoint,
        onnx_path=args.onnx_path,
        fighter=args.fighter,
        opponents=opps,
        opponent_type=args.opponent_type,
        stages=stages,
        cpu_level=int(args.cpu_level),
        repeats=int(args.repeats),
        stock=int(args.stock),
        time_minutes=int(args.time_minutes),
        delay=int(args.delay),
        self_delay=args.self_delay,
        opp_delay=args.opp_delay,
        temperature=float(args.temperature),
        workers=int(args.workers),
        worker_base_id=int(args.worker_base_id),
        seed_base=int(args.seed_base),
    )
    overall = out_data["overall"]
    by_opp = out_data["by_opponent"]
    by_stage = out_data["by_stage"]

    self_d = args.delay if args.self_delay is None else args.self_delay
    opp_d = args.delay if args.opp_delay is None else args.opp_delay
    delay_lbl = f"delay={self_d}f" if self_d == opp_d else f"self={self_d}f/opp={opp_d}f"
    print(f"\n[matrix] OVERALL ({overall['n']} matches in {out_data['elapsed_s']:.1f}s vs Lv.{args.cpu_level}, {delay_lbl}, t={args.time_minutes}m):")
    print(f"  win={overall['win']:.1%} dmg={overall['dmg_dealt']:.1f}/{overall['dmg_taken']:.1f} ({overall['ratio']:.2f}x) "
          f"sd={overall['sds']:.2f} off_ad={overall['off_ad_m']:.2f} on_ad={overall['on_ad_m']:.2f} btn={overall['btn_rate']:.3f} "
          f"grd={overall['guard_pct']:.2f}% air={overall['atk_air_pct']:.2f}% sp_lw={overall['spec_lw_pct']:.2f}% "
          f"s3={overall['s3_pct']:.2f}% s4={overall['s4_pct']:.2f}% "
          f"whf={overall['whiff_smash_count']:.1f}(s{overall['max_whiff_streak']}) "
          f"ledge={overall['cliff_climb_pct']:.0f}/{overall['cliff_attack_pct']:.0f}/"
          f"{overall['cliff_roll_pct']:.0f}/{overall['cliff_jump_pct']:.0f}/{overall['cliff_drop_pct']:.0f}%")
    print("[matrix] BY OPPONENT:")
    for k, a in by_opp.items():
        print(f"  {k:>7}: n={a['n']} win={a['win']:.1%} dmg={a['dmg_dealt']:.1f}/{a['dmg_taken']:.1f} ({a['ratio']:.2f}x) sd={a['sds']:.2f} off_ad={a['off_ad_m']:.2f}")
    print("[matrix] BY STAGE:")
    for k, a in by_stage.items():
        print(f"  {k:>12}: n={a['n']} win={a['win']:.1%} dmg={a['dmg_dealt']:.1f}/{a['dmg_taken']:.1f} ({a['ratio']:.2f}x) sd={a['sds']:.2f} off_ad={a['off_ad_m']:.2f}")

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"overall": overall, "by_opponent": by_opp, "by_stage": by_stage, "matches": out_data["matches"]}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

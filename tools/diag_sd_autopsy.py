#!/usr/bin/env python3
"""SD autopsy + cliff_wait exit breakdown over parallel unseen-seed Lv.9 matches."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import Console, MatchState  # noqa: E402
from libultimate.console import build_debug_match, default_multi_menu_sequence  # noqa: E402
from libultimate.controller import ControlMode, Controller, ControllerAction  # noqa: E402
from src.constants import get_stage_bounds  # noqa: E402
from src.encoding import CSTICK_CLASS_TO_XY, EncodingSpec, encode_live_frame  # noqa: E402
from src.eval_live import _compute_match_stats, make_split_obs_state  # noqa: E402
from src.onnx_policy import OnnxStepPolicy  # noqa: E402


def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    ck = torch.load(task["ckpt"], map_location="cpu", weights_only=False)
    spec = EncodingSpec(ck["encoding_spec"])
    arch = ck.get("arch", {}) or {}
    mcfg = ck.get("model_config", {}) or {}
    include_plats = int(mcfg.get("cont_dim", 48)) >= 54
    ort_pol = OnnxStepPolicy(
        task["onnx"],
        num_layers=int(arch.get("num_layers", 2)),
        hidden_dim=int(arch.get("hidden_dim", 384)),
        intra_threads=1,
        seed=int(task["seed"]) * 31 + int(task["worker_id"]),
    )
    ort_hx = ort_pol.init_hidden()
    opp_q: collections.deque = collections.deque()
    prev_btn = spec.btn_pad_idx
    prev_main = spec.main_pad_idx
    prev_cs = spec.cstick_pad_idx
    agent_port = int(task["agent_port"])
    opp_port = 1 - agent_port
    opp_delay = int(task["opp_delay"])
    temp = float(task["temp"])

    line = build_debug_match(
        "ganon", "ganon",
        p1_type="human" if agent_port == 0 else "cpu",
        p2_type="human" if agent_port == 1 else "cpu",
        cpu=9, stage=task["stage"], stock=3, time_minutes=5,
        items="off", hazards="off",
        extra={"seed": str(int(task["seed"]))},
    )
    buf = []
    hist: collections.deque = collections.deque(maxlen=95)
    sd_logs: List[Dict[str, Any]] = []
    cliff_exits: collections.Counter = collections.Counter()
    last_dmg_i = -10**9
    ig_i = -1
    prev_stk = 3
    prev_pct = 0.0
    prev_sid = -1

    def _pol(st):
        nonlocal ort_hx, prev_btn, prev_main, prev_cs, last_dmg_i, ig_i, prev_stk, prev_pct, prev_sid
        buf.append(st)
        if int(st.match_state) != int(MatchState.IN_GAME):
            ort_hx = ort_pol.init_hidden()
            opp_q.clear()
            prev_btn = spec.btn_pad_idx
            prev_main = spec.main_pad_idx
            prev_cs = spec.cstick_pad_idx
            return None
        ig_i += 1
        if opp_delay == 0:
            opp_st = st
        else:
            opp_q.append(st)
            opp_st = opp_q[0] if len(opp_q) <= opp_delay else opp_q.popleft()
        obs_state = make_split_obs_state(st, opp_st, agent_port)
        enc = encode_live_frame(obs_state, agent_port, spec, include_platforms=include_plats)
        b_idx, m_idx, c_idx, _, _, ort_hx = ort_pol.act_step_rl(
            enc, prev_btn, prev_main, prev_cs, ort_hx, temperature=temp,
        )
        prev_btn, prev_main, prev_cs = b_idx, m_idx, c_idx
        btn_mask = spec.decode_button_combo(b_idx)
        sx, sy = spec.decode_main_stick(m_idx)
        cx, cy = CSTICK_CLASS_TO_XY[c_idx]

        sp = st.players[agent_port]
        op = st.players[opp_port]
        if float(sp.percent) - prev_pct > 0.1:
            last_dmg_i = ig_i
        sid = int(sp.status_id)
        if prev_sid == 118 and sid != 118:
            cliff_exits[sid] += 1

        hist.append({
            "ig": ig_i,
            "sid": sid,
            "x": round(float(sp.x), 1),
            "y": round(float(sp.y), 1),
            "ox": round(float(op.x), 1),
            "oy": round(float(op.y), 1),
            "jumps": int(sp.jumps_left),
            "facing": int(round(float(sp.facing))),
            "btn": int(btn_mask),
            "sx": round(float(sx), 2),
            "sy": round(float(sy), 2),
            "on_gnd": int(bool(sp.on_ground)),
            "pct": round(float(sp.percent), 1),
        })

        if int(sp.stocks) < prev_stk:
            bounds = get_stage_bounds(int(st.stage_id))
            edge_x = float(bounds["edge_x"])
            is_sd = (ig_i - last_dmg_i) > 180 or prev_pct < 60.0
            if is_sd:
                sd_logs.append({
                    "seed": int(task["seed"]),
                    "stage": task["stage"],
                    "agent_port": agent_port,
                    "edge_x": edge_x,
                    "dmg_age": ig_i - last_dmg_i,
                    "prev_pct": round(prev_pct, 1),
                    "tail": list(hist)[-90:],
                })
        prev_stk = int(sp.stocks)
        prev_pct = float(sp.percent)
        prev_sid = sid

        c = Controller()
        c.set(agent_port, ControllerAction(
            mode=int(ControlMode.OVERRIDE),
            buttons=btn_mask, stick_x=sx, stick_y=sy, cstick_x=cx, cstick_y=cy,
        ))
        return c

    console = Console(
        worker_id=int(task["worker_id"]),
        ssbu_ai_root=AI_ROOT,
        read_timeout=60.0, connect_timeout=180.0,
        worker_root=AI_ROOT / "data" / "workers" / f"diag_w{task['worker_id']}",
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
    ms = _compute_match_stats(buf, agent_port)
    ms.update({
        "stage": task["stage"], "seed": int(task["seed"]), "agent_port": agent_port,
        "cliff_exits": dict(cliff_exits),
        "sd_logs": sd_logs,
    })
    return ms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="checkpoints/phase_c2/rl_eval_upd0120.pt")
    ap.add_argument("--onnx", default="checkpoints/phase_c2/rl_eval_upd0120.onnx")
    ap.add_argument("--seed-base", type=int, default=8200)
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--opp-delay", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--worker-base-id", type=int, default=300)
    ap.add_argument("--out-json", default="state/diag_c3_sd_autopsy_u120.json")
    args = ap.parse_args()

    half = args.matches // 2
    tasks = [
        {
            "ckpt": args.ckpt, "onnx": args.onnx,
            "stage": "end" if i < half else "battle_field",
            "agent_port": i % 2,
            "seed": args.seed_base + i,
            "opp_delay": args.opp_delay,
            "temp": args.temperature,
        }
        for i in range(args.matches)
    ]

    t0 = time.monotonic()
    results = []
    free = [args.worker_base_id + i for i in range(args.workers)]
    in_flight: Dict[concurrent.futures.Future, int] = {}
    pending = list(tasks)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        while pending or in_flight:
            while pending and free:
                slot = free.pop(0)
                t = pending.pop(0)
                t["worker_id"] = slot
                in_flight[ex.submit(_run_one, t)] = slot
            done, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                free.append(in_flight.pop(fut))
                r = fut.result()
                results.append(r)
                print(
                    f"[autopsy] seed={r['seed']} {r['stage']:<12} won={int(r['won'])} "
                    f"dmg={r['dmg_dealt']:.1f}/{r['dmg_taken']:.1f} sd={int(r['sds'])} cliff={r['cliff_exits']}",
                    flush=True,
                )

    wins = sum(r["won"] for r in results)
    sds = sum(r["sds"] for r in results)
    all_cliff: collections.Counter = collections.Counter()
    for r in results:
        for k, v in r["cliff_exits"].items():
            all_cliff[int(k)] += v
    tot_c = sum(all_cliff.values())
    all_sds = [sd for r in results for sd in r["sd_logs"]]
    print(f"\n[autopsy] DONE in {time.monotonic()-t0:.1f}s: win={int(wins)}/{args.matches} ({wins/args.matches:.1%}), total SDs={int(sds)} ({sds/args.matches:.2f}/m)")
    print(f"[autopsy] cliff_wait exits: {dict(all_cliff)} -> cliff_attack(120)={all_cliff.get(120,0)}/{tot_c} ({100*all_cliff.get(120,0)/max(1,tot_c):.1f}%)")
    for i, sd in enumerate(all_sds):
        tail = sd["tail"]
        edge = sd["edge_x"]
        off_frames = [f for f in tail if abs(f["x"]) > edge]
        spec_s = any(f["sid"] == 477 for f in off_frames)
        spec_lw = any(f["sid"] == 479 for f in off_frames)
        spec_hi = any(f["sid"] == 478 for f in off_frames)
        esc_air = any(f["sid"] == 34 for f in off_frames)
        uniq_sids = list(dict.fromkeys(f["sid"] for f in tail[-60:]))
        print(f"  SD#{i+1}: seed={sd['seed']} {sd['stage']} pct={sd['prev_pct']} dmg_age={sd['dmg_age']} "
              f"spec_s={spec_s} spec_lw={spec_lw} spec_hi={spec_hi} esc_air={esc_air} uniq_last60={uniq_sids}")
        pts = tail[::10] + tail[-3:]
        print("    (sid,x,y,j,f,btn,sx,sy):", [(p["sid"], p["x"], p["y"], p["jumps"], p["facing"], p["btn"], p["sx"], p["sy"]) for p in pts])

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

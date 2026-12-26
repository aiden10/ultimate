#!/usr/bin/env python3
"""Gate 0 throughput benchmark: N parallel null-renderer headless Lv.9 CPU workers.

Measures in-game logic FPS per worker after a short warmup over a fixed wall-clock window.
Pass criterion (default): every worker sustains >= 4.0x realtime (240 FPS at 60 FPS baseline).

Usage:
    python tests/bench_gate0.py --workers 4 --seconds 180 --threshold 4.0
    python tests/bench_gate0.py --seconds 15 --threshold 4.0   # quick check
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

BASELINE_FPS = 60.0


def _worker_main(args) -> int:
    from libultimate import Console, MatchState, ActionFlags
    from libultimate.console import build_debug_match, default_menu_sequence

    wid = int(args.worker_id)
    duration = float(args.seconds)
    warmup = int(args.warmup)
    stats = {"worker_id": wid, "measured_frames": 0, "elapsed": 0.0, "fps": 0.0,
             "speedup": 0.0, "total_packets": 0, "status": "running", "error": None}
    t0 = time.perf_counter()
    state = {"ig_started": 0, "measure_t0": None, "measured": 0, "done": False}
    try:
        console = Console(worker_id=wid, ssbu_ai_root=AI_ROOT, read_timeout=float(args.read_timeout),
                          connect_timeout=float(args.connect_timeout))
        debug_match = build_debug_match(
            "fox", "mario", p1_type="cpu", p2_type="cpu", cpu=9,
            stage=args.stage, stock=99, time_minutes=99, items="off", hazards="off",
        )
        console.launch(debug_match=debug_match, seq=default_menu_sequence(),
                       deterministic=False, headless=True, renderer="null", skip_movies=30)

        def policy(st):
            stats["total_packets"] += 1
            if st.match_state == MatchState.IN_GAME:
                state["ig_started"] += 1
                if state["measure_t0"] is None and state["ig_started"] >= warmup:
                    state["measure_t0"] = time.perf_counter()
                elif state["measure_t0"] is not None:
                    state["measured"] += 1
                    elapsed = time.perf_counter() - state["measure_t0"]
                    if elapsed >= duration and not state["done"]:
                        state["done"] = True
                        return (None, ActionFlags.SHUTDOWN)
            elif st.match_state == MatchState.RESULTS:
                raise RuntimeError("match ended before benchmark window completed")
            return None

        console.serve(policy, max_frames=None, shutdown_on_exit=True,
                      connect_timeout=float(args.connect_timeout))
        try:
            console.wait(timeout=10.0)
        except Exception:
            pass
        finally:
            try:
                console.close(terminate=True)
            except Exception:
                pass
        if state["measure_t0"] is None:
            raise RuntimeError("never reached in-game warmup")
        elapsed = time.perf_counter() - state["measure_t0"]
        stats["elapsed"] = elapsed
        stats["measured_frames"] = state["measured"]
        stats["fps"] = state["measured"] / elapsed if elapsed > 0 else 0.0
        stats["speedup"] = stats["fps"] / BASELINE_FPS
        stats["status"] = "done" if state["done"] else "incomplete"
    except Exception as e:
        stats["status"] = "error"
        stats["error"] = f"{type(e).__name__}: {e}"
    stats["wall_s"] = round(time.perf_counter() - t0, 2)
    print("BENCH_JSON " + json.dumps(stats), flush=True)
    return 0 if stats["status"] == "done" else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--threshold", type=float, default=4.0)
    ap.add_argument("--stage", default="end")
    ap.add_argument("--read-timeout", type=float, default=120.0)
    ap.add_argument("--connect-timeout", type=float, default=180.0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--keep-worker-dirs", action="store_true")
    args = ap.parse_args(argv)
    if args.worker:
        return _worker_main(args)

    workers = int(args.workers)
    procs = []
    t0 = time.monotonic()
    for i in range(workers):
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "--worker-id", str(i),
            "--seconds", str(args.seconds), "--warmup", str(args.warmup),
            "--stage", args.stage,
            "--read-timeout", str(args.read_timeout),
            "--connect-timeout", str(args.connect_timeout),
        ]
        procs.append(subprocess.Popen(cmd, cwd=str(AI_ROOT), stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True))
    results = []
    timeout_s = float(args.seconds) + float(args.connect_timeout) + 120.0
    for i, p in enumerate(procs):
        try:
            out, _ = p.communicate(timeout=max(30.0, timeout_s - (time.monotonic() - t0)))
        except subprocess.TimeoutExpired:
            p.kill()
            out, _ = p.communicate()
            results.append({"worker_id": i, "status": "timeout", "error": "parent timeout"})
            continue
        rec = None
        for line in out.splitlines():
            if line.startswith("BENCH_JSON "):
                try:
                    rec = json.loads(line[len("BENCH_JSON "):])
                except Exception:
                    rec = None
        if rec is None:
            rec = {"worker_id": i, "status": "error", "error": out[-500:] or f"rc={p.returncode}"}
        results.append(rec)
    print(f"Gate 0 benchmark: {workers} workers, {args.seconds:.1f}s measurement window, "
          f"threshold {args.threshold:.2f}x ({args.threshold * BASELINE_FPS:.1f} FPS)")
    ok = True
    for rec in sorted(results, key=lambda r: r.get("worker_id", 0)):
        if rec.get("status") == "done":
            passed = rec.get("fps", 0.0) >= args.threshold * BASELINE_FPS
            ok = ok and passed
            print(f"  worker {rec['worker_id']}: {rec['fps']:.1f} FPS "
                  f"({rec['speedup']:.2f}x) frames={rec['measured_frames']} "
                  f"elapsed={rec['elapsed']:.2f}s {'PASS' if passed else 'FAIL'}")
        else:
            ok = False
            print(f"  worker {rec.get('worker_id')}: {rec.get('status')} error={rec.get('error')}")
    total = sum(r.get("fps", 0.0) for r in results)
    print(f"  aggregate: {total:.1f} FPS ({total / BASELINE_FPS:.2f}x total); "
          f"wall={time.monotonic() - t0:.1f}s -> {'PASS' if ok else 'FAIL'}")
    if not args.keep_worker_dirs:
        for i in range(workers):
            shutil.rmtree(AI_ROOT / "data" / "workers" / f"w{i}", ignore_errors=True)
        try:
            shutil.rmtree(AI_ROOT / "data" / "workers", ignore_errors=True)
        except Exception:
            pass
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

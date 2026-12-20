#!/usr/bin/env python3
"""Gate 0 replay storage round-trip test.

Collects N episodes via src/collect_raw.py (default 10), then verifies every .npz:
  * validate_raw_episode passes, and corrupted variants are rejected;
  * load -> save -> load preserves every array exactly;
  * compact size relative to the raw 208-byte StatePacket stream;
  * recorded controls decode and drive make_replay_policy at the expected next frame.
Optional --live-replay also runs one deterministic episode back through the live game and checks
state agreement with lag tolerance.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.gamestate import ActionFlags, GameState, MatchState, STATE_PACKET_SIZE  # noqa: E402
from libultimate.replay import (  # noqa: E402
    ReplayValidationError, compare_replay_states, decode_control_arrays, load_raw_episode,
    make_replay_policy, save_raw_episode, summarize_episode, validate_raw_episode,
)


def _expected_action(ep, idx: int, port: int):
    scale = float(np.asarray(ep["ctrl_scale"]).item())
    prefix = f"p{port + 1}"
    return {
        "buttons": int(np.asarray(ep[f"{prefix}_buttons"])[idx]) & 0x1F,
        "stick_x": float(np.asarray(ep[f"{prefix}_stick_x"])[idx]) / scale,
        "stick_y": float(np.asarray(ep[f"{prefix}_stick_y"])[idx]) / scale,
        "cstick_x": float(np.asarray(ep[f"{prefix}_cstick_x"])[idx]) / scale,
        "cstick_y": float(np.asarray(ep[f"{prefix}_cstick_y"])[idx]) / scale,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matches", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=260,
                    help="short truncated matches for a fast round-trip; >= ~220 includes in-game frames")
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--out", default="data/test_roundtrip")
    ap.add_argument("--live-replay", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)
    out_dir = (AI_ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    shutil.rmtree(out_dir, ignore_errors=True)
    cmd = [
        sys.executable, str(AI_ROOT / "src" / "collect_raw.py"),
        "--matches", str(args.matches), "--workers", str(args.workers),
        "--out", str(out_dir), "--max-frames", str(args.max_frames),
        "--seed-base", str(args.seed_base), "--stock", "1", "--time-minutes", "7",
        "--deterministic",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(AI_ROOT), text=True, capture_output=True, timeout=600)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        print("FAIL: collector returned", proc.returncode)
        return 1
    manifest_path = out_dir / "manifest.jsonl"
    manifest = [json.loads(ln) for ln in manifest_path.read_text().splitlines() if ln.strip()]
    ok_recs = [r for r in manifest if r.get("status") == "completed"]
    errors = []
    if len(ok_recs) != args.matches:
        errors.append(f"manifest has {len(ok_recs)} completed, expected {args.matches}")
    episodes = []
    total_raw = 0
    total_saved = 0
    with tempfile.TemporaryDirectory(prefix="replay_rt_") as td:
        tmp = Path(td)
        for rec in ok_recs:
            path = Path(rec["path"])
            if not path.is_file():
                errors.append(f"{rec['job_id']}: missing file {path}")
                continue
            try:
                validate_raw_episode(path, strict=True)
            except Exception as e:
                errors.append(f"{rec['job_id']}: validation failed: {e}")
                continue
            ep = load_raw_episode(path)
            summary = summarize_episode(ep)
            n = summary["n_frames"]
            raw_size = n * STATE_PACKET_SIZE
            saved_size = path.stat().st_size
            total_raw += raw_size
            total_saved += saved_size
            if saved_size >= raw_size:
                errors.append(f"{rec['job_id']}: not compact ({saved_size} >= raw {raw_size})")
            # round-trip save -> load exact arrays
            rt_path = tmp / f"{rec['job_id']}_rt.npz"
            save_raw_episode(rt_path, ep)
            ep2 = load_raw_episode(rt_path)
            if set(ep2) != set(ep):
                errors.append(f"{rec['job_id']}: key set changed on round-trip")
            else:
                for key in ep:
                    if not np.array_equal(ep[key], ep2[key]):
                        errors.append(f"{rec['job_id']}: array {key} changed on round-trip")
                        break
            # corruption rejection
            if n > 0:
                bad = dict(ep)
                bad["p1_buttons"] = ep["p1_buttons"].copy()
                bad["p1_buttons"][0] = 0x7F
                try:
                    validate_raw_episode(bad)
                    errors.append(f"{rec['job_id']}: invalid button mask accepted")
                except ReplayValidationError:
                    pass
                bad2 = dict(ep)
                bad2["p1_x"] = ep["p1_x"].copy()
                bad2["p1_x"][0] = np.nan
                try:
                    validate_raw_episode(bad2)
                    errors.append(f"{rec['job_id']}: NaN x accepted")
                except ReplayValidationError:
                    pass
            # controls decode + replay policy mapping
            ig0 = int(summary["in_game_start"])
            ig1 = int(summary["in_game_end"])
            if ig0 >= 0 and ig1 >= ig0:
                policy = make_replay_policy(ep)
                for k in range(min(5, ig1 - ig0 + 1)):
                    st = GameState(frame=int(ep["frames"][ig0 + k]), match_id=int(ep["match_id"]),
                                   match_state=int(MatchState.IN_GAME))
                    ctrl = policy(st)
                    idx = ig0 + k + 1
                    if ctrl is None or idx >= n:
                        continue
                    for port in (0, 1):
                        exp = _expected_action(ep, idx, port)
                        act = ctrl.players[port]
                        if (int(act.buttons) != exp["buttons"]
                                or abs(act.stick_x - exp["stick_x"]) > 1e-4
                                or abs(act.stick_y - exp["stick_y"]) > 1e-4
                                or abs(act.cstick_x - exp["cstick_x"]) > 1e-4
                                or abs(act.cstick_y - exp["cstick_y"]) > 1e-4):
                            errors.append(f"{rec['job_id']}: replay policy mismatch at ig={k} port={port}")
                            break
            episodes.append((path, ep, summary))
            print(f"  {rec['job_id']}: frames={n} ig={summary['in_game_frames']} "
                  f"raw={raw_size}B saved={saved_size}B ratio={raw_size / max(saved_size, 1):.1f}x")

    if args.live_replay and episodes:
        from libultimate import Console
        from libultimate.console import build_debug_match, default_menu_sequence
        rec = ok_recs[0]
        path, ep, summary = episodes[0]
        policy_replay = make_replay_policy(ep)
        live_states = []
        max_frames = int(summary["n_frames"])
        def live_policy(st):
            live_states.append(st)
            if int(st.match_id) != int(ep["match_id"]):
                return None
            if st.match_state == MatchState.RESULTS or len(live_states) >= max_frames:
                return (None, ActionFlags.SHUTDOWN)
            return policy_replay(st)
        c = Console(worker_id=88, read_timeout=60.0, connect_timeout=120.0)
        try:
            c.launch(debug_match=build_debug_match(
                "lucina", rec.get("p2", "mario"), p1_type="cpu", p2_type="cpu", cpu=9,
                cpu1=9, cpu2=9, stage=rec.get("stage", "battle_field"), stock=1,
                time_minutes=7, items="off", hazards="off"),
                seq=default_menu_sequence(), deterministic=True, fixed_seed=int(rec["seed"]),
                headless=True, renderer="null", skip_movies=30)
            c.serve(live_policy, max_frames=None, shutdown_on_exit=True, connect_timeout=120.0)
            try:
                c.wait(timeout=10.0)
            except Exception:
                pass
        finally:
            c.close(terminate=True)
        cmpres = compare_replay_states(ep, live_states, lag_frames=2, atol=2.0, only_in_game=True)
        print(f"  live replay: compared={cmpres['compared']} matched={cmpres['matched']} "
              f"rate={cmpres['match_rate']:.3f} lag={cmpres['lag_histogram']}")
        if cmpres["compared"] > 0 and cmpres["match_rate"] < 0.75:
            errors.append(f"live replay agreement too low: {cmpres}")

    print(f"Replay round-trip: {len(ok_recs)}/{args.matches} episodes, "
          f"compression={total_raw / max(total_saved, 1):.1f}x, elapsed={time.monotonic() - t0:.1f}s")
    if not args.keep:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(AI_ROOT / "data" / "workers", ignore_errors=True)
    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

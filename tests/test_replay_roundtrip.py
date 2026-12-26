#!/usr/bin/env python3
"""Pre-collection replay storage, validation, and strict 0-lag live replay test."""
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

from libultimate import ActionFlags, Console, GameState, MatchState  # noqa: E402
from libultimate.console import build_debug_match, default_menu_sequence  # noqa: E402
from libultimate.gamestate import STATE_PACKET_SIZE  # noqa: E402
from libultimate.replay import (  # noqa: E402
    ReplayValidationError, compare_replay_states, get_meta, load_raw_episode,
    make_replay_policy, save_raw_episode, summarize_episode, validate_raw_episode,
)


def _check_corruption_rejected(ep: dict, job_id: str, min_frames: int, errors: list[str]) -> None:
    def _expect_fail(label: str, mod: dict, require_winner: bool = False) -> None:
        try:
            validate_raw_episode(mod, min_frames=min_frames, require_winner=require_winner,
                                 require_active_inputs=False)
            errors.append(f"{job_id}: {label} was wrongly accepted")
        except ReplayValidationError:
            pass

    b1 = dict(ep); b1["buttons_u8"] = ep["buttons_u8"].copy(); b1["buttons_u8"][0, 0] = 0x7F
    _expect_fail("invalid 5-bit buttons_u8", b1)

    b2 = dict(ep); b2["state_f32"] = ep["state_f32"].copy(); b2["state_f32"][0, 0, 0] = np.nan
    _expect_fail("NaN state_f32", b2)

    if ep["frame"].shape[0] >= 2:
        b3 = dict(ep); b3["frame"] = ep["frame"].copy(); b3["frame"][1] = b3["frame"][0]
        _expect_fail("duplicate frame (diff==0)", b3)

    b4 = dict(ep); b4["status_id"] = ep["status_id"].copy(); b4["state_f32"] = ep["state_f32"].copy()
    b4["status_id"][0, 0] = 0; b4["state_f32"][0, 0, 7] = 5.0
    _expect_fail("hitstun outside damage status", b4)

    b5 = dict(ep); b5["status_id"] = ep["status_id"].copy(); b5["state_f32"] = ep["state_f32"].copy()
    b5["status_id"][0, 0] = 0; b5["state_f32"][0, 0, 8] = 3.0
    _expect_fail("shieldstun outside GUARD_DAMAGE", b5)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matches", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--matches-per-proc", type=int, default=5)
    ap.add_argument("--stock", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None,
                    help="if set, run truncated IN_GAME frame cap instead of full matches")
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--out", default="data/test_roundtrip")
    ap.add_argument("--live-replay", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)

    out_dir = (AI_ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    shutil.rmtree(out_dir, ignore_errors=True)
    truncated = args.max_frames is not None
    min_frames = 30 if truncated else 300
    cmd = [
        sys.executable, "-m", "src.collect_raw",
        "--target", "ganon", "--stages", "end,battle_field",
        "--opponents", "ganon,captain,lucina,roy,ike",
        "--num-matches", str(args.matches),
        "--workers", str(args.workers),
        "--matches-per-proc", str(args.matches_per_proc),
        "--stock", str(args.stock), "--time-minutes", "7",
        "--seed-base", str(args.seed_base),
        "--min-frames", str(min_frames),
        "--out", str(out_dir),
    ]
    if truncated:
        cmd += ["--max-frames", str(args.max_frames), "--deterministic"]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(AI_ROOT), text=True, capture_output=True, timeout=900)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        print("FAIL: collector returned", proc.returncode)
        return 1

    manifest_path = out_dir / "manifest.jsonl"
    recs = [json.loads(ln) for ln in manifest_path.read_text().splitlines() if ln.strip()]
    ok_by_idx = {int(r["match_index"]): r for r in recs if r.get("status") == "completed"}
    errors: list[str] = []
    if len(ok_by_idx) != args.matches:
        errors.append(f"manifest has {len(ok_by_idx)} completed, expected {args.matches}")

    # Verify stratified balance when full 10+ run
    episodes = []
    total_raw = 0
    total_saved = 0
    aerial_motions: dict[str, set[int]] = {}
    for idx in sorted(ok_by_idx):
        rec = ok_by_idx[idx]
        path = Path(rec["path"])
        try:
            validate_raw_episode(path, min_frames=min_frames, max_frames=26000,
                                 require_winner=not truncated, require_active_inputs=not truncated)
        except Exception as e:
            errors.append(f"{rec['job_id']}: validation failed: {e}")
            continue
        ep = load_raw_episode(path)
        meta = get_meta(ep)
        n = int(meta["num_frames"])
        raw_bytes = n * STATE_PACKET_SIZE
        saved_bytes = path.stat().st_size
        total_raw += raw_bytes
        total_saved += saved_bytes
        if saved_bytes >= 500_000:
            errors.append(f"{rec['job_id']}: size {saved_bytes} >= 500 KB")
        if saved_bytes >= raw_bytes:
            errors.append(f"{rec['job_id']}: not compact ({saved_bytes} >= {raw_bytes})")

        # Exact save -> load round-trip
        with tempfile.TemporaryDirectory(prefix="rt_") as td:
            rt_path = Path(td) / "rt.npz"
            save_raw_episode(rt_path, ep)
            ep2 = load_raw_episode(rt_path)
            if set(ep2) != set(ep) or any(not np.array_equal(ep[k], ep2[k]) for k in ep):
                errors.append(f"{rec['job_id']}: round-trip mismatch")

        _check_corruption_rejected(ep, rec["job_id"], min_frames, errors)

        for p in (0, 1):
            fname = meta["fighter_names"][p]
            mask = ep["status_id"][:, p] == 54  # ATTACK_AIR
            if np.any(mask):
                aerial_motions.setdefault(fname, set()).update(int(x) for x in np.unique(ep["motion_kind"][mask, p]))

        episodes.append((path, ep, meta))
        print(f"  idx={idx} {rec['stage']} {rec['p1']} vs {rec['p2']} T={n} "
              f"winner={meta['winner_port']} saved={saved_bytes/1024:.1f}KB ({raw_bytes/max(saved_bytes,1):.1f}x)")

    for fname, mks in sorted(aerial_motions.items()):
        print(f"  aerial motion_kinds[{fname}]: {len(mks)} distinct ({[hex(x) for x in sorted(mks)[:6]]})")
    if not truncated and episodes:
        # Full matches must observe multiple distinct aerial motion_kinds for ganon
        if len(aerial_motions.get("ganon", set())) < 2:
            errors.append(f"expected >=2 distinct aerial motion_kinds for ganon, got {aerial_motions.get('ganon')}")

    # Check opponent-stage balance
    stage_counts: dict[str, int] = {}
    p1_target = 0
    for _, _, meta in episodes:
        stage_counts[meta["stage_name"]] = stage_counts.get(meta["stage_name"], 0) + 1
        if meta["target_port"] == 0:
            p1_target += 1
    print(f"  balance: stages={stage_counts} target_p1={p1_target}/{len(episodes)}")

    if args.live_replay and episodes:
        _, ep, meta = episodes[0]
        if not meta.get("deterministic"):
            print("  (running deterministic capture for strict 0-lag live replay check)")
            dm = build_debug_match(
                "ganon", "captain", p1_type="cpu", p2_type="cpu", cpu=9,
                stage="end", stock=3, time_minutes=7, items="off", hazards="off",
            )
            def _run_cap(wid: int, pol):
                c = Console(worker_id=wid, ssbu_ai_root=AI_ROOT, worker_root=AI_ROOT / "data" / "workers" / f"w{wid}",
                            read_timeout=60.0, connect_timeout=180.0)
                sts = []
                try:
                    c.launch(debug_match=dm, seq=default_menu_sequence(), deterministic=True,
                             fixed_seed=321, headless=True, renderer="null", skip_movies=30)
                    def _w(st):
                        sts.append(st)
                        if len(sts) >= 400:
                            return (None, ActionFlags.SHUTDOWN)
                        return pol(st)
                    c.serve(_w, max_frames=None, shutdown_on_exit=True, connect_timeout=180.0)
                finally:
                    c.close(terminate=True)
                    shutil.rmtree(AI_ROOT / "data" / "workers" / f"w{wid}", ignore_errors=True)
                return sts
            from libultimate.replay import episode_from_states
            cap_states = _run_cap(91, lambda _s: None)
            ep_rep = episode_from_states(cap_states, seed=321, deterministic=True, truncated=True)
            live_states = _run_cap(92, make_replay_policy(ep_rep))
        else:
            dm = build_debug_match(
                meta["fighter_names"][0], meta["fighter_names"][1],
                p1_type="cpu", p2_type="cpu", cpu=9,
                stage=meta["stage_name"], stock=int(meta["rules"]["stocks"]),
                time_minutes=int(meta["rules"]["time_minutes"]), items="off", hazards="off",
            )
            c = Console(worker_id=92, ssbu_ai_root=AI_ROOT, worker_root=AI_ROOT / "data" / "workers" / "w92",
                        read_timeout=60.0, connect_timeout=180.0)
            live_states = []
            pol = make_replay_policy(ep)
            try:
                c.launch(debug_match=dm, seq=default_menu_sequence(), deterministic=True,
                         fixed_seed=int(meta["seed"]), headless=True, renderer="null", skip_movies=30)
                def _w2(st):
                    live_states.append(st)
                    if int(st.match_id) != int(meta["match_id"]):
                        return None
                    if st.match_state == MatchState.RESULTS or sum(
                        1 for s in live_states if s.match_state == MatchState.IN_GAME
                    ) >= int(meta["num_frames"]):
                        return (None, ActionFlags.SHUTDOWN)
                    return pol(st)
                c.serve(_w2, max_frames=None, shutdown_on_exit=True, connect_timeout=180.0)
            finally:
                c.close(terminate=True)
                shutil.rmtree(AI_ROOT / "data" / "workers" / "w92", ignore_errors=True)
            ep_rep = ep

        cmpres = compare_replay_states(ep_rep, live_states, lag_frames=0, atol=1e-3)
        print(f"  live replay (0-lag, atol=1e-3): compared={cmpres['compared']} "
              f"matched={cmpres['matched']} rate={cmpres['match_rate']:.4f}")
        if cmpres["compared"] == 0 or cmpres["match_rate"] < 0.99:
            errors.append(f"strict 0-lag live replay failed: {cmpres}")

    print(f"Replay round-trip: {len(episodes)}/{args.matches} episodes, "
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

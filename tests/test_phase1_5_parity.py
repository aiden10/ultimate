#!/usr/bin/env python3
"""Phase 1.5 live bridge parity checks:
  1. Verifies IPC v2 fields (motion_kind, vx, vy, is_stop, can_cancel) and zero missing symbols.
  2. Verifies retreating C-stick aerial independence (stick_x=-1.0 + cstick_x=+1.0 while airborne
     triggers ATTACK_AIR without corrupting leftward horizontal drift).
  3. Diagnoses deterministic lock-step replay frame-by-frame agreement (0-frame lag).
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import ActionFlags, Button, Console, ControlMode, MatchState
from libultimate.console import build_debug_match, default_menu_sequence
from libultimate.controller import Controller, ControllerAction


def _check_worker_log(log_path: Path) -> list[str]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    errs = []
    for line in text.splitlines():
        if "[bridge] MISSING" in line:
            errs.append(line)
        if "[bridge] damage statuses:" in line or "[bridge] initialized" in line:
            print(" ", line)
    return errs


def test_cstick_and_v2_fields() -> int:
    print("=== Test 1: IPC v2 fields + retreating C-stick aerial (ganon on FD) ===")
    c = Console(worker_id=71, ssbu_ai_root=AI_ROOT, worker_root=AI_ROOT / "data" / "workers" / "w71",
                read_timeout=60.0, connect_timeout=180.0)
    ig_ord = -1
    records = []
    try:
        dm = build_debug_match(
            "ganon", "captain", p1_type="human", p2_type="cpu", cpu=1,
            stage="end", stock=3, time_minutes=7, items="off", hazards="off",
        )
        c.launch(debug_match=dm, seq=default_menu_sequence(),
                 deterministic=True, fixed_seed=123, headless=True, renderer="null", skip_movies=30)

        def policy(st):
            nonlocal ig_ord
            if st.match_state != MatchState.IN_GAME:
                return None
            ig_ord += 1
            records.append(st)
            if ig_ord >= 65:
                return (None, ActionFlags.SHUTDOWN)
            # Jump at frame 5..8, drift left at frame 12..60, inject cstick right at frame 24..27
            btn = 0
            sx = 0.0
            csx = 0.0
            if 5 <= ig_ord <= 8:
                btn = int(Button.JUMP)
            if 12 <= ig_ord <= 60:
                sx = -1.0
            if 24 <= ig_ord <= 27:
                csx = 1.0
            ctrl = Controller()
            ctrl.set(0, ControllerAction(ControlMode.OVERRIDE, btn, sx, 0.0, csx, 0.0))
            return ctrl

        c.serve(policy, max_frames=None, shutdown_on_exit=True, connect_timeout=180.0)
        log_errs = _check_worker_log(c.log_path)
    finally:
        c.close(terminate=True)
        shutil.rmtree(AI_ROOT / "data" / "workers" / "w71", ignore_errors=True)

    # Verify fields
    nonzero_mk = sum(1 for s in records if s.p1.motion_kind != 0)
    nonzero_v = sum(1 for s in records if abs(s.p1.vx) > 1e-4 or abs(s.p1.vy) > 1e-4)
    cancel_vals = {s.p1.can_cancel for s in records}
    stop_vals = {s.p1.is_stop for s in records}
    air_atk = [(i, s.p1.status_id, hex(s.p1.motion_kind), round(s.p1.x, 2), round(s.p1.vx, 3),
                round(s.p1.vy, 3), s.p1.facing, s.p1.on_ground, s.p1.can_cancel)
               for i, s in enumerate(records) if 20 <= i <= 40]
    print(f"  ig_frames={len(records)} nonzero_motion_kind={nonzero_mk} nonzero_vel={nonzero_v} "
          f"cancel_vals={cancel_vals} stop_vals={stop_vals}")
    for row in air_atk:
        print("   ", row)
    errs = list(log_errs)
    if nonzero_mk == 0:
        errs.append("motion_kind always 0")
    if nonzero_v == 0:
        errs.append("vx/vy always 0")
    saw_air_atk = any(s.p1.status_id == 54 for s in records[24:40])
    if not saw_air_atk:
        errs.append("cstick aerial did not enter status 54 (ATTACK_AIR)")
    # Horizontal drift must stay strictly leftward across aerial frames 26..36
    dx = records[36].p1.x - records[25].p1.x if len(records) > 36 else 0.0
    print(f"  aerial drift dx (frame 25->36) = {dx:.3f}")
    if dx >= -0.5:
        errs.append(f"aerial drift did not stay leftward (dx={dx:.3f})")
    if errs:
        for e in errs:
            print("  FAIL:", e)
        return 1
    print("  PASS")
    return 0


def test_deterministic_replay_diag() -> int:
    print("=== Test 2: Deterministic lock-step replay diagnostic (exact frame 0) ===")
    dm = build_debug_match(
        "ganon", "captain", p1_type="cpu", p2_type="cpu", cpu=9,
        stage="end", stock=3, time_minutes=7, items="off", hazards="off",
    )

    def run_once(wid: int, policy_fn):
        c = Console(worker_id=wid, ssbu_ai_root=AI_ROOT, worker_root=AI_ROOT / "data" / "workers" / f"w{wid}",
                    read_timeout=60.0, connect_timeout=180.0)
        states = []
        try:
            c.launch(debug_match=dm, seq=default_menu_sequence(),
                     deterministic=True, fixed_seed=777, headless=True, renderer="null", skip_movies=30)

            def wrap(st):
                states.append(st)
                if len(states) >= 400:
                    return (None, ActionFlags.SHUTDOWN)
                return policy_fn(st)

            c.serve(wrap, max_frames=None, shutdown_on_exit=True, connect_timeout=180.0)
        finally:
            c.close(terminate=True)
            shutil.rmtree(AI_ROOT / "data" / "workers" / f"w{wid}", ignore_errors=True)
        return states

    # Run A: pure PASSTHROUGH recording
    rec = run_once(72, lambda _st: None)
    # Run B: pure PASSTHROUGH baseline (proves engine determinism itself!)
    base = run_once(73, lambda _st: None)

    rec_ig = [s for s in rec if s.match_state == MatchState.IN_GAME]
    base_ig = [s for s in base if s.match_state == MatchState.IN_GAME]
    print(f"  rec total={len(rec)} ig={len(rec_ig)} first_ig_frame={rec_ig[0].frame if rec_ig else -1}")
    print(f"  base total={len(base)} ig={len(base_ig)} first_ig_frame={base_ig[0].frame if base_ig else -1}")
    exact_base = 0
    first_base_diff = None
    for i in range(min(len(rec_ig), len(base_ig))):
        a, b = rec_ig[i], base_ig[i]
        ok = (abs(a.p1.x - b.p1.x) < 1e-4 and abs(a.p1.y - b.p1.y) < 1e-4 and
              a.p1.status_id == b.p1.status_id and a.p2.status_id == b.p2.status_id and
              abs(a.p2.x - b.p2.x) < 1e-4 and abs(a.p2.y - b.p2.y) < 1e-4)
        if ok:
            exact_base += 1
        elif first_base_diff is None:
            first_base_diff = (i, a.frame, b.frame,
                               (a.p1.status_id, round(a.p1.x, 3), a.p1.ctrl.buttons, round(a.p1.ctrl.stick_x, 3)),
                               (b.p1.status_id, round(b.p1.x, 3), b.p1.ctrl.buttons, round(b.p1.ctrl.stick_x, 3)))
    print(f"  PASSTHROUGH vs PASSTHROUGH exact: {exact_base}/{min(len(rec_ig), len(base_ig))} first_diff={first_base_diff}")

    # Run C: OVERRIDE replay using recorded inputs (including last countdown -> ig0!)
    rec_ig0 = next((i for i, s in enumerate(rec) if s.match_state == MatchState.IN_GAME), -1)
    live_ig_idx = -1
    def replay_pol(st):
        nonlocal live_ig_idx
        if st.match_state == MatchState.IN_GAME:
            live_ig_idx += 1
            idx = rec_ig0 + live_ig_idx + 1
        elif live_ig_idx == -1 and st.match_state == MatchState.COUNTDOWN and st.frame == rec_ig0 - 1:
            # Feed recorded ig0 input on the last countdown frame
            idx = rec_ig0
        else:
            return None
        if idx < 0 or idx >= len(rec):
            return None
        src = rec[idx]
        ctrl = Controller()
        for p in (0, 1):
            cs = src.players[p].ctrl
            ctrl.set(p, ControllerAction(ControlMode.OVERRIDE, cs.buttons, cs.stick_x, cs.stick_y,
                                         cs.cstick_x, cs.cstick_y))
        return ctrl

    rep = run_once(74, replay_pol)
    rep_ig = [s for s in rep if s.match_state == MatchState.IN_GAME]
    exact_rep = 0
    first_rep_diff = None
    for i in range(min(len(rec_ig), len(rep_ig))):
        a, b = rec_ig[i], rep_ig[i]
        ok = (abs(a.p1.x - b.p1.x) < 1e-3 and abs(a.p1.y - b.p1.y) < 1e-3 and
              a.p1.status_id == b.p1.status_id and a.p2.status_id == b.p2.status_id and
              abs(a.p2.x - b.p2.x) < 1e-3 and abs(a.p2.y - b.p2.y) < 1e-3)
        if ok:
            exact_rep += 1
        elif first_rep_diff is None:
            first_rep_diff = (
                i, a.frame, b.frame,
                {"p1": (a.p1.status_id, round(a.p1.x, 3), round(a.p1.y, 3), a.p1.on_ground,
                        round(a.p1.ctrl.stick_x, 3), round(a.p1.ctrl.stick_y, 3),
                        round(a.p1.ctrl.cstick_x, 3), round(a.p1.ctrl.cstick_y, 3), a.p1.ctrl.buttons),
                 "p2": (a.p2.status_id, round(a.p2.x, 3), a.p2.ctrl.buttons)},
                {"p1": (b.p1.status_id, round(b.p1.x, 3), round(b.p1.y, 3), b.p1.on_ground,
                        round(b.p1.ctrl.stick_x, 3), round(b.p1.ctrl.stick_y, 3),
                        round(b.p1.ctrl.cstick_x, 3), round(b.p1.ctrl.cstick_y, 3), b.p1.ctrl.buttons),
                 "p2": (b.p2.status_id, round(b.p2.x, 3), b.p2.ctrl.buttons)},
            )
    print(f"  REPLAY(OVERRIDE) vs REC exact: {exact_rep}/{min(len(rec_ig), len(rep_ig))} first_diff={first_rep_diff}")
    return 0 if exact_rep == min(len(rec_ig), len(rep_ig)) and exact_rep > 0 else 1


if __name__ == "__main__":
    rc1 = test_cstick_and_v2_fields()
    rc2 = test_deterministic_replay_diag()
    raise SystemExit(0 if (rc1 == 0 and rc2 == 0) else 1)

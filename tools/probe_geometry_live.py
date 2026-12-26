#!/usr/bin/env python3
"""Live OVERRIDE geometry probe for Final Destination (3) and Battlefield (0).

Measures:
  * floor_y, exact GROUND->AIR edge_x (left/right), cliff-grab coordinates, and
    offstage verification on FD and BF.
  * Battlefield lower-left, lower-right, and top platform height (y) and X spans.
  * Live PlayerState.fighter_id verification for ganon, captain, lucina, roy, ike.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import ActionFlags, Button, Console, ControlMode, MatchState, SituationKind
from libultimate.console import build_debug_match, default_menu_sequence
from libultimate.controller import Controller, ControllerAction


def _run(wid: int, p1: str, p2: str, stage: str, fn):
    root = AI_ROOT / "data" / "workers" / f"w{wid}"
    c = Console(worker_id=wid, ssbu_ai_root=AI_ROOT, worker_root=root, read_timeout=60.0, connect_timeout=180.0)
    rows = []
    ig = -1
    try:
        dm = build_debug_match(p1, p2, p1_type="human", p2_type="cpu", cpu=1,
                               stage=stage, stock=3, time_minutes=7, items="off", hazards="off")
        c.launch(debug_match=dm, seq=default_menu_sequence(),
                 deterministic=True, fixed_seed=9, headless=True, renderer="null", skip_movies=30)

        def policy(st):
            nonlocal ig
            if st.match_state != MatchState.IN_GAME:
                return None
            ig += 1
            rows.append(st)
            res = fn(ig, st)
            if res == "STOP":
                return (None, ActionFlags.SHUTDOWN)
            return res

        c.serve(policy, max_frames=None, shutdown_on_exit=True, connect_timeout=180.0)
    finally:
        c.close(terminate=True)
        shutil.rmtree(root, ignore_errors=True)
    return rows


def probe_edges(stage: str, wid: int):
    # Walk right off edge with gentle walk stick (0.55) to avoid dash-momentum overshoot,
    # then hold left toward the wall/ledge to observe cliff-grab or airborne transition.
    def pol(ig, _st):
        if ig >= 320:
            return "STOP"
        ctrl = Controller()
        if ig < 190:
            ctrl.set(0, ControllerAction(ControlMode.OVERRIDE, 0, 0.55, 0.0, 0.0, 0.0))
        else:
            ctrl.set(0, ControllerAction(ControlMode.OVERRIDE, 0, -1.0, 0.0, 0.0, 0.0))
        return ctrl

    rows = _run(wid, "lucina", "ganon", stage, pol)
    last_ground = None
    first_air = None
    cliff = None
    floor_ys = set()
    for i, s in enumerate(rows):
        p = s.p1
        if p.on_ground:
            floor_ys.add(round(p.y, 3))
            last_ground = (i, round(p.x, 3), round(p.y, 3), p.status_id, p.situation_kind)
        elif first_air is None and last_ground is not None and i > 10:
            first_air = (i, round(p.x, 3), round(p.y, 3), p.status_id, p.situation_kind)
        if cliff is None and p.situation_kind == int(SituationKind.CLIFF):
            cliff = (i, round(p.x, 3), round(p.y, 3), p.status_id, p.on_ground)
    # Also note P1/P2 fighter IDs
    fids = (rows[0].p1.fighter_id, rows[0].p2.fighter_id) if rows else (-1, -1)
    return {
        "stage": stage, "stage_id": rows[0].stage_id if rows else -1,
        "fids": fids, "floor_ys": sorted(floor_ys)[:5],
        "last_ground": last_ground, "first_air": first_air, "cliff": cliff,
    }


def probe_bf_platforms(wid: int):
    # First jump left onto lower-left plat, walk right to find inner edge, then separate
    # run jumps from lower-left onto top plat.
    def pol_lower(ig, st):
        if ig >= 280:
            return "STOP"
        ctrl = Controller()
        sx, sy, btn = 0.0, 0.0, 0
        if ig < 40:
            sx = 0.0
        elif ig < 45:
            btn = int(Button.JUMP)  # full hop straight up from P1 spawn (~-40) onto lower-left plat
        elif ig < 95:
            sx = -0.3 if st.p1.x > -42 else 0.0  # land cleanly on lower-left plat
        elif ig < 170:
            sx = -0.5  # walk left off lower-left plat outer edge
        else:
            sx = 0.0
        ctrl.set(0, ControllerAction(ControlMode.OVERRIDE, btn, sx, sy, 0.0, 0.0))
        return ctrl

    rows_l = _run(wid, "lucina", "captain", "battle_field", pol_lower)
    plat_l = [(i, round(s.p1.x, 2), round(s.p1.y, 2), s.p1.on_ground)
              for i, s in enumerate(rows_l) if s.p1.on_ground and s.p1.y > 5.0]
    plat_l_min = min((x for _, x, _, _ in plat_l), default=None)
    plat_l_y = plat_l[0][2] if plat_l else None

    # Walk right off lower-left inner edge
    def pol_lower_r(ig, st):
        if ig >= 240:
            return "STOP"
        ctrl = Controller()
        sx, btn = 0.0, 0
        if 10 <= ig < 15:
            btn = int(Button.JUMP)
        elif ig >= 55:
            sx = 0.5
        ctrl.set(0, ControllerAction(ControlMode.OVERRIDE, btn, sx, 0.0, 0.0, 0.0))
        return ctrl

    rows_r = _run(wid + 1, "lucina", "roy", "battle_field", pol_lower_r)
    plat_r = [(i, round(s.p1.x, 2), round(s.p1.y, 2), s.p1.on_ground)
              for i, s in enumerate(rows_r) if s.p1.on_ground and s.p1.y > 5.0]
    plat_r_max = max((x for _, x, _, _ in plat_r), default=None)

    # Jump from lower-left plat onto top plat (walk right toward center while jumping)
    def pol_top(ig, st):
        if ig >= 320:
            return "STOP"
        ctrl = Controller()
        sx, btn = 0.0, 0
        if 10 <= ig < 15:
            btn = int(Button.JUMP)
        elif 55 <= ig < 60:
            btn = int(Button.JUMP)
            sx = 0.8
        elif 60 <= ig < 105:
            sx = 0.8 if st.p1.x < 0.0 else 0.0
        elif ig >= 130:
            sx = -0.5  # walk left off top plat edge
        ctrl.set(0, ControllerAction(ControlMode.OVERRIDE, btn, sx, 0.0, 0.0, 0.0))
        return ctrl

    rows_t = _run(wid + 2, "lucina", "ike", "battle_field", pol_top)
    plat_t = [(i, round(s.p1.x, 2), round(s.p1.y, 2), s.p1.on_ground)
              for i, s in enumerate(rows_t) if s.p1.on_ground and s.p1.y > 30.0]
    plat_t_y = plat_t[0][2] if plat_t else None
    plat_t_min = min((x for _, x, _, _ in plat_t), default=None)
    p2_fids = {
        "captain": rows_l[0].p2.fighter_id if rows_l else -1,
        "roy": rows_r[0].p2.fighter_id if rows_r else -1,
        "ike": rows_t[0].p2.fighter_id if rows_t else -1,
    }
    return {
        "lower_left_y": plat_l_y, "lower_left_min_x": plat_l_min, "lower_left_max_x": plat_r_max,
        "top_y": plat_t_y, "top_min_x": plat_t_min, "p2_fids": p2_fids,
        "plat_l_samples": len(plat_l), "plat_r_samples": len(plat_r), "plat_t_samples": len(plat_t),
    }


def main():
    fd = probe_edges("end", 81)
    bf = probe_edges("battle_field", 82)
    plats = probe_bf_platforms(83)
    print("FD:", fd)
    print("BF:", bf)
    print("BF_PLATS:", plats)


if __name__ == "__main__":
    main()

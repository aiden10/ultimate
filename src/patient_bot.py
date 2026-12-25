"""Scripted active ledge-trap / whiff-punish Ganondorf opponent (``patient_bot v2``).

Upgrades over v1 to punish live-play exploits directly during RL and stress-testing:
  * Active Ledge-Trap Mode: moves to ledge-trap spacing (~22-34 units inside the edge,
    facing offstage) when the opponent is offstage or in ``CLIFF_WAIT (118)``, alternating
    between holding shield for ``CLIFF_ATTACK (120)`` -> immediate F-Smash/Grab/Up-Smash
    punish and pre-emptive short-hop Dair timing above the ledge after >12 hang frames.
  * Startup-Triggered Whiff Punish: triggers dash-in F-Smash / Wizard's Foot (Down-B) /
    Dash Attack whenever the opponent enters ANY smash status (45..53) within |dx| < 85.
  * Standing-Still Bait Mode: periodically holds completely still (WAIT) at mid-range
    (|dx| ~ 55..85) for 60-120 frames, immediately punishing any empty smash thrown.
"""
from __future__ import annotations

import random
from typing import Any, Optional

from libultimate import ControlMode
from libultimate.controller import ControllerAction

from .constants import compute_is_offstage, get_stage_bounds
from .encoding import BTN_ATTACK, BTN_GRAB, BTN_GUARD, BTN_JUMP, BTN_SPECIAL

SMASH_STATUS_IDS = frozenset({45, 46, 47, 48, 49, 50, 51, 52, 53})
SMASH_ENDLAG_STATUS_IDS = frozenset({47, 50, 53})
CLIFF_WAIT_STATUS_ID = 118
CLIFF_ATTACK_STATUS_ID = 120
GUARD_STATUS_IDS = frozenset({27, 28, 29, 30})
GUARD_DAMAGE_STATUS_ID = 30
DASH_STATUS_IDS = frozenset({3, 4})


class PatientBot:
    """Stateful scripted ledge-trap / bait / whiff-punish opponent for IPC loops."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self._reset_state()

    def _reset_state(self) -> None:
        self._frames = 0
        self._shield_hold = 0
        self._oos_cooldown = 0
        self._punish_mode: Optional[str] = None
        self._punish_frames = 0
        self._punish_dir = 1.0
        self._last_jump_frame = -100
        self._last_upb_frame = -100
        self._last_ledge_act_frame = -100
        self._wait_btn_release = False
        # Active ledge-trap state
        self._opp_cliff_wait_frames = 0
        self._opp_prev_sid = -1
        self._ledge_trap_mode: str = "shield"  # "shield" or "sh_dair"
        self._ledge_trap_switch_frame = 0
        self._sh_dair_frames = -1
        # Standing-still bait state
        self._bait_frames = 0
        self._bait_cooldown = 0

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng.seed(int(seed))
        self._reset_state()

    def _act(self, buttons: int = 0, sx: float = 0.0, sy: float = 0.0) -> ControllerAction:
        return ControllerAction(
            mode=int(ControlMode.OVERRIDE),
            buttons=int(buttons),
            stick_x=float(sx),
            stick_y=float(sy),
            cstick_x=0.0,
            cstick_y=0.0,
        )

    def _recover(self, sp: Any, bounds: dict) -> ControllerAction:
        sx_pos = float(sp.x)
        sy_pos = float(sp.y)
        floor_y = float(bounds.get("floor_y", bounds.get("stage_y", 0.0)))
        to_stage = 1.0 if sx_pos < 0.0 else -1.0
        jumps_left = int(sp.jumps_left)
        vy = float(sp.vy)
        sid = int(sp.status_id)

        # Avoid overriding active Flame Choke (477) / Dark Dive (478) drift except steering inward.
        if sid in (477, 478):
            return self._act(0, to_stage, 0.25)

        if jumps_left > 0 and sy_pos < floor_y - 8.0 and vy < 0.3 and (self._frames - self._last_jump_frame) > 10:
            self._last_jump_frame = self._frames
            return self._act(BTN_JUMP, to_stage, 0.0)

        if sy_pos < floor_y - 18.0 and (self._frames - self._last_upb_frame) > 20:
            if jumps_left == 0 or sy_pos < floor_y - 45.0:
                self._last_upb_frame = self._frames
                return self._act(BTN_SPECIAL, to_stage * 0.55, 0.95)

        return self._act(0, to_stage, 0.0)

    def _ledge_option(self, sp: Any) -> ControllerAction:
        if (self._frames - self._last_ledge_act_frame) < 12:
            return self._act(0, 0.0, 0.0)
        to_stage = 1.0 if float(sp.x) < 0.0 else -1.0
        r = self._rng.random()
        self._last_ledge_act_frame = self._frames
        if r < 0.35:
            return self._act(BTN_GUARD, 0.0, 0.0)
        if r < 0.65:
            return self._act(0, to_stage, 0.0)
        if r < 0.85:
            return self._act(BTN_JUMP, to_stage * 0.6, 0.0)
        return self._act(BTN_ATTACK, 0.0, 0.0)

    def _choose_punish(self, abs_dx: float, *, oos: bool = False, ledge: bool = False) -> str:
        if ledge:
            if abs_dx < 36.0:
                return self._rng.choices(["sideb", "grab", "usmash"], weights=[0.55, 0.30, 0.15])[0]
            return self._rng.choices(["sideb", "fsmash", "dash_atk"], weights=[0.60, 0.25, 0.15])[0]
        if oos and abs_dx < 42.0:
            return self._rng.choices(["sideb", "grab", "usmash"], weights=[0.55, 0.30, 0.15])[0]
        if abs_dx < 52.0:
            return self._rng.choices(["sideb", "grab", "dash_atk", "usmash"], weights=[0.55, 0.20, 0.15, 0.10])[0]
        return self._rng.choices(["sideb", "downb", "dash_atk"], weights=[0.50, 0.35, 0.15])[0]

    def _step_punish(self, abs_dx: float, dir_to_opp: float) -> ControllerAction:
        mode = self._punish_mode
        f = self._punish_frames
        self._punish_frames += 1

        if mode == "grab":
            if f == 0:
                return self._act(BTN_GRAB, dir_to_opp, 0.0)
            self._punish_mode = None
            return self._act(0, 0.0, 0.0)

        if mode == "sideb":
            if f == 0:
                return self._act(BTN_SPECIAL, dir_to_opp, 0.0)
            self._punish_mode = None
            return self._act(0, 0.0, 0.0)

        if mode == "usmash":
            if f == 0 and abs_dx > 34.0:
                return self._act(0, dir_to_opp, 0.0)
            if f <= 3:
                self._punish_mode = None
                return self._act(BTN_ATTACK, 0.0, 1.0)
            self._punish_mode = None
            return self._act(0, 0.0, 0.0)

        if mode == "fsmash":
            if abs_dx > 44.0 and f < 6:
                return self._act(0, dir_to_opp, 0.0)
            if f <= 8:
                self._punish_mode = None
                return self._act(BTN_ATTACK, dir_to_opp, 0.0)
            self._punish_mode = None
            return self._act(0, 0.0, 0.0)

        if mode == "dash_atk":
            if abs_dx > 38.0 and f < 10:
                return self._act(0, dir_to_opp, 0.0)
            if f <= 12:
                self._punish_mode = None
                return self._act(BTN_ATTACK, dir_to_opp, 0.0)
            self._punish_mode = None
            return self._act(0, 0.0, 0.0)

        if mode == "downb":
            if f == 0:
                return self._act(BTN_SPECIAL, dir_to_opp * 0.25, -1.0)
            self._punish_mode = None
            return self._act(0, 0.0, 0.0)

        self._punish_mode = None
        return self._act(0, 0.0, 0.0)

    def _start_punish(self, mode: str, abs_dx: float, dir_to_opp: float) -> ControllerAction:
        self._punish_mode = mode
        self._punish_frames = 0
        self._punish_dir = dir_to_opp
        self._bait_frames = 0
        self._sh_dair_frames = -1
        act = self._step_punish(abs_dx, dir_to_opp)
        if act.buttons & (BTN_ATTACK | BTN_SPECIAL | BTN_GRAB):
            self._wait_btn_release = True
        return act

    def _step_sh_dair(self, sp: Any, opp_side: float) -> ControllerAction:
        f = self._sh_dair_frames
        self._sh_dair_frames += 1
        # Short-hop pulse (2 frames jump), then drift toward edge & press Dair ONLY when airborne (avoid grounded D-Smash!).
        if f == 0:
            return self._act(BTN_JUMP, opp_side * 0.15, 0.0)
        if f in (1, 2, 3, 4):
            return self._act(0, opp_side * 0.20, 0.0)
        if f in (5, 6, 7, 8):
            if not bool(sp.on_ground):
                self._wait_btn_release = True
                self._sh_dair_frames = 9
                return self._act(BTN_ATTACK, 0.0, -1.0)
            return self._act(0, opp_side * 0.20, 0.0)
        if f < 16:
            return self._act(0, -opp_side * 0.35, -0.5)
        self._sh_dair_frames = -1
        return self._act(0, -opp_side * 0.3, 0.0)

    def _step_ledge_trap(self, sp: Any, op: Any, bounds: dict, abs_dx: float, dir_to_opp: float) -> ControllerAction:
        opp_sid = int(op.status_id)
        self_sid = int(sp.status_id)
        edge_x = float(bounds.get("edge_x", abs(float(bounds["right_edge"]))))
        opp_side = 1.0 if float(op.x) >= 0.0 else -1.0
        # Desired ledge-trap anchor: ~18..30 units inside nearest stage edge on opponent's side.
        near_x = opp_side * (edge_x - 18.0)
        far_x = opp_side * (edge_x - 30.0)
        lo_x, hi_x = (min(near_x, far_x), max(near_x, far_x))
        target_x = opp_side * (edge_x - 24.0)
        sx_pos = float(sp.x)
        in_zone = (lo_x <= sx_pos <= hi_x)

        # Continue active short-hop Dair sequence if already started.
        if self._sh_dair_frames >= 0:
            return self._step_sh_dair(sp, opp_side)

        # Immediate punish on CLIFF_ATTACK recovery or shield on active CLIFF_ATTACK if shield is healthy.
        if self_sid == GUARD_DAMAGE_STATUS_ID:
            self._shield_hold = max(self._shield_hold, 2)
            return self._act(BTN_GUARD, 0.0, 0.0)
        if self._opp_prev_sid == CLIFF_ATTACK_STATUS_ID and opp_sid != CLIFF_ATTACK_STATUS_ID and abs_dx < 72.0:
            return self._start_punish(self._choose_punish(abs_dx, ledge=True), abs_dx, dir_to_opp)
        if opp_sid == CLIFF_ATTACK_STATUS_ID and abs_dx < 72.0 and float(sp.shield_hp) >= 16.0:
            self._shield_hold = 10
            return self._act(BTN_GUARD, 0.0, 0.0)

        # Move cleanly into ledge-trap spacing zone first.
        if not in_zone:
            move_dir = 1.0 if target_x > sx_pos else -1.0
            speed = 0.85 if abs(target_x - sx_pos) > 20.0 else 0.45
            return self._act(0, move_dir * speed, 0.0)

        # Alternate between shield-trap and pre-emptive short-hop Dair above the ledge.
        if (self._frames - self._ledge_trap_switch_frame) >= 36:
            self._ledge_trap_switch_frame = self._frames
            self._ledge_trap_mode = "sh_dair" if (self._rng.random() < 0.45) else "shield"

        if self._opp_cliff_wait_frames > 12 and self._ledge_trap_mode == "sh_dair" and bool(sp.on_ground):
            self._sh_dair_frames = 0
            self._ledge_trap_mode = "shield"
            self._ledge_trap_switch_frame = self._frames
            return self._step_sh_dair(sp, opp_side)

        # Hold shield facing offstage to reliably block CLIFF_ATTACK (120).
        self._shield_hold = max(self._shield_hold, 8)
        return self._act(BTN_GUARD, opp_side * 0.25 if int(sp.facing) != int(opp_side) else 0.0, 0.0)

    def step(self, state: Any, self_port: int) -> ControllerAction:
        self._frames += 1
        opp_port = 1 - int(self_port)
        sp = state.players[int(self_port)]
        op = state.players[opp_port]
        bounds = get_stage_bounds(int(state.stage_id))
        self_sid = int(sp.status_id)
        opp_sid = int(op.status_id)
        on_ground = bool(sp.on_ground)
        offstage = compute_is_offstage(sp, int(state.stage_id))
        opp_offstage = compute_is_offstage(op, int(state.stage_id))

        if opp_sid == CLIFF_WAIT_STATUS_ID:
            self._opp_cliff_wait_frames += 1
        else:
            self._opp_cliff_wait_frames = 0

        dx = float(op.x) - float(sp.x)
        abs_dx = abs(dx)
        dir_to_opp = 1.0 if dx >= 0.0 else -1.0
        away = -dir_to_opp

        if self._oos_cooldown > 0:
            self._oos_cooldown -= 1
        if self._bait_cooldown > 0:
            self._bait_cooldown -= 1

        # Save previous opp status cleanly before early returns.
        prev_opp_sid = self._opp_prev_sid
        self._opp_prev_sid = opp_sid

        # 1. Recover cleanly when offstage or hanging on ledge.
        if self_sid == CLIFF_WAIT_STATUS_ID:
            self._punish_mode = None
            self._shield_hold = 0
            self._sh_dair_frames = -1
            self._bait_frames = 0
            return self._ledge_option(sp)
        if offstage:
            self._punish_mode = None
            self._shield_hold = 0
            self._sh_dair_frames = -1
            self._bait_frames = 0
            return self._recover(sp, bounds)

        # 2. Release single-frame button pulse cleanly if needed.
        if self._wait_btn_release:
            self._wait_btn_release = False
            return self._act(0, 0.0, 0.0)

        # 3. Continue an active whiff-punish / OoS punish sequence.
        if self._punish_mode is not None:
            act = self._step_punish(abs_dx, dir_to_opp)
            if act.buttons & (BTN_ATTACK | BTN_SPECIAL | BTN_GRAB):
                self._wait_btn_release = True
            return act

        # 4. Out-of-shield punish right after absorbing a hit on shield.
        if self_sid == GUARD_DAMAGE_STATUS_ID:
            self._shield_hold = max(self._shield_hold, 3)
            return self._act(BTN_GUARD, 0.0, 0.0)
        if self._shield_hold > 0 and self_sid in GUARD_STATUS_IDS:
            self._shield_hold -= 1
            if self._shield_hold == 0 and abs_dx < 58.0 and self._oos_cooldown == 0:
                is_ledge_punish = (prev_opp_sid == CLIFF_ATTACK_STATUS_ID or opp_sid == CLIFF_ATTACK_STATUS_ID)
                self._oos_cooldown = 18
                return self._start_punish(
                    self._choose_punish(abs_dx, oos=True, ledge=is_ledge_punish),
                    abs_dx,
                    dir_to_opp,
                )
            return self._act(BTN_GUARD, 0.0, 0.0)

        # 5. Immediate punish on exiting CLIFF_ATTACK (120) or ANY smash status (45..53) within |dx| < 95.
        #    Prefer fast burst punishes (downb / dash_atk / sideb / usmash) rather than walking into F-Smash.
        if on_ground and prev_opp_sid == CLIFF_ATTACK_STATUS_ID and opp_sid != CLIFF_ATTACK_STATUS_ID and abs_dx < 72.0:
            self._shield_hold = 0
            return self._start_punish(self._choose_punish(abs_dx, ledge=True), abs_dx, dir_to_opp)
        if on_ground and opp_sid in SMASH_STATUS_IDS and abs_dx < 95.0:
            return self._start_punish(self._choose_punish(abs_dx, oos=False), abs_dx, dir_to_opp)

        # 6. Active Ledge-Trap Mode whenever opponent is offstage or in CLIFF_WAIT (118).
        #    Keep running an already-started short-hop Dair sequence even once airborne!
        if self._sh_dair_frames >= 0:
            opp_side = 1.0 if float(op.x) >= 0.0 else -1.0
            return self._step_sh_dair(sp, opp_side)
        if on_ground and (opp_offstage or opp_sid == CLIFF_WAIT_STATUS_ID or opp_sid == CLIFF_ATTACK_STATUS_ID):
            self._bait_frames = 0
            return self._step_ledge_trap(sp, op, bounds, abs_dx, dir_to_opp)

        # 6b. Anti-stall on Battlefield platforms: if opponent camps above us, jump & challenge.
        if on_ground and (float(op.y) - float(sp.y)) > 16.0 and abs_dx < 52.0 and (self._frames - self._last_jump_frame) > 22:
            self._last_jump_frame = self._frames
            self._bait_frames = 0
            return self._act(BTN_JUMP, dir_to_opp * 0.65, 0.0)
        if (not on_ground) and (float(op.y) - float(sp.y)) > -10.0 and abs_dx < 36.0 and (self._frames - self._last_jump_frame) <= 10:
            self._wait_btn_release = True
            return self._act(BTN_ATTACK, 0.0, 1.0)

        # 7. Shield incoming aerials (status 54) or close dashes, setting up free sideb/grab OoS punish!
        if on_ground and float(sp.shield_hp) >= 14.0 and (
            ((not bool(op.on_ground)) and opp_sid == 54 and abs_dx < 68.0)
            or (abs_dx < 28.0 and (opp_sid in DASH_STATUS_IDS or abs_dx < 20.0))
        ):
            self._shield_hold = 10
            self._bait_frames = 0
            return self._act(BTN_GUARD, 0.0, 0.0)

        # 8. Standing-Still Bait Mode: hold completely still at mid-range for 60-120 frames.
        if not on_ground:
            to_center = 1.0 if float(sp.x) < 0.0 else -1.0
            return self._act(0, to_center * 0.5, 0.0)

        if self._bait_frames > 0:
            self._bait_frames -= 1
            if abs_dx < 40.0:
                self._bait_frames = 0
            else:
                return self._act(0, 0.0, 0.0)

        if 55.0 <= abs_dx <= 85.0:
            if self._bait_cooldown == 0:
                self._bait_frames = self._rng.randint(60, 120)
                self._bait_cooldown = self._bait_frames + 45
            return self._act(0, 0.0, 0.0)

        if abs_dx < 55.0:
            edge_x = float(bounds.get("edge_x", abs(float(bounds["right_edge"]))))
            if abs(float(sp.x)) < edge_x - 16.0:
                return self._act(0, away * 0.45, 0.0)
            return self._act(0, 0.0, 0.0)

        # Gentle walk toward mid-range (never mindlessly dash in).
        return self._act(0, dir_to_opp * 0.48, 0.0)


__all__ = [
    "CLIFF_ATTACK_STATUS_ID",
    "CLIFF_WAIT_STATUS_ID",
    "PatientBot",
    "SMASH_ENDLAG_STATUS_IDS",
    "SMASH_STATUS_IDS",
]

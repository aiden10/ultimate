"""Compact per-match raw replay storage and validation (IPC v2 / schema_version=1).

Each episode is a zlib-compressed ``.npz`` archive written atomically (``.tmp`` + ``os.replace``)
containing ONLY ``IN_GAME`` frames (length ``T``):

  * ``meta_json``: UTF-8 JSON scalar with schema_version=1, alignment="state_end_t_input_t",
    raw_stage_id, stage_name, fighter_ids/names, port_types, cpu_levels, seed, worker_id,
    match_id, winner_port, num_frames, elapsed_wall_sec, avg_fps, rules, truncated.
  * ``frame``:       uint32[T]
  * ``state_f32``:   float32[T, 2, 9]
                     [x, y, vx, vy, percent, shield_hp, motion_frame, hitstun_frames, shieldstun_frames]
  * ``motion_kind``: uint64[T, 2]
  * ``status_id``:   int16[T, 2]
  * ``status_frame``:int16[T, 2]
  * ``stick_f16``:   float16[T, 2, 4]   [stick_x, stick_y, cstick_x, cstick_y]
  * ``discrete_i8``: int8[T, 2, 8]
                     [stocks, jumps_left, facing, on_ground, invulnerable, situation_kind, is_stop, can_cancel]
  * ``buttons_u8``:  uint8[T, 2]
  * optional ``cmd_flags``: uint32[T, 2, 4]  (only when include_cmd_flags=True)

Causal alignment contract (``state_end_t_input_t``):
  StatePacket[t] holds (end-of-frame-t state, frame-t input); ActionPacket returned for
  StatePacket[t] is applied on frame t+1. For zero-delay BC:
    obs[t] = state[t], prev_action[t] = input[t], target[t] = input[t+1].
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np

from .controller import Controller, ControllerAction
from .gamestate import (
    ActionState,
    ControlMode,
    GameState,
    IPC_VERSION,
    MatchState,
    STAGE_NAME_BY_ID,
)

SCHEMA_VERSION = 1
GAME_VERSION = "13.0.5"
ALIGNMENT_TAG = "state_end_t_input_t"
REPLAY_EXTENSION = ".npz"

# Verified v13.0.5 damage statuses (71..78 plus DAMAGE_FALL=79 and JUMP_BOARD=445).
DAMAGE_STATUS_IDS = frozenset({71, 72, 73, 74, 75, 76, 77, 78, 79, 445})
GUARD_DAMAGE_STATUS_ID = int(ActionState.GUARD_DAMAGE)  # 30

STATE_F32_COLS = (
    "x", "y", "vx", "vy", "percent", "shield_hp",
    "motion_frame", "hitstun_frames", "shieldstun_frames",
)
STICK_F16_COLS = ("stick_x", "stick_y", "cstick_x", "cstick_y")
DISCRETE_I8_COLS = (
    "stocks", "jumps_left", "facing", "on_ground",
    "invulnerable", "situation_kind", "is_stop", "can_cancel",
)

REQUIRED_KEYS = (
    "meta_json", "frame", "state_f32", "motion_kind",
    "status_id", "status_frame", "stick_f16", "discrete_i8", "buttons_u8",
)


class ReplayValidationError(ValueError):
    """Raised when a raw episode fails schema, alignment, finiteness, or gameplay validation."""


def _fighter_name(fid: int) -> str:
    try:
        from src.constants import FIGHTER_ID_TO_NAME
        return FIGHTER_ID_TO_NAME.get(int(fid), f"unknown_{fid}")
    except Exception:
        return f"unknown_{fid}"


def _stage_name(sid: int) -> str:
    try:
        from src.constants import resolve_stage
        name = resolve_stage(int(sid))
        if name is not None:
            return name
    except Exception:
        pass
    return STAGE_NAME_BY_ID.get(int(sid), f"stage_{sid}")


def get_meta(episode: Mapping[str, Any]) -> Dict[str, Any]:
    raw = episode["meta_json"]
    val = np.asarray(raw).item() if np.asarray(raw).ndim == 0 else np.asarray(raw).reshape(-1)[0].item()
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8")
    meta = json.loads(str(val))
    if not isinstance(meta, dict):
        raise ReplayValidationError("meta_json must decode to a JSON object")
    return meta


def episode_from_states(states: Iterable[GameState], *,
                        seed: Optional[int] = None,
                        worker_id: Optional[int] = None,
                        match_index: Optional[int] = None,
                        target_port: int = -1,
                        p1_type: str = "cpu",
                        p2_type: str = "cpu",
                        p1_cpu: int = 9,
                        p2_cpu: int = 9,
                        stock: int = 3,
                        time_minutes: int = 7,
                        items: str = "off",
                        hazards: str = "off",
                        deterministic: bool = False,
                        winner_port: Optional[int] = None,
                        elapsed_wall_sec: float = 0.0,
                        truncated: bool = False,
                        include_cmd_flags: bool = False,
                        fighter_names: Optional[Tuple[str, str]] = None,
                        stage_name: Optional[str] = None,
                        extra_meta: Optional[Mapping[str, Any]] = None) -> Dict[str, np.ndarray]:
    """Build a compact raw episode dict from the StatePackets of one match (IN_GAME slice)."""
    all_states = list(states)
    if not all_states:
        raise ValueError("cannot build an episode from zero states")
    ids = {int(s.match_id) for s in all_states}
    if len(ids) != 1:
        raise ValueError(f"states span multiple matches: {sorted(ids)}")
    match_id = ids.pop()

    if winner_port is None:
        winner_port = -1
        for s in reversed(all_states):
            if int(s.match_state) == int(MatchState.RESULTS):
                winner_port = int(s.winner_port)
                break

    ig_states = [s for s in all_states if int(s.match_state) == int(MatchState.IN_GAME)]
    if not ig_states:
        raise ValueError(f"match {match_id} has zero IN_GAME frames (total={len(all_states)})")
    t_len = len(ig_states)

    raw_stage_id = next((int(s.stage_id) for s in ig_states if int(s.stage_id) != 0),
                        int(ig_states[0].stage_id))
    p1_fid = next((int(s.p1.fighter_id) for s in ig_states if int(s.p1.fighter_id) >= 0),
                  int(ig_states[0].p1.fighter_id))
    p2_fid = next((int(s.p2.fighter_id) for s in ig_states if int(s.p2.fighter_id) >= 0),
                  int(ig_states[0].p2.fighter_id))
    wid = int(ig_states[0].worker_id if worker_id is None else worker_id)

    frame = np.empty((t_len,), dtype=np.uint32)
    state_f32 = np.empty((t_len, 2, 9), dtype=np.float32)
    motion_kind = np.empty((t_len, 2), dtype=np.uint64)
    status_id = np.empty((t_len, 2), dtype=np.int16)
    status_frame = np.empty((t_len, 2), dtype=np.int16)
    stick_f16 = np.empty((t_len, 2, 4), dtype=np.float16)
    discrete_i8 = np.empty((t_len, 2, 8), dtype=np.int8)
    buttons_u8 = np.empty((t_len, 2), dtype=np.uint8)
    cmd_flags = np.empty((t_len, 2, 4), dtype=np.uint32) if include_cmd_flags else None

    for i, s in enumerate(ig_states):
        frame[i] = int(s.frame) & 0xFFFFFFFF
        for port in (0, 1):
            p = s.players[port]
            state_f32[i, port, 0] = p.x
            state_f32[i, port, 1] = p.y
            state_f32[i, port, 2] = p.vx
            state_f32[i, port, 3] = p.vy
            state_f32[i, port, 4] = p.percent
            state_f32[i, port, 5] = p.shield_hp
            state_f32[i, port, 6] = p.motion_frame
            state_f32[i, port, 7] = p.hitstun_frames
            state_f32[i, port, 8] = p.shieldstun_frames
            motion_kind[i, port] = int(p.motion_kind) & 0xFFFFFFFFFFFFFFFF
            status_id[i, port] = max(-32768, min(32767, int(p.status_id)))
            status_frame[i, port] = max(-32768, min(32767, int(p.status_frame)))
            stick_f16[i, port, 0] = float(np.clip(p.ctrl.stick_x, -1.0, 1.0))
            stick_f16[i, port, 1] = float(np.clip(p.ctrl.stick_y, -1.0, 1.0))
            stick_f16[i, port, 2] = float(np.clip(p.ctrl.cstick_x, -1.0, 1.0))
            stick_f16[i, port, 3] = float(np.clip(p.ctrl.cstick_y, -1.0, 1.0))
            discrete_i8[i, port, 0] = max(0, min(127, int(p.stocks)))
            discrete_i8[i, port, 1] = max(0, min(127, int(p.jumps_left)))
            discrete_i8[i, port, 2] = -1 if int(p.facing) < 0 else 1
            discrete_i8[i, port, 3] = 1 if p.on_ground else 0
            discrete_i8[i, port, 4] = 1 if p.invulnerable else 0
            discrete_i8[i, port, 5] = max(-128, min(127, int(p.situation_kind)))
            discrete_i8[i, port, 6] = 1 if p.is_stop else 0
            discrete_i8[i, port, 7] = 1 if p.can_cancel else 0
            buttons_u8[i, port] = int(p.ctrl.buttons) & 0x1F
            if cmd_flags is not None:
                cf = list(getattr(p, "cmd_flags", (0, 0, 0, 0)))[:4]
                while len(cf) < 4:
                    cf.append(0)
                cmd_flags[i, port] = [int(x) & 0xFFFFFFFF for x in cf]

    fnames = list(fighter_names) if fighter_names is not None else [_fighter_name(p1_fid), _fighter_name(p2_fid)]
    sname = stage_name if stage_name is not None else _stage_name(raw_stage_id)
    elapsed = max(0.0, float(elapsed_wall_sec))
    avg_fps = (t_len / elapsed) if elapsed > 0.0 else 0.0

    # Capture first IN_GAME frame's exact input so deterministic replay can seed ig0 on frame-1.
    meta: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ipc_version": IPC_VERSION,
        "game_version": GAME_VERSION,
        "alignment": ALIGNMENT_TAG,
        "raw_stage_id": raw_stage_id,
        "stage_name": sname,
        "fighter_ids": [p1_fid, p2_fid],
        "fighter_names": fnames,
        "port_types": [str(p1_type), str(p2_type)],
        "cpu_levels": [int(p1_cpu), int(p2_cpu)],
        "target_port": int(target_port),
        "seed": -1 if seed is None else int(seed),
        "worker_id": wid,
        "match_id": match_id,
        "match_index": -1 if match_index is None else int(match_index),
        "winner_port": int(winner_port),
        "num_frames": t_len,
        "first_frame": int(frame[0]),
        "last_frame": int(frame[-1]),
        "elapsed_wall_sec": round(elapsed, 4),
        "avg_fps": round(avg_fps, 2),
        "deterministic": bool(deterministic),
        "truncated": bool(truncated),
        "rules": {
            "stocks": int(stock),
            "time_minutes": int(time_minutes),
            "items": str(items),
            "hazards": str(hazards),
        },
    }
    if extra_meta:
        meta.update(dict(extra_meta))

    arrays: Dict[str, np.ndarray] = {
        "meta_json": np.asarray(json.dumps(meta, sort_keys=True)),
        "frame": frame,
        "state_f32": state_f32,
        "motion_kind": motion_kind,
        "status_id": status_id,
        "status_frame": status_frame,
        "stick_f16": stick_f16,
        "discrete_i8": discrete_i8,
        "buttons_u8": buttons_u8,
    }
    if cmd_flags is not None:
        arrays["cmd_flags"] = cmd_flags
    return arrays


def save_raw_episode(path: Union[str, Path],
                     data: Union[Dict[str, np.ndarray], Iterable[GameState]],
                     **meta: Any) -> Path:
    """Save an episode (or list of GameStates) atomically as a compressed .npz file."""
    out = Path(path)
    if out.suffix.lower() != REPLAY_EXTENSION:
        out = out.with_suffix(REPLAY_EXTENSION)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = data if isinstance(data, Mapping) else episode_from_states(data, **meta)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, out)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return out


def load_raw_episode(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Load an episode .npz into a plain dict of numpy arrays."""
    with np.load(Path(path), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _as_episode_dict(episode: Union[str, Path, Mapping, np.lib.npyio.NpzFile]) -> Dict[str, np.ndarray]:
    if isinstance(episode, (str, Path)):
        return load_raw_episode(episode)
    if isinstance(episode, np.lib.npyio.NpzFile):
        return {k: episode[k] for k in episode.files}
    if isinstance(episode, Mapping):
        return dict(episode)
    raise TypeError(f"unsupported episode type: {type(episode)!r}")


def validate_raw_episode(episode: Union[str, Path, Mapping, np.lib.npyio.NpzFile],
                         *,
                         min_frames: int = 300,
                         max_frames: int = 26000,
                         require_winner: bool = True,
                         require_active_inputs: bool = True,
                         allowed_stage_ids: Optional[Iterable[int]] = None) -> bool:
    """Validate schema, shapes, monotonicity, finiteness, and gameplay invariants."""
    try:
        ep = _as_episode_dict(episode)
    except Exception as e:
        raise ReplayValidationError(f"cannot load episode: {e}") from e

    missing = [k for k in REQUIRED_KEYS if k not in ep]
    if missing:
        raise ReplayValidationError(f"missing required keys: {missing}")

    meta = get_meta(ep)
    if int(meta.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ReplayValidationError(f"unsupported schema_version: {meta.get('schema_version')!r}")
    if meta.get("alignment") != ALIGNMENT_TAG:
        raise ReplayValidationError(f"bad alignment tag: {meta.get('alignment')!r}")

    frame = np.asarray(ep["frame"])
    if frame.ndim != 1 or frame.dtype != np.uint32:
        raise ReplayValidationError(f"frame must be 1-D uint32, got {frame.shape} {frame.dtype}")
    t_len = int(frame.shape[0])
    if t_len != int(meta.get("num_frames", -1)):
        raise ReplayValidationError(f"frame len {t_len} != meta num_frames {meta.get('num_frames')}")
    if not (int(min_frames) <= t_len <= int(max_frames)):
        raise ReplayValidationError(f"num_frames={t_len} outside [{min_frames}, {max_frames}]")

    if t_len >= 2:
        diffs = np.diff(frame.astype(np.int64))
        if np.any(diffs != 1):
            bad = int(np.nonzero(diffs != 1)[0][0])
            raise ReplayValidationError(f"frame not strictly monotonic (diff={diffs[bad]} at idx={bad})")

    # Stage & fighter IDs
    raw_stage_id = int(meta.get("raw_stage_id", -1))
    valid_stages = set(int(x) for x in allowed_stage_ids) if allowed_stage_ids is not None else set(STAGE_NAME_BY_ID.keys())
    if raw_stage_id not in valid_stages:
        raise ReplayValidationError(f"invalid raw_stage_id={raw_stage_id}, allowed={sorted(valid_stages)}")
    fids = meta.get("fighter_ids", [])
    if len(fids) != 2 or int(fids[0]) < 0 or int(fids[1]) < 0:
        raise ReplayValidationError(f"invalid fighter_ids={fids!r}")

    winner = int(meta.get("winner_port", -1))
    if require_winner and winner not in (0, 1):
        raise ReplayValidationError(f"invalid winner_port={winner}")
    if not require_winner and winner not in (-1, 0, 1):
        raise ReplayValidationError(f"invalid winner_port={winner}")

    # Shapes & dtypes
    expected_specs = (
        ("state_f32", (t_len, 2, 9), np.float32),
        ("motion_kind", (t_len, 2), np.uint64),
        ("status_id", (t_len, 2), np.int16),
        ("status_frame", (t_len, 2), np.int16),
        ("stick_f16", (t_len, 2, 4), np.float16),
        ("discrete_i8", (t_len, 2, 8), np.int8),
        ("buttons_u8", (t_len, 2), np.uint8),
    )
    for key, shape, dtype in expected_specs:
        arr = np.asarray(ep[key])
        if arr.shape != shape or arr.dtype != dtype:
            raise ReplayValidationError(f"{key}: got {arr.shape} {arr.dtype}, expected {shape} {dtype}")
    if "cmd_flags" in ep:
        cf = np.asarray(ep["cmd_flags"])
        if cf.shape != (t_len, 2, 4) or cf.dtype != np.uint32:
            raise ReplayValidationError(f"cmd_flags: got {cf.shape} {cf.dtype}, expected {(t_len, 2, 4)} uint32")

    state_f32 = np.asarray(ep["state_f32"])
    stick_f16 = np.asarray(ep["stick_f16"])
    motion_kind = np.asarray(ep["motion_kind"])
    status_id = np.asarray(ep["status_id"])
    status_frame = np.asarray(ep["status_frame"])
    discrete_i8 = np.asarray(ep["discrete_i8"])
    buttons_u8 = np.asarray(ep["buttons_u8"])

    if not np.all(np.isfinite(state_f32)):
        raise ReplayValidationError("state_f32 contains NaN/Inf")
    if not np.all(np.isfinite(stick_f16)):
        raise ReplayValidationError("stick_f16 contains NaN/Inf")
    if np.any(buttons_u8 > 0x1F):
        raise ReplayValidationError("buttons_u8 outside 5-bit mask")
    if np.any(status_frame < 0):
        raise ReplayValidationError("status_frame contains negative values")
    if np.any((discrete_i8[:, :, 2] != -1) & (discrete_i8[:, :, 2] != 1)):
        raise ReplayValidationError("facing must be -1 or +1")
    for col, name in ((3, "on_ground"), (4, "invulnerable"), (6, "is_stop"), (7, "can_cancel")):
        vals = discrete_i8[:, :, col]
        if np.any((vals != 0) & (vals != 1)):
            raise ReplayValidationError(f"{name} must be 0/1")

    for port in (0, 1):
        if not np.any(motion_kind[:, port] != 0):
            raise ReplayValidationError(f"port {port}: motion_kind is all zero")
        if require_active_inputs:
            transitions = int(np.count_nonzero(np.diff(buttons_u8[:, port])))
            if transitions < 10:
                raise ReplayValidationError(f"port {port}: only {transitions} button transitions (< 10)")
            stick_var = float(np.var(stick_f16[:, port, :2].astype(np.float32)))
            if stick_var <= 0.0:
                raise ReplayValidationError(f"port {port}: zero main-stick variance")

        # Hitstun only allowed inside damage statuses.
        hs = state_f32[:, port, 7]
        if np.any(hs < 0.0):
            raise ReplayValidationError(f"port {port}: negative hitstun_frames")
        in_dmg = np.isin(status_id[:, port], list(DAMAGE_STATUS_IDS))
        if np.any((hs > 0.0) & (~in_dmg)):
            bad_idx = int(np.nonzero((hs > 0.0) & (~in_dmg))[0][0])
            raise ReplayValidationError(
                f"port {port}: hitstun={float(hs[bad_idx]):.2f} outside damage status "
                f"(status_id={int(status_id[bad_idx, port])}, frame={int(frame[bad_idx])})"
            )

        # Shieldstun only allowed inside GUARD_DAMAGE (30).
        ss = state_f32[:, port, 8]
        if np.any(ss < 0.0):
            raise ReplayValidationError(f"port {port}: negative shieldstun_frames")
        in_gd = status_id[:, port] == GUARD_DAMAGE_STATUS_ID
        if np.any((ss > 0.0) & (~in_gd)):
            bad_idx = int(np.nonzero((ss > 0.0) & (~in_gd))[0][0])
            raise ReplayValidationError(
                f"port {port}: shieldstun={float(ss[bad_idx]):.2f} outside GUARD_DAMAGE "
                f"(status_id={int(status_id[bad_idx, port])}, frame={int(frame[bad_idx])})"
            )

    return True


def summarize_episode(episode: Union[str, Path, Mapping]) -> Dict[str, Any]:
    ep = _as_episode_dict(episode)
    meta = get_meta(ep)
    return {
        "schema_version": int(meta.get("schema_version", 0)),
        "match_id": int(meta.get("match_id", 0)),
        "match_index": int(meta.get("match_index", -1)),
        "seed": int(meta.get("seed", -1)),
        "raw_stage_id": int(meta.get("raw_stage_id", 0)),
        "stage_name": str(meta.get("stage_name", "")),
        "fighter_ids": list(meta.get("fighter_ids", [-1, -1])),
        "fighter_names": list(meta.get("fighter_names", ["", ""])),
        "winner_port": int(meta.get("winner_port", -1)),
        "num_frames": int(meta.get("num_frames", 0)),
        "elapsed_wall_sec": float(meta.get("elapsed_wall_sec", 0.0)),
        "avg_fps": float(meta.get("avg_fps", 0.0)),
        "truncated": bool(meta.get("truncated", False)),
    }


def decode_control_arrays(episode: Union[str, Path, Mapping], port: int = 0) -> Dict[str, np.ndarray]:
    """Decode one port's stick_f16 and buttons_u8 streams to float32 / uint8."""
    ep = _as_episode_dict(episode)
    p = int(port)
    sticks = np.asarray(ep["stick_f16"][:, p, :], dtype=np.float32)
    return {
        "stick_x": sticks[:, 0],
        "stick_y": sticks[:, 1],
        "cstick_x": sticks[:, 2],
        "cstick_y": sticks[:, 3],
        "buttons": np.asarray(ep["buttons_u8"][:, p], dtype=np.uint8),
    }


def _controller_action_at(ep: Mapping[str, np.ndarray], port: int, index: int) -> ControllerAction:
    s = ep["stick_f16"][index, port]
    return ControllerAction(
        mode=int(ControlMode.OVERRIDE),
        buttons=int(ep["buttons_u8"][index, port]) & 0x1F,
        stick_x=float(s[0]),
        stick_y=float(s[1]),
        cstick_x=float(s[2]),
        cstick_y=float(s[3]),
    )


def make_replay_policy(episode: Union[str, Path, Mapping], *,
                       ports: Tuple[int, ...] = (0, 1),
                       inject_first_ig_on_countdown: bool = True) -> Callable[[GameState], Optional[Controller]]:
    """Build a lock-step policy that reproduces recorded IN_GAME inputs with 0-frame drift.

    Per ``state_end_t_input_t``, the ActionPacket returned on StatePacket[t] executes on frame t+1.
    Therefore on the last COUNTDOWN packet (``frame == ep['frame'][0] - 1``) we emit ``ep[0]``,
    and on IN_GAME ordinal ``k`` we emit ``ep[k + 1]``.
    """
    ep = _as_episode_dict(episode)
    meta = get_meta(ep)
    t_len = int(ep["frame"].shape[0])
    first_ig_frame = int(ep["frame"][0])
    target_match = int(meta.get("match_id", 0))
    live_ig_ord = -1

    def policy(state: GameState) -> Optional[Controller]:
        nonlocal live_ig_ord
        if target_match and int(state.match_id) != target_match:
            return None
        if int(state.match_state) == int(MatchState.IN_GAME):
            live_ig_ord += 1
            idx = live_ig_ord + 1
        elif (inject_first_ig_on_countdown and live_ig_ord == -1 and
              int(state.match_state) == int(MatchState.COUNTDOWN) and
              int(state.frame) == first_ig_frame - 1):
            idx = 0
        else:
            return None
        if idx < 0 or idx >= t_len:
            return None
        ctrl = Controller()
        for p in ports:
            if p in (0, 1):
                ctrl.set(p, _controller_action_at(ep, p, idx))
        return ctrl

    return policy


def compare_replay_states(episode: Union[str, Path, Mapping],
                          states: Iterable[GameState],
                          *,
                          lag_frames: int = 0,
                          atol: float = 1e-3) -> Dict[str, Any]:
    """Compare recorded IN_GAME states against a live replay's IN_GAME StatePackets."""
    ep = _as_episode_dict(episode)
    state_f32 = np.asarray(ep["state_f32"])
    status_id = np.asarray(ep["status_id"])
    motion_kind = np.asarray(ep["motion_kind"])
    rec_frames = np.asarray(ep["frame"])
    t_len = int(rec_frames.shape[0])
    live_ig = [s for s in states if int(s.match_state) == int(MatchState.IN_GAME)]

    matched = 0
    compared = 0
    lag_counts: Dict[int, int] = {}
    first_mismatch = None

    def _matches(st: GameState, j: int) -> bool:
        for port in (0, 1):
            p = st.players[port]
            rx, ry, rvx, rvy, rp = state_f32[j, port, :5]
            if (abs(float(p.x) - float(rx)) > atol or
                    abs(float(p.y) - float(ry)) > atol or
                    abs(float(p.vx) - float(rvx)) > atol or
                    abs(float(p.vy) - float(rvy)) > atol or
                    abs(float(p.percent) - float(rp)) > atol or
                    int(p.status_id) != int(status_id[j, port]) or
                    int(p.motion_kind) != int(motion_kind[j, port])):
                return False
        return True

    for live_ord, st in enumerate(live_ig):
        if live_ord >= t_len:
            break
        compared += 1
        best = None
        for d in range(-int(lag_frames), int(lag_frames) + 1):
            j = live_ord + d
            if 0 <= j < t_len and _matches(st, j):
                best = d
                break
        if best is not None:
            matched += 1
            lag_counts[best] = lag_counts.get(best, 0) + 1
        elif first_mismatch is None:
            first_mismatch = {
                "ig_ord": live_ord,
                "frame": int(st.frame),
                "rec_frame": int(rec_frames[live_ord]),
                "rec": [
                    {"x": float(state_f32[live_ord, p, 0]), "y": float(state_f32[live_ord, p, 1]),
                     "status_id": int(status_id[live_ord, p]), "motion_kind": hex(int(motion_kind[live_ord, p]))}
                    for p in (0, 1)
                ],
                "live": [
                    {"x": float(st.players[p].x), "y": float(st.players[p].y),
                     "status_id": int(st.players[p].status_id), "motion_kind": hex(int(st.players[p].motion_kind))}
                    for p in (0, 1)
                ],
            }

    return {
        "compared": compared,
        "matched": matched,
        "match_rate": (matched / compared) if compared else 0.0,
        "lag_histogram": dict(sorted(lag_counts.items())),
        "first_mismatch": first_mismatch,
    }


__all__ = [
    "SCHEMA_VERSION", "GAME_VERSION", "ALIGNMENT_TAG", "REPLAY_EXTENSION",
    "DAMAGE_STATUS_IDS", "GUARD_DAMAGE_STATUS_ID",
    "STATE_F32_COLS", "STICK_F16_COLS", "DISCRETE_I8_COLS", "REQUIRED_KEYS",
    "ReplayValidationError", "get_meta",
    "episode_from_states", "save_raw_episode", "load_raw_episode",
    "validate_raw_episode", "summarize_episode", "decode_control_arrays",
    "make_replay_policy", "compare_replay_states",
]

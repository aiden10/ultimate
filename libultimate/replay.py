"""Compact per-match raw episode storage and replay helpers.

An episode is a single ``.npz`` archive (zlib-compressed) containing:
  * scalar match metadata (schema/build config, seed, stage/fighter ids, winner, bounds);
  * per-frame integer frame/match-state arrays;
  * per-frame observed ControlModule inputs for both ports (sticks quantised to int16,
    buttons as a 5-bit mask);
  * per-frame compact fighter state fields for both ports (no raw IPC structs, no strings);
  * per-frame ControlModule cmd_flags for parity checks.

The arrays are only stored for frames belonging to one match (match_id). The bridge sends one
StatePacket per logic frame; ``ctrl_*`` fields are the input sampled during that frame, so the
replay policy feeds the recorded input of frame ``t+1`` in response to StatePacket ``t``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np

from .controller import Controller, ControllerAction
from .gamestate import ActionFlags, ControlMode, GameState, MatchState, STATE_PACKET_SIZE

SCHEMA_VERSION = 1
GAME_VERSION = "13.0.5"
CTRL_SCALE = 32767.0
REPLAY_EXTENSION = ".npz"

_META_KEYS = (
    "schema_version", "game_version", "match_id", "seed", "stage_id",
    "p1_fighter_id", "p2_fighter_id", "p1_cpu", "p2_cpu",
    "stock", "time_minutes", "deterministic", "winner_port",
    "n_frames", "start_frame", "end_frame", "ctrl_scale",
    "in_game_start", "in_game_end", "truncated",
)

_FRAME_KEYS = (
    "frames", "match_states",
    "p1_stick_x", "p1_stick_y", "p1_cstick_x", "p1_cstick_y", "p1_buttons",
    "p2_stick_x", "p2_stick_y", "p2_cstick_x", "p2_cstick_y", "p2_buttons",
    "p1_x", "p1_y", "p1_percent", "p1_shield_hp", "p1_status_id", "p1_status_frame",
    "p1_motion_frame", "p1_hitstun_frames", "p1_shieldstun_frames", "p1_stocks",
    "p1_jumps_left", "p1_facing", "p1_on_ground", "p1_invulnerable", "p1_is_offstage",
    "p1_situation_kind", "p1_cmd_flags",
    "p2_x", "p2_y", "p2_percent", "p2_shield_hp", "p2_status_id", "p2_status_frame",
    "p2_motion_frame", "p2_hitstun_frames", "p2_shieldstun_frames", "p2_stocks",
    "p2_jumps_left", "p2_facing", "p2_on_ground", "p2_invulnerable", "p2_is_offstage",
    "p2_situation_kind", "p2_cmd_flags",
)


class ReplayValidationError(ValueError):
    """Raised when a raw episode fails schema or value validation."""


def _clip_stick(v: float) -> float:
    v = float(v)
    if not math.isfinite(v):
        return 0.0
    if v > 1.0:
        return 1.0
    if v < -1.0:
        return -1.0
    return v


def _quantize_stick(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    return np.rint(arr * CTRL_SCALE).astype(np.int16)


def _offstage_for_state(state: GameState, player) -> int:
    try:
        from src.constants import compute_is_offstage
        return 1 if compute_is_offstage(player, state.stage_id) else 0
    except Exception:
        return int(getattr(player, "is_offstage", 0) or 0)


def episode_from_states(states: Iterable[GameState], *,
                        seed: Optional[int] = None,
                        p1_cpu: int = 9,
                        p2_cpu: int = 9,
                        stock: int = 3,
                        time_minutes: int = 7,
                        deterministic: bool = False,
                        winner_port: Optional[int] = None,
                        truncated: bool = False,
                        **extra_meta: Any) -> Dict[str, np.ndarray]:
    """Build a raw episode dictionary from the StatePackets of one match."""
    states_list = list(states)
    if not states_list:
        raise ValueError("cannot build an episode from zero states")
    ids = {int(s.match_id) for s in states_list}
    if len(ids) != 1:
        raise ValueError(f"states span multiple matches: {sorted(ids)}")
    match_id = ids.pop()
    n = len(states_list)

    frames = np.asarray([int(s.frame) for s in states_list], dtype=np.int32)
    match_states = np.asarray([int(s.match_state) for s in states_list], dtype=np.uint8)

    p1_first = states_list[0].p1
    p2_first = states_list[0].p2
    p1_fighter_id = next((int(s.p1.fighter_id) for s in states_list if int(s.p1.fighter_id) >= 0),
                         int(p1_first.fighter_id))
    p2_fighter_id = next((int(s.p2.fighter_id) for s in states_list if int(s.p2.fighter_id) >= 0),
                         int(p2_first.fighter_id))
    stage_id = next((int(s.stage_id) for s in states_list if int(s.stage_id) != 0),
                    int(states_list[0].stage_id))
    if winner_port is None:
        winner_port = -1
        for s in reversed(states_list):
            if int(s.match_state) == MatchState.RESULTS:
                winner_port = int(s.winner_port)
                break
    in_game_indices = [i for i, s in enumerate(states_list) if int(s.match_state) == MatchState.IN_GAME]
    in_game_start = int(in_game_indices[0]) if in_game_indices else -1
    in_game_end = int(in_game_indices[-1]) if in_game_indices else -1

    arrays: Dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int32),
        "game_version": np.asarray(GAME_VERSION),
        "match_id": np.asarray(match_id, dtype=np.int32),
        "seed": np.asarray(-1 if seed is None else int(seed), dtype=np.int64),
        "stage_id": np.asarray(stage_id, dtype=np.int32),
        "p1_fighter_id": np.asarray(p1_fighter_id, dtype=np.int32),
        "p2_fighter_id": np.asarray(p2_fighter_id, dtype=np.int32),
        "p1_cpu": np.asarray(int(p1_cpu), dtype=np.int8),
        "p2_cpu": np.asarray(int(p2_cpu), dtype=np.int8),
        "stock": np.asarray(int(stock), dtype=np.int16),
        "time_minutes": np.asarray(int(time_minutes), dtype=np.int16),
        "deterministic": np.asarray(1 if deterministic else 0, dtype=np.uint8),
        "winner_port": np.asarray(int(winner_port), dtype=np.int8),
        "n_frames": np.asarray(n, dtype=np.int32),
        "start_frame": np.asarray(int(frames[0]), dtype=np.int32),
        "end_frame": np.asarray(int(frames[-1]), dtype=np.int32),
        "ctrl_scale": np.asarray(CTRL_SCALE, dtype=np.float32),
        "in_game_start": np.asarray(in_game_start, dtype=np.int32),
        "in_game_end": np.asarray(in_game_end, dtype=np.int32),
        "truncated": np.asarray(1 if truncated else 0, dtype=np.uint8),
        "frames": frames,
        "match_states": match_states,
    }
    for port, prefix in ((0, "p1"), (1, "p2")):
        players = [s.players[port] for s in states_list]
        arrays[f"{prefix}_stick_x"] = _quantize_stick(p.stick_x for p in (s.players[port].ctrl for s in states_list))
        arrays[f"{prefix}_stick_y"] = _quantize_stick(p.stick_y for p in (s.players[port].ctrl for s in states_list))
        arrays[f"{prefix}_cstick_x"] = _quantize_stick(p.cstick_x for p in (s.players[port].ctrl for s in states_list))
        arrays[f"{prefix}_cstick_y"] = _quantize_stick(p.cstick_y for p in (s.players[port].ctrl for s in states_list))
        arrays[f"{prefix}_buttons"] = np.asarray([int(p.ctrl.buttons) & 0x1F for p in players], dtype=np.uint8)
        arrays[f"{prefix}_x"] = np.asarray([float(p.x) for p in players], dtype=np.float32)
        arrays[f"{prefix}_y"] = np.asarray([float(p.y) for p in players], dtype=np.float32)
        arrays[f"{prefix}_percent"] = np.asarray([float(p.percent) for p in players], dtype=np.float32)
        arrays[f"{prefix}_shield_hp"] = np.asarray([float(p.shield_hp) for p in players], dtype=np.float32)
        arrays[f"{prefix}_status_id"] = np.asarray([int(p.status_id) for p in players], dtype=np.int32)
        arrays[f"{prefix}_status_frame"] = np.asarray([int(p.status_frame) for p in players], dtype=np.int32)
        arrays[f"{prefix}_motion_frame"] = np.asarray([float(p.motion_frame) for p in players], dtype=np.float32)
        arrays[f"{prefix}_hitstun_frames"] = np.asarray([float(p.hitstun_frames) for p in players], dtype=np.float32)
        arrays[f"{prefix}_shieldstun_frames"] = np.asarray([float(p.shieldstun_frames) for p in players], dtype=np.float32)
        arrays[f"{prefix}_stocks"] = np.asarray([max(0, min(255, int(p.stocks))) for p in players], dtype=np.uint8)
        arrays[f"{prefix}_jumps_left"] = np.asarray([max(0, min(255, int(p.jumps_left))) for p in players], dtype=np.uint8)
        arrays[f"{prefix}_facing"] = np.asarray([-1 if int(p.facing) < 0 else 1 for p in players], dtype=np.int8)
        arrays[f"{prefix}_on_ground"] = np.asarray([1 if p.on_ground else 0 for p in players], dtype=np.uint8)
        arrays[f"{prefix}_invulnerable"] = np.asarray([1 if p.invulnerable else 0 for p in players], dtype=np.uint8)
        arrays[f"{prefix}_is_offstage"] = np.asarray([_offstage_for_state(s, s.players[port]) for s in states_list],
                                                       dtype=np.uint8)
        arrays[f"{prefix}_situation_kind"] = np.asarray([int(p.situation_kind) & 0xFF for p in players], dtype=np.uint8)
        cf = np.zeros((n, 4), dtype=np.uint32)
        for i, p in enumerate(players):
            flags = list(getattr(p, "cmd_flags", (0, 0, 0, 0)))[:4]
            while len(flags) < 4:
                flags.append(0)
            cf[i] = np.asarray([int(x) & 0xFFFFFFFF for x in flags], dtype=np.uint32)
        arrays[f"{prefix}_cmd_flags"] = cf

    for key, value in extra_meta.items():
        if value is not None:
            arrays[str(key)] = np.asarray(value)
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
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(out)
    return out


def load_raw_episode(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Load an episode .npz into a plain dict of numpy arrays."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _as_episode_dict(episode: Union[str, Path, Mapping, np.lib.npyio.NpzFile]) -> Dict[str, np.ndarray]:
    if isinstance(episode, (str, Path)):
        return load_raw_episode(episode)
    if isinstance(episode, np.lib.npyio.NpzFile):
        return {k: episode[k] for k in episode.files}
    if isinstance(episode, Mapping):
        return dict(episode)
    raise TypeError(f"unsupported episode type: {type(episode)!r}")


def _scalar(ep: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if key not in ep:
        return default
    arr = np.asarray(ep[key])
    if arr.ndim == 0:
        return arr.item()
    if arr.size == 1:
        return arr.reshape(-1)[0].item()
    return default


def validate_raw_episode(episode: Union[str, Path, Mapping, np.lib.npyio.NpzFile],
                         *, strict: bool = True) -> bool:
    """Validate schema, shapes, finiteness and value ranges of a raw episode.

    Returns True when valid; raises ReplayValidationError otherwise. Accepts a path, an open
    NpzFile, or an already-loaded mapping.
    """
    try:
        ep = _as_episode_dict(episode)
    except Exception as e:
        raise ReplayValidationError(f"cannot load episode: {e}") from e
    missing_meta = [k for k in _META_KEYS if k not in ep]
    if strict and missing_meta:
        raise ReplayValidationError(f"missing metadata keys: {missing_meta}")
    missing_frames = [k for k in _FRAME_KEYS if k not in ep]
    if missing_frames:
        raise ReplayValidationError(f"missing per-frame keys: {missing_frames}")
    if int(_scalar(ep, "schema_version", -1)) != SCHEMA_VERSION:
        raise ReplayValidationError(f"unsupported schema_version: {_scalar(ep, 'schema_version')!r}")
    n = int(_scalar(ep, "n_frames", -1))
    if n <= 0:
        raise ReplayValidationError(f"bad n_frames: {n}")
    for key in _FRAME_KEYS:
        arr = np.asarray(ep[key])
        if arr.shape[0] != n:
            raise ReplayValidationError(f"{key}: first dimension {arr.shape[0]} != n_frames {n}")
    frames = np.asarray(ep["frames"])
    if frames.ndim != 1:
        raise ReplayValidationError("frames must be 1-D")
    if int(frames[0]) != int(_scalar(ep, "start_frame", int(frames[0]))):
        raise ReplayValidationError("start_frame mismatch")
    if int(frames[-1]) != int(_scalar(ep, "end_frame", int(frames[-1]))):
        raise ReplayValidationError("end_frame mismatch")
    if frames[0] < 0:
        raise ReplayValidationError("negative frame index")
    diffs = np.diff(frames.astype(np.int64))
    if np.any(diffs < 0) or np.any(diffs > 1):
        raise ReplayValidationError("frames are not monotonic with gaps <= 1 frame")
    ms = np.asarray(ep["match_states"])
    if ms.dtype.kind not in "ui":
        raise ReplayValidationError("match_states must be integer")
    if np.any(ms > int(MatchState.RESULTS)):
        raise ReplayValidationError("invalid match_state value")
    winner = int(_scalar(ep, "winner_port", -1))
    if winner not in (-1, 0, 1):
        raise ReplayValidationError(f"bad winner_port: {winner}")
    for prefix in ("p1", "p2"):
        btn = np.asarray(ep[f"{prefix}_buttons"])
        if btn.dtype.kind not in "ui" or np.any(btn > 0x1F):
            raise ReplayValidationError(f"{prefix}_buttons outside 5-bit mask")
        for name in ("stick_x", "stick_y", "cstick_x", "cstick_y"):
            arr = np.asarray(ep[f"{prefix}_{name}"])
            if arr.dtype.kind not in "iu":
                raise ReplayValidationError(f"{prefix}_{name} must be quantized integers")
            lo, hi = int(arr.min()), int(arr.max())
            if lo < -int(CTRL_SCALE) or hi > int(CTRL_SCALE):
                raise ReplayValidationError(f"{prefix}_{name} out of range: {lo}..{hi}")
        for name in ("x", "y", "percent", "shield_hp", "motion_frame", "hitstun_frames", "shieldstun_frames"):
            arr = np.asarray(ep[f"{prefix}_{name}"], dtype=np.float64)
            if arr.size and not np.all(np.isfinite(arr)):
                raise ReplayValidationError(f"{prefix}_{name} contains NaN/inf")
        for name in ("stocks", "jumps_left"):
            arr = np.asarray(ep[f"{prefix}_{name}"])
            if np.any(arr > 255):
                raise ReplayValidationError(f"{prefix}_{name} out of range")
        facing = np.asarray(ep[f"{prefix}_facing"])
        if np.any((facing != -1) & (facing != 1)):
            raise ReplayValidationError(f"{prefix}_facing must be -1 or 1")
        for name in ("on_ground", "invulnerable", "is_offstage"):
            arr = np.asarray(ep[f"{prefix}_{name}"])
            if np.any((arr != 0) & (arr != 1)):
                raise ReplayValidationError(f"{prefix}_{name} must be boolean 0/1")
        status_frame = np.asarray(ep[f"{prefix}_status_frame"])
        if np.any(status_frame < 0):
            raise ReplayValidationError(f"{prefix}_status_frame negative")
        cf = np.asarray(ep[f"{prefix}_cmd_flags"])
        if cf.shape != (n, 4):
            raise ReplayValidationError(f"{prefix}_cmd_flags shape {cf.shape} != {(n, 4)}")
    ig0 = int(_scalar(ep, "in_game_start", -1))
    ig1 = int(_scalar(ep, "in_game_end", -1))
    if not (-1 <= ig0 < n) or not (-1 <= ig1 < n):
        raise ReplayValidationError("in_game bounds outside episode")
    if _scalar(ep, "truncated", 0) not in (0, 1):
        raise ReplayValidationError("truncated must be 0/1")
    return True


def summarize_episode(episode: Union[str, Path, Mapping]) -> Dict[str, Any]:
    ep = _as_episode_dict(episode)
    n = int(_scalar(ep, "n_frames", 0))
    in_game_mask = np.asarray(ep["match_states"]) == int(MatchState.IN_GAME)
    return {
        "schema_version": int(_scalar(ep, "schema_version", 0)),
        "match_id": int(_scalar(ep, "match_id", 0)),
        "seed": int(_scalar(ep, "seed", -1)),
        "stage_id": int(_scalar(ep, "stage_id", 0)),
        "p1_fighter_id": int(_scalar(ep, "p1_fighter_id", -1)),
        "p2_fighter_id": int(_scalar(ep, "p2_fighter_id", -1)),
        "winner_port": int(_scalar(ep, "winner_port", -1)),
        "n_frames": n,
        "in_game_frames": int(in_game_mask.sum()),
        "in_game_start": int(_scalar(ep, "in_game_start", -1)),
        "in_game_end": int(_scalar(ep, "in_game_end", -1)),
        "truncated": bool(int(_scalar(ep, "truncated", 0))),
    }


def decode_control_arrays(episode: Union[str, Path, Mapping], port: int = 0) -> Dict[str, np.ndarray]:
    """Decode one port's quantized controller stream back to float sticks + buttons."""
    ep = _as_episode_dict(episode)
    prefix = f"p{int(port) + 1}"
    scale = float(_scalar(ep, "ctrl_scale", CTRL_SCALE))
    return {
        "stick_x": np.asarray(ep[f"{prefix}_stick_x"], dtype=np.float32) / scale,
        "stick_y": np.asarray(ep[f"{prefix}_stick_y"], dtype=np.float32) / scale,
        "cstick_x": np.asarray(ep[f"{prefix}_cstick_x"], dtype=np.float32) / scale,
        "cstick_y": np.asarray(ep[f"{prefix}_cstick_y"], dtype=np.float32) / scale,
        "buttons": np.asarray(ep[f"{prefix}_buttons"], dtype=np.uint8),
    }


def _controller_action_at(ep: Mapping[str, np.ndarray], port: int, index: int) -> ControllerAction:
    prefix = f"p{port + 1}"
    scale = float(_scalar(ep, "ctrl_scale", CTRL_SCALE))
    return ControllerAction(
        mode=int(ControlMode.OVERRIDE),
        buttons=int(np.asarray(ep[f"{prefix}_buttons"])[index]) & 0x1F,
        stick_x=float(np.asarray(ep[f"{prefix}_stick_x"])[index]) / scale,
        stick_y=float(np.asarray(ep[f"{prefix}_stick_y"])[index]) / scale,
        cstick_x=float(np.asarray(ep[f"{prefix}_cstick_x"])[index]) / scale,
        cstick_y=float(np.asarray(ep[f"{prefix}_cstick_y"])[index]) / scale,
    )


def make_replay_policy(episode: Union[str, Path, Mapping], *,
                       ports: Tuple[int, ...] = (0, 1),
                       align_offset: int = 0) -> Callable[[GameState], Optional[Controller]]:
    """Build a lock-step policy that injects the recorded controls for the next frame.

    StatePacket[t] carries the input observed during frame t. Returning an OVERRIDE controller
    computed from the recorded input at frame t+1 (``align_offset=0``) applies it on frame t+1.
    """
    ep = _as_episode_dict(episode)
    frames = np.asarray(ep["frames"], dtype=np.int64)
    lookup = {int(f): i for i, f in enumerate(frames)}
    target_match = int(_scalar(ep, "match_id", 0))
    n = len(frames)
    ig0 = int(_scalar(ep, "in_game_start", -1))
    ig1 = int(_scalar(ep, "in_game_end", -1))
    use_ig_alignment = ig0 >= 0 and ig1 >= ig0
    live_ig_ordinal = -1

    def policy(state: GameState):
        nonlocal live_ig_ordinal
        if target_match and int(state.match_id) != target_match:
            return None
        if use_ig_alignment:
            if int(state.match_state) != int(MatchState.IN_GAME):
                return None
            live_ig_ordinal += 1
            idx = ig0 + live_ig_ordinal + 1 + int(align_offset)
            if idx < 0 or idx >= n:
                return None
        else:
            next_frame = int(state.frame) + 1 + int(align_offset)
            idx = lookup.get(next_frame)
            if idx is None:
                i0 = int(frames[0])
                idx = next_frame - i0
                if idx < 0 or idx >= n:
                    return None
        ctrl = Controller()
        for p in ports:
            if p in (0, 1):
                ctrl.set(p, _controller_action_at(ep, p, int(idx)))
        return ctrl

    return policy


def compare_replay_states(episode: Union[str, Path, Mapping],
                          states: Iterable[GameState],
                          *,
                          lag_frames: int = 0,
                          atol: float = 1.0,
                          only_in_game: bool = True) -> Dict[str, Any]:
    """Compare a recorded episode's states against a live replay's StatePackets.

    In-game states are aligned by their in-game ordinal (so countdown/menu packet-count
    differences do not break the comparison); searching ``lag_frames`` ahead/behind each
    recorded frame accounts for one-frame hand-off lag. Returns counts plus the first
    mismatching state.
    """
    ep = _as_episode_dict(episode)
    rec_states = np.asarray(ep["match_states"])
    rec_frames = np.asarray(ep["frames"], dtype=np.int64)
    rec_ig_indices = np.nonzero(rec_states == int(MatchState.IN_GAME))[0] if only_in_game else None
    rec_frame_map = {int(f): i for i, f in enumerate(rec_frames)}
    states_list = list(states)
    live_ig = [s for s in states_list if int(s.match_state) == int(MatchState.IN_GAME)] if only_in_game else states_list
    rows = []
    matched = 0
    compared = 0
    first_mismatch = None

    def _state_matches(st: GameState, j: int) -> bool:
        for port, prefix in ((0, "p1"), (1, "p2")):
            p = st.players[port]
            rx = float(np.asarray(ep[f"{prefix}_x"])[j])
            ry = float(np.asarray(ep[f"{prefix}_y"])[j])
            rp = float(np.asarray(ep[f"{prefix}_percent"])[j])
            rs = int(np.asarray(ep[f"{prefix}_status_id"])[j])
            if (abs(float(p.x) - rx) > atol or abs(float(p.y) - ry) > atol or
                    abs(float(p.percent) - rp) > atol or int(p.status_id) != rs):
                return False
        return True

    for live_ord, st in enumerate(live_ig):
        if only_in_game:
            rec_ord_base = live_ord
            center = int(rec_ig_indices[rec_ord_base]) if rec_ord_base < len(rec_ig_indices) else -1
        else:
            center = rec_frame_map.get(int(st.frame), -1)
        if center < 0:
            continue
        compared += 1
        best = None
        for d in range(-int(lag_frames), int(lag_frames) + 1):
            if only_in_game:
                o = live_ord + d
                if o < 0 or o >= len(rec_ig_indices):
                    continue
                j = int(rec_ig_indices[o])
            else:
                j = center + d
                if j < 0 or j >= len(rec_frames):
                    continue
            if _state_matches(st, j):
                best = d
                break
        if best is not None:
            matched += 1
            rows.append(best)
        elif first_mismatch is None:
            first_mismatch = {
                "frame": int(st.frame),
                "recorded_index": int(center),
                "live": [
                    {"x": float(st.p1.x), "y": float(st.p1.y), "percent": float(st.p1.percent),
                     "status_id": int(st.p1.status_id)},
                    {"x": float(st.p2.x), "y": float(st.p2.y), "percent": float(st.p2.percent),
                     "status_id": int(st.p2.status_id)},
                ],
            }
    return {
        "compared": compared,
        "matched": matched,
        "match_rate": (matched / compared) if compared else 0.0,
        "lag_histogram": {int(d): int(rows.count(d)) for d in sorted(set(rows))},
        "first_mismatch": first_mismatch,
    }

__all__ = [
    "SCHEMA_VERSION", "GAME_VERSION", "CTRL_SCALE", "REPLAY_EXTENSION",
    "ReplayValidationError",
    "episode_from_states", "save_raw_episode", "load_raw_episode",
    "validate_raw_episode", "summarize_episode", "decode_control_arrays",
    "make_replay_policy", "compare_replay_states",
]

"""Binary IPC state layout and Python game-state dataclasses.

Mirrors native_bridge/ipc_protocol.h byte-for-byte on little-endian x86-64.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import List


IPC_VERSION = 2
IPC_STATE_MAGIC = 0x55534253  # "SBSU"
IPC_ACTION_MAGIC = 0x54434153  # "SACT"
NUM_PORTS = 2
CMD_FLAG_CATS = 4

STATE_PACKET_SIZE = 256
ACTION_PACKET_SIZE = 56
CONTROLLER_SNAPSHOT_SIZE = 20
FIGHTER_STATE_SIZE = 112
PORT_ACTION_SIZE = 20


class Button(IntFlag):
    NONE = 0
    ATTACK = 1 << 0
    SPECIAL = 1 << 1
    JUMP = 1 << 2
    GUARD = 1 << 3
    GRAB = 1 << 4
    ALL = 0x1F


class MatchState(IntEnum):
    MENU = 0
    COUNTDOWN = 1
    IN_GAME = 2
    RESULTS = 3


class ControlMode(IntEnum):
    PASSTHROUGH = 0
    OVERRIDE = 1


class StateFlags(IntFlag):
    NONE = 0
    HEADLESS = 1 << 0
    FAST_FORWARD = 1 << 1
    NORMALIZED_AMIIBO = 1 << 2
    SYMBOLS_READY = 1 << 3


class ActionFlags(IntFlag):
    NONE = 0
    SHUTDOWN = 1 << 0
    RESET_MATCH = 1 << 1  # reserved / unimplemented; callers must not rely on it


class Stage(IntEnum):
    """Raw engine stage IDs verified from MATCH_BLOCK+0x420 on v13.0.5."""
    BATTLEFIELD = 0x000
    FINAL_DESTINATION = 0x003
    SMASHVILLE = 0x05F
    POKEMON_STADIUM_2 = 0x06B
    SMALL_BATTLEFIELD = 0x15B


STAGE_ID_MAP = {
    "battle_field": Stage.BATTLEFIELD,
    "end": Stage.FINAL_DESTINATION,
    "final_destination": Stage.FINAL_DESTINATION,
    "animal_village": Stage.SMASHVILLE,
    "smashville": Stage.SMASHVILLE,
    "poke_stadium2": Stage.POKEMON_STADIUM_2,
    "battle_field_s": Stage.SMALL_BATTLEFIELD,
    "small_battlefield": Stage.SMALL_BATTLEFIELD,
}
STAGE_NAME_BY_ID = {int(v): k for k, v in STAGE_ID_MAP.items()
                    if k in ("battle_field", "end", "animal_village", "poke_stadium2", "battle_field_s")}


# Common SSBU v13.0.5 status IDs (verified from FIGHTER_STATUS_KIND_* Lua constants).
# The full common/fighter mapping lives in src/constants.py; raw status_id stays available.
class ActionState(IntEnum):
    UNKNOWN = -1
    WAIT = 0
    DASH = 3
    RUN = 4
    TURN = 6
    JUMP_SQUAT = 10
    JUMP = 11
    FALL = 14
    SQUAT = 17
    LANDING = 22
    LANDING_LIGHT = 23
    GUARD_ON = 27
    GUARD = 28
    GUARD_OFF = 29
    GUARD_DAMAGE = 30
    ESCAPE = 31
    ESCAPE_F = 32
    ESCAPE_B = 33
    ESCAPE_AIR = 34
    ATTACK = 39
    ATTACK_S3 = 42
    ATTACK_HI3 = 43
    ATTACK_LW3 = 44
    ATTACK_S4_START = 45
    ATTACK_S4 = 47
    ATTACK_LW4_START = 48
    ATTACK_LW4 = 50
    ATTACK_HI4_START = 51
    ATTACK_HI4 = 53
    ATTACK_AIR = 54
    DAMAGE = 71
    DAMAGE_AIR = 72
    DAMAGE_FLY = 73
    DAMAGE_FALL = 79
    DOWN = 80
    DEAD = 181
    SPECIAL_N = 476
    SPECIAL_S = 477
    SPECIAL_HI = 478
    SPECIAL_LW = 479


class SituationKind(IntEnum):
    GROUND = 0
    CLIFF = 1
    AIR = 2
    NONE = 3


@dataclass(slots=True)
class ControllerState:
    stick_x: float = 0.0
    stick_y: float = 0.0
    cstick_x: float = 0.0
    cstick_y: float = 0.0
    buttons: int = 0

    @property
    def button_flags(self) -> Button:
        return Button(self.buttons & Button.ALL)

    def copy(self) -> "ControllerState":
        return ControllerState(self.stick_x, self.stick_y, self.cstick_x, self.cstick_y, self.buttons)


@dataclass(slots=True)
class PlayerState:
    fighter_id: int = -1
    entry_id: int = -1
    motion_kind: int = 0
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    percent: float = 0.0
    shield_hp: float = 0.0
    status_id: int = 0
    status_frame: int = 0
    motion_frame: float = 0.0
    hitstun_frames: float = 0.0
    shieldstun_frames: float = 0.0
    stocks: int = 0
    jumps_left: int = 0
    facing: int = 1
    on_ground: int = 0
    invulnerable: int = 0
    is_offstage: int = 0
    is_amiibo: int = 0
    situation_kind: int = 0
    is_stop: int = 0
    can_cancel: int = 0
    ctrl: ControllerState = field(default_factory=ControllerState)
    cmd_flags: List[int] = field(default_factory=lambda: [0, 0, 0, 0])

    @property
    def grounded(self) -> bool:
        return bool(self.on_ground)

    @property
    def offstage(self) -> bool:
        # is_offstage is always 0 at the IPC layer; derive from stage ledge bounds in encoding.py.
        return bool(self.is_offstage)

    @property
    def invincible(self) -> bool:
        return bool(self.invulnerable)

    @property
    def buttons(self) -> int:
        return self.ctrl.buttons


@dataclass(slots=True)
class GameState:
    frame: int = 0
    match_state: int = MatchState.MENU
    stage_id: int = 0
    worker_id: int = 0
    match_id: int = 0
    flags: int = 0
    num_ports: int = 0
    winner_port: int = -1
    players: List[PlayerState] = field(default_factory=lambda: [PlayerState(), PlayerState()])

    @property
    def p1(self) -> PlayerState:
        return self.players[0]

    @property
    def p2(self) -> PlayerState:
        return self.players[1]

    @property
    def stage(self):
        try:
            return Stage(self.stage_id)
        except ValueError:
            return None

    @property
    def in_game(self) -> bool:
        return self.match_state == MatchState.IN_GAME

    @property
    def is_results(self) -> bool:
        return self.match_state == MatchState.RESULTS


# ---------------------------------------------------------------------------
# Struct definitions (asserted sizes match ipc_protocol.h static_asserts)
# ---------------------------------------------------------------------------
_CTRL_STRUCT = struct.Struct("<4fB3x")
_FIGHTER_STRUCT = struct.Struct("<iiQ6fii3fBBbBBBBBBB2x4fB3x4I4x")
_HEADER_STRUCT = struct.Struct("<IHHIIBBbBIII")
_PORT_ACTION_STRUCT = struct.Struct("<BB2x4f")
_ACTION_HEADER_STRUCT = struct.Struct("<IHHII")

assert _CTRL_STRUCT.size == CONTROLLER_SNAPSHOT_SIZE, _CTRL_STRUCT.size
assert _FIGHTER_STRUCT.size == FIGHTER_STATE_SIZE, _FIGHTER_STRUCT.size
assert _HEADER_STRUCT.size + 2 * FIGHTER_STATE_SIZE == STATE_PACKET_SIZE
assert _ACTION_HEADER_STRUCT.size + 2 * PORT_ACTION_SIZE == ACTION_PACKET_SIZE
assert _PORT_ACTION_STRUCT.size == PORT_ACTION_SIZE


def _clamp_u8(v: int) -> int:
    iv = int(v)
    return 0 if iv < 0 else 255 if iv > 255 else iv


def unpack_fighter(raw: bytes) -> PlayerState:
    (fighter_id, entry_id, motion_kind, x, y, vx, vy, percent, shield_hp, status_id, status_frame,
     motion_frame, hitstun, shieldstun, stocks, jumps_left, facing,
     on_ground, invulnerable, is_offstage, is_amiibo, situation_kind,
     is_stop, can_cancel,
     sx, sy, csx, csy, buttons, cf0, cf1, cf2, cf3) = _FIGHTER_STRUCT.unpack(raw)
    return PlayerState(
        fighter_id=fighter_id,
        entry_id=entry_id,
        motion_kind=motion_kind,
        x=x, y=y, vx=vx, vy=vy, percent=percent, shield_hp=shield_hp,
        status_id=status_id, status_frame=status_frame,
        motion_frame=motion_frame, hitstun_frames=hitstun, shieldstun_frames=shieldstun,
        stocks=stocks, jumps_left=jumps_left, facing=facing,
        on_ground=on_ground, invulnerable=invulnerable,
        is_offstage=is_offstage, is_amiibo=is_amiibo,
        situation_kind=situation_kind,
        is_stop=is_stop, can_cancel=can_cancel,
        ctrl=ControllerState(sx, sy, csx, csy, buttons & int(Button.ALL)),
        cmd_flags=[cf0, cf1, cf2, cf3],
    )


def pack_fighter(player: PlayerState) -> bytes:
    return _FIGHTER_STRUCT.pack(
        int(player.fighter_id), int(player.entry_id), int(player.motion_kind) & 0xFFFFFFFFFFFFFFFF,
        float(player.x), float(player.y), float(player.vx), float(player.vy),
        float(player.percent), float(player.shield_hp),
        int(player.status_id), int(player.status_frame),
        float(player.motion_frame), float(player.hitstun_frames), float(player.shieldstun_frames),
        _clamp_u8(player.stocks), _clamp_u8(player.jumps_left),
        -1 if player.facing < 0 else 1,
        1 if player.on_ground else 0, 1 if player.invulnerable else 0,
        1 if player.is_offstage else 0, 1 if player.is_amiibo else 0,
        _clamp_u8(player.situation_kind),
        1 if player.is_stop else 0, 1 if player.can_cancel else 0,
        float(player.ctrl.stick_x), float(player.ctrl.stick_y),
        float(player.ctrl.cstick_x), float(player.ctrl.cstick_y),
        int(player.ctrl.buttons) & int(Button.ALL),
        *[int(v) & 0xFFFFFFFF for v in (list(player.cmd_flags) + [0, 0, 0, 0])[:4]],
    )


def unpack_state_packet(raw: bytes) -> GameState:
    if len(raw) != STATE_PACKET_SIZE:
        raise ValueError(f"StatePacket must be {STATE_PACKET_SIZE} bytes, got {len(raw)}")
    (magic, version, size, flags, frame, match_state, num_ports,
     winner_port, _reserved0, stage_id, worker_id, match_id) = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != IPC_STATE_MAGIC:
        raise ValueError(f"bad StatePacket magic: 0x{magic:08x}")
    if version != IPC_VERSION:
        raise ValueError(f"bad IPC version: {version}")
    if size != STATE_PACKET_SIZE:
        raise ValueError(f"bad StatePacket size field: {size}")
    off = _HEADER_STRUCT.size
    players = []
    for i in range(NUM_PORTS):
        players.append(unpack_fighter(raw[off + i * FIGHTER_STATE_SIZE: off + (i + 1) * FIGHTER_STATE_SIZE]))
    return GameState(
        frame=frame,
        match_state=MatchState(match_state),
        stage_id=stage_id,
        worker_id=worker_id,
        match_id=match_id,
        flags=flags,
        num_ports=num_ports,
        winner_port=winner_port,
        players=players,
    )


def pack_state_packet(state: GameState) -> bytes:
    hdr = _HEADER_STRUCT.pack(
        IPC_STATE_MAGIC, IPC_VERSION, STATE_PACKET_SIZE, int(state.flags) & 0xFFFFFFFF,
        int(state.frame) & 0xFFFFFFFF, int(state.match_state) & 0xFF,
        int(state.num_ports) & 0xFF,
        int(state.winner_port), 0, int(state.stage_id) & 0xFFFFFFFF,
        int(state.worker_id) & 0xFFFFFFFF, int(state.match_id) & 0xFFFFFFFF,
    )
    return hdr + b"".join(pack_fighter(p) for p in state.players[:NUM_PORTS])

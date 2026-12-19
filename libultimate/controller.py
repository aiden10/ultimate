"""Logical ControlModule action builder / serializer for port action packets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .gamestate import (
    ACTION_PACKET_SIZE,
    ActionFlags,
    Button,
    ControlMode,
    IPC_ACTION_MAGIC,
    IPC_VERSION,
    NUM_PORTS,
    _ACTION_HEADER_STRUCT,
    _PORT_ACTION_STRUCT,
)


def clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass(slots=True)
class ControllerAction:
    """One port's logical ControlModule override payload."""
    mode: int = ControlMode.OVERRIDE
    buttons: int = Button.NONE
    stick_x: float = 0.0
    stick_y: float = 0.0
    cstick_x: float = 0.0
    cstick_y: float = 0.0

    def normalized(self) -> "ControllerAction":
        return ControllerAction(
            mode=int(self.mode),
            buttons=int(self.buttons) & int(Button.ALL),
            stick_x=clamp(float(self.stick_x)),
            stick_y=clamp(float(self.stick_y)),
            cstick_x=clamp(float(self.cstick_x)),
            cstick_y=clamp(float(self.cstick_y)),
        )

    @classmethod
    def passthrough(cls) -> "ControllerAction":
        return cls(mode=ControlMode.PASSTHROUGH)

    def with_buttons(self, **kwargs) -> "ControllerAction":
        """Return a copy with button bits set/cleared from keyword flags."""
        bits = int(self.buttons)
        for name, value in kwargs.items():
            bit = getattr(Button, name.upper())
            if value:
                bits |= int(bit)
            else:
                bits &= ~int(bit)
        return ControllerAction(self.mode, bits & int(Button.ALL), self.stick_x, self.stick_y,
                                self.cstick_x, self.cstick_y)


class Controller:
    """Builds the 56-byte ActionPacket for P1/P2."""

    def __init__(self, p1: Optional[ControllerAction] = None, p2: Optional[ControllerAction] = None):
        self.players: List[ControllerAction] = [
            p1.normalized() if p1 is not None else ControllerAction.passthrough(),
            p2.normalized() if p2 is not None else ControllerAction.passthrough(),
        ]

    def set(self, port: int, action: Optional[ControllerAction]) -> None:
        if port < 0 or port >= NUM_PORTS:
            raise ValueError(f"port must be 0 or 1, got {port}")
        self.players[port] = (action or ControllerAction.passthrough()).normalized()

    def set_passthrough(self, port: Optional[int] = None) -> None:
        if port is None:
            for i in range(NUM_PORTS):
                self.players[i] = ControllerAction.passthrough()
        else:
            self.set(port, ControllerAction.passthrough())

    def override(self, port: int, *,
                 buttons: int = 0,
                 stick_x: float = 0.0, stick_y: float = 0.0,
                 cstick_x: float = 0.0, cstick_y: float = 0.0) -> None:
        self.set(port, ControllerAction(ControlMode.OVERRIDE, buttons, stick_x, stick_y,
                                        cstick_x, cstick_y))

    def press(self, port: int, *button_names: str) -> None:
        bits = 0
        for name in button_names:
            bits |= int(getattr(Button, name.upper()))
        self.players[port].buttons |= bits
        self.players[port].mode = int(ControlMode.OVERRIDE)

    def release(self, port: int, *button_names: str) -> None:
        bits = 0
        for name in button_names:
            bits |= int(getattr(Button, name.upper()))
        self.players[port].buttons &= ~bits

    def to_bytes(self, frame: int = 0, flags: int = ActionFlags.NONE) -> bytes:
        hdr = _ACTION_HEADER_STRUCT.pack(
            IPC_ACTION_MAGIC, IPC_VERSION, ACTION_PACKET_SIZE,
            int(frame) & 0xFFFFFFFF, int(flags) & 0xFFFFFFFF,
        )
        parts = [hdr]
        for action in self.players[:NUM_PORTS]:
            a = action.normalized()
            parts.append(_PORT_ACTION_STRUCT.pack(
                int(a.mode) & 0xFF, int(a.buttons) & int(Button.ALL),
                a.stick_x, a.stick_y, a.cstick_x, a.cstick_y,
            ))
        data = b"".join(parts)
        assert len(data) == ACTION_PACKET_SIZE
        return data

    @classmethod
    def from_bytes(cls, raw: bytes) -> "Controller":
        if len(raw) != ACTION_PACKET_SIZE:
            raise ValueError(f"ActionPacket must be {ACTION_PACKET_SIZE} bytes, got {len(raw)}")
        magic, version, size, _frame, _flags = _ACTION_HEADER_STRUCT.unpack_from(raw, 0)
        if magic != IPC_ACTION_MAGIC or version != IPC_VERSION or size != ACTION_PACKET_SIZE:
            raise ValueError("bad ActionPacket header")
        off = _ACTION_HEADER_STRUCT.size
        actions = []
        for i in range(NUM_PORTS):
            mode, buttons, sx, sy, csx, csy = _PORT_ACTION_STRUCT.unpack_from(
                raw, off + i * _PORT_ACTION_STRUCT.size)
            actions.append(ControllerAction(mode, buttons & int(Button.ALL), sx, sy, csx, csy))
        return cls(actions[0], actions[1])

    @classmethod
    def passthrough_packet(cls, frame: int = 0, flags: int = ActionFlags.NONE) -> bytes:
        return cls().to_bytes(frame, flags)


def make_action_packet(frame: int,
                       p1: Optional[ControllerAction] = None,
                       p2: Optional[ControllerAction] = None,
                       flags: int = ActionFlags.NONE) -> bytes:
    return Controller(p1, p2).to_bytes(frame, flags)

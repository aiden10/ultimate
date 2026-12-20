"""Save-file preparation helpers for headless workers.

The OpenSmash launcher normally applies its complete-save patches before starting the game.
Workers launch ssbu.exe directly, so we apply the same idempotent bit patches to the worker's
copy of system_data.bin. This prevents unlock notices / the Challenges board from interrupting
automated multi-match runs.
"""
from __future__ import annotations

import datetime as _dt
import struct
from pathlib import Path

SAVE_SIZE = 0x5B4AF8
SAVE_FORMAT = 0x1B
SAVE_VERSION_1305 = 0xD005
FLAGS = 0x53FF40
BASE_FIGHTERS = 74
MILESTONES = 0x54FED8
MILESTONES_REACHED = 0x5506A8
OLD_DARK_SAMUS = 0x54FEC8
CHALLENGES = 0x555BB8
CHALLENGE_COUNT = 124
BGM_OWNED = 0x1D0
BGM_KNOWN = 0x5B45DC
HATS = 0x20
BODIES = 0x54
MOVIES = 0x30C
HELP = 0x310
NOTICES = 0x328

_STARTERS = (0, 1, 2, 3, 5, 6, 7, 8)
_BGM_MASK = bytes.fromhex(
    "ffffffffdfffff7cfdfeffebffbfffffbfcbdf8984df7ffffffffffffffffdfffffffffffffffbfffffffffffffffbffffffffffffffa3ea3ff8fefff9ffffffffff0100000000000000"
    "b0ffbafffeff0b3effff7f00ffffffffffffffffff01b0fffffffff3ff0f8e0ffef7fbe5bfaaaaaaaaaaaaca377f1d53eaff679ce37fffbeefffe5fe25f8f7dfff03"
)
_HATS_MASK = bytes.fromhex("ffffffffffffffffff7f")
_BODIES_MASK = bytes.fromhex("ffffffffffffffffffffffff")
_MOVIES_MASK = bytes.fromhex("ff01")
_HELP_MASK = bytes.fromhex("ffffffffffffff0f")
_NOTICES_MASK = bytes.fromhex("10")


def _or(data: bytearray, offset: int, mask: bytes) -> int:
    added = 0
    for i, m in enumerate(mask):
        add = m & (~data[offset + i] & 0xFF)
        if add:
            data[offset + i] |= add
            added += bin(add).count("1")
    return added


def _milestone_record(when: _dt.datetime, how: int) -> int:
    v = (when.year & 0xFFF)
    v |= (when.month & 0xF) << 12
    v |= (when.day & 0x1F) << 16
    v |= (when.hour & 0x1F) << 21
    v |= (when.minute & 0x3F) << 26
    v |= (when.second & 0x3F) << 32
    v |= (how & 0xFF) << 48
    v |= 1 << 63
    return v


def _mark_milestones(data: bytearray, which, record: int) -> int:
    n = 0
    for m in which:
        off = MILESTONES + 8 * m
        has = struct.unpack_from("<Q", data, off)[0] != 0
        reached = (data[MILESTONES_REACHED + m // 8] >> (m % 8)) & 1
        if reached and has:
            continue
        if not has:
            struct.pack_into("<Q", data, off, record)
        data[MILESTONES_REACHED + m // 8] |= 1 << (m % 8)
        n += 1
    return n


def complete_system_save(path: Path) -> bool:
    """Apply OpenSmash's complete-save patches to system_data.bin in place.

    Returns True when the file was a recognized 13.0.5 save and is now complete.
    """
    try:
        data = bytearray(Path(path).read_bytes())
    except OSError:
        return False
    if len(data) != SAVE_SIZE:
        return False
    size, fmt, version = struct.unpack_from("<III", data, 0)
    if size != SAVE_SIZE or fmt != SAVE_FORMAT or version != SAVE_VERSION_1305:
        return False
    for n in range(BASE_FIGHTERS):
        o = FLAGS + 8 * n
        if data[o] > 1 or data[o + 5:o + 8] != b"\x00\x00\x00":
            return False
    if any(data[FLAGS + 8 * n] != 1 for n in _STARTERS):
        return False

    changed = False
    order = max(data[FLAGS + 8 * n + 4] for n in range(BASE_FIGHTERS))
    for n in range(BASE_FIGHTERS):
        o = FLAGS + 8 * n
        if data[o] == 1:
            continue
        if data[o + 4] == 0 and order < 255:
            order += 1
            data[o + 4] = order
        data[o] = 1
        data[o + 1:o + 4] = b"\x00\x00\x00"
        changed = True

    now = _dt.datetime.now()
    ms = [0] + list(range(2, 66))
    if _mark_milestones(data, ms, _milestone_record(now, 4)):
        changed = True
    if _mark_milestones(data, (133, 134), _milestone_record(now, 2)):
        changed = True

    ch = bytearray((CHALLENGE_COUNT * 3 + 7) // 8)
    for k in range(CHALLENGE_COUNT):
        ch[(3 * k) // 8] |= 1 << ((3 * k) % 8)
        ch[(3 * k + 1) // 8] |= 1 << ((3 * k + 1) % 8)
    if _or(data, CHALLENGES, bytes(ch)):
        changed = True
    for off, mask in (
        (BGM_OWNED, _BGM_MASK), (BGM_KNOWN, _BGM_MASK),
        (HATS, _HATS_MASK), (BODIES, _BODIES_MASK),
        (MOVIES, _MOVIES_MASK), (HELP, _HELP_MASK), (NOTICES, _NOTICES_MASK),
    ):
        if _or(data, off, mask):
            changed = True

    old = struct.unpack_from("<Q", data, OLD_DARK_SAMUS)[0]
    if (old >> 63) == 1 and ((old >> 48) & 0xFF) == 3:
        struct.pack_into("<Q", data, OLD_DARK_SAMUS, 0)
        changed = True

    if changed:
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return True


def complete_worker_save(worker_root: Path, user_id: str = "0123456789abcdeffedcba9876543210") -> bool:
    """Complete the worker's save_data/system_data.bin, if present."""
    p = Path(worker_root) / "save" / user_id / "save_data" / "system_data.bin"
    return complete_system_save(p) if p.is_file() else False

"""Launch and drive OpenSmash-Ultimate workers over the named-pipe IPC bridge."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import random
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Union

from .controller import Controller, ControllerAction, make_action_packet
from .save import complete_worker_save
from .gamestate import (
    ActionFlags,
    ControlMode,
    GameState,
    MatchState,
    IPC_STATE_MAGIC,
    NUM_PORTS,
    STATE_PACKET_SIZE,
    ACTION_PACKET_SIZE,
    unpack_state_packet,
)

if os.name != "nt":
    raise ImportError("libultimate.console currently supports Windows named pipes only")

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)

FILE_FLAG_OVERLAPPED = 0x40000000
PIPE_ACCESS_DUPLEX = 0x00000003
PIPE_TYPE_BYTE = 0x00000000
PIPE_READMODE_BYTE = 0x00000000
PIPE_WAIT = 0x00000000
PIPE_UNLIMITED_INSTANCES = 255
ERROR_IO_PENDING = 997
ERROR_PIPE_CONNECTED = 535
ERROR_BROKEN_PIPE = 109
ERROR_NO_DATA = 232
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 0x102
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", wt.DWORD),
        ("OffsetHigh", wt.DWORD),
        ("hEvent", wt.HANDLE),
    ]


_k32.CreateNamedPipeA.argtypes = [
    wt.LPCSTR, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_void_p,
]
_k32.CreateNamedPipeA.restype = wt.HANDLE
_k32.ConnectNamedPipe.argtypes = [wt.HANDLE, ctypes.POINTER(OVERLAPPED)]
_k32.ConnectNamedPipe.restype = wt.BOOL
_k32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
                          ctypes.POINTER(OVERLAPPED)]
_k32.ReadFile.restype = wt.BOOL
_k32.WriteFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
                           ctypes.POINTER(OVERLAPPED)]
_k32.WriteFile.restype = wt.BOOL
_k32.GetOverlappedResult.argtypes = [wt.HANDLE, ctypes.POINTER(OVERLAPPED),
                                     ctypes.POINTER(wt.DWORD), wt.BOOL]
_k32.GetOverlappedResult.restype = wt.BOOL
_k32.CreateEventW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
_k32.CreateEventW.restype = wt.HANDLE
_k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
_k32.WaitForSingleObject.restype = wt.DWORD
_k32.ResetEvent.argtypes = [wt.HANDLE]
_k32.ResetEvent.restype = wt.BOOL
_k32.CancelIo.argtypes = [wt.HANDLE]
_k32.CancelIo.restype = wt.BOOL
_k32.DisconnectNamedPipe.argtypes = [wt.HANDLE]
_k32.DisconnectNamedPipe.restype = wt.BOOL
_k32.CloseHandle.argtypes = [wt.HANDLE]
_k32.CloseHandle.restype = wt.BOOL


DEFAULT_MENU_SEQUENCE = """@movie
@draws:430-520/30
30:A
@until:400-3000/40:A/150
300:A
300:A
300:A
@until:2500-9000/30:A/300
60:SUP/30 20:SLEFT/18 30:A
90:PLUS
100:A
@fight
"""

_FIRST_MENU_SEQUENCE = """@movie
@draws:430-520/30
30:A
@until:400-3000/40:A/150
300:A
300:A
300:A
@until:2500-9000/30:A/300
60:SUP/30 20:SLEFT/18 30:A
90:PLUS
100:A
@fight
"""

_NEXT_MATCH_BLOCK = """@results:{prev}
@until:38-50/30:A/45
@draws:2500-9000/30
60:SUP/30 20:SLEFT/18 30:A
90:PLUS
100:A
@fight:{n}
"""


def default_multi_menu_sequence(n_matches: int) -> str:
    """Menu sequence that plays `n_matches` debug-match-list matches in one process.

    The first fight uses the verified boot path; every later fight closes the results screen,
    waits for the loading screen, waits for character select, repeats the token/ready presses,
    and waits for the next `fight:<n>` mark.
    """
    n = int(n_matches)
    if n < 1:
        raise ValueError("n_matches must be >= 1")
    if n == 1:
        return DEFAULT_MENU_SEQUENCE
    parts = [_FIRST_MENU_SEQUENCE.rstrip()]
    for k in range(2, n + 1):
        parts.append(_NEXT_MATCH_BLOCK.format(prev=k - 1, n=k).rstrip())
    return "\n".join(parts) + "\n"


def default_menu_sequence() -> str:
    return DEFAULT_MENU_SEQUENCE


@dataclass
class MatchRecord:
    match_id: int
    first_packet_index: int
    last_packet_index: int
    packet_count: int = 0
    first_frame: int = 0
    last_frame: int = 0
    min_frame: int = 0
    max_frame: int = 0
    frame_contiguous: bool = True
    saw_results: bool = False
    winner_port: int = -1
    stage_id: int = 0
    first_state: Optional[GameState] = None
    last_state: Optional[GameState] = None


def _format_match_entry(entry) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        return ",".join(f"{k}={v}" for k, v in entry.items())
    raise TypeError(f"unsupported debug match entry: {type(entry)!r}")


def _write_match_list(path: Path, matches: Iterable) -> int:
    lines = [_format_match_entry(m) for m in matches]
    lines = [ln for ln in lines if ln]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _count_match_list(path: Path) -> int:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    return sum(1 for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#"))


def build_debug_match(p1: str, p2: str, *,
                      p1_type: Optional[str] = "human",
                      p2_type: Optional[str] = "cpu",
                      cpu: int = 9,
                      cpu1: Optional[int] = None,
                      cpu2: Optional[int] = None,
                      stage: str = "battle_field",
                      form: str = "normal",
                      stock: int = 3,
                      items: str = "off",
                      hazards: str = "off",
                      time_minutes: int = 7,
                      extra: Optional[dict] = None) -> str:
    parts = [f"p1={p1}", f"p2={p2}"]
    if p1_type is not None:
        if p1_type not in ("cpu", "human"):
            raise ValueError(f"p1_type must be 'cpu', 'human', or None, got {p1_type!r}")
        parts.append(f"p1type={p1_type}")
    if p2_type is not None:
        if p2_type not in ("cpu", "human"):
            raise ValueError(f"p2_type must be 'cpu', 'human', or None, got {p2_type!r}")
        parts.append(f"p2type={p2_type}")
    any_cpu = p1_type == "cpu" or p2_type == "cpu"
    if any_cpu:
        parts.append(f"cpu={int(cpu)}")
    if cpu1 is not None:
        parts.append(f"cpu1={int(cpu1)}")
    if cpu2 is not None:
        parts.append(f"cpu2={int(cpu2)}")
    parts.extend([
        f"stage={stage}", f"form={form}", f"stock={int(stock)}",
        f"items={items}", f"hazards={hazards}", f"time={int(time_minutes)}",
    ])
    if extra:
        for k, v in extra.items():
            parts.append(f"{k}={v}")
    return ",".join(parts)

class Console:
    """Launches one OpenSmash worker and serves its lock-step named pipe."""

    def __init__(self,
                 worker_id: int = 0,
                 *,
                 ssbu_root: Optional[Union[str, Path]] = None,
                 ssbu_ai_root: Optional[Union[str, Path]] = None,
                 exe: Optional[Union[str, Path]] = None,
                 mods_dir: Optional[Union[str, Path]] = None,
                 worker_root: Optional[Union[str, Path]] = None,
                 save_template: Optional[Union[str, Path]] = None,
                 shader_cache_template: Optional[Union[str, Path]] = None,
                 copy_shader_cache: bool = True,
                 read_timeout: float = 30.0,
                 connect_timeout: float = 300.0):
        self.worker_id = int(worker_id)
        self.ssbu_ai_root = Path(ssbu_ai_root or Path(__file__).resolve().parent.parent)
        self.ssbu_root = Path(ssbu_root or self.ssbu_ai_root.parent / "OpenSmash-Ultimate")
        self.exe = Path(exe or self.ssbu_root / "build" / "ssbu.exe")
        self.mods_dir = Path(mods_dir or self.ssbu_ai_root / "mods")
        self.worker_root = Path(worker_root or self.ssbu_ai_root / "data" / "workers" / f"w{self.worker_id}")
        self.save_template = Path(save_template or self.ssbu_root / "save")
        self.shader_cache_template = Path(shader_cache_template or self.ssbu_root / "dump" / "shadercache")
        self.copy_shader_cache = copy_shader_cache
        self.read_timeout = float(read_timeout)
        self.connect_timeout = float(connect_timeout)

        self.pipe_name = rf"\\.\pipe\ssbu_ipc_{self.worker_id}"
        self._pipe = INVALID_HANDLE_VALUE
        self._event = None
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self.log_path: Optional[Path] = None
        self.frames_received = 0
        self.last_state: Optional[GameState] = None
        self.states: List[GameState] = []
        self.expected_matches: Optional[int] = None
        self.debug_match_list_path: Optional[Path] = None
        self.inter_match_timeout: float = max(self.read_timeout, 120.0)

    # ---- named pipe -------------------------------------------------------
    def create_pipe(self) -> None:
        if self._pipe != INVALID_HANDLE_VALUE:
            return
        handle = _k32.CreateNamedPipeA(
            self.pipe_name.encode("ascii"),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            PIPE_UNLIMITED_INSTANCES,
            4096, 4096, 0, None,
        )
        if handle == INVALID_HANDLE_VALUE or not handle:
            err = ctypes.get_last_error()
            raise OSError(err, f"CreateNamedPipeA({self.pipe_name}) failed")
        self._pipe = handle
        self._event = _k32.CreateEventW(None, True, False, None)
        if not self._event:
            err = ctypes.get_last_error()
            self.close()
            raise OSError(err, "CreateEventW failed")

    def _wait_event(self, timeout: float, what: str) -> None:
        ms = max(1, int(timeout * 1000))
        w = _k32.WaitForSingleObject(self._event, ms)
        if w == WAIT_TIMEOUT:
            _k32.CancelIo(self._pipe)
            raise TimeoutError(f"timed out waiting for {what} ({timeout:.1f}s)")
        if w != WAIT_OBJECT_0:
            err = ctypes.get_last_error()
            _k32.CancelIo(self._pipe)
            raise OSError(err, f"WaitForSingleObject failed while waiting for {what}")

    def connect(self, timeout: Optional[float] = None) -> None:
        self.create_pipe()
        timeout = self.connect_timeout if timeout is None else float(timeout)
        ov = OVERLAPPED()
        ov.hEvent = self._event
        _k32.ResetEvent(self._event)
        ok = _k32.ConnectNamedPipe(self._pipe, ctypes.byref(ov))
        if ok:
            return
        err = ctypes.get_last_error()
        if err == ERROR_PIPE_CONNECTED:
            return
        if err != ERROR_IO_PENDING:
            raise OSError(err, "ConnectNamedPipe failed")
        self._wait_event(timeout, "IPC client connection")
        got = wt.DWORD(0)
        if not _k32.GetOverlappedResult(self._pipe, ctypes.byref(ov), ctypes.byref(got), True):
            err = ctypes.get_last_error()
            if err not in (ERROR_PIPE_CONNECTED, ERROR_BROKEN_PIPE):
                raise OSError(err, "GetOverlappedResult(ConnectNamedPipe) failed")

    def _read_exact(self, n: int, timeout: Optional[float] = None) -> Optional[bytes]:
        timeout = self.read_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + timeout
        out = bytearray()
        while len(out) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out reading {n} bytes ({len(out)} received)")
            buf = ctypes.create_string_buffer(n - len(out))
            got = wt.DWORD(0)
            ov = OVERLAPPED()
            ov.hEvent = self._event
            _k32.ResetEvent(self._event)
            ok = _k32.ReadFile(self._pipe, buf, n - len(out), ctypes.byref(got), ctypes.byref(ov))
            if not ok:
                err = ctypes.get_last_error()
                if err in (ERROR_BROKEN_PIPE, ERROR_NO_DATA):
                    return None if not out else bytes(out)
                if err != ERROR_IO_PENDING:
                    raise OSError(err, "ReadFile failed")
                self._wait_event(remaining, "IPC state packet")
                if not _k32.GetOverlappedResult(self._pipe, ctypes.byref(ov), ctypes.byref(got), True):
                    err2 = ctypes.get_last_error()
                    if err2 in (ERROR_BROKEN_PIPE, ERROR_NO_DATA):
                        return None if not out else bytes(out)
                    raise OSError(err2, "GetOverlappedResult(ReadFile) failed")
            chunk = buf.raw[:got.value]
            if not chunk:
                return None if not out else bytes(out)
            out.extend(chunk)
        return bytes(out)

    def _write_all(self, data: bytes, timeout: Optional[float] = None) -> None:
        timeout = self.read_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + timeout
        sent = 0
        while sent < len(data):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out writing ActionPacket")
            chunk = data[sent:]
            buf = ctypes.create_string_buffer(chunk, len(chunk))
            wrote = wt.DWORD(0)
            ov = OVERLAPPED()
            ov.hEvent = self._event
            _k32.ResetEvent(self._event)
            ok = _k32.WriteFile(self._pipe, buf, len(chunk), ctypes.byref(wrote), ctypes.byref(ov))
            if not ok:
                err = ctypes.get_last_error()
                if err != ERROR_IO_PENDING:
                    raise OSError(err, "WriteFile failed")
                self._wait_event(remaining, "IPC action packet")
                if not _k32.GetOverlappedResult(self._pipe, ctypes.byref(ov), ctypes.byref(wrote), True):
                    err2 = ctypes.get_last_error()
                    raise OSError(err2, "GetOverlappedResult(WriteFile) failed")
            if wrote.value == 0:
                raise OSError("WriteFile wrote 0 bytes")
            sent += wrote.value

    # ---- filesystem / process launch -------------------------------------
    def prepare_worker_dirs(self, *, skip_shader_cache: bool = False) -> None:
        self.worker_root.mkdir(parents=True, exist_ok=True)
        worker_save = self.worker_root / "save"
        if not worker_save.exists() and self.save_template.exists():
            shutil.copytree(self.save_template, worker_save)
        elif not worker_save.exists():
            worker_save.mkdir(parents=True, exist_ok=True)
        complete_worker_save(self.worker_root)

        if self.copy_shader_cache and not skip_shader_cache:
            worker_cache = self.worker_root / "shadercache"
            if not worker_cache.exists() and self.shader_cache_template.exists():
                shutil.copytree(self.shader_cache_template, worker_cache)

        for name, src in (
            ("display.ini", self.ssbu_root / "config" / "display.ini"),
            ("controllers.ini", self.ssbu_root / "config" / "controllers.ini"),
        ):
            dst = self.worker_root / name
            if not dst.exists() and src.exists():
                shutil.copy2(src, dst)

    def build_env(self, extra_env: Optional[dict] = None, *,
                  headless: bool = True,
                  fast_forward: bool = True,
                  mute: bool = True,
                  debug_match: Optional[str] = None,
                  debug_match_list: Optional[Union[str, Path]] = None,
                  seq: Optional[str] = None,
                  seq2: Optional[str] = None,
                  debug_end: Optional[Union[int, str]] = None,
                  deterministic: bool = False,
                  fixed_seed: Optional[int] = None,
                  normalize_amiibo: bool = False,
                  skip_movies: Union[int, str] = 120,
                  renderer: Optional[str] = None) -> dict:
        env = {k: v for k, v in os.environ.items() if not k.startswith("SSBU_")}
        env.update({
            "SSBU_WORKER_ID": str(self.worker_id),
            "SSBU_IPC_ENDPOINT": self.pipe_name,
            "SSBU_MODS": str(self.mods_dir.resolve()),
            "SSBU_DATA_ROOT": str(self.worker_root.resolve()),
            "SSBU_HEADLESS": "1" if headless else "0",
            "SSBU_FFW": "1" if fast_forward else "0",
            "SSBU_SPEED": "0" if fast_forward else "1",
            "SSBU_VOLUME": "0" if mute else "100",
            "SSBU_SKIP_MOVIES": str(skip_movies),
            "SSBU_ERROR_DIALOG": "0",
            "SSBU_SHADER_CACHE": str((self.worker_root / "shadercache").resolve()),
            "SSBU_DISPLAY": str((self.worker_root / "display.ini").resolve()),
            "SSBU_CONTROLLERS": str((self.worker_root / "controllers.ini").resolve()),
        })
        if headless and renderer is None:
            renderer = "null"
        if renderer:
            env["SSBU_RENDERER"] = renderer
        if debug_match is not None:
            env["SSBU_DEBUG_MATCH"] = debug_match
        if debug_match_list is not None:
            env["SSBU_DEBUG_MATCH_LIST"] = str(Path(debug_match_list).resolve())
        if seq is not None:
            env["SSBU_SEQ"] = seq
        if seq2 is not None:
            env["SSBU_SEQ2"] = seq2
        if debug_end is not None:
            env["SSBU_DEBUG_END"] = str(debug_end)
        if deterministic:
            env["SSBU_DETERMINISTIC"] = "1"
        if fixed_seed is not None:
            env["SSBU_FIXED_SEED"] = str(int(fixed_seed))
        if normalize_amiibo:
            env["SSBU_NORMALIZE_AMIIBO"] = "1"
        if extra_env:
            env.update({str(k): str(v) for k, v in extra_env.items()})
        return env

    def launch(self, *,
               debug_match: Optional[str] = None,
               debug_match_list: Optional[Union[str, Path, Iterable]] = None,
               seq: Optional[str] = None,
               seq2: Optional[str] = None,
               debug_end: Optional[Union[int, str]] = None,
               deterministic: bool = False,
               fixed_seed: Optional[int] = None,
               normalize_amiibo: bool = False,
               skip_movies: Union[int, str] = 120,
               headless: bool = True,
               fast_forward: bool = True,
               mute: bool = True,
               renderer: Optional[str] = None,
               extra_env: Optional[dict] = None,
               extra_args: Optional[Iterable[str]] = None) -> "Console":
        if self._proc is not None:
            raise RuntimeError("Console already launched")
        if not self.exe.exists():
            raise FileNotFoundError(self.exe)
        if renderer is None and headless:
            renderer = "null"
        self.prepare_worker_dirs(skip_shader_cache=(renderer == "null"))
        list_path: Optional[Path] = None
        if debug_match_list is not None:
            if isinstance(debug_match_list, (str, Path)):
                list_path = Path(debug_match_list)
                self.expected_matches = _count_match_list(list_path)
            else:
                list_path = self.worker_root / "debug_match_list.txt"
                self.expected_matches = _write_match_list(list_path, debug_match_list)
            self.debug_match_list_path = list_path
        else:
            self.expected_matches = None
            self.debug_match_list_path = None
        self.create_pipe()
        env = self.build_env(
            extra_env,
            headless=headless, fast_forward=fast_forward, mute=mute,
            debug_match=debug_match, debug_match_list=list_path,
            seq=seq, seq2=seq2, debug_end=debug_end,
            deterministic=deterministic, fixed_seed=fixed_seed,
            normalize_amiibo=normalize_amiibo, skip_movies=skip_movies,
            renderer=renderer,
        )
        self.log_path = self.worker_root / "worker.log"
        self._log_file = open(self.log_path, "wb")
        args = [str(self.exe), "dump\\modules", *(extra_args or [])]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            args, cwd=str(self.ssbu_root), env=env,
            stdout=self._log_file, stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        return self

    # ---- lock-step loop ---------------------------------------------------
    def serve(self,
              policy: Optional[Callable[[GameState], Union[None, Controller, ControllerAction, bytes, tuple]]] = None,
              *,
              max_frames: Optional[int] = None,
              shutdown_on_exit: bool = True,
              connect_timeout: Optional[float] = None,
              record_states: bool = False) -> int:
        self.connect(connect_timeout)
        stop = False
        shutdown_sent = False
        failed = False
        try:
            while not stop:
                raw = self._read_exact(STATE_PACKET_SIZE)
                if raw is None or len(raw) != STATE_PACKET_SIZE:
                    break
                state = unpack_state_packet(raw)
                self.frames_received += 1
                self.last_state = state
                if record_states:
                    self.states.append(state)

                action_obj: Union[None, Controller, ControllerAction, bytes] = None
                extra_flags = 0
                if policy is not None:
                    action_obj = policy(state)
                    if isinstance(action_obj, tuple):
                        action_obj, extra_flags = action_obj[0], int(action_obj[1])

                flags = int(extra_flags)
                policy_shutdown = bool(flags & int(ActionFlags.SHUTDOWN))
                max_reached = (max_frames is not None and self.frames_received >= max_frames)
                send_shutdown = policy_shutdown or (max_reached and shutdown_on_exit)
                if send_shutdown:
                    flags |= int(ActionFlags.SHUTDOWN)

                if action_obj is None:
                    action = Controller.passthrough_packet(state.frame, flags)
                elif isinstance(action_obj, bytes):
                    if len(action_obj) != ACTION_PACKET_SIZE:
                        raise ValueError(f"policy returned {len(action_obj)} bytes, expected {ACTION_PACKET_SIZE}")
                    if flags:
                        ctrl = Controller.from_bytes(action_obj)
                        action = ctrl.to_bytes(state.frame, flags)
                    else:
                        action = action_obj
                elif isinstance(action_obj, ControllerAction):
                    action = make_action_packet(state.frame, action_obj, None, flags)
                elif isinstance(action_obj, Controller):
                    action = action_obj.to_bytes(state.frame, flags)
                else:
                    raise TypeError(f"unsupported policy result: {type(action_obj)!r}")
                self._write_all(action)
                if send_shutdown:
                    shutdown_sent = True
                    stop = True
        except Exception:
            failed = True
            raise
        finally:
            if shutdown_sent:
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self.terminate()
            elif failed and self._proc is not None and self._proc.poll() is None:
                self.terminate()
            elif self._proc is not None and self._proc.poll() is None:
                self.terminate()
            self.close(terminate=False)
        return self.frames_received

    def serve_matches(self,
                      policy: Optional[Callable[[GameState], Union[None, Controller, ControllerAction, bytes, tuple]]] = None,
                      *,
                      matches: Optional[Iterable] = None,
                      match_list: Optional[Union[str, Path]] = None,
                      max_matches: Optional[int] = None,
                      max_frames: Optional[int] = None,
                      max_frames_per_match: Optional[int] = None,
                      connect_timeout: Optional[float] = None,
                      record_states: bool = False,
                      shutdown_on_last_results: bool = True,
                      inter_match_timeout: Optional[float] = None,
                      on_match_start: Optional[Callable[[MatchRecord], None]] = None,
                      on_match_end: Optional[Callable[[MatchRecord], None]] = None,
                      seq: Optional[str] = None,
                      launch_kwargs: Optional[dict] = None) -> List[MatchRecord]:
        """Serve a multi-match run, grouping StatePackets by clean match_id boundaries.

        If the Console has not been launched yet, it is launched first (using `matches` or
        `match_list` as SSBU_DEBUG_MATCH_LIST and a generated multi-match menu sequence when no
        sequence is given). Returns one MatchRecord per match_id observed.
        """
        if self._proc is None:
            kw = dict(launch_kwargs or {})
            entries = None
            list_arg = None
            if match_list is not None:
                list_arg = Path(match_list)
                expected = _count_match_list(list_arg)
            elif matches is not None:
                if isinstance(matches, (str, Path)):
                    list_arg = Path(matches)
                    expected = _count_match_list(list_arg)
                else:
                    entries = list(matches)
                    expected = len(entries)
                    list_arg = entries
            else:
                expected = None
            if list_arg is not None:
                kw["debug_match_list"] = list_arg
            if seq is not None:
                kw["seq"] = seq
            elif "seq" not in kw or kw.get("seq") is None:
                n_for_seq = max_matches if max_matches is not None else (expected or 1)
                if max_matches is not None and expected:
                    n_for_seq = min(max_matches, expected)
                kw["seq"] = default_multi_menu_sequence(max(n_for_seq, 1))
            self.launch(**kw)
        target = max_matches if max_matches is not None else self.expected_matches
        if target is None and self.debug_match_list_path is not None:
            target = _count_match_list(self.debug_match_list_path)
        if max_matches is not None and self.expected_matches is not None:
            target = min(max_matches, self.expected_matches)
        menu_timeout = (self.inter_match_timeout if inter_match_timeout is None
                        else float(inter_match_timeout))

        records: List[MatchRecord] = []
        current: Optional[MatchRecord] = None
        shutdown_sent = False
        failed = False
        stop = False

        def finalize(rec: Optional[MatchRecord]) -> None:
            if rec is None:
                return
            records.append(rec)
            if on_match_end is not None:
                on_match_end(rec)

        self.connect(connect_timeout)
        try:
            while not stop:
                timeout = self.read_timeout
                if current is not None and current.saw_results:
                    timeout = menu_timeout
                raw = self._read_exact(STATE_PACKET_SIZE, timeout=timeout)
                if raw is None or len(raw) != STATE_PACKET_SIZE:
                    break
                state = unpack_state_packet(raw)
                self.frames_received += 1
                self.last_state = state
                if record_states:
                    self.states.append(state)

                if current is None or state.match_id != current.match_id:
                    finalize(current)
                    current = MatchRecord(
                        match_id=state.match_id,
                        first_packet_index=self.frames_received,
                        last_packet_index=self.frames_received,
                        packet_count=0,
                        first_frame=state.frame,
                        last_frame=state.frame,
                        min_frame=state.frame,
                        max_frame=state.frame,
                        frame_contiguous=True,
                        stage_id=state.stage_id,
                        first_state=state,
                        last_state=state,
                    )
                    if on_match_start is not None:
                        on_match_start(current)
                else:
                    if state.frame != current.last_frame + 1 and state.frame != current.last_frame:
                        current.frame_contiguous = False
                    current.last_frame = state.frame
                    current.min_frame = min(current.min_frame, state.frame)
                    current.max_frame = max(current.max_frame, state.frame)
                    current.last_state = state
                    if state.stage_id:
                        current.stage_id = state.stage_id
                current.packet_count += 1
                current.last_packet_index = self.frames_received
                if state.match_state == MatchState.RESULTS:
                    current.saw_results = True
                    current.winner_port = state.winner_port
                    if state.stage_id:
                        current.stage_id = state.stage_id

                action_obj: Union[None, Controller, ControllerAction, bytes] = None
                extra_flags = 0
                if policy is not None:
                    action_obj = policy(state)
                    if isinstance(action_obj, tuple):
                        action_obj, extra_flags = action_obj[0], int(action_obj[1])

                flags = int(extra_flags)
                policy_shutdown = bool(flags & int(ActionFlags.SHUTDOWN))
                max_reached = (max_frames is not None and self.frames_received >= max_frames)
                per_match_reached = (max_frames_per_match is not None and
                                     current.packet_count >= max_frames_per_match)
                auto_shutdown = False
                if (shutdown_on_last_results and target is not None and
                        state.match_state == MatchState.RESULTS and
                        len(records) + 1 >= target):
                    auto_shutdown = True
                send_shutdown = policy_shutdown or max_reached or per_match_reached or auto_shutdown
                if send_shutdown:
                    flags |= int(ActionFlags.SHUTDOWN)

                if action_obj is None:
                    action = Controller.passthrough_packet(state.frame, flags)
                elif isinstance(action_obj, bytes):
                    if len(action_obj) != ACTION_PACKET_SIZE:
                        raise ValueError(f"policy returned {len(action_obj)} bytes, expected {ACTION_PACKET_SIZE}")
                    if flags:
                        ctrl = Controller.from_bytes(action_obj)
                        action = ctrl.to_bytes(state.frame, flags)
                    else:
                        action = action_obj
                elif isinstance(action_obj, ControllerAction):
                    action = make_action_packet(state.frame, action_obj, None, flags)
                elif isinstance(action_obj, Controller):
                    action = action_obj.to_bytes(state.frame, flags)
                else:
                    raise TypeError(f"unsupported policy result: {type(action_obj)!r}")
                self._write_all(action)
                if send_shutdown:
                    shutdown_sent = True
                    stop = True
            finalize(current)
        except Exception:
            failed = True
            raise
        finally:
            if shutdown_sent:
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self.terminate()
            elif failed and self._proc is not None and self._proc.poll() is None:
                self.terminate()
            elif self._proc is not None and self._proc.poll() is None:
                self.terminate()
            self.close(terminate=False)
        return records

    def wait(self, timeout: Optional[float] = None) -> int:
        if self._proc is None:
            return 0
        return self._proc.wait(timeout=timeout)

    def terminate(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5)
            except Exception:
                pass

    def close(self, terminate: bool = False) -> None:
        if terminate:
            self.terminate()
        if self._pipe != INVALID_HANDLE_VALUE:
            try:
                _k32.DisconnectNamedPipe(self._pipe)
            except Exception:
                pass
            _k32.CloseHandle(self._pipe)
            self._pipe = INVALID_HANDLE_VALUE
        if self._event:
            _k32.CloseHandle(self._event)
            self._event = None
        if self._log_file is not None:
            try:
                self._log_file.flush()
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def __enter__(self) -> "Console":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(terminate=exc is not None)


def run_match(worker_id: int = 0,
              policy: Optional[Callable] = None,
              *,
              p1: str = "fox",
              p2: str = "mario",
              p1_type: str = "cpu",
              p2_type: str = "cpu",
              cpu: int = 9,
              cpu1: Optional[int] = None,
              cpu2: Optional[int] = None,
              stage: str = "battle_field",
              debug_match: Optional[str] = None,
              seq: Optional[str] = None,
              debug_end: Optional[Union[int, str]] = None,
              max_frames: Optional[int] = None,
              record_states: bool = False,
              deterministic: bool = False,
              fixed_seed: Optional[int] = None,
              **console_kwargs) -> Console:
    console = Console(worker_id=worker_id, **console_kwargs)
    if debug_match is None:
        debug_match = build_debug_match(p1, p2, p1_type=p1_type, p2_type=p2_type,
                                        cpu=cpu, cpu1=cpu1, cpu2=cpu2, stage=stage)
    if seq is None:
        seq = default_menu_sequence()
    if deterministic and fixed_seed is None:
        fixed_seed = random.SystemRandom().randrange(1, 1 << 63)
    console.launch(debug_match=debug_match, seq=seq, debug_end=debug_end,
                   deterministic=deterministic, fixed_seed=fixed_seed)
    console.serve(policy, max_frames=max_frames, record_states=record_states)
    console.wait(timeout=15)
    return console

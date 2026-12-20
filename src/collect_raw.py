#!/usr/bin/env python3
"""Resumable parallel Lv.9 CPU raw-replay collector.

Runs N CPU-vs-CPU matches across multiple headless OpenSmash workers, saves each match as a
compact ``.npz`` episode, and records completions in ``manifest.jsonl``. Re-running the same
command skips matches whose manifest record is complete and whose episode file exists.

Typical use:
    python src/collect_raw.py --matches 10 --workers 4 --out data/raw
    python src/collect_raw.py --matches 50 --workers 4 --out data/raw --seed-base 1001
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.console import Console, build_debug_match, default_menu_sequence  # noqa: E402
from libultimate.gamestate import ActionFlags, MatchState  # noqa: E402
from libultimate.replay import (  # noqa: E402
    load_raw_episode, save_raw_episode, summarize_episode, validate_raw_episode,
)

DEFAULT_DATA_DIR = AI_ROOT / "data"
DEFAULT_OUT_DIR = DEFAULT_DATA_DIR / "raw"
DEFAULT_CONFIG = AI_ROOT / "config.yaml"


def _simple_yaml_load(text: str) -> Dict[str, Any]:
    """Fallback parser for the small subset used by config.yaml when PyYAML is absent."""
    root: Dict[str, Any] = {}
    stack: List[tuple[int, Any]] = [(-1, root)]
    lines = text.splitlines()
    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if line.startswith("- "):
            val = line[2:].strip().split("#", 1)[0].strip()
            cur = stack[-1][1]
            if isinstance(cur, list):
                cur.append(int(val) if re.fullmatch(r"-?\d+", val) else val.strip("'\""))
            continue
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if not isinstance(parent, dict):
            continue
        if rest == "" or rest.startswith("#"):
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
            continue
        # inline list: [a, b]
        if rest.startswith("[") and rest.endswith("]"):
            items = []
            for x in rest[1:-1].split(","):
                x = x.strip().strip("'\"").split("#", 1)[0].strip().strip("'\"")
                if x:
                    items.append(x)
            parent[key] = items
            continue
        # strip trailing comment and quotes
        m_val = rest.split("#", 1)[0].strip()
        if m_val.startswith("[") and "]" not in m_val:
            child_list: List[str] = []
            parent[key] = child_list
            stack.append((indent, child_list))
            continue
        if len(m_val) >= 2 and m_val[0] == m_val[-1] and m_val[0] in "'\"":
            val: Any = m_val[1:-1]
        elif m_val.lower() in ("true", "false"):
            val = m_val.lower() == "true"
        elif re.fullmatch(r"-?\d+", m_val):
            val = int(m_val)
        elif re.fullmatch(r"-?\d+\.\d+", m_val):
            val = float(m_val)
        else:
            val = m_val
        parent[key] = val
    # handle top-level list items written as consecutive "  - x" lines
    for key, val in list(root.items()):
        if isinstance(val, dict) and not val:
            root[key] = []
    return root


def load_config(path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        # multi-line list parsing: handle keys whose children are "- item" lines
        data: Dict[str, Any] = {}
        current_section: Optional[Dict[str, Any]] = data
        current_list_key: Optional[tuple[Dict[str, Any], str]] = None
        for raw in text.splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            line = raw.strip()
            if line.startswith("- "):
                val = line[2:].strip().split("#", 1)[0].strip().strip("'\"")
                if current_list_key is not None:
                    current_list_key[0][current_list_key[1]].append(val)
                continue
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            key = key.strip()
            rest = rest.split("#", 1)[0].strip()
            if indent == 0:
                if rest:
                    if rest.lower() in ("true", "false"):
                        v: Any = rest.lower() == "true"
                    elif re.fullmatch(r"-?\d+", rest):
                        v = int(rest)
                    else:
                        v = rest.strip("'\"")
                    data[key] = v
                    current_section = None
                else:
                    current_section = {}
                    data[key] = current_section
                current_list_key = None
            elif current_section is not None:
                if rest:
                    if rest.lower() in ("true", "false"):
                        v = rest.lower() == "true"
                    elif re.fullmatch(r"-?\d+", rest):
                        v = int(rest)
                    elif re.fullmatch(r"-?\d+\.\d+", rest):
                        v = float(rest)
                    else:
                        v = rest.strip("'\"")
                    current_section[key] = v
                    current_list_key = None
                else:
                    current_section[key] = []
                    current_list_key = (current_section, key)
        return data


def _cfg_get(cfg: Dict[str, Any], *keys, default=None):
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def make_job_specs(args, cfg: Dict[str, Any], start_index: int = 0, count: Optional[int] = None) -> List[Dict[str, Any]]:
    total = int(args.matches if count is None else count)
    seed_base = int(args.seed_base)
    p1 = args.p1 or _cfg_get(cfg, "target_fighter", default="lucina")
    opponents = args.opponents
    if not opponents:
        opponents = list(_cfg_get(cfg, "opponent_pool", default=["fox", "lucina", "wolf", "mario", "captain"]) or [])
    stages = args.stages
    if not stages:
        stages = list(_cfg_get(cfg, "legal_stages", default=[
            "battle_field", "battle_field_s", "end", "poke_stadium2", "animal_village",
        ]) or [])
    jobs = []
    for offset in range(total):
        index = start_index + offset
        seed = seed_base + index
        rng = random.Random((seed * 0x9E3779B1) ^ 0xA5A5F00D)
        p2 = args.p2 or (opponents[index % len(opponents)] if opponents else "mario")
        stage = args.stage or (stages[index % len(stages)] if stages else "battle_field")
        job_id = f"m{seed:08d}"
        jobs.append({
            "job_id": job_id,
            "index": index,
            "seed": seed,
            "p1": p1,
            "p2": p2,
            "stage": stage,
            "cpu": int(args.cpu),
            "stock": int(args.stock),
            "time_minutes": int(args.time_minutes),
            "p1_type": "cpu",
            "p2_type": "cpu",
            "deterministic": bool(args.deterministic),
        })
    return jobs


def sanitize_manifest(manifest_path: Path) -> None:
    """Drop malformed lines (e.g. a partial line left by a killed parent process)."""
    if not manifest_path.is_file():
        return
    try:
        lines = manifest_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    good = []
    dropped = False
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            dropped = True
            continue
        if not isinstance(rec, dict) or not rec.get("job_id"):
            dropped = True
            continue
        good.append(line)
    if dropped:
        tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        tmp.write_text("\n".join(good) + ("\n" if good else ""), encoding="utf-8")
        tmp.replace(manifest_path)


def load_manifest(manifest_path: Path) -> Dict[str, Dict[str, Any]]:
    completed: Dict[str, Dict[str, Any]] = {}
    if not manifest_path.is_file():
        return completed
    try:
        lines = manifest_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return completed
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue  # tolerate a partial last line after a crash
        if not isinstance(rec, dict):
            continue
        job_id = rec.get("job_id")
        if not job_id:
            continue
        if rec.get("status") == "completed" and rec.get("path") and Path(rec["path"]).is_file():
            completed[str(job_id)] = rec
        elif rec.get("status") != "completed":
            completed.pop(str(job_id), None)
    return completed


def _worker_episode_path(out_dir: Path, job_id: str) -> Path:
    return (out_dir / f"{job_id}.npz").resolve()


def _cleanup_worker_root(worker_root: Path, console: Optional[Console] = None) -> None:
    if console is not None:
        try:
            console.close(terminate=True)
        except Exception:
            pass
    try:
        shutil.rmtree(worker_root, ignore_errors=True)
    except Exception:
        pass


def _run_one_job(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker-process entry point: run one match and save its raw episode."""
    job = task["job"]
    slot = int(task["slot"])
    worker_id = int(task["worker_id"])
    out_dir = Path(task["out_dir"])
    worker_root = Path(task["worker_root"])
    t0 = time.monotonic()
    console: Optional[Console] = None
    truncated = False
    try:
        console = Console(
            worker_id=worker_id,
            worker_root=worker_root,
            read_timeout=float(task.get("read_timeout", 60.0)),
            connect_timeout=float(task.get("connect_timeout", 180.0)),
        )
        debug_match = build_debug_match(
            job["p1"], job["p2"], p1_type=job.get("p1_type", "cpu"), p2_type=job.get("p2_type", "cpu"),
            cpu=job["cpu"], cpu1=job["cpu"], cpu2=job["cpu"],
            stage=job["stage"], stock=job["stock"], time_minutes=job["time_minutes"],
            items="off", hazards="off",
        )
        console.launch(
            debug_match=debug_match,
            seq=default_menu_sequence(),
            deterministic=bool(job.get("deterministic", False)),
            fixed_seed=int(job["seed"]),
            headless=True,
            renderer="null",
            skip_movies=30,
        )
        states: List[Any] = []
        max_frames = task.get("max_frames")

        def policy(state):
            nonlocal truncated
            states.append(state)
            if state.match_state == MatchState.RESULTS:
                return (None, ActionFlags.SHUTDOWN)
            if max_frames is not None and int(state.match_id) == int(states[0].match_id) and len(states) >= int(max_frames):
                truncated = True
                return (None, ActionFlags.SHUTDOWN)
            return None

        console.serve(policy, max_frames=None, shutdown_on_exit=True,
                      connect_timeout=float(task.get("connect_timeout", 180.0)))
        try:
            console.wait(timeout=10.0)
        except Exception:
            pass
        # keep only the first match_id if a stale packet slipped in
        if states:
            first_id = int(states[0].match_id)
            states = [s for s in states if int(s.match_id) == first_id]
        if not states:
            raise RuntimeError("no StatePackets received for match")
        path = _worker_episode_path(out_dir, job["job_id"])
        try:
            Path(str(path) + ".tmp").unlink()
        except OSError:
            pass
        winner = -1
        for s in reversed(states):
            if int(s.match_state) == MatchState.RESULTS:
                winner = int(s.winner_port)
                break
        save_raw_episode(
            path, states,
            seed=int(job["seed"]),
            p1_cpu=int(job["cpu"]),
            p2_cpu=int(job["cpu"]),
            stock=int(job["stock"]),
            time_minutes=int(job["time_minutes"]),
            deterministic=bool(job.get("deterministic", False)),
            winner_port=winner,
            truncated=truncated,
        )
        validate_raw_episode(path, strict=True)
        summary = summarize_episode(path)
        return {
            "job_id": job["job_id"],
            "index": int(job["index"]),
            "status": "completed",
            "path": str(path),
            "seed": int(job["seed"]),
            "match_id": summary["match_id"],
            "stage": job["stage"],
            "p1": job["p1"],
            "p2": job["p2"],
            "p1_fighter_id": summary["p1_fighter_id"],
            "p2_fighter_id": summary["p2_fighter_id"],
            "stock": int(job["stock"]),
            "time_minutes": int(job["time_minutes"]),
            "cpu": int(job["cpu"]),
            "worker_id": worker_id,
            "slot": slot,
            "n_frames": summary["n_frames"],
            "in_game_frames": summary["in_game_frames"],
            "winner_port": summary["winner_port"],
            "truncated": bool(summary["truncated"]),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
    except Exception as e:
        if console is not None:
            try:
                console.close(terminate=True)
            except Exception:
                pass
        return {
            "job_id": job["job_id"],
            "index": int(job["index"]),
            "status": "error",
            "path": str(_worker_episode_path(out_dir, job["job_id"])),
            "seed": int(job["seed"]),
            "stage": job.get("stage"),
            "p1": job.get("p1"),
            "p2": job.get("p2"),
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-2000:],
            "worker_id": worker_id,
            "slot": slot,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
    finally:
        _cleanup_worker_root(worker_root, None if console is None else console)


def _append_manifest(manifest_path: Path, record: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def collect_raw(args, cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Run pending jobs sequentially/parallel and append manifest records. Returns all records."""
    cfg = cfg if cfg is not None else load_config(Path(args.config) if getattr(args, "config", None) else DEFAULT_CONFIG)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    sanitize_manifest(manifest_path)
    total = int(args.matches)
    jobs = make_job_specs(args, cfg, start_index=int(args.offset), count=total)
    completed = load_manifest(manifest_path)
    pending = [j for j in jobs if j["job_id"] not in completed]
    print(f"[collect_raw] {len(jobs)} total, {len(jobs) - len(pending)} already complete, "
          f"{len(pending)} pending -> {out_dir}", flush=True)
    records: List[Dict[str, Any]] = []
    if not pending:
        return records
    workers = max(1, min(int(args.workers), len(pending)))
    base_worker_id = (int(args.worker_id_base) + (os.getpid() % 997) * 16) % 100000
    workers_root = out_dir / "_workers"
    workers_root.mkdir(parents=True, exist_ok=True)
    free_slots = list(range(workers))
    task_queue = list(pending)
    timeout_s = float(args.connect_timeout) + (float(args.read_timeout) * 2.0)
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
    in_flight: Dict[concurrent.futures.Future, Dict[str, Any]] = {}
    try:
        def submit_next():
            if not task_queue or not free_slots:
                return
            slot = free_slots.pop(0)
            job = task_queue.pop(0)
            # each slot has its own pipe/worker root; keep id unique across collectors
            worker_id = (base_worker_id + slot) % 100000
            worker_root = workers_root / f"w{worker_id}"
            task = {
                "job": job,
                "slot": slot,
                "worker_id": worker_id,
                "out_dir": str(out_dir),
                "worker_root": str(worker_root),
                "max_frames": args.max_frames,
                "read_timeout": args.read_timeout,
                "connect_timeout": args.connect_timeout,
            }
            fut = executor.submit(_run_one_job, task)
            in_flight[fut] = task

        for _ in range(workers):
            submit_next()
        while in_flight:
            done, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                task = in_flight.pop(fut)
                try:
                    rec = fut.result()
                except Exception as e:
                    # pool worker crashed
                    job = task["job"]
                    rec = {
                        "job_id": job["job_id"], "index": job["index"], "status": "error",
                        "path": str(_worker_episode_path(out_dir, job["job_id"])),
                        "seed": job["seed"], "stage": job["stage"], "p1": job["p1"], "p2": job["p2"],
                        "error": f"{type(e).__name__}: {e}",
                        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                    }
                _append_manifest(manifest_path, rec)
                records.append(rec)
                if rec.get("status") == "completed":
                    print(f"[collect_raw] {rec['job_id']} ok frames={rec.get('n_frames')} "
                          f"ig={rec.get('in_game_frames')} winner={rec.get('winner_port')} "
                          f"t={rec.get('elapsed_s')}s", flush=True)
                else:
                    print(f"[collect_raw] {rec['job_id']} FAILED: {rec.get('error')}", flush=True)
                free_slots.append(int(task["slot"]))
                submit_next()
    finally:
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        for slot in range(workers):
            worker_id = (base_worker_id + slot) % 100000
            _cleanup_worker_root(workers_root / f"w{worker_id}")
        try:
            shutil.rmtree(workers_root, ignore_errors=True)
        except Exception:
            pass
    return records


def build_arg_parser(cfg: Dict[str, Any]) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--matches", type=int, default=10)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(_cfg_get(cfg, "workers", "count", default=4)))
    ap.add_argument("--seed-base", type=int, default=int(_cfg_get(cfg, "workers", "seed_base", default=1)))
    ap.add_argument("--p1", default=None)
    ap.add_argument("--p2", default=None)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--opponents", default=None, help="comma-separated opponent names")
    ap.add_argument("--stages", default=None, help="comma-separated stage names")
    ap.add_argument("--stock", type=int, default=int(_cfg_get(cfg, "match", "stocks", default=3)))
    ap.add_argument("--time-minutes", type=int, default=int(_cfg_get(cfg, "match", "time_minutes", default=7)))
    ap.add_argument("--cpu", type=int, default=int(_cfg_get(cfg, "match", "cpu_level", default=9)))
    ap.add_argument("--max-frames", type=int, default=None,
                    help="optional cap on StatePackets per match (test/debug; marks episode truncated)")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--read-timeout", type=float, default=float(_cfg_get(cfg, "native", "read_timeout_s", default=30.0)))
    ap.add_argument("--connect-timeout", type=float, default=float(_cfg_get(cfg, "native", "connect_timeout_s", default=300.0)))
    ap.add_argument("--worker-id-base", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv=None) -> int:
    # first pass config so defaults come from config.yaml
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = pre.parse_known_args(argv)
    cfg = load_config(Path(known.config))
    ap = build_arg_parser(cfg)
    args = ap.parse_args(argv)
    for attr in ("opponents", "stages"):
        val = getattr(args, attr)
        if isinstance(val, str):
            setattr(args, attr, [x.strip() for x in val.split(",") if x.strip()])
    records = collect_raw(args, cfg)
    failed = [r for r in records if r.get("status") != "completed"]
    ok = [r for r in records if r.get("status") == "completed"]
    print(f"[collect_raw] done: {len(ok)} completed, {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

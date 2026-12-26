#!/usr/bin/env python3
"""Resumable parallel Lv.9 CPU raw-replay collector with persistent worker batching.

Uses a stratified schedule evenly balanced across legal stages, opponents, and 50/50
P1/P2 port swaps. Each worker process runs up to ``--matches-per-proc`` chained matches
inside a single headless OpenSmash instance via ``Console.serve_matches()`` to amortize
startup overhead, saves each episode atomically as ``.npz``, validates strictly, appends
to ``manifest.jsonl``, and retries failed matches up to 2x.

Example:
    python -m src.collect_raw --target ganon --stages end,battle_field \
        --opponents ganon,captain,lucina,roy,ike --num-matches 200 \
        --workers 4 --matches-per-proc 20 --out data/raw_replays/
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import json
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.console import (  # noqa: E402
    Console,
    MatchRecord,
    build_debug_match,
    default_multi_menu_sequence,
)
from libultimate.gamestate import ActionFlags, MatchState  # noqa: E402
from libultimate.replay import (  # noqa: E402
    episode_from_states,
    save_raw_episode,
    summarize_episode,
    validate_raw_episode,
)

DEFAULT_CONFIG = AI_ROOT / "config.yaml"
DEFAULT_OUT_DIR = AI_ROOT / "data" / "raw_replays"


def load_config(path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    """Load config.yaml via PyYAML when available, else parse simple 2-level YAML."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        pass
    data: Dict[str, Any] = {}
    section: Optional[Dict[str, Any]] = None
    list_target: Optional[tuple[Dict[str, Any], str]] = None
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if line.startswith("- "):
            val = line[2:].split("#", 1)[0].strip().strip("'\"")
            if list_target is not None:
                list_target[0][list_target[1]].append(val)
            continue
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        rest = rest.split("#", 1)[0].strip()
        if indent == 0:
            if rest:
                data[key] = _parse_scalar(rest)
                section = None
            else:
                section = {}
                data[key] = section
            list_target = None
        elif indent == 2 and section is not None:
            if rest:
                section[key] = _parse_scalar(rest)
                list_target = None
            else:
                section[key] = []
                list_target = (section, key)
    return data


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _cfg_get(cfg: Dict[str, Any], *keys, default=None):
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def build_stratified_jobs(
    *,
    target: str,
    stages: List[str],
    opponents: List[str],
    num_matches: int,
    seed_base: int,
    stock: int,
    time_minutes: int,
    cpu: int,
    deterministic: bool = False,
    start_index: int = 0,
) -> List[Dict[str, Any]]:
    """Build an evenly balanced schedule across (stage, opponent, P1/P2 port swap).

    Each full cycle contains ``len(stages) * len(opponents) * 2`` unique combinations,
    shuffled deterministically per cycle so partial runs stay balanced and opponent
    identity is never confounded with stage geometry.
    """
    if not stages:
        raise ValueError("stages must be non-empty")
    if not opponents:
        raise ValueError("opponents must be non-empty")
    base_grid = [
        (stage, opp, target_port)
        for stage in stages
        for opp in opponents
        for target_port in (0, 1)
    ]
    cycle_len = len(base_grid)
    jobs: List[Dict[str, Any]] = []
    for match_index in range(start_index, start_index + int(num_matches)):
        cycle_id, pos = divmod(match_index, cycle_len)
        cycle = list(base_grid)
        random.Random((int(seed_base) * 1000003) ^ (cycle_id * 0x9E3779B1)).shuffle(cycle)
        stage, opp, target_port = cycle[pos]
        if target_port == 0:
            p1, p2 = target, opp
        else:
            p1, p2 = opp, target
        seed = int(seed_base) + match_index
        jobs.append({
            "match_index": match_index,
            "job_id": f"m{match_index:06d}_s{seed}",
            "seed": seed,
            "p1": p1,
            "p2": p2,
            "target_port": target_port,
            "stage": stage,
            "cpu": int(cpu),
            "stock": int(stock),
            "time_minutes": int(time_minutes),
            "p1_type": "cpu",
            "p2_type": "cpu",
            "deterministic": bool(deterministic),
        })
    return jobs


def sanitize_manifest(manifest_path: Path) -> None:
    """Drop malformed lines left behind by a killed parent process."""
    if not manifest_path.is_file():
        return
    try:
        lines = manifest_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    good = []
    dropped = False
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception:
            dropped = True
            continue
        if not isinstance(rec, dict) or ("match_index" not in rec and not rec.get("job_id")):
            dropped = True
            continue
        good.append(s)
    if dropped:
        tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        tmp.write_text("\n".join(good) + ("\n" if good else ""), encoding="utf-8")
        os.replace(tmp, manifest_path)


def cleanup_stale_tmp(out_dir: Path) -> int:
    removed = 0
    for p in out_dir.glob("*.tmp"):
        try:
            p.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def load_completed_indices(manifest_path: Path) -> Dict[int, Dict[str, Any]]:
    """Return {match_index: record} for completed records whose .npz still exists."""
    completed: Dict[int, Dict[str, Any]] = {}
    if not manifest_path.is_file():
        return completed
    for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception:
            continue
        if not isinstance(rec, dict) or "match_index" not in rec:
            continue
        idx = int(rec["match_index"])
        if rec.get("status") == "completed" and rec.get("path") and Path(rec["path"]).is_file():
            completed[idx] = rec
        elif rec.get("status") != "completed":
            completed.pop(idx, None)
    return completed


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


def _episode_path(out_dir: Path, job: Dict[str, Any]) -> Path:
    return (out_dir / f"{job['job_id']}.npz").resolve()


def _tail_text(path: Optional[Path], max_lines: int = 40) -> str:
    if path is None or not Path(path).is_file():
        return ""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def _dir_size_bytes(out_dir: Path) -> int:
    total = 0
    for p in out_dir.glob("*.npz"):
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


def _run_batch(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Worker process entry point: run a chained batch of matches inside one ssbu.exe."""
    jobs: List[Dict[str, Any]] = task["jobs"]
    worker_id = int(task["worker_id"])
    slot = int(task["slot"])
    out_dir = Path(task["out_dir"])
    worker_root = Path(task["worker_root"])
    manifest_path = out_dir / "manifest.jsonl"
    include_cmd_flags = bool(task.get("include_cmd_flags", False))
    max_frames = task.get("max_frames")
    min_frames = int(task.get("min_frames", 300))
    require_winner = bool(task.get("require_winner", True))
    require_active = bool(task.get("require_active_inputs", True))
    read_timeout = float(task.get("read_timeout", 60.0))
    connect_timeout = float(task.get("connect_timeout", 180.0))

    match_lines = [
        build_debug_match(
            j["p1"], j["p2"],
            p1_type=j["p1_type"], p2_type=j["p2_type"],
            cpu=j["cpu"], cpu1=j["cpu"], cpu2=j["cpu"],
            stage=j["stage"], stock=j["stock"], time_minutes=j["time_minutes"],
            items="off", hazards="off",
            extra={"seed": str(j["seed"])},
        )
        for j in jobs
    ]

    results: List[Dict[str, Any]] = []
    done_indices: set[int] = set()
    cur_states: Dict[int, List[Any]] = {}
    cur_ig_counts: Dict[int, int] = {}
    cur_t0: Dict[int, float] = {}
    cur_truncated: Dict[int, bool] = {}
    job_seq_cursor = 0
    mid_to_job: Dict[int, Dict[str, Any]] = {}
    console: Optional[Console] = None
    log_path: Optional[Path] = None

    def _save_match(rec: MatchRecord) -> None:
        job = mid_to_job.get(rec.match_id)
        if job is None:
            return
        idx = int(job["match_index"])
        if idx in done_indices:
            return
        states = cur_states.pop(rec.match_id, [])
        cur_ig_counts.pop(rec.match_id, None)
        t_start = cur_t0.pop(rec.match_id, time.monotonic())
        truncated = cur_truncated.pop(rec.match_id, False)
        elapsed = max(1e-6, time.monotonic() - t_start)
        path = _episode_path(out_dir, job)
        try:
            ep = episode_from_states(
                states,
                seed=job["seed"],
                worker_id=worker_id,
                match_index=idx,
                target_port=job["target_port"],
                p1_type=job["p1_type"],
                p2_type=job["p2_type"],
                p1_cpu=job["cpu"],
                p2_cpu=job["cpu"],
                stock=job["stock"],
                time_minutes=job["time_minutes"],
                items="off",
                hazards="off",
                deterministic=job["deterministic"],
                winner_port=rec.winner_port if rec.saw_results else -1,
                elapsed_wall_sec=elapsed,
                truncated=truncated,
                include_cmd_flags=include_cmd_flags,
                fighter_names=(job["p1"], job["p2"]),
                stage_name=job["stage"],
            )
            save_raw_episode(path, ep)
            validate_raw_episode(
                path,
                min_frames=min_frames,
                max_frames=26000,
                require_winner=require_winner,
                require_active_inputs=require_active,
            )
            summary = summarize_episode(path)
            size_b = path.stat().st_size
            manifest_rec = {
                "job_id": job["job_id"],
                "match_index": idx,
                "status": "completed",
                "path": str(path),
                "size_bytes": size_b,
                "seed": job["seed"],
                "match_id": summary["match_id"],
                "stage": job["stage"],
                "raw_stage_id": summary["raw_stage_id"],
                "p1": job["p1"],
                "p2": job["p2"],
                "target_port": job["target_port"],
                "winner_port": summary["winner_port"],
                "num_frames": summary["num_frames"],
                "elapsed_wall_sec": summary["elapsed_wall_sec"],
                "avg_fps": summary["avg_fps"],
                "truncated": bool(summary["truncated"]),
                "worker_id": worker_id,
                "slot": slot,
                "attempt": int(task.get("attempt", 1)),
                "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }
            results.append(manifest_rec)
            done_indices.add(idx)
        except Exception as e:
            try:
                path.unlink()
            except OSError:
                pass
            results.append({
                "job_id": job["job_id"],
                "match_index": idx,
                "status": "rejected",
                "path": str(path),
                "seed": job["seed"],
                "stage": job["stage"],
                "p1": job["p1"],
                "p2": job["p2"],
                "target_port": job["target_port"],
                "worker_id": worker_id,
                "slot": slot,
                "attempt": int(task.get("attempt", 1)),
                "error": f"{type(e).__name__}: {e}",
                "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            })

    def _on_start(rec: MatchRecord) -> None:
        nonlocal job_seq_cursor
        if job_seq_cursor < len(jobs):
            mid_to_job[rec.match_id] = jobs[job_seq_cursor]
            cur_states[rec.match_id] = []
            cur_ig_counts[rec.match_id] = 0
            cur_t0[rec.match_id] = time.monotonic()
            cur_truncated[rec.match_id] = False
            job_seq_cursor += 1

    def _policy(st):
        mid = int(st.match_id)
        if mid in cur_states:
            cur_states[mid].append(st)
            if int(st.match_state) == int(MatchState.IN_GAME):
                cur_ig_counts[mid] = cur_ig_counts.get(mid, 0) + 1
                if max_frames is not None and cur_ig_counts[mid] >= int(max_frames):
                    cur_truncated[mid] = True
                    return (None, ActionFlags.SHUTDOWN)
        return None

    try:
        console = Console(
            worker_id=worker_id,
            ssbu_ai_root=AI_ROOT,
            worker_root=worker_root,
            read_timeout=read_timeout,
            connect_timeout=connect_timeout,
        )
        console.serve_matches(
            _policy,
            matches=match_lines,
            max_matches=len(jobs),
            seq=default_multi_menu_sequence(len(jobs)),
            connect_timeout=connect_timeout,
            inter_match_timeout=max(180.0, read_timeout),
            shutdown_on_last_results=True,
            on_match_start=_on_start,
            on_match_end=_save_match,
            launch_kwargs={
                "deterministic": bool(jobs[0]["deterministic"]),
                "fixed_seed": int(jobs[0]["seed"]) if jobs[0]["deterministic"] else None,
                "headless": True,
                "renderer": "null",
                "skip_movies": 30,
            },
        )
        log_path = console.log_path
    except Exception as e:
        if console is not None:
            log_path = console.log_path
        tail = _tail_text(log_path, max_lines=30)
        err = f"{type(e).__name__}: {e}"
        for j in jobs:
            idx = int(j["match_index"])
            if idx not in done_indices and not any(int(r["match_index"]) == idx for r in results):
                results.append({
                    "job_id": j["job_id"],
                    "match_index": idx,
                    "status": "error",
                    "path": str(_episode_path(out_dir, j)),
                    "seed": j["seed"],
                    "stage": j["stage"],
                    "p1": j["p1"],
                    "p2": j["p2"],
                    "target_port": j["target_port"],
                    "worker_id": worker_id,
                    "slot": slot,
                    "attempt": int(task.get("attempt", 1)),
                    "error": err,
                    "worker_log_tail": tail,
                    "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                })
    finally:
        if console is not None:
            try:
                console.close(terminate=True)
            except Exception:
                pass
        shutil.rmtree(worker_root, ignore_errors=True)
    return results


def recover_orphan_episodes(out_dir: Path, manifest_path: Path, completed: Dict[int, Dict[str, Any]],
                            *, min_frames: int = 300, require_winner: bool = True,
                            require_active_inputs: bool = True) -> int:
    """Recover valid .npz episodes written before an abrupt kill (not yet in manifest.jsonl)."""
    recovered = 0
    for path in sorted(out_dir.glob("*.npz")):
        try:
            validate_raw_episode(path, min_frames=min_frames, max_frames=26000,
                                 require_winner=require_winner,
                                 require_active_inputs=require_active_inputs)
            summary = summarize_episode(path)
        except Exception:
            continue
        idx = int(summary["match_index"])
        if idx < 0 or idx in completed:
            continue
        rec = {
            "job_id": path.stem,
            "match_index": idx,
            "status": "completed",
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "seed": summary["seed"],
            "match_id": summary["match_id"],
            "stage": summary["stage_name"],
            "raw_stage_id": summary["raw_stage_id"],
            "p1": summary["fighter_names"][0],
            "p2": summary["fighter_names"][1],
            "winner_port": summary["winner_port"],
            "num_frames": summary["num_frames"],
            "elapsed_wall_sec": summary["elapsed_wall_sec"],
            "avg_fps": summary["avg_fps"],
            "truncated": summary["truncated"],
            "recovered": True,
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
        _append_manifest(manifest_path, rec)
        completed[idx] = rec
        recovered += 1
    return recovered


def collect_raw(args, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg if cfg is not None else load_config(Path(args.config))
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    sanitize_manifest(manifest_path)
    cleanup_stale_tmp(out_dir)

    target = args.target or _cfg_get(cfg, "target_fighter", default="ganon")
    opponents = args.opponents or list(_cfg_get(cfg, "opponent_pool",
                                                default=["ganon", "captain", "lucina", "roy", "ike"]))
    stages = args.stages or list(_cfg_get(cfg, "legal_stages", default=["end", "battle_field"]))
    all_jobs = build_stratified_jobs(
        target=target,
        stages=stages,
        opponents=opponents,
        num_matches=int(args.num_matches),
        seed_base=int(args.seed_base),
        stock=int(args.stock),
        time_minutes=int(args.time_minutes),
        cpu=int(args.cpu),
        deterministic=bool(args.deterministic),
        start_index=int(args.offset),
    )

    completed = load_completed_indices(manifest_path)
    recovered = recover_orphan_episodes(
        out_dir, manifest_path, completed,
        min_frames=int(args.min_frames),
        require_winner=not bool(args.max_frames),
        require_active_inputs=not bool(args.max_frames),
    )
    if recovered:
        print(f"[collect_raw] recovered {recovered} orphan valid episode(s) into manifest.jsonl", flush=True)
    pending = [j for j in all_jobs if int(j["match_index"]) not in completed]
    print(f"[collect_raw] {len(all_jobs)} total, {len(all_jobs) - len(pending)} already complete, "
          f"{len(pending)} pending (workers={args.workers}, batch={args.matches_per_proc}) -> {out_dir}",
          flush=True)
    if not pending:
        return {"completed": len(all_jobs), "failed": 0, "rejected": 0}

    t_start = time.monotonic()
    workers = max(1, min(int(args.workers), len(pending)))
    batch_size = max(1, int(args.matches_per_proc))
    max_retries = int(args.max_retries)
    attempts: Dict[int, int] = {int(j["match_index"]): 0 for j in pending}
    queue: List[Dict[str, Any]] = list(pending)
    workers_root = out_dir / "_workers"
    workers_root.mkdir(parents=True, exist_ok=True)
    base_worker_id = (int(args.worker_id_base) + (os.getpid() % 997) * 16) % 100000
    free_slots = list(range(workers))
    worker_fps: Dict[int, float] = {}
    new_completed = 0
    rejected_count = 0
    final_failed: Dict[int, Dict[str, Any]] = {}

    executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
    in_flight: Dict[concurrent.futures.Future, Dict[str, Any]] = {}
    try:
        def _submit_batches() -> None:
            while queue and free_slots:
                slot = free_slots.pop(0)
                chunk = queue[:batch_size]
                del queue[:batch_size]
                for j in chunk:
                    attempts[int(j["match_index"])] += 1
                wid = (base_worker_id + slot) % 100000
                task = {
                    "jobs": chunk,
                    "slot": slot,
                    "worker_id": wid,
                    "out_dir": str(out_dir),
                    "worker_root": str(workers_root / f"w{wid}"),
                    "attempt": max(attempts[int(j["match_index"])] for j in chunk),
                    "include_cmd_flags": bool(args.include_cmd_flags),
                    "max_frames": args.max_frames,
                    "min_frames": int(args.min_frames),
                    "require_winner": not bool(args.max_frames),
                    "require_active_inputs": not bool(args.max_frames),
                    "read_timeout": float(args.read_timeout),
                    "connect_timeout": float(args.connect_timeout),
                }
                fut = executor.submit(_run_batch, task)
                in_flight[fut] = task

        _submit_batches()
        while in_flight:
            done, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                task = in_flight.pop(fut)
                slot = int(task["slot"])
                try:
                    batch_recs = fut.result()
                except Exception as e:
                    batch_recs = [
                        {
                            "job_id": j["job_id"], "match_index": int(j["match_index"]),
                            "status": "error", "error": f"{type(e).__name__}: {e}",
                            "traceback": traceback.format_exc()[-1000:],
                            "worker_id": task["worker_id"], "slot": slot,
                            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                        }
                        for j in task["jobs"]
                    ]

                job_by_idx = {int(j["match_index"]): j for j in task["jobs"]}
                for rec in batch_recs:
                    _append_manifest(manifest_path, rec)
                    idx = int(rec["match_index"])
                    if rec.get("status") == "completed":
                        completed[idx] = rec
                        final_failed.pop(idx, None)
                        new_completed += 1
                        worker_fps[slot] = float(rec.get("avg_fps", 0.0))
                    else:
                        if rec.get("status") == "rejected":
                            rejected_count += 1
                        if attempts.get(idx, 1) <= max_retries and idx in job_by_idx:
                            queue.append(job_by_idx[idx])
                        else:
                            final_failed[idx] = rec

                elapsed_total = max(1e-6, time.monotonic() - t_start)
                done_total = len(completed)
                agg_fps = sum(worker_fps.values())
                m_per_hr = new_completed * 3600.0 / elapsed_total
                disk_mb = _dir_size_bytes(out_dir) / 1e6
                print(
                    f"[collect_raw] {done_total}/{len(all_jobs)} | "
                    f"worker_fps={ {k: round(v, 1) for k, v in sorted(worker_fps.items())} } "
                    f"agg_fps={agg_fps:.1f} matches/hr={m_per_hr:.1f} "
                    f"rejected={rejected_count} failed={len(final_failed)} disk={disk_mb:.2f}MB",
                    flush=True,
                )
                free_slots.append(slot)
                _submit_batches()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(workers_root, ignore_errors=True)

    return {
        "completed": len(completed),
        "new_completed": new_completed,
        "failed": len(final_failed),
        "rejected": rejected_count,
    }


def build_arg_parser(cfg: Dict[str, Any]) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--target", "--p1", dest="target", default=None)
    ap.add_argument("--stages", default=None, help="comma-separated legal stages (e.g. end,battle_field)")
    ap.add_argument("--opponents", default=None, help="comma-separated opponent names")
    ap.add_argument("--num-matches", "--matches", dest="num_matches", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(_cfg_get(cfg, "workers", "count", default=4)))
    ap.add_argument("--matches-per-proc", type=int,
                    default=int(_cfg_get(cfg, "workers", "matches_per_proc", default=20)))
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=int(_cfg_get(cfg, "workers", "seed_base", default=1)))
    ap.add_argument("--stock", type=int, default=int(_cfg_get(cfg, "match", "stocks", default=3)))
    ap.add_argument("--time-minutes", type=int, default=int(_cfg_get(cfg, "match", "time_minutes", default=7)))
    ap.add_argument("--cpu", type=int, default=int(_cfg_get(cfg, "match", "cpu_level", default=9)))
    ap.add_argument("--max-frames", type=int, default=None,
                    help="optional IN_GAME frame cap per match (debug/test; marks episode truncated)")
    ap.add_argument("--min-frames", type=int, default=300)
    ap.add_argument("--include-cmd-flags", action="store_true",
                    help="include optional diagnostic cmd_flags uint32[T,2,4]")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--read-timeout", type=float, default=float(_cfg_get(cfg, "native", "read_timeout_s", default=60.0)))
    ap.add_argument("--connect-timeout", type=float, default=float(_cfg_get(cfg, "native", "connect_timeout_s", default=180.0)))
    ap.add_argument("--worker-id-base", type=int, default=0)
    return ap


def main(argv=None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = pre.parse_known_args(argv)
    cfg = load_config(Path(known.config))
    args = build_arg_parser(cfg).parse_args(argv)
    for attr in ("opponents", "stages"):
        val = getattr(args, attr)
        if isinstance(val, str):
            setattr(args, attr, [x.strip() for x in val.split(",") if x.strip()])
    summary = collect_raw(args, cfg)
    print(f"[collect_raw] done: {summary}", flush=True)
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

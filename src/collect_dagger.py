#!/usr/bin/env python3
"""Resumable parallel DAgger replay collector: policy (Ganondorf) vs. Lv.9 CPU (Ganondorf).

Records validated schema v1 ``.npz`` replays containing BOTH ports, tagged with
``meta["dagger_cpu_port"] = cpu_port`` so ``src/collect_bc.py`` extracts ONLY the
Lv.9 CPU's expert actions in states visited by our own policy.

Example:
    python -m src.collect_dagger --checkpoint checkpoints/rl_run3_best.pt \
        --stages end,battle_field --num-matches 200 --workers 4 \
        --matches-per-proc 10 --delay 12 --out data/dagger_replays/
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

import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.console import (  # noqa: E402
    Console,
    MatchRecord,
    build_debug_match,
    default_multi_menu_sequence,
)
from libultimate.controller import Controller  # noqa: E402
from libultimate.replay import (  # noqa: E402
    episode_from_states,
    save_raw_episode,
    summarize_episode,
    validate_raw_episode,
)
from .collect_raw import (  # noqa: E402
    _append_manifest,
    _dir_size_bytes,
    cleanup_stale_tmp,
    load_completed_indices,
    sanitize_manifest,
)
from .eval_live import LiveUltimateAgent  # noqa: E402
from .model import load_bc_checkpoint  # noqa: E402


def build_dagger_jobs(
    *,
    fighter: str,
    stages: List[str],
    num_matches: int,
    seed_base: int,
    stock: int,
    time_minutes: int,
    cpu: int,
    start_index: int = 0,
) -> List[Dict[str, Any]]:
    grid = [(stg, cpu_port) for stg in stages for cpu_port in (0, 1)]
    jobs: List[Dict[str, Any]] = []
    for idx in range(start_index, start_index + int(num_matches)):
        cyc, pos = divmod(idx, len(grid))
        items = list(grid)
        random.Random((int(seed_base) * 1000003) ^ (cyc * 0x9E3779B1)).shuffle(items)
        stg, cpu_port = items[pos]
        agent_port = 1 - cpu_port
        seed = int(seed_base) + idx
        jobs.append({
            "match_index": idx,
            "job_id": f"d{idx:06d}_s{seed}",
            "seed": seed,
            "fighter": fighter,
            "stage": stg,
            "cpu": int(cpu),
            "cpu_port": int(cpu_port),
            "agent_port": int(agent_port),
            "stock": int(stock),
            "time_minutes": int(time_minutes),
        })
    return jobs


def _run_dagger_batch(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    torch.set_num_threads(1)
    jobs: List[Dict[str, Any]] = task["jobs"]
    out_dir = Path(task["out_dir"])
    worker_root = Path(task["worker_root"])
    worker_id = int(task["worker_id"])
    ckpt_path = str(task["checkpoint"])
    delay = int(task["delay"])
    temperature = float(task["temperature"])

    model, spec, _ = load_bc_checkpoint(ckpt_path, device="cpu")
    agent = LiveUltimateAgent(
        model, spec, device="cpu",
        temperature=temperature,
        sample_buttons=True, sample_main=True, sample_cstick=True,
        reaction_delay_frames=delay,
    )

    match_lines = [
        build_debug_match(
            j["fighter"], j["fighter"],
            p1_type="cpu" if j["cpu_port"] == 0 else "human",
            p2_type="cpu" if j["cpu_port"] == 1 else "human",
            cpu=int(j["cpu"]),
            stage=j["stage"],
            stock=int(j["stock"]),
            time_minutes=int(j["time_minutes"]),
            items="off", hazards="off",
            extra={"seed": str(int(j["seed"]))},
        )
        for j in jobs
    ]

    buf: List[Any] = []
    match_t0: float = time.monotonic()
    results: List[Dict[str, Any]] = []
    pos_cursor = 0

    def _cur_job() -> Dict[str, Any]:
        return jobs[min(pos_cursor, len(jobs) - 1)]

    def _on_start(_rec: MatchRecord) -> None:
        nonlocal buf, match_t0
        buf = []
        match_t0 = time.monotonic()
        agent.reset()

    def _on_end(rec: MatchRecord) -> None:
        nonlocal pos_cursor, buf
        j = jobs[pos_cursor] if pos_cursor < len(jobs) else None
        pos_cursor += 1
        if j is None:
            return
        elapsed = max(1e-6, time.monotonic() - match_t0)
        try:
            ep = episode_from_states(
                buf,
                seed=int(j["seed"]),
                worker_id=worker_id,
                match_index=int(j["match_index"]),
                target_port=int(j["cpu_port"]),
                p1_type="cpu" if j["cpu_port"] == 0 else "human",
                p2_type="cpu" if j["cpu_port"] == 1 else "human",
                p1_cpu=int(j["cpu"]) if j["cpu_port"] == 0 else 0,
                p2_cpu=int(j["cpu"]) if j["cpu_port"] == 1 else 0,
                stock=int(j["stock"]),
                time_minutes=int(j["time_minutes"]),
                elapsed_wall_sec=elapsed,
                fighter_names=(j["fighter"], j["fighter"]),
                stage_name=j["stage"],
                extra_meta={
                    "dagger_cpu_port": int(j["cpu_port"]),
                    "agent_port": int(j["agent_port"]),
                    "agent_ckpt": Path(ckpt_path).name,
                    "reaction_delay_frames": delay,
                    "source": "dagger_lv9",
                },
            )
            validate_raw_episode(
                ep,
                min_frames=int(task["min_frames"]),
                require_winner=True,
                require_active_inputs=True,
            )
            out_path = out_dir / f"{j['job_id']}.npz"
            save_raw_episode(out_path, ep)
            summ = summarize_episode(ep)
            n_f = int(ep["frame"].shape[0])
            results.append({
                "job_id": j["job_id"],
                "match_index": int(j["match_index"]),
                "status": "completed",
                "file": out_path.name,
                "num_frames": n_f,
                "avg_fps": n_f / elapsed,
                "winner_port": int(summ.get("winner_port", -1)),
                "cpu_port": int(j["cpu_port"]),
                "cpu_won": int(summ.get("winner_port", -1) == int(j["cpu_port"])),
                "stage": j["stage"],
                "worker_id": worker_id,
                "slot": int(task["slot"]),
                "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            })
        except Exception as e:
            results.append({
                "job_id": j["job_id"],
                "match_index": int(j["match_index"]),
                "status": "rejected",
                "error": f"{type(e).__name__}: {e}",
                "worker_id": worker_id,
                "slot": int(task["slot"]),
                "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            })
        buf = []

    def _policy(state):
        j = _cur_job()
        agent_port = int(j["agent_port"])
        buf.append(state)
        act = agent.step(state, self_port=agent_port)
        if act is None:
            return None
        c = Controller()
        c.set(agent_port, act)
        return c

    console = Console(
        worker_id=worker_id,
        ssbu_ai_root=AI_ROOT,
        worker_root=worker_root,
        read_timeout=float(task["read_timeout"]),
        connect_timeout=float(task["connect_timeout"]),
    )
    try:
        console.serve_matches(
            _policy,
            matches=match_lines,
            max_matches=len(jobs),
            seq=default_multi_menu_sequence(len(jobs)),
            shutdown_on_last_results=True,
            on_match_start=_on_start,
            on_match_end=_on_end,
            launch_kwargs={
                "headless": True,
                "fast_forward": True,
                "mute": True,
                "renderer": "null",
                "skip_movies": 30,
            },
        )
    except Exception as e:
        done_ids = {int(r["match_index"]) for r in results}
        for j in jobs:
            if int(j["match_index"]) not in done_ids:
                results.append({
                    "job_id": j["job_id"],
                    "match_index": int(j["match_index"]),
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-1000:],
                    "worker_id": worker_id,
                    "slot": int(task["slot"]),
                    "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                })
    finally:
        console.close(terminate=True)
    return results


def collect_dagger(args) -> Dict[str, Any]:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    sanitize_manifest(manifest_path)
    cleanup_stale_tmp(out_dir)

    stages = [x.strip() for x in str(args.stages).split(",") if x.strip()]
    all_jobs = build_dagger_jobs(
        fighter=str(args.fighter),
        stages=stages,
        num_matches=int(args.num_matches),
        seed_base=int(args.seed_base),
        stock=int(args.stock),
        time_minutes=int(args.time_minutes),
        cpu=int(args.cpu),
        start_index=int(args.offset),
    )
    completed = load_completed_indices(manifest_path)
    pending = [j for j in all_jobs if int(j["match_index"]) not in completed]
    print(f"[collect_dagger] {len(all_jobs)} total, {len(all_jobs) - len(pending)} complete, "
          f"{len(pending)} pending (ckpt={args.checkpoint}, delay={args.delay}, workers={args.workers}) -> {out_dir}",
          flush=True)
    if not pending:
        return {"completed": len(all_jobs), "new_completed": 0, "failed": 0, "rejected": 0}

    t_start = time.monotonic()
    workers = max(1, min(int(args.workers), len(pending)))
    batch_size = max(1, int(args.matches_per_proc))
    attempts: Dict[int, int] = {int(j["match_index"]): 0 for j in pending}
    queue: List[Dict[str, Any]] = list(pending)
    workers_root = out_dir / "_workers"
    workers_root.mkdir(parents=True, exist_ok=True)
    base_wid = (int(args.worker_id_base) + (os.getpid() % 997) * 16) % 100000
    free_slots = list(range(workers))
    worker_fps: Dict[int, float] = {}
    new_completed = 0
    rejected_count = 0
    cpu_wins = 0
    final_failed: Dict[int, Dict[str, Any]] = {}

    executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
    in_flight: Dict[concurrent.futures.Future, Dict[str, Any]] = {}
    try:
        def _submit() -> None:
            while queue and free_slots:
                slot = free_slots.pop(0)
                chunk = queue[:batch_size]
                del queue[:batch_size]
                for j in chunk:
                    attempts[int(j["match_index"])] += 1
                wid = (base_wid + slot) % 100000
                task = {
                    "jobs": chunk,
                    "slot": slot,
                    "worker_id": wid,
                    "out_dir": str(out_dir),
                    "worker_root": str(workers_root / f"w{wid}"),
                    "checkpoint": str(args.checkpoint),
                    "delay": int(args.delay),
                    "temperature": float(args.temperature),
                    "min_frames": int(args.min_frames),
                    "read_timeout": float(args.read_timeout),
                    "connect_timeout": float(args.connect_timeout),
                }
                in_flight[executor.submit(_run_dagger_batch, task)] = task

        _submit()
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
                        cpu_wins += int(rec.get("cpu_won", 0))
                        worker_fps[slot] = float(rec.get("avg_fps", 0.0))
                    else:
                        if rec.get("status") == "rejected":
                            rejected_count += 1
                        if attempts.get(idx, 1) <= int(args.max_retries) and idx in job_by_idx:
                            queue.append(job_by_idx[idx])
                        else:
                            final_failed[idx] = rec
                elapsed = max(1e-6, time.monotonic() - t_start)
                agg_fps = sum(worker_fps.values())
                cpu_wr = 100.0 * cpu_wins / max(1, new_completed)
                print(
                    f"[collect_dagger] {len(completed)}/{len(all_jobs)} | "
                    f"cpu_win={cpu_wr:.1f}% agg_fps={agg_fps:.1f} "
                    f"matches/hr={new_completed * 3600.0 / elapsed:.1f} "
                    f"rejected={rejected_count} failed={len(final_failed)} "
                    f"disk={_dir_size_bytes(out_dir) / 1e6:.2f}MB",
                    flush=True,
                )
                free_slots.append(slot)
                _submit()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(workers_root, ignore_errors=True)

    return {
        "completed": len(completed),
        "new_completed": new_completed,
        "cpu_wins": cpu_wins,
        "failed": len(final_failed),
        "rejected": rejected_count,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--fighter", default="ganon")
    ap.add_argument("--stages", default="end,battle_field")
    ap.add_argument("--num-matches", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--matches-per-proc", type=int, default=10)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=50000)
    ap.add_argument("--stock", type=int, default=3)
    ap.add_argument("--time-minutes", type=int, default=7)
    ap.add_argument("--cpu", type=int, default=9)
    ap.add_argument("--delay", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-frames", type=int, default=300)
    ap.add_argument("--read-timeout", type=float, default=60.0)
    ap.add_argument("--connect-timeout", type=float, default=180.0)
    ap.add_argument("--worker-id-base", type=int, default=500)
    ap.add_argument("--out", default=str(AI_ROOT / "data" / "dagger_replays"))
    args = ap.parse_args(argv)
    summary = collect_dagger(args)
    print(f"[collect_dagger] done: {summary}", flush=True)
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

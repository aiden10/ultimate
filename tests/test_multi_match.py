#!/usr/bin/env python3
"""Gate 0 multi-match continuity test: N matches chained in one worker process.

Verifies distinct per-match seeds (SSBU_DEBUG_MATCH_LIST seed=...), clean match_id and frame
boundaries (each match starts at frame 0, contiguous frames, own results), and
Console.serve_matches() grouping.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import Console, MatchState  # noqa: E402
from libultimate.console import build_debug_match, default_multi_menu_sequence  # noqa: E402
from src.constants import LEGAL_STAGES, STAGE_ID_MAP, resolve_stage  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matches", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=101)
    ap.add_argument("--stock", type=int, default=1)
    ap.add_argument("--time-minutes", type=int, default=7)
    ap.add_argument("--workers", type=int, default=1, help="matches run in one worker process")
    ap.add_argument("--keep-worker", action="store_true")
    args = ap.parse_args(argv)
    n = int(args.matches)
    stages = ["end", "battle_field"]
    opponents = ["ganon", "captain", "lucina", "roy", "ike"]
    lines = []
    expected = []
    for i in range(n):
        seed = int(args.seed_base) + i
        stage = stages[i % len(stages)]
        p2 = opponents[i % len(opponents)]
        dm = build_debug_match(
            "ganon", p2, p1_type="cpu", p2_type="cpu", cpu=9,
            stage=stage, stock=int(args.stock), items="off", hazards="off",
            time_minutes=int(args.time_minutes), extra={"seed": str(seed)},
        )
        lines.append(dm)
        expected.append({"seed": seed, "stage": stage, "p2": p2})

    console = Console(worker_id=0, ssbu_ai_root=AI_ROOT, read_timeout=60.0, connect_timeout=180.0,
                      worker_root=AI_ROOT / "data" / "workers" / "w0")
    seen_per_match = {}
    t0 = time.monotonic()
    try:
        records = console.serve_matches(
            None, matches=lines, max_matches=n,
            seq=default_multi_menu_sequence(n),
            launch_kwargs={"deterministic": False, "skip_movies": 30},
            connect_timeout=180.0,
            inter_match_timeout=180.0,
            on_match_start=lambda r: seen_per_match.setdefault(r.match_id, 0),
        )
        try:
            console.wait(timeout=15.0)
        except Exception:
            pass
        rc = console._proc.returncode if console._proc is not None else None
    finally:
        log_text = ""
        try:
            if console.log_path and Path(console.log_path).exists():
                log_text = Path(console.log_path).read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
        console.close(terminate=True)
        if not args.keep_worker:
            import shutil
            shutil.rmtree(AI_ROOT / "data" / "workers", ignore_errors=True)

    errors = []
    if len(records) != n:
        errors.append(f"expected {n} match records, got {len(records)}")
    for idx, rec in enumerate(records):
        if idx >= n:
            break
        exp = expected[idx]
        if not rec.saw_results:
            errors.append(f"match_id {rec.match_id}: never saw RESULTS")
        if rec.first_frame != 0:
            errors.append(f"match_id {rec.match_id}: first_frame={rec.first_frame}, expected 0")
        if not rec.frame_contiguous:
            errors.append(f"match_id {rec.match_id}: frames not contiguous")
        if rec.packet_count <= 0:
            errors.append(f"match_id {rec.match_id}: no packets")
        if rec.winner_port not in (0, 1):
            errors.append(f"match_id {rec.match_id}: bad winner_port={rec.winner_port}")
        exp_stage_id = STAGE_ID_MAP.get(resolve_stage(exp["stage"]))
        if exp_stage_id is not None and rec.stage_id != exp_stage_id:
            errors.append(f"match_id {rec.match_id}: stage_id={rec.stage_id} expected {exp_stage_id} ({exp['stage']})")
    ids = [r.match_id for r in records]
    if len(set(ids)) != len(ids):
        errors.append(f"duplicate match_ids: {ids}")
    if ids and ids != list(range(ids[0], ids[0] + len(ids))):
        errors.append(f"match_ids not consecutive: {ids}")

    seeds_found = [int(m.group(1)) for m in re.finditer(r"\[fight\] fixed seed (\d+) \(SSBU_DEBUG_MATCH_LIST\)", log_text)]
    for exp in expected:
        if exp["seed"] not in seeds_found:
            errors.append(f"seed {exp['seed']} not applied from match list (found {seeds_found})")
    if len(seeds_found) < n:
        errors.append(f"only {len(seeds_found)} per-match seeds logged, expected {n}")

    print(f"Multi-match continuity: {len(records)}/{n} matches in {time.monotonic() - t0:.1f}s")
    for i, rec in enumerate(records):
        e = expected[i] if i < len(expected) else {}
        print(f"  match#{rec.match_id} stage={rec.stage_id} seed={e.get('seed')} "
              f"packets={rec.packet_count} frames={rec.first_frame}..{rec.last_frame} "
              f"contiguous={rec.frame_contiguous} results={rec.saw_results} winner={rec.winner_port}")
    print(f"  seeds logged: {seeds_found}")
    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

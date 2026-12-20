#!/usr/bin/env python3
"""Crash-recovery and resume test for src/collect_raw.py manifest.jsonl handling."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

COLLECTOR = AI_ROOT / "src" / "collect_raw.py"


def run_collect(out_dir: Path, matches: int, workers: int = 2, max_frames: int = 40):
    cmd = [
        sys.executable, str(COLLECTOR), "--matches", str(matches),
        "--workers", str(workers), "--out", str(out_dir),
        "--max-frames", str(max_frames), "--stock", "1", "--time-minutes", "7",
        "--seed-base", "51",
    ]
    p = subprocess.run(cmd, cwd=str(AI_ROOT), text=True, capture_output=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"collector failed rc={p.returncode}:\n{p.stdout}\n{p.stderr}")
    return p.stdout


def main() -> int:
    out_dir = (AI_ROOT / "data" / "test_resume").resolve()
    shutil.rmtree(out_dir, ignore_errors=True)
    errors = []
    try:
        t0 = time.monotonic()
        out1 = run_collect(out_dir, matches=2, workers=2, max_frames=40)
        manifest = out_dir / "manifest.jsonl"
        recs = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
        if len(recs) != 2 or any(r.get("status") != "completed" for r in recs):
            errors.append(f"first run expected 2 completed records, got {recs}")
        paths = {r["job_id"]: Path(r["path"]) for r in recs}
        mtimes = {k: p.stat().st_mtime_ns for k, p in paths.items()}
        time.sleep(0.05)

        # second run must skip both completed episodes without rewriting them
        out2 = run_collect(out_dir, matches=2, workers=2, max_frames=40)
        recs2 = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
        if len(recs2) != 2:
            errors.append(f"resume run appended records: {len(recs2)}")
        for k, p in paths.items():
            if p.stat().st_mtime_ns != mtimes[k]:
                errors.append(f"completed episode {k} was rewritten on resume")
        if "2 already complete" not in out2:
            errors.append("resume output did not report 2 already complete")

        # simulate a crash: corrupt last manifest line and remove the last episode
        last = recs[-1]["job_id"]
        manifest.write_text(manifest.read_text().replace(json.dumps(recs[-1], sort_keys=True), '{"job_id": "broken'))
        missing_path = paths[last]
        missing_path.unlink()
        (out_dir / f"{last}.npz.tmp").write_bytes(b"partial")
        out3 = run_collect(out_dir, matches=2, workers=2, max_frames=40)
        raw_lines = manifest.read_text().splitlines()
        try:
            recs3 = [json.loads(ln) for ln in raw_lines if ln.strip()]
        except Exception as e:
            recs3 = []
            errors.append(f"manifest still contains malformed JSON after repair: {e}")
        completed3 = {r["job_id"] for r in recs3 if r.get("status") == "completed"}
        expected_ids = {f"m{51 + i:08d}" for i in range(2)}
        if completed3 != expected_ids:
            errors.append(f"crash recovery completed={completed3}, expected {expected_ids}")
        if not missing_path.is_file():
            errors.append("missing episode was not regenerated")
        if (out_dir / f"{last}.npz.tmp").exists():
            errors.append("stale tmp episode not cleaned")
        if "1 already complete" not in out3:
            errors.append("crash recovery did not skip the intact episode")

        # adding a third match keeps the first two and adds seed 53
        out4 = run_collect(out_dir, matches=3, workers=2, max_frames=40)
        recs4 = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
        completed4 = {r["job_id"] for r in recs4 if r.get("status") == "completed"}
        expected4 = {f"m{51 + i:08d}" for i in range(3)}
        if completed4 != expected4:
            errors.append(f"extension completed={completed4}, expected {expected4}")
        if "2 already complete" not in out4:
            errors.append("extension run did not skip existing 2 matches")
        print(f"Resume test: {len(completed4)} episodes, elapsed={time.monotonic() - t0:.1f}s")
        print(" ", out4.strip().splitlines()[-3:])
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(AI_ROOT / "data" / "workers", ignore_errors=True)
    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

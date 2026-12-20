#!/usr/bin/env python3
"""Crash-recovery and resume test for src/collect_raw.py (kill/recover/extend)."""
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


def run_collect(out_dir: Path, matches: int, workers: int = 2, max_frames: int = 40, mpp: int = 1):
    cmd = [
        sys.executable, "-m", "src.collect_raw",
        "--target", "ganon", "--stages", "end,battle_field",
        "--opponents", "ganon,captain,lucina,roy,ike",
        "--num-matches", str(matches),
        "--workers", str(workers),
        "--matches-per-proc", str(mpp),
        "--max-frames", str(max_frames),
        "--min-frames", "10",
        "--stock", "1", "--time-minutes", "7",
        "--seed-base", "51",
        "--out", str(out_dir),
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
        run_collect(out_dir, matches=2, workers=2, max_frames=40, mpp=1)
        manifest = out_dir / "manifest.jsonl"
        recs = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
        if len(recs) != 2 or any(r.get("status") != "completed" for r in recs):
            errors.append(f"first run expected 2 completed records, got {recs}")
        paths = {int(r["match_index"]): Path(r["path"]) for r in recs}
        mtimes = {k: p.stat().st_mtime_ns for k, p in paths.items()}
        time.sleep(0.05)

        # Resume must skip both completed episodes without rewriting them
        out2 = run_collect(out_dir, matches=2, workers=2, max_frames=40, mpp=1)
        if "2 already complete" not in out2:
            errors.append(f"resume run did not report 2 already complete: {out2}")
        for k, p in paths.items():
            if p.stat().st_mtime_ns != mtimes[k]:
                errors.append(f"completed episode idx={k} rewritten on resume")

        # Simulate mid-batch crash: corrupt manifest last line, leave valid orphan idx=0, delete idx=1
        orphan_line = '{"match_index": "broken'
        first_rec = [r for r in recs if int(r["match_index"]) == 0][0]
        last_path = paths[1]
        manifest.write_text(json.dumps(first_rec, sort_keys=True) + "\n" + orphan_line + "\n", encoding="utf-8")
        last_path.unlink()
        stale_tmp = out_dir / "m000001_s52.npz.tmp"
        stale_tmp.write_bytes(b"partial")
        out3 = run_collect(out_dir, matches=2, workers=2, max_frames=40, mpp=1)
        recs3 = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
        comp3 = {int(r["match_index"]) for r in recs3 if r.get("status") == "completed"}
        if comp3 != {0, 1}:
            errors.append(f"recovery completed={comp3}, expected {{0, 1}}")
        if not last_path.is_file():
            errors.append("missing episode idx=1 not regenerated")
        if stale_tmp.exists():
            errors.append("stale .tmp not cleaned")
        if "1 already complete" not in out3:
            errors.append(f"recovery did not skip intact idx=0: {out3}")

        # Extend to 3 matches: keep 0 and 1, generate 2
        out4 = run_collect(out_dir, matches=3, workers=2, max_frames=40, mpp=1)
        recs4 = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
        comp4 = {int(r["match_index"]) for r in recs4 if r.get("status") == "completed"}
        if comp4 != {0, 1, 2}:
            errors.append(f"extension completed={comp4}, expected {{0, 1, 2}}")
        if "2 already complete" not in out4:
            errors.append(f"extension did not skip existing 2 matches: {out4}")

        # Drop idx=2 from manifest only (file still intact) -> orphan recovery must pick it up
        manifest.write_text("\n".join(json.dumps(r, sort_keys=True) for r in recs4 if int(r["match_index"]) != 2) + "\n")
        out5 = run_collect(out_dir, matches=3, workers=2, max_frames=40, mpp=1)
        if "recovered 1 orphan" not in out5:
            errors.append(f"orphan recovery did not trigger: {out5}")

        print(f"Resume test: {len(comp4)} episodes, elapsed={time.monotonic() - t0:.1f}s")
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

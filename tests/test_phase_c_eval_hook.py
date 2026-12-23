"""Unit tests for Phase C --eval-every scoring, habit-guarded anchor refresh, and rl_eval_best selection."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from src.rl_train import build_parser, compute_eval_score, should_refresh_anchor_from_eval  # noqa: E402


class TestPhaseCEvalHook(unittest.TestCase):
    def test_compute_eval_score_penalizes_s3_above_4pct(self):
        clean = {"win": 0.30, "ratio": 0.90, "sds": 0.25, "s3_pct": 2.5}
        spam_at_4 = {"win": 0.30, "ratio": 0.90, "sds": 0.25, "s3_pct": 4.0}
        spam_at_8 = {"win": 0.30, "ratio": 0.90, "sds": 0.25, "s3_pct": 8.0}
        # Exact formula: win*5 + min(2, ratio)*1 - sds*1.5 - max(0, s3-4)*0.25
        self.assertAlmostEqual(compute_eval_score(clean), 0.30 * 5.0 + 0.90 - 0.25 * 1.5, places=6)
        self.assertAlmostEqual(compute_eval_score(clean), compute_eval_score(spam_at_4), places=6)
        self.assertAlmostEqual(compute_eval_score(spam_at_8), compute_eval_score(spam_at_4) - 1.0, places=6)

        # Ratio capped at 2.0
        capped_hi = {"win": 0.50, "ratio": 3.50, "sds": 0.0, "s3_pct": 1.0}
        self.assertAlmostEqual(compute_eval_score(capped_hi), 2.50 + 2.0, places=6)

    def test_anchor_gate_blocks_s3_sds_and_score_drop(self):
        good = {"win": 0.25, "ratio": 0.85, "sds": 0.30, "s3_pct": 2.5}
        good["eval_score"] = compute_eval_score(good)
        self.assertTrue(should_refresh_anchor_from_eval(good, None))
        self.assertTrue(should_refresh_anchor_from_eval(good, good["eval_score"] + 0.20))
        self.assertFalse(should_refresh_anchor_from_eval(good, good["eval_score"] + 0.30))

        bad_s3 = dict(good, s3_pct=4.05)
        bad_s3["eval_score"] = compute_eval_score(bad_s3)
        self.assertFalse(should_refresh_anchor_from_eval(bad_s3, None))

        bad_sd = dict(good, sds=0.46)
        bad_sd["eval_score"] = compute_eval_score(bad_sd)
        self.assertFalse(should_refresh_anchor_from_eval(bad_sd, None))

    def test_parser_defaults_and_phase_c_flags(self):
        ap = build_parser()
        args = ap.parse_args([
            "--eval-every", "30",
            "--eval-matches", "20",
            "--eval-seeds-start", "8000",
            "--cpu-ramp-wr", "0.80",
            "--cpu-ramp-sd", "0.35",
        ])
        self.assertEqual(args.eval_window, 40)
        self.assertEqual(args.eval_every, 30)
        self.assertEqual(args.eval_matches, 20)
        self.assertEqual(args.eval_seeds_start, 8000)
        self.assertAlmostEqual(args.cpu_ramp_wr, 0.80)
        self.assertAlmostEqual(args.cpu_ramp_sd, 0.35)


if __name__ == "__main__":
    unittest.main()

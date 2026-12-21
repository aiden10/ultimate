#!/usr/bin/env python3
"""Synthetic unit test for human-vs-AI match recording and anti-forgetting BC fine-tuning."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.gamestate import ControllerState, GameState, MatchState, PlayerState  # noqa: E402
from libultimate.replay import get_meta, load_raw_episode, validate_raw_episode  # noqa: E402
from src.clusters import fit_from_raw_dir, save_clusters  # noqa: E402
from src.encoding import BTN_ATTACK, BTN_JUMP, EncodingSpec  # noqa: E402
from src.eval_live import _save_human_replay  # noqa: E402
from src.finetune_human import build_human_shard, build_parser, finetune  # noqa: E402
from src.model import UltimateBCModel, save_bc_checkpoint  # noqa: E402


def _make_human_match(t_len: int = 320, human_port: int = 1, include_results: bool = True) -> list[GameState]:
    states: list[GameState] = []
    for t in range(t_len):
        gs = GameState(frame=t, match_state=MatchState.IN_GAME, stage_id=3, match_id=3, worker_id=50, num_ports=2)
        for p in (0, 1):
            btn = (BTN_ATTACK if t % 9 == 0 else BTN_JUMP if t % 17 == 0 else 0)
            cx = 1.0 if (p == human_port and t % 13 == 0) else 0.0
            gs.players[p] = PlayerState(
                fighter_id=24, entry_id=p, motion_kind=1000 + (t % 5),
                x=float((t % 40) - 20), y=0.0, vx=0.5, vy=0.0,
                percent=float(t * 0.3), shield_hp=50.0, status_id=4, status_frame=t % 20,
                motion_frame=float(t % 20), stocks=3, jumps_left=2, facing=1, on_ground=1,
                ctrl=ControllerState(stick_x=float(np.sin(t * 0.2)), stick_y=0.0, cstick_x=cx, cstick_y=0.0, buttons=btn),
            )
        states.append(gs)
    if include_results:
        res = GameState(frame=t_len, match_state=MatchState.RESULTS, stage_id=3, match_id=3, worker_id=50, num_ports=2, winner_port=human_port)
        states.append(res)
    return states


class HumanRecordTestSuite(unittest.TestCase):
    def test_record_and_finetune_with_cstick(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rec_dir = tmp / "human_replays"
            # Partial match (closed mid-game, no RESULTS / winner_port=-1) must be skipped.
            skipped = _save_human_replay(
                _make_human_match(t_len=320, human_port=1, include_results=False),
                record_dir=rec_dir,
                agent_port=0,
                checkpoint_path="checkpoints/rl_league_best.pt",
                stock=3,
                time_minutes=7,
                elapsed_wall_sec=10.0,
                is_human=True,
            )
            self.assertIsNone(skipped)
            saved = _save_human_replay(
                _make_human_match(t_len=320, human_port=1, include_results=True),
                record_dir=rec_dir,
                agent_port=0,
                checkpoint_path="checkpoints/rl_league_best.pt",
                stock=3,
                time_minutes=7,
                elapsed_wall_sec=10.0,
                is_human=True,
            )
            self.assertIsNotNone(saved)
            ep = load_raw_episode(saved)
            self.assertTrue(validate_raw_episode(ep, min_frames=120, allowed_stage_ids={0, 3}))
            meta = get_meta(ep)
            self.assertEqual(meta["source"], "human_vs_ai")
            self.assertEqual(meta["human_port"], 1)
            self.assertEqual(meta["ai_port"], 0)
            self.assertEqual(meta["target_port"], 1)
            # Confirm human C-stick input was preserved faithfully
            self.assertGreater(float(np.abs(ep["stick_f16"][:, 1, 2]).sum()), 0.0)

            art = fit_from_raw_dir(rec_dir, target_fighter="ganon", k_half=16, seed=42)
            clusters_path = save_clusters(art, tmp / "clusters.json")
            spec = EncodingSpec(art)
            shard_meta = build_human_shard(rec_dir, tmp / "human.pt", spec, target_fighter="ganon", repeat=2)
            self.assertEqual(shard_meta["num_trajectories"], 2)

            init_model = UltimateBCModel(spec.to_model_config(), hidden_dim=32, num_layers=1)
            init_ckpt = save_bc_checkpoint(tmp / "init.pt", init_model, art)
            out_ckpt = tmp / "ft.pt"
            args = build_parser().parse_args([
                "--human-dir", str(rec_dir),
                "--human-shard-out", str(tmp / "human_shard.pt"),
                "--mix-cpu-shards", "0",
                "--human-repeat", "2",
                "--clusters", str(clusters_path),
                "--init-ckpt", str(init_ckpt),
                "--val-dir", str(tmp / "no_val"),
                "--out", str(out_ckpt),
                "--epochs", "2",
                "--batch-size", "2",
                "--seq-len", "64",
                "--burn-in-frames", "4",
                "--kl-coef", "0.05",
                "--device", "cpu",
            ])
            finetune(args)
            self.assertTrue(out_ckpt.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

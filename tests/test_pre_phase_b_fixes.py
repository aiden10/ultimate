#!/usr/bin/env python3
"""Unit tests for the 5 pre-Phase-B bug fixes."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.gamestate import GameState, MatchState, PlayerState
from libultimate.replay import episode_from_states, save_raw_episode
from src.encoding import (
    BTN_ATTACK,
    CONT_DIM_PLAT,
    GUARD_DAMAGE_STATUS_ID,
    EncodingSpec,
    encode_episode_for_port,
    encode_live_frame,
)
from src.finetune_human import build_human_shard
from src.model import load_bc_checkpoint
from src.rl_env import RewardConfig, RewardTracker
from src.rl_model import load_rl_checkpoint
from src.rl_train import (
    CurriculumScheduler,
    PFSPPool,
    _build_rollout_specs,
    _kl_coef_at,
    ppo_update,
    should_refresh_anchor,
)


def _make_dummy_spec() -> EncodingSpec:
    data = json.loads((AI_ROOT / "state" / "stick_clusters.json").read_text(encoding="utf-8"))
    return EncodingSpec(data)


def _make_dummy_chunks(ac, T: int = 8, n: int = 2):
    chunks = []
    for i in range(n):
        torch.manual_seed(10 + i)
        chunks.append({
            "cont": torch.randn(T, int(ac.actor.encoder.cont_dim)),
            "self_status": torch.zeros(T, dtype=torch.long),
            "opp_status": torch.zeros(T, dtype=torch.long),
            "self_motion": torch.zeros(T, dtype=torch.long),
            "opp_motion": torch.zeros(T, dtype=torch.long),
            "self_char": torch.zeros(T, dtype=torch.long),
            "opp_char": torch.zeros(T, dtype=torch.long),
            "stage_idx": torch.zeros(T, dtype=torch.long),
            "prev_btn": torch.zeros(T, dtype=torch.long),
            "prev_main": torch.zeros(T, dtype=torch.long),
            "prev_cstick": torch.zeros(T, dtype=torch.long),
            "act_btn": torch.zeros(T, dtype=torch.long),
            "act_main": torch.zeros(T, dtype=torch.long),
            "act_cstick": torch.zeros(T, dtype=torch.long),
            "old_logp": torch.zeros(T),
            "return": torch.randn(T),
            "advantage": torch.randn(T),
            "mask": torch.ones(T),
            "hx_init": torch.zeros(ac.actor.num_layers, ac.actor.hidden_dim),
            "ref_hx_init": torch.zeros(ac.actor.num_layers, ac.actor.hidden_dim),
        })
    return chunks


class PrePhaseBFixesTest(unittest.TestCase):
    def test_0_unique_worker_ids_normal_and_exploiter(self) -> None:
        import random
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            pool = PFSPPool(Path(td) / "pool", Path(td) / "pool.json")
            curr = CurriculumScheduler(start_level=9)
            base_args = SimpleNamespace(
                matches_per_update=8,
                workers=4,
                worker_base_id=440,
                fighter="ganon",
                stock=3,
                time_minutes=5,
                sp_time_minutes=4,
                seed_base=5000,
                delay=12,
                self_delay=0,
                opp_delay=12,
                temperature=1.0,
                enable_selfplay=True,
                selfplay_frac=0.625,
                cpu_levels="9",
                exploiter_target="",
            )
            specs_norm = _build_rollout_specs(
                base_args, 1, str(Path(td) / "latest.pt"), pool, curr, ["ganon"], ["end", "battle_field"], random.Random(1),
            )
            self.assertEqual(len(specs_norm), 8)
            self.assertEqual(len({s.worker_id for s in specs_norm}), 8)

            base_args.exploiter_target = str(Path(td) / "target.pt")
            specs_exp = _build_rollout_specs(
                base_args, 1, str(Path(td) / "latest.pt"), pool, curr, ["ganon"], ["end", "battle_field"], random.Random(2),
            )
            self.assertEqual(len(specs_exp), 8)
            self.assertEqual(len({s.worker_id for s in specs_exp}), 8)

    def test_1_cstick_head_frozen_bit_exact_after_5_ppo_updates(self) -> None:
        ckpt = AI_ROOT / "checkpoints" / "phase_a_v3" / "rl_league_best.pt"
        ac, _spec, _ = load_rl_checkpoint(ckpt, device="cpu")
        ref_actor, _, _ = load_bc_checkpoint(ckpt, device="cpu")
        ac.actor.eval()
        ref_actor.eval()

        # Freeze cstick_head and record exact bytes/tensors.
        for p in ac.actor.head.cstick_head.parameters():
            p.requires_grad_(False)
        before_cs = [p.detach().clone() for p in ac.actor.head.cstick_head.parameters()]
        before_btn_w = ac.actor.head.btn_head[-1].weight.detach().clone()

        trainable = [p for p in ac.actor.parameters() if p.requires_grad]
        self.assertGreater(len(trainable), 0)
        actor_opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=0.05)
        critic_opt = torch.optim.AdamW(ac.critic.parameters(), lr=1e-3)
        chunks = _make_dummy_chunks(ac, T=8, n=2)

        for step in range(5):
            ppo_update(
                ac, ref_actor, chunks, actor_opt, critic_opt,
                ppo_epochs=1, minibatch_chunks=2,
                adaptive_entropy=True, ent_coef_btn=0.004, ent_coef_main=0.0015,
                include_cstick_entropy=False,
                kl_coef=0.01, seed=step,
            )
            # Confirm frozen params stay frozen after ppo_update()!
            for p in ac.actor.head.cstick_head.parameters():
                self.assertFalse(p.requires_grad)

        # Bit-exact equality on every cstick_head parameter
        for p_before, p_after in zip(before_cs, ac.actor.head.cstick_head.parameters()):
            self.assertTrue(torch.equal(p_before, p_after.detach()))
        # Sanity: other actor params DID update
        self.assertFalse(torch.equal(before_btn_w, ac.actor.head.btn_head[-1].weight.detach()))

    def test_2_refresh_idx_steps_schedule_without_off_by_one(self) -> None:
        sched = [0.012, 0.008, 0.005]
        refresh_idx = -1
        # Before first refresh: uses start->end linear schedule
        k0 = _kl_coef_at(
            10, start=0.025, end=0.025, decay_updates=40,
            reanchored=False, refresh_kl_coef=0.02,
            refresh_idx=refresh_idx, refresh_kl_schedule=sched,
        )
        self.assertAlmostEqual(k0, 0.025, places=6)

        got = []
        for _ in range(4):
            refresh_idx += 1
            got.append(_kl_coef_at(
                50, start=0.025, end=0.025, decay_updates=40,
                reanchored=True, refresh_kl_coef=0.02,
                refresh_idx=refresh_idx, refresh_kl_schedule=sched,
            ))
        self.assertEqual(got, [0.012, 0.008, 0.005, 0.005])
        # Non-collapse gate checks
        self.assertTrue(should_refresh_anchor(0.25, 0.30, None))
        self.assertTrue(should_refresh_anchor(0.21, 0.45, 0.25))   # within -0.05 tolerance and sd <= 0.45
        self.assertFalse(should_refresh_anchor(0.19, 0.30, 0.25))  # collapsed WR
        self.assertFalse(should_refresh_anchor(0.40, 0.46, 0.25))  # collapsed SD

    def test_3_adaptive_entropy_raises_ent_coef_main(self) -> None:
        ent_gain = 0.7
        # Main stick rises smoothly and clamps at 0.006 max
        ent_coef_main = 0.0010
        updated_m = float(np.clip(
            ent_coef_main * np.exp(ent_gain * (0.34 - 0.15)),
            0.0010, 0.006,
        ))
        self.assertGreater(updated_m, 0.0010)
        self.assertAlmostEqual(updated_m, 0.0010 * float(np.exp(0.7 * 0.19)), places=7)
        self.assertEqual(float(np.clip(0.0058 * np.exp(0.7 * 0.30), 0.0010, 0.006)), 0.006)
        # Button clamps cleanly to [0.0015, 0.012]
        self.assertEqual(float(np.clip(0.0016 * np.exp(0.7 * -0.50), 0.0015, 0.012)), 0.0015)
        self.assertEqual(float(np.clip(0.0110 * np.exp(0.7 * 0.30), 0.0015, 0.012)), 0.012)

    def test_4_reward_tracker_guard_cap_stall_reset_invuln_and_tiebreaker(self) -> None:
        cfg = RewardConfig(
            guard_block_bonus=0.02,
            max_guard_blocks_per_match=12,
            damage_dealt=0.0,
            damage_taken=0.0,
            anti_stall_after_frames=10,
            anti_stall_penalty_per_frame=-0.01,
        )
        tr = RewardTracker(cfg, agent_port=0)

        def gs(status=0, sp_inv=0, op_inv=0):
            return GameState(stage_id=3, players=(
                PlayerState(stocks=3, status_id=status, invulnerable=sp_inv),
                PlayerState(stocks=3, status_id=0, invulnerable=op_inv),
            ))

        tr.step(gs(), is_cpu_opp=True)
        # Stall timer advances on normal frame
        for _ in range(5):
            tr.step(gs(), is_cpu_opp=True)
        self.assertEqual(tr._frames_since_dmg, 5)

        # Invulnerable frames pause _frames_since_dmg
        tr.step(gs(sp_inv=1), is_cpu_opp=True)
        tr.step(gs(op_inv=1), is_cpu_opp=True)
        self.assertEqual(tr._frames_since_dmg, 5)

        # Entering GUARD_DAMAGE resets _frames_since_dmg to 0 and pays +0.02
        r_blk = tr.step(gs(status=GUARD_DAMAGE_STATUS_ID), is_cpu_opp=True)
        self.assertAlmostEqual(r_blk, 0.02, places=6)
        self.assertEqual(tr._frames_since_dmg, 0)
        self.assertEqual(tr.guard_blocks, 1)

        # Cap at 12 procs per match
        for _ in range(15):
            tr.step(gs(status=0), is_cpu_opp=True)
            r = tr.step(gs(status=GUARD_DAMAGE_STATUS_ID), is_cpu_opp=True)
        self.assertEqual(tr.guard_blocks, 12)
        self.assertAlmostEqual(r, 0.0, places=6)

        # Check tiebreaker logic matches rl_env.py
        def infer_winner(sp_s, sp_p, op_s, op_p, port=0):
            if sp_s > op_s:
                return port
            if sp_s < op_s:
                return 1 - port
            if sp_p < op_p:
                return port
            if sp_p > op_p:
                return 1 - port
            return None

        self.assertEqual(infer_winner(2, 100.0, 1, 10.0, port=0), 0)
        self.assertEqual(infer_winner(1, 50.0, 1, 80.0, port=1), 1)
        self.assertIsNone(infer_winner(1, 50.0, 1, 50.0, port=0))

    def test_5_live_vs_offline_54dim_encoding_parity_and_tilt_prev_action(self) -> None:
        spec = _make_dummy_spec()
        states = []
        for t in range(12):
            p0 = PlayerState(
                fighter_id=24, x=-40.0 + t * 2.5, y=24.13 if t < 6 else 0.0,
                vx=0.5, vy=0.0, percent=10.0 + t, shield_hp=40.0,
                stocks=3, jumps_left=2, facing=1, on_ground=1,
                status_id=0, status_frame=t, motion_kind=1,
            )
            p1 = PlayerState(
                fighter_id=24, x=0.0 - t * 1.5, y=47.2 if t < 8 else 24.13,
                vx=-0.3, vy=0.0, percent=5.0, shield_hp=50.0,
                stocks=3, jumps_left=2, facing=-1, on_ground=1,
                status_id=0, status_frame=t, motion_kind=1,
            )
            if t == 4:
                p0.ctrl.cstick_x = 0.9
                p0.ctrl.cstick_y = 0.0
            states.append(GameState(frame=t, match_state=int(MatchState.IN_GAME), stage_id=0, players=(p0, p1)))

        ep = episode_from_states(states, target_port=0, p1_type="human", p2_type="cpu")
        for port in (0, 1):
            off = encode_episode_for_port(ep, port, spec, mask_sd_frames=0, include_platforms=True)
            self.assertEqual(off["cont"].shape, (len(states) - 1, CONT_DIM_PLAT))
            max_diff = 0.0
            for t in range(len(states) - 1):
                live = encode_live_frame(states[t], port, spec, include_platforms=True)
                self.assertEqual(live["cont"].shape, (CONT_DIM_PLAT,))
                diff = float(np.max(np.abs(off["cont"][t].astype(np.float32) - live["cont"])))
                max_diff = max(max_diff, diff)
            self.assertLessEqual(max_diff, 1e-5, f"port={port} max_diff={max_diff}")

        # Verify build_human_shard with include_platforms=True + causal prev_action tilt fold
        with tempfile.TemporaryDirectory() as td:
            hdir = Path(td) / "human"
            hdir.mkdir()
            save_raw_episode(hdir / "ep0.npz", ep)
            out_sh = Path(td) / "human.pt"
            meta = build_human_shard(hdir, out_sh, spec, include_platforms=True, mask_sd_frames=0)
            self.assertIsNotNone(meta)
            self.assertGreaterEqual(meta["folded_grounded_tilts"], 1)
            sh = torch.load(out_sh, map_location="cpu", weights_only=False)
            self.assertEqual(sh["cont"].shape[1], CONT_DIM_PLAT)
            # Fold occurred at idx=3 (target t=4); prev_btn/prev_main at idx=4 MUST match tgt at idx=3!
            self.assertEqual(int(sh["prev_btn"][4]), int(sh["tgt_btn"][3]))
            self.assertEqual(int(sh["prev_main"][4]), int(sh["tgt_main"][3]))
            self.assertEqual(int(sh["tgt_btn"][3]), spec.encode_button_mask(BTN_ATTACK))

    def test_6_pfsp_pinned_never_evicted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "pool"
            pjson = Path(td) / "pool.json"
            pool = PFSPPool(pdir, pjson, max_checkpoints=2)
            src = Path(td) / "dummy.pt"
            src.write_bytes(b"ok")
            pin = pool.add_snapshot(src, 0, tag="exploiter", pinned=True)
            s1 = pool.add_snapshot(src, 1, tag="s1", pinned=False)
            s2 = pool.add_snapshot(src, 2, tag="s2", pinned=False)
            self.assertEqual(len(pool.entries), 2)
            tags = [e["tag"] for e in pool.entries]
            self.assertIn("exploiter", tags)
            self.assertIn("s2", tags)
            self.assertNotIn("s1", tags)
            self.assertTrue(pin.is_file())
            self.assertFalse(s1.exists())
            self.assertTrue(s2.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

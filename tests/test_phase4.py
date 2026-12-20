#!/usr/bin/env python3
"""Fast single-threaded unit tests for Phase 4 Recurrent PPO League modules."""
from __future__ import annotations

import random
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
from src.encoding import CONT_DIM, ESCAPE_AIR_STATUS_ID, EncodingSpec  # noqa: E402
from src.model import UltimateBCModel, load_bc_checkpoint  # noqa: E402
from src.rl_env import (  # noqa: E402
    RewardConfig,
    RewardTracker,
    _collect_ref_hx_sequence,
    compute_gae_and_chunk,
)
from src.rl_model import (  # noqa: E402
    RunningReturnNorm,
    UltimateActorCritic,
    forward_bc_reference_logits,
    load_rl_checkpoint,
    save_rl_checkpoint,
)
from src.rl_train import CurriculumScheduler, PFSPPool, ppo_update  # noqa: E402


def _tiny_model_cfg() -> dict[str, int]:
    return {
        "cont_dim": CONT_DIM,
        "num_statuses": 16,
        "num_motions": 16,
        "num_fighters": 128,
        "num_stages": 5,
        "num_main_classes": 37,
        "num_cstick_classes": 5,
        "num_button_combos": 9,
    }


def _tiny_spec_data() -> dict:
    centroids = [[0.0, 0.0]] + [[0.0, 0.5], [0.0, 1.0], [0.0, -0.5], [0.0, -1.0]]
    for i in range(16):
        centroids.append([0.5, -0.8 + i * 0.1])
    for i in range(16):
        centroids.append([-0.5, -0.8 + i * 0.1])
    mirror = [0, 1, 2, 3, 4] + [21 + i for i in range(16)] + [5 + i for i in range(16)]
    return {
        "stick_centroids": centroids,
        "stick_mirror_map": mirror,
        "button_combo_bitmasks": [0, 4, 8, 1, 2, 9, 5, 6, 16],
        "button_fallback_lut": [0] * 32,
        "status_vocab": {str(i): i for i in range(1, 16)},
        "motion_vocab": {str(i): i for i in range(1, 16)},
        "meta": {},
    }


def _make_gs(x=0.0, y=0.0, pct=0.0, opp_pct=0.0, stk=3, opp_stk=3, status=0, og=1, stage_id=3) -> GameState:
    gs = GameState(frame=0, match_state=MatchState.IN_GAME, stage_id=stage_id, match_id=1, num_ports=2)
    gs.players[0] = PlayerState(fighter_id=24, x=x, y=y, percent=pct, stocks=stk, status_id=status, on_ground=og)
    gs.players[1] = PlayerState(fighter_id=22, x=20.0, y=0.0, percent=opp_pct, stocks=opp_stk, status_id=0, on_ground=1)
    return gs


class Phase4TestSuite(unittest.TestCase):
    def test_zero_init_value_head_and_exact_kl_zero(self) -> None:
        torch.manual_seed(0)
        actor = UltimateBCModel(_tiny_model_cfg(), hidden_dim=32, num_layers=2, dropout=0.2, span_dropout=0.4)
        ref = UltimateBCModel(_tiny_model_cfg(), hidden_dim=32, num_layers=2, dropout=0.0, span_dropout=0.0)
        ref.load_state_dict(actor.state_dict())
        ac = UltimateActorCritic(actor, use_return_norm=True)
        ac.actor.eval()
        ref.eval()

        obs = {
            "cont": torch.randn((2, 16, CONT_DIM)),
            "self_status": torch.zeros((2, 16), dtype=torch.long),
            "opp_status": torch.zeros((2, 16), dtype=torch.long),
            "self_motion": torch.zeros((2, 16), dtype=torch.long),
            "opp_motion": torch.zeros((2, 16), dtype=torch.long),
            "self_char": torch.full((2, 16), 24, dtype=torch.long),
            "opp_char": torch.full((2, 16), 22, dtype=torch.long),
            "stage_idx": torch.zeros((2, 16), dtype=torch.long),
            "prev_btn": torch.zeros((2, 16), dtype=torch.long),
            "prev_main": torch.zeros((2, 16), dtype=torch.long),
            "prev_cstick": torch.zeros((2, 16), dtype=torch.long),
        }
        ab = torch.zeros((2, 16), dtype=torch.long)
        am = torch.zeros((2, 16), dtype=torch.long)
        acs = torch.zeros((2, 16), dtype=torch.long)
        _, _, val, h_act, _ = ac.evaluate_actions(obs, None, ab, am, acs)
        self.assertTrue(torch.allclose(val, torch.zeros_like(val), atol=1e-7))

        h_ref, _ = forward_bc_reference_logits(ref, obs, None, return_hidden_states=True)
        kl = ac.exact_kl_to_reference(h_act, h_ref, ref)
        self.assertLess(float(kl.abs().max().item()), 1e-6)

        # RunningReturnNorm round-trip
        rn = RunningReturnNorm()
        x = torch.tensor([1.0, 3.0, 5.0, 7.0])
        rn.update(x)
        xn = rn.normalize(x)
        self.assertTrue(torch.allclose(rn.denormalize(xn), x, atol=1e-5))

    def test_reward_shaping_safeguards(self) -> None:
        # Positive recovery_bonus MUST raise ValueError!
        with self.assertRaises(ValueError):
            RewardConfig(recovery_bonus=0.2)

        cfg = RewardConfig(recovery_bonus=0.0)
        tr = RewardTracker(cfg, agent_port=0)
        self.assertEqual(tr.step(_make_gs()), 0.0)

        # Damage dealt/taken
        r_deal = tr.step(_make_gs(opp_pct=10.0))
        self.assertAlmostEqual(r_deal, 10.0 * cfg.damage_dealt, places=6)
        r_take = tr.step(_make_gs(opp_pct=10.0, pct=5.0))
        self.assertAlmostEqual(r_take, 5.0 * cfg.damage_taken, places=6)

        # Onstage air-dodge has ZERO penalty
        r_on_ad = tr.step(_make_gs(x=0.0, y=5.0, pct=5.0, opp_pct=10.0, status=ESCAPE_AIR_STATUS_ID, og=0))
        self.assertAlmostEqual(r_on_ad, 0.0, places=6)
        self.assertEqual(tr.onstage_ad, 1)
        self.assertEqual(tr.offstage_ad, 0)

        # Reset to neutral airborne state, then enter offstage air-dodge -> -0.25 once on entry
        tr.step(_make_gs(x=110.0, y=-10.0, pct=5.0, opp_pct=10.0, status=14, og=0))
        r_off_ad = tr.step(_make_gs(x=110.0, y=-10.0, pct=5.0, opp_pct=10.0, status=ESCAPE_AIR_STATUS_ID, og=0))
        self.assertAlmostEqual(r_off_ad, cfg.offstage_ad_penalty, places=6)
        self.assertEqual(tr.offstage_ad, 1)
        r_off_ad2 = tr.step(_make_gs(x=110.0, y=-10.0, pct=5.0, opp_pct=10.0, status=ESCAPE_AIR_STATUS_ID, og=0))
        self.assertAlmostEqual(r_off_ad2, 0.0, places=6)

        # Low-% bottom-blastzone death even right after taking damage (Melee §11 loophole fix!)
        tr.step(_make_gs(x=110.0, y=-135.0, pct=25.0, opp_pct=10.0, stk=3, status=72, og=0))
        r_sd = tr.step(_make_gs(x=0.0, y=0.0, pct=0.0, opp_pct=10.0, stk=2, status=0, og=1))
        self.assertAlmostEqual(r_sd, cfg.stock_lost + cfg.self_destruct_penalty, places=6)
        self.assertEqual(tr.sds, 1)

        # High-% KO is NOT flagged as SD
        tr.step(_make_gs(x=110.0, y=-135.0, pct=120.0, opp_pct=10.0, stk=2, status=72, og=0))
        r_ko = tr.step(_make_gs(x=0.0, y=0.0, pct=0.0, opp_pct=10.0, stk=1, status=0, og=1))
        self.assertAlmostEqual(r_ko, cfg.stock_lost, places=6)
        self.assertEqual(tr.sds, 1)

    def test_act_step_vs_evaluate_ratio_and_ppo_update(self) -> None:
        torch.manual_seed(7)
        actor = UltimateBCModel(_tiny_model_cfg(), hidden_dim=32, num_layers=2, dropout=0.3, span_dropout=0.5)
        ref = UltimateBCModel(_tiny_model_cfg(), hidden_dim=32, num_layers=2, dropout=0.0, span_dropout=0.0)
        ref.load_state_dict(actor.state_dict())
        ac = UltimateActorCritic(actor, use_return_norm=False)
        ac.actor.eval()
        ref.eval()

        t_len = 40
        hx = ac.init_hidden(1, "cpu")
        ep = {
            "cont": np.random.randn(t_len, CONT_DIM).astype(np.float32),
            "self_status": np.zeros(t_len, dtype=np.int64),
            "opp_status": np.zeros(t_len, dtype=np.int64),
            "self_motion": np.zeros(t_len, dtype=np.int64),
            "opp_motion": np.zeros(t_len, dtype=np.int64),
            "self_char": np.full(t_len, 24, dtype=np.int64),
            "opp_char": np.full(t_len, 22, dtype=np.int64),
            "stage_idx": np.zeros(t_len, dtype=np.int64),
            "prev_btn": np.zeros(t_len, dtype=np.int64),
            "prev_main": np.zeros(t_len, dtype=np.int64),
            "prev_cstick": np.zeros(t_len, dtype=np.int64),
            "act_btn": np.zeros(t_len, dtype=np.int64),
            "act_main": np.zeros(t_len, dtype=np.int64),
            "act_cstick": np.zeros(t_len, dtype=np.int64),
            "logps": np.zeros(t_len, dtype=np.float32),
            "values": np.zeros(t_len, dtype=np.float32),
            "rewards": np.linspace(0.0, 0.1, t_len, dtype=np.float32),
            "dones": np.zeros(t_len, dtype=np.float32),
            "hx_seq": np.zeros((t_len, 2, 32), dtype=np.float32),
        }
        ep["dones"][-1] = 1.0
        for t in range(t_len):
            ep["hx_seq"][t] = hx[:, 0, :].numpy()
            obs = {
                "cont": torch.from_numpy(ep["cont"][t]).view(1, 1, -1),
                "self_status": torch.tensor([[ep["self_status"][t]]]),
                "opp_status": torch.tensor([[ep["opp_status"][t]]]),
                "self_motion": torch.tensor([[ep["self_motion"][t]]]),
                "opp_motion": torch.tensor([[ep["opp_motion"][t]]]),
                "self_char": torch.tensor([[ep["self_char"][t]]]),
                "opp_char": torch.tensor([[ep["opp_char"][t]]]),
                "stage_idx": torch.tensor([[ep["stage_idx"][t]]]),
                "prev_btn": torch.tensor([[ep["prev_btn"][t]]]),
                "prev_main": torch.tensor([[ep["prev_main"][t]]]),
                "prev_cstick": torch.tensor([[ep["prev_cstick"][t]]]),
            }
            b, m, c, lp, v, hx = ac.act_step_rl(obs, hx, temperature=1.0)
            ep["act_btn"][t], ep["act_main"][t], ep["act_cstick"][t] = b, m, c
            ep["logps"][t], ep["values"][t] = lp, v

        ep["ref_hx_seq"] = _collect_ref_hx_sequence(ref, ep, chunk_len=16)
        chunks = compute_gae_and_chunk(ep, chunk_len=16, gamma=0.99, gae_lambda=0.95)
        self.assertEqual(len(chunks), 3)

        actor_opt = torch.optim.AdamW(ac.actor.parameters(), lr=1e-4)
        critic_opt = torch.optim.AdamW(ac.critic.parameters(), lr=1e-3)
        # Accidentally switch actor to train() before calling ppo_update -> must enforce eval()!
        ac.actor.train()
        stats = ppo_update(
            ac, ref, chunks, actor_opt, critic_opt,
            ppo_epochs=2, minibatch_chunks=2, kl_coef=0.04, check_ratio_parity=True,
        )
        self.assertFalse(ac.actor.training)
        self.assertLess(stats["max_logp_diff"], 1e-5)
        self.assertLess(stats["bc_kl_init"], 1e-5)
        self.assertTrue(np.isfinite(stats["pg_loss"]))
        self.assertTrue(np.isfinite(stats["vf_loss"]))

    def test_checkpoint_compat_pfsp_and_curriculum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec_data = _tiny_spec_data()
            actor = UltimateBCModel(_tiny_model_cfg(), hidden_dim=32, num_layers=1)
            ac = UltimateActorCritic(actor, use_return_norm=True)
            ckpt = save_rl_checkpoint(tmp / "rl.pt", ac, spec_data, update=5, total_frames=1000)

            # Must load cleanly in BOTH load_rl_checkpoint AND eval_live's load_bc_checkpoint!
            ac2, spec2, raw = load_rl_checkpoint(ckpt)
            self.assertEqual(raw["update"], 5)
            self.assertEqual(spec2.num_main_classes, 37)
            self.assertFalse(ac2.actor.training)
            bc_actor, bc_spec, _ = load_bc_checkpoint(ckpt)
            self.assertEqual(bc_spec.num_button_combos, 9)
            self.assertEqual(bc_actor.hidden_dim, 32)

            # PFSPPool
            pool = PFSPPool(tmp / "pool", tmp / "pool.json", max_checkpoints=2, latest_prob=0.0)
            s1 = pool.add_snapshot(ckpt, 1)
            s2 = pool.add_snapshot(ckpt, 2)
            pool.record(str(s1.resolve()), False)
            pool.record(str(s2.resolve()), True)
            sampled = pool.sample(str(ckpt.resolve()), random.Random(0))
            self.assertIn(Path(sampled).name, {s1.name, s2.name})
            pool.add_snapshot(ckpt, 3)
            self.assertEqual(len(pool.entries), 2)

            # CurriculumScheduler promotion & Lv.9 saturation rebalancing
            curr = CurriculumScheduler(start_level=5, window=6, promote_wr=0.65, promote_sd=1.0, saturate_wr=0.95)
            for _ in range(6):
                curr.record_cpu(True, 0)
            prom, _ = curr.step_update()
            self.assertTrue(prom)
            self.assertEqual(curr.cpu_level, 7)
            for _ in range(6):
                curr.record_cpu(True, 0)
            curr.step_update()
            self.assertEqual(curr.cpu_level, 9)
            for _ in range(6):
                curr.record_cpu(True, 0)
            _, sat = curr.step_update()
            self.assertTrue(sat)
            self.assertGreaterEqual(curr.selfplay_fraction(0.25), 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)

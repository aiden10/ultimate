"""Unit tests for Phase C3 upgrades: whiff-smash escalation, ledge ent_btn boost, gae_lambda, patient_bot."""
from __future__ import annotations

import copy
import sys
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import numpy as np
import torch

AI_ROOT = __file__.rsplit("tests", 1)[0]
from pathlib import Path
AI_ROOT_P = Path(__file__).resolve().parent.parent
if str(AI_ROOT_P) not in sys.path:
    sys.path.insert(0, str(AI_ROOT_P))

from src.encoding import BTN_ATTACK, BTN_GRAB, BTN_GUARD, BTN_JUMP, BTN_SPECIAL  # noqa: E402
from src.model import UltimateBCModel  # noqa: E402
from src.patient_bot import PatientBot  # noqa: E402
from src.rl_env import RewardConfig, RewardTracker, compute_gae_and_chunk  # noqa: E402
from src.rl_model import UltimateActorCritic  # noqa: E402
from src.rl_train import CurriculumScheduler, PFSPPool, _build_rollout_specs, build_parser, ppo_update  # noqa: E402


def _make_player(
    *,
    x: float = 0.0,
    y: float = 0.0,
    vx: float = 0.0,
    vy: float = 0.0,
    percent: float = 0.0,
    stocks: int = 3,
    shield_hp: float = 50.0,
    status_id: int = 0,
    on_ground: bool = True,
    jumps_left: int = 2,
    invulnerable: bool = False,
    facing: int = 1,
    buttons: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        x=x, y=y, vx=vx, vy=vy,
        percent=percent, stocks=stocks, shield_hp=shield_hp,
        status_id=status_id, on_ground=on_ground, jumps_left=jumps_left,
        invulnerable=invulnerable, facing=facing,
        ctrl=SimpleNamespace(buttons=buttons),
    )


def _make_state(sp: SimpleNamespace, op: SimpleNamespace, stage_id: int = 3) -> SimpleNamespace:
    return SimpleNamespace(stage_id=stage_id, players=(sp, op))


def _make_tiny_ac(cont_dim: int = 54) -> UltimateActorCritic:
    cfg = {
        "cont_dim": cont_dim,
        "num_statuses": 16,
        "num_motions": 16,
        "num_fighters": 8,
        "num_stages": 5,
        "num_main_classes": 9,
        "num_cstick_classes": 5,
        "num_button_combos": 5,
    }
    actor = UltimateBCModel(cfg, hidden_dim=32, num_layers=1, dropout=0.0, span_dropout=0.0, input_noise_std=0.0)
    ac = UltimateActorCritic(actor)
    ac.actor.eval()
    return ac


def _make_chunk(L: int = 8, cont_dim: int = 54, ledge_indices=()) -> dict:
    cont = torch.zeros((L, cont_dim), dtype=torch.float32)
    ssid = torch.zeros((L,), dtype=torch.long)
    for i in ledge_indices:
        ssid[i] = 118
    return {
        "cont": cont,
        "self_status": torch.zeros((L,), dtype=torch.long),
        "self_status_id": ssid,
        "opp_status": torch.zeros((L,), dtype=torch.long),
        "self_motion": torch.zeros((L,), dtype=torch.long),
        "opp_motion": torch.zeros((L,), dtype=torch.long),
        "self_char": torch.zeros((L,), dtype=torch.long),
        "opp_char": torch.zeros((L,), dtype=torch.long),
        "stage_idx": torch.zeros((L,), dtype=torch.long),
        "prev_btn": torch.zeros((L,), dtype=torch.long),
        "prev_main": torch.zeros((L,), dtype=torch.long),
        "prev_cstick": torch.zeros((L,), dtype=torch.long),
        "act_btn": torch.zeros((L,), dtype=torch.long),
        "act_main": torch.zeros((L,), dtype=torch.long),
        "act_cstick": torch.zeros((L,), dtype=torch.long),
        "old_logp": torch.zeros((L,), dtype=torch.float32),
        "advantage": torch.zeros((L,), dtype=torch.float32),
        "return": torch.zeros((L,), dtype=torch.float32),
        "mask": torch.ones((L,), dtype=torch.float32),
        "hx_init": torch.zeros((1, 32), dtype=torch.float32),
        "ref_hx_init": torch.zeros((1, 32), dtype=torch.float32),
    }


class TestWhiffSmashEscalation(unittest.TestCase):
    def _cfg(self) -> RewardConfig:
        return RewardConfig(
            whiff_smash_penalty=-0.03,
            whiff_smash_penalty_2=-0.10,
            whiff_smash_penalty_cap=-0.20,
            whiff_smash_window=150,
            anti_stall_penalty_per_frame=0.0,
        )

    def _run_smash(self, tracker: RewardTracker, *, opp_pct: float = 0.0, opp_pct_start: Optional[float] = None, opp_shd: float = 50.0, opp_shd_start: Optional[float] = None, opp_stk: int = 3) -> float:
        p0 = opp_pct if opp_pct_start is None else opp_pct_start
        s0 = opp_shd if opp_shd_start is None else opp_shd_start
        r_total = 0.0
        r_total += tracker.step(_make_state(_make_player(status_id=45), _make_player(percent=p0, shield_hp=s0, stocks=3)))
        r_total += tracker.step(_make_state(_make_player(status_id=47), _make_player(percent=opp_pct, shield_hp=opp_shd, stocks=opp_stk)))
        r_total += tracker.step(_make_state(_make_player(status_id=0), _make_player(percent=opp_pct, shield_hp=opp_shd, stocks=opp_stk)))
        return r_total

    def test_escalating_whiffs_and_hit_reset(self):
        tr = RewardTracker(self._cfg(), agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player()))

        # 3 consecutive whiffs -> -0.03, -0.10, -0.20
        r1 = self._run_smash(tr)
        r2 = self._run_smash(tr)
        r3 = self._run_smash(tr)
        r4 = self._run_smash(tr)
        self.assertAlmostEqual(r1, -0.03, places=5)
        self.assertAlmostEqual(r2, -0.10, places=5)
        self.assertAlmostEqual(r3, -0.20, places=5)
        self.assertAlmostEqual(r4, -0.20, places=5)
        self.assertEqual(tr.whiff_smash_count, 4)
        self.assertEqual(tr.max_whiff_streak, 4)

        # Hit on opponent (>0.5 dmg) resets streak
        self._run_smash(tr, opp_pct_start=0.0, opp_pct=15.0)
        # Next whiff starts back at -0.03
        r_after_hit = self._run_smash(tr, opp_pct=15.0)
        self.assertAlmostEqual(r_after_hit, -0.03, places=5)

    def test_shield_drop_resets_streak(self):
        tr = RewardTracker(self._cfg(), agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player()))
        self.assertAlmostEqual(self._run_smash(tr), -0.03, places=5)
        # Passive shield decay (~0.15/frame across 15 frames = 2.25 total) must NOT reset streak!
        shd = 50.0
        r_decay = 0.0
        for _ in range(15):
            shd -= 0.15
            r_decay += tr.step(_make_state(_make_player(status_id=45), _make_player(shield_hp=shd)))
        r_decay += tr.step(_make_state(_make_player(status_id=0), _make_player(shield_hp=shd)))
        self.assertAlmostEqual(r_decay, -0.10, places=5)

        # Single-frame shield drop > 1.5 resets streak
        self._run_smash(tr, opp_shd_start=shd, opp_shd=shd - 2.0)
        self.assertAlmostEqual(self._run_smash(tr, opp_shd=shd - 2.0), -0.03, places=5)

        # GUARD_DAMAGE (status 30) resets streak even without big shield drop
        tr.step(_make_state(_make_player(status_id=45), _make_player(shield_hp=40.0)))
        tr.step(_make_state(_make_player(status_id=47), _make_player(shield_hp=40.0, status_id=30)))
        tr.step(_make_state(_make_player(status_id=0), _make_player(shield_hp=40.0, status_id=30)))
        self.assertAlmostEqual(self._run_smash(tr, opp_shd=40.0), -0.03, places=5)

    def test_window_expiry_resets_streak(self):
        tr = RewardTracker(self._cfg(), agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player()))
        self.assertAlmostEqual(self._run_smash(tr), -0.03, places=5)
        for _ in range(160):
            tr.step(_make_state(_make_player(status_id=0), _make_player()))
        self.assertAlmostEqual(self._run_smash(tr), -0.03, places=5)

    def test_zero_whiff_disables_all_tiers(self):
        cfg = RewardConfig(whiff_smash_penalty=0.0, whiff_smash_penalty_2=-0.10, whiff_smash_penalty_cap=-0.20, anti_stall_penalty_per_frame=0.0)
        tr = RewardTracker(cfg, agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player()))
        self.assertAlmostEqual(self._run_smash(tr), 0.0, places=6)
        self.assertAlmostEqual(self._run_smash(tr), 0.0, places=6)
        self.assertEqual(tr.whiff_smash_count, 2)

    def test_cliff_attack_pct_tracking(self):
        tr = RewardTracker(RewardConfig(), agent_port=0)
        tr.step(_make_state(_make_player(status_id=118), _make_player()))
        tr.step(_make_state(_make_player(status_id=120), _make_player()))  # attack
        tr.step(_make_state(_make_player(status_id=118), _make_player()))
        tr.step(_make_state(_make_player(status_id=121), _make_player()))  # roll
        s = tr.summary(True, _make_state(_make_player(), _make_player()))
        self.assertEqual(s["cliff_wait_exits"], 2)
        self.assertEqual(s["cliff_attack_exits"], 1)
        self.assertAlmostEqual(s["cliff_attack_pct"], 50.0, places=2)


class TestLedgeEntropyAndGAE(unittest.TestCase):
    def test_ledge_ent_btn_mult_4x_keeps_ent_main_1x(self):
        torch.manual_seed(0)
        ac = _make_tiny_ac()
        ref = copy.deepcopy(ac.actor)
        chunk = _make_chunk(L=8, ledge_indices=(0, 1))
        batch = {k: v.unsqueeze(0) for k, v in chunk.items() if k not in ("hx_init", "ref_hx_init")}
        with torch.no_grad():
            lp, _, _, _, _, ent_b_all, ent_m_all = ac.evaluate_actions(
                batch, chunk["hx_init"].unsqueeze(1),
                batch["act_btn"], batch["act_main"], batch["act_cstick"],
                return_split_entropy=True,
            )
            chunk["old_logp"] = lp.squeeze(0).clone()

        # Expected weighted ent_btn with 4x on frames 0,1 and 1x on frames 2..7
        w_btn = torch.tensor([4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        expected_btn = float(((ent_b_all.squeeze(0) * w_btn).sum() / w_btn.sum()).item())
        expected_main = float(ent_m_all.squeeze(0).mean().item())

        a_opt = torch.optim.AdamW(ac.actor.parameters(), lr=0.0)
        c_opt = torch.optim.AdamW(ac.critic.parameters(), lr=0.0)
        m = ppo_update(
            ac, ref, [chunk], a_opt, c_opt,
            ppo_epochs=1, minibatch_chunks=1,
            adaptive_entropy=True, ent_coef_btn=0.01, ent_coef_main=0.01,
            ledge_ent_btn_mult=4.0, kl_coef=0.0,
        )
        self.assertAlmostEqual(m["ent_btn"], expected_btn, places=5)
        self.assertAlmostEqual(m["ent_main"], expected_main, places=5)

    def test_gae_lambda_cli_and_effect(self):
        args = build_parser().parse_args(["--gae-lambda", "0.97", "--patient-frac", "0.125", "--ledge-ent-btn-mult", "4.0"])
        self.assertAlmostEqual(args.gae_lambda, 0.97)
        self.assertAlmostEqual(args.patient_frac, 0.125)
        self.assertAlmostEqual(args.ledge_ent_btn_mult, 4.0)

        T = 16
        ep = {
            "cont": np.zeros((T, 54), dtype=np.float32),
            "self_status": np.zeros((T,), dtype=np.int64),
            "self_status_id": np.full((T,), 118, dtype=np.int64),
            "opp_status": np.zeros((T,), dtype=np.int64),
            "self_motion": np.zeros((T,), dtype=np.int64),
            "opp_motion": np.zeros((T,), dtype=np.int64),
            "self_char": np.zeros((T,), dtype=np.int64),
            "opp_char": np.zeros((T,), dtype=np.int64),
            "stage_idx": np.zeros((T,), dtype=np.int64),
            "prev_btn": np.zeros((T,), dtype=np.int64),
            "prev_main": np.zeros((T,), dtype=np.int64),
            "prev_cstick": np.zeros((T,), dtype=np.int64),
            "act_btn": np.zeros((T,), dtype=np.int64),
            "act_main": np.zeros((T,), dtype=np.int64),
            "act_cstick": np.zeros((T,), dtype=np.int64),
            "logps": np.zeros((T,), dtype=np.float32),
            "values": np.zeros((T,), dtype=np.float32),
            "rewards": np.array([0.0] * (T - 1) + [1.0], dtype=np.float32),
            "dones": np.array([0.0] * (T - 1) + [1.0], dtype=np.float32),
            "hx_seq": np.zeros((T, 1, 32), dtype=np.float32),
            "ref_hx_seq": np.zeros((T, 1, 32), dtype=np.float32),
        }
        c95 = compute_gae_and_chunk(ep, chunk_len=16, gae_lambda=0.95)[0]
        c97 = compute_gae_and_chunk(ep, chunk_len=16, gae_lambda=0.97)[0]
        self.assertGreater(float(c97["advantage"][0]), float(c95["advantage"][0]))
        self.assertTrue(torch.all(c97["self_status_id"] == 118))


class TestPatientBotAndSlots(unittest.TestCase):
    def test_patient_bot_behaviors(self):
        bot = PatientBot(seed=7)
        # Mid-range spacing: |dx| = 70 -> wait (0, 0, 0)
        act_wait = bot.step(_make_state(_make_player(x=-35.0), _make_player(x=35.0)), self_port=0)
        self.assertEqual(act_wait.buttons, 0)
        self.assertAlmostEqual(act_wait.stick_x, 0.0)

        # Too close + dashing -> shield
        act_grd = bot.step(_make_state(_make_player(x=0.0), _make_player(x=20.0, status_id=3)), self_port=0)
        self.assertTrue(act_grd.buttons & BTN_GUARD)

        # Cliff attack nearby -> shield
        bot.reset(7)
        act_ca = bot.step(_make_state(_make_player(x=50.0), _make_player(x=85.0, status_id=120)), self_port=0)
        self.assertTrue(act_ca.buttons & BTN_GUARD)

        # Smash endlag within 75 -> initiates punish (attack/special/grab/dash-in)
        bot.reset(7)
        act_pun = bot.step(_make_state(_make_player(x=0.0), _make_player(x=55.0, status_id=47)), self_port=0)
        self.assertTrue((act_pun.buttons & (BTN_ATTACK | BTN_SPECIAL | BTN_GRAB)) or abs(act_pun.stick_x) > 0.5)

        # Offstage recovery: uses jump or up-B toward stage
        bot.reset(7)
        act_rec = bot.step(_make_state(_make_player(x=-120.0, y=-40.0, vy=-1.0, on_ground=False, jumps_left=1), _make_player(x=0.0)), self_port=0)
        self.assertTrue((act_rec.buttons & (BTN_JUMP | BTN_SPECIAL)) != 0)
        self.assertGreater(act_rec.stick_x, 0.0)

    def test_rollout_specs_4_3_1_split(self):
        args = build_parser().parse_args([
            "--matches-per-update", "8",
            "--enable-selfplay", "--selfplay-frac", "0.50",
            "--patient-frac", "0.125",
            "--cpu-levels", "9",
        ])
        pool = mock.Mock()
        pool.entries = [{"path": "dummy.pt"}]
        pool.sample.return_value = "dummy.pt"
        curr = CurriculumScheduler(start_level=9)
        specs = _build_rollout_specs(args, 1, "latest.pt", pool, curr, ["ganon"], ["end"], __import__("random").Random(0))
        counts = {}
        for s in specs:
            counts[s.opponent_type] = counts.get(s.opponent_type, 0) + 1
        self.assertEqual(counts, {"selfplay": 4, "cpu": 3, "patient": 1})


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Phase C4 upgrades: escalating CLIFF_ATTACK, ledge exit telemetry, patient_bot v2, ledge-weighted HFT."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from src.constants import get_stage_bounds  # noqa: E402
from src.encoding import (  # noqa: E402
    BTN_ATTACK,
    BTN_GRAB,
    BTN_GUARD,
    BTN_JUMP,
    BTN_SPECIAL,
    DEFAULT_CLUSTERS_PATH,
    EncodingSpec,
)
from src.eval_live import _compute_match_stats  # noqa: E402
from src.finetune_human import build_parser as hft_parser, finetune  # noqa: E402
from src.model import UltimateBCModel, save_bc_checkpoint  # noqa: E402
from src.patient_bot import PatientBot  # noqa: E402
from src.rl_env import RewardConfig, RewardTracker  # noqa: E402
from src.rl_train import CurriculumScheduler, _build_rollout_specs, build_parser  # noqa: E402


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


def _make_state(sp: SimpleNamespace, op: SimpleNamespace, stage_id: int = 3, match_state: int = 2, winner_port: int = -1) -> SimpleNamespace:
    return SimpleNamespace(stage_id=stage_id, match_state=match_state, winner_port=winner_port, players=(sp, op))


class TestCliffAttackEscalationAndTelemetry(unittest.TestCase):
    def _cfg(self) -> RewardConfig:
        return RewardConfig(
            cliff_atk_penalty=-0.05,
            cliff_atk_penalty_2=-0.20,
            cliff_atk_penalty_cap=-0.40,
            anti_stall_penalty_per_frame=0.0,
        )

    def _cliff_exit(self, tr: RewardTracker, exit_sid: int) -> float:
        r = tr.step(_make_state(_make_player(status_id=118), _make_player()))
        r += tr.step(_make_state(_make_player(status_id=exit_sid), _make_player()))
        return r

    def test_escalating_cliff_attack_and_safe_resets(self):
        tr = RewardTracker(self._cfg(), agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player()))

        # 4 consecutive CLIFF_ATTACK (120): -0.05, -0.20, -0.40, -0.40
        self.assertAlmostEqual(self._cliff_exit(tr, 120), -0.05, places=5)
        self.assertAlmostEqual(self._cliff_exit(tr, 120), -0.20, places=5)
        self.assertAlmostEqual(self._cliff_exit(tr, 120), -0.40, places=5)
        self.assertAlmostEqual(self._cliff_exit(tr, 120), -0.40, places=5)

        # Safe onstage exit resets streak for each of 119 / 121 / 122 / 123
        for safe_sid in (119, 121, 122, 123):
            self.assertAlmostEqual(self._cliff_exit(tr, safe_sid), 0.0, places=5)
            self.assertAlmostEqual(self._cliff_exit(tr, 120), -0.05, places=5)

        # Ledge drop (14) must NOT reset streak
        self.assertAlmostEqual(self._cliff_exit(tr, 14), 0.0, places=5)
        self.assertAlmostEqual(self._cliff_exit(tr, 120), -0.20, places=5)

        s = tr.summary(True, _make_state(_make_player(), _make_player()))
        self.assertEqual(s["cliff_wait_exits"], 14)
        self.assertEqual(s["cliff_attack_exits"], 9)
        self.assertEqual(s["cliff_climb_exits"], 1)
        self.assertEqual(s["cliff_roll_exits"], 1)
        self.assertEqual(s["cliff_jump_exits"], 2)
        self.assertEqual(s["cliff_drop_exits"], 1)
        self.assertAlmostEqual(
            s["cliff_climb_pct"] + s["cliff_attack_pct"] + s["cliff_roll_pct"] + s["cliff_jump_pct"] + s["cliff_drop_pct"],
            100.0,
            delta=0.1,
        )

    def test_cliff_attack_zero_disables_all_tiers(self):
        cfg = RewardConfig(cliff_atk_penalty=0.0, cliff_atk_penalty_2=-0.20, cliff_atk_penalty_cap=-0.40, anti_stall_penalty_per_frame=0.0)
        tr = RewardTracker(cfg, agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player()))
        self.assertAlmostEqual(self._cliff_exit(tr, 120), 0.0, places=6)
        self.assertAlmostEqual(self._cliff_exit(tr, 120), 0.0, places=6)
        self.assertEqual(tr.cliff_attack_exits, 2)

    def test_eval_live_full_cliff_exits_telemetry(self):
        states = []
        seq = [118, 119, 118, 120, 118, 121, 118, 122, 118, 123, 118, 14, 0]
        for sid in seq:
            states.append(_make_state(_make_player(status_id=sid), _make_player(), match_state=2))
        states.append(_make_state(_make_player(), _make_player(), match_state=3, winner_port=0))
        st = _compute_match_stats(states, agent_port=0)
        self.assertEqual(st["cliff_wait_exits"], 6.0)
        self.assertEqual(st["cliff_climb_exits"], 1.0)
        self.assertEqual(st["cliff_attack_exits"], 1.0)
        self.assertEqual(st["cliff_roll_exits"], 1.0)
        self.assertEqual(st["cliff_jump_exits"], 2.0)
        self.assertEqual(st["cliff_drop_exits"], 1.0)
        self.assertAlmostEqual(st["cliff_jump_pct"], 100.0 * 2 / 6, places=2)


class TestRolloutSplitAndPatientBotV2(unittest.TestCase):
    def test_rollout_specs_4_2_2_split(self):
        args = build_parser().parse_args([
            "--matches-per-update", "8",
            "--enable-selfplay", "--selfplay-frac", "0.50",
            "--patient-frac", "0.25",
            "--cpu-levels", "9",
        ])
        pool = mock.Mock()
        pool.entries = [{"path": "dummy.pt"}]
        pool.sample.return_value = "dummy.pt"
        curr = CurriculumScheduler(start_level=9)
        specs = _build_rollout_specs(args, 1, "latest.pt", pool, curr, ["ganon"], ["battle_field", "end"], __import__("random").Random(0))
        counts = {}
        for s in specs:
            counts[s.opponent_type] = counts.get(s.opponent_type, 0) + 1
        self.assertEqual(counts, {"selfplay": 4, "patient": 2, "cpu": 2})

    def test_patient_bot_v2_behaviors(self):
        edge_x = float(get_stage_bounds(3)["edge_x"])
        bot = PatientBot(seed=42)

        # 1. Flame Choke (477) & Dark Dive (478) recovery preserve drift inward.
        for rec_sid in (477, 478):
            bot.reset(42)
            act = bot.step(_make_state(_make_player(x=-(edge_x + 25), y=-30, on_ground=False, status_id=rec_sid), _make_player()), self_port=0)
            self.assertEqual(act.buttons, 0)
            self.assertGreater(act.stick_x, 0.0)

        # 2. Active ledge-trap: moves to ~22-34 inside edge and holds shield on CLIFF_ATTACK (120).
        bot.reset(42)
        trap_x = edge_x - 28.0
        act_move = bot.step(_make_state(_make_player(x=0.0), _make_player(x=edge_x + 2.0, status_id=118, on_ground=False)), self_port=0)
        self.assertGreater(act_move.stick_x, 0.0)

        act_shd = bot.step(_make_state(_make_player(x=trap_x, facing=1), _make_player(x=edge_x + 2.0, status_id=120, on_ground=False)), self_port=0)
        self.assertTrue(act_shd.buttons & BTN_GUARD)

        # Immediate punish on exiting CLIFF_ATTACK (120) -> attack/grab/dash-in
        act_pun_ca = bot.step(_make_state(_make_player(x=trap_x, facing=1), _make_player(x=edge_x - 10.0, status_id=0, on_ground=True)), self_port=0)
        self.assertTrue((act_pun_ca.buttons & (BTN_ATTACK | BTN_GRAB | BTN_SPECIAL)) or abs(act_pun_ca.stick_x) > 0.5)

        # 3. Pre-emptive short-hop Dair triggers when opponent hangs in CLIFF_WAIT > 12 frames in sh_dair mode.
        bot.reset(42)
        saw_jump = False
        saw_dair = False
        jump_age = -1
        for _ in range(120):
            on_g = not (jump_age >= 3 and jump_age <= 14)
            a = bot.step(_make_state(_make_player(x=trap_x, facing=1, on_ground=on_g), _make_player(x=edge_x + 2.0, status_id=118, on_ground=False)), self_port=0)
            if a.buttons & BTN_JUMP:
                saw_jump = True
                jump_age = 0
            elif jump_age >= 0:
                jump_age += 1
            if (a.buttons & BTN_ATTACK) and a.stick_y < -0.5:
                saw_dair = True
                break
        self.assertTrue(saw_jump and saw_dair, f"Expected sh_dair sequence (saw_jump={saw_jump}, saw_dair={saw_dair})")

        # 4. Startup-triggered smash punish on ALL smash statuses 45..53 within |dx| < 85.
        for sm_sid in (45, 46, 47, 48, 49, 50, 51, 52, 53):
            bot.reset(42)
            a = bot.step(_make_state(_make_player(x=0.0), _make_player(x=80.0, status_id=sm_sid)), self_port=0)
            self.assertTrue((a.buttons & (BTN_ATTACK | BTN_SPECIAL | BTN_GRAB)) or abs(a.stick_x) > 0.5, f"sid={sm_sid} failed to punish")

        # 5. Standing-still bait mode holds neutral stick/buttons at |dx| ~ 55..85.
        bot.reset(42)
        for _ in range(30):
            a = bot.step(_make_state(_make_player(x=-35.0), _make_player(x=35.0, status_id=0)), self_port=0)
            self.assertEqual(a.buttons, 0)
            self.assertAlmostEqual(a.stick_x, 0.0)


class TestFinetuneHumanLedgeWeighting(unittest.TestCase):
    def test_ledge_loss_weight_and_no_kl_use_status_vocab_idx(self):
        spec_data = json.loads(Path(DEFAULT_CLUSTERS_PATH).read_text(encoding="utf-8"))
        spec = EncodingSpec(spec_data)
        ledge_idx = int(spec.status_to_idx[118])
        self.assertNotEqual(ledge_idx, 118)
        self.assertEqual(ledge_idx, 89)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cfg = {
                "cont_dim": 54,
                "num_statuses": len(spec.status_to_idx) + 1,
                "num_motions": len(spec.motion_to_idx) + 1,
                "num_fighters": 128,
                "num_stages": 5,
                "num_main_classes": len(spec.stick_centroids),
                "num_cstick_classes": 5,
                "num_button_combos": len(spec.button_bitmasks),
            }
            model = UltimateBCModel(cfg, hidden_dim=32, num_layers=1, dropout=0.0, span_dropout=0.0, input_noise_std=0.0)
            init_p = td_p / "init.pt"
            save_bc_checkpoint(init_p, model, spec_data)

            # Build synthetic human shard where all frames have self_status = ledge_idx (89)
            L = 32
            shard_p = td_p / "h.pt"
            cpu_dir = td_p / "cpu"
            val_dir = td_p / "val"
            cpu_dir.mkdir()
            val_dir.mkdir()
            torch.save({
                "cont": torch.zeros((L, 54), dtype=torch.float32),
                "self_status": torch.full((L,), ledge_idx, dtype=torch.long),
                "opp_status": torch.zeros((L,), dtype=torch.long),
                "self_motion": torch.zeros((L,), dtype=torch.long),
                "opp_motion": torch.zeros((L,), dtype=torch.long),
                "self_char": torch.zeros((L,), dtype=torch.long),
                "opp_char": torch.zeros((L,), dtype=torch.long),
                "stage_idx": torch.zeros((L,), dtype=torch.long),
                "prev_btn": torch.zeros((L,), dtype=torch.long),
                "prev_main": torch.zeros((L,), dtype=torch.long),
                "prev_cstick": torch.zeros((L,), dtype=torch.long),
                "tgt_btn": torch.zeros((L,), dtype=torch.long),
                "tgt_main": torch.zeros((L,), dtype=torch.long),
                "tgt_cstick": torch.zeros((L,), dtype=torch.long),
                "valid_mask": torch.ones((L,), dtype=torch.bool),
                "btn_weight": torch.ones((L,), dtype=torch.float32),
                "sample_weight": torch.ones((L,), dtype=torch.float32),
                "replay_starts": torch.tensor([0, L], dtype=torch.long),
                "meta": {"num_trajectories": 1, "num_frames": L},
            }, shard_p)

            # With --no-kl-on-ledge and ALL frames at ledge_idx (89), KL tether MUST be zero
            # even if kl_coef is huge (1000.0), and ledge_loss_weight=12.0 runs cleanly.
            out_p = td_p / "out.pt"
            args = hft_parser().parse_args([
                "--human-shard-in", str(shard_p),
                "--cpu-train-dir", str(cpu_dir),
                "--val-dir", str(val_dir),
                "--mix-cpu-shards", "0",
                "--init-ckpt", str(init_p),
                "--out", str(out_p),
                "--epochs", "1",
                "--batch-size", "1",
                "--seq-len", "32",
                "--burn-in-frames", "0",
                "--mirror-prob", "0.0",
                "--kl-coef", "1000.0",
                "--ledge-loss-weight", "12.0",
                "--no-kl-on-ledge",
                "--lr", "1e-4",
                "--device", "cpu",
            ])
            with mock.patch("src.finetune_human.compute_bc_loss", wraps=__import__("src.train", fromlist=["compute_bc_loss"]).compute_bc_loss) as spy_loss:
                finetune(args)
                self.assertEqual(spy_loss.call_count, 1)
                w_passed = spy_loss.call_args[0][4]
                # All frames have self_status == ledge_idx (89), so weight must be multiplied by 12.0!
                self.assertTrue(torch.allclose(w_passed, torch.full_like(w_passed, 12.0)))
            self.assertTrue(out_p.is_file())


if __name__ == "__main__":
    unittest.main()

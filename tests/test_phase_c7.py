"""Unit tests for Phase C7 upgrades: patient_bot v3 platform-camp, ledge-repeat penalty, platform shaping, anti-stall, and stage bias."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from src.constants import get_stage_bounds  # noqa: E402
from src.encoding import BTN_GUARD, BTN_JUMP  # noqa: E402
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


def _make_state(sp: SimpleNamespace, op: SimpleNamespace, stage_id: int = 0) -> SimpleNamespace:
    return SimpleNamespace(stage_id=stage_id, match_state=2, winner_port=-1, players=(sp, op))


class TestPatientBotV3PlatformCamp(unittest.TestCase):
    def test_climbs_and_holds_battlefield_platform(self):
        plats = {p["name"]: p for p in get_stage_bounds(0)["platforms"]}
        bot = PatientBot(seed=7)

        # From center floor on Battlefield (stage_id=0), bot picks a platform and steers/jumps toward it.
        a0 = bot.step(_make_state(_make_player(x=0.0, y=0.0), _make_player(x=35.0, y=0.0), stage_id=0), self_port=0)
        self.assertIn(bot._camp_plat_name, ("left", "right", "top"))
        # Must either move toward a side platform or jump toward it.
        self.assertTrue(abs(a0.stick_x) > 0.3 or bool(a0.buttons & BTN_JUMP))

        # Verify reaching and holding the chosen platform (and waypoint side->top for top).
        target = plats[bot._camp_plat_name]
        cx = 0.5 * (float(target["x_left"]) + float(target["x_right"]))
        ty = float(target["y"])
        # Directly under side plat -> must jump!
        if bot._camp_plat_name in ("left", "right"):
            bot2 = PatientBot(seed=7)
            bot2._camp_plat_name = bot._camp_plat_name
            bot2._camp_switch_frame = 0
            bot2._camp_hold_frames = 300
            aj = bot2.step(_make_state(_make_player(x=cx, y=0.0, on_ground=True), _make_player(x=-cx, y=0.0), stage_id=0), self_port=0)
            self.assertTrue(bool(aj.buttons & BTN_JUMP))

        # Grounded on target platform facing opponent -> holds near center (neutral) and shields underneath aerials.
        dir_to_op = 1.0 if 0.0 >= cx else -1.0
        hold_a = bot.step(_make_state(_make_player(x=cx, y=ty, on_ground=True, facing=int(dir_to_op)), _make_player(x=0.0, y=0.0), stage_id=0), self_port=0)
        self.assertEqual(hold_a.buttons, 0)
        self.assertAlmostEqual(hold_a.stick_x, 0.0, places=3)

        shd_a = bot.step(
            _make_state(
                _make_player(x=cx, y=ty, on_ground=True, shield_hp=40.0),
                _make_player(x=cx + 12.0, y=ty - 14.0, on_ground=False, status_id=54),
                stage_id=0,
            ),
            self_port=0,
        )
        self.assertTrue(bool(shd_a.buttons & BTN_GUARD))

    def test_switches_battlefield_platforms_after_hold(self):
        plats = {p["name"]: p for p in get_stage_bounds(0)["platforms"]}
        bot = PatientBot(seed=11)
        bot.step(_make_state(_make_player(x=0.0, y=0.0), _make_player(x=20.0, y=0.0), stage_id=0), self_port=0)
        first = bot._camp_plat_name
        p = plats[first]
        cx = 0.5 * (float(p["x_left"]) + float(p["x_right"]))
        py = float(p["y"])
        # Advance past hold duration while grounded on target platform.
        bot._frames = bot._camp_switch_frame + bot._camp_hold_frames + 1
        bot.step(_make_state(_make_player(x=cx, y=py, on_ground=True), _make_player(x=0.0, y=0.0), stage_id=0), self_port=0)
        self.assertNotEqual(bot._camp_plat_name, first)

    def test_fd_keeps_v2_midrange_bait(self):
        bot = PatientBot(seed=42)
        for _ in range(25):
            a = bot.step(_make_state(_make_player(x=-35.0, y=0.0), _make_player(x=35.0, y=0.0), stage_id=3), self_port=0)
            self.assertEqual(a.buttons, 0)
            self.assertAlmostEqual(a.stick_x, 0.0)
            self.assertIsNone(bot._camp_plat_name)


class TestLedgeRepeatPenalty(unittest.TestCase):
    def _cfg(self) -> RewardConfig:
        return RewardConfig(
            ledge_repeat_penalty=-0.04,
            ledge_repeat_penalty_2=-0.10,
            ledge_repeat_penalty_cap=-0.18,
            anti_stall_penalty_per_frame=0.0,
        )

    def _exit(self, tr: RewardTracker, sid: int) -> float:
        r = tr.step(_make_state(_make_player(status_id=118), _make_player(), stage_id=3))
        r += tr.step(_make_state(_make_player(status_id=sid), _make_player(), stage_id=3))
        return r

    def test_repeat_escalation_and_cross_option_resets(self):
        tr = RewardTracker(self._cfg(), agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player(), stage_id=3))

        # 1st jump free, 2nd=-0.04, 3rd=-0.10 (123 also maps to jump!), 4th=-0.18, 5th=-0.18
        self.assertAlmostEqual(self._exit(tr, 122), 0.0, places=6)
        self.assertAlmostEqual(self._exit(tr, 122), -0.04, places=6)
        self.assertAlmostEqual(self._exit(tr, 123), -0.10, places=6)
        self.assertAlmostEqual(self._exit(tr, 122), -0.18, places=6)
        self.assertAlmostEqual(self._exit(tr, 123), -0.18, places=6)

        # Switching to climb resets streak (0.0), repeating climb escalates (-0.04, -0.10)
        self.assertAlmostEqual(self._exit(tr, 119), 0.0, places=6)
        self.assertAlmostEqual(self._exit(tr, 119), -0.04, places=6)
        self.assertAlmostEqual(self._exit(tr, 119), -0.10, places=6)

        # Switching to attack -> roll -> jump each reset to 0.0
        self.assertAlmostEqual(self._exit(tr, 120), 0.0, places=6)
        self.assertAlmostEqual(self._exit(tr, 120), -0.04, places=6)
        self.assertAlmostEqual(self._exit(tr, 121), 0.0, places=6)
        self.assertAlmostEqual(self._exit(tr, 121), -0.04, places=6)
        self.assertAlmostEqual(self._exit(tr, 122), 0.0, places=6)

        # Ledge drop (14) does NOT clear the last legal option streak
        self.assertAlmostEqual(self._exit(tr, 14), 0.0, places=6)
        self.assertAlmostEqual(self._exit(tr, 122), -0.04, places=6)

    def test_zero_disables_repeat_penalty(self):
        cfg = RewardConfig(
            ledge_repeat_penalty=0.0,
            ledge_repeat_penalty_2=-0.10,
            ledge_repeat_penalty_cap=-0.18,
            anti_stall_penalty_per_frame=0.0,
        )
        tr = RewardTracker(cfg, agent_port=0)
        tr.step(_make_state(_make_player(status_id=0), _make_player(), stage_id=3))
        for _ in range(4):
            self.assertAlmostEqual(self._exit(tr, 122), 0.0, places=6)


class TestPlatformApproachAndAntiStall(unittest.TestCase):
    def test_oscillation_cannot_farm_platform_reward(self):
        cfg = RewardConfig(plat_approach_coef=0.002, anti_stall_penalty_per_frame=0.0)
        tr = RewardTracker(cfg, agent_port=0)
        op = _make_player(x=-40.0, y=24.13, on_ground=True)  # Battlefield left plat
        tr.step(_make_state(_make_player(x=-40.0, y=0.0, on_ground=True), op, stage_id=0))
        # Second frame at y=0.0 activates _plat_chase_active anchored at y=0.0.
        self.assertAlmostEqual(
            tr.step(_make_state(_make_player(x=-40.0, y=0.0, on_ground=True), op, stage_id=0)),
            0.0, places=6,
        )

        total = 0.0
        # 10 jump-up (+18, slow) and fast-fall (-18, fast) cycles must net EXACTLY 0.0.
        for _ in range(10):
            for y in (2.0, 5.0, 9.0, 13.0, 16.0, 18.0):
                total += tr.step(_make_state(_make_player(x=-40.0, y=y, on_ground=False), op, stage_id=0))
            for y in (13.0, 8.0, 3.0, 0.0):
                total += tr.step(_make_state(_make_player(x=-40.0, y=y, on_ground=(y == 0.0)), op, stage_id=0))
        self.assertAlmostEqual(total, 0.0, places=6)

        # Climbing onto the platform nets +0.002 * 24.13.
        climb_total = 0.0
        for y in (4.0, 10.0, 16.0, 21.0, 24.13):
            climb_total += tr.step(_make_state(_make_player(x=-40.0, y=y, on_ground=(y == 24.13)), op, stage_id=0))
        self.assertAlmostEqual(climb_total, 0.002 * 24.13, places=5)

    def test_fd_gives_zero_platform_reward(self):
        cfg = RewardConfig(plat_approach_coef=0.002, anti_stall_penalty_per_frame=0.0)
        tr = RewardTracker(cfg, agent_port=0)
        op = _make_player(x=0.0, y=24.13, on_ground=True)
        r = tr.step(_make_state(_make_player(x=0.0, y=0.0, on_ground=True), op, stage_id=3))
        r += tr.step(_make_state(_make_player(x=0.0, y=15.0, on_ground=False), op, stage_id=3))
        self.assertAlmostEqual(r, 0.0, places=6)

    def test_onstage_anti_stall_6s(self):
        cfg = RewardConfig(anti_stall_after_frames=360, anti_stall_penalty_per_frame=-0.0015)
        tr = RewardTracker(cfg, agent_port=0)
        tr.step(_make_state(_make_player(x=0.0, y=0.0), _make_player(x=20.0, y=0.0), stage_id=3))
        for _ in range(360):
            r = tr.step(_make_state(_make_player(x=0.0, y=0.0), _make_player(x=20.0, y=0.0), stage_id=3))
            self.assertAlmostEqual(r, 0.0, places=6)
        # Frame 361 triggers -0.0015
        r361 = tr.step(_make_state(_make_player(x=0.0, y=0.0), _make_player(x=20.0, y=0.0), stage_id=3))
        self.assertAlmostEqual(r361, -0.0015, places=6)
        # Offstage pauses anti-stall penalty
        r_off = tr.step(_make_state(_make_player(x=100.0, y=-10.0, on_ground=False), _make_player(x=20.0, y=0.0), stage_id=3))
        self.assertAlmostEqual(r_off, 0.0, places=6)
        # Dealing damage resets counter
        tr.step(_make_state(_make_player(x=0.0, y=0.0), _make_player(x=20.0, y=0.0, percent=10.0), stage_id=3))
        r_after = tr.step(_make_state(_make_player(x=0.0, y=0.0), _make_player(x=20.0, y=0.0, percent=10.0), stage_id=3))
        self.assertAlmostEqual(r_after, 0.0, places=6)


class TestPatientStageBiasAndCLI(unittest.TestCase):
    def test_patient_75_bf_bias_and_lv9_2to1_fd(self):
        args = build_parser().parse_args([
            "--matches-per-update", "8",
            "--enable-selfplay", "--selfplay-frac", "0.25",
            "--patient-frac", "0.125",
            "--cpu-levels", "9",
            "--stages", "end,end,battle_field",
            "--rew-ledge-repeat", "-0.04",
            "--rew-ledge-repeat-2", "-0.10",
            "--rew-ledge-repeat-cap", "-0.18",
            "--rew-plat-approach", "0.002",
            "--rew-stall-sec", "6.0",
            "--rew-stall-pen", "-0.0015",
        ])
        self.assertAlmostEqual(args.rew_ledge_repeat, -0.04)
        self.assertAlmostEqual(args.rew_plat_approach, 0.002)
        self.assertAlmostEqual(args.rew_stall_sec, 6.0)
        self.assertAlmostEqual(args.rew_stall_pen, -0.0015)

        pool = mock.Mock()
        pool.entries = [{"path": "dummy.pt"}]
        pool.sample.return_value = "dummy.pt"
        curr = CurriculumScheduler(start_level=9)
        rng = random.Random(123)
        pat_bf = 0
        pat_tot = 0
        cpu_fd = 0
        cpu_tot = 0
        for u in range(1, 201):
            specs = _build_rollout_specs(
                args, u, "latest.pt", pool, curr,
                ["ganon", "ganon", "captain", "lucina", "roy", "ike"],
                ["end", "end", "battle_field"], rng,
            )
            counts = {}
            for s in specs:
                counts[s.opponent_type] = counts.get(s.opponent_type, 0) + 1
                if s.opponent_type == "patient":
                    pat_tot += 1
                    pat_bf += int(s.stage == "battle_field")
                elif s.opponent_type == "cpu":
                    cpu_tot += 1
                    cpu_fd += int(s.stage == "end")
            self.assertEqual(counts, {"selfplay": 2, "patient": 1, "cpu": 5})
        self.assertTrue(0.65 <= pat_bf / pat_tot <= 0.85, f"patient BF frac={pat_bf/pat_tot:.3f}")
        self.assertTrue(0.60 <= cpu_fd / cpu_tot <= 0.74, f"cpu FD frac={cpu_fd/cpu_tot:.3f}")


if __name__ == "__main__":
    unittest.main()

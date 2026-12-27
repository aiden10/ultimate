"""Stage 2 Recurrent PPO rollout environment, reward shaping, and GAE chunking.

Melee build-log safeguards enforced here:
  * ``torch.set_num_threads(1)`` inside every worker process (no OpenMP contention).
  * ``recovery_bonus = 0.0`` enforced by default (Melee §11 reward-hacking post-mortem).
  * SD penalty (-1.5) catches BOTH no-recent-damage (> 180f) stock drops AND low-%
    (< 60%) bottom-blastzone deaths even after a stray tap.
  * Offstage-only air-dodge penalty (-0.25) strictly on entering ``ESCAPE_AIR (34)``
    while ``compute_is_offstage == True``.
  * Configurable ``reaction_delay_frames`` FIFO deque (default 12 = 200ms) for both
    learner and self-play opponent to prevent frame-1 parry/dodge exploits.
  * Vectorized ``forward_bc_reference_logits`` computed once per finished episode so
    workers store both ``hx_init`` and ``ref_hx_init`` per chunk for exact PPO replay.
"""
from __future__ import annotations

import collections
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import ControlMode, Console, GameState, MatchState  # noqa: E402
from libultimate.console import build_debug_match, default_multi_menu_sequence  # noqa: E402
from libultimate.controller import Controller, ControllerAction  # noqa: E402

from .constants import compute_is_offstage, get_stage_bounds  # noqa: E402
from .encoding import (  # noqa: E402
    CSTICK_CLASS_TO_XY,
    ESCAPE_AIR_STATUS_ID,
    GUARD_DAMAGE_STATUS_ID,
    EncodingSpec,
    encode_live_frame,
)
from .eval_live import LiveUltimateAgent, make_split_obs_state  # noqa: E402
from .model import UltimateBCModel, load_bc_checkpoint  # noqa: E402
from .patient_bot import CLIFF_ATTACK_STATUS_ID, CLIFF_WAIT_STATUS_ID, PatientBot  # noqa: E402
from .rl_model import (  # noqa: E402
    UltimateActorCritic,
    forward_bc_reference_logits,
    load_rl_checkpoint,
)

SMASH_STATUS_IDS = frozenset({45, 46, 47, 48, 49, 50, 51, 52, 53})


@dataclass
class RewardConfig:
    damage_dealt: float = 0.008
    damage_dealt_cap: float = 0.0  # legacy hard ceiling (>0 caps per-frame damage reward)
    damage_dealt_knee: float = 0.0  # >0 enables piecewise-knee: min(d,k) + slope*max(0,d-k)
    damage_dealt_slope_above: float = 0.25
    damage_taken: float = -0.006
    stock_taken: float = 1.0
    stock_lost: float = -1.0
    win_bonus: float = 0.5
    loss_penalty: float = -0.25
    self_destruct_penalty: float = -1.5
    sd_no_damage_frames: int = 180
    sd_low_pct_threshold: float = 60.0
    offstage_ad_penalty: float = -0.25
    guard_block_bonus: float = 0.0  # small CPU-only GUARD_DAMAGE entry bonus (e.g. 0.02); disabled in self-play
    max_guard_blocks_per_match: int = 12
    whiff_smash_penalty: float = 0.0
    whiff_smash_penalty_2: float = 0.0
    whiff_smash_penalty_cap: float = 0.0
    whiff_smash_window: int = 150
    cliff_atk_penalty: float = 0.0
    cliff_atk_penalty_2: float = 0.0
    cliff_atk_penalty_cap: float = 0.0
    ledge_repeat_penalty: float = 0.0
    ledge_repeat_penalty_2: float = 0.0
    ledge_repeat_penalty_cap: float = 0.0
    plat_approach_coef: float = 0.0
    plat_approach_min_dy: float = 10.0
    plat_approach_clip: float = 6.0
    recovery_bonus: float = 0.0  # KEEP 0.0! Positive values cause ledge-farming reward hacking.
    anti_stall_penalty_per_frame: float = -0.0002
    anti_stall_after_frames: int = 300
    anti_stall_require_onstage: bool = True
    bottom_bz_margin: float = 15.0  # treat y <= bottom_blast + margin as bottom-blastzone death

    def __post_init__(self) -> None:
        if float(self.recovery_bonus) != 0.0:
            raise ValueError(
                f"recovery_bonus must stay 0.0 (got {self.recovery_bonus}); "
                "positive recovery bonuses cause reward hacking (Melee §11)."
            )


@dataclass
class MatchSpec:
    worker_id: int
    fighter: str = "ganon"
    opponent: str = "lucina"
    stage: str = "end"
    opponent_type: str = "cpu"          # "cpu" | "selfplay" | "amiibo" | "skyline_mod"
    opponent_ckpt: Optional[str] = None
    cpu_level: int = 5
    stock: int = 3
    time_minutes: int = 7
    seed: int = 1
    agent_port: int = 0
    reaction_delay_frames: int = 12
    self_delay_frames: Optional[int] = None
    opp_delay_frames: Optional[int] = None
    temperature: float = 1.0


class RewardTracker:
    """Tracks dense step rewards and match diagnostics for one fighter port."""

    def __init__(self, cfg: RewardConfig, agent_port: int):
        self.cfg = cfg
        self.agent_port = int(agent_port)
        self.opp_port = 1 - self.agent_port
        self.reset()

    def reset(self) -> None:
        self._init = False
        self._prev_self_pct = 0.0
        self._prev_opp_pct = 0.0
        self._prev_opp_shield = 50.0
        self._prev_self_stk = 0
        self._prev_opp_stk = 0
        self._prev_self_status = -1
        self._prev_self_y = 0.0
        self._frames_since_dmg = 0
        self._last_dmg_taken_age = 10**9
        self._in_smash = False
        self._smash_opp_dmg = 0.0
        self._smash_shd_hit = False
        self._smash_opp_ko = False
        self._consec_whiff_smash = 0
        self._last_whiff_end_frame = -10**9
        self.whiff_smash_count = 0
        self.max_whiff_streak = 0
        self._consec_cliff_atk = 0
        self._last_ledge_exit_class: Optional[str] = None
        self._ledge_repeat_streak = 0
        self._plat_chase_active = False
        self._prev_plat_dist = 0.0
        self.cliff_wait_exits = 0
        self.cliff_climb_exits = 0
        self.cliff_attack_exits = 0
        self.cliff_roll_exits = 0
        self.cliff_jump_exits = 0
        self.cliff_drop_exits = 0
        self.dmg_dealt = 0.0
        self.dmg_taken = 0.0
        self.sds = 0
        self.offstage_ad = 0
        self.onstage_ad = 0
        self.guard_blocks = 0
        self.btn_press_frames = 0
        self.in_game_frames = 0
        self.total_reward = 0.0

    def step(self, state: GameState, *, is_cpu_opp: bool = False) -> float:
        sp = state.players[self.agent_port]
        op = state.players[self.opp_port]
        bounds = get_stage_bounds(int(state.stage_id))
        bottom_bz = float(bounds["bottom_blast"])

        if not self._init:
            self._init = True
            self._prev_self_pct = float(sp.percent)
            self._prev_opp_pct = float(op.percent)
            self._prev_opp_shield = float(op.shield_hp)
            self._prev_self_stk = int(sp.stocks)
            self._prev_opp_stk = int(op.stocks)
            self._prev_self_status = int(sp.status_id)
            self._prev_self_y = float(sp.y)
            self._in_smash = int(sp.status_id) in SMASH_STATUS_IDS
            self.in_game_frames = 1
            if int(sp.ctrl.buttons) != 0:
                self.btn_press_frames += 1
            return 0.0

        r = 0.0
        self.in_game_frames += 1
        if int(sp.ctrl.buttons) != 0:
            self.btn_press_frames += 1

        d_opp = float(op.percent) - self._prev_opp_pct
        d_self = float(sp.percent) - self._prev_self_pct
        any_dmg = False
        if d_opp > 0.1 and int(op.stocks) == self._prev_opp_stk:
            if self.cfg.damage_dealt_knee > 0.0:
                k = float(self.cfg.damage_dealt_knee)
                d_eff = min(d_opp, k) + float(self.cfg.damage_dealt_slope_above) * max(0.0, d_opp - k)
            elif self.cfg.damage_dealt_cap > 0.0:
                d_eff = min(d_opp, self.cfg.damage_dealt_cap)
            else:
                d_eff = d_opp
            r += d_eff * self.cfg.damage_dealt
            self.dmg_dealt += d_opp
            any_dmg = True
        if d_self > 0.1 and int(sp.stocks) == self._prev_self_stk:
            r += d_self * self.cfg.damage_taken
            self.dmg_taken += d_self
            self._last_dmg_taken_age = 0
            any_dmg = True
        else:
            self._last_dmg_taken_age += 1

        entering_guard_dmg = (
            int(sp.status_id) == GUARD_DAMAGE_STATUS_ID
            and self._prev_self_status != GUARD_DAMAGE_STATUS_ID
        )
        offstage = compute_is_offstage(sp, int(state.stage_id))
        opp_offstage = compute_is_offstage(op, int(state.stage_id))
        both_onstage = (not offstage) and (not opp_offstage)
        if any_dmg or entering_guard_dmg:
            self._frames_since_dmg = 0
        elif (
            (not (bool(sp.invulnerable) or bool(op.invulnerable)))
            and (both_onstage or not bool(self.cfg.anti_stall_require_onstage))
        ):
            self._frames_since_dmg += 1
            if self._frames_since_dmg > self.cfg.anti_stall_after_frames:
                r += self.cfg.anti_stall_penalty_per_frame

        # Stock changes
        stock_changed = False
        if int(op.stocks) < self._prev_opp_stk:
            r += self.cfg.stock_taken * (self._prev_opp_stk - int(op.stocks))
            self._frames_since_dmg = 0
            stock_changed = True
        if int(sp.stocks) < self._prev_self_stk:
            lost = self._prev_self_stk - int(sp.stocks)
            r += self.cfg.stock_lost * lost
            no_recent_dmg = self._last_dmg_taken_age > self.cfg.sd_no_damage_frames
            low_pct_bottom_bz = (
                self._prev_self_pct < self.cfg.sd_low_pct_threshold
                and self._prev_self_y <= bottom_bz + self.cfg.bottom_bz_margin
            )
            if no_recent_dmg or low_pct_bottom_bz:
                r += self.cfg.self_destruct_penalty
                self.sds += 1
            self._last_dmg_taken_age = 10**9
            self._frames_since_dmg = 0
            stock_changed = True

        # Potential-based vertical platform-chase shaping (Battlefield platforms only).
        # Activates when opponent is grounded on a platform > plat_approach_min_dy above self,
        # and stays active across the entire opp_on_plat episode so vertical oscillation telescopes to 0.
        plat_coef = float(self.cfg.plat_approach_coef)
        if plat_coef != 0.0:
            plats = bounds.get("platforms") or ()
            opp_on_plat = False
            if bool(op.on_ground) and plats and (not opp_offstage):
                ox, oy = float(op.x), float(op.y)
                for pl in plats:
                    if (
                        abs(oy - float(pl["y"])) <= 3.0
                        and (float(pl["x_left"]) - 2.0) <= ox <= (float(pl["x_right"]) + 2.0)
                    ):
                        opp_on_plat = True
                        break
            if stock_changed or (not opp_on_plat):
                self._plat_chase_active = False
                self._prev_plat_dist = 0.0
            else:
                floor_y = float(bounds.get("floor_y", bounds.get("stage_y", 0.0)))
                eff_self_y = max(floor_y, float(sp.y))
                cur_dist = max(0.0, float(op.y) - eff_self_y)
                if not self._plat_chase_active:
                    if (float(op.y) - float(sp.y)) > float(self.cfg.plat_approach_min_dy):
                        self._plat_chase_active = True
                        self._prev_plat_dist = cur_dist
                else:
                    clip_v = abs(float(self.cfg.plat_approach_clip))
                    delta = self._prev_plat_dist - cur_dist
                    if clip_v > 0.0:
                        delta = max(-clip_v, min(clip_v, delta))
                    r += plat_coef * delta
                    self._prev_plat_dist = cur_dist

        # Surgical offstage-only air-dodge penalty (no penalty onstage!).
        if int(sp.status_id) == ESCAPE_AIR_STATUS_ID and self._prev_self_status != ESCAPE_AIR_STATUS_ID:
            if offstage:
                r += self.cfg.offstage_ad_penalty
                self.offstage_ad += 1
            else:
                self.onstage_ad += 1
        # CPU-only GUARD_DAMAGE entry bonus (anti-farming: disabled in self-play and capped per match).
        if is_cpu_opp and self.cfg.guard_block_bonus > 0.0 and entering_guard_dmg:
            if self.guard_blocks < int(self.cfg.max_guard_blocks_per_match):
                r += self.cfg.guard_block_bonus
                self.guard_blocks += 1

        # Full ledge exit tracking (CLIFF_WAIT=118 -> 119 climb / 120 attack / 121 roll / 122-123 jump / other drop)
        # + escalating CLIFF_ATTACK penalty + general consecutive-same-ledge-option penalty.
        cur_sid = int(sp.status_id)
        if self._prev_self_status == CLIFF_WAIT_STATUS_ID and cur_sid != CLIFF_WAIT_STATUS_ID:
            self.cliff_wait_exits += 1
            exit_cls: Optional[str] = None
            if cur_sid == 119:
                self.cliff_climb_exits += 1
                self._consec_cliff_atk = 0
                exit_cls = "climb"
            elif cur_sid == CLIFF_ATTACK_STATUS_ID:
                self.cliff_attack_exits += 1
                self._consec_cliff_atk += 1
                exit_cls = "attack"
                ca1 = float(self.cfg.cliff_atk_penalty)
                if ca1 != 0.0:
                    ca2 = float(self.cfg.cliff_atk_penalty_2) if float(self.cfg.cliff_atk_penalty_2) != 0.0 else ca1
                    cacap = float(self.cfg.cliff_atk_penalty_cap) if float(self.cfg.cliff_atk_penalty_cap) != 0.0 else ca2
                    if self._consec_cliff_atk == 1:
                        r += ca1
                    elif self._consec_cliff_atk == 2:
                        r += ca2
                    else:
                        r += cacap
            elif cur_sid == 121:
                self.cliff_roll_exits += 1
                self._consec_cliff_atk = 0
                exit_cls = "roll"
            elif cur_sid in (122, 123):
                self.cliff_jump_exits += 1
                self._consec_cliff_atk = 0
                exit_cls = "jump"
            else:
                self.cliff_drop_exits += 1

            if exit_cls is not None:
                if exit_cls == self._last_ledge_exit_class:
                    self._ledge_repeat_streak += 1
                    lr1 = float(self.cfg.ledge_repeat_penalty)
                    if lr1 != 0.0:
                        lr2 = float(self.cfg.ledge_repeat_penalty_2) if float(self.cfg.ledge_repeat_penalty_2) != 0.0 else lr1
                        lrcap = float(self.cfg.ledge_repeat_penalty_cap) if float(self.cfg.ledge_repeat_penalty_cap) != 0.0 else lr2
                        if self._ledge_repeat_streak == 1:
                            r += lr1
                        elif self._ledge_repeat_streak == 2:
                            r += lr2
                        else:
                            r += lrcap
                else:
                    self._last_ledge_exit_class = exit_cls
                    self._ledge_repeat_streak = 0

        # Escalating whiffed-smash tracking & penalty.
        cur_opp_shd = float(op.shield_hp)
        in_smash_now = cur_sid in SMASH_STATUS_IDS
        if self._in_smash or in_smash_now:
            if d_opp > 0.0 and int(op.stocks) == self._prev_opp_stk:
                self._smash_opp_dmg += d_opp
            if int(op.stocks) < self._prev_opp_stk:
                self._smash_opp_ko = True
            d_shd_drop = self._prev_opp_shield - cur_opp_shd
            if int(op.status_id) == GUARD_DAMAGE_STATUS_ID or d_shd_drop > 1.5:
                self._smash_shd_hit = True
        if self._in_smash and not in_smash_now:
            smash_connected = (
                self._smash_opp_dmg > 0.5
                or self._smash_shd_hit
                or self._smash_opp_ko
            )
            if smash_connected:
                self._consec_whiff_smash = 0
            else:
                if (self.in_game_frames - self._last_whiff_end_frame) <= int(self.cfg.whiff_smash_window):
                    self._consec_whiff_smash += 1
                else:
                    self._consec_whiff_smash = 1
                self._last_whiff_end_frame = self.in_game_frames
                self.whiff_smash_count += 1
                if self._consec_whiff_smash > self.max_whiff_streak:
                    self.max_whiff_streak = self._consec_whiff_smash
                p1 = float(self.cfg.whiff_smash_penalty)
                if p1 != 0.0:
                    p2 = float(self.cfg.whiff_smash_penalty_2) if float(self.cfg.whiff_smash_penalty_2) != 0.0 else p1
                    pcap = float(self.cfg.whiff_smash_penalty_cap) if float(self.cfg.whiff_smash_penalty_cap) != 0.0 else p2
                    if self._consec_whiff_smash == 1:
                        r += p1
                    elif self._consec_whiff_smash == 2:
                        r += p2
                    else:
                        r += pcap
            self._smash_opp_dmg = 0.0
            self._smash_shd_hit = False
            self._smash_opp_ko = False
        elif not self._in_smash and in_smash_now:
            self._smash_opp_dmg = 0.0
            self._smash_shd_hit = False
            self._smash_opp_ko = False
        self._in_smash = in_smash_now

        self._prev_self_pct = float(sp.percent)
        self._prev_opp_pct = float(op.percent)
        self._prev_opp_shield = cur_opp_shd
        self._prev_self_stk = int(sp.stocks)
        self._prev_opp_stk = int(op.stocks)
        self._prev_self_status = cur_sid
        self._prev_self_y = float(sp.y)
        self.total_reward += r
        return r

    def terminal_bonus(self, won: Optional[bool]) -> float:
        if won is True:
            self.total_reward += self.cfg.win_bonus
            return self.cfg.win_bonus
        if won is False:
            self.total_reward += self.cfg.loss_penalty
            return self.cfg.loss_penalty
        return 0.0

    def summary(self, won: Optional[bool], last_state: Optional[GameState]) -> Dict[str, Any]:
        minutes = max(1e-6, self.in_game_frames / 3600.0)
        return {
            "frames": self.in_game_frames,
            "won": None if won is None else bool(won),
            "self_stocks": int(last_state.players[self.agent_port].stocks) if last_state else 0,
            "opp_stocks": int(last_state.players[self.opp_port].stocks) if last_state else 0,
            "dmg_dealt": round(self.dmg_dealt, 2),
            "dmg_taken": round(self.dmg_taken, 2),
            "sds": self.sds,
            "offstage_ad_per_min": round(self.offstage_ad / minutes, 3),
            "onstage_ad_per_min": round(self.onstage_ad / minutes, 3),
            "guard_blocks": self.guard_blocks,
            "whiff_smash_count": self.whiff_smash_count,
            "max_whiff_streak": self.max_whiff_streak,
            "cliff_wait_exits": self.cliff_wait_exits,
            "cliff_climb_exits": self.cliff_climb_exits,
            "cliff_attack_exits": self.cliff_attack_exits,
            "cliff_roll_exits": self.cliff_roll_exits,
            "cliff_jump_exits": self.cliff_jump_exits,
            "cliff_drop_exits": self.cliff_drop_exits,
            "cliff_climb_pct": round(100.0 * self.cliff_climb_exits / max(1, self.cliff_wait_exits), 2),
            "cliff_attack_pct": round(100.0 * self.cliff_attack_exits / max(1, self.cliff_wait_exits), 2),
            "cliff_roll_pct": round(100.0 * self.cliff_roll_exits / max(1, self.cliff_wait_exits), 2),
            "cliff_jump_pct": round(100.0 * self.cliff_jump_exits / max(1, self.cliff_wait_exits), 2),
            "cliff_drop_pct": round(100.0 * self.cliff_drop_exits / max(1, self.cliff_wait_exits), 2),
            "btn_press_rate": round(self.btn_press_frames / max(1, self.in_game_frames), 4),
            "reward": round(self.total_reward, 4),
        }


def compute_gae_and_chunk(
    episode: Dict[str, Any],
    *,
    chunk_len: int = 128,
    gamma: float = 0.997,
    gae_lambda: float = 0.95,
) -> List[Dict[str, torch.Tensor]]:
    """Compute GAE(gamma, lambda) over one episode and slice into padded recurrent chunks.

    Each returned chunk preserves exact ``hx_init`` and ``ref_hx_init`` from the episode's
    starting timestep of that chunk (zeros on chunk 0) for exact recurrent PPO replay.
    """
    t_len = int(episode["rewards"].shape[0])
    if t_len == 0:
        return []
    rewards = episode["rewards"].astype(np.float32)
    values = episode["values"].astype(np.float32)
    dones = episode["dones"].astype(np.float32)

    adv = np.zeros((t_len,), dtype=np.float32)
    last_gae = 0.0
    for t in range(t_len - 1, -1, -1):
        next_non_term = 1.0 - dones[t]
        next_val = values[t + 1] if (t + 1 < t_len) else 0.0
        delta = rewards[t] + gamma * next_val * next_non_term - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_term * last_gae
        adv[t] = last_gae
    returns = adv + values

    chunks: List[Dict[str, torch.Tensor]] = []
    L = int(chunk_len)
    n_chunks = math.ceil(t_len / L)
    obs_keys = (
        "cont", "self_status", "opp_status", "self_motion", "opp_motion",
        "self_char", "opp_char", "stage_idx",
        "prev_btn", "prev_main", "prev_cstick",
    )
    cont_dim = int(episode["cont"].shape[-1])
    hx_all = episode["hx_seq"]          # [T, num_layers, hidden_dim] float32
    ref_hx_all = episode["ref_hx_seq"]  # [T, num_layers, hidden_dim] float32

    for ci in range(n_chunks):
        s = ci * L
        e = min(t_len, s + L)
        take = e - s
        ch: Dict[str, torch.Tensor] = {}

        cont = np.zeros((L, cont_dim), dtype=np.float32)
        cont[:take] = episode["cont"][s:e]
        ch["cont"] = torch.from_numpy(cont)

        for k in obs_keys[1:]:
            arr = np.zeros((L,), dtype=np.int64)
            arr[:take] = episode[k][s:e]
            ch[k] = torch.from_numpy(arr)

        if "self_status_id" in episode:
            ssid_arr = np.full((L,), -1, dtype=np.int64)
            ssid_arr[:take] = episode["self_status_id"][s:e]
            ch["self_status_id"] = torch.from_numpy(ssid_arr)

        for k in ("act_btn", "act_main", "act_cstick"):
            arr = np.zeros((L,), dtype=np.int64)
            arr[:take] = episode[k][s:e]
            ch[k] = torch.from_numpy(arr)

        for k, src in (
            ("old_logp", episode["logps"]),
            ("old_value", values),
            ("advantage", adv),
            ("return", returns),
        ):
            arr = np.zeros((L,), dtype=np.float32)
            arr[:take] = src[s:e]
            ch[k] = torch.from_numpy(arr)

        mask = np.zeros((L,), dtype=np.float32)
        mask[:take] = 1.0
        ch["mask"] = torch.from_numpy(mask)
        ch["hx_init"] = torch.from_numpy(hx_all[s].copy())          # [num_layers, H]
        ch["ref_hx_init"] = torch.from_numpy(ref_hx_all[s].copy())  # [num_layers, H]
        chunks.append(ch)
    return chunks


def _obs_dict_to_tensors(enc: Dict[str, Any], prev_btn: int, prev_main: int, prev_cs: int) -> Dict[str, torch.Tensor]:
    return {
        "cont": torch.from_numpy(enc["cont"]).view(1, 1, -1),
        "self_status": torch.tensor([[enc["self_status"]]], dtype=torch.long),
        "opp_status": torch.tensor([[enc["opp_status"]]], dtype=torch.long),
        "self_motion": torch.tensor([[enc["self_motion"]]], dtype=torch.long),
        "opp_motion": torch.tensor([[enc["opp_motion"]]], dtype=torch.long),
        "self_char": torch.tensor([[enc["self_char"]]], dtype=torch.long),
        "opp_char": torch.tensor([[enc["opp_char"]]], dtype=torch.long),
        "stage_idx": torch.tensor([[enc["stage_idx"]]], dtype=torch.long),
        "prev_btn": torch.tensor([[prev_btn]], dtype=torch.long),
        "prev_main": torch.tensor([[prev_main]], dtype=torch.long),
        "prev_cstick": torch.tensor([[prev_cs]], dtype=torch.long),
    }


def _record_hx_sequence(
    actor: UltimateBCModel,
    ep: Dict[str, np.ndarray],
    *,
    chunk_len: int = 128,
) -> np.ndarray:
    """Compute exact 2-layer ``hx_seq[t]`` at every chunk boundary in batched chunk calls."""
    actor.eval()
    t_len = int(ep["cont"].shape[0])
    hx_seq = np.zeros((t_len, actor.num_layers, actor.hidden_dim), dtype=np.float32)
    if t_len == 0:
        return hx_seq
    h_cur = actor.init_hidden(1, "cpu")
    step = max(1, int(chunk_len))
    with torch.no_grad():
        cont_t = torch.from_numpy(ep["cont"]).unsqueeze(0)
        z = actor.encoder(
            cont_t,
            torch.from_numpy(ep["self_status"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["opp_status"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["self_motion"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["opp_motion"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["self_char"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["opp_char"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["stage_idx"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["prev_btn"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["prev_main"]).unsqueeze(0).to(torch.long),
            torch.from_numpy(ep["prev_cstick"]).unsqueeze(0).to(torch.long),
            disable_span_dropout=True,
        )
        for s in range(0, t_len, step):
            hx_seq[s] = h_cur[:, 0, :].numpy()
            e = min(t_len, s + step)
            _, h_cur = actor.trunk.gru(z[:, s:e, :], h_cur)
    return hx_seq


def _collect_ref_hx_sequence(
    ref_actor: UltimateBCModel,
    ep: Dict[str, np.ndarray],
    *,
    chunk_len: int = 128,
) -> np.ndarray:
    """Compute exact per-chunk reference ``ref_hx_init`` using one batched encoder call."""
    return _record_hx_sequence(ref_actor, ep, chunk_len=chunk_len)


def collect_episode_worker(
    actor_ckpt_path: str,
    ref_ckpt_path: str,
    match_spec: MatchSpec,
    reward_cfg: RewardConfig,
    *,
    chunk_len: int = 128,
    gamma: float = 0.997,
    gae_lambda: float = 0.95,
    max_in_game_frames: int = 25_500,
    connect_timeout: float = 180.0,
    read_timeout: float = 60.0,
    use_return_norm: bool = False,
    actor_onnx_path: Optional[str] = None,
    opp_onnx_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one headless SSBU rollout match in a worker process and return GAE chunks + stats."""
    torch.set_num_threads(1)

    use_ort_actor = bool(actor_onnx_path and Path(actor_onnx_path).is_file())
    ref_actor, spec, _ = load_bc_checkpoint(ref_ckpt_path, device="cpu")
    ref_actor.eval()

    ac: Optional[UltimateActorCritic] = None
    ort_actor = None
    if use_ort_actor:
        from .onnx_policy import OnnxStepPolicy
        actor_num_layers = int(ref_actor.num_layers)
        actor_hidden_dim = int(ref_actor.hidden_dim)
        actor_cont_dim = int(ref_actor.encoder.cont_dim)
        ort_actor = OnnxStepPolicy(
            actor_onnx_path, num_layers=actor_num_layers, hidden_dim=actor_hidden_dim,
            intra_threads=1, seed=int(match_spec.seed) * 31 + int(match_spec.worker_id),
        )
    else:
        ac, spec, _ = load_rl_checkpoint(actor_ckpt_path, device="cpu", use_return_norm=use_return_norm)
        ac.eval()
        actor_num_layers = int(ac.actor.num_layers)
        actor_hidden_dim = int(ac.actor.hidden_dim)
        actor_cont_dim = int(ac.actor.encoder.cont_dim)

    self_delay = int(match_spec.reaction_delay_frames if match_spec.self_delay_frames is None else match_spec.self_delay_frames)
    opp_delay = int(match_spec.reaction_delay_frames if match_spec.opp_delay_frames is None else match_spec.opp_delay_frames)
    include_plats = actor_cont_dim >= 54
    is_cpu_opp = match_spec.opponent_type == "cpu"

    opp_agent: Optional[LiveUltimateAgent] = None
    patient_bot: Optional[PatientBot] = None
    opp_ort = None
    opp_ort_hx = None
    opp_delay_q: Deque[GameState] = collections.deque()
    opp_self_q: Deque[GameState] = collections.deque()
    opp_prev_b = spec.btn_pad_idx
    opp_prev_m = spec.main_pad_idx
    opp_prev_c = spec.cstick_pad_idx
    opp_port = 1 - int(match_spec.agent_port)
    p1_type = "cpu"
    p2_type = "cpu"
    if match_spec.opponent_type == "patient":
        patient_bot = PatientBot(seed=int(match_spec.seed) * 13 + 5)
        if opp_port == 0:
            p1_type = "human"
        else:
            p2_type = "human"
    elif match_spec.opponent_type == "selfplay":
        if not match_spec.opponent_ckpt:
            raise ValueError("selfplay opponent requires opponent_ckpt")
        if opp_onnx_path and Path(opp_onnx_path).is_file():
            from .onnx_policy import OnnxStepPolicy
            opp_ort = OnnxStepPolicy(
                opp_onnx_path, num_layers=actor_num_layers, hidden_dim=actor_hidden_dim,
                intra_threads=1, seed=int(match_spec.seed) * 17 + 7,
            )
            opp_ort_hx = opp_ort.init_hidden()
        else:
            opp_model, opp_spec, _ = load_bc_checkpoint(match_spec.opponent_ckpt, device="cpu")
            opp_agent = LiveUltimateAgent(
                opp_model, opp_spec,
                device="cpu",
                temperature=match_spec.temperature,
                sample_buttons=True, sample_main=True, sample_cstick=True,
                reaction_delay_frames=match_spec.reaction_delay_frames,
                self_delay_frames=self_delay,
                opp_delay_frames=opp_delay,
            )
        # Override opponent slot via IPC (human slot avoids CPU AI interfering).
        if opp_port == 0:
            p1_type = "human"
        else:
            p2_type = "human"
    elif match_spec.opponent_type in ("amiibo", "skyline_mod"):
        raise NotImplementedError(
            f"opponent_type={match_spec.opponent_type!r} is deferred until native support exists"
        )

    # Learner slot is overridden via IPC (human slot stops built-in CPU AI on learner port).
    if match_spec.agent_port == 0:
        p1_type = "human"
        p1_name, p2_name = match_spec.fighter, match_spec.opponent
    else:
        p2_type = "human"
        p1_name, p2_name = match_spec.opponent, match_spec.fighter

    match_line = build_debug_match(
        p1_name, p2_name,
        p1_type=p1_type, p2_type=p2_type,
        cpu=int(match_spec.cpu_level),
        stage=match_spec.stage,
        stock=int(match_spec.stock),
        time_minutes=int(match_spec.time_minutes),
        items="off", hazards="off",
        extra={"seed": str(int(match_spec.seed))},
    )

    tracker = RewardTracker(reward_cfg, match_spec.agent_port)
    delay_q: Deque[GameState] = collections.deque()
    learner_opp_q: Deque[GameState] = collections.deque()
    hx = ac.init_hidden(1, "cpu") if ac is not None else None
    ort_hx = ort_actor.init_hidden() if ort_actor is not None else None
    prev_btn = spec.btn_pad_idx
    prev_main = spec.main_pad_idx
    prev_cs = spec.cstick_pad_idx

    buf_cont: List[np.ndarray] = []
    buf_ss: List[int] = []
    buf_ssid: List[int] = []
    buf_os: List[int] = []
    buf_sm: List[int] = []
    buf_om: List[int] = []
    buf_sc: List[int] = []
    buf_oc: List[int] = []
    buf_st: List[int] = []
    buf_pb: List[int] = []
    buf_pm: List[int] = []
    buf_pc: List[int] = []
    buf_ab: List[int] = []
    buf_am: List[int] = []
    buf_ac: List[int] = []
    buf_lp: List[float] = []
    buf_val: List[float] = []
    buf_rew: List[float] = []
    buf_done: List[float] = []
    buf_hx: List[np.ndarray] = []

    pending_step = False
    saw_results = False
    winner_port: Optional[int] = None
    last_ig_state: Optional[GameState] = None
    ig_count = 0
    t0 = time.monotonic()

    def _policy(st: GameState) -> Optional[Controller]:
        nonlocal hx, ort_hx, opp_ort_hx, opp_prev_b, opp_prev_m, opp_prev_c
        nonlocal prev_btn, prev_main, prev_cs, pending_step, saw_results, winner_port, last_ig_state, ig_count
        ms = int(st.match_state)
        if ms == int(MatchState.RESULTS):
            saw_results = True
            winner_port = int(st.winner_port) if int(st.winner_port) in (0, 1) else None
            if pending_step and buf_done:
                buf_done[-1] = 1.0
                won = (winner_port == match_spec.agent_port) if winner_port is not None else None
                buf_rew[-1] += tracker.terminal_bonus(won)
                pending_step = False
            return None
        if ms != int(MatchState.IN_GAME):
            return None

        ig_count += 1
        last_ig_state = st
        step_r = tracker.step(st, is_cpu_opp=is_cpu_opp)
        if pending_step:
            buf_rew[-1] += step_r
            pending_step = False

        # Split delay (self_delay=0f proprioception, opp_delay=12f reaction time) or uniform FIFO.
        learner_act: Optional[ControllerAction] = None
        obs_state: Optional[GameState] = None
        if self_delay == opp_delay:
            delay_q.append(st)
            if len(delay_q) <= self_delay:
                learner_act = ControllerAction(mode=int(ControlMode.OVERRIDE))
            else:
                obs_state = delay_q.popleft()
        else:
            if self_delay == 0:
                self_st = st
            else:
                delay_q.append(st)
                self_st = delay_q[0] if len(delay_q) <= self_delay else delay_q.popleft()
            if opp_delay == 0:
                opp_st = st
            else:
                learner_opp_q.append(st)
                opp_st = learner_opp_q[0] if len(learner_opp_q) <= opp_delay else learner_opp_q.popleft()
            obs_state = make_split_obs_state(self_st, opp_st, match_spec.agent_port)

        if obs_state is not None:
            enc = encode_live_frame(obs_state, match_spec.agent_port, spec, include_platforms=include_plats)
            if ort_actor is not None and ort_hx is not None:
                hx_before = ort_hx[:, 0, :].copy()
                b_idx, m_idx, c_idx, logp, val, ort_hx = ort_actor.act_step_rl(
                    enc, prev_btn, prev_main, prev_cs, ort_hx,
                    temperature=match_spec.temperature,
                )
            else:
                assert ac is not None and hx is not None
                obs_t = _obs_dict_to_tensors(enc, prev_btn, prev_main, prev_cs)
                hx_before = hx[:, 0, :].numpy().copy()
                b_idx, m_idx, c_idx, logp, val, hx = ac.act_step_rl(
                    obs_t, hx, temperature=match_spec.temperature,
                )

            buf_cont.append(enc["cont"])
            buf_ss.append(enc["self_status"])
            buf_ssid.append(int(obs_state.players[match_spec.agent_port].status_id))
            buf_os.append(enc["opp_status"])
            buf_sm.append(enc["self_motion"])
            buf_om.append(enc["opp_motion"])
            buf_sc.append(enc["self_char"])
            buf_oc.append(enc["opp_char"])
            buf_st.append(enc["stage_idx"])
            buf_pb.append(prev_btn)
            buf_pm.append(prev_main)
            buf_pc.append(prev_cs)
            buf_ab.append(b_idx)
            buf_am.append(m_idx)
            buf_ac.append(c_idx)
            buf_lp.append(logp)
            buf_val.append(val)
            buf_rew.append(0.0)
            buf_done.append(0.0)
            buf_hx.append(hx_before)
            pending_step = True

            prev_btn, prev_main, prev_cs = b_idx, m_idx, c_idx
            btn_mask = spec.decode_button_combo(b_idx)
            sx, sy = spec.decode_main_stick(m_idx)
            cx, cy = CSTICK_CLASS_TO_XY[c_idx]
            learner_act = ControllerAction(
                mode=int(ControlMode.OVERRIDE),
                buttons=btn_mask, stick_x=sx, stick_y=sy, cstick_x=cx, cstick_y=cy,
            )

        ctrl = Controller()
        ctrl.set(match_spec.agent_port, learner_act)
        if opp_ort is not None and opp_ort_hx is not None:
            o_obs: Optional[GameState] = None
            if self_delay == opp_delay:
                opp_delay_q.append(st)
                if len(opp_delay_q) <= self_delay:
                    ctrl.set(opp_port, ControllerAction(mode=int(ControlMode.OVERRIDE)))
                else:
                    o_obs = opp_delay_q.popleft()
            else:
                if self_delay == 0:
                    o_self_st = st
                else:
                    opp_self_q.append(st)
                    o_self_st = opp_self_q[0] if len(opp_self_q) <= self_delay else opp_self_q.popleft()
                if opp_delay == 0:
                    o_opp_st = st
                else:
                    opp_delay_q.append(st)
                    o_opp_st = opp_delay_q[0] if len(opp_delay_q) <= opp_delay else opp_delay_q.popleft()
                o_obs = make_split_obs_state(o_self_st, o_opp_st, opp_port)
            if o_obs is not None:
                o_enc = encode_live_frame(o_obs, opp_port, spec, include_platforms=include_plats)
                ob, om, oc, _, _, opp_ort_hx = opp_ort.act_step_rl(
                    o_enc, opp_prev_b, opp_prev_m, opp_prev_c, opp_ort_hx,
                    temperature=match_spec.temperature,
                )
                opp_prev_b, opp_prev_m, opp_prev_c = ob, om, oc
                ob_mask = spec.decode_button_combo(ob)
                osx, osy = spec.decode_main_stick(om)
                ocx, ocy = CSTICK_CLASS_TO_XY[oc]
                ctrl.set(opp_port, ControllerAction(
                    mode=int(ControlMode.OVERRIDE),
                    buttons=ob_mask, stick_x=osx, stick_y=osy, cstick_x=ocx, cstick_y=ocy,
                ))
        elif opp_agent is not None:
            o_act = opp_agent.step(st, self_port=opp_port)
            if o_act is not None:
                ctrl.set(opp_port, o_act)
        elif patient_bot is not None:
            ctrl.set(opp_port, patient_bot.step(st, self_port=opp_port))
        return ctrl

    console = Console(
        worker_id=int(match_spec.worker_id),
        ssbu_ai_root=AI_ROOT,
        read_timeout=read_timeout,
        connect_timeout=connect_timeout,
        worker_root=AI_ROOT / "data" / "workers" / f"rl_w{match_spec.worker_id}",
    )
    try:
        console.serve_matches(
            _policy,
            matches=[match_line],
            max_matches=1,
            max_frames_per_match=int(max_in_game_frames) + 10_000,
            seq=default_multi_menu_sequence(1),
            shutdown_on_last_results=True,
            launch_kwargs={
                "headless": True,
                "fast_forward": True,
                "mute": True,
                "renderer": "null",
                "skip_movies": 30,
            },
        )
    finally:
        console.close(terminate=True)

    elapsed = max(1e-6, time.monotonic() - t0)
    if saw_results and winner_port in (0, 1):
        end_reason = "results_valid"
    elif ig_count < 300:
        end_reason = "short_abort"
    elif saw_results:
        end_reason = "results_neg1"
    else:
        end_reason = "no_results_timeout"

    if winner_port is None and ig_count >= 300 and last_ig_state is not None:
        sp_last = last_ig_state.players[match_spec.agent_port]
        op_last = last_ig_state.players[1 - int(match_spec.agent_port)]
        if int(sp_last.stocks) > int(op_last.stocks):
            winner_port = int(match_spec.agent_port)
        elif int(sp_last.stocks) < int(op_last.stocks):
            winner_port = 1 - int(match_spec.agent_port)
        elif float(sp_last.percent) < float(op_last.percent):
            winner_port = int(match_spec.agent_port)
        elif float(sp_last.percent) > float(op_last.percent):
            winner_port = 1 - int(match_spec.agent_port)
        print(
            f"[rl_env] winner fallback ({end_reason}) seed={match_spec.seed} w={match_spec.worker_id} "
            f"opp={match_spec.opponent_type}:{match_spec.opponent} ig={ig_count} "
            f"stocks={sp_last.stocks}/{op_last.stocks} pct={sp_last.percent:.1f}/{op_last.percent:.1f} "
            f"inferred_winner={winner_port}",
            flush=True,
        )

    won = (winner_port == match_spec.agent_port) if winner_port is not None else None
    if pending_step and buf_done:
        buf_done[-1] = 1.0
        buf_rew[-1] += tracker.terminal_bonus(won)

    stats = tracker.summary(won, last_ig_state)
    stats.update({
        "end_reason": end_reason,
        "elapsed_s": round(elapsed, 2),
        "fps": round(ig_count / elapsed, 1),
        "opponent": match_spec.opponent,
        "opponent_type": match_spec.opponent_type,
        "cpu_level": int(match_spec.cpu_level),
        "stage": match_spec.stage,
        "seed": int(match_spec.seed),
        "agent_port": int(match_spec.agent_port),
        "rl_steps": len(buf_ab),
    })

    if not buf_ab:
        return {"chunks": [], "stats": stats}

    ep: Dict[str, np.ndarray] = {
        "cont": np.asarray(buf_cont, dtype=np.float32),
        "self_status": np.asarray(buf_ss, dtype=np.int64),
        "self_status_id": np.asarray(buf_ssid, dtype=np.int64),
        "opp_status": np.asarray(buf_os, dtype=np.int64),
        "self_motion": np.asarray(buf_sm, dtype=np.int64),
        "opp_motion": np.asarray(buf_om, dtype=np.int64),
        "self_char": np.asarray(buf_sc, dtype=np.int64),
        "opp_char": np.asarray(buf_oc, dtype=np.int64),
        "stage_idx": np.asarray(buf_st, dtype=np.int64),
        "prev_btn": np.asarray(buf_pb, dtype=np.int64),
        "prev_main": np.asarray(buf_pm, dtype=np.int64),
        "prev_cstick": np.asarray(buf_pc, dtype=np.int64),
        "act_btn": np.asarray(buf_ab, dtype=np.int64),
        "act_main": np.asarray(buf_am, dtype=np.int64),
        "act_cstick": np.asarray(buf_ac, dtype=np.int64),
        "logps": np.asarray(buf_lp, dtype=np.float32),
        "values": np.asarray(buf_val, dtype=np.float32),
        "rewards": np.asarray(buf_rew, dtype=np.float32),
        "dones": np.asarray(buf_done, dtype=np.float32),
        "hx_seq": np.asarray(buf_hx, dtype=np.float32),
    }
    ep["ref_hx_seq"] = _collect_ref_hx_sequence(ref_actor, ep, chunk_len=chunk_len)
    chunks = compute_gae_and_chunk(ep, chunk_len=chunk_len, gamma=gamma, gae_lambda=gae_lambda)
    return {"chunks": chunks, "stats": stats}


__all__ = [
    "RewardConfig",
    "MatchSpec",
    "RewardTracker",
    "compute_gae_and_chunk",
    "collect_episode_worker",
]

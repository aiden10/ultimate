#!/usr/bin/env python3
"""Live inference agent & evaluator for OpenSmash-Ultimate (headless batch & windowed human play).

Melee build-log safeguards enforced by default:
  * Strictly gates GRU updates on ``match_state == MatchState.IN_GAME`` (never feeds menus/countdowns).
  * Unbiased stochastic autoregressive sampling at ``temperature=1.0`` (breaks prev_action neutral deadlock).
  * Matches ``reaction_delay_frames`` FIFO deque (0 for BC, 12 for RL).
  * Tracks offstage air-dodges/min separately from onstage air-dodges/min.
  * Sets ``torch.set_num_threads(1)`` in worker/eval mode to prevent CPU contention.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np
import torch

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate import ActionFlags, ControlMode, Console, GameState, MatchState  # noqa: E402
from libultimate.console import build_debug_match, default_multi_menu_sequence  # noqa: E402
from libultimate.controller import Controller, ControllerAction  # noqa: E402
from libultimate.replay import (  # noqa: E402
    ReplayValidationError,
    episode_from_states,
    save_raw_episode,
    validate_raw_episode,
)

from .constants import compute_is_offstage  # noqa: E402
from .encoding import (  # noqa: E402
    CSTICK_CLASS_TO_XY,
    ESCAPE_AIR_STATUS_ID,
    EncodingSpec,
    encode_live_frame,
)
from .model import UltimateBCModel, load_bc_checkpoint  # noqa: E402


def make_split_obs_state(self_state: GameState, opp_state: GameState, self_port: int) -> GameState:
    """Combine undelayed self player state with delayed opponent player state."""
    if self_state is opp_state:
        return self_state
    p0 = self_state.players[0] if self_port == 0 else opp_state.players[0]
    p1 = self_state.players[1] if self_port == 1 else opp_state.players[1]
    return GameState(
        frame=self_state.frame,
        match_id=self_state.match_id,
        match_state=self_state.match_state,
        stage_id=self_state.stage_id,
        winner_port=self_state.winner_port,
        worker_id=self_state.worker_id,
        players=(p0, p1),
    )


class LiveUltimateAgent:
    """Stateful single-frame policy wrapper carrying GRU ``hx`` and ``prev_action``."""

    def __init__(
        self,
        model: UltimateBCModel,
        spec: EncodingSpec,
        *,
        device: str | torch.device = "cpu",
        temperature: float = 1.0,
        sample_buttons: bool = True,
        sample_main: bool = True,
        sample_cstick: bool = True,
        reaction_delay_frames: int = 0,
        self_delay_frames: Optional[int] = None,
        opp_delay_frames: Optional[int] = None,
    ):
        self.model = model
        self.model.eval()
        self.spec = spec
        self.device = torch.device(device)
        self.temperature = float(temperature)
        self.sample_buttons = bool(sample_buttons)
        self.sample_main = bool(sample_main)
        self.sample_cstick = bool(sample_cstick)
        self.reaction_delay_frames = max(0, int(reaction_delay_frames))
        self.self_delay_frames = self.reaction_delay_frames if self_delay_frames is None else max(0, int(self_delay_frames))
        self.opp_delay_frames = self.reaction_delay_frames if opp_delay_frames is None else max(0, int(opp_delay_frames))
        self.include_platforms = int(model.encoder.cont_dim) >= 54

        self._hx: Optional[torch.Tensor] = None
        self._match_id: Optional[int] = None
        self._delay_queue: Deque[GameState] = collections.deque()
        self._opp_delay_queue: Deque[GameState] = collections.deque()
        self._prev_btn: int = spec.btn_pad_idx
        self._prev_main: int = spec.main_pad_idx
        self._prev_cstick: int = spec.cstick_pad_idx

    def reset(self, match_id: Optional[int] = None) -> None:
        self._hx = None
        self._match_id = match_id
        self._delay_queue.clear()
        self._opp_delay_queue.clear()
        self._prev_btn = self.spec.btn_pad_idx
        self._prev_main = self.spec.main_pad_idx
        self._prev_cstick = self.spec.cstick_pad_idx

    def step(self, state: GameState, self_port: int = 0) -> Optional[ControllerAction]:
        if int(state.match_id) != self._match_id:
            self.reset(int(state.match_id))

        # Strictly gate GRU updates on IN_GAME (Melee §4 lesson).
        if int(state.match_state) != int(MatchState.IN_GAME):
            return None

        # Split delay (self_delay=0f proprioception, opp_delay=10-12f reaction time) or uniform FIFO.
        if self.self_delay_frames == self.opp_delay_frames:
            self._delay_queue.append(state)
            if len(self._delay_queue) <= self.self_delay_frames:
                return ControllerAction(mode=int(ControlMode.OVERRIDE))
            obs_state = self._delay_queue.popleft()
        else:
            if self.self_delay_frames == 0:
                self_st = state
            else:
                self._delay_queue.append(state)
                self_st = self._delay_queue[0] if len(self._delay_queue) <= self.self_delay_frames else self._delay_queue.popleft()
            if self.opp_delay_frames == 0:
                opp_st = state
            else:
                self._opp_delay_queue.append(state)
                opp_st = self._opp_delay_queue[0] if len(self._opp_delay_queue) <= self.opp_delay_frames else self._opp_delay_queue.popleft()
            obs_state = make_split_obs_state(self_st, opp_st, self_port)

        enc = encode_live_frame(obs_state, self_port, self.spec, include_platforms=self.include_platforms)
        obs = {
            "cont": torch.from_numpy(enc["cont"]).to(self.device).view(1, 1, -1),
            "self_status": torch.tensor([[enc["self_status"]]], dtype=torch.long, device=self.device),
            "opp_status": torch.tensor([[enc["opp_status"]]], dtype=torch.long, device=self.device),
            "self_motion": torch.tensor([[enc["self_motion"]]], dtype=torch.long, device=self.device),
            "opp_motion": torch.tensor([[enc["opp_motion"]]], dtype=torch.long, device=self.device),
            "self_char": torch.tensor([[enc["self_char"]]], dtype=torch.long, device=self.device),
            "opp_char": torch.tensor([[enc["opp_char"]]], dtype=torch.long, device=self.device),
            "stage_idx": torch.tensor([[enc["stage_idx"]]], dtype=torch.long, device=self.device),
            "prev_btn": torch.tensor([[self._prev_btn]], dtype=torch.long, device=self.device),
            "prev_main": torch.tensor([[self._prev_main]], dtype=torch.long, device=self.device),
            "prev_cstick": torch.tensor([[self._prev_cstick]], dtype=torch.long, device=self.device),
        }
        if self._hx is None:
            self._hx = self.model.init_hidden(1, self.device)

        btn_idx, main_idx, cs_idx, self._hx = self.model.act_step(
            obs, self._hx,
            temperature=self.temperature,
            sample_buttons=self.sample_buttons,
            sample_main=self.sample_main,
            sample_cstick=self.sample_cstick,
        )
        self._prev_btn = btn_idx
        self._prev_main = main_idx
        self._prev_cstick = cs_idx

        btn_mask = self.spec.decode_button_combo(btn_idx)
        sx, sy = self.spec.decode_main_stick(main_idx)
        cx, cy = CSTICK_CLASS_TO_XY[cs_idx]
        return ControllerAction(
            mode=int(ControlMode.OVERRIDE),
            buttons=btn_mask,
            stick_x=sx, stick_y=sy,
            cstick_x=cx, cstick_y=cy,
        )


def _compute_match_stats(states: List[GameState], agent_port: int) -> Dict[str, float]:
    ig = [s for s in states if int(s.match_state) == int(MatchState.IN_GAME)]
    if not ig:
        return {}
    opp_port = 1 - agent_port
    dmg_dealt = 0.0
    dmg_taken = 0.0
    sds = 0
    offstage_ad = 0
    onstage_ad = 0
    btn_press_frames = 0
    guard_frames = 0
    atk_air_frames = 0
    spec_lw_frames = 0
    s3_frames = 0
    s4_frames = 0
    cliff_wait_exits = 0
    cliff_climb_exits = 0
    cliff_attack_exits = 0
    cliff_roll_exits = 0
    cliff_jump_exits = 0
    cliff_drop_exits = 0
    smash_ids = {45, 46, 47, 48, 49, 50, 51, 52, 53}
    in_smash = False
    smash_opp_dmg = 0.0
    smash_shd_hit = False
    smash_opp_ko = False
    consec_whiff = 0
    last_whiff_i = -10**9
    whiff_smash_count = 0
    max_whiff_streak = 0
    last_dmg_frame = -10**9
    prev_self_st = -1
    prev_self_stk = int(ig[0].players[agent_port].stocks)
    prev_opp_stk = int(ig[0].players[opp_port].stocks)
    prev_self_pct = float(ig[0].players[agent_port].percent)
    prev_opp_pct = float(ig[0].players[opp_port].percent)
    prev_opp_shd = float(ig[0].players[opp_port].shield_hp)

    for i, s in enumerate(ig):
        sp = s.players[agent_port]
        op = s.players[opp_port]
        d_opp = float(op.percent) - prev_opp_pct
        d_self = float(sp.percent) - prev_self_pct
        cur_opp_stk = int(op.stocks)
        cur_opp_shd = float(op.shield_hp)
        if d_opp > 0.1 and cur_opp_stk == prev_opp_stk:
            dmg_dealt += d_opp
        if d_self > 0.1:
            dmg_taken += d_self
            last_dmg_frame = i
        if int(sp.ctrl.buttons) != 0:
            btn_press_frames += 1
        sid = int(sp.status_id)
        if sid == 28:
            guard_frames += 1
        elif sid == 54:
            atk_air_frames += 1
        elif sid == 479:
            spec_lw_frames += 1
        elif sid == 45:
            s3_frames += 1
        elif sid == 48:
            s4_frames += 1

        if prev_self_st == 118 and sid != 118:
            cliff_wait_exits += 1
            if sid == 119:
                cliff_climb_exits += 1
            elif sid == 120:
                cliff_attack_exits += 1
            elif sid == 121:
                cliff_roll_exits += 1
            elif sid in (122, 123):
                cliff_jump_exits += 1
            else:
                cliff_drop_exits += 1

        in_smash_now = sid in smash_ids
        if in_smash or in_smash_now:
            if d_opp > 0.0 and cur_opp_stk == prev_opp_stk:
                smash_opp_dmg += d_opp
            if cur_opp_stk < prev_opp_stk:
                smash_opp_ko = True
            if int(op.status_id) == 30 or (prev_opp_shd - cur_opp_shd) > 1.5:
                smash_shd_hit = True
        if in_smash and not in_smash_now:
            if smash_opp_dmg > 0.5 or smash_shd_hit or smash_opp_ko:
                consec_whiff = 0
            else:
                consec_whiff = (consec_whiff + 1) if (i - last_whiff_i) <= 150 else 1
                last_whiff_i = i
                whiff_smash_count += 1
                if consec_whiff > max_whiff_streak:
                    max_whiff_streak = consec_whiff
            smash_opp_dmg = 0.0
            smash_shd_hit = False
            smash_opp_ko = False
        elif not in_smash and in_smash_now:
            smash_opp_dmg = 0.0
            smash_shd_hit = False
            smash_opp_ko = False
        in_smash = in_smash_now

        offstage = compute_is_offstage(sp, s.stage_id)
        if int(sp.status_id) == ESCAPE_AIR_STATUS_ID and prev_self_st != ESCAPE_AIR_STATUS_ID:
            if offstage:
                offstage_ad += 1
            else:
                onstage_ad += 1

        if int(sp.stocks) < prev_self_stk:
            if (i - last_dmg_frame) > 180 or prev_self_pct < 60.0:
                sds += 1
        prev_self_st = sid
        prev_self_stk = int(sp.stocks)
        prev_opp_stk = cur_opp_stk
        prev_self_pct = float(sp.percent)
        prev_opp_pct = float(op.percent)
        prev_opp_shd = cur_opp_shd

    minutes = max(1e-6, len(ig) / 3600.0)
    last = ig[-1]
    saw_results = False
    winner = -1
    for s in reversed(states):
        if int(s.match_state) == int(MatchState.RESULTS):
            saw_results = True
            winner = int(s.winner_port)
            break
    if saw_results and winner in (0, 1):
        end_reason = "results_valid"
    elif len(ig) < 300:
        end_reason = "short_abort"
    elif saw_results:
        end_reason = "results_neg1"
    else:
        end_reason = "no_results_timeout"

    winner_inferred = False
    if winner not in (0, 1) and len(ig) >= 300:
        sp_last = last.players[agent_port]
        op_last = last.players[opp_port]
        if int(sp_last.stocks) > int(op_last.stocks):
            winner = agent_port
        elif int(sp_last.stocks) < int(op_last.stocks):
            winner = opp_port
        elif float(sp_last.percent) < float(op_last.percent):
            winner = agent_port
        elif float(sp_last.percent) > float(op_last.percent):
            winner = opp_port
        winner_inferred = winner in (0, 1)
        print(
            f"[eval_live] winner fallback ({end_reason}) ig={len(ig)} "
            f"stocks={sp_last.stocks}/{op_last.stocks} pct={sp_last.percent:.1f}/{op_last.percent:.1f} "
            f"inferred_winner={winner if winner in (0, 1) else None}",
            flush=True,
        )

    return {
        "frames": float(len(ig)),
        "won": 1.0 if winner == agent_port else 0.0,
        "end_reason": end_reason,
        "winner_inferred": winner_inferred,
        "self_stocks": float(last.players[agent_port].stocks),
        "opp_stocks": float(last.players[opp_port].stocks),
        "dmg_dealt": dmg_dealt,
        "dmg_taken": dmg_taken,
        "sds": float(sds),
        "offstage_ad_per_min": offstage_ad / minutes,
        "onstage_ad_per_min": onstage_ad / minutes,
        "btn_press_rate": btn_press_frames / max(1, len(ig)),
        "guard_pct": 100.0 * guard_frames / max(1, len(ig)),
        "atk_air_pct": 100.0 * atk_air_frames / max(1, len(ig)),
        "spec_lw_pct": 100.0 * spec_lw_frames / max(1, len(ig)),
        "s3_pct": 100.0 * s3_frames / max(1, len(ig)),
        "s4_pct": 100.0 * s4_frames / max(1, len(ig)),
        "whiff_smash_count": float(whiff_smash_count),
        "max_whiff_streak": float(max_whiff_streak),
        "cliff_wait_exits": float(cliff_wait_exits),
        "cliff_climb_exits": float(cliff_climb_exits),
        "cliff_attack_exits": float(cliff_attack_exits),
        "cliff_roll_exits": float(cliff_roll_exits),
        "cliff_jump_exits": float(cliff_jump_exits),
        "cliff_drop_exits": float(cliff_drop_exits),
        "cliff_climb_pct": 100.0 * cliff_climb_exits / max(1, cliff_wait_exits),
        "cliff_attack_pct": 100.0 * cliff_attack_exits / max(1, cliff_wait_exits),
        "cliff_roll_pct": 100.0 * cliff_roll_exits / max(1, cliff_wait_exits),
        "cliff_jump_pct": 100.0 * cliff_jump_exits / max(1, cliff_wait_exits),
        "cliff_drop_pct": 100.0 * cliff_drop_exits / max(1, cliff_wait_exits),
    }


def _save_human_replay(
    buf: List[GameState],
    *,
    record_dir: Path,
    agent_port: int,
    checkpoint_path: str,
    stock: int,
    time_minutes: int,
    elapsed_wall_sec: float = 0.0,
    is_human: bool = True,
) -> Optional[Path]:
    """Save a recorded match (human vs AI or eval) into the canonical schema v1 .npz format."""
    if not buf:
        return None
    record_dir.mkdir(parents=True, exist_ok=True)
    opp_port = 1 - int(agent_port)
    p_types = ["ai", "human" if is_human else "cpu"]
    if agent_port == 1:
        p_types.reverse()
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    mid = int(buf[0].match_id)
    fname = f"{'human' if is_human else 'eval'}_{ts}_m{mid:04d}.npz"
    out_path = record_dir / fname
    ep = episode_from_states(
        buf,
        worker_id=int(buf[0].worker_id),
        match_index=mid,
        target_port=opp_port if is_human else agent_port,
        p1_type=p_types[0],
        p2_type=p_types[1],
        p1_cpu=0 if p_types[0] != "cpu" else 9,
        p2_cpu=0 if p_types[1] != "cpu" else 9,
        stock=int(stock),
        time_minutes=int(time_minutes),
        items="off",
        hazards="off",
        elapsed_wall_sec=elapsed_wall_sec,
        extra_meta={
            "source": "human_vs_ai" if is_human else "eval_vs_cpu",
            "ai_checkpoint": str(checkpoint_path),
            "ai_port": int(agent_port),
            "human_port": int(opp_port) if is_human else -1,
        },
    )
    try:
        validate_raw_episode(ep, min_frames=300, require_winner=True, require_active_inputs=False)
    except ReplayValidationError as exc:
        print(f"[record] skipped match#{mid}: {exc}", flush=True)
        return None
    saved = save_raw_episode(out_path, ep)
    print(f"[record] saved {saved} ({int(ep['frame'].shape[0])} frames, target_port={opp_port if is_human else agent_port})", flush=True)
    return saved


def run_eval(args) -> Dict[str, float]:
    torch.set_num_threads(1)
    onnx_path = getattr(args, "onnx_path", None)
    use_onnx = bool(onnx_path and Path(onnx_path).is_file())
    self_delay = int(args.delay if args.self_delay is None else args.self_delay)
    opp_delay = int(args.delay if args.opp_delay is None else args.opp_delay)
    temp = float(args.temperature)

    if use_onnx:
        from .onnx_policy import OnnxStepPolicy

        _ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        spec = EncodingSpec(_ck["encoding_spec"])
        arch = _ck.get("arch", {}) or {}
        mcfg = _ck.get("model_config", {}) or {}
        include_plats = int(mcfg.get("cont_dim", 48)) >= 54
        ort_pol = OnnxStepPolicy(
            onnx_path,
            num_layers=int(arch.get("num_layers", 2)),
            hidden_dim=int(arch.get("hidden_dim", 384)),
            intra_threads=1,
            seed=int(args.seed_base),
        )
        ort_hx = ort_pol.init_hidden()
        delay_q: Deque[GameState] = collections.deque()
        opp_q: Deque[GameState] = collections.deque()
        prev_btn = spec.btn_pad_idx
        prev_main = spec.main_pad_idx
        prev_cs = spec.cstick_pad_idx
        agent = None
        print(f"[eval] using ONNX Runtime: {onnx_path} (platforms={include_plats}, self={self_delay}f/opp={opp_delay}f)", flush=True)
    else:
        model, spec, _ckpt = load_bc_checkpoint(args.checkpoint, device=args.device)
        agent = LiveUltimateAgent(
            model, spec,
            device=args.device,
            temperature=temp,
            sample_buttons=bool(args.sample_buttons),
            sample_main=bool(args.sample),
            sample_cstick=bool(args.sample_cstick),
            reaction_delay_frames=int(args.delay),
            self_delay_frames=args.self_delay,
            opp_delay_frames=args.opp_delay,
        )
        ort_pol = None
        ort_hx = None
        delay_q = collections.deque()
        opp_q = collections.deque()
        prev_btn = prev_main = prev_cs = 0
        include_plats = False

    n = int(args.matches)
    agent_port = int(getattr(args, "agent_port", 0))
    if agent_port not in (0, 1):
        raise ValueError(f"agent_port must be 0 or 1, got {agent_port}")
    if args.human:
        p1_type = "human"
        p2_type = "human"
        p1_name = args.fighter if agent_port == 0 else args.opponent
        p2_name = args.opponent if agent_port == 0 else args.fighter
    else:
        p1_type = "human" if agent_port == 0 else "cpu"
        p2_type = "human" if agent_port == 1 else "cpu"
        p1_name = args.fighter if agent_port == 0 else args.opponent
        p2_name = args.opponent if agent_port == 0 else args.fighter
    extra_match: Dict[str, str] = {}
    if getattr(args, "tag1", None) is not None:
        extra_match["tag1"] = str(int(args.tag1))
    if getattr(args, "tag2", None) is not None:
        extra_match["tag2"] = str(int(args.tag2))
    match_lines = [
        build_debug_match(
            p1_name, p2_name,
            p1_type=p1_type, p2_type=p2_type,
            cpu=int(args.cpu_level), cpu1=int(args.cpu_level), cpu2=int(args.cpu_level),
            stage=args.stage, stock=int(args.stock), time_minutes=int(args.time_minutes),
            items="off", hazards="off",
            extra={**extra_match, "seed": str(int(args.seed_base) + i)},
        )
        for i in range(n)
    ]

    headless = not bool(args.human or args.windowed)
    record_dir = Path(args.record_dir) if getattr(args, "record_dir", None) else None
    match_states_buf: Dict[int, List[GameState]] = {}
    match_t0: Dict[int, float] = {}
    all_stats: List[Dict[str, float]] = []

    def _policy(st: GameState):
        nonlocal ort_hx, prev_btn, prev_main, prev_cs
        mid = int(st.match_id)
        if mid not in match_t0:
            match_t0[mid] = time.monotonic()
        match_states_buf.setdefault(mid, []).append(st)
        if not use_onnx:
            assert agent is not None
            act = agent.step(st, self_port=agent_port)
            if act is None:
                return None
            ctrl = Controller()
            ctrl.set(agent_port, act)
            return ctrl
        assert ort_pol is not None
        if int(st.match_state) != int(MatchState.IN_GAME):
            ort_hx = ort_pol.init_hidden()
            delay_q.clear()
            opp_q.clear()
            prev_btn = spec.btn_pad_idx
            prev_main = spec.main_pad_idx
            prev_cs = spec.cstick_pad_idx
            return None
        if self_delay == opp_delay:
            delay_q.append(st)
            if len(delay_q) <= self_delay:
                ctrl = Controller()
                ctrl.set(agent_port, ControllerAction(mode=int(ControlMode.OVERRIDE)))
                return ctrl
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
                opp_q.append(st)
                opp_st = opp_q[0] if len(opp_q) <= opp_delay else opp_q.popleft()
            obs_state = make_split_obs_state(self_st, opp_st, agent_port)
        enc = encode_live_frame(obs_state, agent_port, spec, include_platforms=include_plats)
        b_idx, m_idx, c_idx, _, _, ort_hx = ort_pol.act_step_rl(
            enc, prev_btn, prev_main, prev_cs, ort_hx,
            temperature=temp,
            sample_buttons=bool(args.sample_buttons),
            sample_main=bool(args.sample),
            sample_cstick=bool(args.sample_cstick),
        )
        prev_btn, prev_main, prev_cs = b_idx, m_idx, c_idx
        sx, sy = spec.decode_main_stick(m_idx)
        cx, cy = CSTICK_CLASS_TO_XY[c_idx]
        ctrl = Controller()
        ctrl.set(agent_port, ControllerAction(
            mode=int(ControlMode.OVERRIDE),
            buttons=spec.decode_button_combo(b_idx),
            stick_x=sx, stick_y=sy, cstick_x=cx, cstick_y=cy,
        ))
        return ctrl

    def _on_end(rec) -> None:
        buf = match_states_buf.pop(rec.match_id, [])
        elapsed = time.monotonic() - match_t0.pop(rec.match_id, time.monotonic())
        if record_dir is not None and buf:
            _save_human_replay(
                buf,
                record_dir=record_dir,
                agent_port=agent_port,
                checkpoint_path=str(args.checkpoint),
                stock=int(args.stock),
                time_minutes=int(args.time_minutes),
                elapsed_wall_sec=elapsed,
                is_human=bool(args.human),
            )
        st = _compute_match_stats(buf, agent_port)
        if st:
            all_stats.append(st)
            print(
                f"[eval] match#{rec.match_id} won={int(st['won'])} "
                f"dmg={st['dmg_dealt']:.1f}/{st['dmg_taken']:.1f} sds={int(st['sds'])} "
                f"off_ad/m={st['offstage_ad_per_min']:.2f} on_ad/m={st['onstage_ad_per_min']:.2f} "
                f"btn_rate={st['btn_press_rate']:.3f}",
                flush=True,
            )

    console = Console(worker_id=int(args.worker_id), ssbu_ai_root=AI_ROOT, read_timeout=None, connect_timeout=180.0)
    try:
        console.serve_matches(
            _policy,
            matches=match_lines,
            max_matches=n,
            seq=default_multi_menu_sequence(n),
            shutdown_on_last_results=headless,
            on_match_end=_on_end,
            launch_kwargs={
                "headless": headless,
                "fast_forward": headless,
                "mute": headless,
                "renderer": "null" if headless else "auto",
                "skip_movies": 30,
            },
        )
    finally:
        console.close(terminate=True)

    if not all_stats:
        return {}
    agg = {
        k: float(np.mean([float(s[k]) for s in all_stats]))
        for k, v in all_stats[0].items()
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
    }
    ratio = agg["dmg_dealt"] / max(1e-6, agg["dmg_taken"])
    print(
        f"[eval] SUMMARY ({len(all_stats)} matches vs Lv.{args.cpu_level} {args.opponent} on {args.stage}): "
        f"win={agg['won']:.2%} dmg={agg['dmg_dealt']:.1f}/{agg['dmg_taken']:.1f} ({ratio:.2f}x) "
        f"sds={agg['sds']:.2f} off_ad/m={agg['offstage_ad_per_min']:.2f} "
        f"on_ad/m={agg['onstage_ad_per_min']:.2f} btn_rate={agg['btn_press_rate']:.3f}",
        flush=True,
    )
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": agg, "matches": all_stats}, indent=2), encoding="utf-8")
    return agg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--onnx-path", default=None, help="optional ONNX sidecar for smooth 60 FPS live inference")
    ap.add_argument("--fighter", default="ganon")
    ap.add_argument("--opponent", default="lucina")
    ap.add_argument("--cpu-level", type=int, default=5)
    ap.add_argument("--stage", default="end")
    ap.add_argument("--stock", type=int, default=3)
    ap.add_argument("--time-minutes", type=int, default=7)
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=1001)
    ap.add_argument("--delay", type=int, default=0, help="reaction_delay_frames (0 for BC, 12 for RL)")
    ap.add_argument("--self-delay", type=int, default=None, help="optional split-delay for self state (e.g. 0)")
    ap.add_argument("--opp-delay", type=int, default=None, help="optional split-delay for opponent state (e.g. 12)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no-sample", dest="sample", action="store_false")
    ap.add_argument("--no-sample-buttons", dest="sample_buttons", action="store_false")
    ap.add_argument("--no-sample-cstick", dest="sample_cstick", action="store_false")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--human", action="store_true")
    ap.add_argument("--agent-port", type=int, default=0, choices=(0, 1), help="port controlled by AI (0=P1, 1=P2)")
    ap.add_argument("--tag1", type=int, default=None, help="Smash name tag slot (1-based, 0=none) for Player 1")
    ap.add_argument("--tag2", type=int, default=None, help="Smash name tag slot (1-based, 0=none) for Player 2")
    ap.add_argument("--record-dir", default=None, help="save recorded matches as schema v1 .npz replays here")
    ap.add_argument("--worker-id", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

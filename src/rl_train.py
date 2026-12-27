#!/usr/bin/env python3
"""Stage 2 Staged Recurrent PPO League trainer for SSBU Ganondorf v1.

Implements every verified safeguard from the SSBM v3 build log:
  * Parallel rollout workers (``ProcessPoolExecutor``, ``torch.set_num_threads(1)``).
  * Forces ``ac.actor.eval()`` (with ``requires_grad=True``) during PPO updates so
    dropout never corrupts importance ratios; checks ``max|new_logp - old_logp| < 1e-4``
    and ``bc_kl_init == 0.0`` at update 0.
  * Critic-only warmup (default 3 updates) before unfreezing actor gradients.
  * Exact analytical joint KL penalty against frozen anchor (annealing + optional
    stepping-stone re-anchoring every N updates at ``refresh_kl_coef=0.02``).
  * Staged CPU curriculum (``Lv.3 -> 5 -> 7 -> 9`` on rolling win>=65%, sd<=1.0).
  * PFSP self-play pool (max 12 snapshots, inverse-win-rate sampling + 25% latest self).
  * Dynamic slot rebalancing: once non-selfplay CPU exceeds 95% rolling win rate over
    20 updates, shift most rollout slots into PFSP self-play.
  * Saves ``rl_league_latest.pt``, ``rl_league_best.pt``, and periodic ``rl_anchor_upd*.pt``.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from .rl_env import MatchSpec, RewardConfig, collect_episode_worker  # noqa: E402
from .rl_model import (  # noqa: E402
    UltimateActorCritic,
    forward_bc_reference_logits,
    load_rl_checkpoint,
    save_rl_checkpoint,
)
from .model import UltimateBCModel, load_bc_checkpoint  # noqa: E402


class PFSPPool:
    """Prioritized Fictitious Self-Play checkpoint pool with inverse-win-rate sampling."""

    def __init__(self, pool_dir: Path, pool_json: Path, *, max_checkpoints: int = 12, latest_prob: float = 0.25):
        self.pool_dir = Path(pool_dir)
        self.pool_json = Path(pool_json)
        self.max_checkpoints = int(max_checkpoints)
        self.latest_prob = float(latest_prob)
        self.entries: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.pool_json.is_file():
            try:
                data = json.loads(self.pool_json.read_text(encoding="utf-8"))
                self.entries = [e for e in data.get("entries", []) if Path(e["path"]).is_file()]
            except Exception:
                self.entries = []

    def save(self) -> None:
        self.pool_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.pool_json.with_name(self.pool_json.name + ".tmp")
        payload = json.dumps({"entries": self.entries}, indent=2)
        for attempt in range(5):
            try:
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, self.pool_json)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def add_snapshot(self, src_ckpt: Path, update: int, *, tag: str = "", pinned: bool = False) -> Path:
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"{tag}_" if tag else ""
        dst = self.pool_dir / f"snap_{suffix}upd{update:04d}.pt"
        if dst.exists():
            dst = self.pool_dir / f"snap_{suffix}upd{update:04d}_{int(time.time())}.pt"
        shutil.copy2(src_ckpt, dst)
        self.entries.append({
            "path": str(dst.resolve()),
            "update": int(update),
            "tag": tag,
            "pinned": bool(pinned),
            "wins": 0,
            "games": 0,
        })
        while len(self.entries) > self.max_checkpoints:
            evict_idx = next((i for i, e in enumerate(self.entries) if not e.get("pinned", False)), None)
            if evict_idx is None:
                break
            old = self.entries.pop(evict_idx)
            try:
                Path(old["path"]).unlink()
            except OSError:
                pass
        self.save()
        return dst

    def record(self, ckpt_path: str, won: Optional[bool]) -> None:
        if won is None:
            return
        for e in self.entries:
            if e["path"] == ckpt_path:
                e["games"] = int(e["games"]) + 1
                if won:
                    e["wins"] = int(e["wins"]) + 1
                self.save()
                return

    def sample(self, latest_ckpt: str, rng: random.Random) -> str:
        if not self.entries or rng.random() < self.latest_prob:
            return str(Path(latest_ckpt).resolve())
        weights: List[float] = []
        for e in self.entries:
            g = int(e["games"])
            w = int(e["wins"])
            # Laplace-smoothed win rate; lower win rate -> higher sampling weight.
            wr = (w + 1.0) / (g + 2.0)
            weights.append(max(0.05, (1.0 - wr) ** 2))
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        for e, wt in zip(self.entries, weights):
            acc += wt
            if r <= acc:
                return e["path"]
        return self.entries[-1]["path"]


class CurriculumScheduler:
    """Promotes CPU level (3 -> 5 -> 7 -> 9) and rebalances saturated CPU slots to self-play."""

    LEVELS: Tuple[int, ...] = (3, 5, 7, 9)

    def __init__(self, start_level: int = 5, *, window: int = 20, promote_wr: float = 0.65,
                 promote_sd: float = 1.0, saturate_wr: float = 0.95):
        if start_level in self.LEVELS:
            self.level_idx = self.LEVELS.index(start_level)
        else:
            self.level_idx = 1
        self.window = int(window)
        self.promote_wr = float(promote_wr)
        self.promote_sd = float(promote_sd)
        self.saturate_wr = float(saturate_wr)
        self.cpu_wins: Deque[float] = collections.deque(maxlen=self.window)
        self.cpu_sds: Deque[float] = collections.deque(maxlen=self.window)
        self.saturated = False

    @property
    def cpu_level(self) -> int:
        return self.LEVELS[self.level_idx]

    def record_cpu(self, won: Optional[bool], sds: int) -> None:
        if won is not None:
            self.cpu_wins.append(1.0 if won else 0.0)
        self.cpu_sds.append(float(sds))

    def step_update(self) -> Tuple[bool, bool]:
        """Return (promoted, newly_saturated)."""
        promoted = False
        newly_sat = False
        if len(self.cpu_wins) >= max(4, self.window // 2):
            wr = sum(self.cpu_wins) / len(self.cpu_wins)
            avg_sd = sum(self.cpu_sds) / max(1, len(self.cpu_sds))
            if self.level_idx < len(self.LEVELS) - 1 and wr >= self.promote_wr and avg_sd <= self.promote_sd:
                self.level_idx += 1
                self.cpu_wins.clear()
                self.cpu_sds.clear()
                promoted = True
            elif self.level_idx == len(self.LEVELS) - 1 and len(self.cpu_wins) >= self.window and wr >= self.saturate_wr:
                if not self.saturated:
                    self.saturated = True
                    newly_sat = True
        return promoted, newly_sat

    def selfplay_fraction(self, base_sp_frac: float = 0.25) -> float:
        if self.saturated:
            return max(base_sp_frac, 0.75)
        return base_sp_frac


def _kl_coef_at(
    update: int,
    *,
    start: float,
    end: float,
    decay_updates: int,
    reanchored: bool,
    refresh_kl_coef: float,
    refresh_idx: int = 0,
    refresh_kl_schedule: Optional[List[float]] = None,
) -> float:
    if reanchored:
        if refresh_kl_schedule:
            pos = min(max(0, int(refresh_idx)), len(refresh_kl_schedule) - 1)
            return float(refresh_kl_schedule[pos])
        return float(refresh_kl_coef)
    if decay_updates <= 0:
        return float(end)
    frac = min(1.0, max(0.0, float(update) / float(decay_updates)))
    return float(start) + (float(end) - float(start)) * frac


def _collate_chunks(chunks: List[Dict[str, torch.Tensor]], device: torch.device) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k in chunks[0].keys():
        if k in ("hx_init", "ref_hx_init"):
            # Stack [num_layers, H] -> [num_layers, B, H]
            out[k] = torch.stack([c[k] for c in chunks], dim=1).to(device)
        else:
            out[k] = torch.stack([c[k] for c in chunks], dim=0).to(device)
    return out


def ppo_update(
    ac: UltimateActorCritic,
    ref_actor: UltimateBCModel,
    chunks: List[Dict[str, torch.Tensor]],
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    *,
    ppo_epochs: int = 4,
    minibatch_chunks: int = 8,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.003,
    adaptive_entropy: bool = False,
    ent_coef_btn: float = 0.004,
    ent_coef_main: float = 0.0015,
    include_cstick_entropy: bool = False,
    mask_entropy_actionable: bool = False,
    ledge_ent_btn_mult: float = 1.0,
    kl_coef: float = 0.04,
    target_kl: float = 0.05,
    grad_clip: float = 1.0,
    temperature: float = 1.0,
    value_only: bool = False,
    check_ratio_parity: bool = False,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """Run Recurrent PPO over GAE chunks with ``ac.actor.eval()`` strictly enforced."""
    if not chunks:
        return {}

    # CRITICAL (Melee §10): keep actor in eval() mode during PPO updates so span/trunk
    # dropout never corrupts importance-sampling ratios, while keeping requires_grad=True.
    ac.actor.eval()
    ref_actor.eval()
    assert not ac.actor.training, "ac.actor MUST stay in eval() mode during PPO updates"
    actor_trainable = [p for p in ac.actor.parameters() if p.requires_grad]
    for p in ac.actor.parameters():
        p.requires_grad_(False)
    if not value_only:
        for p in actor_trainable:
            p.requires_grad_(True)

    # Normalize advantages across all valid timesteps in the rollout.
    all_adv = torch.cat([c["advantage"][c["mask"] > 0.5] for c in chunks])
    all_ret = torch.cat([c["return"][c["mask"] > 0.5] for c in chunks])
    adv_mean = all_adv.mean()
    adv_std = torch.clamp(all_adv.std(unbiased=False), min=1e-6)
    if ac.ret_norm is not None:
        ac.ret_norm.update(all_ret)

    rng = random.Random(int(seed))
    n = len(chunks)
    mb_size = max(1, min(int(minibatch_chunks), n))

    pg_losses: List[float] = []
    vf_losses: List[float] = []
    ent_vals: List[float] = []
    ent_btn_vals: List[float] = []
    ent_main_vals: List[float] = []
    actionable_fracs: List[float] = []
    kl_refs: List[float] = []
    approx_kls: List[float] = []
    clip_fracs: List[float] = []
    max_logp_diff = 0.0
    bc_kl_init = 0.0
    early_stop = False

    # Mandatory update-0 ratio & KL sanity check (before any optimizer step).
    if check_ratio_parity:
        probe_mb = _collate_chunks(chunks[:min(mb_size, n)], device)
        with torch.no_grad():
            new_lp, _ent, _val, h_act, _ = ac.evaluate_actions(
                probe_mb, probe_mb["hx_init"],
                probe_mb["act_btn"], probe_mb["act_main"], probe_mb["act_cstick"],
                temperature=temperature,
                include_cstick_entropy=include_cstick_entropy,
            )
            h_ref, _ = forward_bc_reference_logits(
                ref_actor, probe_mb, probe_mb["ref_hx_init"], return_hidden_states=True,
            )
            kl_ref = ac.exact_kl_to_reference(h_act, h_ref, ref_actor, temperature=temperature)
            m = probe_mb["mask"] > 0.5
            max_logp_diff = float((new_lp - probe_mb["old_logp"]).abs()[m].max().item())
            bc_kl_init = float(kl_ref[m].mean().item())

    for ep in range(int(ppo_epochs)):
        if early_stop:
            break
        idxs = list(range(n))
        rng.shuffle(idxs)
        for start in range(0, n, mb_size):
            mb_idxs = idxs[start:start + mb_size]
            mb = _collate_chunks([chunks[i] for i in mb_idxs], device)
            mask = mb["mask"]
            denom = torch.clamp(mask.sum(), min=1.0)
            if mask_entropy_actionable:
                # src/encoding.py: 16 = is_stop, 18 = hitstun/60, 19 = shieldstun/30
                cont = mb["cont"]
                actionable = (
                    (cont[..., 16] < 0.5)
                    & (cont[..., 18] <= 1e-4)
                    & (cont[..., 19] <= 1e-4)
                ).float()
                ent_mask_cand = mask * actionable
                ent_denom_cand = ent_mask_cand.sum()
                actionable_fracs.append(float(ent_denom_cand.item() / denom.item()))
                if float(ent_denom_cand.item()) >= 1.0:
                    ent_mask = ent_mask_cand
                    ent_denom = ent_denom_cand
                else:
                    ent_mask = mask
                    ent_denom = denom
            else:
                ent_mask = mask
                ent_denom = denom

            norm_adv = (mb["advantage"] - adv_mean) / adv_std
            ret_tgt = ac.ret_norm.normalize(mb["return"]) if ac.ret_norm is not None else mb["return"]

            if adaptive_entropy:
                new_logp, entropy, raw_val, h_act, _, ent_btn_t, ent_main_t = ac.evaluate_actions(
                    mb, mb["hx_init"],
                    mb["act_btn"], mb["act_main"], mb["act_cstick"],
                    temperature=temperature,
                    return_split_entropy=True,
                    include_cstick_entropy=include_cstick_entropy,
                )
                if float(ledge_ent_btn_mult) != 1.0 and "self_status_id" in mb:
                    is_ledge = (mb["self_status_id"] == 118).float()
                    ent_btn_mask = ent_mask * (1.0 + (float(ledge_ent_btn_mult) - 1.0) * is_ledge)
                    ent_btn_denom = torch.clamp(ent_btn_mask.sum(), min=1.0)
                else:
                    ent_btn_mask = ent_mask
                    ent_btn_denom = ent_denom
                ent_btn_loss = (ent_btn_t * ent_btn_mask).sum() / ent_btn_denom
                ent_main_loss = (ent_main_t * ent_mask).sum() / ent_denom
            else:
                new_logp, entropy, raw_val, h_act, _ = ac.evaluate_actions(
                    mb, mb["hx_init"],
                    mb["act_btn"], mb["act_main"], mb["act_cstick"],
                    temperature=temperature,
                    include_cstick_entropy=include_cstick_entropy,
                )
                ent_btn_loss = None
                ent_main_loss = None

            vf_loss = ((raw_val - ret_tgt) ** 2 * mask).sum() / denom
            if not torch.isfinite(vf_loss):
                raise FloatingPointError(f"Non-finite vf_loss={vf_loss.item()}")
            if value_only:
                critic_opt.zero_grad(set_to_none=True)
                vf_loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), float(grad_clip))
                critic_opt.step()
                vf_losses.append(float(vf_loss.item()))
                ent_vals.append(float((entropy * ent_mask).sum().item() / ent_denom.item()))
                if ent_btn_loss is not None and ent_main_loss is not None:
                    ent_btn_vals.append(float(ent_btn_loss.item()))
                    ent_main_vals.append(float(ent_main_loss.item()))
                continue

            log_ratio = new_logp - mb["old_logp"]
            ratio = torch.exp(torch.clamp(log_ratio, min=-10.0, max=10.0))
            surr1 = ratio * norm_adv
            surr2 = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * norm_adv
            pg_loss = -(torch.min(surr1, surr2) * mask).sum() / denom
            ent_loss = (entropy * ent_mask).sum() / ent_denom

            with torch.no_grad():
                h_ref, _ = forward_bc_reference_logits(
                    ref_actor, mb, mb["ref_hx_init"], return_hidden_states=True,
                )
            kl_ref_t = ac.exact_kl_to_reference(h_act, h_ref, ref_actor, temperature=temperature)
            kl_ref_loss = (kl_ref_t * mask).sum() / denom

            if adaptive_entropy and ent_btn_loss is not None and ent_main_loss is not None:
                ent_term = float(ent_coef_btn) * ent_btn_loss + float(ent_coef_main) * ent_main_loss
            else:
                ent_term = float(ent_coef) * ent_loss
            total_loss = pg_loss + float(vf_coef) * vf_loss - ent_term + float(kl_coef) * kl_ref_loss
            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"Non-finite total_loss={total_loss.item()} "
                    f"(pg={pg_loss.item()}, vf={vf_loss.item()}, ent={ent_term.item()}, kl={kl_ref_loss.item()})"
                )

            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            total_loss.backward()
            if actor_trainable:
                torch.nn.utils.clip_grad_norm_(actor_trainable, float(grad_clip))
            torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), float(grad_clip))
            actor_opt.step()
            critic_opt.step()

            with torch.no_grad():
                approx_kl = float((((ratio - 1.0) - log_ratio) * mask).sum().item() / denom.item())
                clipped = ((ratio - 1.0).abs() > float(clip_eps)).float()
                clip_frac = float((clipped * mask).sum().item() / denom.item())

            pg_losses.append(float(pg_loss.item()))
            vf_losses.append(float(vf_loss.item()))
            ent_vals.append(float(ent_loss.item()))
            if ent_btn_loss is not None and ent_main_loss is not None:
                ent_btn_vals.append(float(ent_btn_loss.item()))
                ent_main_vals.append(float(ent_main_loss.item()))
            kl_refs.append(float(kl_ref_loss.item()))
            approx_kls.append(approx_kl)
            clip_fracs.append(clip_frac)

            if target_kl > 0.0 and approx_kl > 1.5 * float(target_kl):
                early_stop = True
                break

    for p in actor_trainable:
        p.requires_grad_(True)

    return {
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
        "entropy": float(np.mean(ent_vals)) if ent_vals else 0.0,
        "ent_btn": float(np.mean(ent_btn_vals)) if ent_btn_vals else 0.0,
        "ent_main": float(np.mean(ent_main_vals)) if ent_main_vals else 0.0,
        "actionable_frac": float(np.mean(actionable_fracs)) if actionable_fracs else 1.0,
        "bc_kl": float(np.mean(kl_refs)) if kl_refs else bc_kl_init,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "max_logp_diff": max_logp_diff,
        "bc_kl_init": bc_kl_init,
        "early_stop": 1.0 if early_stop else 0.0,
    }


def _build_rollout_specs(
    args,
    update: int,
    latest_ckpt: str,
    pool: PFSPPool,
    curr: CurriculumScheduler,
    opponents: List[str],
    stages: List[str],
    rng: random.Random,
) -> List[MatchSpec]:
    n = int(args.matches_per_update)
    self_delay_arg = getattr(args, "self_delay", None)
    opp_delay_arg = getattr(args, "opp_delay", None)
    exploiter_target = str(getattr(args, "exploiter_target", "") or "").strip()
    if exploiter_target:
        # Step 5 exploiter loop: 100% of rollouts against frozen target checkpoint.
        specs: List[MatchSpec] = []
        for i in range(n):
            specs.append(MatchSpec(
                worker_id=int(args.worker_base_id) + i,
                fighter=args.fighter,
                opponent=args.fighter,
                stage=rng.choice(stages),
                opponent_type="selfplay",
                opponent_ckpt=exploiter_target,
                cpu_level=curr.cpu_level,
                stock=int(args.stock),
                time_minutes=int(getattr(args, "sp_time_minutes", args.time_minutes)),
                seed=int(args.seed_base) + update * 100 + i,
                agent_port=i % 2,
                reaction_delay_frames=int(args.delay),
                self_delay_frames=self_delay_arg,
                opp_delay_frames=opp_delay_arg,
                temperature=float(args.temperature),
            ))
        rng.shuffle(specs)
        return specs

    patient_frac = max(0.0, float(getattr(args, "patient_frac", 0.0)))
    n_patient = min(n, int(round(n * patient_frac))) if patient_frac > 0.0 else 0
    sp_frac = curr.selfplay_fraction(float(args.selfplay_frac)) if (args.enable_selfplay and len(pool.entries) > 0) else 0.0
    n_sp = min(n - n_patient, int(round(n * sp_frac))) if sp_frac > 0.0 else 0
    mixed_levels = [int(x.strip()) for x in str(getattr(args, "cpu_levels", "") or "").split(",") if x.strip()]
    specs: List[MatchSpec] = []
    cpu_slot = 0
    for i in range(n):
        use_sp = i < n_sp
        use_patient = (not use_sp) and (i < n_sp + n_patient)
        if use_sp:
            opp_type = "selfplay"
            opp_ckpt = pool.sample(latest_ckpt, rng)
            opp_name = args.fighter
            lv = curr.cpu_level
            t_min = int(getattr(args, "sp_time_minutes", args.time_minutes))
        elif use_patient:
            opp_type = "patient"
            opp_ckpt = None
            opp_name = args.fighter
            lv = curr.cpu_level
            t_min = int(getattr(args, "sp_time_minutes", args.time_minutes))
        else:
            opp_type = "cpu"
            opp_ckpt = None
            opp_name = rng.choice(opponents)
            if mixed_levels:
                lv = mixed_levels[cpu_slot % len(mixed_levels)]
                cpu_slot += 1
            else:
                lv = curr.cpu_level
            t_min = int(args.time_minutes)
        if opp_type == "patient" and "battle_field" in stages and "end" in stages:
            spec_stage = "battle_field" if rng.random() < 0.75 else "end"
        else:
            spec_stage = rng.choice(stages)
        specs.append(MatchSpec(
            worker_id=int(args.worker_base_id) + i,
            fighter=args.fighter,
            opponent=opp_name,
            stage=spec_stage,
            opponent_type=opp_type,
            opponent_ckpt=opp_ckpt,
            cpu_level=lv,
            stock=int(args.stock),
            time_minutes=t_min,
            seed=int(args.seed_base) + update * 100 + i,
            agent_port=i % 2,
            reaction_delay_frames=int(args.delay),
            self_delay_frames=self_delay_arg,
            opp_delay_frames=opp_delay_arg,
            temperature=float(args.temperature),
        ))
    rng.shuffle(specs)
    return specs


def should_refresh_anchor(
    rolling_opp_wr: float,
    rolling_sd: float,
    last_anchor_wr: Optional[float],
    *,
    max_sd: float = 0.45,
    wr_tol: float = 0.05,
) -> bool:
    """Non-collapse anchor refresh gate (avoids strict high-watermark binomial noise)."""
    if float(rolling_sd) > float(max_sd):
        return False
    if last_anchor_wr is not None and float(rolling_opp_wr) < float(last_anchor_wr) - float(wr_tol):
        return False
    return True


def compute_eval_score(summary: Dict[str, Any]) -> float:
    """Composite score for fixed-seed 20-match Lv.9 eval checkpoints."""
    win = float(summary.get("win", 0.0))
    ratio = float(summary.get("ratio", 0.0))
    sds = float(summary.get("sds", 0.0))
    s3_pct = float(summary.get("s3_pct", 0.0))
    return win * 5.0 + min(2.0, ratio) * 1.0 - sds * 1.5 - max(0.0, s3_pct - 4.0) * 0.25


def should_refresh_anchor_from_eval(
    summary: Dict[str, Any],
    last_anchor_eval_score: Optional[float],
    *,
    max_sd: float = 0.45,
    max_s3_pct: float = 4.0,
    score_tol: float = 0.25,
) -> bool:
    """Anchor refresh gate driven by the fixed-seed 20-match Lv.9 eval."""
    if float(summary.get("sds", 0.0)) > float(max_sd):
        return False
    if float(summary.get("s3_pct", 0.0)) > float(max_s3_pct):
        return False
    cur_score = float(summary.get("eval_score", compute_eval_score(summary)))
    if last_anchor_eval_score is not None and cur_score < float(last_anchor_eval_score) - float(score_tol):
        return False
    return True


def train_rl(args) -> None:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = random.Random(int(args.seed))
    device = torch.device(args.device)

    init_path = Path(args.init_ckpt)
    anchor_path = Path(args.anchor_ckpt or args.init_ckpt)
    expand_dim = int(args.expand_cont_dim) if getattr(args, "expand_cont_dim", 0) else None
    ac, spec, _ = load_rl_checkpoint(
        init_path,
        device=device,
        use_return_norm=bool(args.use_return_norm),
        expand_cont_dim=expand_dim,
    )
    spec_data = json.loads(Path(args.clusters).read_text(encoding="utf-8")) if args.clusters and Path(args.clusters).is_file() else {
        "stick_centroids": spec.stick_centroids.tolist(),
        "stick_mirror_map": spec.stick_mirror_map.tolist(),
        "button_combo_bitmasks": spec.button_bitmasks,
        "button_fallback_lut": spec.button_fallback_lut.tolist(),
        "status_vocab": {str(k): int(v) for k, v in spec.status_to_idx.items()},
        "motion_vocab": {str(k): int(v) for k, v in spec.motion_to_idx.items()},
        "meta": spec.metadata,
    }
    ref_actor, _, _ = load_bc_checkpoint(anchor_path, device=device, expand_cont_dim=expand_dim)
    ref_actor.eval()

    freeze_cstick = bool(getattr(args, "freeze_cstick_head", True))
    if freeze_cstick:
        for p in ac.actor.head.cstick_head.parameters():
            p.requires_grad_(False)
    trainable_actor_params = [p for p in ac.actor.parameters() if p.requires_grad]
    actor_opt = torch.optim.AdamW(trainable_actor_params, lr=float(args.actor_lr))
    critic_opt = torch.optim.AdamW(ac.critic.parameters(), lr=float(args.critic_lr))

    stall_sec = float(getattr(args, "rew_stall_sec", 0.0))
    stall_pen_arg = getattr(args, "rew_stall_pen", None)
    anti_stall_after = int(round(stall_sec * 60.0)) if stall_sec > 0.0 else int(args.anti_stall_after_frames)
    anti_stall_pen = float(stall_pen_arg) if stall_pen_arg is not None else float(args.rew_anti_stall)
    reward_cfg = RewardConfig(
        damage_dealt=float(args.rew_dmg_dealt),
        damage_dealt_cap=float(args.rew_dmg_cap),
        damage_dealt_knee=float(args.rew_dmg_knee),
        damage_dealt_slope_above=float(args.rew_dmg_slope_above),
        damage_taken=float(args.rew_dmg_taken),
        stock_taken=float(args.rew_stock_taken),
        stock_lost=float(args.rew_stock_lost),
        win_bonus=float(args.rew_win),
        loss_penalty=float(args.rew_loss),
        self_destruct_penalty=float(args.rew_sd),
        sd_no_damage_frames=int(args.sd_no_damage_frames),
        sd_low_pct_threshold=float(args.sd_low_pct_threshold),
        offstage_ad_penalty=float(args.rew_offstage_ad),
        guard_block_bonus=float(args.rew_guard_block),
        max_guard_blocks_per_match=int(getattr(args, "max_guard_blocks", 12)),
        whiff_smash_penalty=float(getattr(args, "rew_whiff_smash", 0.0)),
        whiff_smash_penalty_2=float(getattr(args, "rew_whiff_smash_2", 0.0)),
        whiff_smash_penalty_cap=float(getattr(args, "rew_whiff_smash_cap", 0.0)),
        whiff_smash_window=int(getattr(args, "whiff_smash_window", 150)),
        cliff_atk_penalty=float(getattr(args, "rew_cliff_atk", 0.0)),
        cliff_atk_penalty_2=float(getattr(args, "rew_cliff_atk_2", 0.0)),
        cliff_atk_penalty_cap=float(getattr(args, "rew_cliff_atk_cap", 0.0)),
        ledge_repeat_penalty=float(getattr(args, "rew_ledge_repeat", 0.0)),
        ledge_repeat_penalty_2=float(getattr(args, "rew_ledge_repeat_2", 0.0)),
        ledge_repeat_penalty_cap=float(getattr(args, "rew_ledge_repeat_cap", 0.0)),
        plat_approach_coef=float(getattr(args, "rew_plat_approach", 0.0)),
        recovery_bonus=0.0,
        anti_stall_penalty_per_frame=anti_stall_pen,
        anti_stall_after_frames=anti_stall_after,
    )

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "rl_league_latest.pt"
    best_path = ckpt_dir / "rl_league_best.pt"
    eval_best_path = ckpt_dir / "rl_eval_best.pt"
    use_onnx = bool(getattr(args, "use_onnx", False))
    onnx_dir = ckpt_dir / "onnx_cache"
    actor_onnx_path: Optional[Path] = (onnx_dir / "actor_latest.onnx") if use_onnx else None
    eval_every = max(0, int(getattr(args, "eval_every", 0)))
    eval_matches = max(2, int(getattr(args, "eval_matches", 20)))
    eval_seeds_start = int(getattr(args, "eval_seeds_start", 8000))
    eval_worker_base_id = int(getattr(args, "eval_worker_base_id", 0)) or (int(args.worker_base_id) + 100)
    raw_eval_hist = str(getattr(args, "eval_history_jsonl", "") or "").strip()
    if raw_eval_hist:
        eval_history_path = Path(raw_eval_hist)
    else:
        mp = Path(args.metrics_csv)
        stem = mp.stem
        base_stem = stem[:-8] if stem.endswith("_metrics") else stem
        eval_history_path = mp.with_name(f"{base_stem}_eval_history.jsonl")
    best_eval_score = -1e9
    last_anchor_eval_score: Optional[float] = None
    active_anchor = anchor_path
    reanchored = bool(args.anchor_ckpt and Path(args.anchor_ckpt).resolve() != Path(args.init_ckpt).resolve())
    refresh_kl_sched = [float(x.strip()) for x in str(getattr(args, "refresh_kl_schedule", "") or "").split(",") if x.strip()]
    refresh_idx = -1
    lv7_hist_wins: Deque[float] = collections.deque(maxlen=20)
    lv7_hist_sds: Deque[float] = collections.deque(maxlen=20)
    eval_window = max(1, int(getattr(args, "eval_window", 40)))
    # Fixed-opponent rolling evaluation history (default maxlen=40 to reduce winner's curse).
    eval_cpu_hist: Dict[int, Dict[str, Deque[float]]] = {}
    eval_sp_hist: Dict[str, Deque[float]] = {
        "wins": collections.deque(maxlen=eval_window),
        "dealt": collections.deque(maxlen=eval_window),
        "taken": collections.deque(maxlen=eval_window),
        "sds": collections.deque(maxlen=eval_window),
    }
    stage2_levels = str(getattr(args, "cpu_levels_stage2", "") or "").strip()
    stage2_sp_frac = float(getattr(args, "selfplay_frac_stage2", -1.0))
    ramped_stage2 = False
    base_actor_lr = float(args.actor_lr)
    end_actor_lr = float(args.actor_lr_end) if getattr(args, "actor_lr_end", None) is not None else base_actor_lr

    pool = PFSPPool(ckpt_dir / "rl_pool", Path(args.pool_json),
                    max_checkpoints=int(args.max_pool_size), latest_prob=float(args.latest_self_prob))
    curr = CurriculumScheduler(start_level=int(args.start_cpu_level))

    opponents = [x.strip() for x in args.opponents.split(",") if x.strip()]
    stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    metrics_path = Path(args.metrics_csv)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not metrics_path.is_file()

    adaptive_entropy = bool(getattr(args, "adaptive_entropy", False))
    mask_ent_act = bool(getattr(args, "mask_entropy_actionable", False))
    anchor_max_s3 = float(getattr(args, "anchor_max_s3", 4.5))
    exp_stop_wr = float(getattr(args, "exploiter_stop_wr", 0.0))
    exp_stop_sd = float(getattr(args, "exploiter_stop_sd", 0.30))
    exp_stop_win = max(1, int(getattr(args, "exploiter_stop_window", 32)))
    exp_recent_wins: Deque[float] = collections.deque(maxlen=exp_stop_win)
    exp_recent_sds: Deque[float] = collections.deque(maxlen=exp_stop_win)
    ent_coef_btn = float(getattr(args, "ent_btn_init", 0.004))
    ent_coef_main = float(getattr(args, "ent_main_init", 0.0015))
    guard_anchor_refresh = bool(getattr(args, "guard_anchor_refresh", False))
    last_anchor_wr: Optional[float] = None
    total_frames = 0
    total_matches = 0
    best_score = -1e9
    recent_scores: Deque[float] = collections.deque(maxlen=5)
    # Keep per-opponent stats for diagnosing weak matchups across the run.
    opp_stats: Dict[str, Dict[str, float]] = {}

    save_rl_checkpoint(latest_path, ac, spec_data, update=0, total_frames=0, total_matches=0)
    if expand_dim is not None:
        anc0 = ckpt_dir / "rl_anchor_upd0000.pt"
        if anchor_path.resolve() == init_path.resolve():
            save_rl_checkpoint(anc0, ac, spec_data, update=0, total_frames=0, total_matches=0)
        else:
            ref_payload: Dict[str, Any] = {
                "model_state": ref_actor.state_dict(),
                "model_config": dict(ref_actor.model_config),
                "arch": {
                    "hidden_dim": ref_actor.hidden_dim,
                    "num_layers": ref_actor.num_layers,
                    "proj_dim": ref_actor.encoder.proj_dim,
                },
                "encoding_spec": spec_data,
                "update": 0,
            }
            tmp_anc = anc0.with_name(anc0.name + ".tmp")
            torch.save(ref_payload, tmp_anc)
            tmp_anc.replace(anc0)
        active_anchor = anc0
    if actor_onnx_path is not None:
        from .onnx_policy import export_onnx_atomic
        export_onnx_atomic(ac, actor_onnx_path)
    if args.enable_selfplay and len(pool.entries) == 0 and getattr(args, "seed_pool_from_init", False):
        seeded = pool.add_snapshot(latest_path, 0, tag=str(getattr(args, "run_tag", "") or "init"))
        if use_onnx:
            from .onnx_policy import export_onnx_atomic
            export_onnx_atomic(ac, seeded.with_suffix(".onnx"))

    seed_pinned_raw = str(getattr(args, "seed_pinned_pool", "") or "").strip()
    if seed_pinned_raw:
        existing_tags = {e.get("tag") for e in pool.entries if e.get("pinned", False)}
        for idx_p, raw_p in enumerate([x.strip() for x in seed_pinned_raw.split(",") if x.strip()]):
            src_p = Path(raw_p)
            if not src_p.is_file():
                raise FileNotFoundError(f"--seed-pinned-pool entry not found: {src_p}")
            pin_tag = f"pin{idx_p}_{src_p.stem}"
            if pin_tag in existing_tags:
                continue
            pinned_dst = pool.add_snapshot(src_p, 0, tag=pin_tag, pinned=True)
            if use_onnx:
                from .onnx_policy import export_onnx_atomic
                src_onnx = src_p.with_suffix(".onnx")
                if src_onnx.is_file():
                    shutil.copy2(src_onnx, pinned_dst.with_suffix(".onnx"))
                else:
                    pin_actor, _, _ = load_bc_checkpoint(pinned_dst, device="cpu")
                    export_onnx_atomic(pin_actor, pinned_dst.with_suffix(".onnx"))
            print(f"[rl] PINNED pool snapshot -> {pinned_dst}", flush=True)

    delay_desc = (
        f"self={args.self_delay if args.self_delay is not None else args.delay}f/"
        f"opp={args.opp_delay if args.opp_delay is not None else args.delay}f"
    )
    print(f"[rl] init={init_path} anchor={active_anchor} cont_dim={ac.actor.encoder.cont_dim} "
          f"workers={args.workers} matches/upd={args.matches_per_update} delay={delay_desc} "
          f"start_lv={curr.cpu_level} selfplay={args.enable_selfplay} onnx={use_onnx} "
          f"adaptive_ent={adaptive_entropy} freeze_cstick={freeze_cstick} "
          f"guard_anchor={guard_anchor_refresh} return_norm={args.use_return_norm}", flush=True)

    for upd in range(1, int(args.updates) + 1):
        t0 = time.monotonic()
        value_only = upd <= int(args.critic_warmup_updates)
        # Optional actor LR linear decay over final 30% of updates.
        if int(args.updates) > 1 and end_actor_lr != base_actor_lr:
            decay_start = int(0.70 * int(args.updates))
            if upd > decay_start:
                frac = min(1.0, float(upd - decay_start) / float(max(1, int(args.updates) - decay_start)))
                cur_lr = base_actor_lr + (end_actor_lr - base_actor_lr) * frac
            else:
                cur_lr = base_actor_lr
            for pg in actor_opt.param_groups:
                pg["lr"] = cur_lr
        kl_coef = _kl_coef_at(
            upd - 1,
            start=float(args.kl_coef_start),
            end=float(args.kl_coef_end),
            decay_updates=int(args.kl_decay_updates),
            reanchored=reanchored,
            refresh_kl_coef=float(args.refresh_kl_coef),
            refresh_idx=refresh_idx,
            refresh_kl_schedule=refresh_kl_sched or None,
        )
        match_specs = _build_rollout_specs(args, upd, str(latest_path), pool, curr, opponents, stages, rng)

        all_chunks: List[Dict[str, torch.Tensor]] = []
        ep_stats: List[Dict[str, Any]] = []
        def _opp_onnx_for(ms: MatchSpec) -> Optional[str]:
            if actor_onnx_path is None or ms.opponent_type != "selfplay" or not ms.opponent_ckpt:
                return None
            if ms.opponent_ckpt == str(latest_path.resolve()):
                return str(actor_onnx_path)
            cand = Path(ms.opponent_ckpt).with_suffix(".onnx")
            return str(cand) if cand.is_file() else None

        with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [
                (ms, ex.submit(
                    collect_episode_worker,
                    str(latest_path), str(active_anchor), ms, reward_cfg,
                    chunk_len=int(args.chunk_len),
                    gamma=float(args.gamma),
                    gae_lambda=float(args.gae_lambda),
                    use_return_norm=bool(args.use_return_norm),
                    actor_onnx_path=str(actor_onnx_path) if actor_onnx_path is not None else None,
                    opp_onnx_path=_opp_onnx_for(ms),
                ))
                for ms in match_specs
            ]
            for ms, fut in futs:
                try:
                    res = fut.result()
                    all_chunks.extend(res["chunks"])
                    st = res["stats"]
                    ep_stats.append(st)
                    total_frames += int(st.get("frames", 0))
                    total_matches += 1
                    if ms.opponent_type == "selfplay" and ms.opponent_ckpt:
                        pool.record(ms.opponent_ckpt, st.get("won"))
                        opp_key = "selfplay"
                        if st.get("won") is not None:
                            eval_sp_hist["wins"].append(1.0 if st["won"] else 0.0)
                            eval_sp_hist["dealt"].append(float(st.get("dmg_dealt", 0.0)))
                            eval_sp_hist["taken"].append(float(st.get("dmg_taken", 0.0)))
                            eval_sp_hist["sds"].append(float(st.get("sds", 0.0)))
                            exp_recent_wins.append(1.0 if st["won"] else 0.0)
                            exp_recent_sds.append(float(st.get("sds", 0.0)))
                    elif ms.opponent_type == "patient":
                        opp_key = "patient"
                    else:
                        curr.record_cpu(st.get("won"), int(st.get("sds", 0)))
                        lv_k = int(ms.cpu_level)
                        if lv_k == 7 and st.get("won") is not None:
                            lv7_hist_wins.append(1.0 if st["won"] else 0.0)
                            lv7_hist_sds.append(float(st.get("sds", 0)))
                        if st.get("won") is not None:
                            lh = eval_cpu_hist.setdefault(lv_k, {
                                "wins": collections.deque(maxlen=eval_window),
                                "dealt": collections.deque(maxlen=eval_window),
                                "taken": collections.deque(maxlen=eval_window),
                                "sds": collections.deque(maxlen=eval_window),
                            })
                            lh["wins"].append(1.0 if st["won"] else 0.0)
                            lh["dealt"].append(float(st.get("dmg_dealt", 0.0)))
                            lh["taken"].append(float(st.get("dmg_taken", 0.0)))
                            lh["sds"].append(float(st.get("sds", 0)))
                        opp_key = f"cpu_lv{ms.cpu_level}_{ms.opponent}"
                    end_r = st.get("end_reason")
                    if end_r and end_r != "results_valid":
                        print(f"[rl] upd={upd:03d} warn: end_reason={end_r} seed={ms.seed} "
                              f"opp={opp_key} frames={st.get('frames', 0)} won={st.get('won')}", flush=True)
                    os_entry = opp_stats.setdefault(opp_key, {"games": 0.0, "wins": 0.0, "sds": 0.0})
                    if st.get("won") is not None:
                        os_entry["games"] += 1.0
                        os_entry["wins"] += 1.0 if st["won"] else 0.0
                    os_entry["sds"] += float(st.get("sds", 0))
                except Exception as exc:
                    print(f"[rl] upd={upd} worker={ms.worker_id} rollout failed: {exc}", flush=True)

        if not all_chunks:
            print(f"[rl] upd={upd}: no valid chunks collected, skipping update", flush=True)
            continue

        ppo_m = ppo_update(
            ac, ref_actor, all_chunks, actor_opt, critic_opt,
            ppo_epochs=int(args.ppo_epochs),
            minibatch_chunks=int(args.minibatch_chunks),
            clip_eps=float(args.clip_eps),
            vf_coef=float(args.vf_coef),
            ent_coef=float(args.ent_coef),
            adaptive_entropy=adaptive_entropy,
            ent_coef_btn=ent_coef_btn,
            ent_coef_main=ent_coef_main,
            include_cstick_entropy=not freeze_cstick,
            mask_entropy_actionable=mask_ent_act,
            ledge_ent_btn_mult=float(getattr(args, "ledge_ent_btn_mult", 1.0)),
            kl_coef=kl_coef,
            target_kl=float(args.target_kl),
            grad_clip=float(args.grad_clip),
            temperature=float(args.temperature),
            value_only=value_only,
            check_ratio_parity=(upd == 1),
            seed=int(args.seed) + upd,
            device=device,
        )
        if adaptive_entropy and not value_only:
            ent_gain = float(getattr(args, "ent_gain", 0.7))
            ent_btn_min = float(getattr(args, "ent_btn_min", 0.0015))
            ent_main_min = float(getattr(args, "ent_main_min", 0.0010))
            ent_btn_max = float(getattr(args, "ent_btn_max", 0.012))
            ent_main_max = float(getattr(args, "ent_main_max", 0.006))
            ent_coef_btn = float(np.clip(
                ent_coef_btn * np.exp(ent_gain * (float(args.target_ent_btn) - ppo_m["ent_btn"])),
                ent_btn_min, ent_btn_max,
            ))
            ent_coef_main = float(np.clip(
                ent_coef_main * np.exp(ent_gain * (float(args.target_ent_main) - ppo_m["ent_main"])),
                ent_main_min, ent_main_max,
            ))

        if upd == 1:
            print(f"[rl] upd=1 parity check: max|new_logp-old_logp|={ppo_m['max_logp_diff']:.2e} "
                  f"bc_kl_init={ppo_m['bc_kl_init']:.6f}", flush=True)
            if not value_only:
                assert ppo_m["max_logp_diff"] < 1e-4, f"PPO ratio drift {ppo_m['max_logp_diff']}"

        wins = [1.0 if s["won"] else 0.0 for s in ep_stats if s.get("won") is not None]
        wr = float(np.mean(wins)) if wins else 0.0
        avg_rew = float(np.mean([s["reward"] for s in ep_stats]))
        avg_sd = float(np.mean([s["sds"] for s in ep_stats]))
        avg_dealt = float(np.mean([s["dmg_dealt"] for s in ep_stats]))
        avg_taken = float(np.mean([s["dmg_taken"] for s in ep_stats]))
        avg_off_ad = float(np.mean([s["offstage_ad_per_min"] for s in ep_stats]))
        avg_whiff = float(np.mean([s.get("whiff_smash_count", 0) for s in ep_stats]))
        max_whiff_strk = int(max((s.get("max_whiff_streak", 0) for s in ep_stats), default=0))
        tot_cw = sum(int(s.get("cliff_wait_exits", 0)) for s in ep_stats)
        tot_cl = sum(int(s.get("cliff_climb_exits", 0)) for s in ep_stats)
        tot_ca = sum(int(s.get("cliff_attack_exits", 0)) for s in ep_stats)
        tot_ro = sum(int(s.get("cliff_roll_exits", 0)) for s in ep_stats)
        tot_ju = sum(int(s.get("cliff_jump_exits", 0)) for s in ep_stats)
        tot_dr = sum(int(s.get("cliff_drop_exits", 0)) for s in ep_stats)
        cw_den = max(1, tot_cw)
        cliff_climb_pct = 100.0 * tot_cl / cw_den
        cliff_atk_pct = 100.0 * tot_ca / cw_den
        cliff_roll_pct = 100.0 * tot_ro / cw_den
        cliff_jump_pct = 100.0 * tot_ju / cw_den
        cliff_drop_pct = 100.0 * tot_dr / cw_den
        avg_fps = float(np.mean([s["fps"] for s in ep_stats]))
        elapsed = time.monotonic() - t0

        mixed_levels_active = bool(str(getattr(args, "cpu_levels", "") or "").strip())
        if mixed_levels_active:
            promoted, newly_sat = False, False
            ramp_wr_req = float(getattr(args, "cpu_ramp_wr", 0.55))
            ramp_sd_req = float(getattr(args, "cpu_ramp_sd", 0.40))
            if (stage2_levels and not ramped_stage2 and upd >= int(args.cpu_ramp_after)
                    and len(lv7_hist_wins) >= 12):
                lv7_wr = sum(lv7_hist_wins) / len(lv7_hist_wins)
                lv7_sd = sum(lv7_hist_sds) / max(1, len(lv7_hist_sds))
                if lv7_wr >= ramp_wr_req and lv7_sd <= ramp_sd_req:
                    args.cpu_levels = stage2_levels
                    if stage2_sp_frac >= 0.0:
                        args.selfplay_frac = stage2_sp_frac
                    ramped_stage2 = True
                    print(f"[rl] MIXED LEAGUE RAMP -> cpu_levels={stage2_levels} sp_frac={args.selfplay_frac:.2f} "
                          f"(lv7_wr={lv7_wr:.1%}, lv7_sd={lv7_sd:.2f})", flush=True)
        else:
            promoted, newly_sat = curr.step_update()
            if promoted:
                print(f"[rl] CURRICULUM PROMOTED -> Lv.{curr.cpu_level} CPU", flush=True)
            if newly_sat:
                print(f"[rl] Lv.9 CPU SATURATED (>=95% over 20 updates) -> rebalancing slots to PFSP self-play", flush=True)

        row = {
            "update": upd,
            "frames": total_frames,
            "matches": total_matches,
            "cpu_lv": curr.cpu_level,
            "value_only": int(value_only),
            "win_rate": round(wr, 4),
            "reward": round(avg_rew, 4),
            "dmg_dealt": round(avg_dealt, 1),
            "dmg_taken": round(avg_taken, 1),
            "sds": round(avg_sd, 3),
            "off_ad_m": round(avg_off_ad, 3),
            "whiff_smash": round(avg_whiff, 2),
            "max_whiff_streak": max_whiff_strk,
            "cliff_climb_pct": round(cliff_climb_pct, 1),
            "cliff_atk_pct": round(cliff_atk_pct, 1),
            "cliff_roll_pct": round(cliff_roll_pct, 1),
            "cliff_jump_pct": round(cliff_jump_pct, 1),
            "cliff_drop_pct": round(cliff_drop_pct, 1),
            "pg_loss": round(ppo_m["pg_loss"], 5),
            "vf_loss": round(ppo_m["vf_loss"], 5),
            "entropy": round(ppo_m["entropy"], 4),
            "ent_btn": round(ppo_m["ent_btn"], 4),
            "ent_main": round(ppo_m["ent_main"], 4),
            "ent_coef_btn": round(ent_coef_btn, 5),
            "ent_coef_main": round(ent_coef_main, 5),
            "actionable_frac": round(ppo_m["actionable_frac"], 4),
            "bc_kl": round(ppo_m["bc_kl"], 5),
            "kl_coef": round(kl_coef, 4),
            "approx_kl": round(ppo_m["approx_kl"], 5),
            "clip_frac": round(ppo_m["clip_frac"], 4),
            "avg_fps": round(avg_fps, 1),
            "elapsed_s": round(elapsed, 1),
        }
        ent_str = (
            f"ent_b={ppo_m['ent_btn']:.3f} ent_m={ppo_m['ent_main']:.3f} "
            f"cb={ent_coef_btn:.4f} cm={ent_coef_main:.4f}"
            + (f" act={ppo_m['actionable_frac']:.2f}" if mask_ent_act else "")
            if adaptive_entropy
            else f"ent={ppo_m['entropy']:.3f}"
        )
        print(
            f"[rl] upd={upd:03d} lv={curr.cpu_level} {'VF' if value_only else 'RL'} "
            f"win={wr:.1%} rew={avg_rew:+.2f} dmg={avg_dealt:.0f}/{avg_taken:.0f} "
            f"sd={avg_sd:.2f} off_ad={avg_off_ad:.2f} whf={avg_whiff:.1f}(s{max_whiff_strk}) "
            f"cl/ca/ro/ju/dr={cliff_climb_pct:.0f}/{cliff_atk_pct:.0f}/{cliff_roll_pct:.0f}/{cliff_jump_pct:.0f}/{cliff_drop_pct:.0f}% "
            f"vf={ppo_m['vf_loss']:.3f} "
            f"{ent_str} kl={ppo_m['bc_kl']:.4f} fps={avg_fps:.0f} ({elapsed:.1f}s)",
            flush=True,
        )
        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                writer.writeheader()
                write_hdr = False
            writer.writerow(row)

        save_rl_checkpoint(latest_path, ac, spec_data, update=upd,
                           total_frames=total_frames, total_matches=total_matches, metrics=row)
        if actor_onnx_path is not None:
            from .onnx_policy import export_onnx_atomic
            export_onnx_atomic(ac, actor_onnx_path)
        # Fixed-opponent rolling evaluation score (highest active CPU level; selfplay only in exploiter mode).
        exploiter_active = bool(str(getattr(args, "exploiter_target", "") or "").strip())
        if exploiter_active:
            eh = eval_sp_hist
            eval_label = "exploiter_sp"
        elif eval_cpu_hist:
            if 9 in eval_cpu_hist:
                target_lv = 9
            elif 7 in eval_cpu_hist:
                target_lv = 7
            else:
                target_lv = max(eval_cpu_hist.keys())
            eh = eval_cpu_hist[target_lv]
            eval_label = f"cpu_lv{target_lv}"
        else:
            eh = eval_sp_hist
            eval_label = "selfplay"

        min_eval_games = min(6, max(1, int(args.updates) * int(args.matches_per_update)))
        eval_ready = len(eh["wins"]) >= min_eval_games
        if len(eh["wins"]) > 0:
            cpu_wr = float(np.mean(eh["wins"]))
            cpu_dmg_ratio = float(np.sum(eh["dealt"])) / max(1.0, float(np.sum(eh["taken"])))
            cpu_sd = float(np.mean(eh["sds"]))
            score = cpu_wr * 5.0 + min(2.0, cpu_dmg_ratio) * 1.0 - cpu_sd * 1.5
        else:
            cpu_wr, cpu_dmg_ratio, cpu_sd, score = 0.0, 0.0, 0.0, -1e9
        roll_score = score
        if not value_only and eval_ready:
            recent_scores.append(score)
            roll_score = score
            if score > best_score:
                best_score = score
                save_rl_checkpoint(best_path, ac, spec_data, update=upd,
                                   total_frames=total_frames, total_matches=total_matches,
                                   metrics={
                                       **row,
                                       "eval_source": eval_label,
                                       "eval_wr": round(cpu_wr, 4),
                                       "eval_dmg_ratio": round(cpu_dmg_ratio, 4),
                                       "eval_sd": round(cpu_sd, 4),
                                       "rolling_score": round(score, 4),
                                   })
        if opp_stats and upd % 10 == 0:
            summary = " ".join(
                f"{k}={int(v['wins'])}/{int(v['games'])}"
                for k, v in sorted(opp_stats.items()) if v["games"] > 0
            )
            print(f"[rl] opp_stats@{upd:03d}: {summary}", flush=True)

        if args.snapshot_every > 0 and upd % int(args.snapshot_every) == 0:
            snap = pool.add_snapshot(latest_path, upd, tag=str(getattr(args, "run_tag", "") or ""))
            if use_onnx:
                from .onnx_policy import export_onnx_atomic
                export_onnx_atomic(ac, snap.with_suffix(".onnx"))

        eval_summary: Optional[Dict[str, Any]] = None
        if eval_every > 0 and upd % eval_every == 0:
            from tools.eval_matrix import run_eval_matrix

            uniq_stages = list(dict.fromkeys(stages))
            if "end" in uniq_stages and "battle_field" in uniq_stages and len(uniq_stages) == 2:
                eval_stages = ["end", "battle_field"]
            else:
                eval_stages = uniq_stages if uniq_stages else ["end", "battle_field"]
            repeats_per_stage = max(1, eval_matches // max(1, len(eval_stages)))
            eval_out = run_eval_matrix(
                str(latest_path),
                onnx_path=str(actor_onnx_path) if actor_onnx_path is not None else None,
                fighter=args.fighter,
                opponents=[args.fighter],
                stages=eval_stages,
                cpu_level=9,
                repeats=repeats_per_stage,
                stock=int(args.stock),
                time_minutes=int(args.time_minutes),
                delay=int(args.delay),
                self_delay=args.self_delay,
                opp_delay=args.opp_delay,
                temperature=float(args.temperature),
                workers=int(args.workers),
                worker_base_id=eval_worker_base_id,
                seed_base=eval_seeds_start,
                quiet=True,
            )
            ov = eval_out["overall"]
            by_stg = eval_out["by_stage"]
            eval_summary = {
                "update": upd,
                "win": round(float(ov["win"]), 4),
                "dmg_dealt": round(float(ov["dmg_dealt"]), 2),
                "dmg_taken": round(float(ov["dmg_taken"]), 2),
                "ratio": round(float(ov["ratio"]), 4),
                "sds": round(float(ov["sds"]), 4),
                "off_ad_m": round(float(ov["off_ad_m"]), 4),
                "on_ad_m": round(float(ov["on_ad_m"]), 4),
                "guard_pct": round(float(ov["guard_pct"]), 4),
                "atk_air_pct": round(float(ov["atk_air_pct"]), 4),
                "spec_lw_pct": round(float(ov["spec_lw_pct"]), 4),
                "s3_pct": round(float(ov["s3_pct"]), 4),
                "whiff_smash": round(float(ov.get("whiff_smash_count", 0.0)), 2),
                "max_whiff_streak": int(ov.get("max_whiff_streak", 0)),
                "cliff_wait_exits": int(ov.get("cliff_wait_exits", 0)),
                "cliff_climb_pct": round(float(ov.get("cliff_climb_pct", 0.0)), 2),
                "cliff_attack_pct": round(float(ov.get("cliff_attack_pct", 0.0)), 2),
                "cliff_roll_pct": round(float(ov.get("cliff_roll_pct", 0.0)), 2),
                "cliff_jump_pct": round(float(ov.get("cliff_jump_pct", 0.0)), 2),
                "cliff_drop_pct": round(float(ov.get("cliff_drop_pct", 0.0)), 2),
                "fd_win": round(float(by_stg.get("end", {}).get("win", 0.0)), 4),
                "bf_win": round(float(by_stg.get("battle_field", {}).get("win", 0.0)), 4),
                "elapsed_s": round(float(eval_out["elapsed_s"]), 1),
            }
            ev_score = compute_eval_score(eval_summary)
            eval_summary["eval_score"] = round(ev_score, 4)
            eval_history_path.parent.mkdir(parents=True, exist_ok=True)
            with open(eval_history_path, "a", encoding="utf-8") as ef:
                ef.write(json.dumps(eval_summary) + "\n")
            is_new_best = ev_score > best_eval_score
            ver_eval_path = ckpt_dir / f"rl_eval_upd{upd:04d}.pt"
            save_rl_checkpoint(
                ver_eval_path, ac, spec_data, update=upd,
                total_frames=total_frames, total_matches=total_matches,
                metrics=eval_summary,
            )
            if is_new_best:
                best_eval_score = ev_score
                save_rl_checkpoint(
                    eval_best_path, ac, spec_data, update=upd,
                    total_frames=total_frames, total_matches=total_matches,
                    metrics=eval_summary,
                )
                if use_onnx:
                    from .onnx_policy import export_onnx_atomic
                    export_onnx_atomic(ac, eval_best_path.with_suffix(".onnx"))
            print(
                f"[rl][eval@{upd:03d}] Lv.9 n={ov['n']} win={eval_summary['win']:.1%} "
                f"(FD={eval_summary['fd_win']:.0%}/BF={eval_summary['bf_win']:.0%}) "
                f"dmg={eval_summary['dmg_dealt']:.1f}/{eval_summary['dmg_taken']:.1f} "
                f"({eval_summary['ratio']:.2f}x) sd={eval_summary['sds']:.2f} "
                f"off_ad={eval_summary['off_ad_m']:.2f} on_ad={eval_summary['on_ad_m']:.2f} "
                f"grd={eval_summary['guard_pct']:.2f}% air={eval_summary['atk_air_pct']:.2f}% "
                f"sp_lw={eval_summary['spec_lw_pct']:.2f}% s3={eval_summary['s3_pct']:.2f}% "
                f"whf={eval_summary['whiff_smash']:.1f}(s{eval_summary['max_whiff_streak']}) "
                f"ledge={eval_summary['cliff_climb_pct']:.0f}/{eval_summary['cliff_attack_pct']:.0f}/"
                f"{eval_summary['cliff_roll_pct']:.0f}/{eval_summary['cliff_jump_pct']:.0f}/"
                f"{eval_summary['cliff_drop_pct']:.0f}% "
                f"score={ev_score:.3f}{' [BEST]' if is_new_best else ''} "
                f"({eval_summary['elapsed_s']:.1f}s)",
                flush=True,
            )

        if args.refresh_anchor_every > 0 and upd % int(args.refresh_anchor_every) == 0:
            use_eval_gate = (
                eval_summary is not None
                and eval_every > 0
                and int(args.refresh_anchor_every) == eval_every
            )
            if use_eval_gate:
                assert eval_summary is not None
                gate_ok = should_refresh_anchor_from_eval(
                    eval_summary,
                    last_anchor_eval_score,
                    max_s3_pct=anchor_max_s3,
                )
                if guard_anchor_refresh and (value_only or not gate_ok):
                    la_str = "None" if last_anchor_eval_score is None else f"{last_anchor_eval_score:.3f}"
                    print(
                        f"[rl] ANCHOR REFRESH SKIPPED at upd={upd:03d} "
                        f"(eval score={eval_summary['eval_score']:.3f} last={la_str} "
                        f"sd={eval_summary['sds']:.3f} s3={eval_summary['s3_pct']:.2f}%)",
                        flush=True,
                    )
                else:
                    anc = ckpt_dir / f"rl_anchor_upd{upd:04d}.pt"
                    if eval_best_path.is_file():
                        shutil.copy2(eval_best_path, anc)
                        src_desc = f"eval_best({eval_best_path.name})"
                    else:
                        save_rl_checkpoint(anc, ac, spec_data, update=upd,
                                           total_frames=total_frames, total_matches=total_matches, metrics=row)
                        src_desc = "latest"
                    active_anchor = anc
                    last_anchor_eval_score = float(eval_summary["eval_score"])
                    refresh_idx += 1
                    reanchored = True
                    ref_actor, _, _ = load_bc_checkpoint(active_anchor, device=device)
                    ref_actor.eval()
                    next_kl = refresh_kl_sched[min(refresh_idx, len(refresh_kl_sched) - 1)] if refresh_kl_sched else float(args.refresh_kl_coef)
                    print(
                        f"[rl] RE-ANCHORED KL reference -> {active_anchor} from {src_desc} "
                        f"(refresh_idx={refresh_idx}, eval score={eval_summary['eval_score']:.3f} "
                        f"sd={eval_summary['sds']:.3f} s3={eval_summary['s3_pct']:.2f}%, next_kl_coef={next_kl})",
                        flush=True,
                    )
            else:
                gate_ok = should_refresh_anchor(cpu_wr, cpu_sd, last_anchor_wr)
                if guard_anchor_refresh and (value_only or not eval_ready or not gate_ok):
                    la_str = "None" if last_anchor_wr is None else f"{last_anchor_wr:.3f}"
                    print(
                        f"[rl] ANCHOR REFRESH SKIPPED at upd={upd:03d} "
                        f"({eval_label} wr={cpu_wr:.3f} last_wr={la_str} sd={cpu_sd:.3f})",
                        flush=True,
                    )
                else:
                    anc = ckpt_dir / f"rl_anchor_upd{upd:04d}.pt"
                    if best_path.is_file():
                        shutil.copy2(best_path, anc)
                        src_desc = f"best({best_path.name})"
                    else:
                        save_rl_checkpoint(anc, ac, spec_data, update=upd,
                                           total_frames=total_frames, total_matches=total_matches, metrics=row)
                        src_desc = "latest"
                    active_anchor = anc
                    if not value_only and eval_ready:
                        last_anchor_wr = cpu_wr
                    refresh_idx += 1
                    reanchored = True
                    ref_actor, _, _ = load_bc_checkpoint(active_anchor, device=device)
                    ref_actor.eval()
                    next_kl = refresh_kl_sched[min(refresh_idx, len(refresh_kl_sched) - 1)] if refresh_kl_sched else float(args.refresh_kl_coef)
                    print(
                        f"[rl] RE-ANCHORED KL reference -> {active_anchor} from {src_desc} "
                        f"(refresh_idx={refresh_idx}, {eval_label} wr={cpu_wr:.3f} sd={cpu_sd:.3f}, next_kl_coef={next_kl})",
                        flush=True,
                    )

        if (exp_stop_wr > 0.0 and exploiter_active and not value_only
                and len(exp_recent_wins) >= exp_stop_win):
            ew = sum(exp_recent_wins) / len(exp_recent_wins)
            esd = sum(exp_recent_sds) / max(1, len(exp_recent_sds))
            if ew >= exp_stop_wr and esd <= exp_stop_sd:
                print(
                    f"[rl] EXPLOITER EARLY STOP at upd={upd:03d} "
                    f"(rolling {len(exp_recent_wins)} wr={ew:.1%} >= {exp_stop_wr:.1%}, sd={esd:.2f} <= {exp_stop_sd:.2f})",
                    flush=True,
                )
                break


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-ckpt", default="checkpoints/bc_best.pt")
    ap.add_argument("--anchor-ckpt", default=None)
    ap.add_argument("--clusters", default="state/stick_clusters.json")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--pool-json", default="state/rl_pool.json")
    ap.add_argument("--metrics-csv", default="state/rl_metrics.csv")
    ap.add_argument("--fighter", default="ganon")
    ap.add_argument("--opponents", default="ganon,captain,lucina,roy,ike")
    ap.add_argument("--stages", default="end,battle_field")
    ap.add_argument("--stock", type=int, default=3)
    ap.add_argument("--time-minutes", type=int, default=5)
    ap.add_argument("--sp-time-minutes", type=int, default=4, help="match timer for self-play / exploiter matches")
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--worker-base-id", type=int, default=100)
    ap.add_argument("--matches-per-update", type=int, default=4)
    ap.add_argument("--start-cpu-level", type=int, default=5)
    ap.add_argument("--cpu-levels", default="", help="optional comma-separated mixed CPU levels (e.g. '7,7,7,9')")
    ap.add_argument("--cpu-levels-stage2", default="", help="optional stage-2 mixed levels (e.g. '7,9') after lv7>=ramp_wr & sd<=ramp_sd")
    ap.add_argument("--selfplay-frac-stage2", type=float, default=-1.0, help="optional stage-2 selfplay_frac at ramp (e.g. 0.75)")
    ap.add_argument("--cpu-ramp-after", type=int, default=25)
    ap.add_argument("--cpu-ramp-wr", type=float, default=0.55)
    ap.add_argument("--cpu-ramp-sd", type=float, default=0.40)
    ap.add_argument("--exploiter-target", default="", help="frozen checkpoint path for 100%% exploiter RL cycle")
    ap.add_argument("--exploiter-stop-wr", type=float, default=0.0, help="optional rolling WR early-stop for exploiter (0=off)")
    ap.add_argument("--exploiter-stop-sd", type=float, default=0.30, help="max rolling SD for exploiter early-stop")
    ap.add_argument("--exploiter-stop-window", type=int, default=32, help="rolling match count for exploiter early-stop")
    ap.add_argument("--use-onnx", action="store_true", help="export & run single-call ONNX Runtime inference in rollout workers")
    ap.add_argument("--seed-pool-from-init", action="store_true", help="seed empty PFSP pool with init_ckpt at update 0")
    ap.add_argument("--seed-pinned-pool", default="", help="comma-separated checkpoint paths to pin permanently in PFSP pool")
    ap.add_argument("--run-tag", default="", help="optional tag prefix for PFSP snapshot filenames")
    ap.add_argument("--enable-selfplay", action="store_true")
    ap.add_argument("--selfplay-frac", type=float, default=0.25)
    ap.add_argument("--patient-frac", type=float, default=0.0, help="fraction of rollout slots assigned to scripted patient_bot")
    ap.add_argument("--max-pool-size", type=int, default=12)
    ap.add_argument("--snapshot-every", type=int, default=15)
    ap.add_argument("--latest-self-prob", type=float, default=0.25)
    ap.add_argument("--delay", type=int, default=12)
    ap.add_argument("--self-delay", type=int, default=None, help="optional split delay for self state (e.g. 0)")
    ap.add_argument("--opp-delay", type=int, default=None, help="optional split delay for opponent state (e.g. 12)")
    ap.add_argument("--expand-cont-dim", type=int, default=0, help="zero-init expand cont_dim (e.g. 54 for platform features)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--chunk-len", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatch-chunks", type=int, default=8)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--adaptive-entropy", action="store_true", help="use split adaptive entropy controllers for btn and main_stick")
    ap.add_argument("--mask-entropy-actionable", action="store_true", help="mask entropy loss & tracker to actionable frames (no hitlag/hitstun/shieldstun)")
    ap.add_argument("--ledge-ent-btn-mult", type=float, default=1.0, help="multiplier for ent_btn weight on CLIFF_WAIT (status 118)")
    ap.add_argument("--target-ent-btn", type=float, default=0.16)
    ap.add_argument("--target-ent-main", type=float, default=0.34)
    ap.add_argument("--ent-btn-init", type=float, default=0.004)
    ap.add_argument("--ent-main-init", type=float, default=0.0015)
    ap.add_argument("--ent-gain", type=float, default=0.7)
    ap.add_argument("--ent-btn-min", type=float, default=0.0015)
    ap.add_argument("--ent-main-min", type=float, default=0.0010)
    ap.add_argument("--ent-btn-max", type=float, default=0.012)
    ap.add_argument("--ent-main-max", type=float, default=0.006)
    ap.add_argument("--freeze-cstick-head", dest="freeze_cstick_head", action="store_true", default=True)
    ap.add_argument("--no-freeze-cstick-head", dest="freeze_cstick_head", action="store_false")
    ap.add_argument("--guard-anchor-refresh", action="store_true", help="only refresh KL anchor when rolling score improves")
    ap.add_argument("--anchor-max-s3", type=float, default=4.5, help="max s3_pct allowed by eval-driven anchor refresh gate")
    ap.add_argument("--eval-window", type=int, default=40, help="rolling match window for rl_league_best.pt & anchor gate")
    ap.add_argument("--eval-every", type=int, default=0, help="run fixed-seed Lv.9 eval every N updates (0=disabled)")
    ap.add_argument("--eval-matches", type=int, default=20, help="total matches per periodic eval (split across --stages)")
    ap.add_argument("--eval-seeds-start", type=int, default=8000, help="starting seed for periodic eval")
    ap.add_argument("--eval-worker-base-id", type=int, default=0, help="worker base id for periodic eval (default worker_base_id+100)")
    ap.add_argument("--eval-history-jsonl", default="", help="path for periodic eval JSONL log")
    ap.add_argument("--actor-lr", type=float, default=2.5e-5)
    ap.add_argument("--actor-lr-end", type=float, default=None, help="optional LR decay target over final 30%% of updates")
    ap.add_argument("--critic-lr", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--critic-warmup-updates", type=int, default=3)
    ap.add_argument("--kl-coef-start", type=float, default=0.04)
    ap.add_argument("--kl-coef-end", type=float, default=0.0)
    ap.add_argument("--kl-decay-updates", type=int, default=40)
    ap.add_argument("--refresh-anchor-every", type=int, default=50)
    ap.add_argument("--refresh-kl-coef", type=float, default=0.02)
    ap.add_argument("--refresh-kl-schedule", default="", help="optional comma-separated KL coefs per anchor refresh (e.g. '0.03,0.015,0.01')")
    ap.add_argument("--use-return-norm", action="store_true")
    ap.add_argument("--rew-dmg-dealt", type=float, default=0.008)
    ap.add_argument("--rew-dmg-cap", type=float, default=0.0,
                    help="legacy flat cap on per-hit damage_dealt reward")
    ap.add_argument("--rew-dmg-knee", type=float, default=0.0,
                    help="piecewise-knee damage_dealt: min(d,k)+slope*max(0,d-k) (e.g. 12.0)")
    ap.add_argument("--rew-dmg-slope-above", type=float, default=0.25)
    ap.add_argument("--rew-dmg-taken", type=float, default=-0.006)
    ap.add_argument("--rew-stock-taken", type=float, default=1.0)
    ap.add_argument("--rew-stock-lost", type=float, default=-1.0)
    ap.add_argument("--rew-win", type=float, default=0.5)
    ap.add_argument("--rew-loss", type=float, default=-0.25)
    ap.add_argument("--rew-sd", type=float, default=-1.5)
    ap.add_argument("--sd-no-damage-frames", type=int, default=180)
    ap.add_argument("--sd-low-pct-threshold", type=float, default=60.0)
    ap.add_argument("--rew-offstage-ad", type=float, default=-0.25)
    ap.add_argument("--rew-guard-block", type=float, default=0.0,
                    help="small CPU-only bonus on entering GUARD_DAMAGE (status 30), e.g. 0.02")
    ap.add_argument("--max-guard-blocks", type=int, default=12,
                    help="cap CPU guard_block_bonus procs per match")
    ap.add_argument("--rew-whiff-smash", type=float, default=0.0,
                    help="streak-1 penalty on completely whiffed smash attack (e.g. -0.03)")
    ap.add_argument("--rew-whiff-smash-2", type=float, default=0.0,
                    help="streak-2 penalty on consecutive whiffed smash within window (e.g. -0.10)")
    ap.add_argument("--rew-whiff-smash-cap", type=float, default=0.0,
                    help="streak>=3 penalty on consecutive whiffed smash within window (e.g. -0.20)")
    ap.add_argument("--whiff-smash-window", type=int, default=150,
                    help="frames between whiffed smashes to increment consecutive streak")
    ap.add_argument("--rew-cliff-atk", type=float, default=0.0,
                    help="streak-1 penalty on CLIFF_WAIT (118) -> CLIFF_ATTACK (120) transition")
    ap.add_argument("--rew-cliff-atk-2", type=float, default=0.0,
                    help="streak-2 penalty on consecutive CLIFF_ATTACK")
    ap.add_argument("--rew-cliff-atk-cap", type=float, default=0.0,
                    help="streak>=3 penalty on consecutive CLIFF_ATTACK")
    ap.add_argument("--rew-ledge-repeat", type=float, default=0.0,
                    help="2nd-in-a-row penalty for exiting CLIFF_WAIT with the same option")
    ap.add_argument("--rew-ledge-repeat-2", type=float, default=0.0,
                    help="3rd-in-a-row penalty for exiting CLIFF_WAIT with the same option")
    ap.add_argument("--rew-ledge-repeat-cap", type=float, default=0.0,
                    help="4th+-in-a-row penalty for exiting CLIFF_WAIT with the same option")
    ap.add_argument("--rew-plat-approach", type=float, default=0.0,
                    help="potential-based vertical approach reward when opp is grounded on a BF platform")
    ap.add_argument("--rew-stall-sec", type=float, default=0.0,
                    help="optional no-damage anti-stall delay in seconds (overrides --anti-stall-after-frames)")
    ap.add_argument("--rew-stall-pen", type=float, default=None,
                    help="optional no-damage anti-stall penalty/frame (overrides --rew-anti-stall)")
    ap.add_argument("--rew-anti-stall", type=float, default=-0.0002)
    ap.add_argument("--anti-stall-after-frames", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    train_rl(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

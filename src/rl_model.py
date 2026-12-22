"""Recurrent Actor-Critic wrapper for SSBU Stage 2 PPO League.

Design mirrors the verified SSBM v3 build log:
  * Wraps ``UltimateBCModel`` as the actor with a zero-initialized ``ValueHead`` MLP so
    initial value estimates start at 0 without destabilizing the pretrained trunk.
  * Computes exact joint autoregressive log-prob/entropy:
        log P(btn) + log P(main | btn) + log P(cstick | btn)
  * Computes exact analytical joint KL divergence against a frozen anchor policy by
    averaging conditional stick/c-stick KLs over the actor's button-combo distribution
    (only 9 combos -> fast, zero-variance, exact 0.0 when actor == reference).
  * Vectorizes ``forward_bc_reference_logits`` over full episodes/chunks in a single
    batched pass (Melee f5b1520: ~35% faster RL workers).
  * Optional ``RunningReturnNorm`` (PopArt-style critic target scaling).
  * RL checkpoints store ``model_state`` alongside ``critic_state`` so ``eval_live.py``
    loads them directly via ``load_bc_checkpoint`` without extra glue.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import EncodingSpec
from .model import UltimateBCModel, load_bc_checkpoint


class ValueHead(nn.Module):
    """MLP critic head with zero-initialized output layer."""

    def __init__(self, hidden_dim: int = 384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


class RunningReturnNorm(nn.Module):
    """Running mean/std normalizer for critic targets (optional PopArt-lite)."""

    def __init__(self, eps: float = 1e-4, momentum: float = 0.01):
        super().__init__()
        self.register_buffer("mean", torch.zeros((), dtype=torch.float32))
        self.register_buffer("var", torch.ones((), dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), dtype=torch.float32))
        self.eps = float(eps)
        self.momentum = float(momentum)

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(torch.clamp(self.var, min=self.eps))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1).to(torch.float32)
        if flat.numel() == 0:
            return
        b_mean = flat.mean()
        b_var = flat.var(unbiased=False)
        if float(self.count.item()) < 1.0:
            self.mean.copy_(b_mean)
            self.var.copy_(torch.clamp(b_var, min=self.eps))
            self.count.fill_(float(flat.numel()))
        else:
            m = self.momentum
            self.mean.mul_(1.0 - m).add_(b_mean * m)
            self.var.mul_(1.0 - m).add_(torch.clamp(b_var, min=self.eps) * m)
            self.count.add_(float(flat.numel()))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean


def _categorical_kl_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Exact KL(P || Q) summed over the last dimension."""
    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1)


class UltimateActorCritic(nn.Module):
    """Wraps ``UltimateBCModel`` actor with a zero-init ``ValueHead`` critic."""

    def __init__(
        self,
        actor: UltimateBCModel,
        *,
        use_return_norm: bool = False,
    ):
        super().__init__()
        self.actor = actor
        self.critic = ValueHead(actor.hidden_dim)
        self.use_return_norm = bool(use_return_norm)
        self.ret_norm = RunningReturnNorm() if self.use_return_norm else None

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return self.actor.init_hidden(batch_size, device)

    def predict_value(self, h: torch.Tensor, *, denorm: bool = True) -> torch.Tensor:
        v = self.critic(h)
        if denorm and self.ret_norm is not None:
            return self.ret_norm.denormalize(v)
        return v

    @torch.no_grad()
    def act_step_rl(
        self,
        obs: Dict[str, torch.Tensor],
        hx: Optional[torch.Tensor],
        *,
        temperature: float = 1.0,
    ) -> Tuple[int, int, int, float, float, torch.Tensor]:
        """Single-frame stochastic autoregressive step returning (btn, main, cs, logp, val, hx_out)."""
        h, h_out = self.actor.encode_and_trunk(
            obs["cont"],
            obs["self_status"], obs["opp_status"],
            obs["self_motion"], obs["opp_motion"],
            obs["self_char"], obs["opp_char"],
            obs["stage_idx"],
            obs["prev_btn"], obs["prev_main"], obs["prev_cstick"],
            hx,
            proj=obs.get("proj"),
            disable_span_dropout=True,
        )
        h_last = h[:, -1, :]
        val = self.predict_value(h_last, denorm=True)

        temp = max(1e-6, float(temperature))
        btn_logits = self.actor.head.btn_head(h_last) / temp
        btn_log_probs = F.log_softmax(btn_logits, dim=-1)
        btn_probs = btn_log_probs.exp()
        btn_idx = torch.multinomial(btn_probs, num_samples=1).squeeze(-1)

        main_logits, cs_logits = self.actor.head.forward_conditioned(h_last, btn_idx)
        main_logits = main_logits / temp
        cs_logits = cs_logits / temp
        main_log_probs = F.log_softmax(main_logits, dim=-1)
        cs_log_probs = F.log_softmax(cs_logits, dim=-1)
        main_idx = torch.multinomial(main_log_probs.exp(), num_samples=1).squeeze(-1)
        cs_idx = torch.multinomial(cs_log_probs.exp(), num_samples=1).squeeze(-1)

        logp = (
            btn_log_probs.gather(-1, btn_idx.unsqueeze(-1)).squeeze(-1)
            + main_log_probs.gather(-1, main_idx.unsqueeze(-1)).squeeze(-1)
            + cs_log_probs.gather(-1, cs_idx.unsqueeze(-1)).squeeze(-1)
        )
        return (
            int(btn_idx.item()),
            int(main_idx.item()),
            int(cs_idx.item()),
            float(logp.item()),
            float(val.item()),
            h_out,
        )

    def evaluate_actions(
        self,
        batch: Dict[str, torch.Tensor],
        hx: Optional[torch.Tensor],
        actions_btn: torch.Tensor,
        actions_main: torch.Tensor,
        actions_cstick: torch.Tensor,
        *,
        temperature: float = 1.0,
        return_split_entropy: bool = False,
        include_cstick_entropy: bool = False,
    ):
        """Evaluate joint logp, entropy, raw value, and trunk features ``h`` over ``[B, L]``.

        NOTE: Callers MUST keep ``self.actor.eval()`` (with ``requires_grad=True``) during PPO
        updates so span dropout and trunk dropout cannot corrupt importance-sampling ratios.
        """
        h, h_out = self.actor.encode_and_trunk(
            batch["cont"],
            batch["self_status"], batch["opp_status"],
            batch["self_motion"], batch["opp_motion"],
            batch["self_char"], batch["opp_char"],
            batch["stage_idx"],
            batch["prev_btn"], batch["prev_main"], batch["prev_cstick"],
            hx,
            proj=batch.get("proj"),
            disable_span_dropout=True,
        )
        temp = max(1e-6, float(temperature))
        btn_logits = self.actor.head.btn_head(h) / temp
        main_logits, cs_logits = self.actor.head.forward_conditioned(h, actions_btn)
        main_logits = main_logits / temp
        cs_logits = cs_logits / temp

        btn_lp = F.log_softmax(btn_logits, dim=-1)
        main_lp = F.log_softmax(main_logits, dim=-1)
        cs_lp = F.log_softmax(cs_logits, dim=-1)

        joint_logp = (
            btn_lp.gather(-1, actions_btn.unsqueeze(-1)).squeeze(-1)
            + main_lp.gather(-1, actions_main.unsqueeze(-1)).squeeze(-1)
            + cs_lp.gather(-1, actions_cstick.unsqueeze(-1)).squeeze(-1)
        )

        # Entropy summed over active autoregressive factors (exclude frozen C-stick by default).
        ent_btn = -(btn_lp.exp() * btn_lp).sum(dim=-1)
        ent_main = -(main_lp.exp() * main_lp).sum(dim=-1)
        if include_cstick_entropy:
            ent_cs = -(cs_lp.exp() * cs_lp).sum(dim=-1)
            entropy = ent_btn + ent_main + ent_cs
        else:
            entropy = ent_btn + ent_main

        # Raw normalized value output (callers compare against normalized targets when use_return_norm=True)
        raw_value = self.critic(h)
        if return_split_entropy:
            return joint_logp, entropy, raw_value, h, h_out, ent_btn, ent_main
        return joint_logp, entropy, raw_value, h, h_out

    def exact_kl_to_reference(
        self,
        h_actor: torch.Tensor,
        h_ref: torch.Tensor,
        ref_actor: UltimateBCModel,
        *,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Exact analytical joint autoregressive KL(actor || ref) over ``[B, L]``."""
        temp = max(1e-6, float(temperature))
        p_btn_logits = self.actor.head.btn_head(h_actor) / temp
        q_btn_logits = ref_actor.head.btn_head(h_ref) / temp
        p_btn_probs = F.softmax(p_btn_logits, dim=-1)
        kl = _categorical_kl_from_logits(p_btn_logits, q_btn_logits)

        n_combos = self.actor.head.num_button_combos
        cond_kl = torch.zeros_like(kl)
        base_shape = h_actor.shape[:-1]
        for b_idx in range(n_combos):
            btn_t = torch.full(base_shape, b_idx, dtype=torch.long, device=h_actor.device)
            p_m, p_c = self.actor.head.forward_conditioned(h_actor, btn_t)
            q_m, q_c = ref_actor.head.forward_conditioned(h_ref, btn_t)
            k_m = _categorical_kl_from_logits(p_m / temp, q_m / temp)
            k_c = _categorical_kl_from_logits(p_c / temp, q_c / temp)
            cond_kl = cond_kl + p_btn_probs[..., b_idx] * (k_m + k_c)
        return kl + cond_kl


@torch.no_grad()
def forward_bc_reference_logits(
    ref_actor: UltimateBCModel,
    batch: Dict[str, torch.Tensor],
    ref_hx_init: Optional[torch.Tensor] = None,
    *,
    return_hidden_states: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized batched reference trunk pass over a full episode or ``[B, L]`` chunk."""
    ref_actor.eval()
    h_ref, h_out = ref_actor.encode_and_trunk(
        batch["cont"],
        batch["self_status"], batch["opp_status"],
        batch["self_motion"], batch["opp_motion"],
        batch["self_char"], batch["opp_char"],
        batch["stage_idx"],
        batch["prev_btn"], batch["prev_main"], batch["prev_cstick"],
        ref_hx_init,
        proj=batch.get("proj"),
        disable_span_dropout=True,
    )
    if return_hidden_states:
        return h_ref, h_out
    return ref_actor.head.btn_head(h_ref), h_out


def save_rl_checkpoint(
    path: Path | str,
    ac: UltimateActorCritic,
    spec_data: Dict[str, Any],
    *,
    update: int = 0,
    total_frames: int = 0,
    total_matches: int = 0,
    metrics: Optional[Dict[str, float]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save RL checkpoint atomically (includes ``model_state`` so ``eval_live.py`` loads it directly)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state": ac.actor.state_dict(),
        "critic_state": ac.critic.state_dict(),
        "ret_norm_state": ac.ret_norm.state_dict() if ac.ret_norm is not None else None,
        "use_return_norm": ac.use_return_norm,
        "model_config": dict(ac.actor.model_config),
        "arch": {
            "hidden_dim": ac.actor.hidden_dim,
            "num_layers": ac.actor.num_layers,
            "proj_dim": ac.actor.encoder.proj_dim,
        },
        "encoding_spec": spec_data,
        "update": int(update),
        "total_frames": int(total_frames),
        "total_matches": int(total_matches),
        "metrics": dict(metrics or {}),
    }
    if extra:
        payload.update(extra)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def load_rl_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
    *,
    use_return_norm: Optional[bool] = None,
    expand_cont_dim: Optional[int] = None,
) -> Tuple[UltimateActorCritic, EncodingSpec, Dict[str, Any]]:
    """Load either an RL checkpoint or a BC checkpoint into ``UltimateActorCritic``."""
    actor, spec, ckpt = load_bc_checkpoint(path, device=device, expand_cont_dim=expand_cont_dim)
    rn_flag = bool(ckpt.get("use_return_norm", False)) if use_return_norm is None else bool(use_return_norm)
    ac = UltimateActorCritic(actor, use_return_norm=rn_flag).to(device)
    if "critic_state" in ckpt and ckpt["critic_state"] is not None:
        ac.critic.load_state_dict(ckpt["critic_state"])
    if ac.ret_norm is not None and ckpt.get("ret_norm_state") is not None:
        ac.ret_norm.load_state_dict(ckpt["ret_norm_state"])
    # Default actor to eval() so dropout never corrupts PPO ratios (requires_grad stays True!).
    ac.actor.eval()
    return ac, spec, ckpt


__all__ = [
    "ValueHead",
    "RunningReturnNorm",
    "UltimateActorCritic",
    "forward_bc_reference_logits",
    "save_rl_checkpoint",
    "load_rl_checkpoint",
]

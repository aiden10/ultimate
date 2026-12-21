"""Recurrent SSBU Behavioral Cloning model (FrameEncoder -> GRUTrunk -> Autoregressive ControllerHead).

Incorporates all Melee v2/v3 build-log safeguards:
  * Dedicated PAD/MASK tokens for ``prev_action`` contiguous 4-16 frame span dropout (p=0.4).
  * Separate ``status_id`` AND ``motion_kind`` embeddings (differentiating aerials/jabs/lags).
  * ``self_char`` / ``opp_char`` embeddings for future multi-character pretraining.
  * Zero-initialized optional residual projectile encoder slot (for v2 projectile expansion).
  * Gaussian input noise strictly on position/velocity indices during training.
  * Autoregressive categorical ControllerHead: button_combo -> conditioned main_stick & c_stick.
  * Unbiased stochastic autoregressive decoding at ``temperature=1.0`` by default.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import (
    CONT_DIM,
    INPUT_NOISE_CONT_INDICES,
    NUM_CSTICK_CLASSES,
    NUM_FIGHTER_IDS,
    NUM_STAGES,
    EncodingSpec,
)


def apply_prev_action_span_dropout(
    prev_btn: torch.Tensor,
    prev_main: torch.Tensor,
    prev_cstick: torch.Tensor,
    *,
    btn_pad_idx: int,
    main_pad_idx: int,
    cstick_pad_idx: int,
    drop_prob: float = 0.4,
    min_span: int = 4,
    max_span: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly mask contiguous 4-16 frame spans of ``prev_action`` (in training only)."""
    if drop_prob <= 0.0:
        return prev_btn, prev_main, prev_cstick
    b, L = prev_btn.shape
    device = prev_btn.device
    if L == 0:
        return prev_btn, prev_main, prev_cstick
    mask = torch.zeros((b, L), dtype=torch.bool, device=device)
    # Sample ~expected spans so average masked fraction matches drop_prob.
    avg_span = max(1.0, 0.5 * (min_span + max_span))
    expected_spans = max(1, int(round((drop_prob * L) / avg_span)))
    if L < min_span:
        drop_rows = torch.rand((b,), device=device) < drop_prob
        mask[drop_rows, :] = True
    else:
        for i in range(b):
            for _ in range(expected_spans):
                span = int(torch.randint(min_span, max_span + 1, (1,)).item())
                if span >= L:
                    mask[i, :] = True
                else:
                    start = int(torch.randint(0, L - span + 1, (1,)).item())
                    mask[i, start:start + span] = True
    pb = prev_btn.masked_fill(mask, btn_pad_idx)
    pm = prev_main.masked_fill(mask, main_pad_idx)
    pc = prev_cstick.masked_fill(mask, cstick_pad_idx)
    return pb, pm, pc


class FrameEncoder(nn.Module):
    def __init__(
        self,
        *,
        cont_dim: int = CONT_DIM,
        num_statuses: int = 512,
        num_motions: int = 512,
        num_fighters: int = NUM_FIGHTER_IDS,
        num_stages: int = NUM_STAGES,
        num_main_classes: int = 37,
        num_cstick_classes: int = NUM_CSTICK_CLASSES,
        num_button_combos: int = 16,
        d_out: int = 384,
        span_dropout: float = 0.4,
        span_dropout_min: int = 4,
        span_dropout_max: int = 16,
        input_noise_std: float = 0.015,
        proj_dim: int = 0,
    ):
        super().__init__()
        self.cont_dim = int(cont_dim)
        self.num_main_classes = int(num_main_classes)
        self.num_cstick_classes = int(num_cstick_classes)
        self.num_button_combos = int(num_button_combos)
        self.btn_pad_idx = self.num_button_combos
        self.main_pad_idx = self.num_main_classes
        self.cstick_pad_idx = self.num_cstick_classes
        self.span_dropout = float(span_dropout)
        self.span_dropout_min = int(span_dropout_min)
        self.span_dropout_max = int(span_dropout_max)
        self.input_noise_std = float(input_noise_std)
        self.register_buffer(
            "noise_idx",
            torch.tensor([i for i in INPUT_NOISE_CONT_INDICES if i < cont_dim], dtype=torch.long),
            persistent=False,
        )

        self.self_status_emb = nn.Embedding(num_statuses, 24)
        self.opp_status_emb = nn.Embedding(num_statuses, 16)
        self.self_motion_emb = nn.Embedding(num_motions, 24)
        self.opp_motion_emb = nn.Embedding(num_motions, 16)
        self.char_emb = nn.Embedding(num_fighters, 8)
        self.stage_emb = nn.Embedding(num_stages, 4)

        self.prev_btn_emb = nn.Embedding(self.num_button_combos + 1, 8)
        self.prev_main_emb = nn.Embedding(self.num_main_classes + 1, 8)
        self.prev_cstick_emb = nn.Embedding(self.num_cstick_classes + 1, 4)

        in_dim = cont_dim + 24 + 16 + 24 + 16 + 8 + 8 + 4 + 8 + 8 + 4
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
        )

        # Optional zero-init residual projectile encoder (v2 expansion; disabled when proj_dim == 0).
        self.proj_dim = int(proj_dim)
        if self.proj_dim > 0:
            self.proj_enc = nn.Sequential(
                nn.Linear(self.proj_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Linear(32, d_out),
            )
            nn.init.zeros_(self.proj_enc[-1].weight)
            nn.init.zeros_(self.proj_enc[-1].bias)
        else:
            self.proj_enc = None

    def forward(
        self,
        cont: torch.Tensor,
        self_status: torch.Tensor,
        opp_status: torch.Tensor,
        self_motion: torch.Tensor,
        opp_motion: torch.Tensor,
        self_char: torch.Tensor,
        opp_char: torch.Tensor,
        stage_idx: torch.Tensor,
        prev_btn: torch.Tensor,
        prev_main: torch.Tensor,
        prev_cstick: torch.Tensor,
        *,
        proj: Optional[torch.Tensor] = None,
        disable_span_dropout: bool = False,
    ) -> torch.Tensor:
        if self.training and self.input_noise_std > 0.0 and self.noise_idx.numel() > 0:
            cont = cont.clone()
            noise = torch.randn_like(cont[..., self.noise_idx]) * self.input_noise_std
            cont[..., self.noise_idx] = cont[..., self.noise_idx] + noise

        if self.training and not disable_span_dropout and self.span_dropout > 0.0:
            prev_btn, prev_main, prev_cstick = apply_prev_action_span_dropout(
                prev_btn, prev_main, prev_cstick,
                btn_pad_idx=self.btn_pad_idx,
                main_pad_idx=self.main_pad_idx,
                cstick_pad_idx=self.cstick_pad_idx,
                drop_prob=self.span_dropout,
                min_span=self.span_dropout_min,
                max_span=self.span_dropout_max,
            )

        feats = torch.cat([
            cont,
            self.self_status_emb(self_status),
            self.opp_status_emb(opp_status),
            self.self_motion_emb(self_motion),
            self.opp_motion_emb(opp_motion),
            self.char_emb(self_char),
            self.char_emb(opp_char),
            self.stage_emb(stage_idx),
            self.prev_btn_emb(prev_btn),
            self.prev_main_emb(prev_main),
            self.prev_cstick_emb(prev_cstick),
        ], dim=-1)
        out = self.proj(feats)
        if self.proj_enc is not None and proj is not None:
            out = out + self.proj_enc(proj)
        return out


class GRUTrunk(nn.Module):
    def __init__(self, input_dim: int = 384, hidden_dim: int = 384, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros((self.num_layers, int(batch_size), self.hidden_dim), device=device)

    def forward(self, x: torch.Tensor, hx: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        y, h_out = self.gru(x, hx)
        return self.norm(y), h_out


class ControllerHead(nn.Module):
    """Autoregressive categorical head: button_combo -> conditioned (main_stick, c_stick)."""

    def __init__(
        self,
        hidden_dim: int = 384,
        num_button_combos: int = 16,
        num_main_classes: int = 37,
        num_cstick_classes: int = NUM_CSTICK_CLASSES,
    ):
        super().__init__()
        self.num_button_combos = int(num_button_combos)
        self.num_main_classes = int(num_main_classes)
        self.num_cstick_classes = int(num_cstick_classes)

        self.btn_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.num_button_combos),
        )
        self.btn_cond_emb = nn.Embedding(self.num_button_combos, 16)
        cond_dim = hidden_dim + 16
        self.main_head = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.num_main_classes),
        )
        self.cstick_head = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, self.num_cstick_classes),
        )

    def forward(
        self,
        h: torch.Tensor,
        target_buttons: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        btn_logits = self.btn_head(h)
        if target_buttons is None:
            btn_idx = torch.argmax(btn_logits, dim=-1)
        else:
            btn_idx = target_buttons
        cond = torch.cat([h, self.btn_cond_emb(btn_idx)], dim=-1)
        main_logits = self.main_head(cond)
        cstick_logits = self.cstick_head(cond)
        return btn_logits, main_logits, cstick_logits

    def forward_conditioned(
        self,
        h: torch.Tensor,
        chosen_buttons: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cond = torch.cat([h, self.btn_cond_emb(chosen_buttons)], dim=-1)
        return self.main_head(cond), self.cstick_head(cond)


class UltimateBCModel(nn.Module):
    def __init__(
        self,
        model_config: Dict[str, int],
        *,
        hidden_dim: int = 384,
        num_layers: int = 2,
        dropout: float = 0.1,
        span_dropout: float = 0.4,
        span_dropout_min: int = 4,
        span_dropout_max: int = 16,
        input_noise_std: float = 0.015,
        proj_dim: int = 0,
    ):
        super().__init__()
        self.model_config = dict(model_config)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.encoder = FrameEncoder(
            cont_dim=model_config["cont_dim"],
            num_statuses=model_config["num_statuses"],
            num_motions=model_config["num_motions"],
            num_fighters=model_config["num_fighters"],
            num_stages=model_config["num_stages"],
            num_main_classes=model_config["num_main_classes"],
            num_cstick_classes=model_config["num_cstick_classes"],
            num_button_combos=model_config["num_button_combos"],
            d_out=hidden_dim,
            span_dropout=span_dropout,
            span_dropout_min=span_dropout_min,
            span_dropout_max=span_dropout_max,
            input_noise_std=input_noise_std,
            proj_dim=proj_dim,
        )
        self.trunk = GRUTrunk(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.head = ControllerHead(
            hidden_dim=hidden_dim,
            num_button_combos=model_config["num_button_combos"],
            num_main_classes=model_config["num_main_classes"],
            num_cstick_classes=model_config["num_cstick_classes"],
        )

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return self.trunk.init_hidden(batch_size, device)

    def encode_and_trunk(
        self,
        cont: torch.Tensor,
        self_status: torch.Tensor,
        opp_status: torch.Tensor,
        self_motion: torch.Tensor,
        opp_motion: torch.Tensor,
        self_char: torch.Tensor,
        opp_char: torch.Tensor,
        stage_idx: torch.Tensor,
        prev_btn: torch.Tensor,
        prev_main: torch.Tensor,
        prev_cstick: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        *,
        proj: Optional[torch.Tensor] = None,
        disable_span_dropout: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(
            cont, self_status, opp_status, self_motion, opp_motion,
            self_char, opp_char, stage_idx, prev_btn, prev_main, prev_cstick,
            proj=proj, disable_span_dropout=disable_span_dropout,
        )
        return self.trunk(z, hx)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        hx: Optional[torch.Tensor] = None,
        *,
        target_buttons: Optional[torch.Tensor] = None,
        disable_span_dropout: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, h_out = self.encode_and_trunk(
            batch["cont"],
            batch["self_status"], batch["opp_status"],
            batch["self_motion"], batch["opp_motion"],
            batch["self_char"], batch["opp_char"],
            batch["stage_idx"],
            batch["prev_btn"], batch["prev_main"], batch["prev_cstick"],
            hx,
            proj=batch.get("proj"),
            disable_span_dropout=disable_span_dropout,
        )
        btn_logits, main_logits, cstick_logits = self.head(h, target_buttons=target_buttons)
        return btn_logits, main_logits, cstick_logits, h_out

    @torch.no_grad()
    def act_step(
        self,
        obs: Dict[str, torch.Tensor],
        hx: Optional[torch.Tensor],
        *,
        temperature: float = 1.0,
        sample_buttons: bool = True,
        sample_main: bool = True,
        sample_cstick: bool = True,
    ) -> Tuple[int, int, int, torch.Tensor]:
        """Single-frame autoregressive inference (defaults to unbiased temp=1.0 sampling)."""
        h, h_out = self.encode_and_trunk(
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
        btn_logits = self.head.btn_head(h_last)
        btn_idx = _decode_logits(btn_logits, sample=sample_buttons, temperature=temperature)
        main_logits, cstick_logits = self.head.forward_conditioned(h_last, btn_idx)
        main_idx = _decode_logits(main_logits, sample=sample_main, temperature=temperature)
        cstick_idx = _decode_logits(cstick_logits, sample=sample_cstick, temperature=temperature)
        return int(btn_idx.item()), int(main_idx.item()), int(cstick_idx.item()), h_out


def _decode_logits(logits: torch.Tensor, *, sample: bool, temperature: float) -> torch.Tensor:
    if not sample or temperature <= 0.0:
        return torch.argmax(logits, dim=-1)
    scaled = logits / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def save_bc_checkpoint(
    path: Path | str,
    model: UltimateBCModel,
    spec_data: Dict[str, Any],
    *,
    epoch: int = 0,
    step: int = 0,
    val_metrics: Optional[Dict[str, float]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state": model.state_dict(),
        "model_config": dict(model.model_config),
        "arch": {
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "proj_dim": model.encoder.proj_dim,
        },
        "encoding_spec": spec_data,
        "epoch": int(epoch),
        "step": int(step),
        "val_metrics": dict(val_metrics or {}),
    }
    if extra:
        payload.update(extra)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def expand_model_cont_dim(model: UltimateBCModel, new_cont_dim: int) -> UltimateBCModel:
    """Zero-init expand FrameEncoder's first linear layer from old cont_dim -> new_cont_dim.

    Inserts zero columns immediately after the old ``cont`` slice so step-0 outputs match
    the source checkpoint to exact 0.000000.
    """
    old_c = int(model.encoder.cont_dim)
    new_c = int(new_cont_dim)
    if new_c <= old_c:
        return model
    add = new_c - old_c
    lin: nn.Linear = model.encoder.proj[0]  # type: ignore[assignment]
    old_w = lin.weight.data
    old_b = lin.bias.data
    new_lin = nn.Linear(lin.in_features + add, lin.out_features, device=old_w.device, dtype=old_w.dtype)
    with torch.no_grad():
        new_lin.weight.zero_()
        new_lin.weight[:, :old_c].copy_(old_w[:, :old_c])
        new_lin.weight[:, new_c:].copy_(old_w[:, old_c:])
        new_lin.bias.copy_(old_b)
    model.encoder.proj[0] = new_lin
    model.encoder.cont_dim = new_c
    model.model_config["cont_dim"] = new_c
    return model


def load_bc_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
    *,
    expand_cont_dim: Optional[int] = None,
) -> Tuple[UltimateBCModel, EncodingSpec, Dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    arch = ckpt.get("arch", {})
    model = UltimateBCModel(
        ckpt["model_config"],
        hidden_dim=int(arch.get("hidden_dim", 384)),
        num_layers=int(arch.get("num_layers", 2)),
        proj_dim=int(arch.get("proj_dim", 0)),
        dropout=0.0,
        span_dropout=0.0,
        input_noise_std=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    if expand_cont_dim is not None and int(expand_cont_dim) > int(model.encoder.cont_dim):
        expand_model_cont_dim(model, int(expand_cont_dim))
    model.eval()
    spec = EncodingSpec(ckpt["encoding_spec"])
    return model, spec, ckpt


__all__ = [
    "apply_prev_action_span_dropout",
    "FrameEncoder", "GRUTrunk", "ControllerHead", "UltimateBCModel",
    "expand_model_cont_dim", "save_bc_checkpoint", "load_bc_checkpoint",
]

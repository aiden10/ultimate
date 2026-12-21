"""Single-call ONNX Runtime inference engine for UltimateActorCritic / UltimateBCModel.

Exports static (B=1, L=1) graphs that tile the single frame's trunk output across all
button combos so the autoregressive ControllerHead runs in ONE ORT session call with
zero RNG or branching inside the graph. Sampling and exact joint log-prob run in NumPy.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .encoding import EncodingSpec
from .model import UltimateBCModel
from .rl_model import UltimateActorCritic


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64, copy=False)
    m = np.max(z)
    shifted = z - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def _sample_categorical_np(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    sample: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, float]:
    scaled = logits.astype(np.float64, copy=False) / max(1e-6, float(temperature))
    logp = _log_softmax_np(scaled)
    if sample:
        probs = np.exp(logp)
        probs = probs / probs.sum()
        g = rng if rng is not None else np.random.default_rng()
        idx = int(g.choice(probs.shape[0], p=probs))
    else:
        idx = int(np.argmax(logp))
    return idx, float(logp[idx])


class OnnxStepWrapper(nn.Module):
    """Static (B=1, L=1) single-call wrapper returning all button-conditioned stick logits."""

    def __init__(self, actor: UltimateBCModel, critic: Optional[nn.Module] = None, ret_norm: Optional[nn.Module] = None):
        super().__init__()
        self.actor = actor
        self.critic = critic
        self.ret_norm = ret_norm
        num_btn = int(actor.head.num_button_combos)
        self.register_buffer("all_btn_idx", torch.arange(num_btn, dtype=torch.long), persistent=False)

    def forward(
        self,
        cont: torch.Tensor,          # float32 [1, 1, cont_dim]
        self_status: torch.Tensor,   # int64   [1, 1]
        opp_status: torch.Tensor,    # int64   [1, 1]
        self_motion: torch.Tensor,   # int64   [1, 1]
        opp_motion: torch.Tensor,    # int64   [1, 1]
        self_char: torch.Tensor,     # int64   [1, 1]
        opp_char: torch.Tensor,      # int64   [1, 1]
        stage_idx: torch.Tensor,     # int64   [1, 1]
        prev_btn: torch.Tensor,      # int64   [1, 1]
        prev_main: torch.Tensor,     # int64   [1, 1]
        prev_cstick: torch.Tensor,   # int64   [1, 1]
        hx: torch.Tensor,            # float32 [num_layers, 1, hidden_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.actor.encoder
        feats = torch.cat([
            cont,
            enc.self_status_emb(self_status),
            enc.opp_status_emb(opp_status),
            enc.self_motion_emb(self_motion),
            enc.opp_motion_emb(opp_motion),
            enc.char_emb(self_char),
            enc.char_emb(opp_char),
            enc.stage_emb(stage_idx),
            enc.prev_btn_emb(prev_btn),
            enc.prev_main_emb(prev_main),
            enc.prev_cstick_emb(prev_cstick),
        ], dim=-1)
        z = enc.proj(feats)
        y, h_out = self.actor.trunk(z, hx)
        h_last = y[:, 0, :]  # [1, H]

        head = self.actor.head
        btn_logits = head.btn_head(h_last)[0]  # [num_btn]
        num_btn = self.all_btn_idx.shape[0]
        h_tiled = h_last.expand(num_btn, -1)
        cond = torch.cat([h_tiled, head.btn_cond_emb(self.all_btn_idx)], dim=-1)
        all_main_logits = head.main_head(cond)      # [num_btn, num_main]
        all_cstick_logits = head.cstick_head(cond)  # [num_btn, num_cstick]

        if self.critic is not None:
            v = self.critic(h_last)
            if self.ret_norm is not None:
                v = self.ret_norm.denormalize(v)
            val = v.reshape(1)
        else:
            val = h_last.new_zeros((1,))
        return btn_logits, all_main_logits, all_cstick_logits, val, h_out


INPUT_NAMES = (
    "cont", "self_status", "opp_status", "self_motion", "opp_motion",
    "self_char", "opp_char", "stage_idx", "prev_btn", "prev_main", "prev_cstick", "hx",
)
OUTPUT_NAMES = ("btn_logits", "all_main_logits", "all_cstick_logits", "val", "h_out")


def _dummy_inputs(actor: UltimateBCModel) -> Tuple[torch.Tensor, ...]:
    cont_dim = int(actor.encoder.cont_dim)
    return (
        torch.zeros((1, 1, cont_dim), dtype=torch.float32),
        torch.zeros((1, 1), dtype=torch.long),
        torch.zeros((1, 1), dtype=torch.long),
        torch.zeros((1, 1), dtype=torch.long),
        torch.zeros((1, 1), dtype=torch.long),
        torch.zeros((1, 1), dtype=torch.long),
        torch.zeros((1, 1), dtype=torch.long),
        torch.zeros((1, 1), dtype=torch.long),
        torch.full((1, 1), int(actor.encoder.btn_pad_idx), dtype=torch.long),
        torch.full((1, 1), int(actor.encoder.main_pad_idx), dtype=torch.long),
        torch.full((1, 1), int(actor.encoder.cstick_pad_idx), dtype=torch.long),
        actor.init_hidden(1, "cpu"),
    )


def export_onnx_atomic(
    model_or_ac: nn.Module,
    out_path: Path | str,
    *,
    opset_version: int = 18,
    prefer_dynamo: bool = True,
) -> Path:
    """Export static (B=1, L=1) ONNX model atomically via .tmp -> os.replace."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")

    if isinstance(model_or_ac, UltimateActorCritic):
        actor = model_or_ac.actor
        critic = model_or_ac.critic
        ret_norm = model_or_ac.ret_norm
    else:
        actor = model_or_ac  # type: ignore[assignment]
        critic = None
        ret_norm = None

    actor_was_training = actor.training
    actor.eval()
    if critic is not None:
        critic.eval()

    wrapper = OnnxStepWrapper(actor, critic=critic, ret_norm=ret_norm).cpu().eval()
    dummy = _dummy_inputs(actor)

    try:
        exported = False
        if prefer_dynamo:
            try:
                torch.onnx.export(
                    wrapper, dummy, str(tmp),
                    input_names=list(INPUT_NAMES),
                    output_names=list(OUTPUT_NAMES),
                    opset_version=opset_version,
                    dynamo=True,
                    optimize=True,
                )
                exported = True
            except Exception:
                if tmp.exists():
                    tmp.unlink()
        if not exported:
            torch.onnx.export(
                wrapper, dummy, str(tmp),
                input_names=list(INPUT_NAMES),
                output_names=list(OUTPUT_NAMES),
                opset_version=min(opset_version, 17),
                do_constant_folding=True,
                dynamo=False,
            )
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        if actor_was_training:
            actor.train()
    return out


def quantize_dynamic_int8(fp32_onnx: Path | str, out_path: Path | str) -> Path:
    """Create a dynamic INT8 quantized copy strictly for frozen self-play opponents."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = Path(fp32_onnx)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    quantize_dynamic(str(src), str(tmp), weight_type=QuantType.QInt8)
    os.replace(tmp, dst)
    return dst


def make_ort_session(onnx_path: Path | str, *, intra_threads: int = 1, inter_threads: int = 1):
    """Create a low-spin single-thread CPUExecutionProvider ORT session."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = int(intra_threads)
    so.inter_op_num_threads = int(inter_threads)
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


class OnnxStepPolicy:
    """Stateful single-frame ORT runner matching LiveUltimateAgent & act_step_rl exactly."""

    def __init__(
        self,
        onnx_path: Path | str,
        *,
        num_layers: int = 2,
        hidden_dim: int = 384,
        intra_threads: int = 1,
        seed: Optional[int] = None,
    ):
        self.onnx_path = Path(onnx_path)
        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.sess = make_ort_session(self.onnx_path, intra_threads=intra_threads)
        self._rng = np.random.default_rng(seed)

    def init_hidden(self) -> np.ndarray:
        return np.zeros((self.num_layers, 1, self.hidden_dim), dtype=np.float32)

    def forward_logits(
        self,
        enc: Dict[str, Any],
        prev_btn: int,
        prev_main: int,
        prev_cs: int,
        hx: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        feed = {
            "cont": np.asarray(enc["cont"], dtype=np.float32).reshape(1, 1, -1),
            "self_status": np.array([[int(enc["self_status"])]], dtype=np.int64),
            "opp_status": np.array([[int(enc["opp_status"])]], dtype=np.int64),
            "self_motion": np.array([[int(enc["self_motion"])]], dtype=np.int64),
            "opp_motion": np.array([[int(enc["opp_motion"])]], dtype=np.int64),
            "self_char": np.array([[int(enc["self_char"])]], dtype=np.int64),
            "opp_char": np.array([[int(enc["opp_char"])]], dtype=np.int64),
            "stage_idx": np.array([[int(enc["stage_idx"])]], dtype=np.int64),
            "prev_btn": np.array([[int(prev_btn)]], dtype=np.int64),
            "prev_main": np.array([[int(prev_main)]], dtype=np.int64),
            "prev_cstick": np.array([[int(prev_cs)]], dtype=np.int64),
            "hx": np.asarray(hx, dtype=np.float32),
        }
        btn_l, all_main_l, all_cs_l, val, h_out = self.sess.run(None, feed)
        return btn_l, all_main_l, all_cs_l, float(val.reshape(-1)[0]), h_out

    def act_step_rl(
        self,
        enc: Dict[str, Any],
        prev_btn: int,
        prev_main: int,
        prev_cs: int,
        hx: np.ndarray,
        *,
        temperature: float = 1.0,
        sample_buttons: bool = True,
        sample_main: bool = True,
        sample_cstick: bool = True,
    ) -> Tuple[int, int, int, float, float, np.ndarray]:
        btn_l, all_main_l, all_cs_l, val, h_out = self.forward_logits(enc, prev_btn, prev_main, prev_cs, hx)
        b_idx, lp_b = _sample_categorical_np(btn_l, temperature=temperature, sample=sample_buttons, rng=self._rng)
        m_idx, lp_m = _sample_categorical_np(all_main_l[b_idx], temperature=temperature, sample=sample_main, rng=self._rng)
        c_idx, lp_c = _sample_categorical_np(all_cs_l[b_idx], temperature=temperature, sample=sample_cstick, rng=self._rng)
        return b_idx, m_idx, c_idx, float(lp_b + lp_m + lp_c), val, h_out


__all__ = [
    "OnnxStepWrapper",
    "OnnxStepPolicy",
    "export_onnx_atomic",
    "quantize_dynamic_int8",
    "make_ort_session",
]

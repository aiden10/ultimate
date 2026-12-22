"""Canonical observation/action encoding shared identically by shard conversion and live play.

All continuous features (CONT_DIM = 48) are computed through ``_encode_pair`` so offline
.pt shards and live ``StatePacket`` inference match to float16 precision (<= 1e-3) with
zero categorical drift.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .constants import LEGAL_STAGES, compute_is_offstage, get_stage_bounds, resolve_stage

# ---------------------------------------------------------------------------
# Feature layout (CONT_DIM = 48)
# ---------------------------------------------------------------------------
# Per-fighter block (20 dims):
#   0: x / 100              (negate, noise)
#   1: y / 100              (noise)
#   2: vx                   (negate, noise)  -- KineticModule::get_sum_speed_x(-1)
#   3: vy                   (noise)          -- KineticModule::get_sum_speed_y(-1)
#   4: percent / 100
#   5: stocks / 3
#   6: shield_hp / 50
#   7: clip(status_frame, 0, 120) / 60
#   8: clip(status_frame, 0, 15) / 15        -- fine frame counter
#   9: clip(motion_frame, 0, 120) / 60
#  10: jumps_left / 2
#  11: facing {-1, +1}      (negate)
#  12: on_ground {0, 1}
#  13: invulnerable {0, 1}
#  14: is_offstage {0, 1}
#  15: on_plat {0, 1}                        -- grounded & y > floor_y + 3.0
#  16: is_stop {0, 1}                        -- hitlag / freeze
#  17: can_cancel {0, 1}                     -- IASA / cancel window
#  18: clip(hitstun, 0, 120) / 60            -- masked to damage statuses
#  19: clip(shieldstun, 0, 60) / 30          -- masked to GUARD_DAMAGE (30)
#
# Self: 0..19 | Opponent: 20..39 | Relative & Geometry: 40..47:
#  40: (opp_x - self_x) / 100       (negate, noise)
#  41: (opp_y - self_y) / 100       (noise)
#  42: hypot(dx, dy) / 100
#  43: (edge_x - abs(self_x)) / 100 (mirror-invariant; >0 onstage, <0 offstage)
#  44: (self_y - floor_y) / 100
#  45: (edge_x - abs(opp_x)) / 100
#  46: (opp_y - floor_y) / 100
#  47: (self_y - bottom_blast) / 100

FIGHTER_CONT_DIM = 20
CONT_DIM = 48
PLATFORM_CONT_DIM = 6
CONT_DIM_PLAT = CONT_DIM + PLATFORM_CONT_DIM  # 54 (zero-init platform expansion)
CONT_MIRROR_NEGATE_INDICES: Tuple[int, ...] = (0, 2, 11, 20, 22, 31, 40)
CONT_MIRROR_FLIP_INDICES: Tuple[int, ...] = ()
INPUT_NOISE_CONT_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 20, 21, 22, 23, 40, 41)

# Self-block indices used by training / loss weighting
SELF_OFFSTAGE_IDX = 14
SELF_PERCENT_IDX = 4
SELF_STOCKS_IDX = 5
SELF_Y_IDX = 1

# Stage ordering (stable indices for Stage embedding)
STAGE_ORDER: Tuple[str, ...] = ("end", "battle_field", "battle_field_s", "poke_stadium2", "animal_village")
STAGE_KEY_TO_IDX: Dict[str, int] = {k: i for i, k in enumerate(STAGE_ORDER)}
NUM_STAGES = len(STAGE_ORDER)

# Fighter embedding table covers all SSBU v13.0.5 FIGHTER_KIND_* IDs (max 117)
NUM_FIGHTER_IDS = 128

# Damage & guard-damage status allowlists (verified on v13.0.5)
DAMAGE_STATUS_IDS = frozenset({71, 72, 73, 74, 75, 76, 77, 78, 79, 445})
GUARD_DAMAGE_STATUS_ID = 30
ESCAPE_AIR_STATUS_ID = 34

# 5-bit logical button encoding
BTN_ATTACK = 1 << 0
BTN_SPECIAL = 1 << 1
BTN_JUMP = 1 << 2
BTN_GUARD = 1 << 3
BTN_GRAB = 1 << 4
BTN_MASK_ALL = 0x1F

# 5-class C-stick: 0=Neutral, 1=Right, 2=Up, 3=Left, 4=Down
NUM_CSTICK_CLASSES = 5
CSTICK_DEADZONE = 0.25
CSTICK_MIRROR_MAP: Tuple[int, ...] = (0, 3, 2, 1, 4)
CSTICK_CLASS_TO_XY: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 0.0),
    (0.0, 1.0),
    (-1.0, 0.0),
    (0.0, -1.0),
)

DEFAULT_CLUSTERS_PATH = Path(__file__).resolve().parent.parent / "state" / "stick_clusters.json"


# ---------------------------------------------------------------------------
# Artifacts loader (stick clusters + button combo LUT + status/motion vocabs)
# ---------------------------------------------------------------------------
class EncodingSpec:
    """Loaded calibration artifacts from ``state/stick_clusters.json``."""

    def __init__(self, data: Mapping[str, Any]):
        centroids = np.asarray(data["stick_centroids"], dtype=np.float32)
        if centroids.ndim != 2 or centroids.shape[1] != 2:
            raise ValueError(f"bad stick_centroids shape: {centroids.shape}")
        self.stick_centroids: np.ndarray = centroids
        self.num_main_classes: int = int(centroids.shape[0])

        mirror_map = np.asarray(data["stick_mirror_map"], dtype=np.int64)
        if mirror_map.shape != (self.num_main_classes,):
            raise ValueError(f"bad stick_mirror_map shape: {mirror_map.shape}")
        # Verify exact involution
        for c in range(self.num_main_classes):
            mc = int(mirror_map[c])
            if int(mirror_map[mc]) != c:
                raise ValueError(f"mirror_map not an involution at {c} -> {mc} -> {mirror_map[mc]}")
        self.stick_mirror_map: np.ndarray = mirror_map

        self.button_bitmasks: List[int] = [int(m) & BTN_MASK_ALL for m in data["button_combo_bitmasks"]]
        self.num_button_combos: int = len(self.button_bitmasks)
        self.bitmask_to_combo: Dict[int, int] = {m: i for i, m in enumerate(self.button_bitmasks)}

        lut = [int(x) for x in data["button_fallback_lut"]]
        if len(lut) != 32:
            raise ValueError(f"button_fallback_lut must have length 32, got {len(lut)}")
        self.button_fallback_lut: np.ndarray = np.asarray(lut, dtype=np.int64)

        self.status_to_idx: Dict[int, int] = {int(k): int(v) for k, v in data["status_vocab"].items()}
        self.num_statuses: int = max(self.status_to_idx.values(), default=0) + 1

        self.motion_to_idx: Dict[int, int] = {int(k): int(v) for k, v in data["motion_vocab"].items()}
        self.num_motions: int = max(self.motion_to_idx.values(), default=0) + 1

        # Extra mask/pad indices for prev_action embeddings
        self.btn_pad_idx: int = self.num_button_combos
        self.main_pad_idx: int = self.num_main_classes
        self.cstick_pad_idx: int = NUM_CSTICK_CLASSES

        self.metadata: Dict[str, Any] = dict(data.get("meta", {}))

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CLUSTERS_PATH) -> "EncodingSpec":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def encode_status(self, status_id: int) -> int:
        return self.status_to_idx.get(int(status_id), 0)

    def encode_motion(self, motion_kind: int) -> int:
        return self.motion_to_idx.get(int(motion_kind), 0)

    def encode_button_mask(self, mask: int) -> int:
        m = int(mask) & BTN_MASK_ALL
        idx = self.bitmask_to_combo.get(m)
        if idx is not None:
            return idx
        return int(self.button_fallback_lut[m])

    def decode_button_combo(self, combo_idx: int) -> int:
        i = int(combo_idx)
        if 0 <= i < self.num_button_combos:
            return self.button_bitmasks[i]
        return 0

    def encode_main_stick(self, sx: float, sy: float) -> int:
        dx = self.stick_centroids[:, 0] - float(sx)
        dy = self.stick_centroids[:, 1] - float(sy)
        return int(np.argmin(dx * dx + dy * dy))

    def encode_main_stick_batch(self, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
        """Vectorized nearest-centroid assignment for (T,) arrays."""
        x = np.asarray(sx, dtype=np.float32)[:, None]
        y = np.asarray(sy, dtype=np.float32)[:, None]
        cx = self.stick_centroids[None, :, 0]
        cy = self.stick_centroids[None, :, 1]
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        return np.argmin(d2, axis=1).astype(np.int16)

    def decode_main_stick(self, cls_idx: int) -> Tuple[float, float]:
        i = int(cls_idx)
        if 0 <= i < self.num_main_classes:
            return float(self.stick_centroids[i, 0]), float(self.stick_centroids[i, 1])
        return 0.0, 0.0

    def to_model_config(self) -> Dict[str, int]:
        return {
            "cont_dim": CONT_DIM,
            "num_statuses": self.num_statuses,
            "num_motions": self.num_motions,
            "num_fighters": NUM_FIGHTER_IDS,
            "num_stages": NUM_STAGES,
            "num_main_classes": self.num_main_classes,
            "num_cstick_classes": NUM_CSTICK_CLASSES,
            "num_button_combos": self.num_button_combos,
        }


# ---------------------------------------------------------------------------
# Scalar & vectorized encoders (single source of truth)
# ---------------------------------------------------------------------------
def encode_cstick(cx: float, cy: float) -> int:
    if abs(cx) < CSTICK_DEADZONE and abs(cy) < CSTICK_DEADZONE:
        return 0
    if abs(cx) >= abs(cy):
        return 1 if cx > 0.0 else 3
    return 2 if cy > 0.0 else 4


def encode_cstick_batch(cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    x = np.asarray(cx, dtype=np.float32)
    y = np.asarray(cy, dtype=np.float32)
    out = np.zeros(x.shape, dtype=np.int8)
    active = (np.abs(x) >= CSTICK_DEADZONE) | (np.abs(y) >= CSTICK_DEADZONE)
    horiz = active & (np.abs(x) >= np.abs(y))
    vert = active & ~horiz
    out[horiz & (x > 0.0)] = 1
    out[horiz & (x <= 0.0)] = 3
    out[vert & (y > 0.0)] = 2
    out[vert & (y <= 0.0)] = 4
    return out


def stage_id_to_idx(raw_stage_id: int) -> int:
    key = resolve_stage(int(raw_stage_id))
    if key is None:
        return 0
    return STAGE_KEY_TO_IDX.get(key, 0)


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _safe_float(v: float) -> float:
    f = float(v)
    return f if math.isfinite(f) else 0.0


def _write_fighter_block(
    out: np.ndarray,
    offset: int,
    *,
    x: float, y: float, vx: float, vy: float,
    percent: float, stocks: int, shield_hp: float,
    status_id: int, status_frame: int, motion_frame: float,
    jumps_left: int, facing: int, on_ground: int, invulnerable: int,
    is_stop: int, can_cancel: int, hitstun: float, shieldstun: float,
    bounds: Mapping[str, Any],
) -> None:
    floor_y = float(bounds.get("floor_y", bounds.get("stage_y", 0.0)))
    og = 1 if on_ground else 0
    offstage = 1.0 if compute_is_offstage(x, y, bounds["stage_id"], bool(og)) else 0.0
    on_plat = 1.0 if (og and y > floor_y + 3.0) else 0.0
    hs = hitstun if (int(status_id) in DAMAGE_STATUS_IDS and hitstun > 0.0) else 0.0
    ss = shieldstun if (int(status_id) == GUARD_DAMAGE_STATUS_ID and shieldstun > 0.0) else 0.0

    out[offset + 0] = _safe_float(x) / 100.0
    out[offset + 1] = _safe_float(y) / 100.0
    out[offset + 2] = _safe_float(vx)
    out[offset + 3] = _safe_float(vy)
    out[offset + 4] = _safe_float(percent) / 100.0
    out[offset + 5] = float(stocks) / 3.0
    out[offset + 6] = _safe_float(shield_hp) / 50.0
    out[offset + 7] = _clip(float(status_frame), 0.0, 120.0) / 60.0
    out[offset + 8] = _clip(float(status_frame), 0.0, 15.0) / 15.0
    out[offset + 9] = _clip(_safe_float(motion_frame), 0.0, 120.0) / 60.0
    out[offset + 10] = float(jumps_left) / 2.0
    out[offset + 11] = -1.0 if int(facing) < 0 else 1.0
    out[offset + 12] = float(og)
    out[offset + 13] = 1.0 if invulnerable else 0.0
    out[offset + 14] = offstage
    out[offset + 15] = on_plat
    out[offset + 16] = 1.0 if is_stop else 0.0
    out[offset + 17] = 1.0 if can_cancel else 0.0
    out[offset + 18] = _clip(_safe_float(hs), 0.0, 120.0) / 60.0
    out[offset + 19] = _clip(_safe_float(ss), 0.0, 60.0) / 30.0


def compute_platform_features(
    sx: float,
    sy: float,
    s_on_ground: bool,
    ox: float,
    oy: float,
    o_on_ground: bool,
    bounds: Mapping[str, Any],
) -> np.ndarray:
    """6 mirror-invariant platform geometry features for CONT_DIM 48->54 expansion."""
    floor_y = float(bounds.get("floor_y", bounds.get("stage_y", 0.0)))
    plats = bounds.get("platforms") or []
    is_bf = 1.0 if len(plats) > 0 else 0.0
    self_on_plat = 1.0 if (s_on_ground and sy > floor_y + 1.0) else 0.0
    opp_on_plat = 1.0 if (o_on_ground and oy > floor_y + 1.0) else 0.0

    # Nearest edge distance on current or overhead platform containing sx (0 on FD / outside span).
    plat_dx_edge = 0.0
    best_dist_y = 1e9
    surface_y = floor_y
    for p in plats:
        xl = float(p["x_left"])
        xr = float(p["x_right"])
        py = float(p["y"])
        if xl <= sx <= xr:
            if py <= sy + 0.5 and py > surface_y:
                surface_y = py
            dy_abs = abs(py - sy)
            if dy_abs < best_dist_y:
                best_dist_y = dy_abs
                plat_dx_edge = min(sx - xl, xr - sx) / 50.0

    height_above_surface = (sy - surface_y) / 100.0
    opp_above_self_on_plat = 1.0 if (opp_on_plat > 0.5 and oy > sy + 5.0) else 0.0
    return np.asarray(
        [self_on_plat, opp_on_plat, plat_dx_edge, height_above_surface, opp_above_self_on_plat, is_bf],
        dtype=np.float32,
    )


def encode_live_frame(
    state: Any,
    self_port: int,
    spec: EncodingSpec,
    *,
    include_platforms: bool = False,
) -> Dict[str, Any]:
    """Encode a single live ``libultimate.GameState`` for ``self_port`` (0 or 1).

    Returns numpy scalars/arrays matching ``encode_episode_for_port`` exactly.
    """
    opp_port = 1 - int(self_port)
    sp = state.players[int(self_port)]
    op = state.players[opp_port]
    bounds = get_stage_bounds(int(state.stage_id))
    edge_x = float(bounds.get("edge_x", abs(float(bounds["right_edge"]))))
    floor_y = float(bounds.get("floor_y", bounds.get("stage_y", 0.0)))
    bottom_blast = float(bounds["bottom_blast"])

    cont = np.zeros((CONT_DIM,), dtype=np.float32)
    _write_fighter_block(
        cont, 0,
        x=float(sp.x), y=float(sp.y), vx=float(sp.vx), vy=float(sp.vy),
        percent=float(sp.percent), stocks=int(sp.stocks), shield_hp=float(sp.shield_hp),
        status_id=int(sp.status_id), status_frame=int(sp.status_frame), motion_frame=float(sp.motion_frame),
        jumps_left=int(sp.jumps_left), facing=int(sp.facing), on_ground=int(sp.on_ground),
        invulnerable=int(sp.invulnerable), is_stop=int(sp.is_stop), can_cancel=int(sp.can_cancel),
        hitstun=float(sp.hitstun_frames), shieldstun=float(sp.shieldstun_frames),
        bounds=bounds,
    )
    _write_fighter_block(
        cont, FIGHTER_CONT_DIM,
        x=float(op.x), y=float(op.y), vx=float(op.vx), vy=float(op.vy),
        percent=float(op.percent), stocks=int(op.stocks), shield_hp=float(op.shield_hp),
        status_id=int(op.status_id), status_frame=int(op.status_frame), motion_frame=float(op.motion_frame),
        jumps_left=int(op.jumps_left), facing=int(op.facing), on_ground=int(op.on_ground),
        invulnerable=int(op.invulnerable), is_stop=int(op.is_stop), can_cancel=int(op.can_cancel),
        hitstun=float(op.hitstun_frames), shieldstun=float(op.shieldstun_frames),
        bounds=bounds,
    )
    sx, sy = _safe_float(sp.x), _safe_float(sp.y)
    ox, oy = _safe_float(op.x), _safe_float(op.y)
    dx = ox - sx
    dy = oy - sy
    cont[40] = dx / 100.0
    cont[41] = dy / 100.0
    cont[42] = math.hypot(dx, dy) / 100.0
    cont[43] = (edge_x - abs(sx)) / 100.0
    cont[44] = (sy - floor_y) / 100.0
    cont[45] = (edge_x - abs(ox)) / 100.0
    cont[46] = (oy - floor_y) / 100.0
    cont[47] = (sy - bottom_blast) / 100.0

    if include_platforms:
        pf = compute_platform_features(
            sx, sy, bool(sp.on_ground), ox, oy, bool(op.on_ground), bounds,
        )
        cont = np.concatenate([cont, pf], axis=0)

    # Quantize to float16 and back so live encoding matches stored shard precision identically.
    cont = cont.astype(np.float16).astype(np.float32)

    return {
        "cont": cont,
        "self_status": spec.encode_status(int(sp.status_id)),
        "opp_status": spec.encode_status(int(op.status_id)),
        "self_motion": spec.encode_motion(int(sp.motion_kind)),
        "opp_motion": spec.encode_motion(int(op.motion_kind)),
        "self_char": max(0, min(NUM_FIGHTER_IDS - 1, int(sp.fighter_id))),
        "opp_char": max(0, min(NUM_FIGHTER_IDS - 1, int(op.fighter_id))),
        "stage_idx": stage_id_to_idx(int(state.stage_id)),
        "ctrl_btn_combo": spec.encode_button_mask(int(sp.ctrl.buttons)),
        "ctrl_main_stick": spec.encode_main_stick(float(sp.ctrl.stick_x), float(sp.ctrl.stick_y)),
        "ctrl_cstick": encode_cstick(float(sp.ctrl.cstick_x), float(sp.ctrl.cstick_y)),
    }


def _encode_pair_vectorized(
    state_f32: np.ndarray,
    status_id: np.ndarray,
    status_frame: np.ndarray,
    discrete_i8: np.ndarray,
    port: int,
    bounds: Mapping[str, Any],
    *,
    include_platforms: bool = False,
) -> np.ndarray:
    t_len = int(state_f32.shape[0])
    out = np.zeros((t_len, CONT_DIM_PLAT if include_platforms else CONT_DIM), dtype=np.float32)
    edge_x = float(bounds.get("edge_x", abs(float(bounds["right_edge"]))))
    floor_y = float(bounds.get("floor_y", bounds.get("stage_y", 0.0)))
    bottom_blast = float(bounds["bottom_blast"])
    dmg_list = list(DAMAGE_STATUS_IDS)

    for slot, off in ((port, 0), (1 - port, FIGHTER_CONT_DIM)):
        sf = state_f32[:, slot, :]
        di = discrete_i8[:, slot, :]
        sid = status_id[:, slot]
        sfr = status_frame[:, slot].astype(np.float32)

        x = np.nan_to_num(sf[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(sf[:, 1], nan=0.0, posinf=0.0, neginf=0.0)
        vx = np.nan_to_num(sf[:, 2], nan=0.0, posinf=0.0, neginf=0.0)
        vy = np.nan_to_num(sf[:, 3], nan=0.0, posinf=0.0, neginf=0.0)
        pct = np.nan_to_num(sf[:, 4], nan=0.0, posinf=0.0, neginf=0.0)
        sh = np.nan_to_num(sf[:, 5], nan=0.0, posinf=0.0, neginf=0.0)
        mf = np.nan_to_num(sf[:, 6], nan=0.0, posinf=0.0, neginf=0.0)
        hs = np.nan_to_num(sf[:, 7], nan=0.0, posinf=0.0, neginf=0.0)
        ss = np.nan_to_num(sf[:, 8], nan=0.0, posinf=0.0, neginf=0.0)

        og = di[:, 3] != 0
        offstage = (~og) & ((x < float(bounds["left_edge"])) | (x > float(bounds["right_edge"])) |
                            (y < floor_y - 4.0) | (y <= bottom_blast))
        on_plat = og & (y > floor_y + 3.0)
        hs_masked = np.where(np.isin(sid, dmg_list) & (hs > 0.0), hs, 0.0)
        ss_masked = np.where((sid == GUARD_DAMAGE_STATUS_ID) & (ss > 0.0), ss, 0.0)

        out[:, off + 0] = x / 100.0
        out[:, off + 1] = y / 100.0
        out[:, off + 2] = vx
        out[:, off + 3] = vy
        out[:, off + 4] = pct / 100.0
        out[:, off + 5] = di[:, 0].astype(np.float32) / 3.0
        out[:, off + 6] = sh / 50.0
        out[:, off + 7] = np.clip(sfr, 0.0, 120.0) / 60.0
        out[:, off + 8] = np.clip(sfr, 0.0, 15.0) / 15.0
        out[:, off + 9] = np.clip(mf, 0.0, 120.0) / 60.0
        out[:, off + 10] = di[:, 1].astype(np.float32) / 2.0
        out[:, off + 11] = np.where(di[:, 2] < 0, -1.0, 1.0)
        out[:, off + 12] = og.astype(np.float32)
        out[:, off + 13] = (di[:, 4] != 0).astype(np.float32)
        out[:, off + 14] = offstage.astype(np.float32)
        out[:, off + 15] = on_plat.astype(np.float32)
        out[:, off + 16] = (di[:, 6] != 0).astype(np.float32)
        out[:, off + 17] = (di[:, 7] != 0).astype(np.float32)
        out[:, off + 18] = np.clip(hs_masked, 0.0, 120.0) / 60.0
        out[:, off + 19] = np.clip(ss_masked, 0.0, 60.0) / 30.0

    sx = np.nan_to_num(state_f32[:, port, 0], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    sy = np.nan_to_num(state_f32[:, port, 1], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ox = np.nan_to_num(state_f32[:, 1 - port, 0], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    oy = np.nan_to_num(state_f32[:, 1 - port, 1], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    dx = ox - sx
    dy = oy - sy

    out[:, 40] = dx / 100.0
    out[:, 41] = dy / 100.0
    out[:, 42] = np.hypot(dx, dy) / 100.0
    out[:, 43] = (edge_x - np.abs(sx)) / 100.0
    out[:, 44] = (sy - floor_y) / 100.0
    out[:, 45] = (edge_x - np.abs(ox)) / 100.0
    out[:, 46] = (oy - floor_y) / 100.0
    out[:, 47] = (sy - bottom_blast) / 100.0
    if include_platforms:
        plats = bounds.get("platforms") or []
        is_bf = 1.0 if len(plats) > 0 else 0.0
        s_og = discrete_i8[:, port, 3] != 0
        o_og = discrete_i8[:, 1 - port, 3] != 0
        self_on_plat = (s_og & (sy > floor_y + 1.0)).astype(np.float32)
        opp_on_plat = (o_og & (oy > floor_y + 1.0)).astype(np.float32)
        plat_dx_edge = np.zeros((t_len,), dtype=np.float32)
        best_dist_y = np.full((t_len,), 1e9, dtype=np.float32)
        surface_y = np.full((t_len,), floor_y, dtype=np.float32)
        for p in plats:
            xl = float(p["x_left"])
            xr = float(p["x_right"])
            py = float(p["y"])
            in_span = (xl <= sx) & (sx <= xr)
            upd_surf = in_span & (py <= sy + 0.5) & (py > surface_y)
            surface_y = np.where(upd_surf, py, surface_y)
            dy_abs = np.abs(py - sy)
            upd_edge = in_span & (dy_abs < best_dist_y)
            best_dist_y = np.where(upd_edge, dy_abs, best_dist_y)
            edge_dist = np.minimum(sx - xl, xr - sx) / 50.0
            plat_dx_edge = np.where(upd_edge, edge_dist, plat_dx_edge)
        height_above_surface = (sy - surface_y) / 100.0
        opp_above_self_on_plat = ((opp_on_plat > 0.5) & (oy > sy + 5.0)).astype(np.float32)
        out[:, 48] = self_on_plat
        out[:, 49] = opp_on_plat
        out[:, 50] = plat_dx_edge
        out[:, 51] = height_above_surface
        out[:, 52] = opp_above_self_on_plat
        out[:, 53] = is_bf
    return out


def compute_sd_mask(
    stocks: np.ndarray,
    percent: np.ndarray,
    *,
    mask_frames: int = 120,
    max_percent: float = 45.0,
    no_damage_frames: int = 180,
) -> np.ndarray:
    """Return boolean mask (True = keep, False = mask out SD lead-up).

    Masks the ``mask_frames`` preceding any stock drop where the player had ``percent < max_percent``
    and took no damage in the prior ``no_damage_frames`` frames (Melee Phase C safeguard).
    """
    t_len = int(stocks.shape[0])
    keep = np.ones((t_len,), dtype=bool)
    if t_len < 2 or mask_frames <= 0:
        return keep
    pct_delta = np.diff(percent, prepend=percent[0])
    took_dmg = pct_delta > 0.1
    last_dmg = -10**9
    for t in range(t_len):
        if took_dmg[t]:
            last_dmg = t
        if t > 0 and int(stocks[t]) < int(stocks[t - 1]):
            if float(percent[t - 1]) < max_percent and (t - last_dmg) > no_damage_frames:
                lo = max(0, t - mask_frames)
                keep[lo:t + 1] = False
    return keep


def encode_episode_for_port(
    episode: Mapping[str, Any],
    port: int,
    spec: EncodingSpec,
    *,
    mask_sd_frames: int = 120,
    sd_mask_max_percent: float = 45.0,
    include_platforms: bool = False,
) -> Dict[str, np.ndarray]:
    """Convert one raw ``.npz`` episode into zero-delay BC training arrays for ``port``.

    Causal alignment (``state_end_t_input_t``):
      ``obs[t]``        = state at end of frame ``t``   (t = 0 .. T-2)
      ``prev_action[t]``= input consumed on frame ``t`` (t = 0 .. T-2)
      ``target[t]``     = input consumed on frame ``t+1`` (t = 0 .. T-2)
    """
    meta_raw = episode["meta_json"]
    meta_str = np.asarray(meta_raw).item()
    if isinstance(meta_str, (bytes, bytearray)):
        meta_str = meta_str.decode("utf-8")
    meta = json.loads(str(meta_str))

    state_f32 = np.asarray(episode["state_f32"], dtype=np.float32)
    motion_kind = np.asarray(episode["motion_kind"], dtype=np.uint64)
    status_id = np.asarray(episode["status_id"], dtype=np.int16)
    status_frame = np.asarray(episode["status_frame"], dtype=np.int16)
    stick_f16 = np.asarray(episode["stick_f16"], dtype=np.float32)
    discrete_i8 = np.asarray(episode["discrete_i8"], dtype=np.int8)
    buttons_u8 = np.asarray(episode["buttons_u8"], dtype=np.uint8)

    t_full = int(state_f32.shape[0])
    if t_full < 2:
        raise ValueError(f"episode too short for causal pairing (T={t_full})")

    raw_stage_id = int(meta["raw_stage_id"])
    bounds = get_stage_bounds(raw_stage_id)
    opp = 1 - int(port)

    cont_all = _encode_pair_vectorized(
        state_f32, status_id, status_frame, discrete_i8, int(port), bounds,
        include_platforms=include_platforms,
    )

    # Quantized controls for every frame 0..T-1
    btns_all = np.asarray([spec.encode_button_mask(int(b)) for b in buttons_u8[:, port]], dtype=np.int16)
    main_all = spec.encode_main_stick_batch(stick_f16[:, port, 0], stick_f16[:, port, 1])
    cstick_all = encode_cstick_batch(stick_f16[:, port, 2], stick_f16[:, port, 3]).astype(np.int8)

    # Map statuses & motion_kinds through compact vocabularies
    s_status_all = np.asarray([spec.encode_status(int(x)) for x in status_id[:, port]], dtype=np.int16)
    o_status_all = np.asarray([spec.encode_status(int(x)) for x in status_id[:, opp]], dtype=np.int16)
    s_motion_all = np.asarray([spec.encode_motion(int(x)) for x in motion_kind[:, port]], dtype=np.int16)
    o_motion_all = np.asarray([spec.encode_motion(int(x)) for x in motion_kind[:, opp]], dtype=np.int16)

    # Zero-delay causal shift: length L = T - 1
    L = t_full - 1
    fids = meta["fighter_ids"]
    self_char = max(0, min(NUM_FIGHTER_IDS - 1, int(fids[port])))
    opp_char = max(0, min(NUM_FIGHTER_IDS - 1, int(fids[opp])))
    stage_i = stage_id_to_idx(raw_stage_id)

    valid_mask = compute_sd_mask(
        discrete_i8[:t_full, port, 0],
        state_f32[:t_full, port, 4],
        mask_frames=int(mask_sd_frames),
        max_percent=float(sd_mask_max_percent),
    )[:L]

    return {
        "cont": cont_all[:L].astype(np.float16),
        "self_status": s_status_all[:L],
        "opp_status": o_status_all[:L],
        "self_motion": s_motion_all[:L],
        "opp_motion": o_motion_all[:L],
        "self_char": np.full((L,), self_char, dtype=np.int16),
        "opp_char": np.full((L,), opp_char, dtype=np.int16),
        "stage_idx": np.full((L,), stage_i, dtype=np.int8),
        "prev_btn": btns_all[:L],
        "prev_main": main_all[:L],
        "prev_cstick": cstick_all[:L],
        "tgt_btn": btns_all[1:L + 1],
        "tgt_main": main_all[1:L + 1],
        "tgt_cstick": cstick_all[1:L + 1],
        "valid_mask": valid_mask.astype(np.uint8),
    }


def mirror_cont_numpy(cont: np.ndarray) -> np.ndarray:
    out = cont.copy()
    out[..., list(CONT_MIRROR_NEGATE_INDICES)] = -out[..., list(CONT_MIRROR_NEGATE_INDICES)]
    return out


__all__ = [
    "FIGHTER_CONT_DIM", "CONT_DIM", "PLATFORM_CONT_DIM", "CONT_DIM_PLAT",
    "compute_platform_features",
    "CONT_MIRROR_NEGATE_INDICES", "CONT_MIRROR_FLIP_INDICES", "INPUT_NOISE_CONT_INDICES",
    "SELF_OFFSTAGE_IDX", "SELF_PERCENT_IDX", "SELF_STOCKS_IDX", "SELF_Y_IDX",
    "STAGE_ORDER", "STAGE_KEY_TO_IDX", "NUM_STAGES", "NUM_FIGHTER_IDS",
    "DAMAGE_STATUS_IDS", "GUARD_DAMAGE_STATUS_ID", "ESCAPE_AIR_STATUS_ID",
    "BTN_ATTACK", "BTN_SPECIAL", "BTN_JUMP", "BTN_GUARD", "BTN_GRAB", "BTN_MASK_ALL",
    "NUM_CSTICK_CLASSES", "CSTICK_DEADZONE", "CSTICK_MIRROR_MAP", "CSTICK_CLASS_TO_XY",
    "DEFAULT_CLUSTERS_PATH", "EncodingSpec",
    "encode_cstick", "encode_cstick_batch", "stage_id_to_idx",
    "encode_live_frame", "encode_episode_for_port", "compute_sd_mask", "mirror_cont_numpy",
]

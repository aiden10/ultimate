#!/usr/bin/env python3
"""Fast single-threaded synthetic unit tests for Phase 2 & 3 modules.

Covers clusters, encoding (live vs shard parity), collect_bc, dataset, model, train, and eval_live
without launching ssbu.exe so it runs safely alongside background CPU match collection.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.gamestate import (  # noqa: E402
    ControllerState,
    GameState,
    MatchState,
    PlayerState,
)
from libultimate.replay import episode_from_states, save_raw_episode  # noqa: E402
from src.clusters import (  # noqa: E402
    MUST_INCLUDE_BUTTON_MASKS,
    build_button_combo_lut,
    build_symmetric_stick_clusters,
    fit_from_raw_dir,
    save_clusters,
)
from src.collect_bc import _load_or_create_split, convert_split  # noqa: E402
from src.dataset import (  # noqa: E402
    StatefulSequenceLoader,
    UltimateSequenceStore,
    apply_horizontal_mirror,
    iter_shard_groups,
    list_shards,
)
from src.encoding import (  # noqa: E402
    BTN_ATTACK,
    BTN_GRAB,
    BTN_GUARD,
    BTN_JUMP,
    BTN_SPECIAL,
    CONT_DIM,
    CONT_MIRROR_NEGATE_INDICES,
    CSTICK_MIRROR_MAP,
    ESCAPE_AIR_STATUS_ID,
    GUARD_DAMAGE_STATUS_ID,
    NUM_CSTICK_CLASSES,
    EncodingSpec,
    compute_sd_mask,
    encode_episode_for_port,
    encode_live_frame,
    mirror_cont_numpy,
)
from src.eval_live import LiveUltimateAgent, _compute_match_stats  # noqa: E402
from src.model import (  # noqa: E402
    UltimateBCModel,
    apply_prev_action_span_dropout,
    load_bc_checkpoint,
    save_bc_checkpoint,
)
from src.train import build_parser, compute_frame_weights, train as train_bc  # noqa: E402


def _make_synthetic_states(
    t_len: int = 80,
    *,
    stage_id: int = 3,
    fids: tuple[int, int] = (24, 22),
    match_id: int = 1,
    winner_port: int = 0,
    seed: int = 0,
) -> list[GameState]:
    rng = np.random.default_rng(seed)
    states: list[GameState] = []

    # Prepend one COUNTDOWN state and append one RESULTS state for eval_live tests.
    cd = GameState(frame=0, match_state=MatchState.COUNTDOWN, stage_id=stage_id, match_id=match_id, num_ports=2)
    cd.players[0] = PlayerState(fighter_id=fids[0], stocks=3, facing=1, on_ground=1, status_id=0, motion_kind=100)
    cd.players[1] = PlayerState(fighter_id=fids[1], stocks=3, facing=-1, on_ground=1, status_id=0, motion_kind=100)
    states.append(cd)

    btn_choices = [0, BTN_ATTACK, BTN_SPECIAL, BTN_JUMP, BTN_GUARD, BTN_GRAB, BTN_JUMP | BTN_ATTACK]
    for t in range(t_len):
        st = GameState(frame=t, match_state=MatchState.IN_GAME, stage_id=stage_id, match_id=match_id, num_ports=2)
        for p in (0, 1):
            is_bf_plat = (stage_id == 0 and t % 15 < 5)
            on_ground = 1 if (t % 10 < 5) else 0
            x = float(rng.uniform(-100.0, 100.0))
            if is_bf_plat:
                y = 24.13
                on_ground = 1
            elif on_ground:
                y = 0.0
            else:
                y = float(rng.uniform(-20.0, 60.0))
            # Exercise damage allowlist, non-damage bogus hitstun, GUARD_DAMAGE, and bogus shieldstun.
            if t % 12 == 0:
                status_id, hitstun, shieldstun = 74, 15.0, 0.0
            elif t % 12 == 1:
                status_id, hitstun, shieldstun = 445, 8.0, 0.0
            elif t % 12 == 2:
                status_id, hitstun, shieldstun = 79, 5.0, 0.0
            elif t % 12 == 3:
                status_id, hitstun, shieldstun = 0, 12.0, 9.0  # should be masked to 0!
            elif t % 12 == 4:
                status_id, hitstun, shieldstun = GUARD_DAMAGE_STATUS_ID, 0.0, 11.0
            elif t % 12 == 5:
                status_id, hitstun, shieldstun = ESCAPE_AIR_STATUS_ID, 0.0, 0.0
            else:
                status_id, hitstun, shieldstun = 54 if not on_ground else 4, 0.0, 0.0

            st.players[p] = PlayerState(
                fighter_id=fids[p],
                entry_id=p,
                motion_kind=int(1000 + (t % 6) * 17 + p * 3),
                x=x,
                y=y,
                vx=float(rng.uniform(-3.0, 3.0)),
                vy=float(rng.uniform(-3.0, 3.0)),
                percent=float(t * 0.5 + p * 10.0),
                shield_hp=float(50.0 - (t % 30)),
                status_id=status_id,
                status_frame=t % 40,
                motion_frame=float(t % 50),
                hitstun_frames=hitstun,
                shieldstun_frames=shieldstun,
                stocks=max(1, 3 - (t // 40)),
                jumps_left=int(t % 3),
                facing=-1 if (t + p) % 2 else 1,
                on_ground=on_ground,
                invulnerable=1 if (t % 17 == 0) else 0,
                situation_kind=0 if on_ground else 2,
                is_stop=1 if (t % 11 == 0) else 0,
                can_cancel=1 if (t % 7 == 0) else 0,
                ctrl=ControllerState(
                    stick_x=float(rng.uniform(-1.0, 1.0)),
                    stick_y=float(rng.uniform(-1.0, 1.0)),
                    cstick_x=float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0])),
                    cstick_y=float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0])),
                    buttons=int(rng.choice(btn_choices)),
                ),
            )
        states.append(st)

    res = GameState(
        frame=t_len, match_state=MatchState.RESULTS, stage_id=stage_id,
        match_id=match_id, num_ports=2, winner_port=winner_port,
    )
    res.players[0] = PlayerState(fighter_id=fids[0], stocks=1 if winner_port == 0 else 0, status_id=0, motion_kind=100)
    res.players[1] = PlayerState(fighter_id=fids[1], stocks=1 if winner_port == 1 else 0, status_id=0, motion_kind=100)
    states.append(res)
    return states


def _make_raw_dir(tmp: Path) -> Path:
    raw_dir = tmp / "raw_replays"
    raw_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("ep_0001.npz", 3, (24, 24), ("ganon", "ganon"), 0, 1),   # ditto on FD
        ("ep_0002.npz", 0, (24, 22), ("ganon", "lucina"), 0, 2),  # ganon P1 on BF
        ("ep_0003.npz", 0, (11, 24), ("captain", "ganon"), 1, 3), # ganon P2 on BF
        ("ep_0004.npz", 3, (24, 26), ("ganon", "roy"), 0, 4),     # ganon P1 on FD
        ("ep_0005.npz", 3, (24, 35), ("ganon", "ike"), 0, 5),     # ganon P1 on FD
    ]
    for name, stage_id, fids, fnames, winner, mid in specs:
        states = _make_synthetic_states(t_len=96, stage_id=stage_id, fids=fids, match_id=mid, winner_port=winner, seed=mid)
        ep = episode_from_states(states, fighter_names=fnames, seed=mid, match_index=mid - 1)
        save_raw_episode(raw_dir / name, ep)
    return raw_dir


class Phase23TestSuite(unittest.TestCase):
    def test_clusters_symmetry_and_button_lut(self) -> None:
        rng = np.random.default_rng(7)
        angles = rng.uniform(0, 2 * np.pi, size=4000)
        radii = rng.choice([0.0, 0.55, 1.0], size=4000, p=[0.2, 0.3, 0.5])
        xy = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1).astype(np.float32)
        centroids, mirror_map = build_symmetric_stick_clusters(xy, k_half=16, seed=42)
        self.assertEqual(centroids.shape, (37, 2))
        self.assertEqual(tuple(centroids[0]), (0.0, 0.0))
        self.assertEqual(len(mirror_map), 37)
        for c in range(37):
            mc = mirror_map[c]
            self.assertEqual(mirror_map[mc], c)
            self.assertAlmostEqual(float(centroids[mc, 0]), -float(centroids[c, 0]), places=6)
            self.assertAlmostEqual(float(centroids[mc, 1]), float(centroids[c, 1]), places=6)

        counts = Counter({0: 5000, BTN_ATTACK: 800, BTN_JUMP: 600, BTN_GUARD: 500, BTN_ATTACK | BTN_GUARD | BTN_GRAB: 1})
        combos, lut, cov = build_button_combo_lut(counts, coverage_target=0.995)
        self.assertGreaterEqual(cov, 0.995)
        self.assertEqual(len(lut), 32)
        for m in MUST_INCLUDE_BUTTON_MASKS:
            self.assertIn(m, combos)
        # Subset fallback: Attack|Guard|Grab should map to Attack|Guard (subset) rather than invalid mask
        fb_idx = lut[BTN_ATTACK | BTN_GUARD | BTN_GRAB]
        self.assertEqual(combos[fb_idx] & (BTN_ATTACK | BTN_GUARD | BTN_GRAB), combos[fb_idx])

        # Custom must_include omitting 0 must still succeed safely.
        combos2, lut2, _ = build_button_combo_lut(Counter({BTN_ATTACK: 10}), must_include=(BTN_ATTACK,))
        self.assertIn(0, combos2)
        self.assertEqual(len(lut2), 32)

    def test_fit_clusters_and_encoding_live_vs_shard_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw_dir = _make_raw_dir(tmp)
            art = fit_from_raw_dir(raw_dir, target_fighter="ganon", k_half=16, seed=42)
            out = save_clusters(art, tmp / "state" / "stick_clusters.json")
            spec = EncodingSpec.load(out)
            self.assertEqual(spec.num_main_classes, 37)
            self.assertGreaterEqual(art["meta"]["actual_coverage"], 0.995)

            # Live vs vectorized episode parity on both FD (3) and BF (0), both ports.
            for stage_id, fids, fnames in (
                (3, (24, 22), ("ganon", "lucina")),
                (0, (24, 24), ("ganon", "ganon")),
            ):
                states = _make_synthetic_states(t_len=64, stage_id=stage_id, fids=fids, match_id=9, seed=100 + stage_id)
                ig_states = [s for s in states if s.match_state == MatchState.IN_GAME]
                ep = episode_from_states(states, fighter_names=fnames, seed=9)
                for port in (0, 1):
                    enc_ep = encode_episode_for_port(ep, port, spec, mask_sd_frames=0)
                    max_diff = 0.0
                    cat_mismatches = 0
                    for t in range(len(ig_states) - 1):
                        live_t = encode_live_frame(ig_states[t], port, spec)
                        live_tp1 = encode_live_frame(ig_states[t + 1], port, spec)

                        diff = float(np.max(np.abs(live_t["cont"] - enc_ep["cont"][t].astype(np.float32))))
                        max_diff = max(max_diff, diff)
                        for k in ("self_status", "opp_status", "self_motion", "opp_motion",
                                  "self_char", "opp_char", "stage_idx"):
                            if int(live_t[k]) != int(enc_ep[k][t]):
                                cat_mismatches += 1
                        # Causal alignment: prev_action[t] == input[t], target[t] == input[t+1]
                        if (int(live_t["ctrl_btn_combo"]) != int(enc_ep["prev_btn"][t]) or
                                int(live_t["ctrl_main_stick"]) != int(enc_ep["prev_main"][t]) or
                                int(live_t["ctrl_cstick"]) != int(enc_ep["prev_cstick"][t])):
                            cat_mismatches += 1
                        if (int(live_tp1["ctrl_btn_combo"]) != int(enc_ep["tgt_btn"][t]) or
                                int(live_tp1["ctrl_main_stick"]) != int(enc_ep["tgt_main"][t]) or
                                int(live_tp1["ctrl_cstick"]) != int(enc_ep["tgt_cstick"][t])):
                            cat_mismatches += 1

                    self.assertLessEqual(max_diff, 1e-3, f"stage={stage_id} port={port} max_diff={max_diff}")
                    self.assertEqual(cat_mismatches, 0, f"stage={stage_id} port={port} mismatches={cat_mismatches}")

                    # Mirror involution check
                    cont = enc_ep["cont"].astype(np.float32)
                    mir = mirror_cont_numpy(cont)
                    mir2 = mirror_cont_numpy(mir)
                    np.testing.assert_allclose(mir2, cont, atol=0.0)
                    for idx in CONT_MIRROR_NEGATE_INDICES:
                        np.testing.assert_allclose(mir[:, idx], -cont[:, idx], atol=0.0)

    def test_sd_mask_behavior(self) -> None:
        # Case 1: low-% no-recent-damage SD at the VERY last frame -> masked
        stocks = np.full((300,), 3, dtype=np.int8)
        stocks[-1] = 2
        pct = np.full((300,), 20.0, dtype=np.float32)
        mask = compute_sd_mask(stocks, pct, mask_frames=120, max_percent=45.0, no_damage_frames=180)
        self.assertFalse(bool(mask[-1]))
        self.assertFalse(bool(mask[299 - 120]))
        self.assertTrue(bool(mask[299 - 121]))

        # Case 2: high-% KO (>= 45%) -> NOT masked
        pct_hi = np.full((300,), 80.0, dtype=np.float32)
        mask_hi = compute_sd_mask(stocks, pct_hi, mask_frames=120, max_percent=45.0, no_damage_frames=180)
        self.assertTrue(bool(np.all(mask_hi)))

        # Case 3: low-% stock drop WITH damage 50 frames ago (<= 180) -> NOT masked
        pct_dmg = np.full((300,), 10.0, dtype=np.float32)
        pct_dmg[250:] = 25.0
        mask_dmg = compute_sd_mask(stocks, pct_dmg, mask_frames=120, max_percent=45.0, no_damage_frames=180)
        self.assertTrue(bool(np.all(mask_dmg)))

    def test_collect_bc_split_lock_and_ditto_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw_dir = _make_raw_dir(tmp)
            spec = EncodingSpec(fit_from_raw_dir(raw_dir, target_fighter="ganon", k_half=16, seed=42))
            split_path = tmp / "state" / "bc_split.json"
            paths = sorted(raw_dir.glob("*.npz"))

            tr1, va1 = _load_or_create_split(paths, split_path, val_frac=0.2, seed=42)
            self.assertEqual(len(va1), 1)
            self.assertEqual(len(tr1), 4)
            va1_stems = {p.stem for p in va1}

            # Adding a new match keeps val locked and routes the new match strictly to train.
            extra_states = _make_synthetic_states(t_len=48, stage_id=3, fids=(24, 22), match_id=99, seed=99)
            save_raw_episode(raw_dir / "ep_0006.npz", episode_from_states(extra_states, fighter_names=("ganon", "lucina")))
            tr2, va2 = _load_or_create_split(sorted(raw_dir.glob("*.npz")), split_path, val_frac=0.2, seed=42)
            self.assertEqual({p.stem for p in va2}, va1_stems)
            self.assertIn("ep_0006", {p.stem for p in tr2})

            # Extract shards from all 5 original paths: 1 ditto (2 traj) + 4 non-ditto (4 traj) = 6 trajectories.
            metas = convert_split(paths, tmp / "train_shards", spec, split="train", target_fighter="ganon", shard_size_matches=3)
            self.assertEqual(len(metas), 2)
            self.assertEqual(sum(m["num_trajectories"] for m in metas), 6)
            shards = list_shards(tmp / "train_shards")
            self.assertEqual(len(shards), 2)
            groups = list(iter_shard_groups(shards, max_shards_in_ram=1, shuffle=True, seed=1))
            self.assertEqual(len(groups), 2)
            self.assertEqual({p.name for g in groups for p in g}, {p.name for p in shards})

            # Verify non-ditto P2 extraction on ep_0003 (captain vs ganon) has self_char=24, opp_char=11
            store = UltimateSequenceStore(shards)
            self.assertEqual(store.num_trajectories, 6)
            self.assertEqual(store.num_frames, 6 * 95)
            chars = set(zip(store.data["self_char"].tolist(), store.data["opp_char"].tolist()))
            self.assertIn((24, 24), chars)
            self.assertIn((24, 22), chars)
            self.assertIn((24, 11), chars)
            store.release()

    def test_dataset_mirror_and_stateful_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw_dir = _make_raw_dir(tmp)
            spec = EncodingSpec(fit_from_raw_dir(raw_dir, target_fighter="ganon", k_half=16, seed=42))
            paths = sorted(raw_dir.glob("*.npz"))
            convert_split(paths, tmp / "shards", spec, split="train", target_fighter="ganon", shard_size_matches=5)
            store = UltimateSequenceStore(list_shards(tmp / "shards"))

            loader = StatefulSequenceLoader(
                store, spec, batch_size=3, seq_len=32, burn_in_frames=8,
                mirror_prob=1.0, shuffle=False, seed=0, device="cpu",
            )
            batches = list(loader)
            self.assertGreaterEqual(len(batches), 4)
            # First batch: all fresh trajectories -> resets=True and burn-in frames masked out.
            b0 = batches[0]
            self.assertTrue(bool(torch.all(b0["resets"])))
            self.assertEqual(float(b0["loss_mask"][:, :8].sum().item()), 0.0)
            self.assertTrue(bool(torch.all(b0["mirror_mask"])))
            # Second batch continues same trajectories -> resets=False and mirror_mask stays True.
            b1 = batches[1]
            self.assertFalse(bool(torch.any(b1["resets"])))
            self.assertTrue(bool(torch.all(b1["mirror_mask"])))

            # Direct mirror test confirming PAD indices remain untouched and double-mirror is identity.
            main_m = torch.tensor(spec.stick_mirror_map, dtype=torch.long)
            cs_m = torch.tensor(CSTICK_MIRROR_MAP, dtype=torch.long)
            sample = {
                "cont": torch.randn((2, 4, CONT_DIM), dtype=torch.float32),
                "prev_main": torch.tensor([[5, spec.main_pad_idx, 0, 21], [6, 7, 8, 9]], dtype=torch.long),
                "tgt_main": torch.tensor([[22, 1, 2, 3], [spec.main_pad_idx, 5, 6, 7]], dtype=torch.long),
                "prev_cstick": torch.tensor([[1, 3, 2, spec.cstick_pad_idx], [0, 4, 1, 2]], dtype=torch.long),
                "tgt_cstick": torch.tensor([[3, 1, 4, 2], [spec.cstick_pad_idx, 0, 3, 1]], dtype=torch.long),
            }
            mm = torch.tensor([True, False], dtype=torch.bool)
            m1 = apply_horizontal_mirror(sample, mm, main_m, cs_m, spec.main_pad_idx, spec.cstick_pad_idx)
            self.assertEqual(int(m1["prev_main"][0, 1].item()), spec.main_pad_idx)
            self.assertEqual(int(m1["prev_cstick"][0, 3].item()), spec.cstick_pad_idx)
            self.assertEqual(int(m1["prev_main"][0, 0].item()), int(spec.stick_mirror_map[5]))
            self.assertEqual(int(m1["prev_cstick"][0, 0].item()), 3)
            self.assertEqual(int(m1["prev_cstick"][0, 1].item()), 1)
            # Row 1 untouched
            self.assertTrue(torch.equal(m1["cont"][1], sample["cont"][1]))
            m2 = apply_horizontal_mirror(m1, mm, main_m, cs_m, spec.main_pad_idx, spec.cstick_pad_idx)
            for k in sample:
                self.assertTrue(torch.equal(m2[k], sample[k]), f"double-mirror mismatch for {k}")
            store.release()

    def test_model_proj_zero_init_span_dropout_and_ckpt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec_data = fit_from_raw_dir(_make_raw_dir(tmp), target_fighter="ganon", k_half=16, seed=42)
            spec = EncodingSpec(spec_data)
            cfg = spec.to_model_config()

            # Span dropout check (normal L and short L < min_span)
            pb = torch.zeros((4, 128), dtype=torch.long)
            pm = torch.zeros((4, 128), dtype=torch.long)
            pc = torch.zeros((4, 128), dtype=torch.long)
            pb_d, pm_d, pc_d = apply_prev_action_span_dropout(
                pb, pm, pc,
                btn_pad_idx=spec.btn_pad_idx, main_pad_idx=spec.main_pad_idx, cstick_pad_idx=spec.cstick_pad_idx,
                drop_prob=0.4, min_span=4, max_span=16,
            )
            frac = float((pb_d == spec.btn_pad_idx).float().mean().item())
            self.assertGreater(frac, 0.05)
            self.assertLess(frac, 0.90)
            self.assertTrue(torch.equal(pb_d == spec.btn_pad_idx, pm_d == spec.main_pad_idx))
            self.assertTrue(torch.equal(pb_d == spec.btn_pad_idx, pc_d == spec.cstick_pad_idx))

            # Short L < min_span check: drop_prob=0.5 shouldn't always drop 100% of rows
            pb_s = torch.zeros((64, 2), dtype=torch.long)
            pb_sd, _, _ = apply_prev_action_span_dropout(
                pb_s, pb_s, pb_s,
                btn_pad_idx=spec.btn_pad_idx, main_pad_idx=spec.main_pad_idx, cstick_pad_idx=spec.cstick_pad_idx,
                drop_prob=0.5, min_span=4, max_span=16,
            )
            s_frac = float((pb_sd == spec.btn_pad_idx).float().mean().item())
            self.assertGreater(s_frac, 0.1)
            self.assertLess(s_frac, 0.9)

            # Zero-init residual projectile encoder produces IDENTICAL output to proj_dim=0 before training.
            torch.manual_seed(123)
            m0 = UltimateBCModel(cfg, hidden_dim=64, num_layers=2, dropout=0.0, span_dropout=0.0, input_noise_std=0.0, proj_dim=0)
            torch.manual_seed(123)
            mp = UltimateBCModel(cfg, hidden_dim=64, num_layers=2, dropout=0.0, span_dropout=0.0, input_noise_std=0.0, proj_dim=10)
            # Copy shared weights cleanly so RNG divergence from creating proj_enc can't interfere.
            shared = {k: v.clone() for k, v in m0.state_dict().items()}
            mp_sd = mp.state_dict()
            for k, v in shared.items():
                mp_sd[k] = v
            mp.load_state_dict(mp_sd)
            m0.eval()
            mp.eval()

            batch = {
                "cont": torch.randn((2, 8, CONT_DIM)),
                "self_status": torch.zeros((2, 8), dtype=torch.long),
                "opp_status": torch.zeros((2, 8), dtype=torch.long),
                "self_motion": torch.zeros((2, 8), dtype=torch.long),
                "opp_motion": torch.zeros((2, 8), dtype=torch.long),
                "self_char": torch.full((2, 8), 24, dtype=torch.long),
                "opp_char": torch.full((2, 8), 22, dtype=torch.long),
                "stage_idx": torch.zeros((2, 8), dtype=torch.long),
                "prev_btn": torch.zeros((2, 8), dtype=torch.long),
                "prev_main": torch.zeros((2, 8), dtype=torch.long),
                "prev_cstick": torch.zeros((2, 8), dtype=torch.long),
                "tgt_btn": torch.zeros((2, 8), dtype=torch.long),
                "proj": torch.randn((2, 8, 10)) * 5.0,
            }
            b0, ma0, c0, h0 = m0(batch, None, target_buttons=None)
            bp, map_, cp, hp = mp(batch, None, target_buttons=None)
            self.assertTrue(torch.allclose(b0, bp, atol=0.0))
            self.assertTrue(torch.allclose(ma0, map_, atol=0.0))
            self.assertTrue(torch.allclose(c0, cp, atol=0.0))
            self.assertTrue(torch.allclose(h0, hp, atol=0.0))

            # Checkpoint save/load round-trip
            ckpt_path = save_bc_checkpoint(tmp / "ckpt.pt", m0, spec_data, epoch=3, step=99, val_metrics={"val_loss": 0.5})
            ml, spec_l, raw_ckpt = load_bc_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(raw_ckpt["epoch"], 3)
            self.assertEqual(spec_l.num_main_classes, 37)
            bl, mal, cl, hl = ml(batch, None, target_buttons=None)
            self.assertTrue(torch.allclose(b0, bl, atol=0.0))
            self.assertTrue(torch.allclose(ma0, mal, atol=0.0))
            self.assertTrue(torch.allclose(c0, cl, atol=0.0))
            self.assertTrue(torch.allclose(h0, hl, atol=0.0))

            # act_step stochastic & greedy
            obs1 = {k: v[:1, :1] for k, v in batch.items() if k not in ("tgt_btn", "proj")}
            btn, main, cs, h1 = ml.act_step(obs1, None, temperature=1.0, sample_buttons=True, sample_main=True, sample_cstick=True)
            self.assertTrue(0 <= btn < spec.num_button_combos)
            self.assertTrue(0 <= main < spec.num_main_classes)
            self.assertTrue(0 <= cs < NUM_CSTICK_CLASSES)
            self.assertEqual(tuple(h1.shape), (2, 1, 64))

    def test_train_weights_and_tiny_overfit(self) -> None:
        # Weighting check (cap at 6.0)
        cont = torch.zeros((1, 4, CONT_DIM))
        cont[0, 1, 14] = 1.0  # offstage
        cont[0, 3, 14] = 1.0  # offstage + onset -> 4*2=8 -> capped at 6.0
        batch = {
            "cont": cont,
            "prev_btn": torch.tensor([[0, 0, 0, 0]]),
            "tgt_btn": torch.tensor([[0, 0, 1, 1]]),
            "loss_mask": torch.tensor([[1.0, 1.0, 1.0, 1.0]]),
        }
        w = compute_frame_weights(batch, offstage_weight=4.0, onset_weight=2.0, max_weight=6.0)
        np.testing.assert_allclose(w[0].numpy(), [1.0, 4.0, 2.0, 6.0], atol=1e-6)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw_dir = _make_raw_dir(tmp)
            spec_data = fit_from_raw_dir(raw_dir, target_fighter="ganon", k_half=16, seed=42)
            clusters_path = save_clusters(spec_data, tmp / "clusters.json")
            spec = EncodingSpec(spec_data)
            convert_split([raw_dir / "ep_0002.npz"], tmp / "shards", spec, split="train", target_fighter="ganon")
            shard = tmp / "shards" / "shard_0000.pt"

            args = build_parser().parse_args([
                "--overfit-shard", str(shard),
                "--clusters", str(clusters_path),
                "--out", str(tmp / "overfit.pt"),
                "--metrics-csv", str(tmp / "metrics.csv"),
                "--hidden-dim", "64",
                "--num-layers", "1",
                "--batch-size", "1",
                "--seq-len", "95",
                "--epochs", "80",
                "--lr", "1e-2",
                "--threads", "1",
                "--device", "cpu",
            ])
            m = train_bc(args)
            self.assertTrue((tmp / "overfit.pt").is_file())
            self.assertTrue((tmp / "metrics.csv").is_file())
            self.assertGreater(m["val_main_acc_nn"], 0.85)
            self.assertGreater(m["val_button_macro_f1"], 0.85)

    def test_eval_live_agent_gating_delay_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec_data = fit_from_raw_dir(_make_raw_dir(tmp), target_fighter="ganon", k_half=16, seed=42)
            spec = EncodingSpec(spec_data)
            model = UltimateBCModel(spec.to_model_config(), hidden_dim=32, num_layers=1, dropout=0.0, span_dropout=0.0, input_noise_std=0.0)
            agent = LiveUltimateAgent(model, spec, temperature=1.0, reaction_delay_frames=12)

            states = _make_synthetic_states(t_len=30, stage_id=0, fids=(24, 22), match_id=7, winner_port=0, seed=7)
            # COUNTDOWN packet must return None and leave _hx untouched.
            self.assertIsNone(agent.step(states[0], self_port=0))
            self.assertIsNone(agent._hx)

            ig = [s for s in states if s.match_state == MatchState.IN_GAME]
            # First 12 IN_GAME frames buffer inside FIFO delay queue -> neutral OVERRIDE, _hx still None.
            for t in range(12):
                act = agent.step(ig[t], self_port=0)
                self.assertIsNotNone(act)
                self.assertEqual(act.buttons, 0)
                self.assertEqual(act.stick_x, 0.0)
                self.assertIsNone(agent._hx)
            # Frame 12 pops ig[0] and advances _hx.
            act12 = agent.step(ig[12], self_port=0)
            self.assertIsNotNone(act12)
            self.assertIsNotNone(agent._hx)
            # RESULTS packet returns None and does not advance _hx further.
            hx_snap = agent._hx.clone()
            self.assertIsNone(agent.step(states[-1], self_port=0))
            self.assertTrue(torch.equal(agent._hx, hx_snap))
            # Match ID change resets agent state cleanly.
            s_next = _make_synthetic_states(t_len=5, stage_id=3, fids=(24, 22), match_id=8, seed=8)[0]
            self.assertIsNone(agent.step(s_next, self_port=0))
            self.assertIsNone(agent._hx)
            self.assertEqual(len(agent._delay_queue), 0)
            self.assertEqual(agent._prev_btn, spec.btn_pad_idx)

            # _compute_match_stats tracks offstage vs onstage AD/min separately
            stats_states = _make_synthetic_states(t_len=60, stage_id=3, fids=(24, 22), match_id=10, winner_port=0, seed=10)
            ig2 = [s for s in stats_states if s.match_state == MatchState.IN_GAME]
            for s in ig2:
                if s.players[0].status_id == ESCAPE_AIR_STATUS_ID:
                    s.players[0].status_id = 4
            # Frame 5: onstage ESCAPE_AIR; frame 20: offstage ESCAPE_AIR
            ig2[5].players[0].status_id = ESCAPE_AIR_STATUS_ID
            ig2[5].players[0].x = 0.0
            ig2[5].players[0].y = 10.0
            ig2[5].players[0].on_ground = 0
            ig2[20].players[0].status_id = ESCAPE_AIR_STATUS_ID
            ig2[20].players[0].x = 120.0
            ig2[20].players[0].y = -10.0
            ig2[20].players[0].on_ground = 0
            st = _compute_match_stats(stats_states, agent_port=0)
            self.assertEqual(st["won"], 1.0)
            self.assertAlmostEqual(st["onstage_ad_per_min"], 60.0, places=3)   # 1 AD / (1/60 min)
            self.assertAlmostEqual(st["offstage_ad_per_min"], 60.0, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

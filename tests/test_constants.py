"""Verification tests for the probed src/constants.py table."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from libultimate.gamestate import Stage, STAGE_ID_MAP  # noqa: E402
from src.constants import (  # noqa: E402
    FIGHTER_ID_TO_NAME, FIGHTER_NAME_TO_ID, LEGAL_STAGES, STAGE_ALIASES,
    compute_is_offstage, get_stage_bounds, resolve_stage,
)


class ConstantsTest(unittest.TestCase):
    def test_legal_stages_complete(self):
        expected = {"battle_field", "battle_field_s", "end", "poke_stadium2", "animal_village"}
        self.assertEqual(set(LEGAL_STAGES), expected)
        self.assertEqual(len(FIGHTER_ID_TO_NAME), len(FIGHTER_NAME_TO_ID))

    def test_stage_ids_match_bridge(self):
        for name, bounds in LEGAL_STAGES.items():
            self.assertIn(name, STAGE_ID_MAP)
            self.assertEqual(bounds["stage_id"], STAGE_ID_MAP[name])
        self.assertEqual(Stage.BATTLEFIELD.value, "battle_field")
        self.assertEqual(Stage.FINAL_DESTINATION.value, "end")
        self.assertEqual(Stage.SMASHVILLE.value, "animal_village")
        self.assertEqual(Stage.POKEMON_STADIUM_2.value, "poke_stadium2")
        self.assertEqual(Stage.SMALL_BATTLEFIELD.value, "battle_field_s")
        self.assertEqual(LEGAL_STAGES["battle_field"]["stage_id"], STAGE_ID_MAP[Stage.BATTLEFIELD])
        self.assertEqual(LEGAL_STAGES["end"]["stage_id"], STAGE_ID_MAP[Stage.FINAL_DESTINATION])
        self.assertEqual(LEGAL_STAGES["animal_village"]["stage_id"], STAGE_ID_MAP[Stage.SMASHVILLE])
        self.assertEqual(LEGAL_STAGES["poke_stadium2"]["stage_id"], STAGE_ID_MAP[Stage.POKEMON_STADIUM_2])
        self.assertEqual(LEGAL_STAGES["battle_field_s"]["stage_id"], STAGE_ID_MAP[Stage.SMALL_BATTLEFIELD])

    def test_stage_bounds_geometry(self):
        for name, b in LEGAL_STAGES.items():
            self.assertLess(b["left_edge"], 0.0, name)
            self.assertGreater(b["right_edge"], 0.0, name)
            self.assertLessEqual(abs(b["left_edge"]), abs(b["right_edge"]) + 5, name)
            self.assertLess(b["left_blast"], b["left_edge"], name)
            self.assertGreater(b["right_blast"], b["right_edge"], name)
            self.assertGreater(b["top_blast"], 20.0, name)
            self.assertLess(b["bottom_blast"], 0.0, name)
            self.assertEqual(len(b["camera_range"]), 4)
            self.assertEqual(len(b["blastzones"]), 4)
            self.assertEqual(b["blastzones"], [b["left_blast"], b["right_blast"], b["top_blast"], b["bottom_blast"]])

    def test_fighter_ids(self):
        for name, expected in {"mario": 0, "fox": 7, "captain": 11, "lucina": 22, "ganon": 24, "roy": 26, "ike": 35, "wolf": 47}.items():
            self.assertEqual(FIGHTER_NAME_TO_ID[name], expected)
            self.assertEqual(FIGHTER_ID_TO_NAME[expected], name)
        for required in ("ganon", "captain", "lucina", "roy", "ike"):
            self.assertIn(required, FIGHTER_NAME_TO_ID)
        self.assertGreaterEqual(len(FIGHTER_NAME_TO_ID), 70)

    def test_bf_platforms_and_fd(self):
        bf = LEGAL_STAGES["battle_field"]
        self.assertEqual(len(bf["platforms"]), 3)
        by_name = {p["name"]: p for p in bf["platforms"]}
        self.assertAlmostEqual(by_name["left"]["y"], 24.13, places=2)
        self.assertAlmostEqual(by_name["right"]["y"], 24.13, places=2)
        self.assertAlmostEqual(by_name["top"]["y"], 47.2, places=2)
        self.assertAlmostEqual(by_name["left"]["x_left"], -by_name["right"]["x_right"], places=2)
        self.assertAlmostEqual(by_name["left"]["x_right"], -by_name["right"]["x_left"], places=2)
        self.assertEqual(LEGAL_STAGES["end"]["platforms"], [])
        self.assertAlmostEqual(LEGAL_STAGES["end"]["edge_x"], 79.1, places=1)

    def test_aliases_and_resolution(self):
        self.assertEqual(resolve_stage("battlefield"), "battle_field")
        self.assertEqual(resolve_stage("final_destination"), "end")
        self.assertEqual(resolve_stage("smashville"), "animal_village")
        self.assertEqual(resolve_stage("ps2"), "poke_stadium2")
        self.assertEqual(resolve_stage(STAGE_ID_MAP[Stage.FINAL_DESTINATION]), "end")
        self.assertEqual(resolve_stage(Stage.FINAL_DESTINATION), "end")
        self.assertEqual(resolve_stage(Stage.BATTLEFIELD), "battle_field")
        self.assertEqual(get_stage_bounds("fd")["stage_id"], 3)

    def test_offstage_rule(self):
        for name, b in LEGAL_STAGES.items():
            self.assertFalse(compute_is_offstage(0.0, 0.0, name, True), name)
            self.assertFalse(compute_is_offstage(0.0, 30.0, name, False), name)
            self.assertTrue(compute_is_offstage(b["left_edge"] - 1.0, 20.0, name, False), name)
            self.assertTrue(compute_is_offstage(b["right_edge"] + 1.0, 20.0, name, False), name)
            self.assertTrue(compute_is_offstage(0.0, -10.0, name, False), name)
            # grounded overrides horizontal position (e.g. ledge/wall animations)
            self.assertFalse(compute_is_offstage(b["right_edge"] + 5.0, 0.0, name, True), name)
        class P:
            x = 90.0
            y = 5.0
            on_ground = 0
        self.assertTrue(compute_is_offstage(P(), "end"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

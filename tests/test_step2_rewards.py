"""Unit tests for Step 2: Proving `DIoU-Shaped` solves `Visual-RFT` small-target dead-zone & blocks reward hacking."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rewards_diou import (
    compute_diou_shaped_score,
    compute_grpo_group_advantages,
    compute_iou,
    diou_shaped_accuracy_reward,
    vanilla_visual_rft_iou_reward,
    visual_format_reward,
)
from rsvg_protocol import orig_bbox_to_qwen25_grid


def _wrap_ans(grid_box: list[int], label: str = "windmill") -> str:
    return f"<think>Locating small {label} in aerial image.</think><answer>{json.dumps({'bbox_2d': grid_box, 'label': label})}</answer>"


class TestStep2Rewards(unittest.TestCase):
    def test_small_target_cold_start_gradient_recovery(self) -> None:
        """Prove upstream `vanilla_iou` has 0 advantage on 4 near-miss small boxes while `diou_shaped` gives monotonic gradient."""
        w, h = 800, 800
        gt = [656.0, 618.0, 704.0, 668.0]  # 48x50 small wind turbine (<0.4% area)
        # 4 non-overlapping rollouts at progressively larger spatial offsets from GT
        cand_orig_boxes = [
            [600.0, 618.0, 648.0, 668.0],  # 8px away from GT edge (very close!)
            [520.0, 560.0, 568.0, 610.0],  # ~140px away
            [320.0, 320.0, 368.0, 370.0],  # ~440px away
            [40.0, 50.0, 140.0, 160.0],    # ~800px away, wrong scale
        ]
        completions = [_wrap_ans(orig_bbox_to_qwen25_grid(b, w, h)) for b in cand_orig_boxes]

        vanilla_r = vanilla_visual_rft_iou_reward(completions, [gt] * 4, [w] * 4, [h] * 4)
        self.assertEqual(vanilla_r, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(compute_grpo_group_advantages(vanilla_r), [0.0, 0.0, 0.0, 0.0])

        diou_r = diou_shaped_accuracy_reward(completions, [gt] * 4, [w] * 4, [h] * 4, category=["windmill"] * 4)
        self.assertTrue(diou_r[0] > diou_r[1] > diou_r[2] > diou_r[3] > 0.0)
        adv = compute_grpo_group_advantages(diou_r)
        self.assertGreater(adv[0], 0.8)
        self.assertLess(adv[3], -0.8)

    def test_strict_dominance_prevents_non_overlap_reward_hacking(self) -> None:
        """Any overlapping prediction must strictly outscore EVERY non-overlapping prediction."""
        w, h = 800, 800
        gt = [400.0, 400.0, 460.0, 460.0]
        # Best possible non-overlapping box right next to GT
        non_overlap = compute_diou_shaped_score([339.0, 400.0, 399.0, 460.0], gt, w, h)
        self.assertEqual(non_overlap["iou"], 0.0)
        self.assertLessEqual(non_overlap["reward"], 0.20)

        # Modest overlapping box (IoU > 0.15)
        overlap = compute_diou_shaped_score([420.0, 420.0, 480.0, 480.0], gt, w, h)
        self.assertGreater(overlap["iou"], 0.15)
        self.assertGreater(overlap["reward"], non_overlap["reward"])

    def test_format_reward_penalizes_degenerate_and_malformed_boxes(self) -> None:
        good = _wrap_ans([100, 120, 180, 220])
        inverted = _wrap_ans([300, 300, 100, 100])
        no_think = '<answer>{"bbox_2d": [100, 120, 180, 220]}</answer>'
        garbage = "I cannot see any target."
        scores = visual_format_reward([good, inverted, no_think, garbage])
        self.assertEqual(scores, [0.25, 0.0, 0.10, 0.0])

    def test_exact_match_reaches_full_localization_score(self) -> None:
        res = compute_diou_shaped_score([120, 150, 220, 280], [120, 150, 220, 280], 800, 800)
        self.assertAlmostEqual(res["iou"], 1.0)
        self.assertAlmostEqual(res["reward"], 1.0)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Step 3: Zoom-in ROI Crop affine projection, small-target refinement, and stratified eval."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_rsvg_bench import aggregate_records
from prepare_rsvg_data import build_local_demo_pack
from rewards_diou import compute_iou
from rsvg_protocol import orig_bbox_to_qwen25_grid
from visual_zoom_agent import (
    BaseVLMBackend,
    ZOOM_UPSCALED_SIDE,
    compute_zoom_roi_window,
    inverse_map_roi_bbox,
    run_visual_grounding_agent,
)


class _SimulatedCoarseToFineBackend(BaseVLMBackend):
    """Simulates realistic VLM behavior: coarse scan has 14px jitter (IoU ~0.41 on small object), zoomed scan has 2px error (IoU >0.88)."""

    name = "SimCoarseToFineVLM"

    def __init__(self, gt_orig: list[float], full_w: int, full_h: int) -> None:
        self.gt_orig = gt_orig
        self.full_w = full_w
        self.full_h = full_h
        self.calls = 0
        self.last_roi: list[int] = [0, 0, full_w, full_h]

    def generate_grounding(
        self,
        image_obj_or_bytes: Any,
        image_w: int,
        image_h: int,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        self.calls += 1
        x1, y1, x2, y2 = self.gt_orig
        if self.calls == 1:
            # Stage 1 on full image: shifted by +16px right, +14px down -> IoU < 0.50 on small target!
            coarse = [x1 + 16.0, y1 + 14.0, x2 + 16.0, y2 + 14.0]
            self.last_roi = compute_zoom_roi_window(coarse, self.full_w, self.full_h)
            grid = orig_bbox_to_qwen25_grid(coarse, image_w, image_h)
            return f'<think>Coarse scan found small windmill candidate.</think><answer>{json.dumps({"bbox_2d": grid, "label": "windmill"})}</answer>'

        # Stage 2 on zoomed 560x560 ROI: high token resolution reduces boundary error to 1px!
        rx1, ry1, rx2, ry2 = self.last_roi
        sx = ZOOM_UPSCALED_SIDE / float(rx2 - rx1)
        sy = ZOOM_UPSCALED_SIDE / float(ry2 - ry1)
        local_true = [
            (x1 - rx1) * sx + 1.0,
            (y1 - ry1) * sy + 1.0,
            (x2 - rx1) * sx - 1.0,
            (y2 - ry1) * sy - 1.0,
        ]
        grid2 = orig_bbox_to_qwen25_grid(local_true, ZOOM_UPSCALED_SIDE, ZOOM_UPSCALED_SIDE)
        return f'<think>Zoomed ROI clearly resolves turbine blades and base.</think><answer>{json.dumps({"bbox_2d": grid2, "label": "windmill"})}</answer>'


class TestStep3ZoomAgent(unittest.TestCase):
    def test_roi_window_clamping_and_affine_inverse_roundtrip(self) -> None:
        w, h = 800, 800
        # Target right near bottom-right corner
        true_box = [732.0, 740.0, 776.0, 784.0]
        roi = compute_zoom_roi_window(true_box, w, h)
        self.assertEqual(roi[2], 800)
        self.assertEqual(roi[3], 800)
        self.assertGreaterEqual(roi[2] - roi[0], 210)

        # Forward map true_box into upscaled 560x560 crop, then inverse_map back
        rx1, ry1, rx2, ry2 = roi
        local_box = [
            (true_box[0] - rx1) * ZOOM_UPSCALED_SIDE / (rx2 - rx1),
            (true_box[1] - ry1) * ZOOM_UPSCALED_SIDE / (ry2 - ry1),
            (true_box[2] - rx1) * ZOOM_UPSCALED_SIDE / (rx2 - rx1),
            (true_box[3] - ry1) * ZOOM_UPSCALED_SIDE / (ry2 - ry1),
        ]
        recovered = inverse_map_roi_bbox(local_box, roi, ZOOM_UPSCALED_SIDE, ZOOM_UPSCALED_SIDE, w, h)
        for a, b in zip(true_box, recovered):
            self.assertAlmostEqual(a, b, delta=0.5)

    def test_zoom_agent_lifts_small_target_past_iou50_and_iou75(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            build_local_demo_pack(tmp_p)
            test_rows = json.loads((tmp_p / "rsvg_test.json").read_text(encoding="utf-8"))
            small_row = next(r for r in test_rows if r["scale_bucket"] == "small")
            gt = small_row["bbox_orig"]

            backend = _SimulatedCoarseToFineBackend(gt, int(small_row["width"]), int(small_row["height"]))
            res = run_visual_grounding_agent(
                image_path=Path(small_row["image_path"]),
                query=small_row["query"],
                width=int(small_row["width"]),
                height=int(small_row["height"]),
                backend=backend,
                enable_zoom=True,
            )
            self.assertTrue(res["zoom_triggered"])
            self.assertTrue(res["zoom_accepted"])
            coarse_iou = compute_iou(res["coarse_bbox_orig"], gt)
            refined_iou = compute_iou(res["bbox_orig"], gt)
            self.assertLess(coarse_iou, 0.50)
            self.assertGreater(refined_iou, 0.85)

    def test_large_target_skips_unnecessary_zoom(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            build_local_demo_pack(tmp_p)
            test_rows = json.loads((tmp_p / "rsvg_test.json").read_text(encoding="utf-8"))
            large_row = next(r for r in test_rows if r["scale_bucket"] == "large")
            gt = large_row["bbox_orig"]

            backend = _SimulatedCoarseToFineBackend(gt, int(large_row["width"]), int(large_row["height"]))
            res = run_visual_grounding_agent(
                image_path=Path(large_row["image_path"]),
                query=large_row["query"],
                width=int(large_row["width"]),
                height=int(large_row["height"]),
                backend=backend,
                enable_zoom=True,
            )
            self.assertFalse(res["zoom_triggered"])
            self.assertEqual(len(res["steps"]), 1)

    def test_stratified_aggregation_metrics(self) -> None:
        recs = [
            {"scale_bucket": "small", "iou": 0.82, "coarse_iou": 0.42, "format_strict": True, "zoom_triggered": True, "latency_ms": 420.0},
            {"scale_bucket": "medium", "iou": 0.76, "coarse_iou": 0.76, "format_strict": True, "zoom_triggered": False, "latency_ms": 210.0},
            {"scale_bucket": "large", "iou": 0.45, "coarse_iou": 0.45, "format_strict": False, "zoom_triggered": False, "latency_ms": 200.0},
        ]
        agg = aggregate_records(recs, "test_arm", "sha123", True)
        self.assertAlmostEqual(agg["acc50"], 66.67)
        self.assertEqual(agg["by_scale"]["small"]["acc50"], 100.0)
        self.assertEqual(agg["by_scale"]["large"]["acc50"], 0.0)


if __name__ == "__main__":
    unittest.main()

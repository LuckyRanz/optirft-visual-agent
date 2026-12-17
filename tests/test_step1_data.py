"""Unit tests for Step 1: Qwen2.5-VL `smart_resize` coordinate algebra, parser, and zero-leakage splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_rsvg_data import build_local_demo_pack
from rsvg_protocol import (
    audit_splits_zero_leakage,
    classify_scale_bucket,
    compute_area_ratio,
    orig_bbox_to_qwen25_grid,
    parse_grounding_prediction,
    qwen25_grid_to_orig_bbox,
    smart_resize,
)


class TestStep1DataAndCoords(unittest.TestCase):
    def test_smart_resize_multiples_of_28(self) -> None:
        for h, w in [(800, 800), (1024, 768), (2048, 1536), (120, 160)]:
            rh, rw = smart_resize(h, w)
            self.assertEqual(rh % 28, 0)
            self.assertEqual(rw % 28, 0)

    def test_qwen25_coordinate_roundtrip_accuracy(self) -> None:
        orig_w, orig_h = 800, 800
        orig_box = [656.0, 618.0, 704.0, 668.0]  # Tiny wind turbine (<0.4% area)
        grid_box = orig_bbox_to_qwen25_grid(orig_box, orig_w, orig_h)
        recovered = qwen25_grid_to_orig_bbox(grid_box, orig_w, orig_h)
        for a, b in zip(orig_box, recovered):
            self.assertAlmostEqual(a, b, delta=1.5)

    def test_scale_stratification_buckets(self) -> None:
        self.assertEqual(classify_scale_bucket(compute_area_ratio([0, 0, 48, 48], 800, 800)), "small")
        self.assertEqual(classify_scale_bucket(compute_area_ratio([0, 0, 180, 180], 800, 800)), "medium")
        self.assertEqual(classify_scale_bucket(compute_area_ratio([0, 0, 400, 350], 800, 800)), "large")

    def test_parse_grounding_prediction_variants(self) -> None:
        strict_out = '<think>Target wind turbine is in bottom right.</think><answer>{"bbox_2d": [638, 601, 684, 649], "label": "windmill"}</answer>'
        p1 = parse_grounding_prediction(strict_out)
        self.assertTrue(p1["ok"])
        self.assertTrue(p1["format_strict"])
        self.assertEqual(p1["bbox_2d"], [638.0, 601.0, 684.0, 649.0])

        legacy_out = "<think>Scanning...</think><answer><box>(120, 200), (240, 360)</box></answer>"
        p2 = parse_grounding_prediction(legacy_out)
        self.assertTrue(p2["ok"])
        self.assertEqual(p2["coord_mode"], "norm1000")

    def test_leakage_detector_catches_shared_base_image(self) -> None:
        r1 = {"image_id": "img_A", "image_sha256": "aaa", "bbox_orig": [10, 10, 50, 50], "width": 800, "height": 800}
        r2 = {"image_id": "img_A", "image_sha256": "aaa", "bbox_orig": [90, 90, 150, 150], "width": 800, "height": 800}
        r3 = {"image_id": "img_B", "image_sha256": "bbb", "bbox_orig": [10, 10, 50, 50], "width": 800, "height": 800}
        with self.assertRaises(ValueError):
            audit_splits_zero_leakage([r1], [r3], [r2])

    def test_build_local_demo_pack_zero_leakage(self) -> None:
        with TemporaryDirectory() as tmp:
            manifest = build_local_demo_pack(Path(tmp))
            self.assertTrue(manifest["audit"]["leak_free"])
            self.assertEqual(manifest["audit"]["sample_counts"], {"train": 8, "val": 4, "test": 6})
            self.assertEqual(manifest["audit"]["scale_distribution"]["test"]["small"], 3)


if __name__ == "__main__":
    unittest.main()

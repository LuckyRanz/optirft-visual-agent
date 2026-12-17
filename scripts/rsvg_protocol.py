"""Core Spatial Coordinate Protocol, Scale Stratification & Leak-Free Audit for OptiRFT-Agent.

Bridges `Liuziyu77/Visual-RFT` and `Qwen2.5-VL-3B-Instruct` for Optical & Remote-Sensing
Visual Grounding (`DIOR-RSVG` / `VRSBench`):

1. Exact `Qwen2.5-VL` `smart_resize` 28-px patch-grid coordinate projection:
   Unlike `Qwen2-VL` (which normalized all boxes to `[0, 1000]`), `Qwen2.5-VL` outputs
   absolute pixel coordinates (`bbox_2d: [x1, y1, x2, y2]`) on the dynamically resized
   image `(resized_h, resized_w)` rounded to multiples of `28` (`14px ViT patch * 2x2 merger`).
   Directly comparing raw model coordinates against unresized ground-truth pixels introduces
   systematic scale drift — this module performs exact bidirectional projection.

2. Target Scale Stratification (by relative box area ratio `area / (W * H)`):
   - `small`  : `< 2.0%` of image area (aircraft, wind turbines, ships, vehicles, storage tanks)
   - `medium` : `2.0% ~ 10.0%` of image area
   - `large`  : `>= 10.0%` of image area

3. Strict Base-Image Disjointness Audit (`audit_splits_zero_leakage`):
   Guarantees zero shared `image_id` or `image_sha256` across `train`, `val`, and `test`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

IMAGE_FACTOR = 28
DEFAULT_MIN_PIXELS = 4 * 28 * 28
# 768 * 28 * 28 (~602K pixels, e.g. 784x784) fits comfortably on single 24GB 4090 (G=4 GRPO)
# and runs in <1.5s vision prefill on 16GB NVIDIA Jetson Orin NX!
DEFAULT_MAX_PIXELS = 768 * 28 * 28

DIOR_RSVG_CATEGORIES: Dict[str, str] = {
    "airplane": "飞机",
    "airport": "机场",
    "baseballfield": "棒球场",
    "basketballcourt": "篮球场",
    "bridge": "桥梁",
    "chimney": "烟囱",
    "dam": "大坝",
    "expressway-service-area": "高速服务区",
    "expressway-toll-station": "高速收费站",
    "golffield": "高尔夫球场",
    "groundtrackfield": "田径场",
    "harbor": "港口码头",
    "overpass": "立交桥",
    "ship": "舰船",
    "stadium": "体育场",
    "storagetank": "储油罐",
    "tenniscourt": "网球场",
    "trainstation": "火车站",
    "vehicle": "车辆",
    "windmill": "风力发电机",
}

SYSTEM_PROMPT_VISUAL_RFT = (
    "You are an optical remote-sensing visual grounding expert. "
    "Given an aerial/satellite image and a referring expression, first analyze the target's "
    "spatial context, surrounding landmarks, orientation, and scale inside <think>...</think> tags. "
    "Then output the exact 2D bounding box of the referred target inside <answer>...</answer> tags "
    'as strict JSON: {"bbox_2d": [x1, y1, x2, y2], "label": "<category>"}.'
)


def round_by_factor(number: float, factor: int = IMAGE_FACTOR) -> int:
    return int(round(number / factor) * factor)


def ceil_by_factor(number: float, factor: int = IMAGE_FACTOR) -> int:
    return int(math.ceil(number / factor) * factor)


def floor_by_factor(number: float, factor: int = IMAGE_FACTOR) -> int:
    return int(math.floor(number / factor) * factor)


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[int, int]:
    """Official `Qwen2.5-VL` dynamic resolution rule (`qwen_vl_utils.smart_resize` compatible)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Absolute aspect ratio must be <= 200")

    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def clamp_bbox(bbox: Sequence[float], width: float, height: float) -> List[float]:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    x1 = max(0.0, min(x1, float(width)))
    y1 = max(0.0, min(y1, float(height)))
    x2 = max(0.0, min(x2, float(width)))
    y2 = max(0.0, min(y2, float(height)))
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def orig_bbox_to_qwen25_grid(
    bbox: Sequence[float],
    orig_w: int,
    orig_h: int,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> List[int]:
    """Project original pixel `[x1, y1, x2, y2]` onto `Qwen2.5-VL` `smart_resize` pixel grid."""
    res_h, res_w = smart_resize(orig_h, orig_w, IMAGE_FACTOR, min_pixels, max_pixels)
    sx = res_w / float(orig_w)
    sy = res_h / float(orig_h)
    x1, y1, x2, y2 = clamp_bbox(bbox, orig_w, orig_h)
    return [
        int(round(x1 * sx)),
        int(round(y1 * sy)),
        int(round(x2 * sx)),
        int(round(y2 * sy)),
    ]


def qwen25_grid_to_orig_bbox(
    grid_bbox: Sequence[float],
    orig_w: int,
    orig_h: int,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    coord_mode: str = "qwen25_pixel",
) -> List[float]:
    """Inverse-map predicted `bbox_2d` from `Qwen2.5-VL` grid (or `[0, 1000]` norm) back to original image pixels."""
    if coord_mode == "norm1000":
        raw = [
            float(grid_bbox[0]) * orig_w / 1000.0,
            float(grid_bbox[1]) * orig_h / 1000.0,
            float(grid_bbox[2]) * orig_w / 1000.0,
            float(grid_bbox[3]) * orig_h / 1000.0,
        ]
        return clamp_bbox(raw, orig_w, orig_h)

    res_h, res_w = smart_resize(orig_h, orig_w, IMAGE_FACTOR, min_pixels, max_pixels)
    sx = float(orig_w) / float(res_w)
    sy = float(orig_h) / float(res_h)
    raw = [
        float(grid_bbox[0]) * sx,
        float(grid_bbox[1]) * sy,
        float(grid_bbox[2]) * sx,
        float(grid_bbox[3]) * sy,
    ]
    return clamp_bbox(raw, orig_w, orig_h)


def compute_area_ratio(bbox: Sequence[float], width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    x1, y1, x2, y2 = clamp_bbox(bbox, width, height)
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return area / float(width * height)


def classify_scale_bucket(area_ratio: float) -> str:
    """Stratify optical remote-sensing targets into `small` (<2%), `medium` (2%~10%), `large` (>=10%)."""
    if area_ratio < 0.02:
        return "small"
    if area_ratio < 0.10:
        return "medium"
    return "large"


def build_user_prompt(query: str) -> str:
    q = query.strip()
    return (
        f"Locate the target described by: \"{q}\"\n"
        "Think step-by-step inside <think>...</think> about its spatial location and visual cues, "
        'then output ONLY JSON inside <answer>{"bbox_2d": [x1, y1, x2, y2], "label": "..."}</answer>.'
    )


_THINK_RE = re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.I)
_ANS_RE = re.compile(r"<answer>\s*([\s\S]*?)\s*</answer>", re.I)
_BBOX_JSON_RE = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
    re.I,
)
_QUAD_NUM_RE = re.compile(
    r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]?\s*,\s*[\[\(]?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]"
)


def parse_grounding_prediction(text: str) -> Dict[str, Any]:
    """Parse `<think>...</think><answer>{"bbox_2d": [x1, y1, x2, y2], ...}</answer>` and common VLM box variants."""
    raw = (text or "").strip()
    m_think = _THINK_RE.search(raw)
    m_ans = _ANS_RE.search(raw)
    thought = m_think.group(1).strip() if m_think else ""
    ans_body = m_ans.group(1).strip() if m_ans else raw

    has_think_tag = bool(m_think and len(thought) >= 4)
    has_ans_tag = bool(m_ans)
    coord_mode = "qwen25_pixel"
    if "<box>" in raw.lower():
        coord_mode = "norm1000"

    bbox: Optional[List[float]] = None
    label = ""
    strict_json = False

    # 1) Try strict JSON parse inside <answer>
    cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", ans_body.strip(), flags=re.I)
    try:
        parsed = json.loads(cleaned_json)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed = parsed[0]
        if isinstance(parsed, dict) and isinstance(parsed.get("bbox_2d"), list) and len(parsed["bbox_2d"]) == 4:
            bbox = [float(v) for v in parsed["bbox_2d"]]
            label = str(parsed.get("label") or "").strip()
            strict_json = True
    except (ValueError, TypeError):
        pass

    # 2) Regex fallback for `"bbox_2d": [x1, y1, x2, y2]`
    if bbox is None:
        mj = _BBOX_JSON_RE.search(ans_body) or _BBOX_JSON_RE.search(raw)
        if mj:
            bbox = [float(mj.group(i)) for i in range(1, 5)]

    # 3) Generic 4-tuple fallback `[x1, y1, x2, y2]` or `(x1,y1),(x2,y2)`
    if bbox is None:
        mq = _QUAD_NUM_RE.search(ans_body) or _QUAD_NUM_RE.search(raw)
        if mq:
            bbox = [float(mq.group(i)) for i in range(1, 5)]

    format_strict = bool(has_think_tag and has_ans_tag and strict_json and bbox is not None)
    return {
        "ok": bbox is not None,
        "bbox_2d": bbox,
        "label": label,
        "thought": thought,
        "coord_mode": coord_mode,
        "has_think_tag": has_think_tag,
        "has_answer_tag": has_ans_tag,
        "strict_json": strict_json,
        "format_strict": format_strict,
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_splits_zero_leakage(
    train_rows: Iterable[Dict[str, Any]],
    val_rows: Iterable[Dict[str, Any]],
    test_rows: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify strictly zero overlapping `image_id` or `image_sha256` across train/val/test."""
    splits = {
        "train": list(train_rows),
        "val": list(val_rows),
        "test": list(test_rows),
    }
    img_ids = {k: {str(r["image_id"]) for r in rows} for k, rows in splits.items()}
    img_hashes = {
        k: {str(r["image_sha256"]) for r in rows if r.get("image_sha256")}
        for k, rows in splits.items()
    }

    overlaps_id = {
        "train_val": sorted(img_ids["train"] & img_ids["val"]),
        "train_test": sorted(img_ids["train"] & img_ids["test"]),
        "val_test": sorted(img_ids["val"] & img_ids["test"]),
    }
    overlaps_hash = {
        "train_val": sorted(img_hashes["train"] & img_hashes["val"]),
        "train_test": sorted(img_hashes["train"] & img_hashes["test"]),
        "val_test": sorted(img_hashes["val"] & img_hashes["test"]),
    }
    for pair, bad in overlaps_id.items():
        if bad:
            raise ValueError(f"Base image_id leakage detected in {pair}: {bad[:5]}")
    for pair, bad in overlaps_hash.items():
        if bad:
            raise ValueError(f"Image SHA-256 leakage detected in {pair}: {bad[:5]}")

    scale_counts: Dict[str, Dict[str, int]] = {}
    for k, rows in splits.items():
        buckets = {"small": 0, "medium": 0, "large": 0}
        for r in rows:
            b = r.get("scale_bucket") or classify_scale_bucket(
                compute_area_ratio(r["bbox_orig"], int(r["width"]), int(r["height"]))
            )
            buckets[b] = buckets.get(b, 0) + 1
        scale_counts[k] = buckets

    return {
        "leak_free": True,
        "sample_counts": {k: len(v) for k, v in splits.items()},
        "unique_images": {k: len(v) for k, v in img_ids.items()},
        "scale_distribution": scale_counts,
    }

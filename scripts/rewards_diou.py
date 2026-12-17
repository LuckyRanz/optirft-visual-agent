"""Verifiable Visual Grounding Rewards for `Qwen2.5-VL` (`Vanilla-IoU` vs `DIoU-Shaped`).

Addresses two concrete root-cause limitations identified in upstream `Liuziyu77/Visual-RFT`
(`src/virft/src/open_r1/grpo.py#L127` & `grpo_lisa.py#L122`):
1. Upstream `sort_and_calculate_iou` hard-truncates any box with `IoU <= 0.5` to `0.0`,
   causing all `G=4` rollouts on tiny optical/aerial targets (`<2%` area) to receive `0.0`
   reward -> zero intra-group standard deviation -> zero GRPO policy gradient.
2. Upstream `grpo_lisa.py` divides coordinates by `1000` (`Qwen2-VL` convention), whereas
   `Qwen2.5-VL` predicts absolute pixel `bbox_2d` on the `smart_resize` 28-px grid.

Dominance-Preserving `DIoU` Reward Shaping Design:
- When `IoU == 0` (cold-start non-overlapping predictions):
    `R_loc = 0.20 * (S_center ** 2) * (0.5 + 0.5 * S_shape)` in `(0.0, 0.20]`
  Provides smooth, strictly monotonic directional gradient toward the target center & scale!
- When `IoU > 0` (overlapping predictions):
    `R_loc = 0.20 + 0.65 * IoU + 0.10 * S_center + 0.05 * S_shape` in `(0.20, 1.00]`
  Guarantees **strict dominance** (`R_loc(IoU > 0) > R_loc(IoU == 0)` everywhere), making
  reward hacking by hovering without overlapping mathematically impossible!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rsvg_protocol import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    clamp_bbox,
    parse_grounding_prediction,
    qwen25_grid_to_orig_bbox,
)


def _extract_completion_text(comp: Any) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp:
        first = comp[0]
        if isinstance(first, dict):
            return str(first.get("content") or "")
        return str(first)
    if isinstance(comp, dict):
        return str(comp.get("content") or "")
    return str(comp or "")


def is_valid_nondegenerate_box(bbox: Optional[Sequence[float]], min_side: float = 1.5) -> bool:
    if not bbox or len(bbox) != 4:
        return False
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return False
    return (x2 - x1) >= min_side and (y2 - y1) >= min_side


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Exact 2D Intersection-over-Union in `[0.0, 1.0]`, returning `0.0` for inverted/empty boxes."""
    if not is_valid_nondegenerate_box(box_a, 1e-6) or not is_valid_nondegenerate_box(box_b, 1e-6):
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_diou_shaped_score(
    pred_box: Sequence[float],
    gt_box: Sequence[float],
    canvas_w: float,
    canvas_h: float,
) -> Dict[str, float]:
    """Dominance-preserving continuous `DIoU + Scale` verifiable localization score in `[0.0, 1.0]`."""
    if not is_valid_nondegenerate_box(pred_box, 1.0) or not is_valid_nondegenerate_box(gt_box, 1.0):
        return {"iou": 0.0, "center_sim": 0.0, "shape_sim": 0.0, "reward": 0.0}

    px1, py1, px2, py2 = clamp_bbox(pred_box, canvas_w, canvas_h)
    gx1, gy1, gx2, gy2 = clamp_bbox(gt_box, canvas_w, canvas_h)
    pw, ph = max(1e-4, px2 - px1), max(1e-4, py2 - py1)
    gw, gh = max(1e-4, gx2 - gx1), max(1e-4, gy2 - gy1)

    iou = compute_iou([px1, py1, px2, py2], [gx1, gy1, gx2, gy2])

    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    dist_sq = (pcx - gcx) ** 2 + (pcy - gcy) ** 2
    diag_sq = max(1.0, float(canvas_w) ** 2 + float(canvas_h) ** 2)
    center_sim = max(0.0, 1.0 - dist_sq / diag_sq)

    log_w_err = abs(math.log(pw / gw))
    log_h_err = abs(math.log(ph / gh))
    shape_sim = math.exp(-0.5 * (log_w_err + log_h_err))

    if iou <= 0.0:
        # Cold-start non-overlapping zone: strictly in (0.0, 0.20]
        reward = 0.20 * (center_sim ** 2) * (0.5 + 0.5 * shape_sim)
    else:
        # Overlapping zone: strictly > 0.20, reaching 1.00 at exact match (iou=1, center=1, shape=1)
        reward = 0.20 + 0.65 * iou + 0.10 * center_sim + 0.05 * shape_sim

    return {
        "iou": round(iou, 6),
        "center_sim": round(center_sim, 6),
        "shape_sim": round(shape_sim, 6),
        "reward": round(min(1.0, max(0.0, reward)), 6),
    }


def project_prediction_to_orig(
    parsed: Dict[str, Any],
    orig_w: int,
    orig_h: int,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Optional[List[float]]:
    raw_box = parsed.get("bbox_2d")
    if not raw_box or not is_valid_nondegenerate_box(raw_box, 1.0):
        return None
    return qwen25_grid_to_orig_bbox(
        raw_box,
        orig_w=orig_w,
        orig_h=orig_h,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        coord_mode=str(parsed.get("coord_mode") or "qwen25_pixel"),
    )


def vanilla_visual_rft_iou_reward(
    completions: Sequence[Any],
    bbox_orig: Sequence[Sequence[float]],
    width: Sequence[int],
    height: Sequence[int],
    iou_threshold: float = 0.5,
    **kwargs: Any,
) -> List[float]:
    """Baseline reward reproducing upstream `Visual-RFT` `grpo.py#L127` (`IoU > 0.5 ? IoU : 0.0`)."""
    rewards: List[float] = []
    for comp, gt, w, h in zip(completions, bbox_orig, width, height):
        text = _extract_completion_text(comp)
        parsed = parse_grounding_prediction(text)
        pred_orig = project_prediction_to_orig(parsed, int(w), int(h))
        if pred_orig is None:
            rewards.append(0.0)
            continue
        iou = compute_iou(pred_orig, gt)
        rewards.append(float(iou) if iou > iou_threshold else 0.0)
    return rewards


def diou_shaped_accuracy_reward(
    completions: Sequence[Any],
    bbox_orig: Sequence[Sequence[float]],
    width: Sequence[int],
    height: Sequence[int],
    category: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> List[float]:
    """Upgraded `OptiRFT` Dominance-Preserving `DIoU + Category` Verifiable Reward."""
    cats = list(category) if category is not None else [""] * len(completions)
    rewards: List[float] = []
    for comp, gt, w, h, cat in zip(completions, bbox_orig, width, height, cats):
        text = _extract_completion_text(comp)
        parsed = parse_grounding_prediction(text)
        pred_orig = project_prediction_to_orig(parsed, int(w), int(h))
        if pred_orig is None:
            rewards.append(0.0)
            continue
        details = compute_diou_shaped_score(pred_orig, gt, float(w), float(h))
        loc_r = details["reward"]
        cat_clean = str(cat or "").strip().lower()
        pred_lbl = str(parsed.get("label") or "").strip().lower()
        cls_bonus = 0.05 if (cat_clean and pred_lbl and (cat_clean in pred_lbl or pred_lbl in cat_clean)) else 0.0
        rewards.append(round(min(1.05, loc_r + cls_bonus), 6))
    return rewards


def visual_format_reward(completions: Sequence[Any], **kwargs: Any) -> List[float]:
    """Verifiable structural reward for `<think>...</think><answer>{"bbox_2d": [x1,y1,x2,y2], ...}</answer>`."""
    rewards: List[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        parsed = parse_grounding_prediction(text)
        if not parsed["ok"] or not is_valid_nondegenerate_box(parsed["bbox_2d"], 1.0):
            rewards.append(0.0)
        elif parsed["format_strict"]:
            rewards.append(0.25)
        elif parsed["has_answer_tag"]:
            rewards.append(0.10)
        else:
            rewards.append(0.05)
    return rewards


def compute_grpo_group_advantages(
    rewards: Sequence[float],
    eps: float = 1e-6,
    std_floor: float = 0.0,
) -> List[float]:
    """Standard GRPO intra-group normalized advantage `A_i = (r_i - mean) / (max(std, std_floor) + eps)`."""
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0] * n
    denom = max(std_r, std_floor) + eps
    return [round((r - mean_r) / denom, 6) for r in rewards]


REWARD_MODES = {
    "vanilla_iou": [vanilla_visual_rft_iou_reward, visual_format_reward],
    "diou_shaped": [diou_shaped_accuracy_reward, visual_format_reward],
}

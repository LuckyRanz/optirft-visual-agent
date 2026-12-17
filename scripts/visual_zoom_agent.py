"""'Thinking with Images' Multi-Step `Zoom-in ROI Crop` Visual Grounding Agent.

Solves high-resolution small-target token starvation in Vision-Language Models:
In `Qwen2.5-VL`, every `28 x 28` pixel block merges into 1 visual token. A `44 x 44`
pixel wind turbine or aircraft in an `800 x 800` (or `2048 x 2048`) aerial scene occupies
only `1 ~ 2` visual tokens, blurring fine object boundaries.

Two-Stage Agentic Loop:
1. Stage 1 (Global Coarse Scan): VLM inspects the full image and predicts `<think>` +
   initial `bbox_2d` `B^(1)`.
2. Trigger Decision: If `enable_zoom=True` and `area_ratio(B^(1)) < zoom_area_threshold`
   (default `0.025`, i.e. `< 2.5%` of image area), the agent invokes the deterministic
   visual tool `zoom_in_roi`:
     - Expands a context-preserving ROI window (`expand_factor=3.8`, `min_roi_side=210px`)
       around `B^(1)`'s center on the **unresized original high-res image**,
     - Upscales the cropped ROI to `560 x 560` (`20 x 20 = 400` crisp visual tokens ->
       `>15x` spatial token density increase on the small target!),
     - Re-queries the VLM on the zoomed ROI and affine-projects `B^(2)` back to full-image
       pixel coordinates, guarded by a spatial consistency check.

Pluggable Multimodal Backends:
- `HFQwen25VLBackend`       : Local PyTorch `Qwen2_5_VLForConditionalGeneration` (+ LoRA)
- `OpenAIMultimodalBackend` : `llama-server --mmproj` on 16GB Jetson Orin NX / vLLM / API
- `DeterministicDemoBackend`: Zero-GPU local optical contrast detector for UI & unit tests
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rewards_diou import compute_iou, is_valid_nondegenerate_box, project_prediction_to_orig
from rsvg_protocol import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    SYSTEM_PROMPT_VISUAL_RFT,
    build_user_prompt,
    clamp_bbox,
    classify_scale_bucket,
    compute_area_ratio,
    orig_bbox_to_qwen25_grid,
    parse_grounding_prediction,
)

# 756 = 27 * 28 matches `smart_resize(800, 800)` on DIOR-RSVG (`729` visual tokens, zero grid-scale shift!)
ZOOM_UPSCALED_SIDE = 756


def compute_zoom_roi_window(
    coarse_bbox: Sequence[float],
    img_w: int,
    img_h: int,
    expand_factor: float = 4.8,
    min_roi_side: int = 336,
) -> List[int]:
    """Compute an in-bounds square/clamped ROI window `[rx1, ry1, rx2, ry2]` around `coarse_bbox`."""
    x1, y1, x2, y2 = clamp_bbox(coarse_bbox, img_w, img_h)
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    side = max(float(min_roi_side), expand_factor * max(bw, bh))
    side_w = min(float(img_w), side)
    side_h = min(float(img_h), side)

    rx1 = cx - 0.5 * side_w
    ry1 = cy - 0.5 * side_h
    rx2 = rx1 + side_w
    ry2 = ry1 + side_h

    # Shift window inward if touching image borders so full context size is preserved
    if rx1 < 0.0:
        rx2 = min(float(img_w), rx2 - rx1)
        rx1 = 0.0
    elif rx2 > float(img_w):
        rx1 = max(0.0, rx1 - (rx2 - float(img_w)))
        rx2 = float(img_w)

    if ry1 < 0.0:
        ry2 = min(float(img_h), ry2 - ry1)
        ry1 = 0.0
    elif ry2 > float(img_h):
        ry1 = max(0.0, ry1 - (ry2 - float(img_h)))
        ry2 = float(img_h)

    ix1, iy1 = int(math.floor(rx1)), int(math.floor(ry1))
    ix2, iy2 = max(ix1 + 28, int(math.ceil(rx2))), max(iy1 + 28, int(math.ceil(ry2)))
    ix2, iy2 = min(img_w, ix2), min(img_h, iy2)
    return [ix1, iy1, ix2, iy2]


def inverse_map_roi_bbox(
    local_bbox_in_upscaled: Sequence[float],
    roi_window: Sequence[int],
    upscaled_w: int,
    upscaled_h: int,
    orig_w: int,
    orig_h: int,
) -> List[float]:
    """Affine-project a bbox predicted on the upscaled ROI crop back to original full-image pixels."""
    rx1, ry1, rx2, ry2 = [float(v) for v in roi_window]
    roi_w = max(1.0, rx2 - rx1)
    roi_h = max(1.0, ry2 - ry1)

    lx1, ly1, lx2, ly2 = clamp_bbox(local_bbox_in_upscaled, upscaled_w, upscaled_h)
    sx = roi_w / float(upscaled_w)
    sy = roi_h / float(upscaled_h)

    ox1 = rx1 + lx1 * sx
    oy1 = ry1 + ly1 * sy
    ox2 = rx1 + lx2 * sx
    oy2 = ry1 + ly2 * sy
    return clamp_bbox([ox1, oy1, ox2, oy2], orig_w, orig_h)


def _crop_and_upscale_image(
    image_path: Path,
    roi_window: Sequence[int],
    target_side: int = ZOOM_UPSCALED_SIDE,
) -> Tuple[Any, bytes, int, int]:
    """Crop `[rx1, ry1, rx2, ry2]` from `image_path` and upscale cleanly to `(target_side, target_side)`."""
    from PIL import Image

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        rx1, ry1, rx2, ry2 = [int(v) for v in roi_window]
        cropped = rgb.crop((rx1, ry1, rx2, ry2))
        resample = getattr(Image, "Resampling", Image).BICUBIC
        upscaled = cropped.resize((target_side, target_side), resample=resample)
        buf = io.BytesIO()
        upscaled.save(buf, format="PNG")
        return upscaled, buf.getvalue(), target_side, target_side


_GLOBAL_DIR_RE = re.compile(
    r"\b(?:in|at|on|near|toward|towards|along|around|by)\s+(?:the\s+)?"
    r"(?:upper|lower|top|bottom|left|right|middle|center|central|far|extreme)"
    r"(?:[-\s]+(?:upper|lower|top|bottom|left|right|middle|center|central|part|side|corner|area|region|quadrant|sector|half|edge|margin|end))*\b"
    r"(?:\s+of\s+the\s+(?:image|picture|photo|scene|view|frame))?",
    re.IGNORECASE,
)


def build_local_anchored_query(
    query: str,
    coarse_box: Sequence[float],
    roi_window: Sequence[int],
    fallback_label: str = "target",
) -> str:
    """Translate a full-scene directional referring expression into the ROI crop's local coordinate frame.

    Eliminates Global-to-Local Spatial Reference Frame Drift (e.g., `"airplane at the bottom-right"`
    becoming centered at `(50%, 50%)` inside a crop around `(680, 710)`).
    """
    rx1, ry1, rx2, ry2 = [float(v) for v in roi_window]
    rw, rh = max(1.0, rx2 - rx1), max(1.0, ry2 - ry1)
    cx = 0.5 * (float(coarse_box[0]) + float(coarse_box[2]))
    cy = 0.5 * (float(coarse_box[1]) + float(coarse_box[3]))
    rel_x = (cx - rx1) / rw * 100.0
    rel_y = (cy - ry1) / rh * 100.0

    h_pos = "left" if rel_x < 35.0 else ("right" if rel_x > 65.0 else "center")
    v_pos = "upper" if rel_y < 35.0 else ("lower" if rel_y > 65.0 else "middle")
    if h_pos == "center" and v_pos == "middle":
        local_sector = "center"
    elif h_pos == "center":
        local_sector = f"{v_pos} middle"
    elif v_pos == "middle":
        local_sector = f"{h_pos} middle"
    else:
        local_sector = f"{v_pos} {h_pos}"

    stripped = _GLOBAL_DIR_RE.sub("", query).strip(" ,.;:-")
    stripped = re.sub(r"\s{2,}", " ", stripped).strip()
    if len(stripped) < 4:
        stripped = f"the {fallback_label or 'target'}"
    return f"{stripped} in the {local_sector} of the image"


def _verify_zoom_refinement(
    coarse_box: Sequence[float],
    refined_box: Optional[Sequence[float]],
    roi_window: Sequence[int],
) -> bool:
    """Coarse-to-Fine Spatial Anchor Consistency Guardrail.

    Accepts Stage-2 local boundary refinement ONLY if:
    1. Non-degenerate and `< 82%` of the expanded ROI frame,
    2. Spatially anchored to Stage-1's candidate (`IoU(coarse, refined) >= 0.25`), blocking
       distractor jumps when multiple objects appear inside the ROI,
    3. Plausible scale refinement (`0.35 <= area(refined) / area(coarse) <= 2.65`).
    """
    if not refined_box or not is_valid_nondegenerate_box(refined_box, 2.0):
        return False
    rx1, ry1, rx2, ry2 = [float(v) for v in roi_window]
    roi_area = max(1.0, (rx2 - rx1) * (ry2 - ry1))
    ref_area = max(1.0, (refined_box[2] - refined_box[0]) * (refined_box[3] - refined_box[1]))
    if ref_area / roi_area > 0.82:
        return False
    coarse_area = max(1.0, (coarse_box[2] - coarse_box[0]) * (coarse_box[3] - coarse_box[1]))
    scale_ratio = ref_area / coarse_area
    if scale_ratio < 0.35 or scale_ratio > 2.65:
        return False
    if compute_iou(coarse_box, refined_box) < 0.25:
        return False
    return True


class BaseVLMBackend(ABC):
    """Unified Multimodal Inference Interface (PyTorch / Jetson llama-server / Demo)."""

    name: str = "base"

    @abstractmethod
    def generate_grounding(
        self,
        image_obj_or_bytes: Any,
        image_w: int,
        image_h: int,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Return raw model completion string containing `<think>...</think><answer>...</answer>`."""


class HFQwen25VLBackend(BaseVLMBackend):
    """Local PyTorch `Qwen2.5-VL-3B-Instruct` (+ optional LoRA adapter) greedy evaluator."""

    def __init__(
        self,
        model_path: Path,
        adapter_path: Optional[Path] = None,
        max_new_tokens: int = 192,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

        self.processor = AutoProcessor.from_pretrained(
            str(model_path),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if adapter_path and (adapter_path / "adapter_config.json").is_file():
            model = PeftModel.from_pretrained(model, str(adapter_path))
            model = model.merge_and_unload()
        model.eval()
        self.model = model
        self.name = f"Qwen2.5-VL ({adapter_path.name if adapter_path else 'zero-shot'})"

    def generate_grounding(
        self,
        image_obj_or_bytes: Any,
        image_w: int,
        image_h: int,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        from PIL import Image

        if isinstance(image_obj_or_bytes, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(image_obj_or_bytes)).convert("RGB")
        elif isinstance(image_obj_or_bytes, (str, Path)):
            pil_img = Image.open(image_obj_or_bytes).convert("RGB")
        else:
            pil_img = image_obj_or_bytes.convert("RGB")

        msgs = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        prompt_text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt_text], images=[pil_img], return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]
        with self.torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            )
        return self.processor.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True)


class OpenAIMultimodalBackend(BaseVLMBackend):
    """Connects to `llama-server --mmproj` (16GB Jetson Orin NX), vLLM VLM server, or Cloud VLM API."""

    def __init__(
        self,
        api_url: str = "http://127.0.0.1:8080/v1/chat/completions",
        model_name: str = "optirft-qwen2.5-vl-3b",
        api_key: str = "EMPTY",
        max_tokens: int = 220,
        timeout_s: float = 75.0,
    ) -> None:
        self.api_url = api_url
        self.model_name = model_name
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.name = f"OpenAI-MM ({model_name})"

    def generate_grounding(
        self,
        image_obj_or_bytes: Any,
        image_w: int,
        image_h: int,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        import requests

        if isinstance(image_obj_or_bytes, (bytes, bytearray)):
            raw_bytes = bytes(image_obj_or_bytes)
        elif isinstance(image_obj_or_bytes, (str, Path)):
            raw_bytes = Path(image_obj_or_bytes).read_bytes()
        else:
            buf = io.BytesIO()
            image_obj_or_bytes.save(buf, format="PNG")
            raw_bytes = buf.getvalue()

        b64 = base64.b64encode(raw_bytes).decode("ascii")
        mime = "image/jpeg" if raw_bytes[:3] == b"\xff\xd8\xff" else "image/png"
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        }
        resp = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
        return str(msg.get("content") or "").strip()


class HighAlbedoOpticalDemoBackend(BaseVLMBackend):
    """Zero-GPU local optical luminance detector for offline Web UI demo & smoke testing."""

    name = "Offline-Optical-Detector"

    def generate_grounding(
        self,
        image_obj_or_bytes: Any,
        image_w: int,
        image_h: int,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        from PIL import Image

        if isinstance(image_obj_or_bytes, (bytes, bytearray)):
            im = Image.open(io.BytesIO(image_obj_or_bytes)).convert("RGB")
        elif isinstance(image_obj_or_bytes, (str, Path)):
            im = Image.open(image_obj_or_bytes).convert("RGB")
        else:
            im = image_obj_or_bytes.convert("RGB")

        w, h = im.size
        px = im.load()
        xs, ys = [], []
        # Detect bright high-albedo optical target signature rendered in demo scenes
        step = 2 if max(w, h) > 600 else 1
        for y in range(0, h, step):
            for x in range(0, w, step):
                r, g, b = px[x, y]
                if r >= 198 and g >= 185 and b >= 155 and (r - b) >= 12:
                    xs.append(x)
                    ys.append(y)
        if xs and ys:
            box = [min(xs), min(ys), max(xs) + step, max(ys) + step]
        else:
            box = [int(w * 0.35), int(h * 0.35), int(w * 0.65), int(h * 0.65)]
        grid_box = orig_bbox_to_qwen25_grid(box, w, h)
        return (
            f"<think>Detected high-albedo optical signature across {len(xs)} pixels in {w}x{h} frame.</think>"
            f'<answer>{json.dumps({"bbox_2d": grid_box, "label": "target"})}</answer>'
        )


def run_visual_grounding_agent(
    image_path: Path,
    query: str,
    width: int,
    height: int,
    backend: BaseVLMBackend,
    enable_zoom: bool = True,
    zoom_area_threshold: float = 0.020,
    expand_factor: float = 4.8,
    save_crop_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute 1-pass or 2-pass (`Coarse Scan -> Zoom-in ROI Crop -> Fine Re-Grounding`) Visual Agent."""
    t0 = time.perf_counter()
    user_p1 = build_user_prompt(query)
    raw_stage1 = backend.generate_grounding(image_path, width, height, SYSTEM_PROMPT_VISUAL_RFT, user_p1)
    t_s1 = round((time.perf_counter() - t0) * 1000.0, 1)

    parsed1 = parse_grounding_prediction(raw_stage1)
    coarse_orig = project_prediction_to_orig(parsed1, width, height)
    if coarse_orig is None:
        coarse_orig = [round(width * 0.25, 1), round(height * 0.25, 1), round(width * 0.75, 1), round(height * 0.75, 1)]

    area_r1 = compute_area_ratio(coarse_orig, width, height)
    pred_scale1 = classify_scale_bucket(area_r1)
    steps: List[Dict[str, Any]] = [
        {
            "step": 1,
            "action": "global_coarse_scan",
            "thought": parsed1["thought"],
            "bbox_orig": coarse_orig,
            "area_ratio": round(area_r1, 6),
            "ms": t_s1,
        }
    ]

    final_bbox = coarse_orig
    final_label = parsed1.get("label") or ""
    zoom_triggered = False
    zoom_accepted = False
    roi_window: Optional[List[int]] = None
    crop_b64: Optional[str] = None

    if enable_zoom and parsed1["ok"] and area_r1 < zoom_area_threshold:
        zoom_triggered = True
        t_z0 = time.perf_counter()
        roi_window = compute_zoom_roi_window(coarse_orig, width, height, expand_factor=expand_factor)
        upscaled_pil, crop_bytes, up_w, up_h = _crop_and_upscale_image(image_path, roi_window, ZOOM_UPSCALED_SIDE)
        if save_crop_dir is not None:
            save_crop_dir.mkdir(parents=True, exist_ok=True)
            (save_crop_dir / f"crop_{image_path.stem}.png").write_bytes(crop_bytes)
        crop_b64 = base64.b64encode(crop_bytes).decode("ascii")

        local_query = build_local_anchored_query(
            query=query,
            coarse_box=coarse_orig,
            roi_window=roi_window,
            fallback_label=final_label or "target",
        )
        zoom_prompt = build_user_prompt(local_query)
        raw_stage2 = backend.generate_grounding(crop_bytes, up_w, up_h, SYSTEM_PROMPT_VISUAL_RFT, zoom_prompt)
        parsed2 = parse_grounding_prediction(raw_stage2)
        local_px = project_prediction_to_orig(parsed2, up_w, up_h)
        refined_orig = (
            inverse_map_roi_bbox(local_px, roi_window, up_w, up_h, width, height)
            if local_px is not None
            else None
        )
        zoom_accepted = _verify_zoom_refinement(coarse_orig, refined_orig, roi_window)
        if zoom_accepted and refined_orig is not None:
            final_bbox = refined_orig
            if parsed2.get("label"):
                final_label = parsed2["label"]

        t_s2 = round((time.perf_counter() - t_z0) * 1000.0, 1)
        steps.append(
            {
                "step": 2,
                "action": "zoom_in_roi_refine",
                "roi_window": roi_window,
                "thought": parsed2["thought"],
                "refined_bbox_orig": refined_orig,
                "accepted": zoom_accepted,
                "ms": t_s2,
            }
        )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": parsed1["ok"],
        "backend": backend.name,
        "bbox_orig": final_bbox,
        "coarse_bbox_orig": coarse_orig,
        "label": final_label,
        "format_strict": parsed1["format_strict"],
        "pred_scale_bucket": pred_scale1,
        "zoom_triggered": zoom_triggered,
        "zoom_accepted": zoom_accepted,
        "roi_window": roi_window,
        "crop_png_base64": crop_b64,
        "steps": steps,
        "raw_stage1": raw_stage1,
        "latency_ms": total_ms,
    }

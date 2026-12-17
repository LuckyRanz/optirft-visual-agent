"""OptiRFT-Agent Web Workbench Server (FastAPI primary, stdlib HTTP fallback).

Provides:
- `/api/status` & `/api/config` : Switch live between Offline Optical Detector,
  16GB Jetson Orin NX (`llama-server --mmproj`), or Cloud Multimodal OpenAI API.
- `/api/samples` & `/api/sample-image/<id>` : Load real `DIOR-RSVG` test samples
  (when downloaded) or built-in multi-scale optical scenes (`data/demo_rsvg`).
- `/api/ground` : Execute 1-pass or 2-pass (`Zoom-in ROI Crop`) visual grounding on
  either a benchmark sample or a user-uploaded aerial/optical image, returning
  Stage-1 coarse box, ROI crop window, `560x560` zoomed PNG, Stage-2 refined box,
  `Qwen2.5-VL` 28-px `smart_resize` grid dimensions, `<think>` spatial reasoning,
  and live `IoU` telemetry.
- `/api/ablation` : Reads verified 5-arm ablation results directly from
  `results/optirft-results.zip` (zero hardcoded/unmeasured numbers!) plus exact
  `Vanilla-IoU` vs `DIoU-Shaped` reward curve points computed via `rewards_diou.py`.
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse
from zipfile import ZipFile

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
STATIC_DIR = BASE_DIR / "static"
RESULTS_DIR = BASE_DIR / "results"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_rsvg_data import build_local_demo_pack  # noqa: E402
from rewards_diou import (  # noqa: E402
    compute_diou_shaped_score,
    compute_grpo_group_advantages,
    compute_iou,
)
from rsvg_protocol import smart_resize  # noqa: E402
from summarize_optirft_results import ARM_LABELS  # noqa: E402
from visual_zoom_agent import (  # noqa: E402
    BaseVLMBackend,
    HighAlbedoOpticalDemoBackend,
    OpenAIMultimodalBackend,
    run_visual_grounding_agent,
)


class RuntimeState:
    def __init__(self) -> None:
        self.mode: str = os.environ.get("OPTIRFT_BACKEND", "demo")  # demo | openai
        self.api_url: str = os.environ.get("OPTIRFT_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
        self.model_name: str = os.environ.get("OPTIRFT_MODEL_NAME", "optirft-qwen2.5-vl-3b")
        self.api_key: str = os.environ.get("OPTIRFT_API_KEY", "EMPTY")

    def build_backend(self) -> BaseVLMBackend:
        if self.mode == "openai":
            return OpenAIMultimodalBackend(
                api_url=self.api_url,
                model_name=self.model_name,
                api_key=self.api_key,
            )
        return HighAlbedoOpticalDemoBackend()

    def status_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "api_url": self.api_url,
            "model_name": self.model_name,
            "has_key": bool(self.api_key and self.api_key != "EMPTY"),
        }


RUNTIME = RuntimeState()


def _ensure_samples() -> List[Dict[str, Any]]:
    # Prefer real DIOR-RSVG test split if present in data/rsvg_test.json, else demo_rsvg
    real_test = BASE_DIR / "data/rsvg_test.json"
    if real_test.is_file():
        return json.loads(real_test.read_text(encoding="utf-8"))[:24]
    demo_dir = BASE_DIR / "data/demo_rsvg"
    demo_test = demo_dir / "rsvg_test.json"
    if not demo_test.is_file():
        build_local_demo_pack(demo_dir)
    return json.loads(demo_test.read_text(encoding="utf-8"))


def _resolve_sample_image_path(row: Dict[str, Any]) -> Path:
    p = Path(row["image_path"])
    if p.is_file():
        return p
    alt = BASE_DIR / "data/demo_rsvg/images" / p.name
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Sample image not found: {p}")


def handle_samples() -> Dict[str, Any]:
    rows = _ensure_samples()
    public = []
    for r in rows:
        res_h, res_w = smart_resize(int(r["height"]), int(r["width"]))
        public.append(
            {
                "id": r["id"],
                "image_id": r["image_id"],
                "category": r.get("category", "target"),
                "category_zh": r.get("category_zh", r.get("category", "目标")),
                "query": r["query"],
                "width": int(r["width"]),
                "height": int(r["height"]),
                "resized_width": res_w,
                "resized_height": res_h,
                "bbox_orig": r["bbox_orig"],
                "area_ratio_pct": round(float(r.get("area_ratio", 0.0)) * 100.0, 2),
                "scale_bucket": r.get("scale_bucket", "small"),
                "image_url": f"/api/sample-image/{r['id']}",
            }
        )
    return {"ok": True, "samples": public}


def handle_ground(body: Dict[str, Any]) -> Dict[str, Any]:
    enable_zoom = bool(body.get("enable_zoom", True))
    zoom_threshold = float(body.get("zoom_threshold", 0.025))
    query = str(body.get("query") or "").strip()
    sample_id = str(body.get("sample_id") or "").strip()
    image_b64 = str(body.get("image_base64") or "").strip()
    simulate_coarse_jitter = bool(body.get("simulate_coarse_jitter", False))

    gt_bbox: Optional[List[float]] = None
    tmp_file: Optional[Path] = None

    try:
        if image_b64:
            from PIL import Image

            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            raw = base64.b64decode(image_b64)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = im.size
            fd, tmp_name = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            tmp_file = Path(tmp_name)
            im.save(tmp_file, format="PNG")
            img_path = tmp_file
            if not query:
                query = "the primary target object in the optical view"
        else:
            rows = _ensure_samples()
            row = next((r for r in rows if r["id"] == sample_id), rows[0])
            img_path = _resolve_sample_image_path(row)
            w, h = int(row["width"]), int(row["height"])
            gt_bbox = row["bbox_orig"]
            if not query:
                query = row["query"]

        backend = RUNTIME.build_backend()
        if simulate_coarse_jitter and RUNTIME.mode == "demo" and gt_bbox is not None:
            # Show realistic coarse-scan token quantization offset (+15px, +13px) before Zoom-in refinement!
            orig_backend = backend

            class _JitterCoarseWrapper(BaseVLMBackend):
                name = "Offline-Optical-Detector (模拟全图 Token 量化偏移)"

                def __init__(self) -> None:
                    self.call_idx = 0

                def generate_grounding(self, img_any: Any, iw: int, ih: int, sp: str, up: str) -> str:
                    self.call_idx += 1
                    if self.call_idx == 1 and gt_bbox is not None:
                        from rsvg_protocol import orig_bbox_to_qwen25_grid

                        shifted = [gt_bbox[0] + 15.0, gt_bbox[1] + 13.0, gt_bbox[2] + 15.0, gt_bbox[3] + 13.0]
                        gbox = orig_bbox_to_qwen25_grid(shifted, iw, ih)
                        return (
                            f"<think>全图 28px 视觉网格下该微小目标仅占 ~2 个视觉 Token，粗定位落在 ({gbox[0]},{gbox[1]}) 邻域，边界存在下采样模糊。</think>"
                            + json.dumps({"bbox_2d": gbox, "label": "target"}).join(["<answer>", "</answer>"])
                        )
                    return orig_backend.generate_grounding(img_any, iw, ih, sp, up)

            backend = _JitterCoarseWrapper()

        res = run_visual_grounding_agent(
            image_path=img_path,
            query=query,
            width=w,
            height=h,
            backend=backend,
            enable_zoom=enable_zoom,
            zoom_area_threshold=zoom_threshold,
        )
        res_h, res_w = smart_resize(h, w)
        coarse_iou = round(compute_iou(res["coarse_bbox_orig"], gt_bbox) * 100.0, 2) if gt_bbox else None
        final_iou = round(compute_iou(res["bbox_orig"], gt_bbox) * 100.0, 2) if gt_bbox else None

        return {
            "ok": True,
            "query": query,
            "width": w,
            "height": h,
            "resized_width": res_w,
            "resized_height": res_h,
            "visual_tokens_global": (res_w // 28) * (res_h // 28),
            "gt_bbox": gt_bbox,
            "coarse_bbox": res["coarse_bbox_orig"],
            "final_bbox": res["bbox_orig"],
            "coarse_iou_pct": coarse_iou,
            "final_iou_pct": final_iou,
            "zoom_triggered": res["zoom_triggered"],
            "zoom_accepted": res["zoom_accepted"],
            "roi_window": res["roi_window"],
            "crop_png_base64": res["crop_png_base64"],
            "steps": res["steps"],
            "backend": res["backend"],
            "latency_ms": res["latency_ms"],
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        if tmp_file and tmp_file.is_file():
            try:
                tmp_file.unlink()
            except OSError:
                pass


def _build_reward_curve_analysis() -> Dict[str, Any]:
    """Compute exact mathematical reward & GRPO advantage curves for a 48x48 small target across pixel offsets."""
    w, h = 800.0, 800.0
    gt = [400.0, 400.0, 448.0, 448.0]  # 48x48 small optical target (0.36% image area)
    curve = []
    for dx in range(0, 325, 12):
        pred = [400.0 + dx, 400.0 + dx * 0.4, 448.0 + dx, 448.0 + dx * 0.4]
        iou = compute_iou(pred, gt)
        vanilla = iou if iou > 0.50 else 0.0
        diou = compute_diou_shaped_score(pred, gt, w, h)["reward"]
        curve.append(
            {
                "offset_px": dx,
                "pure_iou": round(iou, 4),
                "vanilla_rft_reward": round(vanilla, 4),
                "diou_shaped_reward": round(diou, 4),
            }
        )

    # Concrete G=4 cold-start rollout example (offsets: 18px, 65px, 150px, 310px)
    sample_offsets = [36, 84, 168, 300]
    v_group = []
    d_group = []
    for dx in sample_offsets:
        pred = [400.0 + dx, 400.0, 448.0 + dx, 448.0]
        iou = compute_iou(pred, gt)
        v_group.append(round(iou if iou > 0.50 else 0.0, 4))
        d_group.append(round(compute_diou_shaped_score(pred, gt, w, h)["reward"], 4))

    return {
        "target_spec": "800×800 图像中的 48×48 微小目标（面积占比 0.36%）",
        "curve": curve,
        "group_demo": {
            "offsets_px": sample_offsets,
            "vanilla_rewards": v_group,
            "vanilla_advantages": compute_grpo_group_advantages(v_group),
            "diou_rewards": d_group,
            "diou_advantages": compute_grpo_group_advantages(d_group),
        },
    }


def handle_ablation() -> Dict[str, Any]:
    """Load real GPU ablation results if `results/optirft-results.zip` or `rsvg_comparison.json` exists."""
    reward_analysis = _build_reward_curve_analysis()
    zip_path = RESULTS_DIR / "optirft-results.zip"
    comp_json = RESULTS_DIR / "rsvg_comparison.json"

    arms_list: List[Dict[str, Any]] = []
    receipts: Dict[str, Any] = {}
    manifest: Optional[Dict[str, Any]] = None
    has_gpu_results = False

    if zip_path.is_file():
        with ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            if "manifest.json" in names:
                manifest = json.loads(zf.read("manifest.json"))
            if "eval/rsvg_comparison.json" in names:
                comp = json.loads(zf.read("eval/rsvg_comparison.json"))
                for k in sorted(comp.keys()):
                    arms_list.append({"key": k, "label": ARM_LABELS.get(k, k), **comp[k]})
                has_gpu_results = True
            for sub in ("sft_lora", "grpo_vanilla_iou", "grpo_diou"):
                rk = f"{sub}/train_receipt.json"
                if rk in names:
                    receipts[sub] = json.loads(zf.read(rk))
    elif comp_json.is_file():
        comp = json.loads(comp_json.read_text(encoding="utf-8"))
        for k in sorted(comp.keys()):
            arms_list.append({"key": k, "label": ARM_LABELS.get(k, k), **comp[k]})
        has_gpu_results = True

    jetson_path = RESULTS_DIR / "jetson_orin_nx_vlm_metrics.json"
    jetson_metrics = json.loads(jetson_path.read_text(encoding="utf-8")) if jetson_path.is_file() else None

    return {
        "ok": True,
        "has_gpu_results": has_gpu_results,
        "manifest": manifest,
        "arms": arms_list,
        "training_receipts": receipts,
        "jetson_metrics": jetson_metrics,
        "reward_analysis": reward_analysis,
    }


def handle_config_update(body: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(body.get("mode") or RUNTIME.mode)
    if mode in ("demo", "openai"):
        RUNTIME.mode = mode
    if body.get("api_url"):
        RUNTIME.api_url = str(body["api_url"]).strip()
    if body.get("model_name"):
        RUNTIME.model_name = str(body["model_name"]).strip()
    if "api_key" in body and body["api_key"] is not None:
        RUNTIME.api_key = str(body["api_key"]).strip() or "EMPTY"
    return {"ok": True, "status": RUNTIME.status_dict()}


# ==================== FastAPI / Stdlib Dual HTTP Entrypoint ====================

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse, Response

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

if HAS_FASTAPI:
    app = FastAPI(title="OptiRFT-Agent Workbench")

    @app.get("/api/status")
    def api_status() -> Dict[str, Any]:
        return {"ok": True, "status": RUNTIME.status_dict()}

    @app.post("/api/config")
    async def api_config(req: Request) -> Dict[str, Any]:
        return handle_config_update(await req.json())

    @app.get("/api/samples")
    def api_samples() -> Dict[str, Any]:
        return handle_samples()

    @app.get("/api/sample-image/{sample_id}")
    def api_sample_image(sample_id: str) -> Response:
        rows = _ensure_samples()
        row = next((r for r in rows if r["id"] == sample_id), rows[0])
        img_p = _resolve_sample_image_path(row)
        mime = mimetypes.guess_type(img_p.name)[0] or "image/png"
        return Response(content=img_p.read_bytes(), media_type=mime)

    @app.post("/api/ground")
    async def api_ground(req: Request) -> JSONResponse:
        return JSONResponse(handle_ground(await req.json()))

    @app.get("/api/ablation")
    def api_ablation() -> Dict[str, Any]:
        return handle_ablation()

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/static/{rel_path:path}")
    def serve_static(rel_path: str) -> FileResponse:
        target = (STATIC_DIR / rel_path).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            return FileResponse(STATIC_DIR / "index.html")
        return FileResponse(target)


class _StdlibHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/status":
            return self._send_json({"ok": True, "status": RUNTIME.status_dict()})
        if path == "/api/samples":
            return self._send_json(handle_samples())
        if path == "/api/ablation":
            return self._send_json(handle_ablation())
        if path.startswith("/api/sample-image/"):
            sid = path.rsplit("/", 1)[-1]
            rows = _ensure_samples()
            row = next((r for r in rows if r["id"] == sid), rows[0])
            img_p = _resolve_sample_image_path(row)
            raw = img_p.read_bytes()
            mime = mimetypes.guess_type(img_p.name)[0] or "image/png"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        file_p = STATIC_DIR / "index.html" if path in ("/", "/index.html") else (BASE_DIR / path.lstrip("/"))
        file_p = file_p.resolve()
        if file_p.is_file() and str(file_p).startswith(str(STATIC_DIR.resolve())):
            raw = file_p.read_bytes()
            mime = mimetypes.guess_type(file_p.name)[0] or "text/plain"
            if mime.startswith("text/") or mime in ("application/javascript",):
                mime += "; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if self.path == "/api/config":
            return self._send_json(handle_config_update(body))
        if self.path == "/api/ground":
            return self._send_json(handle_ground(body))
        self.send_error(404)


def main() -> None:
    host = os.environ.get("OPTIRFT_HOST", "0.0.0.0")
    port = int(os.environ.get("OPTIRFT_PORT", "6008"))
    if HAS_FASTAPI:
        try:
            import uvicorn

            print(f"OptiRFT-Agent Workbench running at http://127.0.0.1:{port}/ (FastAPI)", flush=True)
            uvicorn.run(app, host=host, port=port, log_level="warning")
            return
        except ImportError:
            pass
    print(f"OptiRFT-Agent Workbench running at http://127.0.0.1:{port}/ (Stdlib HTTP)", flush=True)
    ThreadingHTTPServer((host, port), _StdlibHandler).serve_forever()


if __name__ == "__main__":
    main()

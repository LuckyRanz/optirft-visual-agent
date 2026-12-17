"""Stratified Multi-Scale RSVG Benchmark & Zoom-in Agent Ablation Evaluator.

Evaluates any model arm (`zero_shot`, `sft_lora`, `grpo_vanilla_iou`, `grpo_diou`, or
Jetson `llama-server --mmproj` endpoint) in Single-Pass (`--no-zoom`) vs 2-Pass
`Zoom-in` Visual Agent (`--zoom`) mode, reporting:
  - Overall `Acc@0.5` (`IoU >= 0.50`), `Acc@0.75` (`IoU >= 0.75`), `mIoU`
  - Stratified `Small (<2%)`, `Medium (2%~10%)`, `Large (>=10%)` `Acc@0.5` & `mIoU`
  - Strict `<think>/<answer>` JSON format pass rate, Zoom trigger rate, and latency (ms)
  - Per-sample resumable JSON checkpointing bound to `test_sha256`

Usage:
    # 1) Offline demo smoke verification:
    python scripts/eval_rsvg_bench.py run --backend demo --data data/demo_rsvg/rsvg_test.json --zoom --out results/demo_eval.json

    # 2) AutoDL GPU evaluation on Qwen2.5-VL-3B + DIoU GRPO adapter:
    python scripts/eval_rsvg_bench.py run \
        --backend hf \
        --model /root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct \
        --adapter /root/autodl-tmp/optirft_runs/grpo_diou \
        --arm grpo_diou_zoom \
        --data /root/autodl-tmp/optirft_data/rsvg_test.json \
        --zoom \
        --out /root/autodl-tmp/optirft_runs/eval/grpo_diou_zoom.json

    # 3) Compare all completed arms on identical test split:
    python scripts/eval_rsvg_bench.py compare --dir /root/autodl-tmp/optirft_runs/eval --out results/rsvg_comparison.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from rewards_diou import compute_iou
from rsvg_protocol import classify_scale_bucket, compute_area_ratio
from visual_zoom_agent import (
    BaseVLMBackend,
    HFQwen25VLBackend,
    HighAlbedoOpticalDemoBackend,
    OpenAIMultimodalBackend,
    run_visual_grounding_agent,
)


def aggregate_records(records: List[Dict[str, Any]], arm: str, test_sha: str, enable_zoom: bool) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"arm": arm, "count": 0, "enable_zoom": enable_zoom, "test_sha256": test_sha}

    def _stats(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        k = len(sub)
        if k == 0:
            return {"count": 0, "acc50": 0.0, "acc75": 0.0, "miou": 0.0}
        return {
            "count": k,
            "acc50": round(100.0 * sum(1 for r in sub if r["iou"] >= 0.50) / k, 2),
            "acc75": round(100.0 * sum(1 for r in sub if r["iou"] >= 0.75) / k, 2),
            "miou": round(100.0 * sum(r["iou"] for r in sub) / k, 2),
            "coarse_miou": round(100.0 * sum(r["coarse_iou"] for r in sub) / k, 2),
        }

    by_scale = {
        b: _stats([r for r in records if r["scale_bucket"] == b])
        for b in ("small", "medium", "large")
    }
    overall = _stats(records)
    return {
        "arm": arm,
        "test_sha256": test_sha,
        "enable_zoom": enable_zoom,
        "count": n,
        "acc50": overall["acc50"],
        "acc75": overall["acc75"],
        "miou": overall["miou"],
        "coarse_miou": overall["coarse_miou"],
        "format_strict_pct": round(100.0 * sum(1 for r in records if r["format_strict"]) / n, 2),
        "zoom_trigger_pct": round(100.0 * sum(1 for r in records if r["zoom_triggered"]) / n, 2),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in records) / n, 1),
        "by_scale": by_scale,
    }


def _build_backend(args: argparse.Namespace) -> BaseVLMBackend:
    if args.backend == "demo":
        return HighAlbedoOpticalDemoBackend()
    if args.backend == "openai":
        return OpenAIMultimodalBackend(api_url=args.api_url, model_name=args.api_model, api_key=args.api_key)
    if not args.model:
        raise ValueError("--model path is required when --backend hf")
    return HFQwen25VLBackend(model_path=args.model, adapter_path=args.adapter)


def cmd_run(args: argparse.Namespace) -> None:
    rows = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]
    test_sha = hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()

    saved_by_id: Dict[str, Dict[str, Any]] = {}
    if args.out.is_file():
        prior = json.loads(args.out.read_text(encoding="utf-8"))
        if prior.get("summary", {}).get("test_sha256") == test_sha and prior.get("summary", {}).get("enable_zoom") == args.zoom:
            saved_by_id = {r["id"]: r for r in prior.get("records", [])}

    backend = _build_backend(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows, start=1):
        sid = row["id"]
        if sid in saved_by_id:
            continue
        img_path = Path(row["image_path"])
        if not img_path.is_file():
            # Allow relative image resolution next to dataset JSON
            cand = args.data.parent / "images" / Path(row["image_path"]).name
            if cand.is_file():
                img_path = cand

        res = run_visual_grounding_agent(
            image_path=img_path,
            query=row["query"],
            width=int(row["width"]),
            height=int(row["height"]),
            backend=backend,
            enable_zoom=args.zoom,
            zoom_area_threshold=args.zoom_threshold,
        )
        gt = row["bbox_orig"]
        coarse_iou = compute_iou(res["coarse_bbox_orig"], gt)
        final_iou = compute_iou(res["bbox_orig"], gt)
        scale_b = row.get("scale_bucket") or classify_scale_bucket(
            compute_area_ratio(gt, int(row["width"]), int(row["height"]))
        )

        rec = {
            "id": sid,
            "image_id": row["image_id"],
            "category": row.get("category", ""),
            "scale_bucket": scale_b,
            "query": row["query"],
            "gt_bbox": gt,
            "coarse_bbox": res["coarse_bbox_orig"],
            "pred_bbox": res["bbox_orig"],
            "coarse_iou": round(coarse_iou, 6),
            "iou": round(final_iou, 6),
            "format_strict": res["format_strict"],
            "zoom_triggered": res["zoom_triggered"],
            "zoom_accepted": res["zoom_accepted"],
            "roi_window": res["roi_window"],
            "latency_ms": res["latency_ms"],
        }
        saved_by_id[sid] = rec
        ordered = [saved_by_id[r["id"]] for r in rows if r["id"] in saved_by_id]
        payload = {
            "summary": aggregate_records(ordered, args.arm, test_sha, args.zoom),
            "records": ordered,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if idx % 10 == 0 or idx == len(rows):
            s = payload["summary"]
            print(
                f"[{args.arm} {len(ordered)}/{len(rows)}] Acc@0.5={s['acc50']}% | "
                f"mIoU={s['miou']}% | Small Acc@0.5={s['by_scale']['small']['acc50']}%",
                flush=True,
            )

    ordered = [saved_by_id[r["id"]] for r in rows if r["id"] in saved_by_id]
    final_payload = {
        "summary": aggregate_records(ordered, args.arm, test_sha, args.zoom),
        "records": ordered,
    }
    args.out.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(final_payload["summary"], indent=2, ensure_ascii=False))


def cmd_compare(args: argparse.Namespace) -> None:
    files = sorted(args.dir.glob("*.json"))
    summaries: Dict[str, Any] = {}
    ref_sha = None
    for f in files:
        if f.name == args.out.name:
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        if "summary" not in data or "test_sha256" not in data["summary"]:
            continue
        sm = data["summary"]
        if ref_sha is None:
            ref_sha = sm["test_sha256"]
        elif sm["test_sha256"] != ref_sha:
            raise ValueError(f"Test split SHA mismatch in {f.name}: {sm['test_sha256']} != {ref_sha}")
        summaries[sm["arm"]] = sm

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Evaluate one arm on RSVG test split")
    pr.add_argument("--arm", default="demo_arm")
    pr.add_argument("--backend", choices=("hf", "openai", "demo"), default="hf")
    pr.add_argument("--model", type=Path, default=None)
    pr.add_argument("--adapter", type=Path, default=None)
    pr.add_argument("--api-url", default="http://127.0.0.1:8080/v1/chat/completions")
    pr.add_argument("--api-model", default="optirft-qwen2.5-vl-3b")
    pr.add_argument("--api-key", default="EMPTY")
    pr.add_argument("--data", type=Path, required=True)
    pr.add_argument("--out", type=Path, required=True)
    pr.add_argument("--zoom", action="store_true", help="Enable 2-pass Zoom-in ROI Crop Visual Agent")
    pr.add_argument("--zoom-threshold", type=float, default=0.020)
    pr.add_argument("--limit", type=int, default=0)
    pr.set_defaults(fn=cmd_run)

    pc = sub.add_parser("compare", help="Verify & merge multi-arm summaries on identical test split")
    pc.add_argument("--dir", type=Path, required=True)
    pc.add_argument("--out", type=Path, required=True)
    pc.set_defaults(fn=cmd_compare)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

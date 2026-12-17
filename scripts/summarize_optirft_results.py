"""Verify & Render Markdown Comparison + Result ZIP Archive for Project 2 (`OptiRFT-Agent`)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List
from zipfile import ZIP_DEFLATED, ZipFile

ARM_LABELS = {
    "1_zero_shot": "① Qwen2.5-VL-3B (Zero-Shot 原版基座)",
    "2_sft_lora": "② Multimodal LoRA SFT (监督微调基线)",
    "3_grpo_vanilla_iou": "③ SFT + Visual-GRPO (原版 Visual-RFT 截断 IoU)",
    "4_grpo_diou": "④ SFT + Visual-GRPO (保序连续 DIoU 稠密奖励)",
    "5_grpo_diou_zoom": "⑤ SFT + Visual-GRPO (DIoU) + 参照系锚定 Zoom-in Agent",
}


def render_markdown(manifest: Dict[str, Any], receipts: Dict[str, Any], comp: Dict[str, Any]) -> str:
    audit = manifest.get("audit", {})
    counts = audit.get("sample_counts", {})
    lines = [
        "# OptiRFT-Agent · 光学遥感视觉强化定位与 Zoom-in 局部放大 Agent 实测报告",
        "",
        f"- **数据源**：`{manifest.get('source', 'DIOR-RSVG')}`（底图 SHA-256 零泄露审计：`leak_free={audit.get('leak_free')}`，"
        f"`Train={counts.get('train', 0)} / Val={counts.get('val', 0)} / Test={counts.get('test', 0)}`）",
        "- **基座模型**：`Qwen/Qwen2.5-VL-3B-Instruct`（统一贪心解码 `do_sample=False`，28-px `smart_resize` 像素对齐）",
        "",
        "## 一、 5 组控制变量消融总表",
        "",
        "| 实验组 | 总 Acc@0.5 | 高精 Acc@0.75 | mIoU | Small (<2%) Acc@0.5 | Medium Acc@0.5 | Large Acc@0.5 | 平均耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in sorted(comp.keys()):
        s = comp[key]
        bs = s.get("by_scale", {})
        lbl = ARM_LABELS.get(key, key)
        lines.append(
            f"| {lbl} | {s['acc50']:.2f}% | {s['acc75']:.2f}% | {s['miou']:.2f}% | "
            f"{bs.get('small', {}).get('acc50', 0):.2f}% | {bs.get('medium', {}).get('acc50', 0):.2f}% | "
            f"{bs.get('large', {}).get('acc50', 0):.2f}% | {s['avg_latency_ms']:.1f} |"
        )

    if receipts:
        lines.extend(
            [
                "",
                "## 二、 训练开销与零梯度死区（Dead-Zone）实证对比",
                "",
                "| 训练阶段 | 步数 | 耗时 (分钟) | 显存峰值 (GiB) | 总体零梯度死区率 | 微小目标 (<2%) 死区率 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for name, r in receipts.items():
            steps = r.get("steps_completed") or r.get("global_step") or "-"
            mins = r.get("runtime_sec", 0.0) / 60.0
            vram = r.get("peak_vram_gib", 0.0)
            dz = f"{r['dead_zone_rate_pct']:.2f}%" if "dead_zone_rate_pct" in r else "-"
            sdz = f"{r['small_target_dead_zone_rate_pct']:.2f}%" if "small_target_dead_zone_rate_pct" in r else "-"
            lines.append(f"| `{name}` | {steps} | {mins:.2f} | {vram:.2f} | {dz} | {sdz} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--zip-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.data_manifest.read_text(encoding="utf-8"))
    comp_path = args.run_dir / "eval/rsvg_comparison.json"
    comp = json.loads(comp_path.read_text(encoding="utf-8"))

    receipts: Dict[str, Any] = {}
    for sub in ("sft_lora", "grpo_vanilla_iou", "grpo_diou"):
        rp = args.run_dir / sub / "train_receipt.json"
        if rp.is_file():
            receipts[sub] = json.loads(rp.read_text(encoding="utf-8"))

    md_text = render_markdown(manifest, receipts, comp)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md_text, encoding="utf-8")

    args.zip_out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.zip_out, "w", ZIP_DEFLATED) as zf:
        zf.write(args.data_manifest, "manifest.json")
        zf.writestr("OPTIRFT_RESULTS.md", md_text)
        for sub in ("sft_lora", "grpo_vanilla_iou", "grpo_diou"):
            for fn in ("train_receipt.json", "grpo_history.json"):
                fp = args.run_dir / sub / fn
                if fp.is_file():
                    zf.write(fp, f"{sub}/{fn}")
        for ep in sorted((args.run_dir / "eval").glob("*.json")):
            zf.write(ep, f"eval/{ep.name}")

    sha = hashlib.sha256(args.zip_out.read_bytes()).hexdigest()
    print(f"Packaged {args.zip_out} (SHA-256: {sha})")


if __name__ == "__main__":
    main()

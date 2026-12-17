"""16GB NVIDIA Jetson Orin NX Multimodal VLM & Zoom-in Agent Energy Profiler (`tegrastats`).

Profiles real multimodal optical grounding workloads (Single-Pass vs 2-Pass Zoom-in Agent)
against local `llama-server --mmproj`, measuring:
  - Process RSS / Unified Memory footprint (`GiB`) & Total System RAM (`GiB / 16 GiB`)
  - Single-Pass Frame Latency (`ms/frame`) & 2-Pass Zoom-in Agent Latency (`ms/frame`)
  - Board Power (`Watts` from `VDD_IN` / `POM_5V_IN` / `hwmon`)
  - Edge Aerial Inspection Energy Cost (`Joules / frame` = `Mean_Watts * Seconds_per_frame`)
"""

from __future__ import annotations

import argparse
import glob
import json
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from prepare_rsvg_data import build_local_demo_pack  # noqa: E402
from rewards_diou import compute_iou  # noqa: E402
from visual_zoom_agent import OpenAIMultimodalBackend, run_visual_grounding_agent  # noqa: E402

RAM_RE = re.compile(r"RAM\s+(\d+)/(\d+)MB", re.I)
PWR_RE = re.compile(r"(?:VDD_IN|POM_5V_IN|VIN_SYS_5V0)\s+(\d+)mW", re.I)


def _read_hwmon_watts() -> float:
    """Fallback Jetson INA3221 rail power reader if `tegrastats` needs sudo or different rail format."""
    for p in glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/curr1_input"):
        try:
            hp = Path(p).parent
            curr_ma = float((hp / "curr1_input").read_text().strip())
            volt_mv = float((hp / "in1_input").read_text().strip())
            w = (curr_ma * volt_mv) / 1_000_000.0
            if 1.0 < w < 65.0:
                return w
        except Exception:
            continue
    return 0.0


def _read_proc_rss_gib(pid: int) -> float:
    if pid <= 0:
        return 0.0
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
        m = re.search(r"VmRSS:\s+(\d+)\s+kB", txt)
        if m:
            return round(float(m.group(1)) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


class TegrastatsMonitor:
    def __init__(self, interval_ms: int = 200) -> None:
        self.interval_ms = interval_ms
        self.samples: List[Dict[str, float]] = []
        self._proc: Any = None
        self._thread: Any = None
        self._stop = threading.Event()

    def start(self) -> None:
        bin_p = shutil.which("tegrastats") or ("/usr/bin/tegrastats" if Path("/usr/bin/tegrastats").is_file() else None)
        if bin_p:
            self._proc = subprocess.Popen(
                [bin_p, "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )

        def _loop() -> None:
            if self._proc and self._proc.stdout is not None:
                for ln in self._proc.stdout:
                    if self._stop.is_set():
                        break
                    item: Dict[str, float] = {}
                    mr = RAM_RE.search(ln)
                    mp = PWR_RE.search(ln)
                    if mr:
                        item["ram_mib"] = float(mr.group(1))
                        item["ram_total_mib"] = float(mr.group(2))
                    if mp:
                        item["watts"] = float(mp.group(1)) / 1000.0
                    else:
                        hw_w = _read_hwmon_watts()
                        if hw_w > 0:
                            item["watts"] = hw_w
                    if item:
                        self.samples.append(item)
            else:
                while not self._stop.is_set():
                    hw_w = _read_hwmon_watts()
                    if hw_w > 0:
                        self.samples.append({"watts": hw_w})
                    time.sleep(self.interval_ms / 1000.0)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()
        rams = [s["ram_mib"] for s in self.samples if "ram_mib" in s]
        totals = [s["ram_total_mib"] for s in self.samples if "ram_total_mib" in s]
        watts = [s["watts"] for s in self.samples if "watts" in s]
        return {
            "system_peak_ram_gib": round(max(rams) / 1024.0, 2) if rams else 0.0,
            "system_total_ram_gib": round(max(totals) / 1024.0, 2) if totals else 0.0,
            "mean_watts": round(sum(watts) / len(watts), 2) if watts else 0.0,
            "peak_watts": round(max(watts), 2) if watts else 0.0,
            "tegrastats_samples": len(self.samples),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="optirft-qwen2.5-vl-3b")
    parser.add_argument("--server-pid", type=int, default=0)
    parser.add_argument("--data", type=Path, default=SCRIPT_DIR.parent / "data/demo_rsvg/rsvg_test.json")
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR.parent / "results/jetson_orin_nx_vlm_metrics.json")
    args = parser.parse_args()

    if not args.data.is_file():
        build_local_demo_pack(args.data.parent)

    rows = json.loads(args.data.read_text(encoding="utf-8"))
    backend = OpenAIMultimodalBackend(api_url=args.api_url, model_name=args.model, timeout_s=180.0)

    # Warm-up 1 image so CUDA kernels & ViT buffers are initialized before timing
    w_img = Path(rows[0]["image_path"])
    if not w_img.is_file():
        w_img = args.data.parent / "images" / w_img.name
    print("[Jetson Bench] Running 1 warm-up multimodal prefill...", flush=True)
    run_visual_grounding_agent(w_img, rows[0]["query"], int(rows[0]["width"]), int(rows[0]["height"]), backend, enable_zoom=False)

    mon = TegrastatsMonitor(200)
    mon.start()

    # Pass A: Single-Pass Multimodal Grounding across all 6 multi-scale scenes
    t0 = time.perf_counter()
    single_latencies: List[float] = []
    for idx, r in enumerate(rows, start=1):
        img_p = Path(r["image_path"])
        if not img_p.is_file():
            img_p = args.data.parent / "images" / img_p.name
        res1 = run_visual_grounding_agent(
            image_path=img_p,
            query=r["query"],
            width=int(r["width"]),
            height=int(r["height"]),
            backend=backend,
            enable_zoom=False,
        )
        single_latencies.append(res1["latency_ms"])
        print(f"  [Single-Pass {idx}/{len(rows)}] latency={res1['latency_ms']:.1f} ms | box={res1['bbox_orig']}", flush=True)
    single_elapsed = time.perf_counter() - t0

    # Pass B: 2-Pass Zoom-in Agent across all 6 multi-scale scenes
    t1 = time.perf_counter()
    zoom_latencies: List[float] = []
    zoom_triggered_cnt = 0
    ious: List[float] = []
    for idx, r in enumerate(rows, start=1):
        img_p = Path(r["image_path"])
        if not img_p.is_file():
            img_p = args.data.parent / "images" / img_p.name
        res2 = run_visual_grounding_agent(
            image_path=img_p,
            query=r["query"],
            width=int(r["width"]),
            height=int(r["height"]),
            backend=backend,
            enable_zoom=True,
        )
        zoom_latencies.append(res2["latency_ms"])
        if res2["zoom_triggered"]:
            zoom_triggered_cnt += 1
        ious.append(compute_iou(res2["bbox_orig"], r["bbox_orig"]))
        print(
            f"  [Zoom-Agent {idx}/{len(rows)}] latency={res2['latency_ms']:.1f} ms | zoom={res2['zoom_triggered']} | box={res2['bbox_orig']}",
            flush=True,
        )
    zoom_elapsed = time.perf_counter() - t1

    hw = mon.stop()
    rss_gib = _read_proc_rss_gib(args.server_pid)
    avg_single_s = single_elapsed / max(1, len(rows))
    avg_zoom_s = zoom_elapsed / max(1, len(rows))

    dev_model = "NVIDIA Jetson Orin NX 16GB"
    if Path("/proc/device-tree/model").is_file():
        dev_model = Path("/proc/device-tree/model").read_text(errors="ignore").strip("\x00\r\n ")

    report = {
        "device": dev_model,
        "arch": platform.machine(),
        "model": args.model,
        "gguf_architecture": "Qwen2.5-VL-3B Q4_K_M (1.8 GiB) + mmproj FP16 (1.3 GiB)",
        "frames_evaluated": len(rows),
        "single_pass_avg_latency_ms": round(sum(single_latencies) / max(1, len(single_latencies)), 1),
        "zoom_agent_avg_latency_ms": round(sum(zoom_latencies) / max(1, len(zoom_latencies)), 1),
        "zoom_trigger_count": zoom_triggered_cnt,
        "single_pass_joules_per_frame": round(hw["mean_watts"] * avg_single_s, 2) if hw["mean_watts"] > 0 else 0.0,
        "zoom_agent_joules_per_frame": round(hw["mean_watts"] * avg_zoom_s, 2) if hw["mean_watts"] > 0 else 0.0,
        "vlm_server_rss_gib": rss_gib,
        **hw,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== JETSON_VLM_BENCH_DONE ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

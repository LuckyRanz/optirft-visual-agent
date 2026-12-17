#!/usr/bin/env bash
# Export Merged `Qwen2.5-VL-3B-DIoU` into Decoupled Mixed-Precision Multimodal GGUF
# for 16GB NVIDIA Jetson Orin NX (`llama.cpp` `libmtmd` engine):
#   1) `optirft-qwen2.5-vl-3b-q4_k_m.gguf` (~1.95 GiB quantized language decoder)
#   2) `mmproj-optirft-qwen2.5-vl-3b-f16.gguf` (~1.25 GiB FP16 ViT vision tower)
# Total memory on Jetson Orin NX 16GB: ~3.2 GiB!
#
# Runs 100% on CPU (safe for AutoDL ¥0.1/hr No-GPU mode!).

set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
BASE_DIR="${1:-/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct}"
ADAPTER_DIR="${2:-/root/autodl-tmp/optirft_runs/grpo_diou}"
OUT_DIR="${3:-/root/autodl-tmp/optirft-gguf}"
BUILD_ROOT="/root/autodl-tmp/_gguf_build"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$BUILD_ROOT/llama.cpp}"
MERGED_HF="$BUILD_ROOT/OptiRFT-Qwen2.5-VL-3B-Merged"

command -v cmake >/dev/null 2>&1 || (apt-get update && apt-get install -y cmake build-essential)
mkdir -p "$OUT_DIR" "$BUILD_ROOT"

echo "[0/4] Ensuring Python conversion helpers (sentencepiece / protobuf)..."
python3 -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple sentencepiece protobuf

echo "[1/4] Merging SFT+DIoU Visual-GRPO LoRA into Qwen2.5-VL-3B-Instruct on CPU..."
python3 - "$BASE_DIR" "$ADAPTER_DIR" "$MERGED_HF" <<'PY'
import sys, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

base_p, adp_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if not (out_p / "config.json").is_file():
    proc = AutoProcessor.from_pretrained(str(base_p))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(base_p), torch_dtype=torch.float16, device_map="cpu")
    assert (adp_p / "adapter_config.json").is_file(), f"Missing adapter at {adp_p}"
    print("Loading & merging LoRA adapter:", adp_p, flush=True)
    model = PeftModel.from_pretrained(model, str(adp_p)).merge_and_unload()
    out_p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_p, safe_serialization=True)
    proc.save_pretrained(out_p)
print("Merged VLM ready at:", out_p, flush=True)
PY

echo "[2/4] Cloning & building llama.cpp CPU quantizer..."
if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
    rm -rf "$LLAMA_CPP_DIR"
    for url in \
        "https://ghfast.top/https://github.com/ggml-org/llama.cpp.git" \
        "https://gh-proxy.com/https://github.com/ggml-org/llama.cpp.git" \
        "https://ghproxy.net/https://github.com/ggml-org/llama.cpp.git" \
        "https://gitee.com/mirrors/llama.cpp.git" \
        "https://github.com/ggml-org/llama.cpp.git"; do
        echo "Trying git clone from: $url"
        if git clone --depth 1 "$url" "$LLAMA_CPP_DIR"; then
            break
        fi
        rm -rf "$LLAMA_CPP_DIR"
    done
fi
assert_dir="$LLAMA_CPP_DIR/convert_hf_to_gguf.py"
[[ -f "$assert_dir" ]] || { echo "Failed to clone llama.cpp"; exit 1; }

cmake -B "$LLAMA_CPP_DIR/build" -S "$LLAMA_CPP_DIR" -DGGML_CUDA=OFF
cmake --build "$LLAMA_CPP_DIR/build" --target llama-quantize -j8

echo "[3/4] Exporting FP16 Vision Projector (mmproj) & FP16 Language Backbone..."
MMPROJ_GGUF="$OUT_DIR/mmproj-optirft-qwen2.5-vl-3b-f16.gguf"
TEMP_F16="$OUT_DIR/temp-llm-f16.gguf"
FINAL_Q4="$OUT_DIR/optirft-qwen2.5-vl-3b-q4_k_m.gguf"

PYTHONPATH="$LLAMA_CPP_DIR/gguf-py:${PYTHONPATH:-}" python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
    "$MERGED_HF" --mmproj --outfile "$MMPROJ_GGUF" --outtype f16

PYTHONPATH="$LLAMA_CPP_DIR/gguf-py:${PYTHONPATH:-}" python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
    "$MERGED_HF" --outfile "$TEMP_F16" --outtype f16

echo "[4/4] Quantizing 3B Language Backbone to Q4_K_M (~1.95 GiB) & cleaning temp files..."
"$LLAMA_CPP_DIR/build/bin/llama-quantize" "$TEMP_F16" "$FINAL_Q4" Q4_K_M
rm -f "$TEMP_F16"
rm -rf "$MERGED_HF"

ls -lh "$FINAL_Q4" "$MMPROJ_GGUF"
echo "=== OPTIRFT_MULTIMODAL_GGUF_READY ==="

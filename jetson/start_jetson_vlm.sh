#!/usr/bin/env bash
# One-Click Standalone Multimodal Launcher for 16GB NVIDIA Jetson Orin NX (Ampere SM 8.7)
#
# Launches:
#   1. `llama-server` (`libmtmd` CUDA SM 8.7) with `optirft-qwen2.5-vl-3b-q4_k_m.gguf`
#      + `mmproj-optirft-qwen2.5-vl-3b-f16.gguf` (~3.1 GiB model weights!)
#   2. OptiRFT Interactive Optical Grounding & Zoom-in Agent Web Workbench on port 6008
#      (or `--server-only` mode when running `jetson/bench_jetson_vlm.py`)

set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
if [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    export CUDACXX="/usr/local/cuda/bin/nvcc"
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLM_GGUF="${LLM_GGUF:-$HOME/models/optirft-qwen2.5-vl-3b-q4_k_m.gguf}"
MMPROJ_GGUF="${MMPROJ_GGUF:-$HOME/models/mmproj-optirft-qwen2.5-vl-3b-f16.gguf}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
VLM_PORT="${VLM_PORT:-8080}"
WEB_PORT="${OPTIRFT_PORT:-6008}"
MODE_ARG="${1:-full}"

if [[ ! -f "$LLM_GGUF" || ! -f "$MMPROJ_GGUF" ]]; then
    echo "ERROR: Missing $LLM_GGUF or $MMPROJ_GGUF" >&2
    exit 1
fi

LLAMA_SERVER_BIN="$LLAMA_CPP_DIR/build/bin/llama-server"
NEED_BUILD=0
if [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
    NEED_BUILD=1
elif ! "$LLAMA_SERVER_BIN" --help 2>&1 | grep -q -- "--mmproj"; then
    echo "[Jetson Setup] Existing llama-server lacks --mmproj multimodal support; upgrading llama.cpp..."
    LLAMA_CPP_DIR="$HOME/llama-cpp-vlm"
    LLAMA_SERVER_BIN="$LLAMA_CPP_DIR/build/bin/llama-server"
    [[ -x "$LLAMA_SERVER_BIN" ]] || NEED_BUILD=1
fi

if [[ "$NEED_BUILD" -eq 1 ]]; then
    echo "[Jetson Setup] Compiling llama.cpp multimodal server for Orin Ampere (SM 8.7)..."
    if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
        rm -rf "$LLAMA_CPP_DIR"
        for url in \
            "https://ghfast.top/https://github.com/ggml-org/llama.cpp.git" \
            "https://gh-proxy.com/https://github.com/ggml-org/llama.cpp.git" \
            "https://ghproxy.net/https://github.com/ggml-org/llama.cpp.git" \
            "https://gitee.com/mirrors/llama.cpp.git" \
            "https://github.com/ggml-org/llama.cpp.git"; do
            echo "Trying git clone: $url"
            if git clone --depth 1 "$url" "$LLAMA_CPP_DIR"; then
                break
            fi
            rm -rf "$LLAMA_CPP_DIR"
        done
    fi
    cmake -B "$LLAMA_CPP_DIR/build" -S "$LLAMA_CPP_DIR" \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=87 \
        -DLLAMA_CURL=OFF
    cmake --build "$LLAMA_CPP_DIR/build" --target llama-server -j4
fi

echo "[1/2] Starting Multimodal Qwen2.5-VL-3B Server on 0.0.0.0:$VLM_PORT ..."
"$LLAMA_SERVER_BIN" \
    --model "$LLM_GGUF" \
    --mmproj "$MMPROJ_GGUF" \
    --alias optirft-qwen2.5-vl-3b \
    --host 0.0.0.0 \
    --port "$VLM_PORT" \
    --n-gpu-layers 99 \
    --ctx-size 4096 \
    -ctk q8_0 -ctv q8_0 \
    > "$PROJECT_DIR/jetson_vlm_server.log" 2>&1 &
VLM_PID=$!

echo "Waiting for Jetson multimodal llama-server readiness (PID=$VLM_PID)..."
READY=0
for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$VLM_PORT/health" >/dev/null 2>&1 || curl -sf "http://127.0.0.1:$VLM_PORT/v1/models" >/dev/null 2>&1; then
        READY=1
        break
    fi
    if ! kill -0 "$VLM_PID" 2>/dev/null; then
        echo "ERROR: llama-server exited prematurely. Last 25 log lines:" >&2
        tail -n 25 "$PROJECT_DIR/jetson_vlm_server.log" >&2
        exit 1
    fi
    sleep 1
done

if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: llama-server timed out waiting for readiness." >&2
    tail -n 25 "$PROJECT_DIR/jetson_vlm_server.log" >&2
    exit 1
fi
echo "Multimodal llama-server READY at http://127.0.0.1:$VLM_PORT (PID=$VLM_PID)"

if [[ "$MODE_ARG" == "--bench" ]]; then
    trap "kill $VLM_PID 2>/dev/null || true" EXIT
    echo "[2/2] Running real Jetson Orin NX tegrastats & multimodal grounding benchmark..."
    python3 -u "$PROJECT_DIR/jetson/bench_jetson_vlm.py" \
        --api-url "http://127.0.0.1:$VLM_PORT/v1/chat/completions" \
        --server-pid "$VLM_PID" \
        --data "$PROJECT_DIR/data/demo_rsvg/rsvg_test.json" \
        --out "$PROJECT_DIR/results/jetson_orin_nx_vlm_metrics.json"
    exit 0
fi

trap "kill $VLM_PID 2>/dev/null || true" EXIT
echo "[2/2] Starting OptiRFT Web Workbench at http://0.0.0.0:$WEB_PORT ..."
export OPTIRFT_BACKEND=openai
export OPTIRFT_API_URL="http://127.0.0.1:$VLM_PORT/v1/chat/completions"
export OPTIRFT_MODEL_NAME="optirft-qwen2.5-vl-3b"
export OPTIRFT_PORT="$WEB_PORT"
python3 "$PROJECT_DIR/scripts/web_server.py"

#!/usr/bin/env bash
# One-Click Resumable AutoDL GPU Pipeline for Project 2: OptiRFT-Agent (Qwen2.5-VL-3B)
#
# Runs end-to-end on ANY single 24GB GPU (RTX 4090 / 4090D / L20) with ZERO hostname locks:
#   1. Installs lightweight dependencies & downloads `Qwen/Qwen2.5-VL-3B-Instruct` via ModelScope / hf-mirror
#   2. Streams & groups leak-free `DIOR-RSVG` dataset (`Train=600 / Val=100 / Test=300`)
#   3. Trains 3 controlled adapters (auto-skipping any already completed):
#        - `sft_lora`          (Multimodal LoRA SFT, 2 epochs)
#        - `grpo_vanilla_iou`  (Upstream Visual-RFT truncated IoU > 0.5 reward, G=4, 240 steps)
#        - `grpo_diou`         (Our Dominance-Preserving DIoU-Shaped reward, G=4, 240 steps)
#   4. Evaluates all 5 controlled arms on the identical 300-sample `rsvg_test.json`
#   5. Packages `/root/autodl-tmp/optirft-results.zip` (~2 MB) & `/root/autodl-tmp/optirft-3b-adapters.tar.gz`
#
# Usage on AutoDL Terminal:
#   cd /root/autodl-tmp/vlm-optical-agent
#   nohup bash scripts/run_autodl_pipeline.sh > /root/autodl-tmp/optirft_train.log 2>&1 &
#   tail -f /root/autodl-tmp/optirft_train.log

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-cache}"
export TOKENIZERS_PARALLELISM=false

WORK_ROOT="${WORK_ROOT:-/root/autodl-tmp}"
MODEL_DIR="${MODEL_DIR:-$WORK_ROOT/models/Qwen2.5-VL-3B-Instruct}"
DATA_DIR="${DATA_DIR:-$WORK_ROOT/optirft_data}"
RUN_DIR="${RUN_DIR:-$WORK_ROOT/optirft_runs}"
GRPO_STEPS="${GRPO_STEPS:-120}"

mkdir -p "$WORK_ROOT/models" "$DATA_DIR" "$RUN_DIR/eval"

echo "=== [1/6] Installing / verifying Python dependencies ==="
python3 -m pip install --progress-bar off -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-train.txt

echo "=== [2/6] Downloading Qwen/Qwen2.5-VL-3B-Instruct (ModelScope fast mirror -> HF fallback) ==="
if [[ ! -f "$MODEL_DIR/merges.txt" || ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
    python3 - "$MODEL_DIR" <<'PY'
import sys
from pathlib import Path
target = Path(sys.argv[1])
try:
    from modelscope import snapshot_download
    print("Downloading Qwen/Qwen2.5-VL-3B-Instruct via ModelScope...", flush=True)
    snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct", local_dir=str(target))
except Exception as e:
    print("ModelScope fallback to huggingface_hub:", e, flush=True)
    from huggingface_hub import snapshot_download as hf_dl
    hf_dl("Qwen/Qwen2.5-VL-3B-Instruct", local_dir=str(target))
assert (target / "config.json").is_file(), "Model download incomplete!"
print("Model ready at:", target, flush=True)
PY
else
    echo "Model already cached at: $MODEL_DIR"
fi

echo "=== [3/6] Building leak-free DIOR-RSVG dataset (Train=600 / Val=100 / Test=300) ==="
if [[ ! -f "$DATA_DIR/manifest.json" ]]; then
    python3 -u scripts/prepare_rsvg_data.py download \
        --out "$DATA_DIR" \
        --train 600 --val 100 --test 300 --seed 42
else
    echo "Dataset already verified at: $DATA_DIR/manifest.json"
fi

echo "=== [4/6] Training 3 Controlled Adapters (SFT vs Vanilla-IoU GRPO vs DIoU-Shaped GRPO) ==="
if [[ ! -f "$RUN_DIR/sft_lora/train_receipt.json" ]]; then
    python3 -u scripts/train_vlm_sft.py \
        --model "$MODEL_DIR" \
        --data "$DATA_DIR/rsvg_train.json" \
        --val "$DATA_DIR/rsvg_val.json" \
        --epochs 2.0 \
        --out "$RUN_DIR/sft_lora"
else
    echo "Skipping completed SFT: $RUN_DIR/sft_lora/train_receipt.json"
fi

if [[ ! -f "$RUN_DIR/grpo_vanilla_iou/train_receipt.json" ]]; then
    python3 -u scripts/train_visual_grpo.py \
        --model "$MODEL_DIR" \
        --init-adapter "$RUN_DIR/sft_lora" \
        --data "$DATA_DIR/rsvg_train.json" \
        --reward-mode vanilla_iou \
        --max-steps "$GRPO_STEPS" \
        --out "$RUN_DIR/grpo_vanilla_iou"
else
    echo "Skipping completed Vanilla-IoU GRPO: $RUN_DIR/grpo_vanilla_iou/train_receipt.json"
fi

if [[ ! -f "$RUN_DIR/grpo_diou/train_receipt.json" ]]; then
    python3 -u scripts/train_visual_grpo.py \
        --model "$MODEL_DIR" \
        --init-adapter "$RUN_DIR/sft_lora" \
        --data "$DATA_DIR/rsvg_train.json" \
        --reward-mode diou_shaped \
        --max-steps "$GRPO_STEPS" \
        --out "$RUN_DIR/grpo_diou"
else
    echo "Skipping completed DIoU-Shaped GRPO: $RUN_DIR/grpo_diou/train_receipt.json"
fi

echo "=== [5/6] Evaluating all 5 Controlled Ablation Arms on Held-Out Test Split (n=300) ==="
python3 -u scripts/eval_rsvg_bench.py run \
    --arm 1_zero_shot --backend hf --model "$MODEL_DIR" \
    --data "$DATA_DIR/rsvg_test.json" --out "$RUN_DIR/eval/1_zero_shot.json"

python3 -u scripts/eval_rsvg_bench.py run \
    --arm 2_sft_lora --backend hf --model "$MODEL_DIR" --adapter "$RUN_DIR/sft_lora" \
    --data "$DATA_DIR/rsvg_test.json" --out "$RUN_DIR/eval/2_sft_lora.json"

python3 -u scripts/eval_rsvg_bench.py run \
    --arm 3_grpo_vanilla_iou --backend hf --model "$MODEL_DIR" --adapter "$RUN_DIR/grpo_vanilla_iou" \
    --data "$DATA_DIR/rsvg_test.json" --out "$RUN_DIR/eval/3_grpo_vanilla_iou.json"

python3 -u scripts/eval_rsvg_bench.py run \
    --arm 4_grpo_diou --backend hf --model "$MODEL_DIR" --adapter "$RUN_DIR/grpo_diou" \
    --data "$DATA_DIR/rsvg_test.json" --out "$RUN_DIR/eval/4_grpo_diou.json"

python3 -u scripts/eval_rsvg_bench.py run \
    --arm 5_grpo_diou_zoom --backend hf --model "$MODEL_DIR" --adapter "$RUN_DIR/grpo_diou" \
    --zoom --data "$DATA_DIR/rsvg_test.json" --out "$RUN_DIR/eval/5_grpo_diou_zoom.json"

python3 -u scripts/eval_rsvg_bench.py compare \
    --dir "$RUN_DIR/eval" --out "$RUN_DIR/eval/rsvg_comparison.json"

echo "=== [6/6] Packaging Results Archive & Backing Up Adapters ==="
python3 -u scripts/summarize_optirft_results.py \
    --data-manifest "$DATA_DIR/manifest.json" \
    --run-dir "$RUN_DIR" \
    --zip-out "$WORK_ROOT/optirft-results.zip" \
    --md-out "$RUN_DIR/OPTIRFT_RESULTS.md"

tar -czf "$WORK_ROOT/optirft-3b-adapters.tar.gz" -C "$RUN_DIR" sft_lora grpo_vanilla_iou grpo_diou
ls -lh "$WORK_ROOT/optirft-results.zip" "$WORK_ROOT/optirft-3b-adapters.tar.gz"
echo "=== ALL_OPTIRFT_DONE ==="

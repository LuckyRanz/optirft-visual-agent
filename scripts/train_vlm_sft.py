"""Multimodal LoRA SFT Trainer for `Qwen2.5-VL-3B-Instruct` on Leak-Free RSVG Splits.

Trains Arm 2 (`LoRA SFT`) on the exact same `rsvg_train.json` prompts & images as
`Visual-GRPO`, using locked `min_pixels` / `max_pixels` (`rsvg_protocol.py`) and
recording peak VRAM, runtime, loss, and data SHA-256 into `train_receipt.json`.

Usage on AutoDL (single 24GB RTX 4090 / 4090D):
    python scripts/train_vlm_sft.py \
        --model /root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct \
        --data /root/autodl-tmp/optirft_data/rsvg_train.json \
        --val /root/autodl-tmp/optirft_data/rsvg_val.json \
        --out /root/autodl-tmp/optirft_runs/sft_lora
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from rsvg_protocol import DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS


def _build_mm_messages(record: Dict[str, Any], include_answer: bool = True) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": record["prompt_messages"][0]["content"]}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": record["image_path"]},
                {"type": "text", "text": record["prompt_messages"][1]["content"]},
            ],
        },
    ]
    if include_answer:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": record["sft_response"]}]})
    return msgs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--data", type=Path, required=True, help="Path to rsvg_train.json")
    parser.add_argument("--val", type=Path, default=None, help="Optional rsvg_val.json")
    parser.add_argument("--out", type=Path, required=True, help="Output LoRA adapter directory")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    train_rows = json.loads(args.data.read_text(encoding="utf-8"))
    data_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()

    processor = AutoProcessor.from_pretrained(
        str(args.model),
        min_pixels=DEFAULT_MIN_PIXELS,
        max_pixels=DEFAULT_MAX_PIXELS,
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, peft_cfg)
    model.enable_input_require_grads()

    class RSVGDataset(torch.utils.data.Dataset):
        def __init__(self, rows: List[Dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            return self.rows[idx]

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        full_texts = [
            processor.apply_chat_template(_build_mm_messages(r, include_answer=True), tokenize=False, add_generation_prompt=False)
            for r in batch
        ]
        prompt_texts = [
            processor.apply_chat_template(_build_mm_messages(r, include_answer=False), tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        images = [Image.open(r["image_path"]).convert("RGB") for r in batch]
        inputs = processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        prompt_inputs = processor(text=prompt_texts, images=images, padding=True, return_tensors="pt")

        labels = inputs["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        for i in range(len(batch)):
            prompt_len = int((prompt_inputs["input_ids"][i] != pad_id).sum().item())
            # Mask system + image tokens + user prompt so loss is computed strictly on <think> + <answer>!
            non_pad_indices = (inputs["input_ids"][i] != pad_id).nonzero(as_tuple=True)[0]
            if len(non_pad_indices) >= prompt_len:
                cutoff = int(non_pad_indices[prompt_len - 1].item()) + 1
                labels[i, :cutoff] = -100
            labels[i, inputs["input_ids"][i] == pad_id] = -100
        inputs["labels"] = labels
        return inputs

    args.out.mkdir(parents=True, exist_ok=True)
    t_args = TrainingArguments(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch" if args.max_steps <= 0 else "no",
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=RSVGDataset(train_rows),
        data_collator=collate_fn,
    )
    train_res = trainer.train()
    runtime_s = time.monotonic() - t0
    peak_gib = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0

    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    receipt = {
        "stage": "vlm_sft_lora",
        "base_model": str(args.model),
        "train_samples": len(train_rows),
        "train_data_sha256": data_sha,
        "lora_r": args.lora_r,
        "epochs": args.epochs,
        "global_step": trainer.state.global_step,
        "train_loss": float(train_res.training_loss),
        "runtime_sec": round(runtime_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
    }
    (args.out / "train_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

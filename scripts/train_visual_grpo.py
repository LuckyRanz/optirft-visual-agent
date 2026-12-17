"""Single-GPU Visual-GRPO (`Visual-RFT` Upgraded) Trainer for `Qwen2.5-VL-3B-Instruct`.

Supports controlled ablation on a single 24GB RTX 4090 / 4090D between:
  - `--reward-mode vanilla_iou` : Upstream `Visual-RFT` truncated `IoU > 0.5` reward
  - `--reward-mode diou_shaped` : Our dominance-preserving continuous `DIoU + Scale + Label` reward

Memory-bounded single-GPU online RLVR loop (`G=4` rollouts per image prompt):
  - Samples `G` completions under `torch.no_grad()` (`temperature=0.85`),
  - Scores each rollout deterministically via `rewards_diou.py` (projecting `Qwen2.5-VL`
    28-px `smart_resize` pixel `bbox_2d` back to original image space),
  - Computes intra-group normalized advantages `A_i = (r_i - mean) / (std + eps)`,
  - Skips dead-zone groups (`max(|A_i|) == 0`, logging dead-zone rate to prove empirically
    how often `vanilla_iou` suffers vanishing gradients vs `diou_shaped`!),
  - Accumulates per-rollout token-level policy gradient + KL anchor (`beta=0.02` against
    frozen base/reference adapter disabled via `model.disable_adapter()`) one sequence at
    a time so 4 high-res multimodal sequences NEVER OOM a 24GB GPU!

Usage on AutoDL (RTX 4090 / 4090D):
    python scripts/train_visual_grpo.py \
        --model /root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct \
        --data /root/autodl-tmp/optirft_data/rsvg_train.json \
        --reward-mode diou_shaped \
        --out /root/autodl-tmp/optirft_runs/grpo_diou
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rewards_diou import (
    compute_grpo_group_advantages,
    diou_shaped_accuracy_reward,
    vanilla_visual_rft_iou_reward,
    visual_format_reward,
)
from rsvg_protocol import DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS


def _score_group(
    texts: List[str],
    row: Dict[str, Any],
    reward_mode: str,
) -> Tuple[List[float], List[float], List[float]]:
    n = len(texts)
    gt_boxes = [row["bbox_orig"]] * n
    ws = [int(row["width"])] * n
    hs = [int(row["height"])] * n
    cats = [str(row.get("category") or "")] * n

    fmt_r = visual_format_reward(texts)
    if reward_mode == "vanilla_iou":
        loc_r = vanilla_visual_rft_iou_reward(texts, gt_boxes, ws, hs)
    else:
        loc_r = diou_shaped_accuracy_reward(texts, gt_boxes, ws, hs, category=cats)
    tot_r = [round(a + b, 6) for a, b in zip(loc_r, fmt_r)]
    return tot_r, loc_r, fmt_r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--init-adapter", type=Path, default=None, help="Optional SFT LoRA warm-start directory")
    parser.add_argument("--data", type=Path, required=True, help="Path to rsvg_train.json")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for Visual-GRPO adapter")
    parser.add_argument("--reward-mode", choices=("vanilla_iou", "diou_shaped"), default="diou_shaped")
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.70)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--std-floor", type=float, default=0.03)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=120, help="Number of prompt groups to optimize")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

    set_seed(args.seed)
    rng = random.Random(args.seed)

    rows = json.loads(args.data.read_text(encoding="utf-8"))
    data_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    rng.shuffle(rows)

    processor = AutoProcessor.from_pretrained(
        str(args.model),
        min_pixels=DEFAULT_MIN_PIXELS,
        max_pixels=DEFAULT_MAX_PIXELS,
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    # Dual-Adapter Reference Policy Design:
    # When warm-starting from `--init-adapter` (`sft_lora`), keep `"default"` trainable AND load a
    # frozen `"sft_ref"` copy (+35 MB VRAM) so KL regularization anchors strictly to the SFT policy
    # (rather than pulling back toward Zero-Shot!), while saving `"default"` at the end still outputs
    # a single unified LoRA adapter (`Delta_SFT + Delta_RL`) compatible with `eval_rsvg_bench.py`!
    has_sft_ref = False
    if args.init_adapter and (args.init_adapter / "adapter_config.json").is_file():
        print(f"[Visual-GRPO] Warm-starting from SFT adapter + loading frozen sft_ref: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.init_adapter), adapter_name="default", is_trainable=True)
        model.load_adapter(str(args.init_adapter), adapter_name="sft_ref", is_trainable=False)
        model.set_adapter("default")
        has_sft_ref = True
    else:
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
    model.gradient_checkpointing_enable()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    total_steps = min(args.max_steps, len(rows)) if args.max_steps > 0 else len(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    history_log: List[Dict[str, Any]] = []
    dead_zone_groups = 0
    small_dead_zone_groups = 0
    small_total_groups = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    optimizer.zero_grad()

    for step_idx in range(total_steps):
        row = rows[step_idx % len(rows)]
        is_small = row.get("scale_bucket") == "small"
        if is_small:
            small_total_groups += 1

        pil_img = Image.open(row["image_path"]).convert("RGB")
        prompt_msgs = [
            {"role": "system", "content": [{"type": "text", "text": row["prompt_messages"][0]["content"]}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": row["image_path"]},
                    {"type": "text", "text": row["prompt_messages"][1]["content"]},
                ],
            },
        ]
        prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_inputs = processor(text=[prompt_text], images=[pil_img], return_tensors="pt").to(device)
        prompt_len = prompt_inputs["input_ids"].shape[1]

        # 1. Sample G rollouts online
        model.eval()
        model.config.use_cache = True
        completions_ids: List[torch.Tensor] = []
        completions_txt: List[str] = []
        with torch.no_grad():
            for _ in range(args.num_generations):
                gen_out = model.generate(
                    **prompt_inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.92,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
                new_tokens = gen_out[0, prompt_len:]
                completions_ids.append(gen_out[0].detach())
                completions_txt.append(processor.tokenizer.decode(new_tokens, skip_special_tokens=True))

        # 2. Score deterministic verifiable visual rewards & compute GRPO advantages
        tot_r, loc_r, fmt_r = _score_group(completions_txt, row, args.reward_mode)
        eff_std_floor = args.std_floor if args.reward_mode == "diou_shaped" else 0.0
        advantages = compute_grpo_group_advantages(tot_r, std_floor=eff_std_floor)

        if all(abs(a) < 1e-6 for a in advantages):
            dead_zone_groups += 1
            if is_small:
                small_dead_zone_groups += 1
            rec_entry = {
                "step": step_idx + 1,
                "scale": row.get("scale_bucket"),
                "reward_mean": round(sum(tot_r) / len(tot_r), 4),
                "loc_mean": round(sum(loc_r) / len(loc_r), 4),
                "dead_zone": True,
            }
            history_log.append(rec_entry)
            if (step_idx + 1) % 10 == 0 or step_idx == 0:
                dz_pct = 100.0 * dead_zone_groups / (step_idx + 1)
                print(
                    f"[{args.reward_mode} {step_idx + 1}/{total_steps}] "
                    f"reward={rec_entry['reward_mean']:.4f} | loc={rec_entry['loc_mean']:.4f} | "
                    f"dead_zone={dz_pct:.1f}% (skipped zero-grad group)",
                    flush=True,
                )
            continue

        # 3. Memory-bounded per-rollout policy gradient + reference KL anchor
        model.train()
        model.config.use_cache = False
        step_loss_val = 0.0
        vision_kwargs = {k: v for k, v in prompt_inputs.items() if k not in ("input_ids", "attention_mask")}

        for seq_ids, adv in zip(completions_ids, advantages):
            if abs(adv) < 1e-6 or seq_ids.shape[0] <= prompt_len:
                continue
            full_ids = seq_ids.unsqueeze(0)
            attn_mask = torch.ones_like(full_ids, device=device)

            with torch.no_grad():
                if has_sft_ref:
                    model.set_adapter("sft_ref")
                    ref_logits = model(input_ids=full_ids, attention_mask=attn_mask, **vision_kwargs).logits
                    model.set_adapter("default")
                else:
                    with model.disable_adapter():
                        ref_logits = model(input_ids=full_ids, attention_mask=attn_mask, **vision_kwargs).logits
                ref_slice = ref_logits[0, prompt_len - 1 : -1, :]
                target_tokens = full_ids[0, prompt_len:]
                ref_logps = F.log_softmax(ref_slice, dim=-1).gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)

            pol_logits = model(input_ids=full_ids, attention_mask=attn_mask, **vision_kwargs).logits
            pol_slice = pol_logits[0, prompt_len - 1 : -1, :]
            pol_logps = F.log_softmax(pol_slice, dim=-1).gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)

            # Schulman non-negative KL estimator: exp(ref - pol) - (ref - pol) - 1
            log_diff = ref_logps - pol_logps
            per_tok_kl = torch.exp(log_diff.clamp(max=10.0)) - log_diff - 1.0
            per_tok_loss = -(adv * pol_logps - args.kl_beta * per_tok_kl)
            seq_loss = per_tok_loss.mean() / (args.num_generations * args.grad_accum)
            seq_loss.backward()
            step_loss_val += float(seq_loss.detach().item())

        if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == total_steps:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad()

        rec_entry = {
            "step": step_idx + 1,
            "scale": row.get("scale_bucket"),
            "reward_mean": round(sum(tot_r) / len(tot_r), 4),
            "loc_mean": round(sum(loc_r) / len(loc_r), 4),
            "loss": round(step_loss_val, 5),
            "dead_zone": False,
        }
        history_log.append(rec_entry)
        if (step_idx + 1) % 10 == 0 or step_idx == 0:
            dz_pct = 100.0 * dead_zone_groups / (step_idx + 1)
            print(
                f"[{args.reward_mode} {step_idx + 1}/{total_steps}] "
                f"reward={rec_entry['reward_mean']:.4f} | loc={rec_entry['loc_mean']:.4f} | "
                f"dead_zone={dz_pct:.1f}%",
                flush=True,
            )

    runtime_s = time.monotonic() - t0
    peak_gib = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    if has_sft_ref:
        model.set_adapter("default")
        model.delete_adapter("sft_ref")
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)

    receipt = {
        "stage": "visual_grpo",
        "reward_mode": args.reward_mode,
        "base_model": str(args.model),
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "train_data_sha256": data_sha,
        "num_generations": args.num_generations,
        "steps_completed": total_steps,
        "dead_zone_groups": dead_zone_groups,
        "dead_zone_rate_pct": round(100.0 * dead_zone_groups / max(1, total_steps), 2),
        "small_target_dead_zone_rate_pct": round(100.0 * small_dead_zone_groups / max(1, small_total_groups), 2),
        "runtime_sec": round(runtime_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
    }
    (args.out / "train_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "grpo_history.json").write_text(json.dumps(history_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

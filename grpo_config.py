"""
GRPO training configuration.

Key production fixes applied:
  - paged_adamw_8bit: prevents OOM from full-precision optimizer states in QLoRA
  - warmup_ratio=0.1: stabilises early GRPO steps before value estimates settle
  - num_generations=8: minimum for stable GRPO advantage estimates (was 4)
  - max_completion_length=512: prevents mid-JSON truncation (was 128)
  - metric_for_best_model="eval_reward": matches what GRPOTrainer actually logs
  - Auto-detects bf16 vs fp16 so the config is portable across GPU generations
  - per_device_train_batch_size == num_generations: TRL >= 0.14 requires the
    global batch to be divisible by num_generations (batch 1 with 8 generations
    raises at init). One micro-batch = one prompt's full group of 8.
"""

import torch
from trl import GRPOConfig


def setup_grpo_config(max_steps: int = 300) -> GRPOConfig:
    print("Initializing GRPO Configuration...")

    # bf16 on Ampere+ (A100, H100, RTX 30/40xx); fp16 on Volta/Turing (V100, T4)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype_label = "bfloat16" if use_bf16 else ("float16" if use_fp16 else "float32")
    print(f"  Compute dtype: {dtype_label}")

    eval_interval = max(5, max_steps // 20)

    return GRPOConfig(
        output_dir="./qwen-taubench-rlvr",
        # ── Optimisation ──────────────────────────────────────────────────────
        learning_rate=1e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        optim="paged_adamw_8bit",   # bitsandbytes paged memory; avoids OOM in QLoRA
        # ── Training schedule ─────────────────────────────────────────────────
        max_steps=max_steps,
        per_device_train_batch_size=8,   # must be a multiple of num_generations
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        # ── GRPO-specific ─────────────────────────────────────────────────────
        num_generations=8,           # min 8 for stable advantage estimates
        max_completion_length=512,   # headroom for multi-tool JSON arrays
        beta=0.04,                   # KL penalty coefficient
        max_prompt_length=1024,
        log_completions=True,        # W&B table of sampled completions: eyeball for reward hacking
        # ── Precision ─────────────────────────────────────────────────────────
        bf16=use_bf16,
        fp16=use_fp16,
        # ── Evaluation & checkpointing ────────────────────────────────────────
        eval_strategy="steps",
        eval_steps=eval_interval,
        save_strategy="steps",
        save_steps=eval_interval,
        load_best_model_at_end=True,
        metric_for_best_model="eval_reward",  # metric GRPOTrainer actually emits
        greater_is_better=True,
        save_total_limit=3,
        # ── Logging ───────────────────────────────────────────────────────────
        logging_steps=2,
        report_to="wandb",
    )

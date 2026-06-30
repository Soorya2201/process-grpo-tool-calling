# RLVR Pipeline

Fine-tunes **Qwen2.5-7B-Instruct** on the τ-Bench customer support benchmark using
**GRPO** (Group Relative Policy Optimization) via HuggingFace TRL.
The model learns to output structured JSON tool-call sequences instead of
conversational prose, evaluated against three complementary benchmarks.

---

## Requirements

- Python 3.10+
- CUDA-capable GPU with at least **16 GB VRAM** (24 GB recommended for V100/A100)
- CUDA 11.8+

> `bitsandbytes` requires a CUDA-enabled GPU. CPU-only machines are not supported.

---

## Install

```bash
pip install -r requirements.txt
wandb login          # required for experiment tracking
```

---

## Run

```bash
# Interactive mode selection
python main.py

# Non-interactive (recommended for reproducibility)
python main.py --mode 3 --num_samples 500 --max_steps 300

# Full training run
python main.py --mode 3 --num_samples 1000 --max_steps 500 --pass_k 10
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--mode` | interactive | `1`=Real Only, `2`=Synthetic Only, `3`=Both |
| `--num_samples` | 500 | Total training samples |
| `--max_steps` | 300 | GRPO optimizer steps |
| `--seed` | 42 | Global random seed |
| `--pass_k` | 5 | k for τ-Bench pass^k metric |

---

## Project Structure

```
.
├── main.py            # Entry point — orchestrates all stages
├── model_setup.py     # Qwen2.5-7B in 4-bit NF4 QLoRA + MODEL_ID constant
├── dataset_prep.py    # tau2-bench loading + synthetic task generation
├── reward_func.py     # Four GRPO reward functions
├── grpo_config.py     # Training hyperparameters
├── trainer.py         # GRPOTrainer wrapper
├── evaluation.py      # A/B evaluation: base model vs. fine-tuned model
├── benchmark_eval.py  # Benchmark suite: τ-Bench pass^k, OOD, Context-Bench
└── requirements.txt   # Pinned dependencies
```

---

## Pipeline Stages

| Stage | Description |
|---|---|
| 1 | Load Qwen2.5-7B-Instruct (4-bit NF4, LoRA rank 16) |
| 2 | Prepare dataset (real τ-bench traces + synthetic retail tasks) |
| 3 | GRPO training with four reward axes |
| 4 | Save adapter → **free all training GPU memory** |
| 5 | A/B evaluation: base vs. fine-tuned JSON formatting accuracy |
| 6 | Benchmark suite (τ-Bench pass^k + OOD + Context-Bench) |

---

## Reward Functions

| Function | What it measures | Range |
|---|---|---|
| `format_reward_func` | Valid JSON array with `name` + `arguments` keys | −1.0 to +1.0 |
| `correctness_reward_func` | Correct tool names (F1-style recall − hallucination penalty) | −0.5 to +1.0 |
| `argument_fidelity_reward_func` | Correct argument values (field-level key/value match) | −0.5 to +1.0 |
| `trajectory_order_reward_func` | Correct invocation order (LCS ratio) | 0.0 to +1.0 |

GRPOTrainer averages all four signals per completion.

---

## Benchmark Evaluation Suite

Three evaluations run automatically after training:

### 1. τ-Bench pass^k (retail domain)
Runs k independent rollouts per prompt. A prompt *passes pass^k* only when
all k runs produce the correct tool-call sequence.
- **pass^k** — fraction of prompts correct on ALL k runs (reliability)
- **pass@1** — fraction of prompts correct on at least 1 run (capability ceiling)
- **mean consistency** — average per-prompt success rate

### 2. Out-of-Domain Robustness (airline + telecom)
Tests whether GRPO induced generalizable JSON tool-calling behaviour or
memorised retail tool names. The model sees airline / telecom system prompts
it was never trained on. Measures valid JSON rate, name-field rate, args-field rate.

### 3. Context-Bench Multi-Turn
Each scenario presents a 2-turn conversation where a prior assistant turn
already called `get_order_status` on a specific order ID. The user then
requests a follow-up (refund / exchange). Measures:
- **tool recall** — did the model call the right follow-up tool?
- **context arg accuracy** — did it carry the correct `order_id` from the prior turn?

---

## Key Hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| Base Model | Qwen/Qwen2.5-7B-Instruct | |
| Quantization | 4-bit NF4 (BitsAndBytes) | |
| LoRA Rank | 16 | alpha=32, dropout=0.05 |
| Optimizer | paged_adamw_8bit | Prevents OOM from full-precision optimizer states |
| Learning Rate | 1e-5 | Cosine schedule, 10% warmup |
| Training Steps | 300 (CLI) | |
| Batch Size | 1 + 8 grad accumulation steps | |
| GRPO Generations | 8 | Minimum for stable advantage estimates |
| Max Completion Tokens | 512 | Headroom for multi-tool JSON |
| KL Beta | 0.04 | |
| Precision | auto (bf16 on Ampere+, fp16 on Volta) | |
| Logging | Weights & Biases | |

---

## Output

Fine-tuned LoRA adapter saved to `./qwen-taubench-rlvr/`.

Example benchmark output:
```
══════════════════════════════════════════════════════════════
  BENCHMARK RESULTS
══════════════════════════════════════════════════════════════

  1. τ-Bench (10 retail prompts, k=5)
     pass^5            72.0%  ← all 5 runs correct
     pass@1            94.0%  ← at least 1 run correct
     mean consistency  83.0%  ← avg success rate / prompt

  2. Out-of-Domain Robustness
     [airline ]  valid JSON  80%  |  has name  75%  |  has args  65%
     [telecom ]  valid JSON  85%  |  has name  80%  |  has args  70%
     [combined]  OOD score   77.5%

  3. Context-Bench Multi-Turn (5 scenarios)
     tool recall          80.0%  ← correct follow-up tool
     context arg acc      60.0%  ← correct order_id from prior turn
     context score        70.0%  ← combined
══════════════════════════════════════════════════════════════
```

---

## Scaling Guide

| Hardware | Recommended changes |
|---|---|
| **A100 80 GB** | Remove quantization, use bf16 full precision, increase `num_generations=16`, `per_device_train_batch_size=4` |
| **A100 40 GB / H100** | Current config (QLoRA NF4) is tuned for this tier |
| **V100 16 GB** | Keep QLoRA; reduce `gradient_accumulation_steps=4`, use `fp16=True` |
| **70B model** | `lora_r=64`, `learning_rate=5e-6`, `num_generations=8`, multi-GPU with DeepSpeed ZeRO-3 |

---

## Author

Soorya Narayanan V

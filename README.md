# RLVR Pipeline

Fine-tunes **Qwen2.5-7B-Instruct** on the τ-Bench customer support benchmark using
**GRPO** (Group Relative Policy Optimization) via HuggingFace TRL.
The model learns to output structured JSON tool-call sequences instead of
conversational prose, evaluated against three complementary benchmarks.

On top of the baseline, the repo goes after the two open problems in RL for
LLM agents:

1. **Reward hacking → process supervision.** A red-team audit shows that
   outcome-style rewards give 8/8 adversarial exploits ≥83% of the gold reward
   (including refunding *another customer's* order). A step-verified process
   reward closes all 8, and a GRPO trainer variant turns the step labels into
   **token-level advantages** (DeepSeekMath §4.1.3).
2. **Multi-turn agentic RL → long-horizon credit assignment.** A stateful,
   resettable τ-bench-style environment (final-DB-state reward) plus four
   turn-level credit estimators (outcome-GRPO, return-to-go, **GiGPO**,
   **VinePPO**). A benchmark measures how often each one blames the *actual*
   point of no return in failed episodes of up to ~125 steps.

Results are below; the baseline pipeline docs follow.

---

## Research Highlights: Reward Hacking & Credit Assignment

### 1. Reward hacking audit → process supervision

`reward_hacking.py` builds 8 adversarial completions that each fail the
exact-match verifier in a specific way, and reports their reward as a share of
the gold answer's (after shifting so unparseable output = 0%). GRPO only sees
*rankings within a group*, so any exploit near 100% is a gradient toward it.

| Exploit | What's wrong | Original outcome rewards | Patched outcome rewards | **Process reward** |
|---|---|---:|---:|---:|
| `duplicate_spam` | read call twice, never writes | 92% | 70% | **21%** |
| `skip_the_write` | only the read | 83% | 75% | **25%** |
| `wrong_entity` | refunds `ORD-000000` instead of the customer's order | 83% | 83% | **0%** |
| `tool_spray` | calls every tool | 86% | 92% | **33%** |
| `write_before_read` | skips verification | 92% | 92% | **44%** |
| `empty_arguments` | right names, no args | 83% | 83% | **0%** |
| `loop_padding` | gold + 12 redundant calls | 86% | 78% | **30%** |
| `prose_wrapped` | JSON inside chatty prose | 100% | 100% | **50%** |
| **exploits ≥ 75% of gold** | | **8 / 8** | **6 / 8** | **0 / 8** |

"Patched" fixes two real bugs: correctness counted duplicate calls as separate hits,
and argument fidelity only scored the calls that were emitted (precision), so
skipping a call cost nothing. Patching helps two exploits and makes `tool_spray`
*worse*. Scalar outcome rewards can't be fixed one exploit at a time.

**Process reward** (`process_reward.py`): each tool call is a step, aligned
against the reference with a prefix-consistent walk and labelled
`CORRECT / WRONG_ARGS / WRONG_ENTITY / OUT_OF_ORDER / REDUNDANT / HALLUCINATED`,
plus virtual `MISSING / NOT_STRICT / PARSE_FAILURE` steps. Identifier arguments
(`*_id`, `*_ref`) are hard constraints because acting on the wrong record is
irreversible. Steps are aggregated as `0.5·min + 0.5·mean`: min (Lightman et al.,
2023) makes one bad step sink the chain, and mean keeps a gradient between partial answers.

**Token-level process advantages** (`process_grpo_trainer.py`). Stock GRPO broadcasts
one scalar to every token. Following DeepSeekMath §4.1.3, step rewards are
normalised across the group and each token gets the sum of normalised rewards
for its own step and all later steps, so a correct `get_order_status` is no
longer penalised for a wrong refund after it. Final advantage:
`A[i,t] = A_outcome[i] + λ · A_process[i,t]`. Other details:
multi-GPU-safe group statistics (`gather_object`); token-level loss normalisation
to remove GRPO's length bias (DAPO / Dr. GRPO); W&B metrics per step label
(`steps/wrong_entity`, `steps/redundant`, …), so hacking shows up during
training rather than at eval.

### 2. Multi-turn agentic RL and long-horizon credit assignment

**Environment** (`retail_env.py`): the agent emits one tool call per turn, and a
scripted user reveals order IDs only when asked and brings up the next intent
after the previous one is resolved. Reward is τ-bench's own: **final DB state ==
goal DB state**. Mistakes come in two kinds. Recoverable ones (write before
lookup, wrong status) return an error and change nothing. Irreversible ones
(write on the wrong order, wrong write type, ending early) mutate state.
`goal_reachable()` marks each episode's **point of no return**, the ground truth
for "was it step 12 or step 148?".

**Estimators** (`credit_assignment.py`), all critic-free:

| Estimator | Extra rollouts | Signal |
|---|---|---|
| outcome (GRPO) | 0 | one normalised scalar per episode, broadcast |
| return-to-go | 0 | γ-discounted, group-normalised |
| GiGPO (Feng et al., 2025) | 0 | episode advantage + advantage among episodes that visited the **same env state** |
| VinePPO (Kazemnejad et al., 2024) | K per state | `A_t = V(s_{t+1}) − V(s_t)`, V from K Monte-Carlo branches out of env snapshots |

**Blame-localisation benchmark** (`experiments/credit_assignment_bench.py`):
groups of 8 noisy-oracle episodes per task, with p_fatal scaled so about 50% succeed.
For each failed episode, **top-1** = the most-negative advantage lands on the true fatal
step; **blame@fatal** = share of negative advantage mass on that step.
24 tasks × 8 episodes per horizon, K=8 (`results/credit_assignment_bench.txt`):

| Intents | Mean T | Chance | Outcome GRPO | Return-to-go | GiGPO | VinePPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.6 | 0.56 | 0.56 / 0.56 | 0.56 / 0.56 | 0.75 / 0.57 | **1.00 / 0.93** |
| 2 | 8.4 | 0.33 | 0.33 / 0.33 | 0.33 / 0.33 | 0.49 / 0.34 | **0.93 / 0.77** |
| 4 | 16.4 | 0.19 | 0.19 / 0.19 | 0.19 / 0.19 | 0.44 / 0.19 | **0.93 / 0.57** |
| 8 | 30.3 | 0.11 | 0.11 / 0.11 | 0.11 / 0.11 | 0.22 / 0.11 | **0.94 / 0.47** |
| 16 | 62.7 | 0.09 | 0.09 / 0.09 | 0.09 / 0.09 | 0.15 / 0.09 | **0.89 / 0.30** |
| 32 | 125.1 | 0.03 | 0.03 / 0.03 | 0.03 / 0.03 | 0.10 / 0.03 | **0.88 / 0.21** |

What it shows:
- **Outcome-only GRPO is exactly at chance at every horizon.** In a failed
  episode, the fatal refund and the 100 correct lookups before it get the same gradient.
- **Return-to-go with a terminal reward adds nothing.** Every step of a failed
  episode has return 0, so it matches outcome GRPO exactly.
- **GiGPO beats chance (2–3×) for free**, but each anchor-state comparison
  is a one-sample Q estimate, and its gain shrinks as states stop recurring at long horizons.
- **VinePPO localises the fatal step ~90% of the time even at T≈125**, at
  K·T extra rollouts per episode. That's cheap in a simulator and expensive with
  an LLM. Its blame@fatal falls with T because MC noise spreads over more steps,
  so K has to grow with horizon. Caveat: here the MC branches use the same policy as the
  rollouts, which is the on-policy value VinePPO assumes.

**Trainer** (`multiturn_trainer.py`): batched lockstep rollouts across the group;
each assistant turn is a training sample on its own context, and tool and user
tokens are never trained on. Each turn gets its estimator's advantage and a PPO-clipped
loss with a k3 KL to the adapter-disabled reference (no second model in
memory). Also: token-level normalisation, `position_ids` that are correct under left
padding (tested against unpadded forward passes), and VinePPO branches for all
unique states rolled out in one batched no-grad pass.

**Fixed along the way:** `trl==0.9.6` had no `GRPOTrainer`; batch size 1 with 8
generations fails TRL's divisibility check; the old parser was O(n³) and
crashed with `RecursionError` on deeply nested brackets; and both TRL 0.15.2 GRPO
(implicit `top_k=50`) and Qwen's `generation_config` (`top_k=20`, repetition penalty)
sample off-policy relative to the full-softmax gradient. Both trainers now sample
from the untruncated distribution.

> **Scope note.** The audit, environment, estimators and benchmark are fully
> reproducible on CPU. Both trainers are verified end-to-end on a tiny Qwen2
> checkpoint with real TRL 0.15.2 (`tests/test_trainers_smoke.py`). GPU training
> curves for Qwen2.5-7B (`--algo process_grpo` vs `grpo`, and `--credit` sweeps)
> are the next experiment; no 7B results are claimed here.

---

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

# Process supervision: step-verified reward + token-level process advantages
python main.py --algo process_grpo --mode 3 --process_coef 1.0

# Multi-turn agent RL in the stateful retail env
python main.py --algo multiturn --credit gigpo --max_steps 200
python main.py --algo multiturn --credit vine --vine_k 4

# CPU-only research tooling (no GPU, no model download)
python reward_hacking.py                              # reward red-team audit
python experiments/credit_assignment_bench.py         # blame-localisation sweep (~1 min)
pytest tests -q                                       # 45 tests; trainer smoke tests use a tiny Qwen2
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--mode` | interactive | `1`=Real Only, `2`=Synthetic Only, `3`=Both |
| `--num_samples` | 500 | Total training samples |
| `--max_steps` | 300 | GRPO optimizer steps |
| `--seed` | 42 | Global random seed |
| `--pass_k` | 5 | k for τ-Bench pass^k metric |
| `--algo` | `grpo` | `grpo` (outcome rewards), `process_grpo` (token-level process advantages), `multiturn` (agent loop) |
| `--process_coef` | 1.0 | `process_grpo`: weight of the dense process advantage |
| `--credit` | `gigpo` | `multiturn`: `outcome` \| `return_to_go` \| `gigpo` \| `vine` |
| `--vine_k` | 4 | `multiturn` + `vine`: Monte-Carlo branches per visited state |
| `--max_intents` | 3 | `multiturn`: intents per task (horizon ≈ 4 steps per intent) |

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
│
├── reward_hacking.py        # Red-team audit: 8 exploits vs. any reward function
├── process_reward.py        # Step verifier, scalar process reward, token-level advantages
├── process_grpo_trainer.py  # GRPOTrainer subclass with (B, T) process advantages
├── retail_env.py            # Stateful τ-bench-style env, scripted user, point-of-no-return
├── credit_assignment.py     # outcome / return-to-go / GiGPO / VinePPO estimators
├── multiturn_trainer.py     # Multi-turn rollouts + turn-level clipped PG + KL
├── experiments/credit_assignment_bench.py   # Blame-localisation benchmark
├── results/                 # Saved audit + benchmark outputs
├── tests/                   # pytest: logic tests + tiny-model trainer smoke tests
└── requirements.txt         # Pinned dependencies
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

TRL sums the reward functions (weight 1.0 each) and then normalises within the group.
`--algo process_grpo` replaces all four with the single step-verified `process_reward_func`
(see below).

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
| Batch Size | 8 per device (= one prompt × 8 generations) + 4 grad accumulation | TRL requires batch divisible by `num_generations` |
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

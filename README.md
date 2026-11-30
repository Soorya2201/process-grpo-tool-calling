# Tau-bench RLVR: GRPO fine-tuning Qwen2.5-7B for structured tool calls

**Reinforcement learning from verifiable rewards (RLVR) that teaches Qwen2.5-7B-Instruct to answer customer-support requests with the correct sequence of JSON tool calls instead of conversational prose. It runs on a single GPU with 4-bit QLoRA and GRPO, and goes after the two open problems in RL for LLM agents: reward hacking and long-horizon credit assignment.**

![License](https://img.shields.io/badge/license-MIT-yellow.svg)

## Highlights

- **Reward hacking, measured and closed.** A red-team audit (`reward_hacking.py`) shows outcome-style rewards give **8/8 adversarial exploits ≥ 83% of the gold reward**, including refunding *another customer's* order. A step-verified process reward closes **all 8**.
- **Process supervision in GRPO.** `ProcessGRPOTrainer` replaces GRPO's single per-completion advantage with **token-level step advantages** (DeepSeekMath §4.1.3), so a correct lookup is no longer blamed for the wrong refund after it.
- **Multi-turn agentic RL.** A stateful, resettable τ-bench-style environment where reward is final-DB-state == goal, plus a multi-turn trainer with turn-level credit assignment (outcome-GRPO, return-to-go, **GiGPO**, **VinePPO**).
- **"Was the fatal mistake at step 12 or step 148?" answered with data.** On episodes up to ~125 steps, outcome-only GRPO localises the failing step **at chance (3%)**; VinePPO localises it **88%** of the time.
- **Verified, not just written.** 45 tests, including end-to-end runs of both trainers on a tiny Qwen2 checkpoint with real TRL 0.15.2.

## Research: reward hacking and long-horizon credit assignment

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

## Why RLVR for tool calling

[tau2-bench](https://github.com/sierra-research/tau2-bench) measures whether an LLM can act as a support agent: read a request and emit the right tool calls (`get_order_status`, `refund_order`, `exchange_item`). Instruction-tuned models chat well but are unreliable at strict, structured output. They wrap JSON in prose, invent fields, or pick a plausible tool instead of the correct one. All of those failures can be **checked by a program**, so the reward can be computed exactly, with no human preference labels.

## Baseline reward design (`reward_func.py`)

| Reward | Checks | Range |
|---|---|---|
| `format_reward_func` | Output parses as JSON tool calls; every call has `name` (+0.5) and `arguments` (+1.0) | -1.0 to 1.0 |
| `correctness_reward_func` | Multiset recall of ground-truth tool names, minus a penalty for hallucinated tools | -0.5 to 1.0 |
| `argument_fidelity_reward_func` | Field-level exact match of each *reference* call's arguments (recall) | -0.5 to 1.0 |
| `trajectory_order_reward_func` | Longest-common-subsequence ratio between predicted and expected call order | 0.0 to 1.0 |

TRL sums the four rewards (weight 1.0 each) and normalises within each group. The audit above shows why `--algo process_grpo` replaces them with the single step-verified `process_reward_func`.

## Pipeline

```
python main.py --mode 3 [--algo grpo|process_grpo]
  1. Load Qwen2.5-7B-Instruct in 4-bit NF4, attach LoRA adapters        model_setup.py
  2. Build tasks (real / synthetic / 50-50), 80/20 train/val split       dataset_prep.py
  3. GRPO: 8 generations per prompt, scored by the rewards                trainer.py, grpo_config.py
     (process_grpo: + token-level process advantages)                    process_grpo_trainer.py
  4. A/B evaluation: base vs. fine-tuned on held-out prompts              evaluation.py
  5. Benchmarks: tau-bench pass^k, out-of-domain, multi-turn context      benchmark_eval.py

python main.py --algo multiturn --credit gigpo|vine|outcome|return_to_go
  agent loop in retail_env.py, turn-level advantages, clipped PG + KL    multiturn_trainer.py
```

## Hyperparameters (`grpo_config.py`)

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen2.5-7B-Instruct |
| Quantization | 4-bit NF4 (bitsandbytes), bf16 compute |
| LoRA | r = 16, α = 32, q/k/v/o + gate/up/down projections |
| Optimizer / LR | paged AdamW 8-bit, 1e-5, cosine schedule, 10% warmup |
| Steps | 300 (CLI `--max_steps`) |
| Batch | 8 per device (= one prompt × 8 generations) × 4 gradient accumulation |
| GRPO generations | 8 per prompt, max 512 completion tokens |
| KL β | 0.04 |

## Results

```
=== Evaluation Results ===
Base Model JSON Formatting Accuracy: 40.0%
Finetuned Model JSON Formatting Accuracy: 80.0%
```

**Scope of this result:** the A/B check runs on **5 held-out prompts**, so 40% → 80% is 2/5 → 4/5 valid JSON tool calls after a 75-step run on 40 training tasks. It measures *format* compliance, not tool-choice correctness. It shows that the reward signal moves the model in the right direction; it is not a benchmark score.

**Next steps:** 7B runs comparing `--algo grpo` vs `process_grpo` and sweeping `--credit` in the multi-turn env; evaluate on the full tau2-bench test split; run multiple seeds.

## Run it

GPU training needs Python 3.10+ and a CUDA GPU with 16 GB+ VRAM (24 GB recommended). The audit, environment, credit-assignment benchmark and tests run on CPU.

```bash
pip install -r requirements.txt

# GPU training
python main.py --mode 3                                   # baseline GRPO (1 = real, 2 = synthetic, 3 = 50/50)
python main.py --algo process_grpo --mode 3               # process supervision
python main.py --algo multiturn --credit gigpo            # multi-turn agent RL
python main.py --algo multiturn --credit vine --vine_k 4

# CPU research tooling (no GPU, no model download)
python reward_hacking.py                                  # reward red-team audit
python experiments/credit_assignment_bench.py             # blame-localisation sweep (~1 min)
pytest tests -q                                           # 45 tests
```

## Repository layout

```
main.py                    entry point: --algo grpo | process_grpo | multiturn
model_setup.py             4-bit NF4 Qwen2.5-7B + LoRA
dataset_prep.py            tau2 trace formatting + synthetic task generator
reward_func.py             four baseline verifiable reward functions
grpo_config.py             GRPO hyperparameters
trainer.py                 GRPOTrainer wrapper with early stopping
evaluation.py              base vs. fine-tuned A/B evaluation
benchmark_eval.py          tau-bench pass^k, out-of-domain, multi-turn context

reward_hacking.py          red-team audit: 8 exploits vs. any reward function
process_reward.py          step verifier, scalar process reward, token-level advantages
process_grpo_trainer.py    GRPOTrainer subclass with (B, T) process advantages
retail_env.py              stateful tau-bench-style env, scripted user, point of no return
credit_assignment.py       outcome / return-to-go / GiGPO / VinePPO estimators
multiturn_trainer.py       multi-turn rollouts + turn-level clipped PG + KL
experiments/               credit-assignment blame-localisation benchmark
results/                   saved audit and benchmark outputs
tests/                     logic tests + tiny-Qwen2 trainer smoke tests
```

## License

MIT — see [LICENSE](LICENSE).

Soorya Narayanan · [GitHub](https://github.com/Soorya2201) · [LinkedIn](https://www.linkedin.com/in/soorya-venkat)

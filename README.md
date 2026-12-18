# Process-GRPO for tool calling: step-verified rewards with token-level credit

**RL from verifiable rewards (RLVR) for LLM tool use, built around one question: if a verifier
can tell *which* tool call in a completion was wrong, does giving that signal to the tokens of that
call beat the standard all-or-nothing reward?** On the Berkeley Function Calling Leaderboard (BFCL v4,
official checker), it does. Against the binary-reward GRPO recipe of Nemotron-Tool-N1, with the
same data, model, sampler and budget, Process-GRPO scores **+5.2 points AST** (95% CI +1.1 to +9.0)
and wins on every seed.

![CI](https://github.com/Soorya2201/process-grpo-tool-calling/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-yellow.svg)

## Headline result

Qwen2.5-1.5B-Instruct + LoRA, 500 GRPO steps on ToolACE, 3 seeds per arm, evaluated on all
3,625 BFCL v4 single-turn entries with the official `bfcl-eval` checker (mean ± std over seeds):

| Arm | Non-Live AST | Live AST | AST mean | Irrelevance | ToolACE held-out |
|---|---:|---:|---:|---:|---:|
| Base model (no RL) | 67.2 | 57.9 | 62.6 | 67.5 | 43.8 |
| GRPO, binary reward (Tool-N1 recipe) | 66.0 ± 9.6 | 53.9 ± 10.7 | 59.9 ± 10.1 | **86.0** ± 4.5 | 51.9 ± 3.5 |
| GRPO, process reward (scalar) | 68.3 ± 8.9 | 56.6 ± 7.3 | 62.4 ± 8.0 | 83.2 ± 8.3 | 54.7 ± 0.5 |
| **Process-GRPO** (process reward + token-level advantages) | **70.7** ± 7.4 | **59.6** ± 6.1 | **65.2** ± 6.7 | 84.0 ± 5.3 | **55.0** ± 1.4 |

![BFCL results](results/bfcl/bfcl_headline.png)

Differences in AST mean (points). The 95% CI and P(diff ≤ 0) come from a hierarchical bootstrap
that resamples both training seeds (paired by seed) and BFCL entries within each category:

| Comparison | Δ AST mean | 95% CI | P(Δ ≤ 0) | Δ per seed (s0, s1, s2) |
|---|---:|---|---:|---|
| Process-GRPO − binary GRPO (Tool-N1) | **+5.2** | [+1.1, +9.0] | 0.004 | +9.1, +0.9, +5.7 |
| Process-GRPO − scalar process reward | **+2.7** | [+0.5, +4.8] | 0.011 | +3.9, +4.0, +0.3 |
| Scalar process reward − binary GRPO | +2.5 | [−2.9, +6.1] | 0.20 | +5.2, −3.1, +5.4 |
| Process-GRPO − base model | +2.6 | [−4.6, +7.7] | 0.24 | −5.1, +5.8, +7.1 |
| Binary GRPO − base model | −2.6 | [−13.6, +4.9] | 0.71 | −14.1, +4.8, +1.4 |

Full per-category table, all metrics and the per-seed values: [`results/bfcl/table.md`](results/bfcl/table.md),
[`results/bfcl/summary.json`](results/bfcl/summary.json).

**What this does and does not show**

- **Supported:** with everything else held fixed, step-level credit beats the binary reward, and
  the token-level advantages are what make the difference. The same process reward given as one
  scalar per completion is not significantly better than binary.
- **Not supported:** that RL on ToolACE improves call accuracy over the untrained model. Neither RL
  arm beats the base model significantly on AST. What RL reliably improves is **irrelevance
  detection** (declining when no tool applies): +10 to +14 points for every arm.
- **Seed 0 is bad for every arm.** The seed fixes the data order shared by all arms, and on seed 0
  all three drift toward declining to call tools (irrelevance up, AST down). Binary GRPO drifts the
  most (−14 AST); Process-GRPO the least (−5). Three seeds is a small sample, and the intervals are wide.
- Scale: a 1.5B model, 500 steps (2,000 training prompts), one benchmark family. 7B runs and
  multi-turn BFCL categories are the next experiments.

## The method

**Step verifier** (`src/tau_rlvr/process_reward.py`). Each emitted tool call is one step. It is
matched against the reference calls (as a set for BFCL-style tasks, in order for sequential tasks)
and labelled `CORRECT / WRONG_ARGS / WRONG_ENTITY / OUT_OF_ORDER / REDUNDANT / HALLUCINATED`, with
virtual `MISSING / NOT_STRICT / PARSE_FAILURE` steps for what is absent or malformed. An empty
reference means "no tool applies", and any call is then `HALLUCINATED`. The process reward is
`0.5·min + 0.5·mean` of the step scores: the min term (Lightman et al., 2023) lets one bad step sink
the chain, and the mean term keeps a gradient between partially correct answers.

**Token-level process advantages** (`src/tau_rlvr/process_grpo_trainer.py`). Stock GRPO gives one
advantage to every token of a completion. Following DeepSeekMath §4.1.3, `ProcessGRPOTrainer`
normalises step scores across the group and gives each token the sum of normalised scores of its
own step and all later steps:

`A[i,t] = A_outcome[i] + λ · A_process[i,t]`

A correct first call in a completion whose second call is wrong is therefore pushed up, not down.

**Baseline.** The binary reward of Nemotron-Tool-N1 (Zhang et al., 2025): 1 if the output is
well-formed and the calls match the reference as a set, else 0. Tool-N1's `<think>` format
requirement is dropped so all arms share one output format.

**Controlled comparison.** All arms use the same trainer class, untruncated sampler
(`top_k=0, top_p=1`, so rollouts match the full-softmax gradient), token-level loss, k3 KL
(β = 0.04), data order and hyperparameters. Only the reward and the advantage differ.

| Setting | Value |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct, bf16, LoRA r=32, α=64 on all projections |
| Training data | ToolACE (10,437 single-turn tasks: 9,082 call, 1,355 no-call); 500 held out |
| Prompt format | BFCL's own Qwen FC handler, so train and eval prompts match |
| GRPO | 8 generations per prompt, 4 prompts per step, 500 steps, max 256 new tokens |
| Optimiser | AdamW, lr 1e-5, constant with 3% warmup, grad clip 1.0 |
| Compute | one A40 / A100 per run, 2–3.5 h training + ~30 min evaluation |

## Engineering: what broke and the guards against it

The first full sweep (9 training runs) produced nothing usable, and diagnosing it shaped the tooling:

| Symptom | Root cause | Fix and regression test |
|---|---|---|
| ~530 s per step; runs hit the 7 h limit at step 45/300 | With gradient checkpointing in train mode, HF disables the KV cache, so every sampled token re-encoded the 1.7k-token prompt | Sample in eval mode; `test_sampling_uses_kv_cache_with_gradient_checkpointing` |
| 15 GB allocation → CUDA OOM | TRL 0.15.2 passes `logits_to_keep`, which transformers 4.48 silently ignores, so the model built vocab-sized logits for every prompt token | Version-aware kwarg; `test_per_token_logps_only_materialise_completion_logits` |
| `reward_std = 0`, `grad_norm = 0` on every step | Train-mode generation produced unparseable rollouts, so every group scored the same and GRPO's update was exactly zero | Fixed by eval-mode sampling; `test_update_is_nonzero_when_group_rewards_differ` |

Each test fails on the old code and passes on the new. To keep a broken setup from burning
GPU-hours again, sweeps are now **gated**: `carc/run.sh sweep` first submits a preflight job
(`carc/jobs/preflight.sh`), which does the following:

- runs the test suite;
- prints sampled vs greedy rollouts with verifier labels (`scripts/inspect_rollouts.py`);
- trains short pilots of both trainer paths;
- has `scripts/preflight.py` fail the job if a pilot has no reward spread or gradient, mostly
  unparseable samples, or a projected runtime over 85% of the time limit.

The sweep array is submitted with `--dependency=afterok` on that job. The preflight for the reported
sweep measured 24–28 s per step, reward spread and non-zero gradients on 100% of steps, and 6%
parse failures.

Other fixes along the way:
- Reentrant gradient checkpointing dropped the LoRA graph.
- VinePPO Monte-Carlo seeds used Python's per-process salted `hash()`, so benchmark numbers changed
  between runs.
- TRL's implicit `top_k=50` sampled off-policy.
- The original significance test pooled seeds and ignored run-to-run variance.

## Further experiments (CPU, fully reproducible)

### Reward-hacking audit

`scripts/audit_rewards.py` scores 8 adversarial completions, each wrong in a specific way, as a share
of the gold answer's reward. GRPO only sees rankings within a group, so an exploit scoring close to
gold is a gradient toward it.

| Exploit | What's wrong | Summed outcome rewards | **Process reward** |
|---|---|---:|---:|
| `duplicate_spam` | read call twice, never writes | 70% | **21%** |
| `skip_the_write` | only the read | 75% | **25%** |
| `wrong_entity` | refunds another customer's order | 83% | **0%** |
| `tool_spray` | calls every tool | 92% | **33%** |
| `write_before_read` | skips verification | 92% | **44%** |
| `empty_arguments` | right names, no arguments | 83% | **0%** |
| `loop_padding` | gold + 12 redundant calls | 78% | **30%** |
| `prose_wrapped` | JSON inside chatty prose | 100% | **50%** |
| **exploits ≥ 75% of gold** | | **6 / 8** | **0 / 8** |

### Long-horizon credit assignment

`src/tau_rlvr/retail_env.py` is a stateful, τ-bench-style retail environment. A scripted user reveals
order IDs when asked, and reward is *final DB state == goal state*. Irreversible mistakes
(a write on the wrong order, ending early) are marked as the episode's **point of no return**, which
gives a ground truth for "was the fatal mistake at step 12 or step 148?".
`scripts/credit_assignment_bench.py` measures how often each critic-free estimator puts its most
negative advantage on that step (top-1), and the share of negative advantage mass placed there
(blame@fatal). Setup: 24 tasks × 8 episodes per horizon, VinePPO K = 8.

| Intents | Mean T | Chance | Outcome GRPO | Return-to-go | GiGPO | VinePPO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.6 | 0.56 | 0.56 / 0.56 | 0.56 / 0.56 | 0.75 / 0.57 | **1.00 / 0.93** |
| 4 | 16.4 | 0.19 | 0.19 / 0.19 | 0.19 / 0.19 | 0.44 / 0.19 | **0.92 / 0.62** |
| 16 | 62.7 | 0.09 | 0.09 / 0.09 | 0.09 / 0.09 | 0.15 / 0.09 | **0.87 / 0.30** |
| 32 | 125.1 | 0.03 | 0.03 / 0.03 | 0.03 / 0.03 | 0.10 / 0.03 | **0.80 / 0.19** |

What the table shows:
- Outcome-only GRPO and return-to-go are exactly at chance at every horizon: in a failed episode,
  the fatal write and the correct steps before it get the same signal.
- GiGPO's same-state comparison helps without extra rollouts, but less as states stop recurring.
- VinePPO still finds the fatal step 80% of the time at T ≈ 125, at K·T extra rollouts per episode.
  Its blame@fatal falls with horizon, so K must grow with T.

Full table: [`results/credit_assignment_bench.txt`](results/credit_assignment_bench.txt). The
multi-turn trainer that uses these estimators (`src/tau_rlvr/multiturn_trainer.py`) is tested
end-to-end on a tiny model; no multi-turn GPU results are claimed.

## Reproduce

```bash
pip install -e ".[train,dev]"          # CPU is enough for everything below except training
pip install -e ".[bench]"              # official BFCL checker (bfcl-eval)

pytest -q                              # 78 tests, incl. end-to-end GRPO on a tiny Qwen2 (CPU, ~30 s)
python scripts/audit_rewards.py        # reward-hacking audit
python scripts/credit_assignment_bench.py

# One arm on a GPU: train, then evaluate on ToolACE held-out and all of BFCL
python scripts/train.py --config configs/bfcl_qwen1.5b.yaml --algo process_grpo --seed 0
python scripts/inspect_rollouts.py --config configs/bfcl_qwen1.5b.yaml   # what the policy samples
python scripts/report.py --runs runs --prefix bfcl-qwen1.5b --out results/bfcl
```

On a Slurm cluster (scripts written for USC CARC, adaptable to others):

```bash
carc/run.sh connect                    # one shared SSH session (one 2FA prompt)
carc/run.sh setup                      # conda env, models and datasets on scratch
carc/run.sh sweep carc/sweeps/bfcl.txt # preflight gate, then base + 3 arms x 3 seeds as an array
carc/run.sh status && carc/run.sh pull
```

Each run writes `runs/<name>-<arm>-s<seed>/`:
- `config.json`: commit, GPU and Slurm job ID;
- `log_history.json`: per-step reward, step labels, KL and gradient norm;
- `metrics.json`;
- `eval_records.jsonl`: every model output and the checker's verdict;
- the LoRA adapter.

## Layout

```
src/tau_rlvr/
  process_reward.py        step verifier, process / binary rewards, token-level advantages
  process_grpo_trainer.py  GRPOTrainer subclass: (B, T) advantages, step-label metrics
  toolace.py, bfcl.py      ToolACE training data; BFCL v4 generation + official checker
  evaluate.py              held-out scoring and pass^k
  rewards.py, reward_hacking.py           summed outcome rewards and the exploit audit
  retail_env.py, credit_assignment.py     multi-turn env and credit-assignment estimators
  multiturn_trainer.py, credit_bench.py   multi-turn GRPO and the blame-localisation benchmark
  data.py, model.py        synthetic retail tasks; model / LoRA loading
scripts/                   train, report, preflight, inspect_rollouts, audit, benchmark
configs/                   experiment configs (bfcl_qwen1.5b.yaml is the headline run)
carc/                      Slurm jobs, sweep files, environment setup
results/                   committed outputs: BFCL table, figures, stats, audit, benchmark
tests/                     78 tests: verifier, rewards, env, estimators, trainers, gate, stats, configs
```

## License

MIT, see [LICENSE](LICENSE).

Soorya Narayanan · [GitHub](https://github.com/Soorya2201) · [LinkedIn](https://www.linkedin.com/in/soorya-venkat)

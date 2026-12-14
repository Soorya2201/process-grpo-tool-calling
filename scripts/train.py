"""Train a tool-calling policy with GRPO, then evaluate it.

    python scripts/train.py --config configs/bfcl_qwen1.5b.yaml --algo process_grpo --seed 0

Tasks (`task` in the config):
  toolace : train on ToolACE, evaluate on held-out ToolACE and on BFCL (official checker).
  retail  : synthetic retail tasks (data.py), evaluate on test_iid / test_heldout.

Arms (`--algo`):
  base           : no training; evaluates the starting model.
  binary_grpo    : all-or-nothing reward of Nemotron-Tool-N1 (toolace) -- the SOTA recipe baseline.
  outcome_grpo   : four summed outcome rewards (format + correctness + args + order; retail).
  process_scalar : step-verified process reward, one scalar per completion.
  process_grpo   : process reward + token-level process advantages (ProcessGRPOTrainer).

Every arm uses the same trainer class, sampler (untruncated softmax) and token-level
loss, so only the reward and the advantage differ. Outputs go to
<output_root>/<name>-<algo>-s<seed>/: config.json, log_history.json, metrics.json,
eval records and the LoRA adapter.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import torch
import yaml
from transformers import set_seed
from trl import GRPOConfig

from tau_rlvr.model import load_model_and_tokenizer, pick_device
from tau_rlvr.process_grpo_trainer import ProcessGRPOTrainer
from tau_rlvr.process_reward import binary_reward_func, process_reward_func, unordered_process_reward_func
from tau_rlvr.rewards import (
    argument_fidelity_reward_func,
    correctness_reward_func,
    format_reward_func,
    trajectory_order_reward_func,
)

OUTCOME_REWARDS = [format_reward_func, correctness_reward_func, argument_fidelity_reward_func,
                   trajectory_order_reward_func]


def arms(task: str):
    """algo -> (reward functions, process_coef, trainer verifier kwargs)."""
    if task == "toolace":
        v = {"ordered": False, "require_tags": True}
        return {"binary_grpo": ([binary_reward_func], 0.0, v),
                "process_scalar": ([unordered_process_reward_func], 0.0, v),
                "process_grpo": ([unordered_process_reward_func], 1.0, v)}
    v = {"ordered": True, "require_tags": False}
    return {"outcome_grpo": (OUTCOME_REWARDS, 0.0, v),
            "process_scalar": ([process_reward_func], 0.0, v),
            "process_grpo": ([process_reward_func], 1.0, v)}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def run_grpo(cfg, seed, model, tok, train_ds, out: Path, device: str):
    """Train with GRPO; returns (trained model, seconds). Saves log_history and the adapter."""
    reward_funcs, process_coef, verify_kwargs = arms(cfg["task"])[cfg["algo"]]
    t = cfg["train"]
    args = GRPOConfig(
        output_dir=str(out / "checkpoints"),
        seed=seed,
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t.get("lr_scheduler_type", "constant_with_warmup"),
        warmup_ratio=t.get("warmup_ratio", 0.05),
        max_steps=t["max_steps"],
        per_device_train_batch_size=t["prompts_per_step"] * t["num_generations"],
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 1),
        num_generations=t["num_generations"],
        temperature=t.get("temperature", 1.0),
        max_prompt_length=t.get("max_prompt_length", 512),
        max_completion_length=t["max_completion_length"],
        beta=t["beta"],
        max_grad_norm=t.get("max_grad_norm", 1.0),
        gradient_checkpointing=t.get("gradient_checkpointing", False),
        # Non-reentrant checkpointing works with frozen base weights + LoRA; the reentrant
        # default drops the graph ("element 0 of tensors does not require grad").
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="no",
        report_to=t.get("report_to", "none"),
        bf16=device == "cuda",
        use_cpu=device == "cpu",
    )
    if t.get("gradient_checkpointing"):
        model.enable_input_require_grads()
    trainer = ProcessGRPOTrainer(model=model, processing_class=tok, reward_funcs=reward_funcs, args=args,
                                 train_dataset=train_ds, process_coef=process_coef, **verify_kwargs)
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    trainer.model.save_pretrained(out / "adapter")
    return trainer.model, secs


def build_data(cfg, tok):
    """Returns (train dataset, evaluate(policy, out_dir) -> metrics dict)."""
    d, e, t = cfg["data"], cfg["eval"], cfg["train"]
    if cfg["task"] == "toolace":
        from tau_rlvr.bfcl import ALL_CATEGORIES, evaluate_bfcl
        from tau_rlvr.evaluate import generate_from_prompts, score_completion, summarize
        from tau_rlvr.toolace import load_toolace, render_prompt, split_tasks, to_prompt_dataset

        train_tasks, held = split_tasks(load_toolace(), n_eval=e["n_heldout"], seed=d["data_seed"])
        train_ds = to_prompt_dataset(train_tasks, tok, max_prompt_tokens=t["max_prompt_length"])
        if d.get("n_train"):
            train_ds = train_ds.shuffle(seed=d["data_seed"]).select(range(min(d["n_train"], len(train_ds))))

        def evaluate_fn(policy, out: Path):
            prompts = [render_prompt(x["functions"], [{"role": "user", "content": x["question"]}]) for x in held]
            texts = generate_from_prompts(policy, tok, prompts, e["max_new_tokens"], e["batch_size"])
            recs = []
            for x, text in zip(held, texts):
                r = score_completion(text, x["ground_truth_tools"], ordered=False, require_tags=True)
                r.update(kind=x["kind"], n_calls=len(x["ground_truth_tools"]), completion=text)
                recs.append(r)
            metrics = {"toolace_heldout": summarize(recs)}
            for kind in ("call", "no_call"):
                sub = [r for r in recs if r["kind"] == kind]
                metrics["toolace_heldout"][f"task_success@{kind}"] = sum(r["exact"] for r in sub) / max(len(sub), 1)
            bf = evaluate_bfcl(policy, tok, e.get("bfcl_categories", ALL_CATEGORIES), limit=e.get("bfcl_limit"),
                               max_new_tokens=e["max_new_tokens"], batch_size=e["batch_size"])
            metrics["bfcl"] = bf["summary"]
            with open(out / "eval_records.jsonl", "w") as f:
                for r in recs:
                    f.write(json.dumps({"split": "toolace_heldout", **r}) + "\n")
                for cat, rows in bf["per_category"].items():
                    for r in rows:
                        f.write(json.dumps({"split": f"bfcl/{cat}", **r}) + "\n")
            return metrics
        return train_ds, evaluate_fn

    from tau_rlvr.data import make_split, to_prompt_dataset
    from tau_rlvr.evaluate import evaluate

    train_ds = to_prompt_dataset(make_split("train", d["n_train"], seed=d["data_seed"]), tok)

    def evaluate_fn(policy, out: Path):
        metrics = {}
        with open(out / "eval_records.jsonl", "w") as f:
            for split in ("test_iid", "test_heldout"):
                tasks = make_split(split, e["n_test"], seed=d["data_seed"])
                res = evaluate(policy, tok, tasks, max_new_tokens=t["max_completion_length"],
                               batch_size=e.get("batch_size", 16), pass_k=e.get("pass_k", 0),
                               pass_k_tasks=e.get("pass_k_tasks"))
                metrics[split] = res["metrics"]
                for r in res["records"]:
                    f.write(json.dumps({"split": split, **r}) + "\n")
        return metrics
    return train_ds, evaluate_fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algo", default=None, help="override the config's algo (see module docstring)")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--bfcl_limit", type=int, default=None, help="cap entries per BFCL category (smoke runs)")
    ap.add_argument("--output_root", default="runs")
    ap.add_argument("--no_eval", action="store_true", help="train only (preflight pilots)")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg.setdefault("task", "retail")
    cfg["algo"] = a.algo or cfg["algo"]
    if cfg["algo"] != "base" and cfg["algo"] not in arms(cfg["task"]):
        raise SystemExit(f"algo {cfg['algo']!r} not available for task {cfg['task']!r}: {list(arms(cfg['task']))}")
    if a.max_steps is not None:
        cfg["train"]["max_steps"] = a.max_steps
    if a.bfcl_limit:
        cfg["eval"]["bfcl_limit"] = a.bfcl_limit
    run_name = f"{cfg['name']}-{cfg['algo']}-s{a.seed}"
    out = Path(a.output_root) / run_name
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)

    device = pick_device()
    meta = {"run": run_name, "seed": a.seed, "commit": os.environ.get("GIT_COMMIT") or git_commit(),
            "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__,
            "platform": platform.platform(), **cfg}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)

    model, tok = load_model_and_tokenizer(cfg["model_id"], **cfg.get("lora", {}), device=device,
                                          quantize=cfg.get("quantize"))
    train_ds, evaluate_fn = build_data(cfg, tok)
    print(f"train prompts: {len(train_ds)}", flush=True)

    metrics = {"train_seconds": 0.0}
    policy = model
    if cfg["algo"] != "base":
        policy, metrics["train_seconds"] = run_grpo(cfg, a.seed, model, tok, train_ds, out, device)
    if getattr(policy.config, "use_cache", None) is False:
        policy.config.use_cache = True   # gradient checkpointing turns the KV cache off
    if a.no_eval:
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"done: {metrics['train_seconds'] / 60:.1f} min training (no eval) -> {out}")
        return
    t0 = time.time()
    metrics.update(evaluate_fn(policy, out))
    metrics["eval_seconds"] = time.time() - t0
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"done: {metrics['train_seconds'] / 60:.1f} min training, {metrics['eval_seconds'] / 60:.1f} min eval -> {out}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()

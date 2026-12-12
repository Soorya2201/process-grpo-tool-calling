"""Train a tool-calling policy with GRPO and evaluate it on the held-out splits.

    python scripts/train.py --config configs/qwen0.5b_process_grpo.yaml --seed 0

Arms (set by `algo` in the config):
  outcome_grpo  : the four outcome rewards (format + correctness + args + order), summed.
  process_scalar: the step-verified process reward as a single scalar per completion.
  process_grpo  : the process reward plus token-level process advantages
                  (ProcessGRPOTrainer with process_coef > 0).

All three arms use the same trainer class, sampler (untruncated softmax) and
token-level loss, so the only differences are the reward and the advantage.
Writes to <output_root>/<run_name>/: config.json, log_history.json, metrics.json,
eval_records.jsonl and the LoRA adapter.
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

from tau_rlvr.data import make_split, to_prompt_dataset
from tau_rlvr.evaluate import evaluate
from tau_rlvr.model import load_model_and_tokenizer, pick_device
from tau_rlvr.process_grpo_trainer import ProcessGRPOTrainer
from tau_rlvr.process_reward import process_reward_func
from tau_rlvr.rewards import (
    argument_fidelity_reward_func,
    correctness_reward_func,
    format_reward_func,
    trajectory_order_reward_func,
)

OUTCOME_REWARDS = [format_reward_func, correctness_reward_func, argument_fidelity_reward_func,
                   trajectory_order_reward_func]
ALGOS = {
    "outcome_grpo": (OUTCOME_REWARDS, 0.0),
    "process_scalar": ([process_reward_func], 0.0),
    "process_grpo": ([process_reward_func], 1.0),
}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algo", choices=list(ALGOS), default=None, help="override the config's algo")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--output_root", default="runs")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg["algo"] = a.algo or cfg["algo"]
    if a.max_steps:
        cfg["train"]["max_steps"] = a.max_steps
    run_name = f"{cfg['name']}-{cfg['algo']}-s{a.seed}"
    out = Path(a.output_root) / run_name
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)

    device = pick_device()
    meta = {"run": run_name, "seed": a.seed, "commit": git_commit(), "device": device,
            "torch": torch.__version__, "platform": platform.platform(), **cfg}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    model, tok = load_model_and_tokenizer(cfg["model_id"], **cfg.get("lora", {}), device=device)
    d = cfg["data"]
    train_ds = to_prompt_dataset(make_split("train", d["n_train"], seed=d["data_seed"]), tok)

    reward_funcs, process_coef = ALGOS[cfg["algo"]]
    t = cfg["train"]
    args = GRPOConfig(
        output_dir=str(out / "checkpoints"),
        seed=a.seed,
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
        logging_steps=1,
        save_strategy="no",
        report_to=t.get("report_to", "none"),
        bf16=device == "cuda",
        use_cpu=device == "cpu",
    )
    trainer = ProcessGRPOTrainer(model=model, processing_class=tok, reward_funcs=reward_funcs, args=args,
                                 train_dataset=train_ds, process_coef=process_coef)
    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    trainer.model.save_pretrained(out / "adapter")

    e = cfg["eval"]
    metrics = {"train_seconds": train_secs}
    with open(out / "eval_records.jsonl", "w") as f:
        for split in ("test_iid", "test_heldout"):
            tasks = make_split(split, e["n_test"], seed=d["data_seed"])
            res = evaluate(trainer.model, tok, tasks, max_new_tokens=t["max_completion_length"],
                           batch_size=e.get("batch_size", 16), pass_k=e.get("pass_k", 0),
                           pass_k_tasks=e.get("pass_k_tasks"), seed=a.seed)
            metrics[split] = res["metrics"]
            for r in res["records"]:
                f.write(json.dumps({"split": split, **r}) + "\n")
            print(split, json.dumps(res["metrics"], indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done in {train_secs / 60:.1f} min -> {out}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()

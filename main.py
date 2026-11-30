"""
RLVR Training Pipeline — entry point.

Usage
-----
  python main.py                                   # interactive mode selection
  python main.py --mode 3                          # both real + synthetic
  python main.py --mode 2 --num_samples 500 --max_steps 300
  python main.py --mode 1 --num_samples 1000 --max_steps 500 --pass_k 10

  # Process supervision: token-level step advantages (DeepSeekMath §4.1.3)
  python main.py --algo process_grpo --mode 3 --process_coef 1.0

  # Multi-turn agentic RL in the stateful retail env, turn-level credit assignment
  python main.py --algo multiturn --credit gigpo --max_steps 200
  python main.py --algo multiturn --credit vine --vine_k 4

Pipeline stages
---------------
  1  Load model & tokenizer (4-bit NF4 QLoRA)
  2  Prepare dataset (real / synthetic / both)
  3  GRPO training with four reward functions
  4  Save adapter — then immediately free all training GPU memory
  5  A/B evaluation  (base model vs. fine-tuned model)
  6  Comprehensive benchmark suite (τ-Bench pass^k, OOD, Context-Bench)
"""

import gc
import sys
import argparse
from typing import Optional

import torch
from transformers import set_seed

from model_setup import load_model_and_tokenizer
from dataset_prep import prepare_dataset
from process_reward import process_reward_func
from reward_func import (
    format_reward_func,
    correctness_reward_func,
    argument_fidelity_reward_func,
    trajectory_order_reward_func,
)
from grpo_config import setup_grpo_config
from trainer import run_training
from evaluation import rigorous_evaluation, evaluate_model
from benchmark_eval import run_all_benchmarks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RLVR Training Pipeline — Qwen2.5 + GRPO + τ-Bench"
    )
    parser.add_argument(
        "--mode", type=int, choices=[1, 2, 3], default=None,
        help="Dataset mode: 1=Real Only, 2=Synthetic Only, 3=Both (default: interactive)",
    )
    parser.add_argument(
        "--num_samples", type=int, default=500,
        help="Total training samples (default: 500)",
    )
    parser.add_argument(
        "--max_steps", type=int, default=300,
        help="Maximum GRPO training steps (default: 300)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Global random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--pass_k", type=int, default=5,
        help="k for τ-Bench pass^k metric (default: 5)",
    )
    parser.add_argument(
        "--algo", choices=["grpo", "process_grpo", "multiturn"], default="grpo",
        help="grpo: outcome rewards (baseline). process_grpo: step-verified rewards with "
             "token-level process advantages. multiturn: agent loop in retail_env.",
    )
    parser.add_argument("--process_coef", type=float, default=1.0,
                        help="process_grpo: weight of the dense process advantage")
    parser.add_argument("--credit", default="gigpo",
                        choices=["outcome", "return_to_go", "gigpo", "vine"],
                        help="multiturn: turn-level credit assignment estimator")
    parser.add_argument("--vine_k", type=int, default=4,
                        help="multiturn + vine: MC branches per visited state")
    parser.add_argument("--max_intents", type=int, default=3,
                        help="multiturn: max intents per task (horizon ~4 steps per intent)")
    return parser.parse_args()


def resolve_dataset_mode(mode_int: Optional[int]) -> str:
    if mode_int is not None:
        choice = str(mode_int)
    elif sys.stdin.isatty():
        print("\nWhich dataset mode would you like to use for training?")
        print("  1 : Real Data Only   (HuggingFace tau2-bench trace)")
        print("  2 : Synthetic Only   (Generated via rules)")
        print("  3 : Both             (50/50 mix — recommended)")
        choice = input("Enter 1, 2, or 3: ").strip()
    else:
        print("No --mode flag provided and stdin is not a tty. Defaulting to mode 3 (Both).")
        choice = "3"

    return {"1": "real", "2": "synthetic"}.get(choice, "both")


def main() -> None:
    args = parse_args()

    # Global seed — covers Python random, NumPy, and PyTorch
    set_seed(args.seed)
    print(f"Seed: {args.seed}")
    print("Starting RLVR Pipeline...")

    if args.algo == "multiturn":
        run_multiturn(args)
        return

    dataset_mode = resolve_dataset_mode(args.mode)
    print(f"Dataset mode : {dataset_mode}")
    print(f"Samples      : {args.num_samples}")
    print(f"Max steps    : {args.max_steps}")

    # ── Stage 1: Model ────────────────────────────────────────────────────────
    model, tokenizer = load_model_and_tokenizer()

    # ── Stage 2: Dataset ──────────────────────────────────────────────────────
    train_dataset, val_dataset = prepare_dataset(
        tokenizer, num_samples=args.num_samples, mode=dataset_mode
    )

    # ── Stage 3: Train ────────────────────────────────────────────────────────
    training_args = setup_grpo_config(max_steps=args.max_steps)
    if args.algo == "process_grpo":
        # One step-verified reward; the trainer adds dense per-token process advantages.
        from process_grpo_trainer import ProcessGRPOTrainer
        trainer = run_training(
            model, tokenizer, train_dataset, [process_reward_func], training_args,
            eval_dataset=val_dataset, trainer_cls=ProcessGRPOTrainer,
            process_coef=args.process_coef,
        )
    else:
        reward_funcs = [
            format_reward_func,
            correctness_reward_func,
            argument_fidelity_reward_func,
            trajectory_order_reward_func,
        ]
        trainer = run_training(
            model, tokenizer, train_dataset, reward_funcs, training_args,
            eval_dataset=val_dataset,
        )

    # ── Stage 4: Free training memory BEFORE loading eval models ─────────────
    # rigorous_evaluation and benchmark_eval each load their own model copy.
    # Keeping the training model alive here would OOM on any single GPU < 40 GB.
    adapter_path = training_args.output_dir
    del model
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    print("Training memory freed. Starting evaluation stages...")

    # ── Stage 5: A/B evaluation ───────────────────────────────────────────────
    rigorous_evaluation(adapter_path=adapter_path)
    evaluate_model(adapter_path=adapter_path)

    # ── Stage 6: Benchmark suite ──────────────────────────────────────────────
    run_all_benchmarks(adapter_path=adapter_path, k=args.pass_k)

    print("\nPipeline complete.")


def run_multiturn(args: argparse.Namespace) -> None:
    from multiturn_trainer import MultiTurnConfig, MultiTurnGRPOTrainer

    model, tokenizer = load_model_and_tokenizer()
    cfg = MultiTurnConfig(
        num_iterations=args.max_steps, credit=args.credit, vine_k=args.vine_k,
        max_intents=args.max_intents, seed=args.seed, report_to="wandb",
    )
    trainer = MultiTurnGRPOTrainer(model, tokenizer, cfg)
    print("Baseline:", trainer.evaluate())
    trainer.train()
    print("Final:", trainer.evaluate())


if __name__ == "__main__":
    main()

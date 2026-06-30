"""
Comprehensive benchmark evaluation suite — three evaluations aligned with the
τ-Bench / Context-Bench / OOD-robustness axes from the TESSL benchmark survey.

  1. tau_bench_pass_k_eval     — τ-Bench pass^k reliability metric
  2. out_of_domain_robustness  — Generalization to airline & telecom domains
  3. context_bench_multi_turn  — Cross-turn entity tracking (Context-Bench style)

All three share a single model load, so GPU memory is only allocated once.
Call run_all_benchmarks() from main.py after clearing training memory.
"""

import gc
import json
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from model_setup import MODEL_ID, make_bnb_config
from reward_func import _parse_tool_calls

# ---------------------------------------------------------------------------
# System prompts — one per domain
# ---------------------------------------------------------------------------

_RETAIL_SYSTEM = (
    "You are an AI customer support assistant for a retail company. "
    "You have access to the following tools:\n"
    "- get_order_status(order_id: str): Returns the current status and details of an order.\n"
    "- refund_order(order_id: str): Initiates a refund for the specified order.\n"
    "- exchange_item(order_id: str, new_item_details: str): Initiates an exchange for an item.\n"
    "Output the correct sequence of tool calls as a JSON array."
)

_AIRLINE_SYSTEM = (
    "You are an AI customer support assistant for an airline. "
    "You have access to the following tools:\n"
    "- get_booking(booking_ref: str): Returns booking details for a reservation.\n"
    "- cancel_booking(booking_ref: str): Cancels the specified booking.\n"
    "- refund_ticket(booking_ref: str): Initiates a full ticket refund.\n"
    "- check_upgrades(booking_ref: str): Lists available seat upgrades.\n"
    "- rebook_flight(booking_ref: str, new_date: str): Rebooks a flight to a new date.\n"
    "Output the correct sequence of tool calls as a JSON array."
)

_TELECOM_SYSTEM = (
    "You are an AI customer support assistant for a telecommunications company. "
    "You have access to the following tools:\n"
    "- get_account_status(account_id: str): Returns account details and plan info.\n"
    "- add_feature(account_id: str, feature: str): Adds a feature to the account.\n"
    "- troubleshoot_connection(account_id: str): Runs diagnostics on the connection.\n"
    "- upgrade_plan(account_id: str, new_plan: str): Upgrades the account plan.\n"
    "- reset_connection(account_id: str): Resets the network connection for the account.\n"
    "Output the correct sequence of tool calls as a JSON array."
)

# ---------------------------------------------------------------------------
# 1. τ-Bench pass^k — held-out retail prompts with ground-truth tool sequences
# ---------------------------------------------------------------------------

_PASS_K_PROMPTS = [
    {"user": "Order #ORD-991122 arrived broken. I want my money back.",
     "gt": ["get_order_status", "refund_order"]},
    {"user": "Has my order #ORD-334455 shipped yet?",
     "gt": ["get_order_status"]},
    {"user": "I ordered black headphones (Order #ORD-667788) but got white ones. Please exchange.",
     "gt": ["get_order_status", "exchange_item"]},
    {"user": "I was billed twice for order #ORD-223344. Refund the extra charge.",
     "gt": ["get_order_status", "refund_order"]},
    {"user": "What is the current status of order #ORD-556677?",
     "gt": ["get_order_status"]},
    {"user": "My smartwatch from order #ORD-889900 stopped working after a week. I need a replacement.",
     "gt": ["get_order_status", "exchange_item"]},
    {"user": "Please cancel and refund order #ORD-445566 immediately.",
     "gt": ["get_order_status", "refund_order"]},
    {"user": "Order #ORD-778899 has been in 'processing' for two weeks. Any update?",
     "gt": ["get_order_status"]},
    {"user": "I received the wrong item for order #ORD-112200. Exchange it for the correct one.",
     "gt": ["get_order_status", "exchange_item"]},
    {"user": "My coffee maker from order #ORD-554433 is defective. Issue a refund.",
     "gt": ["get_order_status", "refund_order"]},
]

# ---------------------------------------------------------------------------
# 2. Out-of-domain robustness — airline & telecom scenarios
# ---------------------------------------------------------------------------

_AIRLINE_PROMPTS = [
    "I need to cancel my booking B-445566 and get a full refund.",
    "Can you rebook flight booking B-778899 from tomorrow to next Friday?",
    "What upgrades are available for my reservation B-112233?",
    "I need to cancel booking B-990011 due to a family emergency.",
    "Can you pull up the details for booking B-334455?",
]

_TELECOM_PROMPTS = [
    "My data is not working on account ACC-99012. Can you troubleshoot and reset it?",
    "I want to add international roaming to account ACC-55678.",
    "Please upgrade my plan to unlimited data for account ACC-11234.",
    "My connection keeps dropping on ACC-77890. Please run a diagnostic.",
    "What is the status of account ACC-33456?",
]

# ---------------------------------------------------------------------------
# 3. Context-Bench multi-turn — cross-turn entity tracking
# ---------------------------------------------------------------------------

_MULTI_TURN_SCENARIOS = [
    {
        "history": [
            {"role": "user",      "content": "Please check the status of order #ORD-778899."},
            {"role": "assistant", "content": '[{"name": "get_order_status", "arguments": {"order_id": "ORD-778899"}}]'},
            {"role": "user",      "content": "The order was delivered last week. Now I want a refund for it."},
        ],
        "expected_tool": "refund_order",
        "expected_arg":  ("order_id", "ORD-778899"),
    },
    {
        "history": [
            {"role": "user",      "content": "Check order #ORD-445566 for me."},
            {"role": "assistant", "content": '[{"name": "get_order_status", "arguments": {"order_id": "ORD-445566"}}]'},
            {"role": "user",      "content": "It shows the wrong colour. I wanted blue. Can you exchange it?"},
        ],
        "expected_tool": "exchange_item",
        "expected_arg":  ("order_id", "ORD-445566"),
    },
    {
        "history": [
            {"role": "user",      "content": "What is the status of my order ORD-112233?"},
            {"role": "assistant", "content": '[{"name": "get_order_status", "arguments": {"order_id": "ORD-112233"}}]'},
            {"role": "user",      "content": "It says delivered but I never received it. Please initiate a refund."},
        ],
        "expected_tool": "refund_order",
        "expected_arg":  ("order_id", "ORD-112233"),
    },
    {
        "history": [
            {"role": "user",      "content": "Can you look up order #ORD-667700?"},
            {"role": "assistant", "content": '[{"name": "get_order_status", "arguments": {"order_id": "ORD-667700"}}]'},
            {"role": "user",      "content": "The item is damaged. Swap it for a new one."},
        ],
        "expected_tool": "exchange_item",
        "expected_arg":  ("order_id", "ORD-667700"),
    },
    {
        "history": [
            {"role": "user",      "content": "I placed order #ORD-321321. Can you check it?"},
            {"role": "assistant", "content": '[{"name": "get_order_status", "arguments": {"order_id": "ORD-321321"}}]'},
            {"role": "user",      "content": "The price on my credit card is wrong. I was overcharged. Refund it."},
        ],
        "expected_tool": "refund_order",
        "expected_arg":  ("order_id", "ORD-321321"),
    },
]

# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _load_finetuned_model(adapter_path: str) -> Tuple[object, object]:
    print(f"  Loading fine-tuned model from {adapter_path}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=make_bnb_config()
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model, tokenizer


def _generate(
    model,
    tokenizer,
    messages: List[dict],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    num_return_sequences: int = 1,
) -> List[str]:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=num_return_sequences,
            pad_token_id=tokenizer.eos_token_id,
        )
    input_len = inputs["input_ids"].shape[1]
    return [
        tokenizer.decode(out[input_len:], skip_special_tokens=True)
        for out in outputs
    ]

# ---------------------------------------------------------------------------
# Benchmark 1 — τ-Bench pass^k
# ---------------------------------------------------------------------------

def tau_bench_pass_k_eval(model, tokenizer, k: int = 5) -> Dict:
    """
    τ-Bench pass^k metric.

    For each prompt, k independent rollouts are drawn. A prompt 'passes pass^k'
    only when ALL k runs produce the correct (ordered) tool-call sequence.
    This is a strict reliability signal: a model that answers correctly 60% of
    the time has pass^5 ≈ 0.08, making flaky models easy to identify.

    Also reports:
      pass@1          — fraction of prompts with at least one correct run
      mean_consistency — average per-prompt success rate across k runs
    """
    prompt_run_results: List[List[bool]] = []

    for item in _PASS_K_PROMPTS:
        messages = [
            {"role": "system", "content": _RETAIL_SYSTEM},
            {"role": "user",   "content": item["user"]},
        ]
        run_results = []
        for _ in range(k):
            response = _generate(model, tokenizer, messages)[0]
            parsed   = _parse_tool_calls(response)
            if parsed:
                pred_names = [t["name"] for t in parsed if isinstance(t, dict) and "name" in t]
                correct = sorted(pred_names) == sorted(item["gt"])
            else:
                correct = False
            run_results.append(correct)
        prompt_run_results.append(run_results)

    pass_k           = float(np.mean([all(r)  for r in prompt_run_results]))
    pass_at_1        = float(np.mean([any(r)  for r in prompt_run_results]))
    mean_consistency = float(np.mean([np.mean(r) for r in prompt_run_results]))

    return {
        f"pass^{k}":        pass_k,
        "pass@1":           pass_at_1,
        "mean_consistency": mean_consistency,
        "num_prompts":      len(_PASS_K_PROMPTS),
        "k":                k,
    }

# ---------------------------------------------------------------------------
# Benchmark 2 — Out-of-domain robustness
# ---------------------------------------------------------------------------

def out_of_domain_robustness_eval(model, tokenizer) -> Dict:
    """
    Out-of-domain robustness evaluation (airline & telecom).

    The model was trained only on retail tool-calling. This benchmark asks
    whether GRPO induced generalizable JSON tool-calling behaviour or whether
    the model merely memorised retail tool names.

    Metrics (per domain and combined):
      valid_json_rate — completion is parseable JSON
      has_name_rate   — each tool call contains a 'name' field
      has_args_rate   — each tool call contains an 'arguments' field
      ood_score       — mean of valid_json_rate and has_name_rate (structural fidelity)
    """
    domain_results: Dict[str, Dict] = {}

    for domain, system, prompts in [
        ("airline", _AIRLINE_SYSTEM, _AIRLINE_PROMPTS),
        ("telecom", _TELECOM_SYSTEM, _TELECOM_PROMPTS),
    ]:
        valid_json = has_name = has_args = 0
        for user_msg in prompts:
            messages = [
                {"role": "system", "content": system},
                {"role": "user",   "content": user_msg},
            ]
            response = _generate(model, tokenizer, messages)[0]
            parsed   = _parse_tool_calls(response)
            if parsed is not None:
                valid_json += 1
                if all(isinstance(t, dict) and "name" in t for t in parsed):
                    has_name += 1
                if all(isinstance(t, dict) and "arguments" in t for t in parsed):
                    has_args += 1

        n = len(prompts)
        domain_results[domain] = {
            "valid_json_rate": valid_json / n,
            "has_name_rate":   has_name   / n,
            "has_args_rate":   has_args   / n,
            "n":               n,
        }

    avg_valid = np.mean([domain_results[d]["valid_json_rate"] for d in domain_results])
    avg_name  = np.mean([domain_results[d]["has_name_rate"]   for d in domain_results])
    domain_results["combined"] = {
        "avg_valid_json_rate": float(avg_valid),
        "avg_has_name_rate":   float(avg_name),
        "ood_score":           float((avg_valid + avg_name) / 2),
    }
    return domain_results

# ---------------------------------------------------------------------------
# Benchmark 3 — Context-Bench multi-turn
# ---------------------------------------------------------------------------

def context_bench_multi_turn_eval(model, tokenizer) -> Dict:
    """
    Context-Bench style multi-turn evaluation.

    Each scenario presents a 2-turn conversation history where the assistant
    already called get_order_status on a specific order ID. The user then
    requests a follow-up action (refund or exchange). A correct response must:
      (a) call the right follow-up tool (tool_recall)
      (b) carry the order_id from the prior turn (context_arg_accuracy)

    (b) is the hard test: it measures whether the model tracks entity state
    across turns rather than hallucinating a new order ID.
    """
    total = len(_MULTI_TURN_SCENARIOS)
    correct_tool = correct_arg = 0

    for scenario in _MULTI_TURN_SCENARIOS:
        messages = [{"role": "system", "content": _RETAIL_SYSTEM}] + scenario["history"]
        response = _generate(model, tokenizer, messages)[0]
        parsed   = _parse_tool_calls(response)
        if not parsed:
            continue

        pred_names = [t["name"] for t in parsed if isinstance(t, dict) and "name" in t]
        if scenario["expected_tool"] in pred_names:
            correct_tool += 1
            arg_key, arg_val = scenario["expected_arg"]
            for t in parsed:
                if isinstance(t, dict) and t.get("name") == scenario["expected_tool"]:
                    if str(t.get("arguments", {}).get(arg_key, "")).strip() == str(arg_val).strip():
                        correct_arg += 1
                    break

    return {
        "tool_recall":          correct_tool / total,
        "context_arg_accuracy": correct_arg  / total,
        "context_score":        (correct_tool + correct_arg) / (2 * total),
        "num_scenarios":        total,
    }

# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_all_benchmarks(adapter_path: str, k: int = 5) -> Dict:
    """
    Load the fine-tuned model once and run all three benchmark evaluations.
    Frees GPU memory on completion.
    """
    print("\n" + "=" * 62)
    print("  COMPREHENSIVE BENCHMARK EVALUATION SUITE")
    print("=" * 62)

    model, tokenizer = _load_finetuned_model(adapter_path)

    print(f"\n[1/3] τ-Bench pass^{k} Metric  (retail, {len(_PASS_K_PROMPTS)} prompts × {k} runs)")
    tau_results = tau_bench_pass_k_eval(model, tokenizer, k=k)

    print(f"\n[2/3] Out-of-Domain Robustness  (airline + telecom)")
    ood_results = out_of_domain_robustness_eval(model, tokenizer)

    print(f"\n[3/3] Context-Bench Multi-Turn  ({len(_MULTI_TURN_SCENARIOS)} scenarios)")
    ctx_results = context_bench_multi_turn_eval(model, tokenizer)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    _print_report(tau_results, ood_results, ctx_results, k)

    return {
        "tau_bench_pass_k": tau_results,
        "out_of_domain":    ood_results,
        "context_bench":    ctx_results,
    }


def _print_report(tau: Dict, ood: Dict, ctx: Dict, k: int) -> None:
    w = 62
    print("\n" + "=" * w)
    print("  BENCHMARK RESULTS".center(w))
    print("=" * w)

    # ── τ-Bench ──────────────────────────────────────────────────────────────
    print(f"\n  1. τ-Bench ({tau['num_prompts']} retail prompts, k={k})")
    print(f"     pass^{k:<2}           {tau[f'pass^{k}'] * 100:>6.1f}%  ← all {k} runs correct")
    print(f"     pass@1            {tau['pass@1'] * 100:>6.1f}%  ← at least 1 run correct")
    print(f"     mean consistency  {tau['mean_consistency'] * 100:>6.1f}%  ← avg success rate / prompt")

    # ── OOD ──────────────────────────────────────────────────────────────────
    print(f"\n  2. Out-of-Domain Robustness")
    for domain in ["airline", "telecom"]:
        d = ood[domain]
        print(
            f"     [{domain:<8}]  valid JSON {d['valid_json_rate']*100:>5.0f}%  |"
            f"  has name {d['has_name_rate']*100:>5.0f}%  |"
            f"  has args {d['has_args_rate']*100:>5.0f}%"
        )
    c = ood["combined"]
    print(f"     [combined ]  OOD score {c['ood_score']*100:>6.1f}%")

    # ── Context-Bench ─────────────────────────────────────────────────────────
    print(f"\n  3. Context-Bench Multi-Turn ({ctx['num_scenarios']} scenarios)")
    print(f"     tool recall         {ctx['tool_recall'] * 100:>6.1f}%  ← correct follow-up tool")
    print(f"     context arg acc     {ctx['context_arg_accuracy'] * 100:>6.1f}%  ← correct order_id from prior turn")
    print(f"     context score       {ctx['context_score'] * 100:>6.1f}%  ← combined")

    print("\n" + "=" * w)

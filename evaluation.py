"""
A/B evaluation: base model vs. fine-tuned model.

Fixes applied vs. original:
  - Both base and finetuned model loads use identical BnB config (fair comparison)
  - do_sample=True added to base model inference (temperature was silently ignored)
  - model.eval() called before every inference loop (disables dropout)
  - calculate_formatting_score checks JSON arrays ([...]) not single objects ({...}),
    matching the output format the model was trained to produce
  - num_test_samples parameter is now actually used
"""

import re
import json
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from model_setup import MODEL_ID, make_bnb_config


_SYSTEM_MSG = (
    "You are a helpful agent. You have access to the tools: "
    "{'name': 'get_order_status'}, {'name': 'refund_order'}, {'name': 'exchange_item'}. "
    "Output tool calls as a JSON array."
)

_TEST_PROMPTS = [
    "Can you check the status of order #123 and then refund it?",
    "I need to exchange order #456 for a blue one.",
    "Where is my package for order #789?",
    "My item arrived broken, order #321, please refund.",
    "Can I get the status of order #555?",
    "Order #666 was charged twice. Please refund.",
    "I want to return order #777 and get a replacement.",
    "Has order #888 shipped yet?",
    "Exchange order #999 for a larger size.",
    "Refund order #000 immediately.",
]


def _build_prompt(tokenizer, user_msg: str) -> str:
    messages = [
        {"role": "system", "content": _SYSTEM_MSG},
        {"role": "user",   "content": user_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _run_inference(model, tokenizer, prompts, max_new_tokens=512):
    outputs = []
    for user_msg in prompts:
        prompt = _build_prompt(tokenizer, user_msg)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.1,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        outputs.append(response)
    return outputs


def _calculate_formatting_score(completions) -> float:
    """Scores JSON array formatting: 1.0 for a valid array of named tool calls,
    0.5 for a bare JSON object, 0.0 for no parseable JSON."""
    scores = []
    for completion in completions:
        # Primary: look for a JSON array (the trained output format)
        match = re.search(r"\[.*?\]", completion, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list) and all("name" in t for t in parsed):
                    scores.append(1.0)
                    continue
            except json.JSONDecodeError:
                pass
        # Fallback: bare JSON object gets partial credit
        match = re.search(r"\{.*?\}", completion, re.DOTALL)
        if match:
            try:
                json.loads(match.group(0))
                scores.append(0.5)
                continue
            except json.JSONDecodeError:
                pass
        scores.append(0.0)
    return float(np.mean(scores)) if scores else 0.0


def evaluate_model(adapter_path: str = "./qwen-taubench-rlvr"):
    """Single-prompt sanity check on the fine-tuned model."""
    print("\n--- Starting Single-Prompt Evaluation ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=make_bnb_config()
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    test_messages = [
        {"role": "system", "content": _SYSTEM_MSG},
        {"role": "user",   "content": "Can you check the status of order #X999 and refund it?"},
    ]
    prompt = tokenizer.apply_chat_template(test_messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("\n--- Fine-tuned Model Output ---")
    print(response)
    print("--------------------------------")


def rigorous_evaluation(adapter_path: str = "./qwen-taubench-rlvr", num_test_samples: int = 10):
    """A/B comparison: base model vs. fine-tuned model on formatting accuracy."""
    print("\n--- Starting Rigorous A/B Evaluation ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"

    # Both models must use the same BnB config for a fair comparison
    bnb_config = make_bnb_config()
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=bnb_config
    )

    test_prompts = _TEST_PROMPTS[:num_test_samples]

    print("\n[Running inference: Base Model]")
    base_model.eval()
    base_outputs = _run_inference(base_model, tokenizer, test_prompts)

    print("[Running inference: Fine-tuned Model]")
    finetuned_model = PeftModel.from_pretrained(base_model, adapter_path)
    finetuned_model.eval()
    finetuned_outputs = _run_inference(finetuned_model, tokenizer, test_prompts)

    base_score      = _calculate_formatting_score(base_outputs)
    finetuned_score = _calculate_formatting_score(finetuned_outputs)

    print("\n=== A/B Evaluation Results ===")
    print(f"  Base Model      JSON Formatting Accuracy : {base_score * 100:.1f}%")
    print(f"  Fine-tuned Model JSON Formatting Accuracy: {finetuned_score * 100:.1f}%")
    delta = (finetuned_score - base_score) * 100
    print(f"  Delta                                    : {delta:+.1f}%")
    print("\n  Sample Base Output:")
    print("  ", base_outputs[0])
    print("\n  Sample Fine-tuned Output:")
    print("  ", finetuned_outputs[0])
    print("==============================")

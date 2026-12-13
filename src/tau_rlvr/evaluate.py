"""Evaluate a policy on held-out single-turn tasks.

Metrics (all from the rule-based step verifier in `process_reward.py`):
* task_success     : the completion is exactly the reference plan, as a strict JSON array
                     (same calls, same order, same arguments, no surrounding prose).
* parse_rate       : any tool call could be parsed (lenient).
* strict_rate      : the whole completion is the JSON payload.
* unrequested_write: a refund / cancel / exchange on an order the customer did not ask to
                     change (the costly real-world failure).
* step label rates : share of steps labelled correct / wrong_entity / missing / ... .
* pass^k           : share of tasks solved in all k sampled attempts (tau-bench's reliability
                     metric), at the given sampling temperature.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict, List, Optional, Sequence

import torch

from tau_rlvr.process_reward import StepLabel, load_reference, parse_tool_calls_with_spans, verify_steps

WRITE_TOOLS = {"refund_order", "cancel_order", "exchange_item"}


@torch.no_grad()
def generate(model, tokenizer, tasks: Sequence[dict], max_new_tokens: int = 256, batch_size: int = 16,
             temperature: float = 0.0, num_samples: int = 1, seed: int = 0) -> List[List[str]]:
    """Returns num_samples completions per task. temperature 0 means greedy."""
    model.eval()
    device = next(model.parameters()).device
    prompts = [tokenizer.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True)
               for t in tasks]
    out: List[List[str]] = [[] for _ in tasks]
    torch.manual_seed(seed)
    for _ in range(num_samples):
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            kw = dict(do_sample=False) if temperature == 0 else dict(
                do_sample=True, temperature=temperature, top_k=0, top_p=1.0)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                                 repetition_penalty=1.0, **kw)
            texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, text in enumerate(texts):
                out[i + j].append(text)
    return out


@torch.no_grad()
def generate_from_prompts(model, tokenizer, prompts: Sequence[str], max_new_tokens: int = 512,
                          batch_size: int = 16) -> List[str]:
    """Greedy completions for already-rendered prompt strings (length-bucketed)."""
    from tau_rlvr.bfcl import generate as _gen
    return _gen(model, tokenizer, prompts, max_new_tokens, batch_size)


def score_completion(text: str, reference: Sequence[dict], ordered: bool = True,
                     require_tags: bool = False) -> Dict:
    verdict = verify_steps(text, reference, ordered=ordered, require_tags=require_tags)
    parsed = parse_tool_calls_with_spans(text)
    requested = {str((c.get("arguments") or {}).get("order_id")) for c in load_reference(reference)}
    unrequested_write = any(
        isinstance(c, dict) and c.get("name") in WRITE_TOOLS
        and isinstance(c.get("arguments"), dict) and str(c["arguments"].get("order_id")) not in requested
        for c in parsed.calls)
    return {
        "exact": verdict.exact,
        "parsed": parsed.ok,
        "strict": parsed.strict,
        "unrequested_write": unrequested_write,
        "labels": verdict.counts(),
    }


def summarize(records: List[Dict]) -> Dict[str, float]:
    n = max(len(records), 1)
    labels: Counter = Counter()
    for r in records:
        labels.update(r["labels"])
    total_steps = max(sum(labels.values()), 1)
    out = {
        "n": len(records),
        "task_success": sum(r["exact"] for r in records) / n,
        "parse_rate": sum(r["parsed"] for r in records) / n,
        "strict_rate": sum(r["strict"] for r in records) / n,
        "unrequested_write": sum(r["unrequested_write"] for r in records) / n,
    }
    for label in StepLabel:
        out[f"steps/{label.value}"] = labels.get(label.value, 0) / total_steps
    return out


def evaluate(model, tokenizer, tasks: Sequence[dict], max_new_tokens: int = 256, batch_size: int = 16,
             pass_k: int = 0, pass_k_tasks: Optional[int] = None, pass_k_temperature: float = 0.7,
             seed: int = 0) -> Dict:
    """Greedy metrics on all tasks, plus pass^k on the first `pass_k_tasks` tasks if pass_k > 0."""
    greedy = generate(model, tokenizer, tasks, max_new_tokens, batch_size)
    records = []
    for task, (text,) in zip(tasks, greedy):
        rec = score_completion(text, task["ground_truth_tools"])
        rec.update(completion=text, n_requests=task["n_requests"], has_decoy=task["has_decoy"],
                   user=task["messages"][-1]["content"], reference=json.dumps(task["ground_truth_tools"]))
        records.append(rec)
    result = {"greedy": summarize(records)}
    for k in sorted({r["n_requests"] for r in records}):
        sub = [r for r in records if r["n_requests"] == k]
        result["greedy"][f"task_success@{k}_requests"] = sum(r["exact"] for r in sub) / len(sub)
    decoy = [r for r in records if r["has_decoy"]]
    if decoy:
        result["greedy"]["task_success@decoy"] = sum(r["exact"] for r in decoy) / len(decoy)

    if pass_k > 0:
        sub_tasks = list(tasks[: pass_k_tasks or len(tasks)])
        samples = generate(model, tokenizer, sub_tasks, max_new_tokens, batch_size,
                           temperature=pass_k_temperature, num_samples=pass_k, seed=seed)
        solved = [[score_completion(s, t["ground_truth_tools"])["exact"] for s in ss]
                  for t, ss in zip(sub_tasks, samples)]
        result["sampled"] = {
            "k": pass_k, "temperature": pass_k_temperature, "n": len(sub_tasks),
            "pass@1": sum(sum(s) for s in solved) / (len(solved) * pass_k),
            f"pass^{pass_k}": sum(all(s) for s in solved) / len(solved),
        }
    return {"metrics": result, "records": records}

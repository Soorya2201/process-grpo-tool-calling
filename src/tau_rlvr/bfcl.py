"""Evaluate a Hugging Face policy on BFCL (Berkeley Function Calling Leaderboard), single turn.

Everything that decides the score comes from the official `bfcl-eval` package:
* test entries: `bfcl_eval.utils.load_dataset_entry` (with the language hints BFCL's
  generation step adds), and `load_ground_truth_entry` for the possible answers;
* prompt and output parsing: `QwenFCHandler._format_prompt` / `decode_ast`, the handler
  BFCL uses for Qwen function-calling models;
* scoring: `eval_runner._evaluate_single_ast_entry` / `_evaluate_single_relevance_entry`.

Only generation is ours (greedy, Hugging Face `generate`), because BFCL's own runner needs
vLLM/SGLang and a served model. BFCL generates at temperature 0.001, which is effectively
greedy too.

Aggregates follow the leaderboard's definitions: Non-Live AST is the unweighted mean of
simple (itself the mean of python / java / javascript), multiple, parallel and
parallel_multiple; Live AST is the mean over all live AST entries (weighted by count);
hallucination is reported as irrelevance and live_irrelevance accuracy.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

import torch

NON_LIVE = ["simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple"]
LIVE = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
RELEVANCE = ["irrelevance", "live_irrelevance", "live_relevance"]
ALL_CATEGORIES = NON_LIVE + LIVE + RELEVANCE
CHECKER_MODEL = "Qwen/Qwen3-1.7B-FC"   # registry key BFCL uses for Qwen FC models (only affects name escaping)


def _handler():
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    return QwenFCHandler.__new__(QwenFCHandler)


def _language(category: str):
    from bfcl_eval.constants.enums import Language
    if "java" in category and "javascript" not in category:
        return Language.JAVA
    if "javascript" in category:
        return Language.JAVASCRIPT
    return Language.PYTHON


def load_category(category: str, limit: Optional[int] = None) -> List[dict]:
    from bfcl_eval.utils import load_dataset_entry
    entries = load_dataset_entry(category)
    return entries[:limit] if limit else entries


@torch.no_grad()
def generate(model, tokenizer, prompts: Sequence[str], max_new_tokens: int = 512,
             batch_size: int = 16) -> List[str]:
    model.eval()
    device = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # length-bucket for speed
    out: List[Optional[str]] = [None] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            out[i] = t
    return out  # type: ignore[return-value]


def score_category(category: str, results: List[str], entries: List[dict]) -> List[dict]:
    from bfcl_eval.constants.enums import ReturnFormat
    from bfcl_eval.eval_checker.eval_runner import (
        _evaluate_single_ast_entry,
        _evaluate_single_relevance_entry,
    )
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

    handler = _handler()
    # BFCL scores against the prompt entries WITHOUT the language hints.
    plain = {e["id"]: e for e in load_dataset_entry(category, include_prereq=False,
                                                     include_language_specific_hint=False)}
    rows = []
    if category in RELEVANCE:
        for e, r in zip(entries, results):
            res = _evaluate_single_relevance_entry(handler, e["id"], r, plain[e["id"]], CHECKER_MODEL, category)
            rows.append({"id": e["id"], "valid": bool(res["valid"]), "error_type": res.get("error_type"),
                         "output": r})
        return rows
    answers = {a["id"]: a["ground_truth"] for a in load_ground_truth_entry(category)}
    for e, r in zip(entries, results):
        res = _evaluate_single_ast_entry(handler, e["id"], r, answers[e["id"]], plain[e["id"]], CHECKER_MODEL,
                                         category, _language(category), ReturnFormat.PYTHON)
        rows.append({"id": e["id"], "valid": bool(res["valid"]), "error_type": res.get("error_type"),
                     "output": r})
    return rows


def summarize(per_category: Dict[str, List[dict]]) -> Dict[str, float]:
    acc = {c: sum(r["valid"] for r in rows) / len(rows) for c, rows in per_category.items() if rows}
    out = {f"acc/{c}": v for c, v in acc.items()}
    out.update({f"n/{c}": len(rows) for c, rows in per_category.items()})
    simple = [acc[c] for c in ("simple_python", "simple_java", "simple_javascript") if c in acc]
    if simple and all(c in acc for c in ("multiple", "parallel", "parallel_multiple")):
        out["non_live_ast"] = (sum(simple) / len(simple) + acc["multiple"] + acc["parallel"]
                               + acc["parallel_multiple"]) / 4
    live_rows = [r for c in LIVE for r in per_category.get(c, [])]
    if live_rows:
        out["live_ast"] = sum(r["valid"] for r in live_rows) / len(live_rows)
    if "non_live_ast" in out and "live_ast" in out:
        out["ast_mean"] = (out["non_live_ast"] + out["live_ast"]) / 2
    return out


def evaluate_bfcl(model, tokenizer, categories: Sequence[str] = ALL_CATEGORIES, limit: Optional[int] = None,
                  max_new_tokens: int = 512, batch_size: int = 16, log=print) -> Dict:
    handler = _handler()
    per_category: Dict[str, List[dict]] = {}
    for cat in categories:
        entries = load_category(cat, limit)
        prompts = [handler._format_prompt(e["question"][0], e["function"]) for e in entries]
        results = generate(model, tokenizer, prompts, max_new_tokens, batch_size)
        per_category[cat] = score_category(cat, results, entries)
        log(f"[bfcl] {cat:24s} n={len(entries):4d} acc={sum(r['valid'] for r in per_category[cat]) / len(entries):.3f}")
    return {"summary": summarize(per_category), "per_category": per_category}


if __name__ == "__main__":   # quick check: python -m tau_rlvr.bfcl Qwen/Qwen2.5-0.5B-Instruct 5
    import sys

    from tau_rlvr.model import load_base_model, load_tokenizer
    mid = sys.argv[1]
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    tok = load_tokenizer(mid)
    res = evaluate_bfcl(load_base_model(mid, quantize=False), tok, limit=lim)
    print(json.dumps(res["summary"], indent=1))

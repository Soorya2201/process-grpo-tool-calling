"""Check our BFCL harness against the public leaderboard.

    python scripts/validate_bfcl.py --model Qwen/Qwen3-4B-Instruct-2507 --out results/bfcl/harness_validation.md

Runs the same generation and official-checker scoring as every experiment (tau_rlvr.bfcl) on a
model that is on the BFCL v4 leaderboard and uses the same Qwen FC prompt handler, then prints
our numbers next to the published ones. Qwen2.5 models are no longer listed, so this is how we
know the base-model and RL numbers in results/bfcl are measured the way the leaderboard measures.

Qwen3 needs transformers >= 4.51, newer than the training pin (4.48), so this script avoids the
training stack (trl / peft) and runs in its own environment (carc/jobs/validate_bfcl.sh).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tau_rlvr.bfcl import evaluate_bfcl

# Published BFCL v4 numbers (gorilla.cs.berkeley.edu/data_overall.csv, retrieved 2026-12-18).
LEADERBOARD = {
    "Qwen/Qwen3-4B-Instruct-2507": {
        "name": "Qwen3-4B-Instruct-2507 (FC)",
        "non_live_ast": 87.88, "acc/simple": 75.50, "acc/multiple": 93.50, "acc/parallel": 92.50,
        "acc/parallel_multiple": 90.00, "live_ast": 76.39, "acc/irrelevance_mean": 84.93,
        "acc/live_relevance": 87.50,
    },
}
ROWS = [("Non-Live AST", "non_live_ast"), ("  simple (mean of 3 languages)", "acc/simple"),
        ("  multiple", "acc/multiple"), ("  parallel", "acc/parallel"),
        ("  parallel multiple", "acc/parallel_multiple"), ("Live AST", "live_ast"),
        ("Irrelevance detection", "acc/irrelevance_mean"), ("Relevance detection", "acc/live_relevance")]


def ours(summary: dict) -> dict:
    s = {k: 100 * v for k, v in summary.items() if not k.startswith("n/")}
    s["acc/simple"] = sum(s[f"acc/simple_{x}"] for x in ("python", "java", "javascript")) / 3
    # The leaderboard's irrelevance column is the unweighted mean of the two irrelevance
    # categories (bfcl_eval.eval_checker.eval_runner_helper: total_irrelevance).
    s["acc/irrelevance_mean"] = (s["acc/irrelevance"] + s["acc/live_irrelevance"]) / 2
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--limit", type=int, default=None, help="entries per category (smoke test)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--out", default="results/bfcl/harness_validation.md")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device)

    t0 = time.time()
    res = evaluate_bfcl(model, tok, limit=a.limit, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
    got = ours(res["summary"])
    ref = LEADERBOARD.get(a.model)

    lines = [f"# BFCL harness validation: {a.model}", "",
             f"Our pipeline (`tau_rlvr.bfcl`, official `bfcl-eval` checker, greedy HF generation) vs the "
             f"published BFCL v4 leaderboard{' (' + ref['name'] + ', retrieved 2026-12-18)' if ref else ''}.",
             f"{'Smoke test: ' + str(a.limit) + ' entries per category. ' if a.limit else ''}"
             f"Eval time {(time.time() - t0) / 60:.0f} min on {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}.",
             "", "| Metric | Ours | Leaderboard | Δ |", "|---|---:|---:|---:|"]
    for label, k in ROWS:
        r = ref.get(k) if ref else None
        lines.append(f"| {label} | {got[k]:.2f} | {r if r is not None else '–'} | "
                     f"{f'{got[k] - r:+.2f}' if r is not None else '–'} |")
    text = "\n".join(lines) + "\n"
    print(text)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    (out.with_suffix(".json")).write_text(json.dumps({"model": a.model, "ours": got, "leaderboard": ref}, indent=1))


if __name__ == "__main__":
    main()

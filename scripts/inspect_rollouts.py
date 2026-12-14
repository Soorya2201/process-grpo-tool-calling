"""Sample GRPO-style rollouts from the starting policy and show how the verifier labels them.

    python scripts/inspect_rollouts.py --config configs/bfcl_qwen1.5b.yaml --n_prompts 8

Uses the trainer's sampler (temperature from the config, untruncated softmax) and also
greedy decoding, so a gap between the two shows up directly. Prints the label mix,
the fraction of groups with zero reward variance (no GRPO signal), timing, and a few
raw completions.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from transformers import GenerationConfig, set_seed

from tau_rlvr.model import load_model_and_tokenizer
from tau_rlvr.process_reward import binary_reward_func, verify_steps
from tau_rlvr.toolace import load_toolace, split_tasks, to_prompt_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_prompts", type=int, default=8)
    ap.add_argument("--show", type=int, default=4)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    t, lora = cfg["train"], cfg.get("lora", {})
    set_seed(0)

    model, tok = load_model_and_tokenizer(cfg["model_id"], quantize=cfg.get("quantize"), **lora)
    model.eval()
    train_tasks, _ = split_tasks(load_toolace(), n_eval=cfg["eval"]["n_heldout"], seed=cfg["data"]["data_seed"])
    ds = to_prompt_dataset(train_tasks, tok, max_prompt_tokens=t["max_prompt_length"]).shuffle(seed=0)
    rows = ds.select(range(a.n_prompts))
    G = t["num_generations"]

    modes = {
        "greedy": GenerationConfig(max_new_tokens=t["max_completion_length"], do_sample=False,
                                   pad_token_id=tok.pad_token_id),
        "sampled": GenerationConfig(max_new_tokens=t["max_completion_length"], do_sample=True,
                                    temperature=t.get("temperature", 1.0), top_k=0, top_p=1.0,
                                    pad_token_id=tok.pad_token_id),
    }
    for mode, gc in modes.items():
        n = 1 if mode == "greedy" else G
        labels, flat_groups, examples = Counter(), [], []
        t0 = time.time()
        for row in rows:
            enc = tok([row["prompt"]] * n, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, generation_config=gc)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            ref = json.loads(row["ground_truth_tools"])
            rewards = binary_reward_func(completions=texts, ground_truth_tools=[row["ground_truth_tools"]] * n)
            flat_groups.append(len(set(rewards)) == 1)
            for text in texts:
                v = verify_steps(text, ref, ordered=False, require_tags=True)
                labels.update(s.label.value for s in v.steps)
            examples.append((ref, texts[0], rewards))
        secs = time.time() - t0
        total = max(sum(labels.values()), 1)
        print(f"\n===== {mode}: {a.n_prompts} prompts x {n}, {secs:.1f}s "
              f"({secs / a.n_prompts:.1f}s per prompt group)")
        print("labels:", {k: round(v / total, 3) for k, v in labels.most_common()})
        print(f"groups with zero reward variance: {sum(flat_groups)}/{len(flat_groups)}")
        for ref, text, rewards in examples[: a.show]:
            print("-" * 80)
            print("REF :", json.dumps(ref)[:300])
            print("OUT :", repr(text[:600]))
            print("R   :", rewards)


if __name__ == "__main__":
    main()

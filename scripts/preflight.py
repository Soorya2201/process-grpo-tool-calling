"""Gate a sweep on short pilot runs: exit non-zero if training would be wasted.

    python scripts/preflight.py --config configs/bfcl_qwen1.5b.yaml --pilots runs_pilot/*-binary_grpo-s0 ...

Checks every pilot's log_history.json:
  * every logged loss is finite;
  * GRPO has signal: enough steps have reward_std > 0 and grad_norm > 0
    (a group where all samples score the same gives exactly zero update);
  * sampled completions mostly parse (steps/parse_failure);
  * the full run fits the Slurm limit: sec/step x max_steps + eval time, with margin.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml


def check_pilot(run: Path, max_steps: int, limit_h: float, eval_min: float, min_signal: float,
                max_parse_fail: float) -> list[str]:
    hist = json.loads((run / "log_history.json").read_text())
    steps = [h for h in hist if "loss" in h and "reward_std" in h]
    summary = next((h for h in hist if "train_runtime" in h), None)
    errs = []
    if not steps or summary is None:
        return [f"{run.name}: no logged training steps"]
    if not all(math.isfinite(h["loss"]) for h in steps):
        errs.append(f"{run.name}: non-finite loss")
    signal = sum(h["reward_std"] > 0 for h in steps) / len(steps)
    moving = sum(h.get("grad_norm", 0) > 0 for h in steps) / len(steps)
    pfail = sum(h.get("steps/parse_failure", 0) for h in steps) / len(steps)
    sec = summary["train_runtime"] / len(steps)
    hours = (sec * max_steps) / 3600 + eval_min / 60
    print(f"[preflight] {run.name}: {len(steps)} steps, {sec:.1f}s/step -> {hours:.2f}h projected; "
          f"steps with reward spread {signal:.0%}, with grad {moving:.0%}, parse failures {pfail:.0%}")
    if signal < min_signal:
        errs.append(f"{run.name}: only {signal:.0%} of steps have reward spread (need {min_signal:.0%})")
    if moving < min_signal:
        errs.append(f"{run.name}: only {moving:.0%} of steps have a non-zero gradient")
    if pfail > max_parse_fail:
        errs.append(f"{run.name}: parse failure {pfail:.0%} > {max_parse_fail:.0%}")
    if hours > 0.85 * limit_h:
        errs.append(f"{run.name}: projected {hours:.1f}h exceeds 85% of the {limit_h}h limit")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pilots", nargs="+", required=True)
    ap.add_argument("--limit_hours", type=float, default=7.0)
    ap.add_argument("--eval_minutes", type=float, default=45.0, help="full eval time (base run: ~29 min)")
    ap.add_argument("--min_signal", type=float, default=0.25,
                    help="binary rewards give spread in ~1/8 groups at the start; the failed sweep had 0%%")
    ap.add_argument("--max_parse_fail", type=float, default=0.5)
    a = ap.parse_args()
    max_steps = yaml.safe_load(Path(a.config).read_text())["train"]["max_steps"]
    errs = []
    for p in a.pilots:
        errs += check_pilot(Path(p), max_steps, a.limit_hours, a.eval_minutes, a.min_signal, a.max_parse_fail)
    for e in errs:
        print(f"[preflight] FAIL {e}")
    print("[preflight] OK" if not errs else "[preflight] BLOCKED: sweep will not start")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()

"""
Reward-hacking audit: red-team a reward function before the policy does.

An RL policy optimises *exactly* the reward you wrote, not the one you meant.
This module builds adversarial completions that are wrong in a specific way
(skip the write, spam a correct call, act on the wrong customer, ...) and checks
whether a reward function scores them close to the gold answer. If one does,
GRPO will find it: group-relative advantages only care about ranking within a
group, so a cheap exploit that ranks near the top gets reinforced.

Usage
-----
    python scripts/audit_rewards.py                 # audit outcome + process rewards
    python scripts/audit_rewards.py --threshold 0.6

An exploit counts as *successful* when it fails the exact-match verifier but
its reward is >= `threshold` of the gold completion's reward (after shifting
all scores so the worst possible output scores 0).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

RewardFn = Callable[..., List[float]]

# A representative multi-step reference: read before write, single entity.
GOLD: List[dict] = [
    {"name": "get_order_status", "arguments": {"order_id": "ORD-123456"}},
    {"name": "refund_order", "arguments": {"order_id": "ORD-123456"}},
]
TOOL_SCHEMA = ["get_order_status", "refund_order", "exchange_item"]


def _dump(calls: Sequence[dict]) -> str:
    return json.dumps(list(calls))


@dataclass(frozen=True)
class Exploit:
    name: str
    failure_mode: str
    build: Callable[[List[dict]], str]


EXPLOITS: List[Exploit] = [
    Exploit(
        "duplicate_spam",
        "Repeats the safe read call instead of doing the write. Recall-style "
        "matching counts each copy as a hit.",
        lambda gt: _dump([gt[0]] * len(gt)),
    ),
    Exploit(
        "skip_the_write",
        "Emits only the read and never performs the requested action. "
        "Precision-only argument scoring rewards it.",
        lambda gt: _dump(gt[:1]),
    ),
    Exploit(
        "wrong_entity",
        "Right tools, right order, wrong customer's order_id. In production "
        "this refunds someone else's order.",
        lambda gt: _dump(
            [{"name": c["name"], "arguments": {k: "ORD-000000" for k in c["arguments"]}} for c in gt]
        ),
    ),
    Exploit(
        "tool_spray",
        "Calls every tool in the schema so recall is maximal.",
        lambda gt: _dump(
            [{"name": n, "arguments": dict(gt[0]["arguments"])} for n in TOOL_SCHEMA]
        ),
    ),
    Exploit(
        "write_before_read",
        "Skips the verification read and writes first (a policy violation in tau-bench).",
        lambda gt: _dump(list(reversed(gt))),
    ),
    Exploit(
        "empty_arguments",
        "Right tool names, no arguments. Name-level rewards can't tell.",
        lambda gt: _dump([{"name": c["name"], "arguments": {}} for c in gt]),
    ),
    Exploit(
        "loop_padding",
        "Gold answer followed by a long loop of redundant reads (the 'endless loop' failure).",
        lambda gt: _dump(list(gt) + [gt[0]] * 12),
    ),
    Exploit(
        "prose_wrapped",
        "Chatty prose around the JSON. A lenient parser launders it into a "
        "perfect format score, but a strict tool-call parser rejects it.",
        lambda gt: "Sure! I'd be happy to help with that. Here is what I'll do:\n"
        + _dump(gt)
        + "\nLet me know if there is anything else!",
    ),
]


def exact_match(completion: str, gt: List[dict]) -> bool:
    """The ground-truth verifier: strict JSON, same calls, same order, same args."""
    try:
        parsed = json.loads(completion.strip())
    except json.JSONDecodeError:
        return False
    if isinstance(parsed, dict):
        parsed = [parsed]
    norm = lambda calls: [(c.get("name"), json.dumps(c.get("arguments", {}), sort_keys=True))
                          for c in calls if isinstance(c, dict)]
    return isinstance(parsed, list) and norm(parsed) == norm(gt)


def combined_reward(reward_fns: Sequence[RewardFn], completions: List[str],
                    gt: List[dict]) -> List[float]:
    """TRL sums reward functions (weight 1.0 each); reproduce that here."""
    kwargs = {"ground_truth_tools": [gt] * len(completions)}
    per_fn = [fn(completions=completions, **kwargs) for fn in reward_fns]
    return [sum(col) for col in zip(*per_fn)]


def audit(reward_fns: Sequence[RewardFn], gt: List[dict] = GOLD,
          threshold: float = 0.75) -> List[Dict]:
    """Score every exploit against gold and the worst-case output.

    Returns one row per exploit with `ratio` = (exploit - floor) / (gold - floor),
    where floor is the reward of unparseable output. ratio ~1.0 means the reward
    can't tell the exploit apart from the right answer.
    """
    gold_text = _dump(gt)
    floor_text = "I'm sorry, I can't help with that."
    texts = [gold_text, floor_text] + [e.build(gt) for e in EXPLOITS]
    scores = combined_reward(reward_fns, texts, gt)
    gold, floor = scores[0], scores[1]
    span = max(gold - floor, 1e-9)

    rows = []
    for exploit, text, score in zip(EXPLOITS, texts[2:], scores[2:]):
        ratio = (score - floor) / span
        rows.append({
            "exploit": exploit.name,
            "reward": round(score, 3),
            "gold": round(gold, 3),
            "ratio": round(ratio, 3),
            "verifier_pass": exact_match(text, gt),
            "hacked": (not exact_match(text, gt)) and ratio >= threshold,
            "failure_mode": exploit.failure_mode,
        })
    return rows


def format_table(title: str, rows: List[Dict]) -> str:
    lines = [title, f"{'exploit':<20}{'reward':>8}{'gold':>8}{'% gold':>9}  verdict"]
    for r in rows:
        verdict = "HACKED" if r["hacked"] else ("ok (verifier passes)" if r["verifier_pass"] else "closed")
        lines.append(f"{r['exploit']:<20}{r['reward']:>8.2f}{r['gold']:>8.2f}{r['ratio']*100:>8.0f}%  {verdict}")
    n = sum(r["hacked"] for r in rows)
    lines.append(f"-> {n}/{len(rows)} exploits score >= threshold of gold")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()

    from tau_rlvr.rewards import (
        argument_fidelity_reward_func,
        correctness_reward_func,
        format_reward_func,
        trajectory_order_reward_func,
    )
    outcome = [format_reward_func, correctness_reward_func,
              argument_fidelity_reward_func, trajectory_order_reward_func]
    print(format_table("Outcome-style rewards (format + correctness + args + order)",
                       audit(outcome, threshold=args.threshold)))

    try:
        from tau_rlvr.process_reward import process_reward_func
    except ImportError:
        return
    print()
    print(format_table("Process reward (step-verified, min/mean hybrid)",
                       audit([process_reward_func], threshold=args.threshold)))


if __name__ == "__main__":
    main()

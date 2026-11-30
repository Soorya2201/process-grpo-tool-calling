"""
GRPO reward functions for tool-calling fidelity.

Four orthogonal reward axes, each returning a list of floats in [-1.0, 1.0]:
  1. format_reward_func          — JSON structure validity
  2. correctness_reward_func     — correct tool names (F1-style)
  3. argument_fidelity_reward_func — correct argument values (field-level)
  4. trajectory_order_reward_func  — correct invocation order (LCS)

GRPOTrainer averages these four signals internally per completion.
"""

from collections import Counter
from typing import List, Optional

from process_reward import parse_tool_calls_with_spans


def _parse_tool_calls(completion) -> Optional[List[dict]]:
    """Parse a completion into a list of tool-call dicts (lenient: tolerates prose).

    Delegates to process_reward.parse_tool_calls_with_spans, which uses
    json.JSONDecoder.raw_decode from each candidate '[' / '{'. The previous
    implementation called json.loads on every (start, end) substring, O(n^3) in
    completion length, inside the reward loop on every GRPO generation.
    """
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        completion = completion[0].get("content", "")  # TRL conversational format
    parsed = parse_tool_calls_with_spans(completion)
    return parsed.calls if parsed.ok else None


# ---------------------------------------------------------------------------
# Reward Function 1 — Format
# ---------------------------------------------------------------------------

def format_reward_func(completions, **kwargs) -> List[float]:
    """Penalises structurally invalid or schema-violating tool-call JSON."""
    rewards = []
    for completion in completions:
        parsed = _parse_tool_calls(completion)
        if parsed is None:
            rewards.append(-1.0)
            continue
        if not parsed:
            rewards.append(-0.5)
            continue
        if all(isinstance(t, dict) and "name" in t and "arguments" in t for t in parsed):
            rewards.append(1.0)
        elif all(isinstance(t, dict) and "name" in t for t in parsed):
            rewards.append(0.5)
        else:
            rewards.append(-0.5)
    return rewards


# ---------------------------------------------------------------------------
# Reward Function 2 — Correctness
# ---------------------------------------------------------------------------

def correctness_reward_func(completions, **kwargs) -> List[float]:
    """Penalises hallucinated tool names; rewards F1-style recall."""
    ground_truth_tools = kwargs.get("ground_truth_tools")
    if ground_truth_tools is None:
        return [0.0] * len(completions)

    rewards = []
    for completion, gt_tools in zip(completions, ground_truth_tools):
        parsed = _parse_tool_calls(completion)
        if parsed is None:
            rewards.append(-0.5)
            continue
        gt_names   = [t["name"] for t in gt_tools   if isinstance(t, dict) and "name" in t]
        pred_names = [t["name"] for t in parsed      if isinstance(t, dict) and "name" in t]
        if not gt_names or not pred_names:
            rewards.append(-0.5)
            continue
        # Multiset intersection: a duplicate of a correct call is NOT a second hit.
        # (Membership counting let [a, a] score full recall against [a, b].)
        hits           = sum((Counter(pred_names) & Counter(gt_names)).values())
        hallucinations = len(pred_names) - hits
        reward = (hits / len(gt_names)) - 0.5 * (hallucinations / max(len(pred_names), 1))
        rewards.append(max(-0.5, min(1.0, reward)))
    return rewards


# ---------------------------------------------------------------------------
# Reward Function 3 — Argument Fidelity
# ---------------------------------------------------------------------------

def argument_fidelity_reward_func(completions, **kwargs) -> List[float]:
    """Rewards field-level argument accuracy (key + value must match exactly).

    Replaces the previous SequenceMatcher approach, which was order-sensitive
    and gave low similarity for semantically identical JSON with reordered keys.
    """
    ground_truth_tools = kwargs.get("ground_truth_tools")
    if ground_truth_tools is None:
        return [0.0] * len(completions)

    rewards = []
    for completion, gt_tools in zip(completions, ground_truth_tools):
        parsed = _parse_tool_calls(completion)
        if parsed is None:
            rewards.append(-0.5)
            continue

        # Score every REFERENCE call (recall), matching each to at most one
        # unused prediction with the same name. Scoring predictions instead
        # (precision) let a completion that skips the write call score ~0.9.
        used = [False] * len(parsed)
        scores = []
        for gt in gt_tools:
            if not isinstance(gt, dict) or "name" not in gt:
                continue
            gt_args = gt.get("arguments", {}) or {}
            best, best_j = 0.0, None
            for j, pred in enumerate(parsed):
                if used[j] or not isinstance(pred, dict) or pred.get("name") != gt["name"]:
                    continue
                pred_args = pred.get("arguments", {}) or {}
                if not isinstance(pred_args, dict):
                    pred_args = {}
                if not gt_args:
                    s = 1.0 if not pred_args else 0.5
                else:
                    s = sum(1 for k, v in gt_args.items()
                            if k in pred_args and str(pred_args[k]).strip() == str(v).strip()) / len(gt_args)
                if best_j is None or s > best:
                    best, best_j = s, j
            if best_j is not None:
                used[best_j] = True
            scores.append(best)

        if not scores:
            rewards.append(-0.5)
            continue
        reward = (sum(scores) / len(scores)) - 0.1
        rewards.append(max(-0.5, min(1.0, reward)))
    return rewards


# ---------------------------------------------------------------------------
# Reward Function 4 — Trajectory Order
# ---------------------------------------------------------------------------

def trajectory_order_reward_func(completions, **kwargs) -> List[float]:
    """Penalises incorrect tool invocation ordering via LCS ratio."""
    ground_truth_tools = kwargs.get("ground_truth_tools")
    if ground_truth_tools is None:
        return [0.0] * len(completions)

    def _lcs_length(seq_a: List[str], seq_b: List[str]) -> int:
        m, n = len(seq_a), len(seq_b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq_a[i - 1] == seq_b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]

    rewards = []
    for completion, gt_tools in zip(completions, ground_truth_tools):
        parsed = _parse_tool_calls(completion)
        if parsed is None:
            rewards.append(0.0)
            continue
        pred_seq = [t["name"] for t in parsed   if isinstance(t, dict) and "name" in t]
        gt_seq   = [t["name"] for t in gt_tools if isinstance(t, dict) and "name" in t]
        if not pred_seq or not gt_seq:
            rewards.append(0.0)
            continue
        lcs_len = _lcs_length(pred_seq, gt_seq)
        rewards.append(lcs_len / max(len(pred_seq), len(gt_seq)))
    return rewards

"""
GRPO reward functions for tool-calling fidelity.

Four orthogonal reward axes, each returning a list of floats in [-1.0, 1.0]:
  1. format_reward_func          — JSON structure validity
  2. correctness_reward_func     — correct tool names (F1-style)
  3. argument_fidelity_reward_func — correct argument values (field-level)
  4. trajectory_order_reward_func  — correct invocation order (LCS)

GRPOTrainer averages these four signals internally per completion.
"""

import json
from typing import Optional, List


def _parse_tool_calls(completion: str) -> Optional[List[dict]]:
    """Parse a completion string into a list of tool-call dicts.

    Strategy (in order):
      1. Try the whole string as JSON.
      2. Find the first '[' and scan backwards for the longest valid JSON array.
      3. Fall back to the first '{' for a single-object response.

    This avoids greedy-regex over-matching (e.g. '[...] text [...]' capturing
    the entire outer span) and handles prefix prose before the JSON payload.
    """
    text = completion.strip()

    # Fast path: entire string is valid JSON
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    # Find the first JSON array
    for start in (i for i, ch in enumerate(text) if ch == "["):
        for end in range(len(text), start, -1):
            try:
                parsed = json.loads(text[start:end])
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                continue

    # Fall back to first JSON object
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        for end in range(len(text), start, -1):
            try:
                parsed = json.loads(text[start:end])
                if isinstance(parsed, dict):
                    return [parsed]
            except json.JSONDecodeError:
                continue

    return None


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
        hits          = sum(1 for n in pred_names if n in gt_names)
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

        gt_by_name = {
            t["name"]: t.get("arguments", {})
            for t in gt_tools
            if isinstance(t, dict) and "name" in t
        }

        scores = []
        for pred in parsed:
            if not isinstance(pred, dict) or "name" not in pred:
                scores.append(0.0)
                continue
            if pred["name"] not in gt_by_name:
                scores.append(0.0)
                continue

            pred_args = pred.get("arguments", {})
            gt_args   = gt_by_name[pred["name"]]

            if not gt_args:
                # No expected args — full credit if model also produces none
                scores.append(1.0 if not pred_args else 0.5)
                continue

            matched = sum(
                1 for k, v in gt_args.items()
                if k in pred_args and str(pred_args[k]).strip() == str(v).strip()
            )
            scores.append(matched / len(gt_args))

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

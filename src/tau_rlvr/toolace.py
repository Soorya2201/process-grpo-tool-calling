"""ToolACE (Liu et al., 2024) as verifiable RL data for function calling.

Each ToolACE dialogue gives a list of functions (BFCL-style JSON schemas) and a user
request; the first assistant turn is either a call list such as
`[Get Hot Topics(string_range="today"), search(q="x")]` or a plain-text reply
(e.g. asking for a missing parameter), which we treat as "the right answer is to call
nothing", the behaviour BFCL's irrelevance categories test.

Prompts are rendered with BFCL's own Qwen function-calling template
(`bfcl_eval`'s QwenFCHandler), so training and the BFCL evaluation see exactly the
same prompt format, and the model answers in `<tool_call>{json}</tool_call>` blocks.
"""

from __future__ import annotations

import ast
import json
import random
from typing import Any, Dict, List, Optional, Tuple

TOOLACE_REPO = "Team-ACE/ToolACE"
_FUNCS_MARKER = "Here is a list of functions in JSON format that you can invoke:\n"


# --------------------------------------------------------------------------- call-syntax parser

def _split_top_level(s: str, sep: str = ",") -> List[str]:
    """Split on `sep` outside quotes and brackets."""
    parts, depth, quote, buf, i = [], 0, None, [], 0
    while i < len(s):
        ch = s[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(s):
                buf.append(s[i + 1])
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    if "".join(buf).strip():
        parts.append("".join(buf))
    return parts


def _literal(v: str) -> Any:
    v = v.strip()
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        lowered = {"true": True, "false": False, "null": None, "none": None}
        if v.lower() in lowered:
            return lowered[v.lower()]
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            raise ValueError(f"cannot parse argument value {v!r}") from None


def parse_call_list(text: str) -> Optional[List[dict]]:
    """`[A(x=1), B C(y="z")]` -> [{"name": "A", "arguments": {"x": 1}}, ...]; None if not a call list."""
    t = text.strip()
    if not (t.startswith("[") and t.endswith("]")):
        return None
    calls = []
    for chunk in _split_top_level(t[1:-1]):
        chunk = chunk.strip()
        if "(" not in chunk or not chunk.endswith(")"):
            return None
        name, args_src = chunk[: chunk.index("(")].strip(), chunk[chunk.index("(") + 1: -1]
        if not name:
            return None
        args: Dict[str, Any] = {}
        for part in _split_top_level(args_src):
            if "=" not in part:
                return None
            k, v = part.split("=", 1)
            try:
                args[k.strip()] = _literal(v)
            except ValueError:
                return None
        calls.append({"name": name, "arguments": args})
    return calls or None


# --------------------------------------------------------------------------- dataset

def _functions_from_system(system: str) -> Optional[List[dict]]:
    if _FUNCS_MARKER not in system:
        return None
    try:   # the JSON list is followed by more instructions, so decode just the list
        funcs, _ = json.JSONDecoder().raw_decode(system.split(_FUNCS_MARKER, 1)[1].lstrip())
    except json.JSONDecodeError:
        return None
    return funcs if isinstance(funcs, list) and funcs else None


def load_toolace(path: Optional[str] = None) -> List[dict]:
    """Single-turn tasks: {'functions', 'question', 'ground_truth_tools', 'kind'}.
    kind is 'call' or 'no_call'. Rows that don't parse cleanly are dropped."""
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(TOOLACE_REPO, "data.json", repo_type="dataset")
    with open(path) as f:
        rows = json.load(f)
    tasks = []
    for row in rows:
        funcs = _functions_from_system(row.get("system", ""))
        conv = row.get("conversations") or []
        if not funcs or len(conv) < 2 or conv[0]["from"] != "user" or conv[1]["from"] != "assistant":
            continue
        answer = conv[1]["value"]
        calls = parse_call_list(answer)
        names = {f.get("name") for f in funcs}
        if calls is not None:
            if not all(c["name"] in names for c in calls):
                continue
            tasks.append({"functions": funcs, "question": conv[0]["value"], "ground_truth_tools": calls,
                          "kind": "call"})
        elif not answer.lstrip().startswith("["):
            tasks.append({"functions": funcs, "question": conv[0]["value"], "ground_truth_tools": [],
                          "kind": "no_call"})
    return tasks


def split_tasks(tasks: List[dict], n_eval: int, seed: int = 0) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    idx = list(range(len(tasks)))
    rng.shuffle(idx)
    held = set(idx[:n_eval])
    return [t for i, t in enumerate(tasks) if i not in held], [tasks[i] for i in idx[:n_eval]]


def _qwen_fc_handler():
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    return QwenFCHandler.__new__(QwenFCHandler)   # only its pure formatting / parsing methods are used


def render_prompt(functions: List[dict], messages: List[dict]) -> str:
    """BFCL's Qwen FC prompt (system block with <tools>, then the dialogue, then the assistant tag)."""
    return _qwen_fc_handler()._format_prompt(messages, functions)


def to_prompt_dataset(tasks: List[dict], tokenizer=None, max_prompt_tokens: Optional[int] = None):
    """HF Dataset for TRL. References are stored as JSON strings (see process_reward.load_reference)."""
    import datasets

    rows = []
    for t in tasks:
        prompt = render_prompt(t["functions"], [{"role": "user", "content": t["question"]}])
        if max_prompt_tokens and tokenizer is not None and len(tokenizer(prompt)["input_ids"]) > max_prompt_tokens:
            continue
        rows.append({"prompt": prompt, "ground_truth_tools": json.dumps(t["ground_truth_tools"])})
    return datasets.Dataset.from_list(rows)

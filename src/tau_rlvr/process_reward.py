"""
Process supervision for tool-call trajectories.

Outcome rewards score the whole completion with one number, so the policy can
satisfy the number without doing the task (see `reward_hacking.py`: 6 of 8 hand-built
exploits score >= 75% of the gold reward under the outcome rewards). Process
supervision scores every *step* instead, which removes the shortcuts and tells
the optimiser *where* a completion went wrong.

Here a step is one tool call. Because RLVR has a reference trajectory, the step
verifier is rule-based rather than a learned PRM: each predicted call is aligned
against the reference with a prefix-consistent walk and gets one label:

    CORRECT        +1.0   matches the next expected call exactly
    WRONG_ARGS     -0.5..0 right tool, a non-identifier argument is wrong (scaled by overlap)
    WRONG_ENTITY   -1.0   right tool, identifier (``*_id`` / ``*_ref``) wrong or missing:
                          an irreversible action on someone else's record
    OUT_OF_ORDER   -0.5   a later reference call issued before its prerequisite
    REDUNDANT      -0.5   repeats an already-completed call (loop behaviour)
    HALLUCINATED   -1.0   tool not in the reference at all
    MISSING        -1.0   (virtual, end of sequence) a reference call never issued
    NOT_STRICT     -0.5   (virtual) JSON wrapped in prose; a strict tool parser rejects it
    PARSE_FAILURE  -1.0   (virtual) no parseable tool calls

Two ways to use the step labels:

1. `process_reward_func`: a scalar GRPO reward (drop-in for TRL). Steps are
   aggregated with a min/mean hybrid. Min aggregation (Lightman et al., 2023,
   "Let's Verify Step by Step") makes one bad step sink the completion. The mean
   term keeps some gradient between partially-right answers.

2. `process_token_advantages`: dense, token-level advantages following the
   process-supervision variant of GRPO in DeepSeekMath (Shao et al., 2024, §4.1.3).
   Step rewards are normalised across the group and every token is credited
   with the sum of normalised rewards of the steps that end at or after it.
   `process_grpo_trainer.ProcessGRPOTrainer` uses this.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Parsing with character spans
# ---------------------------------------------------------------------------

_DECODER = json.JSONDecoder()
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


@dataclass
class ParsedCompletion:
    calls: List[Any]                     # raw elements (normally dicts)
    spans: List[Tuple[int, int]]         # [start, end) char offsets in the ORIGINAL text
    strict: bool                         # whole completion is the JSON payload (fences allowed)

    @property
    def ok(self) -> bool:
        return bool(self.calls)


def _scan_array(text: str, start: int) -> Optional[Tuple[List[Any], List[Tuple[int, int]], int]]:
    """Decode a JSON array beginning at text[start] == '[' element by element so
    each element's char span is known. Returns (elements, spans, end) or None."""
    i, n = start + 1, len(text)
    elems: List[Any] = []
    spans: List[Tuple[int, int]] = []
    ws = " \t\r\n"
    while i < n and text[i] in ws:
        i += 1
    if i < n and text[i] == "]":
        return elems, spans, i + 1
    while i < n:
        try:
            value, end = _DECODER.raw_decode(text, i)
        except (json.JSONDecodeError, RecursionError):  # "[[[[..." must not crash training
            return None
        elems.append(value)
        spans.append((i, end))
        i = end
        while i < n and text[i] in ws:
            i += 1
        if i < n and text[i] == ",":
            i += 1
            while i < n and text[i] in ws:
                i += 1
            continue
        if i < n and text[i] == "]":
            return elems, spans, i + 1
        return None
    return None


def parse_tool_calls_with_spans(completion: str) -> ParsedCompletion:
    """Linear-time-per-candidate parser.

    Tries, in order: the whole text (optionally inside a ```json fence), the
    first decodable JSON array, the first decodable JSON object. `strict` is
    True only when the payload *is* the completion, modulo whitespace/fences.
    """
    text = completion
    stripped = text.strip()
    lead = len(text) - len(text.lstrip())

    # Unwrap a single markdown fence: still strict, models commonly emit it.
    body, body_off = stripped, lead
    m = _FENCE_RE.match(stripped)
    if m:
        body = m.group(1)
        body_off = lead + m.start(1)

    for candidate_start in (i for i, ch in enumerate(text) if ch in "[{"):
        ch = text[candidate_start]
        if ch == "[":
            scanned = _scan_array(text, candidate_start)
            if scanned is None:
                continue
            elems, spans, end = scanned
        else:
            try:
                obj, end = _DECODER.raw_decode(text, candidate_start)
            except (json.JSONDecodeError, RecursionError):
                continue
            if not isinstance(obj, dict):
                continue
            elems, spans = [obj], [(candidate_start, end)]
        strict = candidate_start == body_off and end == body_off + len(body)
        return ParsedCompletion(elems, spans, strict)
    return ParsedCompletion([], [], False)


# ---------------------------------------------------------------------------
# Step verifier
# ---------------------------------------------------------------------------

class StepLabel(str, Enum):
    CORRECT = "correct"
    WRONG_ARGS = "wrong_args"
    WRONG_ENTITY = "wrong_entity"
    OUT_OF_ORDER = "out_of_order"
    REDUNDANT = "redundant"
    HALLUCINATED = "hallucinated"
    MISSING = "missing"
    NOT_STRICT = "not_strict"
    PARSE_FAILURE = "parse_failure"


STEP_SCORES: Dict[StepLabel, float] = {
    StepLabel.CORRECT: 1.0,
    StepLabel.WRONG_ENTITY: -1.0,
    StepLabel.OUT_OF_ORDER: -0.5,
    StepLabel.REDUNDANT: -0.5,
    StepLabel.HALLUCINATED: -1.0,
    StepLabel.MISSING: -1.0,
    StepLabel.NOT_STRICT: -0.5,
    StepLabel.PARSE_FAILURE: -1.0,
    # WRONG_ARGS is scaled by argument overlap: -0.5 + 0.5 * overlap
}


def is_identifier_key(key: str) -> bool:
    k = key.lower()
    return k.endswith("_id") or k.endswith("_ref") or k in {"id", "ref"}


def _norm(v: Any, identifier: bool) -> str:
    s = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    s = s.strip()
    return s if identifier else s.casefold()


def _call_key(call: dict) -> Tuple[str, str]:
    args = call.get("arguments") or {}
    if not isinstance(args, dict):
        args = {}
    canon = {k: _norm(v, is_identifier_key(k)) for k, v in args.items()}
    return str(call.get("name")), json.dumps(canon, sort_keys=True)


@dataclass
class Step:
    label: StepLabel
    score: float
    span: Optional[Tuple[int, int]]     # None for virtual steps (missing / format)
    ref_index: Optional[int] = None
    detail: str = ""


@dataclass
class StepVerdict:
    steps: List[Step] = field(default_factory=list)
    exact: bool = False

    @property
    def scores(self) -> List[float]:
        return [s.score for s in self.steps]

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in self.steps:
            out[s.label.value] = out.get(s.label.value, 0) + 1
        return out


def _args_verdict(pred: dict, ref: dict) -> Tuple[StepLabel, float, str]:
    p_args = pred.get("arguments") or {}
    r_args = ref.get("arguments") or {}
    if not isinstance(p_args, dict):
        p_args = {}
    for k, v in r_args.items():
        if is_identifier_key(k) and (k not in p_args or _norm(p_args[k], True) != _norm(v, True)):
            return StepLabel.WRONG_ENTITY, STEP_SCORES[StepLabel.WRONG_ENTITY], \
                f"{k}={p_args.get(k)!r}, expected {v!r}"
    if not r_args:
        overlap = 1.0 if not p_args else 0.0
    else:
        hits = sum(1 for k, v in r_args.items()
                   if k in p_args and _norm(p_args[k], False) == _norm(v, False))
        extra = len([k for k in p_args if k not in r_args])
        overlap = hits / (len(r_args) + extra)
    return StepLabel.WRONG_ARGS, -0.5 + 0.5 * overlap, f"arg overlap {overlap:.2f}"


def load_reference(reference: Any) -> List[dict]:
    """References may arrive as a list of calls or as a JSON string (how datasets store
    them, since Arrow would otherwise pad differing argument keys with None)."""
    if reference is None:
        return []
    if isinstance(reference, str):
        reference = json.loads(reference)
    return list(reference)


def verify_steps(completion: str, reference: Any) -> StepVerdict:
    """Label every predicted tool call against the reference trajectory."""
    reference = load_reference(reference)
    parsed = parse_tool_calls_with_spans(completion)
    verdict = StepVerdict()
    ref = [r for r in reference if isinstance(r, dict) and "name" in r]

    if not parsed.ok or not all(isinstance(c, dict) for c in parsed.calls):
        verdict.steps.append(Step(StepLabel.PARSE_FAILURE, STEP_SCORES[StepLabel.PARSE_FAILURE], None))
        return verdict

    ref_keys = [_call_key(r) for r in ref]
    consumed = [False] * len(ref)

    def next_open() -> Optional[int]:
        return next((i for i, c in enumerate(consumed) if not c), None)

    for call, span in zip(parsed.calls, parsed.spans):
        key = _call_key(call)
        j = next_open()

        if j is not None and key == ref_keys[j]:
            consumed[j] = True
            verdict.steps.append(Step(StepLabel.CORRECT, 1.0, span, j))
            continue
        done = [i for i, c in enumerate(consumed) if c and ref_keys[i] == key]
        if done:
            verdict.steps.append(Step(StepLabel.REDUNDANT, STEP_SCORES[StepLabel.REDUNDANT], span, done[0]))
            continue
        later = [i for i, c in enumerate(consumed) if not c and ref_keys[i] == key]
        if later:
            consumed[later[0]] = True
            verdict.steps.append(Step(StepLabel.OUT_OF_ORDER, STEP_SCORES[StepLabel.OUT_OF_ORDER],
                                      span, later[0], "prerequisite skipped"))
            continue
        same_name = [i for i, r in enumerate(ref) if r["name"] == call.get("name")]
        if same_name:
            # Prefer the expected slot, then any open slot, then a completed one.
            open_same = [i for i in same_name if not consumed[i]]
            k = j if j in same_name else (open_same[0] if open_same else same_name[0])
            label, score, detail = _args_verdict(call, ref[k])
            if not consumed[k]:
                consumed[k] = True
            verdict.steps.append(Step(label, score, span, k, detail))
            continue
        verdict.steps.append(Step(StepLabel.HALLUCINATED, STEP_SCORES[StepLabel.HALLUCINATED],
                                  span, None, f"tool {call.get('name')!r}"))

    for i, c in enumerate(consumed):
        if not c:
            verdict.steps.append(Step(StepLabel.MISSING, STEP_SCORES[StepLabel.MISSING], None, i,
                                      f"never called {ref[i]['name']}"))
    if not parsed.strict:
        verdict.steps.append(Step(StepLabel.NOT_STRICT, STEP_SCORES[StepLabel.NOT_STRICT], None))

    verdict.exact = (parsed.strict and len(verdict.steps) == len(ref)
                     and all(s.label is StepLabel.CORRECT for s in verdict.steps))
    return verdict


# ---------------------------------------------------------------------------
# Scalar aggregation (TRL-compatible reward function)
# ---------------------------------------------------------------------------

def aggregate(scores: Sequence[float], mode: str = "hybrid", alpha: float = 0.5) -> float:
    """min: Lightman et al. (a chain is as good as its worst step).
    mean: partial credit, but averaging lets good steps cover for bad ones.
    hybrid: alpha * min + (1 - alpha) * mean."""
    if not scores:
        return -1.0
    lo, mu = min(scores), sum(scores) / len(scores)
    if mode == "min":
        return lo
    if mode == "mean":
        return mu
    if mode == "hybrid":
        return alpha * lo + (1 - alpha) * mu
    raise ValueError(f"unknown aggregation mode {mode!r}")


def process_reward_func(completions, ground_truth_tools=None, aggregation: str = "hybrid",
                        **kwargs) -> List[float]:
    """Scalar process reward in [-1, 1]; gold scores exactly 1.0."""
    if ground_truth_tools is None:
        return [0.0] * len(completions)
    return [aggregate(verify_steps(_as_text(c), gt).scores, aggregation)
            for c, gt in zip(completions, ground_truth_tools)]


def _as_text(completion: Any) -> str:
    # TRL passes strings for text prompts and [{"role", "content"}] for chat prompts.
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return completion


# ---------------------------------------------------------------------------
# Token-level process advantages (DeepSeekMath §4.1.3)
# ---------------------------------------------------------------------------

def process_token_advantages(step_scores: Sequence[Sequence[float]],
                             step_token_ends: Sequence[Sequence[int]],
                             num_tokens: Sequence[int],
                             eps: float = 1e-4) -> List[List[float]]:
    """Dense advantages for ONE group of G completions to the same prompt.

    r~ = (r - mean(R)) / std(R) over every step of every completion in the group;
    A[i][t] = sum of r~[i][s] over steps s whose last token index >= t.

    So a token is credited for the step it belongs to and every step after it,
    never for steps before it, and a bad step at position 3 doesn't blame the
    tokens that produced steps 1-2. Virtual steps (MISSING, NOT_STRICT, ...)
    sit on the final token, so they reach every token of the completion: an
    omission is the whole plan's fault.
    """
    flat = [r for rs in step_scores for r in rs]
    if not flat:
        return [[0.0] * n for n in num_tokens]
    mean = sum(flat) / len(flat)
    var = sum((r - mean) ** 2 for r in flat) / len(flat)
    std = var ** 0.5
    if std < eps:
        return [[0.0] * n for n in num_tokens]

    out = []
    for scores, ends, n in zip(step_scores, step_token_ends, num_tokens):
        adv = [0.0] * n
        # Suffix sum: add each step's normalised reward to tokens [0, end].
        delta = [0.0] * (n + 1)
        for r, e in zip(scores, ends):
            e = min(max(e, 0), n - 1) if n else 0
            delta[e] += (r - mean) / std
        running = 0.0
        for t in range(n - 1, -1, -1):
            running += delta[t]
            adv[t] = running
        out.append(adv)
    return out


def char_ends_to_token_ends(char_ends: Sequence[int], token_ids: Sequence[int], tokenizer,
                            num_tokens: Optional[int] = None) -> List[int]:
    """Map step-end character offsets in the decoded completion to token indices.

    Binary-searches the smallest k with len(decode(ids[:k+1])) >= char_end, so
    the cost is O(S log T) decodes. This doesn't need tokenizer offset mappings
    and avoids the retokenisation mismatch that comes from round-tripping text.
    """
    n = num_tokens if num_tokens is not None else len(token_ids)
    cache: Dict[int, int] = {}

    def dec_len(k: int) -> int:
        if k not in cache:
            cache[k] = len(tokenizer.decode(list(token_ids[:k]), skip_special_tokens=True))
        return cache[k]

    ends = []
    for c in char_ends:
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if dec_len(mid + 1) >= c:
                hi = mid
            else:
                lo = mid + 1
        ends.append(lo)
    return ends


def step_char_ends(verdict: StepVerdict, text_len: int) -> List[int]:
    """Char offset at which each step's credit lands (virtual steps -> end of text)."""
    return [s.span[1] if s.span is not None else text_len for s in verdict.steps]

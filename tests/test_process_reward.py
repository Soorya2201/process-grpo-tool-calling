import json

import pytest

from tau_rlvr.process_reward import (
    StepLabel,
    aggregate,
    char_ends_to_token_ends,
    parse_tool_calls_with_spans,
    process_reward_func,
    process_token_advantages,
    verify_steps,
)

S = {"name": "get_order_status", "arguments": {"order_id": "ORD-1"}}
R = {"name": "refund_order", "arguments": {"order_id": "ORD-1"}}
E = {"name": "exchange_item", "arguments": {"order_id": "ORD-1", "new_item_details": "black"}}
GT = [S, R]


def labels(calls, gt=GT, wrap=None):
    text = json.dumps(calls) if wrap is None else wrap(json.dumps(calls))
    return [s.label for s in verify_steps(text, gt).steps]


def test_spans_point_at_each_element():
    text = 'ok: [ {"name": "a"} , {"name": "b", "arguments": {"x": [1, 2]}} ] bye'
    p = parse_tool_calls_with_spans(text)
    assert [text[a:b] for a, b in p.spans] == ['{"name": "a"}', '{"name": "b", "arguments": {"x": [1, 2]}}']
    assert not p.strict


def test_strict_allows_whitespace_and_fence():
    assert parse_tool_calls_with_spans('  [{"name": "a"}]\n').strict
    assert parse_tool_calls_with_spans('```json\n[{"name": "a"}]\n```').strict


def test_parser_skips_invalid_bracket_and_falls_back_to_object():
    p = parse_tool_calls_with_spans('see [note] then {"name": "a", "arguments": {}}')
    assert p.calls == [{"name": "a", "arguments": {}}]


def test_parser_is_fast_on_long_garbage():
    import time
    text = "[" * 3000 + " not json"
    t = time.time()
    assert not parse_tool_calls_with_spans(text).ok
    assert time.time() - t < 2.0


def test_gold_is_exact_and_scores_one():
    v = verify_steps(json.dumps(GT), GT)
    assert v.exact and v.scores == [1.0, 1.0]
    assert process_reward_func([json.dumps(GT)], ground_truth_tools=[GT]) == [1.0]


@pytest.mark.parametrize("calls,expected", [
    ([S, S], [StepLabel.CORRECT, StepLabel.REDUNDANT, StepLabel.MISSING]),
    ([S], [StepLabel.CORRECT, StepLabel.MISSING]),
    ([R, S], [StepLabel.OUT_OF_ORDER, StepLabel.CORRECT]),
    ([S, R, E], [StepLabel.CORRECT, StepLabel.CORRECT, StepLabel.HALLUCINATED]),
    ([S, {"name": "refund_order", "arguments": {"order_id": "ORD-2"}}],
     [StepLabel.CORRECT, StepLabel.WRONG_ENTITY]),
    ([S, {"name": "refund_order", "arguments": {}}], [StepLabel.CORRECT, StepLabel.WRONG_ENTITY]),
])
def test_step_labels(calls, expected):
    assert labels(calls) == expected


def test_wrong_non_identifier_arg_is_partial_credit():
    bad = {"name": "exchange_item", "arguments": {"order_id": "ORD-1", "new_item_details": "red"}}
    steps = verify_steps(json.dumps([S, bad]), [S, E]).steps
    assert steps[1].label is StepLabel.WRONG_ARGS
    assert -0.5 < steps[1].score < 0


def test_identifier_case_sensitive_other_args_not():
    ok = {"name": "exchange_item", "arguments": {"order_id": "ORD-1", "new_item_details": "BLACK "}}
    assert labels([S, ok], [S, E]) == [StepLabel.CORRECT, StepLabel.CORRECT]


def test_prose_wrapping_costs_but_keeps_step_credit():
    ls = labels(GT, wrap=lambda j: "Sure! " + j)
    assert ls == [StepLabel.CORRECT, StepLabel.CORRECT, StepLabel.NOT_STRICT]


def test_parse_failure():
    assert verify_steps("no json here", GT).steps[0].label is StepLabel.PARSE_FAILURE


def test_aggregate_modes():
    assert aggregate([1, -1], "min") == -1
    assert aggregate([1, -1], "mean") == 0
    assert aggregate([1, -1], "hybrid") == -0.5
    with pytest.raises(ValueError):
        aggregate([1], "bogus")


def test_trl_conversational_completion_format():
    c = [{"role": "assistant", "content": json.dumps(GT)}]
    assert process_reward_func([c], ground_truth_tools=[GT]) == [1.0]


# ---- token-level advantages ----

def test_process_advantages_credit_only_flows_backwards():
    # completion 0: good step (ends tok 2), bad step (ends tok 5). completion 1: two good steps.
    adv = process_token_advantages([[1.0, -1.0], [1.0, 1.0]], [[2, 5], [2, 5]], [6, 6])
    a0, a1 = adv
    # tokens of the bad step (3..5) are negative; tokens of the good first step see good + bad
    assert all(x < 0 for x in a0[3:6])
    assert a0[0] == pytest.approx(a0[2]) and a0[0] > a0[3]
    assert all(x > 0 for x in a1)
    # same first step, different futures: first-step tokens differ only by the later step
    assert a1[0] > a0[0]


def test_process_advantages_zero_when_group_identical():
    assert process_token_advantages([[1.0], [1.0]], [[1], [1]], [3, 3]) == [[0.0] * 3] * 2


def test_process_advantages_handles_empty_completion():
    adv = process_token_advantages([[1.0], [-1.0]], [[0], [0]], [0, 2])
    assert adv[0] == [] and len(adv[1]) == 2


class _CharTok:
    """1 token == 1 char tokenizer stub."""
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_char_to_token_ends_identity_tokenizer():
    text = '[{"a":1},{"b":2}]'
    ids = [ord(c) for c in text]
    p = parse_tool_calls_with_spans(text)
    ends = char_ends_to_token_ends([b for _, b in p.spans], ids, _CharTok())
    assert ends == [b - 1 for _, b in p.spans]

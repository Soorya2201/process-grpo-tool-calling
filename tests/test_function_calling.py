"""Tagged (<tool_call>) parsing, order-free matching, no-call references, the binary
baseline reward, and the ToolACE call-list parser."""

import json

from tau_rlvr.process_reward import (
    StepLabel,
    binary_reward_func,
    parse_tool_calls_with_spans,
    unordered_process_reward_func,
    verify_steps,
)
from tau_rlvr.toolace import parse_call_list

A = {"name": "Timezones", "arguments": {"timezone": "Dubai"}}
B = {"name": "Timezones", "arguments": {"timezone": "Tokyo"}}


def tagged(*calls, prefix=""):
    return prefix + "\n".join(f"<tool_call>\n{json.dumps(c)}\n</tool_call>" for c in calls)


def test_tagged_parse_is_strict_and_spans_point_at_json():
    text = tagged(A, B)
    p = parse_tool_calls_with_spans(text)
    assert p.strict and p.calls == [A, B]
    assert [json.loads(text[s:e]) for s, e in p.spans] == [A, B]


def test_tagged_parse_with_prose_is_not_strict():
    p = parse_tool_calls_with_spans(tagged(A, prefix="Sure, here you go:\n"))
    assert p.calls == [A] and not p.strict


def test_double_encoded_arguments_are_decoded():
    c = {"name": "Timezones", "arguments": json.dumps({"timezone": "Dubai"})}
    assert parse_tool_calls_with_spans(tagged(c)).calls == [A]


def test_unordered_matching_accepts_any_order():
    assert verify_steps(tagged(B, A), [A, B], ordered=False, require_tags=True).exact
    ordered = verify_steps(tagged(B, A), [A, B], ordered=True)
    assert StepLabel.OUT_OF_ORDER in [s.label for s in ordered.steps]


def test_unordered_matching_pairs_same_name_calls_by_arguments():
    wrong = {"name": "Timezones", "arguments": {"timezone": "Paris"}}
    v = verify_steps(tagged(B, wrong), [A, B], ordered=False, require_tags=True)
    assert [s.label for s in v.steps] == [StepLabel.CORRECT, StepLabel.WRONG_ARGS]


def test_require_tags_marks_bare_json_not_strict():
    v = verify_steps(json.dumps([A]), [A], ordered=False, require_tags=True)
    assert not v.exact and StepLabel.NOT_STRICT in [s.label for s in v.steps]


def test_empty_reference_rewards_making_no_call():
    assert verify_steps("Which city do you mean?", [], ordered=False).exact
    v = verify_steps(tagged(A), [], ordered=False)
    assert not v.exact and v.steps[0].label is StepLabel.HALLUCINATED


def test_binary_reward_is_all_or_nothing():
    gt = json.dumps([A, B])
    outs = [tagged(B, A), tagged(A), tagged(A, B, prefix="ok "), "no call"]
    assert binary_reward_func(outs, ground_truth_tools=[gt] * 4) == [1.0, 0.0, 0.0, 0.0]


def test_process_reward_gives_partial_credit_where_binary_gives_zero():
    gt = json.dumps([A, B])
    half, none = tagged(A), "no call"
    p = unordered_process_reward_func([half, none], ground_truth_tools=[gt, gt])
    assert binary_reward_func([half, none], ground_truth_tools=[gt, gt]) == [0.0, 0.0]
    assert p[0] > p[1]


def test_parse_call_list_handles_spaces_quotes_and_nesting():
    s = '[Get Hot Topics(string_range="today, now", n=3), x-y(z=[1, 2], w={"k": true}, f=False)]'
    assert parse_call_list(s) == [
        {"name": "Get Hot Topics", "arguments": {"string_range": "today, now", "n": 3}},
        {"name": "x-y", "arguments": {"z": [1, 2], "w": {"k": True}, "f": False}},
    ]
    assert parse_call_list("I need your city first.") is None
    assert parse_call_list("[A()]") == [{"name": "A", "arguments": {}}]

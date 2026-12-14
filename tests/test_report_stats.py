"""The report's aggregates must equal tau_rlvr.bfcl.summarize, and its bootstrap must be centred
on the observed difference."""

import importlib.util
import random
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
spec = importlib.util.spec_from_file_location("report", Path(__file__).parents[1] / "scripts/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def _fake_run(p_correct: float, seed: int):
    rng = random.Random(seed)
    sizes = {c: 20 + 7 * i for i, c in enumerate(report.CATS)}
    return {c: {f"{c}_{j}": float(rng.random() < p_correct) for j in range(n)} for c, n in sizes.items()}


def test_metrics_match_bfcl_summarize():
    from tau_rlvr.bfcl import summarize
    run = _fake_run(0.6, 0)
    per_cat = {c: [{"valid": bool(v)} for v in run[c].values()] for c in report.CATS}
    want = summarize(per_cat)
    acc = {c: sum(run[c].values()) / len(run[c]) for c in report.CATS}
    got = report.bfcl_metrics(acc, {c: len(run[c]) for c in report.LIVE})
    for m in ("non_live_ast", "live_ast", "ast_mean"):
        assert got[m] == pytest.approx(want[m])


def test_identical_arms_give_zero_difference():
    runs = [_fake_run(0.6, s) for s in range(3)]
    t = report.hierarchical_bootstrap(runs, runs, n=500)
    for m in report.METRICS:
        assert t[m]["diff"] == 0 and t[m]["ci95"] == [0.0, 0.0]


def test_better_arm_is_detected_and_ci_contains_point_estimate():
    xs = [_fake_run(0.5, s) for s in range(3)]
    ys = [_fake_run(0.8, 10 + s) for s in range(3)]
    t = report.hierarchical_bootstrap(xs, ys, n=2000)
    for m in ("non_live_ast", "live_ast", "ast_mean"):
        lo, hi = t[m]["ci95"]
        assert lo <= t[m]["diff"] <= hi and lo > 0 and t[m]["p_le_0"] < 0.01
    assert len(report.seed_paired(xs, ys, "ast_mean")) == 3

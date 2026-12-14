"""The sweep gate must block the failure seen on the first CARC sweep (flat rewards, no gradient,
~9 min/step) and pass a healthy pilot."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("preflight", Path(__file__).parents[1] / "scripts/preflight.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def _pilot(tmp_path, name, reward_std, grad_norm, parse_fail, sec_per_step, n=10):
    run = tmp_path / name
    run.mkdir()
    hist = [{"loss": 0.01, "reward_std": reward_std, "grad_norm": grad_norm,
             "steps/parse_failure": parse_fail} for _ in range(n)]
    hist.append({"train_runtime": sec_per_step * n})
    (run / "log_history.json").write_text(json.dumps(hist))
    return run


def _check(run):
    return preflight.check_pilot(run, max_steps=300, limit_h=7.0, eval_min=45, min_signal=0.5, max_parse_fail=0.5)


def test_healthy_pilot_passes(tmp_path):
    assert _check(_pilot(tmp_path, "ok", 0.3, 0.2, 0.1, 40)) == []


def test_first_sweep_failure_is_blocked(tmp_path):
    errs = _check(_pilot(tmp_path, "bad", 0.0, 0.0, 1.0, 530))
    text = " ".join(errs)
    assert "reward spread" in text and "gradient" in text and "parse failure" in text and "exceeds" in text


def test_slow_but_correct_pilot_is_blocked(tmp_path):
    assert any("exceeds" in e for e in _check(_pilot(tmp_path, "slow", 0.3, 0.2, 0.1, 90)))


def test_non_finite_loss_is_blocked(tmp_path):
    run = _pilot(tmp_path, "nan", 0.3, 0.2, 0.1, 40)
    hist = json.loads((run / "log_history.json").read_text())
    hist[0]["loss"] = float("nan")
    (run / "log_history.json").write_text(json.dumps(hist))
    assert any("non-finite" in e for e in _check(run))

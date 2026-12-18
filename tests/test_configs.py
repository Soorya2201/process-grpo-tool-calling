"""Every sweep line must point at a real config and a valid arm, and every config must give
TRL a batch it accepts. Catches typos before they reach the cluster queue."""

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
SWEEPS = sorted((ROOT / "carc/sweeps").glob("*.txt"))
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def _arms(task):
    pytest.importorskip("trl")
    spec = importlib.util.spec_from_file_location("train", ROOT / "scripts/train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    return set(train.arms(task)) | {"base"}


@pytest.mark.parametrize("sweep", SWEEPS, ids=lambda p: p.name)
def test_sweep_lines_are_runnable(sweep):
    lines = [ln.split() for ln in sweep.read_text().splitlines() if ln.strip()]
    assert lines
    seen = set()
    for cfg, algo, seed in lines:
        path = ROOT / cfg
        assert path.exists(), f"{sweep.name}: missing {cfg}"
        task = yaml.safe_load(path.read_text()).get("task", "retail")
        assert algo in _arms(task), f"{sweep.name}: {algo} is not an arm of task {task}"
        assert int(seed) >= 0
        assert (cfg, algo, seed) not in seen, f"{sweep.name}: duplicate line {cfg} {algo} {seed}"
        seen.add((cfg, algo, seed))


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_config_batch_shapes(cfg):
    c = yaml.safe_load(cfg.read_text())
    t = c["train"]
    G = t["num_generations"]
    assert G >= 2, "GRPO needs at least 2 generations per prompt"
    assert t.get("prompts_per_step", 1) >= 1 and t.get("gradient_accumulation_steps", 1) >= 1
    if c.get("task") == "toolace":
        assert c["eval"]["max_new_tokens"] >= t["max_completion_length"]
        assert t["max_prompt_length"] + t["max_completion_length"] <= 32768

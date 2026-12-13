import random

import pytest

from tau_rlvr.credit_assignment import (
    Episode,
    Transition,
    compute_advantages,
    discounted_returns,
    gigpo_step_advantages,
    mc_value_fn,
    outcome_advantages,
)
from tau_rlvr.credit_bench import rollout_from, run
from tau_rlvr.retail_env import NoisyOraclePolicy, RetailEnv, make_task, run_episode


def ep(keys, outcome):
    trs = [Transition(k) for k in keys]
    trs[-1].reward = outcome
    return Episode(trs)


def test_discounted_returns():
    assert discounted_returns([0, 0, 1], 0.5) == [0.25, 0.5, 1.0]


def test_outcome_broadcasts_and_is_zero_mean():
    adv = outcome_advantages([ep("ab", 1), ep("ab", 0)])
    assert adv[0] == [pytest.approx(1.0, rel=1e-4)] * 2 and adv[1] == [pytest.approx(-1.0, rel=1e-4)] * 2


def test_gigpo_compares_only_within_shared_states():
    # both pass through 'a'; they diverge at 'a' -> b (win) vs a -> c (loss)
    group = [ep(["a", "b"], 1.0), ep(["a", "c"], 0.0)]
    st = gigpo_step_advantages(group, gamma=1.0)
    assert st[0][0] > 0 > st[1][0]          # the shared anchor state separates them
    assert st[0][1] == 0 and st[1][1] == 0  # singletons: nothing to compare


def test_vine_localises_the_drop():
    values = {"s0": 0.8, "s1": 0.8, "s2": 0.0, "s3": 0.0}
    group = [ep(["s0", "s1", "s2", "s3"], 0.0)]
    adv = compute_advantages("vine", group, value_fn=lambda tr: values[tr.state_key])[0]
    assert min(range(4), key=lambda t: adv[t]) == 1   # s1 -> s2 lost all the value
    assert adv[0] == 0 and adv[2] == 0


def test_unknown_estimator():
    with pytest.raises(ValueError):
        compute_advantages("nope", [ep("a", 1)])


def test_mc_value_on_real_env_detects_point_of_no_return():
    rng = random.Random(0)
    policy = NoisyOraclePolicy(p_fatal=0.0, p_benign=0.0)
    task = make_task(rng, n_intents=2)
    r = run_episode(RetailEnv(task), policy, rng, record_states=True)
    vf = mc_value_fn(lambda snap, s: rollout_from(policy, snap, s), k=2)
    assert vf(Transition(r["steps"][0]["state_key"], 0.0, r["steps"][0]["snapshot"])) == 1.0


def test_benchmark_vine_beats_outcome_on_long_horizon():
    row = run([8], tasks=6, group=8, vine_k=4, seed=0)[0]
    assert row["vine_top1"] > 3 * row["outcome_top1"]
    assert row["gigpo_top1"] >= row["outcome_top1"]


def test_vine_values_are_identical_across_processes():
    """Regression: seeds came from hash(state_key), which is salted per process."""
    import os
    import subprocess
    import sys

    code = ("import random; from tau_rlvr.credit_bench import rollout_from; "
            "from tau_rlvr.credit_assignment import mc_value_fn, Transition; "
            "from tau_rlvr.retail_env import NoisyOraclePolicy, RetailEnv, make_task; "
            "env = RetailEnv(make_task(random.Random(0), n_intents=2)); p = NoisyOraclePolicy(0.2, 0.2); "
            "v = mc_value_fn(lambda s, sd: rollout_from(p, s, sd), k=16); "
            "print(v(Transition('state-a', 0.0, env.clone())), v(Transition(('t', 3), 0.0, env.clone())))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": str(s)}).stdout for s in (1, 2, 3)}
    assert len(outs) == 1

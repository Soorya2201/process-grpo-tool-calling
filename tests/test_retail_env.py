import random

from tau_rlvr.retail_env import NoisyOraclePolicy, RetailEnv, make_task, oracle_action, run_episode


def test_oracle_solves_every_horizon():
    rng = random.Random(0)
    for n in (1, 3, 10, 32):
        for reveal in (False, True):
            task = make_task(rng, n_intents=n, reveal_ids_upfront=reveal)
            ep = run_episode(RetailEnv(task), lambda e, r: oracle_action(e), rng)
            assert ep["outcome"] == 1.0 and ep["fatal_step"] is None
            assert len(ep["steps"]) <= task.horizon


def test_write_without_lookup_is_recoverable_policy_error():
    task = make_task(random.Random(1), n_intents=1, reveal_ids_upfront=True)
    env = RetailEnv(task)
    it = task.intents[0]
    tool = {"refund": "refund_order", "cancel": "cancel_order", "exchange": "exchange_item"}[it.action]
    res = env.step({"name": tool, "arguments": {"order_id": it.order_id, "new_item_details": "x"}})
    assert res.info["error"] == "policy" and res.info["reachable"]
    assert env.db == task.orders


def test_wrong_order_write_is_irreversible():
    task = make_task(random.Random(2), n_intents=1, n_distractors=2)
    env = RetailEnv(task)
    distractor = next(k for k in task.orders if k != task.intents[0].order_id
                      and task.orders[k]["status"] == "delivered")
    env.step({"name": "get_order_status", "arguments": {"order_id": distractor}})
    res = env.step({"name": "refund_order", "arguments": {"order_id": distractor}})
    assert res.info["error"] is None and not res.info["reachable"]


def test_ending_early_fails():
    env = RetailEnv(make_task(random.Random(3), n_intents=2))
    res = env.step({"name": "end_conversation", "arguments": {}})
    assert res.done and res.reward == 0.0 and not res.info["reachable"]


def test_invalid_action_does_not_crash_or_change_state():
    env = RetailEnv(make_task(random.Random(4)))
    key = env.state_key()
    res = env.step(None)
    assert res.info["error"] == "invalid_action" and env.state_key() == key


def test_clone_is_independent():
    env = RetailEnv(make_task(random.Random(5), reveal_ids_upfront=True))
    c = env.clone()
    c.step(oracle_action(c))
    assert env.state_key() != c.state_key() and env.t == 0


def test_fatal_step_is_first_unreachable_step():
    rng = random.Random(6)
    task = make_task(rng, n_intents=4)
    for _ in range(50):
        ep = run_episode(RetailEnv(task), NoisyOraclePolicy(p_fatal=0.1), rng)
        if ep["fatal_step"] is not None:
            f = ep["fatal_step"]
            assert all(s["reachable"] for s in ep["steps"][:f]) and ep["outcome"] == 0.0

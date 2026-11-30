"""
Blame-localisation benchmark for long-horizon credit assignment.

Question: an agent fails at the end of a T-step episode. Does the advantage
estimator put the blame on the step that actually caused the failure?

Setup
-----
* `retail_env` tasks with N intents (horizon ~4N steps).
* A noisy-oracle policy that makes recoverable slips (p_benign) and rare
  irreversible ones (p_fatal, scaled with horizon to keep success ~50%).
* For every failed episode the ground truth is its *point of no return*: the
  first step after which the goal DB state is unreachable (`goal_reachable()`).
* Groups of G episodes per task, exactly as GRPO would sample them.

Metrics (over failed episodes that have a point of no return)
-------------------------------------------------------------
* top1      : argmin_t A[t] is the fatal step (ties split credit evenly)
* blame@f   : share of the episode's negative advantage mass on the fatal step
* chance    : 1 / T, the expected top1 of an estimator with no information

Run:  python experiments/credit_assignment_bench.py [--quick] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from credit_assignment import Episode, Transition, compute_advantages, mc_value_fn  # noqa: E402
from retail_env import NoisyOraclePolicy, RetailEnv, make_task, run_episode  # noqa: E402


def rollout_from(policy, snapshot: RetailEnv, seed: int) -> float:
    env = snapshot.clone()
    rng = random.Random(seed)
    done = env.ended or env.t >= env.task.horizon
    while not done:
        done = env.step(policy(env, rng)).done
    return float(env.success())


def localisation(adv: List[float], fatal: int, rng: random.Random) -> Dict[str, float]:
    lo = min(adv)
    ties = [t for t, a in enumerate(adv) if abs(a - lo) < 1e-9]
    top1 = (1.0 / len(ties)) if fatal in ties else 0.0
    neg = [max(0.0, -a) for a in adv]
    mass = sum(neg)
    blame = neg[fatal] / mass if mass > 0 else 1.0 / len(adv)
    return {"top1": top1, "blame": blame}


def run(n_intents_list: List[int], tasks: int, group: int, vine_k: int, seed: int) -> List[Dict]:
    rows = []
    for n in n_intents_list:
        rng = random.Random(seed + n)
        approx_T = 4 * n + 1
        policy = NoisyOraclePolicy(p_fatal=0.6 / approx_T, p_benign=0.15)
        value_fn = mc_value_fn(lambda snap, s: rollout_from(policy, snap, s), k=vine_k, seed=seed)

        acc = {name: {"top1": 0.0, "blame": 0.0} for name in ("outcome", "return_to_go", "gigpo", "vine")}
        n_failed, lens, succ, chance = 0, [], [], 0.0
        t0 = time.time()
        for _ in range(tasks):
            task = make_task(rng, n_intents=n)
            raw = [run_episode(RetailEnv(task), policy, rng, record_states=True) for _ in range(group)]
            eps = [Episode([Transition(s["state_key"], s["reward"], s["snapshot"]) for s in r["steps"]])
                   for r in raw]
            succ += [r["outcome"] for r in raw]
            lens += [len(r["steps"]) for r in raw]
            if len({r["outcome"] for r in raw}) < 2:
                continue  # GRPO gets zero signal from an all-same group; skip as GRPO would
            advs = {name: compute_advantages(name, eps, gamma=0.95, value_fn=value_fn) for name in acc}
            for i, r in enumerate(raw):
                if r["outcome"] == 0.0 and r["fatal_step"] is not None:
                    n_failed += 1
                    chance += 1.0 / len(r["steps"])
                    for name in acc:
                        m = localisation(advs[name][i], r["fatal_step"], rng)
                        acc[name]["top1"] += m["top1"]
                        acc[name]["blame"] += m["blame"]
        row = {"n_intents": n, "mean_T": sum(lens) / len(lens), "success": sum(succ) / len(succ),
               "failed_eps": n_failed, "chance_top1": chance / max(n_failed, 1),
               "seconds": round(time.time() - t0, 1)}
        for name, m in acc.items():
            row[f"{name}_top1"] = m["top1"] / max(n_failed, 1)
            row[f"{name}_blame"] = m["blame"] / max(n_failed, 1)
        rows.append(row)
        print(_fmt_row(row), flush=True)
    return rows


HEADER = (f"{'N':>3} {'T':>6} {'succ':>5} {'fails':>5} {'chance':>7} | "
          f"{'outcome':>8} {'rtg':>8} {'gigpo':>8} {'vine':>8}   (top-1 / blame@fatal)")


def _fmt_row(r: Dict) -> str:
    cell = lambda k: f"{r[k + '_top1']:.2f}/{r[k + '_blame']:.2f}"
    return (f"{r['n_intents']:>3} {r['mean_T']:>6.1f} {r['success']:>5.2f} {r['failed_eps']:>5} "
            f"{r['chance_top1']:>7.3f} | {cell('outcome'):>8} {cell('return_to_go'):>8} "
            f"{cell('gigpo'):>8} {cell('vine'):>8}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small run for CI / smoke testing")
    ap.add_argument("--tasks", type=int, default=24)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--vine_k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=str, default=None)
    a = ap.parse_args()
    ns = [1, 4] if a.quick else [1, 2, 4, 8, 16, 32]
    tasks = 6 if a.quick else a.tasks
    print(HEADER)
    rows = run(ns, tasks, a.group, a.vine_k, a.seed)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()

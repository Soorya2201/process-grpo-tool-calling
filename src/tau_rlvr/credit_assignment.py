"""
Turn-level credit assignment for multi-turn agentic RL from sparse outcome rewards.

The problem: an episode of T tool calls ends with one bit (did the final DB
match the goal?). Which of the T actions deserves the blame? Each estimator
below turns a *group* of G episodes for the same task (the GRPO setting) into
per-step advantages A[i][t]. They differ in bias, variance and extra compute:

  estimator          extra rollouts   idea
  -----------------  ---------------  ----------------------------------------------
  outcome (GRPO)     0                (R_i - mean R) / std R, same for every step.
                                      Unbiased at the episode level but carries no
                                      within-episode information: every step of a
                                      failed episode gets identical blame.
  return_to_go       0                gamma-discounted return-to-go, group-normalised.
                                      With a terminal-only reward this is just
                                      gamma^(T-t) R: a recency prior, not credit.
  gigpo              0                Group-in-Group PO (Feng et al., 2025). Finds
                                      *anchor states* that several episodes in the
                                      group visited and compares the discounted
                                      returns of what each did from there. Episode
                                      advantage + omega * step advantage. Free, but
                                      each anchor comparison is a 1-sample Q estimate.
  vine               K per step       VinePPO (Kazemnejad et al., 2024). Resets the
                                      environment to each visited state and runs K
                                      Monte-Carlo continuations to estimate V(s_t), then
                                      A_t = r_t + gamma V(s_{t+1}) - V(s_t). Low bias,
                                      sharp localisation; costs K*T rollouts per episode,
                                      cheap in a simulator but expensive with an LLM.

All functions are framework-free (lists of floats) so they can be unit-tested
and reused by any trainer; `multiturn_trainer.py` maps them onto tokens.
"""

from __future__ import annotations

import math
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

Advantages = List[List[float]]


@dataclass
class Transition:
    state_key: Hashable          # hashable env state *before* the action
    reward: float = 0.0          # per-step env reward (terminal-only for tau-bench)
    snapshot: object = None      # optional resettable env copy (needed for VinePPO)


@dataclass
class Episode:
    transitions: List[Transition] = field(default_factory=list)

    @property
    def outcome(self) -> float:
        return sum(t.reward for t in self.transitions)

    def __len__(self) -> int:
        return len(self.transitions)


def _mean_std(xs: Sequence[float]) -> Tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _normalise(x: float, mean: float, std: float, eps: float, scale: bool) -> float:
    return (x - mean) / (std + eps) if scale else (x - mean)


def discounted_returns(rewards: Sequence[float], gamma: float) -> List[float]:
    out, g = [0.0] * len(rewards), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def outcome_advantages(group: Sequence[Episode], eps: float = 1e-6,
                       scale: bool = True) -> Advantages:
    """Trajectory-level GRPO: one normalised scalar, broadcast to every step."""
    mean, std = _mean_std([ep.outcome for ep in group])
    return [[_normalise(ep.outcome, mean, std, eps, scale)] * len(ep) for ep in group]


def return_to_go_advantages(group: Sequence[Episode], gamma: float = 0.95,
                            eps: float = 1e-6) -> Advantages:
    rtg = [discounted_returns([t.reward for t in ep.transitions], gamma) for ep in group]
    mean, std = _mean_std([g for gs in rtg for g in gs])
    return [[_normalise(g, mean, std, eps, True) for g in gs] for gs in rtg]


def gigpo_step_advantages(group: Sequence[Episode], gamma: float = 0.95,
                          eps: float = 1e-6, scale: bool = True) -> Advantages:
    """Step-level half of GiGPO: group every (episode, step) by its anchor state
    and normalise discounted returns within each anchor group. States visited
    only once get 0, since there's nothing to compare against."""
    rtg = [discounted_returns([t.reward for t in ep.transitions], gamma) for ep in group]
    buckets: Dict[Hashable, List[Tuple[int, int]]] = defaultdict(list)
    for i, ep in enumerate(group):
        for t, tr in enumerate(ep.transitions):
            buckets[tr.state_key].append((i, t))

    adv = [[0.0] * len(ep) for ep in group]
    for members in buckets.values():
        if len(members) < 2:
            continue
        mean, std = _mean_std([rtg[i][t] for i, t in members])
        if std < eps:
            continue
        for i, t in members:
            adv[i][t] = _normalise(rtg[i][t], mean, std, eps, scale)
    return adv


def gigpo_advantages(group: Sequence[Episode], gamma: float = 0.95, omega: float = 1.0,
                     eps: float = 1e-6) -> Advantages:
    """GiGPO = episode-level (outcome) advantage + omega * step-level anchor advantage."""
    ep_adv = outcome_advantages(group, eps)
    st_adv = gigpo_step_advantages(group, gamma, eps)
    return [[a + omega * b for a, b in zip(ea, sa)] for ea, sa in zip(ep_adv, st_adv)]


ValueFn = Callable[[Transition], float]


def vine_advantages(group: Sequence[Episode], value_fn: ValueFn, gamma: float = 1.0,
                    normalise: bool = True, eps: float = 1e-6) -> Advantages:
    """VinePPO-style: A_t = r_t + gamma * V(s_{t+1}) - V(s_t), with V(s_T) = 0.

    `value_fn(transition)` should return an MC estimate of the expected return
    from that transition's pre-action state (see `mc_value_fn`). Values are cached
    per state_key, so states revisited across the group are estimated once.
    """
    cache: Dict[Hashable, float] = {}

    def v(tr: Transition) -> float:
        if tr.state_key not in cache:
            cache[tr.state_key] = value_fn(tr)
        return cache[tr.state_key]

    raw: Advantages = []
    for ep in group:
        vals = [v(tr) for tr in ep.transitions] + [0.0]
        raw.append([tr.reward + gamma * vals[t + 1] - vals[t] for t, tr in enumerate(ep.transitions)])
    if not normalise:
        return raw
    # Scale only (no mean shift): the TD advantages already have the right sign,
    # and shifting would turn "nothing changed" steps into blame.
    _, std = _mean_std([a for row in raw for a in row])
    return [[a / (std + eps) for a in row] for row in raw]


def mc_value_fn(rollout: Callable[[object, int], float], k: int = 8,
                seed: int = 0) -> ValueFn:
    """Build a VinePPO value function: V(s) = mean of k rollouts from snapshot(s).

    `rollout(snapshot, seed) -> return` must not mutate the snapshot (clone it).
    """
    def value(tr: Transition) -> float:
        if tr.snapshot is None:
            raise ValueError("vine credit assignment needs Transition.snapshot")
        # zlib.crc32, not hash(): str hashing is salted per process (PYTHONHASHSEED),
        # which made the Monte-Carlo seeds, and so the results, differ between runs.
        h = zlib.crc32(repr(tr.state_key).encode())
        return sum(rollout(tr.snapshot, seed * 1_000_003 + h + j) for j in range(k)) / k
    return value


ESTIMATORS = ("outcome", "return_to_go", "gigpo", "vine")


def compute_advantages(name: str, group: Sequence[Episode], *, gamma: float = 0.95,
                       omega: float = 1.0, value_fn: Optional[ValueFn] = None) -> Advantages:
    if name == "outcome":
        return outcome_advantages(group)
    if name == "return_to_go":
        return return_to_go_advantages(group, gamma)
    if name == "gigpo":
        return gigpo_advantages(group, gamma, omega)
    if name == "vine":
        if value_fn is None:
            raise ValueError("vine requires value_fn")
        return vine_advantages(group, value_fn, gamma=1.0)
    raise ValueError(f"unknown estimator {name!r}; choose from {ESTIMATORS}")

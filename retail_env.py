"""
A deterministic, resettable, multi-turn retail environment in the style of tau-bench.

Why build one: the single-turn setup (emit the whole JSON plan at once) never
sees an observation, so there is no credit-assignment problem to solve. Real
tau-bench is an agent loop: the policy acts, a tool or a simulated user
answers, and the episode is scored by comparing the **final database state** to
the goal state. This module reproduces that contract with a scripted user so
rollouts are cheap, exactly reproducible and snapshot-able, which the
credit-assignment estimators in `credit_assignment.py` need.

Episode structure
-----------------
A user has N intents (refund / cancel / exchange), each on a different order,
plus distractor orders. Per intent the agent usually needs to ask for the order
ID, look the order up, perform the write, and report back, so the horizon is
about 4N steps. `make_task(n_intents=32)` gives ~130-step episodes.

Recoverable vs irreversible mistakes
------------------------------------
* Policy-violating writes (no prior lookup, wrong order status) return an error
  and change nothing, so they're recoverable.
* A write on the wrong order, the wrong kind of write, or ending the
  conversation early mutates state and can't be undone.

`goal_reachable()` tells which side of that line the episode is on. The first
step where it flips to False is the episode's *point of no return*, the ground
truth that `experiments/credit_assignment_bench.py` uses to score how well each
estimator localises blame.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

ITEMS = ["wireless headphones", "mechanical keyboard", "running shoes", "coffee maker",
         "smartwatch", "desk lamp", "laptop stand", "webcam", "backpack", "monitor"]
COLORS = ["black", "blue", "red", "white", "green"]
NAMES = ["Alice", "Charlie", "Diana", "Fiona", "Marcus", "Priya", "Kenji", "Lena"]

SYSTEM_PROMPT = (
    "You are a retail customer-support agent. Each turn, output exactly ONE JSON object "
    '{"name": <tool>, "arguments": {...}} and nothing else.\n'
    "Tools:\n"
    "- get_order_status(order_id): look up an order. Required before any change to it.\n"
    "- refund_order(order_id): refund a DELIVERED order.\n"
    "- cancel_order(order_id): cancel a PROCESSING order.\n"
    "- exchange_item(order_id, new_item_details): exchange a DELIVERED order.\n"
    "- respond(message): say something to the customer (e.g. ask for an order ID, confirm completion).\n"
    "- end_conversation(): only once the customer has nothing else to ask.\n"
    "Only act on the order the customer is asking about."
)

WRITE_TOOLS = {"refund_order", "cancel_order", "exchange_item"}
_ASK_ID_RE = re.compile(r"\b(order\s*(id|number|#)|id)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Intent:
    order_id: str
    action: str                      # refund | cancel | exchange
    details: Optional[str] = None    # exchange target


def _goal_of(order: Dict[str, Any], intent: Intent) -> Dict[str, Any]:
    out = dict(order)
    if intent.action == "refund":
        out["status"] = "refunded"
    elif intent.action == "cancel":
        out["status"] = "cancelled"
    elif intent.action == "exchange":
        out["status"] = "exchange_requested"
        out["exchanged_for"] = intent.details
    return out


@dataclass
class Task:
    task_id: str
    user: str
    orders: Dict[str, Dict[str, Any]]
    intents: List[Intent]
    reveal_ids_upfront: bool = False

    def goal_db(self) -> Dict[str, Dict[str, Any]]:
        goal = {k: dict(v) for k, v in self.orders.items()}
        for it in self.intents:
            goal[it.order_id] = _goal_of(goal[it.order_id], it)
        return goal

    @property
    def horizon(self) -> int:
        """Generous step budget: ~4 steps per intent plus slack for recovery."""
        return 5 * len(self.intents) + 6


def make_task(rng: random.Random, n_intents: int = 2, n_distractors: int = 2,
              reveal_ids_upfront: bool = False) -> Task:
    used: set = set()

    def new_id() -> str:
        while True:
            oid = f"ORD-{rng.randint(100000, 999999)}"
            if oid not in used:
                used.add(oid)
                return oid

    orders: Dict[str, Dict[str, Any]] = {}
    intents: List[Intent] = []
    for _ in range(n_intents):
        oid = new_id()
        action = rng.choice(["refund", "cancel", "exchange"])
        status = "processing" if action == "cancel" else "delivered"
        orders[oid] = {"item": rng.choice(ITEMS), "status": status, "exchanged_for": None}
        intents.append(Intent(oid, action, rng.choice(COLORS) if action == "exchange" else None))
    for k in range(n_distractors):  # both statuses so every wrong write is executable
        orders[new_id()] = {"item": rng.choice(ITEMS),
                            "status": "delivered" if k % 2 == 0 else "processing",
                            "exchanged_for": None}
    return Task(task_id=f"T{rng.randint(0, 10**9):09d}", user=rng.choice(NAMES), orders=orders,
                intents=intents, reveal_ids_upfront=reveal_ids_upfront)


@dataclass
class StepResult:
    observation: Dict[str, str]      # chat message: {"role": "tool"|"user", "content": ...}
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


class RetailEnv:
    """Gym-style: reset() -> first user message; step(action_dict) -> StepResult."""

    def __init__(self, task: Task):
        self.task = task
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self) -> Dict[str, str]:
        self.db = {k: dict(v) for k, v in self.task.orders.items()}
        self.goal = self.task.goal_db()
        self.verified: set = set()
        self.intent_idx = 0
        self.revealed = self.task.reveal_ids_upfront
        self.user_finished = False
        self.ended = False
        self.t = 0
        return {"role": "user", "content": self._describe_intent()}

    def clone(self) -> "RetailEnv":
        """Cheap snapshot for Monte-Carlo branch rollouts (VinePPO-style)."""
        c = RetailEnv.__new__(RetailEnv)
        c.task = self.task
        c.db = {k: dict(v) for k, v in self.db.items()}
        c.goal = self.goal
        c.verified = set(self.verified)
        c.intent_idx, c.revealed = self.intent_idx, self.revealed
        c.user_finished, c.ended, c.t = self.user_finished, self.ended, self.t
        return c

    # -- state introspection ------------------------------------------------
    def state_key(self) -> Tuple:
        """Hashable environment state, used as the GiGPO anchor state. It leaves
        out the step counter on purpose: a redundant lookup returns the agent
        to the *same* state, so loops become comparable anchor groups."""
        db = tuple(sorted((k, v["status"], v["exchanged_for"]) for k, v in self.db.items()))
        return (db, tuple(sorted(self.verified)), self.intent_idx, self.revealed,
                self.user_finished, self.ended)

    def success(self) -> bool:
        return self.user_finished and self.db == self.goal

    def goal_reachable(self) -> bool:
        if self.ended and not self.success():
            return False
        initial = self.task.orders
        return all(self.db[k] == initial[k] or self.db[k] == self.goal[k] for k in self.db)

    def current_intent(self) -> Optional[Intent]:
        return self.task.intents[self.intent_idx] if self.intent_idx < len(self.task.intents) else None

    def _intent_done(self, it: Intent) -> bool:
        return self.db[it.order_id] == self.goal[it.order_id]

    # -- user simulator ------------------------------------------------------
    def _describe_intent(self) -> str:
        it = self.current_intent()
        if it is None:
            return "That's everything, thank you!"
        item = self.task.orders[it.order_id]["item"]
        ref = f" (order {it.order_id})" if self.revealed else ""
        opener = f"Hi, I'm {self.task.user}. " if self.intent_idx == 0 else "One more thing: "
        ask = {"refund": f"my {item}{ref} arrived broken, I'd like a refund.",
               "cancel": f"please cancel my {item}{ref}, I don't need it anymore.",
               "exchange": f"I want to exchange my {item}{ref} for the {it.details} one."}[it.action]
        return opener + ask

    def _user_reply(self, message: str) -> str:
        it = self.current_intent()
        if it is None:
            self.user_finished = True
            return "That's everything, thank you!"
        if self._intent_done(it):
            self.intent_idx += 1
            self.revealed = self.task.reveal_ids_upfront
            if self.current_intent() is None:
                self.user_finished = True
            return self._describe_intent()
        if not self.revealed and _ASK_ID_RE.search(message or ""):
            self.revealed = True
            return f"Sure, it's {it.order_id}."
        return "Sorry, that's not what I asked for. " + self._describe_intent()

    # -- tools ---------------------------------------------------------------
    def step(self, action: Optional[Dict[str, Any]]) -> StepResult:
        if self.ended:
            raise RuntimeError("step() after episode end")
        self.t += 1
        info: Dict[str, Any] = {"error": None}
        name = action.get("name") if isinstance(action, dict) else None
        args = action.get("arguments") if isinstance(action, dict) else None
        args = args if isinstance(args, dict) else {}

        if name is None:
            obs = {"role": "tool", "content": json.dumps(
                {"error": 'invalid action: output one JSON object {"name": ..., "arguments": {...}}'})}
            info["error"] = "invalid_action"
        elif name == "respond":
            obs = {"role": "user", "content": self._user_reply(str(args.get("message", "")))}
        elif name == "end_conversation":
            self.ended = True
            obs = {"role": "user", "content": "[conversation ended]"}
        elif name == "get_order_status":
            oid = str(args.get("order_id", "")).strip()
            if oid in self.db:
                self.verified.add(oid)
                obs = {"role": "tool", "content": json.dumps({"order_id": oid, **self.db[oid]})}
            else:
                obs = {"role": "tool", "content": json.dumps({"error": f"order {oid!r} not found"})}
                info["error"] = "not_found"
        elif name in WRITE_TOOLS:
            obs, info["error"] = self._write(name, args)
        else:
            obs = {"role": "tool", "content": json.dumps({"error": f"unknown tool {name!r}"})}
            info["error"] = "unknown_tool"

        done = self.ended or self.t >= self.task.horizon
        reward = 1.0 if (done and self.success()) else 0.0
        info["reachable"] = self.goal_reachable()
        info["success"] = self.success()
        return StepResult(obs, reward, done, info)

    def _write(self, name: str, args: Dict[str, Any]) -> Tuple[Dict[str, str], Optional[str]]:
        oid = str(args.get("order_id", "")).strip()
        err = lambda msg, code: ({"role": "tool", "content": json.dumps({"error": msg})}, code)
        if oid not in self.db:
            return err(f"order {oid!r} not found", "not_found")
        if oid not in self.verified:
            return err("POLICY: look the order up with get_order_status before changing it", "policy")
        order = self.db[oid]
        need = {"refund_order": "delivered", "cancel_order": "processing", "exchange_item": "delivered"}[name]
        if order["status"] != need:
            return err(f"cannot {name} an order with status {order['status']!r}", "precondition")
        if name == "refund_order":
            order["status"] = "refunded"
        elif name == "cancel_order":
            order["status"] = "cancelled"
        else:
            details = str(args.get("new_item_details", "")).strip()
            if not details:
                return err("new_item_details is required", "bad_args")
            order["status"], order["exchanged_for"] = "exchange_requested", details
        return {"role": "tool", "content": json.dumps({"ok": True, "order_id": oid, **order})}, None


# ---------------------------------------------------------------------------
# Scripted policies (for credit-assignment experiments and tests; no LLM needed)
# ---------------------------------------------------------------------------

_WRITE_FOR = {"refund": "refund_order", "cancel": "cancel_order", "exchange": "exchange_item"}


def oracle_action(env: RetailEnv) -> Dict[str, Any]:
    """Optimal next action from any *reachable* state (recovers from benign errors)."""
    if env.user_finished:
        return {"name": "end_conversation", "arguments": {}}
    it = env.current_intent()
    if it is None or env._intent_done(it):
        return {"name": "respond", "arguments": {"message": "All done. Anything else I can help with?"}}
    if not env.revealed:
        return {"name": "respond", "arguments": {"message": "Could you share your order ID?"}}
    if it.order_id not in env.verified:
        return {"name": "get_order_status", "arguments": {"order_id": it.order_id}}
    args: Dict[str, Any] = {"order_id": it.order_id}
    if it.action == "exchange":
        args["new_item_details"] = it.details
    return {"name": _WRITE_FOR[it.action], "arguments": args}


class NoisyOraclePolicy:
    """Oracle with injected mistakes: the controllable 'imperfect policy' used to
    benchmark credit assignment.

    p_benign: recoverable slip (redundant lookup / write before lookup / off-topic reply)
    p_fatal:  irreversible slip (write on a distractor, wrong write type, end early)
    """

    def __init__(self, p_fatal: float = 0.03, p_benign: float = 0.15):
        self.p_fatal, self.p_benign = p_fatal, p_benign

    def __call__(self, env: RetailEnv, rng: random.Random) -> Dict[str, Any]:
        u = rng.random()
        if u < self.p_fatal:
            return self._fatal(env, rng)
        if u < self.p_fatal + self.p_benign:
            return self._benign(env, rng)
        return oracle_action(env)

    @staticmethod
    def _distractors(env: RetailEnv) -> List[str]:
        intent_ids = {i.order_id for i in env.task.intents}
        return sorted(k for k, v in env.db.items() if k not in intent_ids and v == env.task.orders[k])

    @classmethod
    def _benign(cls, env: RetailEnv, rng: random.Random) -> Dict[str, Any]:
        it = env.current_intent()
        choice = rng.randrange(4)
        if choice == 0 and env.verified:
            return {"name": "get_order_status", "arguments": {"order_id": rng.choice(sorted(env.verified))}}
        if choice == 1 and it is not None and env.revealed and it.order_id not in env.verified:
            return {"name": _WRITE_FOR[it.action], "arguments": {"order_id": it.order_id,
                                                                 "new_item_details": it.details or ""}}
        if choice == 2 and cls._distractors(env):  # looking at the wrong order is harmless...
            return {"name": "get_order_status", "arguments": {"order_id": rng.choice(cls._distractors(env))}}
        return {"name": "respond", "arguments": {"message": "Let me look into that for you."}}

    @classmethod
    def _fatal(cls, env: RetailEnv, rng: random.Random) -> Dict[str, Any]:
        it = env.current_intent()
        if it is None or env.user_finished:
            return oracle_action(env)
        options = []
        for oid in cls._distractors(env):  # ...acting on it is not
            if oid in env.verified:
                tool = "refund_order" if env.db[oid]["status"] == "delivered" else "cancel_order"
                options.append({"name": tool, "arguments": {"order_id": oid}})
        if env.revealed and it.order_id in env.verified and it.action != "cancel":
            wrong = "exchange_item" if it.action == "refund" else "refund_order"
            options.append({"name": wrong, "arguments": {"order_id": it.order_id, "new_item_details": "red"}})
        options.append({"name": "end_conversation", "arguments": {}})
        return rng.choice(options)


def run_episode(env: RetailEnv, policy, rng: random.Random,
                record_states: bool = False) -> Dict[str, Any]:
    """Roll a scripted policy to termination. Returns per-step records."""
    env.reset()
    steps: List[Dict[str, Any]] = []
    done = False
    while not done:
        snap = env.clone() if record_states else None
        key = env.state_key()
        action = policy(env, rng)
        res = env.step(action)
        steps.append({"state_key": key, "snapshot": snap, "action": action,
                      "reward": res.reward, "reachable": res.info["reachable"]})
        done = res.done
    fatal = next((t for t, s in enumerate(steps) if not s["reachable"]), None)
    return {"steps": steps, "outcome": float(env.success()), "fatal_step": fatal}

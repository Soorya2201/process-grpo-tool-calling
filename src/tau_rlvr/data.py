"""Single-turn tool-calling tasks in the tau-bench retail style.

The model reads one customer message and must output the full plan as a JSON
array of tool calls. Every task has an exact reference plan, so the reward is
verifiable by a program.

What makes the tasks non-trivial for a small model:
* 1-3 requests per message, each on a different order, in the order mentioned.
* Policy: every write (refund / cancel / exchange) must be preceded by a
  `get_order_status` lookup on the same order.
* Decoy orders: the message can mention another order the customer does NOT
  want touched ("my other order ORD-... is fine"). Acting on it is a
  wrong-entity error.
* Exchanges carry an argument (the colour) that must be copied exactly.

Splits are separated by phrasing, not only by random IDs: `test_heldout` uses
request templates, openers and decoy sentences that never appear in training,
so a model that memorised the training templates gets no credit there.
"""

from __future__ import annotations

import json
import random
from typing import Dict, List, Sequence

SYSTEM_PROMPT = (
    "You are a retail customer-support agent. Read the customer's message and output the "
    "complete sequence of tool calls that resolves it, as a JSON array of objects "
    '{"name": <tool>, "arguments": {...}}. Output only the JSON array, no other text.\n'
    "Tools:\n"
    "- get_order_status(order_id): look up an order.\n"
    "- refund_order(order_id): refund an order.\n"
    "- cancel_order(order_id): cancel an order that has not shipped.\n"
    "- exchange_item(order_id, new_item_details): exchange an item; new_item_details is the "
    "colour the customer wants.\n"
    "Rules: call get_order_status on an order before refunding, cancelling or exchanging it. "
    "Handle requests in the order the customer gives them. Never act on an order the customer "
    "does not ask you to change."
)

TOOLS = ["get_order_status", "refund_order", "cancel_order", "exchange_item"]
ITEMS = ["wireless headphones", "mechanical keyboard", "running shoes", "coffee maker",
         "smartwatch", "desk lamp", "laptop stand", "webcam", "backpack", "monitor"]
COLORS = ["black", "blue", "red", "white", "green", "grey"]
NAMES = ["Alice", "Charlie", "Diana", "Fiona", "Marcus", "Priya", "Kenji", "Lena", "Omar", "Sofia"]

# {oid}, {item}, {color} are filled in. Each action has disjoint train / held-out phrasings.
TEMPLATES: Dict[str, Dict[str, List[str]]] = {
    "status": {
        "train": [
            "where is my {item} (order {oid})?",
            "can you check the status of order {oid}?",
            "order {oid} hasn't arrived yet, what's going on?",
            "I'd like an update on my {item}, order {oid}.",
        ],
        "heldout": [
            "has order {oid} shipped?",
            "any tracking news for {oid}? It's the {item}.",
        ],
    },
    "refund": {
        "train": [
            "my {item} from order {oid} arrived damaged, I want a refund.",
            "please refund order {oid}.",
            "I was charged twice for order {oid}, refund it please.",
            "the {item} (order {oid}) stopped working, I want my money back.",
        ],
        "heldout": [
            "order {oid} came broken. Money back, please.",
            "I'd like to return the {item} in {oid} for a full refund.",
        ],
    },
    "cancel": {
        "train": [
            "please cancel order {oid}, I don't need it anymore.",
            "I ordered the {item} by mistake, cancel order {oid}.",
            "cancel {oid} before it ships, please.",
            "I changed my mind about the {item}, please cancel order {oid}.",
        ],
        "heldout": [
            "stop order {oid} from shipping, I no longer want it.",
            "can you call off my {item} order, {oid}?",
        ],
    },
    "exchange": {
        "train": [
            "the {item} in order {oid} is the wrong colour, I want it in {color}.",
            "can I exchange order {oid} for the {color} one?",
            "please swap my {item} (order {oid}) for a {color} one.",
            "I'd like order {oid} exchanged for {color}.",
        ],
        "heldout": [
            "order {oid}: could you send the {item} in {color} instead?",
            "I'd prefer {color} for the {item} in {oid}. Exchange it please.",
        ],
    },
}
OPENERS = {
    "train": ["Hi, I'm {name}.", "Hello,", "Hi there.", "Hey, {name} here."],
    "heldout": ["Good morning, this is {name}.", "Hi support team,"],
}
JOINERS = {"train": [" Also, ", " And ", " Then, "], "heldout": [" One more thing: ", " Separately, "]}
DECOYS = {
    "train": [" My other order {oid} is fine, leave it alone.",
              " (Order {oid} is a different purchase and is fine.)"],
    "heldout": [" Please don't touch {oid}, that one is OK."],
}

WRITE_TOOL = {"refund": "refund_order", "cancel": "cancel_order", "exchange": "exchange_item"}
SPLITS = ("train", "val", "test_iid", "test_heldout")


def _plan_for(action: str, oid: str, color: str) -> List[dict]:
    lookup = {"name": "get_order_status", "arguments": {"order_id": oid}}
    if action == "status":
        return [lookup]
    args = {"order_id": oid}
    if action == "exchange":
        args["new_item_details"] = color
    return [lookup, {"name": WRITE_TOOL[action], "arguments": args}]


def make_task(rng: random.Random, phrasing: str = "train", max_requests: int = 3,
              decoy_prob: float = 0.35) -> dict:
    """One task: {'messages', 'ground_truth_tools', 'n_requests', 'has_decoy'}."""
    used = set()

    def new_id() -> str:
        while True:
            oid = f"ORD-{rng.randint(100000, 999999)}"
            if oid not in used:
                used.add(oid)
                return oid

    n = rng.choices(range(1, max_requests + 1), weights=[4, 4, 2][:max_requests])[0]
    parts, plan = [], []
    for _ in range(n):
        action = rng.choice(list(TEMPLATES))
        oid, item, color = new_id(), rng.choice(ITEMS), rng.choice(COLORS)
        text = rng.choice(TEMPLATES[action][phrasing]).format(oid=oid, item=item, color=color)
        parts.append(text[0].upper() + text[1:])
        plan += _plan_for(action, oid, color)

    def lower_first(p: str) -> str:
        return p if p.startswith(("I ", "I'")) else p[0].lower() + p[1:]

    opener = rng.choice(OPENERS[phrasing]).format(name=rng.choice(NAMES))
    body = lower_first(parts[0]) if opener.endswith(",") else parts[0]
    for p in parts[1:]:
        body += rng.choice(JOINERS[phrasing]) + lower_first(p)
    has_decoy = rng.random() < decoy_prob
    if has_decoy:
        body += rng.choice(DECOYS[phrasing]).format(oid=new_id())
    user = f"{opener} {body}"
    return {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "ground_truth_tools": plan,
        "n_requests": n,
        "has_decoy": has_decoy,
    }


def make_split(split: str, n: int, seed: int = 0) -> List[dict]:
    """Deterministic split. Seeds are offset per split so IDs never collide in practice."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS}")
    rng = random.Random(f"{seed}-{split}")
    phrasing = "heldout" if split == "test_heldout" else "train"
    return [make_task(rng, phrasing) for _ in range(n)]


def to_prompt_dataset(tasks: Sequence[dict], tokenizer):
    """HF Dataset with a chat-templated `prompt` string, as TRL's GRPOTrainer expects."""
    import datasets

    rows = [{
        "prompt": tokenizer.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True),
        "ground_truth_tools": json.dumps(t["ground_truth_tools"]),
    } for t in tasks]
    return datasets.Dataset.from_list(rows)

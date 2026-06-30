"""
Dataset preparation: loads real tau2-bench traces and generates synthetic retail tasks.

Synthetic tasks include concrete `arguments` dicts in ground_truth_tools so that
argument_fidelity_reward_func receives a non-empty target to score against.
"""

import random
import datasets
from datasets import load_dataset

RETAIL_SYSTEM_PROMPT = (
    "You are an AI customer support assistant for a retail company. "
    "You have access to the following tools:\n"
    "- get_order_status(order_id: str): Returns the current status and details of an order.\n"
    "- refund_order(order_id: str): Initiates a refund for the specified order.\n"
    "- exchange_item(order_id: str, new_item_details: str): Initiates an exchange for an item.\n"
    "Analyze the user's request and output the correct sequence of tool calls as a JSON array."
)

_FIRST_NAMES = ["Alice", "Soorya", "Charlie", "Diana", "Sabesh", "Fiona", "Marcus", "Priya"]
_ITEMS = [
    "wireless headphones", "mechanical keyboard", "running shoes",
    "coffee maker", "smartwatch", "desk lamp", "laptop stand", "webcam",
]

# Each issue maps to a list of tool-call templates.
# The order_id placeholder is filled at generation time.
_ISSUES = [
    (
        "arrived damaged, I need a refund",
        [
            {"name": "get_order_status", "arguments": {"order_id": "__ORDER_ID__"}},
            {"name": "refund_order",      "arguments": {"order_id": "__ORDER_ID__"}},
        ],
    ),
    (
        "hasn't arrived yet, can you check the status?",
        [
            {"name": "get_order_status", "arguments": {"order_id": "__ORDER_ID__"}},
        ],
    ),
    (
        "is the wrong color, I wanted black instead",
        [
            {"name": "get_order_status", "arguments": {"order_id": "__ORDER_ID__"}},
            {"name": "exchange_item",    "arguments": {"order_id": "__ORDER_ID__", "new_item_details": "black"}},
        ],
    ),
    (
        "was charged twice to my account, please refund the duplicate",
        [
            {"name": "get_order_status", "arguments": {"order_id": "__ORDER_ID__"}},
            {"name": "refund_order",      "arguments": {"order_id": "__ORDER_ID__"}},
        ],
    ),
    (
        "stopped working after one week, I want a replacement",
        [
            {"name": "get_order_status", "arguments": {"order_id": "__ORDER_ID__"}},
            {"name": "exchange_item",    "arguments": {"order_id": "__ORDER_ID__", "new_item_details": "replacement"}},
        ],
    ),
]


def generate_synthetic_tau2_task(tokenizer) -> dict:
    name = random.choice(_FIRST_NAMES)
    item = random.choice(_ITEMS)
    order_id = f"ORD-{random.randint(100000, 999999)}"
    issue_text, tool_templates = random.choice(_ISSUES)

    # Substitute the concrete order_id into each tool's arguments
    ground_truth = [
        {
            "name": t["name"],
            "arguments": {
                k: (order_id if v == "__ORDER_ID__" else v)
                for k, v in t["arguments"].items()
            },
        }
        for t in tool_templates
    ]

    user_content = (
        f"Hi, my name is {name}. I recently ordered a {item} "
        f"(Order #{order_id}), but it {issue_text}."
    )
    messages = [
        {"role": "system", "content": RETAIL_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return {"prompt": prompt_text, "ground_truth_tools": ground_truth}


def prepare_dataset(tokenizer, num_samples: int = 500, mode: str = "both", val_ratio: float = 0.2):
    print(f"Preparing {num_samples} tasks in '{mode}' mode...")
    real_list = []

    if mode in ["real", "both"]:
        real_ds = load_dataset("Jarrodbarnes/tau2-sft-v4-dataset", split="train")

        def format_for_grpo(example):
            prompt_msgs = example.get("prompt", [])
            # next() with a default prevents StopIteration on malformed rows
            system_msg = next(
                (m["content"] for m in prompt_msgs if m.get("role") == "system"), ""
            )
            user_msg = next(
                (m["content"] for m in prompt_msgs if m.get("role") == "user"), ""
            )
            if not system_msg or not user_msg:
                return {"prompt": "", "ground_truth_tools": []}

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_msg},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            gt_tools = [
                item for item in example.get("completion", [])
                if isinstance(item, dict) and "name" in item
            ]
            return {"prompt": prompt_text, "ground_truth_tools": gt_tools}

        real_ds = (
            real_ds
            .map(format_for_grpo)
            .select_columns(["prompt", "ground_truth_tools"])
            .filter(lambda ex: len(ex["prompt"]) > 0)
        )
        real_list = list(real_ds)
        random.shuffle(real_list)

    if mode == "real":
        final_data = real_list[:num_samples]
    elif mode == "synthetic":
        final_data = [generate_synthetic_tau2_task(tokenizer) for _ in range(num_samples)]
    elif mode == "both":
        half = num_samples // 2
        real_part  = real_list[:half]
        synth_part = [generate_synthetic_tau2_task(tokenizer) for _ in range(num_samples - half)]
        final_data = real_part + synth_part
        random.shuffle(final_data)
    else:
        raise ValueError(f"Invalid mode '{mode}'. Choose from: real, synthetic, both.")

    val_size   = max(1, int(len(final_data) * val_ratio))
    train_data = final_data[:-val_size]
    val_data   = final_data[-val_size:]
    print(f"  -> Train: {len(train_data)} samples, Val: {len(val_data)} samples")

    return datasets.Dataset.from_list(train_data), datasets.Dataset.from_list(val_data)

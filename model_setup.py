"""
Model setup: loads Qwen2.5-7B-Instruct in 4-bit NF4 QLoRA configuration.

Exports MODEL_ID so evaluation and benchmark modules stay in sync with the
training model without hardcoding the string in multiple places.
"""

import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def make_bnb_config() -> BitsAndBytesConfig:
    """Canonical 4-bit NF4 quantization config. Import this in eval modules
    so all model loads use an identical quant regime (critical for fair A/B)."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def load_model_and_tokenizer():
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Loading tokenizer for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    # LEFT padding is required for decoder-only models during batched generation.
    # Right-padding places pad tokens after real content, corrupting attention masks
    # in GRPO's batched rollouts.
    tokenizer.padding_side = "left"

    print("Loading base model in 4-bit NF4 precision...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        quantization_config=make_bnb_config(),
    )

    model.gradient_checkpointing_enable()

    print("Applying LoRA adapters...")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, tokenizer

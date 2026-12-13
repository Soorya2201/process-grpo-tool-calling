"""Load a causal LM with LoRA adapters.

On CUDA the base model is loaded in 4-bit NF4 (QLoRA) by default, or in bf16
with `quantize=False`. On Apple Silicon (MPS) and CPU, where bitsandbytes is
unavailable, it is loaded unquantised in float32.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_bnb_config():
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def load_tokenizer(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"   # batched generation with a decoder-only model
    return tok


def load_base_model(model_id: str, device: Optional[str] = None, quantize: Optional[bool] = None):
    device = device or pick_device()
    quantize = (device == "cuda") if quantize is None else quantize
    if quantize:
        return AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", quantization_config=make_bnb_config())
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)


def load_model_and_tokenizer(model_id: str, lora_r: int = 16, lora_alpha: int = 32,
                             lora_dropout: float = 0.05, target_modules: Sequence[str] = LORA_TARGETS,
                             gradient_checkpointing: bool = False, device: Optional[str] = None,
                             quantize: Optional[bool] = None) -> Tuple[torch.nn.Module, object]:
    tokenizer = load_tokenizer(model_id)
    model = load_base_model(model_id, device=device, quantize=quantize)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    peft_config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=list(target_modules), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, tokenizer

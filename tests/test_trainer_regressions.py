"""Regression tests for failures seen on the first CARC sweep (job 16141733).

Each test pins one root cause on a tiny CPU model, so it fails locally before any GPU
time is spent:

* logits kwarg      : TRL 0.15.2 passes `logits_to_keep`, which transformers 4.48 drops;
                      the model then built vocab-sized logits for every prompt token (OOM).
* KV cache          : sampling in train mode with gradient checkpointing turns the cache
                      off, so every new token re-encoded the whole prompt (~40x slower).
* learning signal   : when rewards differ inside a group the update must be non-zero.
"""

import inspect
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
peft = pytest.importorskip("peft")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
GT = [{"name": "get_order_status", "arguments": {"order_id": "ORD-1"}}]


@pytest.fixture(scope="module")
def tok():
    try:
        t = AutoTokenizer.from_pretrained(TINY)
    except Exception as e:  # offline
        pytest.skip(f"cannot load {TINY}: {e}")
    t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def _lora_model():
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_pretrained(TINY, torch_dtype=torch.float32)
    cfg = peft.LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    return peft.get_peft_model(m, cfg)


def _trainer(tok, tmp_path, reward_funcs, checkpointing=False, **kw):
    from datasets import Dataset
    from trl import GRPOConfig

    from tau_rlvr.process_grpo_trainer import ProcessGRPOTrainer

    model = _lora_model()
    if checkpointing:
        model.enable_input_require_grads()
    ds = Dataset.from_list([{"prompt": f"Order ORD-{i}. Call a tool:", "ground_truth_tools": json.dumps(GT)}
                            for i in range(8)])
    args = GRPOConfig(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=4, num_generations=4,
                      max_completion_length=12, learning_rate=1e-3, logging_steps=1, report_to="none",
                      use_cpu=True, save_strategy="no", seed=0, gradient_checkpointing=checkpointing,
                      gradient_checkpointing_kwargs={"use_reentrant": False})
    return ProcessGRPOTrainer(model=model, processing_class=tok, reward_funcs=reward_funcs, args=args,
                              train_dataset=ds, **kw)


def test_logits_kwarg_is_accepted_by_installed_transformers():
    from transformers import Qwen2ForCausalLM

    from tau_rlvr.process_grpo_trainer import _LOGITS_KWARG
    assert _LOGITS_KWARG in inspect.signature(Qwen2ForCausalLM.forward).parameters


def test_per_token_logps_only_materialise_completion_logits(tok, tmp_path):
    from tau_rlvr.process_reward import binary_reward_func
    tr = _trainer(tok, tmp_path, [binary_reward_func])
    model = tr.model
    ids = tok(["a prompt with quite a few tokens in it then completion"], return_tensors="pt")["input_ids"]
    mask = torch.ones_like(ids)
    k = 4
    shapes = []
    h = model.get_output_embeddings().register_forward_hook(lambda m, i, o: shapes.append(o.shape[1]))
    with torch.no_grad():
        got = tr._get_per_token_logps(model, ids, mask, k)
        h.remove()
        full = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, -k - 1:-1], -1)
    want = full.gather(-1, ids[:, -k:].unsqueeze(-1)).squeeze(-1)
    assert shapes[0] == k + 1, f"lm_head ran on {shapes[0]} positions, expected {k + 1}"
    assert got.shape == (1, k)
    assert torch.allclose(got, want, atol=1e-5)


def test_sampling_uses_kv_cache_with_gradient_checkpointing(tok, tmp_path):
    from tau_rlvr.process_reward import binary_reward_func
    tr = _trainer(tok, tmp_path, [binary_reward_func], checkpointing=True)
    lengths = []
    emb = tr.model.get_input_embeddings()
    h = emb.register_forward_hook(lambda m, i, o: lengths.append(i[0].shape[1]))
    tr.train()
    h.remove()
    # With the cache, decoding feeds one new token per forward; without it, the whole sequence.
    assert lengths.count(1) >= 5, f"generation never decoded incrementally: {sorted(set(lengths))[:10]}"
    assert tr.model.training, "model must be back in train mode after sampling"


@pytest.mark.parametrize("process_coef", [0.0, 1.0])
def test_update_is_nonzero_when_group_rewards_differ(tok, tmp_path, process_coef):
    from tau_rlvr.process_reward import unordered_process_reward_func

    def varied(completions, **kw):          # distinct rewards inside every group
        return [float(i % 4) for i in range(len(completions))]

    funcs = [varied] if process_coef == 0.0 else [varied, unordered_process_reward_func]
    tr = _trainer(tok, tmp_path, funcs, process_coef=process_coef, ordered=False, require_tags=True)
    tr.train()
    rows = [h for h in tr.state.log_history if "loss" in h]
    assert rows and all(h["reward_std"] > 0 for h in rows)
    assert all(h["grad_norm"] > 0 for h in rows), [h["grad_norm"] for h in rows]

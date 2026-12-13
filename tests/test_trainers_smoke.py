"""End-to-end smoke tests on a tiny real Qwen2 checkpoint (CPU, ~1 min).

Skipped automatically when torch / trl / peft aren't installed or the model
can't be downloaded. Run: pytest tests/test_trainers_smoke.py -q
"""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
peft = pytest.importorskip("peft")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
GT = [{"name": "get_order_status", "arguments": {"order_id": "ORD-1"}},
      {"name": "refund_order", "arguments": {"order_id": "ORD-1"}}]


@pytest.fixture(scope="module")
def tok():
    try:
        t = AutoTokenizer.from_pretrained(TINY)
    except Exception as e:  # offline
        pytest.skip(f"cannot load {TINY}: {e}")
    t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def _model():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(TINY, torch_dtype=torch.float32)


def _lora(model):
    cfg = peft.LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    return peft.get_peft_model(model, cfg)


# --------------------------------------------------------------------------- process GRPO

def test_step_token_ends_with_real_tokenizer(tok):
    from tau_rlvr.process_reward import char_ends_to_token_ends, step_char_ends, verify_steps
    text = "Sure: " + json.dumps(GT)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    v = verify_steps(text, GT)
    ends = char_ends_to_token_ends(step_char_ends(v, len(text)), ids, tok)
    for step, e in zip(v.steps, ends):
        c = step.span[1] if step.span else len(text)
        assert len(tok.decode(ids[: e + 1])) >= c          # token e covers the step end
        assert e == 0 or len(tok.decode(ids[:e])) < c      # ...and is the first that does


def test_process_grpo_trains_with_dense_advantages(tok, tmp_path):
    from datasets import Dataset
    from trl import GRPOConfig

    from tau_rlvr.process_grpo_trainer import ProcessGRPOTrainer
    from tau_rlvr.process_reward import process_reward_func

    ds = Dataset.from_list([{"prompt": "Refund order ORD-1. Output JSON tool calls:",
                             "ground_truth_tools": GT}] * 8)
    args = GRPOConfig(output_dir=str(tmp_path), per_device_train_batch_size=4, num_generations=4,
                      max_completion_length=24, max_steps=2, learning_rate=1e-3, logging_steps=1,
                      report_to="none", use_cpu=True, save_strategy="no", seed=0)
    model = _model()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    seen = {}

    class Spy(ProcessGRPOTrainer):
        def _process_step_data(self, completion_ids, completion_mask, references):
            # Force one completion in each group to be gold so the dense path is exercised.
            gold = torch.tensor(tok(json.dumps(GT), add_special_tokens=False)["input_ids"])
            completion_ids = completion_ids.clone()
            completion_mask = completion_mask.clone()
            w = min(len(gold), completion_ids.size(1))
            completion_ids[0, :w] = gold[:w]
            completion_mask[0, :] = 0
            completion_mask[0, :w] = 1
            return super()._process_step_data(completion_ids, completion_mask, references)

        def compute_loss(self, model, inputs, **kw):
            seen["adv_shape"] = tuple(inputs["advantages"].shape)
            seen["adv_rows_vary"] = bool((inputs["advantages"].std(dim=1) > 0).any())
            loss = super().compute_loss(model, inputs, **kw)
            assert torch.isfinite(loss)
            return loss

    trainer = Spy(model=model, processing_class=tok, reward_funcs=[process_reward_func],
                  args=args, train_dataset=ds)
    assert trainer.generation_config.top_k == 0, "sampling must not truncate (on-policy)"
    trainer.train()
    assert len(seen["adv_shape"]) == 2, "advantages must be per-token (B, T)"
    assert seen["adv_rows_vary"], "process advantages should vary within a completion"
    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters())
    logged = {k for row in trainer.state.log_history for k in row}
    assert any(k.startswith("steps/") for k in logged)


# --------------------------------------------------------------------------- multi-turn

def _mt_trainer(tok, **over):
    from tau_rlvr.multiturn_trainer import MultiTurnConfig, MultiTurnGRPOTrainer
    cfg = MultiTurnConfig(num_iterations=1, tasks_per_iteration=1, group_size=3, max_intents=1,
                          max_new_tokens=12, micro_batch_size=2, learning_rate=1e-3, eval_every=0,
                          save_every=0, reveal_ids_upfront=True, **over)
    return MultiTurnGRPOTrainer(_lora(_model()), tok, cfg)


def test_left_padded_logps_match_unpadded(tok):
    from tau_rlvr.multiturn_trainer import _Turn
    tr = _mt_trainer(tok)
    tr.model.eval()
    turns = [_Turn(tok("short prompt")["input_ids"], tok(" a b")["input_ids"]),
             _Turn(tok("a much longer prompt with more tokens in it")["input_ids"], tok(" c")["input_ids"])]
    with torch.no_grad():
        batched, mask = tr._forward_logps(tr.model, turns)
        for i, t in enumerate(turns):
            single, _ = tr._forward_logps(tr.model, [t])
            n = len(t.completion_ids)
            assert torch.allclose(batched[i, -n:], single[0, -n:], atol=1e-4)
            assert mask[i].sum() == n


def test_update_changes_lora_and_respects_advantage_sign(tok):
    from tau_rlvr.multiturn_trainer import _Turn
    tr = _mt_trainer(tok, beta=0.04, ppo_epochs=2)
    p, c = tok("ctx")["input_ids"], tok(' {"name": "respond"}')["input_ids"]
    with torch.no_grad():
        before, _ = tr._forward_logps(tr.model, [_Turn(p, c)])
    for _ in range(3):
        stats = tr._update([_Turn(p, c, advantage=1.0)])
    with torch.no_grad():
        after, _ = tr._forward_logps(tr.model, [_Turn(p, c)])
    assert all(map(lambda v: v == v, stats.values()))  # no NaNs
    assert after.sum() > before.sum(), "positive advantage must raise the completion's log-prob"


@pytest.mark.parametrize("credit", ["gigpo", "vine", "outcome"])
def test_multiturn_train_step_runs(tok, credit):
    tr = _mt_trainer(tok, credit=credit, vine_k=2)
    m = tr.train_step()
    assert 0.0 <= m["success"] <= 1.0 and m["turns"] >= 1
    ev = tr.evaluate(n_tasks=2)
    assert 0.0 <= ev["eval_success"] <= 1.0


def test_process_grpo_with_gradient_checkpointing_and_accumulation(tok, tmp_path):
    """Regression: reentrant checkpointing with frozen base weights + LoRA dropped the graph."""
    from datasets import Dataset
    from trl import GRPOConfig

    from tau_rlvr.process_grpo_trainer import ProcessGRPOTrainer
    from tau_rlvr.process_reward import unordered_process_reward_func

    model = _lora(_model())
    model.enable_input_require_grads()
    ds = Dataset.from_list([{"prompt": "hi", "ground_truth_tools": json.dumps(GT)}] * 8)
    args = GRPOConfig(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=4, num_generations=4,
                      gradient_accumulation_steps=2, max_completion_length=16, gradient_checkpointing=True,
                      gradient_checkpointing_kwargs={"use_reentrant": False}, use_cpu=True, report_to="none",
                      logging_steps=1, save_strategy="no")
    trainer = ProcessGRPOTrainer(model=model, processing_class=tok, reward_funcs=[unordered_process_reward_func],
                                 args=args, train_dataset=ds, process_coef=1.0, ordered=False, require_tags=True)
    trainer.train()
    logged = [h for h in trainer.state.log_history if "loss" in h]
    assert logged and all("steps/correct" in h and "task_success" in h for h in logged)

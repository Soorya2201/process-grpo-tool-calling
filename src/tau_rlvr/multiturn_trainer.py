"""
Multi-turn agentic RL: group rollouts in `retail_env`, turn-level credit
assignment, and a clipped policy-gradient update on the assistant tokens of each turn.

    for each iteration:
        sample tasks; roll out G episodes per task      (batched generation, all episodes in lockstep)
        A[i][t] = credit_assignment(group)                 (outcome | gigpo | vine | return_to_go)
        every token of turn t in episode i gets A[i][t]
        loss = -sum_tokens min(r*A, clip(r)*A) - beta*KL  /  total tokens

Design decisions
----------------
* **Turn-level, not trajectory-level, samples.** Each assistant turn is trained on
  its own context (system + history up to that turn). Observation tokens (tool
  results, user replies) are never trained on: the policy doesn't produce them,
  so gradients through them would teach the model to predict the environment.
* **Token-level loss normalisation** over the whole batch (DAPO / Dr. GRPO), so
  long episodes aren't down-weighted per token and short failures don't dominate.
* **Reference model via `disable_adapter()`** when the policy is a PEFT model: the
  KL anchor costs no extra GPU memory in QLoRA.
* **Correct position ids under left padding** (cumsum of the attention mask), which
  plain `forward(attention_mask=...)` calls get wrong for padded rows.
* **On-policy sampling**: an explicit GenerationConfig (no top-k, no repetition
  penalty), because the checkpoint's defaults would sample from a different
  distribution than the one the gradient is computed on.
* **VinePPO with an LLM**: the unique states of an iteration are expanded into
  K branches each and rolled out in one batched no-grad pass, so the K*T
  extra rollouts share generation batches.
"""

from __future__ import annotations

import inspect
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import GenerationConfig

from tau_rlvr.credit_assignment import ESTIMATORS, Episode, Transition, compute_advantages
from tau_rlvr.process_reward import parse_tool_calls_with_spans
from tau_rlvr.retail_env import SYSTEM_PROMPT, RetailEnv, Task, make_task


@dataclass
class MultiTurnConfig:
    num_iterations: int = 200
    tasks_per_iteration: int = 2
    group_size: int = 8
    min_intents: int = 1
    max_intents: int = 3
    reveal_ids_upfront: bool = False
    credit: str = "gigpo"                 # one of credit_assignment.ESTIMATORS
    gamma: float = 0.95
    gigpo_omega: float = 1.0
    vine_k: int = 4
    learning_rate: float = 1e-5
    beta: float = 0.04                    # KL coefficient (k3 estimator)
    clip_eps: float = 0.2
    ppo_epochs: int = 1
    micro_batch_size: int = 4
    max_new_tokens: int = 96
    max_context_tokens: int = 3072
    temperature: float = 1.0
    top_p: float = 1.0
    max_grad_norm: float = 1.0
    seed: int = 0
    output_dir: str = "./qwen-taubench-multiturn"
    report_to: Optional[str] = None       # "wandb" to enable
    eval_every: int = 25
    eval_tasks: int = 32
    save_every: int = 50


@dataclass
class _Turn:
    prompt_ids: List[int]
    completion_ids: List[int]
    advantage: float = 0.0
    old_logps: Optional[torch.Tensor] = None
    ref_logps: Optional[torch.Tensor] = None


@dataclass
class _Rollout:
    env: RetailEnv
    messages: List[Dict[str, str]]
    record: bool = True
    turns: List[_Turn] = field(default_factory=list)
    transitions: List[Transition] = field(default_factory=list)
    invalid: int = 0
    done: bool = False


def parse_action(text: str) -> Optional[Dict[str, Any]]:
    parsed = parse_tool_calls_with_spans(text)
    if parsed.ok and isinstance(parsed.calls[0], dict) and "name" in parsed.calls[0]:
        return parsed.calls[0]
    return None


class MultiTurnGRPOTrainer:
    def __init__(self, model, tokenizer, config: MultiTurnConfig, ref_model=None):
        if config.credit not in ESTIMATORS:
            raise ValueError(f"credit must be one of {ESTIMATORS}")
        self.model, self.tok, self.cfg = model, tokenizer, config
        self.ref_model = ref_model
        self.use_adapter_as_ref = ref_model is None and hasattr(model, "disable_adapter")
        if ref_model is None and not self.use_adapter_as_ref and config.beta > 0:
            raise ValueError("beta > 0 needs a PEFT policy (adapter-disabled reference) or ref_model")
        self.device = next(model.parameters()).device
        self.rng = random.Random(config.seed)
        torch.manual_seed(config.seed)
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
        self._keep_kw = self._logits_to_keep_kwarg()
        self._wandb = None
        if config.report_to == "wandb":
            import wandb
            self._wandb = wandb.init(project="taubench-multiturn", config=asdict(config))

    # ------------------------------------------------------------------ utils
    def _logits_to_keep_kwarg(self) -> Optional[str]:
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        params = inspect.signature(base.forward).parameters
        for name in ("logits_to_keep", "num_logits_to_keep"):  # transformers >=4.50 / 4.45-4.49
            if name in params:
                return name
        return None

    def _render(self, messages: List[Dict[str, str]]) -> List[int]:
        ids = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        return ids[-self.cfg.max_context_tokens:]

    def _sample_task(self) -> Task:
        n = self.rng.randint(self.cfg.min_intents, self.cfg.max_intents)
        return make_task(self.rng, n_intents=n, reveal_ids_upfront=self.cfg.reveal_ids_upfront)

    # --------------------------------------------------------------- rollouts
    @torch.no_grad()
    def _generate(self, prompts: List[List[int]], greedy: bool) -> List[List[int]]:
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        L = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), L), pad, dtype=torch.long)
        attn = torch.zeros((len(prompts), L), dtype=torch.long)
        for i, p in enumerate(prompts):
            input_ids[i, L - len(p):] = torch.tensor(p)
            attn[i, L - len(p):] = 1
        # Explicit config: the checkpoint's generation_config (Qwen2.5: top_k=20,
        # repetition_penalty=1.05) would otherwise apply during sampling, while the
        # policy gradient uses the untruncated softmax, which biases the update off-policy.
        gen_cfg = GenerationConfig(
            max_new_tokens=self.cfg.max_new_tokens, pad_token_id=pad, eos_token_id=self.tok.eos_token_id,
            do_sample=not greedy, temperature=None if greedy else self.cfg.temperature,
            top_p=None if greedy else self.cfg.top_p, top_k=None if greedy else 0, repetition_penalty=1.0)
        out = self.model.generate(input_ids=input_ids.to(self.device), attention_mask=attn.to(self.device),
                                  generation_config=gen_cfg)[:, L:].tolist()
        comps = []
        for row in out:
            cut = next((j for j, t in enumerate(row) if t == self.tok.eos_token_id), None)
            comps.append(row[: cut + 1] if cut is not None else row)
        return comps

    def _run(self, rollouts: List[_Rollout], greedy: bool = False, snapshots: bool = False) -> None:
        """Step every rollout to termination, generating for all active ones in one batch."""
        was_training = self.model.training
        self.model.eval()
        try:
            while True:
                active = [r for r in rollouts if not r.done]
                if not active:
                    break
                prompts = [self._render(r.messages) for r in active]
                comps = self._generate(prompts, greedy)
                for r, p, c in zip(active, prompts, comps):
                    text = self.tok.decode(c, skip_special_tokens=True)
                    action = parse_action(text)
                    r.invalid += action is None
                    key = r.env.state_key()
                    snap = (r.env.clone(), list(r.messages)) if snapshots else None
                    res = r.env.step(action)
                    r.messages = r.messages + [{"role": "assistant", "content": text}, res.observation]
                    if r.record:
                        r.turns.append(_Turn(p, c))
                        r.transitions.append(Transition(key, res.reward, snap))
                    r.done = res.done
        finally:
            self.model.train(was_training)

    def _new_rollout(self, task: Task, record: bool = True) -> _Rollout:
        env = RetailEnv(task)
        first = env.reset()
        return _Rollout(env, [{"role": "system", "content": SYSTEM_PROMPT}, first], record)

    def _vine_values(self, groups: List[List[_Rollout]]) -> Dict[Any, float]:
        """V(s) for every unique state across the iteration: K batched LLM branches each."""
        unique: Dict[Any, Tuple[RetailEnv, List[Dict[str, str]]]] = {}
        for g in groups:
            for r in g:
                for tr in r.transitions:
                    unique.setdefault((r.env.task.task_id, tr.state_key), tr.snapshot)
        branches, owners = [], []
        for key, (env, msgs) in unique.items():
            for _ in range(self.cfg.vine_k):
                branches.append(_Rollout(env.clone(), list(msgs), record=False))
                owners.append(key)
        self._run(branches)
        totals: Dict[Any, float] = {}
        for key, br in zip(owners, branches):
            totals[key] = totals.get(key, 0.0) + float(br.env.success()) / self.cfg.vine_k
        return totals

    # ----------------------------------------------------------------- update
    def _forward_logps(self, model, batch: Sequence[_Turn]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Left-padded prompt+completion; returns (logps, mask) of shape (B, C_max)."""
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        seqs = [t.prompt_ids + t.completion_ids for t in batch]
        L, C = max(len(s) for s in seqs), max(len(t.completion_ids) for t in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        cmask = torch.zeros((len(batch), C), dtype=torch.float32)
        for i, (s, t) in enumerate(zip(seqs, batch)):
            ids[i, L - len(s):] = torch.tensor(s)
            attn[i, L - len(s):] = 1
            cmask[i, C - len(t.completion_ids):] = 1.0
        ids, attn, cmask = ids.to(self.device), attn.to(self.device), cmask.to(self.device)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        kw = {self._keep_kw: C + 1} if self._keep_kw else {}
        logits = model(input_ids=ids, attention_mask=attn, position_ids=pos, **kw).logits
        logits = logits[:, -(C + 1):-1, :].float()
        targets = ids[:, -C:]
        logps = torch.gather(F.log_softmax(logits, dim=-1), 2, targets.unsqueeze(-1)).squeeze(-1)
        return logps, cmask

    @torch.no_grad()
    def _fill_reference(self, turns: List[_Turn]) -> None:
        mb = self.cfg.micro_batch_size
        for s in range(0, len(turns), mb):
            batch = turns[s:s + mb]
            if self.cfg.beta > 0:
                if self.use_adapter_as_ref:
                    with self.model.disable_adapter():
                        ref, mask = self._forward_logps(self.model, batch)
                else:
                    ref, mask = self._forward_logps(self.ref_model, batch)
                for i, t in enumerate(batch):
                    t.ref_logps = ref[i, -len(t.completion_ids):].cpu()
            if self.cfg.ppo_epochs > 1:
                old, _ = self._forward_logps(self.model, batch)
                for i, t in enumerate(batch):
                    t.old_logps = old[i, -len(t.completion_ids):].cpu()

    def _align(self, per_turn: List[Optional[torch.Tensor]], batch: Sequence[_Turn], C: int) -> torch.Tensor:
        out = torch.zeros(len(batch), C, device=self.device)
        for i, (v, t) in enumerate(zip(per_turn, batch)):
            if v is not None:
                out[i, C - len(t.completion_ids):] = v.to(self.device)
        return out

    def _update(self, turns: List[_Turn]) -> Dict[str, float]:
        self.model.train()
        self._fill_reference(turns)
        total_tokens = sum(len(t.completion_ids) for t in turns)
        stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0}
        mb = self.cfg.micro_batch_size
        for _ in range(self.cfg.ppo_epochs):
            order = list(range(len(turns)))
            self.rng.shuffle(order)
            self.optimizer.zero_grad(set_to_none=True)
            for s in range(0, len(order), mb):
                batch = [turns[i] for i in order[s:s + mb]]
                logps, mask = self._forward_logps(self.model, batch)
                C = mask.size(1)
                adv = torch.tensor([t.advantage for t in batch], device=self.device).unsqueeze(1)
                old = self._align([t.old_logps for t in batch], batch, C) if self.cfg.ppo_epochs > 1 \
                    else logps.detach()
                ratio = torch.exp(logps - old)
                surr = torch.min(ratio * adv, ratio.clamp(1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps) * adv)
                if self.cfg.beta > 0:
                    ref = self._align([t.ref_logps for t in batch], batch, C)
                    kl = torch.exp(ref - logps) - (ref - logps) - 1
                else:
                    kl = torch.zeros_like(logps)
                per_tok = -(surr - self.cfg.beta * kl) * mask
                loss = per_tok.sum() / total_tokens
                loss.backward()
                stats["loss"] += loss.item()
                stats["kl"] += ((kl * mask).sum() / total_tokens).item()
                stats["clip_frac"] += ((((ratio - 1).abs() > self.cfg.clip_eps).float() * mask).sum()
                                       / total_tokens).item()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], self.cfg.max_grad_norm)
            self.optimizer.step()
        n = self.cfg.ppo_epochs
        out = {k: v / n for k, v in stats.items()}
        out["grad_norm"] = float(grad_norm)
        return out

    # ------------------------------------------------------------------- API
    def train_step(self) -> Dict[str, float]:
        t0 = time.time()
        groups: List[List[_Rollout]] = []
        for _ in range(self.cfg.tasks_per_iteration):
            task = self._sample_task()
            groups.append([self._new_rollout(task) for _ in range(self.cfg.group_size)])
        flat = [r for g in groups for r in g]
        self._run(flat, snapshots=self.cfg.credit == "vine")

        values = self._vine_values(groups) if self.cfg.credit == "vine" else None
        turns: List[_Turn] = []
        zero_signal = 0
        for g in groups:
            eps = [Episode(r.transitions) for r in g]
            vf = None
            if values is not None:
                tid = g[0].env.task.task_id
                vf = lambda tr, tid=tid: values[(tid, tr.state_key)]
            advs = compute_advantages(self.cfg.credit, eps, gamma=self.cfg.gamma,
                                      omega=self.cfg.gigpo_omega, value_fn=vf)
            if all(abs(a) < 1e-8 for row in advs for a in row):
                zero_signal += 1
                continue  # identical outcomes and no step signal: nothing to learn
            for r, row in zip(g, advs):
                for turn, a in zip(r.turns, row):
                    turn.advantage = a
                    turns.append(turn)

        metrics: Dict[str, float] = {
            "success": sum(r.env.success() for r in flat) / len(flat),
            "turns": sum(len(r.turns) for r in flat) / len(flat),
            "invalid_action_rate": sum(r.invalid for r in flat) / max(sum(len(r.turns) for r in flat), 1),
            "zero_signal_groups": zero_signal / len(groups),
        }
        if turns:
            metrics.update(self._update(turns))
            a = [t.advantage for t in turns]
            metrics["adv_std"] = float(torch.tensor(a).std()) if len(a) > 1 else 0.0
        metrics["seconds"] = time.time() - t0
        return metrics

    @torch.no_grad()
    def evaluate(self, n_tasks: Optional[int] = None, seed: int = 12345) -> Dict[str, float]:
        rng = random.Random(seed)
        tasks = [make_task(rng, n_intents=rng.randint(self.cfg.min_intents, self.cfg.max_intents),
                           reveal_ids_upfront=self.cfg.reveal_ids_upfront)
                 for _ in range(n_tasks or self.cfg.eval_tasks)]
        rollouts = [self._new_rollout(t) for t in tasks]
        self._run(rollouts, greedy=True)
        n_turns = sum(len(r.turns) for r in rollouts)
        return {"eval_success": sum(r.env.success() for r in rollouts) / len(rollouts),
                "eval_turns": n_turns / len(rollouts),
                "eval_invalid_action_rate": sum(r.invalid for r in rollouts) / max(n_turns, 1)}

    def train(self) -> List[Dict[str, float]]:
        history = []
        for it in range(1, self.cfg.num_iterations + 1):
            m = self.train_step()
            if self.cfg.eval_every and it % self.cfg.eval_every == 0:
                m.update(self.evaluate())
            m["iteration"] = it
            history.append(m)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}),
                  flush=True)
            if self._wandb is not None:
                self._wandb.log(m, step=it)
            if self.cfg.save_every and it % self.cfg.save_every == 0:
                self.save(os.path.join(self.cfg.output_dir, f"checkpoint-{it}"))
        self.save(self.cfg.output_dir)
        return history

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        with open(os.path.join(path, "multiturn_config.json"), "w") as f:
            json.dump(asdict(self.cfg), f, indent=2)

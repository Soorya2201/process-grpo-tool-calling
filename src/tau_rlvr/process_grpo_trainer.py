"""
ProcessGRPOTrainer: GRPO with token-level process advantages.

Stock TRL GRPO computes one advantage per completion and broadcasts it to every
token (`advantages.unsqueeze(1)`). A correct `get_order_status` call followed by
a refund on the wrong order then gets exactly the same gradient as the refund
itself. This subclass replaces the (B,) advantage with a (B, T) tensor:

    A[i, t] = A_outcome[i] + process_coef * A_process[i, t]

where A_process follows DeepSeekMath §4.1.3 (see `process_reward.process_token_advantages`):
step rewards come from the rule-based step verifier, are normalised across the
whole group, and each token gets the sum of normalised rewards for its own step
and all later steps.

Other changes from TRL 0.15.2:
* Multi-GPU safe: groups can span processes, so step data is gathered with
  `gather_object` before normalising, and each rank keeps its own slice (the
  same thing TRL does for scalar rewards).
* Optional token-level loss normalisation (`token_level_loss=True`): sum over
  all tokens / total tokens instead of a per-sequence mean. This removes GRPO's
  length bias, where long wrong answers are penalised less per token
  (DAPO, Yu et al., 2025; Dr. GRPO, Liu et al., 2025).
* On-policy sampling: disables the implicit top_k=50 that TRL 0.15.2 inherits
  from HF's GenerationConfig defaults.
* Logs per-label step rates (`steps/hallucinated`, `steps/wrong_entity`, ...) and the
  exact-match rate of rollouts (`task_success`) for every arm, so reward hacking shows
  up during training long before eval does.

Pinned against trl==0.15.2. `_prepare_inputs` / `compute_loss` are internal
APIs, and `_check_trl_version` fails loudly instead of silently training wrong.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import torch
import transformers
import trl
from accelerate.utils import gather_object
from packaging import version
from trl import GRPOTrainer
from trl.trainer.utils import selective_log_softmax

from tau_rlvr.process_reward import (
    StepLabel,
    char_ends_to_token_ends,
    process_token_advantages,
    step_char_ends,
    verify_steps,
)

SUPPORTED_TRL = ("0.15.",)
_LOGITS_KWARG = ("logits_to_keep" if version.parse(transformers.__version__) >= version.parse("4.49")
                 else "num_logits_to_keep")


def _check_trl_version() -> None:
    if not trl.__version__.startswith(SUPPORTED_TRL):
        raise RuntimeError(
            f"ProcessGRPOTrainer overrides TRL internals verified on {SUPPORTED_TRL}; "
            f"found trl=={trl.__version__}. Re-verify _prepare_inputs/compute_loss before use."
        )


class ProcessGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, process_coef: float = 1.0, token_level_loss: bool = True,
                 reference_column: str = "ground_truth_tools", ordered: bool = True,
                 require_tags: bool = False, **kwargs):
        _check_trl_version()
        super().__init__(*args, **kwargs)
        # TRL 0.15.2 builds GenerationConfig(do_sample=True, temperature=...) and so
        # inherits HF's implicit top_k=50: rollouts come from a truncated distribution
        # while the loss uses the full softmax. Disable truncation to stay on-policy.
        if getattr(self, "generation_config", None) is not None:
            self.generation_config.top_k = 0
            self.generation_config.top_p = 1.0
            self.generation_config.repetition_penalty = 1.0
        self.process_coef = process_coef
        self.token_level_loss = token_level_loss
        self.reference_column = reference_column
        self.verify_kwargs = {"ordered": ordered, "require_tags": require_tags}

    # ------------------------------------------------------------------
    def _process_step_data(self, completion_ids: torch.Tensor, completion_mask: torch.Tensor,
                           references: List[Any]):
        tok = self.processing_class
        scores, token_ends, lengths = [], [], []
        label_counts: Counter = Counter()
        for ids, mask, ref in zip(completion_ids, completion_mask, references):
            n = int(mask.sum().item())
            ids_list = ids[:n].tolist()
            text = tok.decode(ids_list, skip_special_tokens=True)
            verdict = verify_steps(text, ref or [], **self.verify_kwargs)
            label_counts.update(s.label.value for s in verdict.steps)
            label_counts["_exact"] += int(verdict.exact)
            ends = char_ends_to_token_ends(step_char_ends(verdict, len(text)), ids_list, tok, n) if n else []
            scores.append(verdict.scores)
            token_ends.append(ends)
            lengths.append(n)
        return scores, token_ends, lengths, label_counts

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        # TRL 0.15.2 passes `logits_to_keep`, which transformers<=4.48 silently ignores
        # (the kwarg there is `num_logits_to_keep`): the model then materialises vocab-sized
        # logits for every prompt token (~15 GB at 16 x 1.8k tokens) and OOMs.
        logits = model(input_ids=input_ids, attention_mask=attention_mask,
                       **{_LOGITS_KWARG: logits_to_keep + 1}).logits
        logits = logits[:, -(logits_to_keep + 1):-1, :]
        return selective_log_softmax(logits, input_ids[:, -logits_to_keep:])

    def _prepare_inputs(self, inputs: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Sample in eval mode: in train mode with gradient checkpointing HF disables the KV
        # cache, so every generated token re-encodes the whole prompt (~40x slower).
        was_training = self.model.training
        self.model.eval()
        try:
            out = super()._prepare_inputs(inputs)   # generation, ref logps, outcome advantages
        finally:
            self.model.train(was_training)
        completion_ids, completion_mask = out["completion_ids"], out["completion_mask"]
        refs = [x.get(self.reference_column) for x in inputs]
        # Step labels are computed for every arm so all arms log the same diagnostics.
        scores, token_ends, lengths, counts = self._process_step_data(completion_ids, completion_mask, refs)
        exact = counts.pop("_exact", 0)
        total = max(sum(counts.values()), 1)
        for label in StepLabel:
            self._metrics[f"steps/{label.value}"].append(counts.get(label.value, 0) / total)
        self._metrics["task_success"].append(exact / max(len(inputs), 1))
        if self.process_coef == 0.0:
            return out

        # Gather across ranks so group statistics match TRL's scalar normalisation.
        g_scores, g_ends, g_lens = gather_object(scores), gather_object(token_ends), gather_object(lengths)
        G = self.num_generations
        if len(g_scores) % G:
            raise RuntimeError(f"global batch {len(g_scores)} not divisible by num_generations={G}")
        dense: List[List[float]] = []
        for start in range(0, len(g_scores), G):
            sl = slice(start, start + G)
            dense += process_token_advantages(g_scores[sl], g_ends[sl], g_lens[sl])

        local = slice(self.accelerator.process_index * len(inputs),
                      (self.accelerator.process_index + 1) * len(inputs))
        width = completion_ids.size(1)
        proc = torch.zeros(len(inputs), width, device=completion_ids.device)
        for row, adv in enumerate(dense[local]):
            if adv:
                proc[row, : len(adv)] = torch.tensor(adv, device=proc.device)

        out["advantages"] = out["advantages"].unsqueeze(1) + self.process_coef * proc  # (B, T)
        self._metrics["process_adv_abs"].append(proc.abs().mean().item())
        return out

    # ------------------------------------------------------------------
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("ProcessGRPOTrainer does not support returning outputs")
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        ref = inputs["ref_per_token_logps"]
        per_token_kl = torch.exp(ref - per_token_logps) - (ref - per_token_logps) - 1  # k3 estimator

        adv = inputs["advantages"]
        if adv.dim() == 1:
            adv = adv.unsqueeze(1)
        ratio = torch.exp(per_token_logps - per_token_logps.detach())  # == 1, carries the gradient
        per_token_loss = -(ratio * adv - self.beta * per_token_kl)

        mask = completion_mask.to(per_token_loss.dtype)
        if self.token_level_loss:
            loss = (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
        else:
            loss = ((per_token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).mean()

        self._metrics["completion_length"].append(
            self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item())
        mean_kl = ((per_token_kl * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).mean()
        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
        return loss

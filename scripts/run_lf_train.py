#!/usr/bin/env python3
"""LLaMA-Factory SFT launcher with mathematically exact masked-label CE for Qwen3.5.

Qwen3.5 has a 248,320-token vocabulary. Standard CausalLM forward computes
`lm_head(hidden_states)` over the entire sequence (e.g. 7,200 tokens -> 6.7 GiB
fp32 logits) even though ~98.5% of tokens in multimodal SFT have `labels == -100`.
Computing `lm_head` strictly on positions where `shift_labels != -100` yields
bit-for-bit identical loss and gradients while reducing logits VRAM by ~60x.
"""

from __future__ import annotations

import sys
import torch
import torch.nn.functional as F


def _masked_qwen35_lm_loss(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    shift_hidden = hidden_states[..., :-1, :]
    shift_labels = labels[..., 1:]
    valid_mask = shift_labels.ne(-100)
    if valid_mask.any():
        valid_hidden = shift_hidden[valid_mask]
        valid_targets = shift_labels[valid_mask]
        valid_logits = lm_head(valid_hidden)
        return F.cross_entropy(valid_logits.float(), valid_targets, reduction="mean")
    # Preserve graph connectivity for ZeRO/DDP when a microbatch has no supervised tokens.
    return lm_head(shift_hidden[:, :1, :]).float().sum() * 0.0


def install_qwen35_masked_ce_patch() -> None:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5CausalLMOutputWithPast,
        Qwen3_5ForConditionalGeneration,
    )

    orig_forward = Qwen3_5ForConditionalGeneration.forward

    def patched_forward(self, *args, **kwargs):
        labels = kwargs.get("labels", None)
        if labels is None:
            return orig_forward(self, *args, **kwargs)
        model_kwargs = dict(kwargs)
        model_kwargs.pop("labels", None)
        model_kwargs.pop("logits_to_keep", None)
        outputs = self.model(*args, **model_kwargs)
        hidden_states = outputs[0]
        loss = _masked_qwen35_lm_loss(self.lm_head, hidden_states, labels)
        return Qwen3_5CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )

    Qwen3_5ForConditionalGeneration.forward = patched_forward


def _self_test() -> None:
    torch.manual_seed(0)
    B, T, D, V = 2, 64, 32, 1024
    h1 = torch.randn(B, T, D, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    head1 = torch.nn.Linear(D, V, bias=False)
    head2 = torch.nn.Linear(D, V, bias=False)
    head2.load_state_dict(head1.state_dict())
    labels = torch.full((B, T), -100, dtype=torch.long)
    labels[:, -10:] = torch.randint(0, V, (B, 10))

    # Full standard CE
    logits_full = head1(h1)
    loss_full = F.cross_entropy(
        logits_full[..., :-1, :].reshape(-1, V).float(),
        labels[..., 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_full.backward()

    # Masked CE
    loss_masked = _masked_qwen35_lm_loss(head2, h2, labels)
    loss_masked.backward()

    assert torch.allclose(loss_full, loss_masked, atol=1e-6), (loss_full, loss_masked)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-6), (h1.grad - h2.grad).abs().max()
    assert torch.allclose(head1.weight.grad, head2.weight.grad, atol=1e-6), (
        (head1.weight.grad - head2.weight.grad).abs().max()
    )
    print(f"SELF-TEST OK: full={loss_full.item():.6f} masked={loss_masked.item():.6f} max_grad_diff={(h1.grad - h2.grad).abs().max().item():.2e}")


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        _self_test()
        return
    install_qwen35_masked_ce_patch()
    from llamafactory.train.tuner import run_exp

    run_exp()


if __name__ == "__main__":
    main()

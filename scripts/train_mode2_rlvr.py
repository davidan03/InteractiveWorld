#!/usr/bin/env python3
"""Pure Latency- & Staleness-Aware Asynchronous RLVR (Dr.GRPO + TIS) LoRA trainer for Qwen3.5.

Consumes per-turn JSONL trajectories produced by scripts/mode2_rl_trajectories.py
(with chunk-folded discounted returns-to-go G_t and within-task Dr.GRPO advantages).
Uses an exact masked-response lm_head projection (~50x less logits VRAM on Qwen3.5's
248k vocabulary), frozen vision encoder + LoRA, DAPO asymmetric clipping, Truncated
Importance Sampling (TIS) for async off-policy staleness, and optional vLLM-ready
merged checkpoint export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RLVRConfig:
    clip_low: float = 0.20
    clip_high: float = 0.28
    tis_cap: float = 2.0
    staleness_decay: float = 0.0
    kl_beta: float = 0.0
    entropy_coef: float = 0.0
    drgrpo_norm_tokens: float = 256.0
    use_zscore_adv: bool = False
    adv_clip: float = 5.0


def masked_token_logprobs_and_entropy(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-token log-probs & entropy strictly on response tokens (labels != -100).

    Mathematically identical to full-sequence softmax over [B, T, V] while avoiding
    materializing gigabytes of fp32 logits across prompt/image tokens.
    """
    shift_hidden = hidden_states[..., :-1, :]
    shift_labels = labels[..., 1:]
    valid_mask = shift_labels.ne(-100)
    if not valid_mask.any():
        empty = lm_head(shift_hidden[:, :1, :]).float().sum() * 0.0
        return empty.reshape(0), empty.reshape(0), valid_mask
    valid_hidden = shift_hidden[valid_mask]
    valid_targets = shift_labels[valid_mask]
    logits = lm_head(valid_hidden).float()
    log_probs_all = F.log_softmax(logits, dim=-1)
    token_logps = log_probs_all.gather(-1, valid_targets.unsqueeze(-1)).squeeze(-1)
    probs = log_probs_all.exp()
    token_entropy = -(probs * log_probs_all).sum(dim=-1)
    return token_logps, token_entropy, valid_mask


def compute_rlvr_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantage: float,
    *,
    cfg: RLVRConfig,
    policy_lag: int = 0,
    ref_logps: torch.Tensor | None = None,
    token_entropy: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Dr.GRPO + DAPO asymmetric clip + TIS staleness-weighted RLVR loss for one turn."""
    n_tok = int(new_logps.numel())
    if n_tok == 0:
        zero = new_logps.sum() * 0.0
        return zero, {
            "n_tokens": 0.0,
            "clip_frac": 0.0,
            "tis_cap_frac": 0.0,
            "mean_ratio": 1.0,
            "approx_kl": 0.0,
            "mean_entropy": 0.0,
            "staleness_weight": 1.0,
        }

    adv_val = max(-cfg.adv_clip, min(cfg.adv_clip, float(advantage)))
    staleness_w = math.exp(-max(0.0, cfg.staleness_decay) * float(max(0, int(policy_lag))))
    log_ratio = (new_logps - old_logps.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)

    if cfg.tis_cap > 0.0:
        tis_ratio = torch.clamp(ratio, max=cfg.tis_cap)
        tis_cap_frac = float((ratio > cfg.tis_cap).float().mean().item())
    else:
        tis_ratio = ratio
        tis_cap_frac = 0.0

    clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_low, 1.0 + cfg.clip_high)
    surr1 = tis_ratio * adv_val
    surr2 = clipped_ratio * adv_val
    pg_per_tok = -torch.minimum(surr1, surr2)

    if cfg.kl_beta > 0.0 and ref_logps is not None and ref_logps.numel() == n_tok:
        # Schulman k3 unbiased non-negative KL estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1
        kl_diff = (ref_logps.detach() - new_logps).clamp(-20.0, 20.0)
        kl_per_tok = torch.exp(kl_diff) - kl_diff - 1.0
        pg_per_tok = pg_per_tok + cfg.kl_beta * kl_per_tok
        approx_kl = float(kl_per_tok.mean().item())
    else:
        approx_kl = float((0.5 * (log_ratio**2)).mean().item())

    if cfg.entropy_coef > 0.0 and token_entropy is not None and token_entropy.numel() == n_tok:
        pg_per_tok = pg_per_tok - cfg.entropy_coef * token_entropy
        mean_ent = float(token_entropy.mean().item())
    elif token_entropy is not None and token_entropy.numel() == n_tok:
        mean_ent = float(token_entropy.detach().mean().item())
    else:
        mean_ent = 0.0

    # Dr.GRPO constant denominator eliminates response-length bias across turns.
    denom = max(1.0, float(cfg.drgrpo_norm_tokens))
    loss = staleness_w * (pg_per_tok.sum() / denom)

    clipped = (
        ((adv_val > 0.0) & (ratio > 1.0 + cfg.clip_high))
        | ((adv_val < 0.0) & (ratio < 1.0 - cfg.clip_low))
    )
    metrics = {
        "n_tokens": float(n_tok),
        "clip_frac": float(clipped.float().mean().item()),
        "tis_cap_frac": tis_cap_frac,
        "mean_ratio": float(ratio.detach().mean().item()),
        "approx_kl": approx_kl,
        "mean_entropy": mean_ent,
        "staleness_weight": staleness_w,
    }
    return loss, metrics


def _build_hf_messages(record: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Any]]:
    """Convert a mode2_rl_trajectories record into Qwen3.5 HF chat messages + PIL images."""
    from PIL import Image

    images: list[Any] = []
    for p_str in record.get("images") or []:
        p = Path(p_str)
        if p.is_file():
            with Image.open(p) as im:
                images.append(im.convert("RGB"))

    hf_msgs: list[dict[str, Any]] = []
    sys_txt = str(record.get("system") or "").strip()
    if sys_txt:
        hf_msgs.append({"role": "system", "content": [{"type": "text", "text": sys_txt}]})

    raw_msgs = record.get("messages") or []
    user_idxs = [
        i
        for i, m in enumerate(raw_msgs)
        if isinstance(m, dict) and str(m.get("role") or "user").lower() == "user"
    ]
    last_user_idx = user_idxs[-1] if user_idxs else -1
    img_attached = False

    for i, m in enumerate(raw_msgs):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").strip().lower()
        txt = str(m.get("text") or m.get("content") or "")
        parts: list[dict[str, Any]] = []
        if role == "user" and i == last_user_idx and images and not img_attached:
            for _ in images:
                parts.append({"type": "image"})
            img_attached = True
        if txt:
            parts.append({"type": "text", "text": txt})
        if parts:
            hf_msgs.append({"role": role, "content": parts})

    if images and not img_attached:
        hf_msgs.append(
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": "Respond."}],
            }
        )
    return hf_msgs, images


def prepare_turn_tensors(
    processor: Any,
    record: dict[str, Any],
    *,
    max_seq_len: int = 12288,
) -> dict[str, torch.Tensor] | None:
    """Tokenize multimodal prompt + assistant response with exact prompt masking (-100)."""
    resp_text = str(record.get("response") or "").strip()
    if not resp_text:
        return None
    hf_msgs, images = _build_hf_messages(record)
    prompt_str = processor.apply_chat_template(
        hf_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_msgs = hf_msgs + [{"role": "assistant", "content": [{"type": "text", "text": resp_text}]}]
    full_str = processor.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )

    p_kwargs: dict[str, Any] = {"text": [prompt_str], "return_tensors": "pt"}
    f_kwargs: dict[str, Any] = {"text": [full_str], "return_tensors": "pt"}
    if images:
        p_kwargs["images"] = images
        f_kwargs["images"] = images
    prompt_inputs = processor(**p_kwargs)
    full_inputs = processor(**f_kwargs)

    input_ids = full_inputs["input_ids"]
    seq_len = int(input_ids.shape[1])
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    if seq_len > max_seq_len or prompt_len >= seq_len:
        return None

    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    out = {k: v for k, v in full_inputs.items() if isinstance(v, torch.Tensor)}
    out["labels"] = labels
    return out


def _forward_hidden_and_lm_head(
    model: Any,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.nn.Module]:
    """Run backbone forward without materializing full-vocab logits."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    fwd_kwargs = {k: v for k, v in batch.items() if k != "labels"}
    if hasattr(inner, "model") and hasattr(inner, "lm_head"):
        out = inner.model(**fwd_kwargs)
        hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
        return hidden, inner.lm_head
    out = model(**fwd_kwargs, output_hidden_states=True)
    return out.hidden_states[-1], model.get_output_embeddings()


def _freeze_vision_and_apply_lora(
    model: Any,
    *,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    adapter_path: str = "",
) -> Any:
    from peft import LoraConfig, PeftModel, get_peft_model

    for name, param in model.named_parameters():
        if any(k in name.lower() for k in ("visual", "vision_tower", "vision_model")):
            param.requires_grad = False

    if adapter_path and Path(adapter_path).is_dir():
        peft_model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        cfg = LoraConfig(
            r=int(lora_rank),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            exclude_modules=r".*(visual|vision_tower|vision_model).*",
        )
        peft_model = get_peft_model(model, cfg)
    return peft_model


def load_signal_records(jsonl_paths: list[str], *, use_zscore_adv: bool = False) -> list[dict[str, Any]]:
    adv_key = "adv_grpo" if use_zscore_adv else "adv_drgrpo"
    kept: list[dict[str, Any]] = []
    for p in jsonl_paths:
        with Path(p).open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not rec.get("group_has_signal", True):
                    continue
                if abs(float(rec.get(adv_key) or 0.0)) < 1e-8:
                    continue
                kept.append(rec)
    return kept


def _self_test() -> None:
    """Deterministic CPU verification of masked logprobs, gradients, Dr.GRPO, TIS, and optimization."""
    torch.manual_seed(0)
    B, T, D, V = 2, 32, 24, 512
    h1 = torch.randn(B, T, D, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    head1 = torch.nn.Linear(D, V, bias=False)
    head2 = torch.nn.Linear(D, V, bias=False)
    head2.load_state_dict(head1.state_dict())

    labels = torch.full((B, T), -100, dtype=torch.long)
    labels[:, -8:] = torch.randint(0, V, (B, 8))

    # 1) Exact equivalence of masked vs full-vocab log-probs, entropy, and gradients
    full_logits = head1(h1)[:, :-1, :].float()
    full_lp_all = F.log_softmax(full_logits, dim=-1)
    shift_lbl = labels[:, 1:]
    mask = shift_lbl.ne(-100)
    ref_lp = full_lp_all[mask].gather(-1, shift_lbl[mask].unsqueeze(-1)).squeeze(-1)
    ref_ent = -(full_lp_all[mask].exp() * full_lp_all[mask]).sum(-1)

    m_lp, m_ent, m_mask = masked_token_logprobs_and_entropy(head2, h2, labels)
    assert torch.equal(mask, m_mask)
    assert torch.allclose(ref_lp, m_lp, atol=1e-5), (ref_lp - m_lp).abs().max()
    assert torch.allclose(ref_ent, m_ent, atol=1e-5), (ref_ent - m_ent).abs().max()

    ref_lp.sum().backward()
    m_lp.sum().backward()
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(head1.weight.grad, head2.weight.grad, atol=1e-5)

    # 2) Dr.GRPO + TIS capping + DAPO asymmetric clip + staleness decay
    cfg = RLVRConfig(clip_low=0.2, clip_high=0.28, tis_cap=2.0, staleness_decay=0.5, drgrpo_norm_tokens=16.0)
    old_lp = m_lp.detach()
    big_new_lp = old_lp + 2.0  # ratio = e^2 ~ 7.39 > tis_cap=2.0 and > 1+clip_high=1.28
    loss_hi, met_hi = compute_rlvr_loss(big_new_lp, old_lp, +1.0, cfg=cfg, policy_lag=2)
    assert met_hi["tis_cap_frac"] == 1.0
    assert met_hi["clip_frac"] == 1.0
    assert abs(met_hi["staleness_weight"] - math.exp(-1.0)) < 1e-6
    assert loss_hi.item() < 0.0

    # 3) Optimization moves log-probs up for positive advantage and down for negative advantage
    opt = torch.optim.AdamW(head2.parameters(), lr=5e-2)
    h_fixed = torch.randn(1, 16, D)
    lbl_pos = torch.full((1, 16), -100, dtype=torch.long)
    lbl_pos[:, -4:] = torch.tensor([[10, 20, 30, 40]])
    lbl_neg = torch.full((1, 16), -100, dtype=torch.long)
    lbl_neg[:, -4:] = torch.tensor([[50, 60, 70, 80]])
    with torch.no_grad():
        old_pos, _, _ = masked_token_logprobs_and_entropy(head2, h_fixed, lbl_pos)
        old_neg, _, _ = masked_token_logprobs_and_entropy(head2, h_fixed, lbl_neg)
    for _ in range(10):
        opt.zero_grad()
        lp_p, ent_p, _ = masked_token_logprobs_and_entropy(head2, h_fixed, lbl_pos)
        lp_n, ent_n, _ = masked_token_logprobs_and_entropy(head2, h_fixed, lbl_neg)
        l_p, _ = compute_rlvr_loss(lp_p, old_pos, +1.0, cfg=cfg, token_entropy=ent_p)
        l_n, _ = compute_rlvr_loss(lp_n, old_neg, -1.0, cfg=cfg, token_entropy=ent_n)
        (l_p + l_n).backward()
        opt.step()
    with torch.no_grad():
        fin_pos, _, _ = masked_token_logprobs_and_entropy(head2, h_fixed, lbl_pos)
        fin_neg, _, _ = masked_token_logprobs_and_entropy(head2, h_fixed, lbl_neg)
    assert fin_pos.mean().item() > old_pos.mean().item()
    assert fin_neg.mean().item() < old_neg.mean().item()
    print(
        f"SELF_TEST_OK: masked_grad_diff={(h1.grad - h2.grad).abs().max().item():.2e} "
        f"pos_delta={(fin_pos - old_pos).mean().item():+.4f} "
        f"neg_delta={(fin_neg - old_neg).mean().item():+.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--trajectories", nargs="+", default=[])
    parser.add_argument("--model-path", default="")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--export-merged-dir", default="")
    parser.add_argument("--policy-step", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-seq-len", type=int, default=12288)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--clip-low", type=float, default=0.20)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--staleness-decay", type=float, default=0.0)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--drgrpo-norm-tokens", type=float, default=256.0)
    parser.add_argument("--use-zscore-adv", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return 0

    cfg = RLVRConfig(
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        tis_cap=args.tis_cap,
        staleness_decay=args.staleness_decay,
        kl_beta=args.kl_beta,
        entropy_coef=args.entropy_coef,
        drgrpo_norm_tokens=args.drgrpo_norm_tokens,
        use_zscore_adv=args.use_zscore_adv,
    )
    records = load_signal_records(args.trajectories, use_zscore_adv=args.use_zscore_adv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "n_signal_records": len(records),
                    "model_path": args.model_path,
                    "output_dir": args.output_dir,
                    "rlvr_config": asdict(cfg),
                },
                indent=2,
            )
        )
        return 0

    if not args.model_path or not args.output_dir or not records:
        sys.stderr.write("ERROR: --model-path, --output-dir, and >=1 signal trajectory required\n")
        return 2

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = _freeze_vision_and_apply_lora(
        base_model,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        adapter_path=args.adapter_path,
    )
    device = next(p.device for p in model.parameters() if p.requires_grad)

    # Pre-tokenize and cache behavior-policy old_logps on current weights before epoch updates.
    adv_key = "adv_grpo" if args.use_zscore_adv else "adv_drgrpo"
    prepared: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for rec in records:
            batch = prepare_turn_tensors(processor, rec, max_seq_len=args.max_seq_len)
            if batch is None:
                continue
            gpu_batch = {k: v.to(device) for k, v in batch.items()}
            hidden, lm_head = _forward_hidden_and_lm_head(model, gpu_batch)
            old_lp, _, _ = masked_token_logprobs_and_entropy(lm_head, hidden, gpu_batch["labels"])
            if old_lp.numel() == 0:
                continue
            prepared.append(
                {
                    "batch": batch,
                    "old_logps": old_lp.detach().cpu(),
                    "adv": float(rec[adv_key]),
                    "lag": max(0, int(args.policy_step) - int(rec.get("policy_step") or 0)),
                }
            )

    if not prepared:
        sys.stderr.write("ERROR: 0 valid tokenized RLVR turns after max_seq_len filter\n")
        return 2

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    model.train()
    rng = random.Random(args.seed)
    history: list[dict[str, float]] = []
    opt_steps = 0
    for ep in range(max(1, args.epochs)):
        rng.shuffle(prepared)
        optimizer.zero_grad()
        acc_loss = 0.0
        acc_clip = 0.0
        acc_tis = 0.0
        acc_ent = 0.0
        acc_kl = 0.0
        n_micro = 0
        for idx, item in enumerate(prepared):
            gpu_batch = {k: v.to(device) for k, v in item["batch"].items()}
            old_lp = item["old_logps"].to(device)
            hidden, lm_head = _forward_hidden_and_lm_head(model, gpu_batch)
            new_lp, ent, _ = masked_token_logprobs_and_entropy(lm_head, hidden, gpu_batch["labels"])
            loss, met = compute_rlvr_loss(
                new_lp,
                old_lp,
                item["adv"],
                cfg=cfg,
                policy_lag=item["lag"],
                token_entropy=ent,
            )
            (loss / float(max(1, args.grad_accum))).backward()
            acc_loss += float(loss.detach().item())
            acc_clip += met["clip_frac"]
            acc_tis += met["tis_cap_frac"]
            acc_ent += met["mean_entropy"]
            acc_kl += met["approx_kl"]
            n_micro += 1
            if n_micro >= args.grad_accum or idx + 1 == len(prepared):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm).item())
                optimizer.step()
                optimizer.zero_grad()
                opt_steps += 1
                history.append(
                    {
                        "epoch": float(ep),
                        "step": float(opt_steps),
                        "loss": round(acc_loss / n_micro, 5),
                        "clip_frac": round(acc_clip / n_micro, 4),
                        "tis_cap_frac": round(acc_tis / n_micro, 4),
                        "mean_entropy": round(acc_ent / n_micro, 4),
                        "approx_kl": round(acc_kl / n_micro, 5),
                        "grad_norm": round(grad_norm, 4),
                    }
                )
                acc_loss = acc_clip = acc_tis = acc_ent = acc_kl = 0.0
                n_micro = 0

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    summary = {
        "ok": True,
        "policy_step_out": int(args.policy_step) + 1,
        "n_prepared_turns": len(prepared),
        "opt_steps": opt_steps,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "rlvr_config": asdict(cfg),
        "history": history,
    }
    (out_dir / "rlvr_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.export_merged_dir:
        merged_dir = Path(args.export_merged_dir)
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

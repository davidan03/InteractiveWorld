# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-process hard USD budget guard for hosted LLM/VLM API calls."""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping

_BUDGET_ENV = "INTERACTIVEWORLD_API_BUDGET_USD"
_LEDGER_ENV = "INTERACTIVEWORLD_API_BUDGET_LEDGER"
_FALLBACK_IN_ENV = "INTERACTIVEWORLD_API_FALLBACK_IN_PER_1M"
_FALLBACK_OUT_ENV = "INTERACTIVEWORLD_API_FALLBACK_OUT_PER_1M"

# Conservative per-1M-token USD pricing: (input_usd, cached_input_usd, output_usd).
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float, float]] = {
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1-nano": (0.10, 0.025, 0.40),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "gpt-5-nano": (0.05, 0.005, 0.40),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5": (1.25, 0.125, 10.00),
    "o4-mini": (1.10, 0.275, 4.40),
    "gpt-6-luna": (0.25, 0.0625, 2.00),
    "gpt-6.1-terra": (0.50, 0.125, 4.00),
    "gpt-6-sol": (2.50, 0.625, 15.00),
    "gpt-6.1-sol": (2.50, 0.625, 15.00),
    "gpt-6.2-sol": (2.50, 0.625, 15.00),
    "gpt-6-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gpt-6.3-astra": (8.00, 0.40, 40.00),
    "gpt-realtime-2.1-mini": (0.60, 0.06, 2.40),
    "gpt-realtime-2.1": (4.00, 0.40, 24.00),
    "gpt-realtime": (4.00, 0.40, 24.00),
    "claude-opus-4": (15.00, 1.50, 75.00),
    "claude-sonnet-4": (3.00, 0.30, 15.00),
    "claude-haiku-4": (0.80, 0.08, 4.00),
    "claude-3-7-sonnet": (3.00, 0.30, 15.00),
    "claude-3-5-sonnet": (3.00, 0.30, 15.00),
    "claude-3-5-haiku": (0.80, 0.08, 4.00),
    "gemini-2.5-pro": (1.25, 0.3125, 10.00),
    "gemini-2.5-flash": (0.15, 0.0375, 0.60),
    "gemini-2.0-flash": (0.10, 0.025, 0.40),
    "gemini-1.5-pro": (1.25, 0.3125, 5.00),
    "gemini-1.5-flash": (0.075, 0.01875, 0.30),
    # Tinker multimodal models (verified from tinker-docs.thinkingmachines.ai/tinker/{models,serverless}.json)
    "qwen3.5-4b": (0.10, 0.02, 0.50),
    "qwen3.5-9b": (0.30, 0.06, 0.807),
    "qwen3.8-27b": (0.50, 0.10, 3.50),
    "qwen4-35b-a3b": (0.12, 0.012, 0.96),
    "qwen3.5-397b-a17b": (1.65, 0.33, 7.50),
    "nvidia-nemotron-3.5-super-vl-120b-a12b": (0.57, 0.114, 1.44),
    "deepseek-v4.1-flash-1214": (0.35, 0.035, 1.40),
    "deepseek-v4.1-flash-1017": (0.35, 0.035, 1.40),
    "deepseek-v4.1-flash": (0.60, 0.12, 3.60),
    "glm-5.3-flash": (0.60, 0.12, 1.40),
    "kimi-k2.6": (2.205, 0.441, 5.49),
    "kimi-k3.1-pro": (4.00, 0.80, 15.00),
    "inkling-2-small": (0.30, 0.03, 1.00),
    "inkling-2-mini": (0.15, 0.015, 0.50),
    "inkling-small": (0.58, 0.116, 1.44),
}

_MEM_LOCK = threading.Lock()
_MEM_STATE: dict[str, Any] = {
    "total_usd": 0.0,
    "calls": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "by_model": {},
    "by_role": {},
}


class ApiBudgetExceededError(RuntimeError):
    """Raised when a configured hard USD API budget cap is reached."""


def _empty_state() -> dict[str, Any]:
    return {
        "total_usd": 0.0,
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "by_model": {},
        "by_role": {},
    }


def _safe_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _safe_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def configured_budget_usd() -> float | None:
    value = _safe_float(os.environ.get(_BUDGET_ENV))
    if value is None or value <= 0.0:
        return None
    return value


def _ledger_path() -> Path | None:
    raw = os.environ.get(_LEDGER_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise RuntimeError(f"{_LEDGER_ENV} must be an absolute file path")
    return path.resolve()


def _fallback_pricing() -> tuple[float, float, float]:
    in_usd = _safe_float(os.environ.get(_FALLBACK_IN_ENV))
    out_usd = _safe_float(os.environ.get(_FALLBACK_OUT_ENV))
    input_rate = 2.50 if in_usd is None or in_usd < 0 else in_usd
    output_rate = 10.00 if out_usd is None or out_usd < 0 else out_usd
    return (input_rate, input_rate * 0.25, output_rate)


def pricing_for_model(model: str) -> tuple[float, float, float]:
    key = (model or "").strip().lower()
    if "/" in key:
        key = key.rsplit("/", 1)[-1]
    if key in MODEL_PRICING_PER_1M_USD:
        return MODEL_PRICING_PER_1M_USD[key]
    best_prefix = ""
    for prefix in MODEL_PRICING_PER_1M_USD:
        if key.startswith(prefix) and len(prefix) > len(best_prefix):
            best_prefix = prefix
    if best_prefix:
        return MODEL_PRICING_PER_1M_USD[best_prefix]
    return _fallback_pricing()


def _extract_tokens(usage: Mapping[str, object] | None) -> tuple[int, int, int, int]:
    """Return (uncached_input_tokens, cached_read_tokens, cache_creation_tokens, output_tokens)."""
    if not isinstance(usage, Mapping):
        return (0, 0, 0, 0)
    out_tok = _safe_int(
        usage.get("completion_tokens") or usage.get("output_tokens")
    )
    if out_tok == 0 and (
        "candidatesTokenCount" in usage or "thoughtsTokenCount" in usage
    ):
        out_tok = _safe_int(usage.get("candidatesTokenCount")) + _safe_int(
            usage.get("thoughtsTokenCount")
        )
    # Anthropic reports uncached `input_tokens` separately from additive
    # `cache_read_input_tokens` and `cache_creation_input_tokens`.
    if (
        "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage
    ) and "prompt_tokens" not in usage:
        uncached_tok = _safe_int(usage.get("input_tokens"))
        cached_tok = _safe_int(usage.get("cache_read_input_tokens"))
        cache_create_tok = _safe_int(usage.get("cache_creation_input_tokens"))
        return (uncached_tok, cached_tok, cache_create_tok, out_tok)
    in_tok = _safe_int(
        usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("promptTokenCount")
    )
    cached_tok = 0
    for details_key in ("prompt_tokens_details", "input_tokens_details", "input_token_details"):
        details = usage.get(details_key)
        if isinstance(details, Mapping):
            cached_tok = _safe_int(details.get("cached_tokens"))
            if cached_tok:
                break
    cached_tok = min(cached_tok, in_tok)
    uncached_tok = max(0, in_tok - cached_tok)
    return (uncached_tok, cached_tok, 0, out_tok)


def estimate_usage_cost_usd(
    model: str,
    usage: Mapping[str, object] | None,
    *,
    fallback_input_tokens: int = 0,
    fallback_output_tokens: int = 0,
) -> tuple[float, int, int]:
    """Estimate USD cost and return (cost_usd, input_tokens, output_tokens)."""
    uncached_tok, cached_tok, cache_create_tok, out_tok = _extract_tokens(usage)
    in_tok = uncached_tok + cached_tok + cache_create_tok
    if in_tok == 0 and out_tok == 0:
        uncached_tok = max(0, int(fallback_input_tokens))
        in_tok = uncached_tok
        out_tok = max(0, int(fallback_output_tokens))
        cached_tok = 0
        cache_create_tok = 0
    in_rate, cached_rate, out_rate = pricing_for_model(model)
    cost = (
        uncached_tok * in_rate
        + cached_tok * cached_rate
        + cache_create_tok * (in_rate * 1.25)
        + out_tok * out_rate
    ) / 1_000_000.0
    return (cost, in_tok, out_tok)


def _read_ledger_unlocked(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _empty_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"failed to read existing API budget ledger {path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            f"existing API budget ledger {path} is corrupt (expected JSON object)"
        )
    state = _empty_state()
    state["total_usd"] = float(data.get("total_usd") or 0.0)
    state["calls"] = _safe_int(data.get("calls"))
    state["input_tokens"] = _safe_int(data.get("input_tokens"))
    state["output_tokens"] = _safe_int(data.get("output_tokens"))
    if isinstance(data.get("by_model"), dict):
        state["by_model"] = dict(data["by_model"])
    if isinstance(data.get("by_role"), dict):
        state["by_role"] = dict(data["by_role"])
    return state


def _write_ledger_unlocked(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".api_budget_tmp_", suffix=".json", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(state, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _update_state(
    state: dict[str, Any],
    *,
    model: str,
    role: str,
    cost_usd: float,
    in_tok: int,
    out_tok: int,
) -> dict[str, Any]:
    state["total_usd"] = round(float(state.get("total_usd") or 0.0) + cost_usd, 8)
    state["calls"] = _safe_int(state.get("calls")) + 1
    state["input_tokens"] = _safe_int(state.get("input_tokens")) + in_tok
    state["output_tokens"] = _safe_int(state.get("output_tokens")) + out_tok

    by_model = state.setdefault("by_model", {})
    m_key = (model or "unknown").strip() or "unknown"
    m_entry = dict(by_model.get(m_key) or {})
    m_entry["usd"] = round(float(m_entry.get("usd") or 0.0) + cost_usd, 8)
    m_entry["calls"] = _safe_int(m_entry.get("calls")) + 1
    m_entry["input_tokens"] = _safe_int(m_entry.get("input_tokens")) + in_tok
    m_entry["output_tokens"] = _safe_int(m_entry.get("output_tokens")) + out_tok
    by_model[m_key] = m_entry

    by_role = state.setdefault("by_role", {})
    r_key = (role or "unknown").strip() or "unknown"
    r_entry = dict(by_role.get(r_key) or {})
    r_entry["usd"] = round(float(r_entry.get("usd") or 0.0) + cost_usd, 8)
    r_entry["calls"] = _safe_int(r_entry.get("calls")) + 1
    r_entry["input_tokens"] = _safe_int(r_entry.get("input_tokens")) + in_tok
    r_entry["output_tokens"] = _safe_int(r_entry.get("output_tokens")) + out_tok
    by_role[r_key] = r_entry
    return state


def current_budget_snapshot() -> dict[str, object]:
    ledger = _ledger_path()
    budget = configured_budget_usd()
    if ledger is not None:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        lock_path = Path(f"{ledger}.lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_SH)
            try:
                state = _read_ledger_unlocked(ledger)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    else:
        with _MEM_LOCK:
            state = dict(_MEM_STATE)
            state["by_model"] = dict(_MEM_STATE.get("by_model") or {})
            state["by_role"] = dict(_MEM_STATE.get("by_role") or {})
    state["budget_usd"] = budget
    if ledger is not None:
        state["ledger_path"] = str(ledger)
    return state


def check_budget_before_call(*, model: str, role: str) -> None:
    budget = configured_budget_usd()
    if budget is None:
        return
    snap = current_budget_snapshot()
    total_usd = float(snap.get("total_usd") or 0.0)
    if total_usd >= budget:
        raise ApiBudgetExceededError(
            f"API budget cap reached before {role} call to {model}: "
            f"${total_usd:.4f} >= ${budget:.4f}"
        )


def record_api_usage(
    *,
    model: str,
    role: str,
    usage: Mapping[str, object] | None,
    fallback_input_tokens: int = 0,
    fallback_output_tokens: int = 0,
) -> dict[str, object]:
    cost_usd, in_tok, out_tok = estimate_usage_cost_usd(
        model,
        usage,
        fallback_input_tokens=fallback_input_tokens,
        fallback_output_tokens=fallback_output_tokens,
    )
    budget = configured_budget_usd()
    ledger = _ledger_path()
    if ledger is not None:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        lock_path = Path(f"{ledger}.lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                state = _read_ledger_unlocked(ledger)
                _update_state(
                    state,
                    model=model,
                    role=role,
                    cost_usd=cost_usd,
                    in_tok=in_tok,
                    out_tok=out_tok,
                )
                state["budget_usd"] = budget
                _write_ledger_unlocked(ledger, state)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        state["ledger_path"] = str(ledger)
    else:
        with _MEM_LOCK:
            _update_state(
                _MEM_STATE,
                model=model,
                role=role,
                cost_usd=cost_usd,
                in_tok=in_tok,
                out_tok=out_tok,
            )
            state = dict(_MEM_STATE)
            state["by_model"] = dict(_MEM_STATE.get("by_model") or {})
            state["by_role"] = dict(_MEM_STATE.get("by_role") or {})
            state["budget_usd"] = budget
    total_usd = float(state.get("total_usd") or 0.0)
    if budget is not None and total_usd >= budget:
        raise ApiBudgetExceededError(
            f"API budget cap exceeded after {role} call to {model}: "
            f"${total_usd:.4f} >= ${budget:.4f}"
        )
    return state


def reset_in_memory_budget() -> None:
    with _MEM_LOCK:
        _MEM_STATE.clear()
        _MEM_STATE.update(_empty_state())

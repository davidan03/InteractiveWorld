# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit and integration tests for the cross-process hard API budget cap."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INTERACTION_DIR = _REPO_ROOT / "simulator" / "interaction"
for _p in (str(_REPO_ROOT), str(_INTERACTION_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from simulator.interaction import api_budget
from simulator.interaction import assistant_backend as ab
from simulator.interaction.agent_protocol import IsaacAgentLoop
from simulator.interaction.api_budget import (
    ApiBudgetExceededError,
    check_budget_before_call,
    current_budget_snapshot,
    estimate_usage_cost_usd,
    pricing_for_model,
    record_api_usage,
    reset_in_memory_budget,
)


class ApiBudgetTest(unittest.TestCase):
    def tearDown(self) -> None:
        reset_in_memory_budget()

    def test_longest_prefix_pricing_and_usage_parsing(self) -> None:
        self.assertEqual(pricing_for_model("gpt-4.1-mini-2025-04-14"), (0.40, 0.10, 1.60))
        self.assertEqual(pricing_for_model("gpt-4.1-2025-04-14"), (2.00, 0.50, 8.00))
        self.assertEqual(pricing_for_model("gpt-6-luna"), (0.25, 0.0625, 2.00))
        self.assertEqual(pricing_for_model("gpt-5.4"), (2.50, 0.25, 15.00))
        self.assertEqual(pricing_for_model("gpt-5.4-mini"), (0.75, 0.075, 4.50))
        self.assertEqual(pricing_for_model("gpt-6.3-astra"), (8.00, 0.40, 40.00))
        self.assertEqual(pricing_for_model("gpt-6-astra"), (8.00, 0.40, 40.00))
        self.assertEqual(pricing_for_model("gpt-6.1-sol"), (2.50, 0.625, 15.00))
        self.assertEqual(pricing_for_model("Qwen/Qwen4-35B-A3B"), (0.12, 0.012, 0.96))
        self.assertEqual(pricing_for_model("Qwen/Qwen3.5-4B"), (0.10, 0.02, 0.50))
        self.assertEqual(
            pricing_for_model("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"),
            (0.57, 0.114, 1.44),
        )
        self.assertEqual(
            pricing_for_model("deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144"),
            (0.35, 0.035, 1.40),
        )
        self.assertEqual(pricing_for_model("moonshotai/Kimi-K2.6"), (2.205, 0.441, 5.49))
        self.assertEqual(pricing_for_model("unknown-frontier-model"), (2.50, 0.625, 10.00))

        # OpenAI usage with cached tokens
        cost, in_tok, out_tok = estimate_usage_cost_usd(
            "gpt-4.1-mini",
            {
                "prompt_tokens": 100_000,
                "completion_tokens": 10_000,
                "prompt_tokens_details": {"cached_tokens": 50_000},
            },
        )
        self.assertEqual((in_tok, out_tok), (100_000, 10_000))
        # (50k * 0.40 + 50k * 0.10 + 10k * 1.60) / 1e6 = 0.041
        self.assertAlmostEqual(cost, 0.041, places=6)

        # Fallback when usage is missing
        cost_fb, in_fb, out_fb = estimate_usage_cost_usd(
            "gpt-4.1-mini", None, fallback_input_tokens=10_000, fallback_output_tokens=1_000
        )
        self.assertEqual((in_fb, out_fb), (10_000, 1_000))
        self.assertAlmostEqual(cost_fb, 0.0056, places=6)

    def test_shared_flock_ledger_concurrent_updates_and_hard_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "budget.json"
            with patch.dict(
                os.environ,
                {
                    "INTERACTIVEWORLD_API_BUDGET_USD": "10.00",
                    "INTERACTIVEWORLD_API_BUDGET_LEDGER": str(ledger),
                },
            ):
                errors: list[Exception] = []

                def _worker(role: str) -> None:
                    try:
                        for _ in range(10):
                            record_api_usage(
                                model="gpt-4.1-mini",
                                role=role,
                                usage={"prompt_tokens": 10_000, "completion_tokens": 1_000},
                            )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)

                threads = [threading.Thread(target=_worker, args=(f"r{i}",)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])
                snap = current_budget_snapshot()
                self.assertEqual(snap["calls"], 40)
                self.assertAlmostEqual(float(snap["total_usd"]), 40 * 0.0056, places=6)
                self.assertEqual(list(Path(tmpdir).glob(".api_budget_tmp_*")), [])

            with patch.dict(
                os.environ,
                {
                    "INTERACTIVEWORLD_API_BUDGET_USD": "0.10",
                    "INTERACTIVEWORLD_API_BUDGET_LEDGER": str(ledger),
                },
            ):
                with self.assertRaises(ApiBudgetExceededError):
                    check_budget_before_call(model="gpt-4.1-mini", role="assistant")

    def test_provider_assistant_propagates_budget_error_without_swallowing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "budget.json"
            env = {
                "TEST_FAKE_KEY": "sk-test-fake-000",
                "INTERACTIVEWORLD_API_BUDGET_USD": "0.005",
                "INTERACTIVEWORLD_API_BUDGET_LEDGER": str(ledger),
                "INTERACTIVEWORLD_API_BUDGET_ENFORCE_ALL": "1",
            }
            fake_payload = {
                "choices": [{"message": {"content": "$silent$"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20_000, "completion_tokens": 1_000},
            }
            with patch.dict(os.environ, env):
                assistant = ab.ProviderAssistant(
                    "openai-compatible",
                    model="gpt-4.1-mini",
                    base_url="http://127.0.0.1:9999/v1",
                    api_key_env="TEST_FAKE_KEY",
                )
                with patch.object(
                    assistant.client, "_post_provider", return_value=fake_payload
                ) as post_mock:
                    with self.assertRaises(ApiBudgetExceededError):
                        assistant.generate([{"role": "user", "content": "hi"}])
                    self.assertEqual(post_mock.call_count, 1)
                    # Second call must fail BEFORE hitting _post_provider
                    with self.assertRaises(ApiBudgetExceededError):
                        assistant.generate([{"role": "user", "content": "hi again"}])
                    self.assertEqual(post_mock.call_count, 1)
                self.assertEqual(assistant.stats()["http_fail"], 0)

    def test_loopback_exempt_when_enforce_all_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "budget.json"
            env = {
                "INTERACTIVEWORLD_API_BUDGET_USD": "0.0001",
                "INTERACTIVEWORLD_API_BUDGET_LEDGER": str(ledger),
            }
            fake_payload = {
                "choices": [{"message": {"content": "$silent$"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50_000, "completion_tokens": 5_000},
            }
            with patch.dict(os.environ, env, clear=False):
                os.environ.pop("INTERACTIVEWORLD_API_BUDGET_ENFORCE_ALL", None)
                client = ab.ProviderClient(
                    "openai-compatible",
                    model="local-qwen",
                    base_url="http://127.0.0.1:9999/v1",
                    role="assistant",
                )
                with patch.object(client, "_post_provider", return_value=fake_payload):
                    out = client.complete({"messages": [{"role": "user", "text": "hi"}]})
                self.assertTrue(out["ok"])
                self.assertFalse(ledger.exists())

    def test_human_gateway_and_protocol_abort_immediately_on_budget_exceeded(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "budget.json"
            ledger.write_text(json.dumps({"total_usd": 5.0, "calls": 10}), encoding="utf-8")
            env = {
                "TEST_FAKE_KEY": "sk-test-fake-000",
                "INTERACTIVEWORLD_API_BUDGET_USD": "2.0",
                "INTERACTIVEWORLD_API_BUDGET_LEDGER": str(ledger),
                "INTERACTIVEWORLD_API_BUDGET_ENFORCE_ALL": "1",
            }
            with patch.dict(os.environ, env):
                client = ab.ProviderClient(
                    "openai-compatible",
                    model="gpt-4.1-mini",
                    base_url="http://127.0.0.1:9999/v1",
                    role="human",
                    api_key_env="TEST_FAKE_KEY",
                )
                gw = ab.HumanProviderGateway(client).start()
                try:
                    proto = IsaacAgentLoop()
                    proto.human_server = gw.url
                    proto._n = {}
                    proto.human_http_attempt_limit = 3
                    with patch.object(client, "_post_provider") as post_mock:
                        with self.assertRaises(ApiBudgetExceededError):
                            proto._request_human_completion(
                                {"messages": [{"role": "user", "text": "go"}]}, "", 0
                            )
                        self.assertEqual(post_mock.call_count, 0)
                        self.assertEqual(proto._n.get("human_http_retries", 0), 0)
                        self.assertEqual(proto._n.get("human_http_fail", 0), 0)
                finally:
                    gw.close()

    def test_corrupt_ledger_fails_closed_and_nan_budget_ignored(self) -> None:
        from simulator.interaction import api_budget as bud

        with patch.dict(os.environ, {"INTERACTIVEWORLD_API_BUDGET_USD": "nan"}):
            self.assertIsNone(bud.configured_budget_usd())
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "budget.json"
            ledger.write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                bud._read_ledger_unlocked(ledger)

    def test_anthropic_cache_tokens_and_provider_prefix_pricing(self) -> None:
        from simulator.interaction import api_budget as bud

        # Anthropic input_tokens is uncached-only; cache_read/creation are additive.
        cost, in_tok, out_tok = bud.estimate_usage_cost_usd(
            "anthropic/claude-sonnet-4-5",
            {
                "input_tokens": 1000,
                "cache_read_input_tokens": 2000,
                "cache_creation_input_tokens": 1000,
                "output_tokens": 500,
            },
        )
        self.assertEqual(in_tok, 4000)
        self.assertEqual(out_tok, 500)
        # (1000*3.0 + 2000*0.3 + 1000*3.75 + 500*15.0) / 1e6 = 0.01485
        self.assertAlmostEqual(cost, 0.01485, places=6)
        self.assertEqual(bud.pricing_for_model("google/gemini-2.5-flash"), (0.15, 0.0375, 0.60))

        # Gemini 2.5 thoughtsTokenCount must be included in output tokens
        g_cost, g_in, g_out = bud.estimate_usage_cost_usd(
            "gemini-2.5-flash",
            {"promptTokenCount": 1000, "candidatesTokenCount": 200, "thoughtsTokenCount": 1800},
        )
        self.assertEqual(g_in, 1000)
        self.assertEqual(g_out, 2000)
        self.assertAlmostEqual(g_cost, (1000 * 0.15 + 2000 * 0.60) / 1e6, places=7)

        # Tinker Serverless Serving (:peft:262144:serving) multimodal pricing
        self.assertEqual(
            bud.pricing_for_model("Qwen/Qwen4-35B-A3B:peft:262144:serving"),
            (0.12, 0.012, 0.96),
        )
        self.assertEqual(
            bud.pricing_for_model("thinkingmachines/Inkling-2-Small:peft:262144:serving"),
            (0.30, 0.03, 1.00),
        )
        self.assertEqual(
            bud.pricing_for_model("zai-org/GLM-5.3-Flash:peft:262144:serving"),
            (0.60, 0.12, 1.40),
        )
        self.assertEqual(
            bud.pricing_for_model("deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144:serving"),
            (0.35, 0.035, 1.40),
        )
        from simulator.interaction.assistant_backend import _billed_provider_host, _official_provider_host

        tinker_ep = "https://serving.thinkingmachines.dev/prod/oai/api/v1/chat/completions"
        self.assertTrue(_billed_provider_host("openai-compatible", tinker_ep))
        self.assertFalse(_official_provider_host("openai-compatible", tinker_ep))
        self.assertFalse(_billed_provider_host("openai-compatible", "http://127.0.0.1:18200/v1/chat/completions"))

    def test_bridge_429_budget_exceeded_raises_immediately_without_retry(self) -> None:
        import io
        import urllib.error

        with patch.dict(os.environ, {"TINKER_BRIDGE_LOCAL_KEY": "tinker-vision-bridge"}):
            client = ab.ProviderClient(
                "openai-compatible",
                model="Qwen/Qwen4-35B-A3B",
                base_url="http://127.0.0.1:19200/v1",
                role="assistant",
                api_key_env="TINKER_BRIDGE_LOCAL_KEY",
            )
            calls = 0

            def _fake_open(_req, _timeout):
                nonlocal calls
                calls += 1
                body = json.dumps({"error": {"type": "budget_exceeded", "message": "API budget cap exceeded"}}).encode()
                raise urllib.error.HTTPError(
                    client.endpoint, 429, "Too Many Requests", {}, io.BytesIO(body)
                )

            with patch("simulator.interaction.assistant_backend._open_http_request", side_effect=_fake_open):
                with self.assertRaises(ab.ApiBudgetExceededError):
                    client._post_provider({"model": client.model, "messages": []}, "k", 5.0)
            self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()

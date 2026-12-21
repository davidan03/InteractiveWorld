# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import unittest
import urllib.error
from unittest.mock import patch

from simulator.interaction.assistant_backend import (
    AssistantBackendError,
    HttpJsonAssistant,
    make_backend,
    select_temporal_image_batches,
)


class _Image:
    def save(self, stream, *, format: str, compress_level: int = 1) -> None:
        del compress_level
        if format != "PNG":
            raise AssertionError(f"unexpected format: {format}")
        stream.write(b"portable-png")


class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *unused: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


class HttpJsonBackendTest(unittest.TestCase):
    def test_factory_exposes_only_portable_http_json(self) -> None:
        backend = make_backend(
            "http-json",
            url="http://127.0.0.1:8802/generate",
        )
        self.assertIsInstance(backend, HttpJsonAssistant)
        with self.assertRaisesRegex(AssistantBackendError, "supported backend"):
            make_backend("provider-specific")

    def test_cleartext_transport_is_loopback_only(self) -> None:
        with self.assertRaisesRegex(AssistantBackendError, "cleartext HTTP"):
            HttpJsonAssistant(url="http://models.example.com/generate")
        HttpJsonAssistant(url="https://models.example.com/generate")

    def test_request_and_response_follow_documented_contract(self) -> None:
        backend = HttpJsonAssistant(
            url="http://127.0.0.1:8802/generate",
            max_new_tokens=24,
            frame_cap=4,
        )
        messages = [
            {"role": "system", "content": "System prompt"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": _Image()},
                    {"type": "text", "text": "Latest segment."},
                ],
            },
        ]
        with patch(
            "simulator.interaction.assistant_backend._open_http_request",
            return_value=_Response({"ok": True, "text": "$silent$"}),
        ) as request:
            self.assertEqual(backend.generate(messages), "$silent$")

        payload = json.loads(request.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["system"], "System prompt")
        self.assertEqual(payload["max_new_tokens"], 24)
        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertEqual(payload["messages"][0]["text"], "Latest segment.")
        self.assertEqual(len(payload["messages"][0]["images_b64"]), 1)
        self.assertEqual(backend.stats()["backend"], "http-json")

    def test_http_error_does_not_expose_a_gateway_route_token(self) -> None:
        token = "unrecorded-route-token"
        url = f"http://127.0.0.1:8802/generate/{token}"
        backend = HttpJsonAssistant(url=url)
        error = urllib.error.HTTPError(url, 404, "not found", {}, None)

        with patch(
            "simulator.interaction.assistant_backend._open_http_request",
            side_effect=error,
        ):
            with self.assertRaises(AssistantBackendError) as raised:
                backend.probe()

        self.assertNotIn(token, str(raised.exception))

    def test_temporal_selection_keeps_recent_turns(self) -> None:
        selected = select_temporal_image_batches(
            [["old-1", "old-2"], ["recent-1"], ["recent-2"]],
            frame_cap=3,
        )
        self.assertEqual(selected, [["old-2"], ["recent-1"], ["recent-2"]])

    def test_http_assistant_retries_transient_error_and_sends_reasoning_effort(self) -> None:
        import os
        from simulator.interaction.assistant_backend import _request_for_provider

        backend = HttpJsonAssistant(url="http://127.0.0.1:8802/generate")
        attempts = {"n": 0}

        def _flaky(_req, timeout_s=0.0):
            del timeout_s
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.URLError("RemoteDisconnected")
            return _Response({"ok": True, "text": "$silent$"})

        with patch(
            "simulator.interaction.assistant_backend._open_http_request",
            side_effect=_flaky,
        ), patch("simulator.interaction.assistant_backend.time.sleep"):
            reply = backend.generate([{"role": "user", "content": "hi"}])
        self.assertEqual(reply, "$silent$")
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(backend.stats()["http_fail"], 0)

        with patch.dict(os.environ, {"INTERACTIVEWORLD_OPENAI_REASONING_EFFORT": "low"}):
            payload = _request_for_provider(
                "openai-compatible",
                "gpt-6.3-astra",
                {"messages": [{"role": "user", "text": "hi"}]},
                official_api=True,
            )
        self.assertEqual(payload.get("reasoning_effort"), "low")
        self.assertNotIn("temperature", payload)

    def test_provider_client_retries_transient_503_and_skips_400_and_loopback(self) -> None:
        import io
        import types
        from simulator.interaction.assistant_backend import (
            AssistantBackendError,
            ProviderClient,
            _StreamedHTTPResponse,
            _is_loopback_url,
        )

        self.assertTrue(_is_loopback_url("http://127.0.0.1:8802/generate"))
        self.assertTrue(_is_loopback_url("http://localhost:8000/v1"))
        self.assertFalse(_is_loopback_url("https://api.openai.com/v1/chat/completions"))

        client = ProviderClient(
            "openai-compatible",
            model="gpt-4.1-mini",
            base_url="http://127.0.0.1:8802/v1",
            role="assistant",
        )
        attempts = {"n": 0}

        def _flaky_503(_req, timeout_s=0.0):
            del timeout_s
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.HTTPError(
                    _req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b'{"error":"busy"}')
                )
            return _Response({"choices": [{"message": {"content": "ok"}}]})

        with patch(
            "simulator.interaction.assistant_backend._open_http_request",
            side_effect=_flaky_503,
        ), patch("simulator.interaction.assistant_backend.time.sleep"):
            out = client.complete({"messages": [{"role": "user", "text": "hi"}]})
        self.assertTrue(out["ok"])
        self.assertEqual(attempts["n"], 2)

        bad_attempts = {"n": 0}

        def _perm_400(_req, timeout_s=0.0):
            del timeout_s
            bad_attempts["n"] += 1
            raise urllib.error.HTTPError(
                _req.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"bad"}')
            )

        with patch(
            "simulator.interaction.assistant_backend._open_http_request",
            side_effect=_perm_400,
        ), patch("simulator.interaction.assistant_backend.time.sleep"):
            with self.assertRaises(AssistantBackendError) as ctx:
                client.complete({"messages": [{"role": "user", "text": "hi"}]})
        self.assertEqual(bad_attempts["n"], 1)
        self.assertTrue(getattr(ctx.exception, "nonretryable", False))

        class _FakeTimeout(Exception):
            pass

        class _BadRaw:
            def read(self, *_a):
                raise _FakeTimeout("timed out")

        streamed = _StreamedHTTPResponse(types.SimpleNamespace(raw=_BadRaw(), close=lambda: None))
        with self.assertRaises(TimeoutError):
            streamed.read()

        # Verify ALL_PROXY is also bypassed for loopback URLs when requests is used
        import os
        from simulator.interaction.assistant_backend import _open_http_request

        seen_proxies: list[object] = []

        class _FakeResp:
            status_code = 200
            headers: dict[str, str] = {}
            raw = io.BytesIO(b"{}")

            def close(self) -> None:
                pass

        fake_session = types.SimpleNamespace(
            request=lambda **kw: (seen_proxies.append(kw.get("proxies")), _FakeResp())[1]
        )
        with patch.dict(os.environ, {"ALL_PROXY": "http://proxy.invalid:3128"}), patch(
            "simulator.interaction.assistant_backend._get_requests_session",
            return_value=fake_session,
        ):
            _open_http_request(
                urllib.request.Request("http://127.0.0.1:8802/generate", data=b"{}"),
                5.0,
            )
        self.assertEqual(seen_proxies, [{"http": None, "https": None, "all": None}])

        # Semantic verifier must propagate ApiBudgetExceededError instead of swallowing it
        from simulator.interaction.api_budget import ApiBudgetExceededError
        from simulator.interaction.taskpack_human_runtime import (
            HumanModelSemanticVerifier,
        )

        verifier = object.__new__(HumanModelSemanticVerifier)
        verifier._endpoint = "http://127.0.0.1:9999/generate"
        verifier._timeout_s = 5.0
        verifier._catalog = {}
        verifier.calls = 0
        verifier._transport = lambda _ep, _p, _t: {
            "ok": False,
            "error": "cap reached",
            "budget_exceeded": True,
        }
        with self.assertRaises(ApiBudgetExceededError):
            verifier({"assistant_text": "hello", "observation": {"relations": []}})

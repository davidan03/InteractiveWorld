# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Portable model transports for InteractiveWorld Assistant and Human agents.

The public model endpoint uses one provider-neutral HTTP JSON contract.

Request::

    {
      "system": "...",
      "messages": [
        {"role": "user", "text": "...", "images_b64": ["<PNG base64>"]},
        {"role": "assistant", "text": "..."}
      ],
      "max_new_tokens": 96,
      "temperature": 0.0,
      "do_sample": false
    }

Response::

    {"ok": true, "text": "..."}

An unsuccessful service response is ``{"ok": false, "error": "..."}``.
The same internal request is translated to generic HTTP JSON, OpenAI-compatible
Chat Completions, Anthropic Messages, or Google Gemini REST.  Only the Python
standard library is used.  HTTPS is accepted for any host; cleartext HTTP is
restricted to loopback.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Any, NoReturn, TypeVar

from simulator.interaction.api_budget import (
    ApiBudgetExceededError,
    check_budget_before_call,
    current_budget_snapshot,
    record_api_usage,
)

_RECENT_IMAGE_BATCHES = 2
_ANTHROPIC_DEFAULT_MAX_TOKENS = 1024
_MAX_GATEWAY_BODY_BYTES = 128 * 1024 * 1024
_MAX_PROVIDER_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_API_KEY_BYTES = 8 * 1024
_MAX_URL_CHARS = 8 * 1024
_PROVIDERS = ("http-json", "openai-compatible", "openai-realtime", "anthropic", "gemini")
_OPENAI_FIXED_TEMP_RE = re.compile(r"^(?:o\d+|gpt-[56])(?:$|[.-])", re.IGNORECASE)
_T = TypeVar("_T")
_LOG: logging.Logger = logging.getLogger(__name__)


class AssistantBackendError(RuntimeError):
    """The configured Assistant transport is invalid or unavailable."""


def _uniform_indices(length: int, count: int) -> list[int]:
    if count <= 0:
        return []
    if count >= length:
        return list(range(length))
    return [((index + 1) * length + count - 1) // count - 1 for index in range(count)]


def select_temporal_image_batches(
    batches: list[list[_T]],
    frame_cap: int,
    recent_batch_count: int = _RECENT_IMAGE_BATCHES,
) -> list[list[_T]]:
    """Keep recent visual turns intact and uniformly sample older frames."""
    selected: list[list[_T]] = [[] for _ in batches]
    refs = [
        (batch_index, item_index, item)
        for batch_index, batch in enumerate(batches)
        for item_index, item in enumerate(batch)
    ]
    if frame_cap <= 0 or len(refs) <= frame_cap:
        return [list(batch) for batch in batches]

    recent_indices = set(
        [
            batch_index
            for batch_index in range(len(batches) - 1, -1, -1)
            if batches[batch_index]
        ][: max(0, recent_batch_count)]
    )
    older_refs = [ref for ref in refs if ref[0] not in recent_indices]
    recent_refs = [ref for ref in refs if ref[0] in recent_indices]
    if len(recent_refs) >= frame_cap:
        if any(len(batch) > frame_cap for batch in batches):
            kept_refs = [
                refs[index] for index in _uniform_indices(len(refs), frame_cap)
            ]
        else:
            kept_refs = recent_refs[-frame_cap:]
    else:
        older_count = min(frame_cap - len(recent_refs), len(older_refs))
        kept_refs = [
            older_refs[index]
            for index in _uniform_indices(len(older_refs), older_count)
        ]
        kept_refs.extend(recent_refs)

    kept_positions = {
        (batch_index, item_index) for batch_index, item_index, _item in kept_refs
    }
    for batch_index, item_index, item in refs:
        if (batch_index, item_index) in kept_positions:
            selected[batch_index].append(item)
    return selected


def _parse_http_url(url: str, label: str) -> tuple[urllib.parse.SplitResult, str]:
    if len(url) > _MAX_URL_CHARS or any(
        ord(character) < 32 or ord(character) == 127 for character in url
    ):
        raise AssistantBackendError(
            f"{label} is too long or contains unsupported control characters"
        )
    try:
        parsed = urllib.parse.urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise AssistantBackendError(f"{label} is not a valid URL") from exc
    if parsed.scheme not in {"http", "https"} or not hostname:
        raise AssistantBackendError(f"{label} must be an http(s) URL")
    if port is not None and port == 0:
        raise AssistantBackendError(f"{label} must use a valid network port")
    if parsed.username is not None or parsed.password is not None:
        raise AssistantBackendError(f"{label} must not contain credentials")
    if parsed.fragment:
        raise AssistantBackendError(f"{label} must not contain a URL fragment")
    if parsed.query:
        raise AssistantBackendError(
            f"{label} must not contain a query string; use headers for credentials"
        )
    return parsed, hostname


def _validate_ws_transport(url: str, label: str) -> None:
    if len(url) > 4096 or any(
        character.isspace() or ord(character) < 32 or ord(character) == 127
        for character in url
    ):
        raise AssistantBackendError(f"{label} contains unsupported characters")
    try:
        parsed = urllib.parse.urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise AssistantBackendError(f"{label} is not a valid URL") from exc
    if parsed.scheme not in {"http", "https", "ws", "wss"} or not hostname:
        raise AssistantBackendError(f"{label} must be an http(s) or ws(s) URL")
    if port is not None and port == 0:
        raise AssistantBackendError(f"{label} must use a valid network port")
    if parsed.username is not None or parsed.password is not None:
        raise AssistantBackendError(f"{label} must not contain credentials")
    if parsed.fragment:
        raise AssistantBackendError(f"{label} must not contain a URL fragment")
    if parsed.scheme in {"https", "wss"} or hostname == "localhost":
        return
    try:
        is_loopback = ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise AssistantBackendError(
            f"{label} uses cleartext WS/HTTP to a non-loopback host; "
            "use WSS/HTTPS or a loopback endpoint"
        )


def _validate_http_transport(url: str, label: str) -> None:
    parsed, hostname = _parse_http_url(url, label)
    if parsed.scheme == "https" or hostname == "localhost":
        return
    try:
        is_loopback = ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise AssistantBackendError(
            f"{label} uses cleartext HTTP to a non-loopback host; "
            "use HTTPS or a loopback endpoint"
        )


def _url_origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise AssistantBackendError("HTTP URL contains an invalid port") from exc
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return parsed.scheme.lower(), str(parsed.hostname or "").lower(), port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow redirects only when the transport security boundary is unchanged."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        target = urllib.parse.urljoin(req.full_url, newurl)
        _validate_http_transport(target, "provider redirect URL")
        if _url_origin(req.full_url) != _url_origin(target):
            raise AssistantBackendError(
                "provider redirect changed origin or transport security"
            )
        return super().redirect_request(req, fp, code, msg, headers, target)


_HTTP_THREAD_LOCAL = threading.local()
_MAX_HTTP_REDIRECTS = 5


class _StreamedHTTPResponse:
    """Context-manager adapter over a keep-alive ``requests.Response``."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self._raw = response.raw
        if hasattr(self._raw, "decode_content"):
            self._raw.decode_content = True

    def read(self, amt: int = -1) -> bytes:
        try:
            if amt is None or amt < 0:
                return self._raw.read()
            chunks: list[bytes] = []
            remaining = int(amt)
            while remaining > 0:
                chunk = self._raw.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks)
        except TimeoutError:
            raise
        except Exception as exc:  # noqa: BLE001
            name = type(exc).__name__.lower()
            if "timeout" in name:
                raise TimeoutError(str(exc)) from exc
            raise urllib.error.URLError(str(exc)) from exc

    @property
    def headers(self) -> Any:
        return self._response.headers

    def iter_lines(self) -> Any:
        try:
            total = 0
            for raw_line in self._response.iter_lines(
                chunk_size=1, decode_unicode=False
            ):
                if raw_line is None:
                    continue
                total += len(raw_line) + 1
                if total > _MAX_PROVIDER_RESPONSE_BYTES:
                    raise AssistantBackendError(
                        "provider streaming response exceeds the response size limit"
                    )
                yield raw_line.decode("utf-8", errors="replace")
        except AssistantBackendError:
            raise
        except TimeoutError:
            raise
        except Exception as exc:  # noqa: BLE001
            name = type(exc).__name__.lower()
            if "timeout" in name:
                raise TimeoutError(str(exc)) from exc
            raise urllib.error.URLError(str(exc)) from exc

    def close(self) -> None:
        self._response.close()

    def __enter__(self) -> "_StreamedHTTPResponse":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def _get_requests_session() -> Any | None:
    session = getattr(_HTTP_THREAD_LOCAL, "session", None)
    if session is not None:
        return session
    try:
        import requests  # type: ignore[import-not-found]
    except ImportError:
        return None
    session = requests.Session()
    _HTTP_THREAD_LOCAL.session = session
    return session


def _reset_requests_session() -> None:
    session = getattr(_HTTP_THREAD_LOCAL, "session", None)
    if session is not None:
        try:
            session.close()
        except Exception:  # noqa: BLE001
            pass
        _HTTP_THREAD_LOCAL.session = None


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def open_url_bypassing_loopback_proxy(
    request: urllib.request.Request | str, timeout_s: float
) -> Any:
    url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
    if _is_loopback_url(url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout_s)
    return urllib.request.urlopen(request, timeout=timeout_s)


def _open_http_request(request: urllib.request.Request, timeout_s: float) -> Any:
    url = request.full_url
    is_loopback = _is_loopback_url(url)
    session = _get_requests_session()
    if session is None:
        handlers: list[Any] = [_SameOriginRedirectHandler()]
        if is_loopback:
            handlers.insert(0, urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        return opener.open(request, timeout=timeout_s)
    import requests  # type: ignore[import-not-found]

    method = request.get_method()
    headers = dict(request.header_items())
    data = request.data
    proxies = {"http": None, "https": None, "all": None} if is_loopback else None
    retried_stale = False
    for _ in range(_MAX_HTTP_REDIRECTS + 1):
        try:
            resp = session.request(
                method=method,
                url=url,
                headers=headers,
                data=data,
                timeout=timeout_s,
                allow_redirects=False,
                stream=True,
                proxies=proxies,
            )
        except requests.Timeout as exc:
            raise TimeoutError(str(exc)) from exc
        except requests.exceptions.ConnectionError as exc:
            if not retried_stale:
                retried_stale = True
                _reset_requests_session()
                fresh = _get_requests_session()
                if fresh is not None:
                    session = fresh
                    continue
            raise urllib.error.URLError(str(exc)) from exc
        except requests.RequestException as exc:
            raise urllib.error.URLError(str(exc)) from exc
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location") or ""
            resp.close()
            if not location:
                raise urllib.error.URLError("redirect response missing Location header")
            target = urllib.parse.urljoin(url, location)
            _validate_http_transport(target, "provider redirect URL")
            if _url_origin(url) != _url_origin(target):
                raise AssistantBackendError(
                    "provider redirect changed origin or transport security"
                )
            if resp.status_code == 303 or (
                resp.status_code in (301, 302) and method == "POST"
            ):
                method = "GET"
                data = None
            url = target
            continue
        if resp.status_code >= 400:
            try:
                body = _StreamedHTTPResponse(resp).read(_MAX_PROVIDER_RESPONSE_BYTES + 1)
            finally:
                resp.close()
            raise urllib.error.HTTPError(
                url,
                resp.status_code,
                resp.reason or "",
                resp.headers,
                io.BytesIO(body),
            )
        return _StreamedHTTPResponse(resp)
    raise urllib.error.URLError("too many provider redirects")


def _read_http_response(response: Any, label: str) -> bytes:
    body = response.read(_MAX_PROVIDER_RESPONSE_BYTES + 1)
    if len(body) > _MAX_PROVIDER_RESPONSE_BYTES:
        raise AssistantBackendError(f"{label} exceeds the response size limit")
    return body


def _request_timeout(requested: float | None, default: float, label: str) -> float:
    raw = default if requested is None else requested
    if type(raw) not in (int, float):
        raise AssistantBackendError(f"{label} timeout must be positive and finite")
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise AssistantBackendError(f"{label} timeout must be positive and finite")
    return value


def _pil_to_png_bytes(image: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def _split_messages(messages: list[dict]) -> tuple[str, list[Any], str, list[str]]:
    system = ""
    images: list[Any] = []
    texts: list[str] = []
    audios_b64: list[str] = []
    for message in messages:
        if message.get("role") == "system":
            system = str(message.get("content") or "")
            continue
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        for block in content or []:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "image":
                images.append(block["image"])
            elif block.get("type") == "text":
                texts.append(str(block.get("text") or ""))
            elif block.get("type") == "audio_wav_b64":
                b64 = str(block.get("data") or block.get("audio_wav_b64") or "")
                if b64:
                    audios_b64.append(b64)
    return system, images, "\n".join(text for text in texts if text), audios_b64


def _history_with_temporal_images(
    history: list[dict[str, Any]],
    frame_cap: int,
    *,
    max_audio_turns: int = 4,
) -> list[dict[str, Any]]:
    wire_history = [dict(row) for row in history]
    user_positions: list[int] = []
    batches: list[list[str]] = []
    audio_positions: list[int] = []
    for position, row in enumerate(history):
        if row.get("role") != "user":
            continue
        user_positions.append(position)
        batches.append(list(row.get("images_b64") or []))
        if row.get("audio_wav_b64"):
            audio_positions.append(position)
    selected = select_temporal_image_batches(batches, frame_cap)
    for position, images in zip(user_positions, selected):
        wire_history[position].pop("images_b64", None)
        if images:
            wire_history[position]["images_b64"] = images
    if max_audio_turns >= 0 and len(audio_positions) > max_audio_turns:
        keep = set(audio_positions[-max_audio_turns:]) if max_audio_turns > 0 else set()
        for position in audio_positions:
            if position not in keep:
                wire_history[position].pop("audio_wav_b64", None)
    return wire_history


def _count_history_images(history: list[dict[str, Any]]) -> int:
    return sum(len(row.get("images_b64") or []) for row in history)


def _current_capture_provenance(capture: Any, frame_count: int) -> list[dict]:
    if capture is None or not getattr(capture, "active", False):
        return []
    return capture.current_frame_provenance(frame_count)


def _selected_capture_provenance(
    batches: list[list[dict]], frame_cap: int
) -> list[dict]:
    return [
        provenance
        for batch in select_temporal_image_batches(batches, frame_cap)
        for provenance in batch
    ]


class AssistantBackend:
    """Conversation-scoped interface shared by HTTP and scripted assistants."""

    name = "base"
    _OBSERVATIONAL_LIST_FIELDS = ("_history", "_frame_provenance_batches")
    _OBSERVATIONAL_SCALAR_FIELDS = ("system",)

    def __init__(self) -> None:
        self._n: dict[str, int] = {}
        self._latency_s: list[float] = []
        self.request_visual_policy = ""
        self.capture: Any = None

    def reset(self) -> None:
        raise NotImplementedError

    def generate(self, messages: list[dict]) -> str:
        raise NotImplementedError

    def probe(self) -> str:
        raise NotImplementedError

    def decision_text(self, raw: str) -> str:
        return raw

    def turn_metadata(self) -> dict[str, object]:
        return {}

    def audit_messages(self, original: list[dict]) -> list[dict]:
        return original

    def close(self) -> None:
        return None

    def snapshot_observational_state(self) -> dict[str, object]:
        state: dict[str, object] = {}
        for name in self._OBSERVATIONAL_LIST_FIELDS:
            value = getattr(self, name, None)
            if isinstance(value, list):
                state[name] = list(value)
        for name in self._OBSERVATIONAL_SCALAR_FIELDS:
            if hasattr(self, name):
                state[name] = getattr(self, name)
        return state

    def restore_observational_state(self, snapshot: Mapping[str, object]) -> None:
        for name in self._OBSERVATIONAL_LIST_FIELDS:
            value = snapshot.get(name)
            if isinstance(value, list):
                setattr(self, name, list(value))
        for name in self._OBSERVATIONAL_SCALAR_FIELDS:
            if name in snapshot:
                setattr(self, name, snapshot[name])

    def stats(self) -> dict[str, object]:
        latency = sorted(self._latency_s)
        return {
            "backend": self.name,
            "calls": self._n.get("calls", 0),
            "http_fail": self._n.get("http_fail", 0),
            "empty": self._n.get("empty", 0),
            "latency_p50_s": (
                round(latency[len(latency) // 2], 2) if latency else None
            ),
            "latency_total_s": round(sum(latency), 1),
        }

    def _bump(self, key: str, count: int = 1) -> None:
        self._n[key] = self._n.get(key, 0) + count

    def _cap_rule(self) -> str:
        return self.request_visual_policy or (
            "keep the latest two visual turns and uniformly sample older frames"
        )

    def _capture_response(
        self,
        raw: str,
        latency_s: float | None = None,
        error: str = "",
    ) -> None:
        if self.capture is not None:
            self.capture.record_response(raw, latency_s, error)


class HttpJsonAssistant(AssistantBackend):
    """Provider-neutral HTTP JSON assistant with multi-turn visual history."""

    name = "http-json"

    def __init__(
        self,
        url: str,
        max_new_tokens: int | None = 96,
        temperature: float = 0.0,
        timeout_s: float = 180.0,
        frame_cap: int = 32,
    ) -> None:
        super().__init__()
        if url.startswith(("ws://", "wss://")):
            _validate_ws_transport(url, "assistant URL")
        else:
            _validate_http_transport(url, "assistant URL")
        _request_timeout(None, timeout_s, "assistant")
        if frame_cap < 0:
            raise AssistantBackendError("assistant frame cap must be non-negative")
        self.url = url
        self.max_new_tokens = (
            int(max_new_tokens)
            if max_new_tokens is not None and int(max_new_tokens) > 0
            else None
        )
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.frame_cap = int(frame_cap)
        self.system = ""
        self._history: list[dict[str, Any]] = []
        self._frame_provenance_batches: list[list[dict]] = []
        self.native_audio_out: bool = False
        self._last_native_audio: dict[str, Any] | None = None
        self.stream_ttft: bool = False
        self._last_ttft_s: float | None = None
        self._last_output_tokens: int | None = None

    def reset(self) -> None:
        self.system = ""
        self._history = []
        self._frame_provenance_batches = []
        self._last_native_audio = None
        self._last_ttft_s = None
        self._last_output_tokens = None

    def last_native_audio(self) -> dict[str, Any] | None:
        return self._last_native_audio

    def last_ttft_s(self) -> float | None:
        return self._last_ttft_s

    def last_output_tokens(self) -> int | None:
        return self._last_output_tokens

    def notify_barge_in(self, played_ms: int) -> bool:
        del played_ms
        return False

    def probe(self) -> str:
        request = {
            "system": "Reply with the single word OK.",
            "messages": [{"role": "user", "text": "Say OK."}],
            "max_new_tokens": 256,
            "temperature": 0.0,
            "do_sample": False,
        }
        response = self._post(request, timeout_s=min(self.timeout_s, 120.0))
        if response.get("ok") is not True:
            raise AssistantBackendError(
                f"assistant endpoint returned not-ok: {response.get('error')}"
            )
        text = response.get("text")
        if not isinstance(text, str) or not text.strip():
            raise AssistantBackendError("assistant endpoint returned an empty probe")
        return text

    def _post(
        self, request: Mapping[str, object], timeout_s: float | None = None
    ) -> dict[str, Any]:
        encoded = json.dumps(request).encode("utf-8")
        http_request = urllib.request.Request(
            self.url,
            data=encoded,
            headers={"Content-Type": "application/json"},
        )
        last_exc: Exception | None = None
        payload: Any = None
        timeout = _request_timeout(timeout_s, self.timeout_s, "assistant")
        for attempt in range(3):
            try:
                with _open_http_request(http_request, timeout) as response:
                    payload = json.loads(
                        _read_http_response(
                            response, "assistant endpoint response"
                        ).decode("utf-8")
                    )
                break
            except ApiBudgetExceededError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    last_exc = exc
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise AssistantBackendError(
                    f"assistant endpoint returned HTTP {exc.code}"
                ) from exc
            except urllib.error.URLError as exc:
                if attempt < 2:
                    last_exc = exc
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise AssistantBackendError("assistant endpoint request failed") from exc
            except TimeoutError as exc:
                if attempt < 2:
                    last_exc = exc
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise AssistantBackendError(
                    "assistant endpoint request timed out"
                ) from exc
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AssistantBackendError(
                    "assistant endpoint response is not valid UTF-8 JSON"
                ) from exc
        else:
            raise AssistantBackendError("assistant endpoint request failed") from last_exc
        if not isinstance(payload, dict):
            raise AssistantBackendError("assistant endpoint response must be an object")
        return payload

    def _capture_request(
        self, request: Mapping[str, Any], provenance: list[dict]
    ) -> None:
        capture = self.capture
        if capture is None or not getattr(capture, "active", False):
            return
        messages = request["messages"]
        encoded_images = [
            image for message in messages for image in (message.get("images_b64") or [])
        ]
        saved = capture.save_images(
            [("b64", image) for image in encoded_images],
            provenance=provenance,
        )
        position = 0
        redacted_messages = []
        for message in messages:
            row = {"role": message.get("role"), "text": message.get("text")}
            image_count = len(message.get("images_b64") or [])
            if image_count:
                row["images_b64_written_to"] = [
                    image.get("file")
                    for image in saved[position : position + image_count]
                ]
                position += image_count
            audio_count = len(message.get("audio_wav_b64") or [])
            if audio_count:
                row["audio_clips_count"] = audio_count
            redacted_messages.append(row)
        capture.record_request(
            self.name,
            {
                "url": self.url,
                "system": request["system"],
                "messages": redacted_messages,
                "max_new_tokens": request.get("max_new_tokens"),
                "temperature": request["temperature"],
                "do_sample": request["do_sample"],
            },
            saved,
            {
                "transport": "provider-neutral HTTP JSON",
                "flattened_history": False,
                "images_on_the_wire": "base64 PNG in each user turn",
                "n_history_turns": len(messages),
                "frame_cap": self.frame_cap or "uncapped",
                "n_cumulative_frames_before_cap": _count_history_images(self._history),
                "cap_rule": self._cap_rule(),
            },
        )

    def generate(self, messages: list[dict]) -> str:
        system, images, text, audios_b64 = _split_messages(messages)
        if system:
            self.system = system
        encoded_images = [
            base64.b64encode(_pil_to_png_bytes(image)).decode("ascii")
            for image in images
        ]
        turn: dict[str, Any] = {"role": "user", "text": text}
        if encoded_images:
            turn["images_b64"] = encoded_images
        if audios_b64:
            turn["audio_wav_b64"] = list(audios_b64)
        self._history.append(turn)
        self._frame_provenance_batches.append(
            _current_capture_provenance(self.capture, len(encoded_images))
        )
        wire_history = _history_with_temporal_images(self._history, self.frame_cap)
        selected_provenance = _selected_capture_provenance(
            self._frame_provenance_batches, self.frame_cap
        )
        request: dict[str, Any] = {
            "system": self.system,
            "messages": wire_history,
            "temperature": self.temperature,
            "do_sample": self.temperature > 0.0,
        }
        if self.max_new_tokens is not None:
            request["max_new_tokens"] = self.max_new_tokens
        if self.native_audio_out:
            request["native_audio_out"] = True
        if self.stream_ttft:
            request["stream_ttft"] = True
        self._last_native_audio = None
        self._last_ttft_s = None
        self._last_output_tokens = None
        self._capture_request(request, selected_provenance)

        started = time.perf_counter()
        self._bump("calls")
        try:
            response = self._post(request)
        except ApiBudgetExceededError:
            raise
        except Exception as exc:  # noqa: BLE001 - transport failure voids the run
            self._bump("http_fail")
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            self._capture_response("", time.perf_counter() - started, error)
            _LOG.warning("assistant HTTP request failed: %s", error)
            self._history.pop()
            self._frame_provenance_batches.pop()
            return ""

        latency = time.perf_counter() - started
        self._latency_s.append(latency)
        if response.get("ok") is not True:
            self._bump("http_fail")
            error = f"not-ok: {str(response.get('error'))[:200]}"
            self._capture_response("", latency, error)
            _LOG.warning("assistant endpoint returned %s", error)
            self._history.pop()
            self._frame_provenance_batches.pop()
            return ""
        reply = response.get("text")
        if not isinstance(reply, str):
            self._bump("http_fail")
            self._capture_response("", latency, "response text must be a string")
            self._history.pop()
            self._frame_provenance_batches.pop()
            return ""
        self._capture_response(reply, latency)
        if not reply.strip():
            self._bump("empty")
        ttft_val = response.get("provider_ttft_s")
        if isinstance(ttft_val, (int, float)) and ttft_val > 0.0:
            self._last_ttft_s = float(ttft_val)
        p_usage = response.get("provider_usage")
        if isinstance(p_usage, Mapping):
            raw_out_tok = (
                p_usage.get("completion_tokens")
                if p_usage.get("completion_tokens") is not None
                else (
                    p_usage.get("output_tokens")
                    if p_usage.get("output_tokens") is not None
                    else p_usage.get("candidatesTokenCount")
                )
            )
            if (
                isinstance(raw_out_tok, (int, float))
                and not isinstance(raw_out_tok, bool)
                and int(raw_out_tok) >= 0
            ):
                self._last_output_tokens = int(raw_out_tok)
        native_pcm_b64 = response.get("native_audio_pcm_b64")
        if isinstance(native_pcm_b64, str) and native_pcm_b64:
            self._last_native_audio = {
                "pcm_bytes": base64.b64decode(native_pcm_b64),
                "sample_rate": int(response.get("native_audio_sample_rate") or 24000),
                "duration_s": float(response.get("native_audio_duration_s") or 0.0),
                "item_id": str(response.get("realtime_item_id") or ""),
            }
        self._history.append({"role": "assistant", "text": reply})
        return reply


def normalize_provider(provider: str) -> str:
    """Return the canonical public provider name."""
    normalized = provider.strip().lower().replace("_", "-")
    aliases = {
        "google": "gemini",
        "openai": "openai-compatible",
        "openai-chat": "openai-compatible",
        "realtime": "openai-realtime",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in _PROVIDERS:
        supported = ", ".join(_PROVIDERS)
        raise AssistantBackendError(
            f"unknown model provider {provider!r}; supported backends/providers: "
            f"{supported}"
        )
    return normalized


def default_provider_base_url(provider: str) -> str:
    """Return the hosted default; local OpenAI-compatible servers override it."""
    normalized = normalize_provider(provider)
    defaults = {
        "http-json": "",
        "openai-compatible": "https://api.openai.com/v1",
        "openai-realtime": "wss://api.openai.com/v1/realtime",
        "anthropic": "https://api.anthropic.com/v1",
        "gemini": "https://generativelanguage.googleapis.com/v1beta",
    }
    return defaults[normalized]


def resolve_api_key_env(
    provider: str,
    role: str,
    requested_name: str = "",
    environ: Mapping[str, str] | None = None,
    base_url: str = "",
) -> str:
    """Resolve an environment-variable *name* without retaining its secret value."""
    normalized = normalize_provider(provider)
    environment = os.environ if environ is None else environ
    if requested_name:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", requested_name):
            raise AssistantBackendError(
                f"{role} API-key environment variable name is invalid"
            )
        if not environment.get(requested_name):
            raise AssistantBackendError(
                f"{role} API-key environment variable {requested_name!r} is unset"
            )
        return requested_name

    candidates = [f"INTERACTIVEWORLD_{role.upper()}_API_KEY"]
    credential_url = base_url or default_provider_base_url(normalized)
    if credential_url and _official_provider_host(normalized, credential_url):
        candidates.extend(
            {
                "http-json": (),
                "openai-compatible": ("OPENAI_API_KEY",),
                "openai-realtime": ("OPENAI_API_KEY",),
                "anthropic": ("ANTHROPIC_API_KEY",),
                "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            }[normalized]
        )
    return next((name for name in candidates if environment.get(name)), "")


def _append_endpoint(base_url: str, path_suffix: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    path = f"{parsed.path.rstrip('/')}/{path_suffix.lstrip('/')}"
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, path, parsed.query, "")
    )


def _provider_endpoint(provider: str, base_url: str, model: str) -> str:
    normalized = normalize_provider(provider)
    if normalized == "openai-realtime":
        _validate_ws_transport(base_url, f"{normalized} base URL")
        parsed = urllib.parse.urlsplit(base_url)
        scheme = {"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme)
        path = parsed.path.rstrip("/")
        if not path.endswith("/realtime"):
            path = f"{path}/realtime" if path else "/v1/realtime"
        query_items = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if not any(k == "model" for k, _ in query_items):
            query_items.append(("model", model))
        query = urllib.parse.urlencode(query_items)
        return urllib.parse.urlunsplit((scheme, parsed.netloc, path, query, ""))
    _validate_http_transport(base_url, f"{normalized} base URL")
    parsed = urllib.parse.urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if normalized == "http-json":
        return base_url
    if normalized == "openai-compatible":
        return (
            base_url
            if path.endswith("/chat/completions")
            else _append_endpoint(base_url, "chat/completions")
        )
    if normalized == "anthropic":
        return (
            base_url
            if path.endswith("/messages")
            else _append_endpoint(base_url, "messages")
        )
    if path.endswith(":generateContent"):
        return base_url
    escaped_model = urllib.parse.quote(model, safe="-._")
    suffix = f"{escaped_model}:generateContent"
    if not path.endswith("/models"):
        suffix = f"models/{suffix}"
    return _append_endpoint(base_url, suffix)


_BILLED_COMPATIBLE_HOSTS: frozenset[str] = frozenset(
    {
        "serving.thinkingmachines.dev",
        "tinker.thinkingmachines.dev",
    }
)


def _official_provider_host(provider: str, endpoint: str) -> bool:
    hostname = urllib.parse.urlsplit(endpoint).hostname
    return hostname == {
        "openai-compatible": "api.openai.com",
        "openai-realtime": "api.openai.com",
        "anthropic": "api.anthropic.com",
        "gemini": "generativelanguage.googleapis.com",
    }.get(provider)


def _billed_provider_host(provider: str, endpoint: str) -> bool:
    if _official_provider_host(provider, endpoint):
        return True
    hostname = (urllib.parse.urlsplit(endpoint).hostname or "").strip().lower()
    return provider == "openai-compatible" and hostname in _BILLED_COMPATIBLE_HOSTS


def _wire_messages(request: Mapping[str, object]) -> list[dict[str, object]]:
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise AssistantBackendError("model request messages must be a list")
    rows: list[dict[str, object]] = []
    for index, raw in enumerate(messages):
        if not isinstance(raw, Mapping):
            raise AssistantBackendError(
                f"model request message {index} is not an object"
            )
        role = str(raw.get("role") or "")
        if role not in {"user", "assistant"}:
            raise AssistantBackendError(
                f"model request message {index} has unsupported role {role!r}"
            )
        raw_images = raw.get("images_b64") or []
        if not isinstance(raw_images, list) or not all(
            isinstance(value, str) for value in raw_images
        ):
            raise AssistantBackendError(
                f"model request message {index} images_b64 must be a string list"
            )
        raw_audios = raw.get("audio_wav_b64") or []
        if not isinstance(raw_audios, list) or not all(
            isinstance(value, str) for value in raw_audios
        ):
            raise AssistantBackendError(
                f"model request message {index} audio_wav_b64 must be a string list"
            )
        row_out: dict[str, object] = {
            "role": role,
            "text": str(raw.get("text") or ""),
            "images_b64": list(raw_images),
        }
        if raw_audios:
            row_out["audio_wav_b64"] = list(raw_audios)
        rows.append(row_out)
    return rows


def _wav_b64_to_pcm16_24k_b64(wav_b64: str) -> str:
    raw = base64.b64decode(wav_b64)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise AssistantBackendError(
            f"openai-realtime input_audio requires 16-bit PCM WAV (got {sampwidth * 8}-bit)"
        )
    if nch == 1 and framerate == 24000:
        return base64.b64encode(frames).decode("ascii")
    import numpy as np

    pcm = np.frombuffer(frames, dtype=np.int16)
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1).astype(np.int16)
    if framerate != 24000 and len(pcm) > 0:
        target_len = max(1, int(round(len(pcm) * 24000.0 / float(framerate))))
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm.astype(np.float32)).astype(np.int16)
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def _realtime_item_content(row: Mapping[str, object]) -> list[dict[str, object]]:
    role = str(row.get("role") or "user")
    text = str(row.get("text") or "")
    if role == "assistant":
        return [{"type": "output_text", "text": text or " "}]
    blocks: list[dict[str, object]] = []
    if text:
        blocks.append({"type": "input_text", "text": text})
    for image in row.get("images_b64") or []:
        blocks.append(
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{image}",
            }
        )
    for audio in row.get("audio_wav_b64") or []:
        blocks.append(
            {
                "type": "input_audio",
                "audio": _wav_b64_to_pcm16_24k_b64(str(audio)),
            }
        )
    return blocks or [{"type": "input_text", "text": " "}]


def _realtime_extract_response_text(response_obj: Mapping[str, object]) -> str:
    texts: list[str] = []
    output_items = response_obj.get("output")
    if isinstance(output_items, list):
        for item in output_items:
            if not isinstance(item, Mapping):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                if isinstance(part.get("text"), str) and part["text"]:
                    texts.append(part["text"])
                elif isinstance(part.get("transcript"), str) and part["transcript"]:
                    texts.append(part["transcript"])
    return "".join(texts)


def _openai_content(row: Mapping[str, object]) -> str | list[dict[str, object]]:
    text = str(row.get("text") or "")
    images = row.get("images_b64") or []
    audios = row.get("audio_wav_b64") or []
    if not images and not audios:
        return text
    blocks: list[dict[str, object]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    blocks.extend(
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image}"},
        }
        for image in images
    )
    blocks.extend(
        {
            "type": "input_audio",
            "input_audio": {"data": audio, "format": "wav"},
        }
        for audio in audios
    )
    return blocks


def _anthropic_content(row: Mapping[str, object]) -> list[dict[str, object]]:
    if row.get("audio_wav_b64"):
        raise AssistantBackendError(
            "Anthropic provider does not support input_audio passthrough"
        )
    blocks: list[dict[str, object]] = []
    text = str(row.get("text") or "")
    if text:
        blocks.append({"type": "text", "text": text})
    blocks.extend(
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": image,
            },
        }
        for image in row.get("images_b64") or []
    )
    return blocks or [{"type": "text", "text": " "}]


def _gemini_parts(row: Mapping[str, object]) -> list[dict[str, object]]:
    parts: list[dict[str, object]] = []
    text = str(row.get("text") or "")
    if text:
        parts.append({"text": text})
    parts.extend(
        {"inline_data": {"mime_type": "image/png", "data": image}}
        for image in row.get("images_b64") or []
    )
    parts.extend(
        {"inline_data": {"mime_type": "audio/wav", "data": audio}}
        for audio in row.get("audio_wav_b64") or []
    )
    return parts or [{"text": " "}]


def _token_limit(request: Mapping[str, object]) -> int | None:
    value = request.get("max_new_tokens")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(1, int(value))


def _temperature(request: Mapping[str, object]) -> float:
    value = request.get("temperature")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _openai_omits_temperature(model: str) -> bool:
    return bool(_OPENAI_FIXED_TEMP_RE.match(model.strip()))


def _request_for_provider(
    provider: str,
    model: str,
    request: Mapping[str, object],
    *,
    official_api: bool,
) -> dict[str, object]:
    rows = _wire_messages(request)
    system = str(request.get("system") or "")
    token_limit = _token_limit(request)
    if provider == "http-json":
        return dict(request)
    if provider == "openai-compatible":
        if (
            official_api
            and any(row.get("audio_wav_b64") for row in rows)
            and "audio" not in model.lower()
        ):
            raise AssistantBackendError(
                f"OpenAI model {model!r} does not support input_audio passthrough; "
                "use an audio-capable model or audio_tokenizer_mode='whisper'"
            )
        messages: list[dict[str, object]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(
            {"role": str(row["role"]), "content": _openai_content(row)} for row in rows
        )
        payload = {
            "model": model,
            "messages": messages,
        }
        if request.get("native_audio_out"):
            payload["modalities"] = ["text", "audio"]
            payload["audio"] = {
                "voice": str(request.get("native_audio_voice") or "alloy"),
                "format": "wav",
            }
        if not (official_api and _openai_omits_temperature(model)):
            payload["temperature"] = _temperature(request)
        if official_api and _openai_omits_temperature(model):
            reasoning_effort = os.environ.get(
                "INTERACTIVEWORLD_OPENAI_REASONING_EFFORT", ""
            ).strip().lower()
            if reasoning_effort in ("none", "minimal", "low", "medium", "high"):
                payload["reasoning_effort"] = reasoning_effort
        if token_limit is not None:
            token_field = "max_completion_tokens" if official_api else "max_tokens"
            effective_limit = token_limit
            if official_api and _openai_omits_temperature(model) and effective_limit < 2048:
                effective_limit = 2048
            payload[token_field] = effective_limit
        return payload
    if provider == "anthropic":
        payload: dict[str, object] = {
            "model": model,
            "messages": [
                {"role": str(row["role"]), "content": _anthropic_content(row)}
                for row in rows
            ],
            "max_tokens": token_limit or _ANTHROPIC_DEFAULT_MAX_TOKENS,
            "temperature": _temperature(request),
        }
        if system:
            payload["system"] = system
        return payload
    generation_config: dict[str, object] = {"temperature": _temperature(request)}
    if token_limit is not None:
        generation_config["maxOutputTokens"] = token_limit
    payload = {
        "contents": [
            {
                "role": "model" if row["role"] == "assistant" else "user",
                "parts": _gemini_parts(row),
            }
            for row in rows
        ],
        "generationConfig": generation_config,
    }
    if system:
        payload["system_instruction"] = {"parts": [{"text": system}]}
    return payload


def _text_from_blocks(value: object) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    texts = [
        str(block.get("text") or "")
        for block in value
        if isinstance(block, Mapping) and block.get("type") in {None, "text"}
    ]
    return "".join(texts)


def _normalized_response(
    provider: str, payload: Mapping[str, object]
) -> dict[str, object]:
    if provider == "http-json":
        output = dict(payload)
        output.setdefault("provider", provider)
        output.setdefault("provider_attempts", 1)
        return output
    native_audio_fields: dict[str, object] = {}
    if provider == "openai-compatible":
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AssistantBackendError("OpenAI-compatible response has no choices")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise AssistantBackendError("OpenAI-compatible response choice is invalid")
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise AssistantBackendError("OpenAI-compatible response has no message")
        text = _text_from_blocks(message.get("content"))
        audio_obj = message.get("audio")
        if isinstance(audio_obj, Mapping):
            if not text.strip() and isinstance(audio_obj.get("transcript"), str):
                text = audio_obj["transcript"]
            raw_audio_b64 = audio_obj.get("data")
            if isinstance(raw_audio_b64, str) and raw_audio_b64:
                raw_bytes = base64.b64decode(raw_audio_b64)
                pcm_bytes = raw_bytes
                sr = 24000
                if raw_bytes[:4] == b"RIFF":
                    try:
                        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                            sr = int(wf.getframerate() or 24000)
                            pcm_bytes = wf.readframes(wf.getnframes())
                    except Exception:
                        pcm_bytes = raw_bytes
                dur_s = len(pcm_bytes) / (2.0 * float(sr)) if sr > 0 else 0.0
                native_audio_fields = {
                    "native_audio_pcm_b64": base64.b64encode(pcm_bytes).decode("ascii"),
                    "native_audio_sample_rate": sr,
                    "native_audio_duration_s": round(dur_s, 4),
                }
        finish_reason = str(choice.get("finish_reason") or "")
        usage = payload.get("usage")
    elif provider == "anthropic":
        text = _text_from_blocks(payload.get("content"))
        finish_reason = str(payload.get("stop_reason") or "")
        usage = payload.get("usage")
    else:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise AssistantBackendError("Gemini response has no candidates")
        candidate = candidates[0]
        if not isinstance(candidate, Mapping):
            raise AssistantBackendError("Gemini response candidate is invalid")
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, Mapping) else None
        text = _text_from_blocks(parts)
        finish_reason = str(candidate.get("finishReason") or "")
        usage = payload.get("usageMetadata")
    return {
        "ok": True,
        "text": text,
        "provider": provider,
        "provider_attempts": 1,
        "provider_finish_reason": finish_reason,
        "provider_finish_reasons": [finish_reason] if finish_reason else [],
        "provider_truncated": finish_reason.lower()
        in {"length", "max_tokens", "max-tokens"},
        "provider_usage": dict(usage) if isinstance(usage, Mapping) else {},
        **native_audio_fields,
    }


def _response_error_text(payload: object) -> str:
    if not isinstance(payload, Mapping):
        return "provider returned an error"
    error = payload.get("error")
    if isinstance(error, Mapping):
        return str(error.get("message") or error.get("status") or "provider error")
    return str(error or payload.get("message") or "provider error")


def _redact_secret(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text


def _redact_response(value: object, secret: str) -> object:
    if not secret:
        return value
    if isinstance(value, str):
        return _redact_secret(value, secret)
    if isinstance(value, list):
        return [_redact_response(item, secret) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _redact_response(item, secret) for key, item in value.items()}
    return value


class _OpenAIRealtimeSession:
    """Persistent WebSocket session for OpenAI GA Realtime (audio/vision/barge-in)."""

    _CONTROL_TOOLS: tuple[dict[str, object], ...] = (
        {
            "type": "function",
            "name": "stay_silent",
            "description": "Stay silent for this turn without speaking aloud (equivalent to $silent$).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "type": "function",
            "name": "declare_done",
            "description": "Declare that the task is complete and stop the episode (equivalent to $done$).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    )

    def __init__(self, endpoint: str, model: str, provider: str) -> None:
        self.endpoint = endpoint
        self.model = model
        self.provider = provider
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ws: Any = None
        self._last_system: str = ""
        self._native_audio_out: bool = False
        self._synced_prefix_len: int = 0
        self._last_assistant_item_id: str = ""
        self._last_audio_duration_ms: int = 0

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None and not self._loop.is_closed():
            return self._loop
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _runner() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(
            target=_runner, name="iw-openai-realtime", daemon=True
        )
        thread.start()
        ready.wait(timeout=5.0)
        self._loop = loop
        self._thread = thread
        return loop

    def _run_coro(self, coro: Any, timeout_s: float) -> Any:
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return fut.result(timeout=timeout_s)
        except Exception:
            fut.cancel()
            raise

    async def _close_ws(self) -> None:
        ws = self._ws
        self._ws = None
        self._synced_prefix_len = 0
        self._last_assistant_item_id = ""
        self._last_audio_duration_ms = 0
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                try:
                    self._run_coro(self._close_ws(), timeout_s=5.0)
                except Exception:
                    self._ws = None
                try:
                    self._loop.call_soon_threadsafe(self._loop.stop)
                except Exception:
                    pass
                if self._thread is not None:
                    self._thread.join(timeout=2.0)
            self._loop = None
            self._thread = None
            self._ws = None
            self._synced_prefix_len = 0
            self._last_assistant_item_id = ""
            self._last_audio_duration_ms = 0

    async def _open_ws(
        self,
        *,
        api_key: str,
        system: str,
        native_audio_out: bool,
        req_timeout: float,
    ) -> None:
        await self._close_ws()
        try:
            import websockets
        except ImportError as exc:
            raise AssistantBackendError(
                "openai-realtime requires the 'websockets' package in the runtime Python"
            ) from exc

        headers: dict[str, str] = {"User-Agent": "InteractiveWorld/1.0"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if os.environ.get("INTERACTIVEWORLD_OPENAI_REALTIME_BETA") == "1":
            headers["OpenAI-Beta"] = "realtime=v1"

        connect_params = inspect.signature(websockets.connect).parameters
        header_kw = (
            "additional_headers"
            if "additional_headers" in connect_params
            else "extra_headers"
        )
        connect_kwargs: dict[str, Any] = {
            header_kw: headers,
            "max_size": max(_MAX_PROVIDER_RESPONSE_BYTES, 32 * 1024 * 1024),
            "open_timeout": min(30.0, req_timeout),
            "close_timeout": 5.0,
        }
        ws = await websockets.connect(self.endpoint, **connect_kwargs)
        self._ws = ws
        try:
            first_raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
            first_ev = json.loads(first_raw)
            if first_ev.get("type") == "error":
                raise AssistantBackendError(
                    _redact_secret(_response_error_text(first_ev), api_key)
                )
        except asyncio.TimeoutError:
            pass

        session_cfg: dict[str, object] = {
            "type": "realtime",
            "output_modalities": ["audio"] if native_audio_out else ["text"],
        }
        if system:
            session_cfg["instructions"] = system
        if native_audio_out:
            audio_out_cfg: dict[str, object] = {
                "format": {"type": "audio/pcm", "rate": 24000}
            }
            voice = os.environ.get("INTERACTIVEWORLD_OPENAI_REALTIME_VOICE", "").strip()
            if voice:
                audio_out_cfg["voice"] = voice
            session_cfg["audio"] = {
                "input": {"turn_detection": None},
                "output": audio_out_cfg,
            }
            session_cfg["tools"] = list(self._CONTROL_TOOLS)
        reasoning_effort = (
            os.environ.get("INTERACTIVEWORLD_OPENAI_REALTIME_REASONING_EFFORT", "")
            or os.environ.get("INTERACTIVEWORLD_OPENAI_REASONING_EFFORT", "")
        ).strip().lower()
        if reasoning_effort in ("none", "minimal", "low", "medium", "high", "xhigh"):
            session_cfg["reasoning"] = {"effort": reasoning_effort}
        await ws.send(json.dumps({"type": "session.update", "session": session_cfg}))
        self._last_system = system
        self._native_audio_out = native_audio_out
        self._synced_prefix_len = 0

    async def _complete_async(
        self,
        *,
        rows: list[dict[str, object]],
        system: str,
        token_limit: int | None,
        native_audio_out: bool,
        api_key: str,
        req_timeout: float,
    ) -> dict[str, object]:
        need_open = (
            self._ws is None
            or getattr(self._ws, "closed", False)
            or system != self._last_system
            or native_audio_out != self._native_audio_out
            or len(rows) <= self._synced_prefix_len
        )
        if need_open:
            await self._open_ws(
                api_key=api_key,
                system=system,
                native_audio_out=native_audio_out,
                req_timeout=req_timeout,
            )
        ws = self._ws
        to_send = rows[self._synced_prefix_len :]
        for row in to_send:
            await ws.send(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": str(row["role"]),
                            "content": _realtime_item_content(row),
                        },
                    },
                    ensure_ascii=False,
                )
            )

        response_cfg: dict[str, object] = {
            "output_modalities": ["audio"] if native_audio_out else ["text"]
        }
        if token_limit is not None:
            response_cfg["max_output_tokens"] = token_limit
        await ws.send(json.dumps({"type": "response.create", "response": response_cfg}))

        deltas: list[str] = []
        pcm_chunks: list[bytes] = []
        usage: dict[str, object] = {}
        finish_reason = ""
        truncated = False
        assistant_item_id = ""
        tool_call_name = ""
        tool_call_id = ""

        while True:
            raw_msg = await ws.recv()
            event = json.loads(raw_msg)
            ev_type = str(event.get("type") or "")
            if ev_type == "response.output_item.added":
                item = event.get("item")
                if isinstance(item, Mapping):
                    if item.get("type") == "message" and item.get("id"):
                        assistant_item_id = str(item["id"])
                    elif item.get("type") == "function_call":
                        tool_call_name = str(item.get("name") or "")
                        tool_call_id = str(item.get("call_id") or "")
            elif ev_type in (
                "response.output_text.delta",
                "response.text.delta",
                "response.output_audio_transcript.delta",
                "response.audio_transcript.delta",
            ):
                delta = event.get("delta")
                if isinstance(delta, str):
                    deltas.append(delta)
            elif ev_type in ("response.output_audio.delta", "response.audio.delta"):
                delta = event.get("delta")
                if isinstance(delta, str) and delta:
                    pcm_chunks.append(base64.b64decode(delta))
            elif ev_type == "response.done":
                resp_obj = event.get("response")
                if isinstance(resp_obj, Mapping):
                    status = str(resp_obj.get("status") or "")
                    status_details = resp_obj.get("status_details")
                    if status == "failed":
                        err_msg = _response_error_text(
                            status_details
                            if isinstance(status_details, Mapping)
                            else resp_obj
                        )
                        raise AssistantBackendError(_redact_secret(err_msg, api_key))
                    finish_reason = status or "completed"
                    if status == "incomplete" and isinstance(status_details, Mapping):
                        reason = str(status_details.get("reason") or "")
                        if reason == "max_output_tokens":
                            truncated = True
                            finish_reason = reason
                    output_items = resp_obj.get("output")
                    if isinstance(output_items, list):
                        for item in output_items:
                            if not isinstance(item, Mapping):
                                continue
                            if not assistant_item_id and item.get("type") == "message" and item.get("id"):
                                assistant_item_id = str(item["id"])
                            if not tool_call_name and item.get("type") == "function_call":
                                tool_call_name = str(item.get("name") or "")
                                tool_call_id = str(item.get("call_id") or "")
                    if not deltas:
                        fallback_text = _realtime_extract_response_text(resp_obj)
                        if fallback_text:
                            deltas.append(fallback_text)
                    raw_usage = resp_obj.get("usage")
                    if isinstance(raw_usage, Mapping):
                        usage = dict(raw_usage)
                break
            elif ev_type == "error":
                raise AssistantBackendError(
                    _redact_secret(_response_error_text(event), api_key)
                )

        if tool_call_name in ("stay_silent", "declare_done"):
            if tool_call_id:
                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "function_call_output",
                                "call_id": tool_call_id,
                                "output": "ok",
                            },
                        }
                    )
                )
            text_out = "$silent$" if tool_call_name == "stay_silent" else "$done$"
            pcm_bytes = b""
        else:
            text_out = "".join(deltas)
            pcm_bytes = b"".join(pcm_chunks)

        self._synced_prefix_len = len(rows) + 1
        self._last_assistant_item_id = assistant_item_id
        self._last_audio_duration_ms = (
            int(round((len(pcm_bytes) / (2.0 * 24000.0)) * 1000.0))
            if pcm_bytes
            else 0
        )

        out: dict[str, object] = {
            "ok": True,
            "text": text_out,
            "provider": self.provider,
            "provider_attempts": 1,
            "provider_finish_reason": finish_reason,
            "provider_finish_reasons": [finish_reason] if finish_reason else [],
            "provider_truncated": truncated,
            "provider_usage": usage,
            "realtime_item_id": assistant_item_id,
        }
        if pcm_bytes:
            out["native_audio_pcm_b64"] = base64.b64encode(pcm_bytes).decode("ascii")
            out["native_audio_sample_rate"] = 24000
            out["native_audio_duration_s"] = round(
                len(pcm_bytes) / (2.0 * 24000.0), 4
            )
        return out

    def complete(
        self,
        *,
        rows: list[dict[str, object]],
        system: str,
        token_limit: int | None,
        native_audio_out: bool,
        api_key: str,
        req_timeout: float,
    ) -> dict[str, object]:
        with self._lock:
            max_attempts = 3
            for attempt in range(max_attempts):
                try:
                    out = self._run_coro(
                        self._complete_async(
                            rows=rows,
                            system=system,
                            token_limit=token_limit,
                            native_audio_out=native_audio_out,
                            api_key=api_key,
                            req_timeout=req_timeout,
                        ),
                        timeout_s=req_timeout,
                    )
                    out["provider_attempts"] = attempt + 1
                    return out
                except AssistantBackendError:
                    raise
                except Exception as exc:
                    try:
                        self._run_coro(self._close_ws(), timeout_s=3.0)
                    except Exception:
                        self._ws = None
                    if attempt + 1 < max_attempts:
                        time.sleep(0.5 * (2**attempt))
                        continue
                    raise AssistantBackendError(
                        _redact_secret(
                            f"openai-realtime request failed: {type(exc).__name__}: {exc}",
                            api_key,
                        )
                    ) from exc
            raise AssistantBackendError("openai-realtime request failed after retries")

    async def _truncate_async(self, item_id: str, audio_end_ms: int) -> bool:
        if self._ws is None or getattr(self._ws, "closed", False):
            return False
        await self._ws.send(
            json.dumps(
                {
                    "type": "conversation.item.truncate",
                    "item_id": item_id,
                    "content_index": 0,
                    "audio_end_ms": int(audio_end_ms),
                }
            )
        )
        deadline = time.monotonic() + 5.0
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return False
            try:
                raw_msg = await asyncio.wait_for(self._ws.recv(), timeout=rem)
                ev = json.loads(raw_msg)
            except Exception:
                return False
            ev_type = str(ev.get("type") or "")
            if ev_type == "conversation.item.truncated":
                return True
            if ev_type == "error":
                _LOG.warning(
                    "openai-realtime truncate error: %s",
                    _response_error_text(ev)[:200],
                )
                return False

    def truncate(self, played_ms: int, item_id: str | None = None) -> bool:
        with self._lock:
            target_id = item_id or self._last_assistant_item_id
            if not target_id or self._ws is None or getattr(self._ws, "closed", False):
                return False
            clamped = max(0, int(played_ms))
            if self._last_audio_duration_ms > 0:
                clamped = min(clamped, self._last_audio_duration_ms)
            try:
                return bool(
                    self._run_coro(
                        self._truncate_async(target_id, clamped), timeout_s=8.0
                    )
                )
            except Exception:
                return False


class ProviderClient:
    """Stateless adapter from the release contract to one public model API."""

    def __init__(
        self,
        provider: str,
        *,
        model: str,
        base_url: str,
        role: str,
        api_key_env: str = "",
        timeout_s: float = 180.0,
    ) -> None:
        self.provider = normalize_provider(provider)
        if self.provider != "http-json" and not model.strip():
            raise AssistantBackendError(f"{role} model is required for {self.provider}")
        _request_timeout(None, timeout_s, role)
        self.model = model.strip()
        self.role = role
        self.endpoint = _provider_endpoint(self.provider, base_url, self.model)
        self.api_key_env = resolve_api_key_env(
            self.provider,
            role,
            api_key_env,
            base_url=self.endpoint,
        )
        self.timeout_s = float(timeout_s)
        self._realtime_session: _OpenAIRealtimeSession | None = (
            _OpenAIRealtimeSession(self.endpoint, self.model, self.provider)
            if self.provider == "openai-realtime"
            else None
        )
        if (
            _billed_provider_host(self.provider, self.endpoint)
            and not self.api_key_env
        ):
            raise AssistantBackendError(
                f"{role} credentials are required for the hosted {self.provider} API; "
                f"set INTERACTIVEWORLD_{role.upper()}_API_KEY or use "
                f"--{role}-api-key-env"
            )

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "InteractiveWorld/1.0",
        }
        if self.provider == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
        if not api_key:
            return headers
        if self.provider in {"http-json", "openai-compatible"}:
            headers["Authorization"] = f"Bearer {api_key}"
        elif self.provider == "anthropic":
            headers["x-api-key"] = api_key
        else:
            headers["x-goog-api-key"] = api_key
        return headers

    def complete(
        self,
        request: Mapping[str, object],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, object]:
        """Send one completion. The secret is read only while building headers."""
        api_key = self._api_key()
        meter = _billed_provider_host(self.provider, self.endpoint) or (
            os.environ.get("INTERACTIVEWORLD_API_BUDGET_ENFORCE_ALL") == "1"
        )
        if meter:
            check_budget_before_call(model=self.model, role=self.role)
        if self.provider == "openai-realtime":
            output = self._complete_openai_realtime(request, api_key, timeout_s)
        else:
            provider_request = _request_for_provider(
                self.provider,
                self.model,
                request,
                official_api=_official_provider_host(self.provider, self.endpoint),
            )
            use_sse = bool(
                self.provider == "openai-compatible" and request.get("stream_ttft")
            )
            ttft_s: float | None = None
            if use_sse:
                sse_req = dict(provider_request)
                sse_req["stream"] = True
                sse_req["stream_options"] = {"include_usage": True}
                payload, ttft_s = self._post_provider_sse(sse_req, api_key, timeout_s)
            else:
                payload = self._post_provider(provider_request, api_key, timeout_s)
            output = self._normalized_output(payload, request, api_key)
            if ttft_s is not None and ttft_s > 0.0:
                output["provider_ttft_s"] = round(ttft_s, 4)
        if meter:
            system_text = str(request.get("system") or "")
            messages = request.get("messages")
            msg_chars = len(system_text)
            if isinstance(messages, list):
                for m in messages:
                    if isinstance(m, Mapping):
                        msg_chars += len(str(m.get("text") or ""))
            fallback_in = msg_chars // 4 + 1000 * _request_frame_count(request)
            fallback_out = max(1, len(str(output.get("text") or "")) // 4)
            snap = record_api_usage(
                model=self.model,
                role=self.role,
                usage=output.get("provider_usage") if isinstance(output.get("provider_usage"), Mapping) else None,
                fallback_input_tokens=fallback_in,
                fallback_output_tokens=fallback_out,
            )
            output["budget_total_usd"] = snap.get("total_usd")
        return output

    def _complete_openai_realtime(
        self,
        request: Mapping[str, object],
        api_key: str,
        timeout_s: float | None,
    ) -> dict[str, object]:
        assert self._realtime_session is not None
        req_timeout = _request_timeout(timeout_s, self.timeout_s, self.role)
        rows = _wire_messages(request)
        system = str(request.get("system") or "")
        token_limit = _token_limit(request)
        native_audio_out = bool(request.get("native_audio_out")) or (
            os.environ.get("INTERACTIVEWORLD_REALTIME_NATIVE_AUDIO") == "1"
        )
        return self._realtime_session.complete(
            rows=rows,
            system=system,
            token_limit=token_limit,
            native_audio_out=native_audio_out,
            api_key=api_key,
            req_timeout=req_timeout,
        )

    def truncate_realtime_audio(
        self, played_ms: int, item_id: str | None = None
    ) -> bool:
        if self._realtime_session is None:
            return False
        return self._realtime_session.truncate(played_ms, item_id=item_id)

    def close(self) -> None:
        if self._realtime_session is not None:
            self._realtime_session.close()

    def _api_key(self) -> str:
        api_key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if self.api_key_env and not api_key:
            raise AssistantBackendError(
                f"{self.role} API-key environment variable is no longer set"
            )
        if len(api_key.encode("utf-8")) > _MAX_API_KEY_BYTES or any(
            character in api_key for character in "\r\n\x00"
        ):
            raise AssistantBackendError(
                f"{self.role} API-key environment variable contains an unsafe value"
            )
        return api_key

    def _post_provider(
        self,
        provider_request: Mapping[str, object],
        api_key: str,
        timeout_s: float | None,
    ) -> Mapping[str, Any]:
        encoded = json.dumps(provider_request, ensure_ascii=False).encode("utf-8")
        headers = self._headers(api_key)
        req_timeout = _request_timeout(timeout_s, self.timeout_s, self.role)
        max_attempts = 3
        payload: Any = None
        for attempt in range(max_attempts):
            http_request = urllib.request.Request(
                self.endpoint,
                data=encoded,
                headers=headers,
            )
            try:
                with _open_http_request(http_request, req_timeout) as response:
                    payload = json.loads(
                        _read_http_response(response, "provider response").decode("utf-8")
                    )
                break
            except urllib.error.HTTPError as exc:
                self._maybe_raise_budget_exceeded(exc, api_key)
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                    _reset_requests_session()
                    time.sleep(0.5 * (2**attempt))
                    continue
                self._raise_http_error(exc, api_key)
            except urllib.error.URLError as exc:
                if attempt + 1 < max_attempts:
                    _reset_requests_session()
                    time.sleep(0.5 * (2**attempt))
                    continue
                reason = _redact_secret(str(exc.reason), api_key)
                raise AssistantBackendError(
                    f"{self.provider} request failed: {reason[:300]}"
                ) from exc
            except TimeoutError as exc:
                if attempt + 1 < max_attempts:
                    _reset_requests_session()
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise AssistantBackendError(
                    f"{self.provider} request timed out"
                ) from exc
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AssistantBackendError(
                    f"{self.provider} response is not valid UTF-8 JSON"
                ) from exc
        if not isinstance(payload, Mapping):
            raise AssistantBackendError(f"{self.provider} response must be an object")
        if self.provider != "http-json" and payload.get("error") is not None:
            message = _redact_secret(_response_error_text(payload), api_key)
            raise AssistantBackendError(f"{self.provider} error: {message[:300]}")
        return payload

    def _post_provider_sse(
        self,
        provider_request: Mapping[str, object],
        api_key: str,
        timeout_s: float | None,
    ) -> tuple[Mapping[str, Any], float | None]:
        """Stream an OpenAI-compatible chat/completions SSE response and record TTFT."""
        encoded = json.dumps(provider_request, ensure_ascii=False).encode("utf-8")
        headers = self._headers(api_key)
        req_timeout = _request_timeout(timeout_s, self.timeout_s, self.role)
        max_attempts = 3
        for attempt in range(max_attempts):
            http_request = urllib.request.Request(
                self.endpoint,
                data=encoded,
                headers=headers,
            )
            t0 = time.perf_counter()
            try:
                with _open_http_request(http_request, req_timeout) as response:
                    ctype = str(
                        (getattr(response, "headers", None) or {}).get("Content-Type")
                        or ""
                    ).lower()
                    if "application/json" in ctype or (
                        "event-stream" not in ctype
                        and not hasattr(response, "iter_lines")
                    ):
                        payload = json.loads(
                            _read_http_response(response, "provider response").decode(
                                "utf-8"
                            )
                        )
                        return payload, None
                    deltas: list[str] = []
                    accum = ""
                    ttft_s: float | None = None
                    first_tok_s: float | None = None
                    finish_reason = "stop"
                    usage: dict[str, Any] = {}
                    for line in response.iter_lines():
                        s = line.strip()
                        if not s or not s.startswith("data:"):
                            continue
                        data_str = s[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, Mapping):
                            continue
                        if chunk.get("error") is not None:
                            message = _redact_secret(
                                _response_error_text(chunk), api_key
                            )
                            raise AssistantBackendError(
                                f"{self.provider} error: {message[:300]}"
                            )
                        if isinstance(chunk.get("usage"), Mapping):
                            usage = dict(chunk["usage"])
                        choices = chunk.get("choices")
                        if isinstance(choices, list) and choices:
                            c0 = choices[0]
                            if isinstance(c0, Mapping):
                                if c0.get("finish_reason"):
                                    finish_reason = str(c0["finish_reason"])
                                delta = c0.get("delta")
                                if isinstance(delta, Mapping):
                                    piece = delta.get("content")
                                    if isinstance(piece, str) and piece:
                                        now_dt = time.perf_counter() - t0
                                        if first_tok_s is None:
                                            first_tok_s = now_dt
                                        deltas.append(piece)
                                        accum += piece
                                        if ttft_s is None:
                                            low = accum.lstrip().lower()
                                            for tok in ("$interrupt$", "$error$"):
                                                idx = low.find(tok)
                                                if idx >= 0 and low[idx + len(tok) :].strip():
                                                    ttft_s = now_dt
                                                    break
                                            else:
                                                if not low.startswith("$") and low.strip():
                                                    ttft_s = now_dt
                    text = "".join(deltas)
                    payload_out: dict[str, Any] = {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": finish_reason,
                            }
                        ]
                    }
                    if usage:
                        payload_out["usage"] = usage
                    return payload_out, (ttft_s if ttft_s is not None else first_tok_s)
            except urllib.error.HTTPError as exc:
                self._maybe_raise_budget_exceeded(exc, api_key)
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                    _reset_requests_session()
                    time.sleep(0.5 * (2**attempt))
                    continue
                self._raise_http_error(exc, api_key)
            except urllib.error.URLError as exc:
                if attempt + 1 < max_attempts:
                    _reset_requests_session()
                    time.sleep(0.5 * (2**attempt))
                    continue
                reason = _redact_secret(str(exc.reason), api_key)
                raise AssistantBackendError(
                    f"{self.provider} request failed: {reason[:300]}"
                ) from exc
            except TimeoutError as exc:
                if attempt + 1 < max_attempts:
                    _reset_requests_session()
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise AssistantBackendError(
                    f"{self.provider} request timed out"
                ) from exc
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AssistantBackendError(
                    f"{self.provider} response is not valid UTF-8 JSON"
                ) from exc
        raise AssistantBackendError(f"{self.provider} SSE request failed after retries")

    def _maybe_raise_budget_exceeded(
        self, error: urllib.error.HTTPError, api_key: str
    ) -> None:
        if int(getattr(error, "code", 0) or 0) != 429:
            return
        try:
            raw = _read_http_response(error, "provider error response")
            # Rewind/preserve body in case caller inspects it later.
            error.fp = io.BytesIO(raw)
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            return
        err_obj = payload.get("error") if isinstance(payload, Mapping) else None
        if isinstance(err_obj, Mapping) and str(err_obj.get("type") or "") == "budget_exceeded":
            msg = _redact_secret(str(err_obj.get("message") or "API budget exceeded"), api_key)
            raise ApiBudgetExceededError(msg) from error

    def _raise_http_error(
        self, error: urllib.error.HTTPError, api_key: str
    ) -> NoReturn:
        self._maybe_raise_budget_exceeded(error, api_key)
        try:
            error_payload = json.loads(
                _read_http_response(error, "provider error response").decode("utf-8")
            )
        except (UnicodeDecodeError, json.JSONDecodeError):
            error_payload = None
        message = _redact_secret(_response_error_text(error_payload), api_key)
        err = AssistantBackendError(
            f"{self.provider} HTTP {error.code}: {message[:300]}"
        )
        if 400 <= int(getattr(error, "code", 0) or 0) < 500 and error.code != 429:
            setattr(err, "nonretryable", True)
        raise err from error

    def _normalized_output(
        self,
        payload: Mapping[str, Any],
        request: Mapping[str, object],
        api_key: str,
    ) -> dict[str, object]:
        redacted = _redact_response(
            _normalized_response(self.provider, payload), api_key
        )
        if not isinstance(redacted, dict):
            raise AssistantBackendError(
                "normalized provider response must be an object"
            )
        output = redacted
        output["provider"] = self.provider
        output["provider_model"] = self.model
        output["provider_endpoint"] = self.endpoint
        output["provider_frame_count"] = _request_frame_count(request)
        configured_limit = _token_limit(request)
        output["provider_max_output_tokens"] = configured_limit or (
            _ANTHROPIC_DEFAULT_MAX_TOKENS if self.provider == "anthropic" else 0
        )
        return output


def _request_frame_count(request: Mapping[str, object]) -> int:
    messages = request.get("messages")
    if not isinstance(messages, list):
        return 0
    return sum(
        len(message.get("images_b64") or [])
        for message in messages
        if isinstance(message, Mapping)
    )


class ProviderAssistant(HttpJsonAssistant):
    """Conversation-scoped Assistant backed by any supported provider."""

    def __init__(
        self,
        provider: str,
        *,
        model: str,
        base_url: str,
        api_key_env: str = "",
        timeout_s: float = 180.0,
        max_new_tokens: int | None = 96,
        temperature: float = 0.0,
        frame_cap: int = 32,
    ) -> None:
        self.client = ProviderClient(
            provider,
            model=model,
            base_url=base_url,
            role="assistant",
            api_key_env=api_key_env,
            timeout_s=timeout_s,
        )
        super().__init__(
            url=self.client.endpoint,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
            frame_cap=frame_cap,
        )
        self.name = self.client.provider

    def reset(self) -> None:
        super().reset()
        self.client.close()

    def notify_barge_in(self, played_ms: int) -> bool:
        return self.client.truncate_realtime_audio(played_ms)

    def _post(
        self, request: Mapping[str, object], timeout_s: float | None = None
    ) -> dict[str, Any]:
        return dict(self.client.complete(request, timeout_s=timeout_s))


class HumanProviderGateway:
    """Loopback adapter preserving the simulator's frozen Human HTTP contract."""

    def __init__(
        self, client: ProviderClient, *, max_new_tokens: int | None = None
    ) -> None:
        if client.role != "human":
            raise AssistantBackendError(
                "Human gateway requires a human provider client"
            )
        self.client = client
        self.max_new_tokens = (
            int(max_new_tokens)
            if max_new_tokens is not None and int(max_new_tokens) > 0
            else None
        )
        # Keep the paid upstream API unreachable through a guessable local route.
        # This process-local token is never copied into release artifacts.
        self._route = f"/generate/{secrets.token_urlsafe(32)}"
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise AssistantBackendError("Human provider gateway is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}{self._route}"

    def start(self) -> HumanProviderGateway:
        if self._server is not None:
            return self
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                gateway._handle(self)

            def log_message(self, _format: str, *args: object) -> None:
                del args

        # Use ThreadingHTTPServer so a slow/timed-out upstream request does not
        # head-of-line block retries or subsequent turns.
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="interactiveworld-human-provider",
            daemon=True,
        )
        self._thread.start()
        return self

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        if handler.path != self._route:
            self._write(handler, 404, {"ok": False, "error": "not found"})
            return
        raw_length = handler.headers.get("Content-Length", "")
        try:
            length = int(raw_length)
        except ValueError:
            self._write(handler, 400, {"ok": False, "error": "invalid body length"})
            return
        if not 0 < length <= _MAX_GATEWAY_BODY_BYTES:
            self._write(handler, 413, {"ok": False, "error": "request body too large"})
            return
        try:
            request = json.loads(handler.rfile.read(length).decode("utf-8"))
            if not isinstance(request, Mapping):
                raise AssistantBackendError("request body must be a JSON object")
            provider_request = dict(request)
            if self.max_new_tokens is not None:
                provider_request["max_new_tokens"] = self.max_new_tokens
            elif (
                self.client.provider == "openai-compatible"
                and _openai_omits_temperature(self.client.model)
                and int(provider_request.get("max_new_tokens") or 0) < 2048
            ):
                provider_request["max_new_tokens"] = 2048
            response = self.client.complete(provider_request)
        except ApiBudgetExceededError as exc:
            response = {
                "ok": False,
                "error": str(exc)[:300],
                "budget_exceeded": True,
            }
        except (AssistantBackendError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            response = {"ok": False, "error": str(exc)[:300]}
            if getattr(exc, "nonretryable", False):
                response["nonretryable"] = True
        self._write(handler, 200, response)

    @staticmethod
    def _write(
        handler: BaseHTTPRequestHandler,
        status: int,
        payload: Mapping[str, object],
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def close(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._server = None
        self._thread = None

    def __enter__(self) -> HumanProviderGateway:
        return self.start()

    def __exit__(self, *unused: object) -> None:
        self.close()


def make_human_gateway(
    provider: str,
    *,
    model: str,
    base_url: str,
    api_key_env: str = "",
    timeout_s: float = 360.0,
    max_new_tokens: int | None = None,
) -> HumanProviderGateway:
    """Build, but do not start, a Human provider loopback gateway."""
    return HumanProviderGateway(
        ProviderClient(
            provider,
            model=model,
            base_url=base_url,
            role="human",
            api_key_env=api_key_env,
            timeout_s=timeout_s,
        ),
        max_new_tokens=max_new_tokens,
    )


def make_backend(kind: str, **options: Any) -> AssistantBackend:
    """Construct a provider-backed Assistant with a stable internal contract."""
    provider = normalize_provider(kind)
    base_url = str(options.pop("base_url", options.pop("url", "")))
    if not base_url:
        base_url = default_provider_base_url(provider)
    return ProviderAssistant(
        provider,
        model=str(options.pop("model", "")),
        base_url=base_url,
        api_key_env=str(options.pop("api_key_env", "")),
        **options,
    )

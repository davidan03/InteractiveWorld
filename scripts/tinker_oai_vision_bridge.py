#!/usr/bin/env python3
"""Localhost OpenAI-compatible HTTP bridge to Tinker SamplingClient + tml_renderers vision.

Unlocks full multimodal vision inference over standard /v1/chat/completions for
Tinker VLMs whose hosted HTTP wrapper rejects image_url (e.g. Qwen/Qwen4-35B-A3B,
deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144,
nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16, moonshotai/Kimi-K2.6).
Enforces simulator.interaction.api_budget on every call.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from simulator.interaction.api_budget import (
    ApiBudgetExceededError,
    check_budget_before_call,
    record_api_usage,
)

_DATA_URI_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp);base64,(.+)$", re.I | re.S)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_SPECIAL_STOP_RE = re.compile(r"(?:<\|im_end\|>|<\|endoftext\|>|<｜end▁of▁sentence｜>|<\|end\|>)\s*$")


def _renderer_id_for_model(model_id: str) -> str:
    raw = str(model_id or "").strip()
    if ":peft:" in raw:
        return raw.split(":peft:", 1)[0]
    if ":serving" in raw:
        return raw.split(":serving", 1)[0]
    return raw


def _image_dims_from_bytes(img_bytes: bytes, fmt: str) -> tuple[int, int]:
    low = fmt.lower()
    if low == "png" and len(img_bytes) >= 24 and img_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", img_bytes[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    if low in ("jpeg", "jpg") and len(img_bytes) >= 4 and img_bytes[:2] == b"\xff\xd8":
        i = 2
        n = len(img_bytes)
        while i + 9 < n:
            if img_bytes[i] != 0xFF:
                i += 1
                continue
            marker = img_bytes[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                h, w = struct.unpack(">HH", img_bytes[i + 5 : i + 9])
                if w > 0 and h > 0:
                    return int(w), int(h)
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                i += 2
                continue
            seg_len = struct.unpack(">H", img_bytes[i + 2 : i + 4])[0]
            if seg_len < 2:
                break
            i += 2 + seg_len
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(img_bytes)) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 512, 512


def _extract_final_text(parser: Any, tokenizer: Any, token_ids: list[int]) -> tuple[str, str]:
    reasoning = ""
    try:
        pr = parser.parse_tokens(token_ids)
        msgs = getattr(pr, "messages", None)
        if msgs:
            final_parts: list[str] = []
            think_parts: list[str] = []
            for msg in msgs:
                ch_name = str(getattr(msg, "channel", "") or "").lower()
                content = getattr(msg, "content", None)
                items = content if isinstance(content, (list, tuple)) else [content]
                for item in items:
                    txt = str(getattr(item, "text", "") or "")
                    if not txt:
                        continue
                    cls_name = type(item).__name__.lower()
                    if "think" in cls_name or "analysis" in ch_name or "think" in ch_name:
                        think_parts.append(txt)
                    else:
                        final_parts.append(txt)
            if final_parts:
                return "".join(final_parts).strip(), "".join(think_parts).strip()
    except Exception:
        pass
    raw = str(tokenizer.decode(token_ids))
    m_think = _THINK_BLOCK_RE.search(raw)
    if m_think:
        reasoning = m_think.group(0)
        raw = _THINK_BLOCK_RE.sub("", raw)
    elif "<think>" in raw and "</think>" not in raw:
        reasoning = raw
        raw = ""
    raw = _SPECIAL_STOP_RE.sub("", raw).strip()
    return raw, reasoning


class TinkerVisionBridge:
    """Thread-safe cache of Tinker SamplingClients + tml_renderers for OpenAI HTTP requests."""

    def __init__(self, *, disable_thinking: bool = True, role: str = "tinker_bridge") -> None:
        self.disable_thinking = bool(disable_thinking)
        self.role = str(role or "tinker_bridge")
        self._lock = threading.Lock()
        self._sc: Any = None
        self._clients: dict[str, Any] = {}
        self._renderers: dict[str, Any] = {}

    def _ensure_imports(self) -> tuple[Any, Any, Any, Any]:
        import tinker
        from tinker import types as ttypes
        import tml_renderers
        from tml_renderers import chat
        from tml_renderers.tinker import token_spans_to_tinker_model_input

        return tinker, ttypes, tml_renderers, (chat, token_spans_to_tinker_model_input)

    def _get_model_handles(self, model_id: str) -> tuple[Any, Any]:
        with self._lock:
            tinker, _ttypes, tml_renderers, _rest = self._ensure_imports()
            if self._sc is None:
                self._sc = tinker.ServiceClient()
            rend_id = _renderer_id_for_model(model_id)
            if rend_id not in self._renderers:
                rend = tml_renderers.get_default_renderer(rend_id)
                if self.disable_thinking and hasattr(rend, "disable_thinking"):
                    try:
                        rend = rend.disable_thinking()
                    except Exception:
                        pass
                self._renderers[rend_id] = rend
            if model_id not in self._clients:
                cli_or_fut = self._sc.create_sampling_client(base_model=model_id)
                self._clients[model_id] = (
                    cli_or_fut.result() if hasattr(cli_or_fut, "result") else cli_or_fut
                )
            return self._renderers[rend_id], self._clients[model_id]

    def complete_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_id = str(payload.get("model") or "").strip()
        if not model_id:
            raise ValueError("missing 'model' field")
        raw_msgs = payload.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ValueError("missing or empty 'messages' list")
        max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
        temperature = float(payload.get("temperature") or 0.0)

        check_budget_before_call(model=model_id, role=self.role)
        _tinker, ttypes, _tml, (chat, token_spans_to_tinker_model_input) = self._ensure_imports()
        rend, client = self._get_model_handles(model_id)

        image_store: dict[str, bytes] = {}
        oai_msgs: list[Any] = []
        img_idx = 0
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").strip().lower()
            kind = {
                "system": chat.AuthorKind.System,
                "user": chat.AuthorKind.User,
                "assistant": chat.AuthorKind.Model,
                "tool": chat.AuthorKind.Tool,
            }.get(role, chat.AuthorKind.User)
            content = m.get("content")
            parts: list[Any] = []
            if isinstance(content, str):
                if content:
                    parts.append(chat.Text(text=content))
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = str(part.get("type") or "").strip().lower()
                    if ptype == "text":
                        txt = str(part.get("text") or "")
                        if txt:
                            parts.append(chat.Text(text=txt))
                    elif ptype == "image_url":
                        url_val = part.get("image_url")
                        url_str = str(url_val.get("url") if isinstance(url_val, dict) else url_val or "")
                        dm = _DATA_URI_RE.match(url_str.strip())
                        if not dm:
                            raise ValueError("image_url must be a base64 data URI")
                        fmt_raw = dm.group(1).lower()
                        img_bytes = base64.b64decode(dm.group(2))
                        w, h = _image_dims_from_bytes(img_bytes, fmt_raw)
                        img_fmt = chat.ImageFormat.Jpeg if fmt_raw in ("jpeg", "jpg") else chat.ImageFormat.Png
                        loc = f"mem://img_{img_idx}.{fmt_raw}"
                        img_idx += 1
                        image_store[loc] = img_bytes
                        parts.append(
                            chat.ImagePointer(location=loc, format=img_fmt, width=w, height=h)
                        )
            if not parts:
                parts.append(chat.Text(text=" "))
            oai_msgs.append(chat.OpenAIMessage(author=chat.Author(kind=kind), content=parts))

        spans, parser = rend.render_for_completion(oai_msgs)
        mi = token_spans_to_tinker_model_input(spans, load_image=lambda loc: image_store[loc])
        prompt_tokens = int(getattr(mi, "length", 0) or 0)
        out = client.sample(
            prompt=mi,
            num_samples=1,
            sampling_params=ttypes.SamplingParams(
                max_tokens=max(1, max_tokens),
                temperature=max(0.0, temperature),
                stop=rend.stop(),
            ),
        ).result()
        seq = out.sequences[0]
        comp_tokens = len(seq.tokens)
        content_text, reasoning_text = _extract_final_text(parser, rend.tokenizer, list(seq.tokens))
        finish_reason = "length" if comp_tokens >= max_tokens else "stop"
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "total_tokens": prompt_tokens + comp_tokens,
        }
        record_api_usage(
            model=model_id,
            role=self.role,
            usage=usage,
            fallback_input_tokens=prompt_tokens,
            fallback_output_tokens=comp_tokens,
        )
        msg_obj: dict[str, Any] = {"role": "assistant", "content": content_text}
        if reasoning_text:
            msg_obj["reasoning_content"] = reasoning_text
        return {
            "id": f"tinker-bridge-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
            "usage": usage,
        }


def build_server(host: str, port: int, bridge: TinkerVisionBridge) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in ("/v1/models", "/models", "/health"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": "Qwen/Qwen4-35B-A3B", "object": "model"},
                            {"id": "deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144", "object": "model"},
                            {"id": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", "object": "model"},
                            {"id": "moonshotai/Kimi-K2.6", "object": "model"},
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": "not found"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                resp = bridge.complete_chat(payload)
                self._send_json(200, resp)
            except ApiBudgetExceededError as exc:
                self._send_json(429, {"error": {"message": str(exc), "type": "budget_exceeded"}})
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})

        def log_message(self, _fmt: str, *args: object) -> None:
            del args

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18900)
    parser.add_argument("--allow-thinking", action="store_true", default=False)
    parser.add_argument("--role", default="tinker_bridge")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "host": args.host,
                    "port": args.port,
                    "disable_thinking": not args.allow_thinking,
                    "tinker_api_key_set": bool(os.environ.get("TINKER_API_KEY")),
                },
                indent=2,
            )
        )
        return 0

    if not os.environ.get("TINKER_API_KEY", "").strip():
        sys.stderr.write("ERROR: TINKER_API_KEY is unset\n")
        return 2

    bridge = TinkerVisionBridge(disable_thinking=not args.allow_thinking, role=args.role)
    srv = build_server(args.host, args.port, bridge)
    print(f"TinkerVisionBridge listening on http://{args.host}:{args.port}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""1-call smoke test for Tinker OpenAI-compatible multimodal (/chat/completions) vision endpoint."""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from simulator.interaction.api_budget import estimate_usage_cost_usd, pricing_for_model

DEFAULT_TINKER_BASE_URL = "https://serving.thinkingmachines.dev/prod/oai/api/v1"


def _tiny_png_b64(rgb: tuple[int, int, int] = (200, 40, 40), size: int = 16) -> str:
    row = b"\x00" + bytes(rgb) * size
    raw = zlib.compress(row * size)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", raw) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B:peft:262144:serving")
    parser.add_argument("--base-url", default=DEFAULT_TINKER_BASE_URL)
    parser.add_argument("--api-key-env", default="TINKER_API_KEY")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": args.model,
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Reply with one word naming the dominant color of this image."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_tiny_png_b64()}"},
                    },
                ],
            }
        ],
    }
    rates = pricing_for_model(args.model)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "endpoint": endpoint,
                    "model": args.model,
                    "api_key_env": args.api_key_env,
                    "api_key_set": bool(os.environ.get(args.api_key_env)),
                    "pricing_per_1m_usd": rates,
                },
                indent=2,
            )
        )
        return 0

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        sys.stderr.write(f"ERROR: environment variable {args.api_key_env} is unset\n")
        return 2

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="replace")[:400]
        sys.stderr.write(f"HTTP {exc.code}: {err_txt}\n")
        return 1
    dt = time.perf_counter() - t0
    choice = ((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else None
    cost_usd, in_tok, out_tok = estimate_usage_cost_usd(args.model, usage)
    print(
        json.dumps(
            {
                "ok": True,
                "model": args.model,
                "wall_s": round(dt, 3),
                "reply": str(choice).strip()[:160],
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_cost_usd": round(cost_usd, 6),
                "pricing_per_1m_usd": rates,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

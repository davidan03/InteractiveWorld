#!/usr/bin/env python3
"""Lightweight OpenAI-compatible HTTP server for Qwen3.5 / HF VLMs.

Serves `/v1/models` and `/v1/chat/completions` using HuggingFace `transformers`
(auto-selecting bf16 on Ampere+ or fp16 on Turing/RTX6K), optional PEFT LoRA
adapter loading, and `enable_thinking=False` chat template alignment.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def _decode_data_url(url: str) -> Image.Image:
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return Image.open(url).convert("RGB")


def _convert_openai_messages(
    raw_messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    hf_msgs: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for m in raw_messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, str):
            hf_msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
        elif isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "text":
                    parts.append({"type": "text", "text": str(item.get("text") or "")})
                elif itype == "image_url":
                    iu = item.get("image_url")
                    url = iu.get("url", "") if isinstance(iu, dict) else str(iu or "")
                    if url:
                        img = _decode_data_url(url)
                        images.append(img)
                        parts.append({"type": "image", "image": img})
                elif itype == "image" and item.get("image"):
                    img = _decode_data_url(str(item["image"]))
                    images.append(img)
                    parts.append({"type": "image", "image": img})
            hf_msgs.append({"role": role, "content": parts or [{"type": "text", "text": ""}]})
        else:
            hf_msgs.append({"role": role, "content": [{"type": "text", "text": ""}]})
    return hf_msgs, images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--served-model-name", default="qwen35-human")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18100)
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16"))
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    args = parser.parse_args()

    if args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    else:
        native_bf16 = (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 8
            and torch.cuda.is_bf16_supported()
        )
        dtype = torch.bfloat16 if native_bf16 else torch.float16

    t0 = time.perf_counter()
    print(f"[serve_hf_vlm] Loading {args.model} (dtype={dtype}, max_pixels={args.max_pixels})...", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=True,
        max_pixels=args.max_pixels,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    if args.lora_path:
        from peft import PeftModel

        print(f"[serve_hf_vlm] Loading LoRA adapter from {args.lora_path}...", flush=True)
        model = PeftModel.from_pretrained(model, args.lora_path)
        model = model.merge_and_unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    model.eval()
    print(f"[serve_hf_vlm] Model ready in {time.perf_counter() - t0:.1f}s on {model.device}", flush=True)

    gen_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/models", "/health"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": args.served_model_name, "object": "model"}],
                    },
                )
            else:
                self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"unknown path {self.path}"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length)
            try:
                req = json.loads(raw_body.decode("utf-8"))
                raw_messages = req.get("messages") or []
                max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 512)
                temperature = float(req.get("temperature") if req.get("temperature") is not None else 0.0)
                top_p = float(req.get("top_p") if req.get("top_p") is not None else 0.95)

                hf_msgs, images = _convert_openai_messages(raw_messages)
                prompt_text = processor.apply_chat_template(
                    hf_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=args.enable_thinking,
                )
                t_req = time.perf_counter()
                with gen_lock:
                    inputs = processor(
                        text=[prompt_text],
                        images=images if images else None,
                        padding=True,
                        return_tensors="pt",
                    ).to(model.device)
                    prompt_len = int(inputs["input_ids"].shape[1])
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": max(1, min(max_tokens, 2048)),
                        "do_sample": temperature > 1e-4,
                        "logits_to_keep": 1,
                    }
                    if gen_kwargs["do_sample"]:
                        gen_kwargs["temperature"] = temperature
                        gen_kwargs["top_p"] = top_p
                    with torch.inference_mode():
                        out_ids = model.generate(**inputs, **gen_kwargs)
                    new_ids = out_ids[0, prompt_len:]
                    text = processor.decode(new_ids, skip_special_tokens=True)
                    comp_len = int(new_ids.shape[0])
                    finish_reason = "length" if comp_len >= gen_kwargs["max_new_tokens"] else "stop"
                    del inputs, out_ids, new_ids
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                dt_req = time.perf_counter() - t_req
                print(
                    f"[serve_hf_vlm] 200 imgs={len(images)} prompt={prompt_len} comp={comp_len} dt={dt_req:.2f}s",
                    flush=True,
                )

                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": args.served_model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_len,
                            "completion_tokens": comp_len,
                            "total_tokens": prompt_len + comp_len,
                        },
                    },
                )
            except Exception as exc:
                import traceback

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[serve_hf_vlm] 500 {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve_hf_vlm] Listening on http://{args.host}:{args.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

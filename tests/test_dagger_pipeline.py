"""Integration tests for Online DAgger teacher relabeling and SFT shard merging."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import unittest

from scripts.build_human_sft_dataset import _is_stub_reasoning, build_dataset
from scripts.collect_dagger_labels import collect_dagger_labels


def _write_fake_episode(
    root: Path,
    *,
    task_id: str,
    persona: str,
    human_model: str,
    turns: list[dict],
) -> Path:
    ep_dir = root / "arm" / "workers" / f"{task_id}_{persona}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    eval_path = ep_dir / f"{task_id}_seed0_eval.json"
    io_dir = ep_dir / f"{task_id}_seed0_io"
    io_dir.mkdir(parents=True, exist_ok=True)
    img_path = io_dir / "frame0.png"
    # Minimal 1x1 PNG header bytes
    img_path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
        b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    eval_path.write_text(
        json.dumps(
            {
                "task_id": task_id,
                "arm": "03_full_duplex",
                "human_policy_mode": "natural",
                "human_model": human_model,
                "counters": {"persona": {"name": persona}},
            }
        ),
        encoding="utf-8",
    )
    for t in turns:
        for hi in t.get("human_inputs", []):
            hi.setdefault("images", ["frame0.png"])
    (io_dir / "index.json").write_text(json.dumps({"turns": turns}), encoding="utf-8")
    return eval_path


class DaggerPipelineIntegrationTest(unittest.TestCase):
    def test_end_to_end_http_relabeling_quarantine_and_merge(self) -> None:
        import tempfile

        received: list[dict] = []

        class MockOpenAIHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                received.append(body)
                reply = (
                    "<reasoning>Move toward the sink safely.</reasoning>\n"
                    "<action>[WALK] <sink> (1)</action>\n"
                    "<speak>Heading to the sink now.</speak>"
                )
                resp = json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        old_env = {
            k: os.environ.get(k)
            for k in (
                "TEST_DAGGER_KEY",
                "INTERACTIVEWORLD_API_BUDGET_USD",
                "INTERACTIVEWORLD_API_BUDGET_LEDGER",
                "INTERACTIVEWORLD_API_BUDGET_ENFORCE_ALL",
            )
        }
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                split_cfg = tmp / "split.json"
                split_cfg.write_text(
                    json.dumps(
                        {
                            "heldout_unseen_tasks": ["ASK-13003"],
                            "heldout_personas": ["credulous_expert"],
                        }
                    ),
                    encoding="utf-8",
                )

                # Quarantined task (MUST be excluded)
                _write_fake_episode(
                    tmp / "student_runs",
                    task_id="ASK-13003",
                    persona="none",
                    human_model="qwen35-4b-sft",
                    turns=[
                        {
                            "env_bad": True,
                            "env_result": "failed: blocked",
                            "human_inputs": [
                                {
                                    "system_prompt": "sys",
                                    "user_prompt": "quarantined task turn",
                                    "raw_response": "<reasoning>r</reasoning><action>[WALK] <door> (1)</action><speak>hi</speak>",
                                }
                            ],
                        }
                    ],
                )
                # Quarantined persona (MUST be excluded)
                _write_fake_episode(
                    tmp / "student_runs",
                    task_id="ASK-13000",
                    persona="credulous_expert",
                    human_model="qwen35-4b-sft",
                    turns=[
                        {
                            "env_bad": True,
                            "env_result": "failed: blocked",
                            "human_inputs": [
                                {
                                    "system_prompt": "sys",
                                    "user_prompt": "quarantined persona turn",
                                    "raw_response": "<reasoning>r</reasoning><action>[WALK] <door> (1)</action><speak>hi</speak>",
                                }
                            ],
                        }
                    ],
                )
                # Valid training student episode with 1 failed action (tier1) + 1 ok turn (tier2)
                _write_fake_episode(
                    tmp / "student_runs",
                    task_id="ASK-13000",
                    persona="safety_stepper",
                    human_model="qwen35-4b-sft",
                    turns=[
                        {
                            "env_bad": True,
                            "env_result": "failed: unreachable",
                            "human_inputs": [
                                {
                                    "system_prompt": "sys",
                                    "user_prompt": "student failed turn",
                                    "raw_response": "<reasoning>r</reasoning><action>[GRAB] <cup> (2)</action><speak>trying</speak>",
                                }
                            ],
                        },
                        {
                            "env_bad": False,
                            "env_result": "succeeded",
                            "human_inputs": [
                                {
                                    "system_prompt": "sys",
                                    "user_prompt": "student ok turn",
                                    "raw_response": "<reasoning>r</reasoning><action>[WALK] <sink> (1)</action><speak>walking</speak>",
                                }
                            ],
                        },
                    ],
                )

                # Base teacher episode for SFT merge test
                _write_fake_episode(
                    tmp / "teacher_runs",
                    task_id="ASK-13000",
                    persona="none",
                    human_model="gpt-6.2-sol",
                    turns=[
                        {
                            "env_bad": False,
                            "env_result": "succeeded",
                            "human_inputs": [
                                {
                                    "system_prompt": "sys",
                                    "user_prompt": "teacher base turn",
                                    "raw_response": "<reasoning>r</reasoning><action>[WALK] <table1> (3)</action><speak>going</speak>",
                                }
                            ],
                        }
                    ],
                )

                ledger_path = tmp / "budget.json"
                os.environ["TEST_DAGGER_KEY"] = "dummy-local-key"
                os.environ["INTERACTIVEWORLD_API_BUDGET_USD"] = "10.0"
                os.environ["INTERACTIVEWORLD_API_BUDGET_LEDGER"] = str(ledger_path)
                os.environ["INTERACTIVEWORLD_API_BUDGET_ENFORCE_ALL"] = "1"

                dagger_out = tmp / "dagger_out"
                m1 = collect_dagger_labels(
                    run_globs=[str(tmp / "student_runs")],
                    output_dir=dagger_out,
                    split_config_path=split_cfg,
                    teacher_model="gpt-6.2-sol",
                    teacher_base_url=f"http://127.0.0.1:{port}/v1",
                    api_key_env="TEST_DAGGER_KEY",
                    student_model_prefixes=["qwen35-"],
                    include_teacher_runs=False,
                    max_turns=10,
                    tier1_fraction=0.65,
                    max_images=8,
                    max_total_chars=24000,
                    max_new_tokens=256,
                    concurrency=2,
                    seed=42,
                    dry_run=False,
                )
                self.assertEqual(m1["scan_stats"]["episodes_used"], 1)
                self.assertEqual(m1["scan_stats"]["skipped_reasons"]["quarantined_task"], 1)
                self.assertEqual(m1["scan_stats"]["skipped_reasons"]["quarantined_persona"], 1)
                self.assertEqual(m1["teacher_kept"], 2)
                self.assertEqual(len(received), 2)
                # Student disagreed on turn 1 ([GRAB] vs [WALK]), agreed on turn 2 ([WALK] vs [WALK])
                self.assertAlmostEqual(m1["student_vs_teacher_action_disagreement_rate"], 0.5)
                # Budget ledger recorded 2 calls
                ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
                self.assertEqual(ledger["calls"], 2)

                # Resumability check: re-running makes 0 new HTTP requests
                m2 = collect_dagger_labels(
                    run_globs=[str(tmp / "student_runs")],
                    output_dir=dagger_out,
                    split_config_path=split_cfg,
                    teacher_model="gpt-6.2-sol",
                    teacher_base_url=f"http://127.0.0.1:{port}/v1",
                    api_key_env="TEST_DAGGER_KEY",
                    student_model_prefixes=["qwen35-"],
                    include_teacher_runs=False,
                    max_turns=10,
                    tier1_fraction=0.65,
                    max_images=8,
                    max_total_chars=24000,
                    max_new_tokens=256,
                    concurrency=2,
                    seed=42,
                    dry_run=False,
                )
                self.assertEqual(m2["pending_api_calls"], 0)
                self.assertEqual(len(received), 2)

                # Merge into build_dataset and verify train count = 1 base + 2 DAgger
                merged_out = tmp / "merged_sft"
                ds_m = build_dataset(
                    run_globs=[str(tmp / "teacher_runs")],
                    output_dir=merged_out,
                    split_config_path=split_cfg,
                    allowed_human_models={"gpt-6.2-sol"},
                    drop_failed_actions=True,
                    max_images=8,
                    val_fraction=0.0,
                    max_turns_per_task=800,
                    max_total_chars=24000,
                    extra_train_jsons=[dagger_out / "dagger_train.json"],
                    seed=42,
                )
                self.assertEqual(ds_m["extra_train_turns_added"], 2)
                self.assertEqual(ds_m["final_split_counts"]["train"], 3)
                # Verify teacher request got the observable-plan suffix while student shard kept original sys prompt
                self.assertIn("Formatting requirement for this distillation trace", received[0]["messages"][0]["content"])
                dag_rows = json.loads((dagger_out / "dagger_train.json").read_text(encoding="utf-8"))
                self.assertEqual(dag_rows[0]["messages"][0]["content"], "sys")
                # Verify stub reasoning detection
                self.assertTrue(_is_stub_reasoning("Not provided."))
                self.assertTrue(_is_stub_reasoning("—"))
                self.assertTrue(_is_stub_reasoning("Withheld."))
                self.assertTrue(_is_stub_reasoning(""))
                self.assertFalse(_is_stub_reasoning("The assistant asked me to walk toward the sink."))
        finally:
            server.shutdown()
            server.server_close()
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()

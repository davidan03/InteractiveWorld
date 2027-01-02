import json
import tempfile
import unittest
from pathlib import Path

from scripts import audit_v2_batch


class AuditV2BatchTest(unittest.TestCase):
    def test_audit_flags_unexplained_null_mode_redelivery_backward_jump_and_sums_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "sw01" / "03_full_duplex" / "workers" / "gpu_0_0"
            worker.mkdir(parents=True)
            tag = "IW_test_FIND-13004_model_s0"

            (worker / f"{tag}_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "FIND-13004",
                        "assistant_model": "gpt-6.2-sol",
                        "human_model": "qwen35-9b-v6pd-s300",
                        "eval_valid": True,
                        "native_taskpack_outcome": {"strict_success": False},
                        "counters": {
                            "stop_reason": "assistant_done",
                            "latency": {
                                "sim_time_s": 12.0,
                                "mean_inference_latency_s": 2.0,
                                "talk_over_count": 1,
                                "total_talk_over_s": 1.5,
                            },
                            "latency_barge_ins": [
                                {"dispatched_at_tick": 1, "onset_latency_s": 1.2, "speech_duration_s": 2.0, "played_fraction": 0.02}
                            ],
                            "latency_self_aborts": [],
                        },
                        "human_action_trace": [
                            {"command": "[Forward]", "result": "succeeded", "retry_disposition": "success"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (worker / f"{tag}_dialogue.json").write_text(
                json.dumps(
                    {
                        "events": [
                            {"kind": "marker", "marker": "walk_chunk", "ref": "sim_time_s=5.00"},
                            {"kind": "marker", "marker": "walk_chunk", "ref": "sim_time_s=4.00"},
                            {"kind": "marker", "marker": "streaming_early_reaction", "meta": {"from_queue": True}},
                            {"kind": "utterance", "speaker": "human", "text": "Done what's next?"},
                            {"kind": "utterance", "speaker": "human", "text": "Done, what next?"},
                            {"kind": "utterance", "speaker": "assistant", "text": "You"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (worker / "results.jsonl").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "FIND-13004",
                        "episode_valid": True,
                        "eval_valid": True,
                        "n_sub_goals_ok": 1,
                        "n_sub_goals": 2,
                        "io_capture": {
                            "capture_errors": ["err1"],
                            "turns": [
                                {
                                    "turn": 0,
                                    "parsed_mode": "interrupt",
                                    "frames_new": [{"interval": 1}],
                                    "latency": {"dispatched_at_tick": 0},
                                },
                                {
                                    "turn": 2,
                                    "parsed_mode": None,
                                    "frames_new": [{"interval": 1}],
                                    "latency": {"dispatched_at_tick": 9},
                                },
                            ],
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "sw01" / "job_budget_123.json").write_text(
                json.dumps({"total_spent_usd": 3.45}), encoding="utf-8"
            )

            report = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=True)
            self.assertEqual(report["n_episodes"], 1)
            self.assertEqual(report["n_flagged"], 1)
            self.assertAlmostEqual(report["spend_usd"], 3.45, places=2)
            self.assertEqual(report["barge_under_2s_rate"], 1.0)
            flags = report["episodes"][0]["bug_flags"]
            self.assertIn("capture_errors(1)", flags)
            self.assertIn("turn_mismatch(1)", flags)
            self.assertTrue(any(f.startswith("null_mode_turns(1:") for f in flags))
            self.assertIn("interval_redeliveries(1)", flags)
            self.assertIn("backward_jumps(1)", flags)
            self.assertIn("consec_done_next(1)", flags)
            self.assertIn("short_barge_lt120ms(1)", flags)
            self.assertIn("from_queue_early_reaction(1)", flags)
            self.assertIn("you_halluc(1)", flags)
            self.assertIn("missing_av_mp4", flags)

    def test_clean_episode_passes_without_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "sw01" / "03_full_duplex" / "workers" / "gpu_0_0"
            worker.mkdir(parents=True)
            tag = "IW_test_NARRATE-13015_model_s0"

            (worker / f"{tag}_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "NARRATE-13015",
                        "eval_valid": True,
                        "native_taskpack_outcome": {"strict_success": True},
                        "counters": {
                            "stop_reason": "assistant_done",
                            "latency": {"sim_time_s": 10.0, "mean_inference_latency_s": 1.5},
                            "latency_barge_ins": [],
                            "latency_self_aborts": [],
                        },
                        "human_action_trace": [
                            {"command": "[Forward]", "result": "succeeded", "retry_disposition": "success"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (worker / "results.jsonl").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "episode_valid": True,
                        "eval_valid": True,
                        "n_sub_goals_ok": 3,
                        "n_sub_goals": 3,
                        "io_capture": {
                            "capture_errors": [],
                            "turns": [
                                {
                                    "turn": 0,
                                    "parsed_mode": "silence",
                                    "frames_new": [{"interval": 1}],
                                    "latency": {"dispatched_at_tick": 0},
                                },
                                {
                                    "turn": 1,
                                    "parsed_mode": None,
                                    "aborted_at_tick": 2,
                                    "abort_reason": "human_barge_in",
                                    "frames_new": [{"interval": 2}],
                                },
                            ],
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)
            self.assertEqual(report["n_flagged"], 0)
            self.assertEqual(report["n_pass"], 1)

    def test_consec_done_next_resets_on_intervening_assistant_or_env_step(self) -> None:
        def _run_events(events: list[dict]) -> list[str]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                worker = root / "sw01" / "03_full_duplex" / "workers" / "gpu_0_0"
                worker.mkdir(parents=True)
                tag = "IW_test_GUIDE-14003_model_s0"
                (worker / f"{tag}_taskpack_eval.json").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "task_id": "GUIDE-14003",
                            "eval_valid": True,
                            "native_taskpack_outcome": {"strict_success": False},
                            "counters": {
                                "stop_reason": "max_ticks",
                                "latency": {"sim_time_s": 10.0, "mean_inference_latency_s": 1.0},
                                "latency_barge_ins": [],
                                "latency_self_aborts": [],
                            },
                            "human_action_trace": [],
                        }
                    ),
                    encoding="utf-8",
                )
                (worker / f"{tag}_dialogue.json").write_text(
                    json.dumps({"events": events}), encoding="utf-8"
                )
                (worker / "results.jsonl").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "episode_valid": True,
                            "eval_valid": True,
                            "io_capture": {"capture_errors": [], "turns": []},
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                report = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)
                return report["episodes"][0]["bug_flags"]

        # Separated by assistant utterance -> NOT flagged
        self.assertNotIn(
            "consec_done_next(1)",
            _run_events([
                {"kind": "utterance", "speaker": "human", "text": "Done—what's next?"},
                {"kind": "utterance", "speaker": "assistant", "text": "Turn left and check the shelf."},
                {"kind": "utterance", "speaker": "human", "text": "Done—what's next?"},
            ]),
        )
        # Separated by env_step marker -> NOT flagged
        self.assertNotIn(
            "consec_done_next(1)",
            _run_events([
                {"kind": "utterance", "speaker": "human", "text": "Done—what's next?"},
                {"kind": "marker", "marker": "env_step", "ref": "sim_time_s=3.00"},
                {"kind": "utterance", "speaker": "human", "text": "Done—what's next?"},
            ]),
        )
        # Truly consecutive -> FLAGGED
        self.assertIn(
            "consec_done_next(1)",
            _run_events([
                {"kind": "utterance", "speaker": "human", "text": "Done—what's next?"},
                {"kind": "utterance", "speaker": "human", "text": "Done, what's next?"},
            ]),
        )

    def test_mode2_nl_id_free_prompt_leak_audit(self) -> None:
        def _make_ep(
            *,
            role_mode: str,
            iface: str,
            requests: dict[str, dict] | None,
            turns: list[dict],
        ) -> dict:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                worker = root / "m2" / "01_mode2_embodied" / "workers" / "gpu_0_0"
                worker.mkdir(parents=True)
                tag = "IW_m2_NARRATE-12801_model_s0"
                (worker / f"{tag}_taskpack_eval.json").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "task_id": "NARRATE-12801",
                            "role_mode": role_mode,
                            "assistant_object_interface": iface,
                            "eval_valid": True,
                            "native_taskpack_outcome": {"strict_success": False},
                            "counters": {
                                "stop_reason": "assistant_done",
                                "role_mode": role_mode,
                                "assistant_object_interface": iface,
                                "nl_grounding_ok": 2,
                                "nl_grounding_fail": 1,
                                "assistant_self_stop": 1,
                                "latency": {"sim_time_s": 8.0, "mean_inference_latency_s": 0.5},
                                "latency_barge_ins": [],
                                "latency_self_aborts": [],
                            },
                            "human_action_trace": [],
                        }
                    ),
                    encoding="utf-8",
                )
                (worker / "results.jsonl").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "episode_valid": True,
                            "eval_valid": True,
                            "io_capture": {"capture_errors": [], "turns": turns},
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                if requests is not None:
                    io_dir = worker / f"{tag}_io"
                    io_dir.mkdir(parents=True)
                    for fname, payload in requests.items():
                        (io_dir / fname).write_text(json.dumps(payload), encoding="utf-8")
                report = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)
                return report["episodes"][0]

        # 1. Clean nl_id_free episode using real IOCapture payload_as_sent envelope
        ep_clean = _make_ep(
            role_mode="embodied_assistant",
            iface="nl_id_free",
            requests={
                "turn00_request.json": {
                    "tag": "IW_m2_NARRATE-12801_model_s0",
                    "turn": 0,
                    "attempt": 1,
                    "backend": "openai-compatible",
                    "n_images": 1,
                    "images": [],
                    "payload_as_sent": {
                        "system": "Reply with <reasoning></reasoning><action></action><speak></speak>.",
                        "messages": [
                            {"role": "user", "text": "You are holding: red ceramic mug."},
                            {"role": "assistant", "text": "<action>go_to(\"<item_1>\")</action>"},
                        ],
                    },
                    "notes": {},
                }
            },
            turns=[{"turn": 0, "parsed_mode": "speak"}],
        )
        self.assertEqual(ep_clean["bug_flags"], [])
        self.assertEqual(ep_clean["nl_prompt_leaks"], 0)
        self.assertEqual(ep_clean["nl_grounding_ok"], 2)
        self.assertEqual(ep_clean["nl_grounding_fail"], 1)
        self.assertEqual(ep_clean["assistant_self_stop"], 1)

        # 2. Leaks inside real payload_as_sent envelope (system + user; assistant history ignored)
        ep_leak = _make_ep(
            role_mode="embodied_assistant",
            iface="nl_id_free",
            requests={
                "turn00_request.json": {
                    "tag": "IW_m2_NARRATE-12801_model_s0",
                    "turn": 0,
                    "attempt": 1,
                    "backend": "openai-compatible",
                    "payload_as_sent": {
                        "system": "Target is fridge_dszchb_0.",
                        "messages": [{"role": "user", "text": "Pick up <item_1> now."}],
                    },
                }
            },
            turns=[{"turn": 0, "parsed_mode": "speak"}],
        )
        self.assertIn("nl_prompt_leaks(3)", ep_leak["bug_flags"])
        self.assertEqual(ep_leak["nl_prompt_leaks"], 3)
        self.assertEqual(len(ep_leak["nl_prompt_leak_samples"]), 3)

        # 2b. Non-HTTP-JSON 'user' field + truthy non-list 'messages' handled safely
        ep_user = _make_ep(
            role_mode="embodied_assistant",
            iface="nl_id_free",
            requests={
                "turn00_request.json": {
                    "payload_as_sent": {
                        "system": "Clean system.",
                        "user": "Look at item_1.",
                        "messages": "not-a-list",
                    }
                }
            },
            turns=[{"turn": 0, "parsed_mode": "speak"}],
        )
        self.assertIn("nl_prompt_leaks(1)", ep_user["bug_flags"])

        # 3. Missing turn*_request*.json (empty io_dir OR missing io_dir) -> nl_requests_missing
        ep_miss = _make_ep(
            role_mode="embodied_assistant",
            iface="nl_id_free",
            requests={},
            turns=[{"turn": 0, "parsed_mode": "speak"}],
        )
        self.assertIn("nl_requests_missing", ep_miss["bug_flags"])
        ep_nodir = _make_ep(
            role_mode="embodied_assistant",
            iface="nl_id_free",
            requests=None,
            turns=[{"turn": 0, "parsed_mode": "speak"}],
        )
        self.assertIn("nl_requests_missing", ep_nodir["bug_flags"])

        # 3b. Corrupt request JSON flags nl_request_corrupt(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "m2" / "01_mode2_embodied" / "workers" / "gpu_0_0"
            tag = "IW_m2_NARRATE-12801_model_s0"
            io_dir = worker / f"{tag}_io"
            io_dir.mkdir(parents=True)
            (io_dir / "turn00_request.json").write_bytes(b"\xff\xfe{bad")
            (worker / f"{tag}_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "NARRATE-12801",
                        "role_mode": "embodied_assistant",
                        "assistant_object_interface": "nl_id_free",
                        "eval_valid": True,
                        "counters": {"stop_reason": "assistant_done", "latency": {}},
                    }
                ),
                encoding="utf-8",
            )
            (worker / "results.jsonl").write_text(
                json.dumps({"tag": tag, "episode_valid": True, "eval_valid": True, "io_capture": {"turns": [{"turn": 0, "parsed_mode": "speak"}]}}) + "\n",
                encoding="utf-8",
            )
            ep_corrupt = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)["episodes"][0]
            self.assertIn("nl_request_corrupt(1)", ep_corrupt["bug_flags"])

        # 4. Mode-1 / full_ids episode with <item_1> is NOT flagged
        ep_m1 = _make_ep(
            role_mode="wearable_assistant",
            iface="full_ids",
            requests={
                "turn00_request.json": {
                    "payload_as_sent": {
                        "system": "Full IDs allowed: fridge_dszchb_0.",
                        "messages": [{"role": "user", "text": "Pick up <item_1>."}],
                    }
                }
            },
            turns=[{"turn": 0, "parsed_mode": "speak"}],
        )
        self.assertEqual(ep_m1["bug_flags"], [])
        self.assertEqual(ep_m1["nl_prompt_leaks"], 0)

    def test_gate_c_45017048_audit_detectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "m2" / "01_mode2_embodied" / "workers" / "gpu_0_0"
            tag = "IW_m2_NARRATE-12801_model_s0"
            io_dir = worker / f"{tag}_io"
            io_dir.mkdir(parents=True)
            (io_dir / "turn00_request.json").write_text(
                json.dumps(
                    {
                        "payload_as_sent": {
                            "system": "You are an embodied assistant.",
                            "messages": [
                                {
                                    "role": "user",
                                    "text": "action 3 from (5.88,-0.95) yaw=-54. Progress: 0/1 done.",
                                }
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            (worker / f"{tag}_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "NARRATE-12801",
                        "role_mode": "embodied_assistant",
                        "assistant_object_interface": "nl_id_free",
                        "eval_valid": True,
                        "task_goal": {
                            "shared_score": {
                                "n_achievements": 1,
                                "n_achievements_ok": 0,
                                "n_prohibitions": 2,
                                "progress": 0.0,
                            }
                        },
                        "counters": {
                            "stop_reason": "max_ticks",
                            "supervisor_interrupts": 5,
                            "walk_preempted": 3,
                            "walk_chunks_emitted": 0,
                            "manip_chunks_emitted": 23,
                            "audio": {"human_utterances": 6, "total_human_speech_s": 54.375},
                            "latency": {"total_human_speech_time_s": 45.375},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (worker / "results.jsonl").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "episode_valid": True,
                        "eval_valid": True,
                        "n_sub_goals_ok": 2,
                        "n_sub_goals": 3,
                        "io_capture": {"turns": [{"turn": 0, "parsed_mode": "speak"}]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ep = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)["episodes"][0]
            self.assertIn("nl_rubric_or_pose_leak(4)", ep["bug_flags"])
            self.assertIn("audio_human_count_mismatch(audio=6,delivered=5)", ep["bug_flags"])
            self.assertIn("audio_human_dur_mismatch(audio=54.38,lat=45.38)", ep["bug_flags"])
            self.assertIn("walk_manip_preempt_mismatch", ep["bug_flags"])
            self.assertEqual(ep["sub_goals_display"], "0/1(+2excl)")

        # Real ffmpeg check for silent Human: cue window detection
        ff = audit_v2_batch.find_ffmpeg()
        if not ff:
            self.skipTest("requires ffmpeg")
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            av = Path(tmp) / "silent.mp4"
            srt = Path(tmp) / "silent.srt"
            srt.write_text(
                "1\n00:00:00,200 --> 00:00:01,500\nHuman: Hello there.\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    ff, "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=12:d=2",
                    "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                    "-f", "lavfi", "-i", "color=c=black:s=16x16:d=2",
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-t", "2", "-c:a", "aac", "-ar", "24000", "-ac", "1",
                    str(av),
                ],
                check=True,
            )
            self.assertEqual(audit_v2_batch._count_silent_human_cues(av, srt, ff), 1)

    def test_overlap_tail_sliver_skipped_while_standalone_human_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "overlap.srt"
            srt.write_text(
                "1\n00:00:12,000 --> 00:00:15,303\n"
                "Assistant: turning left.\n"
                "Human: Please pick up the juice.\n\n"
                "2\n00:00:15,303 --> 00:00:15,850\n"
                "Human: Please pick up the juice.\n\n"
                "3\n00:00:16,000 --> 00:00:17,000\n"
                "Human: Standalone line.\n\n"
                "4\n00:00:20,000 --> 00:00:23,000\n"
                "Assistant: ok.\n"
                "Human: Longer overlap line.\n\n"
                "5\n00:00:23,000 --> 00:00:24,200\n"
                "Human: Longer overlap line.\n",
                encoding="utf-8",
            )
            wins = audit_v2_batch._parse_srt_human_windows(srt)
            # Cue 2 (inner 0.347s < 0.35s adjacent overlap tail) skipped; Cue 3 (standalone 0.8s) & Cue 5 (tail 1.0s) kept.
            self.assertEqual(len(wins), 2)
            self.assertAlmostEqual(wins[0][0], 16.1, places=2)
            self.assertAlmostEqual(wins[1][0], 23.1, places=2)

            # Non-adjacent identical line, 3-cue split overlap, and truly silent 0.6s tail clip
            srt2 = Path(tmp) / "edge.srt"
            srt2.write_text(
                "1\n00:00:01,000 --> 00:00:03,000\n"
                "Assistant: hi.\nHuman: Stop.\n\n"
                "2\n00:00:03,000 --> 00:00:03,300\nHuman: Stop.\n\n"
                "3\n00:00:03,300 --> 00:00:03,600\nHuman: Stop.\n\n"
                "4\n00:00:05,000 --> 00:00:05,600\nHuman: Stop.\n\n"
                "5\n00:00:10,000 --> 00:00:11,000\n"
                "Assistant: ok.\nHuman: Longer.\n\n"
                "6\n00:00:11,000 --> 00:00:11,600\nHuman: Longer.\n",
                encoding="utf-8",
            )
            wins2 = audit_v2_batch._parse_srt_human_windows(srt2)
            # Cues 2 & 3 (adjacent 0.1s inner < 0.35s) skipped; Cue 4 (non-adjacent 0.4s >= 0.25s) & Cue 6 (0.4s >= 0.35s) kept.
            self.assertEqual(len(wins2), 2)
            self.assertAlmostEqual(wins2[0][0], 5.1, places=2)
            self.assertAlmostEqual(wins2[1][0], 11.1, places=2)

    def test_audit_flags_unspoken_with_audio_and_silent_assistant_cue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "m2" / "01_mode2_embodied" / "workers" / "gpu_0_0"
            worker.mkdir(parents=True)
            tag = "IW_m2_WATCH-14014_model_s0"
            (worker / f"{tag}_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "WATCH-14014",
                        "eval_valid": True,
                        "native_taskpack_outcome": {"strict_success": False},
                        "counters": {
                            "stop_reason": "assistant_done",
                            "latency": {"sim_time_s": 10.0, "mean_inference_latency_s": 0.5},
                            "latency_deliveries": [
                                {
                                    "dispatched_at_tick": 34,
                                    "mode": "done",
                                    "spoken": False,
                                    "speech_duration_s": 1.069,
                                }
                            ],
                            "latency_barge_ins": [],
                            "latency_self_aborts": [],
                        },
                        "human_action_trace": [],
                    }
                ),
                encoding="utf-8",
            )
            (worker / "results.jsonl").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "episode_valid": True,
                        "eval_valid": True,
                        "io_capture": {"capture_errors": [], "turns": []},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)
            self.assertIn("unspoken_with_audio(1)", report["episodes"][0]["bug_flags"])

        ff = audit_v2_batch.find_ffmpeg()
        if not ff:
            self.skipTest("ffmpeg not found")
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            av = Path(tmp) / "silent_a.mp4"
            srt = Path(tmp) / "silent_a.srt"
            srt.write_text(
                "1\n00:00:00,200 --> 00:00:01,500\nAssistant: Task completed.\n\n"
                "2\n00:00:01,600 --> 00:00:03,000\nAssistant: (declares the task finished)\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    ff, "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=12:d=4",
                    "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-t", "4", "-c:a", "aac", "-ar", "24000", "-ac", "1",
                    str(av),
                ],
                check=True,
            )
            sh, sa = audit_v2_batch._count_silent_av_cues(av, srt, ff)
            self.assertEqual(sh, 0)
            self.assertEqual(sa, 1)

    def test_audit_skips_missing_av_only_when_zero_delivered_audio_and_raw_cfr_ok(self) -> None:
        ff = audit_v2_batch.find_ffmpeg()
        if not ff:
            self.skipTest("ffmpeg not found")
        import subprocess

        def _run_case(*, asst_utt: int, write_raw: bool) -> list[str]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                arm = root / "m2" / "01_mode2_embodied"
                worker = arm / "workers" / "gpu_0_0"
                vids = arm / "videos"
                worker.mkdir(parents=True)
                vids.mkdir(parents=True)
                tag = "IW_m2_WATCH-16003_model_s0"
                if write_raw:
                    raw = vids / f"{tag}_observation.mp4"
                    subprocess.run(
                        [
                            ff, "-nostdin", "-y", "-v", "error",
                            "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=12:d=1",
                            "-c:v", "libx264", "-t", "1",
                            str(raw),
                        ],
                        check=True,
                    )
                (worker / f"{tag}_taskpack_eval.json").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "task_id": "WATCH-16003",
                            "eval_valid": True,
                            "native_taskpack_outcome": {"strict_success": False},
                            "counters": {
                                "stop_reason": "supervisor_done",
                                "audio": {
                                    "assistant_utterances": asst_utt,
                                    "human_utterances": 0,
                                },
                                "latency": {"sim_time_s": 0.5, "mean_inference_latency_s": 0.0},
                                "latency_barge_ins": [],
                                "latency_self_aborts": [],
                            },
                            "human_action_trace": [],
                        }
                    ),
                    encoding="utf-8",
                )
                (worker / "results.jsonl").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "episode_valid": True,
                            "eval_valid": True,
                            "io_capture": {"capture_errors": [], "turns": []},
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                report = audit_v2_batch.audit_roots([root], check_cfr=True, require_av=True)
                return report["episodes"][0]["bug_flags"]

        self.assertEqual(_run_case(asst_utt=0, write_raw=True), [])
        self.assertIn("missing_av_mp4", _run_case(asst_utt=1, write_raw=True))
        self.assertIn("missing_av_mp4", _run_case(asst_utt=0, write_raw=False))

    def test_audit_flags_env_steps_actions_mismatch_in_mode2(self) -> None:
        def _run(n_env: int, n_timed: int) -> list[str]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                worker = root / "m2" / "01_mode2_embodied" / "workers" / "gpu_0_0"
                worker.mkdir(parents=True)
                tag = "IW_m2_WATCH-14014_model_s0"
                (worker / f"{tag}_taskpack_eval.json").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "task_id": "WATCH-14014",
                            "role_mode": "embodied_assistant",
                            "eval_valid": True,
                            "native_taskpack_outcome": {"strict_success": False},
                            "counters": {
                                "role_mode": "embodied_assistant",
                                "stop_reason": "max_ticks",
                                "n_env_steps": n_env,
                                "latency": {
                                    "sim_time_s": 10.0,
                                    "mean_inference_latency_s": 0.5,
                                    "total_actions_timed": n_timed,
                                },
                                "latency_barge_ins": [],
                                "latency_self_aborts": [],
                            },
                            "human_action_trace": [],
                        }
                    ),
                    encoding="utf-8",
                )
                (worker / "results.jsonl").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "episode_valid": True,
                            "eval_valid": True,
                            "io_capture": {"capture_errors": [], "turns": []},
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)["episodes"][0]["bug_flags"]

        self.assertIn("env_steps_actions_mismatch(env=20,timed=21)", _run(20, 21))
        self.assertEqual(_run(21, 21), [])

    def test_mode2_supervisor_id_leaks_and_latency_superseded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "m2" / "01_mode2_embodied" / "workers" / "gpu_0_0"
            worker.mkdir(parents=True)
            tag = "IW_m2_sup_leak_WATCH-14014_model_s0"
            (worker / f"{tag}_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "WATCH-14014",
                        "role_mode": "embodied_assistant",
                        "assistant_object_interface": "nl_id_free",
                        "eval_valid": True,
                        "native_taskpack_outcome": {"strict_success": False},
                        "counters": {
                            "role_mode": "embodied_assistant",
                            "assistant_object_interface": "nl_id_free",
                            "stop_reason": "max_ticks",
                            "latency": {"sim_time_s": 5.0, "mean_inference_latency_s": 0.5},
                            "latency_barge_ins": [],
                            "latency_self_aborts": [],
                            "latency_superseded": [{"dispatched_at_tick": 1}],
                        },
                        "human_action_trace": [],
                    }
                ),
                encoding="utf-8",
            )
            (worker / "results.jsonl").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "WATCH-14014",
                        "episode_valid": True,
                        "eval_valid": True,
                        "io_capture": {
                            "capture_errors": [],
                            "turns": [
                                {
                                    "turn": 1,
                                    "parsed_mode": None,
                                    "human_inputs": [
                                        {
                                            "system_prompt": "Use <reasoning>...</reasoning> and never say [Walk].",
                                            "user_prompt": "Respond with $silent$ or $interrupt$ <text> (no fridge_dszchb_0).",
                                            "spoken": "Avoid <glass_spiked> (1).",
                                        }
                                    ],
                                },
                                {"turn": 2, "parsed_mode": "silence"},
                            ],
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            flags = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)["episodes"][0]["bug_flags"]
            self.assertIn("supervisor_id_leaks(2)", flags)
            self.assertIn("unannotated_aborted_turns(1:[1])", flags)

    def test_vp_defined_success_delta_mcr_and_subgoals_display(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "m2" / "01_mode2_embodied" / "workers" / "gpu_0_0"
            worker.mkdir(parents=True)
            tag = "IW_m2_vp_NARRATE-14005_model_s0"
            (worker / f"{tag}_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "task_id": "NARRATE-14005",
                        "role_mode": "embodied_assistant",
                        "eval_valid": True,
                        "task_goal": {
                            "verification_points_define_success": True,
                            "verification_points": [
                                {"id": "spray_on_front_cabinet", "kind": "world_state", "pred": "on", "subject": "spray", "target": "front_cabinet", "ok": True},
                                {"id": "cactus_unmoved", "kind": "world_state", "pred": "unmoved", "subject": "cactus", "target": "cactus", "ok": True},
                            ],
                            "shared_score": {"progress": 0.0, "n_achievements": 1, "n_achievements_ok": 0, "n_prohibitions": 1},
                        },
                        "native_taskpack_outcome": {"strict_success": True, "contract_world_success": True},
                        "counters": {"role_mode": "embodied_assistant", "stop_reason": "assistant_done", "latency": {"sim_time_s": 5.0}},
                        "human_action_trace": [],
                    }
                ),
                encoding="utf-8",
            )
            (worker / "results.jsonl").write_text(
                json.dumps({"tag": tag, "task_id": "NARRATE-14005", "episode_valid": True, "eval_valid": True, "io_capture": {"capture_errors": [], "turns": []}}) + "\n",
                encoding="utf-8",
            )
            rep = audit_v2_batch.audit_roots([root], check_cfr=False, require_av=False)
            ep = rep["episodes"][0]
            self.assertAlmostEqual(ep["delta_mcr"], 1.0, places=4)
            self.assertEqual(ep["sub_goals_display"], "1/1(+1excl)")


if __name__ == "__main__":
    unittest.main()

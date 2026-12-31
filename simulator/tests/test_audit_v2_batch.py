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


if __name__ == "__main__":
    unittest.main()

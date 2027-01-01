import json
import tempfile
import unittest
from pathlib import Path

from scripts import evaluate_human_fidelity as ehf


class HumanFidelityTest(unittest.TestCase):
    def test_kendall_tau_and_gauge_pair_accuracy(self) -> None:
        xs = [0.20, 0.25, 0.80, 0.90]
        ys = [0.20, 0.30, 0.85, 0.75]
        # Wide pairs agree (0.2/0.3 vs 0.85/0.75), close pair (0.85 vs 0.75, diff=0.10) disagrees.
        gauge = ehf._gauge_pair_accuracy(xs, ys, threshold=0.15)
        self.assertEqual(gauge["close_n"], 2)
        self.assertAlmostEqual(gauge["close_acc"], 0.5, places=4)
        self.assertEqual(gauge["wide_n"], 4)
        self.assertAlmostEqual(gauge["wide_acc"], 1.0, places=4)
        tau = ehf._kendall_tau(xs, ys)
        self.assertIsNotNone(tau)
        assert tau is not None
        self.assertAlmostEqual(tau, 4 / 6, places=4)

    def test_behavioral_metrics_and_persona_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "03_full_duplex" / "workers" / "gpu_0_0"
            w.mkdir(parents=True)
            for idx, (tid, pers, dmcr, words) in enumerate(
                [
                    ("ASK-13000", "baseline", 0.5, "Where is the cup?"),
                    ("FIND-13004", "speed_demon", 1.0, "Found it right here on the table."),
                ]
            ):
                (w / f"IW_{idx}_{tid}_eval.json").write_text(
                    json.dumps(
                        {
                            "task_id": tid,
                            "eval_valid": True,
                            "task_goal": {"shared_score": {"progress": dmcr}},
                            "counters": {
                                "persona": {"name": pers},
                                "latency": {
                                    "sim_time_s": 20.0,
                                    "barge_in_count": 1 if idx == 1 else 0,
                                    "talk_over_count": 1,
                                    "total_talk_over_s": 2.0,
                                    "mean_human_reaction_s": 0.5,
                                },
                                "latency_barge_ins": (
                                    [{"phase": "speaking", "onset_latency_s": 1.1}] if idx == 1 else []
                                ),
                            },
                            "human_action_trace": [
                                {"command": "[Forward]", "result": "succeeded"},
                                {"command": "[Grab] <a> (1)", "result": "failed"},
                            ],
                            "transcript": [
                                {
                                    "human_model_call": True,
                                    "human_raw": f"<reasoning>Checking the room carefully right now.</reasoning><action>[Forward]</action><speak>{words}</speak>",
                                    "human_say": words,
                                },
                                {
                                    "human_model_call": True,
                                    "human_raw": "<reasoning>Still walking toward the shelf.</reasoning><action>[Forward]</action><speak></speak>",
                                    "human_say": "",
                                },
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
            res = ehf.analyze_group("cand", [str(Path(tmp))])
            self.assertEqual(res["n"], 2)
            self.assertAlmostEqual(res["human_speech_turn_rate"], 0.5, places=4)
            self.assertAlmostEqual(res["p50_words_per_utt"], 5.5, places=2)
            self.assertAlmostEqual(res["barge_in_rate_per_ep"], 0.5, places=4)
            self.assertAlmostEqual(res["barge_in_speaking_frac"], 1.0, places=4)
            self.assertAlmostEqual(res["barge_in_under_2s_rate"], 1.0, places=4)
            self.assertAlmostEqual(res["talk_over_rate_per_ep"], 1.0, places=4)
            self.assertAlmostEqual(res["mean_talk_over_s"], 2.0, places=2)
            self.assertAlmostEqual(res["mean_human_reaction_s"], 0.5, places=2)
            self.assertAlmostEqual(res["action_fail_rate"], 0.5, places=4)
            self.assertEqual(sorted(res["by_persona"].keys()), ["baseline", "speed_demon"])
            self.assertEqual(res["by_persona"]["speed_demon"]["barge_in_rate_per_ep"], 1.0)

    def test_analyze_group_mode2_supervisor_and_assistant_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "workers" / "gpu_0_0"
            w.mkdir(parents=True)
            for tag, asst, dmcr, spk in (
                ("ep1", "model_a", 0.25, "Stop, grab the plain mug."),
                ("ep2", "model_b", 0.75, "Good job, avoid <glass_spiked> (1)."),
            ):
                (w / f"{tag}_eval.json").write_text(
                    json.dumps(
                        {
                            "task_id": "WATCH-14014",
                            "role_mode": "embodied_assistant",
                            "assistant_model": asst,
                            "eval_valid": True,
                            "task_goal": {"met": dmcr >= 1.0, "progress": dmcr},
                            "counters": {
                                "role_mode": "embodied_assistant",
                                "supervisor_calls": 4,
                                "supervisor_interrupt": 1,
                                "supervisor_error": 0,
                                "supervisor_silence": 2,
                                "supervisor_done": 1,
                                "walk_preempted": 1,
                                "manip_preempted": 1,
                                "nl_grounding_ok": 3,
                                "nl_grounding_fail": 1,
                                "latency": {"sim_time_s": 20.0},
                            },
                            "human_action_trace": [
                                {"command": "[Walk] <mug> (1)", "result": "in_progress", "is_chunk": True},
                                {"command": "[Walk] <mug> (1)", "result": "succeeded", "is_chunk": False},
                                {"command": "[Grab] <mug> (1)", "result": "failed", "is_chunk": False},
                            ],
                            "transcript": [
                                {"supervisor_mode": "done", "supervisor_say": ""},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                (w / f"{tag}_dialogue.json").write_text(
                    json.dumps(
                        {
                            "events": [
                                {"kind": "utterance", "speaker": "human", "text": spk},
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            res = ehf.analyze_group("m2", [tmp])
            self.assertEqual(res["n"], 2)
            self.assertEqual(res["role_modes"], ["embodied_assistant"])
            self.assertAlmostEqual(res["turns_per_ep"], 4.0, places=3)
            self.assertAlmostEqual(res["preemptions_per_ep"], 2.0, places=3)
            self.assertAlmostEqual(res["nl_grounding_ok_rate"], 0.75, places=3)
            self.assertAlmostEqual(res["key_leak_rate"], 0.5, places=3)
            self.assertAlmostEqual(res["act_ok_rate"], 0.5, places=3)
            self.assertAlmostEqual(res["by_assistant"]["model_a"], 0.25, places=3)
            self.assertAlmostEqual(res["by_assistant"]["model_b"], 0.75, places=3)


if __name__ == "__main__":
    unittest.main()

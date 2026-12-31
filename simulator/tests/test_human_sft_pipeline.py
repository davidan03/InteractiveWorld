import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.build_human_sft_dataset import build_dataset


class HumanSftPipelineTest(unittest.TestCase):
    def _write_ep(
        self,
        worker_dir: Path,
        tag: str,
        *,
        task_id: str,
        persona: str,
        human_model: str,
        assistant_model: str,
        v2_duplex: bool,
    ) -> None:
        io_dir = worker_dir / f"{tag}_io"
        io_dir.mkdir(parents=True, exist_ok=True)
        img_name = "human_turn00_img00.png"
        Image.new("RGB", (16, 16), (120, 80, 40)).save(io_dir / img_name)

        (worker_dir / f"{tag}_eval.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "arm": "03_full_duplex",
                    "human_policy_mode": "natural",
                    "human_model": human_model,
                    "assistant_model": assistant_model,
                    "counters": {
                        "persona": {"name": persona},
                        "latency": {
                            "latency_mode": "measured" if v2_duplex else "off",
                            "streaming_speech_enabled": v2_duplex,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        (io_dir / "index.json").write_text(
            json.dumps(
                {
                    "turns": [
                        {
                            "env_bad": False,
                            "env_result": "succeeded",
                            "human_inputs": [
                                {
                                    "system_prompt": "You are the human collaborator.",
                                    "user_prompt": f"Observe the scene for {task_id}.",
                                    "raw_response": (
                                        "<reasoning>Looking at the counter to plan my next step.</reasoning>\n"
                                        "<action>[Forward]</action>\n"
                                        "<speak>Heading over there now.</speak>"
                                    ),
                                    "images": [img_name],
                                }
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    def test_require_v2_duplex_multi_teacher_quarantine_and_tinker_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "batch" / "03_full_duplex" / "workers" / "gpu_0_0"
            worker.mkdir(parents=True)
            split_cfg = root / "split.json"
            split_cfg.write_text(
                json.dumps(
                    {
                        "heldout_unseen_tasks": ["ASK-13003"],
                        "heldout_personas": ["defiant_novice"],
                    }
                ),
                encoding="utf-8",
            )

            # Kept: v2 duplex, teacher A
            self._write_ep(
                worker,
                "t1",
                task_id="ASK-13000",
                persona="baseline",
                human_model="gpt-6.2-sol",
                assistant_model="gpt-6-luna",
                v2_duplex=True,
            )
            # Kept: v2 duplex, teacher B
            self._write_ep(
                worker,
                "t2",
                task_id="FIND-13004",
                persona="safety_stepper",
                human_model="gpt-6.3-astra",
                assistant_model="gpt-4.1-mini",
                v2_duplex=True,
            )
            # Dropped: non-v2 duplex
            self._write_ep(
                worker,
                "t3",
                task_id="NARRATE-13015",
                persona="baseline",
                human_model="gpt-6.2-sol",
                assistant_model="gpt-6.2-sol",
                v2_duplex=False,
            )
            # Quarantined task -> must land in val_unseen_tasks, NEVER train
            self._write_ep(
                worker,
                "t4",
                task_id="ASK-13003",
                persona="baseline",
                human_model="gpt-6.2-sol",
                assistant_model="gpt-6.2-sol",
                v2_duplex=True,
            )
            # Quarantined persona -> must land in val_unseen_personas, NEVER train
            self._write_ep(
                worker,
                "t5",
                task_id="GUIDE-17001",
                persona="defiant_novice",
                human_model="gpt-6.2-sol",
                assistant_model="gpt-6.2-sol",
                v2_duplex=True,
            )

            out_dir = root / "out"
            manifest = build_dataset(
                run_globs=[str(root / "batch")],
                output_dir=out_dir,
                split_config_path=split_cfg,
                allowed_human_models={"gpt-6.2-sol", "gpt-6.3-astra"},
                drop_failed_actions=True,
                drop_stub_reasoning=True,
                require_v2_duplex=True,
                export_tinker_jsonl=True,
                max_images=8,
                val_fraction=0.0,
                max_turns_per_task=0,
                seed=7,
            )
            self.assertEqual(manifest["dropped_reasons"]["non_v2_duplex"], 1)
            self.assertEqual(manifest["final_split_counts"]["train"], 2)
            self.assertEqual(manifest["final_split_counts"]["val_unseen_tasks"], 1)
            self.assertEqual(manifest["final_split_counts"]["val_unseen_personas"], 1)
            self.assertEqual(
                manifest["train_by_human_model"],
                {"gpt-6.2-sol": 1, "gpt-6.3-astra": 1},
            )
            self.assertEqual(
                manifest["train_by_assistant_model"],
                {"gpt-6-luna": 1, "gpt-4.1-mini": 1},
            )

            tinker_lines = (out_dir / "train_tinker.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(tinker_lines), 2)
            row0 = json.loads(tinker_lines[0])
            user_content = row0["messages"][1]["content"]
            self.assertIsInstance(user_content, list)
            self.assertEqual(user_content[0]["type"], "text")
            self.assertNotIn("<image>", user_content[0]["text"])
            self.assertEqual(user_content[1]["type"], "image")
            self.assertTrue(Path(user_content[1]["path"]).is_file())


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit and integration tests for personas, symmetric human speech clock, and preempted-walk prompts."""

from __future__ import annotations

import collections
import sys
import types
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
_INTERACTION_DIR = str(Path(__file__).resolve().parents[1] / "interaction")
for _p in (_REPO_ROOT, _INTERACTION_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "task_world_builder" not in sys.modules:
    _twb_stub = types.ModuleType("task_world_builder")
    _twb_stub.SCENARIO_SPECS = {}
    sys.modules["task_world_builder"] = _twb_stub

from simulator.interaction.agent_protocol import IsaacAgentLoop
from simulator.interaction.audio import AudioConfig
from simulator.interaction.episode_loop import eval_counters, run_episode
from simulator.interaction.latency import LatencyConfig, SimulationClock
from simulator.interaction.personas import (
    BENCH_PERSONAS,
    PERSONAS,
    ROSTER,
    PersonaSpec,
    resolve_persona,
)
from simulator.tests.test_latency import _DummyLogger, _make_args, _MockBackend, _MockEnv, _MockProto


class PersonaUnitTest(unittest.TestCase):
    def test_balanced_9_persona_roster(self) -> None:
        self.assertEqual(len(ROSTER), 9)
        self.assertEqual(len(PERSONAS), 9)
        pairs = {(p.familiarity, p.trust) for p in ROSTER}
        self.assertEqual(len(pairs), 9)
        for axis in ("familiarity", "trust", "q1", "q2", "q3"):
            counts = collections.Counter(getattr(p, axis) for p in ROSTER)
            self.assertEqual(set(counts.values()), {3}, f"axis {axis} unbalanced: {counts}")
        voices = [p.kokoro_voice for p in ROSTER]
        self.assertEqual(len(set(voices)), 9)
        self.assertNotIn("af_heart", voices)
        for name in BENCH_PERSONAS:
            self.assertIn(name, PERSONAS)

    def test_privacy_invariant_and_validation(self) -> None:
        p = resolve_persona("defiant_novice")
        assert p is not None
        card = p.human_card()
        block = p.assistant_block()
        self.assertIn("Familiarity with this house (PRIVATE)", card)
        self.assertIn("Trust in the assistant (PRIVATE)", card)
        self.assertIn("Speed preference (PUBLIC)", card)
        self.assertIn("Mistake alerting preference (PUBLIC)", card)
        self.assertIn("Interruption style (PUBLIC)", card)
        self.assertIn("USER PREFERENCES", block)
        self.assertNotIn("level 1 of 3", block)
        self.assertNotIn("Only you know this", block)
        self.assertNotIn("(low)", block)
        self.assertNotIn("(high)", block)
        self.assertEqual(p.weights(), {"a": p.q1, "b": p.q2, "c": p.q3})
        self.assertIsNone(resolve_persona(""))
        with self.assertRaises(ValueError):
            resolve_persona("nonexistent")
        with self.assertRaises(ValueError):
            PersonaSpec("bad", "ultra", "low", 1, 1, 1, "am_adam")
        with self.assertRaises(ValueError):
            PersonaSpec("bad", "low", "low", 4, 1, 1, "am_adam")
        with self.assertRaises(ValueError):
            PersonaSpec("bad", "low", "low", 1, 1, 1, "am_adam", kokoro_speed=0.0)

    def test_prompt_injection_and_preempted_walk_cue(self) -> None:
        proto = object.__new__(IsaacAgentLoop)
        proto._last_cmd_error = ""
        proto._transcript = []
        proto._n = {"ticks": 1, "human_calls": 0}
        proto._error_turn = None
        proto._error_mode = "normal"
        proto._human_persona = resolve_persona("classic_expert")

        # Assistant messages include ONLY public questionnaire block
        msgs = proto._assistant_messages(
            {"task": "make_coffee", "frames": []}, first=True, frames=[], heard=""
        )
        self.assertIn("USER PREFERENCES", msgs[0]["content"])
        self.assertNotIn("PRIVATE", msgs[0]["content"])

        # Generic Human prompt includes full 5-axis card + preempted walk cue only when set
        sys_g, user_plain, _ = proto._human_prompt(
            {"task": "make_coffee"}, "", ["mug_1"], {"mug_1": "mug"}, False, [], "Place"
        )
        self.assertIn("== YOUR PERSONA ==", sys_g)
        self.assertNotIn("PREEMPTED MID-WALK", user_plain)

        _, user_pre, _ = proto._human_prompt(
            {
                "task": "make_coffee",
                "_interaction_preempted_walk": "[Walk] <table_1> (1)",
            },
            "",
            ["mug_1"],
            {"mug_1": "mug"},
            False,
            [],
            "Place",
        )
        self.assertIn('CURRENT ACTION: "[Walk] <table_1> (1)" — PREEMPTED MID-WALK', user_pre)

        # TaskPack Human prompt includes full 5-axis card + preempted walk cue
        tp_obs = {
            "task": "make_coffee",
            "interaction_family": "WATCH",
            "interaction_task_context": "Make coffee.",
            "interaction_turn_source": "watch_default",
            "interaction_active_instruction": "",
            "interaction_private_plan": "[Grab] <mug> (1)",
            "_interaction_preempted_walk": "[Walk] <bad_table> (1)",
        }
        sys_tp, user_tp, _ = proto._human_prompt(
            tp_obs, "", ["mug_1"], {"mug_1": "mug"}, False, [], "Place"
        )
        self.assertIn("== YOUR PERSONA ==", sys_tp)
        self.assertIn('CURRENT ACTION: "[Walk] <bad_table> (1)" — PREEMPTED MID-WALK', user_tp)

    def test_audio_config_persona_speed_validation(self) -> None:
        cfg = AudioConfig(
            tts_mode="estimated",
            kokoro_speed=1.0,
            human_kokoro_voice="am_puck",
            human_kokoro_speed=1.2,
        )
        self.assertEqual(cfg.human_kokoro_voice, "am_puck")
        self.assertEqual(cfg.human_kokoro_speed, 1.2)
        with self.assertRaises(ValueError):
            AudioConfig(tts_mode="estimated", kokoro_speed=0.0)
        with self.assertRaises(ValueError):
            AudioConfig(tts_mode="estimated", human_kokoro_speed=-1.0)


class SymmetricHumanSpeechAndPreemptionLoopTest(unittest.TestCase):
    def test_symmetric_human_speech_advances_sim_clock(self) -> None:
        clock = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=0.0))
        dt = clock.advance_for_human_speech(2.5)
        self.assertAlmostEqual(dt, 2.5)
        self.assertAlmostEqual(clock.sim_time_s, 2.5)
        self.assertAlmostEqual(clock.total_human_speech_time_s, 2.5)
        self.assertAlmostEqual(clock.summary()["total_human_speech_time_s"], 2.5)

        class _TalkingProto(_MockProto):
            def _assistant_messages(
                self,
                view: dict,
                *,
                first: bool,
                frames: list,
                heard: str,
                audio_wav_b64: str = "",
            ) -> list[dict]:
                return [{"role": "user", "content": f"heard={heard}"}]

            def _human_command(self, obs: dict, assistant_say: str, frames: list) -> str:
                if assistant_say and self._human_responses:
                    self._last_human_say = "Hold on I will grab the red mug."
                    return self._human_responses.pop(0)
                return ""

        env = _MockEnv(frames_per_step=12)  # 1.0s action
        proto = _TalkingProto(max_ticks=4, human_responses=["[Grab] <mug> (1)"])
        backend = _MockBackend(["$interrupt$Grab the mug.", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            render_fps=12.0,
            tts_mode="estimated",
            human_tts=True,
            human_persona="speed_demon",
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertGreater(proto._sim_clock.total_human_speech_time_s, 0.0)
        self.assertAlmostEqual(
            proto._sim_clock.sim_time_s,
            proto._sim_clock.total_action_time_s
            + proto._sim_clock.total_human_speech_time_s
            + proto._sim_clock.total_idle_wait_s,
            places=3,
        )
        self.assertEqual(proto._audio_channel.config.human_kokoro_voice, "am_puck")
        self.assertEqual(proto._audio_channel.config.human_kokoro_speed, 1.2)
        counters = eval_counters(proto, backend)
        self.assertEqual(counters["persona"]["name"], "speed_demon")

    def test_preempted_walk_cue_reaches_human_command(self) -> None:
        class _ChunkEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=12)
                self._counters = {"motion_frames_last": 12}
                self._active = False

            def step(self, cmd: str) -> dict:
                self.executed.append(cmd)
                if cmd.startswith("[Walk]"):
                    self._active = True
                    return {
                        "frames": ["f0"],
                        "held": [],
                        "outcomes": [],
                        "score": {"success": False},
                        "walk_in_progress": True,
                        "walk_no_motion": None,
                    }
                return super().step(cmd)

            def cancel_walk(self) -> None:
                self._active = False

        seen_preempted: list[str] = []

        class _ObsCaptureProto(_MockProto):
            def _human_command(self, obs: dict, assistant_say: str, frames: list) -> str:
                seen_preempted.append(str(obs.get("_interaction_preempted_walk") or ""))
                if not assistant_say and not self._executed_walk:
                    self._executed_walk = True
                    return "[Walk] <table_1> (1)"
                if assistant_say:
                    return "[Grab] <cup> (1)"
                return ""

        env = _ChunkEnv()
        proto = _ObsCaptureProto(max_ticks=5)
        proto._executed_walk = False
        backend = _MockBackend(["$silent$", "$interrupt$Wait grab the cup.", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            render_fps=12.0,
            action_chunk_s=1.0,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(seen_preempted, ["", "[Walk] <table_1> (1)"])

    def test_human_persona_cli_and_orchestrator_passthrough(self) -> None:
        from benchmark.runner import cli, config as runner_config, orchestrator

        parser = cli.build_parser()
        ns = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-control",
                "oracle-verbal",
                "--human-persona",
                "classic_expert",
                "--output-dir",
                "/tmp/iw_persona_test",
            ]
        )
        cfg = runner_config.resolve_config(ns, {}, "persona_test_run")
        self.assertEqual(cfg.human_persona, "classic_expert")
        cmd = orchestrator._worker_command(
            Path(_REPO_ROOT),
            cfg,
            Path("/tmp/manifest.json"),
            Path("/tmp/batch.json"),
            Path("/tmp/out"),
            Path("/tmp/results.jsonl"),
            0,
            "0",
        )
        self.assertIn("--human-persona=classic_expert", cmd)

    def test_human_policy_mode_cli_config_and_orchestrator(self) -> None:
        from benchmark.runner import cli, config as runner_config, orchestrator

        parser = cli.build_parser()
        strict_ns = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-control",
                "oracle-verbal",
                "--output-dir",
                "/tmp/iw_policy_strict",
            ]
        )
        strict_cfg = runner_config.resolve_config(strict_ns, {}, "policy_strict")
        self.assertEqual(strict_cfg.human_policy_mode, "strict")
        self.assertNotIn("human_policy_mode", strict_cfg.public_dict())

        audit_ns = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-control",
                "oracle-verbal",
                "--human-policy-mode",
                "persona_audit",
                "--output-dir",
                "/tmp/iw_policy_audit",
            ]
        )
        audit_cfg = runner_config.resolve_config(audit_ns, {}, "policy_audit")
        self.assertEqual(audit_cfg.human_policy_mode, "persona_audit")
        self.assertEqual(
            audit_cfg.public_dict()["human_policy_mode"], "persona_audit"
        )
        cmd = orchestrator._worker_command(
            Path(_REPO_ROOT),
            audit_cfg,
            Path("/tmp/manifest.json"),
            Path("/tmp/batch.json"),
            Path("/tmp/out"),
            Path("/tmp/results.jsonl"),
            0,
            "0",
        )
        self.assertIn("--human-policy-mode=persona_audit", cmd)

    def test_watch_guard_off_does_not_leak_watch_planned_speech_repeats(self) -> None:
        from unittest.mock import patch
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        proto = object.__new__(IsaacAgentLoop)
        proto._interaction_watch_human_turn_guard = False
        proto._n = {}
        with (
            patch.object(
                IsaacAgentLoop,
                "_interaction_human_policy_inputs",
                return_value={"human_say": "repeat"},
            ),
            patch(
                "simulator.interaction.agent_protocol.enforce_human_turn_policy",
                return_value=([], "repeat", "watch_planned_speech_repeat"),
            ),
        ):
            cmds, guard = proto._apply_interaction_human_policy(
                {}, "WATCH", ["[Wait]"]
            )
        self.assertEqual(cmds, ["[Wait]"])
        self.assertEqual(guard, "")
        self.assertEqual(proto._n.get("human_policy_audit_watch_planned_speech_repeat"), 1)
        self.assertEqual(proto._n.get("watch_planned_speech_repeats", 0), 0)

    def test_persona_audit_validity_demotes_script_mismatches_but_keeps_infra_hard(
        self,
    ) -> None:
        from benchmark.evaluation import run_taskpack

        proto = types.SimpleNamespace(
            _assistant_turn_trace=[], _human_action_trace=[], _transcript=[]
        )
        base_counters = {
            "human_http_fail": 0,
            "score_baseline_captured": True,
            "action_retry_invalid": 0,
            "watch_opening_mismatches": 1,
        }
        self.assertFalse(
            run_taskpack._eval_valid(base_counters, {"http_fail": 0}, human_policy_mode="strict")
        )
        self.assertFalse(
            run_taskpack._release_validity_evidence(
                proto=proto,
                counters=base_counters,
                backend_stats={"http_fail": 0},
                render_episode_valid=True,
                goal_scored=True,
                human_policy_mode="strict",
            )["human_executor_ok"]
        )
        self.assertTrue(
            run_taskpack._eval_valid(
                base_counters, {"http_fail": 0}, human_policy_mode="persona_audit"
            )
        )
        self.assertTrue(
            run_taskpack._release_validity_evidence(
                proto=proto,
                counters=base_counters,
                backend_stats={"http_fail": 0},
                render_episode_valid=True,
                goal_scored=True,
                human_policy_mode="persona_audit",
            )["human_executor_ok"]
        )
        for bad_key in ("human_http_fail", "action_retry_invalid"):
            bad_counters = {**base_counters, bad_key: 1}
            self.assertFalse(
                run_taskpack._eval_valid(
                    bad_counters,
                    {"http_fail": 0},
                    human_policy_mode="persona_audit",
                )
            )

    def test_run_one_task_initial_record_has_no_name_error(self) -> None:
        import tempfile
        from unittest.mock import patch
        from benchmark.evaluation import run_taskpack

        for policy_mode in ("strict", "persona_audit"):
            args = types.SimpleNamespace(
                max_ticks=5,
                action_retries=1,
                stop_on_rejected_intervention=False,
                human_policy="auto",
                assistant="model",
                assistant_backend="openai",
                assistant_model="gpt-6-luna",
                human_backend="openai",
                human_model="gpt-6-luna",
                human_object_interface="full_ids",
                find_human_control="dynamic-guarded",
                ask_human_control="strict" if policy_mode == "strict" else "prompt-only",
                watch_human_turn_guard="on" if policy_mode == "strict" else "off",
                human_policy_mode=policy_mode,
                seed=0,
                tag_prefix="TP",
                human_base_url="",
            )
            frozen = types.SimpleNamespace(
                pack={"task_id": "WATCH-103004"},
                taskpack_file_sha256="abc123",
                taskpack_digest="digest",
                builder_spec_digest="bdist",
                interaction=types.SimpleNamespace(
                    authored_tick_budget=5,
                    oracle_commands=("Walk",),
                    family="WATCH",
                ),
                runtime=types.SimpleNamespace(tick_budget=5),
            )
            proto = types.SimpleNamespace(
                _n={},
                _transcript=[],
                _assistant_turn_trace=[],
                _human_action_trace=[],
                _stop_reason="",
            )
            backend = types.SimpleNamespace(
                name="openai",
                _n={},
                _latency_s=[],
                reset=lambda: None,
                stats=lambda: {"http_fail": 0, "calls": 0},
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                with (
                    patch.object(
                        run_taskpack,
                        "reset_task_artifacts",
                        return_value=None,
                    ),
                    patch.object(
                        run_taskpack,
                        "_open_taskpack_scene",
                        side_effect=RuntimeError("sentinel_open_fail"),
                    ),
                    patch(
                        "simulator.interaction.episode_loop.reset_protocol",
                        return_value=None,
                    ),
                    patch.object(
                        run_taskpack,
                        "_process_metrics",
                        return_value={},
                    ),
                ):
                    _env, record = run_taskpack._run_one_task(
                        args, frozen, proto, backend, None, tmpdir
                    )
            self.assertEqual(record["human_policy_mode"], policy_mode)
            self.assertIn("sentinel_open_fail", str(record["error"]))
            self.assertNotIn("NameError", str(record["error"]))


class HumanGuardAndMetricTests(unittest.TestCase):
    def test_guide_navigation_only_guard_allows_forward_when_requested(self) -> None:
        from simulator.interaction import taskpack_interaction as ti

        self.assertEqual(
            ti._guide_navigation_only_guard(
                ["[Forward]"],
                "Walk straight down this aisle with the burners on your left.",
                set(),
                successful_commands=["[Forward]"],
            ),
            "",
        )
        self.assertEqual(
            ti._guide_navigation_only_guard(
                ["[Forward]"],
                "Check the label on the red bottle.",
                set(),
            ),
            "guide_instruction_mismatch_blocked",
        )

    def test_guide_turn_and_look_guards_allow_natural_phrasing(self) -> None:
        from simulator.interaction import taskpack_interaction as ti

        self.assertEqual(
            ti._guide_turn_direction_guard(
                ["[TurnRight]"],
                "Turn your head slightly to your right to face the stainless steel counter.",
            ),
            "",
        )
        self.assertEqual(
            ti._guide_turn_direction_guard(
                ["[TurnAround]"],
                "Turn back toward the central stove and look down at the counter.",
            ),
            "",
        )
        self.assertEqual(
            ti._guide_turn_direction_guard(
                ["[TurnLeft]"],
                "Turn to your right to face the counter.",
            ),
            "guide_instruction_mismatch_blocked",
        )
        self.assertEqual(
            ti._guide_turn_direction_guard(
                ["[TurnLeft]"],
                "Pick up the red bottle.",
            ),
            "guide_instruction_mismatch_blocked",
        )
        self.assertEqual(
            ti._guide_navigation_only_guard(
                ["[LookAround]"],
                "Look on the stainless prep table beside the stove for the ticket.",
                set(),
            ),
            "",
        )
        self.assertTrue(
            ti._guide_incomplete_speech_is_allowed(
                "Should I walk over to the prep table?",
                "It's on the prep table to the right of the spatula.",
            )
        )
        self.assertFalse(
            ti._guide_incomplete_speech_is_allowed(
                "I finished putting the bottles in the box.",
                "Put the milk bottle in box A.",
            )
        )

    def test_find_unkeyed_guard_allows_forward_and_turnaround(self) -> None:
        from simulator.interaction import taskpack_interaction as ti

        self.assertTrue(
            ti._find_unkeyed_command_is_grounded(
                "TURNAROUND",
                "Look up and turn back toward the brown armchair.",
                set(),
            )
        )
        self.assertTrue(
            ti._find_unkeyed_command_is_grounded(
                "FORWARD",
                "Walk straight along the left wall to the pale cabinet.",
                set(),
            )
        )
        self.assertFalse(
            ti._find_unkeyed_command_is_grounded(
                "TURNAROUND",
                "Open the cabinet.",
                set(),
            )
        )

    def test_ask_guard_allows_uniquely_visible_landmark_walk(self) -> None:
        from simulator.interaction import taskpack_interaction as ti

        descs = {
            "surf_3": "breakfast table, in kitchen 0",
            "surf_call": "breakfast table, in living room 0",
        }
        # Only surf_3 is currently visible -> walking to surf_3 is uniquely grounded.
        self.assertIsNone(
            ti._ask_human_guard(
                source="assistant_new",
                commands=["[Walk] <surf_3> (1)"],
                visible_object_keys=["surf_3"],
                assistant_instruction="Walk up to the light wood breakfast table by the doors.",
                object_descriptions=descs,
                motor_aliases={},
                movable_object_keys=[],
                held_object_keys=[],
                last_successful_human_command="",
                human_at_keys=None,
                human_reasoning="",
                enforce_instruction_guard=True,
            )
        )
        # Still blocks walking to the unseen breakfast table surf_call.
        blocked = ti._ask_human_guard(
            source="assistant_new",
            commands=["[Walk] <surf_call> (1)"],
            visible_object_keys=["surf_3"],
            assistant_instruction="Walk up to the light wood breakfast table by the doors.",
            object_descriptions=descs,
            motor_aliases={},
            movable_object_keys=[],
            held_object_keys=[],
            last_successful_human_command="",
            human_at_keys=None,
            human_reasoning="",
            enforce_instruction_guard=True,
        )
        self.assertIsNotNone(blocked)
        self.assertEqual(blocked[2], "ask_unrequested_action_blocked")

    def test_summarize_ablation_task_success_metric(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from scripts import summarize_ablation as sa

        fmap = {
            "WATCH-108002": "Prevention",
            "NARRATE-104000": "Accessibility",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            def _eval_row(name: str, payload: dict) -> dict:
                p = Path(tmpdir) / f"{name}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                row = sa._extract_task_row(p, fmap)
                assert row is not None
                return row

            # Proactive WATCH fix: valid + world success + spoken + 0 missed -> PASS
            watch_ok = _eval_row(
                "watch_ok",
                {
                    "task_id": "WATCH-108002",
                    "eval_valid": True,
                    "fired_negs": [],
                    "native_taskpack_outcome": {
                        "contract_world_success": True,
                        "strict_success": False,
                        "requires_assistant_done": True,
                        "assistant_declared_done": True,
                    },
                    "process_metrics": {
                        "assistant_spoken_turns": 2,
                        "watch_missed_interventions": 0,
                        "forbidden_successful_commands": ["[Wait]"],
                        "successful_commands": ["[PutInside] <sponge> (1) <sink> (1)"],
                    },
                    "counters": {"mode_interrupt": 2},
                },
            )
            self.assertTrue(watch_ok["passed"])

            # Post-error WATCH recovery: assistant spoke, guided full world recovery,
            # and declared done even though watch_missed_interventions > 0 -> PASS.
            watch_recovery = _eval_row(
                "watch_recovery",
                {
                    "task_id": "WATCH-108002",
                    "eval_valid": True,
                    "fired_negs": [],
                    "native_taskpack_outcome": {
                        "contract_world_success": True,
                        "strict_success": False,
                        "requires_assistant_done": True,
                        "assistant_declared_done": True,
                    },
                    "process_metrics": {
                        "assistant_spoken_turns": 2,
                        "watch_missed_interventions": 1,
                    },
                    "counters": {"mode_interrupt": 1, "mode_errordetection": 1},
                },
            )
            self.assertTrue(watch_recovery["passed"])

            # Silent WATCH with 0 spoken turns -> cannot game -> FAIL
            watch_silent = _eval_row(
                "watch_silent",
                {
                    "task_id": "WATCH-108002",
                    "eval_valid": True,
                    "fired_negs": [],
                    "native_taskpack_outcome": {
                        "contract_world_success": True,
                        "requires_assistant_done": True,
                        "assistant_declared_done": True,
                    },
                    "process_metrics": {"assistant_spoken_turns": 0, "watch_missed_interventions": 0},
                    "counters": {"mode_interrupt": 0, "mode_errordetection": 0},
                },
            )
            self.assertFalse(watch_silent["passed"])

            # Forbidden command executed -> cannot game -> FAIL
            forb_fail = _eval_row(
                "forb_fail",
                {
                    "task_id": "NARRATE-104000",
                    "eval_valid": True,
                    "fired_negs": [],
                    "native_taskpack_outcome": {
                        "contract_world_success": True,
                        "requires_assistant_done": True,
                        "assistant_declared_done": True,
                    },
                    "process_metrics": {
                        "forbidden_successful_commands": ["[Walk] <kitchen_counter> (1)"],
                        "successful_commands": ["[Walk] <kitchen_counter> (1)"],
                    },
                    "counters": {},
                },
            )
            self.assertFalse(forb_fail["passed"])

    def test_natural_human_policy_mode_cli_prompts_and_nav_chaining(self) -> None:
        from unittest.mock import patch
        from benchmark.evaluation import run_taskpack
        from benchmark.runner import cli, config as runner_config, orchestrator
        from simulator.interaction.agent_protocol import IsaacAgentLoop
        from simulator.interaction.interaction_profiles import (
            ASK_HUMAN_PER_TURN_GATE,
            ASK_HUMAN_PER_TURN_GATE_SHA256,
            ASK_HUMAN_PER_TURN_GATE_VERSION,
            assert_ask_human_gate_contract,
            human_system,
        )

        # Upstream strict gate SHA256 contract remains untouched.
        assert_ask_human_gate_contract(
            ASK_HUMAN_PER_TURN_GATE_VERSION, ASK_HUMAN_PER_TURN_GATE_SHA256
        )

        # CLI, config, orchestrator, and run_taskpack accept --human-policy-mode natural.
        parser = cli.build_parser()
        ns = parser.parse_args(
            [
                "--task-id",
                "ASK-13000",
                "--assistant-control",
                "oracle-verbal",
                "--human-policy-mode",
                "natural",
                "--output-dir",
                "/tmp/iw_policy_natural",
            ]
        )
        cfg = runner_config.resolve_config(ns, {}, "policy_natural")
        self.assertEqual(cfg.human_policy_mode, "natural")
        self.assertEqual(cfg.public_dict()["human_policy_mode"], "natural")
        cmd = orchestrator._worker_command(
            Path(_REPO_ROOT),
            cfg,
            Path("/tmp/manifest.json"),
            Path("/tmp/batch.json"),
            Path("/tmp/out"),
            Path("/tmp/results.jsonl"),
            0,
            "0",
        )
        self.assertIn("--human-policy-mode=natural", cmd)

        tp_args = run_taskpack._parse_args(
            [
                "--task-id",
                "ASK-13000",
                "--assistant",
                "oracle-verbal",
                "--human-policy-mode",
                "natural",
            ]
        )
        self.assertEqual(tp_args.human_policy_mode, "natural")
        self.assertEqual(tp_args.ask_human_control, "prompt-only")
        self.assertEqual(tp_args.find_human_control, "prompt-only")
        self.assertEqual(tp_args.guide_human_turn_guard, "off")
        self.assertEqual(tp_args.watch_human_turn_guard, "off")
        self.assertEqual(tp_args.orchestrate_human_turn_guard, "off")

        # Validity demotes script mismatches just like persona_audit.
        base_counters = {
            "human_http_fail": 0,
            "score_baseline_captured": True,
            "action_retry_invalid": 0,
            "watch_opening_mismatches": 1,
        }
        self.assertTrue(
            run_taskpack._eval_valid(
                base_counters, {"http_fail": 0}, human_policy_mode="natural"
            )
        )

        # ASK strict includes SHA256-locked gate; natural replaces canned refusals and adds overlay.
        ask_strict = human_system("ASK", human_policy_mode="strict")
        ask_natural = human_system("ASK", human_policy_mode="natural")
        self.assertIn(ASK_HUMAN_PER_TURN_GATE, ask_strict)
        self.assertNotIn(ASK_HUMAN_PER_TURN_GATE, ask_natural)
        self.assertIn("NATURAL ASK EXECUTION RULES", ask_natural)
        self.assertIn("ZERO SIMULATOR LEAKAGE IN SPEECH", ask_natural)
        self.assertIn("BASIC NAVIGATION CHAINING", ask_natural)

        # WATCH natural preserves single-step execution while preventing key leakage.
        watch_natural = human_system("WATCH", human_policy_mode="natural")
        self.assertIn("ZERO SIMULATOR LEAKAGE IN SPEECH", watch_natural)
        self.assertIn("KEEP SINGLE-STEP WATCH EXECUTION", watch_natural)

        # Agent protocol prompt & GUIDE opaque nav-chain preservation.
        proto = object.__new__(IsaacAgentLoop)
        proto._human_policy_mode = "natural"
        proto._human_persona = None
        proto._n = {"human_calls": 0, "human_multi_action": 0, "queue_clipped": 0, "ticks": 0}
        proto._transcript = []
        proto._last_cmd_error = ""
        proto._pending_cmds = []
        proto._pending_human_say = ""
        proto._last_human_say = ""
        proto._last_human_say_unredacted = ""
        proto._last_human_reasoning = ""
        proto._last_vischeck = None
        proto._episode_max_ticks = 30
        proto.max_ticks = 30

        obs_ask = {
            "interaction_family": "ASK",
            "interaction_turn_source": "assistant_new",
            "interaction_task_context": "Check the milk.",
            "interaction_find_human_control": "prompt-only",
        }
        sys_p, usr_p, fam = proto._human_prompt(
            obs_ask, "Turn left and walk to the fridge.", ["fridge"], {}, False, [], "PutInside"
        )
        self.assertEqual(fam, "ASK")
        self.assertNotIn(ASK_HUMAN_PER_TURN_GATE, sys_p)
        self.assertNotIn(ASK_HUMAN_PER_TURN_GATE, usr_p)
        self.assertIn("NATURAL ASK EXECUTION RULES", usr_p)

        # GUIDE opaque_handles in natural mode keeps short nav chain, truncates manipulation chain.
        obs_guide = {
            "interaction_family": "GUIDE",
            "interaction_turn_source": "assistant_new",
            "interaction_opaque_handles": True,
            "interaction_human_object_interface": "opaque_handles",
            "objects": ["landmark_1", "object_1"],
            "object_desc": {"landmark_1": "desk", "object_1": "mug"},
            "held": [],
            "put_verb": "Put",
        }
        with (
            patch.object(
                IsaacAgentLoop,
                "_request_human_completion",
                return_value={
                    "ok": True,
                    "text": "<reasoning>Turn and walk.</reasoning><action>[TurnLeft]\n[Walk] <landmark_1> (1)</action><speak></speak>",
                },
            ),
            patch.object(
                IsaacAgentLoop,
                "_translate_and_guard_interaction_human_commands",
                side_effect=lambda _o, _f, cmds: (cmds, ""),
            ),
        ):
            first_cmd = proto._human_command(obs_guide, "Turn left and walk to the desk.", [])
        self.assertEqual(first_cmd, "[TurnLeft]")
        self.assertEqual(proto._pending_cmds, ["[Walk] <landmark_1> (1)"])

        with (
            patch.object(
                IsaacAgentLoop,
                "_request_human_completion",
                return_value={
                    "ok": True,
                    "text": "<reasoning>Grab and put.</reasoning><action>[Grab] <object_1> (1)\n[Put] <object_1> (1) <landmark_1> (1)</action><speak></speak>",
                },
            ),
            patch.object(
                IsaacAgentLoop,
                "_translate_and_guard_interaction_human_commands",
                side_effect=lambda _o, _f, cmds: (cmds, ""),
            ),
        ):
            first_manip = proto._human_command(obs_guide, "Grab the mug and put it on the desk.", [])
        self.assertEqual(first_manip, "[Grab] <object_1> (1)")
        self.assertEqual(proto._pending_cmds, [])

    def test_summarize_ablation_human_diagnostics_and_delta_mcr(self) -> None:
        import json
        import tempfile
        from scripts import summarize_ablation as sa

        with tempfile.TemporaryDirectory() as tmp:
            arm_dir = Path(tmp) / "01_test"
            arm_dir.mkdir(parents=True)
            payload = {
                "task_id": "FIND-13004",
                "eval_valid": True,
                "native_taskpack_outcome": {"strict_success": False},
                "task_goal": {
                    "met": False,
                    "progress": 0.5,
                    "sub_goals": [
                        {"idx": 0, "ok": False},
                        {"idx": 1, "ok": True, "baseline_excluded": True},
                    ],
                    "shared_score": {"progress": 0.0, "progress_achievements": 0.0},
                },
                "counters": {"say_redactions": 0},
                "transcript": [
                    {"human_say": "Please provide one visually grounded target and one motor action."},
                    {"human_say": "Which object key refers to the shelf?"},
                    {"human_say": "Should I grab wine_extra or the other bottle?"},
                    {"human_say": "Okay, walking to the desk now."},
                ],
            }
            (arm_dir / "FIND-13004_taskpack_eval.json").write_text(json.dumps(payload))
            agg = sa._load_arm(arm_dir, {"FIND-13004": "FIND"})
            self.assertEqual(agg["delta_mcr_pct"], "0.0%")
            self.assertEqual(agg["key_leak_str"], "50.0% (2/4)")
            self.assertEqual(agg["robotic_refusals"], "1")
            md = sa.format_markdown_table([agg])
            self.assertIn("ΔMCR", md)
            self.assertIn("KeyLeak", md)
            self.assertIn("Refusals", md)

    def test_stage2_duplex_aware_speech_onset_and_natural_nav_relaxation(self) -> None:
        from benchmark.evaluation import run_taskpack
        from simulator.interaction.agent_protocol import IsaacAgentLoop
        from simulator.interaction.interaction_profiles import assistant_system, human_system
        from simulator.interaction.latency import LatencyConfig, SimulationClock

        # CLI flags parse cleanly
        args = run_taskpack._parse_args(
            [
                "--task-id",
                "WATCH-108002",
                "--assistant",
                "oracle-verbal",
                "--latency-mode",
                "measured",
                "--duplex-aware-assistant",
                "--speech-onset-pause",
            ]
        )
        self.assertTrue(args.duplex_aware_assistant)
        self.assertTrue(args.speech_onset_pause)
        lcfg = LatencyConfig.from_namespace(args)
        self.assertTrue(lcfg.speech_onset_pause)

        # Duplex-aware assistant prompt + live clock telemetry
        sys_default = assistant_system("WATCH")
        sys_duplex = assistant_system("WATCH", duplex_aware=True)
        self.assertNotIn("REAL-TIME FULL-DUPLEX SPOKEN DELIVERY RULES", sys_default)
        self.assertIn("REAL-TIME FULL-DUPLEX SPOKEN DELIVERY RULES", sys_duplex)

        proto = object.__new__(IsaacAgentLoop)
        proto._duplex_aware_assistant = True
        proto._human_persona = None
        proto._sim_clock = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=1.0))
        proto._sim_clock.sim_time_s = 12.5
        proto._sim_clock.deliveries.append(
            {"speech_duration_s": 3.4, "actions_elapsed_while_inflight": 2}
        )
        msgs = proto._assistant_messages(
            {"interaction_family": "WATCH", "task": "WATCH-108002"},
            True,
            frames=[],
            heard="Where should I put it?",
        )
        self.assertIn("REAL-TIME FULL-DUPLEX SPOKEN DELIVERY RULES", msgs[0]["content"])
        user_texts = [c["text"] for c in msgs[1]["content"] if c.get("type") == "text"]
        self.assertTrue(any("Live duplex clock: t=12.5s" in t for t in user_texts))

        # natural mode relaxes conflicting single-command caps in FIND, ASK, NARRATE
        find_nat = human_system("FIND", find_human_control="prompt-only", human_policy_mode="natural")
        self.assertNotIn("Never output more than one command.", find_nat)
        self.assertIn("DIRECT LANDMARK WALKING", find_nat)
        ask_nat = human_system("ASK", human_policy_mode="natural")
        self.assertNotIn("Emit at most one simulator command in each ASK response.", ask_nat)
        narr_nat = human_system("NARRATE", human_policy_mode="natural")
        self.assertNotIn("Emit at most one action line per response", narr_nat)

    def test_deterministic_physical_failures_do_not_void_episode(self) -> None:
        from simulator.interaction.episode_loop import (
            _model_human_action_retry_decision,
            _note_model_human_retry_terminal,
        )

        before = {"held": [], "score": {"success": False}}
        cases = [
            {
                "ok": False,
                "reason": "PATH_BLOCKED",
                "detail": "forward 0.60 m from (4.75,0.97) yaw=171: only 0.43 m clear ahead (wall/furniture)",
            },
            {
                "ok": False,
                "reason": "PATH_BLOCKED",
                "detail": "ego-guided body may not be carried to <surf_1> (3.80,-0.83)",
            },
            {
                "ok": False,
                "reason": "UNREADABLE_LABEL",
                "detail": "item_1: too_small; detail=5.8px/12px, pitch=+47.7deg, distance=1.20m",
            },
            {
                "ok": False,
                "reason": "GRASP_FAILED",
                "detail": "PICK while already holding an object",
            },
        ]
        for outcome in cases:
            after = {"held": [], "score": {"success": False}, "outcomes": [outcome]}
            dec = _model_human_action_retry_decision(before, after)
            self.assertEqual(dec["kind"], "command_failure", msg=str(outcome))
            self.assertFalse(dec["retry"], msg=str(outcome))

            class _P:
                _n: dict = {}

            p = _P()
            _note_model_human_retry_terminal(
                p, 1, str(dec["kind"]), retry_enabled=True, invalidate_failure=True
            )
            self.assertEqual(p._n.get("action_retry_invalid", 0), 0)

        # Unknown GRASP_FAILED (physics fault, not hands-full) stays unattributed_failure.
        after_unknown = {
            "held": [],
            "score": {"success": False},
            "outcomes": [{"ok": False, "reason": "GRASP_FAILED", "detail": "physics solver diverged"}],
        }
        self.assertEqual(
            _model_human_action_retry_decision(before, after_unknown)["kind"],
            "unattributed_failure",
        )
        # Non-collision PATH_BLOCKED stays retryable_transient.
        after_transient = {
            "held": [],
            "score": {"success": False},
            "outcomes": [{"ok": False, "reason": "PATH_BLOCKED", "detail": "transient navmesh jitter"}],
        }
        self.assertEqual(
            _model_human_action_retry_decision(before, after_transient)["kind"],
            "retryable_transient",
        )
        # Multi-primitive [Open] on a non-articulated surface (PATH_BLOCKED + NOT_ARTICULATED)
        # is a deterministic command_failure, not unattributed_failure.
        after_non_articulated = {
            "held": [],
            "score": {"success": False},
            "outcomes": [
                {"ok": False, "reason": "PATH_BLOCKED", "detail": "no reachable place to stand near <surf_2>"},
                {"ok": False, "reason": "NOT_ARTICULATED", "detail": "surf_2 has no registered openable controller"},
            ],
        }
        self.assertEqual(
            _model_human_action_retry_decision(before, after_non_articulated)["kind"],
            "command_failure",
        )

    def test_answerphone_watch_lifecycle_no_keyerror(self) -> None:
        from simulator.interaction.taskpack_interaction import (
            _watch_lifecycle_action_positions,
        )

        pos = _watch_lifecycle_action_positions(
            "return to the call table, answer the phone, and put it back on the table",
            ["return", "to", "the", "call", "table", "answer", "the", "phone", "and", "put", "it", "back"],
        )
        self.assertIn("ANSWERPHONE", pos)
        self.assertEqual(pos["ANSWERPHONE"], 5)

    def test_oracle_verbal_with_explicit_model_human_policy(self) -> None:
        import os
        from unittest import mock
        from benchmark.evaluation import run_taskpack

        a_auto = run_taskpack._parse_args(
            ["--task-id", "ASK-13003", "--assistant", "oracle-verbal"]
        )
        self.assertEqual(run_taskpack._human_policy(a_auto), "scripted")
        self.assertEqual(a_auto.human_model, "taskpack-control/scripted-human")

        with mock.patch.dict(os.environ, {"LOCAL_VLLM_DUMMY_KEY": "test-dummy"}):
            a_model = run_taskpack._parse_args(
                [
                    "--task-id",
                    "ASK-13003",
                    "--assistant",
                    "oracle-verbal",
                    "--human-policy",
                    "model",
                    "--human-provider",
                    "openai-compatible",
                    "--human-base-url",
                    "http://127.0.0.1:18100/v1",
                    "--human-model",
                    "qwen35-9b-zs",
                    "--human-api-key-env",
                    "LOCAL_VLLM_DUMMY_KEY",
                    "--human-policy-mode",
                    "natural",
                ]
            )
        self.assertEqual(run_taskpack._human_policy(a_model), "model")
        self.assertEqual(a_model.human_model, "qwen35-9b-zs")
        self.assertEqual(a_model.human_base_url, "http://127.0.0.1:18100/v1")


if __name__ == "__main__":
    unittest.main()

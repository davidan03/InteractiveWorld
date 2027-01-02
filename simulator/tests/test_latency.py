# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit and integration tests for real-time simulation clock and latency."""

from __future__ import annotations

import argparse
import sys
import time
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

from simulator.interaction.episode_loop import eval_counters, run_episode
from simulator.interaction.latency import (
    InFlightResponse,
    LatencyConfig,
    piecewise_latency_score,
    SimulationClock,
)


class _DummyLogger:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def set_tick(self, tick: int) -> None:
        self.events.append(("set_tick", {"tick": tick}))

    def set_frame(self, frame: int) -> None:
        self.events.append(("set_frame", {"frame": frame}))

    def marker(self, kind: str, **kwargs) -> None:
        self.events.append(("marker", {"kind": kind, **kwargs}))

    def silence(self, speaker: str, **kwargs) -> None:
        self.events.append(("silence", {"speaker": speaker, **kwargs}))

    def utterance(self, speaker: str, text: str, **kwargs) -> None:
        self.events.append(("utterance", {"speaker": speaker, "text": text, **kwargs}))

    def command(self, speaker: str, raw: str, cmd: str, **kwargs) -> None:
        self.events.append(("command", {"speaker": speaker, "cmd": cmd, **kwargs}))

    def advance_frames(self, count: int) -> None:
        self.events.append(("advance_frames", {"count": count}))


class _DummyFrameBuffer:
    def __init__(self) -> None:
        self.per_interval = 4
        self.intervals: list[list] = []

    def add_interval(self, frames: list, segs: list | None = None) -> None:
        self.intervals.append(list(frames))

    def select(self, n: int | None = None) -> list:
        out: list = []
        for iv in self.intervals:
            out.extend(iv)
        return out[-n:] if n else out

    def recent_intervals(self, count: int = 1) -> list:
        out: list = []
        for iv in self.intervals[-count:]:
            out.extend(iv)
        return out


class _DummyLedger:
    def deliver(self, frames: list) -> list:
        return [f"f{i}" for i in range(len(frames))]

    def answers_seen(self) -> list:
        return []

    def note(self, fb, label: str, obs: dict) -> None:
        return None


class _MockBackend:
    def __init__(self, responses: list[str], sleep_s: float = 0.0) -> None:
        self._responses = list(responses)
        self._sleep_s = sleep_s
        self.calls: int = 0

    def generate(self, msgs: list[dict]) -> str:
        self.calls += 1
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        if self._responses:
            return self._responses.pop(0)
        return "$done$"

    def stats(self) -> dict:
        return {"http_fail": 0, "calls": self.calls}


class _MockEnv:
    def __init__(self, frames_per_step: int = 24) -> None:
        self.frames_per_step = frames_per_step
        self.executed: list[str] = []

    def step(self, cmd: str) -> dict:
        self.executed.append(cmd)
        return {
            "frames": [f"frame_{len(self.executed)}_{i}" for i in range(self.frames_per_step)],
            "held": [],
            "outcomes": [{"command": cmd, "ok": True}],
            "score": {"success": False, "n_done": len(self.executed), "n_total": 3},
        }


class _MockProto:
    def __init__(
        self,
        *,
        max_ticks: int = 10,
        initial_pending_cmds: list[str] | None = None,
        human_responses: list[str] | None = None,
    ) -> None:
        self.max_ticks = max_ticks
        self.per_interval = 4
        self.max_frames = 256
        self._pending_cmds: list[str] = list(initial_pending_cmds or [])
        self._human_responses: list[str] = list(human_responses or [])
        self._carry_say: list[str] = []
        self._transcript: list[dict] = []
        self._assistant_turn_trace: list[dict] = []
        self._human_action_trace: list[dict] = []
        self._last_human_say = ""
        self._last_assistant_mode = "silence"
        self._last_assistant_raw = ""
        self._last_human_scripted = False
        self._last_cmd_error = ""
        self._last_successful_human_command = ""
        self._last_vischeck = None
        self._stop_reason = "max_ticks"
        self._episode_max_ticks = max_ticks
        self._n: dict[str, int] = {
            "ticks": 0,
            "env_steps": 0,
            "human_calls": 0,
            "queue_played": 0,
            "queue_interrupted": 0,
            "idle_textonly_turns": 0,
            "human_none": 0,
            "bad_command": 0,
            "step_refused": 0,
            "human_http_fail": 0,
            "human_not_ok": 0,
        }
        self._t: dict[str, float] = {}
        self._tk: dict[str, list[float]] = {
            "t_gen_s": [],
            "t_human_s": [],
            "t_step_s": [],
        }

    def _tadd(self, key: str, t0: float) -> float:
        dt = time.perf_counter() - t0
        self._t[key] = self._t.get(key, 0.0) + dt
        return dt

    def _obs_frames(self, obs: dict) -> list:
        return list(obs.get("frames") or [])

    def _vis_absorb(self, obs: dict) -> None:
        return None

    def _prologue_cmds(self, goal: list) -> list[str]:
        return []

    def _pick_error_turn(self, max_ticks: int) -> None:
        return None

    def repair_provenance(self, cmd: str) -> dict:
        return {
            "strict_parse": True,
            "repaired": False,
            "repaired_from": "",
            "repair_kind": "",
            "repair_note": "",
            "rule": "",
        }

    def _assistant_messages(
        self, view: dict, *, first: bool, frames: list, heard: str
    ) -> list[dict]:
        return [{"role": "user", "content": f"heard={heard}, frames={len(frames)}"}]

    def _parse_assistant(self, raw: str) -> dict:
        text = (raw or "").strip()
        if text == "$done$":
            return {"mode": "done", "say": "", "done": True}
        if text == "$silent$" or not text:
            return {"mode": "silence", "say": "", "done": False}
        if text.startswith("$error$"):
            return {"mode": "error", "say": text[len("$error$") :].strip(), "done": False}
        if text.startswith("$interrupt$"):
            return {
                "mode": "interrupt",
                "say": text[len("$interrupt$") :].strip(),
                "done": False,
            }
        return {"mode": "interrupt", "say": text, "done": False}

    def _repair_one_arg_put(self, cmd: str, held: list) -> str:
        return cmd

    def _merge_carried_say(self, say: str) -> str:
        parts = [*self._carry_say, say]
        self._carry_say = []
        return " ".join(p for p in parts if p).strip()

    def _human_command(self, obs: dict, assistant_say: str, frames: list) -> str:
        if not assistant_say:
            return ""
        if self._human_responses:
            return self._human_responses.pop(0)
        return "[Grab] <cup> (1)"


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        arm="eval",
        assistant_frame_cap=32,
        human_frame_cap=32,
        human_frame_policy="recent",
        frame_budget=24,
        per_interval=4,
        latency_mode="off",
        fixed_latency_s=2.0,
        latency_scale=1.0,
        min_latency_s=0.0,
        max_latency_s=0.0,
        render_fps=12.0,
        min_action_duration_s=0.5,
        max_sim_time_s=0.0,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class LatencyUnitTest(unittest.TestCase):
    def test_piecewise_latency_score(self) -> None:
        self.assertEqual(piecewise_latency_score(0.0, 1.0, 5.0), 100.0)
        self.assertEqual(piecewise_latency_score(1.0, 1.0, 5.0), 100.0)
        self.assertAlmostEqual(piecewise_latency_score(3.0, 1.0, 5.0), 50.0)
        self.assertEqual(piecewise_latency_score(5.0, 1.0, 5.0), 0.0)
        self.assertEqual(piecewise_latency_score(9.5, 1.0, 5.0), 0.0)

    def test_config_validation(self) -> None:
        cfg = LatencyConfig.from_namespace(_make_args(latency_mode="fixed", fixed_latency_s=3.5))
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.fixed_delay_s, 3.5)
        with self.assertRaises(ValueError):
            LatencyConfig(mode="bogus")
        with self.assertRaises(ValueError):
            LatencyConfig(mode="fixed", fixed_delay_s=-1.0)
        with self.assertRaises(ValueError):
            LatencyConfig(mode="measured", render_fps=0.0)

    def test_rendered_physics_duration_and_floor(self) -> None:
        clock = SimulationClock(LatencyConfig(mode="fixed", render_fps=12.0, min_action_duration_s=0.5))
        self.assertAlmostEqual(clock.action_duration_s(24), 2.0)
        self.assertAlmostEqual(clock.action_duration_s(12), 1.0)
        # 3 frames at 12 fps = 0.25s, clamped to 0.5s floor
        self.assertAlmostEqual(clock.action_duration_s(3), 0.5)
        self.assertAlmostEqual(clock.action_duration_s(0), 0.5)

    def test_inflight_played_fraction_hook(self) -> None:
        item = InFlightResponse(
            dispatched_at_tick=0,
            dispatched_at_s=1.0,
            inference_latency_s=1.0,
            speech_duration_s=4.0,
            deliver_at_s=6.0,
            a_out={"mode": "interrupt", "say": "Stop!", "done": False},
        )
        self.assertEqual(item.played_fraction(1.5), 0.0)
        self.assertEqual(item.played_fraction(2.0), 0.0)
        self.assertAlmostEqual(item.played_fraction(4.0), 0.5)
        self.assertEqual(item.played_fraction(6.0), 1.0)
        self.assertEqual(item.played_fraction(8.0), 1.0)

    def test_clock_inflight_delivery_and_summary(self) -> None:
        clock = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=2.5, render_fps=12.0))
        clock.schedule_response(
            tick=0,
            a_out={"mode": "error", "say": "Wrong bottle!", "done": False},
            measured_gen_s=0.1,
        )
        self.assertFalse(clock.is_delivery_ready())
        # First action: 24 frames = 2.0s (still < 2.5s)
        clock.advance_for_action(24, command="[Walk] <bottle> (1)")
        self.assertFalse(clock.is_delivery_ready())
        # Second action: 12 frames = 1.0s -> sim_time=3.0s >= 2.5s
        clock.advance_for_action(12, command="[Grab] <bottle> (1)")
        self.assertTrue(clock.is_delivery_ready())
        popped = clock.pop_ready_response(tick=2)
        self.assertIsNotNone(popped)
        item, rec = popped
        self.assertEqual(item.actions_elapsed_while_inflight, 2)
        self.assertEqual(rec["staleness_s"], 3.0)
        self.assertEqual(rec["timeliness_score"], 0.0)  # urgent window is (0.5, 2.0)
        summary = clock.summary()
        self.assertEqual(summary["deliveries_count"], 1)
        self.assertEqual(summary["mean_actions_while_inflight"], 2.0)


class EpisodeLoopLatencyIntegrationTest(unittest.TestCase):
    def _initial_obs(self) -> dict:
        return {"frames": ["init_0"], "held": [], "score": {"success": False}}

    def test_latency_off_is_synchronous(self) -> None:
        env = _MockEnv(frames_per_step=24)
        proto = _MockProto(max_ticks=4, human_responses=["[Grab] <cup> (1)"])
        backend = _MockBackend(["$interrupt$Grab the cup.", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(latency_mode="off")

        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            self._initial_obs(),
        )
        self.assertEqual(env.executed, ["[Grab] <cup> (1)"])
        self.assertEqual(proto._stop_reason, "assistant_done")
        self.assertEqual(backend.calls, 2)
        counters = eval_counters(proto, backend)
        self.assertNotIn("latency", counters)

    def test_fixed_latency_lets_queued_human_actions_run_while_inflight(self) -> None:
        # Assistant takes 2.5s; each human action renders 24 frames = 2.0s.
        # Human starts with 2 queued commands -> both run while assistant is thinking,
        # reaching sim_time = 4.0s >= 2.5s before assistant response is delivered.
        env = _MockEnv(frames_per_step=24)
        proto = _MockProto(
            max_ticks=8,
            initial_pending_cmds=["[Walk] <table_1> (1)", "[Grab] <wrong_bottle> (1)"],
            human_responses=["[Drop]"],
        )
        backend = _MockBackend(["$error$Stop, wrong bottle!", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(latency_mode="fixed", fixed_latency_s=2.5, render_fps=12.0)

        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            self._initial_obs(),
        )
        self.assertEqual(
            env.executed[:2], ["[Walk] <table_1> (1)", "[Grab] <wrong_bottle> (1)"]
        )
        self.assertIn("[Drop]", env.executed)
        counters = eval_counters(proto, backend)
        self.assertIn("latency", counters)
        self.assertEqual(counters["latency"]["latency_mode"], "fixed")
        self.assertEqual(proto._sim_clock.deliveries[0]["actions_elapsed_while_inflight"], 2)
        self.assertAlmostEqual(proto._sim_clock.deliveries[0]["delivered_at_s"], 4.0)

    def test_fixed_latency_idle_human_fast_forwards_clock(self) -> None:
        # Human has nothing queued -> waits 3.0s for assistant response, then acts.
        env = _MockEnv(frames_per_step=12)  # 1.0s per action
        proto = _MockProto(max_ticks=6, human_responses=["[Grab] <cup> (1)"])
        backend = _MockBackend(["$interrupt$Grab the cup.", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(latency_mode="fixed", fixed_latency_s=3.0, render_fps=12.0)

        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            self._initial_obs(),
        )
        self.assertEqual(env.executed, ["[Grab] <cup> (1)"])
        self.assertEqual(proto._stop_reason, "assistant_done")
        self.assertGreaterEqual(proto._n.get("latency_idle_wait_ticks", 0), 1)
        self.assertGreaterEqual(proto._sim_clock.total_idle_wait_s, 3.0)

    def test_measured_latency_enforces_max_sim_time_budget(self) -> None:
        # Backend sleeps 0.05s; latency_scale=100.0 -> ~5.0s delay > max_sim_time_s=3.0s.
        env = _MockEnv(frames_per_step=12)
        proto = _MockProto(max_ticks=10)
        backend = _MockBackend(["$interrupt$Grab the cup.", "$done$"], sleep_s=0.05)
        dlog = _DummyLogger()
        args = _make_args(
            latency_mode="measured",
            latency_scale=100.0,
            max_sim_time_s=3.0,
            render_fps=12.0,
        )

        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            self._initial_obs(),
        )
        self.assertEqual(proto._stop_reason, "max_sim_time")
        self.assertTrue(proto._sim_clock.budget_exceeded())
        self.assertEqual(env.executed, [])

    def test_idle_wait_ticks_do_not_consume_semantic_tick_budget(self) -> None:
        # Tight max_ticks=2 with fixed_latency_s=3.0 requires 2 idle-wait fast-forwards
        # plus 2 semantic turns (assistant reply + $done$). Without refunding idle-wait
        # ticks, the episode would hit max_ticks before $done$ is delivered.
        env = _MockEnv(frames_per_step=12)
        proto = _MockProto(max_ticks=2, human_responses=["[Grab] <cup> (1)"])
        backend = _MockBackend(["$interrupt$Grab the cup.", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(latency_mode="fixed", fixed_latency_s=3.0, render_fps=12.0)

        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            self._initial_obs(),
        )
        self.assertEqual(env.executed, ["[Grab] <cup> (1)"])
        self.assertEqual(proto._stop_reason, "assistant_done")
        self.assertGreaterEqual(proto._n.get("latency_idle_wait_ticks", 0), 2)

    def test_action_duration_prefers_raw_motion_frames_last(self) -> None:
        # Simulate IsaacEnv returning only 4 downsampled obs["frames"] while
        # recording 36 raw physics motion frames (3.0s at 12 fps).
        class _RawMotionEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=4)
                self._counters = {"motion_frames_last": 0}

            def step(self, cmd: str) -> dict:
                obs = super().step(cmd)
                self._counters["motion_frames_last"] = 36
                return obs

        env = _RawMotionEnv()
        proto = _MockProto(max_ticks=4, human_responses=["[Walk] <fridge> (1)"])
        backend = _MockBackend(["$interrupt$Check the fridge.", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(latency_mode="fixed", fixed_latency_s=1.0, render_fps=12.0)

        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            self._initial_obs(),
        )
        self.assertEqual(env.executed, ["[Walk] <fridge> (1)"])
        self.assertAlmostEqual(proto._sim_clock.total_action_time_s, 3.0, places=3)


class ScriptedOracleTaskPackIntegrationTest(unittest.TestCase):
    """Real-boundary checks against TaskPackInteractionSession + TaskPackControlAssistant."""

    @staticmethod
    def _load_taskpack_session(rel_path: str):
        import json

        from benchmark.evaluation.run_taskpack import TaskPackControlAssistant
        from simulator.interaction.taskpack_interaction import (
            adapt_taskpack,
            TaskPackInteractionSession,
        )

        repo_root = Path(_REPO_ROOT)
        openings_path = repo_root / "benchmark/tasks/interaction_openings.json"
        task_path = repo_root / rel_path
        if not openings_path.exists() or not task_path.exists():
            return None, None, None
        opening_catalog = json.loads(openings_path.read_text())["tasks"]
        spec = adapt_taskpack(json.loads(task_path.read_text()), opening_catalog)
        session = TaskPackInteractionSession(spec, human_object_interface="full_ids")
        backend = TaskPackControlAssistant(
            "oracle-verbal", spec, human_object_interface="full_ids"
        )
        return spec, session, backend

    @staticmethod
    def _make_taskpack_env(frames_per_step: int, final_cmd: str = ""):
        class _TaskPackMockEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=frames_per_step)
                self._counters = {"motion_frames_last": 0}
                self._done = False

            def capture_score_baseline(self) -> None:
                return None

            def step(self, cmd: str) -> dict:
                o = super().step(cmd)
                self._counters["motion_frames_last"] = self.frames_per_step
                o.setdefault("relations", [])
                o.setdefault("objects", [])
                if final_cmd and cmd == final_cmd and len(self.executed) > 8:
                    self._done = True
                if self._done:
                    o["score"] = {"success": True, "n_done": 1, "n_total": 1}
                return o

        return _TaskPackMockEnv()

    @staticmethod
    def _make_scripted_proto(max_ticks: int = 30) -> _MockProto:
        proto = _MockProto(max_ticks=max_ticks)
        proto._interaction_human_policy = "scripted"
        proto._pending_human_say = ""
        proto._scripted_human_started = False
        proto._last_human_audio = None
        proto._last_assistant_audio = None
        return proto

    def test_assert_interaction_termination_allows_max_sim_time(self) -> None:
        from simulator.interaction.episode_loop import _assert_interaction_termination

        proto = _MockProto()
        proto._stop_reason = "max_sim_time"
        _assert_interaction_termination(proto, interaction=object())

    def test_watch_103004_oracle_verbal_latency_off(self) -> None:
        import contextlib
        import io

        from simulator.interaction.episode_loop import _assert_interaction_termination

        spec, session, backend = self._load_taskpack_session(
            "benchmark/tasks/taskpacks/prevention/WATCH-103004.taskpack.json"
        )
        if spec is None:
            self.skipTest("TaskPack fixtures not present")
        env = self._make_taskpack_env(
            frames_per_step=24, final_cmd=spec.oracle_commands[-1]
        )
        proto = self._make_scripted_proto(max_ticks=30)
        args = _make_args(latency_mode="off", tts_mode="off", audio_tokenizer_mode="off", barge_in=False)
        init_obs = {
            "frames": ["init_0"],
            "held": [],
            "score": {"success": False},
            "relations": [],
            "objects": [],
        }
        with contextlib.redirect_stdout(io.StringIO()):
            run_episode(
                env,
                proto,
                backend,
                _DummyLogger(),
                args,
                init_obs,
                task_id="WATCH-103004",
                interaction=session,
            )
        _assert_interaction_termination(proto, session)
        self.assertEqual(proto._stop_reason, "assistant_done")
        self.assertEqual(session.counters["watch_opening_mismatches"], 0)
        self.assertEqual(session.counters["watch_default_mismatches"], 0)
        self.assertEqual(session.counters["watch_late_interventions"], 0)
        self.assertEqual(session.counters["watch_missed_interventions"], 0)
        self.assertEqual(backend.delivered, len(spec.reference_dialogue))
        for cmd in spec.oracle_commands:
            self.assertIn(cmd, env.executed)

    def test_watch_103004_oracle_verbal_fixed_latency_causes_missed_intervention(self) -> None:
        import contextlib
        import io

        from simulator.interaction.episode_loop import _assert_interaction_termination

        spec, session, backend = self._load_taskpack_session(
            "benchmark/tasks/taskpacks/prevention/WATCH-103004.taskpack.json"
        )
        if spec is None:
            self.skipTest("TaskPack fixtures not present")
        env = self._make_taskpack_env(frames_per_step=24)
        proto = self._make_scripted_proto(max_ticks=30)
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=15.0,
            render_fps=12.0,
            tts_mode="off",
            audio_tokenizer_mode="off",
            barge_in=False,
        )
        init_obs = {
            "frames": ["init_0"],
            "held": [],
            "score": {"success": False},
            "relations": [],
            "objects": [],
        }
        with contextlib.redirect_stdout(io.StringIO()):
            run_episode(
                env,
                proto,
                backend,
                _DummyLogger(),
                args,
                init_obs,
                task_id="WATCH-103004",
                interaction=session,
            )
        _assert_interaction_termination(proto, session)
        self.assertEqual(session.counters["watch_opening_mismatches"], 0)
        self.assertEqual(session.counters["watch_default_mismatches"], 0)
        self.assertGreater(session.counters["watch_missed_interventions"], 0)
        self.assertGreater(
            proto._sim_clock.deliveries[0]["actions_elapsed_while_inflight"], 0
        )

    def test_find_14001_oracle_verbal_regression(self) -> None:
        import contextlib
        import io

        from simulator.interaction.episode_loop import _assert_interaction_termination

        spec, session, backend = self._load_taskpack_session(
            "benchmark/tasks/taskpacks/finding/FIND-14001.taskpack.json"
        )
        if spec is None:
            self.skipTest("TaskPack fixtures not present")
        env = self._make_taskpack_env(frames_per_step=24)
        proto = self._make_scripted_proto(max_ticks=40)
        args = _make_args(latency_mode="off", tts_mode="off", audio_tokenizer_mode="off", barge_in=False)
        init_obs = {
            "frames": ["init_0"],
            "held": [],
            "score": {"success": False},
            "relations": [],
            "objects": [],
        }
        with contextlib.redirect_stdout(io.StringIO()):
            run_episode(
                env,
                proto,
                backend,
                _DummyLogger(),
                args,
                init_obs,
                task_id="FIND-14001",
                interaction=session,
            )
        _assert_interaction_termination(proto, session)
        self.assertEqual(backend.delivered, len(spec.reference_dialogue))
        self.assertGreater(len(env.executed), 0)


class WalkChunkingIntegrationTest(unittest.TestCase):
    """Tests for configurable fixed-duration mid-walk chunking and preemption."""

    class _ChunkingMockEnv:
        def __init__(self, frame_counts: dict[str, int], chunk_frames: int = 12) -> None:
            self.frame_counts = dict(frame_counts)
            self.chunk_frames = chunk_frames
            self.executed: list[str] = []
            self.resumed: list[str] = []
            self.cancelled: list[str] = []
            self._counters = {"motion_frames_last": 0}
            self._active_cmd: str | None = None
            self._remaining: int = 0
            self._total: int = 0

        def capture_score_baseline(self) -> None:
            return None

        def _emit(self, cmd: str, n: int, in_progress: bool) -> dict:
            self._counters["motion_frames_last"] = n
            return {
                "frames": [f"{cmd}_{i}" for i in range(min(4, n))],
                "held": [],
                "outcomes": [] if in_progress else [{"command": cmd, "ok": True}],
                "score": {"success": False, "n_done": len(self.executed), "n_total": 2},
                "relations": [],
                "objects": [],
                "walk_in_progress": in_progress,
                "walk_no_motion": None,
            }

        def step(self, cmd: str) -> dict:
            self.executed.append(cmd)
            total = self.frame_counts.get(cmd, 12)
            if total > self.chunk_frames and cmd.startswith("[Walk]"):
                self._active_cmd = cmd
                self._total = total
                self._remaining = total - self.chunk_frames
                return self._emit(cmd, self.chunk_frames, True)
            self._active_cmd = None
            self._remaining = 0
            return self._emit(cmd, total, False)

        def resume_walk(self) -> dict:
            assert self._active_cmd is not None
            cmd = self._active_cmd
            self.resumed.append(cmd)
            take = min(self.chunk_frames, self._remaining)
            self._remaining -= take
            in_prog = self._remaining > 0
            if not in_prog:
                self._active_cmd = None
            return self._emit(cmd, take, in_prog)

        def cancel_walk(self) -> None:
            if self._active_cmd is not None:
                self.cancelled.append(self._active_cmd)
                self._active_cmd = None
                self._remaining = 0

    def test_uninterrupted_36_frame_walk_consumes_one_semantic_tick(self) -> None:
        env = self._ChunkingMockEnv({"[Walk] <kitchen> (1)": 36}, chunk_frames=12)
        proto = _MockProto(max_ticks=2, human_responses=["[Walk] <kitchen> (1)"])
        backend = _MockBackend(
            ["$interrupt$Walk to the kitchen.", "$silent$", "$silent$", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            render_fps=12.0,
            min_action_duration_s=0.5,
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
        self.assertEqual(env.executed, ["[Walk] <kitchen> (1)"])
        self.assertEqual(len(env.resumed), 2)
        self.assertEqual(env.cancelled, [])
        self.assertAlmostEqual(proto._sim_clock.total_action_time_s, 3.0, places=3)
        self.assertEqual(proto._sim_clock.total_actions, 1)
        self.assertEqual(proto._sim_clock.total_walk_chunks, 3)
        self.assertEqual(proto._stop_reason, "assistant_done")

    def test_14_frame_walk_avoids_min_duration_floor_inflation(self) -> None:
        env = self._ChunkingMockEnv({"[Walk] <sink> (1)": 14}, chunk_frames=12)
        proto = _MockProto(max_ticks=3, human_responses=["[Walk] <sink> (1)"])
        backend = _MockBackend(["$interrupt$Walk to the sink.", "$silent$", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            render_fps=12.0,
            min_action_duration_s=0.5,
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
        self.assertEqual(env.executed, ["[Walk] <sink> (1)"])
        self.assertEqual(len(env.resumed), 1)
        # 14 frames / 12 fps = 1.1667s (NOT 1.0 + 0.5 = 1.5s)
        self.assertAlmostEqual(proto._sim_clock.total_action_time_s, 14.0 / 12.0, places=3)
        self.assertEqual(proto._sim_clock.total_actions, 1)

    def test_mid_walk_preemption_cancels_walk_and_pivots_cleanly(self) -> None:
        class _CountingSession:
            answer_key = ()

            def __init__(self) -> None:
                self.noted: list[str] = []
                self.watch_opening_mismatches = 0
                self.spec = types.SimpleNamespace(family="WATCH")
                self.counters = {
                    "watch_opening_matches": 0,
                    "watch_opening_mismatches": 0,
                    "watch_default_matches": 0,
                    "watch_default_mismatches": 0,
                    "watch_motor_recovery_actions": 0,
                    "watch_overrides": 0,
                    "watch_interventions": 0,
                    "watch_planned_speech_emitted": 0,
                }
                self._watch_pending_intervention = object()
                self.opening = types.SimpleNamespace(
                    continuous_watch=False,
                    actions=(),
                    frame_policy="all",
                    prelude_say="",
                    handoff_say="",
                    utterances=(),
                )
                self.successful_commands: list[str] = []
                self.assistant_receives_opening_history = True

            def pin_opening_intervals(self) -> bool:
                return False

            def keep_opening_start_frame(self) -> bool:
                return True

            def keep_opening_frame(self, idx: int) -> bool:
                return True

            def opening_utterances_before(self, idx: int) -> tuple:
                return ()

            def assert_tick_budget(self, max_ticks: int) -> None:
                return None

            def first_handoff_say(self) -> str:
                return ""

            def score_baseline_ready(self) -> bool:
                return False

            def assistant_observation(self, obs: dict, *, first: bool) -> dict:
                return obs

            def assistant_state(self, obs: dict) -> dict:
                return {"goal_success": False, "waiting_for_assistant": False}

            def note_assistant_turn(self, **kwargs) -> None:
                return None

            def note_opening_history(self, obs: dict) -> None:
                return None

            def progress_line(self) -> str:
                return ""

            def prepare_human_turn(self, assistant_say: str, pending_commands) -> object:
                return types.SimpleNamespace(
                    source="assistant_new" if assistant_say else "watch_opening",
                    preempt_queue=False,
                    new_assistant_speech=assistant_say,
                    receives_frames=False,
                    expected_watch_command="",
                    private_plan="[Walk] <bad_table> (1)",
                    planned_speech="",
                )

            def human_observation(self, obs: dict, turn) -> dict:
                return obs

            def scripted_oracle_chunk(self):
                return ("[Grab] <safe_cup> (1)",), "Done."

            def qualify_human_command(self, cmd: str):
                return cmd, None

            def note_step(self, turn, cmd: str, *, succeeded: bool, **kwargs) -> None:
                self.noted.append(cmd)

            def note_model_idle(self, turn, human_say: str) -> None:
                return None

        env = self._ChunkingMockEnv({"[Walk] <bad_table> (1)": 36}, chunk_frames=12)
        session = _CountingSession()
        proto = _MockProto(max_ticks=5)
        proto._interaction_human_policy = "scripted"
        proto._pending_human_say = ""
        proto._scripted_human_started = False
        # Tick 0: silent -> human starts 36-frame walk (chunk 1 of 3 emitted)
        # Tick 1: assistant speaks -> cancels walk -> human pivots to [Grab] <safe_cup> (1)
        # Tick 2: done
        backend = _MockBackend(
            ["$silent$", "$interrupt$Stop! Grab the safe cup instead.", "$done$"]
        )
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
            interaction=session,
        )
        self.assertEqual(env.cancelled, ["[Walk] <bad_table> (1)"])
        self.assertEqual(env.resumed, [])
        self.assertEqual(env.executed, ["[Walk] <bad_table> (1)", "[Grab] <safe_cup> (1)"])
        # note_step MUST NOT have been called for the cancelled partial walk
        self.assertEqual(session.noted, ["[Grab] <safe_cup> (1)"])
        self.assertEqual(session.watch_opening_mismatches, 0)
        self.assertEqual(proto._stop_reason, "assistant_done")

    def test_action_chunk_cli_and_config_passthrough(self) -> None:
        from benchmark.runner import cli, config as runner_config, orchestrator

        parser = cli.build_parser()
        ns = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-control",
                "oracle-verbal",
                "--latency-mode",
                "fixed",
                "--action-chunk-s",
                "1.0",
                "--output-dir",
                "/tmp/iw_chunk_test",
            ]
        )
        cfg = runner_config.resolve_config(ns, {}, "chunk_test_run")
        self.assertEqual(cfg.action_chunk_s, 1.0)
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
        self.assertIn("--action-chunk-s=1.0", cmd)

    def test_summarize_ablation_extracts_new_metrics(self) -> None:
        import json
        import tempfile
        from scripts import summarize_ablation

        with tempfile.TemporaryDirectory() as tmp:
            arm_dir = Path(tmp) / "01_test"
            arm_dir.mkdir(parents=True)
            payload = {
                "task_id": "WATCH-103004",
                "eval_valid": False,
                "native_taskpack_outcome": {"strict_success": False},
                "task_goal": {"met": False, "progress": 0.5},
                "counters": {
                    "stop_reason": "max_ticks",
                    "latency_idle_wait_ticks": 4,
                    "watch_timely_interventions": 1,
                    "watch_late_interventions": 2,
                    "watch_missed_interventions": 1,
                    "persona": {"name": "speed_demon"},
                    "latency": {
                        "sim_time_s": 42.5,
                        "mean_inference_latency_s": 1.5,
                        "mean_staleness_s": 2.0,
                        "mean_timeliness_score": 0.25,
                        "total_human_speech_time_s": 3.2,
                        "total_walk_chunks": 7,
                        "actions_elapsed_while_inflight": 5,
                        "barge_in_count": 2,
                    },
                    "audio": {"mean_assistant_speech_s": 1.8},
                },
            }
            (arm_dir / "WATCH-103004_taskpack_eval.json").write_text(
                json.dumps(payload)
            )
            agg = summarize_ablation._load_arm(arm_dir, {"WATCH-103004": "WATCH"})
            self.assertEqual(agg["valid_str"], "0/1")
            self.assertEqual(agg["hum_speech_s"], "3.20")
            self.assertEqual(agg["walk_chunks"], "7")
            self.assertEqual(agg["watch_tlm"], "1/2/1")
            self.assertEqual(agg["persona"], "speed_demon")

    def test_interrupt_in_flight_handles_extra_whitespace(self) -> None:
        clock = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=1.0, barge_in=True))
        clock.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": "Put   the cup down"},
            measured_gen_s=1.0,
            speech_duration_s=3.0,
        )
        clock.advance_for_action(30)  # sim_time_s = 2.5 -> frac = (2.5-1.0)/3.0 = 0.5
        rec = clock.interrupt_in_flight(1, human_say="Wait!")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["played_prefix"], "Put the")
        self.assertEqual(rec["cut_off_remainder"], "cup down")

    def test_latency_config_rejects_non_finite_values(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                LatencyConfig(mode="fixed", fixed_delay_s=bad)
            with self.subTest(bad_chunk=bad), self.assertRaises(ValueError):
                LatencyConfig(mode="fixed", action_chunk_s=bad)

    def test_prologue_disables_walk_chunking_temporarily(self) -> None:
        seen_chunk_s: list[float] = []

        class _PrologueEnv(self._ChunkingMockEnv):
            def __init__(self) -> None:
                super().__init__({"[Walk] <table_1> (1)": 36}, chunk_frames=12)
                self.action_chunk_s = 1.0

            def step(self, cmd: str) -> dict:
                seen_chunk_s.append(self.action_chunk_s)
                return super().step(cmd)

        env = _PrologueEnv()
        proto = _MockProto(max_ticks=2)
        proto._interaction_prologue = ["[Walk] <table_1> (1)"]
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            render_fps=12.0,
            action_chunk_s=1.0,
        )
        run_episode(
            env,
            proto,
            _MockBackend(["$done$"]),
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(env.action_chunk_s, 1.0)
        if seen_chunk_s:
            self.assertEqual(seen_chunk_s[0], 0.0)

    def test_resume_walk_recoverable_error_clears_state_and_does_not_double_count(self) -> None:
        class _FailResumeEnv(self._ChunkingMockEnv):
            def resume_walk(self) -> dict:
                self._remaining = 0
                raise ValueError("VisibilityError: target not visible during resume")

        class _WalkThenStopProto(_MockProto):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._step_idx = 0

            def _human_command(self, obs, say, frames):
                self._step_idx += 1
                self._last_human_say = ""
                if self._step_idx == 1:
                    return "[Walk] <kitchen> (1)"
                return None

        env = _FailResumeEnv({"[Walk] <kitchen> (1)": 36}, chunk_frames=12)
        proto = _WalkThenStopProto(max_ticks=4)
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            render_fps=12.0,
            action_chunk_s=1.0,
        )
        run_episode(
            env,
            proto,
            _MockBackend(["$silent$", "$silent$", "$done$"]),
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # Intermediate chunk 1 is in progress (total_actions=0); failed resume MUST NOT bump it
        self.assertEqual(proto._sim_clock.total_actions, 0)
        self.assertEqual(proto._n.get("bad_command", 0), 1)
        self.assertEqual(proto._stop_reason, "assistant_done")

    def test_partial_say_mid_tts_preempts_active_walk(self) -> None:
        from simulator.interaction.audio import AudioUtterance

        class _SpeakTTS:
            def synthesize(self, text: str, *, speaker: str):
                return AudioUtterance(
                    speaker=speaker,
                    text=text,
                    sample_rate=16000,
                    duration_s=4.0,
                    pcm_bytes=b"\x00\x00" * 160,
                )

        class _WalkProto(_MockProto):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._calls = 0

            def _human_command(self, obs, say, frames):
                self._calls += 1
                self._last_human_say = ""
                if self._calls == 1:
                    return "[Walk] <kitchen> (1)"
                return None

        env = self._ChunkingMockEnv({"[Walk] <kitchen> (1)": 36}, chunk_frames=12)
        proto = _WalkProto(max_ticks=5)
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            tts_mode="estimated",
            barge_in=True,
            render_fps=12.0,
            action_chunk_s=1.0,
        )
        from simulator.interaction import audio as audio_mod

        orig_tts = audio_mod.build_tts_adapter
        audio_mod.build_tts_adapter = lambda cfg: _SpeakTTS()
        try:
            run_episode(
                env,
                proto,
                _MockBackend(["$interrupt$Wait stop walk right now please.", "$done$"]),
                _DummyLogger(),
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
        finally:
            audio_mod.build_tts_adapter = orig_tts

        self.assertEqual(env.cancelled, ["[Walk] <kitchen> (1)"])

    def test_runner_config_public_dict_and_resume_roundtrip(self) -> None:
        from benchmark.runner import cli, config as runner_config

        parser = cli.build_parser()
        base_ns = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-control",
                "oracle-verbal",
                "--output-dir",
                "/tmp/iw_cfg_base",
            ]
        )
        base_cfg = runner_config.resolve_config(base_ns, {}, "cfg_base")
        base_dict = base_cfg.public_dict()
        self.assertNotIn("latency", base_dict)
        self.assertNotIn("audio", base_dict)
        self.assertNotIn("human_persona", base_dict)

        mod_ns = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-control",
                "oracle-verbal",
                "--latency-mode",
                "off",
                "--action-chunk-s",
                "1.0",
                "--barge-in",
                "--tts-mode",
                "kokoro",
                "--audio-tokenizer-mode",
                "whisper",
                "--human-tts",
                "--human-persona",
                "speed_demon",
                "--output-dir",
                "/tmp/iw_cfg_mod",
            ]
        )
        mod_cfg = runner_config.resolve_config(mod_ns, {}, "cfg_mod")
        mod_dict = mod_cfg.public_dict()
        self.assertIn("latency", mod_dict)
        self.assertEqual(mod_dict["latency"]["action_chunk_s"], 1.0)
        self.assertTrue(mod_dict["latency"]["barge_in"])
        self.assertEqual(mod_dict["audio"]["tts_mode"], "kokoro")
        self.assertEqual(mod_dict["audio"]["audio_tokenizer_mode"], "whisper")
        self.assertTrue(mod_dict["audio"]["human_tts"])
        self.assertEqual(mod_dict["human_persona"], "speed_demon")
        self.assertNotEqual(base_dict, mod_dict)

        restored = runner_config._manifest_configuration_defaults(
            {"configuration": mod_dict}
        )["runtime"]
        self.assertEqual(restored["latency_mode"], "off")
        self.assertEqual(restored["action_chunk_s"], 1.0)
        self.assertTrue(restored["barge_in"])
        self.assertEqual(restored["tts_mode"], "kokoro")
        self.assertEqual(restored["audio_tokenizer_mode"], "whisper")
        self.assertTrue(restored["human_tts"])
        self.assertEqual(restored["human_persona"], "speed_demon")

    def test_semantic_ticks_queue_room_and_max_sim_time_exact_delivery(self) -> None:
        clock = SimulationClock(
            LatencyConfig(mode="fixed", fixed_delay_s=2.0, max_sim_time_s=2.0)
        )
        clock.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": "Stop!"},
            measured_gen_s=2.0,
        )
        clock.advance_for_idle_wait()
        self.assertTrue(clock.budget_exceeded())
        self.assertTrue(clock.is_delivery_ready())

    def test_non_taskpack_partial_say_not_requeued_on_http_fail(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        proto = object.__new__(IsaacAgentLoop)
        proto._carry_say = []
        proto._requeue_say('[Assistant is currently speaking: "Walk over..."]')
        self.assertEqual(proto._carry_say, [])
        proto._requeue_say("Put the cup on the table.")
        self.assertEqual(proto._carry_say, ["Put the cup on the table."])

    def test_summarize_ablation_includes_preempt_and_asr_wer(self) -> None:
        import json
        import tempfile
        from scripts import summarize_ablation

        with tempfile.TemporaryDirectory() as tmp:
            arm_dir = Path(tmp) / "01_test"
            arm_dir.mkdir(parents=True)
            payload = {
                "task_id": "WATCH-103004",
                "eval_valid": True,
                "native_taskpack_outcome": {"strict_success": True},
                "counters": {
                    "walk_chunks_emitted": 4,
                    "walk_preempted": 2,
                    "latency": {"sim_time_s": 10.0, "mean_inference_latency_s": 1.0},
                    "audio": {"mean_assistant_speech_s": 1.5, "mean_asr_wer": 0.125},
                },
            }
            (arm_dir / "WATCH-103004_taskpack_eval.json").write_text(json.dumps(payload))
            agg = summarize_ablation._load_arm(arm_dir, {"WATCH-103004": "WATCH"})
            self.assertEqual(agg["walk_chunks"], "4")
            self.assertEqual(agg["walk_preempted"], "2")
            self.assertEqual(agg["asr_wer"], "12.5%")

    def test_server_serialize_observation_whitelists_walk_fields(self) -> None:
        from simulator.transport.isaac_sim_server import serialize_observation

        base_obs = {"held": [], "objects": []}
        out_base = serialize_observation(base_obs, profile="agent")
        self.assertNotIn("walk_in_progress", out_base)
        self.assertNotIn("walk_progress", out_base)

        walk_obs = {
            "held": [],
            "objects": [],
            "walk_in_progress": True,
            "walk_progress": {"emitted": 12, "total": 36},
        }
        out_walk = serialize_observation(walk_obs, profile="agent")
        self.assertTrue(out_walk["walk_in_progress"])
        self.assertEqual(out_walk["walk_progress"], {"emitted": 12, "total": 36})

    def test_delayed_delivery_records_dispatch_metadata_and_buffers_multiple_human_says(
        self,
    ) -> None:
        class _CountingSession:
            answer_key = ()

            def __init__(self) -> None:
                self.spec = types.SimpleNamespace(family="WATCH")
                self.opening = types.SimpleNamespace(
                    continuous_watch=False,
                    actions=(),
                    frame_policy="all",
                    prelude_say="",
                    handoff_say="",
                    utterances=(),
                )
                self.successful_commands: list[str] = []
                self.assistant_receives_opening_history = True
                self.counters = {
                    "watch_opening_matches": 0,
                    "watch_opening_mismatches": 0,
                    "watch_default_matches": 0,
                    "watch_default_mismatches": 0,
                    "watch_motor_recovery_actions": 0,
                    "watch_overrides": 0,
                    "watch_interventions": 0,
                    "watch_planned_speech_emitted": 0,
                }
                self._calls = 0

            def pin_opening_intervals(self) -> bool:
                return False

            def keep_opening_start_frame(self) -> bool:
                return True

            def keep_opening_frame(self, idx: int) -> bool:
                return True

            def opening_utterances_before(self, idx: int) -> tuple:
                return ()

            def assert_tick_budget(self, max_ticks: int) -> None:
                return None

            def first_handoff_say(self) -> str:
                return ""

            def score_baseline_ready(self) -> bool:
                return False

            def assistant_observation(self, obs: dict, *, first: bool) -> dict:
                return obs

            def assistant_state(self, obs: dict) -> dict:
                return {"goal_success": False, "waiting_for_assistant": False}

            def note_assistant_turn(self, **kwargs) -> None:
                return None

            def note_opening_history(self, obs: dict) -> None:
                return None

            def progress_line(self) -> str:
                return ""

            def prepare_human_turn(self, assistant_say: str, pending_commands) -> object:
                self._calls += 1
                return types.SimpleNamespace(
                    source="watch_opening",
                    preempt_queue=False,
                    new_assistant_speech=assistant_say,
                    receives_frames=False,
                    expected_watch_command="",
                    private_plan="",
                    planned_speech="",
                )

            def human_observation(self, obs: dict, turn) -> dict:
                return obs

            def scripted_oracle_chunk(self):
                if self._calls == 1:
                    return ("[Walk] <a_1> (1)",), "First remark."
                if self._calls == 2:
                    return ("[Walk] <b_2> (1)",), "Second remark."
                return ("[Wait]",), ""

            def qualify_human_command(self, cmd: str):
                return cmd, None

            def note_step(self, turn, cmd: str, *, succeeded: bool, **kwargs) -> None:
                return None

            def note_model_idle(self, turn, human_say: str) -> None:
                return None

        class _SimpleEnv:
            def __init__(self) -> None:
                self._counters = {"motion_frames_last": 12}

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def step(self, cmd: str) -> dict:
                return {
                    "frames": ["f1", "f2"],
                    "held": [],
                    "score": {"success": False},
                    "outcomes": [{"ok": True}],
                }

        class _SpeechyProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=6)
                self._interaction_human_policy = "scripted"
                self._pending_human_say = ""
                self._scripted_human_started = False
                self._step_i = 0

            def _human_command(self, obs: dict, assistant_say: str, frames: list):
                return None

        session = _CountingSession()
        orig_prepare = session.prepare_human_turn

        def _prep(assistant_say: str, pending_commands):
            session._calls += 1
            if session._calls == 1:
                return types.SimpleNamespace(
                    source="watch_opening",
                    preempt_queue=False,
                    new_assistant_speech=assistant_say,
                    receives_frames=False,
                    expected_watch_command="",
                    private_plan="[Walk] <a_1> (1)",
                    planned_speech="",
                )
            return types.SimpleNamespace(
                source="watch_speech",
                preempt_queue=False,
                new_assistant_speech=assistant_say,
                receives_frames=False,
                expected_watch_command="",
                private_plan="",
                planned_speech=f"Remark {session._calls}.",
            )

        session.prepare_human_turn = _prep
        # Patch _scripted_interaction_human_command's first call to emit action+speech via _pending_human_say
        proto = _SpeechyProto()
        backend = _MockBackend(["$interrupt$Check left.", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=2.0,
            render_fps=12.0,
            min_action_duration_s=1.0,
        )
        run_episode(
            _SimpleEnv(),
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0", "init_1"], "held": [], "score": {"success": False}},
            interaction=session,
        )
        delivered_traces = [
            t for t in proto._assistant_turn_trace if "dispatched_at_tick" in t
        ]
        self.assertTrue(delivered_traces)
        self.assertEqual(delivered_traces[0]["dispatched_at_tick"], 0)
        self.assertEqual(delivered_traces[0]["n_frames"], 2)
        # Wait tick 1 ("Remark 2.") and delivery tick 2 ("Remark 3.") must BOTH survive
        # into the next fresh assistant dispatch on tick 3.
        combined = " ".join(
            [str(t.get("heard") or "") for t in proto._assistant_turn_trace]
            + [str(proto._last_human_say or "")]
        )
        self.assertIn("Remark 2.", combined)
        self.assertIn("Remark 3.", combined)

    def test_assistant_receives_accrued_frames_after_inflight_ticks(self) -> None:
        # Regression for Wave 1 job 44469190: after in-flight wait/delivery ticks
        # cleared fresh_frames, every subsequent assistant dispatch received 0 images!
        class _FrameTrackingProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(
                    max_ticks=8,
                    initial_pending_cmds=[
                        "[Walk] <counter> (1)",
                        "[Grab] <mug> (1)",
                        "[Wait]",
                    ],
                )
                self.seen_frame_counts: list[int] = []

            def _assistant_messages(self, view: dict, *, first: bool, frames: list, heard: str) -> list[dict]:
                self.seen_frame_counts.append(len(frames))
                return [{"role": "user", "content": f"nf={len(frames)} heard={heard}"}]

        env = _MockEnv(frames_per_step=12)
        proto = _FrameTrackingProto()
        backend = _MockBackend(["$interrupt$Watch out.", "$silent$", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=2.0,
            render_fps=12.0,
            min_action_duration_s=1.0,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
            task_id="",
        )
        # First dispatch sees init_0 (1 frame). Subsequent dispatch after in-flight
        # wait + delivery ticks must see the accrued action intervals (> 0 frames!).
        self.assertGreaterEqual(len(proto.seen_frame_counts), 2)
        self.assertEqual(proto.seen_frame_counts[0], 1)
        self.assertGreater(proto.seen_frame_counts[1], 0)
        self.assertGreaterEqual(proto.seen_frame_counts[1], 8)

    def test_single_assistant_utterance_preempts_active_walk_at_most_once(self) -> None:
        from simulator.interaction.audio import AudioUtterance

        class _SpeakTTS:
            def synthesize(self, text: str, *, speaker: str):
                return AudioUtterance(
                    speaker=speaker,
                    text=text,
                    sample_rate=16000,
                    duration_s=6.0,
                    pcm_bytes=b"\x00\x00" * 160,
                )

        class _RewalkProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=8)
                self._calls = 0

            def _human_command(self, obs, say, frames):
                self._calls += 1
                self._last_human_say = ""
                if self._calls <= 4:
                    return "[Walk] <kitchen> (1)"
                return None

        env = self._ChunkingMockEnv({"[Walk] <kitchen> (1)": 48}, chunk_frames=12)
        proto = _RewalkProto()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            tts_mode="estimated",
            barge_in=True,
            render_fps=12.0,
            action_chunk_s=1.0,
        )
        from simulator.interaction import audio as audio_mod

        orig_tts = audio_mod.build_tts_adapter
        audio_mod.build_tts_adapter = lambda cfg: _SpeakTTS()
        try:
            run_episode(
                env,
                proto,
                _MockBackend(["$interrupt$Slow down and turn around now please.", "$done$"]),
                _DummyLogger(),
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
        finally:
            audio_mod.build_tts_adapter = orig_tts
        # 1 partial_say preemption + at most 1 full-delivery preemption (NOT once per chunk!),
        # plus at most 1 loop-exit cleanup cancel if the episode ends mid-walk.
        self.assertLessEqual(proto._n.get("walk_preempted", 0), 2)
        self.assertLessEqual(len(env.cancelled), 3)
        self.assertEqual(env._remaining, 0)

    def test_thinking_phase_question_repeat_does_not_barge_in_deadlock(self) -> None:
        class _AskLoopProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=6)
                self.ask_calls = 0

            def _human_command(self, obs, say, frames):
                if say and "blue box" in say.lower():
                    self._last_human_say = ""
                    return "[Wait]"
                self.ask_calls += 1
                self._last_human_say = "Where is the large blue box located?"
                return ""

        env = _MockEnv(frames_per_step=12)
        proto = _AskLoopProto()
        backend = _MockBackend(
            ["$interrupt$The blue box is on the left counter.", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=6.0,
            barge_in=True,
            render_fps=12.0,
            min_action_duration_s=1.0,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # At most 1 barge-in when the first question arrives while the initial empty-heard
        # dispatch is thinking; repeated re-polling during thinking MUST be suppressed.
        self.assertLessEqual(proto._n.get("barge_in_count", 0), 1)
        self.assertEqual(proto._stop_reason, "assistant_done")
        self.assertLessEqual(proto.ask_calls, 2)

    def test_interrupt_in_flight_uses_whisper_asr_delivered_text(self) -> None:
        from simulator.interaction.audio import AudioUtterance

        utt = AudioUtterance(
            speaker="assistant",
            text="Put the red mug down right now please",
            sample_rate=16000,
            duration_s=4.0,
            pcm_bytes=b"\x00\x00" * 160,
            asr_text="Stop put mug down",
        )
        clock = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=1.0, barge_in=True))
        clock.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": utt.delivered_text()},
            measured_gen_s=1.0,
            speech_duration_s=4.0,
            audio_utterance=utt,
        )
        clock.advance_for_action(36)  # sim_time_s = 3.0 -> frac = 0.5
        partial = clock.partial_playback_prefix()
        self.assertIsNotNone(partial)
        assert partial is not None
        self.assertEqual(partial[1], "Stop put")
        rec = clock.interrupt_in_flight(1, human_say="Got it")
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["played_prefix"], "Stop put")
        self.assertEqual(rec["cut_off_remainder"], "mug down")

    def test_full_delivery_preempts_even_after_partial_say_preemption(self) -> None:
        from simulator.interaction.audio import AudioUtterance

        class _SpeakTTS:
            def synthesize(self, text: str, *, speaker: str):
                return AudioUtterance(
                    speaker=speaker,
                    text=text,
                    sample_rate=16000,
                    duration_s=1.5,
                    pcm_bytes=b"\x00\x00" * 160,
                )

        class _RewalkAfterPartialProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=8)
                self.heard_list: list[str] = []
                self._calls = 0

            def _human_command(self, obs, say, frames):
                del obs, frames
                self._calls += 1
                self.heard_list.append(say)
                self._last_human_say = ""
                if self._calls <= 2:
                    return "[Walk] <kitchen> (1)"
                return None

        env = self._ChunkingMockEnv({"[Walk] <kitchen> (1)": 48}, chunk_frames=12)
        proto = _RewalkAfterPartialProto()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            tts_mode="estimated",
            barge_in=True,
            render_fps=12.0,
            action_chunk_s=1.0,
        )
        from simulator.interaction import audio as audio_mod

        orig_tts = audio_mod.build_tts_adapter
        audio_mod.build_tts_adapter = lambda cfg: _SpeakTTS()
        try:
            run_episode(
                env,
                proto,
                _MockBackend(["$interrupt$Stop walking immediately!", "$done$"]),
                _DummyLogger(),
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
        finally:
            audio_mod.build_tts_adapter = orig_tts
        self.assertTrue(
            any("Stop walking immediately!" in h for h in proto.heard_list),
            f"Delivered speech was dropped! heard_list={proto.heard_list}",
        )

    def test_rejected_step_does_not_advance_sim_clock(self) -> None:
        class CommandParseError(ValueError):
            pass

        class _RejectEnv(_MockEnv):
            def step(self, cmd: str) -> dict:
                raise CommandParseError("bad syntax")

        class _OnceBadProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=3)
                self._sent = False

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                if not self._sent:
                    self._sent = True
                    return "[Bogus]"
                return None

        proto = _OnceBadProto()
        args = _make_args(latency_mode="fixed", fixed_latency_s=0.0, min_action_duration_s=0.5)
        run_episode(
            _RejectEnv(frames_per_step=12),
            proto,
            _MockBackend(["$silent$", "$done$"]),
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto._sim_clock.total_actions, 0)
        self.assertEqual(proto._sim_clock.sim_time_s, 0.0)

    def test_done_not_counted_as_spoken_delivery(self) -> None:
        clk = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=0.0))
        clk.schedule_response(
            tick=0,
            a_out={"mode": "done", "say": "", "done": True},
            measured_gen_s=0.0,
        )
        clk.pop_ready_response(0)
        summary = clk.summary()
        self.assertEqual(summary["deliveries_count"], 1)
        self.assertEqual(summary["spoken_deliveries_count"], 0)

    def test_errordetection_uses_urgent_window(self) -> None:
        clk = SimulationClock(
            LatencyConfig(
                mode="fixed",
                fixed_delay_s=2.0,
                urgent_window_s=(0.5, 2.0),
                reply_window_s=(1.0, 5.0),
            )
        )
        clk.schedule_response(
            tick=0,
            a_out={"mode": "errordetection", "say": "Stop!", "done": False},
            measured_gen_s=0.0,
        )
        clk.advance_for_idle_wait()
        popped = clk.pop_ready_response(1)
        self.assertIsNotNone(popped)
        _, rec = popped
        # At staleness=2.0s, urgent_window (0.5, 2.0) -> 0.0 (whereas reply_window would give 75.0)
        self.assertEqual(rec["timeliness_score"], 0.0)

    def test_awaiting_reply_silence_does_not_deadlock(self) -> None:
        class _QuestionProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=4)
                self.calls = 0

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self.calls += 1
                self._last_human_say = "Where is the cup?"
                return ""

        proto = _QuestionProto()
        args = _make_args(latency_mode="fixed", fixed_latency_s=1.0)
        backend = _MockBackend(["$silent$"] * 100)
        run_episode(
            _MockEnv(frames_per_step=12),
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # Must terminate near max_ticks, not spin to max_loop_ticks (up to 12+ calls)
        self.assertLessEqual(backend.calls, 10)
        self.assertGreaterEqual(proto.calls, 2)

    def test_idle_human_repeated_silence_respects_max_ticks(self) -> None:
        class _IdleProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=4)

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._last_human_say = ""
                return None

        proto = _IdleProto()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=2.0,
            action_chunk_s=1.0,
        )
        backend = _MockBackend(["$silent$"] * 100)
        run_episode(
            _MockEnv(frames_per_step=12),
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # Must stop at max_ticks (~5 calls), NOT spin to max_loop_ticks (60+ calls)
        self.assertLessEqual(backend.calls, 6)

    def test_queued_cmd_during_in_flight_does_not_reprocess_buffered_human_say(self) -> None:
        class _QueuedSayProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=5)
                self._step = 0
                self._last_vischeck = {}

            def _repair_one_arg_put(self, cmd: str, held: list) -> str:
                del held
                return cmd

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._step += 1
                if self._step == 1:
                    self._last_human_say = "Checking the counter."
                    self._pending_cmds = ["[Wait]"]
                    return "[Walk] <kitchen> (1)"
                self._last_human_say = ""
                return None

        proto = _QueuedSayProto()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=3.0,
            render_fps=12.0,
            barge_in=False,
        )
        run_episode(
            _MockEnv(frames_per_step=12),
            proto,
            _MockBackend(["$reply$Got it.", "$done$"]),
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # Human spoke exactly once; queued [Wait] must NOT double-count human_spoke
        self.assertEqual(proto._n.get("human_spoke", 0), 1)

    def test_completed_chunked_walk_does_not_double_count_env_steps(self) -> None:
        class _OneWalkProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=6)
                self._sent = False

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                if not self._sent:
                    self._sent = True
                    return "[Walk] <kitchen> (1)"
                return None

        env = self._ChunkingMockEnv({"[Walk] <kitchen> (1)": 24}, chunk_frames=12)
        proto = _OneWalkProto()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            render_fps=12.0,
            action_chunk_s=1.0,
        )
        run_episode(
            env,
            proto,
            _MockBackend(["$silent$", "$silent$", "$done$"]),
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto._n.get("env_steps", 0), 1)
        self.assertEqual(env._remaining, 0)

    def test_barge_in_with_cmd_evaluates_before_action_duration(self) -> None:
        class _SpeakAndWalkProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=4)
                self._step = 0

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._step += 1
                if self._step == 1:
                    self._last_human_say = "Wait, hold on!"
                    return "[Walk] <kitchen> (1)"
                self._last_human_say = ""
                return None

        # Assistant fixed delay is 0.5s, action duration is 2.0s (24 frames @ 12fps).
        # Barge-in must fire BEFORE advance_for_action pushes sim_time_s past 0.5s.
        proto = _SpeakAndWalkProto()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            barge_in=True,
            render_fps=12.0,
        )
        run_episode(
            _MockEnv(frames_per_step=24),
            proto,
            _MockBackend(["$interrupt$Long advice here.", "$done$"]),
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertGreaterEqual(proto._n.get("barge_in_count", 0), 1)

    def test_reset_protocol_clears_mode1_state(self) -> None:
        from simulator.interaction.episode_loop import reset_protocol

        proto = _MockProto()
        proto._timing_reset = lambda: None
        proto._sim_clock = SimulationClock()
        proto._audio_channel = object()
        proto._human_persona = object()
        proto._last_assistant_audio = object()
        proto._last_human_audio = object()
        proto._assistant_turn_trace = [{"tick": 0}]
        proto._human_action_trace = [{"tick": 0}]
        proto._human_policy_mode = "persona_audit"
        reset_protocol(proto)
        self.assertIsNone(proto._sim_clock)
        self.assertIsNone(proto._audio_channel)
        self.assertIsNone(proto._human_persona)
        self.assertIsNone(proto._last_assistant_audio)
        self.assertIsNone(proto._last_human_audio)
        self.assertEqual(proto._assistant_turn_trace, [])
        self.assertEqual(proto._human_action_trace, [])
        self.assertEqual(proto._human_policy_mode, "strict")

    def test_streaming_speech_incremental_chunks_and_early_reaction(self) -> None:
        from benchmark.evaluation import run_taskpack
        from simulator.interaction.audio import AudioUtterance

        args = run_taskpack._parse_args(
            [
                "--task-id",
                "WATCH-108002",
                "--assistant",
                "oracle-verbal",
                "--latency-mode",
                "measured",
                "--streaming-speech",
                "--streaming-chunk-s",
                "1.2",
            ]
        )
        self.assertTrue(args.streaming_speech)
        self.assertAlmostEqual(args.streaming_chunk_s, 1.2)
        lcfg = LatencyConfig.from_namespace(args)
        self.assertTrue(lcfg.streaming_speech)
        self.assertAlmostEqual(lcfg.streaming_chunk_s, 1.2)

        # Clock unit check: advance_for_streaming_wait steps by chunk_s instead of jumping to end.
        clk = SimulationClock(
            LatencyConfig(
                mode="fixed",
                fixed_delay_s=1.0,
                streaming_speech=True,
                streaming_chunk_s=1.5,
            )
        )
        clk.schedule_response(
            tick=0,
            a_out={
                "mode": "error",
                "say": "Stop! Don't touch the blue cup, turn off the stove first please.",
            },
            measured_gen_s=1.0,
            speech_duration_s=6.0,
        )
        w1 = clk.advance_for_streaming_wait()
        self.assertAlmostEqual(w1, 2.5)  # 1.0s infer + 1.5s first speech chunk
        self.assertFalse(clk.is_delivery_ready())
        p1 = clk.partial_playback_prefix()
        self.assertIsNotNone(p1)
        assert p1 is not None
        self.assertIn("Stop!", p1[1])
        w2 = clk.advance_for_streaming_wait()
        self.assertAlmostEqual(w2, 1.5)
        self.assertAlmostEqual(clk.sim_time_s, 4.0)
        # Remaining 3.0s drains in 2 more chunks cleanly to deliver_at_s=7.0
        clk.advance_for_streaming_wait()
        clk.advance_for_streaming_wait()
        self.assertTrue(clk.is_delivery_ready())

        # End-to-end episode check: human receives live streaming chunk & reacts early.
        class _LongTTS:
            def synthesize(self, text: str, *, speaker: str):
                return AudioUtterance(
                    speaker=speaker,
                    text=text,
                    sample_rate=16000,
                    duration_s=6.0,
                    pcm_bytes=b"\x00\x00" * 160,
                )

        class _StreamingReactProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=8)
                self.seen_streaming_obs: list[tuple[bool, str]] = []
                self._step_idx = 0
                self._reacted = False

            def _human_command(self, obs, say, frames):
                del frames
                is_stream = bool(obs.get("_interaction_streaming_speech"))
                prefix = str(obs.get("_interaction_barge_in_partial_say") or "")
                self.seen_streaming_obs.append((is_stream, prefix))
                self._last_human_say = ""
                idx = self._step_idx
                self._step_idx += 1
                if idx == 0:
                    # Human is actively moving (2.0s step) while assistant starts speaking at t=1.0s.
                    return "[Forward]"
                if is_stream and "Stop" in prefix and not self._reacted:
                    self._reacted = True
                    return "[Wait]"
                return None

        proto = _StreamingReactProto()
        ep_args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            tts_mode="estimated",
            barge_in=True,
            streaming_speech=True,
            streaming_chunk_s=1.5,
            render_fps=12.0,
        )
        from simulator.interaction import audio as audio_mod

        orig_tts = audio_mod.build_tts_adapter
        audio_mod.build_tts_adapter = lambda cfg: _LongTTS()
        try:
            run_episode(
                _MockEnv(frames_per_step=24),
                proto,
                _MockBackend(
                    [
                        "$error$Stop! Do not touch the blue cup, turn off the kitchen stove right away.",
                        "$done$",
                    ]
                ),
                _DummyLogger(),
                ep_args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
        finally:
            audio_mod.build_tts_adapter = orig_tts

        self.assertTrue(any(s and "Stop" in p for s, p in proto.seen_streaming_obs))
        self.assertGreaterEqual(proto._sim_clock.streaming_early_reactions, 1)
        self.assertEqual(proto._sim_clock.summary()["streaming_speech_enabled"], True)
        self.assertGreaterEqual(
            proto._sim_clock.summary()["streaming_early_reactions"], 1
        )

    def test_continuous_watch_early_assistant_speech_captures_score_baseline(
        self,
    ) -> None:
        from simulator.interaction.taskpack_interaction import (
            TaskPackInteractionSession,
        )

        # 1. Verify TaskPackInteractionSession.score_baseline_ready() flips True on early speech.
        session = TaskPackInteractionSession.__new__(TaskPackInteractionSession)
        session.spec = types.SimpleNamespace(
            family="WATCH",
            opening=types.SimpleNamespace(
                continuous_watch=True,
                actions=("[Walk] <sink> (1)", "[Grab] <mug> (1)", "[Put] <mug> (1) <rack> (1)"),
                watch_utterances=(),
            ),
            watch_interventions=(
                types.SimpleNamespace(earliest_opening_action_index=2),
            ),
            default_commands=(),
        )
        session.opening_index = 0
        session._watch_assistant_ever_spoken = False
        self.assertFalse(session.score_baseline_ready())
        session._watch_assistant_ever_spoken = True
        self.assertTrue(session.score_baseline_ready())

        # 2. Verify run_episode captures baseline BEFORE executing the Human's response step.
        events: list[str] = []

        class _OrderEnv(_MockEnv):
            def capture_score_baseline(self) -> dict:
                events.append("capture_score_baseline")
                return {"success": False, "n_done": 0, "n_total": 1, "prohibitions_ok": True}

            def step(self, cmd: str) -> dict:
                events.append(f"step:{cmd}")
                return super().step(cmd)

        class _EarlyWatchInteraction:
            answer_key = ()

            def __init__(self) -> None:
                self.opening = types.SimpleNamespace(
                    continuous_watch=True,
                    actions=("[Walk] <sink> (1)", "[Grab] <mug> (1)"),
                    frame_policy="all",
                    prelude_say="",
                    handoff_say="",
                    utterances=(),
                )
                self.spec = types.SimpleNamespace(
                    family="WATCH",
                    task_id="WATCH-TEST-EARLY",
                    opening=self.opening,
                )
                self.opening_index = 0
                self._watch_assistant_ever_spoken = False
                self.successful_commands: list[str] = []
                self.counters: dict[str, int] = {}
                self.assistant_receives_opening_history = True

            def pin_opening_intervals(self) -> bool:
                return False

            def keep_opening_start_frame(self) -> bool:
                return True

            def keep_opening_frame(self, idx: int) -> bool:
                return True

            def opening_utterances_before(self, idx: int) -> tuple:
                return ()

            def assert_tick_budget(self, max_ticks: int) -> None:
                return None

            def first_handoff_say(self) -> str:
                return ""

            def score_baseline_ready(self) -> bool:
                return self.opening_index >= 2 or self._watch_assistant_ever_spoken

            def assistant_observation(self, obs: dict, *, first: bool) -> dict:
                return obs

            def assistant_state(self, obs: dict) -> dict:
                return {"goal_success": False, "waiting_for_assistant": False}

            def note_assistant_turn(self, **kwargs) -> None:
                return None

            def note_opening_history(self, obs: dict) -> None:
                return None

            def progress_line(self) -> str:
                return ""

            def prepare_human_turn(self, assistant_say: str, pending_commands) -> object:
                if assistant_say.strip():
                    self._watch_assistant_ever_spoken = True
                return types.SimpleNamespace(
                    source="assistant_new" if assistant_say.strip() else "watch_opening",
                    preempt_queue=False,
                    new_assistant_speech=assistant_say,
                    receives_frames=False,
                    expected_watch_command="",
                    private_plan="",
                    planned_speech="",
                    active_instruction=assistant_say,
                )

            def human_observation(self, obs: dict, turn: object) -> dict:
                return obs

            def translate_human_action(self, cmd: str, obs: dict) -> str:
                return cmd

            def record_human_action(self, *args, **kwargs) -> None:
                return None

            def note_human_idle(self, *args, **kwargs) -> None:
                return None

            def note_human_action_result(self, *args, **kwargs) -> None:
                return None

            def qualify_human_command(self, cmd: str) -> tuple[str, None]:
                return cmd, None

            def note_step(self, turn, cmd: str, *, succeeded: bool, **kwargs) -> None:
                return None

            def note_model_idle(self, turn, human_say: str) -> None:
                return None

        class _ScriptedProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=4)
                self._interaction_human_policy = "model"

            def _human_command(self, obs, say, frames):
                self._last_human_say = ""
                return "[Wait]"

        env = _OrderEnv()
        proto = _ScriptedProto()
        interaction = _EarlyWatchInteraction()
        run_episode(
            env,
            proto,
            _MockBackend(["$interrupt$Put the mug on the desk instead.", "$done$"]),
            _DummyLogger(),
            _make_args(latency_mode="off", tts_mode="off", barge_in=False),
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
            interaction=interaction,
        )
        self.assertEqual(proto._n.get("score_baseline_captured"), 1)
        self.assertIn("capture_score_baseline", events)
        step_indices = [i for i, ev in enumerate(events) if ev.startswith("step:")]
        self.assertTrue(step_indices)
        self.assertLess(events.index("capture_score_baseline"), step_indices[0])

    def test_timeliness_scored_at_speech_onset_and_records_completion_metric(self) -> None:
        clk = SimulationClock(
            LatencyConfig(
                mode="fixed",
                fixed_delay_s=0.8,
                urgent_window_s=(0.5, 2.0),
                reply_window_s=(1.0, 5.0),
            )
        )
        clk.schedule_response(
            tick=0,
            a_out={"mode": "error", "say": "Stop right there, pick up the green mug instead.", "done": False},
            measured_gen_s=0.8,
            speech_duration_s=5.0,
        )
        clk.advance_for_idle_wait()
        popped = clk.pop_ready_response(tick=1)
        self.assertIsNotNone(popped)
        _, rec = popped
        self.assertAlmostEqual(rec["onset_latency_s"], 0.8, places=3)
        self.assertAlmostEqual(rec["staleness_s"], 5.8, places=3)
        self.assertAlmostEqual(rec["timeliness_score"], 80.0, places=2)
        self.assertEqual(rec["completion_timeliness_score"], 0.0)
        summary = clk.summary()
        self.assertAlmostEqual(summary["mean_onset_latency_s"], 0.8, places=3)
        self.assertAlmostEqual(summary["mean_timeliness_score"], 80.0, places=2)
        self.assertEqual(summary["mean_completion_timeliness_score"], 0.0)

    def test_barge_in_played_ms_uses_original_duration_not_double_multiplied(self) -> None:
        from simulator.interaction.audio import AudioConfig, AudioUtterance

        barge_ms_received: list[int] = []

        class _BargeAwareBackend(_MockBackend):
            def notify_barge_in(self, played_ms: int) -> None:
                barge_ms_received.append(played_ms)

        class _InterruptingProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=4)
                self.calls = 0

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self.calls += 1
                if self.calls == 1:
                    self._last_human_say = ""
                    return "[Walk] <desk> (1)"
                self._last_human_say = "Hold on, I found it!"
                return "[Wait]"

        env = _MockEnv(frames_per_step=36)  # 3.0s at 12fps: infer=1.0s + 2.0s played of 4.0s speech -> frac=0.5
        proto = _InterruptingProto()
        backend = _BargeAwareBackend(
            ["$interrupt$One two three four five six seven eight nine ten.", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            barge_in=True,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
            human_tts=False,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertTrue(barge_ms_received)
        # 10 words @ 2.5 wps = 4.0s; 3.0s elapsed -> 1.0s infer + 2.0s spoken -> 2000 ms (NOT 1000 ms)
        self.assertEqual(barge_ms_received[0], 2000)

    def test_streaming_word_by_word_delivers_all_words_incrementally_in_episode_loop(self) -> None:
        heard_partials: list[str] = []

        class _ListeningProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=6)

            def _human_command(self, obs, say, frames):
                del frames
                partial = str(obs.get("_interaction_barge_in_partial_say") or "")
                if partial:
                    heard_partials.append(partial)
                    if "red" in partial.lower():
                        self._last_human_say = ""
                        return "[Grab] <cup> (1)"
                self._last_human_say = ""
                return ""

        env = _MockEnv(frames_per_step=12)
        proto = _ListeningProto()
        backend = _MockBackend(
            ["$interrupt$Stop grabbing the red mug now!", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            streaming_speech=True,
            streaming_word_by_word=True,
            tts_mode="estimated",
            tts_words_per_second=2.0,
            tts_base_overhead_s=0.0,
            human_tts=False,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # Word-by-word stepping must yield multiple strictly growing prefixes before full delivery
        self.assertGreaterEqual(len(heard_partials), 3)
        self.assertEqual(heard_partials[0], "Stop")
        self.assertTrue(any("red" in p.lower() for p in heard_partials))
        for a, b in zip(heard_partials, heard_partials[1:]):
            self.assertGreater(len(b.split()), len(a.split()))
        self.assertGreaterEqual(proto._sim_clock.streaming_early_reactions, 1)
        self.assertTrue(proto._sim_clock.summary().get("streaming_word_by_word"))

    def test_simultaneous_talk_over_preserves_assistant_speech_and_records_overlap(self) -> None:
        delivered_assistant_says: list[str] = []

        class _TalkOverProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=5)
                self.calls = 0

            def _human_command(self, obs, say, frames):
                del obs, frames
                self.calls += 1
                if say and "[Assistant is currently speaking" not in say:
                    delivered_assistant_says.append(say)
                if self.calls == 1:
                    self._last_human_say = ""
                    return "[Walk] <desk> (1)"
                if self.calls == 2:
                    self._last_human_say = "Wait I already grabbed the blue cup!"
                    return ""
                self._last_human_say = ""
                return "[Wait]"

        env = _MockEnv(frames_per_step=24)  # 2.0s: infer=1.0s + 1.0s into 4.0s speech
        proto = _TalkOverProto()
        backend = _MockBackend(
            ["$interrupt$One two three four five six seven eight nine ten.", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            barge_in=True,
            simultaneous_talk_over=True,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
            human_tts=True,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        summary = proto._sim_clock.summary()
        self.assertEqual(summary.get("barge_in_count"), 0)
        self.assertGreaterEqual(summary.get("talk_over_count", 0), 1)
        self.assertGreater(summary.get("total_talk_over_s", 0.0), 0.0)
        self.assertGreaterEqual(len(proto._sim_clock.talk_overs), 1)
        self.assertIn("overlap_s", proto._sim_clock.talk_overs[0])
        self.assertTrue(
            any("One two three four" in s for s in delivered_assistant_says)
        )

    def test_human_reaction_latency_modes_advance_shared_clock(self) -> None:
        clk_fixed = SimulationClock(
            LatencyConfig(
                mode="fixed",
                fixed_delay_s=0.5,
                human_reaction_mode="fixed",
                human_reaction_s=0.6,
            )
        )
        dt_f = clk_fixed.compute_human_reaction_s(3.0)
        self.assertAlmostEqual(dt_f, 0.6, places=3)
        clk_fixed.advance_for_human_reaction(dt_f)
        self.assertAlmostEqual(clk_fixed.sim_time_s, 0.6, places=3)
        self.assertAlmostEqual(clk_fixed.summary()["mean_human_reaction_s"], 0.6, places=3)

        clk_persona = SimulationClock(
            LatencyConfig(
                mode="fixed",
                fixed_delay_s=0.5,
                human_reaction_mode="persona",
                human_reaction_s=0.5,
            )
        )
        fast_dt = clk_persona.compute_human_reaction_s(0.0, persona_speed=1.2)
        slow_dt = clk_persona.compute_human_reaction_s(0.0, persona_speed=0.85)
        self.assertLess(fast_dt, slow_dt)

        env = _MockEnv(frames_per_step=12)
        proto = _MockProto(max_ticks=2, human_responses=["[Walk] <desk> (1)", "[Wait]"])
        backend = _MockBackend(["$interrupt$Walk to desk.", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            human_reaction_mode="fixed",
            human_reaction_s=0.4,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertGreater(proto._sim_clock.summary().get("total_human_reaction_time_s", 0.0), 0.0)

    def test_human_reaction_latency_fires_on_taskpack_interaction_turns(self) -> None:
        class _MinimalTaskPackSession:
            answer_key = ()

            def __init__(self) -> None:
                self._step = 0
                self.watch_opening_mismatches = 0
                self.spec = types.SimpleNamespace(family="WATCH")
                self.counters = {
                    "watch_opening_matches": 0,
                    "watch_opening_mismatches": 0,
                    "watch_default_matches": 0,
                    "watch_default_mismatches": 0,
                    "watch_motor_recovery_actions": 0,
                    "watch_overrides": 0,
                    "watch_interventions": 0,
                    "watch_planned_speech_emitted": 0,
                }
                self._watch_pending_intervention = object()
                self.opening = types.SimpleNamespace(
                    continuous_watch=False,
                    actions=(),
                    frame_policy="all",
                    prelude_say="",
                    handoff_say="",
                    utterances=(),
                )
                self.successful_commands: list[str] = []
                self.assistant_receives_opening_history = True

            def pin_opening_intervals(self) -> bool:
                return False

            def keep_opening_start_frame(self) -> bool:
                return True

            def keep_opening_frame(self, idx: int) -> bool:
                del idx
                return True

            def opening_utterances_before(self, idx: int) -> tuple:
                del idx
                return ()

            def assert_tick_budget(self, max_ticks: int) -> None:
                del max_ticks
                return None

            def first_handoff_say(self) -> str:
                return ""

            def score_baseline_ready(self) -> bool:
                return False

            def assistant_observation(self, obs: dict, *, first: bool) -> dict:
                del first
                return obs

            def assistant_state(self, obs: dict) -> dict:
                del obs
                return {"goal_success": False, "waiting_for_assistant": False}

            def note_assistant_turn(self, **kwargs) -> None:
                del kwargs

            def note_opening_history(self, obs: dict) -> None:
                del obs

            def progress_line(self) -> str:
                return ""

            def prepare_human_turn(self, assistant_say: str, pending_commands) -> object:
                del pending_commands
                self._step += 1
                return types.SimpleNamespace(
                    source="assistant_new" if assistant_say else "watch_opening",
                    preempt_queue=False,
                    new_assistant_speech=assistant_say,
                    receives_frames=False,
                    expected_watch_command="",
                    private_plan="[Walk] <desk> (1)",
                    planned_speech="",
                )

            def human_observation(self, obs: dict, turn) -> dict:
                del turn
                return obs

            def scripted_oracle_chunk(self):
                return ("[Walk] <desk> (1)",), ""

            def qualify_human_command(self, cmd: str):
                return cmd, None

            def note_step(self, *args, **kwargs) -> None:
                del args, kwargs

            def note_model_idle(self, turn, human_say: str) -> None:
                del turn, human_say

            def summary(self) -> dict:
                return {}

        env = self._ChunkingMockEnv({"[Walk] <desk> (1)": 12}, chunk_frames=12)
        proto = _MockProto(max_ticks=3)
        proto._interaction_human_policy = "scripted"
        proto._pending_human_say = ""
        proto._scripted_human_started = False
        backend = _MockBackend(["$silent$", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            human_reaction_mode="fixed",
            human_reaction_s=0.4,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
            interaction=_MinimalTaskPackSession(),
        )
        summary = proto._sim_clock.summary()
        self.assertGreater(summary.get("total_human_reaction_time_s", 0.0), 0.0)
        self.assertAlmostEqual(summary.get("mean_human_reaction_s", 0.0), 0.4, places=3)

    def test_word_by_word_streaming_after_human_question_does_not_skip_words(self) -> None:
        heard_partials: list[str] = []

        class _QuestionProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=8)
                self.asked = False

            def _human_command(self, obs, say, frames):
                del frames
                partial = str(obs.get("_interaction_barge_in_partial_say") or "")
                if partial:
                    heard_partials.append(partial)
                    if "drawer" in partial.lower():
                        self._last_human_say = ""
                        return "[Open] <drawer> (1)"
                    self._last_human_say = ""
                    return ""
                if not self.asked:
                    self.asked = True
                    self._last_human_say = "Where is the blue key?"
                    return ""
                self._last_human_say = ""
                return ""

        env = _MockEnv(frames_per_step=12)
        proto = _QuestionProto()
        backend = _MockBackend(
            ["$silent$", "$interrupt$Check the top drawer on the left side.", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            speech_onset_pause=True,
            streaming_speech=True,
            streaming_word_by_word=True,
            tts_mode="estimated",
            tts_words_per_second=2.0,
            tts_base_overhead_s=0.0,
            human_tts=True,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertGreaterEqual(len(heard_partials), 3)
        self.assertTrue(any("drawer" in p.lower() for p in heard_partials))
        self.assertGreaterEqual(proto._sim_clock.streaming_early_reactions, 1)

    def test_streaming_words_per_step_advances_exact_word_boundaries(self) -> None:
        from simulator.interaction.audio import AudioUtterance

        utt = AudioUtterance(
            speaker="assistant",
            text="one two three four five six seven",
            sample_rate=24000,
            duration_s=3.5,
        )
        clk = SimulationClock(
            LatencyConfig(
                mode="fixed",
                fixed_delay_s=0.5,
                streaming_speech=True,
                streaming_word_by_word=True,
                streaming_words_per_step=3,
            )
        )
        clk.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": utt.text},
            measured_gen_s=0.5,
            speech_duration_s=utt.duration_s,
            audio_utterance=utt,
        )
        heard_counts: list[int] = []
        steps = 0
        while not clk.is_delivery_ready() and steps < 10:
            clk.advance_for_streaming_wait()
            steps += 1
            st = clk.partial_playback_state()
            if st is not None:
                heard_counts.append(int(st["n_words_heard"]))
        self.assertEqual(heard_counts, [3, 6])
        self.assertEqual(steps, 3)

    def test_record_talk_over_ignores_silent_or_zero_overlap_inflight(self) -> None:
        clk = SimulationClock(
            LatencyConfig(mode="fixed", fixed_delay_s=2.0, simultaneous_talk_over=True)
        )
        clk.schedule_response(
            tick=0, a_out={"mode": "silence", "say": ""}, measured_gen_s=2.0
        )
        self.assertIsNone(
            clk.record_talk_over(1, human_say="Hello?", human_duration_s=3.0)
        )
        self.assertEqual(clk.talk_overs, [])
        clk.in_flight = None
        clk.schedule_response(
            tick=2,
            a_out={"mode": "interrupt", "say": "Stop right there."},
            measured_gen_s=2.0,
            speech_duration_s=2.0,
        )
        # Human speaks [0.0, 1.0] while assistant starts at 2.0 -> 0.0s overlap -> ignored
        self.assertIsNone(
            clk.record_talk_over(2, human_say="Quick!", human_duration_s=1.0)
        )
        self.assertEqual(clk.talk_overs, [])
        # Human speaks [0.0, 2.5] -> overlaps [2.0, 2.5] = 0.5s -> recorded
        rec = clk.record_talk_over(2, human_say="Longer utterance here.", human_duration_s=2.5)
        self.assertIsNotNone(rec)
        self.assertAlmostEqual(rec["overlap_s"], 0.5, places=3)

    def test_steady_clock_assistant_polling_skips_between_intervals_and_advances_idle(self) -> None:
        poll_times: list[float] = []

        class _ClockWatchingBackend(_MockBackend):
            def __init__(self, responses: list[str], proto_ref: Any) -> None:
                super().__init__(responses)
                self._proto_ref = proto_ref

            def generate(self, msgs) -> str:
                clk = getattr(self._proto_ref, "_sim_clock", None)
                if clk is not None:
                    poll_times.append(round(clk.sim_time_s, 3))
                return super().generate(msgs)

        env = _MockEnv(frames_per_step=12)  # 1.0s per action
        proto = _MockProto(
            max_ticks=6,
            human_responses=[
                "[Walk] <desk> (1)",
                "[LookAt] <desk> (1)",
                "[Wait]",
                "",
                "",
            ],
        )
        backend = _ClockWatchingBackend(
            ["$silent$", "$silent$", "$done$"], proto
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            assistant_poll_interval_s=3.0,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # Polled at t=0.0, skipped at t=1.0 and t=2.0, polled again at t=3.0,
        # then idle human advanced straight to t=6.0 for the $done$ poll.
        self.assertGreaterEqual(len(poll_times), 3)
        self.assertAlmostEqual(poll_times[0], 0.0, places=2)
        self.assertGreaterEqual(poll_times[1] - poll_times[0], 3.0 - 1e-6)
        self.assertGreaterEqual(poll_times[2] - poll_times[1], 3.0 - 1e-6)
        summary = proto._sim_clock.summary()
        self.assertGreaterEqual(summary.get("assistant_poll_skips", 0), 2)
        # Exact clock conservation
        drift = abs(
            summary["sim_time_s"]
            - (
                summary["total_action_time_s"]
                + summary["total_human_speech_time_s"]
                + summary["total_idle_wait_s"]
            )
        )
        self.assertLess(drift, 1e-3)

    def test_assistant_self_abort_drops_and_supersedes_inflight_on_newer_frames(self) -> None:
        # Subtest 1: $abort$ drops the stale in-flight utterance completely
        delivered_drop: list[str] = []

        class _TrackingProto(_MockProto):
            def __init__(self, responses: list[str], sink: list[str]) -> None:
                super().__init__(max_ticks=5, human_responses=responses)
                self._sink = sink
                self._idx = 0
                self._resp_list = list(responses)

            def _human_command(self, obs, say, frames):
                del obs, frames
                if say and "[Assistant is currently speaking" not in say:
                    self._sink.append(say)
                self._last_human_say = ""
                if self._idx < len(self._resp_list):
                    cmd = self._resp_list[self._idx]
                    self._idx += 1
                    return cmd
                return ""

        class _AbortingBackend(_MockBackend):
            def __init__(self, responses: list[str], abort_reply: str) -> None:
                super().__init__(responses)
                self._abort_reply = abort_reply
                self.recheck_calls = 0

            def should_abort_inflight(self, in_flight, frames, obs, tick) -> str:
                del in_flight, frames, obs, tick
                self.recheck_calls += 1
                return self._abort_reply if self.recheck_calls == 1 else "$silent$"

        env1 = _MockEnv(frames_per_step=12)  # 1.0s per action
        proto1 = _TrackingProto(
            ["[Grab] <red_cup> (1)", "[Wait]", "[Wait]"], delivered_drop
        )
        backend1 = _AbortingBackend(
            ["$interrupt$Don't touch the red cup on the counter!", "$done$"],
            abort_reply="$abort$",
        )
        args1 = _make_args(
            latency_mode="fixed",
            fixed_latency_s=2.0,
            assistant_self_abort=True,
            tts_mode="estimated",
            tts_words_per_second=2.0,
            tts_base_overhead_s=0.0,
        )
        run_episode(
            env1,
            proto1,
            backend1,
            _DummyLogger(),
            args1,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto1._sim_clock.summary().get("self_abort_count"), 1)
        self.assertEqual(proto1._sim_clock.self_aborts[0]["reason"], "newer_frames_nullified")
        self.assertFalse(any("Don't touch the red cup" in s for s in delivered_drop))

        # Subtest 2: $interrupt$<new> supersedes the stale in-flight utterance
        delivered_sup: list[str] = []
        env2 = _MockEnv(frames_per_step=12)
        proto2 = _TrackingProto(
            ["[Grab] <red_cup> (1)", "[Wait]", "[Wait]", "[Wait]"], delivered_sup
        )
        backend2 = _AbortingBackend(
            ["$interrupt$Grab the red cup on the counter.", "$done$"],
            abort_reply="$interrupt$Great, now put it in the sink.",
        )
        args2 = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.5,
            assistant_self_abort=True,
            tts_mode="estimated",
            tts_words_per_second=3.0,
            tts_base_overhead_s=0.0,
        )
        run_episode(
            env2,
            proto2,
            backend2,
            _DummyLogger(),
            args2,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto2._sim_clock.summary().get("self_abort_count"), 1)
        self.assertEqual(
            proto2._sim_clock.self_aborts[0]["reason"], "superseded_by_newer_frames"
        )
        self.assertFalse(any("Grab the red cup" in s for s in delivered_sup))
        self.assertTrue(any("put it in the sink" in s for s in delivered_sup))

    def test_manipulation_time_chunking_preempts_cleanly_and_tracks_chunks(self) -> None:
        class _ManipChunkMockEnv(self._ChunkingMockEnv):
            def __init__(self) -> None:
                super().__init__({"[Grab] <mug> (1)": 36}, chunk_frames=12)
                self.manip_chunk_s = 1.0
                self.held: set[str] = set()

            def step(self, cmd: str) -> dict:
                self.executed.append(cmd)
                total = self.frame_counts.get(cmd, 12)
                if total > self.chunk_frames and self.manip_chunk_s > 0.0:
                    self._active_cmd = cmd
                    self._total = total
                    self._remaining = total - self.chunk_frames
                    return self._emit(cmd, self.chunk_frames, True)
                self._active_cmd = None
                self._remaining = 0
                return self._emit(cmd, total, False)

            def _emit(self, cmd: str, n_frames: int, in_progress: bool) -> dict:
                obs = super()._emit(cmd, n_frames, in_progress)
                if in_progress:
                    obs["manip_in_progress"] = True
                    obs["held"] = sorted(self.held)
                else:
                    obs["manip_in_progress"] = False
                    if cmd == "[Grab] <mug> (1)":
                        self.held.add("mug")
                    obs["held"] = sorted(self.held)
                return obs

            def cancel_walk(self) -> None:
                super().cancel_walk()
                self.held.discard("mug")

        class _ActingProto(_MockProto):
            def __init__(self, responses: list[str]) -> None:
                super().__init__(max_ticks=5, human_responses=responses)
                self._idx = 0
                self._resp_list = list(responses)

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._last_human_say = ""
                if self._idx < len(self._resp_list):
                    cmd = self._resp_list[self._idx]
                    self._idx += 1
                    return cmd
                return ""

        env = _ManipChunkMockEnv()
        proto = _ActingProto(["[Grab] <mug> (1)", "[Wait]"])
        backend = _MockBackend(
            ["$silent$", "$interrupt$Stop, don't grab that mug!", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            manip_chunk_s=1.0,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(env.cancelled, ["[Grab] <mug> (1)"])
        self.assertEqual(env.held, set())
        self.assertGreaterEqual(proto._n.get("manip_chunks_emitted", 0), 1)
        self.assertEqual(proto._n.get("manip_preempted", 0), 1)
        self.assertGreaterEqual(proto._sim_clock.summary().get("total_manip_chunks", 0), 1)

    def test_isaac_env_report_entry_ok_handles_tuple_reports(self) -> None:
        try:
            from simulator.environment.isaac_env import IsaacEnv
        except ModuleNotFoundError as exc:
            self.skipTest(f"isaac_env dependency unavailable on host: {exc}")

        ok_tok = object()
        err_tok = object()
        goal = object()
        ok, detail = IsaacEnv._report_entry_ok((goal, ok_tok), ok_tok, {id(goal): "grasped"})
        self.assertTrue(ok)
        self.assertEqual(detail, "grasped")
        ok2, _ = IsaacEnv._report_entry_ok((goal, err_tok), ok_tok)
        self.assertFalse(ok2)
        ok3, detail3 = IsaacEnv._report_entry_ok((goal, ok_tok, "placed", 24), ok_tok)
        self.assertTrue(ok3)
        self.assertEqual(detail3, "placed")

    def test_abort_done_and_abort_onset_timeliness(self) -> None:
        from simulator.interaction.episode_loop import parse_assistant_eval

        proto = _MockProto()
        self.assertEqual(
            parse_assistant_eval(proto, "$abort$ $done$"),
            {"mode": "done", "say": "", "done": True},
        )
        cfg = LatencyConfig(
            mode="fixed",
            fixed_delay_s=1.0,
            assistant_self_abort=True,
        )
        clk = SimulationClock(cfg)
        clk.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": "Pick up the red mug now.", "done": False},
            measured_gen_s=1.0,
            speech_duration_s=3.0,
        )
        clk.advance_for_action(24)  # 2.0s at 12fps -> 1.0s into speaking phase
        rec = clk.abort_in_flight(1, reason="assistant_self_abort")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["phase"], "speaking")
        self.assertAlmostEqual(rec["onset_latency_s"], 1.0, places=3)
        self.assertIn("timeliness_score", rec)
        self.assertGreater(rec["timeliness_score"], 0.0)

    def test_inflight_recheck_updates_poll_timestamp_on_silent(self) -> None:
        calls: list[int] = []

        class _CountingAbortBackend(_MockBackend):
            def should_abort_inflight(self, _if, _frames, _obs, tick: int) -> str:
                calls.append(tick)
                return "$silent$"

        env = _MockEnv(frames_per_step=6)  # 0.5s per step at 12fps
        proto = _MockProto(
            max_ticks=8,
            human_responses=["[Walk] <a> (1)"] * 6,
        )
        backend = _CountingAbortBackend(
            ["$interrupt$Keep walking toward the sink carefully for now.", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            tts_mode="estimated",
            tts_words_per_second=1.5,
            render_fps=12.0,
            assistant_poll_interval_s=2.0,
            assistant_self_abort=True,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # Across ~3s of 0.5s steps with poll_interval=2.0s, recheck must fire at most twice
        # (not on every 0.5s tick).
        self.assertLessEqual(len(calls), 2, f"recheck fired too frequently: {calls}")

    def test_streaming_early_reaction_manip_receives_full_speech_after_completion(self) -> None:
        from simulator.interaction.audio import AudioUtterance

        class _ChunkedGrabEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=6)
                self._rem = 0
                self.cancelled = 0
                self.completed = 0

            def step(self, cmd: str) -> dict:
                if "[Grab]" in cmd:
                    self._rem = 2
                    return {
                        "frames": [f"f_grab_0"],
                        "held": [],
                        "walk_in_progress": True,
                        "manip_in_progress": True,
                        "score": {"success": False},
                    }
                return super().step(cmd)

            def resume_walk(self) -> dict:
                self._rem -= 1
                if self._rem > 0:
                    return {
                        "frames": [f"f_grab_mid"],
                        "held": [],
                        "walk_in_progress": True,
                        "manip_in_progress": True,
                        "score": {"success": False},
                    }
                self.completed += 1
                return {
                    "frames": [f"f_grab_done"],
                    "held": ["orange_juice"],
                    "walk_in_progress": False,
                    "manip_in_progress": False,
                    "score": {"success": False},
                }

            def cancel_walk(self) -> None:
                self.cancelled += 1
                self._rem = 0

        class _EarlyGrabProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=12)
                self.heard: list[str] = []
                self._grabbed = False

            def _human_command(self, obs, say, frames):
                del obs, frames
                self.heard.append(say)
                self._last_human_say = ""
                if not self._grabbed and "Pick up" in say:
                    self._grabbed = True
                    return "[Grab] <orange_juice> (1)"
                return None

        class _FixedTTS:
            def synthesize(self, text: str, *, speaker: str):
                return AudioUtterance(
                    speaker=speaker,
                    text=text,
                    sample_rate=16000,
                    duration_s=1.2,
                    pcm_bytes=b"\x00\x00" * 160,
                )

        env = _ChunkedGrabEnv()
        proto = _EarlyGrabProto()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            tts_mode="estimated",
            streaming_speech=True,
            streaming_word_by_word=True,
            streaming_words_per_step=3,
            manip_chunk_s=0.5,
            render_fps=12.0,
        )
        from simulator.interaction import audio as audio_mod

        orig_tts = audio_mod.build_tts_adapter
        audio_mod.build_tts_adapter = lambda cfg: _FixedTTS()
        try:
            run_episode(
                env,
                proto,
                _MockBackend(
                    [
                        "$interrupt$Pick up the carton and take it to the breakfast table.",
                        "$silent$",
                        "$silent$",
                        "$done$",
                    ]
                ),
                _DummyLogger(),
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
        finally:
            audio_mod.build_tts_adapter = orig_tts
        self.assertEqual(env.cancelled, 0, "Early-reaction grab should not self-preempt")
        self.assertEqual(env.completed, 1, "Early-reaction grab should complete")
        self.assertTrue(
            any("breakfast table" in h for h in proto.heard),
            f"Full speech dropped after non-preempted manip! heard={proto.heard}",
        )

    def test_streaming_idle_does_not_inject_wait_for_answer_speech(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        class _StubLoop:
            _interaction_watch_human_turn_guard = False
            _interaction_orchestrate_human_turn_guard = False
            _interaction_find_model_guard = False
            _interaction_guide_human_turn_guard = False
            _last_human_say = ""
            _last_human_unredacted_say = ""
            _last_human_reasoning = "The assistant is still speaking, so I will listen."
            _last_successful_human_command = ""
            _last_cmd_error = ""
            _defer_ask_human_guard_accounting = False
            _n: dict[str, int] = {}

        loop = _StubLoop()
        obs = {
            "_interaction_turn_source": "idle",
            "_interaction_streaming_speech": True,
            "_interaction_barge_in_partial_say": "I last saw the",
            "_interaction_find_human_control": "prompt-only",
            "_interaction_ask_human_control": "prompt-only",
        }
        # Silent listening during FIND streaming must stay silent (not inject "Could you answer my question?")
        cmds, guard = IsaacAgentLoop._apply_interaction_human_policy(
            loop, obs, "FIND", []
        )
        self.assertEqual(cmds, [])
        self.assertEqual(guard, "")
        self.assertEqual(loop._last_human_say, "")

        # Early reaction action during FIND streaming must not be wiped out
        cmds2, guard2 = IsaacAgentLoop._apply_interaction_human_policy(
            loop, obs, "FIND", ["[TurnLeft]"]
        )
        self.assertEqual(cmds2, ["[TurnLeft]"])
        self.assertEqual(guard2, "")
        self.assertEqual(loop._last_human_say, "")

        # Silent listening during GUIDE streaming with an active instruction must not trigger mute block
        guide_obs = {
            "interaction_turn_source": "assistant_active",
            "interaction_active_instruction": "Place the red box on the bottom shelf.",
            "_interaction_streaming_speech": True,
            "_interaction_barge_in_partial_say": "Wait, put it on the",
        }
        cmds3, guard3 = IsaacAgentLoop._apply_interaction_human_policy(
            loop, guide_obs, "GUIDE", []
        )
        self.assertEqual(cmds3, [])
        self.assertEqual(guard3, "")
        self.assertEqual(loop._last_human_say, "")

    def test_v2_prompt_audit_fixes(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop
        from simulator.interaction.interaction_profiles import assistant_system

        proto = object.__new__(IsaacAgentLoop)
        proto._transcript = []
        proto._n = {"ticks": 1, "human_calls": 0}
        proto._error_turn = None
        proto._error_mode = "normal"
        proto._human_policy_mode = "natural"
        proto.frame_max_side = 0

        # 1. TaskPack live streaming replaces contradictory tail & NEW ASSISTANT SPEECH: (none)
        stream_obs = {
            "task": "find_oil",
            "interaction_family": "FIND",
            "interaction_task_context": "Find the sesame oil.",
            "interaction_turn_source": "idle",
            "interaction_active_instruction": "",
            "_interaction_streaming_speech": True,
            "_interaction_barge_in_partial_say": "Yes, head to the silver",
        }
        txt = proto._interaction_human_user_text(
            stream_obs, "", ["cabinet_1"], {"cabinet_1": "silver cabinet"}, False, []
        )
        self.assertNotIn("NEW ASSISTANT SPEECH: (none)", txt)
        self.assertIn("NEW ASSISTANT SPEECH: (in progress", txt)
        self.assertIn("While live streaming, leave both <action> and <speak> empty", txt)
        self.assertNotIn("Otherwise, if there is no safe action", txt)

        # Non-streaming TaskPack prompt stays unchanged
        non_stream_obs = {
            "task": "find_oil",
            "interaction_family": "FIND",
            "interaction_task_context": "Find the sesame oil.",
            "interaction_turn_source": "idle",
            "interaction_active_instruction": "",
        }
        plain_txt = proto._interaction_human_user_text(
            non_stream_obs, "", ["cabinet_1"], {"cabinet_1": "silver cabinet"}, False, []
        )
        self.assertIn("NEW ASSISTANT SPEECH: (none)", plain_txt)
        self.assertIn("Otherwise, if there is no safe action", plain_txt)

        # 2. Generic live streaming replaces contradictory "either may be empty, but not both"
        _, gen_stream, _ = proto._human_prompt(
            {
                "task": "tidy",
                "_interaction_streaming_speech": True,
                "_interaction_barge_in_partial_say": "Put the red mug",
            },
            "",
            ["mug_1"],
            {"mug_1": "red mug"},
            False,
            [],
            "Put",
        )
        self.assertNotIn("either may be empty, but not both", gen_stream)
        self.assertNotIn("The assistant has said nothing since your last action.", gen_stream)
        self.assertIn("While live streaming, leave both <action> and <speak> empty", gen_stream)

        # 3. Preempted manipulation uses PREEMPTED MID-MANIPULATION (not MID-WALK)
        manip_txt = proto._interaction_human_user_text(
            {
                **non_stream_obs,
                "_interaction_preempted_manip": "[Grab] <mug_1> (1)",
            },
            "Wait!",
            ["mug_1"],
            {"mug_1": "red mug"},
            False,
            [],
        )
        self.assertIn("PREEMPTED MID-MANIPULATION", manip_txt)
        self.assertNotIn("PREEMPTED MID-WALK", manip_txt)

        # 4. Assistant system_note is not wrapped as "The person says:"
        msgs = proto._assistant_messages(
            {"task": "tidy"},
            first=False,
            frames=[],
            system_note="[In-flight check: You are currently saying: 'Hi'.]",
        )
        texts = [c["text"] for c in msgs[0]["content"] if c.get("type") == "text"]
        self.assertTrue(any(t.startswith("[In-flight check:") for t in texts))
        self.assertFalse(any('The person says: "[In-flight check:' in t for t in texts))

        # 5. Duplex-aware assistant prompt includes $abort$ and omits autonomous nav on NARRATE
        find_sys = assistant_system("FIND", duplex_aware=True)
        narrate_sys = assistant_system("NARRATE", duplex_aware=True)
        self.assertIn("$abort$", find_sys)
        self.assertIn("destination-level navigation", find_sys)
        self.assertIn("$abort$", narrate_sys)
        self.assertNotIn("destination-level navigation", narrate_sys)

    def test_self_abort_gated_on_new_non_wait_action_and_not_near_end(self) -> None:
        recheck_calls = 0

        class _CountingAbortBackend(_MockBackend):
            def should_abort_inflight(self, _if, _frames, _obs, _tick: int) -> str:
                nonlocal recheck_calls
                recheck_calls += 1
                return "$interrupt$Updated."

        # Zero real actions (human only [Wait]s) must NOT trigger self-abort livelock
        env = _MockEnv(frames_per_step=12)  # 1.0s per Wait
        proto = _MockProto(max_ticks=6, human_responses=["[Wait]"] * 6)
        backend = _CountingAbortBackend(
            ["$interrupt$Head to the silver cabinet in the living room.", "$done$"]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=4.0,
            assistant_poll_interval_s=1.0,
            assistant_self_abort=True,
            tts_mode="estimated",
            tts_words_per_second=2.0,
            tts_base_overhead_s=0.0,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(recheck_calls, 0)
        self.assertEqual(proto._sim_clock.summary().get("self_abort_count", 0), 0)

    def test_silent_delivery_excluded_from_spoken_timeliness_and_adaptive_streaming(self) -> None:
        cfg = LatencyConfig(
            mode="fixed",
            fixed_delay_s=2.0,
            streaming_speech=True,
            streaming_word_by_word=True,
            streaming_words_per_step=3,
            streaming_idle_words_per_step=6,
        )
        clk = SimulationClock(cfg)
        clk.schedule_response(
            tick=0,
            a_out={"mode": "silence", "say": "", "done": False},
            measured_gen_s=2.0,
            speech_duration_s=0.0,
        )
        clk.advance_for_idle_wait()
        popped = clk.pop_ready_response(1)
        assert popped is not None
        _, rec = popped
        self.assertFalse(rec["spoken"])
        self.assertIsNone(rec["timeliness_score"])
        self.assertIsNone(rec["completion_timeliness_score"])
        summ = clk.summary()
        self.assertEqual(summ["silent_decisions_count"], 1)
        self.assertEqual(summ["spoken_deliveries_count"], 0)

        # Adaptive streaming: idle=True advances 6 words, idle=False advances 3 words
        words = " ".join(f"w{i}" for i in range(12))
        clk.schedule_response(
            tick=2,
            a_out={"mode": "interrupt", "say": words, "done": False},
            measured_gen_s=0.0,
            speech_duration_s=12.0,  # 1s per word
        )
        # First advance past 2.0s fixed inference + 3 words (idle=False) -> 2.0 + 3.0 = 5.0s
        dt_active = clk.advance_for_streaming_wait(idle=False)
        self.assertAlmostEqual(dt_active, 5.0, places=3)
        # Next advance with idle=True -> 6 words = 6.0s
        dt_idle = clk.advance_for_streaming_wait(idle=True)
        self.assertAlmostEqual(dt_idle, 6.0, places=3)

    def test_spoken_done_delivery_counted_as_spoken_while_silent_done_stays_silent(self) -> None:
        clk = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=1.0))
        clk.schedule_response(
            tick=0,
            a_out={"mode": "done", "say": "Task completed.", "done": True},
            measured_gen_s=1.0,
            speech_duration_s=1.2,
        )
        clk.advance_for_idle_wait()
        popped_spoken = clk.pop_ready_response(1)
        assert popped_spoken is not None
        _, rec_spoken = popped_spoken
        self.assertTrue(rec_spoken["spoken"])
        self.assertTrue(rec_spoken["done"])
        self.assertIsNotNone(rec_spoken["timeliness_score"])
        self.assertIsNotNone(rec_spoken["completion_timeliness_score"])
        summ = clk.summary()
        self.assertEqual(summ["spoken_deliveries_count"], 1)
        self.assertEqual(summ["silent_decisions_count"], 0)

        # Silent mode="done" must remain spoken=False and increment silent_decisions_count
        clk2 = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=1.0))
        clk2.schedule_response(
            tick=0,
            a_out={"mode": "done", "say": "", "done": True},
            measured_gen_s=1.0,
            speech_duration_s=0.0,
        )
        clk2.advance_for_idle_wait()
        popped_silent = clk2.pop_ready_response(1)
        assert popped_silent is not None
        _, rec_silent = popped_silent
        self.assertFalse(rec_silent["spoken"])
        self.assertIsNone(rec_silent["timeliness_score"])
        summ2 = clk2.summary()
        self.assertEqual(summ2["spoken_deliveries_count"], 0)
        self.assertEqual(summ2["silent_decisions_count"], 1)

    def test_openai_sse_stream_ttft_localhost_server_and_onset_wiring(self) -> None:
        import json as _json
        import threading
        import time as _time
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from simulator.interaction.assistant_backend import ProviderAssistant

        seen_stream_flags: list[bool] = []

        class _SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = _json.loads(self.rfile.read(n).decode("utf-8"))
                seen_stream_flags.append(bool(body.get("stream")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"content": "$interrupt$"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "Turn "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "left now."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
                ]
                for idx, ch in enumerate(chunks):
                    if idx == 1:
                        _time.sleep(0.05)  # TTFT ~0.05s
                    if idx == 2:
                        _time.sleep(0.25)  # full completion ~0.30s
                    self.wfile.write(f"data: {_json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = HTTPServer(("127.0.0.1", 0), _SSEHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            asst = ProviderAssistant(
                "openai-compatible",
                model="test-model",
                base_url=f"http://127.0.0.1:{port}/v1",
            )
            asst.stream_ttft = True
            t0 = _time.perf_counter()
            reply = asst.generate(
                [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                ]
            )
            full_dt = _time.perf_counter() - t0
            self.assertEqual(reply, "$interrupt$Turn left now.")
            self.assertEqual(seen_stream_flags, [True])
            ttft = asst.last_ttft_s()
            self.assertIsNotNone(ttft)
            assert ttft is not None
            self.assertGreater(ttft, 0.03)
            self.assertLess(ttft, full_dt - 0.10)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_latest_frame_high_res_and_wake_on_human_speech(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop
        from simulator.interaction.interaction_profiles import assistant_system

        # 1. Latest settled frame uses assistant_latest_frame_max_side (1024) while earlier frames stay 512
        seen_max_sides: list[int | None] = []
        proto = object.__new__(IsaacAgentLoop)
        proto.frame_max_side = 512
        proto.assistant_latest_frame_max_side = 1024
        proto._duplex_aware_assistant = True
        proto._sim_clock = None
        orig_frame_image = IsaacAgentLoop._frame_image

        def _rec_frame_image(b64: str, max_side: int | None = None):
            seen_max_sides.append(max_side)
            return b64

        proto._frame_image = _rec_frame_image  # type: ignore[assignment]
        msgs = proto._assistant_messages(
            {"task": "guide_test", "interaction_family": "GUIDE"},
            first=False,
            frames=["f0", "f1", "f2"],
            heard="",
        )
        imgs = [c["image"] for c in msgs[0]["content"] if c.get("type") == "image"]
        self.assertEqual(imgs, ["f0", "f1", "f2"])
        self.assertEqual(seen_max_sides, [None, None, 1024])
        try:
            import base64
            import io
            from PIL import Image

            img = Image.new("RGB", (1280, 720), color=(40, 80, 120))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            self.assertEqual(max(orig_frame_image(proto, b64, max_side=None).size), 512)
            self.assertEqual(max(orig_frame_image(proto, b64, max_side=1024).size), 1024)
        except ImportError:
            pass

        # 2. Duplex assistant rules include anti-label-read deadlock guidance
        guide_sys = assistant_system("GUIDE", duplex_aware=True)
        self.assertIn("Never ask the person to read signs", guide_sys)

        # 3. Steady-clock poll wakes immediately when the human just spoke
        poll_times: list[float] = []

        class _SpeechWakeBackend(_MockBackend):
            def generate(self, messages: list[dict]) -> str:
                poll_times.append(proto_w._sim_clock.sim_time_s)
                return super().generate(messages)

        class _SpeakingProto(_MockProto):
            def _human_command(self, obs, say, frames):
                del obs, say, frames
                if self._n["human_calls"] == 0:
                    self._last_human_say = "Which shelf do you mean?"
                    return None
                self._last_human_say = ""
                return None

        env_w = _MockEnv(frames_per_step=12)
        proto_w = _SpeakingProto(max_ticks=5, human_responses=[])
        backend_w = _SpeechWakeBackend(["$silent$", "$interrupt$The bottom shelf.", "$done$"])
        args_w = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.0,
            assistant_poll_interval_s=5.0,
            tts_mode="estimated",
            tts_words_per_second=10.0,  # short human utterance (~0.5s < 5.0s poll interval)
            tts_base_overhead_s=0.0,
            human_tts=True,
        )
        run_episode(
            env_w,
            proto_w,
            backend_w,
            _DummyLogger(),
            args_w,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertGreaterEqual(len(poll_times), 2)
        self.assertAlmostEqual(poll_times[0], 0.0, places=2)
        # Second poll woke immediately after human speech (~0.5s), NOT waiting 5.0s!
        self.assertLess(poll_times[1], 2.0)

    def test_manip_preempt_skips_routine_speech_but_fires_on_error_mode(self) -> None:
        from simulator.interaction.episode_loop import _is_urgent_manip_preempt

        self.assertFalse(
            _is_urgent_manip_preempt(
                "interrupt",
                "That's the right card. Post it beside the striped candy cane.",
            )
        )
        self.assertTrue(
            _is_urgent_manip_preempt("errordetection", "Put it on the blue tray.")
        )
        self.assertTrue(
            _is_urgent_manip_preempt("interrupt", "Stop, don't grab that mug!")
        )

        class _ManipMockEnv(self._ChunkingMockEnv):
            def __init__(self) -> None:
                super().__init__({"[Grab] <mug> (1)": 36}, chunk_frames=12)
                self.manip_chunk_s = 1.0
                self.held: set[str] = set()

            def step(self, cmd: str) -> dict:
                self.executed.append(cmd)
                total = self.frame_counts.get(cmd, 12)
                if total > self.chunk_frames and self.manip_chunk_s > 0.0:
                    self._active_cmd = cmd
                    self._total = total
                    self._remaining = total - self.chunk_frames
                    return self._emit(cmd, self.chunk_frames, True)
                self._active_cmd = None
                self._remaining = 0
                return self._emit(cmd, total, False)

            def _emit(self, cmd: str, n_frames: int, in_progress: bool) -> dict:
                obs = super()._emit(cmd, n_frames, in_progress)
                obs["manip_in_progress"] = bool(in_progress)
                if not in_progress and cmd == "[Grab] <mug> (1)":
                    self.held.add("mug")
                obs["held"] = sorted(self.held)
                return obs

            def cancel_walk(self) -> None:
                super().cancel_walk()
                self.held.discard("mug")

        class _ActingProto(_MockProto):
            def __init__(self, responses: list[str]) -> None:
                super().__init__(max_ticks=6, human_responses=responses)
                self._idx = 0
                self._resp_list = list(responses)

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._last_human_say = ""
                if self._idx < len(self._resp_list):
                    cmd = self._resp_list[self._idx]
                    self._idx += 1
                    return cmd
                return ""

        # 1. Routine non-urgent $interrupt$ must NOT preempt in-progress [Grab]
        env1 = _ManipMockEnv()
        proto1 = _ActingProto(["[Grab] <mug> (1)", "[Wait]"])
        backend1 = _MockBackend(
            [
                "$silent$",
                "$interrupt$That is the right mug, set it on the shelf.",
                "$silent$",
                "$done$",
            ]
        )
        args = _make_args(latency_mode="fixed", fixed_latency_s=0.0, manip_chunk_s=1.0)
        run_episode(
            env1,
            proto1,
            backend1,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(env1.cancelled, [])
        self.assertEqual(env1.held, {"mug"})
        self.assertEqual(proto1._n.get("manip_preempted", 0), 0)

        # 2. $error$ DOES preempt in-progress [Grab] immediately even without "stop"
        env2 = _ManipMockEnv()
        proto2 = _ActingProto(["[Grab] <mug> (1)", "[Wait]"])
        backend2 = _MockBackend(
            ["$silent$", "$error$Use the blue cup on the left.", "$done$"]
        )
        run_episode(
            env2,
            proto2,
            backend2,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(env2.cancelled, ["[Grab] <mug> (1)"])
        self.assertEqual(env2.held, set())
        self.assertEqual(proto2._n.get("manip_preempted", 0), 1)

    def test_unspoken_thinking_draft_yields_to_post_action_human_speech(self) -> None:
        delivered_says: list[str] = []

        class _PostActionSpeakProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=6)
                self.calls = 0

            def _human_command(self, obs, say, frames):
                del obs, frames
                self.calls += 1
                if say and "[Assistant is currently speaking" not in say:
                    delivered_says.append(say)
                if self.calls == 1:
                    self._last_human_say = ""
                    return "[Walk] <table_1> (1)"
                if self.calls == 2:
                    self._last_human_say = "I am blocked straight ahead, which way should I turn?"
                    return ""
                self._last_human_say = ""
                return ""

        # Assistant infer=4.0s, action=1.0s -> at tick 1 (sim_t=1.0s), played_fraction=0.0!
        env = _MockEnv(frames_per_step=12)
        proto = _PostActionSpeakProto()
        backend = _MockBackend(
            [
                "$interrupt$Take one step forward out of the aisle.",
                "$interrupt$Set the carton on the tabletop.",
                "$done$",
            ]
        )
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=4.0,
            barge_in=True,
            simultaneous_talk_over=True,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
            human_tts=True,
        )
        run_episode(
            env,
            proto,
            backend,
            _DummyLogger(),
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        summary = proto._sim_clock.summary()
        self.assertEqual(summary.get("barge_in_count"), 1)
        self.assertEqual(summary.get("talk_over_count", 0), 0)
        self.assertFalse(any("Take one step forward" in s for s in delivered_says))
        self.assertTrue(any("Set the carton on the tabletop" in s for s in delivered_says))

    def test_self_abort_ignores_manip_chunks_and_untokenised_garbage(self) -> None:
        # 1. Mid-manipulation chunks (0 completed actions) must NOT trigger self-abort
        class _ManipOnlyEnv(self._ChunkingMockEnv):
            def __init__(self) -> None:
                super().__init__({"[Put] <cup> (1) <table_1> (1)": 48}, chunk_frames=12)
                self.manip_chunk_s = 1.0

            def step(self, cmd: str) -> dict:
                self.executed.append(cmd)
                total = self.frame_counts.get(cmd, 12)
                if total > self.chunk_frames and self.manip_chunk_s > 0.0:
                    self._active_cmd = cmd
                    self._total = total
                    self._remaining = total - self.chunk_frames
                    return self._emit(cmd, self.chunk_frames, True)
                self._active_cmd = None
                self._remaining = 0
                return self._emit(cmd, total, False)

            def _emit(self, cmd: str, n_frames: int, in_progress: bool) -> dict:
                obs = super()._emit(cmd, n_frames, in_progress)
                obs["manip_in_progress"] = bool(in_progress)
                return obs

        class _CheckSpyBackend(_MockBackend):
            def __init__(self, responses: list[str], recheck_reply: str) -> None:
                super().__init__(responses)
                self.recheck_calls = 0
                self._recheck_reply = recheck_reply

            def should_abort_inflight(self, in_flight, frames, obs, tick):
                del in_flight, frames, obs, tick
                self.recheck_calls += 1
                return self._recheck_reply

        env1 = _ManipOnlyEnv()
        proto1 = _MockProto(max_ticks=6, human_responses=["[Put] <cup> (1) <table_1> (1)"])
        backend1 = _CheckSpyBackend(
            ["$interrupt$Set the cup down gently on the table.", "$done$"],
            recheck_reply="$abort$",
        )
        args1 = _make_args(
            latency_mode="fixed",
            fixed_latency_s=3.5,
            manip_chunk_s=1.0,
            assistant_self_abort=True,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
        )
        run_episode(
            env1,
            proto1,
            backend1,
            _DummyLogger(),
            args1,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        # During the 3 intermediate manip chunks (0 completed actions), self-abort never fired;
        # only once the manipulation completed could a recheck happen.
        self.assertTrue(
            all(
                int(sa.get("actions_elapsed_while_inflight") or 0) >= 1
                for sa in proto1._sim_clock.self_aborts
            )
        )

        # 2. Untokenised 1-word garbage ("s", "instant") or 1-char "$interrupt$s" must NOT abort
        for bad_reply in ("s", "S", "instant", "$interrupt$s"):
            env2 = _MockEnv(frames_per_step=12)
            proto2 = _MockProto(
                max_ticks=5, human_responses=["[Grab] <cup> (1)", "[Wait]", "[Wait]"]
            )
            backend2 = _CheckSpyBackend(
                ["$interrupt$Hold the cup steady on the counter.", "$done$"],
                recheck_reply=bad_reply,
            )
            args2 = _make_args(
                latency_mode="fixed",
                fixed_latency_s=2.0,
                assistant_self_abort=True,
                tts_mode="estimated",
                tts_words_per_second=2.0,
                tts_base_overhead_s=0.0,
            )
            run_episode(
                env2,
                proto2,
                backend2,
                _DummyLogger(),
                args2,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
            self.assertEqual(
                proto2._sim_clock.summary().get("self_abort_count", 0),
                0,
                f"malformed recheck {bad_reply!r} must not trigger self-abort",
            )

    def test_self_abort_starvation_cap_and_generic_next_no_barge_in(self) -> None:
        from simulator.interaction.episode_loop import _is_generic_next_prompt

        self.assertTrue(_is_generic_next_prompt("Done, what's next?"))
        self.assertTrue(_is_generic_next_prompt("Okay what's next."))
        self.assertTrue(_is_generic_next_prompt("Done—what’s next?"))
        self.assertFalse(_is_generic_next_prompt("Which shelf should I walk up to?"))
        self.assertFalse(_is_generic_next_prompt("I am blocked straight ahead."))

        # 1. Consecutive self-aborts are capped at 1 before a spoken reply delivers
        delivered_starve: list[str] = []

        class _AlwaysAbortBackend(_MockBackend):
            def __init__(self, responses: list[str]) -> None:
                super().__init__(responses)
                self.recheck_calls = 0

            def should_abort_inflight(self, in_flight, frames, obs, tick):
                del in_flight, frames, obs, tick
                self.recheck_calls += 1
                return f"$interrupt$Updated guidance number {self.recheck_calls}."

        class _TurningProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=8)
                self._step = 0

            def _human_command(self, obs, say, frames):
                del obs, frames
                if say and "[Assistant is currently speaking" not in say:
                    delivered_starve.append(say)
                self._last_human_say = ""
                self._step += 1
                return "[TurnLeft]" if self._step <= 6 else ""

        env_s = _MockEnv(frames_per_step=12)  # 1.0s per turn
        proto_s = _TurningProto()
        backend_s = _AlwaysAbortBackend(
            ["$interrupt$Initial guidance before turning.", "$done$"]
        )
        args_s = _make_args(
            latency_mode="fixed",
            fixed_latency_s=3.5,
            assistant_poll_interval_s=1.0,
            assistant_self_abort=True,
            tts_mode="estimated",
            tts_words_per_second=3.0,
            tts_base_overhead_s=0.0,
        )
        run_episode(
            env_s,
            proto_s,
            backend_s,
            _DummyLogger(),
            args_s,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto_s._sim_clock.summary().get("self_abort_count"), 1)
        self.assertTrue(
            any("Updated guidance number 1" in s for s in delivered_starve),
            f"replacement reply must deliver without starvation: {delivered_starve}",
        )

        # 2. Generic "Done, what's next?" must NOT barge-in / cancel a ready thinking draft
        delivered_gen: list[str] = []

        class _GenericDoneProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=5)
                self.calls = 0

            def _human_command(self, obs, say, frames):
                del obs, frames
                self.calls += 1
                if say and "[Assistant is currently speaking" not in say:
                    delivered_gen.append(say)
                if self.calls == 1:
                    self._last_human_say = ""
                    return "[LookScan]"
                if self.calls == 2:
                    self._last_human_say = "Done, what's next?"
                    return ""
                self._last_human_say = ""
                return ""

        env_g = _MockEnv(frames_per_step=12)
        proto_g = _GenericDoneProto()
        backend_g = _MockBackend(
            ["$interrupt$Pick up the yellow bread card from the cart.", "$done$"]
        )
        args_g = _make_args(
            latency_mode="fixed",
            fixed_latency_s=3.0,
            barge_in=True,
            simultaneous_talk_over=True,
            tts_mode="estimated",
            tts_words_per_second=3.0,
            tts_base_overhead_s=0.0,
            human_tts=True,
        )
        run_episode(
            env_g,
            proto_g,
            backend_g,
            _DummyLogger(),
            args_g,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto_g._sim_clock.summary().get("barge_in_count"), 0)
        self.assertTrue(
            any("yellow bread card" in s for s in delivered_gen),
            f"ready thinking draft should not be cancelled by generic 'Done, what's next?': {delivered_gen}",
        )

    def test_cycle5_status_echo_whitelist_streaming_dedup_and_silent_pop(self) -> None:
        from simulator.interaction.episode_loop import _requires_unspoken_draft_yield

        # 1. Problem/clarification whitelist: status echoes must NOT yield ready drafts
        for status_echo in (
            "Done, what's next?",
            "I've turned left. What would you like me to do next?",
            "I've placed the AXO box upright on the white step display.",
            "I'm stopped. What would you like me to do next?",
            "I've looked down at the tags on the next table.",
        ):
            self.assertFalse(
                _requires_unspoken_draft_yield(status_echo),
                f"status echo should not cancel ready draft: {status_echo!r}",
            )
        for urgent_q in (
            "I'm blocked straight ahead. Which way should I turn?",
            "I couldn't pick up the vodka because I was already holding something.",
            "Which shelf should I walk up to?",
            "Should I turn a little farther to the right?",
            "Can I turn left and walk around the island instead?",
        ):
            self.assertTrue(
                _requires_unspoken_draft_yield(urgent_q),
                f"problem/clarification should yield stale draft: {urgent_q!r}",
            )

        # 2. Streaming early-reaction deduplication propagates executed cmds to chunks & full delivery
        seen_exec_cmds: list[list[str]] = []

        class _EarlyReactProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=6)
                self.acted = False

            def _human_command(self, obs, say, frames):
                del frames
                seen_exec_cmds.append(
                    list(obs.get("_interaction_streaming_executed_cmds") or ())
                )
                self._last_human_say = ""
                if obs.get("_interaction_streaming_speech") and not self.acted:
                    self.acted = True
                    return "[TurnRight]"
                if say and not obs.get("_interaction_streaming_speech"):
                    return ""
                return ""

        env_e = _MockEnv(frames_per_step=12)
        proto_e = _EarlyReactProto()
        backend_e = _MockBackend(
            [
                "$interrupt$Turn slightly right about twenty five degrees and hold there.",
                "$done$",
            ]
        )
        args_e = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            streaming_speech=True,
            streaming_word_by_word=True,
            streaming_words_per_step=3,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
        )
        run_episode(
            env_e,
            proto_e,
            backend_e,
            _DummyLogger(),
            args_e,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertTrue(
            any("[TurnRight]" in cmds for cmds in seen_exec_cmds),
            f"early-reaction cmd must propagate to subsequent streaming/final turns: {seen_exec_cmds}",
        )
        # Verify agent_protocol renders ALREADY EXECUTED FOR THIS SAME ASSISTANT UTTERANCE
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        loop = IsaacAgentLoop()
        _, prompt_str, _ = loop._human_prompt(
            {
                "objects": [],
                "held": [],
                "interaction_family": "NARRATE",
                "interaction_turn_source": "assistant_new",
                "_interaction_streaming_executed_cmds": ["[TurnRight]"],
            },
            "Turn slightly right about 25 degrees and hold there.",
            [],
            {},
            False,
            [],
            "Put",
        )
        self.assertIn("ALREADY EXECUTED FOR THIS SAME ASSISTANT UTTERANCE: [TurnRight]", prompt_str)

        # 3. Pre-speech $silent$ fast-pops when human has unread speech, avoiding duplicate repeats
        human_calls_q = 0
        assistant_heard: list[str] = []

        class _HearBackend(_MockBackend):
            def generate(self, messages: list[dict]) -> str:
                text = str(messages[-1].get("content") or "")
                assistant_heard.append(text)
                return super().generate(messages)

        class _AskOnceProto(_MockProto):
            def _human_command(self, obs, say, frames):
                nonlocal human_calls_q
                del obs, frames
                human_calls_q += 1
                if human_calls_q == 1:
                    self._last_human_say = "Which shelf do you mean?"
                    return None
                self._last_human_say = ""
                return None

        env_q = _MockEnv(frames_per_step=12)
        proto_q = _AskOnceProto(max_ticks=5)
        backend_q = _HearBackend(["$silent$", "$interrupt$The green shelf.", "$done$"])
        args_q = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
            human_tts=True,
        )
        run_episode(
            env_q,
            proto_q,
            backend_q,
            _DummyLogger(),
            args_q,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertTrue(
            any("Which shelf do you mean?" in h for h in assistant_heard),
            f"assistant must receive unread human question immediately after pre-speech silence: {assistant_heard}",
        )
        # Human asked once (call 1), then waited silently for the reply instead of repeating!
        self.assertLessEqual(proto_q._n.get("human_spoke", 0), 1)

    def test_v2_audit_fixes_prompts_retry_stale_preempt_and_midchunk_dedup(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop
        from simulator.interaction.episode_loop import (
            _model_human_action_retry_decision,
            run_episode,
        )
        from simulator.interaction.interaction_profiles import (
            _HUMAN_BASE,
            _NARRATE_HUMAN_BASE,
            human_system,
        )
        from simulator.interaction.latency import LatencyConfig, SimulationClock
        from simulator.transport.isaac_sim_server import serialize_observation

        # 1. System prompts defer to live-streaming speech instead of asking to finish
        self.assertIn("live-streaming", _HUMAN_BASE)
        self.assertIn("live-streaming", _NARRATE_HUMAN_BASE)

        # 2. Grammar includes optional degree/step forms and Raise precondition
        gram = IsaacAgentLoop._interaction_grammar()
        self.assertIn("[TurnLeft] <deg>", gram)
        self.assertIn("[TurnRight] <deg>", gram)
        self.assertIn("[Forward] <steps>", gram)
        self.assertIn("flat-assembled", gram)

        # 3. Natural mode FIND & NARRATE have no leftover single-command contradictions
        find_nat = human_system(
            "FIND", find_human_control="prompt-only", human_policy_mode="natural"
        )
        self.assertNotIn("One Assistant turn authorizes at most one immediate command", find_nat)
        self.assertNotIn("contains exactly one command", find_nat)
        nar_nat = human_system("NARRATE", human_policy_mode="natural")
        self.assertNotIn("Never append a later", nar_nat)

        # 4. OUT_OF_REACH from current stand is deterministic (no spurious 3x retry)
        dec = _model_human_action_retry_decision(
            {"held": ["item_1"], "score": {"n_done": 0}},
            {
                "held": ["item_1"],
                "score": {"n_done": 0},
                "outcomes": [
                    {
                        "ok": False,
                        "primitive": "look_at",
                        "reason": "OUT_OF_REACH",
                        "detail": "PLACE 'item_1' has no valid reach pose from the current stand",
                    }
                ],
            },
        )
        self.assertEqual(dec["kind"], "command_failure")
        self.assertFalse(dec["retry"])

        # 5. Remote sim server forwards manip_in_progress alongside walk_in_progress
        stripped = serialize_observation(
            {
                "held": [],
                "walk_in_progress": True,
                "manip_in_progress": True,
                "walk_progress": 0.5,
            }
        )
        self.assertTrue(stripped["walk_in_progress"])
        self.assertTrue(stripped["manip_in_progress"])

        # 6. Sub-120ms self-abort/barge-in stays in thinking phase with empty prefix
        clk = SimulationClock(LatencyConfig(mode="fixed", fixed_delay_s=1.0))
        clk.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": "Turn left now please"},
            measured_gen_s=1.0,
            speech_duration_s=5.0,
            raw="$interrupt$Turn left now please",
            decision_raw="",
            heard_at_dispatch="",
            n_frames_at_dispatch=1,
        )
        clk.sim_time_s = 1.05  # 50ms into speech (< 120ms)
        aborted = clk.abort_in_flight(tick=1, reason="superseded_by_newer_frames")
        self.assertIsNotNone(aborted)
        assert aborted is not None
        self.assertEqual(aborted["played_fraction"], 0.0)
        self.assertEqual(aborted["played_prefix"], "")
        self.assertEqual(aborted["phase"], "thinking")

        # 7. Mid-chunk delivery carries delivered_early_reaction_cmds across pending_delivered_say_after_walk
        seen_executed_cmds: list[list[str]] = []

        class _TwoChunkEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=6)
                self._chunks = 0

            def step(self, cmd: str) -> dict:
                self._chunks += 1
                in_prog = self._chunks == 1
                return {
                    "frames": [f"f_{self._chunks}_{i}" for i in range(24)],
                    "held": [],
                    "score": {"success": False},
                    "walk_in_progress": in_prog,
                }

        class _EarlyReactMidChunkProto(_MockProto):
            def _human_command(self, obs, say, frames):
                del frames
                seen_executed_cmds.append(
                    list(obs.get("_interaction_streaming_executed_cmds") or [])
                )
                if obs.get("_interaction_barge_in_partial_say") and not say:
                    return "[TurnAround]"
                return None

        env_mc = _TwoChunkEnv()
        proto_mc = _EarlyReactMidChunkProto(max_ticks=6)
        backend_mc = _MockBackend(
            ["$interrupt$Turn around and face the blue sofa now.", "$done$"]
        )
        args_mc = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
            barge_in=True,
            streaming_speech=True,
            streaming_words_per_step=3,
            action_chunk_s=2.0,
        )
        run_episode(
            env_mc,
            proto_mc,
            backend_mc,
            _DummyLogger(),
            args_mc,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )
        self.assertTrue(
            any("[TurnAround]" in cmds for cmds in seen_executed_cmds),
            f"expected [TurnAround] carried in _interaction_streaming_executed_cmds: {seen_executed_cmds}",
        )

    def test_pass2_audit_fixes_silent_abort_sanitize_and_recheck_capture(self) -> None:
        from simulator.interaction.episode_loop import parse_assistant_eval
        from simulator.interaction.audio import AudioConfig, KokoroTTSAdapter

        proto = _MockProto()
        # Leading $silent$ with stray scratchpad/tokens stays silence (no spoken leak)
        self.assertEqual(parse_assistant_eval(proto, "$silent$ Essa")["mode"], "silence")
        self.assertEqual(
            parse_assistant_eval(proto, "$silent$ Have to ensure exact. \n")["mode"],
            "silence",
        )
        # Pure non-Latin $abort$ strips to empty say (never promoted to spoken replacement)
        parsed_abort = parse_assistant_eval(proto, "$abort$\u0578\u0582\u0584")
        self.assertEqual(parsed_abort["mode"], "abort")
        self.assertEqual(parsed_abort["say"], "")

        # KokoroTTSAdapter returns empty AudioUtterance (not EstimatedTTSAdapter silence PCM) on empty sanitized text
        adapter = KokoroTTSAdapter(AudioConfig(tts_mode="kokoro"))
        adapter._ensure_pipeline = lambda: None  # must never even be called when empty after sanitize
        utt = adapter.synthesize("\u0578\u0582\u0584", speaker="assistant")
        self.assertEqual(utt.duration_s, 0.0)
        self.assertEqual(utt.pcm_bytes, b"")
        self.assertEqual(utt.asr_text, "")

        # Real IOCapture through an in-flight self-abort recheck: zero capture errors and clean turn provenance
        import base64
        import io
        import tempfile
        from PIL import Image
        from simulator.interaction.episode_loop import run_episode
        from simulator.interaction.io_capture import IOCapture

        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (100, 150, 200)).save(buf, format="PNG")
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            cap = IOCapture(tmp, tag="recheck_test")

            class _CapBackend(_MockBackend):
                def generate(self, messages: list[dict]) -> str:
                    imgs = [
                        ("b64", f)
                        for m in messages
                        for f in (m.get("images") or ())
                    ]
                    saved = cap.save_images(imgs)
                    cap.record_request("mock", {"messages": []}, saved)
                    out = super().generate(messages)
                    cap.record_response(out, latency_s=0.1)
                    return out

            class _WalkEnv(_MockEnv):
                def step(self, cmd: str) -> dict:
                    return {
                        "frames": [png_b64, png_b64],
                        "held": [],
                        "score": {"success": False},
                    }

            class _ActProto(_MockProto):
                def _assistant_messages(
                    self, view: dict, *, first: bool, frames: list, heard: str
                ) -> list[dict]:
                    del view, first
                    return [{"role": "user", "content": f"heard={heard}", "images": list(frames)}]

                def _human_command(self, obs, say, frames):
                    del obs, frames
                    return "[Forward]" if not say else None

            args_rc = _make_args(
                latency_mode="fixed",
                fixed_latency_s=3.0,
                tts_mode="estimated",
                tts_words_per_second=2.5,
                tts_base_overhead_s=0.0,
                barge_in=True,
                assistant_self_abort=True,
                assistant_poll_interval_s=0.5,
            )
            cap_backend = _CapBackend(
                ["$interrupt$Walk forward now please.", "$abort$", "$done$"]
            )
            cap_backend.io_capture = cap
            run_episode(
                _WalkEnv(),
                _ActProto(max_ticks=5),
                cap_backend,
                _DummyLogger(),
                args_rc,
                {"frames": [png_b64], "held": [], "score": {"success": False}},
            )
            self.assertEqual(cap.errors, [], f"unexpected IOCapture errors: {cap.errors}")
            self.assertTrue(
                any(t.get("heard") == "[in-flight recheck]" for t in cap.turns),
                f"expected recheck turn recorded in IOCapture: {[t.get('heard') for t in cap.turns]}",
            )

    def test_v2_second_audit_fixes_recheck_iocapture_watch_deferred_queue_zeroframe(
        self,
    ) -> None:
        import base64
        import io
        import tempfile
        from PIL import Image
        from simulator.interaction.episode_loop import run_episode
        from simulator.interaction.io_capture import IOCapture

        def _mk_png(rgb: tuple[int, int, int]) -> str:
            b = io.BytesIO()
            Image.new("RGB", (32, 32), rgb).save(b, format="PNG")
            return base64.b64encode(b.getvalue()).decode("ascii")

        p0 = _mk_png((10, 20, 30))
        p1a, p1b = _mk_png((40, 50, 60)), _mk_png((70, 80, 90))
        p2a, p2b = _mk_png((100, 110, 120)), _mk_png((130, 140, 150))
        p3a, p3b = _mk_png((160, 170, 180)), _mk_png((190, 200, 210))

        # 1 & 2: Non-aborting ($silent$) recheck gets ALL pending intervals, resets pending count,
        # records frame_index, keeps recheck turn as silence, and attributes delivery to dispatched_at_tick.
        with tempfile.TemporaryDirectory() as tmp:
            cap = IOCapture(tmp, tag="silent_recheck_test")

            class _CapBackend(_MockBackend):
                def generate(self, messages: list[dict]) -> str:
                    imgs = [
                        ("b64", f)
                        for m in messages
                        for f in (m.get("images") or ())
                    ]
                    saved = cap.save_images(imgs)
                    cap.record_request("mock", {"messages": []}, saved)
                    out = super().generate(messages)
                    cap.record_response(out, latency_s=0.1)
                    return out

            class _SeqEnv(_MockEnv):
                def __init__(self) -> None:
                    super().__init__(frames_per_step=2)
                    self._batches = [[p1a, p1b], [p2a, p2b], [p3a, p3b]]
                    self._i = 0

                def step(self, cmd: str) -> dict:
                    del cmd
                    fr = self._batches[min(self._i, len(self._batches) - 1)]
                    self._i += 1
                    return {"frames": list(fr), "held": [], "score": {"success": False}}

            class _SeqProto(_MockProto):
                def _assistant_messages(
                    self, view: dict, *, first: bool, frames: list, heard: str
                ) -> list[dict]:
                    del view, first
                    return [{"role": "user", "content": f"heard={heard}", "images": list(frames)}]

                def _human_command(self, obs, say, frames):
                    del obs, frames
                    return "[Forward]" if not say else None

            args_s = _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.6,
                tts_mode="estimated",
                tts_words_per_second=1.5,
                tts_base_overhead_s=0.0,
                barge_in=True,
                assistant_self_abort=True,
                assistant_abort_min_frames=2,
                assistant_poll_interval_s=0.2,
            )
            backend_s = _CapBackend(
                [
                    "$interrupt$Walk slowly toward the silver shelf across the room.",
                    "$silent$",
                    "$done$",
                ]
            )
            backend_s.io_capture = cap
            run_episode(
                _SeqEnv(),
                _SeqProto(max_ticks=8),
                backend_s,
                _DummyLogger(),
                args_s,
                {"frames": [p0], "held": [], "score": {"success": False}},
            )
            self.assertEqual(cap.errors, [])
            recheck_turns = [t for t in cap.turns if t.get("heard") == "[in-flight recheck]"]
            self.assertEqual(len(recheck_turns), 1, f"turns={[t.get('turn') for t in cap.turns]}")
            rc_t = recheck_turns[0]
            # Recheck must see ALL 2 pending intervals (4 frames) with frame_index provenance
            rc_intervals = sorted({f.get("interval") for f in rc_t.get("frames_new") or ()})
            self.assertEqual(len(rc_intervals), 2, f"recheck missed intervals: {rc_t.get('frames_new')}")
            self.assertTrue(
                all(type(f.get("frame_index")) is int for f in rc_t.get("frames_new") or ()),
                f"missing frame_index in provenance: {rc_t.get('frames_new')}",
            )
            # Recheck stayed $silent$ and must NOT inherit tick 0's interrupt delivery
            self.assertEqual(rc_t.get("parsed_mode"), "silence")
            self.assertEqual(rc_t.get("recheck_aborted"), False)
            self.assertNotIn("latency", rc_t)
            # Tick 0 (dispatched_at_tick=0) MUST receive its own interrupt parse + latency
            t0_rec = next(t for t in cap.turns if t.get("turn") == 0)
            self.assertEqual(t0_rec.get("parsed_mode"), "interrupt")
            self.assertEqual(t0_rec.get("latency", {}).get("dispatched_at_tick"), 0)
            # Next normal turn after recheck must NOT re-deliver any interval from rc_intervals
            after_rc = [t for t in cap.turns if t.get("turn", -1) > rc_t["turn"]]
            self.assertTrue(after_rc)
            after_intervals = {
                f.get("interval")
                for t in after_rc
                for f in (t.get("frames_new") or ())
            }
            self.assertTrue(
                after_intervals.isdisjoint(set(rc_intervals)),
                f"re-delivered recheck intervals {rc_intervals} in later turns: {after_intervals}",
            )

        # 3: Pre-queued actions (from_queue=True) must NOT be counted as streaming_early_reaction
        class _QueueProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=8)
                self._called = 0

            def _human_command(self, obs, say, frames):
                del obs, frames
                self._called += 1
                self._last_human_say = ""
                if self._called == 1:
                    self._pending_cmds = ["[TurnLeft]", "[Forward]"]
                    return "[TurnLeft]"
                return None

        args_q = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.1,
            streaming_speech=True,
            tts_mode="estimated",
            tts_words_per_second=1.0,
            tts_base_overhead_s=0.0,
            assistant_poll_interval_s=0.1,
        )
        proto_q = _QueueProto()
        run_episode(
            _MockEnv(frames_per_step=6),  # 0.5s per step
            proto_q,
            _MockBackend(
                [
                    "$silent$",
                    "$interrupt$Please place the tan bread slices on the wooden table.",
                    "$done$",
                ]
            ),
            _DummyLogger(),
            args_q,
            {"frames": [p0], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto_q._n.get("streaming_early_reactions", 0), 0)

        # 4: Zero-frame failed env_step must NOT re-deliver previous interval to assistant
        class _ZeroFrameFailEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=2)
                self._step_i = 0

            def step(self, cmd: str) -> dict:
                del cmd
                self._step_i += 1
                if self._step_i == 1:
                    return {"frames": [p1a, p1b], "held": [], "score": {"success": False}}
                # Step 2 fails with 0 rendered frames
                return {
                    "frames": [],
                    "failures": ["command_failed: empty hand"],
                    "held": [],
                    "score": {"success": False},
                }

        seen_batches: list[list[str]] = []

        class _SpyProto(_MockProto):
            def _assistant_messages(self, view, *, first, frames, heard):
                del view, first, heard
                seen_batches.append(list(frames))
                return [{"role": "user", "content": "obs"}]

        run_episode(
            _ZeroFrameFailEnv(),
            _SpyProto(max_ticks=3, human_responses=["[Forward]", "[Pour] <a> (1) <b> (1)", None]),
            _MockBackend(["$interrupt$Step forward.", "$interrupt$Now pour.", "$done$"]),
            _DummyLogger(),
            _make_args(latency_mode="off"),
            {"frames": [p0], "held": [], "score": {"success": False}},
        )
        # Turn 0: [p0]; Turn 1: [p1a, p1b]; Turn 2 (after 0-frame failed step): [] (NOT [p1a, p1b]!)
        self.assertEqual(len(seen_batches), 3)
        self.assertEqual(seen_batches[1], [p1a, p1b])
        self.assertEqual(seen_batches[2], [])

        # 5: WATCH speech-only turn clears stale proto._last_cmd_error (real TaskPackInteractionSession)
        spec_w, session_w, _ = ScriptedOracleTaskPackIntegrationTest._load_taskpack_session(
            "benchmark/tasks/taskpacks/prevention/WATCH-103004.taskpack.json"
        )
        self.assertIsNotNone(session_w)
        # Skip past any watch_opening so model human handles commands & speech
        session_w._watch_override_started = True
        session_w._watch_assistant_ever_spoken = True
        watch_errors_seen: list[str] = []

        class _WatchProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=200)
                self._interaction_human_policy = "model"
                self._pending_human_say = ""
                self._last_human_audio = None
                self._last_assistant_audio = None
                self._turn_idx = 0

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._turn_idx += 1
                watch_errors_seen.append(str(self._last_cmd_error))
                if self._turn_idx == 1:
                    self._last_human_say = ""
                    return "[Grab] <item_1> (1)"
                if self._turn_idx == 2:
                    self._last_human_say = "The grab failed because my hand is empty."
                    return None
                self._last_human_say = ""
                return None

        class _FailOnceEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=1)
                self._counters = {"motion_frames_last": 1}

            def capture_score_baseline(self) -> None:
                return None

            def step(self, cmd: str) -> dict:
                del cmd
                return {
                    "frames": [p1a],
                    "outcomes": [
                        {
                            "ok": False,
                            "reason": "GRASP_FAILED",
                            "detail": "PLACE with an empty hand",
                        }
                    ],
                    "held": [],
                    "relations": [],
                    "objects": [],
                    "score": {"success": False},
                }

        proto_w = _WatchProto()
        run_episode(
            _FailOnceEnv(),
            proto_w,
            _MockBackend(["$interrupt$Hold on.", "$silent$", "$interrupt$Try again.", "$done$"]),
            _DummyLogger(),
            _make_args(latency_mode="off"),
            {"frames": [p0], "held": [], "relations": [], "objects": [], "score": {"success": False}},
            task_id="WATCH-103004",
            interaction=session_w,
        )
        # Turn 2 saw the failure and spoke; turn 3 MUST see cleared _last_cmd_error == ""
        self.assertGreaterEqual(len(watch_errors_seen), 3, f"watch_errors_seen={watch_errors_seen}")
        self.assertTrue(
            "did NOT" in watch_errors_seen[1] or "empty hand" in watch_errors_seen[1],
            f"turn 2 should see failure: {watch_errors_seen}",
        )
        self.assertEqual(watch_errors_seen[2], "", f"stale WATCH error persisted: {watch_errors_seen}")

        # 6: Deferred post-action human speech sets awaiting_reply_after_question=True so human
        # waits for the in-flight assistant instead of firing a duplicate "Done what's next." on tick+1.
        spec_g, session_g, _ = ScriptedOracleTaskPackIntegrationTest._load_taskpack_session(
            "benchmark/tasks/taskpacks/guidance/GUIDE-14003.taskpack.json"
        )
        self.assertIsNotNone(session_g)
        human_call_ticks: list[int] = []

        class _DeferredProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=200)
                self._interaction_human_policy = "model"
                self._pending_human_say = ""
                self._last_human_audio = None
                self._last_assistant_audio = None

            def _human_command(self, obs, say, frames):
                del obs, frames
                human_call_ticks.append(int(self._n.get("ticks", 0)))
                if not say and self._n.get("human_spoke", 0) >= 1:
                    self._last_human_say = "Done what's next."
                    return None
                if say and "Put the cup" in say:
                    self._last_human_say = ""
                    self._pending_human_say = "Done, what's next?"
                    return "[TurnLeft]"
                self._last_human_say = ""
                return None

        proto_def = _DeferredProto()
        dlog_def = _DummyLogger()
        args_def = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            streaming_speech=True,
            tts_mode="estimated",
            tts_words_per_second=2.5,
            tts_base_overhead_s=0.0,
            assistant_poll_interval_s=0.5,
        )
        run_episode(
            ScriptedOracleTaskPackIntegrationTest._make_taskpack_env(frames_per_step=6),
            proto_def,
            _MockBackend(
                [
                    "$interrupt$Put the cup on the table.",
                    "$interrupt$Great, now grab the bowl.",
                    "$done$",
                ]
            ),
            dlog_def,
            args_def,
            {"frames": [p0], "held": [], "relations": [], "objects": [], "score": {"success": False}},
            task_id="GUIDE-14003",
            interaction=session_g,
        )
        # Immediately after deferred post-action speech at tick 2, tick 3 MUST enter
        # latency_streaming_wait rather than invoking the human LLM while assistant is thinking.
        deferred_idx = next(
            i
            for i, (kind, kw) in enumerate(dlog_def.events)
            if kind == "utterance" and kw.get("after_action_success") is True
        )
        post_events = dlog_def.events[deferred_idx + 1 : deferred_idx + 5]
        self.assertTrue(
            any(kind == "marker" and kw.get("kind") == "latency_streaming_wait" for kind, kw in post_events),
            f"expected latency_streaming_wait immediately after deferred speech; got {post_events}",
        )
        self.assertFalse(
            any(kind == "utterance" for kind, _ in post_events),
            f"unexpected immediate duplicate human speech right after deferred speech: {post_events}",
        )

    def test_iocapture_records_popped_ready_silence_and_barge_in(self) -> None:
        import base64
        import io
        import json
        import tempfile
        from PIL import Image
        from simulator.interaction.episode_loop import run_episode
        from simulator.interaction.io_capture import IOCapture

        def _mk_png(rgb: tuple[int, int, int]) -> str:
            b = io.BytesIO()
            Image.new("RGB", (32, 32), rgb).save(b, format="PNG")
            return base64.b64encode(b.getvalue()).decode("ascii")

        p0 = _mk_png((10, 20, 30))
        p1 = _mk_png((40, 50, 60))

        class _CapBackend(_MockBackend):
            def __init__(self, responses: list[str], cap: IOCapture) -> None:
                super().__init__(responses)
                self.io_capture = cap

            def generate(self, messages: list[dict]) -> str:
                imgs = [
                    ("b64", f)
                    for m in messages
                    for f in (m.get("images") or ())
                ]
                saved = self.io_capture.save_images(imgs)
                self.io_capture.record_request("mock", {"messages": []}, saved)
                out = super().generate(messages)
                self.io_capture.record_response(out, latency_s=0.1)
                return out

        class _SingleFrameEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=6)  # 0.5s per step

            def step(self, cmd: str) -> dict:
                del cmd
                return {"frames": [p1], "held": [], "score": {"success": False}}

        # 1. Delayed $silent$ turn resolved via popped_ready_silence fast-path.
        with tempfile.TemporaryDirectory() as tmp:
            cap_sil = IOCapture(tmp, tag="popped_silence_test")

            class _WalkProto(_MockProto):
                def _assistant_messages(
                    self, view: dict, *, first: bool, frames: list, heard: str
                ) -> list[dict]:
                    del view, first
                    return [{"role": "user", "content": f"heard={heard}", "images": list(frames)}]

                def _human_command(self, obs, say, frames):
                    del obs, say, frames
                    return "[Forward]"

            run_episode(
                _SingleFrameEnv(),
                _WalkProto(max_ticks=4),
                _CapBackend(["$silent$", "$done$"], cap_sil),
                _DummyLogger(),
                _make_args(
                    latency_mode="fixed",
                    fixed_latency_s=0.4,
                    tts_mode="estimated",
                    assistant_poll_interval_s=0.1,
                ),
                {"frames": [p0], "held": [], "score": {"success": False}},
            )
            self.assertEqual(cap_sil.errors, [])
            t0 = next(t for t in cap_sil.turns if t.get("turn") == 0)
            self.assertEqual(t0.get("parsed_mode"), "silence")
            self.assertEqual(t0.get("parsed_say"), "")
            self.assertIs(t0.get("parsed_done"), False)
            self.assertIsInstance(t0.get("latency"), dict)
            self.assertEqual(t0["latency"].get("dispatched_at_tick"), 0)
            json.dumps(cap_sil.turns)

        # 2. Human barge-in annotates dispatched turn with JSON-safe abort fields.
        with tempfile.TemporaryDirectory() as tmp:
            cap_bg = IOCapture(tmp, tag="barge_in_test")

            class _BargeProto(_MockProto):
                def __init__(self) -> None:
                    super().__init__(max_ticks=6)
                    self._calls = 0

                def _assistant_messages(
                    self, view: dict, *, first: bool, frames: list, heard: str
                ) -> list[dict]:
                    del view, first
                    return [{"role": "user", "content": f"heard={heard}", "images": list(frames)}]

                def _human_command(self, obs, say, frames):
                    del obs, say, frames
                    self._calls += 1
                    if self._calls == 1:
                        self._last_human_say = ""
                        return "[Forward]"
                    if self._calls == 2:
                        self._last_human_say = "Hold on, wait!"
                        return "[Forward]"
                    self._last_human_say = ""
                    return None

            proto_bg = _BargeProto()
            run_episode(
                _SingleFrameEnv(),
                proto_bg,
                _CapBackend(
                    [
                        "$interrupt$Walk slowly toward the silver shelf across the room.",
                        "$done$",
                    ],
                    cap_bg,
                ),
                _DummyLogger(),
                _make_args(
                    latency_mode="fixed",
                    fixed_latency_s=0.8,
                    tts_mode="estimated",
                    tts_words_per_second=1.5,
                    tts_base_overhead_s=0.0,
                    barge_in=True,
                ),
                {"frames": [p0], "held": [], "score": {"success": False}},
            )
            self.assertEqual(cap_bg.errors, [])
            self.assertGreaterEqual(proto_bg._n.get("barge_in_count", 0), 1)
            t0_bg = next(t for t in cap_bg.turns if t.get("turn") == 0)
            self.assertEqual(t0_bg.get("abort_reason"), "human_barge_in")
            self.assertIsInstance(t0_bg.get("aborted_at_tick"), int)
            self.assertIn(t0_bg.get("barge_in_phase"), ("thinking", "speaking"))
            self.assertIsInstance(t0_bg.get("barge_in_played_fraction"), float)
            json.dumps(cap_bg.turns)

    def test_v2_third_audit_fixes_same_tick_yield_early_reaction_and_idle_skip(
        self,
    ) -> None:
        from simulator.interaction.episode_loop import run_episode

        # 1. Substantive human question spoken on the SAME tick as an unspoken thinking draft
        # yields the stale draft via barge-in instead of waiting 10+ seconds or talking over.
        heard_by_assistant: list[str] = []

        class _SameTickQProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=4)
                self._c = 0

            def _assistant_messages(self, view, *, first, frames, heard):
                del view, first, frames
                heard_by_assistant.append(heard)
                return [{"role": "user", "content": f"heard={heard}"}]

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._c += 1
                if self._c == 1:
                    self._last_human_say = "Which sheet should I look at?"
                    return None
                self._last_human_say = ""
                return None

        proto_st = _SameTickQProto()
        run_episode(
            _MockEnv(frames_per_step=4),
            proto_st,
            _MockBackend(
                [
                    "$interrupt$Walk over to the display shelf on the left.",
                    "$interrupt$Look at the yellow price sheet on the cart.",
                    "$done$",
                ]
            ),
            _DummyLogger(),
            _make_args(
                latency_mode="fixed",
                fixed_latency_s=3.5,
                barge_in=True,
                simultaneous_talk_over=True,
                human_reaction_time_s=0.5,
                tts_mode="estimated",
                tts_words_per_second=3.0,
                tts_base_overhead_s=0.0,
                human_tts=True,
                assistant_poll_interval_s=0.5,
            ),
            {"frames": ["f0"], "held": [], "score": {"success": False}},
        )
        self.assertGreaterEqual(proto_st._sim_clock.summary().get("barge_in_count", 0), 1)
        self.assertTrue(
            any("Which sheet should I look at?" in h for h in heard_by_assistant[1:]),
            f"assistant never heard same-tick question immediately: {heard_by_assistant}",
        )

        # 2. Failed/refused action during live streaming must NOT be recorded as streaming_early_reaction
        class _FailForwardEnv(_MockEnv):
            def step(self, cmd: str) -> dict:
                del cmd
                return {
                    "frames": [],
                    "failures": ["forward blocked: only 0.00 m clear ahead"],
                    "held": [],
                    "score": {"success": False},
                }

        proto_ff = _MockProto(max_ticks=5, human_responses=["[Forward]", None, None])
        run_episode(
            _FailForwardEnv(),
            proto_ff,
            _MockBackend(
                [
                    "$interrupt$Walk straight toward the wooden table in the dining room.",
                    "$done$",
                ]
            ),
            _DummyLogger(),
            _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.1,
                streaming_speech=True,
                tts_mode="estimated",
                tts_words_per_second=1.5,
                tts_base_overhead_s=0.0,
                assistant_poll_interval_s=0.5,
            ),
            {"frames": ["f0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto_ff._n.get("streaming_early_reactions", 0), 0)

        # 3. Zero-frame failed step with no human speech skips wasted assistant poll when sim_clock enabled
        dispatches_zf: list[tuple[int, int, str]] = []

        class _ZeroFailSkipEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=2)
                self._n = 0

            def step(self, cmd: str) -> dict:
                del cmd
                self._n += 1
                if self._n == 1:
                    return {
                        "frames": [],
                        "failures": ["blocked"],
                        "held": [],
                        "score": {"success": False},
                    }
                return {"frames": ["f1", "f2"], "held": [], "score": {"success": False}}

        class _SkipSpyProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=5)
                self._cmds = ["[Forward]", "[TurnLeft]", ""]

            def _assistant_messages(self, view, *, first, frames, heard):
                del view, first
                dispatches_zf.append((self._n["ticks"], len(frames), heard))
                return [{"role": "user", "content": "obs"}]

            def _human_command(self, obs, say, frames):
                del obs, say, frames
                self._last_human_say = ""
                return self._cmds.pop(0) if self._cmds else ""

        run_episode(
            _ZeroFailSkipEnv(),
            _SkipSpyProto(),
            _MockBackend(["$silent$", "$silent$", "$done$"]),
            _DummyLogger(),
            _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.0,
                assistant_poll_interval_s=0.1,
                human_reaction_time_mode="fixed",
                human_reaction_time_s=0.5,
            ),
            {"frames": ["f0"], "held": [], "score": {"success": False}},
        )
        # Tick immediately after 0-frame failed [Forward] (ticks=2) MUST be skipped;
        # next dispatch must be after [TurnLeft] produced 2 frames.
        self.assertEqual(
            dispatches_zf[:2],
            [(1, 1, ""), (3, 2, "")],
            f"unexpected zero-frame skip dispatch sequence: {dispatches_zf}",
        )

        # 4. prepare_human_turn preserves early_reaction_commands in _active_instruction_successful_commands
        from simulator.interaction.taskpack_interaction import TaskPackInteractionSession
        from types import SimpleNamespace

        inst = object.__new__(TaskPackInteractionSession)
        inst.spec = SimpleNamespace(
            family="GUIDE",
            human_receives_frames=True,
            opening=SimpleNamespace(continuous_watch=False, actions=()),
            default_commands=(),
        )
        inst.active_instruction = ""
        inst._active_instruction_successful_commands = []
        inst._watch_assistant_ever_spoken = False
        inst._watch_latest_assistant_speech = ""
        inst._watch_interrupted_plan = ""
        inst.opening_index = 0
        inst.watch_index = 0
        inst.counters = {"queue_preemptions": 0}
        inst.waiting_for_assistant = False
        inst._watch_pending_intervention = None
        inst.prepare_human_turn(
            "Please look closely at the stock cart.",
            [],
            early_reaction_commands=["[LookAt] <stock_cart> (1)"],
        )
        self.assertEqual(
            inst._active_instruction_successful_commands,
            ["[LookAt] <stock_cart> (1)"],
        )

    def test_v2_fourth_audit_fixes_unspoken_yield_asr_and_streaming_artifact_suppression(
        self,
    ) -> None:
        from simulator.interaction.episode_loop import (
            _is_streaming_cutoff_prompt,
            _requires_unspoken_draft_yield,
            run_episode,
        )

        # 1. _requires_unspoken_draft_yield catches 'Can you...?', 'out of view', and ASR-dropped '?'
        for must_yield in (
            "Can you point out the cart you want me to focus on?",
            "Could you tell me which shelf?",
            "I turned away from the windows, but the router boxes are out of view now should I turn back.",
            "The shelf is not in view from here.",
            "Can you repeat the brand name.",
            "Is the sign with the red and white stripes the rice and grains sign you want me to look at?",
            "is the sign with the red and white, stripes the rice and grains sign you want me to look at.",
            "Are the bottles on the top shelf the right ones.",
            "Wait, is this the counter you meant.",
            "Does the red box go on the left?",
            "Does the red box go on the left.",
            "Did you mean the left shelf?",
        ):
            self.assertTrue(
                _requires_unspoken_draft_yield(must_yield),
                f"must yield unspoken draft: {must_yield!r}",
            )
        # Declarative status echoes must still NOT yield
        for must_not_yield in (
            "Done, what's next?",
            "I moved to where you said.",
            "I've turned left. What would you like me to do next?",
            "I see the yellow table now.",
            "Here is the milk.",
            "That is the counter on the left.",
            "I placed the box down\u2014what's next?",
        ):
            self.assertFalse(
                _requires_unspoken_draft_yield(must_not_yield),
                f"status echo must not yield: {must_not_yield!r}",
            )
        self.assertTrue(_is_streaming_cutoff_prompt("Could you finish that instruction?"))
        self.assertTrue(_is_streaming_cutoff_prompt("It cut off, please finish saying that."))
        self.assertFalse(_is_streaming_cutoff_prompt("Which shelf should I walk to?"))

        # 2. Mid-stream 'Could you finish that instruction?' and 'Done—what’s next?' are suppressed
        # during active live streaming (zero spurious talk-over audio/events).
        class _CutoffProto(_MockProto):
            def __init__(self) -> None:
                super().__init__(max_ticks=6)
                self._called = 0

            def _human_command(self, obs, say, frames):
                del say, frames
                self._called += 1
                if self._called == 1:
                    self._last_human_say = ""
                    return "[TurnLeft]"
                if obs.get("_interaction_streaming_speech"):
                    self._last_human_say = (
                        "Could you finish that instruction?"
                        if self._called == 2
                        else "Done—what’s next?"
                    )
                    return ""
                self._last_human_say = ""
                return ""

        proto_co = _CutoffProto()
        run_episode(
            _MockEnv(frames_per_step=4),
            proto_co,
            _MockBackend(
                [
                    "$interrupt$Turn toward the gray trolley behind you, then step back to see the full tray.",
                    "$done$",
                ]
            ),
            _DummyLogger(),
            _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.1,
                streaming_speech=True,
                simultaneous_talk_over=True,
                barge_in=True,
                tts_mode="estimated",
                tts_words_per_second=1.5,
                tts_base_overhead_s=0.0,
                human_tts=True,
                assistant_poll_interval_s=0.5,
            ),
            {"frames": ["f0"], "held": [], "score": {"success": False}},
        )
        self.assertEqual(proto_co._sim_clock.summary().get("simultaneous_talk_over_count", 0), 0)
        self.assertGreaterEqual(proto_co._n.get("streaming_artifact_speech_suppressed", 0), 1)
        from simulator.interaction.episode_loop import eval_counters

        class _StubBackend:
            def stats(self) -> dict:
                return {}

        exported = eval_counters(proto_co, _StubBackend())
        self.assertEqual(
            exported.get("streaming_artifact_speech_suppressed"),
            int(proto_co._n.get("streaming_artifact_speech_suppressed", 0)),
        )

    def test_token_rate_latency_mode_strips_api_rtt_and_scales_with_tokens(self) -> None:
        from benchmark.evaluation import run_taskpack as rt

        cfg = LatencyConfig(mode="token_rate", token_rate_ttft_s=0.20, token_rate_tps=60.0)
        clock = SimulationClock(cfg)
        # Arbitrary cloud RTT (12.5s vs 0.05s) must yield identical delay for same output_tokens.
        d_slow_net = clock.compute_inference_delay_s(12.5, output_tokens=60)
        d_fast_net = clock.compute_inference_delay_s(0.05, output_tokens=60)
        self.assertAlmostEqual(d_slow_net, 1.20, places=6)
        self.assertEqual(d_slow_net, d_fast_net)
        # Concise reply (12 tok) is strictly faster than verbose ramble (120 tok).
        self.assertLess(
            clock.compute_inference_delay_s(5.0, output_tokens=12),
            clock.compute_inference_delay_s(0.1, output_tokens=120),
        )
        # Deterministic word-count fallback when provider omits usage tokens.
        d_words = clock.compute_inference_delay_s(9.0, raw_text="one two three four five six seven eight nine ten")
        self.assertAlmostEqual(d_words, 0.20 + 13.0 / 60.0, places=6)
        # Invalid tps/ttft rejected cleanly.
        with self.assertRaises(ValueError):
            LatencyConfig(mode="token_rate", token_rate_tps=0.0)
        with self.assertRaises(ValueError):
            LatencyConfig(mode="token_rate", token_rate_ttft_s=-0.1)
        # Summary includes token_rate calibration fields only in token_rate mode.
        summ = clock.summary()
        self.assertEqual(summ["latency_mode"], "token_rate")
        self.assertAlmostEqual(summ["token_rate_ttft_s"], 0.20)
        self.assertAlmostEqual(summ["token_rate_tps"], 60.0)
        self.assertNotIn("token_rate_tps", SimulationClock(LatencyConfig(mode="measured")).summary())
        # CLI parser accepts token_rate flags.
        parsed = rt._parse_args(
            [
                "--task-id",
                "NARRATE-12801",
                "--assistant",
                "silent",
                "--latency-mode",
                "token_rate",
                "--token-rate-ttft-s",
                "0.25",
                "--token-rate-tps",
                "75.0",
            ]
        )
        cfg_ns = LatencyConfig.from_namespace(parsed)
        self.assertEqual(cfg_ns.mode, "token_rate")
        self.assertAlmostEqual(cfg_ns.token_rate_ttft_s, 0.25)
        self.assertAlmostEqual(cfg_ns.token_rate_tps, 75.0)

        # Two-tier human reaction split: urgent $error$ (~0.40s/speed) faster than corrective $interrupt$ (~0.80s/speed).
        h_clk = SimulationClock(
            LatencyConfig(
                mode="token_rate",
                human_reaction_mode="persona",
                human_reaction_s=0.80,
                human_reaction_urgent_s=0.40,
                human_reaction_min_s=0.25,
                human_reaction_max_s=1.40,
            )
        )
        d_err = h_clk.compute_human_reaction_s(5.0, persona_speed=1.2, urgent=True)
        d_int = h_clk.compute_human_reaction_s(5.0, persona_speed=1.2, urgent=False)
        self.assertAlmostEqual(d_err, 0.40 / 1.2, places=5)
        self.assertAlmostEqual(d_int, 0.80 / 1.2, places=5)
        self.assertLess(d_err, d_int)


if __name__ == "__main__":
    unittest.main()

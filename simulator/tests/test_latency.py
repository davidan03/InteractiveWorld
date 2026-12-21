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


if __name__ == "__main__":
    unittest.main()

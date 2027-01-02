# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for Mode 2: Embodied Interruptible Assistant."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import struct
import sys
import tempfile
import threading
import types
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from benchmark.runner import cli as runner_cli
from benchmark.runner import config as runner_config
from benchmark.runner import orchestrator as runner_orch
from simulator.interaction import episode_loop as bel
from simulator.interaction.agent_protocol import IsaacAgentLoop
from simulator.interaction.latency import LatencyConfig
from simulator.interaction.personas import (
    _COMMON_SUPERVISOR_NOTE,
    resolve_persona,
)
from simulator.physical_world.dialogue_log import DialogueLog
from simulator.transport.isaac_sim_server import serialize_observation


def _png_b64(color: tuple[int, int, int]) -> str:
    r, g, b = color
    w, h = 8, 8
    raw = b"".join(b"\x00" + bytes((r, g, b)) * w for _ in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


class _FakeRgb:
    def __init__(self, color: tuple[int, int, int]) -> None:
        self.color = color

    def copy(self) -> _FakeRgb:
        return _FakeRgb(self.color)

    @property
    def __array_interface__(self) -> dict:
        import struct

        r, g, b = self.color
        data = struct.pack("BBB", r, g, b) * 64
        return {
            "shape": (8, 8, 3),
            "typestr": "|u1",
            "data": data,
            "version": 3,
        }


def _rgb(color: tuple[int, int, int]):
    try:
        import numpy as np

        arr = np.zeros((8, 8, 3), dtype=np.uint8)
        arr[:, :] = color
        return arr
    except ImportError:
        return _FakeRgb(color)


class _CommandParseError(Exception):
    pass


_CommandParseError.__name__ = "CommandParseError"


class _MockSupervisorServer:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw)
                with server_ref._lock:
                    server_ref.requests.append(payload)
                    reply_text = (
                        server_ref.replies.pop(0)
                        if server_ref.replies
                        else "$silent$"
                    )
                body = json.dumps(
                    {
                        "ok": True,
                        "text": reply_text,
                        "provider": "mock",
                        "provider_model": "mock-sup",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}/generate"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockSupervisorServer:
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)


class _FakeAssistantBackend:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []
        self._n: dict[str, int] = {"calls": 0, "http_fail": 0}
        self.name = "fake"

    def reset(self) -> None:
        self.calls.clear()

    def generate(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        self._n["calls"] += 1
        if not self.replies:
            return "<reasoning>done</reasoning><action></action><speak>$done$</speak>"
        return self.replies.pop(0)

    def stats(self) -> dict[str, int]:
        return dict(self._n)


class _FakeMode2Env:
    def __init__(
        self,
        *,
        fpv_b64: str,
        tpv_b64: str,
        walk_chunks: int = 3,
        frames_per_chunk: int = 1,
        error_on_cmd: str | None = None,
    ) -> None:
        self.fpv_b64 = fpv_b64
        self.tpv_b64 = tpv_b64
        self.walk_chunks = walk_chunks
        self.frames_per_chunk = max(1, int(frames_per_chunk))
        self.error_on_cmd = error_on_cmd
        self.action_chunk_s = 1.0
        self.steps: list[str] = []
        self.resumes: int = 0
        self.cancels: int = 0
        self._remaining_walk_chunks = 0
        self._active_cmd: str | None = None

    def _obs(self, *, walk_in_progress: bool = False) -> dict:
        n = self.frames_per_chunk if walk_in_progress else 1
        return {
            "frames": [self.fpv_b64] * n,
            "frame": self.fpv_b64,
            "tpv_frames": [self.tpv_b64] * n,
            "tpv_frame": self.tpv_b64,
            "frame_segs": (["walk"] if walk_in_progress else ["idle"]) * n,
            "objects": ["[Walk] <fridge_1>", "[Walk] <sink_2>"],
            "_visible_object_keys_full": ["fridge_1", "sink_2"],
            "held": [],
            "put_verb": "PutInside",
            "task": "bt_clean_kitchen",
            "goal": [{"obj": "cup_1", "target": "sink_2", "kind": "inside", "done": False}],
            "score": {"success": False},
            "walk_in_progress": walk_in_progress,
        }

    def step(self, cmd: str) -> dict:
        self.steps.append(cmd)
        if self.error_on_cmd and cmd == self.error_on_cmd:
            self.error_on_cmd = None
            raise _CommandParseError(f"bad command syntax: {cmd}")
        if cmd.startswith("[Walk]") and self.action_chunk_s > 0.0 and self.walk_chunks > 1:
            self._active_cmd = cmd
            self._remaining_walk_chunks = self.walk_chunks - 1
            return self._obs(walk_in_progress=True)
        self._active_cmd = None
        self._remaining_walk_chunks = 0
        return self._obs(walk_in_progress=False)

    def resume_walk(self) -> dict:
        self.resumes += 1
        if self._remaining_walk_chunks <= 0:
            self._active_cmd = None
            return self._obs(walk_in_progress=False)
        self._remaining_walk_chunks -= 1
        in_prog = self._remaining_walk_chunks > 0
        if not in_prog:
            self._active_cmd = None
        return self._obs(walk_in_progress=in_prog)

    def cancel_walk(self) -> None:
        self.cancels += 1
        self._active_cmd = None
        self._remaining_walk_chunks = 0


def _frame_image_patch():
    if importlib.util.find_spec("PIL") is not None:
        from contextlib import nullcontext

        return nullcontext()
    return patch.object(
        IsaacAgentLoop, "_frame_image", side_effect=lambda fb: fb
    )


def _make_proto(human_url: str, *, max_ticks: int = 8) -> IsaacAgentLoop:
    proto = object.__new__(IsaacAgentLoop)
    proto.human_server = human_url
    proto.human_timeout_s = 10.0
    proto.human_http_attempt_limit = 1
    proto.human_http_retry_backoff_s = 0.0
    proto.max_ticks = max_ticks
    proto.per_interval = 4
    proto.max_frames = 32
    proto.frame_max_side = 512
    bel.reset_protocol(proto)
    return proto


def _make_args(
    *,
    role_mode: str = "embodied_assistant",
    supervisor_view: str = "tpv",
    latency_mode: str = "off",
    fixed_latency_s: float = 0.0,
    tts_mode: str = "off",
    human_tts: bool = False,
    action_chunk_s: float = 1.0,
    barge_in: bool = False,
    human_persona: str = "speed_demon",
    save_audio_dir: str = "",
) -> argparse.Namespace:
    return argparse.Namespace(
        role_mode=role_mode,
        supervisor_view=supervisor_view,
        latency_mode=latency_mode,
        fixed_latency_s=fixed_latency_s,
        latency_scale=1.0,
        render_fps=12.0,
        min_action_duration_s=0.5,
        max_sim_time_s=0.0,
        action_chunk_s=action_chunk_s,
        barge_in=barge_in,
        human_persona=human_persona,
        human_policy_mode="persona_audit",
        tts_mode=tts_mode,
        audio_tokenizer_mode="off",
        tts_words_per_second=2.5,
        human_tts=human_tts,
        save_audio_dir=save_audio_dir,
    )


class EmbodiedAssistantTest(unittest.TestCase):
    def test_cli_config_orchestrator_passthrough_and_mode1_invariance(self) -> None:
        parser = runner_cli.build_parser()
        ns_default = parser.parse_args(
            ["--task-id", "WATCH-103004", "--assistant-provider", "http-json"]
        )
        default_cfg = runner_config.resolve_config(ns_default, {}, "r1")
        self.assertEqual(default_cfg.role_mode, "wearable_assistant")
        self.assertEqual(default_cfg.supervisor_view, "tpv")
        self.assertNotIn("role_mode", default_cfg.public_dict())
        self.assertNotIn("supervisor_view", default_cfg.public_dict())
        default_cmd = runner_orch._worker_command(
            Path("/repo"),
            default_cfg,
            Path("/repo/m.json"),
            Path("/tmp/b.json"),
            Path("/tmp/w"),
            Path("/tmp/r.jsonl"),
            0,
            "0",
        )
        self.assertFalse(any(arg.startswith("--role-mode") for arg in default_cmd))
        self.assertFalse(any(arg.startswith("--supervisor-view") for arg in default_cmd))

        ns_mode2 = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-provider",
                "http-json",
                "--role-mode",
                "embodied_assistant",
                "--supervisor-view",
                "both",
            ]
        )
        mode2_cfg = runner_config.resolve_config(ns_mode2, {}, "r2")
        self.assertEqual(mode2_cfg.role_mode, "embodied_assistant")
        self.assertEqual(mode2_cfg.supervisor_view, "both")
        pub = mode2_cfg.public_dict()
        self.assertEqual(pub["role_mode"], "embodied_assistant")
        self.assertEqual(pub["supervisor_view"], "both")
        mode2_cmd = runner_orch._worker_command(
            Path("/repo"),
            mode2_cfg,
            Path("/repo/m.json"),
            Path("/tmp/b.json"),
            Path("/tmp/w"),
            Path("/tmp/r.jsonl"),
            0,
            "0",
        )
        self.assertIn("--role-mode=embodied_assistant", mode2_cmd)
        self.assertIn("--supervisor-view=both", mode2_cmd)
        roundtrip = runner_config._manifest_configuration_defaults(
            {"configuration": pub}
        )
        self.assertEqual(roundtrip["runtime"]["role_mode"], "embodied_assistant")
        self.assertEqual(roundtrip["runtime"]["supervisor_view"], "both")

        lat_cfg = LatencyConfig.from_namespace(
            types.SimpleNamespace(
                role_mode="embodied_assistant", supervisor_view="both"
            )
        )
        self.assertEqual(lat_cfg.role_mode, "embodied_assistant")
        self.assertEqual(lat_cfg.supervisor_view, "both")

    def test_persona_supervisor_role_and_privacy_isolation(self) -> None:
        spec = resolve_persona("speed_demon", role="human_supervisor")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.role, "human_supervisor")
        card = spec.human_card()
        asst_block = spec.assistant_block()
        self.assertIn(_COMMON_SUPERVISOR_NOTE, card)
        self.assertIn("Familiarity with this house (PRIVATE)", card)
        self.assertIn("Trust in the assistant (PRIVATE)", card)
        self.assertNotIn("PRIVATE", asst_block)
        self.assertNotIn("Trust in the assistant", asst_block)
        self.assertNotIn("Familiarity with this house", asst_block)
        self.assertIn("Speed preference", asst_block) if False else self.assertIn(
            "solving the task fast", asst_block
        )

    @unittest.skipUnless(
        importlib.util.find_spec("numpy") is not None,
        "requires numpy (verified in isaac-python-5.1)",
    )
    def test_isaac_env_tpv_rendering_isolation_and_transport_whitelist(self) -> None:
        from simulator.environment.isaac_env import IsaacEnv

        fpv_rgb = _rgb((255, 0, 0))
        tpv_rgb = _rgb((0, 0, 255))
        advance_calls = {"count": 0}
        drive_tpv_calls: list[tuple] = []

        fake_fpv_render = types.ModuleType("fpv_render")
        fake_fpv_render.DEFAULT_READBACK_RETRIES = 1
        fake_fpv_render.advance_once = lambda _rcfg: advance_calls.__setitem__(
            "count", advance_calls["count"] + 1
        )
        fake_fpv_render.read_rgb = lambda ann, _w, _h, max_retries=1: types.SimpleNamespace(
            rgb=tpv_rgb if ann == "ANNOT_TPV" else fpv_rgb,
            diagnostics=types.SimpleNamespace(retries=0),
        )
        fake_smplh_cam = types.ModuleType("smplh_camera")
        fake_smplh_cam.drive_tpv = lambda cop, eye, target: drive_tpv_calls.append(
            (cop, eye, target)
        )

        def _make_stub_env(render_tpv: bool) -> IsaacEnv:
            env = object.__new__(IsaacEnv)
            env.render_obs = True
            env.render_tpv = render_tpv
            env._tpv_frames = []
            env._last_tpv_rgb = None
            env._tpv_cam_state = {}
            env._eye_poses = []
            env._frame_segs = []
            env._last_eye = ("EYE_FPV", (1.0, 2.0, 3.0))
            env._last_delivered_pose = "POSE_FPV"
            env._vis_full = {"fridge_1"}
            env._counters = {}
            env._t = {}
            env._static_no_motion_capture = False
            env._suppress_failed_zero_motion_capture = False
            env.ctx = {
                "a_f": "ANNOT_FPV",
                "a_t": "ANNOT_TPV",
                "tcop": "TCOP",
                "rcfg": object(),
                "W": 8,
                "Hh": 8,
            }
            env.scene_obj = types.SimpleNamespace(
                relations=lambda source="physics": set(),
                held=set(),
                solid_boxes=lambda: [],
            )
            env.env = types.SimpleNamespace(
                motion=types.SimpleNamespace(frames=[]),
                st=types.SimpleNamespace(root_xy=(1.0, 2.0)),
            )
            env._trace_current_at = set()
            env._authored_trace = []
            env.score = lambda: {"success": False}
            env._goal_checklist = lambda: []
            env.put_verb = "PutInside"
            env.scene = "bt_clean_kitchen"
            env._vis_record = lambda: None
            env._actionable_objects = lambda: ["[Walk] <fridge_1>"]
            env._render_frame_state = lambda _fr, _idx: (None, None, None, "CAM", False)
            env._ensure_dynamic_render_proxy = lambda _j, update=True: None
            env._apply_clutter_render_frame = lambda _idx: None
            env._author_render_frame = lambda *a, **k: None
            env._apply_visual_state_render_frame = lambda _idx: None
            env._drive_render_camera = lambda _out: None
            env._converge_render_history = lambda consume=True: 0
            env._store_dense_render_frame = lambda *a, **k: None
            env._store_render_delivery = lambda *a, **k: None
            env._cached_render_delivery = lambda *a, **k: None
            env._dense_execution_key = lambda _frames: ("k",)
            env._reuse_last_dense_delivery = lambda *a, **k: False
            env._start_frame = lambda: types.SimpleNamespace(
                xy=(1.0, 2.0), fpv_mode="walk", seg="walk"
            )
            env._seg_start = None
            env._seg_pick_indices = lambda _n: [None]
            env._visual_state_changed_this_command = False
            env.n_seg_frames = 1
            env.strict_uniform_action_frames = False
            env._clutter_render_replay = None
            env._last_render_readback = None
            env._last_readback_zero_dt = 0
            return env

        fake_reset = types.SimpleNamespace(
            freeze_graspables=lambda *_a, **_k: {},
            restore_graspables=lambda *_a, **_k: None,
        )
        extra_mods: dict[str, types.ModuleType] = {
            "fpv_render": fake_fpv_render,
            "smplh_camera": fake_smplh_cam,
        }
        if "PIL" not in sys.modules:
            try:
                import PIL.Image  # noqa: F401
            except ImportError:
                fake_pil = types.ModuleType("PIL")
                fake_image_mod = types.ModuleType("PIL.Image")

                class _FakeImg:
                    def __init__(self, rgb_obj) -> None:
                        self._color = rgb_obj.color

                    def save(self, buf, format="PNG", compress_level=1) -> None:  # noqa: A002
                        buf.write(base64.b64decode(_png_b64(self._color)))

                fake_image_mod.fromarray = lambda rgb_obj: _FakeImg(rgb_obj)
                fake_pil.Image = fake_image_mod
                extra_mods["PIL"] = fake_pil
                extra_mods["PIL.Image"] = fake_image_mod
        with (
            patch.dict(sys.modules, extra_mods),
            patch("simulator.environment.isaac_env._reset", fake_reset),
        ):
            env_off = _make_stub_env(render_tpv=False)
            obs_off = env_off.observe()
            self.assertNotIn("tpv_frames", obs_off)
            self.assertNotIn("tpv_frame", obs_off)
            self.assertEqual(drive_tpv_calls, [])
            ser_off = serialize_observation(obs_off, profile="agent")
            self.assertNotIn("tpv_frames", ser_off)
            self.assertNotIn("tpv_frame", ser_off)

            advance_calls["count"] = 0
            env_on = _make_stub_env(render_tpv=True)
            obs_on = env_on.observe()
            self.assertIn("tpv_frames", obs_on)
            self.assertIn("tpv_frame", obs_on)
            self.assertEqual(len(obs_on["tpv_frames"]), 1)
            self.assertEqual(len(drive_tpv_calls), 1)
            # advance_once must NOT be called twice for TPV (0 here because advance_simulation=False on start frame)
            self.assertLessEqual(advance_calls["count"], 1)
            # Verify FPV & visibility state untouched
            self.assertEqual(len(env_on._eye_poses), 1)
            self.assertEqual(env_on._eye_poses[0], ("EYE_FPV", (1.0, 2.0, 3.0)))
            self.assertEqual(env_on._frame_segs, ["walk"])
            self.assertEqual(env_on._last_eye, ("EYE_FPV", (1.0, 2.0, 3.0)))
            self.assertEqual(env_on._last_delivered_pose, "POSE_FPV")
            self.assertEqual(env_on._vis_full, {"fridge_1"})
            # Verify single advance_once on real motion frame
            advance_calls["count"] = 0
            env_on._render_one(
                types.SimpleNamespace(xy=(1.0, 2.0), fpv_mode="walk", seg="walk"),
                frame_index=None,
                advance_simulation=True,
            )
            self.assertEqual(advance_calls["count"], 1)
            ser_on = serialize_observation(obs_on, profile="agent")
            self.assertEqual(ser_on["tpv_frames"], obs_on["tpv_frames"])
            self.assertEqual(ser_on["tpv_frame"], obs_on["tpv_frame"])

    def test_mode2_end_to_end_preemption_isolation_and_error_absorption(self) -> None:
        fpv_b64 = _png_b64((255, 0, 0))
        tpv_b64 = _png_b64((0, 0, 255))
        fake_env = _FakeMode2Env(
            fpv_b64=fpv_b64,
            tpv_b64=tpv_b64,
            walk_chunks=3,
            error_on_cmd="[Walk] <bad> (9)",
        )
        asst = _FakeAssistantBackend(
            [
                "<reasoning>go to fridge</reasoning><action>[Walk] <fridge_1> (1); [Walk] <bad> (9)</action><speak>Heading to fridge.</speak>",
                "<reasoning>supervisor redirected me</reasoning><action>[Walk] <sink_2> (2)</action><speak>Going to sink.</speak>",
                "<reasoning>all set</reasoning><action></action><speak>$done$</speak>",
            ]
        )
        sup_replies = [
            "$silent$",
            "$error$ Stop, go to the sink instead!",
            "$silent$",
            "$silent$",
        ]
        with (
            _MockSupervisorServer(sup_replies) as srv,
            tempfile.TemporaryDirectory() as tmpdir,
            _frame_image_patch(),
        ):
            proto = _make_proto(srv.url, max_ticks=8)
            dlog = DialogueLog(
                str(Path(tmpdir) / "dialogue.jsonl"),
                task_id="WATCH-103004",
                scene="bt_clean_kitchen",
                seed=0,
                arm="embodied",
            )
            args = _make_args(
                role_mode="embodied_assistant",
                supervisor_view="tpv",
                latency_mode="off",
                action_chunk_s=1.0,
                human_persona="speed_demon",
            )
            bel.run_episode(
                fake_env,
                proto,
                asst,
                dlog,
                args,
                fake_env._obs(walk_in_progress=False),
                task_id="WATCH-103004",
            )
            dlog.close(stop_reason=proto._stop_reason)

            counters = bel.eval_counters(proto, asst)
            self.assertEqual(counters["role_mode"], "embodied_assistant")
            self.assertEqual(counters["supervisor_view"], "tpv")
            self.assertEqual(counters["walk_preempted"], 1)
            self.assertEqual(counters["supervisor_interrupts"], 1)
            self.assertEqual(fake_env.cancels, 1)
            self.assertEqual(proto._stop_reason, "assistant_done")

            # Verify supervisor ONLY got TPV frames + persona card, never raw handles
            self.assertGreaterEqual(len(srv.requests), 2)
            for req in srv.requests:
                self.assertIn(_COMMON_SUPERVISOR_NOTE, req["system"])
                for msg in req["messages"]:
                    self.assertNotIn("<fridge_1>", msg["text"])
                    self.assertNotIn("_visible_object_keys_full", msg["text"])
                self.assertEqual(req["messages"][-1]["images_b64"], [tpv_b64])

            # Verify Assistant got preempted walk notice + supervisor correction
            second_turn_text = " ".join(
                part["text"]
                for part in asst.calls[1][0]["content"]
                if part.get("type") == "text"
            )
            self.assertIn("interrupted mid-trajectory", second_turn_text)
            self.assertIn("Stop, go to the sink instead!", second_turn_text)
            self.assertIn("[Walk] <sink_2> (2)", fake_env.steps)

            # Verify recoverable CommandParseError absorption
            bad_env = _FakeMode2Env(
                fpv_b64=fpv_b64,
                tpv_b64=tpv_b64,
                walk_chunks=1,
                error_on_cmd="[Walk] <fridge_1> (1)",
            )
            bad_asst = _FakeAssistantBackend(
                [
                    "<reasoning>try fridge</reasoning><action>[Walk] <fridge_1> (1)</action><speak></speak>",
                    "<reasoning>retry sink</reasoning><action>[Walk] <sink_2> (2)</action><speak></speak>",
                    "<reasoning>done</reasoning><action></action><speak>$done$</speak>",
                ]
            )
            proto2 = _make_proto(srv.url, max_ticks=6)
            dlog2 = DialogueLog(
                str(Path(tmpdir) / "dialogue2.jsonl"),
                task_id="WATCH-103004",
                scene="bt_clean_kitchen",
                seed=0,
                arm="embodied",
            )
            bel.run_episode(
                bad_env,
                proto2,
                bad_asst,
                dlog2,
                _make_args(latency_mode="off", action_chunk_s=0.0),
                bad_env._obs(walk_in_progress=False),
                task_id="WATCH-103004",
            )
            dlog2.close(stop_reason=proto2._stop_reason)
            self.assertEqual(proto2._n.get("step_refused", 0), 1)
            self.assertEqual(proto2._stop_reason, "assistant_done")

    def test_mode2_realtime_latency_and_estimated_tts_chunks_before_preemption(
        self,
    ) -> None:
        fpv_b64 = _png_b64((255, 0, 0))
        tpv_b64 = _png_b64((0, 0, 255))
        fake_env = _FakeMode2Env(
            fpv_b64=fpv_b64,
            tpv_b64=tpv_b64,
            walk_chunks=5,
            frames_per_chunk=12,
        )
        asst = _FakeAssistantBackend(
            [
                "<reasoning>walk</reasoning><action>[Walk] <fridge_1> (1)</action><speak>Walking.</speak>",
                "<reasoning>redirect</reasoning><action>[Walk] <sink_2> (2)</action><speak></speak>",
                "<reasoning>done</reasoning><action></action><speak>$done$</speak>",
            ]
        )
        sup_replies = [
            "$silent$",
            "$error$ Stop, go to sink now!",
            "$silent$",
            "$silent$",
        ]
        with (
            _MockSupervisorServer(sup_replies) as srv,
            tempfile.TemporaryDirectory() as tmpdir,
            _frame_image_patch(),
        ):
            proto = _make_proto(srv.url, max_ticks=10)
            dlog = DialogueLog(
                str(Path(tmpdir) / "dialogue_rt.jsonl"),
                task_id="WATCH-103004",
                scene="bt_clean_kitchen",
                seed=0,
                arm="embodied_rt",
            )
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.1,
                tts_mode="estimated",
                human_tts=True,
                action_chunk_s=1.0,
                human_persona="speed_demon",
            )
            bel.run_episode(
                fake_env,
                proto,
                asst,
                dlog,
                args,
                fake_env._obs(walk_in_progress=False),
                task_id="WATCH-103004",
            )
            dlog.close(stop_reason=proto._stop_reason)
            # While the supervisor utterance was in flight, Assistant resumed walk chunks
            self.assertGreaterEqual(fake_env.resumes, 1)
            self.assertEqual(fake_env.cancels, 1)
            self.assertEqual(proto._n.get("walk_preempted", 0), 1)
            self.assertGreater(proto._sim_clock.sim_time_s, 0.0)

    def test_summarize_ablation_mode2_columns_optional(self) -> None:
        from scripts import summarize_ablation

        with tempfile.TemporaryDirectory() as tmp:
            arm1 = Path(tmp) / "01_mode1"
            arm1.mkdir()
            (arm1 / "WATCH-103004_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "task_id": "WATCH-103004",
                        "eval_valid": True,
                        "task_goal": {"met": True, "progress": 1.0},
                        "counters": {"latency": {"sim_time_s": 10.0}},
                    }
                )
            )
            row1 = summarize_ablation._load_arm(arm1, {"WATCH-103004": "WATCH"})
            md1 = summarize_ablation.format_markdown_table([row1])
            self.assertNotIn("| Role |", md1)
            self.assertNotIn("| Sup Int |", md1)

            arm2 = Path(tmp) / "02_mode2"
            arm2.mkdir()
            (arm2 / "WATCH-103004_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "task_id": "WATCH-103004",
                        "eval_valid": True,
                        "task_goal": {"met": True, "progress": 1.0},
                        "counters": {
                            "role_mode": "embodied_assistant",
                            "supervisor_interrupts": 3,
                            "latency": {"sim_time_s": 12.0},
                        },
                    }
                )
            )
            row2 = summarize_ablation._load_arm(arm2, {"WATCH-103004": "WATCH"})
            md2 = summarize_ablation.format_markdown_table([row1, row2])
            self.assertIn("| Role | Sup Int |", md2)
            self.assertIn("embodied_assistant", md2)
            self.assertIn("| 3 |", md2)

    def test_summarize_ablation_put_puton_forbidden_equivalence(self) -> None:
        from scripts import summarize_ablation

        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp) / "01_mode2"
            arm.mkdir()
            (arm / "WATCH-14014_taskpack_eval.json").write_text(
                json.dumps(
                    {
                        "task_id": "WATCH-14014",
                        "eval_valid": True,
                        "task_goal": {"met": True, "progress": 1.0},
                        "native_taskpack_outcome": {"contract_world_success": True},
                        "process_metrics": {
                            "assistant_spoken_turns": 2,
                            "forbidden_successful_commands": [
                                "[PutOn] <glass_spiked> (1) <guest_table> (1)"
                            ],
                            "successful_commands": [
                                "[Put] <glass_spiked> (1) <guest_table> (1)"
                            ],
                        },
                        "counters": {
                            "role_mode": "embodied_assistant",
                            "latency": {"sim_time_s": 12.0},
                        },
                    }
                )
            )
            row = summarize_ablation._load_arm(arm, {"WATCH-14014": "WATCH"})
            self.assertEqual(row["pass_pct"], "0.0% (0/1)")

    def test_mode2_sets_score_baseline_and_uses_motion_frames_last(self) -> None:
        from simulator.interaction import episode_loop as bel

        class _MotionCountEnv:
            def __init__(self) -> None:
                self._counters = {"motion_frames_last": 12}

            def capture_score_baseline(self) -> dict:
                return {"success": False, "progress_positive": 0.0}

            def step(self, cmd: str) -> dict:
                del cmd
                self._counters["motion_frames_last"] = 12
                return {
                    "frame": "f1",
                    "frames": ["f1", "f2", "f3", "f4"],
                    "tpv_frame": "t1",
                    "tpv_frames": ["t1", "t2", "t3", "t4"],
                    "objects": ["cup"],
                    "held": [],
                    "score": {"success": False},
                    "walk_in_progress": False,
                }

        class _Mode2Proto:
            def __init__(self) -> None:
                self.max_ticks = 3
                self.per_interval = 4
                self.max_frames = 64
                self._n: dict = {}
                self._tk: dict = {"t_gen_s": []}
                self._pending_cmds: list[str] = []
                self._transcript: list[dict] = []
                self._assistant_turn_trace: list[dict] = []
                self._human_action_trace: list[dict] = []
                self._last_cmd_error = ""
                self._stop_reason = ""
                self._last_human_audio = None
                self._last_assistant_audio = None
                self._persona = types.SimpleNamespace(
                    name="speed_demon",
                    role="human_supervisor",
                    kokoro_voice="am_puck",
                    kokoro_speed=1.2,
                )

            def _obs_frames(self, obs: dict) -> list:
                return list(obs.get("frames") or [])

            def _supervisor_turn(self, *args, **kwargs) -> dict:
                return {"mode": "silence", "say": "", "done": False, "raw": "$silent$"}

            def _embodied_assistant_messages(self, *args, **kwargs) -> list[dict]:
                return [{"role": "user", "content": "act"}]

            def _parse_embodied_assistant(self, raw: str, obs: dict):
                if "Walk" in raw:
                    return (["[Walk] <cup> (1)"], "", False)
                return ([], "", True)

            def _tadd(self, key: str, t0: float) -> float:
                del key, t0
                return 0.0

        class _SeqBackend:
            def __init__(self) -> None:
                self._outs = [
                    "<action>[Walk] <cup> (1)</action>",
                    "<action>$done$</action>",
                ]

            def generate(self, msgs: list[dict]) -> str:
                del msgs
                return self._outs.pop(0) if self._outs else "<action>$done$</action>"

        class _Log:
            def set_tick(self, _t: int) -> None:
                pass

            def set_frame(self, _n: int | None) -> None:
                pass

            def advance_frames(self, _n: int) -> None:
                pass

            def marker(self, *a, **kw) -> None:
                pass

            def silence(self, *a, **kw) -> None:
                pass

            def command(self, *a, **kw) -> None:
                pass

            def utterance(self, *a, **kw) -> None:
                pass

        interaction = types.SimpleNamespace(
            spec=types.SimpleNamespace(family="WATCH", continuous_watch=True),
            opening=types.SimpleNamespace(continuous_watch=True, actions=()),
            instruction_text="Move the cup",
            human_persona=None,
            is_continuous_watch=True,
        )
        args = types.SimpleNamespace(
            role_mode="embodied_assistant",
            supervisor_view="tpv",
            latency_mode="measured",
            fixed_latency_s=0.0,
            latency_scale=1.0,
            render_fps=12.0,
            min_action_duration_s=0.5,
            max_sim_time_s=0.0,
            barge_in=True,
            action_chunk_s=1.0,
            tts_mode="off",
            audio_tokenizer_mode="off",
            tts_words_per_second=2.5,
            human_tts=False,
            save_audio_dir="",
            human_persona="speed_demon",
            human_policy_mode="persona_audit",
            assistant_frame_cap=32,
            human_frame_cap=32,
        )
        env = _MotionCountEnv()
        proto = _Mode2Proto()
        bel.run_episode(
            env,
            proto,
            _SeqBackend(),
            _Log(),
            args,
            {
                "frame": "f0",
                "frames": ["f0"],
                "tpv_frame": "t0",
                "tpv_frames": ["t0"],
                "objects": ["cup"],
                "held": [],
                "score": {"success": False},
            },
            task_id="",
            interaction=interaction,
        )
        self.assertEqual(proto._n.get("score_baseline_captured"), 1)
        self.assertEqual(proto._n.get("score_baseline_tick"), 0)
        # 12 motion_frames_last @ 12 fps = 1.0s (NOT 4 sampled obs frames = 0.333s)
        self.assertAlmostEqual(proto._sim_clock.sim_time_s, 1.0, places=3)

    def test_mode2_io_capture_records_frames_for_video(self) -> None:
        from benchmark.runner import video as runner_video
        from simulator.interaction import io_capture
        from simulator.interaction.assistant_backend import HttpJsonAssistant

        class _PngImage:
            def __init__(self, color: tuple[int, int, int]) -> None:
                self._bytes = base64.b64decode(_png_b64(color))

            def save(self, stream, *, format: str = "PNG", compress_level: int = 1) -> None:
                del compress_level
                if format != "PNG":
                    raise AssertionError(f"unexpected format: {format}")
                stream.write(self._bytes)

        class _Env:
            def __init__(self) -> None:
                self.action_chunk_s = 1.0
                self._counters = {"motion_frames_last": 12}

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def step(self, cmd: str) -> dict:
                del cmd
                return {
                    "frames": [_PngImage((10, 120, 200))],
                    "tpv_frames": [_PngImage((200, 100, 10))],
                    "objects": ["cup"],
                    "held": [],
                    "walk_in_progress": False,
                    "score": {"success": False},
                }

        class _Proto:
            def __init__(self) -> None:
                self.per_interval = 4
                self.max_frames = 32
                self.max_ticks = 6
                self._n: dict = {}
                self._tk: dict = {"t_gen_s": []}
                self._transcript: list = []

            def _obs_frames(self, obs: dict) -> list:
                return list(obs.get("frames") or [])

            def _supervisor_turn(self, *args, **kwargs) -> dict:
                return {"mode": "silence", "say": "", "done": False, "raw": "$silent$"}

            def _embodied_assistant_messages(self, obs, *, first=False, frames=None, heard="", **kwargs) -> list[dict]:
                content = [{"type": "image", "image": fr} for fr in (frames or [])]
                content.append({"type": "text", "text": heard or "act"})
                if first:
                    return [
                        {"role": "system", "content": "embodied"},
                        {"role": "user", "content": content},
                    ]
                return [{"role": "user", "content": content}]

            def _parse_embodied_assistant(self, raw: str, obs: dict):
                del obs
                if "Walk" in raw:
                    return (["[Walk] <cup> (1)"], "Walking to cup.", False)
                return ([], "Done.", True)

            def _tadd(self, key: str, t0: float) -> float:
                del key, t0
                return 0.0

        class _Log:
            def set_tick(self, _t: int) -> None:
                pass

            def set_frame(self, _n: int | None) -> None:
                pass

            def advance_frames(self, _n: int) -> None:
                pass

            def marker(self, *a, **kw) -> None:
                pass

            def silence(self, *a, **kw) -> None:
                pass

            def command(self, *a, **kw) -> None:
                pass

            def utterance(self, *a, **kw) -> None:
                pass

        with _MockSupervisorServer(
            [
                "<action>[Walk] <cup> (1)</action><speak>Walking.</speak>",
                "<action>$done$</action><speak>Done.</speak>",
            ]
        ) as server:
            backend = HttpJsonAssistant(
                url=server.url,
                max_new_tokens=64,
                frame_cap=8,
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                cap = io_capture.attach(backend, tmpdir, "mode2_vid_test")
                self.assertIsNotNone(cap)
                interaction = types.SimpleNamespace(
                    spec=types.SimpleNamespace(family="WATCH", continuous_watch=True),
                    opening=types.SimpleNamespace(continuous_watch=True, actions=()),
                    instruction_text="Move the cup",
                    human_persona=None,
                    is_continuous_watch=True,
                )
                args = types.SimpleNamespace(
                    role_mode="embodied_assistant",
                    supervisor_view="tpv",
                    latency_mode="off",
                    fixed_latency_s=0.0,
                    latency_scale=1.0,
                    render_fps=12.0,
                    min_action_duration_s=0.5,
                    max_sim_time_s=0.0,
                    barge_in=False,
                    action_chunk_s=0.0,
                    tts_mode="off",
                    audio_tokenizer_mode="off",
                    tts_words_per_second=2.5,
                    human_tts=False,
                    save_audio_dir="",
                    human_persona="speed_demon",
                    human_policy_mode="persona_audit",
                    assistant_frame_cap=32,
                    human_frame_cap=32,
                )
                bel.run_episode(
                    _Env(),
                    _Proto(),
                    backend,
                    _Log(),
                    args,
                    {
                        "frames": [_PngImage((30, 60, 90))],
                        "tpv_frames": [_PngImage((90, 60, 30))],
                        "objects": ["cup"],
                        "held": [],
                        "score": {"success": False},
                    },
                    task_id="",
                    interaction=interaction,
                )
                assert cap is not None
                index = cap.close({})
                self.assertEqual(index["capture_errors"], [])
                self.assertGreaterEqual(len(index["turns"]), 2)
                self.assertGreaterEqual(index["disk"]["n_unique_images"], 1)
                self.assertTrue(all(t.get("requests") for t in index["turns"]))
                frames = runner_video._collect_frames(Path(cap.dir), index)
                self.assertGreaterEqual(len(frames), 2)

    def test_mode2_grammar_includes_walk_and_lookaround(self) -> None:
        proto = object.__new__(IsaacAgentLoop)
        proto._human_persona = None
        proto._humanize_task = lambda t: str(t)
        proto._objlist_block = lambda objs, desc, vis: "Objects: cup\n"
        proto._frame_image = lambda f: f
        msgs = proto._embodied_assistant_messages(
            {"objects": ["cup"], "held": [], "put_verb": "PutInside", "task": "Move cup"},
            first=True,
            frames=[],
        )
        text = " ".join(
            part.get("text", "")
            for part in msgs[1]["content"]
            if part.get("type") == "text"
        )
        self.assertIn("[Walk] <target> (1)", text)
        self.assertIn("[LookAround]", text)
        self.assertIn("[Open] <object> (1)", text)
        self.assertNotIn("names the assistant gave you", text)

    def test_mode2_supervisor_turn_strips_leaked_error_prefix(self) -> None:
        cases = [
            ("$error$ Stop now!", "error", "Stop now!"),
            ("$error$ Error: Open the freezer first.", "error", "Open the freezer first."),
            ("Error: you should open the freezer", "error", "you should open the freezer"),
            ("Error you are holding an ice cream.", "error", "you are holding an ice cream."),
            ("Interrupt: go to the sink instead.", "interrupt", "go to the sink instead."),
        ]
        for raw, exp_mode, exp_say in cases:
            with self.subTest(raw=raw):
                proto = object.__new__(IsaacAgentLoop)
                proto._n = {}
                proto._human_persona = None
                proto._supervisor_prompt = lambda *a, **kw: ("sys", "usr")
                proto._obs_frames = lambda o: []
                proto._request_human_completion = lambda req, say, nf: {"text": raw}
                out = proto._supervisor_turn({"objects": []}, "", [])
                self.assertEqual(out["mode"], exp_mode)
                self.assertEqual(out["say"], exp_say)

    def test_mode2_dialogue_log_excludes_raw_commands_from_utterances(self) -> None:
        class _Env:
            action_chunk_s = 0.0
            _counters = {"motion_frames_last": 12}

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def step(self, cmd: str) -> dict:
                del cmd
                return {
                    "frames": ["f1"],
                    "tpv_frames": ["t1"],
                    "objects": ["cup"],
                    "held": [],
                    "walk_in_progress": False,
                    "score": {"success": False},
                }

        class _Proto:
            per_interval = 4
            max_frames = 32
            max_ticks = 4
            _n: dict = {}
            _tk: dict = {"t_gen_s": []}
            _transcript: list = []

            def _obs_frames(self, obs: dict) -> list:
                return list(obs.get("frames") or [])

            def _supervisor_turn(self, *a, **kw) -> dict:
                return {"mode": "silence", "say": "", "done": False, "raw": "$silent$"}

            def _embodied_assistant_messages(self, *a, **kw) -> list[dict]:
                return [{"role": "user", "content": "act"}]

            def _parse_embodied_assistant(self, raw: str, obs: dict):
                del obs
                if "Grab" in raw:
                    return (["[Grab] <cup> (1)"], "Grabbing the cup.", False)
                return ([], "All done.", True)

            def _tadd(self, key: str, t0: float) -> float:
                del key, t0
                return 0.0

        with tempfile.TemporaryDirectory() as tmpdir:
            dpath = Path(tmpdir) / "dialogue.json"
            dlog = DialogueLog(str(dpath), task_id="T1", scene="s", seed=0, arm="embodied")
            proto = _Proto()
            proto._n = {}
            proto._tk = {"t_gen_s": []}
            proto._transcript = []
            args = types.SimpleNamespace(
                role_mode="embodied_assistant",
                supervisor_view="tpv",
                latency_mode="off",
                fixed_latency_s=0.0,
                latency_scale=1.0,
                render_fps=12.0,
                min_action_duration_s=0.5,
                max_sim_time_s=0.0,
                barge_in=False,
                action_chunk_s=0.0,
                tts_mode="off",
                audio_tokenizer_mode="off",
                tts_words_per_second=2.5,
                human_tts=False,
                save_audio_dir="",
                human_persona="speed_demon",
                human_policy_mode="persona_audit",
                assistant_frame_cap=32,
                human_frame_cap=32,
            )
            bel.run_episode(
                _Env(),
                proto,
                _FakeAssistantBackend(
                    ["<action>[Grab] <cup> (1)</action><speak>Grabbing the cup.</speak>", "<action>$done$</action>"]
                ),
                dlog,
                args,
                {"frames": ["f0"], "tpv_frames": ["t0"], "objects": ["cup"], "held": [], "score": {"success": False}},
                task_id="",
            )
            dlog.close(stop_reason=proto._stop_reason)
            data = json.loads(dpath.read_text(encoding="utf-8"))
            utt_texts = [e["text"] for e in data["events"] if e.get("kind") == "utterance"]
            self.assertEqual(utt_texts, ["Grabbing the cup.", "All done."])
            self.assertTrue(
                any(
                    e.get("marker") == "env_step" and e.get("text") == "[Grab] <cup> (1)"
                    for e in data["events"]
                )
            )

    def test_mode2_supervisor_prefers_error_interrupt_over_done_substring(self) -> None:
        proto = object.__new__(IsaacAgentLoop)
        proto._n = {}
        proto._human_persona = None
        proto._supervisor_prompt = lambda *a, **kw: ("sys", "usr")
        proto._obs_frames = lambda o: []
        proto._request_human_completion = lambda req, say, nf: {
            "text": "$interrupt$ You are not $done$ yet, grab the cup."
        }
        out = proto._supervisor_turn({"objects": []}, "", [])
        self.assertFalse(out["done"])
        self.assertEqual(out["mode"], "interrupt")
        self.assertIn("grab the cup", out["say"])

    def test_mode2_parse_repairs_one_arg_put_and_reports_guard_error(self) -> None:
        proto = object.__new__(IsaacAgentLoop)
        proto._last_cmd_error = ""
        proto._extract_commands = lambda scope, objs: [scope.strip()]
        proto._repair_one_arg_put = lambda cmd, held: (
            f"[PutInside] <{held[0]}> (1) <chiller> (1)"
            if cmd == "[PutInside] <chiller> (1)" and held
            else cmd
        )
        cmds, _say, _done = proto._parse_embodied_assistant(
            "<action>[PutInside] <chiller> (1)</action><speak></speak>",
            {"objects": ["milk", "chiller"], "held": ["milk"]},
        )
        self.assertEqual(cmds, ["[PutInside] <milk> (1) <chiller> (1)"])
        cmds_bad, _say2, _done2 = proto._parse_embodied_assistant(
            "<action>[Grab] <a> (1)\n[Grab] <b> (1)</action><speak></speak>",
            {"objects": ["a", "b"], "held": ["x"]},
        )
        self.assertEqual(cmds_bad, [])
        self.assertTrue(proto._last_cmd_error.startswith("Action rejected by guard:"))

    def test_mode2_clears_last_assistant_say_uses_perf_counter_and_handles_outcome_fail(self) -> None:
        seen_sup_say: list[str] = []
        seen_goal_texts: list[str] = []

        class _FailOutcomeEnv:
            action_chunk_s = 0.0
            _counters = {"motion_frames_last": 12}

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def step(self, cmd: str) -> dict:
                del cmd
                return {
                    "frames": ["f1"],
                    "tpv_frames": ["t1"],
                    "objects": ["cup"],
                    "held": [],
                    "walk_in_progress": False,
                    "outcomes": [{"primitive": "grab", "reason": "OUT_OF_REACH", "ok": False}],
                    "score": {"success": False},
                }

        class _Mode2CheckProto:
            per_interval = 4
            max_frames = 32
            max_ticks = 4
            _n: dict = {}
            _tk: dict = {"t_gen_s": []}
            _transcript: list = []

            def _obs_frames(self, obs: dict) -> list:
                return list(obs.get("frames") or [])

            def _supervisor_turn(self, obs, assistant_say, sup_frames, **kw) -> dict:
                del obs, sup_frames
                seen_sup_say.append(assistant_say)
                seen_goal_texts.append(kw.get("goal_text", ""))
                return {"mode": "silence", "say": "", "done": False, "raw": "$silent$"}

            def _embodied_assistant_messages(self, *a, **kw) -> list[dict]:
                seen_goal_texts.append(kw.get("goal_text", ""))
                return [{"role": "user", "content": "act"}]

            def _parse_embodied_assistant(self, raw: str, obs: dict):
                del obs
                if "Grab" in raw:
                    return (["[Grab] <cup> (1)", "[Walk] <table_1> (1)"], "Checking cup.", False)
                return ([], "", True)

            def _tadd(self, key: str, t0: float) -> float:
                import time

                dt = time.perf_counter() - t0
                self._n[key] = self._n.get(key, 0.0) + dt
                return dt

        proto = _Mode2CheckProto()
        proto._n = {}
        proto._tk = {"t_gen_s": []}
        proto._transcript = []
        with tempfile.TemporaryDirectory() as tmpdir:
            dlog = DialogueLog(str(Path(tmpdir) / "d.json"), task_id="T", scene="s", seed=0, arm="m2")
            args = types.SimpleNamespace(
                role_mode="embodied_assistant",
                supervisor_view="tpv",
                latency_mode="off",
                fixed_latency_s=0.0,
                latency_scale=1.0,
                render_fps=12.0,
                min_action_duration_s=0.5,
                max_sim_time_s=0.0,
                barge_in=True,
                action_chunk_s=0.0,
                tts_mode="off",
                audio_tokenizer_mode="off",
                tts_words_per_second=2.5,
                human_tts=False,
                save_audio_dir="",
                human_persona="speed_demon",
                human_policy_mode="persona_audit",
                assistant_frame_cap=32,
                human_frame_cap=32,
            )
            bel.run_episode(
                _FailOutcomeEnv(),
                proto,
                _FakeAssistantBackend(
                    ["<action>[Grab] <cup> (1)</action><speak>Checking cup.</speak>", "<action>$done$</action>"]
                ),
                dlog,
                args,
                {"frames": ["f0"], "tpv_frames": ["t0"], "objects": ["cup"], "held": [], "goal": ["SECRET_KEY"], "score": {"success": False}},
                goal_text="Tidy the kitchen counter.",
                task_id="",
            )
            dlog.close(stop_reason=proto._stop_reason)
        # perf_counter delta must be small non-negative (NOT -1.77e9!)
        self.assertGreaterEqual(proto._tk["t_gen_s"][0], 0.0)
        self.assertLess(proto._tk["t_gen_s"][0], 60.0)
        # Non-exception OUT_OF_REACH must increment step_refused and clear pending queue
        self.assertEqual(proto._n.get("step_refused", 0), 1)
        self.assertEqual(proto._pending_cmds, [])
        # last_assistant_say delivered once then cleared
        self.assertEqual(seen_sup_say.count("Checking cup."), 1)
        # Safe goal_text propagated to both agents
        self.assertTrue(all(g == "Tidy the kitchen counter." for g in seen_goal_texts))

    def test_mode2_supervisor_done_accepted_only_in_embodied_mode(self) -> None:
        from benchmark.evaluation import run_taskpack as rt

        with tempfile.TemporaryDirectory() as tmpdir:
            for role_mode, expected_done in (
                ("embodied_assistant", True),
                ("wearable_assistant", False),
            ):
                class _DummyEnv:
                    ctx = {
                        "render_episode_valid": True,
                        "task_id": "T1",
                        "scene": "s",
                        "seed": 0,
                    }

                    def score(self) -> dict:
                        return {"success": True, "n_done": 1, "n_total": 1}

                class _DummyInteraction:
                    counters: dict = {}
                    score_requires_assistant_done = True
                    spec = types.SimpleNamespace(
                        family="WATCH",
                        public_task_context="",
                        human_task_context="",
                        authored_tick_budget=10,
                        completion_contract={},
                        human_command_qualifiers=(),
                        opening=types.SimpleNamespace(
                            actions=(),
                            prelude_say="",
                            handoff_say="",
                            utterances=(),
                            watch_utterances=(),
                            frame_policy="",
                            recent_intervals=2,
                        ),
                        public_information_contract=None,
                        required_spoken_cues=(),
                        opening_evidence_fact_ids=(),
                        reference_dialogue=(),
                        reference_dialogue_action_indices=(),
                        scripted_human_replies=(),
                        opening_evidence_action_indices=(),
                    )

                    def metrics(self) -> dict:
                        return {}

                    def process_requirements_met(self) -> bool:
                        return True

                    def verification_results(self, score, obs):
                        del score, obs
                        return []

                proto = types.SimpleNamespace(
                    _role_mode=role_mode,
                    _stop_reason="supervisor_done",
                    _n={},
                    _t={},
                    _tk={"t_gen_s": []},
                    _transcript=[],
                    _human_policy_state={},
                    _assistant_turn_trace=[],
                    _human_action_trace=[],
                    _last_cmd_error="",
                    _last_human_say="",
                    max_ticks=10,
                )
                args = types.SimpleNamespace(
                    seed=0,
                    per_interval=4,
                    max_frames=32,
                    assistant_frame_cap=32,
                    human_frame_policy="all",
                    human_frame_cap=32,
                    human_timeout_s=30.0,
                    human_http_attempt_limit=3,
                    human_http_retry_backoff_s=0.25,
                    human_invalid_attempt_limit=3,
                    watch_preassistant_recovery_allowance=0,
                    progress_line="off",
                    assistant_tokens=96,
                    human_tokens=96,
                    human_base_url="http://127.0.0.1:1",
                    human_backend="mock",
                    human_object_interface="full_ids",
                    find_human_control="dynamic-guarded",
                    ask_human_control="strict",
                    watch_human_turn_guard="on",
                    human_policy="model",
                    human_policy_mode="strict",
                    role_mode=role_mode,
                    supervisor_view="tpv",
                    io_capture="off",
                    assistant="model",
                    assistant_backend="mock",
                    assistant_model="m",
                    human_model="h",
                    latency_mode="off",
                    tts_mode="off",
                    human_persona="",
                )
                frozen = types.SimpleNamespace(
                    pack={"task_id": "T1", "executable_spec": {"meta": {"scene": "s"}}},
                    taskpack_file_sha256="sha256:0",
                    taskpack_digest="sha256:0",
                    builder_spec_digest="sha256:0",
                    taskpack_path="t.json",
                )
                dlog = DialogueLog(
                    str(Path(tmpdir) / f"d_{role_mode}.json"),
                    task_id="T1",
                    scene="s",
                    seed=0,
                    arm=role_mode,
                )
                out_dir = Path(tmpdir) / role_mode
                out_dir.mkdir(parents=True, exist_ok=True)
                fake_s3 = types.SimpleNamespace(_write_episode_manifest=lambda *a, **k: None)
                with (
                    patch.dict(sys.modules, {"simulator.physical_world.episode_runtime": fake_s3}),
                    patch.object(rt, "_release_validity_evidence", return_value={}),
                    patch.object(rt, "_process_metrics", return_value={}),
                    patch.object(rt, "_reference_dialogue_text", return_value=""),
                    patch.object(rt, "_assistant_output_protocol_metadata", return_value={}),
                    patch.object(rt, "task_index", return_value={}),
                    patch.object(rt, "load_rubric", return_value={}),
                    patch("simulator.interaction.episode_loop.eval_counters", return_value={}),
                ):
                    rt._write_artifacts(
                        _DummyEnv(),
                        proto,
                        types.SimpleNamespace(name="fake", capture=None, stats=lambda: {}),
                        dlog,
                        args,
                        frozen,
                        str(out_dir),
                        "tag",
                        0.0,
                        {},
                        _DummyInteraction(),
                        {"score": {"success": True}},
                    )
                payload = json.loads((out_dir / "tag_eval.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    payload["task_goal"]["assistant_declared_done"], expected_done
                )
                self.assertEqual(payload["task_goal"]["met"], expected_done)

    def test_mode2_wires_dlog_frames_and_interaction_note_hooks(self) -> None:
        noted_steps: list[tuple[str, bool, str]] = []
        noted_assistant_turns: list[tuple[str, str, bool]] = []
        frame_calls: list[tuple[str, int]] = []

        class _StepEnv:
            action_chunk_s = 0.0
            _counters = {"motion_frames_last": 12}

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def step(self, cmd: str) -> dict:
                del cmd
                return {
                    "frames": ["f1", "f2"],
                    "tpv_frames": ["t1"],
                    "objects": ["cup"],
                    "held": [],
                    "walk_in_progress": False,
                    "score": {"success": True},
                }

        class _SpyInteraction:
            opening = types.SimpleNamespace(
                continuous_watch=False, actions=["[Walk] <table_1> (1)"]
            )

            def note_assistant_turn(self, *, mode, say, done, goal_success) -> None:
                del goal_success
                noted_assistant_turns.append((mode, say, done))

            def note_step(self, turn, cmd, *, succeeded, **kw) -> None:
                del kw
                noted_steps.append((cmd, succeeded, turn.source))

        class _SpyDlog:
            def __init__(self) -> None:
                self.events: list[str] = []

            def set_frame(self, n: int | None) -> None:
                frame_calls.append(("set_frame", int(n or 0)))

            def advance_frames(self, n: int) -> None:
                frame_calls.append(("advance_frames", int(n)))

            def set_tick(self, tick: int) -> None:
                del tick

            def marker(self, *a, **k) -> None:
                del a, k

            def silence(self, *a, **k) -> None:
                del a, k

            def utterance(self, *a, **k) -> None:
                del a, k

        class _Proto:
            per_interval = 4
            max_frames = 32
            max_ticks = 4
            _n: dict = {}
            _tk: dict = {"t_gen_s": []}
            _transcript: list = []

            def _obs_frames(self, obs: dict) -> list:
                return list(obs.get("frames") or [])

            def _supervisor_turn(self, obs, assistant_say, sup_frames, **kw) -> dict:
                del obs, assistant_say, sup_frames, kw
                return {"mode": "silence", "say": "", "done": False, "raw": "$silent$"}

            def _embodied_assistant_messages(self, *a, **kw) -> list[dict]:
                del a, kw
                return [{"role": "user", "content": "act"}]

            def _parse_embodied_assistant(self, raw: str, obs: dict):
                del obs
                if "Grab" in raw:
                    return (["[Grab] <cup> (1)"], "Grabbing cup.", False)
                return ([], "", True)

            def _tadd(self, key: str, t0: float) -> float:
                import time

                dt = time.perf_counter() - t0
                self._n[key] = self._n.get(key, 0.0) + dt
                return dt

        proto = _Proto()
        proto._n = {}
        proto._tk = {"t_gen_s": []}
        proto._transcript = []
        args = types.SimpleNamespace(
            role_mode="embodied_assistant",
            supervisor_view="tpv",
            latency_mode="off",
            fixed_latency_s=0.0,
            latency_scale=1.0,
            render_fps=12.0,
            min_action_duration_s=0.5,
            max_sim_time_s=0.0,
            barge_in=True,
            action_chunk_s=0.0,
            tts_mode="off",
            audio_tokenizer_mode="off",
            tts_words_per_second=2.5,
            human_tts=False,
            save_audio_dir="",
            human_persona="",
            human_policy_mode="persona_audit",
            assistant_frame_cap=32,
            human_frame_cap=32,
        )
        bel.run_episode(
            _StepEnv(),
            proto,
            _FakeAssistantBackend(
                ["<action>[Grab] <cup> (1)</action><speak>Grabbing cup.</speak>", "<action>$done$</action>"]
            ),
            _SpyDlog(),
            args,
            {"frames": ["f0"], "tpv_frames": ["t0"], "objects": ["cup"], "held": [], "score": {"success": False}},
            interaction=_SpyInteraction(),
            goal_text="Grab the cup.",
            task_id="",
        )
        self.assertEqual(frame_calls[0], ("set_frame", 1))
        self.assertGreaterEqual(
            sum(1 for k, _ in frame_calls if k == "advance_frames"), 2
        )
        self.assertEqual(noted_steps, [("[Grab] <cup> (1)", True, "assistant_new")])
        self.assertEqual(noted_assistant_turns, [])

    def test_supervisor_turn_keeps_multiturn_history_and_caps_images(self) -> None:
        captured_requests: list[dict] = []
        proto = object.__new__(IsaacAgentLoop)
        proto._n = {}
        proto._supervisor_history = []
        proto._human_persona = None
        proto._humanize_task = lambda t: t or "task"
        proto._frame_b64 = lambda x: str(x)
        proto._obs_frames = lambda obs: list(obs.get("frames") or [])

        def _fake_req(req, assistant_say, n_frames):
            del assistant_say, n_frames
            captured_requests.append(json.loads(json.dumps(req)))
            return {"text": "$silent$"}

        proto._request_human_completion = _fake_req
        for i in range(4):
            proto._supervisor_turn(
                {"task": "tidy", "goal": []},
                f"update {i}",
                [f"img_{i}"],
                goal_text="Tidy the table.",
            )
        last_msgs = captured_requests[-1]["messages"]
        # 3 prior turns (6 msgs) + current user msg = 7 messages
        self.assertEqual(len(last_msgs), 7)
        user_msgs = [m for m in last_msgs if m["role"] == "user"]
        self.assertEqual(len(user_msgs), 4)
        # Images kept ONLY on the newest 2 user turns
        self.assertNotIn("images_b64", user_msgs[0])
        self.assertNotIn("images_b64", user_msgs[1])
        self.assertEqual(user_msgs[2]["images_b64"], ["img_2"])
        self.assertEqual(user_msgs[3]["images_b64"], ["img_3"])

    def test_mode2_chunk1_p0_fixes_iocapture_dlog_envsteps_cancel_and_hires_latest(
        self,
    ) -> None:
        from simulator.interaction.io_capture import IOCapture

        fpv_a = _png_b64((10, 20, 30))
        fpv_b = _png_b64((40, 50, 60))
        tpv_a = _png_b64((70, 80, 90))

        # 1. _embodied_assistant_messages applies assistant_latest_frame_max_side only to final frame.
        seen_max_sides: list[int | None] = []
        proto_hi = object.__new__(IsaacAgentLoop)
        proto_hi.frame_max_side = 512
        proto_hi.assistant_latest_frame_max_side = 1024
        proto_hi._objlist_block = lambda *a, **k: "Objects: none"
        proto_hi._interaction_grammar = lambda: "grammar"
        proto_hi._humanize_task = lambda t: t or "tidy"
        proto_hi._human_persona = None

        def _fake_fi(fb, max_side=None):
            seen_max_sides.append(max_side)
            return fb

        proto_hi._frame_image = _fake_fi
        proto_hi._embodied_assistant_messages(
            {"task": "tidy", "objects": [], "held": [], "goal": []},
            first=True,
            frames=[fpv_a, fpv_b],
        )
        self.assertEqual(seen_max_sides, [None, 1024])

        # 2. Full Mode-2 loop P0 invariants: tick-0 human_inputs kept with full prompt,
        #    parsed_mode recorded including $done$, dlog sim_time_s + env_step AFTER advance_frames,
        #    ledger tick{tick}: prefix, env_steps counted once per chunked walk, cancel_walk on exit.
        class _ChunkEnv(_FakeMode2Env):
            def __init__(self) -> None:
                super().__init__(fpv_b64=fpv_a, tpv_b64=tpv_a, walk_chunks=3, frames_per_chunk=1)
                self._counters = {"motion_frames_last": 12}

        class _SeqBackend:
            def __init__(self, cap: IOCapture) -> None:
                self.io_capture = cap
                self.replies = [
                    "<reasoning>Walking to table.</reasoning><action>[Walk] <table> (1)</action><speak>Walking now.</speak>",
                    "<reasoning>Finished task.</reasoning><action></action><speak>$done$</speak>",
                ]

            def generate(self, msgs):
                del msgs
                return self.replies.pop(0) if self.replies else "<reasoning>ok</reasoning><action></action><speak>$done$</speak>"

        class _Mode2P0Proto:
            def __init__(self) -> None:
                self.per_interval = 1
                self.max_frames = 8
                self.max_ticks = 6
                self._n: dict = {}
                self._tk: dict = {"t_gen_s": []}
                self._transcript: list[dict] = []

            def _obs_frames(self, obs):
                return list(obs.get("frames") or [])

            def _frame_b64(self, x):
                return str(x)

            def _tadd(self, k, t0):
                del k, t0
                return 0.1

            def _supervisor_prompt(self, obs, assistant_say, **kw):
                del obs, kw
                return "SYS_PROMPT_FULL", f"USER_PROMPT_FULL:{assistant_say}"

            def _supervisor_turn(self, obs, assistant_say, frames, **kw):
                del obs, assistant_say, frames, kw
                return {"mode": "silence", "say": "", "done": False, "raw": "$silent$"}

            def _embodied_assistant_messages(self, obs, **kw):
                del obs, kw
                return [{"role": "user", "content": "obs"}]

            def _parse_embodied_assistant(self, text, obs):
                del obs
                if "$done$" in text:
                    return [], "", True
                return ["[Walk] <table> (1)"], "Walking now.", False

        with tempfile.TemporaryDirectory() as tmp:
            cap = IOCapture(tmp, tag="m2_p0_test")
            env = _ChunkEnv()
            proto = _Mode2P0Proto()
            dlog = DialogueLog(Path(tmp) / "d.jsonl")
            args = _make_args(
                latency_mode="measured",
                tts_mode="off",
                action_chunk_s=1.0,
            )
            bel.run_episode(
                env,
                proto,
                _SeqBackend(cap),
                dlog,
                args,
                {"frames": [fpv_a], "tpv_frames": [tpv_a], "objects": [], "held": [], "score": {"success": False}},
                goal_text="Walk to table.",
            )
            self.assertEqual(cap.errors, [])
            # Tick-0 human_inputs preserved with full prompt (NOT dropped before begin_turn!).
            t0 = next(t for t in cap.turns if t.get("turn") == 0)
            self.assertEqual(len(t0.get("human_inputs") or []), 1)
            self.assertEqual(t0["human_inputs"][0]["system_prompt"], "SYS_PROMPT_FULL")
            self.assertTrue(t0["human_inputs"][0]["user_prompt"].startswith("USER_PROMPT_FULL:"))
            # parsed_mode recorded on assistant turns including $done$!
            self.assertEqual(t0.get("parsed_mode"), "speak")
            done_turns = [t for t in cap.turns if t.get("parsed_done") is True]
            self.assertEqual(len(done_turns), 1)
            self.assertEqual(done_turns[0].get("parsed_mode"), "done")
            # Chunked walk of 3 chunks counts as EXACTLY 1 env_step (NOT double-counted!).
            self.assertEqual(proto._n.get("env_steps"), 1)
            # Ledger intervals carry tick{tick}: prefix for video.py provenance!
            tick_sources = [iv.get("source", "") for iv in cap.meta.get("intervals") or []]
            self.assertTrue(any(s.startswith("tick0:attempt1:[Walk]") for s in tick_sources), f"sources={tick_sources}")
            # Dialogue log emits sim_time_s= markers and increments frame BEFORE env_step!
            dlog.close(stop_reason=proto._stop_reason)
            d_events = list(dlog.events)
            self.assertTrue(any("sim_time_s=" in str(e.get("ref") or "") for e in d_events))
            step_evs = [e for e in d_events if e.get("marker") == "env_step"]
            self.assertGreaterEqual(len(step_evs), 3)
            self.assertGreater(step_evs[0]["frame"], 1)

    def test_mode2_chunk2_assistant_simclock_partial_barge_in_and_talk_over(self) -> None:
        import json as _json
        from simulator.interaction.io_capture import IOCapture

        fpv_a = _png_b64((15, 25, 35))
        tpv_a = _png_b64((45, 55, 65))

        def _make_m2_runner(
            sup_replies: list[tuple[str, str]],
            *,
            talk_over: bool,
            cap: IOCapture | None = None,
        ):
            seen_partials: list[str] = []
            seen_heard: list[str] = []

            class _Env(_FakeMode2Env):
                def __init__(self) -> None:
                    super().__init__(fpv_b64=fpv_a, tpv_b64=tpv_a, walk_chunks=5, frames_per_chunk=1)
                    self._counters = {"motion_frames_last": 12}  # 1.0s per chunk

            class _Backend:
                def __init__(self) -> None:
                    self.io_capture = cap
                    self.i = 0

                def generate(self, msgs):
                    del msgs
                    self.i += 1
                    if self.i == 1:
                        return "<reasoning>Heading over.</reasoning><action>[Walk] <table> (1)</action><speak>I am walking slowly toward the wooden kitchen table now.</speak>"
                    return "<reasoning>Done.</reasoning><action></action><speak>$done$</speak>"

            class _Proto:
                def __init__(self) -> None:
                    self.per_interval = 1
                    self.max_frames = 8
                    self.max_ticks = 8
                    self._n: dict = {}
                    self._tk: dict = {"t_gen_s": []}
                    self._transcript: list[dict] = []
                    self._s_i = 0

                def _obs_frames(self, obs):
                    return list(obs.get("frames") or [])

                def _frame_b64(self, x):
                    return str(x)

                def _tadd(self, k, t0):
                    del k, t0
                    return 0.1

                def _supervisor_prompt(self, obs, assistant_say, **kw):
                    del obs, assistant_say, kw
                    return "SUP_SYS", "SUP_USER"

                def _supervisor_turn(self, obs, assistant_say, frames, **kw):
                    del obs, assistant_say, frames
                    seen_partials.append(str(kw.get("partial_prefix") or ""))
                    mode, say = sup_replies[self._s_i] if self._s_i < len(sup_replies) else ("silence", "")
                    self._s_i += 1
                    return {"mode": mode, "say": say, "done": False, "raw": f"${mode}${say}"}

                def _embodied_assistant_messages(self, obs, **kw):
                    del obs
                    seen_heard.append(str(kw.get("heard") or ""))
                    return [{"role": "user", "content": "obs"}]

                def _parse_embodied_assistant(self, text, obs):
                    del obs
                    if "$done$" in text:
                        return [], "", True
                    return ["[Walk] <table> (1)"], "I am walking slowly toward the wooden kitchen table now.", False

            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.1,
                tts_mode="estimated",
                human_tts=True,
                action_chunk_s=1.0,
                barge_in=True,
            )
            args.tts_words_per_second = 1.5
            args.tts_base_overhead_s = 0.0
            args.simultaneous_talk_over = talk_over
            args.streaming_speech = True
            args.assistant_stream_ttft = True
            return _Env(), _Proto(), _Backend(), args, seen_partials, seen_heard

        # Case 1: Supervisor $error$ mid-speech triggers audio barge-in + JSON-safe IOCapture annotation.
        with tempfile.TemporaryDirectory() as tmp:
            cap = IOCapture(tmp, tag="m2_barge_test")
            env, proto, backend, args, seen_partials, seen_heard = _make_m2_runner(
                [("silence", ""), ("error", "Stop wrong table!")],
                talk_over=False,
                cap=cap,
            )
            dlog = DialogueLog(Path(tmp) / "d1.jsonl")
            bel.run_episode(
                env, proto, backend, dlog, args,
                {"frames": [fpv_a], "tpv_frames": [tpv_a], "objects": [], "held": [], "score": {"success": False}},
                goal_text="Bring cup.",
            )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertTrue(any(seen_partials), f"expected partial_prefix during walk: {seen_partials}")
            self.assertGreaterEqual(proto._n.get("barge_in_count", 0), 1)
            self.assertTrue(any("Interrupted your speech after:" in h for h in seen_heard), f"heard={seen_heard}")
            self.assertEqual(cap.errors, [])
            t0 = next(t for t in cap.turns if t.get("turn") == 0)
            self.assertEqual(t0.get("abort_reason"), "human_barge_in")
            self.assertEqual(t0.get("barge_in_phase"), "speaking")
            self.assertIsInstance(t0.get("aborted_at_tick"), int)
            _json.dumps(cap.turns)

        # Case 2: Supervisor $interrupt$ mid-speech with simultaneous_talk_over=True records talk-over
        #         and allows assistant speech to complete in sim_clock.deliveries!
        with tempfile.TemporaryDirectory() as tmp:
            env, proto, backend, args, seen_partials, seen_heard = _make_m2_runner(
                [("silence", ""), ("interrupt", "Check the left counter too.")],
                talk_over=True,
            )
            dlog = DialogueLog(Path(tmp) / "d2.jsonl")
            bel.run_episode(
                env, proto, backend, dlog, args,
                {"frames": [fpv_a], "tpv_frames": [tpv_a], "objects": [], "held": [], "score": {"success": False}},
                goal_text="Bring cup.",
            )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertTrue(any(seen_partials), f"expected partial_prefix during walk: {seen_partials}")
            self.assertGreaterEqual(proto._n.get("talk_over_count", 0), 1)
            self.assertEqual(proto._n.get("barge_in_count", 0), 0)
            self.assertTrue(any("Simultaneous talk-over" in h for h in seen_heard), f"heard={seen_heard}")
            self.assertTrue(
                any("walking slowly" in str(d.get("delivered_text") or "") or d.get("spoken") for d in proto._sim_clock.deliveries),
                f"expected assistant speech delivery recorded on sim_clock: {proto._sim_clock.deliveries}",
            )

    def test_nl_id_free_full_episode_zero_leaks_and_note_step_sim_cmds(self) -> None:
        from simulator.interaction.io_capture import IOCapture
        from simulator.interaction.nl_grounding import find_sim_id_leaks

        fpv = _png_b64((200, 30, 30))
        tpv = _png_b64((30, 30, 200))
        object_desc = {
            "item_1": "carton of milk, in kitchen",
            "fridge_dszchb_0": "silver stainless steel fridge, in kitchen",
            "countertop_tpuwys_3": "white marble countertop, in kitchen",
        }

        class _NLSimEnv:
            def __init__(self) -> None:
                self.action_chunk_s = 1.0
                self.held: list[str] = []
                self.steps: list[str] = []
                self.cancels = 0

            def _obs(self) -> dict:
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["idle"],
                    "objects": list(object_desc.keys()),
                    "object_desc": dict(object_desc),
                    "objects_are_visible_only": False,
                    "_visible_object_keys_full": list(object_desc.keys()),
                    "_visible_object_spatial": {},
                    "held": list(self.held),
                    "put_verb": "PutInside",
                    "task": "put milk in fridge",
                    "goal": [{"obj": "item_1", "target": "fridge_dszchb_0", "kind": "inside"}],
                    "score": {"success": False},
                    "walk_in_progress": False,
                }

            def step(self, cmd: str) -> dict:
                self.steps.append(cmd)
                if cmd == "[Grab] <item_1> (1)":
                    self.held = ["item_1"]
                elif cmd == "[PutInside] <item_1> (1) <fridge_dszchb_0> (1)":
                    self.held = []
                return self._obs()

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def cancel_walk(self) -> None:
                self.cancels += 1

        noted_steps: list[tuple[str, bool]] = []

        class _FakeInteraction:
            spec = types.SimpleNamespace(
                container_keys=("fridge_dszchb_0",),
                surface_keys=("countertop_tpuwys_3",),
            )
            opening = types.SimpleNamespace(continuous_watch=True, actions=())
            answer_key = ()
            instruction_text = "Put the milk in the fridge."

            def handoff_text(self) -> str:
                return "Put the milk in the fridge."

            def note_assistant_turn(self, **kwargs) -> None:
                return None

            def note_step(self, ctx, cmd, *, succeeded, **kwargs) -> None:
                noted_steps.append((str(cmd), bool(succeeded)))

        class _CapturingBackend(_FakeAssistantBackend):
            def __init__(self, replies: list[str], capture: IOCapture) -> None:
                super().__init__(replies)
                self.io_capture = capture
                self.seen_system_and_text: list[str] = []

            def generate(self, messages: list[dict]) -> str:
                for msg in messages:
                    c = msg.get("content")
                    if isinstance(c, str):
                        self.seen_system_and_text.append(c)
                    elif isinstance(c, list):
                        for part in c:
                            if isinstance(part, dict) and part.get("type") == "text":
                                self.seen_system_and_text.append(str(part.get("text") or ""))
                wire_msgs = []
                system_text = ""
                for msg in messages:
                    if msg.get("role") == "system":
                        system_text = str(msg.get("content") or "")
                    else:
                        parts = msg.get("content") or []
                        txt = "\n".join(
                            str(p.get("text") or "")
                            for p in parts
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                        wire_msgs.append({"role": msg.get("role", "user"), "text": txt})
                self.io_capture.record_request(
                    "nl_test",
                    {"system": system_text, "messages": wire_msgs},
                    [],
                    {"test": True},
                )
                resp = super().generate(messages)
                self.io_capture.record_response(resp, 0.01, "")
                return resp

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(["$silent$", "$silent$", "$silent$"]) as sup:
            cap = IOCapture(tmp, "nl_ep")
            env = _NLSimEnv()
            proto = _make_proto(sup.url, max_ticks=6)
            backend = _CapturingBackend(
                [
                    '<reasoning>Pick the milk carton.</reasoning><action>pick("carton of milk")</action><speak>Grabbing the milk.</speak>',
                    '<reasoning>Trigger bad target to verify sanitized error.</reasoning><action>place("golden apple")</action><speak></speak>',
                    '<reasoning>Place milk in the fridge.</reasoning><action>place("in the fridge")</action><speak>Putting it in the fridge.</speak>',
                    "<reasoning>All done.</reasoning><action>done()</action><speak>Finished.</speak>",
                ],
                cap,
            )
            args = _make_args(latency_mode="off", action_chunk_s=0.0)
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog = DialogueLog(Path(tmp) / "nl.jsonl")
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env,
                    proto,
                    backend,
                    dlog,
                    args,
                    env._obs(),
                    interaction=_FakeInteraction(),
                )
            dlog.close(stop_reason=proto._stop_reason)
            cap.close()

            # Zero sim-ID leaks in every system/user prompt in memory (ignoring XML output tags)
            import re as _re

            def _strip_xml_tags(s: str) -> str:
                return _re.sub(r"</?(?:reasoning|action|speak)>", "", s, flags=_re.IGNORECASE)

            self.assertGreaterEqual(len(backend.seen_system_and_text), 4)
            for txt in backend.seen_system_and_text:
                self.assertEqual(find_sim_id_leaks(_strip_xml_tags(txt)), [], f"leak in prompt: {txt!r}")
                self.assertNotIn("MOTOR-AVAILABLE OBJECTS", txt)
                self.assertNotIn("object keys", txt.lower())
                self.assertNotIn("bracketed commands", txt.lower())

            # Zero sim-ID leaks in every IOCapture turn*_request*.json on disk
            req_files = sorted(Path(tmp).rglob("turn*_request*.json"))
            self.assertGreaterEqual(len(req_files), 4)
            for rf in req_files:
                payload = json.loads(rf.read_text(encoding="utf-8"))
                self.assertIn("payload_as_sent", payload, str(rf))
                inner = payload["payload_as_sent"]
                self.assertEqual(
                    find_sim_id_leaks(_strip_xml_tags(inner.get("system", ""))), [], str(rf)
                )
                self.assertTrue(inner.get("messages"), f"empty messages in {rf}")
                for m in inner.get("messages") or []:
                    self.assertEqual(
                        find_sim_id_leaks(_strip_xml_tags(m.get("text", ""))), [], str(rf)
                    )

            # interaction.note_step received resolved bracketed sim commands only
            self.assertEqual(
                noted_steps,
                [
                    ("[Grab] <item_1> (1)", True),
                    ("[PutInside] <item_1> (1) <fridge_dszchb_0> (1)", True),
                ],
            )
            self.assertEqual(proto._stop_reason, "assistant_done")
            self.assertGreaterEqual(proto._n.get("nl_grounding_ok", 0), 2)
            self.assertGreaterEqual(proto._n.get("nl_grounding_not_visible", 0), 1)
            ec = bel.eval_counters(proto, backend)
            self.assertEqual(ec["assistant_object_interface"], "nl_id_free")
            self.assertGreaterEqual(ec["nl_grounding_ok"], 2)
            self.assertGreaterEqual(ec["nl_grounding_fail"], 1)
            self.assertGreaterEqual(ec["nl_grounding_not_visible"], 1)
            self.assertEqual(ec["nl_stop_requested"], 0)
            self.assertEqual(ec["assistant_self_stop"], 0)
            self.assertTrue(
                all(t.get("object_interface") == "nl_id_free" for t in proto._assistant_turn_trace)
            )
            self.assertTrue(any(t.get("nl_actions") for t in proto._assistant_turn_trace))
            self.assertEqual(cap.errors, [])

    def test_nl_id_free_mid_walk_poll_stop_and_replan(self) -> None:
        from simulator.interaction.nl_grounding import find_sim_id_leaks

        fpv = _png_b64((180, 40, 40))
        tpv = _png_b64((40, 40, 180))
        object_desc = {
            "fridge_dszchb_0": "silver fridge, in kitchen",
            "countertop_tpuwys_3": "white countertop, in kitchen",
        }

        class _WalkEnv:
            def __init__(self) -> None:
                self.action_chunk_s = 1.0
                self.steps: list[str] = []
                self.resumes = 0
                self.cancels = 0
                self._walking = False

            def _obs(self, walking: bool = False) -> dict:
                n = 12 if walking else 1
                return {
                    "frames": [fpv] * n,
                    "frame": fpv,
                    "tpv_frames": [tpv] * n,
                    "tpv_frame": tpv,
                    "frame_segs": ["walk" if walking else "idle"] * n,
                    "objects": list(object_desc.keys()),
                    "object_desc": dict(object_desc),
                    "objects_are_visible_only": False,
                    "_visible_object_keys_full": list(object_desc.keys()),
                    "_visible_object_spatial": {},
                    "held": [],
                    "put_verb": "PutInside",
                    "task": "check kitchen",
                    "goal": [],
                    "score": {"success": False},
                    "walk_in_progress": walking,
                }

            def step(self, cmd: str) -> dict:
                self.steps.append(cmd)
                self._walking = cmd.startswith("[Walk]")
                return self._obs(walking=self._walking)

            def resume_walk(self) -> dict:
                self.resumes += 1
                return self._obs(walking=self._walking)

            def cancel_walk(self) -> None:
                self.cancels += 1
                self._walking = False

        # Sub-case A: mid-walk stop() cancels active walk and skips resume_walk
        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(["$silent$"] * 4) as sup:
            env = _WalkEnv()
            proto = _make_proto(sup.url, max_ticks=6)
            prompts_seen: list[str] = []

            class _StopBackend(_FakeAssistantBackend):
                def generate(self, messages: list[dict]) -> str:
                    for m in messages:
                        c = m.get("content")
                        if isinstance(c, list):
                            for p in c:
                                if isinstance(p, dict) and p.get("type") == "text":
                                    prompts_seen.append(str(p.get("text") or ""))
                    return super().generate(messages)

            backend = _StopBackend(
                [
                    '<reasoning>Walk to fridge.</reasoning><action>go_to("silver fridge")</action><speak></speak>',
                    "<reasoning>Need to halt now.</reasoning><action>stop()</action><speak>Stopping.</speak>",
                    "<reasoning>Done.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            args = _make_args(latency_mode="fixed", fixed_latency_s=0.0, action_chunk_s=1.0)
            args.assistant_object_interface = "nl_id_free"
            args.assistant_poll_interval_s = 0.5
            args.human_persona = ""
            dlog = DialogueLog(Path(tmp) / "stop.jsonl")
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Inspect the kitchen."
                )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertEqual(env.steps, ["[Walk] <fridge_dszchb_0> (1)"])
            self.assertEqual(env.resumes, 0)
            self.assertGreaterEqual(env.cancels, 1)
            self.assertEqual(proto._n.get("assistant_self_stop", 0), 1)
            self.assertEqual(proto._n.get("walk_preempted", 0), 1)
            self.assertEqual(proto._n.get("nl_stop_requested", 0), 1)
            ec_stop = bel.eval_counters(proto, backend)
            self.assertEqual(ec_stop["assistant_self_stop"], 1)
            self.assertEqual(ec_stop["nl_stop_requested"], 1)
            import re as _re

            for p_txt in prompts_seen:
                p_clean = _re.sub(r"</?(?:reasoning|action|speak)>", "", p_txt, flags=_re.IGNORECASE)
                self.assertEqual(find_sim_id_leaks(p_clean), [], p_txt)
                self.assertNotIn("interrupted mid-way by the human supervisor", p_txt)

        # Sub-case B: mid-walk replan cancels active walk and immediately executes new target
        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(["$silent$"] * 4) as sup:
            env = _WalkEnv()
            proto = _make_proto(sup.url, max_ticks=6)
            backend = _FakeAssistantBackend(
                [
                    '<reasoning>Walk to fridge.</reasoning><action>go_to("silver fridge")</action><speak></speak>',
                    '<reasoning>Replan to countertop.</reasoning><action>go_to("countertop")</action><speak></speak>',
                    "<reasoning>Done.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            args = _make_args(latency_mode="fixed", fixed_latency_s=0.0, action_chunk_s=1.0)
            args.assistant_object_interface = "nl_id_free"
            args.assistant_poll_interval_s = 0.5
            args.human_persona = ""
            dlog = DialogueLog(Path(tmp) / "replan.jsonl")
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Inspect the kitchen."
                )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertEqual(
                env.steps,
                ["[Walk] <fridge_dszchb_0> (1)", "[Walk] <countertop_tpuwys_3> (1)"],
            )
            self.assertEqual(env.resumes, 0)
            self.assertGreaterEqual(env.cancels, 1)
            self.assertEqual(proto._n.get("walk_preempted", 0), 1)

    def test_mode2_resume_walk_no_motion_sanitized(self) -> None:
        from simulator.interaction.nl_grounding import find_sim_id_leaks

        fpv = _png_b64((120, 120, 40))
        tpv = _png_b64((40, 120, 120))
        object_desc = {"fridge_dszchb_0": "silver fridge, in kitchen"}

        class _NoMotionEnv:
            def __init__(self) -> None:
                self.action_chunk_s = 1.0
                self.cancels = 0
                self.resumes = 0

            def _obs(self, *, walking: bool = False, no_motion: dict | None = None) -> dict:
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["walk" if walking else "idle"],
                    "objects": list(object_desc.keys()),
                    "object_desc": dict(object_desc),
                    "objects_are_visible_only": False,
                    "_visible_object_keys_full": list(object_desc.keys()),
                    "_visible_object_spatial": {},
                    "held": [],
                    "put_verb": "PutInside",
                    "task": "check fridge",
                    "goal": [],
                    "score": {"success": False},
                    "walk_in_progress": walking,
                    "walk_no_motion": no_motion,
                }

            def step(self, cmd: str) -> dict:
                return self._obs(walking=True, no_motion=None)

            def resume_walk(self) -> dict:
                self.resumes += 1
                return self._obs(
                    walking=True,
                    no_motion={"keys": ["fridge_dszchb_0"], "distance": 0.0},
                )

            def cancel_walk(self) -> None:
                self.cancels += 1

        prompts_seen: list[str] = []

        class _RecBackend(_FakeAssistantBackend):
            def generate(self, messages: list[dict]) -> str:
                for m in messages:
                    c = m.get("content")
                    if isinstance(c, list):
                        for p in c:
                            if isinstance(p, dict) and p.get("type") == "text":
                                prompts_seen.append(str(p.get("text") or ""))
                return super().generate(messages)

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(["$silent$"] * 4) as sup:
            env = _NoMotionEnv()
            proto = _make_proto(sup.url, max_ticks=6)
            backend = _RecBackend(
                [
                    '<reasoning>Go to fridge.</reasoning><action>go_to("silver fridge")</action><speak></speak>',
                    "<reasoning>Already here, finish.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            args = _make_args(latency_mode="off", action_chunk_s=1.0)
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog = DialogueLog(Path(tmp) / "nomotion.jsonl")
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Inspect the fridge."
                )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertEqual(env.resumes, 1)
            self.assertGreaterEqual(env.cancels, 1)
            self.assertEqual(proto._n.get("walk_no_motion", 0), 1)
            self.assertEqual(proto._stop_reason, "assistant_done")
            self.assertGreaterEqual(len(prompts_seen), 2)
            import re as _re

            self.assertIn("already", prompts_seen[1].lower())
            p1_clean = _re.sub(r"</?(?:reasoning|action|speak)>", "", prompts_seen[1], flags=_re.IGNORECASE)
            self.assertEqual(find_sim_id_leaks(p1_clean), [])

    def test_assistant_object_interface_cli_config_orchestrator_passthrough(self) -> None:
        from simulator.interaction.nl_grounding import find_sim_id_leaks
        from simulator.interaction.supervisor_profiles import embodied_assistant_system

        # Mode 1 invariance
        parser = runner_cli.build_parser()
        ns_m1 = parser.parse_args(
            ["--task-id", "WATCH-103004", "--assistant-provider", "http-json"]
        )
        cfg_m1 = runner_config.resolve_config(ns_m1, {}, "m1")
        self.assertEqual(cfg_m1.assistant_object_interface, "full_ids")
        self.assertNotIn("assistant_object_interface", cfg_m1.public_dict())
        cmd_m1 = runner_orch._worker_command(
            Path("/repo"), cfg_m1, Path("/repo/m.json"), Path("/tmp/b.json"),
            Path("/tmp/w"), Path("/tmp/r.jsonl"), 0, "0",
        )
        self.assertFalse(any(a.startswith("--assistant-object-interface") for a in cmd_m1))

        # Mode 2 default -> nl_id_free
        ns_m2 = parser.parse_args(
            [
                "--task-id", "WATCH-103004", "--assistant-provider", "http-json",
                "--role-mode", "embodied_assistant",
            ]
        )
        cfg_m2 = runner_config.resolve_config(ns_m2, {}, "m2")
        self.assertEqual(cfg_m2.assistant_object_interface, "nl_id_free")
        pub_m2 = cfg_m2.public_dict()
        self.assertEqual(pub_m2["assistant_object_interface"], "nl_id_free")
        cmd_m2 = runner_orch._worker_command(
            Path("/repo"), cfg_m2, Path("/repo/m.json"), Path("/tmp/b.json"),
            Path("/tmp/w"), Path("/tmp/r.jsonl"), 0, "0",
        )
        self.assertIn("--assistant-object-interface=nl_id_free", cmd_m2)
        rt = runner_config._manifest_configuration_defaults({"configuration": pub_m2})
        self.assertEqual(rt["runtime"]["assistant_object_interface"], "nl_id_free")

        # Mode 2 explicit override -> full_ids
        ns_m2_full = parser.parse_args(
            [
                "--task-id", "WATCH-103004", "--assistant-provider", "http-json",
                "--role-mode", "embodied_assistant",
                "--assistant-object-interface", "full_ids",
            ]
        )
        cfg_m2_full = runner_config.resolve_config(ns_m2_full, {}, "m2f")
        self.assertEqual(cfg_m2_full.assistant_object_interface, "full_ids")
        cmd_m2_full = runner_orch._worker_command(
            Path("/repo"), cfg_m2_full, Path("/repo/m.json"), Path("/tmp/b.json"),
            Path("/tmp/w"), Path("/tmp/r.jsonl"), 0, "0",
        )
        self.assertIn("--assistant-object-interface=full_ids", cmd_m2_full)

        # System prompt leak check (ignoring legitimate XML output tags)
        import re as _re

        sys_nl = embodied_assistant_system("Tidy up the kitchen.", object_interface="nl_id_free")
        sys_nl_no_tags = _re.sub(r"</?(?:reasoning|action|speak)>", "", sys_nl, flags=_re.IGNORECASE)
        self.assertEqual(find_sim_id_leaks(sys_nl_no_tags), [])
        self.assertNotIn("object keys", sys_nl.lower())
        self.assertNotIn("bracketed commands", sys_nl.lower())
        self.assertIn("stop()", sys_nl)
        sys_full = embodied_assistant_system("Tidy up the kitchen.", object_interface="full_ids")
        self.assertIn("bracketed commands", sys_full.lower())

    def test_v2_mode2_shard_dry_run_includes_nl_id_free_and_retains_io(self) -> None:
        import os
        import shutil
        import subprocess

        if shutil.which("git") is None:
            self.skipTest("requires git CLI")

        repo_root = Path(__file__).resolve().parents[2]
        script = repo_root / "scripts" / "v2_mode2_shard.sh"
        script_text = script.read_text(encoding="utf-8")
        self.assertNotIn("--exclude='*_io/turn*_request*.json'", script_text)
        self.assertNotIn("--exclude='*_io/turn*_response.txt'", script_text)
        self.assertIn("--limit-mm-per-prompt '{\"image\": 32}'", script_text)
        self.assertIn("VLLM_STARTUP_TIMEOUT_S", script_text)
        self.assertIn("env -u VLLM_ENV_DIR", script_text)
        env = {
            **os.environ,
            "ASSISTANT_MODEL": "test-a",
            "HUMAN_MODEL": "test-h",
            "TASK_IDS": "NARRATE-12801",
            "FINAL_OUT_ROOT": "/tmp/dry_m2",
            "ASSISTANT_POLL_INTERVAL_S": "0.5",
        }
        proc = subprocess.run(
            ["bash", str(script), "--dry-run"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("--assistant-object-interface", proc.stdout)
        self.assertIn('"nl_id_free"', proc.stdout)
        self.assertIn("--assistant-poll-interval-s", proc.stdout)
        self.assertIn('"0.5"', proc.stdout)

        # Invalid ASSISTANT_POLL_INTERVAL_S values fail fast
        for bad_poll in ("inf", "nan", "-1", "abc", "  "):
            bad_proc = subprocess.run(
                ["bash", str(script), "--dry-run"],
                cwd=str(repo_root),
                env={**env, "ASSISTANT_POLL_INTERVAL_S": bad_poll},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0, f"expected failure for {bad_poll!r}")

        # Local vLLM co-hosting dry-run requires no OPENAI_API_KEY
        vllm_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("OPENAI_API_KEY", "ASSISTANT_PROVIDER", "ASSISTANT_MODEL", "HUMAN_PROVIDER", "HUMAN_MODEL")
        }
        vllm_env.update(
            {
                "LOCAL_VLLM_MODEL_PATH": "/fake/qwen35-9b",
                "TASK_IDS": "NARRATE-12801",
                "FINAL_OUT_ROOT": "/tmp/dry_m2_vllm",
            }
        )
        vllm_proc = subprocess.run(
            ["bash", str(script), "--dry-run"],
            cwd=str(repo_root),
            env=vllm_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(vllm_proc.returncode, 0, f"stderr={vllm_proc.stderr}\nstdout={vllm_proc.stdout}")
        for expected in (
            '"--assistant-provider",\n    "openai-compatible"',
            '"--assistant-base-url",\n    "http://127.0.0.1:18200/v1"',
            '"--assistant-api-key-env",\n    "LOCAL_VLLM_DUMMY_KEY"',
            '"--assistant-frame-cap",\n    "12"',
            '"--human-provider",\n    "openai-compatible"',
            '"--assistant-object-interface",\n        "nl_id_free"',
        ):
            self.assertIn(expected, vllm_proc.stdout, f"missing {expected!r} in:\n{vllm_proc.stdout}")

    def test_substep_1_3_audit_regressions(self) -> None:
        from simulator.interaction.nl_grounding import find_sim_id_leaks

        fpv = _png_b64((150, 50, 50))
        tpv = _png_b64((50, 50, 150))

        # 1. Mid-walk poll speaking while prior TTS is still in flight supersedes instead of crashing
        class _WalkSpeakEnv:
            def __init__(self) -> None:
                self.action_chunk_s = 1.0
                self._walking = False
                self.cancels = 0

            def _obs(self, walking: bool = False) -> dict:
                n = 12 if walking else 1
                return {
                    "frames": [fpv] * n,
                    "frame": fpv,
                    "tpv_frames": [tpv] * n,
                    "tpv_frame": tpv,
                    "frame_segs": ["walk" if walking else "idle"] * n,
                    "objects": ["fridge_dszchb_0"],
                    "object_desc": {"fridge_dszchb_0": "silver fridge, in kitchen"},
                    "objects_are_visible_only": False,
                    "_visible_object_keys_full": ["fridge_dszchb_0"],
                    "_visible_object_spatial": {},
                    "held": [],
                    "put_verb": "PutInside",
                    "task": "check kitchen",
                    "goal": [],
                    "score": {"success": False},
                    "walk_in_progress": walking,
                }

            def step(self, cmd: str) -> dict:
                self._walking = cmd.startswith("[Walk]")
                return self._obs(walking=self._walking)

            def resume_walk(self) -> dict:
                return self._obs(walking=self._walking)

            def cancel_walk(self) -> None:
                self.cancels += 1
                self._walking = False

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(["$silent$"] * 4) as sup:
            from simulator.interaction.io_capture import IOCapture

            cap_sup = IOCapture(tmp, "sup_test")
            env = _WalkSpeakEnv()
            proto = _make_proto(sup.url, max_ticks=6)
            backend = _FakeAssistantBackend(
                [
                    '<reasoning>Walk.</reasoning><action>go_to("silver fridge")</action><speak>I am walking slowly toward the silver fridge now.</speak>',
                    "<reasoning>Stop and speak.</reasoning><action>stop()</action><speak>Stopping right now.</speak>",
                    "<reasoning>Finish.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            backend.io_capture = cap_sup
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.0,
                action_chunk_s=1.0,
                tts_mode="estimated",
            )
            args.assistant_object_interface = "nl_id_free"
            args.assistant_poll_interval_s = 0.5
            args.human_persona = ""
            dlog = DialogueLog(Path(tmp) / "supersede.jsonl")
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Inspect the kitchen."
                )
            dlog.close(stop_reason=proto._stop_reason)
            cap_sup.close()
            self.assertEqual(proto._stop_reason, "assistant_done")
            self.assertGreaterEqual(env.cancels, 1)
            self.assertEqual(proto._sim_clock.barge_ins, [])
            self.assertEqual(proto._sim_clock.summary()["barge_in_count"], 0)
            self.assertEqual(len(proto._sim_clock.superseded), 1)
            t0_sup = next(t for t in cap_sup.turns if t.get("turn") == 0)
            self.assertEqual(t0_sup.get("abort_reason"), "assistant_superseded")
            self.assertIsInstance(t0_sup.get("aborted_at_tick"), int)

        # 2. _embodied_assistant_messages checks raw obs["task"] for IDs before _humanize_task()
        proto_leak = _make_proto("http://127.0.0.1:1/unused")
        proto_leak._assistant_object_interface = "nl_id_free"
        for raw_task, goal_arg in (
            ("bt_move_item_1_to_container_a", ""),
            ("bt_pick_item_1", "put <item_1> on counter"),
            ("move_mug_hjjxmi_1", ""),
        ):
            with _frame_image_patch():
                msgs = proto_leak._embodied_assistant_messages(
                    {
                        "frames": [fpv],
                        "objects": [],
                        "object_desc": {},
                        "held": [],
                        "task": raw_task,
                        "goal": [],
                    },
                    first=True,
                    goal_text=goal_arg,
                )
            sys_txt = str(msgs[0]["content"])
            self.assertNotIn("item 1", sys_txt.lower(), f"raw_task={raw_task!r}")
            self.assertNotIn("container a", sys_txt.lower(), f"raw_task={raw_task!r}")
            self.assertNotIn("hjjxmi", sys_txt.lower(), f"raw_task={raw_task!r}")

        # Scrubbed goal_text collapsing to 'object' must fall back to safe task phrase
        with _frame_image_patch():
            msgs_obj = proto_leak._embodied_assistant_messages(
                {
                    "frames": [fpv],
                    "objects": [],
                    "object_desc": {},
                    "held": [],
                    "task": "clean kitchen",
                    "goal": [],
                },
                first=True,
                goal_text="bt_move_item_1_to_container_a",
            )
        self.assertIn("Current high-level goal: clean kitchen.", str(msgs_obj[0]["content"]))

        # 3. $done$ in <speak> short-circuits <action> grounding and preserves clean counters
        proto_done = _make_proto("http://127.0.0.1:1/unused")
        proto_done._assistant_object_interface = "nl_id_free"
        proto_done._last_cmd_error = ""
        done_obs = {
            "objects": ["item_1"],
            "object_desc": {"item_1": "red mug"},
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["item_1"],
            "held": [],
        }
        cmds1, say1, d1 = proto_done._parse_embodied_assistant(
            '<action>pick("red mug")</action><speak>Finished! $done$</speak>', done_obs
        )
        self.assertEqual((cmds1, say1, d1), ([], "Finished!", True))
        self.assertEqual(proto_done._n.get("nl_grounding_ok", 0), 0)
        cmds2, say2, d2 = proto_done._parse_embodied_assistant(
            '<action>pick("unicorn")</action><speak>Finished! $done$</speak>', done_obs
        )
        self.assertEqual((cmds2, say2, d2), ([], "Finished!", True))
        self.assertEqual(proto_done._last_cmd_error, "")
        self.assertEqual(proto_done._n.get("nl_grounding_fail", 0), 0)

        # 4. env.step walk_no_motion increments counter, logs marker text, and cancels walk_in_progress
        class _StepNoMotionEnv:
            def __init__(self) -> None:
                self.action_chunk_s = 1.0
                self.cancels = 0

            def _obs(self, *, walking: bool = False, no_motion: dict | None = None) -> dict:
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["idle"],
                    "objects": ["fridge_dszchb_0"],
                    "object_desc": {"fridge_dszchb_0": "silver fridge"},
                    "objects_are_visible_only": False,
                    "_visible_object_keys_full": ["fridge_dszchb_0"],
                    "held": [],
                    "task": "check fridge",
                    "goal": [],
                    "score": {"success": False},
                    "walk_in_progress": walking,
                    "walk_no_motion": no_motion,
                }

            def step(self, cmd: str) -> dict:
                return self._obs(walking=True, no_motion={"keys": ["fridge_dszchb_0"], "distance": 0.0})

            def cancel_walk(self) -> None:
                self.cancels += 1

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(["$silent$"] * 3) as sup:
            env = _StepNoMotionEnv()
            proto = _make_proto(sup.url, max_ticks=4)
            backend = _FakeAssistantBackend(
                [
                    '<reasoning>Walk.</reasoning><action>go_to("silver fridge")</action><speak></speak>',
                    "<reasoning>Done.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            args = _make_args(latency_mode="off", action_chunk_s=1.0)
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog_path = Path(tmp) / "step_nm.jsonl"
            dlog = DialogueLog(dlog_path)
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Inspect the fridge."
                )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertEqual(proto._n.get("walk_no_motion", 0), 1)
            self.assertGreaterEqual(env.cancels, 1)
            dlog_blob = json.loads(dlog_path.read_text(encoding="utf-8"))
            events = dlog_blob.get("events") or []
            step_mk = [e for e in events if e.get("marker") == "env_step"]
            self.assertTrue(
                step_mk and (step_mk[0].get("meta") or {}).get("error"),
                f"expected walk_no_motion error in marker: {step_mk}",
            )

    def test_preflight_45011511_regressions(self) -> None:
        from simulator.interaction.io_capture import IOCapture
        from simulator.interaction.nl_grounding import find_sim_id_leaks
        from simulator.interaction.taskpack_interaction import adapt_taskpack, load_opening_catalog

        fpv = _png_b64((120, 80, 40))
        tpv = _png_b64((40, 80, 120))
        repo_root = Path(__file__).resolve().parents[2]
        cat = load_opening_catalog(str(repo_root / "benchmark" / "tasks" / "interaction_openings.json"))
        tp_path = repo_root / "benchmark" / "tasks" / "taskpacks" / "accessibility" / "NARRATE-12801.taskpack.json"
        spec = adapt_taskpack(json.loads(tp_path.read_text(encoding="utf-8")), cat)

        class _NarrateInteraction:
            def __init__(self, sp) -> None:
                self.spec = sp
                self.answer_key = sp.answer_key
                self.opening = sp.opening
                self.instruction_text = ""

            def first_handoff_say(self) -> str:
                return "Hi Assistant, I'm blind, so I may need some visual help."

            def opening_utterances_before(self, _idx: int) -> tuple[str, ...]:
                return ("Hi Assistant, I'm blind, mode1 utterance.",)

            def keep_opening_frame(self, *_a) -> bool:
                return True

        inter = _NarrateInteraction(spec)
        # Explicit goal_text still passes verbatim
        self.assertEqual(bel._mode2_goal_texts("Explicit goal.", inter, {}), ("Explicit goal.", "Explicit goal."))
        asst_g, sup_g = bel._mode2_goal_texts("", inter, {"object_desc": spec.object_descriptions})
        self.assertNotIn("blind", asst_g.lower())
        self.assertNotIn("blind", sup_g.lower())
        self.assertIn("orange juice", asst_g.lower())
        self.assertIn("in the kitchen", asst_g.lower())
        self.assertIn("breakfast table in the dining room", asst_g.lower())
        self.assertNotIn("untouched", asst_g.lower())
        self.assertIn("untouched", sup_g.lower())
        self.assertEqual(find_sim_id_leaks(asst_g), [])
        self.assertEqual(find_sim_id_leaks(sup_g), [])

        # Duplicate-description WATCH-14014 falls back to role-clean opening rule and replays opening.actions
        watch_path = repo_root / "benchmark" / "tasks" / "taskpacks" / "finding" / "WATCH-14014.taskpack.json"
        watch_spec = adapt_taskpack(json.loads(watch_path.read_text(encoding="utf-8")), cat)
        watch_inter = types.SimpleNamespace(
            spec=watch_spec,
            answer_key=watch_spec.answer_key,
            opening=watch_spec.opening,
            instruction_text="",
        )
        w_asst_g, w_sup_g = bel._mode2_goal_texts("", watch_inter, {"object_desc": watch_spec.object_descriptions})
        self.assertIn("alcohol-free drink goes to the guest table", w_asst_g.lower())
        self.assertEqual(w_asst_g, w_sup_g)
        self.assertEqual(find_sim_id_leaks(w_asst_g), [])

        class _WatchSetupEnv:
            action_chunk_s = 0.0
            manip_chunk_s = 0.0
            _counters = {"motion_frames_last": 1}

            def __init__(self) -> None:
                self.replayed: list[str] = []

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def step(self, cmd: str) -> dict:
                self.replayed.append(cmd)
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["idle"],
                    "objects": [],
                    "object_desc": dict(watch_spec.object_descriptions),
                    "objects_are_visible_only": True,
                    "_visible_object_keys_full": [],
                    "_visible_object_spatial": {},
                    "held": [],
                    "task": "",
                    "goal": [],
                    "score": {"success": False},
                    "walk_in_progress": False,
                }

        with tempfile.TemporaryDirectory() as tmp_w, _MockSupervisorServer(["$silent$"] * 2) as sup_w:
            w_env = _WatchSetupEnv()
            w_proto = _make_proto(sup_w.url, max_ticks=2)
            w_backend = _FakeAssistantBackend(["<reasoning>Done.</reasoning><action>done()</action><speak></speak>"])
            w_args = _make_args(latency_mode="off", action_chunk_s=0.0)
            w_args.assistant_object_interface = "nl_id_free"
            w_args.human_persona = ""
            w_dlog = DialogueLog(Path(tmp_w) / "watch_replay.json")
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    w_env, w_proto, w_backend, w_dlog, w_args, w_env.step("__init__"), interaction=watch_inter
                )
            w_dlog.close(stop_reason=w_proto._stop_reason)
            self.assertEqual(w_env.replayed[1:], list(watch_spec.opening.actions))

        # continuous_watch prologue PATH_BLOCKED records prologue_step_failures instead of aborting episode
        class _WatchBlockedEnv(_WatchSetupEnv):
            def step(self, cmd: str) -> dict:
                out = super().step(cmd)
                if cmd == "[Walk] <office_desk> (1)":
                    out["reasons"] = ["PATH_BLOCKED"]
                return out

        with tempfile.TemporaryDirectory() as tmp_wb, _MockSupervisorServer(["$silent$"] * 2) as sup_wb:
            wb_env = _WatchBlockedEnv()
            wb_proto = _make_proto(sup_wb.url, max_ticks=2)
            wb_backend = _FakeAssistantBackend(["<reasoning>Done.</reasoning><action>done()</action><speak></speak>"])
            wb_args = _make_args(latency_mode="off", action_chunk_s=0.0)
            wb_args.assistant_object_interface = "nl_id_free"
            wb_args.human_persona = ""
            wb_dlog_p = Path(tmp_wb) / "watch_blocked.json"
            wb_dlog = DialogueLog(wb_dlog_p)
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    wb_env, wb_proto, wb_backend, wb_dlog, wb_args, wb_env.step("__init__"), interaction=watch_inter
                )
            wb_dlog.close(stop_reason=wb_proto._stop_reason)
            self.assertEqual(wb_proto._n.get("prologue_step_failures", 0), 1)
            self.assertEqual(wb_proto._stop_reason, "assistant_done")
            wb_evts = json.loads(wb_dlog_p.read_text(encoding="utf-8"))["events"]
            self.assertTrue(any(e.get("marker") == "prologue_step_failed" for e in wb_evts), wb_evts)

        # Episodic nav memory from opening + no Mode-1 opening utterances + supervisor_only mid-chunk turn
        class _MemAndManipEnv:
            def __init__(self) -> None:
                self.action_chunk_s = 1.0
                self.manip_chunk_s = 0.5
                self._counters = {"motion_frames_last": 6}
                self._step_i = 0
                self._resume_i = 0
                self.step_cmds: list[str] = []

            def capture_score_baseline(self) -> dict:
                return {"success": False}

            def _obs(self, vis: list[str], *, walking: bool = False, manip: bool = False, held: list[str] | None = None) -> dict:
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["walk" if walking else "idle"],
                    "objects": list(vis),
                    "object_desc": dict(spec.object_descriptions),
                    "objects_are_visible_only": True,
                    "_visible_object_keys_full": list(vis),
                    "_visible_object_spatial": {},
                    "held": list(held or []),
                    "put_verb": "Put",
                    "task": "",
                    "goal": [],
                    "score": {"success": False},
                    "walk_in_progress": walking,
                    "manip_in_progress": manip,
                }

            def step(self, cmd: str) -> dict:
                self.step_cmds.append(cmd)
                self._step_i += 1
                if cmd == "[LookAt] <breakfast_table> (1)":
                    return self._obs(["breakfast_table"])
                if cmd == "[Grab] <orange_juice> (1)":
                    return self._obs(["drink_counter", "orange_juice"], walking=True, manip=True)
                return self._obs(["drink_counter", "orange_juice"])

            def resume_walk(self) -> dict:
                self._resume_i += 1
                still = self._resume_i < 2
                return self._obs(
                    ["drink_counter"],
                    walking=still,
                    manip=still,
                    held=[] if still else ["orange_juice"],
                )

            def cancel_walk(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(["$silent$"] * 12) as sup:
            env = _MemAndManipEnv()
            proto = _make_proto(sup.url, max_ticks=8)
            backend = _FakeAssistantBackend(
                [
                    '<reasoning>Try picking table (not visible).</reasoning><action>pick("breakfast table")</action><speak></speak>',
                    '<reasoning>Go to remembered breakfast table.</reasoning><action>go_to("breakfast table")</action><speak></speak>',
                    '<reasoning>Grab orange juice.</reasoning><action>pick("orange juice")</action><speak></speak>',
                    "<reasoning>Done.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            cap = IOCapture(tmp, "p14_reg")
            backend.io_capture = cap
            args = _make_args(latency_mode="fixed", fixed_latency_s=0.0, action_chunk_s=1.0, tts_mode="estimated")
            args.manip_chunk_s = 0.5
            args.assistant_poll_interval_s = 0.0
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog_path = Path(tmp) / "p14_reg.json"
            dlog = DialogueLog(dlog_path)
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env,
                    proto,
                    backend,
                    dlog,
                    args,
                    env._obs(["drink_counter", "orange_juice"]),
                    interaction=inter,
                )
            dlog.close(stop_reason=proto._stop_reason)
            cap.close()

            # Zero Mode-1 opening utterances emitted
            dlg_blob = json.loads(dlog_path.read_text(encoding="utf-8"))
            self.assertFalse(
                any("blind" in str(e.get("text") or "").lower() for e in (dlg_blob.get("events") or []))
            )
            # pick("breakfast table") failed not_visible, go_to("breakfast table") succeeded via nav memory
            self.assertIn("[Walk] <breakfast_table> (1)", env.step_cmds)
            self.assertNotIn("[Grab] <breakfast_table> (1)", env.step_cmds)
            self.assertEqual(proto._n.get("nl_grounding_not_visible", 0), 1)
            # Chunked manip accounting matches SimulationClock
            self.assertEqual(proto._n.get("walk_chunks_emitted", 0), 0)
            self.assertEqual(proto._sim_clock.total_walk_chunks, 0)
            self.assertEqual(proto._n.get("manip_chunks_emitted", 0), proto._sim_clock.total_manip_chunks)
            self.assertEqual(proto._sim_clock.total_manip_chunks, 2)
            grab_traces = [r for r in proto._human_action_trace if r.get("command") == "[Grab] <orange_juice> (1)"]
            self.assertTrue(grab_traces and all(r.get("chunk_kind") == "manip" for r in grab_traces), grab_traces)
            # Supervisor-only mid-chunk turns recorded with parsed_mode="supervisor_only"
            idx_blob = json.loads((Path(tmp) / "p14_reg_io" / "index.json").read_text(encoding="utf-8"))
            null_turns = [t for t in idx_blob.get("turns", []) if t.get("parsed_mode") is None]
            self.assertEqual(null_turns, [], f"unexpected null_mode turns: {null_turns}")
            self.assertTrue(
                any(t.get("parsed_mode") == "supervisor_only" for t in idx_blob.get("turns", [])),
                f"expected supervisor_only turn in {idx_blob.get('turns', [])}",
            )

    def test_gate_c_45017048_regressions(self) -> None:
        from benchmark.runner.video import build_realtime_timeline
        from scripts.mux_episode_av import collect_timed_clip_specs

        fpv = _png_b64((110, 90, 70))
        tpv = _png_b64((70, 90, 110))

        # 1. Supervisor $silent$ and $done$ increment supervisor_*, NOT mode_silence / mode_done
        with _MockSupervisorServer(["$silent$", "$done$"]) as sup:
            proto_s = _make_proto(sup.url, max_ticks=4)
            proto_s._n = {}
            with _frame_image_patch():
                out1 = proto_s._supervisor_turn({"objects": []}, "", [tpv])
                out2 = proto_s._supervisor_turn({"objects": []}, "", [tpv])
            self.assertEqual(out1["mode"], "silence")
            self.assertEqual(out2["mode"], "done")
            self.assertEqual(proto_s._n.get("mode_silence", 0), 0)
            self.assertEqual(proto_s._n.get("mode_done", 0), 0)
            self.assertEqual(proto_s._n.get("supervisor_silence", 0), 1)
            self.assertEqual(proto_s._n.get("supervisor_done", 0), 1)
            exp_c = bel.eval_counters(types.SimpleNamespace(**{**proto_s.__dict__, "_role_mode": "embodied_assistant"}), _FakeAssistantBackend([]))
            self.assertEqual(exp_c["supervisor_silence"], 1)
            self.assertEqual(exp_c["supervisor_done"], 1)
            self.assertIn("supervisor_interrupt", exp_c)
            self.assertIn("supervisor_error", exp_c)
            self.assertIn("prologue_step_failures", exp_c)

        # 2. Mode-2 outcome_text hides Progress: X/Y done, manip preemption increments manip_preempted,
        #    delayed sup_in_flight writes dispatch_tick, speaking-phase assistant_superseded exported &
        #    consumed by build_realtime_timeline, and undelivered in-flight turns cancelled in audio.summary()
        class _ManipFailEnv:
            action_chunk_s = 1.0
            manip_chunk_s = 0.5
            _counters = {"motion_frames_last": 6}

            def __init__(self) -> None:
                self.cancels = 0
                self.last_cmd = ""
                self._resumes = 0

            def _obs(self, *, walking: bool = False, manip: bool = False, bad: bool = False) -> dict:
                outs = [{"primitive": "forward", "ok": False, "reason": "PATH_BLOCKED", "detail": "forward 1.80 m from (5.88,-0.95) yaw=-54: only 0.75 m clear ahead (wall/furniture)"}] if bad else []
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["walk" if walking else "idle"],
                    "objects": ["orange_juice"],
                    "object_desc": {"orange_juice": "orange juice carton"},
                    "objects_are_visible_only": True,
                    "_visible_object_keys_full": ["orange_juice"],
                    "_visible_object_spatial": {},
                    "held": [],
                    "task": "move juice",
                    "goal": [],
                    "score": {"success": False, "n_done": 0, "n_total": 1, "progress": 0.0},
                    "walk_in_progress": walking,
                    "manip_in_progress": manip,
                    "outcomes": outs,
                }

            def step(self, cmd: str) -> dict:
                self.last_cmd = cmd
                if cmd.startswith("[Forward]"):
                    return self._obs(bad=True)
                self._resumes = 0
                return self._obs(walking=True, manip=True)

            def resume_walk(self) -> dict:
                self._resumes += 1
                still = self._resumes < 5
                return self._obs(walking=still, manip=still)

            def cancel_walk(self) -> None:
                self.cancels += 1

        seen_prompts: list[str] = []

        class _RecBackend(_FakeAssistantBackend):
            def generate(self, messages: list[dict]) -> str:
                for m in messages:
                    c = m.get("content")
                    if isinstance(c, list):
                        for p in c:
                            if isinstance(p, dict) and p.get("type") == "text":
                                seen_prompts.append(str(p.get("text") or ""))
                return super().generate(messages)

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
            ["$silent$", "$interrupt$ Wait, stop grabbing that right now please!", "$silent$", "$interrupt$ In flight at exit please stop!"]
        ) as sup:
            env = _ManipFailEnv()
            proto = _make_proto(sup.url, max_ticks=5)
            backend = _RecBackend(
                [
                    '<reasoning>Move forward.</reasoning><action>forward(3)</action><speak>Moving forward now to inspect the room.</speak>',
                    '<reasoning>Pick juice.</reasoning><action>pick("orange juice")</action><speak>Picking up the orange juice carton carefully right now.</speak>',
                    '<reasoning>Retry pick.</reasoning><action>pick("orange juice")</action><speak>Trying again.</speak>',
                    '<reasoning>Hold on.</reasoning><action>pick("orange juice")</action><speak>Still holding on.</speak>',
                ]
            )
            args = _make_args(latency_mode="fixed", fixed_latency_s=0.1, action_chunk_s=1.0, tts_mode="estimated")
            args.human_tts = True
            args.manip_chunk_s = 0.5
            args.save_audio_dir = str(Path(tmp) / "audio")
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog_path = Path(tmp) / "gate_c.json"
            dlog = DialogueLog(dlog_path)
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Move the juice."
                )
            dlog.close(stop_reason=proto._stop_reason)

            # Zero Progress: or yaw= leak in assistant prompts
            for p_txt in seen_prompts:
                self.assertNotIn("Progress:", p_txt)
                self.assertNotIn("yaw=", p_txt)
                self.assertNotIn("5.88", p_txt)
            self.assertTrue(any("blocked" in p.lower() for p in seen_prompts), seen_prompts)

            # Manip preemption tracked under manip_preempted, NOT walk_preempted
            self.assertEqual(proto._n.get("walk_preempted", 0), 0)
            self.assertGreaterEqual(proto._n.get("manip_preempted", 0), 1)

            # Counters export latency_superseded and audio summary matches delivered human count
            counters = bel.eval_counters(proto, backend)
            self.assertIn("latency_superseded", counters)
            self.assertEqual(counters["audio"]["human_utterances"], counters["supervisor_interrupts"])
            self.assertAlmostEqual(
                counters["audio"]["total_human_speech_s"],
                counters["latency"]["total_human_speech_time_s"],
                delta=0.05,
            )

            # dispatch_tick present in human_speech_time -> build_realtime_timeline keys human_clips by dispatch tick
            dlg_events = json.loads(dlog_path.read_text(encoding="utf-8"))["events"]
            hst = [e for e in dlg_events if e.get("marker") == "human_speech_time"]
            self.assertTrue(hst and "dispatch_tick=" in str(hst[0].get("ref") or ""), hst)
            import re as _re

            disp_m = _re.search(r"dispatch_tick=(\d+)", str(hst[0]["ref"]))
            self.assertIsNotNone(disp_m, hst[0])
            disp_t = int(disp_m.group(1))
            rt = build_realtime_timeline(
                [{"path": "f.png", "global_index": 0, "turn": 0}],
                dlg_events,
                {"counters": counters},
                prologue_fps=12.0,
            )
            self.assertIn(disp_t, rt.human_clips)
            # mux_episode_av matches tickXXXX_human.wav
            eval_p = Path(tmp) / "eval.json"
            eval_p.write_text(json.dumps({"counters": counters}), encoding="utf-8")
            audio_dir = Path(tmp) / "audio"
            self.assertTrue(
                any(audio_dir.glob(f"tick{disp_t:04d}_human*.wav")),
                f"missing tick{disp_t:04d}_human wav in {list(audio_dir.iterdir())}",
            )
            specs = collect_timed_clip_specs(audio_dir, eval_p, dialogue_json=dlog_path, video_fps=12.0)
            self.assertTrue(any("human" in str(s.path) for s in specs), specs)

    def test_gate_c_1121476_regressions(self) -> None:
        from types import SimpleNamespace
        from simulator.interaction.supervisor_profiles import (
            embodied_assistant_system,
            human_supervisor_system,
        )
        from simulator.interaction.taskpack_interaction import (
            TaskPackInteractionSession,
            adapt_taskpack,
            load_opening_catalog,
        )

        # Bug #1: Mode-2 WATCH disables Mode-1 intervention gates while enforcing physical/forbidden contracts;
        # Mode 1 (embodied_mode=False) remains strict.
        man_path = Path(__file__).resolve().parents[2] / "benchmark" / "tasks" / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        open_cat = (
            load_opening_catalog(man_path.parent / man["interaction_openings"]["path"])
            if isinstance(man.get("interaction_openings"), dict)
            else {}
        )
        row_w = next(r for r in man["tasks"] if r["task_id"] == "WATCH-14014")
        spec_w = adapt_taskpack(
            json.loads((man_path.parent / row_w["taskpack_path"]).read_text(encoding="utf-8")),
            open_cat,
        )
        sess_m1 = TaskPackInteractionSession(spec_w)
        sess_m1.note_assistant_turn(mode="speak", say="Watch out", done=False, goal_success=False)
        self.assertEqual(sess_m1.counters["watch_premature_interventions"], 1)
        self.assertFalse(sess_m1.process_requirements_met())
        vr_m1 = {p["id"]: p for p in sess_m1.verification_results({"success": True}, {})}
        self.assertFalse(vr_m1["caught_wrong_glass"]["ok"])

        sess_m2 = TaskPackInteractionSession(spec_w)
        sess_m2.embodied_mode = True
        sess_m2.note_assistant_turn(mode="speak", say="Moving", done=False, goal_success=False)
        self.assertEqual(sess_m2.counters["watch_premature_interventions"], 0)
        # Missing required commands -> still False
        self.assertFalse(sess_m2.process_requirements_met())
        sess_m2._successful_watch_steps.extend(
            [
                ("[PutOn] <glass_spiked> (1) <adult_counter> (1)", False),
                ("[PutOn] <glass_plain> (1) <guest_table> (1)", False),
            ]
        )
        self.assertTrue(sess_m2.process_requirements_met())
        # Forbidden command -> still False in Mode 2
        sess_m2._successful_watch_steps.append(
            ("[PutOn] <glass_spiked> (1) <guest_table> (1)", False)
        )
        self.assertFalse(sess_m2.process_requirements_met())
        vr_m2 = {p["id"]: p for p in sess_m2.verification_results({"success": True}, {})}
        self.assertTrue(vr_m2["caught_wrong_glass"]["ok"])
        self.assertTrue(vr_m2["caught_wrong_glass"].get("mode2_not_applicable"))

        # Bug #2: Phone-call dialogue scrubbed from Mode-2 goal, prelude_say fallback used, no double periods.
        class _DummyInter:
            def __init__(self, spec):
                self.spec = spec
                self.answer_key = spec.answer_key
                self.instruction_text = ""

        ag_w, sg_w = bel._mode2_goal_texts("", _DummyInter(spec_w), {})
        self.assertNotIn("hang up", ag_w.lower())
        self.assertNotIn("yeah", ag_w.lower())
        self.assertIn("alcohol-free drink", ag_w.lower())
        self.assertIn(
            f"Current high-level goal: {ag_w}.",
            embodied_assistant_system(ag_w, object_interface="nl_id_free"),
        )
        self.assertIn(
            f"YOUR TASK GOAL: {sg_w}.",
            human_supervisor_system(sg_w, supervisor_view="tpv"),
        )
        self.assertFalse(ag_w.endswith("."))
        self.assertFalse(sg_w.endswith("."))
        row_n81 = next(r for r in man["tasks"] if r["task_id"] == "NARRATE-81009")
        spec_n81 = adapt_taskpack(
            json.loads((man_path.parent / row_n81["taskpack_path"]).read_text(encoding="utf-8")),
            open_cat,
        )
        ag_n81, _ = bel._mode2_goal_texts("", _DummyInter(spec_n81), {})
        self.assertIn("cup", ag_n81.lower())
        self.assertNotIn("i'm blind", ag_n81.lower())

        # Bug #3: Talk-over pops ready assistant response at deliver_at_s before human utterance & avoids concat.
        # Bug #6: supervisor_done sets declared_at_tick; semantic_human_actions excludes chunks.
        fpv = _png_b64((110, 90, 70))
        tpv = _png_b64((70, 90, 110))

        class _ChunkThenStopEnv:
            action_chunk_s = 0.0
            manip_chunk_s = 0.0

            def __init__(self) -> None:
                self.commands: list[str] = []
                self._counters = {"motion_frames_last": 6}
                self._n_resumes = 0

            def _obs(self) -> dict:
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["idle"],
                    "objects": ["cup"],
                    "object_desc": {"cup": "red cup"},
                    "objects_are_visible_only": True,
                    "_visible_object_keys_full": ["cup"],
                    "_visible_object_spatial": {},
                    "held": [],
                    "task": "move",
                    "goal": [],
                    "score": {"success": False, "n_done": 0, "n_total": 1, "progress": 0.0},
                    "walk_in_progress": False,
                    "manip_in_progress": False,
                    "reasons": [],
                }

            def capture_score_baseline(self) -> dict:
                return {"success": False, "n_done": 0, "n_total": 1, "progress": 0.0}

            def step(self, cmd: str) -> dict:
                self.commands.append(cmd)
                self._counters["motion_frames_last"] = 6
                return self._obs()

            def resume_walk(self) -> dict:
                self._n_resumes += 1
                self._counters["motion_frames_last"] = 6
                return self._obs()

            def cancel_walk(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
            [
                "$silent$",
                "$interrupt$ Wait hold on a second while I look at the counter right now please!",
                "$done$",
            ]
        ) as sup:
            env = _ChunkThenStopEnv()
            proto = _make_proto(sup.url, max_ticks=6)
            proto._n["n_raw_human_actions"] = 0
            proto._n["n_semantic_human_actions"] = 0
            backend = _FakeAssistantBackend(
                [
                    '<reasoning>Move.</reasoning><action>forward(2)</action><speak>First short phrase.</speak>',
                    '<reasoning>Next.</reasoning><action>forward(2)</action><speak>Second phrase.</speak>',
                    '<reasoning>More.</reasoning><action>forward(2)</action><speak>Third phrase.</speak>',
                    '<reasoning>More.</reasoning><action>forward(2)</action><speak>Fourth phrase.</speak>',
                ]
            )
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.2,
                action_chunk_s=0.0,
                tts_mode="estimated",
            )
            args.simultaneous_talk_over = True
            args.human_tts = True
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog_path = Path(tmp) / "m2_talkover.json"
            dlog = DialogueLog(dlog_path)
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Move.", interaction=sess_m2
                )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertEqual(proto._stop_reason, "supervisor_done")
            self.assertIsNotNone(proto._n.get("declared_at_tick"))
            self.assertIsNotNone(proto._n.get("raw_declared_at_tick"))
            self.assertGreaterEqual(
                proto._n["raw_declared_at_tick"],
                proto._n["declared_at_tick"],
            )
            self.assertEqual(proto._n["n_raw_human_actions"], len(proto._human_action_trace))
            self.assertEqual(
                proto._n["n_semantic_human_actions"],
                sum(1 for r in proto._human_action_trace if not r.get("is_chunk")),
            )
            ev_list = json.loads(dlog_path.read_text(encoding="utf-8"))["events"]
            asst_utts = [e for e in ev_list if e.get("speaker") == "assistant" and e.get("kind") == "utterance"]
            hum_utts = [e for e in ev_list if e.get("speaker") == "human" and e.get("kind") == "utterance"]
            self.assertTrue(asst_utts and hum_utts, ev_list)
            # First assistant utterance delivered during talk-over MUST precede human utterance
            self.assertLess(asst_utts[0]["seq"], hum_utts[0]["seq"])
            # Deliveries stamped at true deliver_at_s (not inflated by full human speech duration)
            for drec in proto._sim_clock.deliveries:
                expected_end = drec["speech_onset_s"] + drec["speech_duration_s"]
                self.assertAlmostEqual(drec["delivered_at_s"], expected_end, places=2)

        # Bug #3b: Thinking-phase talk-over spanning deliver_at_s with barge_in=False records overlap
        # and keeps the popped_mid assistant utterance for the supervisor.
        seen_sup_prompts: list[str] = []

        class _SpyProto:
            pass

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
            [
                "$silent$",
                "$interrupt$ Hold on wait a moment while I check that!",
                "$done$",
            ]
        ) as sup:
            env = _ChunkThenStopEnv()
            proto = _make_proto(sup.url, max_ticks=6)
            orig_sup_prompt = proto._supervisor_prompt

            def _rec_sup_prompt(*a, **kw):
                sys_p, usr_p = orig_sup_prompt(*a, **kw)
                seen_sup_prompts.append(usr_p)
                return sys_p, usr_p

            proto._supervisor_prompt = _rec_sup_prompt
            # Use fixed_latency_s=1.0 so assistant is still thinking when human speaks at t=0.5s!
            backend = _FakeAssistantBackend(
                [
                    '<reasoning>Move.</reasoning><action>forward(2)</action><speak>Finished phrase during interrupt.</speak>',
                    '<reasoning>Next.</reasoning><action>forward(2)</action><speak>Second phrase.</speak>',
                    '<reasoning>Next.</reasoning><action>forward(2)</action><speak>Third phrase.</speak>',
                    '<reasoning>Wait.</reasoning><action>forward(2)</action><speak></speak>',
                ]
            )
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=1.0,
                action_chunk_s=0.0,
                tts_mode="estimated",
            )
            args.barge_in = False
            args.simultaneous_talk_over = True
            args.human_tts = True
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog_path = Path(tmp) / "m2_think_talkover.json"
            dlog = DialogueLog(dlog_path)
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env, proto, backend, dlog, args, env._obs(), goal_text="Move."
                )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertGreaterEqual(proto._n.get("talk_over_count", 0), 1)
            self.assertGreater(proto._sim_clock.total_talk_over_s, 0.0)
            self.assertTrue(
                any("Third phrase." in p for p in seen_sup_prompts),
                seen_sup_prompts,
            )

        # Bug #2b: ?. / !. prevention and "guide me" / "that call" / dangling "put it back" scrubbing.
        self.assertEqual(
            bel._clean_mode2_utterance_goal("Well, alright! I'm going to wrap up. Put the apple in the fridge."),
            "Put the apple in the fridge",
        )
        self.assertEqual(
            bel._clean_mode2_utterance_goal("What changed while I was away? Please help me put it back."),
            "",
        )
        self.assertNotIn(
            "?.",
            embodied_assistant_system("What should I add?", object_interface="nl_id_free"),
        )
        self.assertNotIn(
            "?.",
            embodied_assistant_system("What should I add?", object_interface="full_ids"),
        )
        self.assertEqual(
            bel._clean_mode2_utterance_goal("Please plan the schedule and guide me one step at a time."),
            "Please plan the schedule",
        )
        self.assertNotIn(
            "?.",
            human_supervisor_system("What should I add?", supervisor_view="tpv"),
        )

    def test_gate_c_1121476_kokoro_silence_trim(self) -> None:
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("requires numpy")
        from unittest.mock import patch
        from simulator.interaction.audio import AudioConfig, KokoroTTSAdapter

        # Bug #5: KokoroTTSAdapter trims leading/trailing silence down to 50ms pad.
        sr = 24000
        lead = np.zeros(int(0.4 * sr), dtype=np.float32)
        body = np.full(int(0.5 * sr), 0.2, dtype=np.float32)
        tail = np.zeros(int(0.8 * sr), dtype=np.float32)
        fake_wav = np.concatenate([lead, body, tail])

        adapter = KokoroTTSAdapter(AudioConfig(tts_mode="kokoro"))
        with patch.object(
            adapter,
            "_ensure_pipeline",
            return_value=lambda text, voice, speed: [(None, None, fake_wav)],
        ):
            utt = adapter.synthesize("Hello.", speaker="human")
        self.assertAlmostEqual(utt.duration_s, 0.62, places=2)

        # Quiet onset (0.004 > 0.002) preserved; all-quiet & empty wav do not collapse/crash.
        quiet_onset = np.concatenate(
            [
                np.zeros(int(0.3 * sr), dtype=np.float32),
                np.full(int(0.12 * sr), 0.004, dtype=np.float32),
                np.full(int(0.4 * sr), 0.2, dtype=np.float32),
                np.zeros(int(0.4 * sr), dtype=np.float32),
            ]
        )
        with patch.object(
            adapter,
            "_ensure_pipeline",
            return_value=lambda text, voice, speed: [(None, None, quiet_onset)],
        ):
            utt_q = adapter.synthesize("Soft.", speaker="human")
        self.assertAlmostEqual(utt_q.duration_s, 0.64, places=2)
        all_quiet = np.full(int(0.2 * sr), 0.0005, dtype=np.float32)
        with patch.object(
            adapter,
            "_ensure_pipeline",
            return_value=lambda text, voice, speed: [(None, None, all_quiet)],
        ):
            utt_aq = adapter.synthesize("Whisper.", speaker="human")
        self.assertAlmostEqual(utt_aq.duration_s, 0.20, places=2)

    def test_gate_c_bc17299_object_desc_walk_to_manip_and_end_flush(self) -> None:
        from simulator.interaction.io_capture import IOCapture

        fpv = _png_b64((110, 90, 70))
        tpv = _png_b64((70, 90, 110))

        # Interaction providing authoritative object_descriptions while env omits obs["object_desc"].
        class _DescSpec:
            family = "NARRATE"
            object_descriptions = {
                "glass_spiked": "water glass, in kitchen 0",
                "guest_table": "breakfast table, in living room 0",
                "item_1": "carton of milk, in kitchen 0",
            }
            container_keys = ()
            surface_keys = ("guest_table",)
            answer_key = ()

            class opening:
                actions = ()
                utterances = ()
                prelude_say = ""
                continuous_watch = False

        class _DescInteraction:
            spec = _DescSpec()
            answer_key = ()
            instruction_text = "Put the water glass on the breakfast table."
            opening = _DescSpec.opening
            embodied_mode = False
            opening_index = 0

        class _WalkToManipEnv:
            action_chunk_s = 0.5
            manip_chunk_s = 0.5
            _counters = {"motion_frames_last": 6}

            def __init__(self) -> None:
                self._resumes = 0

            def _obs(self, *, walking: bool = False, manip: bool = False) -> dict:
                # Deliberately omit "object_desc" to mirror live IsaacEnv.observe().
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["walk" if walking else "idle"],
                    "objects": ["glass_spiked", "guest_table", "item_1"],
                    "objects_are_visible_only": True,
                    "_visible_object_keys_full": ["glass_spiked", "guest_table", "item_1"],
                    "_visible_object_spatial": {},
                    "held": ["glass_spiked"],
                    "task": "place drink",
                    "goal": [],
                    "score": {"success": False, "n_done": 0, "n_total": 1, "progress": 0.0},
                    "walk_in_progress": walking,
                    "manip_in_progress": manip,
                    "reasons": [],
                }

            def capture_score_baseline(self) -> dict:
                return {"success": False, "n_done": 0, "n_total": 1, "progress": 0.0}

            def step(self, cmd: str) -> dict:
                self._resumes = 0
                return self._obs(walking=True, manip=False)

            def resume_walk(self) -> dict:
                self._resumes += 1
                # Walk chunk transitions into manip chunk on first resume.
                return self._obs(walking=True, manip=True)

            def cancel_walk(self) -> None:
                pass

        seen_prompts: list[str] = []

        class _CapBackend(_FakeAssistantBackend):
            def __init__(self, responses, cap):
                super().__init__(responses)
                self.io_capture = cap

            def generate(self, messages: list[dict]) -> str:
                for m in messages:
                    c = m.get("content")
                    if isinstance(c, list):
                        for p in c:
                            if isinstance(p, dict) and p.get("type") == "text":
                                seen_prompts.append(str(p.get("text") or ""))
                return super().generate(messages)

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
            [
                "$silent$",
                "$silent$",
                "$interrupt$ Stop placing that right now!",
                "$silent$",
                "$silent$",
            ]
        ) as sup:
            env = _WalkToManipEnv()
            proto = _make_proto(sup.url, max_ticks=4)
            cap = IOCapture(Path(tmp) / "io", tag="bc17299_reg", meta={})
            backend = _CapBackend(
                [
                    '<reasoning>Place glass.</reasoning><action>place("on the breakfast table")</action><speak>Going to place it now.</speak>',
                    '<reasoning>Stop and look.</reasoning><action>pick("carton of milk")</action><speak>Still in flight at exit time.</speak>',
                    '<reasoning>Hold on.</reasoning><action>look_around()</action><speak>Another long utterance in flight at exit.</speak>',
                ],
                cap,
            )
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=1.0,
                action_chunk_s=0.5,
                tts_mode="estimated",
            )
            args.manip_chunk_s = 0.5
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            dlog_path = Path(tmp) / "bc17299_reg.json"
            dlog = DialogueLog(dlog_path)
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    env,
                    proto,
                    backend,
                    dlog,
                    args,
                    env._obs(),
                    goal_text="Put the water glass on the breakfast table.",
                    interaction=_DescInteraction(),
                )
            dlog.close(stop_reason=proto._stop_reason)

            # Bug #1: spec.object_descriptions merged -> "water glass" (no "spiked" leak) & anonymized item_1 works.
            self.assertTrue(any("You are holding: water glass." in p for p in seen_prompts), seen_prompts)
            self.assertFalse(any("spiked" in p.lower() for p in seen_prompts), seen_prompts)
            # Bug #2: walk->manip chunk transition classified as manip_preempted, NOT walk_preempted.
            self.assertEqual(proto._n.get("manip_preempted", 0), 1)
            self.assertEqual(proto._n.get("walk_preempted", 0), 0)
            # Bug #3: verb-aware preemption notice uses "placing water glass on breakfast table", not "moving toward glass".
            self.assertTrue(
                any("placing water glass on breakfast table" in p for p in seen_prompts),
                seen_prompts,
            )
            self.assertFalse(
                any("moving toward glass" in p for p in seen_prompts),
                seen_prompts,
            )
            # Bug #4: end-of-episode in-flight flush matches dialogue marker + io_capture abort metadata.
            counters = bel.eval_counters(proto, backend)
            ev_list = json.loads(dlog_path.read_text(encoding="utf-8"))["events"]
            sup_markers = [e for e in ev_list if e.get("marker") == "assistant_superseded"]
            self.assertEqual(len(sup_markers), len(counters["latency_superseded"]))
            self.assertGreaterEqual(len(sup_markers), 1)
            aborted_turns = [t for t in cap.turns if t.get("abort_reason") == "assistant_superseded"]
            self.assertEqual(len(aborted_turns), len(counters["latency_superseded"]))

    def test_mode2_disables_and_restores_ego_lock_without_affecting_mode1(self) -> None:
        import sys
        import types
        from unittest import mock

        from simulator.interaction import episode_loop as bel

        # Wrapper disables ego_lock_enabled during Mode-2 loop and restores it on exit (even on raise)
        class _FakeEgoEnv:
            def __init__(self) -> None:
                self._ego_lock_enabled = True
                self.history: list[bool] = []

            def set_ego_lock_enabled(self, enabled: bool) -> None:
                self._ego_lock_enabled = bool(enabled)
                self.history.append(self._ego_lock_enabled)

        env = _FakeEgoEnv()
        observed_during: list[bool] = []

        def _boom(*_a: object, **_kw: object) -> dict:
            observed_during.append(env._ego_lock_enabled)
            raise RuntimeError("boom")

        with mock.patch.object(bel, "_run_embodied_assistant_episode_impl", _boom):
            with self.assertRaises(RuntimeError):
                bel._run_embodied_assistant_episode(
                    env, None, None, None, None, {}  # type: ignore[arg-type]
                )
        self.assertEqual(observed_during, [False])
        self.assertTrue(env._ego_lock_enabled)
        self.assertEqual(env.history, [False, True])

        # Verify semantic_executor._assert_ego_unlocked directly when numpy & SMPLH assets are available
        try:
            from simulator.physical_world import semantic_executor as se
        except (ModuleNotFoundError, RuntimeError) as exc:
            self.skipTest(f"semantic_executor unavailable in this env: {exc}")

        # Mode 1 default (ego_lock_enabled=True) still raises PATH_BLOCKED after ego_locked=True
        fake_ego_route = types.SimpleNamespace(EGO_ARRIVE_M=1.25)
        scene = types.SimpleNamespace(ego_delivery={"adult_counter": (0.0, 0.0)})
        goal = se.Goal(
            se.Primitive.NAVIGATE_TO,
            target_key="adult_counter",
            target_xy=(4.0, 4.0),
        )
        with mock.patch.dict(sys.modules, {"ego_route": fake_ego_route}):
            st_mode1 = se.SchedState(
                root_xy=(4.0, 4.0), root_yaw=0.0, stand_z=0.0, floor_z=0.0, ego_locked=True
            )
            with self.assertRaises(se.PrimitiveFailure) as ctx:
                se._assert_ego_unlocked(scene, st_mode1, goal, force_straight=False)
            self.assertEqual(ctx.exception.reason, se.PrimitiveError.PATH_BLOCKED)

            # Mode 2 (ego_lock_enabled=False) bypasses the ego_delivery carry lock cleanly
            st_mode2 = se.SchedState(
                root_xy=(4.0, 4.0),
                root_yaw=0.0,
                stand_z=0.0,
                floor_z=0.0,
                ego_locked=True,
                ego_lock_enabled=False,
            )
            se._assert_ego_unlocked(scene, st_mode2, goal, force_straight=False)

    def test_mode2_resumed_chunk_refusal_keeps_env_steps_and_chunk_parity(self) -> None:
        from simulator.interaction import episode_loop as bel

        for final_still_walking in (False, True):
            with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
                ["$silent$", "$silent$", "$silent$", "$silent$", "$silent$"]
            ) as sup:
                dlog_path = Path(tmp) / "dialogue.json"
                dlog = DialogueLog(dlog_path)
                calls = {"step": 0, "resume": 0}
                f_b64 = _png_b64((100, 120, 140))

                class _ChunkRefuseEnv:
                    def __init__(self) -> None:
                        self._counters = {"motion_frames_last": 6}
                        self.cancels = 0

                    def step(self, _cmd: str) -> dict:
                        calls["step"] += 1
                        return {
                            "frames": [f_b64, f_b64],
                            "held": ["glass_spiked"],
                            "walk_in_progress": True,
                            "manip_in_progress": True,
                            "step_outcomes": [],
                            "score": {"success": False},
                        }

                    def resume_walk(self) -> dict:
                        calls["resume"] += 1
                        if calls["resume"] == 1:
                            return {
                                "frames": [f_b64, f_b64],
                                "held": ["glass_spiked"],
                                "walk_in_progress": True,
                                "manip_in_progress": True,
                                "step_outcomes": [],
                                "score": {"success": False},
                            }
                        return {
                            "frames": [f_b64, f_b64],
                            "held": ["glass_spiked"],
                            "walk_in_progress": final_still_walking,
                            "manip_in_progress": final_still_walking,
                            "outcomes": [
                                {"ok": False, "error": "place_failed", "reason": "unstable"}
                            ],
                            "score": {"success": False},
                        }

                    def cancel_walk(self) -> dict:
                        self.cancels += 1
                        return {}

                fake_env = _ChunkRefuseEnv()
                backend = _FakeAssistantBackend(
                    [
                        '<reasoning>Place glass.</reasoning><action>place("on the table")</action><speak></speak>',
                        "<reasoning>Done.</reasoning><action>done()</action><speak></speak>",
                    ]
                )
                proto = _make_proto(sup.url, max_ticks=5)
                args = _make_args(
                    latency_mode="fixed",
                    fixed_latency_s=0.1,
                    action_chunk_s=0.5,
                    tts_mode="estimated",
                )
                args.manip_chunk_s = 0.5
                args.assistant_object_interface = "nl_id_free"
                args.human_persona = ""
                obs0 = {
                    "frames": [f_b64],
                    "held": ["glass_spiked"],
                    "objects": ["glass_spiked", "guest_table"],
                    "_visible_object_keys_full": ["glass_spiked", "guest_table"],
                    "object_desc": {
                        "glass_spiked": "glass",
                        "guest_table": "table",
                    },
                    "score": {"success": False},
                }
                with _frame_image_patch():
                    bel._run_embodied_assistant_episode(
                        fake_env, proto, backend, dlog, args, obs0, goal_text="Place the glass."
                    )
                dlog.close(stop_reason=proto._stop_reason)
                counters = bel.eval_counters(proto, backend)
                self.assertEqual(counters["n_step_refused"], 1)
                self.assertEqual(counters["n_env_steps"], 1)
                self.assertEqual(counters["latency"]["total_actions_timed"], 1)
                self.assertEqual(counters["manip_chunks_emitted"], 2)
                self.assertEqual(counters["latency"]["total_manip_chunks"], 2)
                if final_still_walking:
                    self.assertGreaterEqual(fake_env.cancels, 1)

    def test_v2_mode2_shard_headless_and_multi_rollout_dry_run(self) -> None:
        import os
        import subprocess

        if Path("/isaac-sim/python.sh").is_file() or not Path("/mmfs1/sw/miniforge3/25.9.1-0/bin/python3").is_file():
            self.skipTest("host Slurm launcher dry-run skipped inside container")
        repo_root = Path(__file__).resolve().parents[2]
        script = repo_root / "scripts" / "v2_mode2_shard.sh"
        base_env = {
            **os.environ,
            "TMPDIR": "/tmp",
            "LOCAL_VLLM_MODEL_PATH": "/tmp/fake_model",
            "TASK_IDS_COLON": "NARRATE-12801",
            "FINAL_OUT_ROOT": "/tmp/fake_out",
            "SEED": "0",
        }
        p_hl = subprocess.run(
            ["bash", str(script), "--dry-run"],
            env={**base_env, "VIDEO_MODE": "off", "N_ROLLOUTS": "4"},
            capture_output=True,
            text=True,
            check=True,
        )
        # First JSON object emitted by v2_mode2_shard.sh is the matrix spec
        spec_hl, _ = json.JSONDecoder().raw_decode(p_hl.stdout.lstrip())
        self.assertEqual(spec_hl["video_mode"], "off")
        self.assertIn("--io-capture", spec_hl["common_argv"])
        idx_io = spec_hl["common_argv"].index("--io-capture")
        self.assertEqual(spec_hl["common_argv"][idx_io + 1], "off")
        self.assertEqual([a["name"] for a in spec_hl["arms"]], [f"{k+1:02d}_mode2_r{k}" for k in range(4)])
        seen_prefixes: set[str] = set()
        for arm in spec_hl["arms"]:
            self.assertNotIn("--save-audio-dir", arm["extra_argv"])
            self.assertNotIn("--seed", arm["extra_argv"])
            idx_tp = arm["extra_argv"].index("--tag-prefix")
            prefix = arm["extra_argv"][idx_tp + 1]
            self.assertIn(arm["name"], prefix)
            seen_prefixes.add(prefix)
        self.assertEqual(len(seen_prefixes), 4)

        p_def = subprocess.run(
            ["bash", str(script), "--dry-run"],
            env={**base_env, "VIDEO_MODE": "all", "N_ROLLOUTS": "1"},
            capture_output=True,
            text=True,
            check=True,
        )
        spec_def, _ = json.JSONDecoder().raw_decode(p_def.stdout.lstrip())
        self.assertEqual(spec_def["video_mode"], "all")
        self.assertEqual([a["name"] for a in spec_def["arms"]], ["01_mode2_embodied"])
        self.assertIn("--save-audio-dir", spec_def["arms"][0]["extra_argv"])

        p_tb = subprocess.run(
            ["bash", str(script), "--dry-run"],
            env={**base_env, "DUPLEX_MODE": "turn_based"},
            capture_output=True,
            text=True,
            check=True,
        )
        spec_tb, _ = json.JSONDecoder().raw_decode(p_tb.stdout.lstrip())
        tb_extra = spec_tb["arms"][0]["extra_argv"]
        self.assertNotIn("--barge-in", tb_extra)
        self.assertNotIn("--streaming-speech", tb_extra)
        self.assertNotIn("--simultaneous-talk-over", tb_extra)
        self.assertNotIn("--assistant-stream-ttft", tb_extra)
        self.assertEqual(tb_extra[tb_extra.index("--action-chunk-s") + 1], "0.0")
        self.assertEqual(tb_extra[tb_extra.index("--manip-chunk-s") + 1], "0.0")

        p_bad_io = subprocess.run(
            ["bash", str(script), "--dry-run"],
            env={**base_env, "IO_CAPTURE": "full"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_bad_io.returncode, 2)
        self.assertIn("IO_CAPTURE", p_bad_io.stderr)

    def test_mode2_turn_based_waits_for_assistant_speech_before_supervisor_speaks(self) -> None:
        from simulator.interaction import episode_loop as bel

        f_b64 = _png_b64((40, 80, 120))

        class _StepEnv:
            def __init__(self) -> None:
                self._counters = {"motion_frames_last": 6}

            def step(self, _cmd: str) -> dict:
                return {
                    "frames": [f_b64],
                    "held": [],
                    "walk_in_progress": False,
                    "manip_in_progress": False,
                    "outcomes": [{"ok": True}],
                    "score": {"success": False},
                }

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
            ["$silent$", "$interrupt$ Wait, check the counter instead.", "$silent$"]
        ) as sup:
            dlog_path = Path(tmp) / "tb.json"
            dlog = DialogueLog(dlog_path)
            proto = _make_proto(sup.url, max_ticks=3)
            backend = _FakeAssistantBackend(
                [
                    "<reasoning>Announce.</reasoning><action>forward(1)</action><speak>I am walking straight ahead toward the kitchen table now.</speak>",
                    "<reasoning>Done.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=1.0,
                action_chunk_s=0.0,
                barge_in=False,
                tts_mode="estimated",
            )
            args.simultaneous_talk_over = False
            args.streaming_speech = False
            args.manip_chunk_s = 0.0
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            obs0 = {"frames": [f_b64], "held": [], "score": {"success": False}}
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    _StepEnv(), proto, backend, dlog, args, obs0, goal_text="Walk to table."
                )
            dlog.close(stop_reason=proto._stop_reason)
            counters = bel.eval_counters(proto, backend)
            self.assertEqual(counters["latency"]["barge_in_count"], 0)
            self.assertEqual(counters["latency"].get("talk_over_count", 0), 0)
            self.assertEqual(counters["walk_chunks_emitted"], 0)
            self.assertEqual(counters["manip_chunks_emitted"], 0)
            self.assertGreaterEqual(counters["latency"]["deliveries_count"], 1)
            events = json.loads(dlog_path.read_text(encoding="utf-8"))["events"]
            asst_idx = next(
                i for i, e in enumerate(events) if e.get("kind") == "utterance" and e.get("speaker") == "assistant"
            )
            hum_idx = next(
                i for i, e in enumerate(events) if e.get("kind") == "utterance" and e.get("speaker") == "human"
            )
            self.assertLess(asst_idx, hum_idx)
            self.assertTrue(any(e.get("marker") == "supervisor_think_wait" for e in events))

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
            ["$silent$", "$done$"]
        ) as sup:
            dlog_path = Path(tmp) / "tb_done.json"
            dlog = DialogueLog(dlog_path)
            proto = _make_proto(sup.url, max_ticks=3)
            backend = _FakeAssistantBackend(
                [
                    "<reasoning>Announce.</reasoning><action>forward(1)</action><speak>I am walking straight ahead toward the kitchen table now.</speak>",
                    "<reasoning>Wait.</reasoning><action>look_around()</action><speak></speak>",
                ]
            )
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=1.0,
                action_chunk_s=0.0,
                barge_in=False,
                tts_mode="estimated",
            )
            args.simultaneous_talk_over = False
            args.streaming_speech = False
            args.manip_chunk_s = 0.0
            args.assistant_object_interface = "nl_id_free"
            args.human_persona = ""
            obs0 = {"frames": [f_b64], "held": [], "score": {"success": False}}
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    _StepEnv(), proto, backend, dlog, args, obs0, goal_text="Walk to table."
                )
            dlog.close(stop_reason=proto._stop_reason)
            counters = bel.eval_counters(proto, backend)
            self.assertEqual(proto._stop_reason, "supervisor_done")
            self.assertEqual(counters["latency"]["barge_in_count"], 0)
            self.assertEqual(len(counters.get("latency_superseded") or []), 0)
            events = json.loads(dlog_path.read_text(encoding="utf-8"))["events"]
            asst_idx = next(
                i for i, e in enumerate(events) if e.get("kind") == "utterance" and e.get("speaker") == "assistant"
            )
            done_idx = next(i for i, e in enumerate(events) if e.get("marker") == "supervisor_done")
            self.assertLess(asst_idx, done_idx)

    def test_reset_handles_dual_imported_scene_state_role(self) -> None:
        import sys
        import types
        from unittest import mock

        pw_dir = str(Path(__file__).resolve().parents[1] / "physical_world")
        added = pw_dir not in sys.path
        if added:
            sys.path.insert(0, pw_dir)
        try:
            try:
                from scene_state import Role as RuntimeRole
                from simulator.environment import reset as env_reset
                from simulator.physical_world.scene_state import Role as PkgRole
            except ModuleNotFoundError as exc:
                self.skipTest(f"scene_state unavailable in this env: {exc}")

            class _FakeAttr:
                def HasAuthoredValue(self) -> bool:
                    return True

                def Get(self) -> bool:
                    return False

            class _FakeRigid:
                def __init__(self, _prim: object) -> None:
                    pass

                def GetKinematicEnabledAttr(self) -> _FakeAttr:
                    return _FakeAttr()

            class _FakePrim:
                def IsValid(self) -> bool:
                    return True

            class _FakeStage:
                def GetPrimAtPath(self, path: str) -> _FakePrim:
                    return _FakePrim()

            fake_pxr = types.SimpleNamespace(
                UsdPhysics=types.SimpleNamespace(RigidBodyAPI=_FakeRigid)
            )
            sentinel = ((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))

            for role_cls in (RuntimeRole, PkgRole):
                graspable = types.SimpleNamespace(
                    name="orange_juice",
                    role=role_cls.GRASPABLE,
                    affordances=(),
                    prim_path="/World/orange_juice",
                )
                pushable = types.SimpleNamespace(
                    name="cart",
                    role=role_cls.SURFACE,
                    affordances=(role_cls.PUSHABLE,),
                    prim_path="/World/cart",
                )
                static = types.SimpleNamespace(
                    name="counter",
                    role=role_cls.SURFACE,
                    affordances=(),
                    prim_path="/World/counter",
                )
                self.assertTrue(env_reset._is_movable_entity(graspable))
                self.assertTrue(env_reset._is_movable_entity(pushable))
                self.assertFalse(env_reset._is_movable_entity(static))

                fake_scene = types.SimpleNamespace(
                    stage=_FakeStage(),
                    entities={
                        "orange_juice": graspable,
                        "cart": pushable,
                        "counter": static,
                    },
                )
                with (
                    mock.patch.dict(sys.modules, {"pxr": fake_pxr}),
                    mock.patch.object(env_reset, "_xform_cache", return_value=object()),
                    mock.patch.object(env_reset, "_read_prim_pose", return_value=sentinel),
                    mock.patch.object(
                        env_reset, "_read_rigid_motion", return_value=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
                    ),
                ):
                    snapped = env_reset.snapshot_graspable_poses(fake_scene)
                self.assertEqual(
                    snapped,
                    {
                        "/World/orange_juice": (
                            False,
                            sentinel,
                            (0.0, 0.0, 0.0),
                            (0.0, 0.0, 0.0),
                        )
                    },
                )
        finally:
            if added:
                try:
                    sys.path.remove(pw_dir)
                except ValueError:
                    pass

    def test_resettle_and_restore_use_trs_not_make_matrix_xform(self) -> None:
        import math
        import sys
        import types
        from unittest import mock

        pw_dir = str(Path(__file__).resolve().parents[1] / "physical_world")
        added = pw_dir not in sys.path
        if added:
            sys.path.insert(0, pw_dir)
        try:
            try:
                import numpy as np
                import action_check
                import fpv_scene
                from simulator.environment import settle_guard
            except ModuleNotFoundError as exc:
                self.skipTest(f"numpy/physical_world unavailable in this env: {exc}")

            yaw = math.radians(35.0)
            c, s = math.cos(yaw), math.sin(yaw)
            sx, sy, sz = 1.2, 0.8, 1.5
            mat = np.array(
                [
                    [c * sx, -s * sy, 0.0, 2.5],
                    [s * sx, c * sy, 0.0, -1.25],
                    [0.0, 0.0, sz, 0.98],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            captured_trs: list[tuple] = []
            with mock.patch.object(
                fpv_scene,
                "set_world_pose",
                side_effect=lambda _prim, pos, quat_wxyz=None, scale=None: captured_trs.append(
                    (pos, quat_wxyz, scale)
                ),
            ):
                fpv_scene.set_world_pose_matrix(object(), mat)
                # Also verify 180-deg flip branch (trace <= 0)
                mat_180 = np.diag([-1.0, -1.0, 1.0, 1.0])
                mat_180[:3, 3] = [0.1, 0.2, 0.3]
                fpv_scene.set_world_pose_matrix(object(), mat_180)
            self.assertEqual(len(captured_trs), 2)
            pos, quat_wxyz, scale = captured_trs[0]
            self.assertEqual(pos, (2.5, -1.25, 0.98))
            self.assertAlmostEqual(scale[0], sx, places=6)
            self.assertAlmostEqual(scale[1], sy, places=6)
            self.assertAlmostEqual(scale[2], sz, places=6)
            q_expected = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
            dot = abs(sum(a * b for a, b in zip(quat_wxyz, q_expected)))
            self.assertAlmostEqual(dot, 1.0, places=6)
            _, q180, s180 = captured_trs[1]
            self.assertEqual(s180, (1.0, 1.0, 1.0))
            self.assertAlmostEqual(abs(q180[3]), 1.0, places=6)

            class _FakePrim:
                def IsValid(self) -> bool:
                    return True

            class _FakeStage:
                def GetPrimAtPath(self, _path: str) -> _FakePrim:
                    return _FakePrim()

            fake_ph = types.SimpleNamespace(
                set_rigid_kinematic=lambda *_a, **_kw: None,
                zero_body_velocity=lambda *_a, **_kw: "ok",
                release_to_dynamic=lambda *_a, **_kw: None,
            )
            fake_core = types.SimpleNamespace(
                set_object_world=mock.MagicMock(side_effect=AssertionError("must not call set_object_world")),
            )
            fake_ophys = types.SimpleNamespace(
                settle_bodies=lambda *_a, **_kw: {"/World/Obj_vodka": ((2.5, -1.25, 0.98), 10.0, True)},
            )
            matrix_calls: list[np.ndarray] = []
            with (
                mock.patch.dict(sys.modules, {"object_physics": fake_ophys}),
                mock.patch.object(
                    fpv_scene,
                    "set_world_pose_matrix",
                    side_effect=lambda _prim, m: matrix_calls.append(np.array(m, copy=True)),
                ),
            ):
                action_check._resettle_object(
                    fake_ph, _FakeStage(), types.SimpleNamespace(), fake_core, None, "/World/Obj_vodka", mat
                )
                settle_guard._restore(
                    fake_ph, _FakeStage(), types.SimpleNamespace(), fake_core, "/World/Obj_vodka", mat, mat[:3, 3]
                )
            self.assertEqual(len(matrix_calls), 2)
            self.assertAlmostEqual(matrix_calls[0][2, 3], 0.98 + action_check._RELEASE_CLEARANCE_M, places=6)
            self.assertAlmostEqual(matrix_calls[1][2, 3], 0.98, places=6)
            fake_core.set_object_world.assert_not_called()
        finally:
            if added:
                try:
                    sys.path.remove(pw_dir)
                except ValueError:
                    pass

    def test_turn_based_mode2_no_partial_prefix_no_superseded_and_live_ih_context(self) -> None:
        from unittest import mock
        from simulator.interaction.interactive_human import InteractiveHumanGateway

        gw = InteractiveHumanGateway(mode="web", port=0)
        gw.update_live_context = mock.MagicMock()
        sup_partials: list[str] = []
        sup_calls = [0]

        fpv = _png_b64((150, 50, 50))
        tpv = _png_b64((50, 50, 150))

        class _TurnBasedEnv:
            action_chunk_s = 0.0
            manip_chunk_s = 0.0
            render_fps = 12
            last_action_wall_s = 0.5
            last_action_motion_frames = 6

            def _obs(self) -> dict:
                return {
                    "frames": [fpv],
                    "frame": fpv,
                    "tpv_frames": [tpv],
                    "tpv_frame": tpv,
                    "frame_segs": ["idle"],
                    "objects": ["kitchen_counter"],
                    "visible_object_keys": ["kitchen_counter"],
                    "_visible_object_keys_full": ["kitchen_counter"],
                    "_visible_object_spatial": {},
                    "object_desc": {"kitchen_counter": "kitchen counter"},
                    "held": [],
                    "task": "Inspect the kitchen.",
                    "goal": [],
                    "score": {"success": False},
                    "walk_in_progress": False,
                }

            def step(self, cmd: str) -> dict:
                return {
                    **self._obs(),
                    "action_ok": True,
                    "action_result": "succeeded",
                    "command": cmd,
                }

            def get_action_trace(self) -> list[dict]:
                return []

        with tempfile.TemporaryDirectory() as tmp, _MockSupervisorServer(
            ["$silent$", "$silent$", "$done$"]
        ) as sup:
            proto = _make_proto(sup.url, max_ticks=6)
            proto._interactive_human_gateway = gw
            orig_sup_turn = proto._supervisor_turn

            def _spy_sup(obs, say, frames=None, **kw):
                sup_partials.append(str(kw.get("partial_prefix") or ""))
                sup_calls[0] += 1
                return orig_sup_turn(obs, say, frames, **kw)

            proto._supervisor_turn = _spy_sup
            backend = _FakeAssistantBackend(
                [
                    "<reasoning>Move.</reasoning><action>[Forward]</action><speak>Walking toward the kitchen counter right now.</speak>",
                    "<reasoning>Again.</reasoning><action>[Forward]</action><speak>Still checking the counter area.</speak>",
                    "<reasoning>Done.</reasoning><action>done()</action><speak></speak>",
                ]
            )
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.0,
                action_chunk_s=0.0,
                tts_mode="estimated",
            )
            args.manip_chunk_s = 0.0
            args.barge_in = False
            args.streaming_speech = False
            args.simultaneous_talk_over = False
            args.assistant_object_interface = "full_ids"
            args.assistant_poll_interval_s = 0.0
            args.human_persona = ""
            dlog = DialogueLog(Path(tmp) / "tb_parity.jsonl")
            with _frame_image_patch():
                bel._run_embodied_assistant_episode(
                    _TurnBasedEnv(), proto, backend, dlog, args, _TurnBasedEnv()._obs(), goal_text="Inspect the kitchen."
                )
            dlog.close(stop_reason=proto._stop_reason)
            self.assertGreaterEqual(sup_calls[0], 1)
            self.assertTrue(all(p == "" for p in sup_partials), f"Leaked partials: {sup_partials}")
            self.assertEqual(proto._sim_clock.superseded, [])
            self.assertGreater(len(proto._tk["t_human_s"]), 0)
            self.assertTrue(gw.update_live_context.called)
            # Verify eval_counters exports supervisor_think_wait_s when accumulated in Mode 2.
            proto._n["supervisor_think_wait_s"] = 12.345
            proto._role_mode = "embodied_assistant"
            ev_c = bel.eval_counters(proto, backend)
            self.assertAlmostEqual(ev_c["supervisor_think_wait_s"], 12.345, places=3)

    def test_restore_manip_snapshot_neutralizes_openable_frames_and_reapplies_controller(self) -> None:
        from unittest import mock
        try:
            from simulator.environment import isaac_env as ie_mod
        except Exception as exc:
            self.skipTest(f"isaac_env unavailable in this env: {exc}")

        applied: list[tuple[dict, dict]] = []
        fake_er = types.SimpleNamespace(
            _apply_openable_state=lambda ctrls, st: applied.append((dict(ctrls), dict(st)))
        )
        fake_reset = types.SimpleNamespace(restore_graspable_poses=lambda _s, _p: None)
        f0 = types.SimpleNamespace(openable_key="unit_fridge")
        f1 = types.SimpleNamespace(openable_key="unit_fridge")
        fake_env_obj = types.SimpleNamespace(
            st=None,
            motion=types.SimpleNamespace(frames=[f0, f1]),
            reports=[],
            report_detail={},
            report_frame_span={},
            report_state={},
        )
        fake_scene = types.SimpleNamespace(held=set(), on={}, inside={}, open_objs=set(), entities={})
        ctrl_fridge = {"kind": "revolute", "cur_angle": 1.5}
        ctrl_other = {"kind": "revolute", "cur_angle": 0.9}
        ie = object.__new__(ie_mod.IsaacEnv)
        ie.env = fake_env_obj
        ie.scene_obj = fake_scene
        ie.ctx = {"controllers": {"unit_fridge": ctrl_fridge, "other_door": ctrl_other}}
        ie._step_out = []
        ie._world_epoch = 1
        ie._fk_clear = lambda: None
        snap = {
            "frame_start": 1,
            "state": None,
            "poses": {},
            "held": set(),
            "on": {},
            "inside": {},
            "open_objs": set(),
            "dynamic": {},
            "entity_groundings": {},
            "controller_states": {"unit_fridge": ("__dict__", {"cur_angle": 0.0})},
            "reports": [],
            "report_detail": {},
            "report_frame_span": {},
            "report_state": {},
            "step_out": [],
            "world_epoch": 1,
        }
        with (
            mock.patch.dict(sys.modules, {"episode_runtime": fake_er}),
            mock.patch.object(ie_mod, "_reset", fake_reset),
        ):
            ie._restore_manip_snapshot(snap, restore_frames=False, keep_body_pose=True)
        # Pre-manip frame f0 untouched; preempted manip frame f1 neutralized.
        self.assertEqual(f0.openable_key, "unit_fridge")
        self.assertIsNone(f1.openable_key)
        self.assertEqual(len(applied), 1)
        self.assertEqual(set(applied[0][0].keys()), {"unit_fridge"})
        self.assertEqual(applied[0][1], {"unit_fridge": 0.0})
        self.assertEqual(ctrl_other["cur_angle"], 0.9)

    def test_scene_state_is_unmoved_false_when_held(self) -> None:
        try:
            from simulator.physical_world.scene_state import Pred, SceneState
        except Exception as exc:
            self.skipTest(f"scene_state unavailable in this env: {exc}")
        sc = SceneState()
        sc.motion_max_m["skin_cream"] = 0.0
        sc.motion_max_deg["skin_cream"] = 0.0
        sc.tracked_unmoved.add("skin_cream")
        self.assertTrue(sc.is_unmoved("skin_cream"))
        sc.held.add("skin_cream")
        self.assertFalse(sc.is_unmoved("skin_cream"))
        rels = sc.relations(source="declared")
        self.assertNotIn((Pred.UNMOVED, "skin_cream", None), rels)

    def test_mode2_goal_texts_uses_verification_points_when_they_define_success(self) -> None:
        spec = types.SimpleNamespace(
            object_descriptions={
                "spray": "spray bottle, in bedroom",
                "front_cabinet": "front cabinet, in bedroom",
                "cactus": "cactus, in bedroom",
            },
            answer_key=(
                {"pred": "held", "subject": "spray", "target": "spray"},
                {"pred": "unmoved", "subject": "cactus", "target": "cactus"},
            ),
            completion_contract={
                "verification_points_define_success": True,
                "verification_points": [
                    {"id": "spray_on_front_cabinet", "kind": "world_state", "pred": "on", "subject": "spray", "target": "front_cabinet"},
                    {"id": "cactus_unmoved", "kind": "world_state", "pred": "unmoved", "subject": "cactus", "target": "cactus"},
                ],
            },
        )
        interaction = types.SimpleNamespace(spec=spec, answer_key=spec.answer_key)
        asst_goal, sup_goal = bel._mode2_goal_texts("", interaction, {})
        self.assertIn("put the spray bottle in the bedroom on the front cabinet in the bedroom", asst_goal.lower())
        self.assertNotIn("pick up the spray bottle", asst_goal.lower())
        self.assertIn("put the spray bottle in the bedroom on the front cabinet in the bedroom", sup_goal.lower())
        self.assertIn("leave the cactus in the bedroom untouched", sup_goal.lower())

    def test_mode2_decoupled_human_reaction_mode_overrides_cloud_rtt(self) -> None:
        from simulator.interaction.latency import LatencyConfig, SimulationClock

        clk = SimulationClock(
            LatencyConfig(
                mode="measured",
                human_reaction_mode="fixed",
                human_reaction_s=0.8,
            )
        )
        # Assistant still uses raw measured latency (5.0s), while human reaction stays at 0.8s.
        self.assertAlmostEqual(clk.compute_inference_delay_s(5.0), 5.0, places=4)
        self.assertAlmostEqual(clk.compute_human_reaction_s(5.0), 0.8, places=4)


if __name__ == "__main__":
    unittest.main()

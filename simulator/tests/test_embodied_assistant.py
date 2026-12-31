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
        self.assertEqual(
            noted_assistant_turns,
            [("speak", "Grabbing cup.", False), ("done", "", True)],
        )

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


if __name__ == "__main__":
    unittest.main()

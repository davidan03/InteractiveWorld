# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit and integration tests for Tier 3 speed and warm-reuse optimizations."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INTERACTION_DIR = _REPO_ROOT / "simulator" / "interaction"
for _p in (str(_REPO_ROOT), str(_INTERACTION_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark.evaluation import run_arm_matrix as ram
from benchmark.evaluation import run_taskpack as rt
from simulator.interaction import assistant_backend as ab
from simulator.interaction import audio as audio_mod
from simulator.interaction.audio import AudioConfig, AudioUtterance, EstimatedTTSAdapter
from simulator.interaction.episode_loop import eval_counters, run_episode
from simulator.interaction.latency import LatencyConfig, SimulationClock
from simulator.runtime_paths import autoexposure_cache_path
from simulator.tests.test_latency import (
    _DummyLogger,
    _make_args,
    _MockBackend,
    _MockEnv,
    _MockProto,
)


def _load_expose_cache_funcs() -> dict[str, object]:
    """Load real _expose_cache_{key,get,put} from episode_runtime without Isaac deps."""
    src_path = _REPO_ROOT / "simulator" / "physical_world" / "episode_runtime.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    wanted = {"_expose_cache_key", "_expose_cache_get", "_expose_cache_put"}
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    if {n.name for n in body} != wanted:
        raise AssertionError("missing _expose_cache_* functions in episode_runtime.py")
    mod = ast.Module(body=body, type_ignores=[])
    ns: dict[str, object] = {
        "os": os,
        "hashlib": __import__("hashlib"),
        "_expose_cache_path": lambda: str(autoexposure_cache_path()),
    }
    exec(compile(mod, str(src_path), "exec"), ns)
    return ns


class _ChunkedMockEnv(_MockEnv):
    def __init__(self, chunks_per_walk: int = 3, frames_per_step: int = 12) -> None:
        super().__init__(frames_per_step=frames_per_step)
        self.chunks_per_walk = chunks_per_walk
        self._remaining = 0

    def step(self, cmd: str) -> dict:
        self.executed.append(cmd)
        if cmd.startswith("[Walk]"):
            self._remaining = self.chunks_per_walk - 1
            return {
                "frames": [f"f{i}" for i in range(self.frames_per_step)],
                "frame": "f0",
                "objects": ["counter", "bottle"],
                "held": [],
                "at": [],
                "relations": set(),
                "score": {"success": False, "progress_positive": 0.0},
                "outcomes": [],
                "walk_in_progress": self._remaining > 0,
            }
        return super().step(cmd)

    def resume_walk(self) -> dict:
        self._remaining = max(0, self._remaining - 1)
        return {
            "frames": [f"r{i}" for i in range(self.frames_per_step)],
            "frame": "r0",
            "objects": ["counter", "bottle"],
            "held": [],
            "at": ["counter"] if self._remaining == 0 else [],
            "relations": set(),
            "score": {"success": False, "progress_positive": 0.0},
            "outcomes": [],
            "walk_in_progress": self._remaining > 0,
        }


class SpeedOptimizationsTest(unittest.TestCase):
    def test_autoexposure_cache_env_override_and_flock_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            override = Path(tmpdir) / "shared" / "autoexp_cache.json"
            with patch.dict(
                os.environ,
                {"INTERACTIVEWORLD_AUTOEXP_CACHE": str(override)},
            ):
                self.assertEqual(override.resolve(), autoexposure_cache_path())
                funcs = _load_expose_cache_funcs()
                put = funcs["_expose_cache_put"]
                get = funcs["_expose_cache_get"]
                inputs = {"scene": "demo", "target": 0.45, "tries": 4}
                result = {"exposure": 1.25}
                put(inputs, result)  # type: ignore[operator]
                self.assertTrue(override.is_file())
                self.assertEqual(get(inputs), result)  # type: ignore[operator]
                self.assertIsNone(get({**inputs, "target": 0.5}))  # type: ignore[operator]
                # Atomic replace should leave no stray temp files
                leftovers = [p.name for p in override.parent.glob(".autoexp_tmp_*")]
                self.assertEqual(leftovers, [])

            with patch.dict(
                os.environ,
                {"INTERACTIVEWORLD_AUTOEXP_CACHE": "relative/cache.json"},
            ):
                with self.assertRaises(RuntimeError):
                    autoexposure_cache_path()

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("INTERACTIVEWORLD_AUTOEXP_CACHE", None)
                os.environ.pop("INTERACTIVEWORLD_OUTPUT_DIR", None)
                self.assertEqual(
                    Path("/tmp/interactiveworld-output/fpv_outputs/autoexp_cache.json"),
                    autoexposure_cache_path(),
                )

    def test_audio_device_resolution_and_adapters(self) -> None:
        with patch.dict(os.environ, {"INTERACTIVEWORLD_AUDIO_DEVICE": "cpu"}):
            self.assertEqual(audio_mod._resolve_audio_device(), "cpu")
        with patch.dict(os.environ, {"INTERACTIVEWORLD_AUDIO_DEVICE": "cuda"}):
            self.assertEqual(audio_mod._resolve_audio_device(), "cuda")

        fake_torch = types.ModuleType("torch")
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (4 * 10**9, 24 * 10**9),
        )
        fake_torch.cuda = fake_cuda
        with patch.dict(
            os.environ, {"INTERACTIVEWORLD_AUDIO_DEVICE": "auto"}
        ), patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(audio_mod._resolve_audio_device(), "cuda")
            fake_cuda.mem_get_info = lambda: (512 * 10**6, 24 * 10**9)
            self.assertEqual(audio_mod._resolve_audio_device(), "cpu")

        # Verify Kokoro passes repo_id + device and Whisper passes device/compute_type/cpu_threads
        audio_mod._KOKORO_PIPELINE_CACHE.clear()
        audio_mod._WHISPER_MODEL_CACHE.clear()
        fake_kokoro = types.ModuleType("kokoro")
        k_calls: list[dict] = []

        class _FakeKPipeline:
            def __init__(self, lang_code: str = "a", repo_id: str | None = None, device: str | None = None) -> None:
                k_calls.append({"lang_code": lang_code, "repo_id": repo_id, "device": device})

        fake_kokoro.KPipeline = _FakeKPipeline

        fake_fw = types.ModuleType("faster_whisper")
        w_calls: list[dict] = []

        class _FakeWhisperModel:
            def __init__(
                self,
                model_size_or_path: str,
                device: str = "auto",
                compute_type: str = "default",
                download_root: str | None = None,
                cpu_threads: int = 0,
                local_files_only: bool = False,
            ) -> None:
                w_calls.append(
                    {
                        "model": model_size_or_path,
                        "device": device,
                        "compute_type": compute_type,
                        "cpu_threads": cpu_threads,
                        "local_files_only": local_files_only,
                    }
                )

            def transcribe(self, audio_input):
                self.last_audio = audio_input
                return ([types.SimpleNamespace(text="hello world")], None)

        fake_fw.WhisperModel = _FakeWhisperModel
        try:
            with patch.dict(
                os.environ,
                {"INTERACTIVEWORLD_AUDIO_DEVICE": "cpu", "OMP_NUM_THREADS": "6"},
            ), patch.dict(
                sys.modules, {"kokoro": fake_kokoro, "faster_whisper": fake_fw}
            ):
                k_adapter = audio_mod.KokoroTTSAdapter(AudioConfig(tts_mode="kokoro"))
                k_adapter._ensure_pipeline()
                self.assertEqual(k_calls[0]["repo_id"], "hexgrad/Kokoro-82M")
                self.assertEqual(k_calls[0]["device"], "cpu")

                w_adapter = audio_mod.WhisperTokenizerAdapter(
                    AudioConfig(tts_mode="estimated", tokenizer_mode="whisper")
                )
                model = w_adapter._ensure_model()
                self.assertEqual(w_calls[0]["device"], "cpu")
                self.assertEqual(w_calls[0]["compute_type"], "int8")
                self.assertEqual(w_calls[0]["cpu_threads"], 6)

                utt = EstimatedTTSAdapter(
                    AudioConfig(tts_mode="estimated", sample_rate=24000)
                ).synthesize("stop now")
                w_adapter.encode(utt)
                self.assertEqual(utt.asr_text, "hello world")
                if importlib.util.find_spec("numpy") is not None:
                    import numpy as np

                    self.assertIsInstance(model.last_audio, np.ndarray)
                    self.assertEqual(model.last_audio.dtype, np.float32)
                    expected_len = int(round((len(utt.pcm_bytes) // 2) * 16000 / 24000))
                    self.assertLessEqual(abs(len(model.last_audio) - expected_len), 2)
                else:
                    self.assertIsInstance(model.last_audio, str)
        finally:
            audio_mod._KOKORO_PIPELINE_CACHE.clear()
            audio_mod._WHISPER_MODEL_CACHE.clear()

    def test_setup_products_skips_tpv_when_disabled(self) -> None:
        created: list[str] = []
        attached: list[list] = []

        class _FakeAnnot:
            def attach(self, rps) -> None:
                attached.append(list(rps))

        fake_rep = types.SimpleNamespace(
            orchestrator=types.SimpleNamespace(set_capture_on_play=lambda _v: None),
            create=types.SimpleNamespace(
                render_product=lambda cam, size: (created.append(cam) or f"rp:{cam}:{size}")
            ),
            AnnotatorRegistry=types.SimpleNamespace(
                get_annotator=lambda _name: _FakeAnnot()
            ),
        )
        fake_omni = types.ModuleType("omni")
        fake_omni_rep = types.ModuleType("omni.replicator")
        fake_omni_core = fake_rep
        fake_numpy = types.ModuleType("numpy")
        sys_mods = {
            "omni": fake_omni,
            "omni.replicator": fake_omni_rep,
            "omni.replicator.core": fake_omni_core,
        }
        if importlib.util.find_spec("numpy") is None:
            sys_mods["numpy"] = fake_numpy

        with patch.dict(sys.modules, sys_mods):
            from simulator.physical_world import fpv_render

            rp_f, rp_t, a_f, a_t = fpv_render.setup_products(
                "/World/FpvCam", "/World/TpvCam", None, 960, 760, include_tpv=False
            )
            self.assertIsNotNone(rp_f)
            self.assertIsNotNone(a_f)
            self.assertIsNone(rp_t)
            self.assertIsNone(a_t)
            self.assertEqual(created, ["/World/FpvCam"])
            self.assertEqual(len(attached), 1)

            created.clear()
            attached.clear()
            rp_f2, rp_t2, a_f2, a_t2 = fpv_render.setup_products(
                "/World/FpvCam", "/World/TpvCam", None, 960, 760, include_tpv=True
            )
            self.assertIsNotNone(rp_t2)
            self.assertIsNotNone(a_t2)
            self.assertEqual(created, ["/World/FpvCam", "/World/TpvCam"])
            self.assertEqual(len(attached), 2)

    @unittest.skipUnless(
        importlib.util.find_spec("numpy") is not None, "requires numpy"
    )
    def test_isaac_env_reset_clears_render_caches_and_has_active_walk(self) -> None:
        from simulator.environment import isaac_env as ie_mod

        env = ie_mod.IsaacEnv("spec:dummy", seed=0, render_obs=False, render_tpv=False)
        self.assertFalse(env.has_active_walk)
        env._active_walk = object()  # type: ignore[assignment]
        self.assertTrue(env.has_active_walk)

        # Populate caches and stub external reset hooks to exercise real reset() cache cleanup
        env.snap = {"ok": True}
        env.scene_obj = types.SimpleNamespace(
            egocentric_collision_fallback_used=True,
            invalidate_bounds=MagicMock(),
        )
        env.env = types.SimpleNamespace(reset=MagicMock())
        env.ctx = {"controllers": {}}
        env._render_delivery_cache = {("k",): ("v",)}
        env._dense_render_delivery_cache = {0: ("v",)}
        env._dense_render_delivery_bytes = 12345
        env._dense_render_delivery_complete = False
        env._rendered_dense_key = ("old",)
        env._last_dense_render_delivery = ("old",)
        env._reset_visual_state_events = MagicMock()
        env._reset_clutter_render_replay = MagicMock()
        env._fk_clear = MagicMock()
        env._begin_command = MagicMock()
        env._reset_authored_trace = MagicMock()
        env.capture_score_baseline = MagicMock()
        env._reset_counters = MagicMock()
        env.observe = MagicMock(return_value={"tick": 0})
        env.finalize_render_parity_trace = MagicMock()
        env.render_start_xy = (0.0, 0.0)

        fake_er = types.SimpleNamespace(
            _initial_openable_state=lambda _c: {},
            _apply_openable_state=lambda _c, _s: None,
        )
        with patch.object(ie_mod._reset, "restore"), patch.dict(
            sys.modules, {"episode_runtime": fake_er}
        ):
            obs = env.reset()
        self.assertEqual(obs, {"tick": 0})
        self.assertFalse(env.has_active_walk)
        self.assertEqual(env._render_delivery_cache, {})
        self.assertEqual(env._dense_render_delivery_cache, {})
        self.assertEqual(env._dense_render_delivery_bytes, 0)
        self.assertTrue(env._dense_render_delivery_complete)
        self.assertIsNone(env._rendered_dense_key)
        self.assertIsNone(env._last_dense_render_delivery)

    def test_open_http_request_keepalive_redirects_and_errors(self) -> None:
        # Reset thread-local session so test starts cleanly
        if hasattr(ab._HTTP_THREAD_LOCAL, "session"):
            delattr(ab._HTTP_THREAD_LOCAL, "session")

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                if self.path == "/ok":
                    resp = json.dumps({"echo": body.decode("utf-8")}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                elif self.path == "/redir-same":
                    self.send_response(307)
                    self.send_header("Location", "/ok")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif self.path == "/redir-cross":
                    self.send_response(307)
                    self.send_header("Location", "http://example.invalid/ok")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    msg = b'{"error":"missing"}'
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)

            def log_message(self, _fmt: str, *args: object) -> None:
                del args

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/ok",
                data=b'{"x":1}',
                headers={"Content-Type": "application/json"},
            )
            with ab._open_http_request(req, 5.0) as resp:
                data = json.loads(ab._read_http_response(resp, "test").decode("utf-8"))
            self.assertEqual(data, {"echo": '{"x":1}'})

            req_redir = urllib.request.Request(
                f"http://127.0.0.1:{port}/redir-same",
                data=b'{"x":2}',
                headers={"Content-Type": "application/json"},
            )
            with ab._open_http_request(req_redir, 5.0) as resp:
                data2 = json.loads(ab._read_http_response(resp, "test").decode("utf-8"))
            self.assertEqual(data2, {"echo": '{"x":2}'})

            req_cross = urllib.request.Request(
                f"http://127.0.0.1:{port}/redir-cross",
                data=b'{"x":3}',
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(ab.AssistantBackendError):
                ab._open_http_request(req_cross, 5.0)

            req_404 = urllib.request.Request(
                f"http://127.0.0.1:{port}/missing",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                ab._open_http_request(req_404, 5.0)
            self.assertEqual(ctx.exception.code, 404)
            self.assertIn(b"missing", ctx.exception.read())
        finally:
            session = getattr(ab._HTTP_THREAD_LOCAL, "session", None)
            if session is not None:
                session.close()
                delattr(ab._HTTP_THREAD_LOCAL, "session")
            server.shutdown()
            server.server_close()

        # Verify _pil_to_png_bytes passes compress_level=1
        seen: dict[str, object] = {}

        class _FakePIL:
            def save(self, buf: io.BytesIO, **kwargs: object) -> None:
                seen.update(kwargs)
                buf.write(b"\x89PNG\r\n\x1a\n")

        raw_png = ab._pil_to_png_bytes(_FakePIL())
        self.assertTrue(raw_png.startswith(b"\x89PNG"))
        self.assertEqual(seen, {"format": "PNG", "compress_level": 1})

    def test_mode1_walk_chunks_emitted_matches_sim_clock(self) -> None:
        env = _ChunkedMockEnv(chunks_per_walk=3, frames_per_step=12)
        proto = _MockProto(
            max_ticks=8,
            initial_pending_cmds=["[Walk] <counter> (1)"],
        )
        backend = _MockBackend(["$silent$", "$silent$", "$silent$", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=0.5,
            action_chunk_s=1.0,
        )
        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            {"frame": "f0", "frames": ["f0"], "objects": ["counter", "bottle"], "held": [], "at": [], "relations": set(), "score": {"success": False}},
            task_id="",
        )
        counters = eval_counters(proto, backend)
        self.assertEqual(counters["walk_chunks_emitted"], 3)
        self.assertEqual(counters["latency"]["total_walk_chunks"], 3)
        self.assertEqual(
            counters["walk_chunks_emitted"], counters["latency"]["total_walk_chunks"]
        )

    def test_run_arm_matrix_reuses_single_env_with_reset(self) -> None:
        events: list[tuple[str, object]] = []

        class _FakeEnv:
            def __init__(self, scene: str, **kwargs: object) -> None:
                self.scene = scene
                self.seed = kwargs.get("seed", 0)
                self.action_chunk_s = float(kwargs.get("action_chunk_s", 0.0) or 0.0)
                self.render_fps = float(kwargs.get("render_fps", 12.0) or 12.0)
                self.render_tpv = bool(kwargs.get("render_tpv", False))
                self.include_tpv = bool(kwargs.get("include_tpv", False))
                self.ctx = {"render_episode_valid": True}
                self.scene_obj = types.SimpleNamespace(
                    behavior_task={"task": "demo", "container": "bin"}
                )
                events.append(("init", (scene, self.include_tpv, self.render_tpv)))

            def open(self) -> dict:
                events.append(("open", (self.scene, self.action_chunk_s, self.render_tpv)))
                return {"frame": "f0", "score": {"success": False}}

            def switch_scene(self, scene: str, seed: int, **kwargs: object) -> dict:
                del seed, kwargs
                self.scene = scene
                events.append(
                    ("switch_scene", (scene, self.action_chunk_s, self.render_tpv))
                )
                return {"frame": "f0", "score": {"success": False}}

            def reset(self) -> dict:
                events.append(("reset", (self.scene, self.action_chunk_s, self.render_tpv)))
                return {"frame": "f0", "score": {"success": False}}

            def finalize_render_parity_trace(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "matrix_out"
            spec = {
                "output_root": str(out_root),
                "task_ids": ["WATCH-103004", "WATCH-106002"],
                "common_argv": [
                    "--assistant",
                    "oracle-verbal",
                    "--active-gpu",
                    "0",
                    "--seed",
                    "0",
                ],
                "arms": [
                    {
                        "name": "01_vanilla",
                        "extra_argv": ["--latency-mode", "off", "--tts-mode", "off"],
                    },
                    {
                        "name": "02_chunked",
                        "extra_argv": [
                            "--latency-mode",
                            "fixed",
                            "--fixed-latency-s",
                            "0.5",
                            "--action-chunk-s",
                            "1.0",
                            "--human-persona",
                            "speed_demon",
                        ],
                    },
                    {
                        "name": "03_mode2",
                        "extra_argv": [
                            "--role-mode",
                            "embodied_assistant",
                            "--supervisor-view",
                            "tpv",
                            "--action-chunk-s",
                            "1.0",
                        ],
                    },
                ],
            }

            def _fake_run_one_task(
                args, frozen, proto, assistant, env, out_dir, *, preloaded_observation=None
            ):
                del proto, assistant
                self.assertIsNotNone(preloaded_observation)
                tid = str(frozen.pack["task_id"])
                tag = f"{args.tag_prefix}_{tid}_{args.assistant}_s{args.seed}"
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                is_mode2 = getattr(args, "role_mode", "wearable_assistant") == "embodied_assistant"
                record = {
                    "task_id": tid,
                    "arm": args.assistant,
                    "eval_valid": True,
                    "benchmark_usable": True,
                    "task_goal": {"met": True, "progress": 1.0, "n": 1},
                    "native_taskpack_outcome": {"strict_success": True},
                    "counters": {
                        "eval_valid": True,
                        "latency": {"sim_time_s": 12.5, "total_walk_chunks": 2},
                        "walk_chunks_emitted": 2,
                        "persona": {"name": getattr(args, "human_persona", "") or "baseline"},
                        **(
                            {
                                "role_mode": "embodied_assistant",
                                "supervisor_interrupts": 1,
                            }
                            if is_mode2
                            else {}
                        ),
                    },
                }
                (Path(out_dir) / f"{tag}_taskpack_eval.json").write_text(
                    json.dumps(record), encoding="utf-8"
                )
                return env, record

            def _fake_open_scene(env, scene, args, frozen):
                del frozen
                if env is None:
                    e = _FakeEnv(
                        scene,
                        seed=int(args.seed),
                        action_chunk_s=float(args.action_chunk_s),
                        render_fps=float(args.render_fps),
                        render_tpv=(
                            args.role_mode == "embodied_assistant"
                            and args.supervisor_view in {"tpv", "both"}
                        ),
                        include_tpv=bool(getattr(args, "_include_tpv", False)),
                    )
                    return e, e.open()
                return env, env.switch_scene(scene, int(args.seed))

            with patch.object(rt, "_open_taskpack_scene", side_effect=_fake_open_scene), patch.object(
                rt, "_run_one_task", side_effect=_fake_run_one_task
            ), patch.object(
                rt, "_make_assistant", return_value=types.SimpleNamespace(close=lambda: None)
            ):
                rc = ram.run_matrix(spec, hard_exit=False, dry_run=False)

            self.assertEqual(rc, 0)
            kinds = [k for k, _ in events]
            self.assertEqual(kinds.count("init"), 1)
            self.assertEqual(kinds.count("open"), 1)
            self.assertEqual(kinds.count("switch_scene"), 1)
            self.assertEqual(kinds.count("reset"), 4)
            # Arm 0 is Mode 1 (render_tpv=False), but arm 2 needs TPV -> include_tpv=True
            init_payload = [p for k, p in events if k == "init"][0]
            self.assertEqual(init_payload, ("spec:WATCH-103004", True, False))
            # Check mutable knobs synced per arm before reset()
            resets = [p for k, p in events if k == "reset"]
            self.assertEqual(
                resets,
                [
                    ("spec:WATCH-103004", 1.0, False),
                    ("spec:WATCH-103004", 1.0, True),
                    ("spec:WATCH-106002", 1.0, False),
                    ("spec:WATCH-106002", 1.0, True),
                ],
            )
            # Check summarize_ablation.py parses all 3 arms cleanly
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_REPO_ROOT / "scripts" / "summarize_ablation.py"),
                    str(out_root),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("01_vanilla", proc.stdout)
            self.assertIn("02_chunked", proc.stdout)
            self.assertIn("03_mode2", proc.stdout)
            self.assertIn("Role", proc.stdout)

    def test_run_arm_matrix_invokes_build_videos_when_enabled(self) -> None:
        from benchmark.evaluation import run_arm_matrix as ram
        from benchmark.evaluation import run_taskpack as rt

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "matrix"
            spec = {
                "output_root": str(out_root),
                "task_ids": ["WATCH-103004"],
                "video_mode": "all",
                "common_argv": [
                    "--assistant",
                    "oracle-verbal",
                    "--active-gpu",
                    "0",
                    "--seed",
                    "0",
                ],
                "arms": [{"name": "01_a", "extra_argv": ["--tag-prefix", "A"]}],
            }
            frozen = types.SimpleNamespace(pack={"task_id": "WATCH-103004"})
            fake_env = types.SimpleNamespace(
                has_active_walk=False, action_chunk_s=0.0, render_tpv=False
            )
            fake_record = {
                "task_id": "WATCH-103004",
                "eval_valid": True,
                "benchmark_usable": True,
                "task_goal": {"met": True, "progress": 1.0, "n": 1},
                "native_taskpack_outcome": {"strict_success": True},
                "counters": {"eval_valid": True},
            }
            vid_calls: list[tuple[int, str, str, str]] = []

            with patch.object(
                rt, "load_frozen_tasks", return_value=[frozen]
            ), patch.object(
                rt, "_open_taskpack_scene", return_value=(fake_env, {"t": 0})
            ), patch.object(
                rt, "_run_one_task", return_value=(fake_env, fake_record)
            ), patch.object(
                rt, "_finish_process", side_effect=lambda _e, rc, _h: rc
            ), patch.object(
                rt, "_make_assistant", return_value=types.SimpleNamespace(close=lambda: None)
            ), patch(
                "benchmark.runner.video.build_videos",
                side_effect=lambda recs, out_d, cfg: (
                    vid_calls.append(
                        (
                            len(recs),
                            str(out_d),
                            cfg.mode,
                            str(recs[0].get("artifact_dir") or ""),
                        )
                    )
                    or [{"status": "CREATED"}]
                ),
            ):
                rc = ram.run_matrix(spec, hard_exit=False, dry_run=False)

            self.assertEqual(rc, 0)
            self.assertEqual(
                vid_calls,
                [
                    (
                        1,
                        str(out_root / "01_a" / "videos"),
                        "all",
                        str(out_root / "01_a" / "workers" / "gpu_0_0"),
                    )
                ],
            )

    def test_sync_env_arm_knobs_and_orchestrator_mode1_passthrough(self) -> None:
        from benchmark.evaluation import run_arm_matrix as ram
        from benchmark.evaluation import run_taskpack as rt
        from benchmark.runner import cli as runner_cli
        from benchmark.runner import config as runner_config
        from benchmark.runner import orchestrator as runner_orch

        env = types.SimpleNamespace(action_chunk_s=0.0, render_fps=12.0, render_tpv=False, n_seg_frames=1)
        args = types.SimpleNamespace(action_chunk_s=1.0, render_fps=24.0, role_mode="wearable_assistant", per_interval=4)
        ram._sync_env_arm_knobs(env, args)
        self.assertEqual(env.n_seg_frames, 4)
        self.assertEqual(env.render_fps, 24.0)

        # persona_audit must demote FIND guard too
        pa_args = rt._parse_args(
            [
                "--task-id",
                "FIND-101",
                "--assistant",
                "oracle-verbal",
                "--human-policy-mode",
                "persona_audit",
            ]
        )
        self.assertEqual(pa_args.find_human_control, "prompt-only")

        # orchestrator must forward --render-fps and --barge-in even when latency_mode == "off"
        parser = runner_cli.build_parser()
        ns = parser.parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant-control",
                "oracle-verbal",
                "--latency-mode",
                "off",
                "--action-chunk-s",
                "1.0",
                "--render-fps",
                "24",
                "--barge-in",
                "--output-dir",
                "/tmp/iw_orch_pass",
            ]
        )
        cfg = runner_config.resolve_config(ns, {}, "orch_pass")
        cmd = runner_orch._worker_command(
            release_root=Path("/tmp/release"),
            config=cfg,
            task_manifest=Path("/tmp/manifest.json"),
            batch_manifest=Path("/tmp/batch.json"),
            output_dir=Path("/tmp/out"),
            results_path=Path("/tmp/res.json"),
            worker_index=0,
            gpu="0",
        )
        self.assertIn("--render-fps=24.0", cmd)
        self.assertIn("--barge-in", cmd)


if __name__ == "__main__":
    unittest.main()

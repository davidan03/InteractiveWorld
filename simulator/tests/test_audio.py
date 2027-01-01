# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit and integration tests for the Step 2a audio & speech modality layer."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
_INTERACTION_DIR = str(Path(__file__).resolve().parents[1] / "interaction")
for _p in (_REPO_ROOT, _INTERACTION_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from simulator.interaction.assistant_backend import (
    _gemini_parts,
    _openai_content,
    _split_messages,
    _wire_messages,
)
from simulator.interaction.audio import (
    _read_wav_pcm,
    AudioChannel,
    AudioConfig,
    AudioTokenizerAdapter,
    AudioUtterance,
    EstimatedTTSAdapter,
)
from simulator.interaction.episode_loop import eval_counters, run_episode
from simulator.interaction.latency import LatencyConfig, SimulationClock
from simulator.tests.test_latency import (
    _DummyLogger,
    _make_args,
    _MockBackend,
    _MockEnv,
    _MockProto,
)


class _StubTokenizer(AudioTokenizerAdapter):
    def encode(self, utterance: AudioUtterance) -> AudioUtterance:
        utterance.audio_tokens = [[10, 20, 30, 40], [1, 2, 3, 4]]
        return utterance


class AudioUnitTest(unittest.TestCase):
    def test_config_validation(self) -> None:
        cfg = AudioConfig(tts_mode="estimated", tokenizer_mode="passthrough")
        self.assertTrue(cfg.enabled)
        with self.assertRaises(ValueError):
            AudioConfig(tts_mode="invalid")
        with self.assertRaises(ValueError):
            AudioConfig(tokenizer_mode="invalid")
        with self.assertRaises(ValueError):
            AudioConfig(words_per_second=0.0)

    def test_estimated_tts_duration_and_wav_roundtrip(self) -> None:
        cfg = AudioConfig(
            tts_mode="estimated",
            sample_rate=16000,
            words_per_second=2.5,
            base_overhead_s=0.15,
        )
        tts = EstimatedTTSAdapter(cfg)
        utt = tts.synthesize("Grab the blue bottle on the counter now please thanks")
        # 10 words / 2.5 wps + 0.15s = 4.15s
        self.assertAlmostEqual(utt.duration_s, 4.15, places=3)
        self.assertEqual(utt.n_samples, int(round(4.15 * 16000)))

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = utt.write_wav(Path(tmpdir) / "test.wav")
            pcm, sr, dur = _read_wav_pcm(Path(wav_path))
            self.assertEqual(sr, 16000)
            self.assertEqual(len(pcm), len(utt.pcm_bytes))
            self.assertAlmostEqual(dur, 4.15, places=2)

    def test_slice_by_fraction_for_barge_in(self) -> None:
        cfg = AudioConfig(tts_mode="estimated", words_per_second=2.0, base_overhead_s=0.0)
        utt = EstimatedTTSAdapter(cfg).synthesize("one two three four five six")
        utt.audio_tokens = [[1, 2, 3, 4, 5, 6]]

        half = utt.slice_by_fraction(0.5)
        self.assertEqual(half.text, "one two three")
        self.assertAlmostEqual(half.duration_s, 1.5, places=3)
        self.assertEqual(half.n_samples, utt.n_samples // 2)
        self.assertEqual(half.audio_tokens, [[1, 2, 3]])
        self.assertEqual(half.metadata["original_text"], "one two three four five six")

        zero = utt.slice_by_fraction(0.0)
        self.assertEqual(zero.text, "")
        self.assertEqual(zero.n_samples, 0)

    def test_audio_channel_with_custom_tokenizer_and_wav_saving(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AudioConfig(
                tts_mode="estimated",
                tokenizer_mode="passthrough",
                human_tts=True,
                save_audio_dir=tmpdir,
            )
            channel = AudioChannel(cfg, tokenizer=_StubTokenizer(cfg))
            a_utt = channel.process_utterance("Stop right there!", speaker="assistant", tick=2)
            h_utt = channel.process_utterance("Okay I stopped.", speaker="human", tick=3)
            self.assertIsNotNone(a_utt)
            self.assertIsNotNone(h_utt)
            assert a_utt is not None
            self.assertEqual(a_utt.n_tokens, 8)
            self.assertTrue(Path(a_utt.wav_path).is_file())
            summary = channel.summary()
            self.assertEqual(summary["assistant_utterances"], 1)
            self.assertEqual(summary["human_utterances"], 1)
            self.assertGreater(summary["total_assistant_speech_s"], 1.0)

    def test_native_audio_wire_serialization_openai_and_gemini(self) -> None:
        cfg = AudioConfig(tts_mode="estimated", words_per_second=2.5, base_overhead_s=0.1)
        utt = EstimatedTTSAdapter(cfg).synthesize("Grab the cup")
        b64 = utt.to_wav_b64()
        self.assertTrue(len(b64) > 20)

        sys_p, imgs, text, audios = _split_messages(
            [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Latest segment."},
                        {"type": "audio_wav_b64", "data": b64},
                    ],
                },
            ]
        )
        self.assertEqual(sys_p, "sys")
        self.assertEqual(imgs, [])
        self.assertEqual(text, "Latest segment.")
        self.assertEqual(audios, [b64])

        rows = _wire_messages(
            {"messages": [{"role": "user", "text": text, "audio_wav_b64": audios}]}
        )
        oa = _openai_content(rows[0])
        self.assertIsInstance(oa, list)
        self.assertEqual(oa[1]["type"], "input_audio")
        self.assertEqual(oa[1]["input_audio"]["format"], "wav")
        self.assertEqual(oa[1]["input_audio"]["data"], b64)

        gm = _gemini_parts(rows[0])
        self.assertEqual(gm[1]["inline_data"]["mime_type"], "audio/wav")
        self.assertEqual(gm[1]["inline_data"]["data"], b64)


class AudioLatencyIntegrationTest(unittest.TestCase):
    def test_verbose_tts_speech_duration_compounds_with_latency_clock(self) -> None:
        # fixed_latency_s = 1.0s + 10 words / 2.5 wps + 0.15s = 5.15s total delay!
        # Human has 3 queued actions (24 frames = 2.0s each -> 2s, 4s, 6s).
        # All 3 queued actions execute before the verbose assistant finishes speaking!
        with tempfile.TemporaryDirectory() as tmpdir:
            env = _MockEnv(frames_per_step=24)
            proto = _MockProto(
                max_ticks=10,
                initial_pending_cmds=[
                    "[Walk] <counter> (1)",
                    "[Grab] <wrong_bottle> (1)",
                    "[Pour] <sink> (1) <wrong_bottle> (1)",
                ],
                human_responses=["[Drop]"],
            )
            backend = _MockBackend(
                [
                    "$error$Please stop right now because you grabbed the wrong bottle!",
                    "$done$",
                ]
            )
            dlog = _DummyLogger()
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=1.0,
                render_fps=12.0,
                tts_mode="estimated",
                audio_tokenizer_mode="passthrough",
                tts_words_per_second=2.5,
                tts_base_overhead_s=0.15,
                save_audio_dir=tmpdir,
            )

            run_episode(
                env,
                proto,
                backend,
                dlog,
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )

            self.assertEqual(
                env.executed[:3],
                [
                    "[Walk] <counter> (1)",
                    "[Grab] <wrong_bottle> (1)",
                    "[Pour] <sink> (1) <wrong_bottle> (1)",
                ],
            )
            first_delivery = proto._sim_clock.deliveries[0]
            self.assertAlmostEqual(first_delivery["inference_latency_s"], 1.0, places=2)
            self.assertAlmostEqual(first_delivery["speech_duration_s"], 4.15, places=2)
            self.assertEqual(first_delivery["actions_elapsed_while_inflight"], 3)
            self.assertAlmostEqual(first_delivery["delivered_at_s"], 6.0, places=2)

            counters = eval_counters(proto, backend)
            self.assertIn("audio", counters)
            self.assertEqual(counters["audio"]["assistant_utterances"], 1)
            self.assertAlmostEqual(
                counters["audio"]["total_assistant_speech_s"], 4.15, places=2
            )
            wav_files = list(Path(tmpdir).glob("*.wav"))
            self.assertEqual(len(wav_files), 1)

    def test_barge_in_thinking_and_speaking_phases(self) -> None:
        cfg = LatencyConfig(
            mode="fixed", fixed_delay_s=2.0, render_fps=12.0, barge_in=True
        )
        audio_cfg = AudioConfig(
            tts_mode="estimated", words_per_second=2.0, base_overhead_s=0.0
        )
        tts = EstimatedTTSAdapter(audio_cfg)

        # Case 1: Barge-in during thinking phase (sim_time=1.0 < inference=2.0)
        clock = SimulationClock(cfg)
        utt = tts.synthesize("one two three four five six")  # 3.0s speech
        clock.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": utt.text, "done": False},
            measured_gen_s=0.1,
            speech_duration_s=utt.duration_s,
            audio_utterance=utt,
        )
        clock.advance_for_action(12, command="[Walk] <sink> (1)")  # +1.0s -> t=1.0
        rec = clock.interrupt_in_flight(1, human_say="Hold on!")
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["phase"], "thinking")
        self.assertEqual(rec["played_fraction"], 0.0)
        self.assertEqual(rec["played_prefix"], "")
        self.assertEqual(rec["cut_off_remainder"], "one two three four five six")
        self.assertFalse(clock.has_in_flight)

        # Case 2: Barge-in halfway through speaking (inference=2.0, speech=3.0 -> t=3.5 => 50%)
        clock2 = SimulationClock(cfg)
        utt2 = tts.synthesize("one two three four five six")
        clock2.schedule_response(
            tick=0,
            a_out={"mode": "interrupt", "say": utt2.text, "done": False},
            measured_gen_s=0.1,
            speech_duration_s=utt2.duration_s,
            audio_utterance=utt2,
        )
        clock2.advance_for_action(42, command="[Walk] <counter> (1)")  # +3.5s -> t=3.5
        rec2 = clock2.interrupt_in_flight(1, human_say="Wait I already have it!")
        self.assertIsNotNone(rec2)
        assert rec2 is not None
        self.assertEqual(rec2["phase"], "speaking")
        self.assertAlmostEqual(rec2["played_fraction"], 0.5, places=3)
        self.assertEqual(rec2["played_prefix"], "one two three")
        self.assertEqual(rec2["cut_off_remainder"], "four five six")
        self.assertEqual(rec2["truncated_audio"].text, "one two three")
        self.assertEqual(clock2.summary()["barge_in_count"], 1)

    def test_episode_loop_mid_playback_barge_in_reprompts_assistant(self) -> None:
        # Assistant inference=1.0s + 8 words / 2.0 wps = 4.0s speech -> delivers at t=5.0s.
        # Human executes 1 queued action of 36 frames = 3.0s (50% through speech playback!)
        # and speaks mid-playback -> barge-in triggers, cuts off TTS at 50%, and immediately
        # re-queries the assistant with the played prefix + human interruption.
        class _RecordingBackend(_MockBackend):
            def __init__(self, responses: list[str]) -> None:
                super().__init__(responses)
                self.seen_prompts: list[str] = []

            def generate(self, msgs: list[dict]) -> str:
                self.seen_prompts.append(msgs[0]["content"])
                return super().generate(msgs)

        class _BargeInProto(_MockProto):
            def __init__(self, **kwargs) -> None:
                super().__init__(**kwargs)
                self.seen_partial_speech: list[str] = []

            def _human_command(self, obs: dict, assistant_say: str, frames: list) -> str:
                if assistant_say.startswith("[Assistant is currently speaking"):
                    self.seen_partial_speech.append(assistant_say)
                    self._last_human_say = "Wait, I already have the pan!"
                    return ""
                return super()._human_command(obs, assistant_say, frames)

        env = _MockEnv(frames_per_step=36)  # 3.0s per action at 12 fps
        proto = _BargeInProto(
            max_ticks=8,
            initial_pending_cmds=["[Walk] <stove> (1)"],
            human_responses=["[Put] <pan> (1) <stove> (1)"],
        )
        backend = _RecordingBackend(
            [
                "$interrupt$Walk over to the kitchen cabinet and grab",
                "$interrupt$Put it on the stove!",
                "$done$",
            ]
        )
        dlog = _DummyLogger()
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            render_fps=12.0,
            barge_in=True,
            tts_mode="estimated",
            tts_words_per_second=2.0,
            tts_base_overhead_s=0.0,
        )

        run_episode(
            env,
            proto,
            backend,
            dlog,
            args,
            {"frames": ["init_0"], "held": [], "score": {"success": False}},
        )

        self.assertEqual(proto._sim_clock.summary()["barge_in_count"], 1)
        barge_info = proto._sim_clock.barge_ins[0]
        self.assertEqual(barge_info["phase"], "speaking")
        self.assertAlmostEqual(barge_info["played_fraction"], 0.5, places=2)
        self.assertEqual(barge_info["played_prefix"], "Walk over to the")
        # Second assistant prompt must include the interruption notice + human speech!
        self.assertGreaterEqual(len(backend.seen_prompts), 2)
        self.assertIn(
            '[Interrupted your speech after: "Walk over to the..."]',
            backend.seen_prompts[1],
        )
        self.assertIn("Wait, I already have the pan!", backend.seen_prompts[1])
        self.assertIn("[Put] <pan> (1) <stove> (1)", env.executed)

    def test_agent_protocol_attaches_human_audio_wav_b64(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        proto = object.__new__(IsaacAgentLoop)
        utt = EstimatedTTSAdapter(AudioConfig(tts_mode="estimated")).synthesize(
            "Where is the mug?", speaker="human"
        )
        wav_b64 = utt.to_wav_b64()
        msgs = proto._assistant_messages(
            {"task": "make_coffee", "goal": []},
            first=False,
            frames=[],
            heard=utt.text,
            audio_wav_b64=wav_b64,
        )
        user_content = msgs[0]["content"]
        audio_blocks = [b for b in user_content if b.get("type") == "audio_wav_b64"]
        self.assertEqual(len(audio_blocks), 1)
        self.assertEqual(audio_blocks[0]["data"], wav_b64)

        from simulator.interaction.assistant_backend import _openai_content, _gemini_parts

        oai = _openai_content({"text": "Latest segment.", "images": [], "audio_wav_b64": [wav_b64]})
        self.assertTrue(any(p.get("type") == "input_audio" for p in oai))
        gem = _gemini_parts({"text": "Latest segment.", "images": [], "audio_wav_b64": [wav_b64]})
        self.assertTrue(
            any((p.get("inline_data") or {}).get("mime_type") == "audio/wav" for p in gem)
        )

    def test_interaction_in_flight_idle_and_partial_say_isolation(self) -> None:
        from simulator.interaction.episode_loop import _interaction_human_command
        from simulator.interaction.taskpack_interaction import (
            HumanTurnContext,
            TaskPackInteractionSession,
        )

        # 1. Idle turn while assistant is silently thinking: must NOT invoke Human LLM
        class _IdleInteraction:
            def __init__(self) -> None:
                self.seen_speech: list[str] = []

            def prepare_human_turn(self, speech: str, pending: list) -> HumanTurnContext:
                self.seen_speech.append(speech)
                return HumanTurnContext(
                    source="idle",
                    new_assistant_speech="",
                    active_instruction="",
                    private_plan="",
                    receives_frames=False,
                )

        proto = _MockProto()
        idle_inter = _IdleInteraction()
        cmd, from_q, turn = _interaction_human_command(
            proto,
            idle_inter,
            {"held": []},
            {
                "mode": "silence",
                "say": "",
                "partial_say": "",
                "_in_flight_wait": True,
                "done": False,
            },
            [],
        )
        self.assertIsNone(cmd)
        self.assertFalse(from_q)
        self.assertEqual(turn.source, "idle")
        self.assertEqual(idle_inter.seen_speech, [""])

        # 2. Mid-playback partial_say must NOT pollute prepare_human_turn state
        class _WatchInteraction:
            def __init__(self) -> None:
                self.seen_speech: list[str] = []
                self._watch_assistant_ever_spoken = False
                self.active_instruction = ""

            def prepare_human_turn(self, speech: str, pending: list) -> HumanTurnContext:
                self.seen_speech.append(speech)
                if speech.strip():
                    self._watch_assistant_ever_spoken = True
                    self.active_instruction = speech
                return HumanTurnContext(
                    source="queued",
                    new_assistant_speech="",
                    active_instruction=self.active_instruction,
                    private_plan="",
                    receives_frames=False,
                    preempt_queue=bool(speech.strip() and pending),
                )

            def human_observation(self, obs: dict, turn: HumanTurnContext) -> dict:
                return dict(obs)

        class _QueuedProto(_MockProto):
            def __init__(self, **kwargs) -> None:
                super().__init__(**kwargs)
                self._pending_human_say = ""

            def _apply_interaction_human_policy(self, obs, fam, cmds):
                return list(cmds), ""

        qproto = _QueuedProto(initial_pending_cmds=["[Walk] <table_1> (1)"])
        watch_inter = _WatchInteraction()
        cmd2, from_q2, turn2 = _interaction_human_command(
            qproto,
            watch_inter,
            {"held": []},
            {
                "mode": "silence",
                "say": "",
                "partial_say": '[Assistant is currently speaking — heard so far: "Stop..."]',
                "_in_flight_wait": True,
                "done": False,
            },
            [],
        )
        self.assertEqual(watch_inter.seen_speech, [""])
        self.assertFalse(watch_inter._watch_assistant_ever_spoken)
        self.assertEqual(watch_inter.active_instruction, "")
        self.assertTrue(from_q2)
        self.assertEqual(cmd2, "[Walk] <table_1> (1)")

        # 3. _interaction_human_command attaches _interaction_barge_in_partial_say AFTER
        # interaction.human_observation() returns, even if it drops unknown input keys.
        class _DroppingInteraction:
            def prepare_human_turn(self, speech: str, pending: list) -> HumanTurnContext:
                self.seen_speech = speech
                return HumanTurnContext(
                    source="watch_default",
                    new_assistant_speech="",
                    active_instruction="",
                    private_plan="[Grab] <mug> (1)",
                    receives_frames=False,
                )

            def human_observation(self, obs: dict, turn: HumanTurnContext) -> dict:
                return {"held": list(obs.get("held") or []), "interaction_family": "WATCH"}

        class _CaptureProto(_MockProto):
            def __init__(self, **kwargs) -> None:
                super().__init__(**kwargs)
                self.captured_obs: list[dict] = []
                self.captured_say: list[str] = []
                self._pending_human_say = ""
                self._last_human_say = ""
                self._tk = {"t_human_s": []}

            def _human_command(self, obs: dict, assistant_say: str, frames: list) -> str:
                self.captured_obs.append(dict(obs))
                self.captured_say.append(assistant_say)
                return "[Grab] <mug> (1)"

        cproto = _CaptureProto()
        drop_inter = _DroppingInteraction()
        _interaction_human_command(
            cproto,
            drop_inter,
            {"held": [], "_interaction_barge_in_partial_say": "should_be_dropped"},
            {
                "mode": "silence",
                "say": "",
                "partial_say": '[Assistant is currently speaking — heard so far: "Stop..."]',
                "partial_prefix": "Stop, wrong mug",
                "_in_flight_wait": True,
                "done": False,
            },
            [],
        )
        self.assertEqual(drop_inter.seen_speech, "")
        self.assertEqual(cproto.captured_say, [""])
        self.assertEqual(
            cproto.captured_obs[0].get("_interaction_barge_in_partial_say"),
            "Stop, wrong mug",
        )

    def test_end_to_end_real_http_backend_dlog_and_iocapture(self) -> None:
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from simulator.interaction.assistant_backend import make_backend
        from simulator.interaction.io_capture import IOCapture
        from simulator.physical_world.dialogue_log import DialogueLog

        replies = iter(["$interrupt$Grab the red mug now.", "$done$"])
        seen_bodies: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                seen_bodies.append(json.loads(self.rfile.read(length).decode("utf-8")))
                text = next(replies, "$done$")
                resp = json.dumps(
                    {
                        "id": "cmpl-test",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, fmt: str, *args) -> None:
                return None

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cap = IOCapture(tmp, "e2e_test", {"model": "Qwen/Qwen3.5-9B"})
                dlog = DialogueLog(str(Path(tmp) / "dialogue.jsonl"), task_id="test_task", tag="e2e_test")
                backend = make_backend(
                    "openai-compatible",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="Qwen/Qwen3.5-9B",
                    timeout_s=10.0,
                )
                backend.capture = cap
                env = _MockEnv(frames_per_step=12)
                proto = _MockProto(max_ticks=6, human_responses=["[Grab] <mug> (1)"])
                args = _make_args(
                    latency_mode="measured",
                    latency_scale=1.0,
                    barge_in=True,
                    tts_mode="estimated",
                    tts_words_per_second=2.5,
                    save_audio_dir=str(Path(tmp) / "audio"),
                )
                run_episode(
                    env,
                    proto,
                    backend,
                    dlog,
                    args,
                    {"frames": ["init_0"], "held": [], "score": {"success": False}},
                )
                counters = eval_counters(proto, backend)
                dlog.close(counters=counters, stop_reason=proto._stop_reason)
                cap_summary = cap.close(summary=counters)
                # Ensure all emitted payloads are strictly JSON-serializable
                encoded = json.dumps({"counters": counters, "cap": cap_summary})
                self.assertIn("latency", encoded)
                self.assertIn("audio", encoded)
                self.assertEqual(proto._stop_reason, "assistant_done")
                self.assertEqual(env.executed, ["[Grab] <mug> (1)"])
                self.assertEqual(len(seen_bodies), 2)
                self.assertTrue(list((Path(tmp) / "audio").glob("tick*.wav")))
        finally:
            server.shutdown()
            server.server_close()

    def test_human_prompt_includes_barge_in_cue_only_during_partial_playback(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        proto = object.__new__(IsaacAgentLoop)
        proto._last_cmd_error = ""
        proto._transcript = []
        proto._n = {"ticks": 1, "human_calls": 0}
        proto._error_turn = None
        proto._error_mode = "normal"

        # TaskPack path: _interaction_human_user_text
        base_obs = {
            "task": "make_coffee",
            "interaction_family": "WATCH",
            "interaction_task_context": "Make coffee.",
            "interaction_turn_source": "watch_default",
            "interaction_active_instruction": "",
            "interaction_private_plan": "[Grab] <mug> (1)",
        }
        plain_text = proto._interaction_human_user_text(
            base_obs, "", ["mug_1"], {"mug_1": "mug"}, False, []
        )
        self.assertNotIn("FULL-DUPLEX BARGE-IN", plain_text)
        self.assertIn("NEW ASSISTANT SPEECH: (none)", plain_text)

        barge_obs = {
            **base_obs,
            "_interaction_barge_in_partial_say": "Stop, don't grab the blue",
        }
        barge_text = proto._interaction_human_user_text(
            barge_obs, "", ["mug_1"], {"mug_1": "mug"}, False, []
        )
        self.assertIn("NEW ASSISTANT SPEECH: (none)", barge_text)
        self.assertIn("ASSISTANT CURRENTLY SPEAKING", barge_text)
        self.assertIn("FULL-DUPLEX BARGE-IN", barge_text)
        self.assertIn("Stop, don't grab the blue...", barge_text)

        # Generic non-TaskPack path: _human_prompt
        gen_plain_obs = {"task": "make_coffee"}
        _, gen_plain_text, _ = proto._human_prompt(
            gen_plain_obs, "", ["mug_1"], {"mug_1": "mug"}, False, [], "Place"
        )
        self.assertNotIn("FULL-DUPLEX BARGE-IN", gen_plain_text)
        self.assertIn("The assistant has said nothing since your last action.", gen_plain_text)

        gen_barge_obs = {
            "task": "make_coffee",
            "_interaction_barge_in_partial_say": "Stop, don't grab the blue",
        }
        _, gen_barge_text, _ = proto._human_prompt(
            gen_barge_obs, "", ["mug_1"], {"mug_1": "mug"}, False, [], "Place"
        )
        self.assertIn("The assistant has said nothing since your last action.", gen_barge_text)
        self.assertIn("ASSISTANT CURRENTLY SPEAKING", gen_barge_text)
        self.assertIn("FULL-DUPLEX BARGE-IN", gen_barge_text)
        self.assertIn("Stop, don't grab the blue...", gen_barge_text)

    def test_human_tts_passes_audio_wav_b64_and_applies_symmetric_asr(self) -> None:
        from simulator.interaction import audio as audio_mod

        class _FakeASRTokenizer(audio_mod.AudioTokenizerAdapter):
            def encode(self, utterance: AudioUtterance) -> AudioUtterance:
                utterance.asr_text = f"ASR:{utterance.text}"
                return utterance

        class _CaptureAudioProto(_MockProto):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.seen_audio_b64: list[str] = []
                self.seen_heard: list[str] = []

            def _assistant_messages(
                self,
                view: dict,
                *,
                first: bool,
                frames: list,
                heard: str,
                audio_wav_b64: str = "",
            ) -> list[dict]:
                self.seen_audio_b64.append(audio_wav_b64)
                self.seen_heard.append(heard)
                return [
                    {
                        "role": "user",
                        "content": f"heard={heard}, frames={len(frames)}, wav={bool(audio_wav_b64)}",
                    }
                ]

            def _human_command(self, obs: dict, assistant_say: str, frames: list) -> str:
                if assistant_say and not self._human_responses:
                    return ""
                if assistant_say:
                    self._last_human_say = "Grabbing the mug now."
                    return self._human_responses.pop(0)
                return ""

        env = _MockEnv(frames_per_step=12)
        proto = _CaptureAudioProto(max_ticks=4, human_responses=["[Grab] <mug> (1)"])
        backend = _MockBackend(["$interrupt$Grab the mug.", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(
            latency_mode="off",
            tts_mode="estimated",
            audio_tokenizer_mode="passthrough",
            human_tts=True,
        )
        orig_builder = audio_mod.build_audio_tokenizer
        audio_mod.build_audio_tokenizer = lambda cfg: _FakeASRTokenizer(cfg)
        try:
            run_episode(
                env,
                proto,
                backend,
                dlog,
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
        finally:
            audio_mod.build_audio_tokenizer = orig_builder

        self.assertEqual(proto._stop_reason, "assistant_done")
        # Tick 1 should carry non-empty WAV from human's tick-0 speech + ASR text
        self.assertGreaterEqual(len(proto.seen_audio_b64), 2)
        self.assertTrue(proto.seen_audio_b64[1])
        self.assertEqual(proto.seen_heard[1], "ASR:Grabbing the mug now.")
        human_utts = [
            ev[1]["text"]
            for ev in dlog.events
            if ev[0] == "utterance" and ev[1].get("speaker") == "human"
        ]
        self.assertEqual(human_utts, ["ASR:Grabbing the mug now."])

    def test_deferred_released_human_speech_runs_tts_and_asr(self) -> None:
        import types

        from simulator.interaction import audio as audio_mod

        class _FakeASRTokenizer(audio_mod.AudioTokenizerAdapter):
            def encode(self, utterance: AudioUtterance) -> AudioUtterance:
                utterance.asr_text = f"ASR:{utterance.text}"
                return utterance

        class _DeferredSaySession:
            answer_key = ()

            def __init__(self) -> None:
                self.step_human_says: list[str] = []
                self._done = False
                self.spec = types.SimpleNamespace(family="GUIDE")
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

            def score_baseline_ready(self) -> bool:
                return False

            def note_opening_history(self, obs: dict) -> None:
                return None

            def progress_line(self) -> str:
                return ""

            def first_handoff_say(self) -> str:
                return ""

            def assistant_observation(self, obs: dict, *, first: bool) -> dict:
                return obs

            def assistant_state(self, obs: dict) -> dict:
                return {"goal_success": self._done, "waiting_for_assistant": not self._done}

            def note_assistant_turn(self, **kwargs) -> None:
                return None

            def prepare_human_turn(self, assistant_say: str, pending_commands) -> object:
                return types.SimpleNamespace(
                    source="assistant_new" if assistant_say else "idle",
                    preempt_queue=False,
                    new_assistant_speech=assistant_say,
                    receives_frames=False,
                    expected_watch_command="",
                    planned_speech="",
                )

            def human_observation(self, obs: dict, turn) -> dict:
                return obs

            def scripted_oracle_chunk(self):
                return ("[Grab] <mug> (1)",), "All done here."

            def qualify_human_command(self, cmd: str):
                return cmd, None

            def note_step(self, turn, cmd: str, *, succeeded: bool, human_say: str = "", **kwargs) -> None:
                self.step_human_says.append(human_say)
                self._done = True

            def note_model_idle(self, turn, human_say: str) -> None:
                return None

        class _CaptureAudioProto(_MockProto):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._interaction_human_policy = "scripted"
                self._pending_human_say = ""
                self._scripted_human_started = False
                self.seen_audio_b64: list[str] = []

            def _assistant_messages(
                self,
                view: dict,
                *,
                first: bool,
                frames: list,
                heard: str,
                audio_wav_b64: str = "",
            ) -> list[dict]:
                self.seen_audio_b64.append(audio_wav_b64)
                return [{"role": "user", "content": f"heard={heard}"}]

        class _CaptureEnv(_MockEnv):
            def __init__(self) -> None:
                super().__init__(frames_per_step=12)
                self._counters = {"motion_frames_last": 12}

            def capture_score_baseline(self) -> None:
                return None

        env = _CaptureEnv()
        session = _DeferredSaySession()
        proto = _CaptureAudioProto(max_ticks=4)
        backend = _MockBackend(["$interrupt$Grab the mug.", "$done$"])
        dlog = _DummyLogger()
        args = _make_args(
            latency_mode="off",
            tts_mode="estimated",
            audio_tokenizer_mode="passthrough",
            human_tts=True,
        )
        orig_builder = audio_mod.build_audio_tokenizer
        audio_mod.build_audio_tokenizer = lambda cfg: _FakeASRTokenizer(cfg)
        try:
            run_episode(
                env,
                proto,
                backend,
                dlog,
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
                interaction=session,
            )
        finally:
            audio_mod.build_audio_tokenizer = orig_builder

        self.assertEqual(proto._stop_reason, "assistant_done")
        self.assertEqual(session.step_human_says, ["ASR:All done here."])
        self.assertTrue(proto.seen_audio_b64[1])
        self.assertEqual(proto._assistant_turn_trace[-1]["heard"], "ASR:All done here.")

    def test_audio_channel_namespaces_task_id_and_avoids_same_tick_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AudioConfig(
                tts_mode="estimated",
                tokenizer_mode="passthrough",
                human_tts=True,
                save_audio_dir=tmp,
            )
            ch_a = AudioChannel(cfg, task_id="WATCH-103004")
            ch_b = AudioChannel(cfg, task_id="WATCH-106002")
            u1 = ch_a.process_utterance("First line.", speaker="assistant", tick=1)
            u2 = ch_a.process_utterance("Second line.", speaker="assistant", tick=1)
            u3 = ch_b.process_utterance("Other task.", speaker="assistant", tick=1)
            self.assertIsNotNone(u1)
            self.assertIsNotNone(u2)
            self.assertIsNotNone(u3)
            # Estimated TTS emits empty pcm_bytes; verify with real PCM via stub TTS
            class _PcmTTS:
                def synthesize(self, text: str, *, speaker: str):
                    return AudioUtterance(
                        text=text,
                        speaker=speaker,
                        pcm_bytes=b"\x00\x00" * 160,
                        sample_rate=16000,
                        duration_s=0.01,
                    )
            ch_pcm_a = AudioChannel(cfg, tts=_PcmTTS(), task_id="WATCH-103004")
            ch_pcm_b = AudioChannel(cfg, tts=_PcmTTS(), task_id="WATCH-106002")
            ch_pcm_a.process_utterance("One.", speaker="assistant", tick=3)
            ch_pcm_a.process_utterance("Two.", speaker="assistant", tick=3)
            ch_pcm_b.process_utterance("Three.", speaker="assistant", tick=3)
            p1 = Path(tmp) / "WATCH-103004" / "tick0003_assistant.wav"
            p2 = Path(tmp) / "WATCH-103004" / "tick0003_assistant_2.wav"
            p3 = Path(tmp) / "WATCH-106002" / "tick0003_assistant.wav"
            self.assertTrue(p1.is_file())
            self.assertTrue(p2.is_file())
            self.assertTrue(p3.is_file())
            self.assertEqual(ch_pcm_a.records[1]["wav_path"], str(p2))

            from scripts import mux_episode_av
            import json

            clips = mux_episode_av.collect_timed_clips(Path(tmp) / "WATCH-103004")
            self.assertEqual(len(clips), 4)
            self.assertEqual(
                sorted(p.name for _, p in clips),
                [
                    "tick0001_assistant.wav",
                    "tick0001_assistant_2.wav",
                    "tick0003_assistant.wav",
                    "tick0003_assistant_2.wav",
                ],
            )
            videos = Path(tmp) / "videos"
            audio = Path(tmp) / "audio" / "WATCH-103004"
            videos.mkdir(parents=True)
            audio.mkdir(parents=True)
            (videos / "WATCH-103004.mp4").write_bytes(b"")
            (audio / "tick0003_assistant.wav").write_bytes(b"")
            eval_p = Path(tmp) / "WATCH-103004_taskpack_eval.json"
            eval_p.write_text(json.dumps({"counters": {"latency_deliveries": []}}))
            self.assertEqual(
                mux_episode_av.main(["--arm-dir", tmp, "--dry-run"]), 0
            )

    def test_audio_wire_key_roundtrip_and_audit_redaction(self) -> None:
        from simulator.interaction.assistant_backend import _split_messages
        from simulator.interaction.episode_loop import _prompt_for_audit

        proto = _MockProto(max_ticks=2)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "audio_wav_b64", "data": "QUJDRA=="},
                    {"type": "text", "text": "Latest segment."},
                ],
            }
        ]
        # Verify real AgentProtocol._assistant_messages emits "data" key
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        fake_proto = object.__new__(IsaacAgentLoop)
        fake_proto._humanize_task = lambda t: str(t)
        fake_proto._frame_image = lambda f: f
        fake_proto._interaction_family = ""
        fake_proto._human_persona = None
        fake_proto.max_ticks = 2
        real_msgs = fake_proto._assistant_messages(
            {"task": "demo"},
            first=False,
            frames=[],
            heard="hi",
            audio_wav_b64="QUJDRA==",
        )
        _, _, _, audios = _split_messages(real_msgs)
        self.assertEqual(audios, ["QUJDRA=="])
        audited = _prompt_for_audit(real_msgs)
        audio_parts = [
            p
            for m in audited
            for p in (m.get("content") or [])
            if isinstance(p, dict) and p.get("type") == "audio_wav_b64"
        ]
        self.assertEqual(audio_parts, [{"type": "audio_wav_b64", "b64_len": 8}])
        del proto, msgs

    def test_barge_in_evaluated_at_speech_onset_before_advancing_clock(self) -> None:
        from simulator.interaction.audio import AudioUtterance

        class _SlowHumanTTS:
            def synthesize(self, text: str, *, speaker: str):
                if speaker == "assistant":
                    return AudioUtterance(
                        speaker="assistant",
                        text=text,
                        sample_rate=16000,
                        duration_s=4.0,
                        pcm_bytes=b"\x00\x00" * 160,
                    )
                return AudioUtterance(
                    speaker="human",
                    text=text,
                    sample_rate=16000,
                    duration_s=2.5,
                    pcm_bytes=b"\x00\x00" * 160,
                )

        class _OnsetProto(_MockProto):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._tick_idx = 0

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

            def _human_command(self, *args, **kwargs):
                i = self._tick_idx
                self._tick_idx += 1
                self._last_human_scripted = False
                if i == 0:
                    # Advance sim_time_s by 3.0s into the assistant's speaking phase
                    # (speech starts at t=1.0s, ends at t=5.0s -> played_fraction=0.5).
                    self._last_human_say = ""
                    return "[Wait]"
                if i == 1:
                    # At t=3.0s (< 5.0s), human starts a 2.5s utterance (ends at 5.5s >= 5.0s).
                    # Barge-in MUST be evaluated at speech onset (t=3.0s), not after 5.5s!
                    self._last_human_say = "Hold on, wait!"
                    return None
                self._last_human_say = ""
                return None

        env = _MockEnv(frames_per_step=36)
        proto = _OnsetProto(max_ticks=5)
        # Tick 0: assistant starts 1s think + 4s TTS -> deliver_at_s=5.0; human [Wait] advances to t=3.0s.
        # Tick 1: sim_time_s=3.0 < 5.0 (speaking); human speaks 2.5s (3.0+2.5=5.5 >= 5.0) -> onset barge-in MUST fire!
        backend = _MockBackend(["$interrupt$Long advice one two three four five six.", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            tts_mode="estimated",
            human_tts=True,
            barge_in=True,
            render_fps=12.0,
        )
        from simulator.interaction import audio as audio_mod

        orig_tts = audio_mod.build_tts_adapter
        audio_mod.build_tts_adapter = lambda cfg: _SlowHumanTTS()
        try:
            run_episode(
                env,
                proto,
                backend,
                _DummyLogger(),
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
        finally:
            audio_mod.build_tts_adapter = orig_tts

        lat = proto._sim_clock.summary()
        self.assertEqual(lat["barge_in_count"], 1)
        self.assertLess(lat["mean_barge_in_played_fraction"], 1.0)
        self.assertGreaterEqual(lat["total_human_speech_time_s"], 2.5)

    def test_deferred_speech_barges_in_and_preserves_raw_say_for_interaction(self) -> None:
        import types
        from simulator.interaction.audio import AudioUtterance

        class _FixedTTS:
            def synthesize(self, text: str, *, speaker: str):
                return AudioUtterance(
                    speaker=speaker,
                    text=text,
                    sample_rate=16000,
                    duration_s=3.0 if speaker == "assistant" else 2.5,
                    pcm_bytes=b"\x00\x00" * 160,
                )

        class _DeferredBargeSession:
            answer_key: list = []

            def __init__(self) -> None:
                self.step_human_says: list[str] = []
                self._done = False
                self.spec = types.SimpleNamespace(family="GUIDE")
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

            def score_baseline_ready(self) -> bool:
                return False

            def note_opening_history(self, obs: dict) -> None:
                return None

            def progress_line(self) -> str:
                return ""

            def first_handoff_say(self) -> str:
                return ""

            def assistant_observation(self, obs: dict, *, first: bool) -> dict:
                return obs

            def assistant_state(self, obs: dict) -> dict:
                return {"goal_success": self._done, "waiting_for_assistant": not self._done}

            def note_assistant_turn(self, **kwargs) -> None:
                return None

            def prepare_human_turn(self, assistant_say: str, pending_commands) -> object:
                if pending_commands:
                    source = "queued"
                elif assistant_say:
                    source = "assistant_new"
                else:
                    source = "idle"
                return types.SimpleNamespace(
                    source=source,
                    preempt_queue=False,
                    new_assistant_speech=assistant_say,
                    receives_frames=False,
                    expected_watch_command="",
                    planned_speech="",
                )

            def human_observation(self, obs: dict, turn) -> dict:
                return obs

            def scripted_oracle_chunk(self):
                if not self._done:
                    return ("[Grab] <mug> (1)",), "Finished step."
                return (), ""

            def qualify_human_command(self, cmd: str):
                return cmd, None

            def note_step(self, turn, cmd: str, *, succeeded: bool, human_say: str = "", **kwargs) -> None:
                self.step_human_says.append(human_say)
                self._done = True

            def note_model_idle(self, turn, human_say: str) -> None:
                return None

        class _DeferredProto(_MockProto):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._interaction_human_policy = "scripted"
                self._pending_human_say = ""
                self._scripted_human_started = True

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

        env = _MockEnv(frames_per_step=12)
        env._counters = {"motion_frames_last": 12}
        env.capture_score_baseline = lambda: {"success": False}
        session = _DeferredBargeSession()
        proto = _DeferredProto(max_ticks=4)
        proto._pending_cmds = ["[Grab] <mug> (1)"]
        proto._pending_human_say = "Finished step."
        # Tick 0: assistant starts 1.0s think + 3.0s TTS (deliver_at_s=4.0)
        # Human executes 1.0s [Grab] <mug> (1) -> sim_time_s=1.0 < 4.0
        # Deferred speech "Finished step." (2.5s) MUST barge in and pass raw text to note_step
        backend = _MockBackend(["$interrupt$Check the stove carefully.", "$done$"])
        args = _make_args(
            latency_mode="fixed",
            fixed_latency_s=1.0,
            tts_mode="estimated",
            human_tts=True,
            barge_in=True,
            render_fps=12.0,
        )
        from simulator.interaction import audio as audio_mod

        orig_tts = audio_mod.build_tts_adapter
        audio_mod.build_tts_adapter = lambda cfg: _FixedTTS()
        try:
            run_episode(
                env,
                proto,
                backend,
                _DummyLogger(),
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
                interaction=session,
            )
        finally:
            audio_mod.build_tts_adapter = orig_tts

        self.assertEqual(proto._sim_clock.summary()["barge_in_count"], 1)
        self.assertEqual(session.step_human_says, ["Finished step."])

    def test_wer_asr_slice_and_model_cache_reuse(self) -> None:
        from unittest.mock import MagicMock, patch
        import sys
        import types
        from simulator.interaction import audio as audio_mod

        self.assertEqual(
            audio_mod.compute_word_error_rate("Put the mug down.", "put the mug down"),
            0.0,
        )
        self.assertAlmostEqual(
            audio_mod.compute_word_error_rate("Put the mug down", "Put the cup down"),
            0.25,
            places=4,
        )
        self.assertEqual(audio_mod.compute_word_error_rate("", "hello"), 1.0)
        self.assertEqual(audio_mod.compute_word_error_rate("", ""), 0.0)

        utt = AudioUtterance(
            speaker="assistant",
            text="Put the mug down now",
            asr_text="Put the cup down now",
            sample_rate=16000,
            duration_s=2.0,
            pcm_bytes=b"\x00\x00" * 160,
        )
        sliced = utt.slice_by_fraction(0.5)
        self.assertEqual(sliced.asr_text, "Put the")

        cfg = AudioConfig(tts_mode="estimated", tokenizer_mode="passthrough")
        ch = AudioChannel(cfg)
        ch.records.append(
            {
                "tick": 0,
                "speaker": "assistant",
                "text": "Stop the stove",
                "asr_text": "Stop the stove",
                "duration_s": 1.0,
                "sample_rate": 24000,
                "n_samples": 24000,
                "n_tokens": 0,
                "wav_path": "",
            }
        )
        summary = ch.summary()
        self.assertEqual(summary["sample_rate"], 24000)
        self.assertEqual(summary["mean_asr_wer"], 0.0)

        audio_mod._KOKORO_PIPELINE_CACHE.clear()
        audio_mod._WHISPER_MODEL_CACHE.clear()
        fake_kokoro = types.ModuleType("kokoro")
        k_ctor = MagicMock(return_value="PIPE")
        fake_kokoro.KPipeline = k_ctor
        fake_fw = types.ModuleType("faster_whisper")
        w_ctor = MagicMock(return_value="WHISP")
        fake_fw.WhisperModel = w_ctor
        with patch.dict(
            sys.modules, {"kokoro": fake_kokoro, "faster_whisper": fake_fw}
        ):
            a1 = audio_mod.KokoroTTSAdapter(AudioConfig(tts_mode="kokoro"))
            a2 = audio_mod.KokoroTTSAdapter(AudioConfig(tts_mode="kokoro"))
            self.assertEqual(a1._ensure_pipeline(), "PIPE")
            self.assertEqual(a2._ensure_pipeline(), "PIPE")
            self.assertEqual(k_ctor.call_count, 1)

            w1 = audio_mod.WhisperTokenizerAdapter(
                AudioConfig(tts_mode="estimated", tokenizer_mode="whisper")
            )
            w2 = audio_mod.WhisperTokenizerAdapter(
                AudioConfig(tts_mode="estimated", tokenizer_mode="whisper")
            )
            self.assertEqual(w1._ensure_model(), "WHISP")
            self.assertEqual(w2._ensure_model(), "WHISP")
            self.assertEqual(w_ctor.call_count, 1)
        audio_mod._KOKORO_PIPELINE_CACHE.clear()
        audio_mod._WHISPER_MODEL_CACHE.clear()

    def test_history_caps_audio_wav_b64_and_config_validates_audio_modes(self) -> None:
        from benchmark.runner import cli as runner_cli, config as runner_config
        from simulator.interaction.assistant_backend import (
            _history_with_temporal_images,
        )

        history = [
            {"role": "user", "text": f"t{i}", "audio_wav_b64": [f"WAV{i}"]}
            for i in range(6)
        ]
        capped = _history_with_temporal_images(history, frame_cap=32)
        kept = [
            row.get("audio_wav_b64")
            for row in capped
        ]
        self.assertEqual(
            kept,
            [None, None, ["WAV2"], ["WAV3"], ["WAV4"], ["WAV5"]],
        )
        # Original history remains intact
        self.assertEqual(history[0]["audio_wav_b64"], ["WAV0"])

        parser = runner_cli.build_parser()
        for flag, bad_val in (
            ("--tts-mode", "bad_tts"),
            ("--audio-tokenizer-mode", "bad_tok"),
        ):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--task-id", "WATCH-103004", flag, bad_val])
        with self.assertRaises(runner_config.ConfigError):
            ns = parser.parse_args(["--task-id", "WATCH-103004"])
            runner_config.resolve_config(
                ns, {"runtime": {"tts_mode": "invalid_tts"}}, "bad_audio_1"
            )
        with self.assertRaises(runner_config.ConfigError):
            ns = parser.parse_args(["--task-id", "WATCH-103004"])
            runner_config.resolve_config(
                ns,
                {"runtime": {"audio_tokenizer_mode": "invalid_tok"}},
                "bad_audio_2",
            )

    def test_whisper_asr_mode_omits_raw_audio_wav_b64(self) -> None:
        from simulator.interaction import audio as audio_mod

        class _FakeASRTokenizer(audio_mod.AudioTokenizerAdapter):
            def encode(self, utterance: AudioUtterance) -> AudioUtterance:
                utterance.asr_text = f"ASR:{utterance.text}"
                return utterance

        class _CaptureProto(_MockProto):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.seen_audio_b64: list[str] = []
                self.seen_heard: list[str] = []

            def _assistant_messages(
                self,
                view: dict,
                *,
                first: bool,
                frames: list,
                heard: str,
                audio_wav_b64: str = "",
            ) -> list[dict]:
                self.seen_audio_b64.append(audio_wav_b64)
                self.seen_heard.append(heard)
                return [{"role": "user", "content": f"heard={heard}"}]

            def _human_command(self, obs: dict, assistant_say: str, frames: list) -> str:
                if assistant_say and self._human_responses:
                    self._last_human_say = "Grabbing the mug now."
                    return self._human_responses.pop(0)
                return ""

        env = _MockEnv(frames_per_step=12)
        proto = _CaptureProto(max_ticks=4, human_responses=["[Grab] <mug> (1)"])
        backend = _MockBackend(["$interrupt$Grab the mug.", "$done$"])
        args = _make_args(
            latency_mode="off",
            tts_mode="estimated",
            audio_tokenizer_mode="whisper",
            human_tts=True,
        )
        orig_builder = audio_mod.build_audio_tokenizer
        audio_mod.build_audio_tokenizer = lambda cfg: _FakeASRTokenizer(cfg)
        try:
            run_episode(
                env,
                proto,
                backend,
                _DummyLogger(),
                args,
                {"frame": "f0", "frames": ["f0"], "objects": ["mug"], "held": [], "at": [], "relations": set(), "score": {"success": False}},
                task_id="",
            )
        finally:
            audio_mod.build_audio_tokenizer = orig_builder
        self.assertTrue(any("ASR:Grabbing the mug now." in h for h in proto.seen_heard))
        self.assertTrue(all(b == "" for b in proto.seen_audio_b64))

    def test_mux_episode_av_frame_sync_no_overlap_filters_undelivered_and_trims_barge_in(
        self,
    ) -> None:
        import json
        import tempfile
        import json
        import wave
        from scripts import mux_episode_av

        def _write_wav(path: Path, dur_s: float, sr: int = 16000) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(b"\x00\x00" * int(round(dur_s * sr)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            io_dir = root / "T1_io"
            io_dir.mkdir(parents=True)
            # Minimal valid PNG bytes
            png = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
                b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00"
                b"\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18"
                b"\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            turns = []
            for turn_i in range(4):
                img_name = f"turn{turn_i:02d}_img00.png"
                (io_dir / img_name).write_bytes(png)
                req_name = f"turn{turn_i:02d}_request.json"
                (io_dir / req_name).write_text(
                    json.dumps({"images": [{"file": img_name, "global_index": turn_i}]}),
                    encoding="utf-8",
                )
                turns.append(
                    {"turn": turn_i * 5, "requests": [{"file": req_name, "n_images": 1}]}
                )
            io_index = io_dir / "index.json"
            io_index.write_text(json.dumps({"turns": turns}), encoding="utf-8")

            audio_dir = root / "audio" / "T1"
            _write_wav(audio_dir / "tick0000_human.wav", 4.0)
            _write_wav(audio_dir / "tick0005_assistant.wav", 4.0)  # barged at 0.5 -> 2.0s
            _write_wav(audio_dir / "tick0010_human.wav", 3.0)
            _write_wav(audio_dir / "tick0015_human.wav", 5.0)  # undelivered -> skipped!

            dlg_path = root / "T1_dialogue.json"
            dlg_path.write_text(
                json.dumps(
                    {
                        "events": [
                            {"tick": 0, "speaker": "human", "kind": "utterance", "text": "Stop!", "meta": {"channel": "supervisor"}},
                            {"tick": 5, "speaker": "assistant", "kind": "marker", "marker": "assistant_barge_in", "text": "phase=speaking, played=0.50", "meta": {}},
                            {"tick": 10, "speaker": "assistant", "kind": "utterance", "text": "[Grab] <cup> (1)", "meta": {"ok": True}},
                            {"tick": 10, "speaker": "human", "kind": "utterance", "text": "Now go left.", "meta": {"channel": "supervisor"}},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            specs = mux_episode_av.collect_timed_clip_specs(
                audio_dir, io_index=io_index, dialogue_json=dlg_path, video_fps=4.0
            )
            # Undelivered tick0015_human.wav must be dropped
            self.assertEqual(
                [s.path.name for s in specs],
                ["tick0000_human.wav", "tick0005_assistant.wav", "tick0010_human.wav"],
            )
            # Barged-in clip trimmed to 0.5 * 4.0 = 2.0s
            self.assertAlmostEqual(specs[1].trim_duration_s or 0.0, 2.0, places=2)
            # Sequential non-barge-in clip pushed past previous end (0.0 + 4.0 + 0.25 = 4.25s)
            self.assertGreaterEqual(specs[2].start_s, 4.25)

            cmd = mux_episode_av.build_ffmpeg_command(
                root / "in.mp4", specs, root / "out.mp4", video_duration_s=10.0
            )
            self.assertNotIn("-shortest", cmd)
            joined = " ".join(cmd)
            self.assertIn("atrim=0:2.000", joined)
            self.assertIn("apad=whole_dur=10.000", joined)

    def test_barge_in_truncation_updates_audio_channel_summary(self) -> None:
        ch = AudioChannel(AudioConfig(tts_mode="estimated", tokenizer_mode="off"))
        ch.process_utterance("one two three four", speaker="assistant", tick=1)
        ch.process_utterance("five six seven eight", speaker="assistant", tick=2)
        orig_dur = ch.records[0]["duration_s"]
        ch.note_barge_in_truncation(tick=1, speaker="assistant", played_fraction=0.5)
        ch.note_barge_in_truncation(tick=2, speaker="assistant", played_fraction=0.0)
        summary = ch.summary()
        self.assertEqual(summary["assistant_utterances"], 1)
        self.assertEqual(summary["cancelled_assistant_utterances"], 1)
        self.assertAlmostEqual(
            summary["total_assistant_speech_s"], round(orig_dur * 0.5, 3), places=2
        )
        self.assertGreater(
            summary["total_assistant_synthesized_s"],
            summary["total_assistant_speech_s"],
        )

    def test_estimated_tts_rejects_real_whisper_asr(self) -> None:
        with self.assertRaises(ValueError):
            AudioChannel(AudioConfig(tts_mode="estimated", tokenizer_mode="whisper"))

    def test_passthrough_audio_guards_anthropic_and_non_audio_openai(self) -> None:
        from simulator.interaction.assistant_backend import (
            AssistantBackendError,
            _request_for_provider,
        )

        req = {
            "messages": [
                {"role": "user", "text": "hello", "audio_wav_b64": ["AAAA"]},
            ]
        }
        with self.assertRaises(AssistantBackendError):
            _request_for_provider("anthropic", "claude-sonnet-4-5", req, official_api=True)
        with self.assertRaises(AssistantBackendError):
            _request_for_provider("openai-compatible", "gpt-5.4", req, official_api=True)
        # Audio-capable OpenAI model and local custom servers remain allowed.
        ok_openai = _request_for_provider(
            "openai-compatible", "gpt-4o-audio-preview", req, official_api=True
        )
        self.assertIn("messages", ok_openai)
        ok_local = _request_for_provider(
            "openai-compatible", "Qwen2.5-Omni-7B", req, official_api=False
        )
        self.assertIn("messages", ok_local)

    def test_mux_barge_in_order_overlap_and_empty_wav_safety(self) -> None:
        import json
        from scripts import mux_episode_av

        def _write_wav(path: Path, dur_s: float) -> None:
            import wave

            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * int(16000 * dur_s))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_dir = root / "audio" / "T1"
            _write_wav(audio_dir / "tick0000_human.wav", 4.0)
            # Empty/corrupt WAV must be skipped, not crash ffmpeg
            (audio_dir / "tick0000_assistant.wav").write_bytes(b"")
            # Barged-in at tick 2 (played=0.0 -> must NOT steal tick 4 utterance!)
            _write_wav(audio_dir / "tick0001_assistant.wav", 3.0)
            # Genuinely delivered at tick 4
            _write_wav(audio_dir / "tick0003_assistant.wav", 2.0)

            dlg_path = root / "T1_dialogue.json"
            dlg_path.write_text(
                json.dumps(
                    {
                        "events": [
                            {"tick": 0, "speaker": "human", "kind": "utterance", "text": "Hi", "meta": {}},
                            {"tick": 2, "speaker": "assistant", "kind": "marker", "marker": "assistant_barge_in", "text": "phase=thinking, played=0.00", "meta": {}},
                            {"tick": 4, "speaker": "assistant", "kind": "utterance", "text": "Go left.", "meta": {}},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            specs = mux_episode_av.collect_timed_clip_specs(
                audio_dir, dialogue_json=dlg_path, video_fps=4.0
            )
            self.assertEqual(
                [s.path.name for s in specs],
                ["tick0000_human.wav", "tick0003_assistant.wav"],
            )
            # No overlap with prior 4.0s human clip
            self.assertGreaterEqual(specs[1].start_s, 4.25)

    def test_mux_sorts_async_delayed_clips_chronologically_before_clamping(self) -> None:
        import json
        from scripts import mux_episode_av

        def _write_wav(path: Path, dur_s: float) -> None:
            import wave

            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * int(16000 * dur_s))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            io_dir = root / "T1_io"
            io_dir.mkdir(parents=True)
            turns = []
            for t in range(6):
                imgs = []
                for k in range(8):
                    img_name = f"t{t}_{k}.png"
                    (io_dir / img_name).write_bytes(b"\x89PNG\r\n\x1a\n")
                    imgs.append({"file": img_name, "global_index": t * 8 + k})
                req_name = f"turn{t}_req.json"
                # 8 frames per tick at 4 fps -> 2.0s per tick
                (io_dir / req_name).write_text(
                    json.dumps({"images": imgs}),
                    encoding="utf-8",
                )
                turns.append({"turn": t, "requests": [{"file": req_name, "n_images": 8}]})
            io_index = io_dir / "index.json"
            io_index.write_text(json.dumps({"turns": turns}), encoding="utf-8")

            audio_dir = root / "audio" / "T1"
            # Dispatched at tick 2, delivered at tick 5 (10.0s)
            _write_wav(audio_dir / "tick0002_assistant.wav", 3.0)
            # Human speaks at tick 3, delivered at tick 3 (6.0s)
            _write_wav(audio_dir / "tick0003_human.wav", 2.0)

            dlg_path = root / "T1_dialogue.json"
            dlg_path.write_text(
                json.dumps(
                    {
                        "events": [
                            {"tick": 3, "speaker": "human", "kind": "utterance", "text": "Hello?", "meta": {}},
                            {"tick": 5, "speaker": "assistant", "kind": "utterance", "text": "Turn left.", "meta": {}},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            specs = mux_episode_av.collect_timed_clip_specs(
                audio_dir, io_index=io_index, dialogue_json=dlg_path, video_fps=4.0
            )
            self.assertEqual(
                [s.path.name for s in specs],
                ["tick0003_human.wav", "tick0002_assistant.wav"],
            )
            self.assertAlmostEqual(specs[0].start_s, 6.0, places=2)
            self.assertAlmostEqual(specs[1].start_s, 10.0, places=2)

    def test_mux_episode_av_drops_self_aborted_clips_and_maps_optional_subtitles(
        self,
    ) -> None:
        import json
        import wave
        from scripts import mux_episode_av

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_dir = root / "audio"
            audio_dir.mkdir()
            for name in ("tick0005_assistant.wav", "tick0008_assistant.wav"):
                with wave.open(str(audio_dir / name), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b"\x00\x00" * 32000)
            dlg_path = root / "ep_dialogue.json"
            dlg_path.write_text(
                json.dumps(
                    {
                        "events": [
                            {
                                "tick": 8,
                                "speaker": "system",
                                "kind": "marker",
                                "marker": "assistant_self_abort",
                                "text": "reason=superseded_by_newer_frames, played=0.00",
                            },
                            {
                                "tick": 12,
                                "speaker": "assistant",
                                "kind": "utterance",
                                "text": "Updated instruction.",
                                "meta": {},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            eval_path = root / "ep_eval.json"
            eval_path.write_text(
                json.dumps(
                    {
                        "counters": {
                            "latency_self_aborts": [
                                {
                                    "dispatched_at_tick": 5,
                                    "played_fraction": 0.0,
                                    "dispatched_at_s": 5.0,
                                    "inference_latency_s": 2.0,
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            specs = mux_episode_av.collect_timed_clip_specs(
                audio_dir, eval_json=eval_path, dialogue_json=dlg_path, video_fps=4.0
            )
            self.assertEqual([s.path.name for s in specs], ["tick0008_assistant.wav"])
            cmd = mux_episode_av.build_ffmpeg_command(
                root / "in.mp4", specs, root / "out.mp4", video_duration_s=10.0
            )
            self.assertIn("0:s?", cmd)
            self.assertIn("-c:s", cmd)

    def test_mux_episode_av_realtime_sim_time_alignment_and_talkover(self) -> None:
        import json
        import wave
        from scripts import mux_episode_av

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_dir = root / "audio"
            audio_dir.mkdir()
            for name, dur_s in (
                ("tick0000_assistant.wav", 4.0),
                ("tick0004_human.wav", 2.0),
                ("tick0005_assistant.wav", 3.0),
                ("tick0008_assistant.wav", 3.0),
                ("tick0009_assistant.wav", 2.0),
            ):
                with wave.open(str(audio_dir / name), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b"\x00\x00" * int(16000 * dur_s))
            io_dir = root / "ep_io"
            io_dir.mkdir()
            for i in range(4):
                (io_dir / f"f{i}.png").write_bytes(b"png")
            io_index = io_dir / "index.json"
            io_index.write_text(
                json.dumps(
                    {
                        "turns": [
                            {
                                "turn": 0,
                                "requests": [
                                    {
                                        "images": [f"f{i}.png" for i in range(4)],
                                    }
                                ],
                                "human_inputs": [
                                    {
                                        "images": [
                                            {"file": f"f{i}.png", "global_index": i}
                                            for i in range(4)
                                        ]
                                    }
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            # Rewrite request file with global_index so _collect_frames reads global_index
            req_path = io_dir / "req0.json"
            req_path.write_text(
                json.dumps(
                    {
                        "images": [
                            {"file": f"f{i}.png", "global_index": i} for i in range(4)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            io_index.write_text(
                json.dumps({"turns": [{"turn": 0, "requests": [{"file": "req0.json"}]}]}),
                encoding="utf-8",
            )
            dlg_path = root / "ep_dialogue.json"
            dlg_path.write_text(
                json.dumps(
                    {
                        "events": [
                            {"seq": 0, "tick": None, "frame": 2, "speaker": "system", "kind": "marker", "marker": "prologue_step"},
                            {"seq": 1, "tick": 0, "frame": 2, "speaker": "system", "kind": "marker", "marker": "latency_streaming_wait", "ref": "sim_time_s=6.00"},
                            {"seq": 2, "tick": 3, "frame": 2, "speaker": "assistant", "kind": "utterance", "text": "First reply.", "meta": {}},
                            {"seq": 3, "tick": 4, "frame": 2, "speaker": "human", "kind": "utterance", "text": "Talking over.", "meta": {"channel": "speech"}},
                            {"seq": 4, "tick": 4, "frame": 2, "speaker": "system", "kind": "marker", "marker": "human_speech_time", "text": "2.00s", "ref": "sim_time_s=10.00"},
                            {"seq": 5, "tick": 7, "frame": 4, "speaker": "system", "kind": "marker", "marker": "env_step", "text": "[Walk]"},
                            {"seq": 6, "tick": 7, "frame": 4, "speaker": "system", "kind": "marker", "marker": "walk_chunk", "ref": "sim_time_s=12.00"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            eval_path = root / "ep_eval.json"
            eval_path.write_text(
                json.dumps(
                    {
                        "counters": {
                            "latency_deliveries": [
                                {
                                    "dispatched_at_tick": 0,
                                    "delivered_at_tick": 3,
                                    "dispatched_at_s": 0.0,
                                    "speech_onset_s": 2.0,
                                    "delivered_at_s": 6.0,
                                    "speech_duration_s": 4.0,
                                    "spoken": True,
                                },
                                {
                                    "dispatched_at_tick": 5,
                                    "delivered_at_tick": 7,
                                    "dispatched_at_s": 6.5,
                                    "speech_onset_s": 9.0,
                                    "delivered_at_s": 12.0,
                                    "speech_duration_s": 3.0,
                                    "spoken": True,
                                },
                            ],
                            "latency_self_aborts": [
                                {
                                    "dispatched_at_tick": 8,
                                    "dispatched_at_s": 12.0,
                                    "onset_latency_s": 1.0,
                                    "speech_duration_s": 3.0,
                                    "played_fraction": 0.0,
                                }
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            specs = mux_episode_av.collect_timed_clip_specs(
                audio_dir,
                eval_json=eval_path,
                io_index=io_index,
                dialogue_json=dlg_path,
                video_fps=4.0,
            )
            # tick0008 (played=0.0 self-abort) and tick0009 (undelivered tail in-flight) dropped!
            self.assertEqual(
                [s.path.name for s in specs],
                ["tick0000_assistant.wav", "tick0004_human.wav", "tick0005_assistant.wav"],
            )
            # 2 prologue frames @ 4 fps -> prologue_offset_s = 0.50s
            # tick0000_assistant starts at 0.50 + 2.0 = 2.50s
            # tick0004_human starts at 0.50 + (10.0 - 2.0) = 8.50s (ends 10.50s)
            # tick0005_assistant starts at 0.50 + 9.0 = 9.50s (genuine 1.0s talk-over preserved!)
            self.assertAlmostEqual(specs[0].start_s, 2.50, places=2)
            self.assertAlmostEqual(specs[1].start_s, 8.50, places=2)
            self.assertAlmostEqual(specs[2].start_s, 9.50, places=2)

    def test_tts_acronym_pronunciation_and_asr_normalization(self) -> None:
        from simulator.interaction.audio import (
            normalize_asr_acronyms,
            prepare_text_for_tts,
        )

        src = "Put the AXO, BYT, and CUE routers on the TOP table, OK? I will STOP now."
        self.assertEqual(prepare_text_for_tts(src, "raw"), src)
        spelled = prepare_text_for_tts(src, "spell_acronyms")
        self.assertIn("A. X. O.", spelled)
        self.assertIn("B. Y. T.", spelled)
        self.assertIn("C. U. E.", spelled)
        self.assertIn("TOP", spelled)
        self.assertIn("OK", spelled)
        self.assertIn("STOP", spelled)

        self.assertEqual(
            normalize_asr_acronyms(
                "Move A-XO and C. U. E. and B Y T to the table. D. E. X. J. E. T. stays off. I see A red box."
            ),
            "Move AXO and CUE and BYT to the table. DEX. JET stays off. I see A red box.",
        )

    def test_whisper_transcribe_passes_deterministic_kwargs_and_normalizes(self) -> None:
        from simulator.interaction.audio import WhisperTokenizerAdapter

        captured: dict[str, object] = {}

        class _Seg:
            def __init__(self, text: str) -> None:
                self.text = text

        class _FakeWhisper:
            def transcribe(
                self,
                audio,
                *,
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=True,
                vad_filter=False,
                initial_prompt=None,
            ):
                captured["audio"] = audio
                captured["beam_size"] = beam_size
                captured["temperature"] = temperature
                captured["condition_on_previous_text"] = condition_on_previous_text
                captured["vad_filter"] = vad_filter
                captured["initial_prompt"] = initial_prompt
                return [_Seg("Check A-X-O and C-U-E.")], None

        cfg = AudioConfig(
            tts_mode="kokoro",
            tokenizer_mode="whisper",
            whisper_model="base.en",
            asr_beam_size=7,
            asr_initial_prompt="Clear household instructions with SKU codes.",
            asr_normalize_acronyms=True,
        )
        tok = WhisperTokenizerAdapter(cfg)
        tok._model = _FakeWhisper()
        utt = AudioUtterance(
            speaker="assistant",
            text="Check AXO and CUE.",
            sample_rate=24000,
            duration_s=0.5,
            pcm_bytes=b"\x00\x00" * 12000,
        )
        out = tok.encode(utt)
        self.assertEqual(captured["beam_size"], 7)
        self.assertEqual(captured["temperature"], 0.0)
        self.assertEqual(captured["condition_on_previous_text"], False)
        self.assertEqual(captured["vad_filter"], False)
        self.assertEqual(
            captured["initial_prompt"],
            "Clear household instructions with SKU codes.",
        )
        self.assertEqual(out.asr_text, "Check AXO and CUE.")

    def test_audio_only_boundary_strips_transcript_and_preserves_multi_clips(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop

        proto = IsaacAgentLoop.__new__(IsaacAgentLoop)
        proto._frame_image = lambda fb: fb
        proto._duplex_aware_assistant = False
        proto._sim_clock = None
        proto._humanize_task = lambda t: str(t)
        proto._objlist_block = lambda objs, desc, vis_only: "Objects: cup"
        proto._interaction_grammar = lambda: "Grammar"

        obs = {
            "task": "test",
            "interaction_family": "ASK",
            "interaction_opening_say": "Secret opening transcript",
        }
        msgs = proto._assistant_messages(
            obs,
            first=True,
            frames=[],
            heard="Secret spoken question",
            audio_wav_b64=["CLIP1", "CLIP2"],
            audio_only_boundary=True,
            barge_in_notice='[Interrupted your speech after: "Put the..."]',
        )
        user_content = msgs[-1]["content"]
        audio_blocks = [b for b in user_content if b.get("type") == "audio_wav_b64"]
        text_joined = "\n".join(
            b.get("text", "") for b in user_content if b.get("type") == "text"
        )
        self.assertEqual([b["data"] for b in audio_blocks], ["CLIP1", "CLIP2"])
        self.assertNotIn("Secret opening transcript", text_joined)
        self.assertNotIn("Secret spoken question", text_joined)
        self.assertIn("see attached audio", text_joined)
        self.assertIn("Interrupted your speech", text_joined)

        m2_msgs = proto._embodied_assistant_messages(
            obs,
            first=False,
            frames=[],
            heard="Secret supervisor speech",
            audio_wav_b64="SUPCLIP",
            audio_only_boundary=True,
        )
        m2_content = m2_msgs[-1]["content"]
        m2_texts = "\n".join(
            b.get("text", "") for b in m2_content if b.get("type") == "text"
        )
        self.assertNotIn("Secret supervisor speech", m2_texts)
        self.assertIn("see attached audio", m2_texts)

    def test_openai_compatible_native_audio_out_localhost_roundtrip(self) -> None:
        import base64
        import io
        import json
        import threading
        import wave
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from simulator.interaction.assistant_backend import ProviderAssistant

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x01\x00" * 6000)
        wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        seen_payloads: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_payloads.append(body)
                resp = {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "audio": {
                                    "data": wav_b64,
                                    "transcript": "$interrupt$Pick up the AXO box.",
                                },
                            },
                        }
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            backend = ProviderAssistant(
                "openai-compatible",
                base_url=f"http://127.0.0.1:{port}/v1",
                model="qwen-omni-local",
            )
            backend.native_audio_out = True
            reply = backend.generate(
                [
                    {"role": "system", "content": "You are an assistant."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio_wav_b64", "data": wav_b64},
                            {"type": "text", "text": "The person spoke (see attached audio)."},
                        ],
                    },
                ]
            )
            self.assertEqual(reply, "$interrupt$Pick up the AXO box.")
            self.assertEqual(seen_payloads[0].get("modalities"), ["text", "audio"])
            native = backend.last_native_audio()
            self.assertIsNotNone(native)
            self.assertEqual(native["sample_rate"], 24000)
            self.assertAlmostEqual(native["duration_s"], 0.25, places=2)
            self.assertEqual(len(native["pcm_bytes"]), 12000)
        finally:
            server.shutdown()
            server.server_close()

    def test_spell_acronyms_preserves_placard_words(self) -> None:
        from simulator.interaction.audio import (
            normalize_asr_acronyms,
            prepare_text_for_tts,
        )

        text = "Put UNIT C from RACK B next to AXO and BYT on SHELF A."
        prepped = prepare_text_for_tts(text, mode="spell_acronyms")
        self.assertIn("UNIT C", prepped)
        self.assertIn("RACK B", prepped)
        self.assertIn("SHELF A", prepped)
        self.assertIn("A. X. O.", prepped)
        self.assertIn("B. Y. T.", prepped)
        restored = normalize_asr_acronyms(prepped)
        self.assertEqual(restored, text)

    def test_spell_acronyms_preserves_product_words_and_normalizes_unicode_wer(self) -> None:
        from simulator.interaction.audio import (
            _TRAILING_DOT_SPAM_RE,
            compute_word_error_rate,
            prepare_text_for_tts,
        )

        src = "It says BREAD and MILK near AXO and HTML\u2014don\u2019t move the cart\u2019s box."
        prepped = prepare_text_for_tts(src, mode="spell_acronyms")
        self.assertIn("BREAD", prepped)
        self.assertIn("MILK", prepped)
        self.assertIn("A. X. O.", prepped)
        self.assertIn("H. T. M. L.", prepped)
        self.assertIn("don't", prepped)
        self.assertIn("cart's", prepped)
        self.assertNotIn("\u2019", prepped)
        self.assertNotIn("\u2014", prepped)

        wer = compute_word_error_rate(
            "Check the cart\u2019s $2 label\u2014don\u2019t move.",
            "Check the cart's $2 label - don't move.",
        )
        self.assertEqual(wer, 0.0)
        self.assertEqual(
            _TRAILING_DOT_SPAM_RE.sub(".", "Check the wall. . . . . .").strip(),
            "Check the wall.",
        )

    def test_prepare_text_for_tts_strips_non_latin_unicode_and_mux_fades_trimmed_clips(self) -> None:
        from scripts.mux_episode_av import ClipSpec, build_ffmpeg_command
        from simulator.interaction.audio import prepare_text_for_tts

        self.assertEqual(
            prepare_text_for_tts("Pick up the orange-striped can just to its right.\u057e", "raw"),
            "Pick up the orange-striped can just to its right.",
        )
        self.assertEqual(
            prepare_text_for_tts("Check AXO\u057e now.", "spell_acronyms"),
            "Check A. X. O. now.",
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            wav = p / "tick0001_assistant.wav"
            wav.write_bytes(b"RIFF")
            cmd = build_ffmpeg_command(
                p / "in.mp4",
                [ClipSpec(start_s=1.0, path=wav, duration_s=5.0, trim_duration_s=2.5)],
                p / "out.mp4",
            )
            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("atrim=0:2.500", fc)
            self.assertIn("afade=t=out:st=2.470:d=0.030", fc)
            self.assertIn("asetpts=N[aout]", fc)
            cmd_pad = build_ffmpeg_command(
                p / "in.mp4",
                [ClipSpec(start_s=1.0, path=wav, duration_s=5.0)],
                p / "out_pad.mp4",
                video_duration_s=12.0,
            )
            fc_pad = cmd_pad[cmd_pad.index("-filter_complex") + 1]
            self.assertIn("apad=whole_dur=12.000,asetpts=N[aout]", fc_pad)

    def test_opening_utterance_wav_isolated_and_muxes_nonzero_audio(self) -> None:
        import math
        import shutil
        import struct
        import subprocess
        import wave
        import json
        from scripts.mux_episode_av import build_ffmpeg_command, collect_timed_clip_specs
        from simulator.interaction.audio import AudioChannel, AudioConfig

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = AudioConfig(tts_mode="estimated", human_tts=True, save_audio_dir=str(p / "audio"))
            ch = AudioChannel(cfg, task_id="WATCH-14014")
            utt = ch.process_utterance("Hi Assistant keep an eye on this.", speaker="human", tick=-1, opening=True)
            self.assertIsNotNone(utt)
            assert utt is not None
            wav_path = p / "audio" / "WATCH-14014" / "opening_human.wav"
            self.assertTrue(wav_path.is_file())
            self.assertEqual(ch.records[0]["tick"], -1)
            self.assertEqual(ch.records[0]["channel"], "opening")
            ch.note_barge_in_truncation(tick=0, speaker="human", played_fraction=0.5)
            self.assertNotIn("played_fraction", ch.records[0])

            ffmpeg = shutil.which("ffmpeg") or "/mmfs1/gscratch/krishna/dan29/bin/ffmpeg"
            if not Path(ffmpeg).is_file():
                self.skipTest("ffmpeg unavailable")

            # Overwrite opening_human.wav with a real 1.5s 440Hz tone at 24kHz mono
            sr = 24000
            n_samp = int(sr * 1.5)
            samples = [int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n_samp)]
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{n_samp}h", *samples))

            in_mp4 = p / "in.mp4"
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x120:r=12:d=4", "-c:v", "libx264", str(in_mp4)],
                check=True,
            )
            dlg = p / "WATCH-14014_dialogue.json"
            dlg.write_text(
                json.dumps(
                    {
                        "events": [
                            {
                                "seq": 0,
                                "tick": None,
                                "frame": 0,
                                "speaker": "human",
                                "kind": "utterance",
                                "text": "Hi Assistant keep an eye on this.",
                                "meta": {"channel": "opening", "speech_duration_s": 1.5},
                            },
                            {
                                "seq": 1,
                                "tick": 0,
                                "frame": 1,
                                "speaker": "system",
                                "kind": "marker",
                                "marker": "env_step",
                                "ref": "sim_time_s=2.50",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            clips = collect_timed_clip_specs(wav_path.parent, dialogue_json=dlg, video_fps=4.0)
            self.assertEqual(len(clips), 1)
            self.assertEqual(clips[0].path, wav_path)
            self.assertAlmostEqual(clips[0].start_s, 0.0, places=2)

            out_mp4 = p / "out.mp4"
            cmd = build_ffmpeg_command(
                in_mp4,
                clips,
                out_mp4,
                ffmpeg_bin=ffmpeg,
                video_duration_s=4.0,
            )
            subprocess.run(cmd, check=True, capture_output=True)

            vol = subprocess.run(
                [ffmpeg, "-i", str(out_mp4), "-t", "1.5", "-af", "volumedetect", "-f", "null", "-"],
                capture_output=True,
                text=True,
                check=True,
            ).stderr
            m_mean = __import__("re").search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", vol)
            self.assertIsNotNone(m_mean)
            assert m_mean is not None
            self.assertGreater(float(m_mean.group(1)), -40.0)

            crc = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(out_mp4), "-map", "0:a:0", "-c", "copy", "-f", "framecrc", "-"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            pts = [int(l.split(",")[2].strip()) for l in crc.splitlines() if l and not l.startswith("#") and l.split(",")[0].strip().isdigit()]
            diffs = {b - a for a, b in zip(pts, pts[1:])}
            self.assertEqual(diffs, {1024})

    def test_audio_channel_summary_exports_wall_time_and_device_fields(self) -> None:
        from simulator.interaction.audio import AudioChannel, AudioConfig

        ch = AudioChannel(AudioConfig(tts_mode="estimated", human_tts=True))
        ch.process_utterance("Hello world.", speaker="assistant", tick=0)
        summ = ch.summary()
        self.assertIn("tts_wall_s", summ)
        self.assertIn("asr_wall_s", summ)
        self.assertIn("tts_device", summ)
        self.assertIn("asr_device", summ)
        self.assertGreaterEqual(float(summ["tts_wall_s"]), 0.0)
        self.assertGreaterEqual(float(summ["asr_wall_s"]), 0.0)


if __name__ == "__main__":
    unittest.main()

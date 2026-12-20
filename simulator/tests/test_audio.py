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
        self.assertEqual(audio_blocks[0]["audio_wav_b64"], wav_b64)

        from simulator.interaction.assistant_backend import _openai_content, _gemini_parts

        oai = _openai_content({"text": "Latest segment.", "images": [], "audio_wav_b64": [wav_b64]})
        self.assertTrue(any(p.get("type") == "input_audio" for p in oai))
        gem = _gemini_parts({"text": "Latest segment.", "images": [], "audio_wav_b64": [wav_b64]})
        self.assertTrue(
            any((p.get("inline_data") or {}).get("mime_type") == "audio/wav" for p in gem)
        )


if __name__ == "__main__":
    unittest.main()

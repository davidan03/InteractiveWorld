"""Real-boundary unit tests for standalone Mode-2 audio randomization primitives."""

from __future__ import annotations

import array
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from scripts import mode2_audio_aug as aug


def _sine_pcm16(sample_rate: int = 16000, duration_s: float = 1.0, freq_hz: float = 440.0, amp: float = 0.25) -> bytes:
    n = int(round(sample_rate * duration_s))
    arr = array.array(
        "h",
        [int(round(amp * 32767.0 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))) for i in range(n)],
    )
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


class Mode2AudioAugTest(unittest.TestCase):
    def test_disabled_is_byte_exact_noop(self) -> None:
        pcm = _sine_pcm16()
        cfg = aug.AudioAugConfig(enabled=False)
        out, meta = aug.augment_pcm16(pcm, 16000, cfg, seed=7)
        self.assertEqual(out, pcm)
        self.assertFalse(meta["applied"])
        self.assertEqual(aug.sample_voice_and_speed(cfg, rng=random.Random(1))["voice"], "")
        txt = "Stop and put the red mug down."
        out_txt, hmeta = aug.inject_hesitation(txt, cfg, rng=random.Random(1))
        self.assertEqual(out_txt, txt)
        self.assertFalse(hmeta["applied"])

    def test_snr_bounds_dropouts_and_determinism(self) -> None:
        pcm = _sine_pcm16(duration_s=1.2, amp=0.2)
        for kind in aug.DEFAULT_NOISE_KINDS:
            cfg = aug.AudioAugConfig(
                enabled=True,
                snr_min_db=5.0,
                snr_max_db=25.0,
                noise_prob=1.0,
                noise_kinds=(kind,),
                dropout_prob=1.0,
                dropout_max_count=2,
            )
            out1, meta1 = aug.augment_pcm16(pcm, 16000, cfg, seed=42)
            out2, meta2 = aug.augment_pcm16(pcm, 16000, cfg, seed=42)
            self.assertEqual(out1, out2)
            self.assertEqual(meta1, meta2)
            self.assertEqual(len(out1), len(pcm))
            self.assertEqual(meta1["noise_kind"], kind)
            self.assertIsNotNone(meta1["actual_snr_db"])
            self.assertGreaterEqual(meta1["actual_snr_db"], 4.5)
            self.assertLessEqual(meta1["actual_snr_db"], 25.5)
            self.assertGreaterEqual(meta1["n_dropouts"], 1)
            self.assertLessEqual(meta1["dropout_samples"], len(pcm) // 8)

    def test_voice_disjointness_speed_hesitation_and_prefix(self) -> None:
        cfg = aug.AudioAugConfig(enabled=True, hesitation_prob=1.0)
        rng = random.Random(123)
        train_seen = {aug.sample_voice_and_speed(cfg, rng=rng, held_out=False)["voice"] for _ in range(80)}
        eval_seen = {aug.sample_voice_and_speed(cfg, rng=rng, held_out=True)["voice"] for _ in range(40)}
        self.assertTrue(train_seen.isdisjoint(eval_seen))
        speeds = [aug.sample_voice_and_speed(cfg, rng=rng)["speed"] for _ in range(50)]
        self.assertTrue(all(0.8 <= s <= 1.25 for s in speeds))
        out_txt, hmeta = aug.inject_hesitation("Please grab the bottle from the counter now", cfg, rng=rng)
        self.assertTrue(hmeta["applied"])
        self.assertGreater(len(out_txt.split()), 7)
        done_txt, dmeta = aug.inject_hesitation("$done$", cfg, rng=rng)
        self.assertEqual(done_txt, "$done$")
        self.assertFalse(dmeta["applied"])
        self.assertEqual(aug.simulate_streaming_prefix("stop right now please", 0.5), "stop right")
        self.assertEqual(aug.simulate_streaming_prefix("stop right now please", 1.0), "stop right now please")
        self.assertEqual(aug.simulate_streaming_prefix("stop right now please", 0.0), "")

    def test_validation_rejects_bad_config(self) -> None:
        with self.assertRaises(ValueError):
            aug.AudioAugConfig(train_voices=("af_bella",), held_out_voices=("af_bella",))
        with self.assertRaises(ValueError):
            aug.AudioAugConfig(speed_min=1.3, speed_max=0.9)
        with self.assertRaises(ValueError):
            aug.AudioAugConfig(snr_min_db=30.0, snr_max_db=10.0)
        with self.assertRaises(ValueError):
            aug.augment_pcm16(b"\x00", 16000, aug.AudioAugConfig(enabled=True))

    def test_cli_wav_roundtrip_with_real_ffmpeg(self) -> None:
        ffmpeg = Path("/mmfs1/gscratch/krishna/dan29/bin/ffmpeg")
        if not ffmpeg.is_file():
            ffmpeg_s = shutil.which("ffmpeg")
            if not ffmpeg_s:
                self.skipTest("ffmpeg not installed")
            ffmpeg = Path(ffmpeg_s)
        with tempfile.TemporaryDirectory() as td:
            in_wav = Path(td) / "clean.wav"
            out_wav = Path(td) / "aug.wav"
            with wave.open(str(in_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(_sine_pcm16(duration_s=1.0))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[2] / "scripts" / "mode2_audio_aug.py"),
                    "--in-wav",
                    str(in_wav),
                    "--out-wav",
                    str(out_wav),
                    "--enabled",
                    "--seed",
                    "11",
                    "--noise-prob",
                    "1.0",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            meta = json.loads(proc.stdout.strip())
            self.assertTrue(meta["applied"])
            ff = subprocess.run(
                [str(ffmpeg), "-v", "error", "-i", str(out_wav), "-af", "volumedetect", "-f", "null", "-"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ff.returncode, 0)
            with wave.open(str(out_wav), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnframes(), 16000)


class _SineTTSAdapter:
    def __init__(self, sample_rate: int = 16000, duration_s: float = 1.0) -> None:
        self.sample_rate = sample_rate
        self.duration_s = duration_s
        self.inputs: list[tuple[str, str]] = []

    def synthesize(self, text: str, speaker: str = "assistant"):
        from simulator.interaction.audio import AudioUtterance

        self.inputs.append((speaker, text))
        pcm = _sine_pcm16(sample_rate=self.sample_rate, duration_s=self.duration_s, amp=0.22)
        return AudioUtterance(
            speaker=speaker,
            text=(text or "").strip(),
            sample_rate=self.sample_rate,
            duration_s=self.duration_s,
            pcm_bytes=pcm,
            metadata={"tts_backend": "sine_stub"},
        )


class _RecordingASRAdapter:
    def __init__(self) -> None:
        self.seen_pcms: list[bytes] = []

    def encode(self, utt):
        self.seen_pcms.append(utt.pcm_bytes)
        utt.asr_text = utt.metadata.get("hesitation_text") or utt.text
        return utt


class Mode2AudioChannelAndLoopDRTest(unittest.TestCase):
    def test_audio_channel_disabled_vs_enabled_boundaries(self) -> None:
        from simulator.interaction.audio import AudioChannel, AudioConfig

        clean_cfg = AudioConfig(tts_mode="estimated", human_tts=True, audio_aug=False)
        ch_clean = AudioChannel(
            clean_cfg,
            tts=_SineTTSAdapter(),
            tokenizer=_RecordingASRAdapter(),
            task_id="NARRATE-12801",
        )
        u_clean = ch_clean.process_utterance(
            "Stop moving and put the mug down now", speaker="human", tick=1
        )
        self.assertIsNotNone(u_clean)
        self.assertNotIn("audio_aug", ch_clean.summary())
        self.assertNotIn("audio_aug", ch_clean.records[0])

        aug_cfg = AudioConfig(
            tts_mode="estimated",
            human_tts=True,
            audio_aug=True,
            audio_aug_seed=7,
            audio_aug_noise_prob=1.0,
            audio_aug_dropout_prob=1.0,
            audio_aug_hesitation_prob=1.0,
            audio_aug_partial_prob=1.0,
            human_kokoro_voice="am_liam",
            human_kokoro_speed=1.12,
        )
        tts1, asr1 = _SineTTSAdapter(), _RecordingASRAdapter()
        tts2, asr2 = _SineTTSAdapter(), _RecordingASRAdapter()
        ch1 = AudioChannel(aug_cfg, tts=tts1, tokenizer=asr1, task_id="NARRATE-12801")
        ch2 = AudioChannel(aug_cfg, tts=tts2, tokenizer=asr2, task_id="NARRATE-12801")
        u1 = ch1.process_utterance("Stop moving and put the mug down now", speaker="human", tick=1)
        u2 = ch2.process_utterance("Stop moving and put the mug down now", speaker="human", tick=1)
        self.assertIsNotNone(u1)
        self.assertIsNotNone(u2)
        assert u1 is not None and u2 is not None
        # Deterministic across identical seeds and preserves PCM length / duration.
        self.assertEqual(u1.pcm_bytes, u2.pcm_bytes)
        self.assertEqual(len(u1.pcm_bytes), len(u_clean.pcm_bytes))
        self.assertEqual(u1.duration_s, u_clean.duration_s)
        self.assertNotEqual(u1.pcm_bytes, u_clean.pcm_bytes)
        self.assertEqual(asr1.seen_pcms[0], u1.pcm_bytes)
        # Clean ground-truth text preserved, hesitation sent to TTS, partial ASR truncated.
        self.assertEqual(u1.text, "Stop moving and put the mug down now")
        self.assertIn("hesitation_text", u1.metadata)
        self.assertTrue(u1.metadata["audio_aug"]["partial_asr_applied"])
        self.assertLess(len((u1.asr_text or "").split()), len(u1.metadata["audio_aug"]["full_asr_text"].split()))
        # Assistant speech must remain untouched by human audio aug.
        u_asst = ch1.process_utterance("Moving to the table now", speaker="assistant", tick=2)
        assert u_asst is not None
        self.assertEqual(u_asst.pcm_bytes, u_clean.pcm_bytes)
        self.assertNotIn("audio_aug", u_asst.metadata)
        summ = ch1.summary()
        self.assertIn("audio_aug", summ)
        self.assertEqual(summ["audio_aug"]["utterances_augmented"], 1)
        self.assertGreaterEqual(summ["audio_aug"]["mean_actual_snr_db"], 4.5)
        self.assertLessEqual(summ["audio_aug"]["mean_actual_snr_db"], 25.5)

    def test_mode2_episode_loop_dr_noop_and_active_boundaries(self) -> None:
        import argparse
        from benchmark.evaluation import run_taskpack as rt
        from simulator.interaction.agent_protocol import IsaacAgentLoop
        from simulator.interaction.episode_loop import EvalConfigError, eval_counters, run_episode
        from simulator.interaction.io_capture import IOCapture
        from simulator.interaction.nl_grounding import find_sim_id_leaks
        from simulator.physical_world.dialogue_log import DialogueLog
        from simulator.tests.test_embodied_assistant import (
            _FakeAssistantBackend,
            _FakeMode2Env,
            _MockSupervisorServer,
            _frame_image_patch,
            _make_proto,
            _png_b64,
        )

        # CLI parser accepts all new Sub-step 3.1 flags with safe defaults.
        parsed = rt._parse_args(
            [
                "--task-id",
                "NARRATE-12801",
                "--assistant",
                "silent",
                "--audio-aug",
                "--audio-aug-held-out-voices",
                "--audio-aug-partial-prob",
                "0.25",
                "--system1-stall-prob",
                "0.2",
                "--system1-slip-prob",
                "0.15",
                "--supervisor-paraphrase-prob",
                "0.5",
                "--fpv-frame-drop-prob",
                "0.3",
            ]
        )
        self.assertTrue(parsed.audio_aug)
        self.assertTrue(parsed.audio_aug_held_out_voices)
        self.assertAlmostEqual(parsed.system1_stall_prob, 0.2)
        self.assertAlmostEqual(parsed.system1_slip_prob, 0.15)
        self.assertAlmostEqual(parsed.supervisor_paraphrase_prob, 0.5)
        self.assertAlmostEqual(parsed.fpv_frame_drop_prob, 0.3)

        def _make_args(**overrides):
            base = dict(
                role_mode="embodied_assistant",
                supervisor_view="tpv",
                assistant_object_interface="full_ids",
                latency_mode="fixed",
                fixed_latency_s=0.1,
                action_chunk_s=1.0,
                manip_chunk_s=0.5,
                barge_in=True,
                streaming_speech=True,
                simultaneous_talk_over=True,
                tts_mode="estimated",
                audio_tokenizer_mode="passthrough",
                human_tts=True,
                seed=5,
                max_ticks=8,
                audio_aug=False,
                audio_aug_held_out_voices=False,
                audio_aug_partial_prob=0.0,
                system1_stall_prob=0.0,
                system1_slip_prob=0.0,
                supervisor_paraphrase_prob=0.0,
                fpv_frame_drop_prob=0.0,
            )
            base.update(overrides)
            return argparse.Namespace(**base)

        fpv = _png_b64((10, 20, 30))
        tpv = _png_b64((40, 50, 60))

        # 1) Disabled: zero domain_randomization key and zero injected failures.
        with _frame_image_patch(), tempfile.TemporaryDirectory() as td_off, _MockSupervisorServer(
            ["$silent$", "$silent$", "$silent$"]
        ) as sup:
            env_off = _FakeMode2Env(fpv_b64=fpv, tpv_b64=tpv, walk_chunks=2, frames_per_chunk=3)
            proto_off = _make_proto(sup.url, max_ticks=6)
            backend_off = _FakeAssistantBackend(
                [
                    "<reasoning>walk</reasoning><action>[Walk] <mug> (1)</action><speak></speak>",
                    "<reasoning>grab</reasoning><action>[Grab] <mug> (1)</action><speak></speak>",
                    "<reasoning>done</reasoning><action></action><speak>$done$</speak>",
                ]
            )
            dlog_off = DialogueLog(Path(td_off) / "off.json")
            run_episode(
                env_off,
                proto_off,
                backend_off,
                dlog_off,
                _make_args(),
                env_off._obs(walk_in_progress=False),
                task_id="NARRATE-12801",
            )
            dlog_off.close(stop_reason=proto_off._stop_reason)
            c_off = eval_counters(proto_off, backend_off)
            self.assertNotIn("domain_randomization", c_off)
            self.assertNotIn("audio_aug", c_off.get("audio") or {})

        # 2) Enabled: stalls, slips, cooldowns, held-out voice, paraphrase prompt, FPV frame drop.
        with _frame_image_patch(), tempfile.TemporaryDirectory() as td, _MockSupervisorServer(
            ["$interrupt$ Please grab the red cup on the table now", "$silent$", "$silent$", "$silent$", "$silent$", "$silent$"]
        ) as sup:
            env_on = _FakeMode2Env(fpv_b64=fpv, tpv_b64=tpv, walk_chunks=2, frames_per_chunk=3)
            proto_on = _make_proto(sup.url, max_ticks=8)
            backend_on = _FakeAssistantBackend(
                [
                    "<reasoning>walk1</reasoning><action>[Walk] <mug> (1)</action><speak></speak>",
                    "<reasoning>walk2</reasoning><action>[Walk] <mug> (1)</action><speak></speak>",
                    "<reasoning>grab1</reasoning><action>[Grab] <mug> (1)</action><speak></speak>",
                    "<reasoning>grab2</reasoning><action>[Grab] <mug> (1)</action><speak></speak>",
                    "<reasoning>done</reasoning><action></action><speak>$done$</speak>",
                ]
            )
            cap = IOCapture(td, "dr_test")
            backend_on.io_capture = cap
            dlog_on = DialogueLog(Path(td) / "on.json")
            run_episode(
                env_on,
                proto_on,
                backend_on,
                dlog_on,
                _make_args(
                    audio_aug=True,
                    audio_aug_held_out_voices=True,
                    system1_stall_prob=1.0,
                    system1_slip_prob=1.0,
                    supervisor_paraphrase_prob=1.0,
                    fpv_frame_drop_prob=1.0,
                ),
                env_on._obs(walk_in_progress=False),
                task_id="",
            )
            dlog_on.close(stop_reason=proto_on._stop_reason)
            c_on = eval_counters(proto_on, backend_on)
            dr = c_on.get("domain_randomization")
            self.assertIsInstance(dr, dict)
            assert isinstance(dr, dict)
            self.assertIn(dr["human_voice"], aug.DEFAULT_HELD_OUT_VOICES)
            self.assertGreaterEqual(dr["system1_stall_injected"], 1)
            self.assertGreaterEqual(dr["system1_slip_injected"], 1)
            self.assertGreaterEqual(dr["supervisor_paraphrase_applied"], 1)
            self.assertGreaterEqual(dr["fpv_frames_dropped"], 1)
            # Every assistant turn still received at least 1 frame (never blind).
            self.assertTrue(all(len(c) > 0 for c in backend_on.calls))
            # Paraphrase flag must reset after turn and never leak simulator IDs.
            self.assertFalse(getattr(proto_on, "_supervisor_paraphrase_active", False))
            self.assertTrue(sup.requests)
            wire_prompt = sup.requests[0]["messages"][-1]["text"]
            self.assertIn("everyday synonyms", wire_prompt)
            self.assertEqual(find_sim_id_leaks(wire_prompt.replace("<text>", "")), [])
            io_prompts = [
                hi["user_prompt"]
                for t in cap.turns
                for hi in (t.get("human_inputs") or [])
            ]
            self.assertTrue(io_prompts)
            self.assertIn("everyday synonyms", io_prompts[0])

        # 3) Invalid probability fails fast with EvalConfigError.
        with _frame_image_patch(), tempfile.TemporaryDirectory() as td_bad, _MockSupervisorServer(
            ["$silent$"]
        ) as sup:
            env_bad = _FakeMode2Env(fpv_b64=fpv, tpv_b64=tpv)
            proto_bad = _make_proto(sup.url, max_ticks=2)
            backend_bad = _FakeAssistantBackend([])
            dlog_bad = DialogueLog(Path(td_bad) / "bad.json")
            with self.assertRaises(EvalConfigError):
                run_episode(
                    env_bad,
                    proto_bad,
                    backend_bad,
                    dlog_bad,
                    _make_args(system1_stall_prob=1.5),
                    env_bad._obs(walk_in_progress=False),
                    task_id="NARRATE-12801",
                )

    def test_policy_driven_preemption_backchannels_silent_failure_and_random_ambiguity(self) -> None:
        import argparse
        from simulator.interaction.episode_loop import eval_counters, run_episode
        from simulator.interaction.nl_grounding import resolve_nl_target
        from simulator.physical_world.dialogue_log import DialogueLog
        from simulator.tests.test_embodied_assistant import (
            _FakeAssistantBackend,
            _FakeMode2Env,
            _MockSupervisorServer,
            _frame_image_patch,
            _make_proto,
            _png_b64,
        )

        # 1) Random ambiguity DR resolves tied mugs instead of returning oracle error.
        amb_obs = {"_visible_object_keys_full": ["mug_a", "mug_b"], "_visible_object_spatial": None}
        amb_desc = {"mug_a": "red ceramic mug", "mug_b": "red ceramic mug"}
        gr_clean = resolve_nl_target("red mug", amb_obs, amb_desc)
        self.assertFalse(gr_clean.ok)
        self.assertEqual(gr_clean.error_kind, "ambiguous")
        gr_dr = resolve_nl_target(
            "red mug",
            amb_obs,
            amb_desc,
            random_ambiguity_prob=1.0,
            random_ambiguity_rng=random.Random(3),
        )
        self.assertTrue(gr_dr.ok)
        self.assertIn(gr_dr.entity_key, {"mug_a", "mug_b"})
        self.assertEqual(gr_dr.spatial_tiebreak, "random_ambiguity")

        # 2) Policy-driven preemption + backchannel keeps walk alive when policy emits empty <action>;
        #    explicit stop() cancels walk; silent_failure hides text last_cmd_error.
        fpv = _png_b64((15, 25, 35))
        tpv = _png_b64((45, 55, 65))
        args = argparse.Namespace(
            role_mode="embodied_assistant",
            supervisor_view="tpv",
            assistant_object_interface="full_ids",
            latency_mode="fixed",
            fixed_latency_s=0.1,
            action_chunk_s=1.0,
            manip_chunk_s=0.5,
            barge_in=True,
            streaming_speech=True,
            simultaneous_talk_over=True,
            tts_mode="estimated",
            audio_tokenizer_mode="passthrough",
            human_tts=True,
            seed=11,
            max_ticks=8,
            policy_driven_preemption=True,
            backchannel_prob=1.0,
            system1_stall_prob=0.0,
            system1_slip_prob=1.0,
            silent_failure_prob=1.0,
            random_ambiguity_prob=0.0,
        )
        with _frame_image_patch(), tempfile.TemporaryDirectory() as td, _MockSupervisorServer(
            ["$silent$", "$silent$", "$silent$", "$silent$", "$silent$"]
        ) as sup:
            env = _FakeMode2Env(fpv_b64=fpv, tpv_b64=tpv, walk_chunks=3, frames_per_chunk=2)
            proto = _make_proto(sup.url, max_ticks=8)
            backend = _FakeAssistantBackend(
                [
                    "<reasoning>walk</reasoning><action>[Walk] <mug> (1)</action><speak></speak>",
                    # On backchannel 1 during walk: empty <action> -> must NOT cancel walk!
                    "<reasoning>continue1</reasoning><action></action><speak></speak>",
                    # On backchannel 2 during walk: empty <action> -> must NOT cancel walk!
                    "<reasoning>continue2</reasoning><action></action><speak></speak>",
                    "<reasoning>grab</reasoning><action>[Grab] <mug> (1)</action><speak></speak>",
                    "<reasoning>done</reasoning><action></action><speak>$done$</speak>",
                ]
            )
            dlog = DialogueLog(Path(td) / "pdp.json")
            run_episode(env, proto, backend, dlog, args, env._obs(walk_in_progress=False), task_id="")
            dlog.close(stop_reason=proto._stop_reason)
            c = eval_counters(proto, backend)
            dr = c["domain_randomization"]
            self.assertTrue(dr["policy_driven_preemption"])
            self.assertGreaterEqual(dr["supervisor_backchannel"], 1)
            self.assertEqual(env.cancels, 0)
            self.assertGreaterEqual(env.resumes, 1)
            self.assertGreaterEqual(dr["system1_slip_injected"], 1)
            self.assertGreaterEqual(dr["system1_silent_failure_injected"], 1)
            # Active action prompt delivered on mid-walk backchannel, and silent slip suppressed error string.
            all_user_texts = [
                str(part.get("text") or "")
                for call in backend.calls
                for msg in call
                if msg.get("role") == "user"
                for part in (msg.get("content") if isinstance(msg.get("content"), list) else [])
                if isinstance(part, dict)
            ]
            self.assertTrue(any("CURRENTLY EXECUTING" in t for t in all_user_texts))
            self.assertFalse(any("RESULT of your last action" in t for t in all_user_texts))


if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

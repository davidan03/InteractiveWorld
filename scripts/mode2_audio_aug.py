#!/usr/bin/env python3
"""Standalone CLI wrapper for Mode-2 audio, voice, noise, and hesitation randomization."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from simulator.interaction.audio_aug import (  # noqa: E402, F401
    AudioAugConfig,
    DEFAULT_HELD_OUT_VOICES,
    DEFAULT_NOISE_KINDS,
    DEFAULT_TRAIN_VOICES,
    augment_pcm16,
    compute_snr_db,
    inject_hesitation,
    sample_voice_and_speed,
    simulate_streaming_prefix,
)


def _read_wav_mono_pcm16(path: str) -> tuple[bytes, int]:
    with wave.open(path, "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("input WAV must be mono 16-bit PCM")
        return wf.readframes(wf.getnframes()), wf.getframerate()


def _write_wav_mono_pcm16(path: str, pcm_bytes: bytes, sample_rate: int) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-wav", required=True)
    parser.add_argument("--out-wav", required=True)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--snr-min-db", type=float, default=5.0)
    parser.add_argument("--snr-max-db", type=float, default=25.0)
    parser.add_argument("--noise-prob", type=float, default=0.85)
    parser.add_argument("--dropout-prob", type=float, default=0.30)
    args = parser.parse_args()

    cfg = AudioAugConfig(
        enabled=args.enabled,
        snr_min_db=args.snr_min_db,
        snr_max_db=args.snr_max_db,
        noise_prob=args.noise_prob,
        dropout_prob=args.dropout_prob,
    )
    pcm, sr = _read_wav_mono_pcm16(args.in_wav)
    aug_pcm, meta = augment_pcm16(pcm, sr, cfg, seed=args.seed)
    _write_wav_mono_pcm16(args.out_wav, aug_pcm, sr)
    print(json.dumps(meta, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Standalone Mode-2 audio, voice, noise, and hesitation randomization primitives."""

from __future__ import annotations

import argparse
import array
import json
import math
import random
import sys
import wave
from dataclasses import dataclass
from typing import Any

# Disjoint US-English Kokoro-82M voice pools aligned with simulator/interaction/personas.py.
DEFAULT_TRAIN_VOICES: tuple[str, ...] = (
    "am_michael",
    "af_bella",
    "am_adam",
    "af_jessica",
    "am_liam",
    "am_puck",
    "af_sarah",
)
DEFAULT_HELD_OUT_VOICES: tuple[str, ...] = (
    "am_onyx",
    "af_nova",
)
DEFAULT_NOISE_KINDS: tuple[str, ...] = ("pink", "white", "hvac")
_HESITATION_MARKERS: tuple[str, ...] = ("uh,", "um,", "...")


@dataclass(frozen=True)
class AudioAugConfig:
    enabled: bool = False
    speed_min: float = 0.8
    speed_max: float = 1.25
    snr_min_db: float = 5.0
    snr_max_db: float = 25.0
    noise_prob: float = 0.85
    noise_kinds: tuple[str, ...] = DEFAULT_NOISE_KINDS
    dropout_prob: float = 0.30
    dropout_max_count: int = 2
    dropout_min_ms: float = 40.0
    dropout_max_ms: float = 180.0
    hesitation_prob: float = 0.25
    train_voices: tuple[str, ...] = DEFAULT_TRAIN_VOICES
    held_out_voices: tuple[str, ...] = DEFAULT_HELD_OUT_VOICES

    def __post_init__(self) -> None:
        for name in (
            "speed_min",
            "speed_max",
            "snr_min_db",
            "snr_max_db",
            "noise_prob",
            "dropout_prob",
            "dropout_min_ms",
            "dropout_max_ms",
            "hesitation_prob",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite (got {val!r})")
        if self.speed_min <= 0.0 or self.speed_min > self.speed_max:
            raise ValueError("speed range must satisfy 0 < speed_min <= speed_max")
        if self.snr_min_db > self.snr_max_db:
            raise ValueError("snr range must satisfy snr_min_db <= snr_max_db")
        if not (0.0 <= self.noise_prob <= 1.0):
            raise ValueError("noise_prob must be in [0, 1]")
        if not (0.0 <= self.dropout_prob <= 1.0):
            raise ValueError("dropout_prob must be in [0, 1]")
        if not (0.0 <= self.hesitation_prob <= 1.0):
            raise ValueError("hesitation_prob must be in [0, 1]")
        if self.dropout_max_count < 0:
            raise ValueError("dropout_max_count must be >= 0")
        if self.dropout_min_ms < 0.0 or self.dropout_min_ms > self.dropout_max_ms:
            raise ValueError("dropout ms range must satisfy 0 <= min <= max")
        if not self.noise_kinds or any(k not in DEFAULT_NOISE_KINDS for k in self.noise_kinds):
            raise ValueError(f"noise_kinds must be non-empty subset of {DEFAULT_NOISE_KINDS}")
        if not self.train_voices or not self.held_out_voices:
            raise ValueError("train_voices and held_out_voices must be non-empty")
        overlap = set(self.train_voices) & set(self.held_out_voices)
        if overlap:
            raise ValueError(f"train_voices and held_out_voices must be disjoint; overlap={sorted(overlap)}")


def _pcm16_to_floats(pcm_bytes: bytes) -> list[float]:
    if len(pcm_bytes) % 2 != 0:
        raise ValueError(f"PCM16 byte length must be even (got {len(pcm_bytes)})")
    samples = array.array("h")
    samples.frombytes(pcm_bytes)
    if sys.byteorder != "little":
        samples.byteswap()
    return [s / 32768.0 for s in samples]


def _floats_to_pcm16(floats: list[float]) -> tuple[bytes, int]:
    clipped = 0
    out = array.array("h")
    for x in floats:
        scaled = int(round(x * 32767.0))
        if scaled > 32767:
            scaled = 32767
            clipped += 1
        elif scaled < -32768:
            scaled = -32768
            clipped += 1
        out.append(scaled)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes(), clipped


def _rms(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return math.sqrt(sum(x * x for x in vals) / float(len(vals)))


def compute_snr_db(clean_pcm: bytes, noisy_pcm: bytes) -> float:
    clean = _pcm16_to_floats(clean_pcm)
    noisy = _pcm16_to_floats(noisy_pcm)
    if len(clean) != len(noisy):
        raise ValueError(f"PCM length mismatch: {len(clean)} vs {len(noisy)} samples")
    if not clean:
        return math.inf
    sig_rms = _rms(clean)
    noise_rms = _rms([n - c for c, n in zip(clean, noisy)])
    if noise_rms <= 1e-12:
        return math.inf
    if sig_rms <= 1e-12:
        return -math.inf
    return 20.0 * math.log10(sig_rms / noise_rms)


def _generate_noise(n: int, sample_rate: int, kind: str, rng: random.Random) -> list[float]:
    if n <= 0:
        return []
    if kind == "white":
        return [rng.gauss(0.0, 1.0) for _ in range(n)]
    if kind == "pink":
        # Smooth AR(1) low-frequency room ambience approximation.
        out: list[float] = []
        state = 0.0
        for _ in range(n):
            state = 0.92 * state + 0.08 * rng.gauss(0.0, 1.0)
            out.append(state)
        return out
    if kind == "hvac":
        phase1 = rng.uniform(0.0, 2.0 * math.pi)
        phase2 = rng.uniform(0.0, 2.0 * math.pi)
        state = 0.0
        out = []
        sr = float(max(1, sample_rate))
        for i in range(n):
            t = i / sr
            state = 0.96 * state + 0.04 * rng.gauss(0.0, 1.0)
            hum = 0.25 * math.sin(2.0 * math.pi * 60.0 * t + phase1) + 0.12 * math.sin(
                2.0 * math.pi * 120.0 * t + phase2
            )
            out.append(state + hum)
        return out
    raise ValueError(f"unknown noise kind {kind!r}")


def sample_voice_and_speed(
    cfg: AudioAugConfig,
    *,
    rng: random.Random,
    held_out: bool = False,
) -> dict[str, Any]:
    if not cfg.enabled:
        return {"applied": False, "voice": "", "speed": 1.0, "held_out": held_out}
    pool = cfg.held_out_voices if held_out else cfg.train_voices
    voice = rng.choice(pool)
    speed = round(rng.uniform(cfg.speed_min, cfg.speed_max), 3)
    return {"applied": True, "voice": voice, "speed": speed, "held_out": held_out}


def inject_hesitation(
    text: str,
    cfg: AudioAugConfig,
    *,
    rng: random.Random,
) -> tuple[str, dict[str, Any]]:
    cleaned = (text or "").strip()
    if not cfg.enabled or not cleaned or cleaned.startswith("$"):
        return text, {"applied": False, "marker": ""}
    words = cleaned.split()
    if len(words) < 4 or rng.random() >= cfg.hesitation_prob:
        return text, {"applied": False, "marker": ""}
    marker = rng.choice(_HESITATION_MARKERS)
    pos = rng.randint(1, len(words) - 2)
    out = " ".join(words[:pos] + [marker] + words[pos:])
    return out, {"applied": True, "marker": marker, "word_index": pos}


def simulate_streaming_prefix(text: str, fraction: float) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    frac = max(0.0, min(1.0, float(fraction)))
    if frac <= 0.0:
        return ""
    if frac >= 1.0:
        return cleaned
    words = cleaned.split()
    keep = max(1, int(math.floor(len(words) * frac)))
    return " ".join(words[:keep])


def augment_pcm16(
    pcm_bytes: bytes,
    sample_rate: int,
    cfg: AudioAugConfig,
    *,
    seed: int = 0,
) -> tuple[bytes, dict[str, Any]]:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0 (got {sample_rate})")
    if len(pcm_bytes) % 2 != 0:
        raise ValueError(f"PCM16 byte length must be even (got {len(pcm_bytes)})")
    if not cfg.enabled or not pcm_bytes:
        return pcm_bytes, {
            "applied": False,
            "noise_kind": "",
            "target_snr_db": None,
            "actual_snr_db": None,
            "n_dropouts": 0,
            "dropout_samples": 0,
            "peak_clipped_samples": 0,
        }

    rng = random.Random(seed)
    clean = _pcm16_to_floats(pcm_bytes)
    n = len(clean)
    sig_rms = _rms(clean)
    noisy = list(clean)

    noise_kind = ""
    target_snr_db: float | None = None
    actual_snr_db: float | None = None
    if sig_rms > 1e-6 and rng.random() < cfg.noise_prob:
        noise_kind = rng.choice(cfg.noise_kinds)
        target_snr_db = rng.uniform(cfg.snr_min_db, cfg.snr_max_db)
        raw_noise = _generate_noise(n, sample_rate, noise_kind, rng)
        raw_rms = _rms(raw_noise)
        if raw_rms > 1e-12:
            desired_noise_rms = sig_rms / (10.0 ** (target_snr_db / 20.0))
            gain = desired_noise_rms / raw_rms
            noisy = [c + gain * w for c, w in zip(clean, raw_noise)]
            noisy_no_drop_pcm, _ = _floats_to_pcm16(noisy)
            snr_val = compute_snr_db(pcm_bytes, noisy_no_drop_pcm)
            actual_snr_db = round(snr_val, 3) if math.isfinite(snr_val) else None

    n_dropouts = 0
    dropout_samples = 0
    if cfg.dropout_max_count > 0 and n >= max(2, int(sample_rate * 0.08)) and rng.random() < cfg.dropout_prob:
        max_total_drop = max(1, n // 4)
        count = rng.randint(1, cfg.dropout_max_count)
        for _ in range(count):
            remaining = max_total_drop - dropout_samples
            if remaining <= 0:
                break
            dur_ms = rng.uniform(cfg.dropout_min_ms, cfg.dropout_max_ms)
            seg_len = min(remaining, max(1, int(round(sample_rate * dur_ms / 1000.0))))
            if seg_len >= n:
                break
            start = rng.randint(0, n - seg_len)
            for idx in range(start, start + seg_len):
                noisy[idx] = 0.0
            n_dropouts += 1
            dropout_samples += seg_len

    out_pcm, clipped = _floats_to_pcm16(noisy)
    applied = bool(noise_kind) or n_dropouts > 0
    return out_pcm, {
        "applied": applied,
        "noise_kind": noise_kind,
        "target_snr_db": round(target_snr_db, 3) if target_snr_db is not None else None,
        "actual_snr_db": actual_snr_db,
        "n_dropouts": n_dropouts,
        "dropout_samples": dropout_samples,
        "peak_clipped_samples": clipped,
    }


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

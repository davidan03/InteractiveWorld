# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Embodiment-agnostic audio and speech modality layer (Step 2a).

Provides pluggable Text-to-Speech (TTS) synthesis and pretrained audio
tokenization / ASR adapters so that assistant and human utterances carry real
16 kHz audio waveforms, exact speaking durations (``speech_duration_s``), and
optional discrete audio tokens or ASR transcripts.

Design goals:
* Zero heavy ML imports at module load time (optional neural backends such as
  Kokoro, Mimi, EnCodec, and Whisper are imported lazily only when selected).
* Feeds ``speech_duration_s`` directly into ``SimulationClock.schedule_response``
  so speaking duration compounds with inference latency on the shared clock.
* Includes playback-aligned slicing (``AudioUtterance.slice_by_fraction``) so
  full-duplex barge-in (Step 2b) can reuse the exact same utterance primitives.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import time
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from simulator.interaction.audio_aug import (
    AudioAugConfig,
    augment_pcm16,
    inject_hesitation,
    simulate_streaming_prefix,
)

TTS_MODES: tuple[str, ...] = ("off", "estimated", "kokoro", "piper", "espeak")
TOKENIZER_MODES: tuple[str, ...] = ("off", "passthrough", "mimi", "encodec", "whisper")
TTS_PRONUNCIATION_MODES: tuple[str, ...] = ("raw", "spell_acronyms")
AUDIO_BOUNDARY_MODES: tuple[str, ...] = ("hybrid", "audio_only")
DEFAULT_SAMPLE_RATE: int = 16000
DEFAULT_WORDS_PER_SECOND: float = 2.5
DEFAULT_BASE_OVERHEAD_S: float = 0.15

_COMMON_UPPER_WORDS: frozenset[str] = frozenset(
    {
        "A", "I", "AM", "AN", "AS", "AT", "BE", "BY", "DO", "GO", "HE", "IF",
        "IN", "IS", "IT", "ME", "MY", "NO", "OF", "OH", "OK", "ON", "OR", "PM",
        "SO", "TO", "TV", "UP", "US", "WE", "ALL", "AND", "ARE", "BUT", "CAN",
        "DID", "FOR", "GET", "HAS", "HER", "HIM", "HIS", "HOW", "LET", "MAY",
        "NOT", "NOW", "OFF", "ONE", "OUR", "OUT", "PUT", "RUN", "SAY", "SEE",
        "SET", "SHE", "THE", "TOO", "TOP", "TRY", "TWO", "USE", "WAS", "WAY",
        "WHO", "WHY", "YES", "YET", "YOU", "STOP", "WAIT", "LEFT", "RIGHT",
        "HOLD", "DROP", "GRAB", "PICK", "MOVE", "WALK", "TURN", "LOOK", "OPEN",
        "SHUT", "DONE", "NEXT", "BACK", "HERE", "GOOD", "BLUE", "RED", "GOLD",
        "GRAY", "PINK", "CYAN", "TEAL", "LIME", "NAVY", "TAN", "BOX", "CUP",
        "JAR", "PAN", "POT", "LID", "BIN", "BAG", "MUG", "MAT", "RUG", "BED",
        "PAD", "PEN", "KEY", "TAG", "CAP", "TUB", "TIN", "BAR", "MIX", "TEA",
        "ICE", "OIL", "SOY", "OAT", "HAM", "EGG", "JAM", "PIE",
        "UNIT", "ORDER", "LINE", "ZONE", "RACK", "TRAY", "SHELF", "DOOR",
        "PACK", "ITEM", "AREA", "ROOM", "CART", "DESK", "SINK", "OVEN",
        "CASE", "CODE", "NOTE", "CARD", "LIST", "TASK", "STEP", "SIDE",
        "WALL", "HALL", "GATE", "SLOT", "ROW", "BAY", "LOT", "TABLE",
        "STOVE", "FRIDGE", "PANTRY", "CABINET", "DRAWER", "COUNTER", "ISLAND",
    }
)
_ACRONYM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z]{2,3}|[BCDFGHJKLMNPQRSTVWXYZ]{4})(?![A-Za-z0-9])"
)
_DOT_PAIR_RE = re.compile(
    r"\b([A-Z]\.\s*[A-Z]\.\s*[A-Z]\.)\s+([A-Z]\.\s*[A-Z]\.\s*[A-Z]\.?)(?![a-z])"
)
_DOT_SPELLED_RE = re.compile(r"\b([A-Z])(?:\.\s*([A-Z])){1,3}\.?(?![a-z])")
_HYPHEN_SPELLED_RE = re.compile(r"\b([A-Z])(?:-([A-Z])){1,4}(?![A-Za-z])")
_HYPHEN_PARTIAL_RE = re.compile(r"\b([A-Z])-([A-Z]{2,3})\b")
_SPACE_SPELLED_RE = re.compile(r"\b([A-Z])(?:\s+([A-Z])){1,4}\b")
_TRAILING_DOT_SPAM_RE = re.compile(r"(?:\s*\.\s*){3,}$")


_NON_LATIN_TTS_RE = re.compile(r"[^\x09\x0a\x0d\x20-\x7e\xc0-\xff]+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def _normalize_unicode_punct(text: str) -> str:
    if not text:
        return text
    cleaned = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
    )
    cleaned = _NON_LATIN_TTS_RE.sub("", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def prepare_text_for_tts(text: str, mode: str = "raw") -> str:
    if not text:
        return text
    cleaned = _normalize_unicode_punct(text)
    if mode != "spell_acronyms":
        return cleaned

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(1)
        if tok in _COMMON_UPPER_WORDS:
            return tok
        end = match.end()
        next_ch = cleaned[end : end + 1]
        spelled = ". ".join(tok)
        return spelled if next_ch in {".", "!", "?"} else f"{spelled}."

    return _ACRONYM_TOKEN_RE.sub(_replace, cleaned)


def normalize_asr_acronyms(text: str) -> str:
    if not text:
        return text

    def _collapse_letters(match: re.Match[str]) -> str:
        return "".join(re.findall(r"[A-Z]", match.group(0)))

    def _collapse_pair(match: re.Match[str]) -> str:
        left = "".join(re.findall(r"[A-Z]", match.group(1)))
        right = "".join(re.findall(r"[A-Z]", match.group(2)))
        return f"{left}. {right}"

    out = _DOT_PAIR_RE.sub(_collapse_pair, text)
    out = _DOT_SPELLED_RE.sub(_collapse_letters, out)
    out = _HYPHEN_SPELLED_RE.sub(_collapse_letters, out)
    out = _HYPHEN_PARTIAL_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", out)

    def _collapse_spaced(match: re.Match[str]) -> str:
        tokens = match.group(0).split()
        if len(tokens) == 2 and tokens[0] in {"A", "I"}:
            return match.group(0)
        return "".join(tokens)

    return _SPACE_SPELLED_RE.sub(_collapse_spaced, out)


@dataclass(frozen=True)
class AudioConfig:
    """Configuration for TTS synthesis and audio tokenization."""

    tts_mode: str = "off"
    tokenizer_mode: str = "off"
    sample_rate: int = DEFAULT_SAMPLE_RATE
    words_per_second: float = DEFAULT_WORDS_PER_SECOND
    base_overhead_s: float = DEFAULT_BASE_OVERHEAD_S
    human_tts: bool = False
    kokoro_voice: str = "af_heart"
    kokoro_speed: float = 1.0
    human_kokoro_voice: str = ""
    human_kokoro_speed: float = 1.0
    piper_model: str = ""
    whisper_model: str = "base.en"
    mimi_model: str = "kyutai/mimi"
    encodec_model: str = "facebook/encodec_24khz"
    save_audio_dir: str = ""
    tts_pronunciation_mode: str = "raw"
    asr_initial_prompt: str = ""
    asr_beam_size: int = 5
    asr_normalize_acronyms: bool = False
    audio_boundary_mode: str = "hybrid"
    audio_aug: bool = False
    audio_aug_seed: int = 0
    audio_aug_held_out_voices: bool = False
    audio_aug_snr_min_db: float = 5.0
    audio_aug_snr_max_db: float = 25.0
    audio_aug_noise_prob: float = 0.85
    audio_aug_dropout_prob: float = 0.30
    audio_aug_hesitation_prob: float = 0.25
    audio_aug_speed_min: float = 0.8
    audio_aug_speed_max: float = 1.25
    audio_aug_partial_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.tts_mode not in TTS_MODES:
            raise ValueError(
                f"invalid tts_mode {self.tts_mode!r}; expected one of {TTS_MODES}"
            )
        if self.tokenizer_mode not in TOKENIZER_MODES:
            raise ValueError(
                f"invalid tokenizer_mode {self.tokenizer_mode!r}; "
                f"expected one of {TOKENIZER_MODES}"
            )
        if self.tts_pronunciation_mode not in TTS_PRONUNCIATION_MODES:
            raise ValueError(
                f"invalid tts_pronunciation_mode {self.tts_pronunciation_mode!r}; "
                f"expected one of {TTS_PRONUNCIATION_MODES}"
            )
        if self.audio_boundary_mode not in AUDIO_BOUNDARY_MODES:
            raise ValueError(
                f"invalid audio_boundary_mode {self.audio_boundary_mode!r}; "
                f"expected one of {AUDIO_BOUNDARY_MODES}"
            )
        if self.asr_beam_size <= 0:
            raise ValueError("asr_beam_size must be > 0")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        for name in (
            "words_per_second",
            "base_overhead_s",
            "kokoro_speed",
            "human_kokoro_speed",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.words_per_second <= 0.0:
            raise ValueError("words_per_second must be > 0")
        if self.base_overhead_s < 0.0:
            raise ValueError("base_overhead_s must be >= 0")
        if self.kokoro_speed <= 0.0 or self.human_kokoro_speed <= 0.0:
            raise ValueError("kokoro_speed and human_kokoro_speed must be > 0")
        for name in (
            "audio_aug_snr_min_db",
            "audio_aug_snr_max_db",
            "audio_aug_noise_prob",
            "audio_aug_dropout_prob",
            "audio_aug_hesitation_prob",
            "audio_aug_speed_min",
            "audio_aug_speed_max",
            "audio_aug_partial_prob",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if not (0.0 <= self.audio_aug_partial_prob <= 1.0):
            raise ValueError("audio_aug_partial_prob must be in [0, 1]")
        if self.audio_aug:
            self.build_audio_aug_config()

    def build_audio_aug_config(self) -> AudioAugConfig:
        return AudioAugConfig(
            enabled=bool(self.audio_aug),
            speed_min=float(self.audio_aug_speed_min),
            speed_max=float(self.audio_aug_speed_max),
            snr_min_db=float(self.audio_aug_snr_min_db),
            snr_max_db=float(self.audio_aug_snr_max_db),
            noise_prob=float(self.audio_aug_noise_prob),
            dropout_prob=float(self.audio_aug_dropout_prob),
            hesitation_prob=float(self.audio_aug_hesitation_prob),
        )

    @property
    def enabled(self) -> bool:
        return self.tts_mode != "off"

    @classmethod
    def from_namespace(cls, args: Any) -> AudioConfig:
        if args is None:
            return cls()
        tts_mode = str(getattr(args, "tts_mode", "off") or "off").strip().lower()
        tokenizer_mode = (
            str(getattr(args, "audio_tokenizer_mode", "off") or "off").strip().lower()
        )
        return cls(
            tts_mode=tts_mode,
            tokenizer_mode=tokenizer_mode,
            sample_rate=int(
                getattr(args, "audio_sample_rate", DEFAULT_SAMPLE_RATE)
                or DEFAULT_SAMPLE_RATE
            ),
            words_per_second=float(
                getattr(args, "tts_words_per_second", DEFAULT_WORDS_PER_SECOND)
                or DEFAULT_WORDS_PER_SECOND
            ),
            base_overhead_s=float(
                getattr(args, "tts_base_overhead_s", DEFAULT_BASE_OVERHEAD_S)
                if getattr(args, "tts_base_overhead_s", None) is not None
                else DEFAULT_BASE_OVERHEAD_S
            ),
            human_tts=bool(getattr(args, "human_tts", False)),
            kokoro_voice=str(getattr(args, "kokoro_voice", "af_heart") or "af_heart"),
            kokoro_speed=float(getattr(args, "kokoro_speed", 1.0) or 1.0),
            human_kokoro_voice=str(getattr(args, "human_kokoro_voice", "") or ""),
            human_kokoro_speed=float(getattr(args, "human_kokoro_speed", 1.0) or 1.0),
            piper_model=str(getattr(args, "piper_model", "") or ""),
            whisper_model=str(getattr(args, "whisper_model", "base.en") or "base.en"),
            mimi_model=str(getattr(args, "mimi_model", "kyutai/mimi") or "kyutai/mimi"),
            encodec_model=str(
                getattr(args, "encodec_model", "facebook/encodec_24khz")
                or "facebook/encodec_24khz"
            ),
            save_audio_dir=str(getattr(args, "save_audio_dir", "") or ""),
            tts_pronunciation_mode=str(
                getattr(args, "tts_pronunciation_mode", "raw") or "raw"
            )
            .strip()
            .lower(),
            asr_initial_prompt=str(getattr(args, "asr_initial_prompt", "") or ""),
            asr_beam_size=int(getattr(args, "asr_beam_size", 5) or 5),
            asr_normalize_acronyms=bool(
                getattr(args, "asr_normalize_acronyms", False)
            ),
            audio_boundary_mode=str(
                getattr(args, "audio_boundary_mode", "hybrid") or "hybrid"
            )
            .strip()
            .lower(),
            audio_aug=bool(getattr(args, "audio_aug", False)),
            audio_aug_seed=int(
                getattr(args, "audio_aug_seed", None)
                if getattr(args, "audio_aug_seed", None) is not None
                else (getattr(args, "seed", 0) or 0)
            ),
            audio_aug_held_out_voices=bool(
                getattr(args, "audio_aug_held_out_voices", False)
            ),
            audio_aug_snr_min_db=float(
                getattr(args, "audio_aug_snr_min_db", 5.0)
                if getattr(args, "audio_aug_snr_min_db", None) is not None
                else 5.0
            ),
            audio_aug_snr_max_db=float(
                getattr(args, "audio_aug_snr_max_db", 25.0)
                if getattr(args, "audio_aug_snr_max_db", None) is not None
                else 25.0
            ),
            audio_aug_noise_prob=float(
                getattr(args, "audio_aug_noise_prob", 0.85)
                if getattr(args, "audio_aug_noise_prob", None) is not None
                else 0.85
            ),
            audio_aug_dropout_prob=float(
                getattr(args, "audio_aug_dropout_prob", 0.30)
                if getattr(args, "audio_aug_dropout_prob", None) is not None
                else 0.30
            ),
            audio_aug_hesitation_prob=float(
                getattr(args, "audio_aug_hesitation_prob", 0.25)
                if getattr(args, "audio_aug_hesitation_prob", None) is not None
                else 0.25
            ),
            audio_aug_speed_min=float(
                getattr(args, "audio_aug_speed_min", 0.8)
                if getattr(args, "audio_aug_speed_min", None) is not None
                else 0.8
            ),
            audio_aug_speed_max=float(
                getattr(args, "audio_aug_speed_max", 1.25)
                if getattr(args, "audio_aug_speed_max", None) is not None
                else 1.25
            ),
            audio_aug_partial_prob=float(
                getattr(args, "audio_aug_partial_prob", 0.0)
                if getattr(args, "audio_aug_partial_prob", None) is not None
                else 0.0
            ),
        )


def compute_word_timings(
    text: str, duration_s: float
) -> list[tuple[str, float, float]]:
    """Compute character-length-weighted word [start_s, end_s] spans across duration_s."""
    words = (text or "").strip().split()
    dur = max(0.0, float(duration_s))
    if not words:
        return []
    if dur <= 0.0:
        return [(w, 0.0, 0.0) for w in words]
    weights = [max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", w)))) for w in words]
    total_w = sum(weights)
    spans: list[tuple[str, float, float]] = []
    cur = 0.0
    for idx, (w, wt) in enumerate(zip(words, weights)):
        nxt = dur if idx == len(words) - 1 else cur + dur * (wt / total_w)
        spans.append((w, round(cur, 4), round(nxt, 4)))
        cur = nxt
    return spans


@dataclass
class AudioUtterance:
    """A single synthesized spoken turn with aligned text, waveform, and tokens."""

    speaker: str
    text: str
    sample_rate: int
    duration_s: float
    pcm_bytes: bytes = b""
    wav_path: str = ""
    audio_tokens: list[list[int]] | None = None
    asr_text: str | None = None
    word_timings: list[tuple[str, float, float]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return len(self.pcm_bytes) // 2

    @property
    def n_tokens(self) -> int:
        if not self.audio_tokens:
            return 0
        return sum(len(codebook) for codebook in self.audio_tokens)

    def delivered_text(self) -> str:
        """Text received by a text-based listener (ASR output when available)."""
        return self.asr_text if self.asr_text is not None else self.text

    def ensure_word_timings(self) -> list[tuple[str, float, float]]:
        if self.word_timings is None:
            self.word_timings = compute_word_timings(
                self.delivered_text(), self.duration_s
            )
        return self.word_timings

    def words_heard_by(self, elapsed_s: float) -> tuple[str, int, int]:
        spans = self.ensure_word_timings()
        total = len(spans)
        if total == 0 or elapsed_s <= 0.0:
            return ("", 0, total)
        if elapsed_s + 1e-6 >= self.duration_s:
            return (" ".join(w for w, _, _ in spans), total, total)
        heard = [w for w, _, end_s in spans if end_s <= elapsed_s + 1e-6]
        if not heard:
            heard = [spans[0][0]]
        return (" ".join(heard), len(heard), total)

    def next_word_boundary_s(
        self, elapsed_s: float, *, words_per_step: int = 1
    ) -> float | None:
        spans = self.ensure_word_timings()
        remaining = [end_s for _, _, end_s in spans if end_s > elapsed_s + 1e-6]
        if not remaining:
            return None
        step = max(1, int(words_per_step))
        return remaining[min(step - 1, len(remaining) - 1)]

    def slice_by_fraction(self, fraction: float) -> AudioUtterance:
        """Return the playback-aligned prefix heard up to ``fraction`` in [0, 1].

        Slices both the 16-bit PCM waveform and the aligned word prefix cleanly
        for barge-in / mid-utterance interruption handling.
        """
        frac = max(0.0, min(1.0, float(fraction)))
        if frac >= 1.0:
            return self
        words = self.text.split()
        if frac <= 0.0 or not words:
            prefix_text = ""
        else:
            keep_words = max(1, int(math.floor(len(words) * frac)))
            prefix_text = " ".join(words[:keep_words])
        keep_samples = int(round(self.n_samples * frac))
        sliced_pcm = self.pcm_bytes[: keep_samples * 2]
        sliced_tokens = None
        if self.audio_tokens is not None:
            sliced_tokens = [
                cb[: int(round(len(cb) * frac))] for cb in self.audio_tokens
            ]
        sliced_asr = None
        if self.asr_text is not None:
            asr_words = self.asr_text.split()
            if frac <= 0.0 or not asr_words:
                sliced_asr = ""
            else:
                keep_asr = max(1, int(math.floor(len(asr_words) * frac)))
                sliced_asr = " ".join(asr_words[:keep_asr])
        return AudioUtterance(
            speaker=self.speaker,
            text=prefix_text,
            sample_rate=self.sample_rate,
            duration_s=round(self.duration_s * frac, 4),
            pcm_bytes=sliced_pcm,
            wav_path="",
            audio_tokens=sliced_tokens,
            asr_text=sliced_asr,
            metadata={
                **self.metadata,
                "truncated_fraction": round(frac, 4),
                "original_text": self.text,
            },
        )

    def write_wav(self, path: str | Path) -> str:
        """Persist 16-bit mono PCM audio to a standard RIFF WAV file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(self.pcm_bytes)
        self.wav_path = str(target)
        return self.wav_path

    def to_wav_b64(self) -> str:
        """Encode 16-bit mono PCM as a base64 RIFF WAV string for omni APIs."""
        if not self.pcm_bytes:
            return ""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(self.pcm_bytes)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def summary_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "text": self.text,
            "duration_s": round(self.duration_s, 3),
            "sample_rate": self.sample_rate,
            "n_samples": self.n_samples,
            "n_tokens": self.n_tokens,
            "asr_text": self.asr_text,
            "wav_path": self.wav_path,
        }


def _make_silence_pcm(duration_s: float, sample_rate: int) -> bytes:
    n_samples = max(0, int(round(duration_s * sample_rate)))
    return b"\x00\x00" * n_samples


def _read_wav_pcm(path: Path) -> tuple[bytes, int, float]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        # Convert stereo to mono if needed.
        if wf.getnchannels() == 2 and wf.getsampwidth() == 2:
            samples = struct.unpack(f"<{len(raw) // 2}h", raw)
            mono = [
                int((samples[i] + samples[i + 1]) // 2)
                for i in range(0, len(samples), 2)
            ]
            raw = struct.pack(f"<{len(mono)}h", *mono)
    duration_s = n_frames / float(sr) if sr > 0 else 0.0
    return raw, sr, duration_s


_KOKORO_PIPELINE_CACHE: dict[tuple[str, str], Any] = {}
_WHISPER_MODEL_CACHE: dict[tuple[str, str, bool], Any] = {}


def compute_word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute token-level word error rate (WER) on lowercased alphanumeric words."""
    ref_words = re.findall(
        r"[a-z0-9']+", _normalize_unicode_punct(reference or "").lower()
    )
    hyp_words = re.findall(
        r"[a-z0-9']+", _normalize_unicode_punct(hypothesis or "").lower()
    )
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    m, n = len(ref_words), len(hyp_words)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        rw = ref_words[i - 1]
        for j in range(1, n + 1):
            cost = 0 if rw == hyp_words[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n] / float(m)


class TTSAdapter:
    """Base interface for converting text utterances into 16 kHz audio."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config

    def synthesize(self, text: str, speaker: str = "assistant") -> AudioUtterance:
        raise NotImplementedError


class OffTTSAdapter(TTSAdapter):
    def synthesize(self, text: str, speaker: str = "assistant") -> AudioUtterance:
        return AudioUtterance(
            speaker=speaker,
            text=text,
            sample_rate=self.config.sample_rate,
            duration_s=0.0,
            pcm_bytes=b"",
            metadata={"tts_backend": "off"},
        )


class EstimatedTTSAdapter(TTSAdapter):
    """Fast, deterministic speaking-duration TTS for CPU tests and ablations."""

    def synthesize(self, text: str, speaker: str = "assistant") -> AudioUtterance:
        cleaned = (text or "").strip()
        if not cleaned:
            return AudioUtterance(
                speaker=speaker,
                text="",
                sample_rate=self.config.sample_rate,
                duration_s=0.0,
                pcm_bytes=b"",
                metadata={"tts_backend": "estimated"},
            )
        n_words = len(cleaned.split())
        duration_s = self.config.base_overhead_s + (
            n_words / self.config.words_per_second
        )
        pcm = _make_silence_pcm(duration_s, self.config.sample_rate)
        return AudioUtterance(
            speaker=speaker,
            text=cleaned,
            sample_rate=self.config.sample_rate,
            duration_s=round(duration_s, 4),
            pcm_bytes=pcm,
            metadata={"tts_backend": "estimated", "n_words": n_words},
        )


def _resolve_audio_device(min_free_gb: float = 1.5) -> str:
    configured = os.environ.get("INTERACTIVEWORLD_AUDIO_DEVICE", "auto").strip().lower()
    if configured in ("cpu", "cuda"):
        return configured
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        if free_bytes >= int(min_free_gb * 1e9):
            return "cuda"
    except Exception:
        return "cpu"
    return "cpu"


class KokoroTTSAdapter(TTSAdapter):
    """Local neural TTS backed by Kokoro-82M (lazy-imported)."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__(config)
        self._pipeline: Any = None
        self._device: str = ""

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is None:
            import inspect

            try:
                from kokoro import KPipeline  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Kokoro TTS requires the 'kokoro' package (pip install kokoro soundfile)"
                ) from exc
            params = inspect.signature(KPipeline.__init__).parameters
            kwargs: dict[str, Any] = {"lang_code": "a"}
            if "repo_id" in params:
                kwargs["repo_id"] = "hexgrad/Kokoro-82M"
            device = ""
            if "device" in params:
                device = _resolve_audio_device()
                kwargs["device"] = device
            cache_key = ("a", device)
            if cache_key not in _KOKORO_PIPELINE_CACHE:
                try:
                    _KOKORO_PIPELINE_CACHE[cache_key] = KPipeline(**kwargs)
                except Exception as exc:
                    if device == "cuda":
                        logging.getLogger(__name__).warning(
                            "Kokoro CUDA load failed (%s: %s); falling back to CPU",
                            type(exc).__name__,
                            exc,
                        )
                        device = "cpu"
                        kwargs["device"] = "cpu"
                        cache_key = ("a", device)
                        if cache_key not in _KOKORO_PIPELINE_CACHE:
                            _KOKORO_PIPELINE_CACHE[cache_key] = KPipeline(**kwargs)
                    else:
                        raise
            self._device = device
            self._pipeline = _KOKORO_PIPELINE_CACHE[cache_key]
        return self._pipeline

    def synthesize(self, text: str, speaker: str = "assistant") -> AudioUtterance:
        cleaned = (text or "").strip()
        if not cleaned:
            return OffTTSAdapter(self.config).synthesize("", speaker=speaker)
        tts_input = prepare_text_for_tts(cleaned, self.config.tts_pronunciation_mode)
        if not tts_input.strip():
            return AudioUtterance(
                speaker=speaker,
                text="",
                sample_rate=24000,
                duration_s=0.0,
                pcm_bytes=b"",
                asr_text="",
                metadata={"tts_backend": "kokoro", "empty_after_sanitize": True},
            )
        import numpy as np  # type: ignore[import-not-found]

        pipeline = self._ensure_pipeline()
        voice = (
            (self.config.human_kokoro_voice or self.config.kokoro_voice)
            if speaker == "human"
            else self.config.kokoro_voice
        )
        speed = (
            self.config.human_kokoro_speed
            if speaker == "human"
            else self.config.kokoro_speed
        )
        chunks = [
            audio
            for _, _, audio in pipeline(tts_input, voice=voice, speed=speed)
            if audio is not None
        ]
        if not chunks:
            return EstimatedTTSAdapter(self.config).synthesize(cleaned, speaker=speaker)
        np_chunks = [
            chunk.detach().cpu().numpy() if hasattr(chunk, "detach") else np.asarray(chunk)
            for chunk in chunks
        ]
        wav = np.concatenate(np_chunks).astype(np.float32)
        sr = 24000
        nz = np.flatnonzero(np.abs(wav) > 0.002)
        if nz.size > 0:
            pad = int(0.06 * sr)
            wav = wav[max(0, int(nz[0]) - pad) : min(wav.size, int(nz[-1]) + 1 + pad)]
        pcm16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        duration_s = len(wav) / float(sr)
        meta: dict[str, Any] = {"tts_backend": "kokoro", "voice": voice, "speed": speed}
        if tts_input != cleaned:
            meta["tts_input_text"] = tts_input
        return AudioUtterance(
            speaker=speaker,
            text=cleaned,
            sample_rate=sr,
            duration_s=round(duration_s, 4),
            pcm_bytes=pcm16,
            metadata=meta,
        )


class PiperTTSAdapter(TTSAdapter):
    """Local neural TTS via the lightweight ``piper`` CLI binary."""

    def synthesize(self, text: str, speaker: str = "assistant") -> AudioUtterance:
        cleaned = (text or "").strip()
        if not cleaned:
            return OffTTSAdapter(self.config).synthesize("", speaker=speaker)
        piper_bin = shutil.which("piper")
        if not piper_bin:
            raise RuntimeError("Piper TTS requested but 'piper' binary was not found in PATH")
        if not self.config.piper_model:
            raise RuntimeError("Piper TTS requested but --piper-model path was not provided")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [piper_bin, "--model", self.config.piper_model, "--output_file", str(tmp_path)],
                input=cleaned,
                text=True,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            pcm, sr, dur = _read_wav_pcm(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return AudioUtterance(
            speaker=speaker,
            text=cleaned,
            sample_rate=sr,
            duration_s=round(dur, 4),
            pcm_bytes=pcm,
            metadata={"tts_backend": "piper", "model": self.config.piper_model},
        )


class EspeakTTSAdapter(TTSAdapter):
    """Fallback local TTS via ``espeak-ng`` or ``espeak``."""

    def synthesize(self, text: str, speaker: str = "assistant") -> AudioUtterance:
        cleaned = (text or "").strip()
        if not cleaned:
            return OffTTSAdapter(self.config).synthesize("", speaker=speaker)
        binary = shutil.which("espeak-ng") or shutil.which("espeak")
        if not binary:
            raise RuntimeError(
                "espeak TTS requested but neither 'espeak-ng' nor 'espeak' is in PATH"
            )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [binary, "-w", str(tmp_path), cleaned],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            pcm, sr, dur = _read_wav_pcm(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return AudioUtterance(
            speaker=speaker,
            text=cleaned,
            sample_rate=sr,
            duration_s=round(dur, 4),
            pcm_bytes=pcm,
            metadata={"tts_backend": os.path.basename(binary)},
        )


class AudioTokenizerAdapter:
    """Base interface for encoding/decoding audio for the receiving agent."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config

    def encode(self, utterance: AudioUtterance) -> AudioUtterance:
        return utterance


class OffTokenizerAdapter(AudioTokenizerAdapter):
    pass


class PassthroughTokenizerAdapter(AudioTokenizerAdapter):
    """Preserves raw 16 kHz PCM/WAV for native audio-capable models."""

    def encode(self, utterance: AudioUtterance) -> AudioUtterance:
        utterance.metadata["tokenizer_backend"] = "passthrough"
        return utterance


def _resample_float32_audio(wav: Any, src_sr: int, dst_sr: int) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    if src_sr == dst_sr or getattr(wav, "size", 0) == 0:
        return wav
    try:
        from scipy.signal import resample_poly  # type: ignore[import-not-found]

        g = math.gcd(int(dst_sr), int(src_sr))
        return resample_poly(wav, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)
    except ImportError:
        n_out = max(1, int(round(wav.size * float(dst_sr) / float(src_sr))))
        x_old = np.linspace(0.0, 1.0, num=wav.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, wav).astype(np.float32)


class MimiTokenizerAdapter(AudioTokenizerAdapter):
    """Encodes audio into discrete neural codec tokens via Kyutai Mimi."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__(config)
        self._model: Any = None
        self._extractor: Any = None

    def _ensure_model(self) -> tuple[Any, Any]:
        if self._model is None:
            try:
                from transformers import (  # type: ignore[import-not-found]
                    AutoFeatureExtractor,
                    MimiModel,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "Mimi audio tokenizer requires 'transformers' with MimiModel support"
                ) from exc
            self._extractor = AutoFeatureExtractor.from_pretrained(self.config.mimi_model)
            self._model = MimiModel.from_pretrained(self.config.mimi_model)
            self._model.eval()
        return self._model, self._extractor

    def encode(self, utterance: AudioUtterance) -> AudioUtterance:
        if not utterance.pcm_bytes:
            utterance.audio_tokens = []
            return utterance
        import numpy as np  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        model, extractor = self._ensure_model()
        wav = (
            np.frombuffer(utterance.pcm_bytes, dtype=np.int16).astype(np.float32)
            / 32768.0
        )
        src_sr = int(utterance.sample_rate or DEFAULT_SAMPLE_RATE)
        target_sr = int(getattr(extractor, "sampling_rate", 24000) or 24000)
        wav = _resample_float32_audio(wav, src_sr, target_sr)
        inputs = extractor(
            raw_audio=wav, sampling_rate=target_sr, return_tensors="pt"
        )
        with torch.no_grad():
            codes = model.encode(inputs["input_values"]).audio_codes
        utterance.audio_tokens = codes[0].cpu().tolist()
        utterance.metadata["tokenizer_backend"] = "mimi"
        return utterance


class EncodecTokenizerAdapter(AudioTokenizerAdapter):
    """Encodes audio into discrete neural codec tokens via Meta EnCodec."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__(config)
        self._model: Any = None
        self._processor: Any = None

    def _ensure_model(self) -> tuple[Any, Any]:
        if self._model is None:
            try:
                from transformers import (  # type: ignore[import-not-found]
                    AutoProcessor,
                    EncodecModel,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "EnCodec audio tokenizer requires 'transformers' with EncodecModel"
                ) from exc
            self._processor = AutoProcessor.from_pretrained(self.config.encodec_model)
            self._model = EncodecModel.from_pretrained(self.config.encodec_model)
            self._model.eval()
        return self._model, self._processor

    def encode(self, utterance: AudioUtterance) -> AudioUtterance:
        if not utterance.pcm_bytes:
            utterance.audio_tokens = []
            return utterance
        import numpy as np  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        model, processor = self._ensure_model()
        wav = (
            np.frombuffer(utterance.pcm_bytes, dtype=np.int16).astype(np.float32)
            / 32768.0
        )
        src_sr = int(utterance.sample_rate or DEFAULT_SAMPLE_RATE)
        target_sr = int(
            getattr(processor, "sampling_rate", None)
            or getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 24000)
            or 24000
        )
        wav = _resample_float32_audio(wav, src_sr, target_sr)
        inputs = processor(
            raw_audio=wav, sampling_rate=target_sr, return_tensors="pt"
        )
        with torch.no_grad():
            encoded = model.encode(inputs["input_values"], inputs.get("padding_mask"))
        # Shape: (frames, batch, codebooks, seq) -> flatten frames along time
        codes = encoded.audio_codes[:, 0, :, :].permute(1, 0, 2).reshape(
            encoded.audio_codes.shape[2], -1
        )
        utterance.audio_tokens = codes.cpu().tolist()
        utterance.metadata["tokenizer_backend"] = "encodec"
        return utterance


class WhisperTokenizerAdapter(AudioTokenizerAdapter):
    """Transcribes synthesized speech back to text via local Whisper ASR."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__(config)
        self._model: Any = None
        self._device: str = ""

    def _ensure_model(self) -> Any:
        if self._model is None:
            import inspect

            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Whisper ASR bridge requires 'faster-whisper' (pip install faster-whisper)"
                ) from exc
            download_root = os.environ.get("FASTER_WHISPER_CACHE") or os.path.join(
                os.environ.get("HF_HOME", "/mmfs1/gscratch/krishna/dan29/hf"),
                "faster-whisper",
            )
            local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
            device = _resolve_audio_device()
            compute_type = "float16" if device == "cuda" else "int8"
            params = inspect.signature(WhisperModel.__init__).parameters
            kwargs: dict[str, Any] = {
                "device": device,
                "compute_type": compute_type,
                "download_root": download_root,
            }
            if device == "cpu" and "cpu_threads" in params:
                try:
                    kwargs["cpu_threads"] = max(
                        1, int(os.environ.get("OMP_NUM_THREADS") or 4)
                    )
                except ValueError:
                    kwargs["cpu_threads"] = 4
            if "local_files_only" in params:
                kwargs["local_files_only"] = local_only
            cache_key = (self.config.whisper_model, download_root, local_only, device)
            if cache_key not in _WHISPER_MODEL_CACHE:
                try:
                    _WHISPER_MODEL_CACHE[cache_key] = WhisperModel(
                        self.config.whisper_model, **kwargs
                    )
                except Exception as exc:
                    if device == "cuda":
                        logging.getLogger(__name__).warning(
                            "Whisper CUDA load failed (%s: %s); falling back to CPU",
                            type(exc).__name__,
                            exc,
                        )
                        device = "cpu"
                        kwargs["device"] = "cpu"
                        kwargs["compute_type"] = "int8"
                        if "cpu_threads" in params:
                            try:
                                kwargs["cpu_threads"] = max(
                                    1, int(os.environ.get("OMP_NUM_THREADS") or 4)
                                )
                            except ValueError:
                                kwargs["cpu_threads"] = 4
                        cache_key = (
                            self.config.whisper_model,
                            download_root,
                            local_only,
                            device,
                        )
                        if cache_key not in _WHISPER_MODEL_CACHE:
                            _WHISPER_MODEL_CACHE[cache_key] = WhisperModel(
                                self.config.whisper_model, **kwargs
                            )
                    else:
                        raise
            self._device = device
            self._model = _WHISPER_MODEL_CACHE[cache_key]
        return self._model

    def _transcribe_kwargs(self, model: Any) -> dict[str, Any]:
        import inspect

        try:
            params = inspect.signature(model.transcribe).parameters
        except (TypeError, ValueError):
            return {}
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        candidate: dict[str, Any] = {
            "beam_size": self.config.asr_beam_size,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "vad_filter": False,
        }
        if not self.config.whisper_model.endswith(".en"):
            candidate["language"] = "en"
        if self.config.asr_initial_prompt:
            candidate["initial_prompt"] = self.config.asr_initial_prompt
        if has_var_kw:
            return candidate
        return {k: v for k, v in candidate.items() if k in params}

    def encode(self, utterance: AudioUtterance) -> AudioUtterance:
        if not utterance.pcm_bytes:
            utterance.asr_text = ""
            return utterance
        model = self._ensure_model()
        transcribe_kwargs = self._transcribe_kwargs(model)
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            np = None
        if np is not None:
            wav = (
                np.frombuffer(utterance.pcm_bytes, dtype=np.int16).astype(np.float32)
                / 32768.0
            )
            sr = int(utterance.sample_rate or DEFAULT_SAMPLE_RATE)
            wav = _resample_float32_audio(wav, sr, 16000)
            # Trim leading/trailing near-silence (with 100ms pad) to prevent Whisper
            # end-of-utterance hallucinations (e.g. ". . . . ." or "Yo") on Kokoro tails.
            if wav.size > 0:
                nz = np.flatnonzero(np.abs(wav) > 0.008)
                if nz.size > 0:
                    pad = int(0.10 * 16000)
                    start_i = max(0, int(nz[0]) - pad)
                    end_i = min(wav.size, int(nz[-1]) + 1 + pad)
                    wav = wav[start_i:end_i]
            segments, _ = model.transcribe(wav, **transcribe_kwargs)
            asr_text = " ".join(s.text.strip() for s in segments).strip()
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                utterance.write_wav(tmp_path)
                segments, _ = model.transcribe(str(tmp_path), **transcribe_kwargs)
                asr_text = " ".join(s.text.strip() for s in segments).strip()
            finally:
                tmp_path.unlink(missing_ok=True)
                utterance.wav_path = ""
        asr_text = _TRAILING_DOT_SPAM_RE.sub(".", asr_text).strip()
        if self.config.asr_normalize_acronyms:
            asr_text = normalize_asr_acronyms(asr_text)
        utterance.asr_text = asr_text
        utterance.metadata["tokenizer_backend"] = "whisper"
        return utterance


def build_tts_adapter(config: AudioConfig) -> TTSAdapter:
    adapters: dict[str, type[TTSAdapter]] = {
        "off": OffTTSAdapter,
        "estimated": EstimatedTTSAdapter,
        "kokoro": KokoroTTSAdapter,
        "piper": PiperTTSAdapter,
        "espeak": EspeakTTSAdapter,
    }
    return adapters[config.tts_mode](config)


def build_audio_tokenizer(config: AudioConfig) -> AudioTokenizerAdapter:
    adapters: dict[str, type[AudioTokenizerAdapter]] = {
        "off": OffTokenizerAdapter,
        "passthrough": PassthroughTokenizerAdapter,
        "mimi": MimiTokenizerAdapter,
        "encodec": EncodecTokenizerAdapter,
        "whisper": WhisperTokenizerAdapter,
    }
    return adapters[config.tokenizer_mode](config)


class AudioChannel:
    """Episode-level audio facade coordinating TTS, tokenization, and logging."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        *,
        tts: TTSAdapter | None = None,
        tokenizer: AudioTokenizerAdapter | None = None,
        task_id: str = "",
    ) -> None:
        self.config: AudioConfig = config or AudioConfig()
        self.tts: TTSAdapter = tts or build_tts_adapter(self.config)
        self.tokenizer: AudioTokenizerAdapter = tokenizer or build_audio_tokenizer(
            self.config
        )
        if isinstance(self.tts, EstimatedTTSAdapter) and isinstance(
            self.tokenizer, WhisperTokenizerAdapter
        ):
            raise ValueError(
                "tts_mode='estimated' generates silence and cannot be paired with "
                "real Whisper ASR (tokenizer_mode='whisper'); use a real TTS backend "
                "(e.g. kokoro or piper)"
            )
        self.task_id: str = str(task_id or "")
        self._written_counts: dict[tuple[int, str], int] = {}
        self._save_dir: Path | None = None
        if self.config.save_audio_dir:
            base = Path(self.config.save_audio_dir)
            safe_task_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.task_id).strip("_.")
            if safe_task_id and base.name != safe_task_id:
                self._save_dir = base / safe_task_id
            else:
                self._save_dir = base
        self.records: list[dict[str, Any]] = []
        self.tts_wall_s: float = 0.0
        self.asr_wall_s: float = 0.0
        self.tts_device: str = ""
        self.asr_device: str = ""
        self._aug_call_idx: int = 0

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def process_utterance(
        self,
        text: str,
        *,
        speaker: str,
        tick: int,
        opening: bool = False,
    ) -> AudioUtterance | None:
        """Synthesize and optionally tokenize a spoken utterance."""
        if not self.enabled or not (text or "").strip():
            return None
        if speaker == "human" and not self.config.human_tts:
            return None
        clean_text = (text or "").strip()
        synth_text = text
        aug_meta: dict[str, Any] | None = None
        utt_seed = 0
        aug_cfg: AudioAugConfig | None = None
        if self.config.audio_aug and speaker == "human":
            aug_cfg = self.config.build_audio_aug_config()
            task_crc = zlib.crc32(self.task_id.encode("utf-8")) & 0xFFFFFFFF
            utt_seed = (
                int(self.config.audio_aug_seed) * 1000003
                + task_crc
                + (int(tick) + 17) * 97
                + self._aug_call_idx * 7919
            ) & 0x7FFFFFFF
            self._aug_call_idx += 1
            synth_text, hmeta = inject_hesitation(
                text, aug_cfg, rng=random.Random(utt_seed ^ 0x5A5A)
            )
            aug_meta = {
                "hesitation": hmeta,
                "voice": self.config.human_kokoro_voice or self.config.kokoro_voice,
                "speed": float(self.config.human_kokoro_speed),
            }
        t0 = time.perf_counter()
        utt = self.tts.synthesize(synth_text, speaker=speaker)
        self.tts_wall_s += time.perf_counter() - t0
        if aug_meta is not None:
            if aug_meta["hesitation"].get("applied"):
                utt.metadata["hesitation_text"] = synth_text
                utt.text = clean_text
            if utt.pcm_bytes and aug_cfg is not None:
                aug_pcm, nmeta = augment_pcm16(
                    utt.pcm_bytes, utt.sample_rate, aug_cfg, seed=utt_seed
                )
                utt.pcm_bytes = aug_pcm
                aug_meta.update(nmeta)
            else:
                aug_meta["applied"] = bool(aug_meta["hesitation"].get("applied"))
        tts_dev = str(getattr(self.tts, "_device", "") or "")
        if tts_dev:
            self.tts_device = tts_dev
        t1 = time.perf_counter()
        utt = self.tokenizer.encode(utt)
        self.asr_wall_s += time.perf_counter() - t1
        if aug_meta is not None:
            partial_applied = False
            partial_frac: float | None = None
            if (
                self.config.audio_aug_partial_prob > 0.0
                and utt.asr_text is not None
                and len(utt.asr_text.split()) >= 4
            ):
                p_rng = random.Random(utt_seed ^ 0xA5A5)
                if p_rng.random() < self.config.audio_aug_partial_prob:
                    partial_frac = round(p_rng.uniform(0.45, 0.85), 3)
                    aug_meta["full_asr_text"] = utt.asr_text
                    utt.asr_text = simulate_streaming_prefix(
                        utt.asr_text, partial_frac
                    )
                    partial_applied = True
            aug_meta["partial_asr_applied"] = partial_applied
            aug_meta["partial_asr_fraction"] = partial_frac
            if partial_applied or aug_meta["hesitation"].get("applied"):
                aug_meta["applied"] = True
            utt.metadata["audio_aug"] = aug_meta
        asr_dev = str(getattr(self.tokenizer, "_device", "") or "")
        if asr_dev:
            self.asr_device = asr_dev
        rec_tick = -1 if opening else int(tick)
        wav_path_str = ""
        if self._save_dir is not None and utt.pcm_bytes:
            key = (rec_tick, speaker)
            n = self._written_counts.get(key, 0) + 1
            self._written_counts[key] = n
            if opening:
                filename = (
                    f"opening_{speaker}.wav"
                    if n == 1
                    else f"opening_{speaker}_{n}.wav"
                )
            else:
                filename = (
                    f"tick{rec_tick:04d}_{speaker}.wav"
                    if n == 1
                    else f"tick{rec_tick:04d}_{speaker}_{n}.wav"
                )
            out_file = self._save_dir / filename
            utt.write_wav(out_file)
            wav_path_str = str(out_file)
        record = {"tick": rec_tick, **utt.summary_dict()}
        if aug_meta is not None:
            record["audio_aug"] = dict(aug_meta)
        if opening:
            record["channel"] = "opening"
        if utt.asr_text is not None:
            record["asr_wer"] = round(
                compute_word_error_rate(utt.text, utt.asr_text), 4
            )
        if wav_path_str:
            record["wav_path"] = wav_path_str
        self.records.append(record)
        return utt

    def process_native_audio(
        self,
        text: str,
        *,
        pcm_bytes: bytes,
        sample_rate: int = 24000,
        speaker: str = "assistant",
        tick: int,
    ) -> AudioUtterance | None:
        """Record native model-generated PCM16 audio without running TTS or ASR."""
        if not self.enabled or not pcm_bytes:
            return None
        sr = int(sample_rate) if int(sample_rate) > 0 else 24000
        duration_s = round(len(pcm_bytes) / (2.0 * float(sr)), 4)
        utt = AudioUtterance(
            speaker=speaker,
            text=str(text or ""),
            sample_rate=sr,
            duration_s=duration_s,
            pcm_bytes=bytes(pcm_bytes),
            metadata={"tts_mode": "native_realtime"},
        )
        wav_path_str = ""
        if self._save_dir is not None:
            key = (int(tick), speaker)
            n = self._written_counts.get(key, 0) + 1
            self._written_counts[key] = n
            filename = (
                f"tick{int(tick):04d}_{speaker}.wav"
                if n == 1
                else f"tick{int(tick):04d}_{speaker}_{n}.wav"
            )
            out_file = self._save_dir / filename
            utt.write_wav(out_file)
            wav_path_str = str(out_file)
        record = {"tick": int(tick), **utt.summary_dict()}
        if utt.asr_text is not None:
            record["asr_wer"] = round(
                compute_word_error_rate(utt.text, utt.asr_text), 4
            )
        if wav_path_str:
            record["wav_path"] = wav_path_str
        self.records.append(record)
        return utt

    def note_barge_in_truncation(
        self,
        *,
        tick: int,
        speaker: str,
        played_fraction: float,
        cancelled: bool = False,
    ) -> None:
        """Update the matching audio record when an in-flight utterance is truncated or cancelled."""
        frac = max(0.0, min(1.0, float(played_fraction)))
        for rec in reversed(self.records):
            if int(rec.get("tick", -1)) == int(tick) and rec.get("speaker") == speaker:
                orig_dur = float(rec.get("duration_s", 0.0) or 0.0)
                rec["played_fraction"] = round(frac, 4)
                rec["played_duration_s"] = round(orig_dur * frac, 3)
                rec["truncated_by_barge_in"] = not cancelled and frac < 1.0
                if cancelled or frac <= 0.0:
                    rec["cancelled_before_playback"] = True
                return

    def summary(self) -> dict[str, Any]:
        asst = [r for r in self.records if r["speaker"] == "assistant"]
        played_asst = [r for r in asst if not r.get("cancelled_before_playback")]
        hum = [r for r in self.records if r["speaker"] == "human"]
        played_hum = [r for r in hum if not r.get("cancelled_before_playback")]
        total_asst_s = sum(
            float(r.get("played_duration_s", r["duration_s"])) for r in played_asst
        )
        total_asst_synth_s = sum(float(r["duration_s"]) for r in asst)
        total_hum_s = sum(
            float(r.get("played_duration_s", r["duration_s"])) for r in played_hum
        )
        total_hum_synth_s = sum(float(r["duration_s"]) for r in hum)
        wer_vals = [
            compute_word_error_rate(str(r.get("text") or ""), str(r["asr_text"]))
            for r in self.records
            if r.get("asr_text") is not None and not r.get("cancelled_before_playback")
        ]
        out: dict[str, Any] = {
            "tts_mode": self.config.tts_mode,
            "tokenizer_mode": self.config.tokenizer_mode,
            "sample_rate": (
                int(self.records[0]["sample_rate"])
                if self.records and "sample_rate" in self.records[0]
                else self.config.sample_rate
            ),
            "assistant_utterances": len(played_asst),
            "total_assistant_speech_s": round(total_asst_s, 3),
            "mean_assistant_speech_s": (
                round(total_asst_s / len(played_asst), 3) if played_asst else 0.0
            ),
            "human_utterances": len(played_hum),
            "total_human_speech_s": round(total_hum_s, 3),
        }
        cancelled_asst = len(asst) - len(played_asst)
        if any(
            r.get("truncated_by_barge_in") or r.get("cancelled_before_playback")
            for r in asst
        ):
            out["total_assistant_synthesized_s"] = round(total_asst_synth_s, 3)
            out["cancelled_assistant_utterances"] = cancelled_asst
        cancelled_hum = len(hum) - len(played_hum)
        if any(
            r.get("truncated_by_barge_in") or r.get("cancelled_before_playback")
            for r in hum
        ):
            out["total_human_synthesized_s"] = round(total_hum_synth_s, 3)
            out["cancelled_human_utterances"] = cancelled_hum
        if wer_vals:
            out["mean_asr_wer"] = round(sum(wer_vals) / len(wer_vals), 4)
        out["tts_wall_s"] = round(self.tts_wall_s, 3)
        out["asr_wall_s"] = round(self.asr_wall_s, 3)
        out["tts_device"] = self.tts_device
        out["asr_device"] = self.asr_device
        if self.config.audio_aug:
            aug_recs = [
                r["audio_aug"]
                for r in self.records
                if isinstance(r.get("audio_aug"), dict)
            ]
            snrs = [
                float(a["actual_snr_db"])
                for a in aug_recs
                if isinstance(a.get("actual_snr_db"), (int, float))
            ]
            out["audio_aug"] = {
                "enabled": True,
                "held_out_voices": bool(self.config.audio_aug_held_out_voices),
                "human_voice": self.config.human_kokoro_voice or self.config.kokoro_voice,
                "human_speed": round(float(self.config.human_kokoro_speed), 3),
                "utterances_augmented": sum(1 for a in aug_recs if a.get("applied")),
                "utterances_total": len(aug_recs),
                "hesitations_injected": sum(
                    1
                    for a in aug_recs
                    if isinstance(a.get("hesitation"), dict)
                    and a["hesitation"].get("applied")
                ),
                "total_dropouts": sum(int(a.get("n_dropouts") or 0) for a in aug_recs),
                "partial_asr_applied": sum(
                    1 for a in aug_recs if a.get("partial_asr_applied")
                ),
                "mean_actual_snr_db": (
                    round(sum(snrs) / len(snrs), 3) if snrs else None
                ),
                "min_actual_snr_db": round(min(snrs), 3) if snrs else None,
                "max_actual_snr_db": round(max(snrs), 3) if snrs else None,
            }
        return out

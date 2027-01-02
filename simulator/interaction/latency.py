# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Real-time simulation clock and asynchronous assistant latency layer.

Separates simulation time from wall-clock assistant inference latency (and future
TTS speaking duration). When enabled (``mode`` in ``{"fixed", "measured"}``):

* Assistant responses generated at ``sim_time_s`` with delay ``delay_s`` are
  buffered in-flight until ``deliver_at_s = sim_time_s + delay_s``.
* While an assistant response is in flight, the human continues executing queued
  or default (e.g. WATCH) actions; each executed action advances ``sim_time_s``
  by its rendered physical duration ``max(min_action_duration_s, frames / render_fps)``.
* If the human has no action to execute while waiting for an in-flight response,
  ``sim_time_s`` advances to ``deliver_at_s`` (counted as idle wait time).
* When ``mode == "off"`` (the default), the loop behaves identically to the
  original synchronous InteractiveBench protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

LATENCY_MODES: tuple[str, ...] = ("off", "fixed", "measured", "token_rate")
HUMAN_REACTION_MODES: tuple[str, ...] = ("off", "fixed", "measured", "persona")
ROLE_MODES: tuple[str, ...] = ("wearable_assistant", "embodied_assistant")
SUPERVISOR_VIEWS: tuple[str, ...] = ("tpv", "fpv", "both")
ASSISTANT_OBJECT_INTERFACES: tuple[str, ...] = ("full_ids", "nl_id_free")
DEFAULT_RENDER_FPS: float = 12.0
DEFAULT_MIN_ACTION_DURATION_S: float = 0.5
DEFAULT_FIXED_DELAY_S: float = 2.0
DEFAULT_TOKEN_RATE_TTFT_S: float = 0.20
DEFAULT_TOKEN_RATE_TPS: float = 60.0
DEFAULT_REPLY_WINDOW_S: tuple[float, float] = (1.0, 5.0)
DEFAULT_URGENT_WINDOW_S: tuple[float, float] = (0.5, 2.0)


def piecewise_latency_score(
    delay_s: float,
    full_credit_s: float = 1.0,
    zero_credit_s: float = 5.0,
) -> float:
    """Piecewise-linear timeliness score q_L(delta; a, b) in [0, 100].

    Returns 100.0 when ``delay_s <= full_credit_s``, 0.0 when
    ``delay_s >= zero_credit_s``, and linearly interpolates in between.
    """
    delay = max(0.0, float(delay_s))
    a = float(full_credit_s)
    b = float(zero_credit_s)
    if b <= a:
        return 100.0 if delay <= a else 0.0
    if delay <= a:
        return 100.0
    if delay >= b:
        return 0.0
    return 100.0 * (b - delay) / (b - a)


@dataclass(frozen=True)
class LatencyConfig:
    """Configuration for real-time simulation clock and assistant latency."""

    mode: str = "off"
    fixed_delay_s: float = DEFAULT_FIXED_DELAY_S
    token_rate_ttft_s: float = DEFAULT_TOKEN_RATE_TTFT_S
    token_rate_tps: float = DEFAULT_TOKEN_RATE_TPS
    latency_scale: float = 1.0
    min_delay_s: float = 0.0
    max_delay_s: float = 0.0
    render_fps: float = DEFAULT_RENDER_FPS
    min_action_duration_s: float = DEFAULT_MIN_ACTION_DURATION_S
    max_sim_time_s: float = 0.0
    barge_in: bool = False
    simultaneous_talk_over: bool = False
    speech_onset_pause: bool = False
    streaming_speech: bool = False
    streaming_chunk_s: float = 1.5
    streaming_word_by_word: bool = False
    streaming_words_per_step: int = 1
    streaming_idle_words_per_step: int = 0
    human_reaction_mode: str = "off"
    human_reaction_s: float = 0.0
    human_reaction_urgent_s: float = 0.0
    human_reaction_scale: float = 1.0
    human_reaction_min_s: float = 0.0
    human_reaction_max_s: float = 5.0
    action_chunk_s: float = 0.0
    manip_chunk_s: float = 0.0
    assistant_poll_interval_s: float = 0.0
    assistant_self_abort: bool = False
    assistant_abort_min_frames: int = 1
    role_mode: str = "wearable_assistant"
    supervisor_view: str = "tpv"
    assistant_object_interface: str = "full_ids"
    reply_window_s: tuple[float, float] = DEFAULT_REPLY_WINDOW_S
    urgent_window_s: tuple[float, float] = DEFAULT_URGENT_WINDOW_S

    def __post_init__(self) -> None:
        if self.mode not in LATENCY_MODES:
            raise ValueError(
                f"invalid latency mode {self.mode!r}; expected one of {LATENCY_MODES}"
            )
        if self.human_reaction_mode not in HUMAN_REACTION_MODES:
            raise ValueError(
                f"invalid human_reaction_mode {self.human_reaction_mode!r}; "
                f"expected one of {HUMAN_REACTION_MODES}"
            )
        if self.role_mode not in ROLE_MODES:
            raise ValueError(
                f"invalid role_mode {self.role_mode!r}; expected one of {ROLE_MODES}"
            )
        if self.supervisor_view not in SUPERVISOR_VIEWS:
            raise ValueError(
                f"invalid supervisor_view {self.supervisor_view!r}; expected one of {SUPERVISOR_VIEWS}"
            )
        if self.assistant_object_interface not in ASSISTANT_OBJECT_INTERFACES:
            raise ValueError(
                f"invalid assistant_object_interface {self.assistant_object_interface!r}; "
                f"expected one of {ASSISTANT_OBJECT_INTERFACES}"
            )
        for name in (
            "fixed_delay_s",
            "token_rate_ttft_s",
            "token_rate_tps",
            "latency_scale",
            "min_delay_s",
            "max_delay_s",
            "render_fps",
            "min_action_duration_s",
            "max_sim_time_s",
            "action_chunk_s",
            "manip_chunk_s",
            "assistant_poll_interval_s",
            "streaming_chunk_s",
            "human_reaction_s",
            "human_reaction_urgent_s",
            "human_reaction_scale",
            "human_reaction_min_s",
            "human_reaction_max_s",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if (
            self.human_reaction_s < 0.0
            or self.human_reaction_urgent_s < 0.0
            or self.human_reaction_scale < 0.0
        ):
            raise ValueError(
                "human_reaction_s, human_reaction_urgent_s, and human_reaction_scale must be >= 0"
            )
        if self.human_reaction_min_s < 0.0 or self.human_reaction_max_s < 0.0:
            raise ValueError("human_reaction_min_s and human_reaction_max_s must be >= 0")
        if (
            self.human_reaction_max_s > 0.0
            and self.human_reaction_max_s < self.human_reaction_min_s
        ):
            raise ValueError("human_reaction_max_s must be >= human_reaction_min_s")
        if self.fixed_delay_s < 0.0:
            raise ValueError("fixed_delay_s must be >= 0")
        if self.token_rate_ttft_s < 0.0:
            raise ValueError("token_rate_ttft_s must be >= 0")
        if self.token_rate_tps <= 0.0:
            raise ValueError("token_rate_tps must be > 0")
        if self.latency_scale < 0.0:
            raise ValueError("latency_scale must be >= 0")
        if self.min_delay_s < 0.0 or self.max_delay_s < 0.0:
            raise ValueError("min_delay_s and max_delay_s must be >= 0")
        if self.max_delay_s > 0.0 and self.max_delay_s < self.min_delay_s:
            raise ValueError("max_delay_s must be >= min_delay_s when set")
        if self.render_fps <= 0.0:
            raise ValueError("render_fps must be > 0")
        if self.min_action_duration_s < 0.0:
            raise ValueError("min_action_duration_s must be >= 0")
        if self.max_sim_time_s < 0.0:
            raise ValueError("max_sim_time_s must be >= 0")
        if self.action_chunk_s < 0.0:
            raise ValueError("action_chunk_s must be >= 0")
        if self.manip_chunk_s < 0.0:
            raise ValueError("manip_chunk_s must be >= 0")
        if self.assistant_poll_interval_s < 0.0:
            raise ValueError("assistant_poll_interval_s must be >= 0")
        if int(self.assistant_abort_min_frames) < 1:
            raise ValueError("assistant_abort_min_frames must be >= 1")
        if self.streaming_chunk_s <= 0.0:
            raise ValueError("streaming_chunk_s must be > 0")
        if int(self.streaming_words_per_step) < 1:
            raise ValueError("streaming_words_per_step must be >= 1")
        if int(self.streaming_idle_words_per_step) < 0:
            raise ValueError("streaming_idle_words_per_step must be >= 0")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @classmethod
    def from_namespace(cls, args: Any) -> LatencyConfig:
        """Build a LatencyConfig from an argparse.Namespace with safe defaults."""
        if args is None:
            return cls()
        mode = str(getattr(args, "latency_mode", "off") or "off").strip().lower()
        return cls(
            mode=mode,
            fixed_delay_s=float(
                getattr(args, "fixed_latency_s", DEFAULT_FIXED_DELAY_S)
                if getattr(args, "fixed_latency_s", None) is not None
                else DEFAULT_FIXED_DELAY_S
            ),
            token_rate_ttft_s=float(
                getattr(args, "token_rate_ttft_s", DEFAULT_TOKEN_RATE_TTFT_S)
                if getattr(args, "token_rate_ttft_s", None) is not None
                else DEFAULT_TOKEN_RATE_TTFT_S
            ),
            token_rate_tps=float(
                getattr(args, "token_rate_tps", DEFAULT_TOKEN_RATE_TPS)
                if getattr(args, "token_rate_tps", None) is not None
                else DEFAULT_TOKEN_RATE_TPS
            ),
            latency_scale=float(
                getattr(args, "latency_scale", 1.0)
                if getattr(args, "latency_scale", None) is not None
                else 1.0
            ),
            min_delay_s=float(getattr(args, "min_latency_s", 0.0) or 0.0),
            max_delay_s=float(getattr(args, "max_latency_s", 0.0) or 0.0),
            render_fps=float(
                getattr(args, "render_fps", DEFAULT_RENDER_FPS) or DEFAULT_RENDER_FPS
            ),
            min_action_duration_s=float(
                getattr(args, "min_action_duration_s", DEFAULT_MIN_ACTION_DURATION_S)
                if getattr(args, "min_action_duration_s", None) is not None
                else DEFAULT_MIN_ACTION_DURATION_S
            ),
            max_sim_time_s=float(getattr(args, "max_sim_time_s", 0.0) or 0.0),
            barge_in=bool(getattr(args, "barge_in", False)),
            simultaneous_talk_over=bool(getattr(args, "simultaneous_talk_over", False)),
            speech_onset_pause=bool(getattr(args, "speech_onset_pause", False)),
            streaming_speech=bool(getattr(args, "streaming_speech", False)),
            streaming_chunk_s=float(
                getattr(args, "streaming_chunk_s", 1.5)
                if getattr(args, "streaming_chunk_s", None) is not None
                else 1.5
            ),
            streaming_word_by_word=bool(getattr(args, "streaming_word_by_word", False)),
            streaming_words_per_step=int(
                getattr(args, "streaming_words_per_step", 1) or 1
            ),
            streaming_idle_words_per_step=int(
                getattr(args, "streaming_idle_words_per_step", 0) or 0
            ),
            human_reaction_mode=str(
                getattr(args, "human_reaction_mode", "off") or "off"
            )
            .strip()
            .lower(),
            human_reaction_s=float(getattr(args, "human_reaction_s", 0.0) or 0.0),
            human_reaction_urgent_s=float(
                getattr(args, "human_reaction_urgent_s", 0.0) or 0.0
            ),
            human_reaction_scale=float(
                getattr(args, "human_reaction_scale", 1.0)
                if getattr(args, "human_reaction_scale", None) is not None
                else 1.0
            ),
            human_reaction_min_s=float(
                getattr(args, "human_reaction_min_s", 0.0) or 0.0
            ),
            human_reaction_max_s=float(
                getattr(args, "human_reaction_max_s", 5.0)
                if getattr(args, "human_reaction_max_s", None) is not None
                else 5.0
            ),
            action_chunk_s=float(getattr(args, "action_chunk_s", 0.0) or 0.0),
            manip_chunk_s=float(getattr(args, "manip_chunk_s", 0.0) or 0.0),
            assistant_poll_interval_s=float(
                getattr(args, "assistant_poll_interval_s", 0.0) or 0.0
            ),
            assistant_self_abort=bool(getattr(args, "assistant_self_abort", False)),
            assistant_abort_min_frames=int(
                getattr(args, "assistant_abort_min_frames", 1) or 1
            ),
            role_mode=str(
                getattr(args, "role_mode", "wearable_assistant") or "wearable_assistant"
            )
            .strip()
            .lower(),
            supervisor_view=str(getattr(args, "supervisor_view", "tpv") or "tpv")
            .strip()
            .lower(),
            assistant_object_interface=str(
                getattr(args, "assistant_object_interface", None) or "full_ids"
            )
            .strip()
            .lower(),
        )


@dataclass
class InFlightResponse:
    """An assistant response generated at ``dispatched_at_s`` awaiting delivery."""

    dispatched_at_tick: int
    dispatched_at_s: float
    inference_latency_s: float
    speech_duration_s: float
    deliver_at_s: float
    a_out: dict[str, Any]
    raw: str = ""
    decision_raw: str = ""
    turn_metadata: dict[str, Any] = field(default_factory=dict)
    heard_at_dispatch: str = ""
    n_frames_at_dispatch: int = 0
    audio_utterance: Any = None
    dispatched_msgs: list[dict[str, Any]] | None = None
    actions_elapsed_while_inflight: int = 0
    completed_non_wait_actions_while_inflight: int = 0
    walk_chunks_while_inflight: int = 0
    commands_while_inflight: list[str] = field(default_factory=list)
    early_reaction_commands: list[str] = field(default_factory=list)
    streaming_chunks_delivered: int = 0
    last_abort_check_tick: int = -1
    last_abort_check_cmd_count: int = 0
    last_abort_check_action_count: int = 0
    last_abort_check_walk_chunks: int = 0

    @property
    def total_delay_s(self) -> float:
        return max(0.0, self.deliver_at_s - self.dispatched_at_s)

    @property
    def speech_onset_s(self) -> float:
        return self.dispatched_at_s + self.inference_latency_s

    @property
    def onset_latency_s(self) -> float:
        return max(0.0, self.inference_latency_s)

    def played_fraction(self, sim_time_s: float) -> float:
        """Fraction [0, 1] of TTS speech playback completed by ``sim_time_s``.

        Provides a playback-aligned speech hook for Step 2 (audio/TTS barge-in).
        """
        speech_start_s = self.dispatched_at_s + self.inference_latency_s
        if self.speech_duration_s <= 0.0:
            return 1.0 if sim_time_s >= speech_start_s else 0.0
        if sim_time_s <= speech_start_s:
            return 0.0
        if sim_time_s >= self.deliver_at_s:
            return 1.0
        return (sim_time_s - speech_start_s) / self.speech_duration_s


class SimulationClock:
    """Tracks physical simulation time and buffers in-flight assistant turns."""

    def __init__(self, config: LatencyConfig | None = None) -> None:
        self.config: LatencyConfig = config or LatencyConfig()
        self.sim_time_s: float = 0.0
        self.total_idle_wait_s: float = 0.0
        self.total_action_time_s: float = 0.0
        self.total_human_speech_time_s: float = 0.0
        self.total_human_reaction_time_s: float = 0.0
        self.human_reaction_count: int = 0
        self.total_actions: int = 0
        self.total_walk_chunks: int = 0
        self.total_manip_chunks: int = 0
        self.in_flight: InFlightResponse | None = None
        self.deliveries: list[dict[str, Any]] = []
        self.barge_ins: list[dict[str, Any]] = []
        self.self_aborts: list[dict[str, Any]] = []
        self.superseded: list[dict[str, Any]] = []
        self.talk_overs: list[dict[str, Any]] = []
        self.total_talk_over_s: float = 0.0
        self.streaming_early_reactions: int = 0
        self.last_assistant_poll_s: float = -1e9
        self.assistant_poll_skips: int = 0
        self._last_action_duration_s: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def has_in_flight(self) -> bool:
        return self.in_flight is not None

    def compute_inference_delay_s(
        self,
        measured_gen_s: float,
        *,
        output_tokens: int | None = None,
        raw_text: str = "",
    ) -> float:
        """Compute simulated inference delay in seconds for the configured mode."""
        if self.config.mode == "off":
            return 0.0
        if self.config.mode == "fixed":
            delay = self.config.fixed_delay_s
        elif self.config.mode == "token_rate":
            if (
                output_tokens is not None
                and not isinstance(output_tokens, bool)
                and int(output_tokens) >= 0
            ):
                n_tok = int(output_tokens)
            else:
                words = (raw_text or "").split()
                n_tok = int(round(len(words) * 1.3)) if words else 0
            delay = (
                self.config.token_rate_ttft_s
                + float(n_tok) / self.config.token_rate_tps
            ) * self.config.latency_scale
        else:
            delay = max(0.0, float(measured_gen_s)) * self.config.latency_scale
        if self.config.min_delay_s > 0.0:
            delay = max(delay, self.config.min_delay_s)
        if self.config.max_delay_s > 0.0:
            delay = min(delay, self.config.max_delay_s)
        return delay

    def action_duration_s(self, frame_count: int, *, is_chunk: bool = False) -> float:
        """Convert rendered frame count at ``render_fps`` into physical seconds."""
        rendered_s = max(0, int(frame_count)) / self.config.render_fps
        if is_chunk:
            return rendered_s
        return max(self.config.min_action_duration_s, rendered_s)

    def schedule_response(
        self,
        *,
        tick: int,
        a_out: dict[str, Any],
        measured_gen_s: float,
        speech_duration_s: float = 0.0,
        raw: str = "",
        decision_raw: str = "",
        turn_metadata: dict[str, Any] | None = None,
        heard_at_dispatch: str = "",
        n_frames_at_dispatch: int = 0,
        audio_utterance: Any = None,
        dispatched_msgs: list[dict[str, Any]] | None = None,
        output_tokens: int | None = None,
    ) -> InFlightResponse:
        """Buffer an assistant response to arrive at ``sim_time_s + total_delay``."""
        if self.in_flight is not None:
            raise RuntimeError(
                "cannot schedule a new assistant response while one is already in flight"
            )
        infer_s = self.compute_inference_delay_s(
            measured_gen_s, output_tokens=output_tokens, raw_text=raw
        )
        speech_s = max(0.0, float(speech_duration_s)) if self.enabled else 0.0
        deliver_at = self.sim_time_s + infer_s + speech_s
        item = InFlightResponse(
            dispatched_at_tick=int(tick),
            dispatched_at_s=self.sim_time_s,
            inference_latency_s=infer_s,
            speech_duration_s=speech_s,
            deliver_at_s=deliver_at,
            a_out=dict(a_out),
            raw=raw,
            decision_raw=decision_raw,
            turn_metadata=dict(turn_metadata or {}),
            heard_at_dispatch=heard_at_dispatch,
            n_frames_at_dispatch=int(n_frames_at_dispatch),
            audio_utterance=audio_utterance,
            dispatched_msgs=list(dispatched_msgs) if dispatched_msgs is not None else None,
        )
        self.in_flight = item
        return item

    def is_delivery_ready(self) -> bool:
        """Return True if an in-flight response has reached its delivery timestamp."""
        if self.in_flight is None:
            return False
        return self.sim_time_s + 1e-9 >= self.in_flight.deliver_at_s

    def partial_playback_state(self) -> dict[str, Any] | None:
        """Return detailed word-aligned mid-speech state on the shared clock."""
        if self.in_flight is None or self.is_delivery_ready():
            return None
        item = self.in_flight
        frac = item.played_fraction(self.sim_time_s)
        if frac <= 0.0 or frac >= 1.0:
            return None
        elapsed_s = max(0.0, self.sim_time_s - item.speech_onset_s)
        if item.audio_utterance is not None and hasattr(
            item.audio_utterance, "words_heard_by"
        ):
            prefix, n_heard, n_total = item.audio_utterance.words_heard_by(elapsed_s)
        else:
            words = str(item.a_out.get("say") or "").strip().split()
            n_total = len(words)
            if not words:
                return None
            n_heard = max(1, int(len(words) * frac))
            prefix = " ".join(words[:n_heard])
        if not prefix:
            return None
        return {
            "played_fraction": round(frac, 4),
            "prefix": prefix,
            "n_words_heard": n_heard,
            "total_words": n_total,
            "elapsed_s": round(elapsed_s, 3),
            "speech_duration_s": round(item.speech_duration_s, 3),
        }

    def partial_playback_prefix(self) -> tuple[float, str] | None:
        """Return ``(played_fraction, played_prefix)`` if in-flight TTS is mid-speech.

        Returns ``None`` if nothing is in flight, the assistant is still thinking
        (``played_fraction <= 0``), or playback has already completed.
        """
        state = self.partial_playback_state()
        if state is None:
            return None
        return (float(state["played_fraction"]), str(state["prefix"]))

    def pop_ready_response(self, tick: int) -> tuple[InFlightResponse, dict[str, Any]] | None:
        """Deliver and record the in-flight response if ``sim_time_s >= deliver_at_s``."""
        if not self.is_delivery_ready():
            return None
        assert self.in_flight is not None
        item = self.in_flight
        self.in_flight = None
        staleness_s = max(0.0, self.sim_time_s - item.dispatched_at_s)
        onset_latency_s = (
            item.onset_latency_s if item.speech_duration_s > 0.0 else staleness_s
        )
        mode = str(item.a_out.get("mode") or "silence")
        say_text = str(item.a_out.get("say") or "").strip()
        is_spoken = (mode not in {"silence", "done"}) or (
            mode == "done" and (bool(say_text) or item.speech_duration_s > 0.0)
        )
        window = (
            self.config.urgent_window_s
            if mode in {"error", "errordetection"}
            else self.config.reply_window_s
        )
        timeliness = (
            piecewise_latency_score(onset_latency_s, window[0], window[1])
            if is_spoken
            else None
        )
        completion_timeliness = (
            piecewise_latency_score(staleness_s, window[0], window[1])
            if is_spoken
            else None
        )
        record = {
            "dispatched_at_tick": item.dispatched_at_tick,
            "delivered_at_tick": int(tick),
            "dispatched_at_s": round(item.dispatched_at_s, 3),
            "speech_onset_s": round(item.speech_onset_s, 3),
            "delivered_at_s": round(self.sim_time_s, 3),
            "inference_latency_s": round(item.inference_latency_s, 3),
            "onset_latency_s": round(onset_latency_s, 3),
            "speech_duration_s": round(item.speech_duration_s, 3),
            "staleness_s": round(staleness_s, 3),
            "actions_elapsed_while_inflight": item.actions_elapsed_while_inflight,
            "commands_while_inflight": list(item.commands_while_inflight),
            "mode": mode,
            "spoken": is_spoken,
            "done": bool(item.a_out.get("done")),
            "timeliness_score": round(timeliness, 2) if timeliness is not None else None,
            "completion_timeliness_score": (
                round(completion_timeliness, 2)
                if completion_timeliness is not None
                else None
            ),
        }
        self.deliveries.append(record)
        return item, record

    def advance_for_action(
        self,
        frame_count: int,
        command: str = "",
        *,
        is_chunk: bool = False,
        chunk_kind: str = "walk",
    ) -> float:
        """Advance simulation clock by an executed human action's physical duration."""
        dt = self.action_duration_s(frame_count, is_chunk=is_chunk)
        self.sim_time_s += dt
        self.total_action_time_s += dt
        if is_chunk:
            if chunk_kind == "manip":
                self.total_manip_chunks += 1
            else:
                self.total_walk_chunks += 1
        else:
            self.total_actions += 1
        self._last_action_duration_s = dt
        if self.in_flight is not None:
            if not is_chunk:
                self.in_flight.actions_elapsed_while_inflight += 1
                if command and not str(command).strip().lower().startswith("[wait]"):
                    self.in_flight.completed_non_wait_actions_while_inflight += 1
            elif chunk_kind == "walk":
                self.in_flight.walk_chunks_while_inflight += 1
            if command:
                self.in_flight.commands_while_inflight.append(command)
        return dt

    def interrupt_in_flight(
        self,
        tick: int,
        *,
        human_say: str,
        reason: str = "human_barge_in",
    ) -> dict[str, Any] | None:
        """Cancel an in-flight assistant turn due to human barge-in.

        Slices the assistant's audio and text at ``played_fraction(sim_time_s)``
        so the listener only receives the played prefix and the assistant learns
        exactly where it was cut off. Returns ``None`` if nothing is in flight
        or playback has already finished.
        """
        if self.in_flight is None or self.is_delivery_ready():
            return None
        item = self.in_flight
        frac = item.played_fraction(self.sim_time_s)
        if frac >= 1.0:
            return None
        if frac > 0.0 and item.speech_duration_s > 0.0 and (item.speech_duration_s * frac) < 0.12:
            frac = 0.0
        self.in_flight = None
        if item.audio_utterance is not None and hasattr(
            item.audio_utterance, "delivered_text"
        ):
            full_text = str(item.audio_utterance.delivered_text() or "").strip()
        else:
            full_text = str(item.a_out.get("say") or "").strip()
        truncated_audio = None
        if item.audio_utterance is not None and hasattr(
            item.audio_utterance, "slice_by_fraction"
        ):
            truncated_audio = item.audio_utterance.slice_by_fraction(frac)
            played_prefix = (
                truncated_audio.delivered_text()
                if hasattr(truncated_audio, "delivered_text")
                else truncated_audio.text
            )
        else:
            words = full_text.split()
            if frac <= 0.0 or not words:
                played_prefix = ""
            else:
                keep = max(1, int(len(words) * frac))
                played_prefix = " ".join(words[:keep])
        played_words = played_prefix.split()
        all_words = full_text.split()
        remainder = (
            " ".join(all_words[len(played_words) :]) if played_words else full_text
        )
        phase = "thinking" if frac <= 0.0 else "speaking"
        mode = str(item.a_out.get("mode") or "silence")
        window = (
            self.config.urgent_window_s
            if mode in {"error", "errordetection"}
            else self.config.reply_window_s
        )
        record = {
            "dispatched_at_tick": item.dispatched_at_tick,
            "interrupted_at_tick": int(tick),
            "dispatched_at_s": round(item.dispatched_at_s, 3),
            "interrupted_at_s": round(self.sim_time_s, 3),
            "speech_duration_s": round(item.speech_duration_s, 4),
            "onset_latency_s": round(item.onset_latency_s, 3),
            "phase": phase,
            "reason": reason,
            "played_fraction": round(frac, 4),
            "played_prefix": played_prefix,
            "cut_off_remainder": remainder,
            "full_text": full_text,
            "human_say": human_say,
            "actions_elapsed_while_inflight": item.actions_elapsed_while_inflight,
        }
        if phase == "speaking":
            record["timeliness_score"] = round(
                piecewise_latency_score(item.onset_latency_s, window[0], window[1]), 2
            )
        if reason == "assistant_superseded":
            self.superseded.append(record)
        else:
            self.barge_ins.append(record)
        return {**record, "truncated_audio": truncated_audio}

    def is_assistant_poll_due(self) -> bool:
        """Return True if the steady-clock assistant poll interval has elapsed."""
        interval = self.config.assistant_poll_interval_s
        if not self.enabled or interval <= 0.0 or self.last_assistant_poll_s < 0.0:
            return True
        return self.sim_time_s + 1e-9 >= self.last_assistant_poll_s + interval

    def next_assistant_poll_s(self) -> float:
        """Return the next steady-clock timestamp at which the assistant should be polled."""
        interval = self.config.assistant_poll_interval_s
        if not self.enabled or interval <= 0.0 or self.last_assistant_poll_s < 0.0:
            return self.sim_time_s
        return max(self.sim_time_s, self.last_assistant_poll_s + interval)

    def note_assistant_polled(self) -> None:
        """Record that the assistant was invoked at the current simulation timestamp."""
        self.last_assistant_poll_s = self.sim_time_s

    def advance_to_next_assistant_poll(self) -> float:
        """Advance simulation clock to the next steady-clock poll when idle."""
        target_s = self.next_assistant_poll_s()
        wait_s = max(0.0, target_s - self.sim_time_s)
        if wait_s > 0.0:
            self.sim_time_s = target_s
            self.total_idle_wait_s += wait_s
        return wait_s

    def abort_in_flight(
        self,
        tick: int,
        *,
        reason: str = "assistant_self_abort",
        superseded_by_say: str = "",
    ) -> dict[str, Any] | None:
        """Abort an in-flight assistant turn mid-way when newer frames nullify its claims."""
        if self.in_flight is None or self.is_delivery_ready():
            return None
        item = self.in_flight
        frac = item.played_fraction(self.sim_time_s)
        if frac >= 1.0:
            return None
        if frac > 0.0 and item.speech_duration_s > 0.0 and (item.speech_duration_s * frac) < 0.12:
            frac = 0.0
        self.in_flight = None
        if item.audio_utterance is not None and hasattr(
            item.audio_utterance, "delivered_text"
        ):
            full_text = str(item.audio_utterance.delivered_text() or "").strip()
        else:
            full_text = str(item.a_out.get("say") or "").strip()
        truncated_audio = None
        if item.audio_utterance is not None and hasattr(
            item.audio_utterance, "slice_by_fraction"
        ):
            truncated_audio = item.audio_utterance.slice_by_fraction(frac)
            played_prefix = (
                truncated_audio.delivered_text()
                if hasattr(truncated_audio, "delivered_text")
                else truncated_audio.text
            )
        else:
            words = full_text.split()
            if frac <= 0.0 or not words:
                played_prefix = ""
            else:
                keep = max(1, int(len(words) * frac))
                played_prefix = " ".join(words[:keep])
        played_words = played_prefix.split()
        all_words = full_text.split()
        remainder = (
            " ".join(all_words[len(played_words) :]) if played_words else full_text
        )
        phase = "thinking" if frac <= 0.0 else "speaking"
        mode = str(item.a_out.get("mode") or "silence")
        window = (
            self.config.urgent_window_s
            if mode in {"error", "errordetection"}
            else self.config.reply_window_s
        )
        record = {
            "dispatched_at_tick": item.dispatched_at_tick,
            "aborted_at_tick": int(tick),
            "dispatched_at_s": round(item.dispatched_at_s, 3),
            "aborted_at_s": round(self.sim_time_s, 3),
            "speech_duration_s": round(item.speech_duration_s, 4),
            "onset_latency_s": round(item.onset_latency_s, 3),
            "phase": phase,
            "reason": reason,
            "played_fraction": round(frac, 4),
            "played_prefix": played_prefix,
            "dropped_remainder": remainder,
            "full_text": full_text,
            "superseded_by_say": str(superseded_by_say or ""),
            "actions_elapsed_while_inflight": item.actions_elapsed_while_inflight,
        }
        if phase == "speaking":
            record["timeliness_score"] = round(
                piecewise_latency_score(item.onset_latency_s, window[0], window[1]), 2
            )
        self.self_aborts.append(record)
        return {**record, "truncated_audio": truncated_audio}

    def advance_for_idle_wait(self) -> float:
        """Advance simulation clock to ``in_flight.deliver_at_s`` when human is idle."""
        if self.in_flight is None:
            return 0.0
        wait_s = max(0.0, self.in_flight.deliver_at_s - self.sim_time_s)
        if wait_s > 0.0:
            self.sim_time_s = self.in_flight.deliver_at_s
            self.total_idle_wait_s += wait_s
        return wait_s

    def advance_for_streaming_wait(self, *, idle: bool = False) -> float:
        """Advance clock to the next incremental speech chunk or word boundary (or full delivery)."""
        if self.in_flight is None:
            return 0.0
        item = self.in_flight
        if (
            not self.config.streaming_speech
            or item.a_out.get("mode") in {"silence", "done"}
            or not str(item.a_out.get("say") or "").strip()
            or (
                not self.config.streaming_word_by_word
                and item.speech_duration_s <= self.config.streaming_chunk_s
            )
        ):
            return self.advance_for_idle_wait()
        speech_start_s = item.speech_onset_s
        if self.config.streaming_word_by_word:
            elapsed_s = max(0.0, self.sim_time_s - speech_start_s)
            if idle and int(self.config.streaming_idle_words_per_step) > 0:
                words_per_step = int(self.config.streaming_idle_words_per_step)
            else:
                words_per_step = max(1, int(self.config.streaming_words_per_step))
            next_boundary: float | None = None
            if item.audio_utterance is not None and hasattr(
                item.audio_utterance, "next_word_boundary_s"
            ):
                next_boundary = item.audio_utterance.next_word_boundary_s(
                    elapsed_s, words_per_step=words_per_step
                )
            else:
                words = str(item.a_out.get("say") or "").strip().split()
                if words and item.speech_duration_s > 0.0:
                    step = item.speech_duration_s / float(len(words))
                    k = int(math.floor((elapsed_s + 1e-6) / step)) + words_per_step
                    next_boundary = min(item.speech_duration_s, k * step)
            target_s = (
                min(item.deliver_at_s, speech_start_s + next_boundary)
                if next_boundary is not None
                else item.deliver_at_s
            )
        else:
            first_chunk_s = speech_start_s + self.config.streaming_chunk_s
            if self.sim_time_s < first_chunk_s - 1e-9:
                target_s = min(item.deliver_at_s, first_chunk_s)
            else:
                target_s = min(
                    item.deliver_at_s, self.sim_time_s + self.config.streaming_chunk_s
                )
        wait_s = max(0.0, target_s - self.sim_time_s)
        if wait_s > 0.0:
            self.sim_time_s = target_s
            self.total_idle_wait_s += wait_s
            item.streaming_chunks_delivered += 1
        return wait_s

    def compute_human_reaction_s(
        self,
        measured_human_s: float,
        *,
        persona_speed: float = 1.0,
        urgent: bool = False,
    ) -> float:
        """Compute simulated human cognitive/reaction delay in seconds."""
        if not self.enabled or self.config.human_reaction_mode == "off":
            return 0.0
        mode = self.config.human_reaction_mode
        base_s = (
            self.config.human_reaction_urgent_s
            if (urgent and self.config.human_reaction_urgent_s > 0.0)
            else self.config.human_reaction_s
        )
        if mode == "fixed":
            delay = base_s
        elif mode == "persona":
            base = base_s if base_s > 0.0 else (0.40 if urgent else 0.80)
            spd = max(0.5, float(persona_speed or 1.0))
            delay = base / spd
        else:
            delay = max(0.0, float(measured_human_s)) * self.config.human_reaction_scale
        if self.config.human_reaction_min_s > 0.0:
            delay = max(delay, self.config.human_reaction_min_s)
        if self.config.human_reaction_max_s > 0.0:
            delay = min(delay, self.config.human_reaction_max_s)
        return max(0.0, delay)

    def advance_for_human_reaction(self, reaction_s: float) -> float:
        """Advance simulation clock by the human's cognitive/reaction time."""
        if not self.enabled:
            return 0.0
        dt = max(0.0, float(reaction_s))
        if dt > 0.0:
            self.sim_time_s += dt
            self.total_human_reaction_time_s += dt
            self.human_reaction_count += 1
        return dt

    def record_human_reaction(self, reaction_s: float) -> float:
        """Record an asynchronous human reaction latency without blocking sim_time_s."""
        if not self.enabled:
            return 0.0
        dt = max(0.0, float(reaction_s))
        if dt > 0.0:
            self.total_human_reaction_time_s += dt
            self.human_reaction_count += 1
        return dt

    def record_talk_over(
        self,
        tick: int,
        *,
        human_say: str,
        human_duration_s: float,
    ) -> dict[str, Any] | None:
        """Record true simultaneous talk-over without cancelling in-flight assistant speech."""
        if self.in_flight is None or self.is_delivery_ready():
            return None
        item = self.in_flight
        if (
            str(item.a_out.get("mode") or "silence") == "silence"
            or not str(item.a_out.get("say") or "").strip()
        ):
            return None
        h_start = self.sim_time_s
        h_dur = max(0.0, float(human_duration_s))
        h_end = h_start + h_dur
        a_start = item.speech_onset_s
        a_end = item.deliver_at_s
        ov_start = max(h_start, a_start)
        ov_end = min(h_end, a_end)
        overlap_s = max(0.0, ov_end - ov_start)
        if overlap_s <= 0.0:
            return None
        frac = item.played_fraction(self.sim_time_s)
        state = self.partial_playback_state()
        played_prefix = str(state["prefix"]) if state is not None else ""
        rec = {
            "dispatched_at_tick": item.dispatched_at_tick,
            "tick": int(tick),
            "human_start_s": round(h_start, 3),
            "human_end_s": round(h_end, 3),
            "assistant_start_s": round(a_start, 3),
            "assistant_end_s": round(a_end, 3),
            "overlap_s": round(overlap_s, 3),
            "played_fraction_at_onset": round(frac, 4),
            "played_prefix_at_onset": played_prefix,
            "human_say": str(human_say or ""),
            "assistant_say": str(item.a_out.get("say") or ""),
        }
        self.talk_overs.append(rec)
        self.total_talk_over_s += overlap_s
        return rec

    def advance_for_human_speech(self, speech_duration_s: float) -> float:
        """Advance simulation clock by the human's spoken utterance duration."""
        if not self.enabled:
            return 0.0
        dt = max(0.0, float(speech_duration_s))
        self.sim_time_s += dt
        self.total_human_speech_time_s += dt
        return dt

    def budget_exceeded(self) -> bool:
        """Return True if a real-time simulation budget is set and exhausted."""
        return (
            self.config.max_sim_time_s > 0.0
            and self.sim_time_s >= self.config.max_sim_time_s
        )

    def summary(self) -> dict[str, Any]:
        """Return aggregate latency and simulation-time metrics for reporting."""
        n = len(self.deliveries)
        spoken = [
            d
            for d in self.deliveries
            if (
                bool(d["spoken"])
                if "spoken" in d
                else d.get("mode") not in {"silence", "done"}
            )
        ]
        n_spoken = len(spoken)
        return {
            "latency_mode": self.config.mode,
            **(
                {
                    "token_rate_ttft_s": self.config.token_rate_ttft_s,
                    "token_rate_tps": self.config.token_rate_tps,
                }
                if self.config.mode == "token_rate"
                else {}
            ),
            "render_fps": self.config.render_fps,
            "sim_time_s": round(self.sim_time_s, 3),
            "total_action_time_s": round(self.total_action_time_s, 3),
            "total_human_speech_time_s": round(self.total_human_speech_time_s, 3),
            "total_idle_wait_s": round(self.total_idle_wait_s, 3),
            "total_actions_timed": self.total_actions,
            "total_walk_chunks": self.total_walk_chunks,
            "total_manip_chunks": self.total_manip_chunks,
            "action_chunk_s": self.config.action_chunk_s,
            **(
                {"manip_chunk_s": self.config.manip_chunk_s}
                if self.config.manip_chunk_s > 0.0 or self.total_manip_chunks > 0
                else {}
            ),
            **(
                {
                    "assistant_poll_interval_s": self.config.assistant_poll_interval_s,
                    "assistant_poll_skips": self.assistant_poll_skips,
                }
                if self.config.assistant_poll_interval_s > 0.0
                or self.assistant_poll_skips > 0
                else {}
            ),
            **(
                {
                    "assistant_self_abort_enabled": bool(
                        self.config.assistant_self_abort
                    ),
                    "self_abort_count": len(self.self_aborts),
                }
                if self.config.assistant_self_abort or self.self_aborts
                else {}
            ),
            "deliveries_count": n,
            "spoken_deliveries_count": n_spoken,
            "silent_decisions_count": n - n_spoken,
            "mean_inference_latency_s": (
                round(sum(d["inference_latency_s"] for d in self.deliveries) / n, 3)
                if n
                else 0.0
            ),
            "mean_spoken_inference_latency_s": (
                round(sum(d["inference_latency_s"] for d in spoken) / n_spoken, 3)
                if n_spoken
                else 0.0
            ),
            "mean_staleness_s": (
                round(sum(d["staleness_s"] for d in self.deliveries) / n, 3)
                if n
                else 0.0
            ),
            "mean_actions_while_inflight": (
                round(
                    sum(d["actions_elapsed_while_inflight"] for d in self.deliveries)
                    / n,
                    3,
                )
                if n
                else 0.0
            ),
            "mean_onset_latency_s": (
                round(
                    sum(
                        d.get("onset_latency_s", d["inference_latency_s"])
                        for d in spoken
                    )
                    / n_spoken,
                    3,
                )
                if n_spoken
                else 0.0
            ),
            "mean_timeliness_score": (
                round(sum(d["timeliness_score"] for d in spoken) / n_spoken, 2)
                if n_spoken
                else 100.0
            ),
            "mean_completion_timeliness_score": (
                round(
                    sum(
                        d.get("completion_timeliness_score", d["timeliness_score"])
                        for d in spoken
                    )
                    / n_spoken,
                    2,
                )
                if n_spoken
                else 100.0
            ),
            "max_sim_time_s": self.config.max_sim_time_s,
            "sim_time_budget_exceeded": self.budget_exceeded(),
            "barge_in_enabled": self.config.barge_in,
            "barge_in_count": len(self.barge_ins),
            "mean_barge_in_played_fraction": (
                round(
                    sum(b["played_fraction"] for b in self.barge_ins)
                    / len(self.barge_ins),
                    3,
                )
                if self.barge_ins
                else 0.0
            ),
            **(
                {
                    "streaming_speech_enabled": True,
                    "streaming_word_by_word": bool(self.config.streaming_word_by_word),
                    "streaming_early_reactions": self.streaming_early_reactions,
                }
                if self.config.streaming_speech
                else {}
            ),
            **(
                {
                    "simultaneous_talk_over_enabled": True,
                    "talk_over_count": len(self.talk_overs),
                    "total_talk_over_s": round(self.total_talk_over_s, 3),
                }
                if (self.config.simultaneous_talk_over or self.talk_overs)
                else {}
            ),
            **(
                {
                    "human_reaction_mode": self.config.human_reaction_mode,
                    "total_human_reaction_time_s": round(
                        self.total_human_reaction_time_s, 3
                    ),
                    "mean_human_reaction_s": (
                        round(
                            self.total_human_reaction_time_s
                            / float(self.human_reaction_count),
                            3,
                        )
                        if self.human_reaction_count > 0
                        else 0.0
                    ),
                }
                if (
                    self.config.human_reaction_mode != "off"
                    or self.human_reaction_count > 0
                )
                else {}
            ),
            **(
                {
                    "role_mode": self.config.role_mode,
                    "supervisor_view": self.config.supervisor_view,
                }
                if self.config.role_mode != "wearable_assistant"
                else {}
            ),
            **(
                {"assistant_object_interface": self.config.assistant_object_interface}
                if (
                    self.config.role_mode != "wearable_assistant"
                    or self.config.assistant_object_interface != "full_ids"
                )
                else {}
            ),
        }

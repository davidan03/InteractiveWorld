# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .report import load_transcript, ReportError


VIDEO_MODES = ("off", "failures", "all")
CAPTION_MODES = ("off", "speaker", "full")
_SAFE_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SIM_TIME_RE = re.compile(r"sim_time_s=([0-9]+(?:\.[0-9]+)?)")
_DURATION_S_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)s")
_REQUIRED_VALIDITY_CHECKS = (
    "scene_setup_ok",
    "runtime_complete",
    "trace_complete",
    "frames_usable",
    "assistant_transport_ok",
    "human_executor_ok",
    "simulator_ok",
    "no_material_human_leakage",
)


class VideoError(ValueError):
    """The requested observation video cannot be created safely."""


@dataclass(frozen=True)
class VideoConfig:
    mode: str = "off"
    fps: float = 4.0
    width: int = 1280
    height: int = 720
    captions: str = "speaker"
    ffmpeg: str = "ffmpeg"

    def __post_init__(self) -> None:
        if self.mode not in VIDEO_MODES:
            raise VideoError(f"video mode must be one of {VIDEO_MODES}")
        if self.captions not in CAPTION_MODES:
            raise VideoError(f"caption mode must be one of {CAPTION_MODES}")
        if self.fps <= 0:
            raise VideoError("video fps must be positive")
        if self.fps > 120:
            raise VideoError("video fps must not exceed 120")
        if self.width < 2 or self.height < 2:
            raise VideoError("video resolution must be at least 2x2")
        if self.width % 2 or self.height % 2:
            raise VideoError("video width and height must be even for yuv420p")
        if (
            self.width > 8192
            or self.height > 8192
            or self.width * self.height > 33_177_600
        ):
            raise VideoError("video resolution must not exceed 8K pixel area")
        if not math.isfinite(self.fps):
            raise VideoError("video fps must be finite")
        _validate_ffmpeg_setting(self.ffmpeg)


def add_video_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--video",
        choices=VIDEO_MODES,
        default="off",
        help="create observation videos for no tasks, failed tasks, or all tasks",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=4.0,
        help="playback rate for saved observation frames",
    )
    parser.add_argument(
        "--video-resolution",
        default="1280x720",
        metavar="WIDTHxHEIGHT",
        help="output dimensions; both values must be positive even integers",
    )
    parser.add_argument(
        "--video-captions",
        choices=CAPTION_MODES,
        default="speaker",
        help="off, clipped speaker-prefixed utterances, or full spoken utterances",
    )


def video_config_from_namespace(args: argparse.Namespace) -> VideoConfig:
    resolution = getattr(args, "video_resolution", None)
    if resolution is not None:
        width, height = parse_resolution(str(resolution))
    else:
        width = int(getattr(args, "video_width", 1280))
        height = int(getattr(args, "video_height", 720))
    return VideoConfig(
        mode=str(getattr(args, "video", "off")),
        fps=float(getattr(args, "video_fps", 4.0)),
        width=width,
        height=height,
        captions=str(getattr(args, "video_captions", "speaker")),
        ffmpeg="ffmpeg",
    )


def parse_resolution(value: str) -> tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise VideoError("video resolution must use WIDTHxHEIGHT")
    try:
        width, height = (int(part) for part in parts)
    except ValueError as exc:
        raise VideoError("video resolution must use integer WIDTHxHEIGHT") from exc
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise VideoError("video resolution must contain positive even dimensions")
    return width, height


def build_videos(
    records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    config: VideoConfig,
) -> list[dict[str, Any]]:
    """Create one result row per runner record; one failure never hides the rest."""
    return [build_video(record, output_dir, config) for record in records]


def validate_video_environment(config: VideoConfig) -> None:
    """Fail before simulation when requested video encoding is unavailable."""
    if config.mode != "off":
        _resolve_executable(config.ffmpeg)


def build_video(
    record: Mapping[str, Any], output_dir: str | Path, config: VideoConfig
) -> dict[str, Any]:
    """Post-process real runner artifacts into an MP4 observation video."""
    task_id = str(record.get("task_id") or "")
    tag = str(record.get("tag") or task_id)
    base = {"task_id": task_id, "tag": tag, "mode": config.mode}
    if not task_id:
        return {
            **base,
            "status": "UNAVAILABLE",
            "reason": "runner record has no task_id",
            "path": None,
        }
    if not _SAFE_TAG.fullmatch(tag) or tag in {".", ".."}:
        return {
            **base,
            "status": "UNAVAILABLE",
            "reason": f"unsafe artifact tag: {tag!r}",
            "path": None,
        }
    if not _selected(record, config.mode):
        return {
            **base,
            "status": "SKIPPED",
            "reason": _skip_reason(record, config.mode),
            "path": None,
        }
    artifact_dir = _artifact_dir(record)
    if artifact_dir is None:
        return {
            **base,
            "status": "UNAVAILABLE",
            "reason": "runner record has no artifact_dir",
            "path": None,
        }
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{tag}_observation.mp4"
    try:
        return _encode_video(record, artifact_dir, destination, config, base)
    except (
        OSError,
        ReportError,
        VideoError,
        json.JSONDecodeError,
        subprocess.TimeoutExpired,
    ) as exc:
        return {**base, "status": "UNAVAILABLE", "reason": str(exc), "path": None}


def _encode_video(
    record: Mapping[str, Any],
    artifact_dir: Path,
    destination: Path,
    config: VideoConfig,
    base: Mapping[str, Any],
) -> dict[str, Any]:
    _reject_symlink(destination)
    source = _discover_source(record, artifact_dir)
    if (
        source["kind"] == "existing_mp4"
        and config.captions == "off"
        and source["path"].resolve() == destination
    ):
        return {
            **base,
            "status": "EXISTING",
            "source": "existing_fpv_mp4",
            "path": str(destination),
        }
    command, sidecars, source_kind, frame_count = _prepare_command(
        record, source, destination, config
    )
    completed = _run_ffmpeg(command, config.ffmpeg)
    if completed.returncode != 0:
        reason = completed.stderr.strip()[-1000:] or (
            f"ffmpeg exited {completed.returncode}"
        )
        return _video_error(base, reason, source_kind)
    if not destination.is_file() or destination.stat().st_size == 0:
        return _video_error(
            base, "ffmpeg reported success but produced no video", source_kind
        )
    return {
        **base,
        "status": "CREATED",
        "path": str(destination),
        "source": source_kind,
        "frame_count": frame_count,
        "fps": config.fps,
        "resolution": [config.width, config.height],
        "captions": config.captions,
        "caption_track": (
            "mov_text" if any(path.suffix == ".srt" for path in sidecars) else None
        ),
        "support_files": [str(path) for path in sidecars],
    }


def _run_ffmpeg(
    command: list[str], executable_setting: str
) -> subprocess.CompletedProcess[str]:
    command[0] = _resolve_executable(executable_setting)
    command[1:1] = ["-nostdin", "-loglevel", "error"]
    # Every dynamic value is validated and remains a distinct argv element;
    # no shell is used.
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        shell=False,
        timeout=1200,
    )


def _video_error(base: Mapping[str, Any], reason: str, source: str) -> dict[str, Any]:
    return {
        **base,
        "status": "ERROR",
        "reason": reason,
        "path": None,
        "source": source,
    }


def _selected(record: Mapping[str, Any], mode: str) -> bool:
    if mode == "off":
        return False
    if mode == "all":
        return True
    return _failed(record)


def _failed(record: Mapping[str, Any]) -> bool:
    if record.get("error"):
        return True
    validity = record.get("validity_evidence")
    if not isinstance(validity, Mapping):
        return True
    if set(validity) != set(_REQUIRED_VALIDITY_CHECKS):
        return True
    if any(validity.get(name) is not True for name in _REQUIRED_VALIDITY_CHECKS):
        return True
    native = record.get("native_taskpack_outcome")
    if _native_failed(record, native):
        return True
    release = record.get("release_rubric_outcome")
    adjudicated_status = record.get("release_score_status")
    if adjudicated_status in {"VOID", "UNSCORABLE"}:
        return True
    return bool(
        isinstance(release, Mapping)
        and release.get("status") == "SCORED"
        and release.get("strict_pass") is False
    )


def _native_failed(record: Mapping[str, Any], native: Any) -> bool:
    if not isinstance(native, Mapping):
        return True
    names = (
        "contract_world_success",
        "process_requirements_met",
        "verification_points_met",
        "assistant_declared_done",
        "requires_assistant_done",
    )
    if any(type(native.get(name)) is not bool for name in names):
        return True
    strict = bool(
        native["contract_world_success"]
        and native["process_requirements_met"]
        and native["verification_points_met"]
        and (native["assistant_declared_done"] or not native["requires_assistant_done"])
    )
    if type(native.get("strict_success")) is not bool:
        return True
    if native["strict_success"] != strict or not strict:
        return True
    return not _has_valid_completion(record, native)


def _has_valid_completion(record: Mapping[str, Any], native: Mapping[str, Any]) -> bool:
    task_goal = record.get("task_goal")
    candidates = (
        record.get("progress"),
        task_goal.get("progress") if isinstance(task_goal, Mapping) else None,
        native.get("completion_score"),
    )
    supplied = [value for value in candidates if value is not None]
    if not supplied:
        return False
    if any(
        type(value) not in (int, float)
        or not math.isfinite(float(value))
        or not 0 <= float(value) <= 1
        for value in supplied
    ):
        return False
    numbers = [float(value) for value in supplied]
    return all(value == numbers[0] for value in numbers)


def _skip_reason(record: Mapping[str, Any], mode: str) -> str:
    if mode == "off":
        return "video disabled"
    return "task did not have an explicit failed outcome"


def _artifact_dir(record: Mapping[str, Any]) -> Path | None:
    value = record.get("artifact_dir")
    if isinstance(value, str) and value:
        return Path(value).expanduser().resolve()
    manifest = record.get("manifest")
    tag = record.get("tag")
    if isinstance(manifest, str) and manifest and isinstance(tag, str) and tag:
        path = Path(manifest).expanduser()
        if path.is_absolute() and path.name == f"{tag}_manifest.json":
            return path.resolve().parent
    return None


def _discover_source(record: Mapping[str, Any], artifact_dir: Path) -> dict[str, Any]:
    tag = str(record.get("tag") or "")
    if tag:
        existing = (artifact_dir / f"{tag}_fpv.mp4").resolve()
        _require_within(existing, artifact_dir)
        if existing.is_file() and existing.stat().st_size:
            return {"kind": "existing_mp4", "path": existing}
    io_dir = (artifact_dir / f"{tag}_io").resolve()
    _require_within(io_dir, artifact_dir)
    index_path = (io_dir / "index.json").resolve()
    _require_within(index_path, io_dir)
    if not index_path.is_file():
        raise VideoError(
            "no existing FPV MP4 or saved model-input frames; enable IO capture for observation video"
        )
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index, Mapping):
        raise VideoError(f"IO capture index must be a JSON object: {index_path}")
    frames = _collect_frames(io_dir, index)
    if not frames:
        raise VideoError(f"IO capture contains no readable PNG frames: {index_path}")
    return {"kind": "observation_frames", "path": index_path, "frames": frames}


def _collect_frames(io_dir: Path, index: Mapping[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    turns = index.get("turns")
    if not isinstance(turns, list):
        raise VideoError("IO capture index has no turns array")
    for turn_row in turns:
        if not isinstance(turn_row, Mapping):
            continue
        turn = turn_row.get("turn")
        requests = turn_row.get("requests")
        request = requests[-1] if isinstance(requests, list) and requests else None
        if isinstance(request, Mapping):
            candidates.extend(_request_frames(io_dir, request, turn))
    if not candidates:
        candidates.extend(_human_frames(io_dir, turns))
    return _deduplicate_frames(candidates)


def _request_frames(
    io_dir: Path, request: Mapping[str, Any], turn: Any
) -> list[dict[str, Any]]:
    request_file = request.get("file")
    records: Any = None
    if isinstance(request_file, str) and request_file:
        path = (io_dir / request_file).resolve()
        _require_within(path, io_dir)
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload.get("images") if isinstance(payload, Mapping) else None
    if not isinstance(records, list):
        records = [{"file": name} for name in request.get("images") or ()]
    return _frame_records(io_dir, records, turn)


def _human_frames(io_dir: Path, turns: Sequence[Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for turn_row in turns:
        if not isinstance(turn_row, Mapping):
            continue
        for human_input in turn_row.get("human_inputs") or ():
            if not isinstance(human_input, Mapping):
                continue
            records = human_input.get("frame_records")
            if not isinstance(records, list):
                records = [{"file": name} for name in human_input.get("images") or ()]
            candidates.extend(_frame_records(io_dir, records, turn_row.get("turn")))
    return candidates


_PROVENANCE_TICK_RE = re.compile(r"^tick(\d+):")


def _frame_records(
    io_dir: Path, records: Sequence[Any], turn: Any
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for order, frame in enumerate(records):
        if not isinstance(frame, Mapping) or not isinstance(frame.get("file"), str):
            continue
        path = (io_dir / str(frame["file"])).resolve()
        _require_within(path, io_dir)
        if not path.is_file():
            continue
        prov = frame.get("provenance") if isinstance(frame.get("provenance"), Mapping) else {}
        source = prov.get("source") if isinstance(prov.get("source"), str) else None
        interval = prov.get("interval") if type(prov.get("interval")) is int else None
        frame_index = (
            prov.get("frame_index") if type(prov.get("frame_index")) is int else None
        )
        n_frames_in_interval = (
            prov.get("n_frames") if type(prov.get("n_frames")) is int else None
        )
        px = frame.get("px")
        px_area = (
            int(px[0]) * int(px[1])
            if isinstance(px, (list, tuple))
            and len(px) == 2
            and all(type(v) is int and v > 0 for v in px)
            else 0
        )
        source_tick: int | None = None
        is_prologue: bool | None = None
        if source is not None:
            if source == "start_state" or source.startswith("prologue:"):
                is_prologue = True
            else:
                m_tick = _PROVENANCE_TICK_RE.match(source)
                if m_tick:
                    source_tick = int(m_tick.group(1))
                    is_prologue = False
        frames.append(
            {
                "path": path,
                "turn": turn,
                "global_index": frame.get("global_index"),
                "source": source,
                "interval": interval,
                "frame_index": frame_index,
                "n_frames_in_interval": n_frames_in_interval,
                "px_area": px_area,
                "source_tick": source_tick,
                "is_prologue": is_prologue,
                "content_digest": frame.get("sha256") or frame.get("same_as") or None,
                "digest": frame.get("sha256") or frame.get("same_as") or str(path),
                "order": order,
            }
        )
    idx = 0
    while idx < len(frames):
        iv = frames[idx].get("interval")
        end = idx + 1
        while end < len(frames) and frames[end].get("interval") == iv:
            end += 1
        if type(iv) is int:
            n_expected = frames[idx].get("n_frames_in_interval")
            if (
                type(n_expected) is int
                and n_expected == (end - idx)
                and all(frames[j].get("frame_index") is None for j in range(idx, end))
            ):
                for offset, j in enumerate(range(idx, end)):
                    frames[j]["frame_index"] = offset
        idx = end
    return frames


def _deduplicate_frames(frames: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    seen_digests: dict[str, tuple[Any, ...]] = {}
    sequence = 0
    for frame in frames:
        interval = frame.get("interval")
        frame_index = frame.get("frame_index")
        content_digest = frame.get("content_digest")
        global_index = frame.get("global_index")
        if type(interval) is int and type(frame_index) is int:
            key: tuple[Any, ...] = ("prov", interval, frame_index)
        elif isinstance(content_digest, str) and content_digest:
            key = ("content", content_digest)
        elif type(global_index) is int:
            key = ("global", global_index)
        else:
            key = ("digest", frame.get("digest"))
        existing_key = (
            seen_digests.get(content_digest)
            if isinstance(content_digest, str) and content_digest
            else None
        )
        if key in unique:
            existing = unique[key]
            if int(frame.get("px_area", 0) or 0) > int(existing.get("px_area", 0) or 0):
                existing["path"] = frame["path"]
                existing["px_area"] = frame.get("px_area", 0)
                if content_digest:
                    existing["content_digest"] = content_digest
                    existing["digest"] = frame.get("digest")
                    seen_digests[content_digest] = key
            elif isinstance(content_digest, str) and content_digest:
                seen_digests.setdefault(content_digest, key)
        elif existing_key is not None and existing_key in unique:
            existing = unique[existing_key]
            if type(interval) is int and type(frame_index) is int and existing.get("frame_index") is None:
                existing["interval"] = interval
                existing["frame_index"] = frame_index
            if int(frame.get("px_area", 0) or 0) > int(existing.get("px_area", 0) or 0):
                existing["path"] = frame["path"]
                existing["px_area"] = frame.get("px_area", 0)
        else:
            unique[key] = {**frame, "sequence": sequence}
            if isinstance(content_digest, str) and content_digest:
                seen_digests[content_digest] = key
            sequence += 1
    values = list(unique.values())
    has_provenance = any(
        type(f.get("interval")) is int or f.get("is_prologue") is not None
        for f in values
    )
    if has_provenance:
        def _prov_key(frame: Mapping[str, Any]) -> tuple[int, int, int, int, int, int]:
            is_pro = frame.get("is_prologue")
            interval = frame.get("interval")
            src_tick = frame.get("source_tick")
            turn = frame.get("turn")
            gi = frame.get("global_index")
            f_idx = frame.get("frame_index")
            seq = int(frame.get("sequence", 0) or 0)
            gi_i = int(gi) if type(gi) is int else seq
            fi_i = int(f_idx) if type(f_idx) is int else gi_i
            if is_pro is True:
                return (0, int(interval) if type(interval) is int else -1, 0, fi_i, gi_i, seq)
            if type(src_tick) is int:
                return (
                    1,
                    src_tick,
                    int(interval) if type(interval) is int else 10**9,
                    fi_i,
                    gi_i,
                    seq,
                )
            turn_i = int(turn) if type(turn) is int else 10**9
            return (1, turn_i, int(interval) if type(interval) is int else -1, fi_i, gi_i, seq)

        return sorted(values, key=_prov_key)
    return sorted(
        values,
        key=lambda frame: (
            0 if type(frame.get("global_index")) is int else 1,
            (
                frame.get("global_index")
                if type(frame.get("global_index")) is int
                else frame["sequence"]
            ),
        ),
    )


@dataclass(frozen=True)
class RealtimeTimeline:
    prologue_offset_s: float
    frame_entries: list[tuple[Path, float, float]]
    total_duration_s: float
    assistant_clips: dict[int, list[dict[str, Any]]]
    human_clips: dict[int, list[dict[str, Any]]]
    caption_cues: list[tuple[float, float, str]]
    output_fps: float = 12.0
    opening_clip: dict[str, Any] | None = None


def _parse_sim_time_ref(ref: Any) -> float | None:
    if not isinstance(ref, str) or not ref:
        return None
    match = _SIM_TIME_RE.search(ref)
    if not match:
        return None
    val = float(match.group(1))
    return val if math.isfinite(val) and val >= 0.0 else None


def _is_internal_human_action_event(event: Mapping[str, Any]) -> bool:
    meta = event.get("meta") if isinstance(event.get("meta"), Mapping) else {}
    if meta.get("channel") == "action":
        return True
    if "ok" in meta and "channel" not in meta:
        return True
    text = str(event.get("text") or "").lstrip()
    return text.startswith("<reasoning>") or text.startswith("<action>")


def _load_dialogue_and_eval_for_record(
    record: Mapping[str, Any],
) -> tuple[list[dict[str, Any]] | None, Mapping[str, Any]]:
    artifact_dir = _artifact_dir(record)
    dialogue_events: list[dict[str, Any]] | None = None
    eval_payload: Mapping[str, Any] = record
    if artifact_dir is not None:
        tag = record.get("tag")
        if isinstance(tag, str) and tag:
            dlg_name = record.get("dialogue_log")
            dlg_path = (
                (artifact_dir / str(dlg_name)).resolve()
                if isinstance(dlg_name, str) and dlg_name
                else (artifact_dir / f"{tag}_dialogue.json").resolve()
            )
            try:
                _require_within(dlg_path, artifact_dir)
            except VideoError:
                dlg_path = None  # type: ignore[assignment]
            if dlg_path is not None and dlg_path.is_file():
                try:
                    data = json.loads(dlg_path.read_text(encoding="utf-8"))
                    if isinstance(data, Mapping) and isinstance(data.get("events"), list):
                        dialogue_events = [
                            ev for ev in data["events"] if isinstance(ev, dict)
                        ]
                except (OSError, json.JSONDecodeError):
                    dialogue_events = None
            needs_eval_file = not (
                isinstance(record.get("human_action_trace"), list)
                and isinstance(record.get("counters"), Mapping)
                and record["counters"].get("latency_deliveries") is not None
            )
            if needs_eval_file:
                for suffix in (f"{tag}_taskpack_eval.json", f"{tag}_eval.json"):
                    ev_path = (artifact_dir / suffix).resolve()
                    try:
                        _require_within(ev_path, artifact_dir)
                    except VideoError:
                        continue
                    if ev_path.is_file():
                        try:
                            loaded = json.loads(ev_path.read_text(encoding="utf-8"))
                            if isinstance(loaded, Mapping):
                                merged = dict(record)
                                merged.update(loaded)
                                rec_c = record.get("counters")
                                load_c = loaded.get("counters")
                                if isinstance(rec_c, Mapping) and isinstance(
                                    load_c, Mapping
                                ):
                                    merged["counters"] = {**rec_c, **load_c}
                                elif isinstance(load_c, Mapping):
                                    merged["counters"] = dict(load_c)
                                elif isinstance(rec_c, Mapping):
                                    merged["counters"] = dict(rec_c)
                                eval_payload = merged
                                break
                        except (OSError, json.JSONDecodeError):
                            pass
    return dialogue_events, eval_payload


def build_realtime_timeline(
    frames: Sequence[Mapping[str, Any]],
    dialogue_events: Sequence[Mapping[str, Any]] | None,
    eval_payload: Mapping[str, Any] | None = None,
    *,
    prologue_fps: float = 4.0,
    render_fps: float = 12.0,
    output_fps: float = 12.0,
) -> RealtimeTimeline | None:
    if not frames or not dialogue_events:
        return None
    has_sim_time = any(
        _parse_sim_time_ref(ev.get("ref")) is not None for ev in dialogue_events
    )
    if not has_sim_time:
        return None

    prologue_end_frame = 0
    for ev in dialogue_events:
        if ev.get("tick") is not None:
            fr = ev.get("frame")
            if isinstance(fr, int) and fr >= 0:
                prologue_end_frame = fr
            break

    trace_end_by_tick: dict[int, float] = {}
    if isinstance(eval_payload, Mapping):
        for row in eval_payload.get("human_action_trace") or ():
            if not isinstance(row, Mapping):
                continue
            t_tick = row.get("tick")
            t_sim = row.get("sim_time_s")
            if (
                isinstance(t_tick, int)
                and type(t_sim) in (int, float)
                and math.isfinite(float(t_sim))
            ):
                trace_end_by_tick[t_tick] = max(
                    trace_end_by_tick.get(t_tick, 0.0), float(t_sim)
                )

    frame_sim_t: dict[int, float] = {}
    tick_sim_t: dict[int, float] = {}
    tick_step_windows: dict[int, tuple[float, float]] = {}
    cur_sim_s = 0.0
    prev_frame = prologue_end_frame
    n_events = len(dialogue_events)
    human_clips: dict[int, list[dict[str, Any]]] = {}
    human_spoken_cues: list[tuple[float, float, str]] = []
    assistant_utterance_texts: dict[int, list[str]] = {}
    opening_text = ""
    opening_duration_s: float | None = None
    done_sim_s: float | None = None
    pending_human_utt: tuple[int, str] | None = None
    consumed_deferred_utt_indices: set[int] = set()

    for idx, ev in enumerate(dialogue_events):
        kind = ev.get("kind")
        marker = ev.get("marker")
        tick = ev.get("tick")
        fr = ev.get("frame")
        ref_sim = _parse_sim_time_ref(ev.get("ref"))
        if isinstance(tick, int):
            tick_sim_t.setdefault(tick, cur_sim_s)

        if kind == "utterance":
            if idx in consumed_deferred_utt_indices:
                continue
            meta = ev.get("meta") if isinstance(ev.get("meta"), Mapping) else {}
            spk = str(ev.get("speaker") or "").lower()
            text = str(ev.get("text") or "").strip()
            if spk == "human" and meta.get("channel") == "opening" and text:
                opening_text = text
                raw_open_dur = meta.get("speech_duration_s")
                if (
                    isinstance(raw_open_dur, (int, float))
                    and not isinstance(raw_open_dur, bool)
                    and math.isfinite(float(raw_open_dur))
                    and float(raw_open_dur) > 0.0
                ):
                    opening_duration_s = float(raw_open_dur)
                else:
                    opening_duration_s = None
            elif spk == "human" and not _is_internal_human_action_event(ev) and text:
                if isinstance(tick, int):
                    pending_human_utt = (tick, text)
            elif spk == "assistant" and text:
                if isinstance(tick, int):
                    if text.startswith("(declares the task finished)"):
                        done_sim_s = cur_sim_s
                    else:
                        assistant_utterance_texts.setdefault(tick, []).append(text)
            continue

        if marker == "assistant_done":
            if ref_sim is not None:
                cur_sim_s = max(cur_sim_s, ref_sim)
                if isinstance(tick, int):
                    tick_sim_t[tick] = cur_sim_s
            if done_sim_s is None:
                done_sim_s = cur_sim_s
            continue

        if marker == "human_speech_time" and ref_sim is not None:
            dur_match = _DURATION_S_RE.search(str(ev.get("text") or ""))
            dur_s = float(dur_match.group(1)) if dur_match else 0.0
            end_s = max(cur_sim_s, ref_sim)
            start_s = max(0.0, end_s - dur_s) if dur_s > 0.0 else cur_sim_s
            cur_sim_s = end_s
            if isinstance(tick, int):
                tick_sim_t[tick] = cur_sim_s
            h_tick = tick if isinstance(tick, int) else (pending_human_utt[0] if pending_human_utt else 0)
            disp_m = re.search(r"\bdispatch_tick=(\d+)\b", str(ev.get("ref") or ""))
            h_wav_tick = int(disp_m.group(1)) if disp_m else h_tick
            h_text = pending_human_utt[1] if pending_human_utt else ""
            pending_human_utt = None
            if not h_text:
                for look_i in range(idx + 1, min(n_events, idx + 4)):
                    look_ev = dialogue_events[look_i]
                    if look_ev.get("tick") != tick:
                        break
                    if (
                        look_ev.get("kind") == "utterance"
                        and str(look_ev.get("speaker") or "").lower() == "human"
                        and not _is_internal_human_action_event(look_ev)
                    ):
                        look_txt = str(look_ev.get("text") or "").strip()
                        if look_txt:
                            h_text = look_txt
                            consumed_deferred_utt_indices.add(look_i)
                            break
            human_clips.setdefault(h_wav_tick, []).append(
                {
                    "start_s": start_s,
                    "end_s": end_s,
                    "duration_s": max(0.0, end_s - start_s),
                    "text": h_text,
                }
            )
            if h_text:
                human_spoken_cues.append((start_s, max(start_s + 0.25, end_s), f"Human: {h_text}"))
            continue

        if marker == "env_step" and isinstance(fr, int) and fr > prev_frame:
            step_start_s = cur_sim_s
            step_end_s: float | None = None
            for look_ev in dialogue_events[idx + 1 :]:
                look_mk = look_ev.get("marker")
                look_fr = look_ev.get("frame")
                if look_mk in ("walk_chunk", "manip_chunk") and look_fr == fr:
                    t_chk = _parse_sim_time_ref(look_ev.get("ref"))
                    if t_chk is not None:
                        step_end_s = max(step_start_s + 0.05, t_chk)
                    break
                if look_mk in (
                    "env_step",
                    "human_reaction_time",
                    "human_speech_time",
                    "latency_streaming_wait",
                    "assistant_barge_in",
                    "assistant_self_abort",
                ) or look_ev.get("kind") == "utterance":
                    break
            if step_end_s is None and isinstance(tick, int) and tick in trace_end_by_tick:
                cand = trace_end_by_tick[tick]
                if cand > step_start_s + 0.01:
                    step_end_s = cand
            if step_end_s is None:
                step_end_s = step_start_s + (fr - prev_frame) / max(1.0, float(render_fps))
            n_new = fr - prev_frame
            span = max(0.02, step_end_s - step_start_s)
            for offset in range(n_new):
                frame_sim_t[prev_frame + offset] = step_start_s + (offset * span / n_new)
            if isinstance(tick, int):
                prev_win = tick_step_windows.get(tick)
                if prev_win is None:
                    tick_step_windows[tick] = (step_start_s, step_end_s)
                else:
                    tick_step_windows[tick] = (
                        min(prev_win[0], step_start_s),
                        max(prev_win[1], step_end_s),
                    )
            cur_sim_s = max(cur_sim_s, step_end_s)
            if isinstance(tick, int):
                tick_sim_t[tick] = cur_sim_s
            prev_frame = fr
            continue

        if ref_sim is not None:
            cur_sim_s = max(cur_sim_s, ref_sim)
            if isinstance(tick, int):
                tick_sim_t[tick] = cur_sim_s

    assistant_clips: dict[int, list[dict[str, Any]]] = {}
    assistant_cues: list[tuple[float, float, str]] = []
    has_spoken_done_cue = False
    max_audio_end_sim_s = cur_sim_s
    counters = (
        eval_payload.get("counters")
        if isinstance(eval_payload, Mapping)
        and isinstance(eval_payload.get("counters"), Mapping)
        else {}
    )
    raw_assistant_events: list[tuple[float, int, str, Mapping[str, Any]]] = []
    for row in counters.get("latency_deliveries") or ():
        if isinstance(row, Mapping) and row.get("spoken"):
            raw_assistant_events.append(
                (
                    float(row.get("dispatched_at_s", 0.0) or 0.0),
                    int(row.get("dispatched_at_tick", 0) or 0),
                    "delivery",
                    row,
                )
            )
    for kind_key, label in (
        ("latency_barge_ins", "barge_in"),
        ("latency_self_aborts", "self_abort"),
        ("latency_superseded", "superseded"),
    ):
        for row in counters.get(kind_key) or ():
            if isinstance(row, Mapping) and float(row.get("speech_duration_s", 0.0) or 0.0) > 0.0:
                raw_assistant_events.append(
                    (
                        float(row.get("dispatched_at_s", 0.0) or 0.0),
                        int(row.get("dispatched_at_tick", 0) or 0),
                        label,
                        row,
                    )
                )
    raw_assistant_events.sort(key=lambda item: (item[0], item[1]))
    used_utt_by_tick: dict[int, int] = {}
    for _disp_s, disp_tick, kind_label, row in raw_assistant_events:
        if kind_label == "delivery":
            onset_s = float(
                row.get("speech_onset_s")
                if row.get("speech_onset_s") is not None
                else float(row.get("dispatched_at_s", 0.0) or 0.0)
                + float(row.get("inference_latency_s", 0.0) or 0.0)
            )
            dur_s = float(row.get("speech_duration_s", 0.0) or 0.0)
            end_s = (
                (onset_s + dur_s)
                if dur_s > 0.0
                else float(row.get("delivered_at_s") or onset_s)
            )
            del_tick = int(row.get("delivered_at_tick", disp_tick) or disp_tick)
            texts = assistant_utterance_texts.get(del_tick) or []
            u_idx = used_utt_by_tick.get(del_tick, 0)
            text = texts[u_idx] if u_idx < len(texts) else ""
            if u_idx < len(texts):
                used_utt_by_tick[del_tick] = u_idx + 1
            assistant_clips.setdefault(disp_tick, []).append(
                {
                    "onset_s": onset_s,
                    "end_s": end_s,
                    "played_fraction": 1.0,
                    "text": text,
                    "dropped": False,
                }
            )
            max_audio_end_sim_s = max(max_audio_end_sim_s, end_s)
            if text:
                assistant_cues.append((onset_s, max(onset_s + 0.25, end_s), f"Assistant: {text}"))
                if bool(row.get("done")) or str(row.get("mode") or "") == "done":
                    has_spoken_done_cue = True
        else:
            frac = float(row.get("played_fraction", 0.0) or 0.0)
            onset_lat = float(
                row.get("onset_latency_s")
                if row.get("onset_latency_s") is not None
                else row.get("inference_latency_s", 0.0) or 0.0
            )
            onset_s = float(row.get("dispatched_at_s", 0.0) or 0.0) + onset_lat
            dur_s = float(row.get("speech_duration_s", 0.0) or 0.0)
            played_s = dur_s * frac
            end_s = onset_s + max(0.0, played_s)
            dropped = frac <= 0.0 or (dur_s > 0.0 and played_s < 0.12)
            prefix = str(row.get("played_prefix") or "").strip()
            assistant_clips.setdefault(disp_tick, []).append(
                {
                    "onset_s": onset_s,
                    "end_s": end_s,
                    "played_fraction": 0.0 if dropped else frac,
                    "text": "" if dropped else prefix,
                    "dropped": dropped,
                }
            )
            if not dropped:
                max_audio_end_sim_s = max(max_audio_end_sim_s, end_s)
                if prefix:
                    assistant_cues.append(
                        (onset_s, max(onset_s + 0.25, end_s), f"Assistant: {prefix}...")
                    )

    has_source_provenance = any(f.get("is_prologue") is not None for f in frames)
    pre_frames: list[Mapping[str, Any]] = []
    post_frames: list[Mapping[str, Any]] = []
    for f in frames:
        if has_source_provenance:
            if f.get("is_prologue") is True:
                pre_frames.append(f)
            else:
                post_frames.append(f)
        else:
            gi = f.get("global_index")
            if type(gi) is int and gi < prologue_end_frame:
                pre_frames.append(f)
            else:
                post_frames.append(f)

    pre_step = 1.0 / max(1.0, float(prologue_fps))
    prologue_offset_s = len(pre_frames) * pre_step
    if opening_text and opening_duration_s is not None and pre_frames:
        prologue_offset_s = max(prologue_offset_s, opening_duration_s)

    lat_summary = (
        counters.get("latency")
        if isinstance(counters.get("latency"), Mapping)
        else {}
    )
    lat_sim_s = lat_summary.get("sim_time_s")
    reported_end_sim_s = (
        float(lat_sim_s)
        if type(lat_sim_s) in (int, float) and math.isfinite(float(lat_sim_s))
        else 0.0
    )
    episode_end_sim_s = (
        max(cur_sim_s, max_audio_end_sim_s, done_sim_s or 0.0, reported_end_sim_s)
        + 0.5
    )
    post_timed: list[tuple[Path, float]] = []
    last_known_sim = 0.0
    if has_source_provenance:
        grouped: list[tuple[int | None, list[Mapping[str, Any]]]] = []
        for f in post_frames:
            src_tick = f.get("source_tick")
            if type(src_tick) is not int:
                t_val = f.get("turn")
                src_tick = int(t_val) if type(t_val) is int else None
            if grouped and grouped[-1][0] == src_tick:
                grouped[-1][1].append(f)
            else:
                grouped.append((src_tick, [f]))
        for src_tick, grp in grouped:
            if src_tick is not None and src_tick in tick_step_windows:
                w_start, w_end = tick_step_windows[src_tick]
            elif src_tick is not None and tick_sim_t:
                earlier_t = [t for t in tick_sim_t if t <= src_tick]
                base_t = tick_sim_t[max(earlier_t)] if earlier_t else last_known_sim
                w_start, w_end = base_t, base_t
            else:
                w_start, w_end = last_known_sim, last_known_sim
            w_start = max(last_known_sim, w_start)
            w_end = max(w_start, w_end)
            n_grp = len(grp)
            span = max(0.0, w_end - w_start)
            for j, f in enumerate(grp):
                t_sim = (
                    w_start + (j * span / n_grp)
                    if span > 0.0 and n_grp > 1
                    else w_start + (j * 0.02 if j > 0 else 0.0)
                )
                t_sim = max(last_known_sim, t_sim)
                last_known_sim = t_sim
                post_timed.append((Path(f["path"]), prologue_offset_s + t_sim))
            last_known_sim = max(last_known_sim, w_end)
    else:
        for f in post_frames:
            gi = f.get("global_index")
            if type(gi) is int and gi in frame_sim_t:
                t_sim = frame_sim_t[gi]
            elif frame_sim_t and type(gi) is int:
                earlier = [k for k in frame_sim_t if k <= gi]
                t_sim = frame_sim_t[max(earlier)] if earlier else last_known_sim
            else:
                t_sim = last_known_sim
            t_sim = max(last_known_sim, t_sim)
            last_known_sim = t_sim
            post_timed.append((Path(f["path"]), prologue_offset_s + t_sim))

    total_duration_s = prologue_offset_s + max(episode_end_sim_s, last_known_sim + 0.5)
    frame_entries: list[tuple[Path, float, float]] = []
    if pre_frames:
        for i, f in enumerate(pre_frames[:-1]):
            frame_entries.append((Path(f["path"]), i * pre_step, pre_step))
        last_pre_start = (len(pre_frames) - 1) * pre_step
        next_t = post_timed[0][1] if post_timed else total_duration_s
        frame_entries.append(
            (Path(pre_frames[-1]["path"]), last_pre_start, max(0.02, next_t - last_pre_start))
        )
    if post_timed:
        if not pre_frames and post_timed[0][1] > 0.0:
            post_timed[0] = (post_timed[0][0], 0.0)
        for i, (fpath, start_t) in enumerate(post_timed):
            end_t = post_timed[i + 1][1] if i + 1 < len(post_timed) else total_duration_s
            frame_entries.append((fpath, start_t, max(0.02, end_t - start_t)))

    caption_cues: list[tuple[float, float, str]] = []
    opening_clip: dict[str, Any] | None = None
    if opening_text:
        if opening_duration_s is not None:
            open_end = (
                prologue_offset_s
                if prologue_offset_s >= opening_duration_s
                else min(total_duration_s, opening_duration_s)
            )
            open_start = max(0.0, open_end - opening_duration_s)
            opening_clip = {
                "start_s": open_start,
                "end_s": open_end,
                "duration_s": opening_duration_s,
                "text": opening_text,
            }
            caption_cues.append(
                (open_start, max(open_start + 0.25, open_end), f"Human: {opening_text}")
            )
        else:
            if prologue_offset_s > 0.25:
                open_start = max(0.0, prologue_offset_s - min(5.0, prologue_offset_s))
                open_end = prologue_offset_s
            else:
                open_start = 0.0
                open_end = min(total_duration_s, 4.0)
            caption_cues.append((open_start, max(open_start + 0.25, open_end), f"Human: {opening_text}"))
    for s, e, txt in assistant_cues:
        caption_cues.append((prologue_offset_s + s, prologue_offset_s + e, txt))
    for s, e, txt in human_spoken_cues:
        caption_cues.append((prologue_offset_s + s, prologue_offset_s + e, txt))
    if done_sim_s is not None and not has_spoken_done_cue:
        caption_cues.append(
            (
                prologue_offset_s + done_sim_s,
                min(total_duration_s, prologue_offset_s + done_sim_s + 2.0),
                "Assistant: (declares the task finished)",
            )
        )
    caption_cues.sort(key=lambda c: (c[0], c[1]))

    return RealtimeTimeline(
        prologue_offset_s=prologue_offset_s,
        frame_entries=frame_entries,
        total_duration_s=total_duration_s,
        assistant_clips=assistant_clips,
        human_clips=human_clips,
        caption_cues=caption_cues,
        output_fps=output_fps,
        opening_clip=opening_clip,
    )


def _prepare_command(
    record: Mapping[str, Any],
    source: Mapping[str, Any],
    destination: Path,
    config: VideoConfig,
) -> tuple[list[str], list[Path], str, int | None]:
    sidecars: list[Path] = []
    source_kind = str(source["kind"])
    timeline: RealtimeTimeline | None = None
    if source_kind == "existing_mp4":
        command = [config.ffmpeg, "-y", "-i", str(source["path"])]
        frame_count: int | None = None
        duration = None
    else:
        frames = list(source["frames"])
        concat_path = destination.with_suffix(".ffconcat")
        dialogue_events, eval_payload = _load_dialogue_and_eval_for_record(record)
        timeline = build_realtime_timeline(
            frames,
            dialogue_events,
            eval_payload,
            prologue_fps=config.fps,
            render_fps=_record_fps(record) or 12.0,
        )
        if timeline is not None:
            _write_timed_concat(concat_path, timeline.frame_entries)
            duration = timeline.total_duration_s
        else:
            _write_concat(concat_path, frames, config.fps)
            duration = len(frames) / config.fps
        sidecars.append(concat_path)
        command = [
            config.ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
        ]
        frame_count = len(frames)
    subtitle = _write_subtitles(
        record, destination, config, source, duration, timeline=timeline
    )
    if subtitle is not None:
        sidecars.append(subtitle)
        command.extend(["-i", str(subtitle), "-map", "0:v:0", "-map", "1:0"])
    scale = (
        f"scale={config.width}:{config.height}:force_original_aspect_ratio=decrease,"
        f"pad={config.width}:{config.height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    vf = (
        f"{scale},fps={timeline.output_fps:g}:start_time=0"
        if timeline is not None
        else scale
    )
    command.extend(["-vf", vf])
    if timeline is not None:
        command.extend(["-fps_mode", "cfr", "-t", f"{timeline.total_duration_s:.3f}"])
    command.extend(["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"])
    if subtitle is not None:
        command.extend(["-c:s", "mov_text", "-metadata:s:s:0", "language=eng"])
    command.extend(["-movflags", "+faststart", str(destination)])
    return command, sidecars, source_kind, frame_count


def _write_concat(path: Path, frames: Sequence[Mapping[str, Any]], fps: float) -> None:
    _reject_symlink(path)
    duration = 1.0 / fps
    lines = ["ffconcat version 1.0"]
    for frame in frames:
        lines.append(f"file '{_ffconcat_escape(Path(frame['path']))}'")
        lines.append(f"duration {duration:.9f}")
    lines.append(f"file '{_ffconcat_escape(Path(frames[-1]['path']))}'")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_timed_concat(
    path: Path, entries: Sequence[tuple[Path, float, float]]
) -> None:
    _reject_symlink(path)
    lines = ["ffconcat version 1.0"]
    for frame_path, _start_s, duration_s in entries:
        lines.append(f"file '{_ffconcat_escape(frame_path)}'")
        lines.append(f"duration {max(0.02, float(duration_s)):.9f}")
    if entries:
        lines.append(f"file '{_ffconcat_escape(entries[-1][0])}'")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _flatten_overlapping_cues(
    cues: Sequence[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """Split overlapping cues into non-overlapping multi-line intervals for MP4 mov_text."""
    valid = [(float(s), float(e), t) for s, e, t in cues if e > s + 1e-4 and t]
    if len(valid) <= 1:
        return valid
    points = sorted({p for s, e, _ in valid for p in (s, e)})
    out: list[tuple[float, float, str]] = []
    for a, b in zip(points, points[1:]):
        if b - a < 0.05:
            continue
        mid = 0.5 * (a + b)
        lines: list[str] = []
        for s, e, text in valid:
            if s <= mid <= e and text not in lines:
                lines.append(text)
        if not lines:
            continue
        joined = "\n".join(lines)
        if out and out[-1][2] == joined and abs(out[-1][1] - a) < 0.06:
            out[-1] = (out[-1][0], b, joined)
        else:
            out.append((a, b, joined))
    return out


def _write_subtitles(
    record: Mapping[str, Any],
    destination: Path,
    config: VideoConfig,
    source: Mapping[str, Any],
    duration: float | None,
    *,
    timeline: RealtimeTimeline | None = None,
) -> Path | None:
    if config.captions == "off":
        return None
    if timeline is not None and timeline.caption_cues:
        cues = _flatten_overlapping_cues(
            [
                (start, end, _sanitize_subtitle(text))
                for start, end, text in timeline.caption_cues
                if _sanitize_subtitle(text)
            ]
        )
    else:
        transcript, _source = load_transcript(record)
        if not transcript:
            return None
        cues = _caption_cues(
            transcript,
            source,
            config,
            duration,
            event_fps=_record_fps(record),
        )
    if not cues:
        return None
    path = destination.with_suffix(".srt")
    _reject_symlink(path)
    blocks = []
    for index, (start, end, text) in enumerate(cues, 1):
        blocks.append(f"{index}\n{_srt_time(start)} --> {_srt_time(end)}\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def _caption_cues(
    transcript: Sequence[Mapping[str, Any]],
    source: Mapping[str, Any],
    config: VideoConfig,
    duration: float | None,
    *,
    event_fps: float | None,
) -> list[tuple[float, float, str]]:
    messages = [
        message for message in transcript if _caption_text(message, config.captions)
    ]
    if not messages:
        return []
    if source["kind"] == "observation_frames":
        frames = list(source["frames"])
        by_turn: dict[Any, list[str]] = {}
        for message in messages:
            by_turn.setdefault(message.get("turn"), []).append(
                _caption_text(message, config.captions)
            )
        cues = []
        for index, frame in enumerate(frames):
            text = "\n".join(by_turn.get(frame.get("turn"), ()))
            if text:
                cues.append((index / config.fps, (index + 1) / config.fps, text))
        if cues:
            return cues
    timed = _timed_caption_cues(messages, config.captions, event_fps)
    if timed:
        return timed
    total = duration or max(2.0, len(messages) * 2.0)
    slot = total / len(messages)
    return [
        (index * slot, (index + 1) * slot, _caption_text(message, config.captions))
        for index, message in enumerate(messages)
    ]


def _timed_caption_cues(
    messages: Sequence[Mapping[str, Any]], mode: str, event_fps: float | None
) -> list[tuple[float, float, str]]:
    timed = [
        (timestamp, index, message)
        for index, message in enumerate(messages)
        if (timestamp := _message_time(message, event_fps)) is not None
    ]
    if not timed:
        return []
    timed.sort(key=lambda row: (row[0], row[1]))
    cues: list[tuple[float, float, str]] = []
    for index, (start, _order, message) in enumerate(timed):
        next_start = timed[index + 1][0] if index + 1 < len(timed) else start + 2.0
        end = max(start + 0.1, next_start)
        cues.append((start, end, _caption_text(message, mode)))
    return cues


def _message_time(message: Mapping[str, Any], event_fps: float | None) -> float | None:
    value = message.get("time_s")
    if type(value) in (int, float) and math.isfinite(float(value)) and value >= 0:
        return float(value)
    frame = message.get("frame")
    if type(frame) is int and frame >= 0 and event_fps is not None:
        return frame / event_fps
    return None


def _record_fps(record: Mapping[str, Any]) -> float | None:
    value = record.get("fps")
    if type(value) in (int, float) and math.isfinite(float(value)) and value > 0:
        return float(value)
    artifact_dir = _artifact_dir(record)
    if artifact_dir is None:
        return None
    path = _owned_manifest_path(record, artifact_dir)
    if path is None:
        return None
    _require_within(path, artifact_dir)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get("fps") if isinstance(payload, Mapping) else None
    if type(value) in (int, float) and math.isfinite(float(value)) and value > 0:
        return float(value)
    return None


def _owned_manifest_path(record: Mapping[str, Any], artifact_dir: Path) -> Path | None:
    tag = record.get("tag")
    if not isinstance(tag, str) or not tag:
        return None
    expected = f"{tag}_manifest.json"
    value = record.get("manifest")
    if isinstance(value, str) and value:
        if "\x00" in value:
            raise VideoError("invalid manifest artifact reference")
        supplied = Path(value).expanduser()
        if supplied.name != expected or (
            not supplied.is_absolute() and supplied != Path(expected)
        ):
            raise VideoError("manifest does not identify the task-owned artifact")
    return (artifact_dir / expected).resolve()


def _caption_text(message: Mapping[str, Any], mode: str) -> str:
    speaker = str(message.get("speaker") or "").capitalize()
    text = str(message.get("text") or "").strip()
    if not text or text.startswith("<reasoning>") or text.startswith("<action>"):
        return ""
    value = _sanitize_subtitle(f"{speaker}: {text}" if speaker else text)
    return value if mode == "full" else value[:160]


def _sanitize_subtitle(value: str) -> str:
    safe = "".join(
        character
        for character in value
        if character in {"\n", "\t"} or character.isprintable()
    )
    lines = [line.strip() for line in safe.replace("-->", "→").splitlines()]
    return "\n".join(line for line in lines if line)


def _resolve_executable(value: str) -> str:
    _validate_ffmpeg_setting(value)
    path = shutil.which(value)
    if path is None:
        raise VideoError(f"ffmpeg executable not found: {value}")
    return path


def _ffconcat_escape(path: Path) -> str:
    if "\n" in str(path) or "\r" in str(path):
        raise VideoError("frame path contains a newline")
    return str(path).replace("'", "'\\''")


def _validate_ffmpeg_setting(value: str) -> None:
    if value == "ffmpeg":
        return
    path = Path(value).expanduser()
    if (
        not path.is_absolute()
        or path.name != "ffmpeg"
        or not path.is_file()
        or path.is_symlink()
        or not os.access(path, os.X_OK)
    ):
        raise VideoError(
            "ffmpeg must be the fixed PATH command or an absolute executable named ffmpeg"
        )


def _require_within(path: Path, parent: Path) -> None:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError as exc:
        raise VideoError(f"artifact path escapes its run directory: {path}") from exc


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise VideoError(f"refusing to overwrite symlink: {path}")


def _srt_time(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

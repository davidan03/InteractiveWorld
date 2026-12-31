#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mux timestamped episode WAV utterances onto an observation MP4 video.

Synchronizes ``audio_dir/tickXXXX_{assistant,human}.wav`` to the observation
video's rendered frame timeline (from ``*_io/index.json`` via
``benchmark.runner.video._collect_frames``), filters out undelivered in-flight
clips using ``*_dialogue.json``, trims barged-in clips to their played fraction,
prevents artificial overlap between sequential non-barge-in clips, and pads
video/audio cleanly instead of truncating with ``-shortest``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@dataclass(frozen=True)
class ClipSpec:
    start_s: float
    path: Path
    duration_s: float = 0.0
    trim_duration_s: float | None = None
    allow_overlap: bool = False


def find_ffmpeg() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    for candidate in (
        Path("/mmfs1/gscratch/krishna/dan29/bin/ffmpeg"),
        *sorted(
            Path(
                "/mmfs1/gscratch/krishna/dan29/isaac-sim-5.1-pydeps/imageio_ffmpeg/binaries"
            ).glob("ffmpeg-*")
        ),
    ):
        if candidate.is_file():
            return str(candidate)
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not found in PATH and imageio_ffmpeg is unavailable"
        ) from exc


def _wav_duration_s(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            if sr <= 0:
                return 0.0
            return wf.getnframes() / float(sr)
    except (OSError, wave.Error, EOFError):
        return 0.0


def _probe_video_duration_s(video_in: Path, ffmpeg_bin: str) -> float | None:
    if not video_in.is_file() or video_in.stat().st_size == 0:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-nostdin", "-i", str(video_in)],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if not match:
        return None
    h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return h * 3600.0 + m * 60.0 + s


def _parse_wav_tick_speaker(wav: Path) -> tuple[int, str]:
    parts = wav.stem.split("_")
    tick_str = parts[0].replace("tick", "")
    tick = int(tick_str) if tick_str.isdigit() else 0
    speaker = parts[1].lower() if len(parts) > 1 else "assistant"
    return tick, speaker


def _tick_to_video_time_map(
    io_index: Path | None, video_fps: float
) -> tuple[dict[int, float], float | None]:
    """Map episode tick -> first frame timestamp (s) in the rendered observation MP4."""
    if io_index is None or not io_index.is_file() or video_fps <= 0.0:
        return {}, None
    try:
        index = json.loads(io_index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, None
    if not isinstance(index, dict):
        return {}, None
    try:
        from benchmark.runner.video import _collect_frames

        frames = _collect_frames(io_index.parent, index)
    except Exception:
        return {}, None
    if not frames:
        return {}, None
    tick_to_t: dict[int, float] = {}
    for frame_idx, frame in enumerate(frames):
        turn = frame.get("turn")
        if isinstance(turn, int) and turn not in tick_to_t:
            tick_to_t[turn] = frame_idx / float(video_fps)
    return tick_to_t, len(frames) / float(video_fps)


def _interpolate_video_time(tick: int, tick_to_t: dict[int, float]) -> float | None:
    if not tick_to_t:
        return None
    if tick in tick_to_t:
        return tick_to_t[tick]
    keys = sorted(tick_to_t)
    if tick <= keys[0]:
        return tick_to_t[keys[0]]
    if tick >= keys[-1]:
        return tick_to_t[keys[-1]]
    lo = max(k for k in keys if k < tick)
    hi = min(k for k in keys if k > tick)
    alpha = (tick - lo) / float(hi - lo)
    return tick_to_t[lo] + alpha * (tick_to_t[hi] - tick_to_t[lo])


def _load_dialogue_deliveries(
    dialogue_json: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Return ``(spoken_utterances, barge_in_markers)`` or ``None`` if unavailable."""
    if dialogue_json is None or not dialogue_json.is_file():
        return None
    try:
        data = json.loads(dialogue_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        return None
    utterances: list[dict[str, Any]] = []
    barge_ins: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind")
        meta = ev.get("meta") if isinstance(ev.get("meta"), dict) else {}
        if kind == "utterance":
            # Exclude raw Mode 2 pre-fix command entries (`meta={"ok": True}`) and opening prompt
            if "ok" in meta and "channel" not in meta:
                continue
            if meta.get("channel") == "opening":
                continue
            text = str(ev.get("text") or "").strip()
            if not text:
                continue
            speaker = str(ev.get("speaker") or "").lower()
            tick = ev.get("tick")
            if isinstance(tick, int) and speaker in ("assistant", "human"):
                utterances.append({"tick": tick, "speaker": speaker, "text": text})
        elif kind == "marker" and ev.get("marker") in (
            "assistant_barge_in",
            "assistant_self_abort",
        ):
            tick = ev.get("tick")
            txt = str(ev.get("text") or "")
            frac_m = re.search(r"played=([0-9]+(?:\.[0-9]+)?)", txt)
            frac = float(frac_m.group(1)) if frac_m else 0.0
            if isinstance(tick, int):
                barge_ins.append({"tick": tick, "played_fraction": frac})
    return utterances, barge_ins


def _load_report_video_fps(arm_dir: Path, task_id: str, default_fps: float = 4.0) -> float:
    report_path = arm_dir / "report.json"
    if not report_path.is_file():
        return default_fps
    try:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_fps
    for task in rep.get("tasks") or []:
        if task.get("task_id") == task_id:
            vid = task.get("video") if isinstance(task.get("video"), dict) else {}
            fps = vid.get("fps")
            if isinstance(fps, (int, float)) and fps > 0:
                return float(fps)
    return default_fps


def _find_matching_file(arm_dir: Path, task_id: str, pattern: str) -> Path | None:
    for p in sorted(arm_dir.rglob(pattern)):
        if task_id in str(p):
            return p
    return None


def _load_realtime_timeline(
    io_index: Path | None,
    dialogue_json: Path | None,
    eval_json: Path | None,
    video_fps: float,
) -> Any | None:
    if dialogue_json is None or not dialogue_json.is_file():
        return None
    try:
        dlg_data = json.loads(dialogue_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    events = dlg_data.get("events") if isinstance(dlg_data, dict) else None
    if not isinstance(events, list):
        return None
    eval_payload: dict[str, Any] | None = None
    if eval_json is not None and eval_json.is_file():
        try:
            loaded = json.loads(eval_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                eval_payload = loaded
        except (OSError, json.JSONDecodeError):
            eval_payload = None
    frames: list[dict[str, Any]] = []
    if io_index is not None and io_index.is_file():
        try:
            index = json.loads(io_index.read_text(encoding="utf-8"))
            if isinstance(index, dict):
                from benchmark.runner.video import _collect_frames

                frames = _collect_frames(io_index.parent, index)
        except Exception:
            frames = []
    if not frames:
        # Provide synthetic placeholder frames only when io_index wasn't supplied,
        # so prologue_offset_s stays 0.0 and audio still aligns to sim_time_s.
        frames = [{"path": "frame.png", "global_index": 0, "turn": 0}]
    try:
        from benchmark.runner.video import build_realtime_timeline

        return build_realtime_timeline(
            frames,
            events,
            eval_payload,
            prologue_fps=video_fps,
        )
    except Exception:
        return None


def _has_episode_wavs(directory: Path) -> bool:
    return any(directory.glob("tick*.wav")) or any(directory.glob("opening_*.wav"))


def collect_timed_clip_specs(
    audio_dir: Path,
    eval_json: Path | None = None,
    *,
    io_index: Path | None = None,
    dialogue_json: Path | None = None,
    video_fps: float = 4.0,
    min_gap_s: float = 0.25,
) -> list[ClipSpec]:
    """Build frame-synced ``ClipSpec`` entries for episode WAVs."""
    rt = _load_realtime_timeline(io_index, dialogue_json, eval_json, video_fps)
    if rt is not None:
        a_queues = {k: list(v) for k, v in rt.assistant_clips.items()}
        h_queues = {k: list(v) for k, v in rt.human_clips.items()}
        rt_specs: list[tuple[float, int, ClipSpec]] = []
        opening_wavs = sorted(audio_dir.glob("opening_human*.wav"))
        opening_clip = getattr(rt, "opening_clip", None)
        if opening_wavs and isinstance(opening_clip, dict):
            opening_wav = opening_wavs[-1]
            o_dur = _wav_duration_s(opening_wav)
            if o_dur > 0.0:
                o_start = max(0.0, float(opening_clip.get("start_s", 0.0) or 0.0))
                rt_specs.append(
                    (
                        o_start,
                        -1,
                        ClipSpec(
                            start_s=o_start,
                            path=opening_wav,
                            duration_s=o_dur,
                            trim_duration_s=None,
                            allow_overlap=True,
                        ),
                    )
                )
        wav_files = sorted(audio_dir.glob("tick*.wav"))
        for idx_wav, wav in enumerate(wav_files):
            dur_s = _wav_duration_s(wav)
            if dur_s <= 0.0:
                continue
            wav_tick, speaker = _parse_wav_tick_speaker(wav)
            if speaker == "assistant":
                queue = a_queues.get(wav_tick)
                if not queue:
                    continue
                entry = queue.pop(0)
                if entry.get("dropped"):
                    continue
                frac = float(entry.get("played_fraction", 1.0) or 0.0)
                if frac <= 0.0:
                    continue
                if frac < 1.0 and (dur_s * frac) < 0.12:
                    continue
                trim_s = (dur_s * frac) if frac < 1.0 else None
                start_s = max(0.0, float(rt.prologue_offset_s) + float(entry["onset_s"]))
                rt_specs.append(
                    (
                        start_s,
                        idx_wav,
                        ClipSpec(
                            start_s=start_s,
                            path=wav,
                            duration_s=dur_s,
                            trim_duration_s=trim_s,
                            allow_overlap=True,
                        ),
                    )
                )
            elif speaker == "human":
                queue = h_queues.get(wav_tick)
                if not queue:
                    continue
                entry = queue.pop(0)
                start_s = max(0.0, float(rt.prologue_offset_s) + float(entry["start_s"]))
                rt_specs.append(
                    (
                        start_s,
                        idx_wav,
                        ClipSpec(
                            start_s=start_s,
                            path=wav,
                            duration_s=dur_s,
                            trim_duration_s=None,
                            allow_overlap=True,
                        ),
                    )
                )
        rt_specs.sort(key=lambda item: (item[0], item[1]))
        return [spec for _, _, spec in rt_specs]

    deliveries_by_tick: dict[int, float] = {}
    barge_in_by_dispatch_tick: dict[int, float] = {}
    barge_in_start_by_dispatch_tick: dict[int, float] = {}
    if eval_json is not None and eval_json.is_file():
        data: dict[str, Any] = json.loads(eval_json.read_text(encoding="utf-8"))
        for turn in data.get("assistant_turns") or []:
            lat = turn.get("latency") if isinstance(turn, dict) else None
            if isinstance(lat, dict):
                tick = int(lat.get("dispatched_at_tick", turn.get("tick", 0)))
                start_s = float(lat.get("dispatched_at_s", 0.0)) + float(
                    lat.get("inference_latency_s", 0.0)
                )
                deliveries_by_tick[tick] = start_s
        counters = data.get("counters") or {}
        for row in counters.get("latency_deliveries") or []:
            tick = int(row.get("dispatched_at_tick", 0))
            start_s = float(row.get("dispatched_at_s", 0.0)) + float(
                row.get("inference_latency_s", 0.0)
            )
            deliveries_by_tick.setdefault(tick, start_s)
        for row in (
            *(counters.get("latency_barge_ins") or ()),
            *(counters.get("latency_self_aborts") or ()),
        ):
            tick = int(row.get("dispatched_at_tick", -1))
            if tick >= 0:
                barge_in_by_dispatch_tick[tick] = float(
                    row.get("played_fraction", 0.0) or 0.0
                )
                if "dispatched_at_s" in row:
                    barge_in_start_by_dispatch_tick[tick] = float(
                        row.get("dispatched_at_s", 0.0)
                    ) + float(row.get("inference_latency_s", 0.0))

    tick_to_video_t, _ = _tick_to_video_time_map(io_index, video_fps)
    dlg = _load_dialogue_deliveries(dialogue_json)
    used_utt_idx: set[int] = set()
    used_bi_idx: set[int] = set()

    matched: list[tuple[float | None, int, str, Path, float, float | None, bool, int]] = []
    wav_files = sorted(audio_dir.glob("tick*.wav"))
    parsed_wavs = [(wav, *_parse_wav_tick_speaker(wav)) for wav in wav_files]
    for idx_wav, (wav, wav_tick, speaker) in enumerate(parsed_wavs):
        dur_s = _wav_duration_s(wav)
        if dur_s <= 0.0:
            continue
        delivered_tick: int | None = None
        trim_s: float | None = None
        is_barged = False
        next_same_speaker_tick: int | None = None
        for _, next_tick, next_spk in parsed_wavs[idx_wav + 1 :]:
            if next_spk == speaker and next_tick > wav_tick:
                next_same_speaker_tick = next_tick
                break

        if speaker == "assistant" and wav_tick in barge_in_by_dispatch_tick:
            frac = barge_in_by_dispatch_tick[wav_tick]
            if dlg is not None:
                _, barge_ins = dlg
                for i, bi in enumerate(barge_ins):
                    if i not in used_bi_idx and bi["tick"] >= wav_tick:
                        used_bi_idx.add(i)
                        delivered_tick = bi["tick"]
                        break
            if frac <= 0.0:
                continue
            if frac < 1.0:
                trim_s = max(0.05, dur_s * frac)
                is_barged = True
        elif dlg is not None:
            utterances, barge_ins = dlg
            matched_utt_i: int | None = None
            for i, u in enumerate(utterances):
                if i in used_utt_idx:
                    continue
                if u["speaker"] == speaker and u["tick"] >= wav_tick:
                    if (
                        next_same_speaker_tick is not None
                        and u["tick"] >= next_same_speaker_tick
                    ):
                        break
                    matched_utt_i = i
                    break
            matched_bi_i: int | None = None
            if speaker == "assistant":
                for i, bi in enumerate(barge_ins):
                    if i in used_bi_idx:
                        continue
                    if bi["tick"] >= wav_tick:
                        if (
                            next_same_speaker_tick is not None
                            and bi["tick"] > next_same_speaker_tick
                        ):
                            break
                        matched_bi_i = i
                        break
            # Pick whichever unused event occurred earlier so a barged-in WAV never
            # steals a later delivered utterance.
            choose_bi = False
            if matched_bi_i is not None and matched_utt_i is not None:
                if barge_ins[matched_bi_i]["tick"] <= utterances[matched_utt_i]["tick"]:
                    choose_bi = True
            elif matched_bi_i is not None:
                choose_bi = True

            if choose_bi and matched_bi_i is not None:
                used_bi_idx.add(matched_bi_i)
                frac = float(barge_ins[matched_bi_i]["played_fraction"])
                if frac <= 0.0:
                    continue
                delivered_tick = barge_ins[matched_bi_i]["tick"]
                if frac < 1.0:
                    trim_s = max(0.05, dur_s * frac)
                    is_barged = True
            elif matched_utt_i is not None:
                used_utt_idx.add(matched_utt_i)
                delivered_tick = utterances[matched_utt_i]["tick"]
            else:
                continue

        mapped_t: float | None = None
        if tick_to_video_t:
            ref_tick = delivered_tick if delivered_tick is not None else wav_tick
            mapped_t = _interpolate_video_time(ref_tick, tick_to_video_t)
        if mapped_t is None and speaker == "assistant":
            if wav_tick in deliveries_by_tick:
                mapped_t = deliveries_by_tick[wav_tick]
            elif wav_tick in barge_in_start_by_dispatch_tick:
                mapped_t = barge_in_start_by_dispatch_tick[wav_tick]
        matched.append(
            (mapped_t, wav_tick, speaker, wav, dur_s, trim_s, is_barged, idx_wav)
        )

    # Sort timed clips chronologically before overlap clamping so async delayed
    # assistant turns do not push earlier human utterances out of order. When
    # some clips have no mapped timestamp (e.g. no io_index), preserve tick order
    # so untimed human clips are not pushed to the end of the episode.
    if matched and all(m[0] is not None for m in matched):
        ordered = sorted(
            matched,
            key=lambda m: (
                float(m[0] or 0.0),
                0 if m[2] == "assistant" else 1,
                m[1],
                m[7],
            ),
        )
    else:
        ordered = matched

    specs: list[ClipSpec] = []
    fallback_t = 0.0
    prev_end_s = -min_gap_s
    for mapped_t, _wav_tick, _speaker, wav, dur_s, trim_s, is_barged, _orig_i in ordered:
        start_s = max(0.0, float(mapped_t if mapped_t is not None else fallback_t))
        if specs and start_s < prev_end_s + min_gap_s:
            start_s = prev_end_s + min_gap_s
        effective_dur = trim_s if trim_s is not None else dur_s
        specs.append(
            ClipSpec(
                start_s=start_s,
                path=wav,
                duration_s=dur_s,
                trim_duration_s=trim_s,
                allow_overlap=is_barged,
            )
        )
        prev_end_s = max(prev_end_s, start_s + effective_dur)
        fallback_t = max(fallback_t, start_s + max(effective_dur, 2.0))
    return specs


def collect_timed_clips(
    audio_dir: Path,
    eval_json: Path | None = None,
    *,
    io_index: Path | None = None,
    dialogue_json: Path | None = None,
    video_fps: float = 4.0,
) -> list[tuple[float, Path]]:
    """Backward-compatible wrapper returning ``(start_s, wav_path)`` pairs."""
    return [
        (spec.start_s, spec.path)
        for spec in collect_timed_clip_specs(
            audio_dir,
            eval_json,
            io_index=io_index,
            dialogue_json=dialogue_json,
            video_fps=video_fps,
        )
    ]


def build_ffmpeg_command(
    video_in: Path,
    clips: list[tuple[float, Path]] | list[ClipSpec],
    video_out: Path,
    ffmpeg_bin: str = "ffmpeg",
    *,
    video_duration_s: float | None = None,
) -> list[str]:
    if not clips:
        raise ValueError("no WAV clips found to mux")
    specs: list[ClipSpec] = [
        spec
        for spec in (
            c
            if isinstance(c, ClipSpec)
            else ClipSpec(start_s=c[0], path=c[1], duration_s=_wav_duration_s(c[1]))
            for c in clips
        )
        if spec.duration_s > 0.0
    ]
    if not specs:
        raise ValueError("no valid non-empty WAV clips found to mux")
    cmd = [ffmpeg_bin, "-y", "-i", str(video_in)]
    filter_parts: list[str] = []
    mix_labels: list[str] = []
    max_audio_end_s = 0.0
    for idx, spec in enumerate(specs, start=1):
        cmd.extend(["-i", str(spec.path)])
        delay_ms = int(round(max(0.0, spec.start_s) * 1000.0))
        label = f"a{idx}"
        chain: list[str] = []
        if spec.trim_duration_s is not None and spec.trim_duration_s > 0.0:
            fade_d = min(0.03, spec.trim_duration_s * 0.25)
            fade_st = max(0.0, spec.trim_duration_s - fade_d)
            chain.append(
                f"atrim=0:{spec.trim_duration_s:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=out:st={fade_st:.3f}:d={fade_d:.3f}"
            )
            eff_dur = spec.trim_duration_s
        else:
            eff_dur = spec.duration_s
        chain.append(f"adelay={delay_ms}|{delay_ms}")
        filter_parts.append(f"[{idx}:a]{','.join(chain)}[{label}]")
        mix_labels.append(f"[{label}]")
        max_audio_end_s = max(max_audio_end_s, max(0.0, spec.start_s) + eff_dur)

    mix_expr = (
        f"{''.join(mix_labels)}amix=inputs={len(specs)}:duration=longest:normalize=0"
    )
    pad_video_s = 0.0
    if video_duration_s is not None and video_duration_s > 0.0:
        if max_audio_end_s <= video_duration_s:
            filter_parts.append(
                f"{mix_expr},apad=whole_dur={video_duration_s:.3f},asetpts=N[aout]"
            )
        else:
            pad_video_s = max_audio_end_s - video_duration_s + 0.25
            filter_parts.append(f"{mix_expr},asetpts=N[aout]")
    else:
        filter_parts.append(f"{mix_expr},asetpts=N[aout]")

    cmd.extend(["-filter_complex", ";".join(filter_parts)])
    if pad_video_s > 0.0:
        cmd.extend(
            [
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-map",
                "0:s?",
                "-vf",
                f"tpad=stop_mode=clone:stop_duration={pad_video_s:.3f}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-c:s",
                "copy",
                "-movflags",
                "+faststart",
                str(video_out),
            ]
        )
    else:
        cmd.extend(
            [
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-map",
                "0:s?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-c:s",
                "copy",
                "-movflags",
                "+faststart",
                str(video_out),
            ]
        )
    return cmd


def _find_eval_json(arm_dir: Path, task_id: str) -> Path | None:
    for p in sorted(arm_dir.rglob("*_taskpack_eval.json")):
        if task_id in p.name:
            return p
    for p in sorted(arm_dir.rglob("*_eval.json")):
        if not p.name.endswith("_taskpack_eval.json") and task_id in p.name:
            return p
    return None


def _discover_arm_jobs(
    arm_dir: Path,
) -> list[tuple[Path, Path, Path | None, Path | None, Path | None, float, Path]]:
    videos_dir = arm_dir / "videos"
    audio_root = arm_dir / "audio"
    out_dir = arm_dir / "videos_av"
    if not videos_dir.is_dir():
        return []
    mp4s = sorted(videos_dir.glob("*.mp4"))
    jobs: list[tuple[Path, Path, Path | None, Path | None, Path | None, float, Path]] = []
    for mp4 in mp4s:
        stem = mp4.stem
        task_audio_dir: Path | None = None
        task_id = stem
        if audio_root.is_dir():
            exact = audio_root / stem
            if exact.is_dir() and _has_episode_wavs(exact):
                task_audio_dir = exact
            else:
                for sub in sorted(p for p in audio_root.iterdir() if p.is_dir()):
                    if sub.name in stem and _has_episode_wavs(sub):
                        task_audio_dir = sub
                        task_id = sub.name
                        break
                if (
                    task_audio_dir is None
                    and len(mp4s) == 1
                    and _has_episode_wavs(audio_root)
                ):
                    task_audio_dir = audio_root
        if task_audio_dir is None:
            continue
        eval_json = _find_eval_json(arm_dir, task_id)
        io_index = _find_matching_file(arm_dir, task_id, "index.json")
        dialogue_json = _find_matching_file(arm_dir, task_id, "*_dialogue.json")
        video_fps = _load_report_video_fps(arm_dir, task_id, default_fps=4.0)
        jobs.append(
            (
                mp4,
                task_audio_dir,
                eval_json,
                io_index,
                dialogue_json,
                video_fps,
                out_dir / f"{stem}_av.mp4",
            )
        )
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Overlay episode WAV clips onto an observation MP4 video."
    )
    parser.add_argument("--arm-dir", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--eval-json", type=Path, default=None)
    parser.add_argument("--io-index", type=Path, default=None)
    parser.add_argument("--dialogue-json", type=Path, default=None)
    parser.add_argument("--video-fps", type=float, default=4.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.arm_dir is not None:
        if any(x is not None for x in (args.video, args.audio_dir, args.output)):
            parser.error("--arm-dir cannot be combined with --video/--audio-dir/--output")
        jobs = _discover_arm_jobs(args.arm_dir)
        if not jobs:
            print(f"No muxable video+audio pairs found under {args.arm_dir}")
            return 0
        ffmpeg_bin = "ffmpeg" if args.dry_run else find_ffmpeg()
        for (
            video_in,
            audio_dir,
            eval_json,
            io_index,
            dialogue_json,
            video_fps,
            video_out,
        ) in jobs:
            specs = collect_timed_clip_specs(
                audio_dir,
                eval_json,
                io_index=io_index,
                dialogue_json=dialogue_json,
                video_fps=video_fps,
            )
            if not specs:
                print(f"Skipping {video_in.name}: no delivered WAV clips in {audio_dir}")
                continue
            probed_dur = None if args.dry_run else _probe_video_duration_s(video_in, ffmpeg_bin)
            if probed_dur is not None:
                vid_dur = probed_dur
            else:
                rt = _load_realtime_timeline(io_index, dialogue_json, eval_json, video_fps)
                if rt is not None:
                    vid_dur = rt.total_duration_s
                else:
                    _, io_vid_dur = _tick_to_video_time_map(io_index, video_fps)
                    vid_dur = io_vid_dur
            cmd = build_ffmpeg_command(
                video_in,
                specs,
                video_out,
                ffmpeg_bin=ffmpeg_bin,
                video_duration_s=vid_dur,
            )
            if args.dry_run:
                print(" ".join(cmd))
            else:
                video_out.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(cmd, check=True)
                print(f"Muxed {len(specs)} clip(s) -> {video_out}")
        return 0

    if args.video is None or args.audio_dir is None or args.output is None:
        parser.error(
            "either --arm-dir or all of --video, --audio-dir, --output are required"
        )

    specs = collect_timed_clip_specs(
        args.audio_dir,
        args.eval_json,
        io_index=args.io_index,
        dialogue_json=args.dialogue_json,
        video_fps=args.video_fps,
    )
    if not specs:
        print(f"Skipping {args.video.name}: no delivered WAV clips in {args.audio_dir}")
        return 0
    ffmpeg_bin = "ffmpeg" if args.dry_run else find_ffmpeg()
    _, io_vid_dur = _tick_to_video_time_map(args.io_index, args.video_fps)
    vid_dur = (
        io_vid_dur
        if io_vid_dur is not None
        else (None if args.dry_run else _probe_video_duration_s(args.video, ffmpeg_bin))
    )
    cmd = build_ffmpeg_command(
        args.video,
        specs,
        args.output,
        ffmpeg_bin=ffmpeg_bin,
        video_duration_s=vid_dur,
    )
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    print(f"Muxed {len(specs)} clip(s) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

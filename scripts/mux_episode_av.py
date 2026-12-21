#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mux timestamped 16 kHz episode WAV utterances onto an FPV MP4 demo video.

Reads ``audio_dir/tickXXXX_{assistant,human}.wav`` alongside an episode's
``*_eval.json`` (which records ``sim_time_s`` / delivery timestamps) and overlays
spoken clips onto a silent FPV ``.mp4`` using ``ffmpeg`` (or ``imageio_ffmpeg``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def find_ffmpeg() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    for candidate in (
        Path("/mmfs1/gscratch/krishna/dan29/bin/ffmpeg"),
        *sorted(
            Path("/mmfs1/gscratch/krishna/dan29/isaac-sim-5.1-pydeps/imageio_ffmpeg/binaries").glob(
                "ffmpeg-*"
            )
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


def collect_timed_clips(
    audio_dir: Path, eval_json: Path | None = None
) -> list[tuple[float, Path]]:
    """Pair WAV files in ``audio_dir`` with start times in seconds."""
    deliveries_by_tick: dict[int, float] = {}
    if eval_json is not None and eval_json.is_file():
        data: dict[str, Any] = json.loads(eval_json.read_text())
        for turn in data.get("assistant_turns") or []:
            lat = turn.get("latency") if isinstance(turn, dict) else None
            if isinstance(lat, dict):
                tick = int(lat.get("dispatched_at_tick", turn.get("tick", 0)))
                start_s = float(lat.get("dispatched_at_s", 0.0)) + float(
                    lat.get("inference_latency_s", 0.0)
                )
                deliveries_by_tick[tick] = start_s
        for row in (data.get("counters") or {}).get("latency_deliveries") or []:
            tick = int(row.get("dispatched_at_tick", 0))
            start_s = float(row.get("dispatched_at_s", 0.0)) + float(
                row.get("inference_latency_s", 0.0)
            )
            deliveries_by_tick.setdefault(tick, start_s)

    clips: list[tuple[float, Path]] = []
    fallback_t = 0.0
    for wav in sorted(audio_dir.glob("tick*.wav")):
        stem = wav.stem
        tick_str = stem.split("_", 1)[0].replace("tick", "")
        tick = int(tick_str) if tick_str.isdigit() else len(clips)
        start_s = deliveries_by_tick.get(tick, fallback_t)
        clips.append((max(0.0, start_s), wav))
        fallback_t = max(fallback_t, start_s) + 2.0
    return clips


def build_ffmpeg_command(
    video_in: Path,
    clips: list[tuple[float, Path]],
    video_out: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    if not clips:
        raise ValueError("no WAV clips found to mux")
    cmd = [ffmpeg_bin, "-y", "-i", str(video_in)]
    filter_parts: list[str] = []
    mix_labels: list[str] = []
    for idx, (start_s, wav_path) in enumerate(clips, start=1):
        cmd.extend(["-i", str(wav_path)])
        delay_ms = int(round(start_s * 1000.0))
        label = f"a{idx}"
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[{label}]")
        mix_labels.append(f"[{label}]")
    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(clips)}:duration=longest:normalize=0[aout]"
    )
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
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


def _discover_arm_jobs(arm_dir: Path) -> list[tuple[Path, Path, Path | None, Path]]:
    videos_dir = arm_dir / "videos"
    audio_root = arm_dir / "audio"
    out_dir = arm_dir / "videos_av"
    if not videos_dir.is_dir():
        return []
    mp4s = sorted(videos_dir.glob("*.mp4"))
    jobs: list[tuple[Path, Path, Path | None, Path]] = []
    for mp4 in mp4s:
        stem = mp4.stem
        task_audio_dir: Path | None = None
        eval_json: Path | None = None
        task_id = stem
        if audio_root.is_dir():
            exact = audio_root / stem
            if exact.is_dir() and any(exact.glob("tick*.wav")):
                task_audio_dir = exact
            else:
                for sub in sorted(p for p in audio_root.iterdir() if p.is_dir()):
                    if sub.name in stem and any(sub.glob("tick*.wav")):
                        task_audio_dir = sub
                        task_id = sub.name
                        break
                if (
                    task_audio_dir is None
                    and len(mp4s) == 1
                    and any(audio_root.glob("tick*.wav"))
                ):
                    task_audio_dir = audio_root
        eval_json = _find_eval_json(arm_dir, task_id)
        if task_audio_dir is None:
            continue
        jobs.append((mp4, task_audio_dir, eval_json, out_dir / f"{stem}_av.mp4"))
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Overlay episode WAV clips onto an FPV MP4 video."
    )
    parser.add_argument("--arm-dir", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--eval-json", type=Path, default=None)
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
        for video_in, audio_dir, eval_json, video_out in jobs:
            clips = collect_timed_clips(audio_dir, eval_json)
            if not clips:
                print(f"Skipping {video_in.name}: no WAV clips in {audio_dir}")
                continue
            cmd = build_ffmpeg_command(video_in, clips, video_out, ffmpeg_bin=ffmpeg_bin)
            if args.dry_run:
                print(" ".join(cmd))
            else:
                video_out.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(cmd, check=True)
                print(f"Muxed {len(clips)} clip(s) -> {video_out}")
        return 0

    if args.video is None or args.audio_dir is None or args.output is None:
        parser.error("either --arm-dir or all of --video, --audio-dir, --output are required")

    clips = collect_timed_clips(args.audio_dir, args.eval_json)
    ffmpeg_bin = "ffmpeg" if args.dry_run else find_ffmpeg()
    cmd = build_ffmpeg_command(args.video, clips, args.output, ffmpeg_bin=ffmpeg_bin)
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    print(f"Muxed {len(clips)} clip(s) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

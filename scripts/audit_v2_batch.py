#!/usr/bin/env python3
"""Reusable Audit #1 (traces/harness/IOCapture) and Audit #2 (A/V CFR/subtitles/sync)
checker for InteractiveWorld v2 batch run directories.
"""

from __future__ import annotations

import argparse
import array
import collections
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from simulator.interaction.nl_grounding import find_sim_id_leaks

_SIM_TIME_RE = re.compile(r"sim_time_s=([0-9]+(?:\.[0-9]+)?)")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_XML_TAG_RE = re.compile(r"</?(?:reasoning|action|speak)>", re.IGNORECASE)
_RUBRIC_OR_POSE_RE = re.compile(
    r"Progress:\s*\d+/\d+\s*done|\byaw\s*=\s*-?\d+(?:\.\d+)?|\(-?\d+\.\d+\s*,\s*-?\d+\.\d+\)|\baction\s+\d+(?:\.\d+)?\b",
    re.IGNORECASE,
)
_SRT_TS_RE = re.compile(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)")
_DEFAULT_FFMPEG = "/mmfs1/gscratch/krishna/dan29/bin/ffmpeg"


def _parse_srt_human_windows(srt_path: Path) -> list[tuple[float, float]]:
    text = srt_path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
    windows: list[tuple[float, float]] = []
    prev_human_lines: set[str] = set()
    prev_overlap_end_s: float | None = None
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        h_lines = {ln for ln in lines if ln.startswith("Human:")}
        has_asst = any(ln.startswith("Assistant:") for ln in lines)
        m = _SRT_TS_RE.search(block)
        if not m:
            prev_human_lines = set()
            prev_overlap_end_s = None
            continue
        g = [int(x) for x in m.groups()]
        raw_s0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
        raw_s1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
        if has_asst:
            prev_human_lines = h_lines
            prev_overlap_end_s = raw_s1
            continue
        if not h_lines:
            prev_human_lines = set()
            prev_overlap_end_s = None
            continue
        is_overlap_tail = (
            bool(prev_human_lines)
            and prev_overlap_end_s is not None
            and abs(raw_s0 - prev_overlap_end_s) <= 0.05
            and h_lines.issubset(prev_human_lines)
        )
        if is_overlap_tail:
            prev_overlap_end_s = raw_s1
        else:
            prev_human_lines = set()
            prev_overlap_end_s = None
        s0 = raw_s0 + 0.1
        s1 = raw_s1 - 0.1
        min_dur = 0.35 if is_overlap_tail else 0.25
        if s1 - s0 >= min_dur:
            windows.append((s0, s1))
    return windows


def _parse_srt_assistant_windows(srt_path: Path) -> list[tuple[float, float]]:
    text = srt_path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
    windows: list[tuple[float, float]] = []
    prev_asst_lines: set[str] = set()
    prev_overlap_end_s: float | None = None
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        a_lines = {
            ln
            for ln in lines
            if ln.startswith("Assistant:")
            and not ln.startswith("Assistant: (declares the task finished)")
        }
        has_human = any(ln.startswith("Human:") for ln in lines)
        m = _SRT_TS_RE.search(block)
        if not m:
            prev_asst_lines = set()
            prev_overlap_end_s = None
            continue
        g = [int(x) for x in m.groups()]
        raw_s0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
        raw_s1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
        if has_human:
            prev_asst_lines = a_lines
            prev_overlap_end_s = raw_s1
            continue
        if not a_lines:
            prev_asst_lines = set()
            prev_overlap_end_s = None
            continue
        is_overlap_tail = (
            bool(prev_asst_lines)
            and prev_overlap_end_s is not None
            and abs(raw_s0 - prev_overlap_end_s) <= 0.05
            and a_lines.issubset(prev_asst_lines)
        )
        if is_overlap_tail:
            prev_overlap_end_s = raw_s1
        else:
            prev_asst_lines = set()
            prev_overlap_end_s = None
        s0 = raw_s0 + 0.1
        s1 = raw_s1 - 0.1
        min_dur = 0.35 if is_overlap_tail else 0.25
        if s1 - s0 >= min_dur:
            windows.append((s0, s1))
    return windows


def _count_silent_windows(samples: array.array, windows: list[tuple[float, float]]) -> int:
    silent = 0
    for s0, s1 in windows:
        lo = max(0, int(s0 * 24000))
        hi = min(len(samples), int(s1 * 24000))
        if hi <= lo:
            continue
        seg = samples[lo:hi]
        # Peak <= 64 int16 (< -54 dB) catches silently dropped clips even with ~5ms AAC tail bleed.
        if max(abs(min(seg)), abs(max(seg))) <= 64:
            silent += 1
    return silent


def _count_silent_av_cues(av_path: Path, srt_path: Path, ffmpeg_bin: str) -> tuple[int, int]:
    h_windows = _parse_srt_human_windows(srt_path)
    a_windows = _parse_srt_assistant_windows(srt_path)
    if (not h_windows and not a_windows) or not ffmpeg_bin:
        return 0, 0
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(av_path),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout:
        return 0, 0
    raw = proc.stdout
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
    if not samples:
        return len(h_windows), len(a_windows)
    return _count_silent_windows(samples, h_windows), _count_silent_windows(samples, a_windows)


def _count_silent_human_cues(av_path: Path, srt_path: Path, ffmpeg_bin: str) -> int:
    windows = _parse_srt_human_windows(srt_path)
    if not windows or not ffmpeg_bin:
        return 0
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(av_path),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout:
        return 0
    raw = proc.stdout
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
    if not samples:
        return len(windows)
    return _count_silent_windows(samples, windows)


def _strip_xml_tags(text: str) -> str:
    return _XML_TAG_RE.sub("", str(text or ""))


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    if Path(_DEFAULT_FFMPEG).is_file():
        return _DEFAULT_FFMPEG
    return ""


def _parse_duration_s(stderr: str) -> float | None:
    m = _DURATION_RE.search(stderr or "")
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600.0 + mi * 60.0 + s


def _delta_mcr(payload: dict[str, Any]) -> float:
    rel = payload.get("release_rubric_outcome") or {}
    if isinstance(rel, dict) and isinstance(rel.get("delta_mcr"), (int, float)):
        return float(rel["delta_mcr"])
    tg = payload.get("task_goal") or {}
    if tg.get("verification_points_define_success") and isinstance(
        tg.get("verification_points"), list
    ):
        vps = [vp for vp in tg["verification_points"] if isinstance(vp, dict)]
        ach_vps = [
            vp
            for vp in vps
            if str(vp.get("pred") or vp.get("predicate") or "").strip().lower()
            not in {"unmoved", "closed"}
            and str(vp.get("kind") or "").strip().lower() != "world_state_not"
        ]
        target_vps = ach_vps or vps
        if target_vps:
            return sum(1 for vp in target_vps if vp.get("ok") is True) / len(target_vps)
    shared = tg.get("shared_score")
    if isinstance(shared, dict) and isinstance(shared.get("progress"), (int, float)):
        return float(shared["progress"])
    n_ok = payload.get("n_sub_goals_ok")
    n_tot = payload.get("n_sub_goals")
    if isinstance(n_ok, (int, float)) and isinstance(n_tot, (int, float)) and n_tot > 0:
        return float(n_ok) / float(n_tot)
    subgoals = (
        tg.get("sub_goals")
        or tg.get("subgoals")
        or (payload.get("native_taskpack_outcome") or {}).get("subgoals")
        or []
    )
    eligible = [s for s in subgoals if isinstance(s, dict) and not s.get("baseline_excluded")]
    if eligible:
        met = sum(1 for s in eligible if (s.get("ok") is True or s.get("met") is True))
        return met / len(eligible)
    return 0.0


def _is_internal_human_event(ev: dict[str, Any]) -> bool:
    meta = ev.get("meta") if isinstance(ev.get("meta"), dict) else {}
    if meta.get("channel") == "action":
        return True
    if "ok" in meta and "channel" not in meta:
        return True
    txt = str(ev.get("text") or "").lstrip()
    return txt.startswith("<reasoning>") or txt.startswith("<action>")


def _subtitle_text_lines(raw: str, *, skip_webvtt: bool = False) -> list[str]:
    out: list[str] = []
    for line in (raw or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if skip_webvtt and s == "WEBVTT":
            continue
        if s.isdigit() or "-->" in s:
            continue
        out.append(s)
    return out


def _read_results_map(results_path: Path) -> dict[str, dict[str, Any]]:
    by_tag: dict[str, dict[str, Any]] = {}
    if not results_path.is_file():
        return by_tag
    for line in results_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        tag = row.get("tag")
        if isinstance(tag, str) and tag:
            by_tag[tag] = row
    return by_tag


def _audit_av(
    av_path: Path | None,
    srt_path: Path | None,
    *,
    sim_time_s: float,
    ffmpeg_bin: str,
    check_cfr: bool,
) -> tuple[dict[str, Any], list[str]]:
    flags: list[str] = []
    info: dict[str, Any] = {
        "av_present": av_path is not None and av_path.is_file(),
        "av_path": str(av_path) if av_path else "",
        "av_bytes": av_path.stat().st_size if av_path and av_path.is_file() else 0,
        "av_duration_s": None,
        "has_1280x720": False,
        "has_12fps": False,
        "has_audio": False,
        "has_subtitle": False,
        "cfr_ok": None,
        "n_frames": None,
        "first_pts": None,
        "pts_diffs": None,
        "subtitle_match": None,
    }
    if not info["av_present"]:
        flags.append("missing_av_mp4")
        return info, flags
    assert av_path is not None
    if not ffmpeg_bin:
        flags.append("ffmpeg_missing")
        return info, flags

    probe = subprocess.run(
        [ffmpeg_bin, "-nostdin", "-i", str(av_path)],
        capture_output=True,
        text=True,
        timeout=30,
    ).stderr
    dur = _parse_duration_s(probe)
    info["av_duration_s"] = dur
    info["has_1280x720"] = "1280x720" in probe
    info["has_12fps"] = bool(re.search(r"\b12(?:\.0+)?\s+fps\b", probe))
    info["has_audio"] = "Audio:" in probe
    info["has_subtitle"] = "Subtitle:" in probe
    if not info["has_1280x720"]:
        flags.append("av_not_1280x720")
    if not info["has_12fps"]:
        flags.append("av_not_12fps")
    if not info["has_audio"]:
        flags.append("av_missing_audio")
    if not info["has_subtitle"]:
        flags.append("av_missing_subtitle")
    if dur is not None and sim_time_s > 0.0 and dur + 0.25 < sim_time_s:
        flags.append(f"av_clipped({dur:.2f}s<{sim_time_s:.2f}s)")

    if check_cfr:
        crc = subprocess.run(
            [ffmpeg_bin, "-nostdin", "-i", str(av_path), "-map", "0:v:0", "-f", "framecrc", "-"],
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
        pts = [int(l.split(",")[2].strip()) for l in crc.splitlines() if l.startswith("0,")]
        diffs = sorted({b - a for a, b in zip(pts, pts[1:])}) if len(pts) > 1 else []
        info["n_frames"] = len(pts)
        info["first_pts"] = pts[0] if pts else None
        info["pts_diffs"] = diffs
        cfr_ok = bool(pts) and pts[0] == 0 and (len(pts) == 1 or diffs == [1])
        info["cfr_ok"] = cfr_ok
        if not cfr_ok:
            flags.append(f"av_non_cfr(first={info['first_pts']},diffs={diffs[:5]})")

    if srt_path is not None and srt_path.is_file() and info["has_subtitle"]:
        vtt = subprocess.run(
            [ffmpeg_bin, "-nostdin", "-i", str(av_path), "-map", "0:s:0", "-f", "webvtt", "-"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        srt_lines = _subtitle_text_lines(srt_path.read_text(encoding="utf-8", errors="ignore"))
        vtt_lines = _subtitle_text_lines(vtt, skip_webvtt=True)
        match = srt_lines == vtt_lines
        info["subtitle_match"] = match
        if not match:
            flags.append(f"subtitle_mismatch(srt={len(srt_lines)},vtt={len(vtt_lines)})")
    elif info["has_subtitle"] and (srt_path is None or not srt_path.is_file()):
        flags.append("missing_external_srt")

    if info["has_audio"] and srt_path is not None and srt_path.is_file():
        silent_h, silent_a = _count_silent_av_cues(av_path, srt_path, ffmpeg_bin)
        info["silent_human_audio_cues"] = silent_h
        info["silent_assistant_audio_cues"] = silent_a
        if silent_h > 0:
            flags.append(f"silent_human_audio_cues({silent_h})")
        if silent_a > 0:
            flags.append(f"silent_assistant_audio_cues({silent_a})")

    return info, flags


def audit_episode(
    ev_path: Path,
    *,
    ffmpeg_bin: str = "",
    check_cfr: bool = True,
    require_av: bool = False,
) -> dict[str, Any]:
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    tag = str(ev.get("tag") or ev_path.name.removesuffix("_taskpack_eval.json"))
    worker_dir = ev_path.parent
    arm_dir = worker_dir.parent.parent if worker_dir.parent.name == "workers" else worker_dir
    res_row = _read_results_map(worker_dir / "results.jsonl").get(tag) or {}
    dlg_path = worker_dir / f"{tag}_dialogue.json"
    dlg_events: list[dict[str, Any]] = []
    if dlg_path.is_file():
        dlg_data = json.loads(dlg_path.read_text(encoding="utf-8"))
        if isinstance(dlg_data, dict) and isinstance(dlg_data.get("events"), list):
            dlg_events = [e for e in dlg_data["events"] if isinstance(e, dict)]

    counters = ev.get("counters") or {}
    lat = counters.get("latency") or {}
    sim_time_s = float(lat.get("sim_time_s") or 0.0)
    io_blob = res_row.get("io_capture") or {}
    io_turns: list[dict[str, Any]] = list(io_blob.get("turns") or [])
    cap_errs: list[Any] = list(io_blob.get("capture_errors") or [])

    rechecks = 0
    turn_mismatch = 0
    unexplained_null_mode: list[int] = []
    interval_redeliveries = 0
    seen_iv: set[Any] = set()
    last_turn_num = max((int(t.get("turn", -1)) for t in io_turns if type(t.get("turn")) is int), default=-1)
    aborted_ticks_from_counters: set[int] = set()
    for row in (
        (counters.get("latency_barge_ins") or [])
        + (counters.get("latency_self_aborts") or [])
        + (counters.get("latency_superseded") or [])
    ):
        if isinstance(row, dict) and type(row.get("dispatched_at_tick")) is int:
            aborted_ticks_from_counters.add(int(row["dispatched_at_tick"]))

    for t in io_turns:
        t_num = t.get("turn")
        if t.get("heard") == "[in-flight recheck]":
            rechecks += 1
        lat_t = t.get("latency")
        if isinstance(lat_t, dict) and lat_t.get("dispatched_at_tick") is not None:
            if lat_t["dispatched_at_tick"] != t_num:
                turn_mismatch += 1
        cur_ivs = {
            f.get("interval")
            for f in (t.get("frames_new") or ())
            if isinstance(f, dict) and f.get("interval") is not None
        }
        if seen_iv & cur_ivs:
            interval_redeliveries += 1
        seen_iv |= cur_ivs
        if t.get("parsed_mode") is None and t.get("aborted_at_tick") is None:
            # Allow a single final turn left in-flight when episode hit max_ticks/timeout
            is_final_inflight = (
                t_num == last_turn_num
                and str(counters.get("stop_reason") or "") != "assistant_done"
            )
            if not is_final_inflight and isinstance(t_num, int):
                unexplained_null_mode.append(t_num)

    barge_list = [b for b in (counters.get("latency_barge_ins") or []) if isinstance(b, dict)]
    abort_list = [a for a in (counters.get("latency_self_aborts") or []) if isinstance(a, dict)]
    short_barge = sum(
        1
        for b in barge_list
        if float(b.get("played_fraction", 0.0) or 0.0) > 0.0
        and float(b.get("speech_duration_s", 0.0) or 0.0) * float(b.get("played_fraction", 0.0) or 0.0) < 0.12
    )
    short_abort = sum(
        1
        for a in abort_list
        if float(a.get("played_fraction", 0.0) or 0.0) > 0.0
        and float(a.get("speech_duration_s", 0.0) or 0.0) * float(a.get("played_fraction", 0.0) or 0.0) < 0.12
    )
    barge_under_2s = sum(
        1
        for b in barge_list
        if float(b.get("onset_latency_s", 99.0) or 99.0) < 2.0
    )

    sim_ts: list[float] = []
    hum_utts: list[str] = []
    asst_utts: list[str] = []
    from_queue_er = 0
    last_human_was_done_next = False
    consec_done_next = 0
    for e in dlg_events:
        ref = e.get("ref")
        if isinstance(ref, str):
            m = _SIM_TIME_RE.search(ref)
            if m:
                sim_ts.append(float(m.group(1)))
        if e.get("marker") == "streaming_early_reaction" and (e.get("meta") or {}).get("from_queue"):
            from_queue_er += 1
        if e.get("kind") == "marker" and e.get("marker") == "env_step":
            last_human_was_done_next = False
        elif e.get("kind") == "utterance":
            spk = str(e.get("speaker") or "").lower()
            txt = str(e.get("text") or "").strip()
            if spk == "human":
                if _is_internal_human_event(e):
                    last_human_was_done_next = False
                elif txt:
                    hum_utts.append(txt)
                    is_dn = "done" in txt.lower() and "next" in txt.lower()
                    if is_dn and last_human_was_done_next:
                        consec_done_next += 1
                    last_human_was_done_next = is_dn
            elif spk == "assistant" and txt:
                asst_utts.append(txt)
                last_human_was_done_next = False

    backward_jumps = sum(1 for a, b in zip(sim_ts, sim_ts[1:]) if b + 1e-3 < a)
    you_halluc = sum(1 for u in hum_utts + asst_utts if u in ("You", "You."))

    trace = ev.get("human_action_trace") or []
    parse_errs = sum(
        1
        for r in trace
        if "parse" in str(r.get("result", "")).lower()
        or "invalid" in str(r.get("retry_disposition", "")).lower()
    )

    task_id = str(ev.get("task_id") or res_row.get("task_id") or "")
    family = task_id.split("-")[0] if "-" in task_id else "UNKNOWN"
    n_ok = res_row.get("n_sub_goals_ok")
    n_tot = res_row.get("n_sub_goals")
    native = ev.get("native_taskpack_outcome") or res_row.get("native_taskpack_outcome") or {}
    strict_success = bool(native.get("strict_success"))
    ep_valid = bool(res_row.get("episode_valid", True))
    ev_valid = bool(ev.get("eval_valid", res_row.get("eval_valid", False)))

    flags: list[str] = []
    if not ep_valid:
        flags.append("episode_invalid")
    if not ev_valid:
        flags.append("eval_invalid")
    if cap_errs:
        flags.append(f"capture_errors({len(cap_errs)})")
    if turn_mismatch:
        flags.append(f"turn_mismatch({turn_mismatch})")
    if unexplained_null_mode:
        # Distinguish ticks known from counters (pre-ac3e892 unannotated aborts) from truly unknown
        unknown = [t for t in unexplained_null_mode if t not in aborted_ticks_from_counters]
        known_ab = [t for t in unexplained_null_mode if t in aborted_ticks_from_counters]
        if unknown:
            flags.append(f"null_mode_turns({len(unknown)}:{unknown[:5]})")
        if known_ab:
            flags.append(f"unannotated_aborted_turns({len(known_ab)}:{known_ab[:5]})")
    if interval_redeliveries:
        flags.append(f"interval_redeliveries({interval_redeliveries})")
    if backward_jumps:
        flags.append(f"backward_jumps({backward_jumps})")
    if consec_done_next:
        flags.append(f"consec_done_next({consec_done_next})")
    if short_barge:
        flags.append(f"short_barge_lt120ms({short_barge})")
    if short_abort:
        flags.append(f"short_abort_lt120ms({short_abort})")
    if from_queue_er:
        flags.append(f"from_queue_early_reaction({from_queue_er})")
    unspoken_with_audio = sum(
        1
        for row in (counters.get("latency_deliveries") or [])
        if isinstance(row, dict)
        and float(row.get("speech_duration_s") or 0.0) > 0.0
        and not row.get("spoken")
    )
    if unspoken_with_audio:
        flags.append(f"unspoken_with_audio({unspoken_with_audio})")
    if parse_errs:
        flags.append(f"parse_errs({parse_errs})")
    if you_halluc:
        flags.append(f"you_halluc({you_halluc})")

    role_mode = str(ev.get("role_mode") or counters.get("role_mode") or "wearable_assistant")
    assistant_object_interface = str(
        ev.get("assistant_object_interface")
        or counters.get("assistant_object_interface")
        or "full_ids"
    )
    nl_prompt_leaks = 0
    nl_prompt_leak_samples: list[str] = []
    nl_rubric_or_pose_leaks = 0
    nl_corrupt_requests = 0
    if assistant_object_interface == "nl_id_free":
        io_dir = worker_dir / f"{tag}_io"
        req_files = sorted(io_dir.glob("turn*_request*.json")) if io_dir.is_dir() else []
        if not req_files and len(io_turns) > 0:
            flags.append("nl_requests_missing")
        for rf in req_files:
            try:
                outer = json.loads(rf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                nl_corrupt_requests += 1
                continue
            if not isinstance(outer, dict):
                nl_corrupt_requests += 1
                continue
            inner = (
                outer["payload_as_sent"]
                if isinstance(outer.get("payload_as_sent"), dict)
                else outer
            )
            sys_txt = _strip_xml_tags(str(inner.get("system") or ""))
            sys_hits = find_sim_id_leaks(sys_txt)
            nl_rubric_or_pose_leaks += len(_RUBRIC_OR_POSE_RE.findall(sys_txt))
            if sys_hits:
                nl_prompt_leaks += len(sys_hits)
                for h in sys_hits:
                    if len(nl_prompt_leak_samples) < 5:
                        nl_prompt_leak_samples.append(f"{rf.name}:system:{h}")
            user_str = inner.get("user")
            if isinstance(user_str, str) and user_str:
                u_txt = _strip_xml_tags(user_str)
                u_hits = find_sim_id_leaks(u_txt)
                nl_rubric_or_pose_leaks += len(_RUBRIC_OR_POSE_RE.findall(u_txt))
                if u_hits:
                    nl_prompt_leaks += len(u_hits)
                    for h in u_hits:
                        if len(nl_prompt_leak_samples) < 5:
                            nl_prompt_leak_samples.append(f"{rf.name}:user:{h}")
            msgs = inner.get("messages")
            if isinstance(msgs, list):
                for msg in msgs:
                    if not isinstance(msg, dict):
                        continue
                    role_s = str(msg.get("role") or "user").lower()
                    if role_s == "assistant":
                        continue
                    m_txt = _strip_xml_tags(str(msg.get("text") or ""))
                    m_hits = find_sim_id_leaks(m_txt)
                    nl_rubric_or_pose_leaks += len(_RUBRIC_OR_POSE_RE.findall(m_txt))
                    if m_hits:
                        nl_prompt_leaks += len(m_hits)
                        for h in m_hits:
                            if len(nl_prompt_leak_samples) < 5:
                                nl_prompt_leak_samples.append(f"{rf.name}:{role_s}:{h}")
        if nl_corrupt_requests > 0:
            flags.append(f"nl_request_corrupt({nl_corrupt_requests})")
        if nl_prompt_leaks > 0:
            flags.append(f"nl_prompt_leaks({nl_prompt_leaks})")
        if nl_rubric_or_pose_leaks > 0:
            flags.append(f"nl_rubric_or_pose_leak({nl_rubric_or_pose_leaks})")
        if role_mode == "embodied_assistant":
            sup_leaks = 0
            for t in io_turns:
                for hi in (t.get("human_inputs") or ()):
                    if not isinstance(hi, dict):
                        continue
                    sp_hits = find_sim_id_leaks(str(hi.get("spoken") or ""))
                    if sp_hits:
                        sup_leaks += len(sp_hits)
                    for pk in ("system_prompt", "user_prompt"):
                        for h in find_sim_id_leaks(str(hi.get(pk) or "")):
                            if h.startswith(("hash_key:", "pseudo_id:", "objlist_header:", "guard_enum:")):
                                sup_leaks += 1
            if sup_leaks > 0:
                flags.append(f"supervisor_id_leaks({sup_leaks})")

    if role_mode == "embodied_assistant":
        aud = counters.get("audio")
        if isinstance(aud, dict):
            a_h_cnt = aud.get("human_utterances")
            d_h_cnt = counters.get("supervisor_interrupts")
            if (
                isinstance(a_h_cnt, int)
                and not isinstance(a_h_cnt, bool)
                and isinstance(d_h_cnt, int)
                and not isinstance(d_h_cnt, bool)
                and a_h_cnt != d_h_cnt
            ):
                flags.append(f"audio_human_count_mismatch(audio={a_h_cnt},delivered={d_h_cnt})")
            a_h_dur = aud.get("total_human_speech_s")
            l_h_dur = lat.get("total_human_speech_time_s")
            if (
                isinstance(a_h_dur, (int, float))
                and not isinstance(a_h_dur, bool)
                and isinstance(l_h_dur, (int, float))
                and not isinstance(l_h_dur, bool)
                and abs(float(a_h_dur) - float(l_h_dur)) > 0.25
            ):
                flags.append(
                    f"audio_human_dur_mismatch(audio={float(a_h_dur):.2f},lat={float(l_h_dur):.2f})"
                )
        wp = int(counters.get("walk_preempted") or 0)
        wc = int(counters.get("walk_chunks_emitted") or 0)
        mc = int(counters.get("manip_chunks_emitted") or 0)
        if wp > 0 and wc == 0 and mc > 0:
            flags.append("walk_manip_preempt_mismatch")
        n_env_steps = counters.get("n_env_steps")
        n_timed = lat.get("total_actions_timed") if isinstance(lat, dict) else None
        if (
            isinstance(n_env_steps, int)
            and not isinstance(n_env_steps, bool)
            and isinstance(n_timed, int)
            and not isinstance(n_timed, bool)
            and n_env_steps != n_timed
        ):
            flags.append(f"env_steps_actions_mismatch(env={n_env_steps},timed={n_timed})")

    tg_ev = ev.get("task_goal") or {}
    shared_sc = tg_ev.get("shared_score") or {}
    if tg_ev.get("verification_points_define_success") and isinstance(
        tg_ev.get("verification_points"), list
    ):
        vps = [vp for vp in tg_ev["verification_points"] if isinstance(vp, dict)]
        ach_vps = [
            vp
            for vp in vps
            if str(vp.get("pred") or vp.get("predicate") or "").strip().lower()
            not in {"unmoved", "closed"}
            and str(vp.get("kind") or "").strip().lower() != "world_state_not"
        ]
        prohib_n = len(vps) - len(ach_vps)
        if ach_vps:
            ok_ach = sum(1 for vp in ach_vps if vp.get("ok") is True)
            sub_goals_display = (
                f"{ok_ach}/{len(ach_vps)}(+{prohib_n}excl)"
                if prohib_n > 0
                else f"{ok_ach}/{len(ach_vps)}"
            )
        else:
            ok_all = sum(1 for vp in vps if vp.get("ok") is True)
            sub_goals_display = f"{ok_all}/{len(vps)}" if vps else "—"
    elif (
        isinstance(shared_sc, dict)
        and isinstance(shared_sc.get("n_achievements"), int)
        and isinstance(shared_sc.get("n_achievements_ok"), int)
        and int(shared_sc.get("n_prohibitions") or 0) > 0
    ):
        sub_goals_display = (
            f"{shared_sc['n_achievements_ok']}/{shared_sc['n_achievements']}"
            f"(+{int(shared_sc['n_prohibitions'])}excl)"
        )
    else:
        sub_goals_display = f"{n_ok}/{n_tot}" if n_tot is not None else "—"

    av_candidates = sorted((arm_dir / "videos_av").glob(f"*{tag}*_av.mp4")) if (arm_dir / "videos_av").is_dir() else []
    if not av_candidates and (arm_dir / "videos_av").is_dir() and task_id:
        av_candidates = sorted((arm_dir / "videos_av").glob(f"*{task_id}*_av.mp4"))
    srt_candidates = sorted((arm_dir / "videos").glob(f"*{tag}*.srt")) if (arm_dir / "videos").is_dir() else []
    if not srt_candidates and (arm_dir / "videos").is_dir() and task_id:
        srt_candidates = sorted((arm_dir / "videos").glob(f"*{task_id}*.srt"))

    av_info: dict[str, Any] = {"av_present": False}
    if require_av or av_candidates:
        aud_meta = counters.get("audio")
        no_delivered_audio = (
            isinstance(aud_meta, dict)
            and int(aud_meta.get("assistant_utterances") or 0) == 0
            and int(aud_meta.get("human_utterances") or 0) == 0
        )
        raw_candidates: list[Path] = []
        if not av_candidates and (arm_dir / "videos").is_dir():
            raw_candidates = [
                p
                for p in sorted((arm_dir / "videos").glob(f"*{tag}*.mp4"))
                if not p.name.endswith("_av.mp4")
            ]
            if not raw_candidates and task_id:
                raw_candidates = [
                    p
                    for p in sorted((arm_dir / "videos").glob(f"*{task_id}*.mp4"))
                    if not p.name.endswith("_av.mp4")
                ]
        if not av_candidates and no_delivered_audio and raw_candidates:
            raw_mp4 = raw_candidates[0]
            av_info = {
                "av_present": False,
                "av_skipped_no_audio": True,
                "raw_path": str(raw_mp4),
                "cfr_ok": None,
                "n_frames": None,
                "first_pts": None,
                "pts_diffs": None,
                "subtitle_match": None,
            }
            if not ffmpeg_bin:
                flags.append("ffmpeg_missing")
            elif check_cfr:
                crc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-nostdin",
                        "-i",
                        str(raw_mp4),
                        "-map",
                        "0:v:0",
                        "-f",
                        "framecrc",
                        "-",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                ).stdout
                pts = [
                    int(l.split(",")[2].strip())
                    for l in crc.splitlines()
                    if l.startswith("0,")
                ]
                diffs = (
                    sorted({b - a for a, b in zip(pts, pts[1:])})
                    if len(pts) > 1
                    else []
                )
                av_info["n_frames"] = len(pts)
                av_info["first_pts"] = pts[0] if pts else None
                av_info["pts_diffs"] = diffs
                cfr_ok = bool(pts) and pts[0] == 0 and (len(pts) == 1 or diffs == [1])
                av_info["cfr_ok"] = cfr_ok
                if not cfr_ok:
                    flags.append(
                        f"av_non_cfr(first={av_info['first_pts']},diffs={diffs[:5]})"
                    )
        else:
            av_info, av_flags = _audit_av(
                av_candidates[0] if av_candidates else None,
                srt_candidates[0] if srt_candidates else None,
                sim_time_s=sim_time_s,
                ffmpeg_bin=ffmpeg_bin,
                check_cfr=check_cfr,
            )
            flags.extend(av_flags)

    return {
        "tag": tag,
        "task_id": task_id,
        "family": family,
        "persona": str((counters.get("persona") or {}).get("name") or "none"),
        "assistant_model": str(ev.get("assistant_model") or ""),
        "human_model": str(ev.get("human_model") or ""),
        "episode_valid": ep_valid,
        "eval_valid": ev_valid,
        "stop_reason": str(counters.get("stop_reason") or ""),
        "n_sub_goals_ok": n_ok,
        "n_sub_goals": n_tot,
        "sub_goals_display": sub_goals_display,
        "delta_mcr": round(_delta_mcr({**ev, "n_sub_goals_ok": n_ok, "n_sub_goals": n_tot}), 4),
        "strict_success": strict_success,
        "wall_s": res_row.get("wall_s"),
        "sim_time_s": sim_time_s,
        "mean_inference_latency_s": float(lat.get("mean_inference_latency_s") or 0.0),
        "barge_ins": len(barge_list),
        "barge_under_2s": barge_under_2s,
        "self_aborts": len(abort_list),
        "talk_over_count": int(lat.get("talk_over_count") or 0),
        "total_talk_over_s": float(lat.get("total_talk_over_s") or 0.0),
        "rechecks": rechecks,
        "capture_errors": len(cap_errs),
        "turn_mismatch": turn_mismatch,
        "unexplained_null_mode": unexplained_null_mode,
        "interval_redeliveries": interval_redeliveries,
        "backward_jumps": backward_jumps,
        "consec_done_next": consec_done_next,
        "short_barge": short_barge,
        "short_abort": short_abort,
        "from_queue_early_reactions": from_queue_er,
        "parse_errs": parse_errs,
        "you_halluc": you_halluc,
        "role_mode": role_mode,
        "assistant_object_interface": assistant_object_interface,
        "nl_prompt_leaks": nl_prompt_leaks,
        "nl_prompt_leak_samples": nl_prompt_leak_samples,
        "nl_rubric_or_pose_leaks": nl_rubric_or_pose_leaks,
        "nl_grounding_ok": int(counters.get("nl_grounding_ok") or 0),
        "nl_grounding_fail": int(counters.get("nl_grounding_fail") or 0),
        "assistant_self_stop": int(counters.get("assistant_self_stop") or 0),
        "av": av_info,
        "bug_flags": flags,
        "path": str(ev_path),
    }


def _sum_budgets(roots: list[Path]) -> tuple[float, int]:
    total = 0.0
    n_files = 0
    seen: set[Path] = set()
    for root in roots:
        for bp in sorted(root.rglob("job_budget_*.json")):
            if bp in seen:
                continue
            seen.add(bp)
            try:
                data = json.loads(bp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            n_files += 1
            if isinstance(data, dict):
                val = (
                    data.get("total_spent_usd")
                    if data.get("total_spent_usd") is not None
                    else data.get("spent_usd")
                )
                if isinstance(val, (int, float)):
                    total += float(val)
                elif isinstance(data.get("total_usd"), (int, float)):
                    total += float(data["total_usd"])
    return round(total, 4), n_files


def audit_roots(
    roots: list[Path],
    *,
    check_cfr: bool = True,
    require_av: bool = False,
) -> dict[str, Any]:
    ffmpeg_bin = find_ffmpeg()
    ev_paths: list[Path] = []
    for root in roots:
        ev_paths.extend(sorted(root.rglob("*_taskpack_eval.json")))
    episodes = [
        audit_episode(p, ffmpeg_bin=ffmpeg_bin, check_cfr=check_cfr, require_av=require_av)
        for p in ev_paths
    ]
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for ep in episodes:
        by_fam[ep["family"]].append(ep)

    family_summary: dict[str, dict[str, Any]] = {}
    for fam in sorted(by_fam):
        eps = by_fam[fam]
        n = len(eps)
        n_barge = sum(e["barge_ins"] for e in eps)
        family_summary[fam] = {
            "n": n,
            "pass": sum(1 for e in eps if e["strict_success"]),
            "mean_dmcr": round(statistics.mean(e["delta_mcr"] for e in eps), 4),
            "mean_inf_lat_s": round(statistics.mean(e["mean_inference_latency_s"] for e in eps), 3),
            "barge_ins": n_barge,
            "barge_under_2s_rate": round(sum(e["barge_under_2s"] for e in eps) / n_barge, 3) if n_barge else None,
            "talk_over_count": sum(e["talk_over_count"] for e in eps),
            "total_talk_over_s": round(sum(e["total_talk_over_s"] for e in eps), 2),
            "flagged": sum(1 for e in eps if e["bug_flags"]),
        }

    spend_usd, n_budget_files = _sum_budgets(roots)
    n_barge_all = sum(e["barge_ins"] for e in episodes)
    return {
        "n_episodes": len(episodes),
        "n_pass": sum(1 for e in episodes if e["strict_success"]),
        "n_flagged": sum(1 for e in episodes if e["bug_flags"]),
        "mean_dmcr": round(statistics.mean(e["delta_mcr"] for e in episodes), 4) if episodes else 0.0,
        "barge_under_2s_rate": (
            round(sum(e["barge_under_2s"] for e in episodes) / n_barge_all, 3)
            if n_barge_all
            else None
        ),
        "spend_usd": spend_usd,
        "budget_files": n_budget_files,
        "family_summary": family_summary,
        "episodes": episodes,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(
        f"Episodes: {report['n_episodes']} | Pass: {report['n_pass']}/{report['n_episodes']} "
        f"| Mean dMCR: {report['mean_dmcr']*100:.1f}% | Flagged: {report['n_flagged']} "
        f"| Spend: ${report['spend_usd']:.2f} ({report['budget_files']} ledgers)"
    )
    print("\n| Family | n | Pass | Mean dMCR | InfLat(s) | Barge | <2sBarge | TalkOver | Flagged |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fam, s in report["family_summary"].items():
        b2 = f"{s['barge_under_2s_rate']*100:.0f}%" if s["barge_under_2s_rate"] is not None else "—"
        print(
            f"| {fam} | {s['n']} | {s['pass']}/{s['n']} | {s['mean_dmcr']*100:.1f}% "
            f"| {s['mean_inf_lat_s']:.2f} | {s['barge_ins']} | {b2} "
            f"| {s['talk_over_count']} ({s['total_talk_over_s']:.1f}s) | {s['flagged']} |"
        )
    print("\n| Task | Tag | Stop | SubGoals | dMCR | CapErr | Recheck | NullMode | Redeliv | BackJmp | CFR | SubMatch | Flags |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |")
    for e in report["episodes"]:
        sg = e.get("sub_goals_display") or (
            f"{e['n_sub_goals_ok']}/{e['n_sub_goals']}" if e["n_sub_goals"] is not None else "—"
        )
        av = e["av"] or {}
        cfr = "OK" if av.get("cfr_ok") is True else ("FAIL" if av.get("cfr_ok") is False else "—")
        sub = "OK" if av.get("subtitle_match") is True else ("FAIL" if av.get("subtitle_match") is False else "—")
        flags = ", ".join(e["bug_flags"]) if e["bug_flags"] else "CLEAN"
        print(
            f"| {e['task_id']} | {e.get('tag') or '—'} | {e['stop_reason']} | {sg} | {e['delta_mcr']*100:.0f}% "
            f"| {e['capture_errors']} | {e['rechecks']} | {len(e['unexplained_null_mode'])} "
            f"| {e['interval_redeliveries']} | {e['backward_jumps']} | {cfr} | {sub} | {flags} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", help="One or more batch output root directories")
    parser.add_argument("--no-check-cfr", action="store_true", help="Skip ffmpeg framecrc CFR check")
    parser.add_argument("--require-av", action="store_true", help="Flag missing videos_av/*_av.mp4")
    parser.add_argument("--json-out", default="", help="Optional JSON output report path")
    args = parser.parse_args()

    report = audit_roots(
        [Path(r) for r in args.roots],
        check_cfr=not args.no_check_cfr,
        require_av=args.require_av,
    )
    _print_report(report)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

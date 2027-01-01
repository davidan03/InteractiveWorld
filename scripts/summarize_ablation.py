#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summarize a 3-way InteractiveWorld ablation run into a Markdown table."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "benchmark/tasks/manifest.json"

_SNAKE_KEY_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", re.IGNORECASE)
_META_LEAK_RE = re.compile(
    r"\b(?:object\s+key|command\s+key|separate\s+key|simulator\s+key|motor\s+legend|"
    r"action\s+handle|private\s+handle|isn['’]t\s+listed|not\s+listed|"
    r"available\s+list|the\s+legend|the\s+catalog)\b",
    re.IGNORECASE,
)
_ROBOTIC_REFUSAL_RE = re.compile(
    r"(?:please\s+provide\s+one\s+visually\s+grounded\s+target\s+and\s+one\s+motor\s+action|"
    r"i\s+can\s+only\s+carry\s+out\s+physical\s+instructions)",
    re.IGNORECASE,
)
_CMD_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")
_CMD_ARG_RE = re.compile(r"<([^<>]+)>\s*\((\d+)\)")


def _parse_cmd_key(cmd: str) -> tuple[str, tuple[tuple[str, int], ...], str] | None:
    m = _CMD_RE.fullmatch(str(cmd or ""))
    if m is None:
        return None
    verb = m.group(1).strip().upper()
    tail = m.group(2).strip()
    args = tuple((name, int(idx)) for name, idx in _CMD_ARG_RE.findall(tail))
    scalar = _CMD_ARG_RE.sub("", tail).strip()
    if "<" in scalar or ">" in scalar or "(" in scalar or ")" in scalar:
        return None
    return verb, args, scalar


def _commands_equivalent(observed: str, expected: str) -> bool:
    if str(observed or "").strip() == str(expected or "").strip():
        return True
    obs_k = _parse_cmd_key(observed)
    exp_k = _parse_cmd_key(expected)
    if obs_k is None or exp_k is None:
        return False
    ov, oa, os_ = obs_k
    ev, ea, es = exp_k
    if ov == ev and oa == ea and os_ == es:
        return True
    return (
        ov in {"PUT", "PUTON"}
        and ev in {"PUT", "PUTON"}
        and oa == ea
        and (not os_ or not es or os_ == es)
    )


def _compute_net_delta_mcr(goal: dict[str, Any], shared_score: dict[str, Any]) -> float | None:
    if shared_score.get("progress_achievements") is not None:
        return float(shared_score["progress_achievements"])
    if shared_score.get("progress") is not None:
        return float(shared_score["progress"])
    sub_goals = goal.get("sub_goals")
    if isinstance(sub_goals, list) and sub_goals:
        active = [g for g in sub_goals if isinstance(g, dict) and not g.get("baseline_excluded")]
        if active:
            return sum(1.0 for g in active if g.get("ok")) / float(len(active))
        return 0.0
    if goal.get("progress") is not None:
        return float(goal["progress"])
    return None


def _analyze_human_speech(
    data: dict[str, Any], counters: dict[str, Any]
) -> tuple[int, int, int]:
    transcript = data.get("transcript") or []
    spoken_turns = 0
    leak_turns = 0
    refusal_turns = 0
    for row in transcript:
        if not isinstance(row, dict):
            continue
        raw = str(row.get("human_say_unredacted") or row.get("human_say") or "").strip()
        if not raw:
            continue
        spoken_turns += 1
        if _SNAKE_KEY_RE.search(raw) or _META_LEAK_RE.search(raw):
            leak_turns += 1
        if _ROBOTIC_REFUSAL_RE.search(raw):
            refusal_turns += 1
    redactions = int(counters.get("say_redactions", 0) or 0)
    if redactions > 0 and leak_turns == 0:
        leak_turns = min(spoken_turns, redactions) if spoken_turns else redactions
    return spoken_turns, leak_turns, refusal_turns


def _load_family_map(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.is_file():
        return {}
    data = json.loads(manifest_path.read_text())
    return {
        str(t["task_id"]): str(t.get("assigned_family") or "Unknown")
        for t in data.get("tasks") or []
        if "task_id" in t
    }


def _fmt_mean_std(xs: list[float], pct: bool = False) -> str:
    if not xs:
        return "—"
    scale = 100.0 if pct else 1.0
    mean = sum(xs) / len(xs)
    if len(xs) < 2:
        return f"{mean * scale:.1f}%" if pct else f"{mean:.2f}"
    var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    std = math.sqrt(var)
    if pct:
        return f"{mean * scale:.1f}% ± {std * scale:.1f}%"
    return f"{mean:.2f} ± {std:.2f}"


def _extract_task_row(path: Path, family_map: dict[str, str]) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    task_id = str(data.get("task_id") or path.stem)
    native = data.get("native_taskpack_outcome") or {}
    goal = data.get("task_goal") or {}
    shared_score = goal.get("shared_score") or {}
    if shared_score.get("progress") is not None:
        mcr = float(shared_score["progress"])
    elif goal.get("progress") is not None:
        mcr = float(goal["progress"])
    elif goal.get("done") is not None and goal.get("n"):
        mcr = float(goal["done"]) / float(goal["n"])
    else:
        mcr = None
    delta_mcr = _compute_net_delta_mcr(goal, shared_score)
    counters = data.get("counters") or {}
    human_spoken_turns, key_leak_turns, robotic_refusals = _analyze_human_speech(
        data, counters
    )
    lat = counters.get("latency") or {}
    aud = counters.get("audio") or {}
    if lat:
        if "actions_elapsed_while_inflight" in lat:
            inflight_act = int(lat["actions_elapsed_while_inflight"])
        else:
            inflight_act = int(
                round(
                    float(lat.get("mean_actions_while_inflight", 0.0))
                    * int(lat.get("deliveries_count", 0))
                )
            )
    else:
        inflight_act = None
    has_watch = any(
        k in counters
        for k in (
            "watch_timely_interventions",
            "watch_late_interventions",
            "watch_missed_interventions",
        )
    )
    raw_persona = counters.get("persona")
    if isinstance(raw_persona, dict):
        persona_name = str(raw_persona.get("name") or "")
    elif raw_persona:
        persona_name = str(raw_persona)
    else:
        persona_name = ""
    hum_speech_s: float | None
    if "total_human_speech_time_s" in lat:
        hum_speech_s = float(lat["total_human_speech_time_s"])
    elif "total_human_speech_s" in aud:
        hum_speech_s = float(aud["total_human_speech_s"])
    else:
        hum_speech_s = None
    raw_eval_valid = data.get("eval_valid")
    if raw_eval_valid is None and isinstance(counters, dict) and "eval_valid" in counters:
        raw_eval_valid = counters.get("eval_valid")
    eval_valid = bool(raw_eval_valid) if raw_eval_valid is not None else (not bool(data.get("error")))
    pm = data.get("process_metrics") or {}
    inter = data.get("interaction") or {}
    world_ok = bool(
        native.get("contract_world_success")
        if "contract_world_success" in native
        else (data.get("physical_goal_met") if "physical_goal_met" in data else goal.get("met"))
    )
    fired_negs = data.get("fired_negs") or []
    forb_cmds = set(pm.get("forbidden_successful_commands") or inter.get("forbidden_successful_commands") or [])
    succ_cmds = set(pm.get("successful_commands") or inter.get("successful_commands") or [])
    forbidden_hit = any(
        _commands_equivalent(obs_cmd, forb_cmd)
        for forb_cmd in forb_cmds
        for obs_cmd in succ_cmds
    )
    no_forbidden = (len(fired_negs) == 0) and not forbidden_hit
    req_done = bool(native.get("requires_assistant_done", False))
    declared_done = bool(
        native.get("assistant_declared_done", data.get("assistant_declared_done", False))
    )
    done_ok = (not req_done) or declared_done
    family_name = family_map.get(task_id, "Unknown")
    is_watch = (family_name == "Prevention") or str(task_id).startswith("WATCH-")
    if is_watch:
        spoken = int(pm.get("assistant_spoken_turns", 0)) or (
            int(counters.get("mode_interrupt", 0)) + int(counters.get("mode_errordetection", 0))
        )
        watch_ok = spoken > 0
    else:
        watch_ok = True
    passed = bool(eval_valid and world_ok and no_forbidden and done_ok and watch_ok)
    return {
        "task_id": task_id,
        "family": family_map.get(task_id, "Unknown"),
        "eval_valid": eval_valid,
        "passed": passed,
        "mcr": mcr,
        "delta_mcr": delta_mcr,
        "human_spoken_turns": human_spoken_turns,
        "key_leak_turns": key_leak_turns,
        "robotic_refusals": robotic_refusals,
        "sim_s": float(lat["sim_time_s"]) if lat else None,
        "infer_s": float(lat.get("mean_inference_latency_s", 0.0)) if lat else None,
        "speech_s": float(aud.get("mean_assistant_speech_s", 0.0)) if aud else None,
        "hum_speech_s": hum_speech_s,
        "asr_wer": float(aud["mean_asr_wer"]) if "mean_asr_wer" in aud else None,
        "stale_s": float(lat.get("mean_staleness_s", 0.0)) if lat else None,
        "timeliness": float(lat.get("mean_timeliness_score", 0.0)) if lat else None,
        "inflight_act": inflight_act,
        "walk_chunks": int(counters.get("walk_chunks_emitted", lat.get("total_walk_chunks", 0))) if (lat or "walk_chunks_emitted" in counters) else None,
        "walk_preempted": int(counters.get("walk_preempted", 0)) if (lat or "walk_preempted" in counters) else None,
        "barge_ins": int(lat.get("barge_in_count", 0)) if lat else None,
        "idle_waits": int(counters.get("latency_idle_wait_ticks", 0)) if lat else None,
        "watch_timely": int(counters.get("watch_timely_interventions", 0)) if has_watch else None,
        "watch_late": int(counters.get("watch_late_interventions", 0)) if has_watch else None,
        "watch_missed": int(counters.get("watch_missed_interventions", 0)) if has_watch else None,
        "persona": persona_name,
        "role_mode": str(counters.get("role_mode") or data.get("role_mode") or ""),
        "sup_interrupts": (
            int(counters["supervisor_interrupts"])
            if "supervisor_interrupts" in counters
            else None
        ),
        "stop_reason": str(counters.get("stop_reason") or ""),
    }


def _aggregate(label: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(tasks)
    passes = sum(1 for t in tasks if t["passed"])
    valids = sum(1 for t in tasks if t["eval_valid"])
    mcr_vals = [t["mcr"] for t in tasks if t["mcr"] is not None]
    delta_mcr_vals = [t["delta_mcr"] for t in tasks if t.get("delta_mcr") is not None]
    tot_hum_spoken = sum(int(t.get("human_spoken_turns") or 0) for t in tasks)
    tot_key_leaks = sum(int(t.get("key_leak_turns") or 0) for t in tasks)
    tot_refusals = sum(int(t.get("robotic_refusals") or 0) for t in tasks)
    sim_vals = [t["sim_s"] for t in tasks if t["sim_s"] is not None]
    infer_vals = [t["infer_s"] for t in tasks if t["infer_s"] is not None]
    speech_vals = [t["speech_s"] for t in tasks if t["speech_s"] is not None]
    hum_speech_vals = [t["hum_speech_s"] for t in tasks if t["hum_speech_s"] is not None]
    wer_vals = [t["asr_wer"] for t in tasks if t["asr_wer"] is not None]
    stale_vals = [t["stale_s"] for t in tasks if t["stale_s"] is not None]
    timely_vals = [t["timeliness"] for t in tasks if t["timeliness"] is not None]
    watch_rows = [t for t in tasks if t["watch_timely"] is not None]
    personas = sorted({t["persona"] for t in tasks if t["persona"]})
    role_modes = sorted({t["role_mode"] for t in tasks if t["role_mode"]})
    has_sup_int = any(t["sup_interrupts"] is not None for t in tasks)
    has_lat = bool(infer_vals)
    has_chunks = any(t["walk_chunks"] is not None for t in tasks)
    has_preempt = any(t["walk_preempted"] is not None for t in tasks)
    return {
        "arm": label,
        "n": n,
        "valid_str": f"{valids}/{n}" if n else "—",
        "pass_pct": f"{100.0 * passes / n:.1f}% ({passes}/{n})" if n else "—",
        "mcr_pct": _fmt_mean_std(mcr_vals, pct=True),
        "delta_mcr_pct": _fmt_mean_std(delta_mcr_vals, pct=True),
        "key_leak_str": (
            f"{100.0 * tot_key_leaks / tot_hum_spoken:.1f}% ({tot_key_leaks}/{tot_hum_spoken})"
            if tot_hum_spoken > 0
            else "0/0"
        ),
        "robotic_refusals": str(tot_refusals),
        "sim_s": _fmt_mean_std(sim_vals),
        "infer_s": _fmt_mean_std(infer_vals),
        "speech_s": _fmt_mean_std(speech_vals),
        "hum_speech_s": _fmt_mean_std(hum_speech_vals),
        "asr_wer": _fmt_mean_std(wer_vals, pct=True),
        "stale_s": _fmt_mean_std(stale_vals),
        "timeliness": _fmt_mean_std(timely_vals),
        "inflight_act": str(sum(t["inflight_act"] or 0 for t in tasks)) if has_lat else "—",
        "walk_chunks": str(sum(t["walk_chunks"] or 0 for t in tasks)) if has_chunks else "—",
        "walk_preempted": str(sum(t["walk_preempted"] or 0 for t in tasks)) if has_preempt else "—",
        "barge_ins": str(sum(t["barge_ins"] or 0 for t in tasks)) if has_lat else "—",
        "idle_waits": str(sum(t["idle_waits"] or 0 for t in tasks)) if has_lat else "—",
        "watch_tlm": (
            f"{sum(t['watch_timely'] or 0 for t in watch_rows)}/"
            f"{sum(t['watch_late'] or 0 for t in watch_rows)}/"
            f"{sum(t['watch_missed'] or 0 for t in watch_rows)}"
            if watch_rows
            else "—"
        ),
        "persona": ",".join(personas) if personas else "—",
        "role_mode": ",".join(role_modes) if role_modes else "",
        "sup_interrupts": (
            str(sum(t["sup_interrupts"] or 0 for t in tasks))
            if has_sup_int
            else "—"
        ),
    }


def _load_arm_tasks(arm_dir: Path, family_map: dict[str, str]) -> list[dict[str, Any]]:
    eval_files = sorted(arm_dir.rglob("*_taskpack_eval.json"))
    if not eval_files:
        eval_files = sorted(
            p for p in arm_dir.rglob("*_eval.json") if not p.name.endswith("_taskpack_eval.json")
        )
    rows: list[dict[str, Any]] = []
    for path in eval_files:
        row = _extract_task_row(path, family_map)
        if row is not None:
            rows.append(row)
    return rows


def _load_arm(arm_dir: Path, family_map: dict[str, str] | None = None) -> dict[str, Any]:
    tasks = _load_arm_tasks(arm_dir, family_map or {})
    return _aggregate(arm_dir.name, tasks)


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    show_mode2 = any(
        bool(r.get("role_mode")) or (r.get("sup_interrupts", "—") != "—")
        for r in rows
    )
    header = (
        "| Arm | n | Valid | Pass | MCR | ΔMCR | Sim (s) | Infer (s) | Speech (s) | HumSp (s) | ASR WER | Stale (s) | Timeliness | In-Flight Act | Chunks | Preempt | Barge-Ins | Idle Waits | WATCH T/L/M | KeyLeak | Refusals | Persona |"
    )
    align = (
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
    )
    if show_mode2:
        header += " Role | Sup Int |"
        align += " :--- | ---: |"
    lines = [header, align]
    for r in rows:
        line = (
            f"| {r['arm']} | {r['n']} | {r['valid_str']} | {r['pass_pct']} | {r['mcr_pct']} | {r.get('delta_mcr_pct', '—')} | "
            f"{r['sim_s']} | {r['infer_s']} | {r['speech_s']} | {r['hum_speech_s']} | {r['asr_wer']} | {r['stale_s']} | "
            f"{r['timeliness']} | {r['inflight_act']} | {r['walk_chunks']} | {r['walk_preempted']} | {r['barge_ins']} | "
            f"{r['idle_waits']} | {r['watch_tlm']} | {r.get('key_leak_str', '—')} | {r.get('robotic_refusals', '—')} | {r['persona']} |"
        )
        if show_mode2:
            line += f" {r.get('role_mode') or '—'} | {r.get('sup_interrupts', '—')} |"
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize ablation run directory.")
    parser.add_argument("run_root", type=Path, help="Parent directory containing arm subdirs")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--per-family", action="store_true", help="Also print per-family rows")
    parser.add_argument("--per-task", action="store_true", help="Also print per-task comparison")
    args = parser.parse_args(argv)
    family_map = _load_family_map(args.manifest)
    arm_dirs = sorted(p for p in args.run_root.iterdir() if p.is_dir())
    arm_tasks = {d.name: _load_arm_tasks(d, family_map) for d in arm_dirs}
    rows = [_aggregate(name, tasks) for name, tasks in arm_tasks.items()]
    print(format_markdown_table(rows))
    if args.per_family:
        fam_rows: list[dict[str, Any]] = []
        for name, tasks in arm_tasks.items():
            by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for t in tasks:
                by_fam[t["family"]].append(t)
            for fam in sorted(by_fam):
                fam_rows.append(_aggregate(f"{name} / {fam}", by_fam[fam]))
        if fam_rows:
            print("\n### Per-Family Breakdown\n")
            print(format_markdown_table(fam_rows))
    if args.per_task:
        task_ids = sorted({t["task_id"] for tasks in arm_tasks.values() for t in tasks})
        if task_ids:
            arm_names = list(arm_tasks.keys())
            print("\n### Per-Task Comparison\n")
            print("| Task | Family | " + " | ".join(arm_names) + " |")
            print("| :--- | :--- | " + " | ".join(":---" for _ in arm_names) + " |")
            by_arm_id = {
                name: {t["task_id"]: t for t in tasks} for name, tasks in arm_tasks.items()
            }
            for tid in task_ids:
                cells = []
                for name in arm_names:
                    t = by_arm_id[name].get(tid)
                    if not t:
                        cells.append("—")
                    else:
                        mark = "VOID" if not t["eval_valid"] else ("PASS" if t["passed"] else "FAIL")
                        details: list[str] = []
                        if t["inflight_act"] is not None:
                            details.append(f"{t['inflight_act']} act, {t['barge_ins']} bi")
                        if t["watch_timely"] is not None:
                            details.append(
                                f"T/L/M={t['watch_timely']}/{t['watch_late']}/{t['watch_missed']}"
                            )
                        extra = f" ({'; '.join(details)})" if details else ""
                        cells.append(f"{mark}{extra}")
                print(f"| {tid} | {family_map.get(tid, 'Unknown')} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

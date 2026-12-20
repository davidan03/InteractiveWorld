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
from pathlib import Path
from typing import Any


def _load_arm(arm_dir: Path) -> dict[str, Any]:
    eval_files = sorted(arm_dir.rglob("*_taskpack_eval.json"))
    if not eval_files:
        eval_files = sorted(
            p for p in arm_dir.rglob("*_eval.json") if not p.name.endswith("_taskpack_eval.json")
        )

    n_tasks = 0
    passes = 0
    mcr_vals: list[float] = []
    lat_infer: list[float] = []
    lat_stale: list[float] = []
    lat_timely: list[float] = []
    sim_times: list[float] = []
    speech_s: list[float] = []
    inflight_actions = 0
    barge_ins = 0

    for path in eval_files:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        n_tasks += 1
        native = data.get("native_taskpack_outcome") or {}
        goal = data.get("task_goal") or {}
        if native.get("strict_success") or goal.get("met"):
            passes += 1
        if goal.get("n"):
            mcr_vals.append(float(goal.get("done", 0)) / float(goal["n"]))
        counters = data.get("counters") or {}
        lat = counters.get("latency") or {}
        if lat:
            lat_infer.append(float(lat.get("mean_inference_latency_s", 0.0)))
            lat_stale.append(float(lat.get("mean_staleness_s", 0.0)))
            lat_timely.append(float(lat.get("mean_timeliness_score", 0.0)))
            sim_times.append(float(lat.get("sim_time_s", 0.0)))
            inflight_actions += int(lat.get("actions_elapsed_while_inflight", 0))
            barge_ins += int(lat.get("barge_in_count", 0))
        aud = counters.get("audio") or {}
        if aud:
            speech_s.append(float(aud.get("mean_assistant_speech_s", 0.0)))

    def _mean(xs: list[float]) -> str:
        return f"{sum(xs) / len(xs):.2f}" if xs else "—"

    return {
        "arm": arm_dir.name,
        "n": n_tasks,
        "pass_pct": f"{100.0 * passes / n_tasks:.1f}%" if n_tasks else "—",
        "mcr_pct": f"{100.0 * sum(mcr_vals) / len(mcr_vals):.1f}%" if mcr_vals else "—",
        "sim_s": _mean(sim_times),
        "infer_s": _mean(lat_infer),
        "speech_s": _mean(speech_s),
        "stale_s": _mean(lat_stale),
        "timeliness": _mean(lat_timely),
        "inflight_act": str(inflight_actions) if lat_infer else "—",
        "barge_ins": str(barge_ins) if lat_infer else "—",
    }


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Arm | n | Pass | MCR | Sim (s) | Infer (s) | Speech (s) | Stale (s) | Timeliness | In-Flight Act | Barge-Ins |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {r['n']} | {r['pass_pct']} | {r['mcr_pct']} | "
            f"{r['sim_s']} | {r['infer_s']} | {r['speech_s']} | {r['stale_s']} | "
            f"{r['timeliness']} | {r['inflight_act']} | {r['barge_ins']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize ablation run directory.")
    parser.add_argument("run_root", type=Path, help="Parent directory containing arm subdirs")
    args = parser.parse_args(argv)
    arm_dirs = sorted(p for p in args.run_root.iterdir() if p.is_dir())
    rows = [_load_arm(d) for d in arm_dirs]
    print(format_markdown_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

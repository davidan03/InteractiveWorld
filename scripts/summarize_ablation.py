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
    reports_dir = arm_dir / "reports"
    task_files = sorted(reports_dir.glob("*.json")) if reports_dir.is_dir() else []
    eval_files = sorted(arm_dir.rglob("*_eval.json"))

    n_tasks = 0
    passes = 0
    mcr_vals: list[float] = []
    lat_infer: list[float] = []
    lat_stale: list[float] = []
    lat_timely: list[float] = []
    speech_s: list[float] = []
    barge_ins = 0

    for path in task_files:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        n_tasks += 1
        score = data.get("score") or data.get("native_score") or {}
        if score.get("success"):
            passes += 1
        if "completion_rate" in score:
            mcr_vals.append(float(score["completion_rate"]))
        elif score.get("n_total"):
            mcr_vals.append(float(score.get("n_done", 0)) / float(score["n_total"]))

    for path in eval_files:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        counters = data.get("counters") or {}
        lat = counters.get("latency") or {}
        if lat:
            lat_infer.append(float(lat.get("mean_inference_latency_s", 0.0)))
            lat_stale.append(float(lat.get("mean_staleness_s", 0.0)))
            lat_timely.append(float(lat.get("mean_timeliness_score", 0.0)))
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
        "infer_s": _mean(lat_infer),
        "speech_s": _mean(speech_s),
        "stale_s": _mean(lat_stale),
        "timeliness": _mean(lat_timely),
        "barge_ins": str(barge_ins) if lat_infer else "—",
    }


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Arm | n | Pass | MCR | Infer (s) | Speech (s) | Stale (s) | Timeliness | Barge-Ins |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {r['n']} | {r['pass_pct']} | {r['mcr_pct']} | "
            f"{r['infer_s']} | {r['speech_s']} | {r['stale_s']} | "
            f"{r['timeliness']} | {r['barge_ins']} |"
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

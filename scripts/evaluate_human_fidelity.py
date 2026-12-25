#!/usr/bin/env python3
"""Evaluate Human-simulator fidelity across local VLMs vs frontier API teacher.

Computes protocol hygiene (valid XML, action syntax/execution validity, collision/loop
rate, key leakage, refusals), task outcome calibration (ΔMCR, pass, world=True, MAE vs
reference), behavioral dynamics (turns, action/speak mix, words/utterance, barge-ins,
streaming early reactions, human latency), and rank-order correlation across tasks/models.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any


_KEY_LEAK_RE = re.compile(
    r"<[a-z0-9_]+>\s*\(\d+\)"
    r"|\b(?:surf|item|unit|obj|container)_[a-z0-9_]+\b"
    r"|\b(?:private action syntax|motor legend|motor name|simulator id|answer key)\b",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\b(?:as an ai|i cannot comply|private action syntax|against my instructions)\b",
    re.IGNORECASE,
)

_REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_STUB_REASONING_RE = re.compile(
    r"^(?:not\s+provided|withheld|\[withheld\]|not\s+shared|omitted|hidden|none|n/?a|no\s+reasoning|—|--|-|\.+|\s*)\.?$",
    re.IGNORECASE,
)


def _is_stub_reasoning(raw: str) -> bool:
    m = _REASONING_RE.search(raw or "")
    text = (m.group(1) if m else "").strip()
    if len(text) < 12:
        return True
    return _STUB_REASONING_RE.match(text) is not None


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 0 or vy <= 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(vx * vy)


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson(_rank(xs), _rank(ys))


def _delta_mcr(ev: dict[str, Any]) -> float:
    tg = ev.get("task_goal") or {}
    shared = tg.get("shared_score")
    if isinstance(shared, dict) and isinstance(shared.get("progress"), (int, float)):
        return float(shared["progress"])
    rel = ev.get("release_rubric_outcome") or {}
    if isinstance(rel, dict) and rel.get("delta_mcr") is not None:
        return float(rel["delta_mcr"])
    subgoals = (
        tg.get("sub_goals")
        or tg.get("subgoals")
        or (ev.get("native_taskpack_outcome") or {}).get("subgoals")
        or []
    )
    eligible = [s for s in subgoals if isinstance(s, dict) and not s.get("baseline_excluded")]
    if eligible:
        met = sum(1 for s in eligible if (s.get("ok") is True or s.get("met") is True))
        return met / len(eligible)
    prog = tg.get("progress")
    if isinstance(prog, (int, float)):
        return float(prog)
    return 1.0 if bool(tg.get("met")) else 0.0


def _collect_eval_files(patterns: list[str]) -> list[str]:
    found: set[str] = set()
    for pat in patterns:
        for base in glob.glob(pat):
            p = Path(base)
            if p.is_file() and p.name.endswith("_eval.json") and not p.name.endswith("_taskpack_eval.json"):
                found.add(str(p))
            elif p.is_dir():
                for c in glob.glob(str(p / "*" / "workers" / "*" / "*_eval.json")):
                    if not c.endswith("_taskpack_eval.json"):
                        found.add(c)
                for c in glob.glob(str(p / "workers" / "*" / "*_eval.json")):
                    if not c.endswith("_taskpack_eval.json"):
                        found.add(c)
    return sorted(found)


def analyze_group(label: str, patterns: list[str]) -> dict[str, Any]:
    eval_files = _collect_eval_files(patterns)
    rows: list[dict[str, Any]] = []
    for p in eval_files:
        try:
            ev = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        if ev.get("error"):
            rows.append({"path": p, "task_id": ev.get("task_id"), "error": ev.get("error")})
            continue
        counters = ev.get("counters") or {}
        lat = counters.get("latency") or {}
        hat = ev.get("human_action_trace") or []
        transcript = ev.get("transcript") or []
        tg = ev.get("task_goal") or {}
        rel = ev.get("release_rubric_outcome") or {}
        native = ev.get("native_taskpack_outcome") or {}

        n_act = len(hat)
        n_act_ok = sum(1 for s in hat if str(s.get("result") or "") == "succeeded")
        n_act_fail = sum(1 for s in hat if str(s.get("result") or "") in {"failed", "rejected"})
        # Detect consecutive duplicate commands
        n_repeat_cmd = 0
        prev_cmd = ""
        for s in hat:
            cmd = str(s.get("command") or "").strip()
            if cmd and cmd == prev_cmd and str(s.get("result") or "") != "succeeded":
                n_repeat_cmd += 1
            prev_cmd = cmd

        # Transcript speech hygiene + XML validity
        model_turns = [t for t in transcript if t.get("human_model_call") is True]
        n_model_turns = len(model_turns)
        n_valid_xml = 0
        n_stub_cot = 0
        n_spoken = 0
        n_key_leak = 0
        n_refusal = 0
        spoken_words: list[int] = []
        for t in model_turns:
            raw = str(t.get("human_raw") or "")
            if "<action>" in raw and "</action>" in raw and "<speak>" in raw and "</speak>" in raw:
                n_valid_xml += 1
            if _is_stub_reasoning(raw):
                n_stub_cot += 1
            spk = str(t.get("human_say") or "").strip()
            if spk:
                n_spoken += 1
                spoken_words.append(len(spk.split()))
                if _KEY_LEAK_RE.search(spk):
                    n_key_leak += 1
                if _REFUSAL_RE.search(spk):
                    n_refusal += 1

        timing = ev.get("timing_s") or {}
        t_human_val = timing.get("t_human_s")
        if isinstance(t_human_val, list) and t_human_val:
            mean_human_lat = statistics.mean(float(x) for x in t_human_val)
        elif isinstance(t_human_val, (int, float)) and n_model_turns > 0:
            mean_human_lat = float(t_human_val) / n_model_turns
        else:
            mean_human_lat = None

        world_ok = bool(
            tg.get("met")
            or native.get("world_success")
            or rel.get("world_success")
        )
        full_pass = bool(
            rel.get("pass")
            if isinstance(rel, dict) and "pass" in rel
            else (world_ok and bool(ev.get("eval_valid")))
        )
        rows.append(
            {
                "path": p,
                "task_id": str(ev.get("task_id") or ""),
                "family": str(ev.get("task_id") or "").split("-")[0],
                "persona": str((counters.get("persona") or {}).get("name") or "none"),
                "assistant_model": str(ev.get("assistant_model") or ""),
                "human_model": str(ev.get("human_model") or ""),
                "eval_valid": bool(ev.get("eval_valid")),
                "world_ok": world_ok,
                "full_pass": full_pass,
                "delta_mcr": _delta_mcr(ev),
                "n_model_turns": n_model_turns,
                "n_valid_xml": n_valid_xml,
                "n_stub_cot": n_stub_cot,
                "n_act": n_act,
                "n_act_ok": n_act_ok,
                "n_act_fail": n_act_fail,
                "n_repeat_fail_cmd": n_repeat_cmd,
                "n_spoken": n_spoken,
                "n_key_leak": n_key_leak,
                "n_refusal": n_refusal,
                "mean_words": statistics.mean(spoken_words) if spoken_words else 0.0,
                "barge_ins": int(lat.get("barge_in_count") or counters.get("barge_in_count") or 0),
                "streaming_early_reactions": int(
                    lat.get("streaming_early_reactions")
                    or counters.get("streaming_early_reactions")
                    or 0
                ),
                "mean_stale_s": float(lat.get("mean_staleness_s") or 0.0),
                "mean_human_lat_s": mean_human_lat,
                "sim_time_s": float(lat.get("sim_time_s") or 0.0),
                "stop_reason": str(counters.get("stop_reason") or ""),
            }
        )

    ok_rows = [r for r in rows if not r.get("error")]
    n = len(ok_rows)
    if n == 0:
        return {"label": label, "n": 0, "errors": len(rows)}

    dmcrs = [r["delta_mcr"] for r in ok_rows]
    tot_turns = sum(r["n_model_turns"] for r in ok_rows)
    tot_xml = sum(r["n_valid_xml"] for r in ok_rows)
    tot_stub = sum(r["n_stub_cot"] for r in ok_rows)
    tot_act = sum(r["n_act"] for r in ok_rows)
    tot_act_ok = sum(r["n_act_ok"] for r in ok_rows)
    tot_rep = sum(r["n_repeat_fail_cmd"] for r in ok_rows)
    tot_spk = sum(r["n_spoken"] for r in ok_rows)
    tot_leak = sum(r["n_key_leak"] for r in ok_rows)
    tot_ref = sum(r["n_refusal"] for r in ok_rows)
    lats = [r["mean_human_lat_s"] for r in ok_rows if r["mean_human_lat_s"] is not None]

    by_task: dict[str, list[float]] = collections.defaultdict(list)
    for r in ok_rows:
        by_task[r["task_id"]].append(r["delta_mcr"])
    task_means = {k: statistics.mean(v) for k, v in sorted(by_task.items())}

    return {
        "label": label,
        "n": n,
        "errors": len(rows) - n,
        "valid_n": sum(1 for r in ok_rows if r["eval_valid"]),
        "world_ok_n": sum(1 for r in ok_rows if r["world_ok"]),
        "pass_n": sum(1 for r in ok_rows if r["full_pass"]),
        "mean_dmcr": statistics.mean(dmcrs),
        "std_dmcr": statistics.stdev(dmcrs) if n > 1 else 0.0,
        "xml_valid_rate": tot_xml / tot_turns if tot_turns else 0.0,
        "stub_cot_rate": tot_stub / tot_turns if tot_turns else 0.0,
        "act_ok_rate": tot_act_ok / tot_act if tot_act else 0.0,
        "repeat_fail_rate": tot_rep / tot_act if tot_act else 0.0,
        "key_leak_rate": tot_leak / tot_spk if tot_spk else 0.0,
        "refusals": tot_ref,
        "turns_per_ep": tot_turns / n,
        "acts_per_ep": tot_act / n,
        "spoken_per_ep": tot_spk / n,
        "mean_words": statistics.mean([r["mean_words"] for r in ok_rows]),
        "barge_ins_per_ep": statistics.mean([r["barge_ins"] for r in ok_rows]),
        "stream_react_per_ep": statistics.mean([r["streaming_early_reactions"] for r in ok_rows]),
        "mean_stale_s": statistics.mean([r["mean_stale_s"] for r in ok_rows]),
        "mean_human_lat_s": statistics.mean(lats) if lats else None,
        "task_means": task_means,
        "rows": ok_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        action="append",
        required=True,
        help="LABEL=GLOB1,GLOB2 (repeatable)",
    )
    parser.add_argument(
        "--reference",
        default="",
        help="Optional LABEL to compute per-task MAE & Spearman/Pearson correlation against",
    )
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    results = []
    by_label = {}
    for spec in args.group:
        label, globs_s = spec.split("=", 1)
        res = analyze_group(label.strip(), [g.strip() for g in globs_s.split(",") if g.strip()])
        results.append(res)
        by_label[label.strip()] = res

    ref = by_label.get(args.reference) if args.reference else None

    print("| Group | n | Valid | World | Pass | ΔMCR ± std | XML OK | StubCoT | Act OK | LoopFail | KeyLeak | Refus | Turns/ep | Barge | StreamR | HumLat(s) | vsRef MAE / ρ |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        if r["n"] == 0:
            print(f"| {r['label']} | 0 (err={r['errors']}) | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        vs_ref = "—"
        if ref and ref["n"] > 0 and r["label"] != ref["label"]:
            common = sorted(set(r["task_means"]) & set(ref["task_means"]))
            if common:
                xs = [r["task_means"][t] for t in common]
                ys = [ref["task_means"][t] for t in common]
                mae = statistics.mean(abs(x - y) for x, y in zip(xs, ys))
                rho = _spearman(xs, ys)
                rho_s = f"{rho:.2f}" if rho is not None else "n/a"
                vs_ref = f"{mae*100:.1f}pp / {rho_s} (k={len(common)})"
        hl = f"{r['mean_human_lat_s']:.2f}" if r["mean_human_lat_s"] is not None else "—"
        print(
            f"| {r['label']} | {r['n']} | {r['valid_n']}/{r['n']} | {r['world_ok_n']}/{r['n']} | {r['pass_n']}/{r['n']} "
            f"| {r['mean_dmcr']*100:.1f}% ± {r['std_dmcr']*100:.1f}% "
            f"| {r['xml_valid_rate']*100:.1f}% | {r['stub_cot_rate']*100:.1f}% | {r['act_ok_rate']*100:.1f}% | {r['repeat_fail_rate']*100:.1f}% "
            f"| {r['key_leak_rate']*100:.1f}% | {r['refusals']} "
            f"| {r['turns_per_ep']:.1f} | {r['barge_ins_per_ep']:.1f} | {r['stream_react_per_ep']:.1f} "
            f"| {hl} | {vs_ref} |"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

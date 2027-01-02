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
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from simulator.interaction.nl_grounding import find_sim_id_leaks


_KEY_LEAK_RE = re.compile(
    r"<[a-z0-9_]+>\s*\(\d+\)"
    r"|\b(?:surf|item|unit|obj|container)_[a-z0-9_]+\b"
    r"|\b(?:private action syntax|motor legend|motor name|simulator id|answer key)\b",
    re.IGNORECASE,
)


def _has_key_leak(text: str) -> bool:
    return bool(find_sim_id_leaks(text) or _KEY_LEAK_RE.search(text))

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


def _kendall_tau(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    if all(x == xs[0] for x in xs) or all(y == ys[0] for y in ys):
        return None
    concordant = 0
    discordant = 0
    tx = 0
    ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                tx += 1
                ty += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + tx) * (concordant + discordant + ty))
    if denom <= 0:
        return None
    return (concordant - discordant) / denom


def _gauge_pair_accuracy(
    xs: list[float], ys: list[float], threshold: float = 0.15
) -> dict[str, Any]:
    close_ok = close_n = wide_ok = wide_n = 0
    n = min(len(xs), len(ys))
    for i in range(n):
        for j in range(i + 1, n):
            dy = ys[i] - ys[j]
            if abs(dy) < 1e-9:
                continue
            dx = xs[i] - xs[j]
            agree = (dx > 0 and dy > 0) or (dx < 0 and dy < 0)
            if abs(dy) <= threshold:
                close_n += 1
                if agree:
                    close_ok += 1
            else:
                wide_n += 1
                if agree:
                    wide_ok += 1
    return {
        "threshold": threshold,
        "close_acc": round(close_ok / close_n, 4) if close_n else None,
        "close_n": close_n,
        "wide_acc": round(wide_ok / wide_n, 4) if wide_n else None,
        "wide_n": wide_n,
    }


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def _delta_mcr(ev: dict[str, Any]) -> float:
    tg = ev.get("task_goal") or {}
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
                for c in glob.glob(str(p / "*" / "*" / "workers" / "*" / "*_eval.json")):
                    if not c.endswith("_taskpack_eval.json"):
                        found.add(c)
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

        hat_completed = [
            s
            for s in hat
            if not bool(s.get("is_chunk")) and str(s.get("result") or "") != "in_progress"
        ]
        n_act = len(hat_completed)
        n_act_ok = sum(1 for s in hat_completed if str(s.get("result") or "") == "succeeded")
        n_act_fail = sum(
            1 for s in hat_completed if str(s.get("result") or "") in {"failed", "rejected"}
        )
        # Detect consecutive duplicate commands
        n_repeat_cmd = 0
        prev_cmd = ""
        for s in hat_completed:
            cmd = str(s.get("command") or "").strip()
            if cmd and cmd == prev_cmd and str(s.get("result") or "") != "succeeded":
                n_repeat_cmd += 1
            prev_cmd = cmd

        # Transcript speech hygiene + XML validity (Mode 1) or supervisor directives (Mode 2)
        role_mode = str(ev.get("role_mode") or counters.get("role_mode") or "wearable_assistant")
        is_mode2 = role_mode == "embodied_assistant"
        n_spoken = 0
        n_key_leak = 0
        n_refusal = 0
        spoken_words: list[int] = []
        n_valid_xml = 0
        n_stub_cot = 0
        if is_mode2:
            sup_turns = [t for t in transcript if "supervisor_mode" in t]
            _dir_keys = (
                "supervisor_interrupt",
                "supervisor_error",
                "supervisor_silence",
                "supervisor_done",
            )
            _dir_sum = sum(int(counters.get(k) or 0) for k in _dir_keys)
            n_model_turns = int(counters.get("supervisor_calls") or _dir_sum or len(sup_turns))
            if any(k in counters for k in _dir_keys):
                n_valid_xml = _dir_sum
            else:
                n_valid_xml = len(sup_turns)
            dlg_path = Path(p.removesuffix("_eval.json") + "_dialogue.json")
            sup_utts: list[str] = []
            if dlg_path.is_file():
                try:
                    dlg_data = json.loads(dlg_path.read_text(encoding="utf-8"))
                    for dev in (dlg_data.get("events") if isinstance(dlg_data, dict) else None) or ():
                        if not isinstance(dev, dict):
                            continue
                        if dev.get("kind") != "utterance" or str(dev.get("speaker") or "").lower() != "human":
                            continue
                        meta = dev.get("meta") if isinstance(dev.get("meta"), dict) else {}
                        if (
                            meta.get("channel") in ("action", "opening")
                            or str(meta.get("mode") or "").lower() == "backchannel"
                            or ("ok" in meta and "channel" not in meta)
                        ):
                            continue
                        txt = str(dev.get("text") or "").strip()
                        if txt and not txt.startswith(("<reasoning>", "<action>")):
                            sup_utts.append(txt)
                except Exception:
                    sup_utts = []
            if not sup_utts:
                sup_utts = [
                    str(t.get("supervisor_say") or "").strip()
                    for t in sup_turns
                    if str(t.get("supervisor_say") or "").strip()
                ]
            for spk in sup_utts:
                n_spoken += 1
                spoken_words.append(len(spk.split()))
                if _has_key_leak(spk):
                    n_key_leak += 1
                if _REFUSAL_RE.search(spk):
                    n_refusal += 1
        else:
            model_turns = [t for t in transcript if t.get("human_model_call") is True]
            n_model_turns = len(model_turns)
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
                    if _has_key_leak(spk):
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

        if isinstance(native, dict) and "contract_world_success" in native:
            world_ok = bool(native["contract_world_success"])
        elif isinstance(tg, dict) and "contract_world_success" in tg:
            world_ok = bool(tg["contract_world_success"])
        else:
            world_ok = bool(
                tg.get("met")
                or tg.get("physical_met")
                or native.get("world_success")
                or rel.get("world_success")
            )
        if isinstance(rel, dict) and "pass" in rel:
            full_pass = bool(rel["pass"])
        elif isinstance(native, dict) and "strict_success" in native:
            full_pass = bool(native["strict_success"])
        else:
            full_pass = bool(world_ok and bool(ev.get("eval_valid")))
        barge_list = [
            b for b in (counters.get("latency_barge_ins") or []) if isinstance(b, dict)
        ]
        barge_count = int(
            lat.get("barge_in_count")
            or counters.get("barge_in_count")
            or len(barge_list)
        )
        barge_thinking = sum(1 for b in barge_list if str(b.get("phase") or "") == "thinking")
        barge_speaking = sum(1 for b in barge_list if str(b.get("phase") or "") == "speaking")
        barge_under_2s = sum(
            1 for b in barge_list if float(b.get("onset_latency_s", 99.0) or 99.0) < 2.0
        )
        talk_over_count = int(lat.get("talk_over_count") or 0)
        total_talk_over_s = float(lat.get("total_talk_over_s") or 0.0)
        mean_hum_react = (
            float(lat["mean_human_reaction_s"])
            if isinstance(lat.get("mean_human_reaction_s"), (int, float))
            else None
        )

        if lat.get("barge_in_enabled") is False and float(lat.get("action_chunk_s") or 0.0) <= 0.0:
            duplex_mode = "tb"
        elif lat.get("barge_in_enabled") is True or float(lat.get("action_chunk_s") or 0.0) > 0.0:
            duplex_mode = "fd"
        else:
            duplex_mode = ""

        rows.append(
            {
                "path": p,
                "task_id": str(ev.get("task_id") or ""),
                "family": str(ev.get("task_id") or "").split("-")[0],
                "persona": str((counters.get("persona") or {}).get("name") or "none"),
                "role_mode": role_mode,
                "duplex_mode": duplex_mode,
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
                "spoken_words": spoken_words,
                "barge_ins": barge_count,
                "barge_in_events": len(barge_list),
                "barge_in_thinking": barge_thinking,
                "barge_in_speaking": barge_speaking,
                "barge_in_under_2s": barge_under_2s,
                "talk_over_count": talk_over_count,
                "total_talk_over_s": total_talk_over_s,
                "mean_human_reaction_s": mean_hum_react,
                "streaming_early_reactions": int(
                    lat.get("streaming_early_reactions")
                    or counters.get("streaming_early_reactions")
                    or 0
                ),
                "mean_stale_s": float(lat.get("mean_staleness_s") or 0.0),
                "mean_human_lat_s": mean_human_lat,
                "sim_time_s": float(lat.get("sim_time_s") or 0.0),
                "stop_reason": str(counters.get("stop_reason") or ""),
                "walk_preempted": int(counters.get("walk_preempted") or 0),
                "manip_preempted": int(counters.get("manip_preempted") or 0),
                "nl_grounding_ok": int(counters.get("nl_grounding_ok") or 0),
                "nl_grounding_fail": int(counters.get("nl_grounding_fail") or 0),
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
    tot_act_fail = sum(r["n_act_fail"] for r in ok_rows)
    tot_rep = sum(r["n_repeat_fail_cmd"] for r in ok_rows)
    tot_spk = sum(r["n_spoken"] for r in ok_rows)
    tot_leak = sum(r["n_key_leak"] for r in ok_rows)
    tot_ref = sum(r["n_refusal"] for r in ok_rows)
    all_words = [float(w) for r in ok_rows for w in (r.get("spoken_words") or ())]
    tot_barge_ev = sum(r["barge_in_events"] for r in ok_rows)
    tot_barge_th = sum(r["barge_in_thinking"] for r in ok_rows)
    tot_barge_sp = sum(r["barge_in_speaking"] for r in ok_rows)
    tot_barge_u2 = sum(r["barge_in_under_2s"] for r in ok_rows)
    tot_talk_over = sum(r["talk_over_count"] for r in ok_rows)
    tot_talk_over_s = sum(r["total_talk_over_s"] for r in ok_rows)
    hum_reacts = [r["mean_human_reaction_s"] for r in ok_rows if r["mean_human_reaction_s"] is not None]
    lats = [r["mean_human_lat_s"] for r in ok_rows if r["mean_human_lat_s"] is not None]

    by_task: dict[str, list[float]] = collections.defaultdict(list)
    by_assistant: dict[str, list[float]] = collections.defaultdict(list)
    by_assistant_task: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    by_pers_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in ok_rows:
        base_asst = r["assistant_model"] or "unknown"
        dmode = str(r.get("duplex_mode") or "")
        asst = f"{base_asst} ({dmode})" if dmode else base_asst
        by_task[r["task_id"]].append(r["delta_mcr"])
        by_assistant[asst].append(r["delta_mcr"])
        by_assistant_task[asst][r["task_id"]].append(r["delta_mcr"])
        by_pers_rows[r["persona"]].append(r)
    task_means = {k: statistics.mean(v) for k, v in sorted(by_task.items())}
    assistant_means = {k: statistics.mean(v) for k, v in sorted(by_assistant.items())}
    assistant_task_means = {
        a: {t: statistics.mean(vals) for t, vals in sorted(tmap.items())}
        for a, tmap in sorted(by_assistant_task.items())
    }
    tot_preempts = sum(r["walk_preempted"] + r["manip_preempted"] for r in ok_rows)
    tot_nl_ok = sum(r["nl_grounding_ok"] for r in ok_rows)
    tot_nl_fail = sum(r["nl_grounding_fail"] for r in ok_rows)
    tot_nl = tot_nl_ok + tot_nl_fail
    role_modes = sorted({r["role_mode"] for r in ok_rows if r.get("role_mode")})
    by_persona: dict[str, dict[str, Any]] = {}
    for pers in sorted(by_pers_rows):
        pr = by_pers_rows[pers]
        pn = len(pr)
        pt = sum(x["n_model_turns"] for x in pr)
        pa = sum(x["n_act"] for x in pr)
        ps = sum(x["n_spoken"] for x in pr)
        pw = [float(w) for x in pr for w in (x.get("spoken_words") or ())]
        by_persona[pers] = {
            "n": pn,
            "mean_dmcr": round(statistics.mean(x["delta_mcr"] for x in pr), 4),
            "human_speech_turn_rate": round(ps / pt, 4) if pt else 0.0,
            "mean_words_per_utt": round(statistics.mean(pw), 2) if pw else 0.0,
            "action_fail_rate": round(sum(x["n_act_fail"] for x in pr) / pa, 4) if pa else 0.0,
            "barge_in_rate_per_ep": round(statistics.mean(x["barge_ins"] for x in pr), 3),
            "talk_over_rate_per_ep": round(statistics.mean(x["talk_over_count"] for x in pr), 3),
        }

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
        "action_fail_rate": tot_act_fail / tot_act if tot_act else 0.0,
        "repeat_fail_rate": tot_rep / tot_act if tot_act else 0.0,
        "repeat_cmd_rate": tot_rep / tot_act if tot_act else 0.0,
        "key_leak_rate": tot_leak / tot_spk if tot_spk else 0.0,
        "refusals": tot_ref,
        "turns_per_ep": tot_turns / n,
        "acts_per_ep": tot_act / n,
        "spoken_per_ep": tot_spk / n,
        "human_speech_turn_rate": tot_spk / tot_turns if tot_turns else 0.0,
        "mean_words": statistics.mean([r["mean_words"] for r in ok_rows]),
        "mean_words_per_utt": statistics.mean(all_words) if all_words else 0.0,
        "p50_words_per_utt": _percentile(all_words, 0.5),
        "p90_words_per_utt": _percentile(all_words, 0.9),
        "barge_ins_per_ep": statistics.mean([r["barge_ins"] for r in ok_rows]),
        "barge_in_rate_per_ep": statistics.mean([r["barge_ins"] for r in ok_rows]),
        "barge_in_thinking_frac": tot_barge_th / tot_barge_ev if tot_barge_ev else None,
        "barge_in_speaking_frac": tot_barge_sp / tot_barge_ev if tot_barge_ev else None,
        "barge_in_under_2s_rate": tot_barge_u2 / tot_barge_ev if tot_barge_ev else None,
        "talk_over_rate_per_ep": tot_talk_over / n,
        "mean_talk_over_s": tot_talk_over_s / tot_talk_over if tot_talk_over else 0.0,
        "mean_human_reaction_s": statistics.mean(hum_reacts) if hum_reacts else None,
        "stream_react_per_ep": statistics.mean([r["streaming_early_reactions"] for r in ok_rows]),
        "mean_stale_s": statistics.mean([r["mean_stale_s"] for r in ok_rows]),
        "mean_human_lat_s": statistics.mean(lats) if lats else None,
        "by_persona": by_persona,
        "by_assistant": assistant_means,
        "by_assistant_task": assistant_task_means,
        "task_means": task_means,
        "role_modes": role_modes,
        "preemptions_per_ep": tot_preempts / n,
        "nl_grounding_ok_rate": (tot_nl_ok / tot_nl) if tot_nl else None,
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
    parser.add_argument(
        "--rank-by",
        choices=("task", "assistant"),
        default="task",
        help="Key used to align reference comparison (default: task; use 'assistant' for Pillar 2 GAUGE ranking)",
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
            common_tasks: list[str] = []
            if args.rank_by == "assistant":
                r_at = r["by_assistant_task"]
                ref_at = ref["by_assistant_task"]
                common = []
                xs = []
                ys = []
                common_task_set: set[str] = set()
                for asst in sorted(set(r_at) & set(ref_at)):
                    shared_t = sorted(set(r_at[asst]) & set(ref_at[asst]))
                    if not shared_t:
                        continue
                    common.append(asst)
                    common_task_set.update(shared_t)
                    xs.append(statistics.mean(r_at[asst][t] for t in shared_t))
                    ys.append(statistics.mean(ref_at[asst][t] for t in shared_t))
                common_tasks = sorted(common_task_set)
            else:
                r_map = r["task_means"]
                ref_map = ref["task_means"]
                common = sorted(set(r_map) & set(ref_map))
                xs = [r_map[t] for t in common]
                ys = [ref_map[t] for t in common]
            if common:
                mae = statistics.mean(abs(x - y) for x, y in zip(xs, ys))
                rho = _spearman(xs, ys)
                tau = _kendall_tau(xs, ys)
                gauge = _gauge_pair_accuracy(xs, ys)
                rho_s = f"{rho:.2f}" if rho is not None else "n/a"
                tau_s = f"{tau:.2f}" if tau is not None else "n/a"
                close_s = f"{gauge['close_acc']*100:.0f}%(n={gauge['close_n']})" if gauge["close_acc"] is not None else "n/a"
                wide_s = f"{gauge['wide_acc']*100:.0f}%(n={gauge['wide_n']})" if gauge["wide_acc"] is not None else "n/a"
                vs_ref = f"{mae*100:.1f}pp / ρ={rho_s} / τ={tau_s} / close={close_s} / wide={wide_s} (k={len(common)})"
                r["vs_reference"] = {
                    "reference": ref["label"],
                    "rank_by": args.rank_by,
                    "k": len(common),
                    "n_common_tasks": len(common_tasks) if args.rank_by == "assistant" else len(common),
                    "mae": round(mae, 4),
                    "pearson_r": _pearson(xs, ys),
                    "spearman_rho": rho,
                    "kendall_tau": tau,
                    "gauge": gauge,
                }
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

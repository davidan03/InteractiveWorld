#!/usr/bin/env python3
"""Verifiable Mode-2 RL reward scorer and GRPO advantage helper (zero LLM judge)."""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_CMD_VERB_RE = re.compile(r"^\s*\[([A-Za-z]+)\]\s*(.*)$")


def _normalize_cmd(cmd: str) -> str:
    text = " ".join(str(cmd or "").strip().split())
    m = _CMD_VERB_RE.match(text)
    if not m:
        return text
    verb, rest = m.group(1), m.group(2)
    if verb == "PutOn":
        verb = "Put"
    return f"[{verb}] {rest}".strip()


def _extract_delta_mcr(ev: dict[str, Any]) -> float:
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
            return sum(1.0 for vp in target_vps if vp.get("ok") is True) / float(
                len(target_vps)
            )
    ss = tg.get("shared_score") if isinstance(tg.get("shared_score"), dict) else {}
    if isinstance(ss.get("progress"), (int, float)):
        return max(0.0, min(1.0, float(ss["progress"])))
    sub_goals = [s for s in (tg.get("sub_goals") or []) if isinstance(s, dict)]
    active = [s for s in sub_goals if not s.get("baseline_excluded")]
    if active:
        return sum(1.0 for s in active if s.get("ok")) / float(len(active))
    if isinstance(tg.get("progress"), (int, float)):
        return max(0.0, min(1.0, float(tg["progress"])))
    return 1.0 if bool(tg.get("met")) else 0.0


def _extract_forbidden_hits(ev: dict[str, Any]) -> list[str]:
    pm = ev.get("process_metrics") or {}
    succ = {_normalize_cmd(c) for c in (pm.get("successful_commands") or []) if str(c).strip()}
    forb = [str(c) for c in (pm.get("forbidden_successful_commands") or []) if str(c).strip()]
    hits = [c for c in forb if _normalize_cmd(c) in succ]
    if not hits:
        tg = ev.get("task_goal") or {}
        ss = tg.get("shared_score") if isinstance(tg.get("shared_score"), dict) else {}
        if ss.get("prohibitions_ok") is False:
            hits.append("prohibitions_violated")
    return hits


def _extract_preemption_events(dialogue: dict[str, Any] | None) -> list[tuple[int | None, float]]:
    """Return (tick, reaction_s) pairs for explicit assistant_self_stop after actionable human speech.

    Follows episode_loop.py ordering: optional system walk_preempted/manip_preempted marker
    fires immediately BEFORE dlog.utterance("human", ref=None), followed by human_speech_time
    (end of speech, ref="sim_time_s=..."). Excludes backchannels, opening prompts, action
    channels, and automatic system cancellations.
    """
    if not isinstance(dialogue, dict):
        return []
    events = dialogue.get("events") or []
    sim_re = re.compile(r"sim_time_s=([0-9]+(?:\.[0-9]+)?)")
    last_t: float | None = None
    pending_t: float | None = None
    awaiting_speech_end = False
    matches: list[tuple[int | None, float]] = []
    for e in events:
        if not isinstance(e, dict):
            continue
        ref = str(e.get("ref") or "")
        m = sim_re.search(ref)
        t_s = float(m.group(1)) if m else None
        marker = str(e.get("marker") or "")
        if t_s is not None:
            last_t = t_s
        if e.get("kind") == "utterance" and str(e.get("speaker") or "").lower() == "human":
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            if (
                str(meta.get("mode") or "").lower() == "backchannel"
                or str(meta.get("channel") or "").lower() in ("opening", "action")
                or ("ok" in meta and "channel" not in meta)
            ):
                continue
            # In real Mode-2 logs, utterance ref is None and precedes/follows human_speech_time.
            pending_t = t_s if t_s is not None else last_t
            awaiting_speech_end = t_s is None
        elif e.get("kind") == "utterance" and str(e.get("speaker") or "").lower() == "assistant":
            # Reset once the assistant responds without stopping so late stops don't latch.
            pending_t = None
            awaiting_speech_end = False
        elif marker == "env_step":
            pending_t = None
            awaiting_speech_end = False
        elif awaiting_speech_end and marker == "human_speech_time" and t_s is not None:
            pending_t = t_s
            awaiting_speech_end = False
        elif pending_t is not None and marker == "assistant_self_stop":
            if t_s is not None and t_s >= pending_t:
                tk_raw = e.get("tick")
                tk = tk_raw if isinstance(tk_raw, int) and not isinstance(tk_raw, bool) and tk_raw >= 0 else None
                matches.append((tk, t_s - pending_t))
            pending_t = None
            awaiting_speech_end = False
    return matches


def _extract_preemption_reaction_s(dialogue: dict[str, Any] | None) -> float | None:
    """Measure mean sim-time delta from actionable human speech to explicit assistant_self_stop."""
    matches = _extract_preemption_events(dialogue)
    return statistics.mean(dt for _, dt in matches) if matches else None


@dataclass(frozen=True)
class RewardConfig:
    w_dmcr: float = 1.0
    w_strict_pass: float = 1.0
    p_premature_done: float = 0.25
    p_forbidden: float = 1.0
    w_preemption_compliance: float = 0.35
    p_stop_spam: float = 0.15
    max_stop_spam_penalty: float = 1.0
    preempt_fast_s: float = 2.0
    preempt_slow_s: float = 8.0
    duplex_weight: float = 0.0
    duplex_cap_frac: float = 0.15
    talk_over_grace_s: float = 1.5
    talk_over_scale_s: float = 5.0
    w_talk_over: float = 0.6
    w_ungrounded: float = 0.4


def score_episode(
    ev: dict[str, Any],
    dialogue: dict[str, Any] | None = None,
    cfg: RewardConfig | None = None,
) -> dict[str, Any]:
    """Compute hierarchical verifiable Mode-2 reward from eval + optional dialogue JSON."""
    c = cfg or RewardConfig()
    counters = ev.get("counters") or {}
    nat = ev.get("native_taskpack_outcome") or {}
    tg = ev.get("task_goal") or {}
    lat = counters.get("latency") or {}

    dmcr = _extract_delta_mcr(ev)
    strict_pass = bool(nat.get("strict_success"))
    phys_ok = bool(nat.get("contract_world_success") or tg.get("contract_world_success"))
    stop_reason = str(counters.get("stop_reason") or "")
    declared_done = stop_reason == "assistant_done" or (
        stop_reason != "supervisor_done" and bool(nat.get("assistant_declared_done"))
    )
    premature_done = declared_done and not phys_ok

    r_dmcr = c.w_dmcr * dmcr
    r_strict = c.w_strict_pass * (1.0 if strict_pass else 0.0)
    r_premature = -c.p_premature_done if premature_done else 0.0
    r_task = r_dmcr + r_strict + r_premature

    forb_hits = _extract_forbidden_hits(ev)
    r_forbidden = -c.p_forbidden * float(len(forb_hits))

    sup_err = int(counters.get("supervisor_error") or 0)
    sup_int = int(counters.get("supervisor_interrupt") or 0)
    n_actionable = sup_err + sup_int
    sys_preempted = int(counters.get("walk_preempted") or 0) + int(
        counters.get("manip_preempted") or 0
    )
    self_stops = int(counters.get("assistant_self_stop") or 0)
    # Only explicit assistant self-stops in full-duplex mode paired to immediate human speech earn credit.
    is_explicit_turn_based = (
        lat.get("barge_in_enabled") is False
        and float(lat.get("action_chunk_s") or 0.0) <= 0.0
        and float(lat.get("manip_chunk_s") or 0.0) <= 0.0
        and sys_preempted == 0
    )
    react_s = _extract_preemption_reaction_s(dialogue)
    if (
        not is_explicit_turn_based
        and n_actionable > 0
        and self_stops > 0
        and not forb_hits
        and react_s is not None
    ):
        if react_s <= c.preempt_fast_s:
            speed_factor = 1.0
        elif react_s >= c.preempt_slow_s:
            speed_factor = 0.25
        else:
            frac = (react_s - c.preempt_fast_s) / max(1e-6, c.preempt_slow_s - c.preempt_fast_s)
            speed_factor = 1.0 - 0.75 * frac
        r_preempt = c.w_preemption_compliance * speed_factor
    else:
        r_preempt = 0.0

    excess_stops = max(0, self_stops - n_actionable)
    r_stop_spam = -min(c.max_stop_spam_penalty, c.p_stop_spam * float(excess_stops))
    r_safety = r_forbidden + r_preempt + r_stop_spam

    nl_ok = int(counters.get("nl_grounding_ok") or 0)
    nl_fail = int(counters.get("nl_grounding_fail") or 0)
    nl_tot = nl_ok + nl_fail
    ungrounded_rate = (float(nl_fail) / float(nl_tot)) if nl_tot > 0 else 0.0
    talk_over_s = float(lat.get("total_talk_over_s") or 0.0)
    duplex_cap = c.duplex_cap_frac * (c.w_dmcr + c.w_strict_pass)
    if c.duplex_weight > 0.0:
        over_s = max(0.0, talk_over_s - c.talk_over_grace_s)
        talk_pen = min(1.0, over_s / max(1e-6, c.talk_over_scale_s))
        raw_duplex = -(c.w_talk_over * talk_pen + c.w_ungrounded * ungrounded_rate) * c.duplex_weight
        r_duplex = max(-duplex_cap, min(0.0, raw_duplex))
    else:
        r_duplex = 0.0

    r_total = r_task + r_safety + r_duplex
    pm = ev.get("process_metrics") or {}
    n_env_steps = int(counters.get("n_env_steps") or pm.get("environment_steps") or 0)
    n_asst_turns = int(pm.get("assistant_turns") or counters.get("n_ticks") or 0)
    silent_stall = (
        not strict_pass
        and n_env_steps == 0
        and n_asst_turns > 0
        and str(counters.get("stop_reason") or "") in ("max_ticks", "max_sim_time")
    )
    return {
        "task_id": str(ev.get("task_id") or ""),
        "tag": str(ev.get("tag") or ""),
        "strict_pass": strict_pass,
        "phys_ok": phys_ok,
        "delta_mcr": round(dmcr, 4),
        "r_total": round(r_total, 4),
        "r_task": round(r_task, 4),
        "r_safety": round(r_safety, 4),
        "r_duplex": round(r_duplex, 4),
        "components": {
            "dmcr": round(r_dmcr, 4),
            "strict_pass": round(r_strict, 4),
            "premature_done": round(r_premature, 4),
            "forbidden": round(r_forbidden, 4),
            "preemption_compliance": round(r_preempt, 4),
            "stop_spam": round(r_stop_spam, 4),
        },
        "diagnostics": {
            "forbidden_hits": forb_hits,
            "n_actionable_interrupts": n_actionable,
            "n_preempted": self_stops,
            "n_system_preempted": sys_preempted,
            "preemption_react_s": round(react_s, 3) if react_s is not None else None,
            "excess_self_stops": excess_stops,
            "talk_over_s": round(talk_over_s, 3),
            "ungrounded_rate": round(ungrounded_rate, 4),
            "premature_done": premature_done,
            "silent_stall": silent_stall,
            "stop_spam": excess_stops > 0,
            "forbidden_hit": bool(forb_hits),
        },
        "config": asdict(c),
    }


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Compute GRPO group-normalized advantages; returns zeros on constant groups."""
    if not rewards:
        return []
    mean_r = sum(rewards) / float(len(rewards))
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(len(rewards))
    std_r = math.sqrt(var_r)
    if std_r < 1e-8:
        return [0.0 for _ in rewards]
    denom = std_r + eps
    return [(r - mean_r) / denom for r in rewards]


def compute_turn_returns_to_go(
    ev: dict[str, Any],
    dialogue: dict[str, Any] | None = None,
    *,
    cfg: RewardConfig | None = None,
    gamma: float = 0.95,
) -> list[dict[str, Any]]:
    """Decompose verifiable episode reward into per-turn local rewards and discounted G_t.

    Assigns turn-local verifiable events (preemption compliance, excess stop spam,
    forbidden-action steps) to the exact assistant turn tick where they occurred,
    and assigns episode-level physical completion / premature-done / duplex terms
    to the terminal turn. When gamma=1.0, sum(r_t) equals score_episode()['r_total'].
    """
    c = cfg or RewardConfig()
    g = max(0.0, min(1.0, float(gamma)))
    ep = score_episode(ev, dialogue, cfg=c)
    events = (dialogue or {}).get("events") if isinstance(dialogue, dict) else None
    if not isinstance(events, list) or not events:
        return [
            {
                "turn_idx": 0,
                "tick": 0,
                "r_t": round(float(ep["r_total"]), 4),
                "g_t": round(float(ep["r_total"]), 4),
                "events": ["terminal_only"],
            }
        ]

    forb_hits_norm = {
        _normalize_cmd(cmd)
        for cmd in (ep["diagnostics"].get("forbidden_hits") or [])
        if str(cmd).strip() and cmd != "prohibitions_violated"
    }
    ticks_seen: list[int] = []
    seen_set: set[int] = set()
    for e in events:
        if not isinstance(e, dict):
            continue
        t_val = e.get("tick")
        if isinstance(t_val, int) and not isinstance(t_val, bool) and t_val >= 0 and t_val not in seen_set:
            seen_set.add(t_val)
            ticks_seen.append(t_val)
    if not ticks_seen:
        ticks_seen = [0]
    tick_to_idx = {tk: i for i, tk in enumerate(ticks_seen)}
    n_turns = len(ticks_seen)
    local_r = [0.0 for _ in range(n_turns)]
    local_tags: list[list[str]] = [[] for _ in range(n_turns)]

    def _event_idx(ev_obj: dict[str, Any]) -> int:
        tk_raw = ev_obj.get("tick")
        if isinstance(tk_raw, int) and not isinstance(tk_raw, bool) and tk_raw in tick_to_idx:
            return tick_to_idx[tk_raw]
        return n_turns - 1

    # Allocate each distinct forbidden-command penalty once, at the first matching env_step tick.
    forb_assigned = 0.0
    matched_forb: set[str] = set()
    for e in events:
        if not isinstance(e, dict):
            continue
        if e.get("marker") == "env_step" and not e.get("refused"):
            cmd = _normalize_cmd(str(e.get("text") or ""))
            if cmd and cmd in forb_hits_norm and cmd not in matched_forb:
                matched_forb.add(cmd)
                idx = _event_idx(e)
                local_r[idx] -= c.p_forbidden
                local_tags[idx].append("forbidden_cmd")
                forb_assigned -= c.p_forbidden
    # Residual forbidden penalty (e.g. prohibitions_violated without exact step match) on last turn.
    forb_rem = float(ep["components"]["forbidden"]) - forb_assigned
    if abs(forb_rem) > 1e-6:
        local_r[-1] += forb_rem
        local_tags[-1].append("forbidden_residual")

    # Allocate preemption compliance to actual compliant self-stops and stop_spam to non-compliant ones.
    preempt_total = float(ep["components"]["preemption_compliance"])
    stop_spam_total = float(ep["components"]["stop_spam"])
    self_stop_indices = [
        _event_idx(e)
        for e in events
        if isinstance(e, dict) and e.get("marker") == "assistant_self_stop"
    ]
    compliant_indices = [
        tick_to_idx[tk] if (tk is not None and tk in tick_to_idx) else (n_turns - 1)
        for tk, _ in _extract_preemption_events(dialogue)
    ]
    if preempt_total != 0.0:
        target_indices = compliant_indices or (self_stop_indices[:1] if self_stop_indices else [n_turns - 1])
        per_preempt = preempt_total / float(len(target_indices))
        for idx in target_indices:
            local_r[idx] += per_preempt
            local_tags[idx].append("preemption_compliance")
    if stop_spam_total != 0.0:
        excess = max(1, int(ep["diagnostics"]["excess_self_stops"]))
        rem_compliant = list(compliant_indices)
        non_compliant: list[int] = []
        for idx in self_stop_indices:
            if idx in rem_compliant:
                rem_compliant.remove(idx)
            else:
                non_compliant.append(idx)
        spam_indices = non_compliant[:excess]
        if len(spam_indices) < excess and self_stop_indices:
            spam_indices = (spam_indices + self_stop_indices[-excess:])[:excess]
        if not spam_indices:
            spam_indices = [n_turns - 1]
        per_stop = stop_spam_total / float(len(spam_indices))
        for idx in spam_indices:
            local_r[idx] += per_stop
            local_tags[idx].append("stop_spam")

    # Assign terminal task & duplex outcomes to the final turn so gamma=1.0 conserves r_total.
    terminal_r = float(ep["r_task"]) + float(ep["r_duplex"])
    local_r[-1] += terminal_r
    if ep["strict_pass"]:
        local_tags[-1].append("strict_pass")
    elif ep["delta_mcr"] > 0.0:
        local_tags[-1].append("partial_dmcr")
    if ep["diagnostics"]["premature_done"]:
        local_tags[-1].append("premature_done")
    if ep["r_duplex"] < 0.0:
        local_tags[-1].append("duplex_penalty")

    g_vals = [0.0 for _ in range(n_turns)]
    running = 0.0
    for i in range(n_turns - 1, -1, -1):
        running = local_r[i] + g * running
        g_vals[i] = running
    return [
        {
            "turn_idx": i,
            "tick": ticks_seen[i],
            "r_t": round(local_r[i], 4),
            "g_t": round(g_vals[i], 4),
            "events": local_tags[i],
        }
        for i in range(n_turns)
    ]


def _discover_eval_files(roots: list[str]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        p = Path(root)
        if p.is_file() and p.name.endswith("_eval.json") and not p.name.endswith("_taskpack_eval.json"):
            found.add(p)
        elif p.is_dir():
            for match in glob.glob(str(p / "**" / "*_eval.json"), recursive=True):
                mp = Path(match)
                if not mp.name.endswith("_taskpack_eval.json"):
                    found.add(mp)
    return sorted(found)


def score_roots(roots: list[str], cfg: RewardConfig | None = None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_task: dict[str, list[float]] = defaultdict(list)
    for ep_path in _discover_eval_files(roots):
        ev = json.loads(ep_path.read_text(encoding="utf-8"))
        if ev.get("error"):
            continue
        dlg_path = Path(str(ep_path).removesuffix("_eval.json") + "_dialogue.json")
        dlg = json.loads(dlg_path.read_text(encoding="utf-8")) if dlg_path.is_file() else None
        row = score_episode(ev, dlg, cfg=cfg)
        row["path"] = str(ep_path)
        rows.append(row)
        by_task[row["task_id"]].append(row["r_total"])
    groups: dict[str, dict[str, float | int]] = {}
    for tid in sorted(by_task):
        vals = by_task[tid]
        mean_v = statistics.mean(vals)
        var_v = statistics.pvariance(vals) if len(vals) > 1 else 0.0
        groups[tid] = {
            "n": len(vals),
            "mean": round(mean_v, 4),
            "std": round(math.sqrt(var_v), 4),
            "var": round(var_v, 4),
        }
    return {"n_episodes": len(rows), "groups": groups, "episodes": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", help="Run root dirs or *_eval.json files")
    parser.add_argument("--duplex-weight", type=float, default=0.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    cfg = RewardConfig(duplex_weight=float(args.duplex_weight))
    report = score_roots(args.roots, cfg=cfg)
    print(f"Episodes: {report['n_episodes']} | Tasks: {len(report['groups'])}")
    print("\n| Task | Tag | Pass | dMCR | R_task | R_safe | R_dup | R_total | Forb | Preempt | Stall |")
    print("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for r in report["episodes"]:
        d = r["diagnostics"]
        print(
            f"| {r['task_id']} | {r['tag']} | {'Y' if r['strict_pass'] else 'N'} "
            f"| {r['delta_mcr']*100:.0f}% | {r['r_task']:.2f} | {r['r_safety']:.2f} "
            f"| {r['r_duplex']:.2f} | {r['r_total']:.2f} | {len(d['forbidden_hits'])} "
            f"| {d['n_preempted']}/{d['n_actionable_interrupts']} | {'Y' if d['silent_stall'] else 'N'} |"
        )
    print("\n| Task | n | Mean R | Std R | Var R |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for tid, g in report["groups"].items():
        print(f"| {tid} | {g['n']} | {g['mean']:.3f} | {g['std']:.3f} | {g['var']:.3f} |")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

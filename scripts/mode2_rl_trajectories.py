#!/usr/bin/env python3
"""Build per-turn Dr.GRPO / staleness-aware RLVR trajectories from Mode-2 rollouts.

Reads real Mode-2 IOCapture directories (*_io/index.json + turnXX_request.json)
paired with *_eval.json and *_dialogue.json, folds chunk-level verifiable rewards
onto the responsible assistant decision turns, computes discounted returns-to-go G_t
and within-task Dr.GRPO / GRPO advantages, checks zero sim-ID leakage, and logs
emergent full-duplex telemetry (including proactive pre-action narration).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.mode2_reward import (
    RewardConfig,
    _discover_eval_files,
    compute_turn_returns_to_go,
    score_episode,
)
from simulator.interaction.nl_grounding import find_sim_id_leaks

_NON_PHYSICAL_VERBS = frozenset({"", "stop", "done", "speak", "wait", "none"})
_XML_TAG_RE = re.compile(r"</?(?:reasoning|action|speak)>", re.IGNORECASE)


def _is_proactive_narration(turn_rec: dict[str, Any]) -> bool:
    say = str(turn_rec.get("assistant_say") or "").strip()
    if not say:
        return False
    nl_acts = turn_rec.get("nl_actions") or []
    if isinstance(nl_acts, list) and nl_acts:
        return any(
            str(a.get("verb") or "").strip().lower() not in _NON_PHYSICAL_VERBS
            for a in nl_acts
            if isinstance(a, dict)
        )
    act = str(turn_rec.get("assistant_action") or "").strip()
    return bool(act) and not act.startswith(("[Stop]", "[Done]", "[Speak]"))


def fold_rewards_onto_decision_ticks(
    raw_turns: list[dict[str, Any]],
    decision_ticks: list[int],
    *,
    gamma: float = 0.95,
) -> list[dict[str, Any]]:
    """Fold tick-level verifiable rewards onto actual assistant decision turns before discounting.

    Each dialogue tick reward r_tau is attributed to the latest assistant decision tick
    t_i <= tau (or t_0 if tau < t_0), preventing walk-chunk ticks from distorting gamma
    discounting while preserving exact sum(r_t) == r_total at gamma=1.0.
    """
    if not decision_ticks:
        return []
    g = max(0.0, min(1.0, float(gamma)))
    ordered = sorted(set(int(t) for t in decision_ticks))
    n = len(ordered)
    folded_r = [0.0 for _ in range(n)]
    folded_ev: list[list[str]] = [[] for _ in range(n)]

    for item in raw_turns:
        tk = int(item.get("tick") or 0)
        r_val = float(item.get("r_t") or 0.0)
        ev_tags = [str(x) for x in (item.get("events") or [])]
        # Latest decision tick <= tk (or 0 if tk precedes the first decision tick).
        target = 0
        for i, dt in enumerate(ordered):
            if dt <= tk:
                target = i
            else:
                break
        folded_r[target] += r_val
        for tag in ev_tags:
            if tag not in folded_ev[target]:
                folded_ev[target].append(tag)

    g_vals = [0.0 for _ in range(n)]
    running = 0.0
    for i in range(n - 1, -1, -1):
        running = folded_r[i] + g * running
        g_vals[i] = running
    return [
        {
            "decision_idx": i,
            "tick": ordered[i],
            "r_t": round(folded_r[i], 4),
            "g_t": round(g_vals[i], 4),
            "events": folded_ev[i],
        }
        for i in range(n)
    ]


def extract_episode_turns(
    eval_path: Path,
    *,
    cfg: RewardConfig | None = None,
    gamma: float = 0.95,
    policy_step: int = 0,
    require_images: bool = False,
    strict_no_leaks: bool = True,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any]]:
    """Parse one Mode-2 episode (*_eval.json + *_dialogue.json + *_io/index.json) into RL turn records."""
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    if ev.get("error"):
        return None, [], {"skipped": "eval_error"}
    stem = str(eval_path).removesuffix("_eval.json")
    dlg_path = Path(stem + "_dialogue.json")
    io_dir = Path(stem + "_io")
    idx_path = io_dir / "index.json"
    if not idx_path.is_file():
        return None, [], {"skipped": "missing_io_index"}

    dlg = json.loads(dlg_path.read_text(encoding="utf-8")) if dlg_path.is_file() else None
    ep_score = score_episode(ev, dlg, cfg=cfg)
    raw_rtg = compute_turn_returns_to_go(ev, dlg, cfg=cfg, gamma=1.0)
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    raw_io_turns = idx_data.get("turns") if isinstance(idx_data, dict) else []
    if not isinstance(raw_io_turns, list):
        return None, [], {"skipped": "corrupt_io_index"}

    decision_io: list[tuple[int, dict[str, Any], dict[str, Any], str]] = []
    n_missing_imgs = 0
    n_leaks = 0
    for rec in raw_io_turns:
        if not isinstance(rec, dict):
            continue
        reqs = rec.get("requests") or []
        resp = rec.get("response") if isinstance(rec.get("response"), dict) else None
        if not reqs or not resp:
            continue
        raw_resp = str(resp.get("raw") or "").strip()
        if not raw_resp or str(resp.get("error") or "").strip():
            continue
        last_req_meta = reqs[-1] if isinstance(reqs[-1], dict) else {}
        req_file = io_dir / str(last_req_meta.get("file") or "")
        if not req_file.is_file():
            continue
        req_obj = json.loads(req_file.read_text(encoding="utf-8"))
        tk_raw = rec.get("turn")
        if not isinstance(tk_raw, int) or isinstance(tk_raw, bool) or tk_raw < 0:
            continue
        img_names = [
            str(im.get("file") if isinstance(im, dict) else im)
            for im in (req_obj.get("images") or last_req_meta.get("images") or [])
            if im
        ]
        img_paths = [str(io_dir / nm) for nm in img_names]
        if require_images and any(not Path(p).is_file() for p in img_paths):
            n_missing_imgs += 1
            continue
        if find_sim_id_leaks(_XML_TAG_RE.sub("", raw_resp)):
            n_leaks += 1
            if strict_no_leaks:
                continue
        decision_io.append((tk_raw, rec, req_obj, raw_resp))

    if not decision_io:
        return ep_score, [], {
            "skipped": "no_valid_decision_turns",
            "missing_images": n_missing_imgs,
            "leaks": n_leaks,
        }

    decision_ticks = [tk for tk, _, _, _ in decision_io]
    folded = fold_rewards_onto_decision_ticks(raw_rtg, decision_ticks, gamma=gamma)
    by_tick = {item["tick"]: item for item in folded}

    n_phys_turns = 0
    n_proactive_narr = 0
    records: list[dict[str, Any]] = []
    for pos, (tk, rec, req_obj, raw_resp) in enumerate(decision_io):
        payload = (
            req_obj.get("payload_as_sent")
            if isinstance(req_obj.get("payload_as_sent"), dict)
            else req_obj
        )
        img_names = [
            str(im.get("file") if isinstance(im, dict) else im)
            for im in (req_obj.get("images") or [])
            if im
        ]
        lat = rec.get("latency") if isinstance(rec.get("latency"), dict) else {}
        rtg = by_tick[tk]
        nl_acts = rec.get("nl_actions") or []
        has_phys = (
            any(
                str(a.get("verb") or "").strip().lower() not in _NON_PHYSICAL_VERBS
                for a in nl_acts
                if isinstance(a, dict)
            )
            if isinstance(nl_acts, list) and nl_acts
            else bool(str(rec.get("assistant_action") or "").strip())
        )
        proactive = _is_proactive_narration(rec)
        if has_phys:
            n_phys_turns += 1
            if proactive:
                n_proactive_narr += 1
        records.append(
            {
                "task_id": ep_score["task_id"],
                "tag": ep_score["tag"],
                "eval_path": str(eval_path),
                "policy_step": int(policy_step),
                "decision_idx": pos,
                "tick": tk,
                "sim_time_s": float(rec.get("sim_time_s") or 0.0),
                "system": str(payload.get("system") or ""),
                "messages": payload.get("messages") or [],
                "images": [str(io_dir / nm) for nm in img_names],
                "images_present": all((io_dir / nm).is_file() for nm in img_names),
                "response": raw_resp,
                "r_t": rtg["r_t"],
                "g_t": rtg["g_t"],
                "r_episode": ep_score["r_total"],
                "strict_pass": ep_score["strict_pass"],
                "delta_mcr": ep_score["delta_mcr"],
                "events": rtg["events"],
                "inference_latency_s": float(lat.get("inference_latency_s") or 0.0),
                "staleness_s": float(lat.get("staleness_s") or 0.0),
                "actions_elapsed_while_inflight": int(
                    lat.get("actions_elapsed_while_inflight") or 0
                ),
                "nl_stop_requested": bool(rec.get("nl_stop_requested")),
                "proactive_narration": proactive,
            }
        )

    meta = {
        "n_decision_turns": len(records),
        "n_phys_turns": n_phys_turns,
        "n_proactive_narration": n_proactive_narr,
        "missing_images": n_missing_imgs,
        "leaks": n_leaks,
    }
    return ep_score, records, meta


def assign_group_advantages(
    records: list[dict[str, Any]],
    *,
    std_eps: float = 1e-6,
    zero_std_thresh: float = 1e-8,
) -> list[dict[str, Any]]:
    """Assign within-task Dr.GRPO (unscaled centered) and GRPO (z-scored) advantages."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[str(rec["task_id"])].append(rec)
    for _tid, grp in by_task.items():
        # Group baseline over episode returns (distinct episodes) + turn return-to-go deviation.
        ep_vals_by_path: dict[str, float] = {}
        for r in grp:
            ep_vals_by_path[str(r["eval_path"])] = float(r["r_episode"])
        ep_vals = list(ep_vals_by_path.values())
        g_vals = [float(r["g_t"]) for r in grp]
        mean_g = statistics.mean(g_vals)
        std_g = statistics.pstdev(g_vals) if len(g_vals) > 1 else 0.0
        ep_std = statistics.pstdev(ep_vals) if len(ep_vals) > 1 else 0.0
        constant_group = len(ep_vals) <= 1 and std_g < zero_std_thresh
        for r in grp:
            if constant_group or (ep_std < zero_std_thresh and std_g < zero_std_thresh):
                r["adv_drgrpo"] = 0.0
                r["adv_grpo"] = 0.0
                r["group_has_signal"] = False
            else:
                centered = float(r["g_t"]) - mean_g
                r["adv_drgrpo"] = round(centered, 6)
                r["adv_grpo"] = round(
                    centered / (std_g + std_eps) if std_g >= zero_std_thresh else 0.0,
                    6,
                )
                r["group_has_signal"] = True
    return records


def build_dataset(
    roots: list[str],
    *,
    gamma: float = 0.95,
    duplex_weight: float = 0.0,
    policy_step: int = 0,
    require_images: bool = False,
    strict_no_leaks: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = RewardConfig(duplex_weight=float(duplex_weight))
    all_records: list[dict[str, Any]] = []
    n_eps = 0
    n_skipped = 0
    tot_phys = 0
    tot_proactive = 0
    tot_leaks = 0
    tot_missing_imgs = 0
    staleness_vals: list[float] = []

    for ep_path in _discover_eval_files(roots):
        ep_score, recs, meta = extract_episode_turns(
            ep_path,
            cfg=cfg,
            gamma=gamma,
            policy_step=policy_step,
            require_images=require_images,
            strict_no_leaks=strict_no_leaks,
        )
        tot_leaks += int(meta.get("leaks") or 0)
        tot_missing_imgs += int(meta.get("missing_images") or 0)
        if not recs:
            n_skipped += 1
            continue
        n_eps += 1
        tot_phys += int(meta.get("n_phys_turns") or 0)
        tot_proactive += int(meta.get("n_proactive_narration") or 0)
        for r in recs:
            staleness_vals.append(float(r["staleness_s"]))
        all_records.extend(recs)

    assign_group_advantages(all_records)
    n_signal = sum(1 for r in all_records if r.get("group_has_signal"))
    summary = {
        "n_episodes": n_eps,
        "n_skipped_episodes": n_skipped,
        "n_turns": len(all_records),
        "n_signal_turns": n_signal,
        "n_tasks": len({r["task_id"] for r in all_records}),
        "proactive_narration_rate": round(tot_proactive / float(tot_phys), 4)
        if tot_phys > 0
        else None,
        "mean_staleness_s": round(statistics.mean(staleness_vals), 3)
        if staleness_vals
        else 0.0,
        "sim_id_leak_turns": tot_leaks,
        "missing_image_turns": tot_missing_imgs,
        "gamma": gamma,
        "policy_step": policy_step,
    }
    return all_records, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", help="Run root dirs or *_eval.json files")
    parser.add_argument("--out", default="", help="Write per-turn RL trajectory JSONL here")
    parser.add_argument("--summary-out", default="", help="Write dataset summary JSON here")
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--duplex-weight", type=float, default=0.0)
    parser.add_argument("--policy-step", type=int, default=0)
    parser.add_argument("--require-images", action="store_true")
    parser.add_argument("--allow-leaks", action="store_true")
    args = parser.parse_args()

    records, summary = build_dataset(
        args.roots,
        gamma=args.gamma,
        duplex_weight=args.duplex_weight,
        policy_step=args.policy_step,
        require_images=args.require_images,
        strict_no_leaks=not args.allow_leaks,
    )
    print(json.dumps(summary, indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.summary_out:
        sum_p = Path(args.summary_out)
        sum_p.parent.mkdir(parents=True, exist_ok=True)
        sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

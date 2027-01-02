#!/usr/bin/env python3
"""Sub-step 3.2 59-task pass@k frontier probe planner, aggregator, and sampler seeder."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.mode2_frontier_sampler import AdaptiveFrontierSampler
from scripts.mode2_reward import RewardConfig, _discover_eval_files, score_episode

TRAIN_FAMILIES: tuple[str, ...] = ("NARRATE", "FIND", "WATCH")
OOD_FAMILIES: tuple[str, ...] = ("ORCHESTRATE", "GUIDE", "ASK")
DEFAULT_MANIFEST = Path(_REPO_ROOT) / "benchmark" / "tasks" / "manifest.json"


def load_split_task_ids(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    *,
    split: str = "train",
) -> list[str]:
    """Load strictly disjoint train (59) or OOD (61) task IDs from manifest.json."""
    if split not in ("train", "ood", "all"):
        raise ValueError(f"split must be 'train', 'ood', or 'all' (got {split!r})")
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    raw_tasks = data.get("tasks") if isinstance(data, dict) else data
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError(f"no tasks list found in {manifest_path}")
    train_ids: list[str] = []
    ood_ids: list[str] = []
    for entry in raw_tasks:
        if not isinstance(entry, dict):
            continue
        tid = str(entry.get("task_id") or "").strip()
        fam = str(entry.get("source_family") or tid.split("-", 1)[0]).strip().upper()
        if not tid:
            continue
        if fam in TRAIN_FAMILIES:
            train_ids.append(tid)
        elif fam in OOD_FAMILIES:
            ood_ids.append(tid)
    overlap = set(train_ids) & set(ood_ids)
    if overlap:
        raise ValueError(f"train/OOD split overlap detected: {sorted(overlap)[:5]}")
    train_ids.sort()
    ood_ids.sort()
    if split == "train":
        return train_ids
    if split == "ood":
        return ood_ids
    return sorted(set(train_ids) | set(ood_ids))


def plan_shards(task_ids: list[str], n_shards: int) -> list[list[str]]:
    """Partition task IDs into n_shards balanced across task families."""
    k = max(1, int(n_shards))
    by_fam: dict[str, list[str]] = defaultdict(list)
    for tid in sorted(task_ids):
        fam = tid.split("-", 1)[0].upper()
        by_fam[fam].append(tid)
    interleaved: list[str] = []
    fams = sorted(by_fam)
    while any(by_fam[f] for f in fams):
        for f in fams:
            if by_fam[f]:
                interleaved.append(by_fam[f].pop(0))
    shards: list[list[str]] = [[] for _ in range(min(k, max(1, len(interleaved))))]
    for i, tid in enumerate(interleaved):
        shards[i % len(shards)].append(tid)
    return shards


def estimate_pass_at_k(n: int, c: int, k: int) -> float | None:
    """Exact unbiased estimator 1 - C(n-c, k)/C(n, k) for pass@k."""
    if k <= 0 or n < k or c < 0 or c > n:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / float(math.comb(n, k)))


def aggregate_probe(
    roots: list[str],
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    k_values: tuple[int, ...] = (1, 4, 8),
    duplex_weight: float = 0.0,
    group_size: int = 8,
    allow_ood: bool = False,
) -> dict[str, Any]:
    """Aggregate pass@k, reward variance, and seed AdaptiveFrontierSampler from probe runs."""
    train_ids = load_split_task_ids(manifest_path, split="train")
    train_set = set(train_ids)
    ood_set = set(load_split_task_ids(manifest_path, split="ood"))
    cfg = RewardConfig(duplex_weight=float(duplex_weight))

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_errors = 0
    ood_leaks: list[str] = []
    for ep_path in _discover_eval_files(roots):
        ev = json.loads(ep_path.read_text(encoding="utf-8"))
        if ev.get("error"):
            n_errors += 1
            continue
        tid = str(ev.get("task_id") or "").strip()
        if not tid:
            continue
        if tid in ood_set and not allow_ood:
            ood_leaks.append(tid)
            continue
        dlg_path = Path(str(ep_path).removesuffix("_eval.json") + "_dialogue.json")
        dlg = json.loads(dlg_path.read_text(encoding="utf-8")) if dlg_path.is_file() else None
        scored = score_episode(ev, dlg, cfg=cfg)
        scored["path"] = str(ep_path)
        by_task[tid].append(scored)

    if ood_leaks and not allow_ood:
        raise ValueError(
            f"OOD held-out tasks found in train probe (pass --allow-ood to override): "
            f"{sorted(set(ood_leaks))[:10]}"
        )

    sampler_ids = sorted(train_set | set(by_task)) if allow_ood else train_ids
    sampler = AdaptiveFrontierSampler(sampler_ids, group_size=max(1, int(group_size)))

    per_task: dict[str, dict[str, Any]] = {}
    pass_k_buckets: dict[int, list[float]] = {k: [] for k in k_values}
    all_dmcr: list[float] = []
    all_r: list[float] = []

    for tid in sampler_ids:
        rows = by_task.get(tid) or []
        if not rows:
            per_task[tid] = {
                "n": 0,
                "c_pass": 0,
                "regime": sampler.units[tid].regime,
                "pass_at_k": {f"pass@{k}": None for k in k_values},
            }
            continue
        rewards = [float(r["r_total"]) for r in rows]
        dmcrs = [float(r["delta_mcr"]) for r in rows]
        passes = [bool(r["strict_pass"]) for r in rows]
        n = len(rows)
        c = sum(1 for ok in passes if ok)
        st = sampler.update_group(tid, rewards, passes)
        pk_map: dict[str, float | None] = {}
        for k in k_values:
            val = estimate_pass_at_k(n, c, k)
            pk_map[f"pass@{k}"] = round(val, 4) if val is not None else None
            if val is not None:
                pass_k_buckets[k].append(val)
        mean_r = statistics.mean(rewards)
        std_r = statistics.pstdev(rewards) if n > 1 else 0.0
        mean_d = statistics.mean(dmcrs)
        std_d = statistics.pstdev(dmcrs) if n > 1 else 0.0
        all_dmcr.extend(dmcrs)
        all_r.extend(rewards)
        per_task[tid] = {
            "n": n,
            "c_pass": c,
            "mean_dmcr": round(mean_d, 4),
            "std_dmcr": round(std_d, 4),
            "mean_r": round(mean_r, 4),
            "std_r": round(std_r, 4),
            "regime": st.regime,
            "p_hat": round(st.p_hat, 4),
            "pass_at_k": pk_map,
        }

    covered = [tid for tid, info in per_task.items() if info["n"] > 0]
    summary = {
        "n_train_tasks": len(train_ids),
        "n_covered_tasks": len(covered),
        "n_episodes": sum(info["n"] for info in per_task.values()),
        "n_errors": n_errors,
        "mean_dmcr": round(statistics.mean(all_dmcr), 4) if all_dmcr else None,
        "mean_r": round(statistics.mean(all_r), 4) if all_r else None,
        "macro_pass_at_k": {
            f"pass@{k}": (
                round(statistics.mean(vals), 4) if vals else None
            )
            for k, vals in pass_k_buckets.items()
        },
        "macro_pass_at_k_n_tasks": {
            f"pass@{k}": len(vals) for k, vals in pass_k_buckets.items()
        },
        "sampler_summary": sampler.summary(),
        "zero_pass_tasks": sorted(
            tid for tid, info in per_task.items() if info["n"] > 0 and info["c_pass"] == 0
        ),
        "saturated_pass_tasks": sorted(
            tid
            for tid, info in per_task.items()
            if info["n"] > 0 and info["c_pass"] == info["n"]
        ),
        "mixed_signal_tasks": sorted(
            tid
            for tid, info in per_task.items()
            if info["n"] > 0
            and (
                (0 < info["c_pass"] < info["n"])
                or float(info.get("std_r") or 0.0) >= sampler.active_std_thresh
            )
        ),
    }
    return {
        "summary": summary,
        "per_task": per_task,
        "sampler_state": sampler.to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--split", choices=("train", "ood", "all"), default="train")
    parser.add_argument("--plan-shards", type=int, default=0, help="Emit N balanced TASK_IDS_COLON shards")
    parser.add_argument("--aggregate", nargs="+", default=None, help="Run root dirs or *_eval.json files")
    parser.add_argument("--k", default="1,4,8", help="Comma-separated k values for pass@k")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--duplex-weight", type=float, default=0.0)
    parser.add_argument("--allow-ood", action="store_true")
    parser.add_argument("--sampler-out", default="", help="Write seeded AdaptiveFrontierSampler JSON here")
    parser.add_argument("--json-out", default="", help="Write full probe report JSON here")
    args = parser.parse_args()

    if args.plan_shards > 0:
        tids = load_split_task_ids(args.manifest, split=args.split)
        shards = plan_shards(tids, args.plan_shards)
        for idx, sh in enumerate(shards):
            print(f"SHARD_{idx:02d} ({len(sh)} tasks): TASK_IDS_COLON={':'.join(sh)}")
        return 0

    if not args.aggregate:
        parser.error("Provide --plan-shards N or --aggregate <roots...>")

    k_vals = tuple(int(x.strip()) for x in args.k.split(",") if x.strip())
    report = aggregate_probe(
        args.aggregate,
        manifest_path=args.manifest,
        k_values=k_vals,
        duplex_weight=args.duplex_weight,
        group_size=args.group_size,
        allow_ood=args.allow_ood,
    )
    s = report["summary"]
    pk_str = " | ".join(
        f"{k}={v*100:.1f}% (n={s['macro_pass_at_k_n_tasks'][k]})"
        if v is not None
        else f"{k}=n/a"
        for k, v in s["macro_pass_at_k"].items()
    )
    print(
        f"Covered: {s['n_covered_tasks']}/{s['n_train_tasks']} tasks | "
        f"Episodes: {s['n_episodes']} (err={s['n_errors']}) | {pk_str}"
    )
    print(
        f"Signal: mixed={len(s['mixed_signal_tasks'])} | "
        f"zero_pass={len(s['zero_pass_tasks'])} | "
        f"all_pass={len(s['saturated_pass_tasks'])} | "
        f"sampler={s['sampler_summary']['counts']}"
    )
    if args.sampler_out:
        out_p = Path(args.sampler_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report["sampler_state"], indent=2) + "\n", encoding="utf-8")
    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

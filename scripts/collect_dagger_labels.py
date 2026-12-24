#!/usr/bin/env python3
"""Collect Online DAgger teacher labels on student-visited closed-loop states.

Scans student rollout episodes (`*_eval.json` + `*_io/index.json`), strictly
excluding quarantined test tasks and held-out personas, selects a prioritized
mix of covariate-shift failure/loop states (Tier 1) and stratified on-policy
states (Tier 2), queries the frontier Human teacher (`gpt-6.2-sol`) via
`ProviderClient` (honoring `INTERACTIVEWORLD_API_BUDGET_USD` and ledger), and
emits a LLaMA-Factory ShareGPT training shard (`dagger_train.json`).
"""

from __future__ import annotations

import argparse
import base64
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.build_human_sft_dataset import (
    _KEY_LEAK_RE,
    _REFUSAL_RE,
    _collect_eval_files,
    _extract_tags,
    _is_stub_reasoning,
    _norm_text,
    _valid_action_block,
)

_TEACHER_EXPLICIT_PLAN_SUFFIX = (
    "\n\nFormatting requirement for this distillation trace: inside <reasoning>...</reasoning>, "
    "always write 1-2 brief, concrete sentences describing the relevant visual/spoken context and "
    "why you chose this <action> and <speak>. Never write 'Not provided', 'Withheld', '—', or leave "
    "<reasoning> blank."
)
from simulator.interaction.api_budget import (
    ApiBudgetExceededError,
    current_budget_snapshot,
)
from simulator.interaction.assistant_backend import ProviderClient


def _sample_images(abs_imgs: list[str], max_images: int) -> list[str]:
    if max_images > 0 and len(abs_imgs) > max_images:
        idxs = [
            int(round(i * (len(abs_imgs) - 1) / (max_images - 1)))
            for i in range(max_images)
        ]
        return [abs_imgs[i] for i in idxs]
    return abs_imgs


def _encode_image_b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def scan_student_candidates(
    *,
    run_globs: list[str],
    split_config_path: Path | None,
    teacher_model: str,
    student_model_prefixes: list[str],
    include_teacher_runs: bool,
    max_images: int,
    max_total_chars: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    holdout_tasks: set[str] = set()
    holdout_personas: set[str] = set()
    if split_config_path and split_config_path.exists():
        cfg = json.loads(split_config_path.read_text(encoding="utf-8"))
        holdout_tasks = set(cfg.get("heldout_unseen_tasks") or ())
        holdout_personas = set(cfg.get("heldout_personas") or ())

    eval_files = _collect_eval_files(run_globs)
    stats: dict[str, Any] = {
        "episodes_scanned": len(eval_files),
        "episodes_used": 0,
        "skipped_reasons": collections.Counter(),
        "candidates_by_tier": collections.Counter(),
        "candidates_by_task": collections.Counter(),
        "candidates_by_persona": collections.Counter(),
        "holdout_tasks_excluded": sorted(holdout_tasks),
        "holdout_personas_excluded": sorted(holdout_personas),
    }

    candidates: list[dict[str, Any]] = []
    for eval_path in eval_files:
        try:
            ev = json.loads(Path(eval_path).read_text(encoding="utf-8"))
        except Exception:
            stats["skipped_reasons"]["eval_json_unreadable"] += 1
            continue

        if str(ev.get("human_policy_mode") or "") != "natural":
            stats["skipped_reasons"]["non_natural_policy"] += 1
            continue

        human_model = str(ev.get("human_model") or "")
        if not include_teacher_runs and human_model == teacher_model:
            stats["skipped_reasons"]["teacher_episode"] += 1
            continue
        if student_model_prefixes and not any(
            human_model.startswith(pref) for pref in student_model_prefixes
        ):
            stats["skipped_reasons"][f"model_filtered:{human_model}"] += 1
            continue

        task_id = str(ev.get("task_id") or "")
        persona = str(((ev.get("counters") or {}).get("persona") or {}).get("name") or "none")
        if task_id in holdout_tasks:
            stats["skipped_reasons"]["quarantined_task"] += 1
            continue
        if persona in holdout_personas:
            stats["skipped_reasons"]["quarantined_persona"] += 1
            continue

        io_dir = eval_path.replace("_eval.json", "_io")
        idx_path = os.path.join(io_dir, "index.json")
        if not os.path.exists(idx_path):
            stats["skipped_reasons"]["missing_io_index"] += 1
            continue
        try:
            idx = json.loads(Path(idx_path).read_text(encoding="utf-8"))
        except Exception:
            stats["skipped_reasons"]["index_json_unreadable"] += 1
            continue

        stats["episodes_used"] += 1
        prev_failed_act = ""
        prev_idle_spk = ""

        for turn_idx, turn_obj in enumerate(idx.get("turns") or []):
            env_bad = bool(turn_obj.get("env_bad"))
            env_result = str(turn_obj.get("env_result") or "")
            turn_failed = (
                env_bad
                or ("failed" in env_result.lower())
                or ("rejected" in env_result.lower())
            )
            human_inputs = turn_obj.get("human_inputs") or []
            for hi_idx, hi in enumerate(human_inputs):
                sys_prompt = str(hi.get("system_prompt") or "").strip()
                user_prompt = str(hi.get("user_prompt") or "").strip()
                student_raw = str(hi.get("raw_response") or "").strip()
                if not sys_prompt or not user_prompt:
                    stats["skipped_reasons"]["empty_prompt"] += 1
                    continue

                raw_imgs = [img for img in (hi.get("images") or []) if img]
                abs_imgs: list[str] = []
                missing_img = False
                for rel in raw_imgs:
                    img_abs = os.path.join(io_dir, str(rel))
                    if not os.path.exists(img_abs):
                        missing_img = True
                        break
                    abs_imgs.append(img_abs)
                if missing_img:
                    stats["skipped_reasons"]["missing_image"] += 1
                    continue
                abs_imgs = _sample_images(abs_imgs, max_images)

                user_content = (
                    user_prompt + "\n" + "".join("<image>" for _ in abs_imgs)
                    if abs_imgs
                    else user_prompt
                )
                # Leave ~1000 chars headroom for teacher completion under max_total_chars
                if max_total_chars > 0 and (
                    len(sys_prompt) + len(user_content) + 1000 > max_total_chars
                ):
                    stats["skipped_reasons"]["exceeds_max_total_chars"] += 1
                    continue

                parsed = _extract_tags(student_raw)
                is_final_attempt = hi_idx == len(human_inputs) - 1
                tier = "tier2_on_policy"
                student_act = ""
                student_spk = ""
                if parsed is None:
                    tier = "tier1_invalid_output"
                else:
                    _, student_act, student_spk = parsed
                    norm_spk = _norm_text(student_spk)
                    if (
                        not _valid_action_block(student_act)
                        or (student_spk and _KEY_LEAK_RE.search(student_spk))
                        or (student_spk and _REFUSAL_RE.search(student_spk))
                    ):
                        tier = "tier1_invalid_output"
                    elif student_act and is_final_attempt and turn_failed:
                        tier = (
                            "tier1_loop"
                            if student_act == prev_failed_act
                            else "tier1_failed_action"
                        )
                        prev_failed_act = student_act
                    elif not student_act and norm_spk and norm_spk == prev_idle_spk:
                        tier = "tier1_loop"
                    else:
                        if student_act:
                            prev_failed_act = ""
                    prev_idle_spk = norm_spk if (not student_act and norm_spk) else ""

                turn_key = hashlib.sha1(
                    f"{eval_path}:{turn_idx}:{hi_idx}".encode("utf-8")
                ).hexdigest()
                candidates.append(
                    {
                        "turn_key": turn_key,
                        "tier": tier,
                        "task_id": task_id,
                        "persona": persona,
                        "student_model": human_model,
                        "episode_path": eval_path,
                        "turn_idx": turn_idx,
                        "hi_idx": hi_idx,
                        "system_prompt": sys_prompt,
                        "user_prompt": user_prompt,
                        "user_content": user_content,
                        "images": abs_imgs,
                        "student_action": student_act,
                        "student_speak": student_spk,
                        "env_result": env_result,
                    }
                )
                stats["candidates_by_tier"][tier] += 1
                stats["candidates_by_task"][task_id] += 1
                stats["candidates_by_persona"][persona] += 1

    return candidates, stats


def select_dagger_turns(
    candidates: list[dict[str, Any]],
    *,
    max_turns: int,
    tier1_fraction: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    if max_turns <= 0 or len(candidates) <= max_turns:
        selected = list(candidates)
        rng.shuffle(selected)
        return selected

    tier1 = [c for c in candidates if c["tier"].startswith("tier1_")]
    tier2 = [c for c in candidates if not c["tier"].startswith("tier1_")]
    rng.shuffle(tier1)
    rng.shuffle(tier2)

    target_t1 = min(len(tier1), int(round(max_turns * tier1_fraction)))
    chosen = tier1[:target_t1]
    remaining = max_turns - len(chosen)

    if remaining > 0 and tier2:
        # Stratified round-robin across (task_id, persona) for broad on-policy coverage
        by_group: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for item in tier2:
            by_group[(item["task_id"], item["persona"])].append(item)
        group_keys = sorted(by_group.keys())
        rng.shuffle(group_keys)
        pos = {k: 0 for k in group_keys}
        while remaining > 0:
            progressed = False
            for k in group_keys:
                idx = pos[k]
                if idx < len(by_group[k]):
                    chosen.append(by_group[k][idx])
                    pos[k] = idx + 1
                    remaining -= 1
                    progressed = True
                    if remaining <= 0:
                        break
            if not progressed:
                break

    if remaining > 0 and len(tier1) > target_t1:
        chosen.extend(tier1[target_t1 : target_t1 + remaining])

    rng.shuffle(chosen)
    return chosen


def collect_dagger_labels(
    *,
    run_globs: list[str],
    output_dir: Path,
    split_config_path: Path | None,
    teacher_model: str,
    teacher_base_url: str,
    api_key_env: str,
    student_model_prefixes: list[str],
    include_teacher_runs: bool,
    max_turns: int,
    tier1_fraction: float,
    max_images: int,
    max_total_chars: int,
    max_new_tokens: int,
    concurrency: int,
    seed: int,
    dry_run: bool,
    drop_stub_reasoning: bool = True,
    enforce_teacher_plan: bool = True,
) -> dict[str, Any]:
    candidates, scan_stats = scan_student_candidates(
        run_globs=run_globs,
        split_config_path=split_config_path,
        teacher_model=teacher_model,
        student_model_prefixes=student_model_prefixes,
        include_teacher_runs=include_teacher_runs,
        max_images=max_images,
        max_total_chars=max_total_chars,
    )
    selected = select_dagger_turns(
        candidates,
        max_turns=max_turns,
        tier1_fraction=tier1_fraction,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_path = output_dir / "dagger_raw.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if raw_cache_path.exists():
        for line in raw_cache_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("turn_key"):
                    cached[str(rec["turn_key"])] = rec
            except Exception:
                continue

    pending = [c for c in selected if c["turn_key"] not in cached]
    est_in_tokens = sum(
        (len(c["system_prompt"]) + len(c["user_prompt"])) // 4 + 350 * len(c["images"])
        for c in pending
    )
    est_out_tokens = len(pending) * 90
    est_usd = (est_in_tokens * 2.50 + est_out_tokens * 15.00) / 1_000_000.0

    manifest: dict[str, Any] = {
        "teacher_model": teacher_model,
        "run_globs": run_globs,
        "dry_run": dry_run,
        "scan_stats": {
            k: (dict(v) if isinstance(v, collections.Counter) else v)
            for k, v in scan_stats.items()
        },
        "selected_total": len(selected),
        "selected_by_tier": dict(collections.Counter(c["tier"] for c in selected)),
        "already_cached": len(selected) - len(pending),
        "pending_api_calls": len(pending),
        "estimated_pending_usd": round(est_usd, 3),
    }

    if dry_run:
        (output_dir / "dagger_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return manifest

    client = ProviderClient(
        "openai-compatible",
        model=teacher_model,
        base_url=teacher_base_url,
        role="human",
        api_key_env=api_key_env,
        timeout_s=180.0,
    )

    write_lock = threading.Lock()
    stop_event = threading.Event()
    budget_hit = False
    api_errors = 0

    def _label_one(cand: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal budget_hit, api_errors
        if stop_event.is_set():
            return None
        try:
            imgs_b64 = [_encode_image_b64(p) for p in cand["images"]]
            teacher_sys = (
                cand["system_prompt"] + _TEACHER_EXPLICIT_PLAN_SUFFIX
                if enforce_teacher_plan
                else cand["system_prompt"]
            )
            req = {
                "system": teacher_sys,
                "messages": [
                    {
                        "role": "user",
                        "text": cand["user_prompt"],
                        "images_b64": imgs_b64,
                    }
                ],
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
                "do_sample": False,
            }
            out = client.complete(req)
            raw_text = str(out.get("text") or "").strip()
            rec = {
                "turn_key": cand["turn_key"],
                "tier": cand["tier"],
                "task_id": cand["task_id"],
                "persona": cand["persona"],
                "student_model": cand["student_model"],
                "student_action": cand["student_action"],
                "teacher_model": teacher_model,
                "teacher_raw": raw_text,
            }
            with write_lock:
                with raw_cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cached[cand["turn_key"]] = rec
            return rec
        except ApiBudgetExceededError:
            budget_hit = True
            stop_event.set()
            return None
        except Exception as exc:
            with write_lock:
                api_errors += 1
            print(
                f"[collect_dagger] error on {cand['task_id']} {cand['turn_key'][:8]}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return None

    if pending:
        workers = max(1, int(concurrency))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_label_one, c) for c in pending]
            done = 0
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 50 == 0 or done == len(pending):
                    snap = current_budget_snapshot()
                    print(
                        f"[collect_dagger] {done}/{len(pending)} done | "
                        f"budget=${snap.get('total_usd', 0.0):.2f} | errors={api_errors}",
                        flush=True,
                    )

    # Filter teacher labels with exact SFT hygiene and build LLaMA-Factory shard
    kept_records: list[dict[str, Any]] = []
    teacher_dropped = collections.Counter()
    action_disagree = 0
    action_compared = 0
    kept_by_tier = collections.Counter()

    for cand in selected:
        rec = cached.get(cand["turn_key"])
        if not rec:
            continue
        parsed = _extract_tags(str(rec.get("teacher_raw") or ""))
        if parsed is None:
            teacher_dropped["invalid_xml_tags"] += 1
            continue
        rea, act, spk = parsed
        if not _valid_action_block(act):
            teacher_dropped["invalid_action_syntax"] += 1
            continue
        if spk and _KEY_LEAK_RE.search(spk):
            teacher_dropped["key_leak_in_speak"] += 1
            continue
        if spk and _REFUSAL_RE.search(spk):
            teacher_dropped["refusal_in_speak"] += 1
            continue
        if drop_stub_reasoning and _is_stub_reasoning(rea):
            teacher_dropped["stub_reasoning"] += 1
            continue

        clean_target = (
            f"<reasoning>{rea}</reasoning>\n"
            f"<action>{act}</action>\n"
            f"<speak>{spk}</speak>"
        )
        if max_total_chars > 0 and (
            len(cand["system_prompt"]) + len(cand["user_content"]) + len(clean_target)
            > max_total_chars
        ):
            teacher_dropped["exceeds_max_total_chars"] += 1
            continue

        action_compared += 1
        if act.strip() != str(cand["student_action"] or "").strip():
            action_disagree += 1
        kept_by_tier[cand["tier"]] += 1
        kept_records.append(
            {
                "messages": [
                    {"role": "system", "content": cand["system_prompt"]},
                    {"role": "user", "content": cand["user_content"]},
                    {"role": "assistant", "content": clean_target},
                ],
                "images": cand["images"],
            }
        )

    out_json = output_dir / "dagger_train.json"
    out_json.write_text(json.dumps(kept_records, ensure_ascii=False), encoding="utf-8")

    manifest.update(
        {
            "budget_hit": budget_hit,
            "api_errors": api_errors,
            "teacher_kept": len(kept_records),
            "teacher_kept_by_tier": dict(kept_by_tier),
            "teacher_dropped": dict(teacher_dropped),
            "student_vs_teacher_action_disagreement_rate": (
                round(action_disagree / action_compared, 4) if action_compared else 0.0
            ),
            "output_train_json": str(out_json),
            "budget_snapshot": current_budget_snapshot(),
        }
    )
    (output_dir / "dagger_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--split-config",
        default="/mmfs1/gscratch/krishna/dan29/runs/quarantined_eval_split_20261224.json",
    )
    parser.add_argument("--teacher-model", default="gpt-6.2-sol")
    parser.add_argument(
        "--teacher-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--student-model-prefixes", nargs="*", default=[])
    parser.add_argument("--include-teacher-runs", action="store_true", default=False)
    parser.add_argument("--max-turns", type=int, default=1200)
    parser.add_argument("--tier1-fraction", type=float, default=0.65)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--max-total-chars", type=int, default=24000)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--allow-stub-reasoning", action="store_true", default=False)
    parser.add_argument("--no-teacher-plan-prompt", action="store_true", default=False)
    args = parser.parse_args()

    manifest = collect_dagger_labels(
        run_globs=args.runs,
        output_dir=Path(args.output_dir),
        split_config_path=Path(args.split_config) if args.split_config else None,
        teacher_model=args.teacher_model,
        teacher_base_url=args.teacher_base_url,
        api_key_env=args.api_key_env,
        student_model_prefixes=list(args.student_model_prefixes or []),
        include_teacher_runs=args.include_teacher_runs,
        max_turns=args.max_turns,
        tier1_fraction=args.tier1_fraction,
        max_images=args.max_images,
        max_total_chars=args.max_total_chars,
        max_new_tokens=args.max_new_tokens,
        concurrency=args.concurrency,
        seed=args.seed,
        dry_run=args.dry_run,
        drop_stub_reasoning=not args.allow_stub_reasoning,
        enforce_teacher_plan=not args.no_teacher_plan_prompt,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

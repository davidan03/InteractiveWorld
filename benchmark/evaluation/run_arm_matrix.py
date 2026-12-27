# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Warm multi-arm TaskPack evaluator reusing one SimulationApp via IsaacEnv.reset().

Executes a matrix of arms (e.g., latency ablations or persona sweeps) in
task-outer, arm-inner order: each frozen scene is built once with ``open()`` or
``switch_scene()`` and restored between arms with ``env.reset()`` (~1-2 s)
instead of spawning separate processes and cold-booting Isaac Sim per arm.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.evaluation import run_taskpack as rt
from simulator.interaction.api_budget import ApiBudgetExceededError
from simulator.interaction.assistant_backend import make_human_gateway


@dataclass
class _ArmRuntime:
    name: str
    args: argparse.Namespace
    worker_out_dir: str
    results_path: str
    proto: Any
    assistant: Any


def _arm_needs_tpv(args: argparse.Namespace) -> bool:
    role_mode = (
        str(getattr(args, "role_mode", "wearable_assistant") or "wearable_assistant")
        .strip()
        .lower()
    )
    supervisor_view = (
        str(getattr(args, "supervisor_view", "tpv") or "tpv").strip().lower()
    )
    return role_mode == "embodied_assistant" and supervisor_view in {"tpv", "both"}


def _materialize_task_batch(
    task_ids: Sequence[str],
    manifest_path: Path,
    batch_out_path: Path,
) -> Path:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {
        str(row["task_id"]): row
        for row in data.get("tasks") or ()
        if isinstance(row, Mapping) and "task_id" in row
    }
    rows: list[dict[str, str]] = []
    manifest_dir = manifest_path.parent
    for tid in task_ids:
        row = by_id.get(str(tid))
        if row is None:
            raise rt.TaskPackEvalError(f"unknown task_id in matrix: {tid!r}")
        raw_path = str(row.get("taskpack_path") or row.get("path") or "")
        tp_path = Path(raw_path)
        if not tp_path.is_absolute():
            tp_path = (manifest_dir / tp_path).resolve()
        sha = str(row.get("taskpack_sha256") or row.get("sha256") or "")
        if not sha.startswith("sha256:"):
            sha = f"sha256:{sha}"
        rows.append(
            {
                "task_id": str(tid),
                "taskpack_path": str(tp_path),
                "taskpack_sha256": sha,
            }
        )
    batch_out_path.parent.mkdir(parents=True, exist_ok=True)
    batch_out_path.write_text(
        json.dumps({"tasks": rows}, indent=2) + "\n", encoding="utf-8"
    )
    return batch_out_path


def _sync_env_arm_knobs(env: Any, args: argparse.Namespace) -> None:
    env.action_chunk_s = max(0.0, float(getattr(args, "action_chunk_s", 0.0) or 0.0))
    env.manip_chunk_s = max(0.0, float(getattr(args, "manip_chunk_s", 0.0) or 0.0))
    env.render_fps = max(1e-3, float(getattr(args, "render_fps", 12.0) or 12.0))
    env.render_tpv = _arm_needs_tpv(args)
    env.n_seg_frames = max(1, int(getattr(args, "per_interval", 1) or 1))
    os.environ["ISAAC_FRAMES_PER_SEG"] = str(env.n_seg_frames)


def _record_arm_error(
    arm: _ArmRuntime,
    frozen: Any,
    task_id: str,
    exc: Exception,
) -> dict[str, object]:
    tag = f"{arm.args.tag_prefix}_{task_id}_{arm.args.assistant}_s{arm.args.seed}"
    record: dict[str, object] = {
        "task_id": task_id,
        "taskpack_file_sha256": frozen.taskpack_file_sha256,
        "arm": arm.args.assistant,
        "seed": int(arm.args.seed),
        "tag": tag,
    }
    rt._error_record(
        record,
        exc,
        arm.proto,
        arm.assistant,
        rt._backend_snapshot(arm.assistant),
        frozen,
        time.time(),
    )
    rt._write_error_artifacts(arm.worker_out_dir, tag, record)
    return record


def run_matrix(
    spec: Mapping[str, Any],
    *,
    hard_exit: bool = False,
    dry_run: bool = False,
) -> int:
    from simulator.interaction import episode_loop as bel

    raw_arms = spec.get("arms")
    if not isinstance(raw_arms, Sequence) or isinstance(raw_arms, (str, bytes)) or not raw_arms:
        raise rt.TaskPackEvalError("matrix spec must contain a non-empty arms[] list")

    common_argv = [str(x) for x in (spec.get("common_argv") or ())]
    output_root = Path(str(spec.get("output_root") or "/tmp/iw_arm_matrix")).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    task_ids = [str(t) for t in (spec.get("task_ids") or ()) if str(t).strip()]
    if task_ids and "--taskpack-batch" not in common_argv and "--taskpack" not in common_argv:
        manifest_path = Path(
            str(
                spec.get("manifest_path")
                or (Path(_REPO_ROOT) / "benchmark/tasks/manifest.json")
            )
        ).resolve()
        batch_path = _materialize_task_batch(
            task_ids, manifest_path, output_root / "task_batch.json"
        )
        common_argv = ["--taskpack-batch", str(batch_path), *common_argv]

    parsed_arms: list[tuple[str, argparse.Namespace, str, str]] = []
    for index, raw_arm in enumerate(raw_arms):
        if not isinstance(raw_arm, Mapping):
            raise rt.TaskPackEvalError(f"arm {index} must be an object")
        name = str(raw_arm.get("name") or f"arm_{index:02d}").strip()
        extra_argv = [str(x) for x in (raw_arm.get("extra_argv") or ())]
        worker_out = str(
            Path(
                str(raw_arm.get("output_dir") or (output_root / name / "workers" / "gpu_0_0"))
            ).resolve()
        )
        results_path = str(
            Path(str(raw_arm.get("results") or (Path(worker_out) / "results.jsonl"))).resolve()
        )
        arm_argv = [
            *common_argv,
            *extra_argv,
            "--output-dir",
            worker_out,
            "--results",
            results_path,
        ]
        arm_args = rt._parse_args(arm_argv)
        parsed_arms.append((name, arm_args, worker_out, results_path))

    rt._configure_render_policy(parsed_arms[0][1])
    bel.assert_frame_budget()
    frozen_tasks = rt.load_frozen_tasks(parsed_arms[0][1])
    expected_ids = [str(f.pack["task_id"]) for f in frozen_tasks]
    for name, arm_args, _out, _res in parsed_arms[1:]:
        other_ids = [str(f.pack["task_id"]) for f in rt.load_frozen_tasks(arm_args)]
        if other_ids != expected_ids:
            raise rt.TaskPackEvalError(
                f"arm {name!r} task list {other_ids} does not match arm 0 {expected_ids}"
            )
        if int(arm_args.seed) != int(parsed_arms[0][1].seed):
            raise rt.TaskPackEvalError(
                f"arm {name!r} seed {arm_args.seed} does not match arm 0 {parsed_arms[0][1].seed}"
            )

    if dry_run:
        summary = {
            "output_root": str(output_root),
            "tasks": expected_ids,
            "any_arm_needs_tpv": any(_arm_needs_tpv(a) for _, a, _, _ in parsed_arms),
            "arms": [
                {
                    "name": name,
                    "output_dir": out_dir,
                    "results": res_path,
                    "role_mode": getattr(a, "role_mode", "wearable_assistant"),
                    "supervisor_view": getattr(a, "supervisor_view", "tpv"),
                    "human_persona": getattr(a, "human_persona", "baseline"),
                    "human_policy_mode": getattr(a, "human_policy_mode", "strict"),
                    "latency_mode": getattr(a, "latency_mode", "off"),
                    "fixed_latency_s": getattr(a, "fixed_latency_s", 0.0),
                    "tts_mode": getattr(a, "tts_mode", "off"),
                    "audio_tokenizer_mode": getattr(a, "audio_tokenizer_mode", "off"),
                    "human_tts": bool(getattr(a, "human_tts", False)),
                    "barge_in": bool(getattr(a, "barge_in", False)),
                    "action_chunk_s": getattr(a, "action_chunk_s", 0.0),
                }
                for name, a, out_dir, res_path in parsed_arms
            ],
            "video_mode": str(spec.get("video_mode") or "off").strip().lower(),
        }
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    any_arm_needs_tpv = any(_arm_needs_tpv(a) for _, a, _, _ in parsed_arms)
    video_mode = str(spec.get("video_mode") or "off").strip().lower()
    if video_mode not in ("off", "failures", "all"):
        raise rt.TaskPackEvalError(f"unsupported video_mode {video_mode!r}")
    arm_records: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _ in parsed_arms}
    gateways: dict[tuple[Any, ...], Any] = {}
    probed_gateways: set[tuple[Any, ...]] = set()
    probed_assistants: set[tuple[Any, ...]] = set()
    runtimes: list[_ArmRuntime] = []
    env: Any = None
    rc = 0
    try:
        for name, arm_args, worker_out, results_path in parsed_arms:
            os.makedirs(worker_out, exist_ok=True)
            if rt._human_policy(arm_args) == "model":
                gw_key = (
                    arm_args.human_provider,
                    arm_args.human_model,
                    arm_args.human_base_url,
                    arm_args.human_api_key_env,
                    float(arm_args.human_timeout_s),
                    int(arm_args.human_tokens),
                )
                gw = gateways.get(gw_key)
                if gw is None:
                    if str(arm_args.human_provider).strip().lower() == "interactive":
                        from simulator.interaction.interactive_human import (
                            InteractiveHumanGateway,
                        )

                        gw = InteractiveHumanGateway(
                            host=str(getattr(arm_args, "interactive_human_host", "127.0.0.1")),
                            port=int(getattr(arm_args, "interactive_human_port", 8765)),
                            mode=str(getattr(arm_args, "interactive_human_mode", "web")),
                            timeout_s=float(
                                getattr(arm_args, "interactive_human_timeout_s", 300.0)
                            ),
                        ).start()
                    else:
                        gw = make_human_gateway(
                            arm_args.human_provider,
                            model=arm_args.human_model,
                            base_url=arm_args.human_base_url,
                            api_key_env=arm_args.human_api_key_env,
                            timeout_s=float(arm_args.human_timeout_s),
                            max_new_tokens=int(arm_args.human_tokens),
                        ).start()
                    gateways[gw_key] = gw
                arm_args.human_url = gw.url
                if gw_key not in probed_gateways:
                    probe_text = bel.probe_human(
                        arm_args.human_url, timeout_s=arm_args.human_timeout_s
                    )
                    print(
                        f"[arm_matrix] human probe ({arm_args.human_model}) -> {probe_text[:60]!r}",
                        flush=True,
                    )
                    probed_gateways.add(gw_key)
            assistant = rt._make_assistant(arm_args, frozen_tasks[0])
            if arm_args.assistant == "model":
                a_key = (
                    arm_args.assistant_provider,
                    arm_args.assistant_model,
                    arm_args.assistant_base_url,
                    arm_args.assistant_api_key_env,
                )
                if a_key not in probed_assistants:
                    probe_text = assistant.probe()
                    print(
                        f"[arm_matrix] assistant probe ({arm_args.assistant_model}) -> {probe_text[:60]!r}",
                        flush=True,
                    )
                    probed_assistants.add(a_key)
            proto = bel.build_protocol(arm_args)
            if str(getattr(arm_args, "human_provider", "")).strip().lower() == "interactive":
                proto._interactive_human_gateway = gw
            arm_args.human_url = arm_args.human_base_url
            runtimes.append(
                _ArmRuntime(
                    name=name,
                    args=arm_args,
                    worker_out_dir=worker_out,
                    results_path=results_path,
                    proto=proto,
                    assistant=assistant,
                )
            )

        for task_idx, frozen in enumerate(frozen_tasks):
            task_id = str(frozen.pack["task_id"])
            scene = f"spec:{task_id}"
            scene_ready = False
            obs0: dict | None = None
            open_exc: Exception | None = None

            first_arm = runtimes[0]
            rt._configure_render_policy(first_arm.args)
            try:
                if env is None:
                    first_arm.args._include_tpv = any_arm_needs_tpv
                    env, obs0 = rt._open_taskpack_scene(None, scene, first_arm.args, frozen)
                else:
                    _sync_env_arm_knobs(env, first_arm.args)
                    env, obs0 = rt._open_taskpack_scene(env, scene, first_arm.args, frozen)
                scene_ready = True
            except Exception as exc:  # noqa: BLE001
                open_exc = exc

            budget_aborted = False
            for arm_idx, arm in enumerate(runtimes):
                if task_idx > 0 and arm.args.assistant != "model":
                    arm.assistant.close()
                    arm.assistant = rt._make_assistant(arm.args, frozen)
                rt._configure_render_policy(arm.args)
                print(
                    f"[arm_matrix] task={task_id} ({task_idx + 1}/{len(frozen_tasks)}) "
                    f"arm={arm.name} ({arm_idx + 1}/{len(runtimes)})",
                    flush=True,
                )
                if not scene_ready:
                    assert open_exc is not None
                    record = _record_arm_error(arm, frozen, task_id, open_exc)
                else:
                    if arm_idx == 0:
                        obs = obs0
                    else:
                        try:
                            _sync_env_arm_knobs(env, arm.args)
                            obs = env.reset()
                        except Exception as exc:  # noqa: BLE001
                            record = _record_arm_error(arm, frozen, task_id, exc)
                            with open(arm.results_path, "a", encoding="utf-8") as handle:
                                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                            print(
                                f"[arm_matrix][{arm.name}] "
                                + json.dumps(record, ensure_ascii=False),
                                flush=True,
                            )
                            rc = max(rc, 1)
                            continue
                    try:
                        env, record = rt._run_one_task(
                            arm.args,
                            frozen,
                            arm.proto,
                            arm.assistant,
                            env,
                            arm.worker_out_dir,
                            preloaded_observation=obs,
                        )
                    except ApiBudgetExceededError as exc:
                        print(
                            f"[arm_matrix] HARD API BUDGET CAP REACHED: {exc}",
                            flush=True,
                        )
                        rc = 2
                        budget_aborted = True
                        break
                with open(arm.results_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                arm_records[arm.name].append(
                    record
                    if record.get("artifact_dir")
                    else {**record, "artifact_dir": arm.worker_out_dir}
                )
                print(
                    f"[arm_matrix][{arm.name}] "
                    + json.dumps(record, ensure_ascii=False),
                    flush=True,
                )
                rc = max(rc, 1 if record.get("error") else 0)
            if budget_aborted:
                break
        if video_mode != "off":
            from benchmark.runner.video import VideoConfig, build_videos

            vcfg = VideoConfig(mode=video_mode)
            for name, _arm_args, _worker_out, _res_path in parsed_arms:
                recs = arm_records.get(name) or []
                if recs:
                    out_dir = output_root / name / "videos"
                    vresults = build_videos(recs, out_dir, vcfg)
                    counts: dict[str, int] = {}
                    for vr in vresults:
                        st = str(vr.get("status") or "UNKNOWN")
                        counts[st] = counts.get(st, 0) + 1
                    print(
                        f"[arm_matrix][{name}] videos={counts}",
                        flush=True,
                    )
    finally:
        for arm in runtimes:
            try:
                arm.assistant.close()
            except Exception:  # noqa: BLE001
                pass
        for gw in gateways.values():
            try:
                gw.close()
            except Exception:  # noqa: BLE001
                pass
    return rt._finish_process(env, rc, hard_exit)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multiple TaskPack evaluation arms in one warm SimulationApp."
    )
    parser.add_argument(
        "--matrix",
        required=True,
        help="Path to matrix JSON spec (common_argv, arms, output_root, task_ids).",
    )
    parser.add_argument(
        "--hard-exit",
        action="store_true",
        help="Exit via os._exit after flushing artifacts to avoid Kit teardown hangs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate matrix and print resolved arms without starting Isaac Sim.",
    )
    ns = parser.parse_args(argv)
    spec = json.loads(Path(ns.matrix).read_text(encoding="utf-8"))
    if not isinstance(spec, Mapping):
        raise rt.TaskPackEvalError("--matrix file must contain a JSON object")
    return run_matrix(spec, hard_exit=bool(ns.hard_exit), dry_run=bool(ns.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())

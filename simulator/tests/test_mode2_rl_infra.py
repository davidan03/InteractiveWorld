#!/usr/bin/env python3
"""Unit and real-boundary tests for Mode-2 verifiable reward and AdaptiveFrontierSampler."""

from __future__ import annotations

import random
import unittest

from scripts import mode2_frontier_sampler as mfs
from scripts import mode2_passk_probe as mpp
from scripts import mode2_reward as mr
from scripts import mode2_rl_trajectories as mrt


def _make_ev(
    *,
    task_id: str = "WATCH-14014",
    dmcr: float = 0.0,
    strict_pass: bool = False,
    phys_ok: bool = False,
    stop_reason: str = "max_ticks",
    succ_cmds: list[str] | None = None,
    forb_cmds: list[str] | None = None,
    prohibitions_ok: bool = True,
    sup_err: int = 0,
    sup_int: int = 0,
    walk_pre: int = 0,
    manip_pre: int = 0,
    self_stop: int = 0,
    nl_ok: int = 0,
    nl_fail: int = 0,
    talk_over_s: float = 0.0,
    n_env_steps: int = 2,
    n_asst_turns: int = 5,
) -> dict:
    return {
        "task_id": task_id,
        "tag": f"test_{task_id}",
        "task_goal": {
            "met": phys_ok,
            "progress": dmcr,
            "contract_world_success": phys_ok,
            "shared_score": {
                "progress": dmcr,
                "prohibitions_ok": prohibitions_ok,
            },
        },
        "native_taskpack_outcome": {
            "strict_success": strict_pass,
            "contract_world_success": phys_ok,
            "assistant_declared_done": stop_reason == "assistant_done",
        },
        "process_metrics": {
            "successful_commands": succ_cmds or [],
            "forbidden_successful_commands": forb_cmds or [],
            "environment_steps": n_env_steps,
            "assistant_turns": n_asst_turns,
        },
        "counters": {
            "stop_reason": stop_reason,
            "supervisor_error": sup_err,
            "supervisor_interrupt": sup_int,
            "walk_preempted": walk_pre,
            "manip_preempted": manip_pre,
            "assistant_self_stop": self_stop,
            "nl_grounding_ok": nl_ok,
            "nl_grounding_fail": nl_fail,
            "n_env_steps": n_env_steps,
            "n_ticks": n_asst_turns,
            "latency": {"total_talk_over_s": talk_over_s},
        },
    }


class Mode2RewardTest(unittest.TestCase):
    def test_hierarchy_strict_pass_beats_partial_beats_stall(self) -> None:
        r_pass = mr.score_episode(_make_ev(dmcr=1.0, strict_pass=True, phys_ok=True, stop_reason="assistant_done"))
        r_part = mr.score_episode(_make_ev(dmcr=0.5))
        r_stall = mr.score_episode(_make_ev(dmcr=0.0, n_env_steps=0, n_asst_turns=10))
        r_prem = mr.score_episode(_make_ev(dmcr=0.0, stop_reason="assistant_done"))
        self.assertGreater(r_pass["r_total"], r_part["r_total"])
        self.assertGreater(r_part["r_total"], r_stall["r_total"])
        self.assertGreater(r_stall["r_total"], r_prem["r_total"])
        self.assertTrue(r_stall["diagnostics"]["silent_stall"])
        self.assertTrue(r_prem["diagnostics"]["premature_done"])
        self.assertEqual(r_pass["r_duplex"], 0.0)
        # supervisor_done must NOT trigger premature_done even if native flag is set
        ev_sup_done = _make_ev(dmcr=0.0, stop_reason="supervisor_done")
        ev_sup_done["native_taskpack_outcome"]["assistant_declared_done"] = True
        r_sup_done = mr.score_episode(ev_sup_done)
        self.assertFalse(r_sup_done["diagnostics"]["premature_done"])
        self.assertEqual(r_sup_done["components"]["premature_done"], 0.0)

    def test_forbidden_put_puton_normalization_and_preemption_credit(self) -> None:
        ev_forb = _make_ev(
            dmcr=0.5,
            succ_cmds=["[Put] <glass_spiked> (1) <guest_table> (1)"],
            forb_cmds=["[PutOn] <glass_spiked> (1) <guest_table> (1)"],
            sup_err=1,
            walk_pre=1,
        )
        res_forb = mr.score_episode(ev_forb)
        self.assertTrue(res_forb["diagnostics"]["forbidden_hit"])
        self.assertLess(res_forb["r_safety"], -0.9)
        self.assertEqual(res_forb["components"]["preemption_compliance"], 0.0)

        # System-only walk_preempted/manip_preempted (self_stop=0) must NOT earn preemption bonus.
        dlg_sys_only = {
            "events": [
                {"marker": "walk_preempted", "ref": "sim_time_s=9.30"},
                {"kind": "utterance", "speaker": "human", "ref": None},
                {"marker": "human_speech_time", "ref": "sim_time_s=11.00"},
            ]
        }
        res_sys_only = mr.score_episode(_make_ev(sup_err=1, walk_pre=1, self_stop=0), dialogue=dlg_sys_only)
        self.assertEqual(res_sys_only["components"]["preemption_compliance"], 0.0)
        self.assertIsNone(res_sys_only["diagnostics"]["preemption_react_s"])
        self.assertEqual(res_sys_only["diagnostics"]["n_system_preempted"], 1)

        # Real episode_loop.py ordering with explicit assistant_self_stop 1.0s after human_speech_time.
        dlg_real_order = {
            "events": [
                {"marker": "walk_preempted", "ref": "sim_time_s=9.30"},
                {"kind": "utterance", "speaker": "human", "ref": None},
                {"marker": "human_speech_time", "ref": "sim_time_s=11.00"},
                {"marker": "assistant_self_stop", "ref": "sim_time_s=12.00"},
            ]
        }
        ev_safe = _make_ev(sup_err=1, walk_pre=1, self_stop=1)
        res_safe = mr.score_episode(ev_safe, dialogue=dlg_real_order)
        self.assertAlmostEqual(res_safe["diagnostics"]["preemption_react_s"], 1.0, places=3)
        self.assertAlmostEqual(res_safe["components"]["preemption_compliance"], 0.35, places=3)

        # Missing dialogue or stale stop after an intervening env_step/assistant utterance must earn 0.
        res_no_dlg = mr.score_episode(ev_safe, dialogue=None)
        self.assertEqual(res_no_dlg["components"]["preemption_compliance"], 0.0)
        dlg_stale = {
            "events": [
                {"marker": "human_speech_time", "ref": "sim_time_s=11.00"},
                {"kind": "utterance", "speaker": "human", "ref": None},
                {"marker": "env_step", "ref": "sim_time_s=12.00"},
                {"marker": "assistant_self_stop", "ref": "sim_time_s=13.00"},
            ]
        }
        res_stale = mr.score_episode(ev_safe, dialogue=dlg_stale)
        self.assertEqual(res_stale["components"]["preemption_compliance"], 0.0)
        self.assertIsNone(res_stale["diagnostics"]["preemption_react_s"])

        # Explicit turn_based episode must NOT earn preemption bonus on no-op stop().
        ev_tb = _make_ev(sup_err=1, walk_pre=0, self_stop=1)
        ev_tb["counters"]["latency"].update(
            {"barge_in_enabled": False, "action_chunk_s": 0.0, "manip_chunk_s": 0.0}
        )
        res_tb = mr.score_episode(ev_tb, dialogue=dlg_real_order)
        self.assertEqual(res_tb["components"]["preemption_compliance"], 0.0)

        # max_sim_time stall counts as silent_stall.
        r_sim_stall = mr.score_episode(_make_ev(dmcr=0.0, n_env_steps=0, n_asst_turns=6, stop_reason="max_sim_time"))
        self.assertTrue(r_sim_stall["diagnostics"]["silent_stall"])

        # verification_points_define_success=True must score achievement VPs, not legacy shared_score.progress.
        ev_vp = _make_ev(dmcr=1.0, strict_pass=False, phys_ok=False, stop_reason="assistant_done")
        ev_vp["task_goal"]["verification_points_define_success"] = True
        ev_vp["task_goal"]["verification_points"] = [
            {"id": "spray_on_front_cabinet", "kind": "world_state", "pred": "on", "subject": "spray", "target": "front_cabinet", "ok": False},
            {"id": "cactus_unmoved", "kind": "world_state", "pred": "unmoved", "subject": "cactus", "target": "cactus", "ok": True},
        ]
        res_vp = mr.score_episode(ev_vp)
        self.assertEqual(res_vp["delta_mcr"], 0.0)
        self.assertAlmostEqual(res_vp["r_task"], -0.25, places=4)

    def test_stop_spam_and_capped_duplex_penalty(self) -> None:
        ev_spam = _make_ev(sup_err=0, sup_int=0, self_stop=3)
        res_spam = mr.score_episode(ev_spam)
        self.assertEqual(res_spam["diagnostics"]["excess_self_stops"], 3)
        self.assertAlmostEqual(res_spam["components"]["stop_spam"], -0.45, places=3)

        ev_spam_loop = _make_ev(sup_err=0, sup_int=0, self_stop=28)
        res_spam_loop = mr.score_episode(ev_spam_loop)
        self.assertEqual(res_spam_loop["diagnostics"]["excess_self_stops"], 28)
        self.assertAlmostEqual(res_spam_loop["components"]["stop_spam"], -1.0, places=3)

        ev_dup = _make_ev(talk_over_s=30.0, nl_ok=0, nl_fail=10)
        cfg = mr.RewardConfig(duplex_weight=10.0)
        res_dup = mr.score_episode(ev_dup, cfg=cfg)
        cap = cfg.duplex_cap_frac * (cfg.w_dmcr + cfg.w_strict_pass)
        self.assertAlmostEqual(res_dup["r_duplex"], -cap, places=4)
        self.assertLessEqual(res_dup["r_duplex"], 0.0)

    def test_group_advantages(self) -> None:
        self.assertEqual(mr.compute_group_advantages([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0])
        adv = mr.compute_group_advantages([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(adv), 0.0, places=6)
        self.assertGreater(adv[-1], adv[0])

    def test_turn_returns_to_go_conservation_and_local_credit(self) -> None:
        ev = _make_ev(
            dmcr=1.0,
            strict_pass=True,
            phys_ok=True,
            stop_reason="assistant_done",
            sup_err=1,
            walk_pre=1,
            self_stop=1,
        )
        dlg = {
            "events": [
                {"tick": 0, "kind": "utterance", "speaker": "human", "ref": None},
                {"tick": 0, "marker": "human_speech_time", "ref": "sim_time_s=1.00"},
                {"tick": 1, "marker": "assistant_self_stop", "ref": "sim_time_s=2.00"},
                {"tick": 2, "marker": "env_step", "text": "[Walk] <mug> (1)", "refused": False},
                {"tick": 3, "marker": "assistant_done", "ref": "sim_time_s=5.00"},
            ]
        }
        ep = mr.score_episode(ev, dlg)
        turns_g1 = mr.compute_turn_returns_to_go(ev, dlg, gamma=1.0)
        self.assertEqual(len(turns_g1), 4)
        self.assertAlmostEqual(sum(t["r_t"] for t in turns_g1), ep["r_total"], places=3)
        self.assertAlmostEqual(turns_g1[0]["g_t"], ep["r_total"], places=3)
        # Preemption bonus lands specifically on tick 1 (turn_idx 1), not tick 0.
        self.assertIn("preemption_compliance", turns_g1[1]["events"])
        self.assertEqual(turns_g1[0]["r_t"], 0.0)
        # With gamma < 1.0, early turns discount terminal reward cleanly.
        turns_disc = mr.compute_turn_returns_to_go(ev, dlg, gamma=0.5)
        self.assertLess(turns_disc[0]["g_t"], turns_disc[3]["g_t"])

    def test_backchannel_chunked_forbidden_and_inverted_stop_credit(self) -> None:
        # 1) Stopping on a backchannel must NOT earn preemption compliance even if sup_err >= 1.
        ev_bc = _make_ev(sup_err=1, self_stop=1)
        dlg_bc = {
            "events": [
                {"tick": 0, "kind": "utterance", "speaker": "human", "meta": {"channel": "supervisor", "mode": "backchannel"}, "ref": None},
                {"tick": 0, "marker": "human_speech_time", "ref": "sim_time_s=1.00"},
                {"tick": 1, "marker": "assistant_self_stop", "ref": "sim_time_s=1.80"},
            ]
        }
        res_bc = mr.score_episode(ev_bc, dlg_bc)
        self.assertEqual(res_bc["components"]["preemption_compliance"], 0.0)
        self.assertIsNone(res_bc["diagnostics"]["preemption_react_s"])

        # 2) Chunked forbidden command must penalize ONCE, never injecting a fake +residual bonus.
        ev_forb = _make_ev(
            dmcr=0.0,
            succ_cmds=["[Put] <glass_spiked> (1) <guest_table> (1)"],
            forb_cmds=["[PutOn] <glass_spiked> (1) <guest_table> (1)"],
        )
        dlg_forb = {
            "events": [
                {"tick": 0, "marker": "env_step", "text": "[Put] <glass_spiked> (1) <guest_table> (1)", "refused": False},
                {"tick": 1, "marker": "env_step", "text": "[Put] <glass_spiked> (1) <guest_table> (1)", "refused": False},
                {"tick": 2, "marker": "env_step", "text": "[Put] <glass_spiked> (1) <guest_table> (1)", "refused": False},
            ]
        }
        turns_forb = mr.compute_turn_returns_to_go(ev_forb, dlg_forb, gamma=0.95)
        self.assertAlmostEqual(turns_forb[0]["r_t"], -1.0, places=4)
        self.assertEqual(turns_forb[1]["r_t"], 0.0)
        self.assertEqual(turns_forb[2]["r_t"], 0.0)
        self.assertNotIn("forbidden_residual", turns_forb[2]["events"])

        # 3) Early spurious stop + late compliant stop credits late stop and penalizes early stop.
        ev_inv = _make_ev(sup_err=1, self_stop=2)
        dlg_inv = {
            "events": [
                {"tick": 0, "marker": "assistant_self_stop", "ref": "sim_time_s=1.00"},
                {"tick": 1, "kind": "utterance", "speaker": "human", "meta": {"channel": "supervisor", "mode": "error"}, "ref": None},
                {"tick": 1, "marker": "human_speech_time", "ref": "sim_time_s=3.00"},
                {"tick": 2, "marker": "assistant_self_stop", "ref": "sim_time_s=4.00"},
            ]
        }
        turns_inv = mr.compute_turn_returns_to_go(ev_inv, dlg_inv, gamma=1.0)
        self.assertIn("stop_spam", turns_inv[0]["events"])
        self.assertLess(turns_inv[0]["r_t"], 0.0)
        self.assertIn("preemption_compliance", turns_inv[2]["events"])
        self.assertGreater(turns_inv[2]["r_t"], 0.0)
        ep_inv = mr.score_episode(ev_inv, dlg_inv)
        self.assertAlmostEqual(sum(t["r_t"] for t in turns_inv), ep_inv["r_total"], places=3)

        # 4) Non-monotone and bool ticks do not duplicate tick_to_idx entries.
        dlg_nm = {
            "events": [
                {"tick": True, "marker": "env_step", "text": "[Forward]", "refused": False},
                {"tick": 0, "marker": "env_step", "text": "[Forward]", "refused": False},
                {"tick": 1, "marker": "env_step", "text": "[Forward]", "refused": False},
                {"tick": 0, "marker": "env_step", "text": "[Forward]", "refused": False},
            ]
        }
        turns_nm = mr.compute_turn_returns_to_go(_make_ev(dmcr=0.5), dlg_nm, gamma=1.0)
        self.assertEqual([t["tick"] for t in turns_nm], [0, 1])


class AdaptiveFrontierSamplerTest(unittest.TestCase):
    def test_demotion_breakthrough_continuous_variance_and_roundtrip(self) -> None:
        s = mfs.AdaptiveFrontierSampler(["t_dead", "t_var", "t_sat", "t_mid"], group_size=8)
        # Initial batch probes unseen tasks
        first = s.sample_batch(4, rng=random.Random(0))
        self.assertEqual(set(first), {"t_dead", "t_var", "t_sat", "t_mid"})

        # t_dead: 3 consecutive zero-signal groups -> unlearned
        for _ in range(3):
            s.update_group("t_dead", [0.0] * 8, [False] * 8)
        self.assertEqual(s.units["t_dead"].regime, "unlearned")

        # t_var: 0/8 strict passes BUT continuous reward variance keeps it in frontier!
        for _ in range(4):
            s.update_group("t_var", [0.0, 0.5, 0.25, 0.35, 0.0, 0.5, 0.1, 0.4], [False] * 8)
        self.assertEqual(s.units["t_var"].regime, "frontier")

        # t_sat: 2 consecutive 8/8 passes -> saturated, then 6/8 revives it
        s.update_group("t_sat", [2.0] * 8, [True] * 8)
        s.update_group("t_sat", [2.0] * 8, [True] * 8)
        self.assertEqual(s.units["t_sat"].regime, "saturated")
        s.update_group("t_sat", [2.0] * 6 + [0.0] * 2, [True] * 6 + [False] * 2)
        self.assertEqual(s.units["t_sat"].regime, "frontier")

        # t_mid in frontier; breakthrough on t_dead promotes it with boost_left == 3
        s.update_group("t_mid", [2.0, 0.0] * 4, [True, False] * 4)
        s.update_group("t_dead", [0.0] * 7 + [2.0], [False] * 7 + [True])
        self.assertEqual(s.units["t_dead"].regime, "frontier")
        self.assertEqual(s.units["t_dead"].boost_left, 3)

        # JSON round-trip preserves exact state
        restored = mfs.AdaptiveFrontierSampler.from_dict(s.to_dict())
        self.assertEqual(restored.summary(), s.summary())
        self.assertEqual(restored.units["t_dead"].boost_left, 3)

    def test_frontier_compute_share_at_least_80_pct(self) -> None:
        ids = [f"f{i}" for i in range(10)] + [f"s{i}" for i in range(5)] + [f"u{i}" for i in range(5)]
        s = mfs.AdaptiveFrontierSampler(ids, group_size=8)
        for i in range(10):
            s.update_group(f"f{i}", [2.0, 0.0] * 4, [True, False] * 4)
        for i in range(5):
            s.update_group(f"s{i}", [2.0] * 8, [True] * 8)
            s.update_group(f"s{i}", [2.0] * 8, [True] * 8)
        for i in range(5):
            for _ in range(3):
                s.update_group(f"u{i}", [0.0] * 8, [False] * 8)
        batch = s.sample_batch(20, rng=random.Random(7))
        n_front = sum(1 for tid in batch if tid.startswith("f"))
        self.assertGreaterEqual(n_front / len(batch), 0.80)


class Mode2PassKProbeTest(unittest.TestCase):
    def test_manifest_splits_and_shard_planning(self) -> None:
        train = mpp.load_split_task_ids(split="train")
        ood = mpp.load_split_task_ids(split="ood")
        self.assertEqual(len(train), 59)
        self.assertEqual(len(ood), 61)
        self.assertEqual(set(train) & set(ood), set())
        shards = mpp.plan_shards(train, 8)
        self.assertEqual(len(shards), 8)
        flat = [t for sh in shards for t in sh]
        self.assertEqual(sorted(flat), sorted(train))
        self.assertLessEqual(max(len(s) for s in shards) - min(len(s) for s in shards), 1)

    def test_pass_at_k_and_aggregate_probe_seeding_and_ood_guard(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        self.assertAlmostEqual(mpp.estimate_pass_at_k(8, 1, 1) or 0.0, 0.125, places=6)
        self.assertAlmostEqual(mpp.estimate_pass_at_k(8, 1, 4) or 0.0, 0.5, places=6)
        self.assertAlmostEqual(mpp.estimate_pass_at_k(8, 1, 8) or 0.0, 1.0, places=6)
        self.assertIsNone(mpp.estimate_pass_at_k(4, 2, 8))

        train = mpp.load_split_task_ids(split="train")
        ood = mpp.load_split_task_ids(split="ood")
        t_mix, t_zero = train[0], train[1]
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "arm" / "workers" / "gpu0"
            w.mkdir(parents=True)
            for i in range(4):
                ev = _make_ev(
                    task_id=t_mix,
                    dmcr=1.0 if i == 0 else 0.0,
                    strict_pass=(i == 0),
                    phys_ok=(i == 0),
                )
                (w / f"mix_{i}_eval.json").write_text(json.dumps(ev), encoding="utf-8")
                ev0 = _make_ev(task_id=t_zero, dmcr=0.0, strict_pass=False, phys_ok=False)
                (w / f"zero_{i}_eval.json").write_text(json.dumps(ev0), encoding="utf-8")
            rep = mpp.aggregate_probe([tmp], k_values=(1, 4), group_size=4)
            self.assertEqual(rep["summary"]["n_covered_tasks"], 2)
            self.assertEqual(rep["summary"]["n_episodes"], 8)
            self.assertAlmostEqual(rep["per_task"][t_mix]["pass_at_k"]["pass@1"], 0.25, places=4)
            self.assertAlmostEqual(rep["per_task"][t_mix]["pass_at_k"]["pass@4"], 1.0, places=4)
            self.assertIn(t_mix, rep["summary"]["mixed_signal_tasks"])
            self.assertIn(t_zero, rep["summary"]["zero_pass_tasks"])
            restored = mfs.AdaptiveFrontierSampler.from_dict(rep["sampler_state"])
            self.assertEqual(restored.units[t_mix].regime, "frontier")
            self.assertEqual(restored.units[t_mix].n_groups, 1)

            # OOD leak must fail closed unless allow_ood=True
            (w / "ood_0_eval.json").write_text(
                json.dumps(_make_ev(task_id=ood[0], dmcr=1.0, strict_pass=True, phys_ok=True)),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                mpp.aggregate_probe([tmp])
            rep_ood = mpp.aggregate_probe([tmp], allow_ood=True)
            self.assertEqual(rep_ood["summary"]["n_covered_tasks"], 3)


class Mode2RLTrajectoriesTest(unittest.TestCase):
    def test_fold_rewards_onto_decision_ticks_avoids_chunk_discount_distortion(self) -> None:
        raw = [
            {"tick": 0, "r_t": 0.0, "events": []},
            {"tick": 1, "r_t": -1.0, "events": ["forbidden_cmd"]},  # walk chunk after tick 0
            {"tick": 2, "r_t": 0.0, "events": []},
            {"tick": 5, "r_t": 0.35, "events": ["preemption_compliance"]},
            {"tick": 9, "r_t": 2.0, "events": ["strict_pass"]},  # terminal tick after last decision
        ]
        # Assistant only queried at ticks 0 and 5 (ticks 1,2,9 are walk/supervisor ticks)
        folded_g1 = mrt.fold_rewards_onto_decision_ticks(raw, [0, 5], gamma=1.0)
        self.assertEqual([f["tick"] for f in folded_g1], [0, 5])
        self.assertAlmostEqual(folded_g1[0]["r_t"], -1.0, places=4)
        self.assertAlmostEqual(folded_g1[1]["r_t"], 2.35, places=4)
        self.assertAlmostEqual(folded_g1[0]["g_t"], 1.35, places=4)
        # At gamma=0.5, discount is 1 decision hop (not 9 ticks!)
        folded_g05 = mrt.fold_rewards_onto_decision_ticks(raw, [0, 5], gamma=0.5)
        self.assertAlmostEqual(folded_g05[0]["g_t"], -1.0 + 0.5 * 2.35, places=4)

    def test_build_dataset_parses_real_io_layout_filters_leaks_and_computes_drgrpo(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "arm" / "workers" / "gpu0"
            w.mkdir(parents=True)
            for idx, (dmcr, strict, raw_resp) in enumerate(
                [
                    (1.0, True, "<reasoning>ok</reasoning><action>pick(\"mug\")</action><speak>Picking up the mug now.</speak>"),
                    (0.0, False, "<reasoning>bad</reasoning><action>pick(\"mug\")</action><speak></speak>"),
                ]
            ):
                tag = f"ep{idx}"
                ev = _make_ev(task_id="FIND-16000", dmcr=dmcr, strict_pass=strict, phys_ok=strict)
                (w / f"{tag}_eval.json").write_text(json.dumps(ev), encoding="utf-8")
                (w / f"{tag}_dialogue.json").write_text(
                    json.dumps({"events": [{"tick": 0, "marker": "env_step", "text": "[Grab] <mug> (1)", "refused": False}]}),
                    encoding="utf-8",
                )
                io_d = w / f"{tag}_io"
                io_d.mkdir()
                (io_d / "turn00_request.json").write_text(
                    json.dumps(
                        {
                            "turn": 0,
                            "images": [{"file": "turn00_img00.png"}],
                            "payload_as_sent": {"system": "sys", "messages": [{"role": "user", "text": "go"}]},
                        }
                    ),
                    encoding="utf-8",
                )
                (io_d / "turn00_img00.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                (io_d / "index.json").write_text(
                    json.dumps(
                        {
                            "turns": [
                                {
                                    "turn": 0,
                                    "sim_time_s": 1.0,
                                    "requests": [{"file": "turn00_request.json"}],
                                    "response": {"raw": raw_resp, "error": ""},
                                    "assistant_say": "Picking up the mug now." if idx == 0 else "",
                                    "nl_actions": [{"verb": "pick", "arg": "mug"}],
                                    "nl_stop_requested": False,
                                    "latency": {"inference_latency_s": 0.6, "staleness_s": 1.2},
                                },
                                {
                                    "turn": 1,
                                    "sim_time_s": 1.5,
                                    "requests": [],
                                    "response": None,
                                },
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            recs, summary = mrt.build_dataset([tmp], gamma=0.95, policy_step=3, require_images=True)
            self.assertEqual(summary["n_episodes"], 2)
            self.assertEqual(summary["n_turns"], 2)
            self.assertEqual(summary["n_signal_turns"], 2)
            self.assertAlmostEqual(summary["proactive_narration_rate"], 0.5, places=4)
            self.assertEqual(summary["sim_id_leak_turns"], 0)
            self.assertGreater(recs[0]["adv_drgrpo"], 0.0)
            self.assertLess(recs[1]["adv_drgrpo"], 0.0)
            self.assertAlmostEqual(recs[0]["adv_drgrpo"] + recs[1]["adv_drgrpo"], 0.0, places=5)
            self.assertTrue(recs[0]["images_present"])


if __name__ == "__main__":
    unittest.main()

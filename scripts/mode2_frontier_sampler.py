#!/usr/bin/env python3
"""SPARTA-inspired Adaptive Frontier Task Sampler adapted for continuous Mode-2 rewards."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class TaskUnitState:
    task_id: str
    regime: str = "unseen"  # unseen | frontier | saturated | unlearned
    alpha: float = 0.0
    beta: float = 0.0
    var_ema: float = 0.0
    zero_signal_streak: int = 0
    sat_streak: int = 0
    boost_left: int = 0
    cooldown_step: int = 0
    unlearned_demotions: int = 0
    n_groups: int = 0

    @property
    def p_hat(self) -> float:
        denom = self.alpha + self.beta
        return (self.alpha / denom) if denom > 0.0 else 0.0


class AdaptiveFrontierSampler:
    """Schedules mixed-variance Mode-2 tasks across Unlearned, Frontier, and Saturated regimes."""

    def __init__(
        self,
        task_ids: list[str],
        *,
        group_size: int = 8,
        eta: float = 0.70,
        gamma: float = 0.80,
        w_min: float = 0.05,
        beta_boost: float = 2.0,
        boost_dispatches: int = 3,
        active_std_thresh: float = 0.05,
        var_bonus_scale: float = 1.0,
        zero_demote_streak: int = 3,
        sat_promote_streak: int = 2,
        sat_budget_cap: float = 0.11,
        unlearned_budget_cap: float = 0.12,
        base_cooldown_steps: int = 2,
    ) -> None:
        if not task_ids:
            raise ValueError("task_ids must be non-empty")
        self.group_size = max(1, int(group_size))
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.w_min = float(w_min)
        self.beta_boost = float(beta_boost)
        self.boost_dispatches = max(0, int(boost_dispatches))
        self.active_std_thresh = float(active_std_thresh)
        self.var_bonus_scale = float(var_bonus_scale)
        self.zero_demote_streak = max(1, int(zero_demote_streak))
        self.sat_promote_streak = max(1, int(sat_promote_streak))
        self.sat_budget_cap = float(sat_budget_cap)
        self.unlearned_budget_cap = float(unlearned_budget_cap)
        self.base_cooldown_steps = max(1, int(base_cooldown_steps))
        self.step = 0
        self.units: dict[str, TaskUnitState] = {
            str(tid): TaskUnitState(task_id=str(tid)) for tid in task_ids
        }

    def _frontier_weight(self, st: TaskUnitState) -> float:
        g = self.group_size
        p = max(0.0, min(1.0, st.p_hat))
        q_info = 1.0 - (p**g) - ((1.0 - p) ** g)
        tilt = (1.0 - p) ** self.gamma
        var_bonus = self.var_bonus_scale * math.sqrt(max(0.0, st.var_ema))
        boost = self.beta_boost if st.boost_left > 0 else 1.0
        return boost * max(self.w_min, q_info * tilt + var_bonus)

    def update_group(
        self,
        task_id: str,
        rewards: list[float],
        passes: list[bool],
    ) -> TaskUnitState:
        """Update regime and discounted pass-rate / reward-variance statistics after one group."""
        if task_id not in self.units:
            raise KeyError(f"unknown task_id {task_id!r}")
        if not rewards or len(rewards) != len(passes):
            raise ValueError("rewards and passes must be non-empty and equal length")
        st = self.units[task_id]
        g = len(rewards)
        c = sum(1 for ok in passes if ok)
        mean_r = sum(rewards) / float(g)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / float(g)
        std_r = math.sqrt(var_r)

        st.alpha = self.eta * st.alpha + float(c)
        st.beta = self.eta * st.beta + float(g - c)
        st.var_ema = (
            var_r
            if st.n_groups == 0
            else (self.eta * st.var_ema + (1.0 - self.eta) * var_r)
        )
        st.n_groups += 1
        has_signal = (0 < c < g) or (std_r >= self.active_std_thresh)
        is_zero_signal = c == 0 and std_r < self.active_std_thresh
        is_sat_pass = c == g and st.p_hat >= 0.90
        is_revive_drop = c <= max(0, g - 2) or st.p_hat < 0.80

        if st.regime == "unseen":
            st.regime = "frontier"
            if is_zero_signal:
                st.zero_signal_streak = 1
                st.sat_streak = 0
            elif is_sat_pass:
                st.sat_streak = 1
                st.zero_signal_streak = 0
            else:
                st.zero_signal_streak = 0
                st.sat_streak = 0
        elif st.regime == "unlearned":
            if c >= 1 or has_signal:
                st.regime = "frontier"
                st.zero_signal_streak = 0
                st.sat_streak = 0
                st.boost_left = self.boost_dispatches
                st.cooldown_step = 0
            else:
                st.unlearned_demotions += 1
                wait = self.base_cooldown_steps * (2 ** min(4, st.unlearned_demotions - 1))
                st.cooldown_step = self.step + wait
        elif st.regime == "saturated":
            if is_revive_drop or (c < g and std_r >= self.active_std_thresh):
                st.regime = "frontier"
                st.sat_streak = 0
                st.zero_signal_streak = 0
        else:  # frontier
            if is_zero_signal:
                st.zero_signal_streak += 1
                st.sat_streak = 0
                if st.zero_signal_streak >= self.zero_demote_streak:
                    st.regime = "unlearned"
                    st.unlearned_demotions += 1
                    wait = self.base_cooldown_steps * (2 ** min(4, st.unlearned_demotions - 1))
                    st.cooldown_step = self.step + wait
            elif is_sat_pass:
                st.sat_streak += 1
                st.zero_signal_streak = 0
                if st.sat_streak >= self.sat_promote_streak:
                    st.regime = "saturated"
                    st.boost_left = 0
            else:
                st.zero_signal_streak = 0
                st.sat_streak = 0
        return st

    def _weighted_pick(
        self,
        pool: list[TaskUnitState],
        weights: list[float],
        k: int,
        rng: random.Random,
    ) -> list[str]:
        if not pool or k <= 0:
            return []
        picked: list[str] = []
        avail_p = list(pool)
        avail_w = list(weights)
        for _ in range(k):
            if not avail_p:
                avail_p = list(pool)
                avail_w = list(weights)
            chosen = rng.choices(avail_p, weights=avail_w, k=1)[0]
            picked.append(chosen.task_id)
            if len(avail_p) > 1:
                idx = avail_p.index(chosen)
                avail_p.pop(idx)
                avail_w.pop(idx)
        return picked

    def sample_batch(self, batch_size: int, rng: random.Random | None = None) -> list[str]:
        """Select a batch prioritizing Learning Frontier tasks (>=80% when populated)."""
        if batch_size <= 0:
            return []
        r = rng or random.Random()
        self.step += 1

        unseen = [u for u in self.units.values() if u.regime == "unseen"]
        frontier = [u for u in self.units.values() if u.regime == "frontier"]
        saturated = [u for u in self.units.values() if u.regime == "saturated"]
        unlearned_ready = [
            u
            for u in self.units.values()
            if u.regime == "unlearned" and u.cooldown_step <= self.step
        ]

        selected: list[str] = []
        # Initial probe phase: pull unseen tasks first before throttling regimes.
        if unseen:
            take = min(batch_size, len(unseen))
            selected.extend(r.sample([u.task_id for u in unseen], k=take))
            if len(selected) >= batch_size:
                return selected

        rem = batch_size - len(selected)
        n_sat = min(len(saturated), int(math.floor(batch_size * self.sat_budget_cap)))
        n_unl = min(len(unlearned_ready), int(math.floor(batch_size * self.unlearned_budget_cap)))
        if not frontier:
            n_unl = min(len(unlearned_ready), rem)
            n_sat = min(len(saturated), max(0, rem - n_unl))
        n_front = max(0, rem - n_sat - n_unl)

        if frontier and n_front > 0:
            ws = [self._frontier_weight(u) for u in frontier]
            picks = self._weighted_pick(frontier, ws, n_front, r)
            for tid in picks:
                st = self.units[tid]
                if st.boost_left > 0:
                    st.boost_left -= 1
            selected.extend(picks)
        if saturated and n_sat > 0:
            selected.extend(
                self._weighted_pick(saturated, [1.0] * len(saturated), n_sat, r)
            )
        if unlearned_ready and n_unl > 0:
            selected.extend(
                self._weighted_pick(unlearned_ready, [1.0] * len(unlearned_ready), n_unl, r)
            )

        # Backfill if cooldowns left unused slots.
        if len(selected) < batch_size:
            fallback = frontier or saturated or list(self.units.values())
            ws = [
                self._frontier_weight(u) if u.regime == "frontier" else 1.0
                for u in fallback
            ]
            selected.extend(self._weighted_pick(fallback, ws, batch_size - len(selected), r))
        return selected

    def summary(self) -> dict[str, Any]:
        counts = {"unseen": 0, "frontier": 0, "saturated": 0, "unlearned": 0}
        for u in self.units.values():
            counts[u.regime] = counts.get(u.regime, 0) + 1
        total = float(len(self.units))
        return {
            "step": self.step,
            "n_units": len(self.units),
            "counts": counts,
            "shares": {k: round(v / total, 4) for k, v in counts.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_size": self.group_size,
            "eta": self.eta,
            "gamma": self.gamma,
            "w_min": self.w_min,
            "beta_boost": self.beta_boost,
            "boost_dispatches": self.boost_dispatches,
            "active_std_thresh": self.active_std_thresh,
            "var_bonus_scale": self.var_bonus_scale,
            "zero_demote_streak": self.zero_demote_streak,
            "sat_promote_streak": self.sat_promote_streak,
            "sat_budget_cap": self.sat_budget_cap,
            "unlearned_budget_cap": self.unlearned_budget_cap,
            "base_cooldown_steps": self.base_cooldown_steps,
            "step": self.step,
            "units": {tid: asdict(u) for tid, u in self.units.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdaptiveFrontierSampler":
        units_raw = data.get("units") or {}
        sampler = cls(
            list(units_raw.keys()),
            group_size=int(data.get("group_size", 8)),
            eta=float(data.get("eta", 0.70)),
            gamma=float(data.get("gamma", 0.80)),
            w_min=float(data.get("w_min", 0.05)),
            beta_boost=float(data.get("beta_boost", 2.0)),
            boost_dispatches=int(data.get("boost_dispatches", 3)),
            active_std_thresh=float(data.get("active_std_thresh", 0.05)),
            var_bonus_scale=float(data.get("var_bonus_scale", 1.0)),
            zero_demote_streak=int(data.get("zero_demote_streak", 3)),
            sat_promote_streak=int(data.get("sat_promote_streak", 2)),
            sat_budget_cap=float(data.get("sat_budget_cap", 0.11)),
            unlearned_budget_cap=float(data.get("unlearned_budget_cap", 0.12)),
            base_cooldown_steps=int(data.get("base_cooldown_steps", 2)),
        )
        sampler.step = int(data.get("step", 0))
        sampler.units = {tid: TaskUnitState(**vals) for tid, vals in units_raw.items()}
        return sampler

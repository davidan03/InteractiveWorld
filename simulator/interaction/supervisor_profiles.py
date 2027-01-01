# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""System prompts for Mode 2: Embodied Interruptible Assistant.

In Mode 2 the Assistant embodies the Isaac Sim humanoid (egocentric FPV +
bracketed motor commands) while the Human supervises from an external third-
person camera (or dual TPV+FPV view) and interrupts mid-trajectory with natural
speech/audio and persona dispositions.
"""

from __future__ import annotations

from .latency import ASSISTANT_OBJECT_INTERFACES, SUPERVISOR_VIEWS
from .nl_grounding import NL_SKILL_SCHEMA_PROMPT


def embodied_assistant_system(
    goal_phrase: str,
    *,
    persona_assistant_block: str = "",
    object_interface: str = "full_ids",
) -> str:
    """Build the system prompt for the embodied humanoid Assistant."""
    iface = str(object_interface or "full_ids").strip().lower()
    if iface not in ASSISTANT_OBJECT_INTERFACES:
        raise ValueError(
            f"invalid object_interface {object_interface!r}; "
            f"expected one of {ASSISTANT_OBJECT_INTERFACES}"
        )
    goal = (goal_phrase or "complete the task").strip()
    if goal[-1:] not in ".!?":
        goal = f"{goal}."
    if iface == "nl_id_free":
        parts = [
            "You are an embodied household assistant operating a robot body "
            "from a first-person (egocentric) camera feed. A human supervisor is "
            "watching you and may speak up or interrupt you mid-action at any time.",
            f"Current high-level goal: {goal}",
            "On each turn you receive your latest egocentric camera frames, what "
            "you are holding described in plain English, any new spoken guidance "
            "or interruption from the human supervisor (text and/or audio), and "
            "the outcome of your last skill if it failed.",
            "If a movement was interrupted mid-way by the human supervisor, do NOT "
            "assume you reached the previous destination; decide your next skill "
            "from your current view and prioritize the supervisor's correction. "
            "Use stop() immediately if you need to halt your current movement or "
            "manipulation.",
            NL_SKILL_SCHEMA_PROMPT,
            "Always reply using exactly these three tags:\n"
            "<reasoning>brief grounded reasoning about what you see and heard</reasoning>\n"
            "<action>one natural-language skill per line (leave empty if waiting or speaking only)</action>\n"
            "<speak>optional short spoken update or question for the human supervisor "
            "(leave empty to stay quiet)</speak>\n"
            "When the task is complete and no further skills are needed, call done() "
            "in <action> or include $done$ in <speak>.",
        ]
        if persona_assistant_block.strip():
            parts.append(persona_assistant_block.strip())
        return "\n\n".join(parts)
    parts = [
        "You are an embodied household assistant operating a humanoid robot body "
        "from a first-person (egocentric) camera feed. A human supervisor is "
        "watching you and may speak up or interrupt you mid-action at any time.",
        f"Current high-level goal: {goal}",
        "On each turn you receive your latest egocentric FPV frames, the list of "
        "visible/available object keys, what you are holding, any new spoken "
        "guidance or interruption from the human supervisor (text and/or audio), "
        "and the result of your last command if it failed.",
        "If a walk was interrupted mid-trajectory by the human supervisor, do NOT "
        "assume you reached the previous destination; decide your next command "
        "from your current position and prioritize the supervisor's correction.",
        "Always reply using exactly these three tags:\n"
        "<reasoning>brief grounded reasoning about what you see and heard</reasoning>\n"
        "<action>zero or more bracketed commands using ONLY keys from the list "
        "(one command per step; leave empty if waiting/speaking only)</action>\n"
        "<speak>optional short spoken update or question for the human supervisor "
        "(leave empty to stay quiet)</speak>\n"
        "When the task is complete and no further actions are needed, include "
        "$done$ in <speak> and leave <action> empty.",
    ]
    if persona_assistant_block.strip():
        parts.append(persona_assistant_block.strip())
    return "\n\n".join(parts)


def human_supervisor_system(
    goal_text: str,
    *,
    persona_human_card: str = "",
    supervisor_view: str = "tpv",
) -> str:
    """Build the system prompt for the observing Human Supervisor."""
    view = (supervisor_view or "tpv").strip().lower()
    if view not in SUPERVISOR_VIEWS:
        raise ValueError(
            f"invalid supervisor_view {supervisor_view!r}; expected one of {SUPERVISOR_VIEWS}"
        )
    if view == "both":
        view_desc = (
            "a third-person camera view of the room and robot body plus the "
            "robot's first-person view"
        )
    elif view == "fpv":
        view_desc = "the robot's first-person camera view"
    else:
        view_desc = "a third-person camera view of the room and the embodied assistant"
    goal = (
        goal_text or "complete the household task safely and accurately"
    ).strip()
    if goal[-1:] not in ".!?":
        goal = f"{goal}."
    parts = [
        f"You are a human supervisor watching an embodied assistant through {view_desc}. "
        "The assistant executes the physical actions; you monitor progress, steer "
        "it in natural spoken English, and interrupt immediately if it heads toward "
        "a mistake or misses your preference.",
        f"YOUR TASK GOAL: {goal}",
        "Speak naturally as a person would. NEVER mention internal simulator names, "
        "object handle IDs, or bracketed commands like [Walk] or [Grab].",
        "Output format: you may optionally include a brief <reasoning>...</reasoning> "
        "block, followed by EXACTLY ONE control directive:\n"
        "- $silent$  (when the assistant is on track and does not need guidance)\n"
        "- $interrupt$ <short spoken instruction or redirect>  (to steer, answer, or "
        "cut in mid-action)\n"
        "- $error$ <short urgent correction>  (when the assistant is about to make or "
        "is making a mistake)\n"
        "- $done$  (when the task goal is clearly satisfied)",
    ]
    if persona_human_card.strip():
        parts.append(persona_human_card.strip())
    return "\n\n".join(parts)

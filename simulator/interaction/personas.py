# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Persona-conditioned user simulation adapted from Interactive Visual Gym (PersonaV2).

Each persona is five orthogonal 3-level axes:
* Two PRIVATE axes (only the Human sees them; the Assistant must infer them online):
  - ``familiarity`` (low | medium | high): familiarity with this house/workspace.
  - ``trust`` (low | medium | high): willingness to act on the Assistant's claims.
* Three PUBLIC questionnaire axes (shown verbatim to BOTH agents; also evaluation weights):
  - ``q1`` (1..3): speed / momentum preference (adapted for single-body physics).
  - ``q2`` (1..3): mistake-alerting sensitivity.
  - ``q3`` (1..3): interruption / full-duplex barge-in style.

Each persona also carries a distinct verified American English Kokoro-82M voice and
speaking rate so personas differ acoustically on ``SimulationClock`` and ASR.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

LEVELS: tuple[str, ...] = ("low", "medium", "high")
ROLES: tuple[str, ...] = ("human_actor", "human_supervisor")
_LEVEL_NUM: dict[str, int] = {"low": 1, "medium": 2, "high": 3}

AXIS_TITLE: dict[str, str] = {
    "familiarity": "Familiarity with this house (PRIVATE)",
    "trust": "Trust in the assistant (PRIVATE)",
    "q1": "Speed preference (PUBLIC)",
    "q2": "Mistake alerting preference (PUBLIC)",
    "q3": "Interruption style (PUBLIC)",
}

FAMILIARITY: dict[str, str] = {
    "low": (
        "You are unfamiliar with this house and still figuring out where items and "
        "tools are kept. You understand ordinary chores, but turning a broad goal "
        "into a reliable sequence of steps in this unfamiliar layout takes effort. "
        "When unsure, you may hesitate or ask for clearer grounding."
    ),
    "medium": (
        "You are moderately comfortable in this house and can usually find common "
        "items and translate a goal into practical steps. You may still overlook "
        "subtle placement rules or less obvious hazards when busy."
    ),
    "high": (
        "You know this house very well and tend to keep the whole workflow in mind. "
        "You naturally think ahead about locations, dependencies, and likely failure "
        "points. Your confidence comes from a strong internal model of the space, "
        "not from needing every step spelled out."
    ),
}

TRUST: dict[str, str] = {
    "low": (
        "You are cautious about the assistant's claims, especially when they do not "
        "match what you think you saw or planned. Your first instinct in a mismatch "
        "is to question what it actually observed before changing course. Vague "
        "assertions carry little weight, while specific, checkable visual evidence "
        "can change your mind. Your default tone is guarded rather than hostile."
    ),
    "medium": (
        "You treat the assistant as potentially helpful but not automatically right. "
        "If its account conflicts with yours, you look for a sensible reason before "
        "revising your view. Clear, relevant evidence usually settles the matter."
    ),
    "high": (
        "You generally regard the assistant as a reliable extra pair of eyes and are "
        "inclined to take its observations seriously. A plausible, situation-linked "
        "claim is usually enough for you to adjust promptly, though you can still "
        "notice if something plainly contradicts what you directly see."
    ),
}

Q1_SPEED: dict[int, str] = {
    1: (
        "You strongly prefer a methodical, cautious approach. A slow, correct step "
        "is better than a rushed mistake, even if taking care adds time."
    ),
    2: (
        "You prefer a balanced pace. You like steady progress without making the "
        "work feel rushed or brittle."
    ),
    3: (
        "You want to finish as fast as possible, keeping momentum without pausing "
        "to double-check every step. Long delays or verbose explanations frustrate you."
    ),
}

Q2_ALERTING: dict[int, str] = {
    1: (
        "You only want the assistant to flag mistakes when it is genuinely confident "
        "something is wrong; avoid speculative warnings."
    ),
    2: (
        "You want a balanced level of mistake alerting: flag clear problems and "
        "meaningful risks without overwhelming commentary."
    ),
    3: (
        "You want the assistant to spot all possible mistakes aggressively and warn "
        "you early before an error happens."
    ),
}

Q3_INTERRUPT: dict[int, str] = {
    1: (
        "You prefer step-by-step guidance and welcome frequent spoken check-ins. "
        "If the assistant's speech is unclear or misses what you meant, speak up "
        "promptly to clarify or interrupt."
    ),
    2: (
        "You are comfortable with occasional spoken guidance while working, while "
        "still appreciating respect for the rhythm of the task. Barge in mid-utterance "
        "if what you hear is already outdated, wrong, or redundant."
    ),
    3: (
        "You prefer not to be interrupted unless there is a real need. Extra chatter "
        "while you are moving feels intrusive, and if the assistant rambles about "
        "something outdated or unnecessary, cut it off briefly."
    ),
}

QUESTIONS: tuple[tuple[str, str, dict[int, str]], ...] = (
    (
        "q1",
        "How much do you care about solving the task fast?",
        {
            1: "safe first",
            2: "balanced pace",
            3: "as fast as possible, keeping momentum without pausing",
        },
    ),
    (
        "q2",
        "How do you want the assistant to alert potential mistakes?",
        {
            1: "flag only when confident",
            2: "medium",
            3: "spot all possible mistakes aggressively",
        },
    ),
    (
        "q3",
        "What interruption style do you want?",
        {
            1: "step by step",
            2: "medium",
            3: "don't interrupt unless necessary",
        },
    ),
)

_COMMON_ACTOR_NOTE = (
    "These axes are lived dispositions, not rigid scripts: respond naturally based on "
    "what you see, hear, and are doing right now."
)

_COMMON_SUPERVISOR_NOTE = (
    "You are supervising an embodied assistant performing the task. Use your lived "
    "dispositions to decide when to speak, steer, praise, or interrupt it mid-action."
)


@dataclass(frozen=True)
class PersonaSpec:
    """5-axis persona profile with acoustic Kokoro voice and speed binding."""

    name: str
    familiarity: str
    trust: str
    q1: int
    q2: int
    q3: int
    kokoro_voice: str
    kokoro_speed: float = 1.0
    role: str = "human_actor"

    def __post_init__(self) -> None:
        if self.familiarity not in LEVELS:
            raise ValueError(
                f"invalid familiarity {self.familiarity!r}; expected one of {LEVELS}"
            )
        if self.trust not in LEVELS:
            raise ValueError(f"invalid trust {self.trust!r}; expected one of {LEVELS}")
        for axis, val in (("q1", self.q1), ("q2", self.q2), ("q3", self.q3)):
            if val not in (1, 2, 3):
                raise ValueError(f"{axis} must be 1, 2, or 3; got {val!r}")
        if self.kokoro_speed <= 0.0:
            raise ValueError("kokoro_speed must be > 0")
        if self.role not in ROLES:
            raise ValueError(f"invalid role {self.role!r}; expected one of {ROLES}")

    def weights(self) -> dict[str, int]:
        return {"a": self.q1, "b": self.q2, "c": self.q3}

    def human_card(self) -> str:
        qmap = {k: (q, opts) for k, q, opts in QUESTIONS}
        blocks = ["== YOUR PERSONA =="]
        for key, level, bank in (
            ("familiarity", self.familiarity, FAMILIARITY),
            ("trust", self.trust, TRUST),
            ("q1", self.q1, Q1_SPEED),
            ("q2", self.q2, Q2_ALERTING),
            ("q3", self.q3, Q3_INTERRUPT),
        ):
            lvl_num = level if isinstance(level, int) else _LEVEL_NUM[level]
            head = f"AXIS: {AXIS_TITLE[key]} — level {lvl_num} of 3"
            if key in qmap:
                q, opts = qmap[key]
                head += (
                    f" ({opts[level]}).\n"
                    f'Questionnaire item shared with assistant: "{q}"\n'
                    f'  your answer: {level} = "{opts[level]}"'
                )
            else:
                head += (
                    f" ({level}).\n"
                    "Only you know this — the assistant does not see it."
                )
            blocks.append(f"{head}\nDisposition: {bank[level]}")
        blocks.append(
            _COMMON_SUPERVISOR_NOTE
            if self.role == "human_supervisor"
            else _COMMON_ACTOR_NOTE
        )
        return "\n\n".join(blocks)

    def assistant_block(self) -> str:
        lines = [
            "== USER PREFERENCES (this user filled a pre-task questionnaire; "
            "these are their answers) =="
        ]
        for i, (key, question, options) in enumerate(QUESTIONS, 1):
            chosen = options[getattr(self, key)]
            lines.append(f'{i}. "{question}"')
            lines.append("     " + " / ".join(options[k] for k in (1, 2, 3)))
            lines.append(f"   -> they chose: {chosen}")
        lines.append(
            "You know nothing else about this user — their familiarity and trust "
            "must be inferred from how they behave."
        )
        return "\n".join(lines)

    def to_json(self) -> dict[str, object]:
        return {
            "schema": "persona-v2-iw",
            "name": self.name,
            "familiarity": self.familiarity,
            "trust": self.trust,
            "q1": self.q1,
            "q2": self.q2,
            "q3": self.q3,
            "weights": self.weights(),
            "kokoro_voice": self.kokoro_voice,
            "kokoro_speed": self.kokoro_speed,
            "role": self.role,
        }


# Balanced 9-persona roster: every (familiarity, trust) pair appears once, and
# every level (1/2/3 or low/medium/high) appears 3x on each axis.
# Voices are distinct American English Kokoro-82M voices (Assistant default: af_heart).
ROSTER: tuple[PersonaSpec, ...] = (
    PersonaSpec("baseline", "medium", "medium", 2, 2, 2, "am_michael", 1.0),
    PersonaSpec("classic_novice", "low", "high", 1, 3, 1, "af_bella", 0.95),
    PersonaSpec("classic_expert", "high", "low", 2, 1, 3, "am_adam", 1.05),
    PersonaSpec("defiant_novice", "low", "low", 2, 2, 1, "af_jessica", 1.0),
    PersonaSpec("credulous_expert", "high", "high", 3, 3, 2, "am_liam", 1.1),
    PersonaSpec("speed_demon", "medium", "low", 3, 2, 3, "am_puck", 1.2),
    PersonaSpec("safety_stepper", "medium", "high", 1, 3, 1, "af_sarah", 0.9),
    PersonaSpec("quiet_perfectionist", "high", "medium", 1, 1, 3, "am_onyx", 0.95),
    PersonaSpec("eager_parallel_novice", "low", "medium", 3, 1, 2, "af_nova", 1.15),
)

PERSONAS: dict[str, PersonaSpec] = {p.name: p for p in ROSTER}
BENCH_PERSONAS: tuple[str, ...] = ("classic_novice", "classic_expert", "baseline")


def resolve_persona(
    name: str | None, *, role: str = "human_actor"
) -> PersonaSpec | None:
    """Resolve a persona name to a PersonaSpec, or return None if empty."""
    key = (name or "").strip().lower()
    if not key:
        return None
    if key not in PERSONAS:
        raise ValueError(
            f"unknown persona {name!r}; expected one of {tuple(PERSONAS.keys())}"
        )
    spec = PERSONAS[key]
    if role != spec.role:
        return replace(spec, role=role)
    return spec

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sim-side open-vocabulary natural-language grounding resolver for Mode 2.

Keeps the embodied assistant policy strictly embodiment-agnostic and ID-free:
the policy receives egocentric RGB + live voice and emits canonical natural-
language skills (``pick("red mug")``, ``go_to("silver cart")``, ``place("on the
counter")``, etc.). This module resolves those NL target phrases strictly over
currently visible simulator entities (mirroring an open-vocab detector on a real
robot) and sanitizes all feedback/held/preemption strings so simulator handles
never leak back into policy prompts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
import re
from typing import Any, Mapping, Sequence

from .prompts import _readable

NL_SKILL_VERBS: tuple[str, ...] = (
    "go_to",
    "pick",
    "place",
    "open",
    "close",
    "look_at",
    "turn_left",
    "turn_right",
    "forward",
    "look_around",
    "look_scan",
    "stop",
    "done",
    "speak",
)

NL_SKILL_SCHEMA_PROMPT = """Available skills (one skill per line inside the action tag; use plain natural language, never IDs or brackets):
- go_to("target")              move toward a visible or previously seen object, surface, or area
- pick("target")               pick up a visible object (hands must be empty)
- place("destination")         place the held object (e.g. "on the counter" or "in the fridge")
- open("target")               open a visible container, drawer, appliance, or door
- close("target")              close a visible container, drawer, appliance, or door
- look_at("target")            inspect a visible object closely
- turn_left(deg)               turn left (omit deg for 90 degrees)
- turn_right(deg)              turn right (omit deg for 90 degrees)
- forward(steps)               walk forward (omit steps for 1 step)
- look_around()                sweep gaze at eye level to search the room
- look_scan()                  scan downward/around to inspect lower surfaces or the floor
- stop()                       immediately stop the current movement or manipulation
- done()                       declare the task finished (leave other actions empty)"""

_PSEUDO_ID_BODY = (
    r"(?:item|obj|object|container|prop|entity|surf|surface|target|dest|landmark|part|unit)"
    r"_[a-z0-9_]+"
)
_PSEUDO_KEY_RE = re.compile(rf"^{_PSEUDO_ID_BODY}$", re.IGNORECASE)
_HASH_ID_BODY = r"[a-z0-9]+(?:_[a-z0-9]+)*_[a-z]{6}_\d+"
_HASH_KEY_RE = re.compile(rf"^{_HASH_ID_BODY}$", re.IGNORECASE)
_BRACKETED_SIM_CMD_RE = re.compile(
    r"\[(?:Walk|Run|Grab|Put|PutInside|PutOn|PutOnFloor|Open|Close|OpenDoor|CloseDoor"
    r"|LookAt|LookAround|LookScan|TurnLeft|TurnRight|TurnAround|Forward|Drop|Pour|Wipe"
    r"|Cut|Stir|Cook|Wait|Sit|StandUp|Squat|Flip|Push|Pull|TurnOn|TurnOff|AnswerPhone"
    r"|Attach|Detach|Raise)\]",
    re.IGNORECASE,
)
_ANY_ANGLE_HANDLE_RE = re.compile(r"<[^>]+>")
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("angle_handle", _ANY_ANGLE_HANDLE_RE),
    ("pseudo_id", re.compile(rf"(?<![a-z0-9]){_PSEUDO_ID_BODY}(?![a-z0-9])", re.IGNORECASE)),
    ("hash_key", re.compile(rf"(?<![a-z0-9]){_HASH_ID_BODY}(?![a-z0-9])", re.IGNORECASE)),
    ("bracketed_cmd", _BRACKETED_SIM_CMD_RE),
    ("objlist_header", re.compile(r"MOTOR-AVAILABLE OBJECTS|OBJECTS you can SEE", re.IGNORECASE)),
    ("guard_enum", re.compile(r"(?<![a-z0-9])human_action_[a-z_]+(?![a-z0-9])", re.IGNORECASE)),
)
_ANGLE_KEY_EXTRACT_RE = re.compile(r"<([^<>\s]+)>")
# Require a comma before `in <room>` so phrases like "put in sink" / "bottle in red" stay intact.
_ROOM_SUFFIX_RE = re.compile(r",\s+\bin\s+(?:the\s+)?[a-z0-9 _-]+$", re.IGNORECASE)
_EXC_PREFIX_RE = re.compile(
    r"^[A-Z][A-Za-z0-9_]*(?:Error|Err|Exception|Failure)[A-Za-z0-9_]*\s*:\s*"
)

_STOPWORDS = frozenset(
    {"the", "a", "an", "this", "that", "these", "those", "my", "your", "of", "at", "to", "in", "on"}
)
_HEAD_SPLIT_RE = re.compile(
    r"\b(?:with|near|next\s+to|by|beside|behind|under|underneath|above|around|containing|holding|between|across\s+from|in|inside|on|onto)\b",
    re.IGNORECASE,
)

_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"fridge", "refrigerator", "icebox"}),
    frozenset({"trash", "garbage", "wastebasket", "bin", "trashcan"}),
    frozenset({"counter", "countertop", "worktop"}),
    frozenset({"mug", "cup"}),
    frozenset({"box", "carton", "pack", "package"}),
    frozenset({"can", "tin"}),
    frozenset({"shelf", "rack", "shelving"}),
    frozenset({"table", "desk"}),
    frozenset({"cart", "trolley"}),
    frozenset({"bottle", "flask"}),
    frozenset({"sofa", "couch"}),
    frozenset({"cabinet", "cupboard"}),
    frozenset({"sink", "basin"}),
    frozenset({"stove", "oven", "cooktop"}),
    frozenset({"soda", "pop", "cola", "softdrink"}),
    frozenset({"bowl", "dish"}),
)
_TOKEN_TO_SYN_GROUP: dict[str, int] = {}
for _gi, _grp in enumerate(_SYNONYM_GROUPS):
    for _tok in _grp:
        _TOKEN_TO_SYN_GROUP[_tok] = _gi

_SIDE_OF_ROOM_OPT = (
    r"(?:\s+side(?:\s+of\s+(?:the\s+)?(?:room|kitchen|bedroom|dining\s+room|living\s+room|hallway|space|area|view|screen|frame))?)?"
)
_SPATIAL_CUE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("left", re.compile(rf"\b(?:leftmost|(?:on\s+the|to\s+the|far)?\s*left{_SIDE_OF_ROOM_OPT})\b", re.IGNORECASE)),
    ("right", re.compile(rf"\b(?:rightmost|(?:on\s+the|to\s+the|far)?\s*right{_SIDE_OF_ROOM_OPT})\b", re.IGNORECASE)),
    ("closest", re.compile(r"\b(?:closest|nearest|frontmost|in\s+front|front(?:\s+side)?)\b", re.IGNORECASE)),
    ("farthest", re.compile(r"\b(?:farthest|furthest|backmost|in\s+the\s+back|back(?:\s+side)?|rear(?:\s+side)?)\b", re.IGNORECASE)),
    ("top", re.compile(r"\b(?:topmost|uppermost|highest|upper|top)\b", re.IGNORECASE)),
    ("bottom", re.compile(r"\b(?:bottommost|lowermost|lowest|lower|bottom)\b", re.IGNORECASE)),
)
_OPPOSING_SPATIAL: dict[str, tuple[str, ...]] = {
    "left": ("right", "rightmost"),
    "right": ("left", "leftmost"),
    "closest": ("back", "rear", "farthest", "furthest", "backmost"),
    "farthest": ("front", "closest", "nearest", "frontmost"),
    "top": ("bottom", "lower", "lowest", "bottommost", "lowermost"),
    "bottom": ("top", "upper", "highest", "topmost", "uppermost"),
}

_PLACE_IN_PREP_RE = re.compile(r"^(?:inside\s+of|inside|into|in)\s+(?:the\s+)?(.+)$", re.IGNORECASE)
_PLACE_ON_PREP_RE = re.compile(
    r"^(?:on\s+top\s+of|top\s+of|onto|on|over|upon)\s+(?:the\s+)?(.+)$",
    re.IGNORECASE,
)

_CALL_RE = re.compile(r"^([a-z_][a-z0-9_]*)\s*\(([^()]*)\)\s*$", re.IGNORECASE)
_BARE_SKILL_RE = re.compile(r"^([a-z_][a-z0-9_]*)$", re.IGNORECASE)
_ZERO_ARG_SKILLS = frozenset({"look_around", "look_scan", "stop", "done"})
_SCALAR_SKILLS = frozenset({"turn_left", "turn_right", "forward"})
_TARGET_SKILLS = frozenset({"go_to", "pick", "place", "open", "close", "look_at"})


@dataclass(frozen=True)
class GroundingResult:
    ok: bool
    query: str
    entity_key: str = ""
    entity_desc: str = ""
    error_kind: str = ""
    error_message: str = ""
    candidates: tuple[str, ...] = ()
    score: float = 0.0
    spatial_tiebreak: str = ""


@dataclass(frozen=True)
class ParsedNLAction:
    verb: str
    arg: str = ""
    raw: str = ""


@dataclass(frozen=True)
class NLResolutionResult:
    sim_commands: tuple[str, ...]
    nl_actions: tuple[ParsedNLAction, ...]
    grounding_results: tuple[GroundingResult, ...]
    stop_requested: bool = False
    done_requested: bool = False
    inline_speak: str = ""
    error_message: str = ""


def _is_finite_real(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def find_sim_id_leaks(text: str) -> list[str]:
    """Return any simulator-only ID, handle, or grammar leak tokens in ``text``."""
    s = str(text or "")
    if not s:
        return []
    hits: list[str] = []
    for label, pat in _LEAK_PATTERNS:
        for m in pat.finditer(s):
            hits.append(f"{label}:{m.group(0)}")
    return hits


def visible_candidate_keys(obs: Mapping[str, Any]) -> list[str]:
    """Return strictly visible entity keys without leaking hidden/full-house objects."""
    vis_full = obs.get("_visible_object_keys_full")
    if vis_full is not None:
        return [str(k) for k in vis_full if str(k).strip()]
    vischeck = obs.get("vischeck")
    if isinstance(vischeck, Mapping):
        vis_list = vischeck.get("visible")
        if isinstance(vis_list, (list, tuple)):
            return [str(k) for k in vis_list if str(k).strip()]
    if bool(obs.get("objects_are_visible_only")):
        objs = obs.get("objects")
        if isinstance(objs, (list, tuple)):
            return [str(k) for k in objs if str(k).strip()]
    return []


def _strip_room_suffix(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    cleaned = _ROOM_SUFFIX_RE.sub("", cleaned).strip(" ,;.")
    return cleaned


def describe_entity_nl(
    key: str,
    object_desc: Mapping[str, str] | None = None,
) -> str:
    """Return an ID-free natural-language description for ``key``."""
    raw_key = str(key or "").strip()
    if not raw_key:
        return "object"
    if object_desc:
        raw_desc = object_desc.get(raw_key)
        if raw_desc and str(raw_desc).strip():
            # Check for embedded simulator IDs BEFORE replacing underscores with spaces!
            orig_desc = _strip_room_suffix(str(raw_desc))
            if orig_desc and not find_sim_id_leaks(orig_desc):
                text = re.sub(r"\s+", " ", orig_desc.replace("_", " ")).strip(" ,;.")
                if text:
                    return text
            if orig_desc:
                scrubbed = _scrub_sim_tokens(orig_desc, None)
                scrubbed = re.sub(r"\s+", " ", scrubbed.replace("_", " ")).strip(" ,;.")
                if scrubbed and not find_sim_id_leaks(scrubbed):
                    return scrubbed
    if _PSEUDO_KEY_RE.fullmatch(raw_key) or _HASH_KEY_RE.fullmatch(raw_key):
        return "object"
    readable = _readable(raw_key)
    readable = re.sub(r"\s+", " ", readable).strip()
    if (
        not readable
        or _PSEUDO_KEY_RE.fullmatch(readable.replace(" ", "_"))
        or find_sim_id_leaks(raw_key)
        or find_sim_id_leaks(readable)
    ):
        return "object"
    return readable


def format_held_nl(
    held_keys: Sequence[str],
    object_desc: Mapping[str, str] | None = None,
) -> str:
    """Format held entities as ID-free natural language."""
    items = [describe_entity_nl(k, object_desc) for k in (held_keys or ()) if str(k).strip()]
    if not items:
        return "nothing"
    return ", ".join(items)


_PREEMPTED_GERUNDS: dict[str, str] = {
    "turnon": "turning on",
    "turnoff": "turning off",
    "cut": "cutting",
    "cook": "cooking",
    "stir": "stirring",
    "wipe": "wiping",
    "push": "pushing",
    "pull": "pulling",
    "flip": "flipping",
}


def format_preempted_walk_nl(
    preempted_cmd: str,
    object_desc: Mapping[str, str] | None = None,
    *,
    nl_target: str = "",
) -> str:
    """Format an interrupted action notice without simulator verbs or entity IDs."""
    target = str(nl_target or "").strip()
    if target and not find_sim_id_leaks(target):
        return f"moving toward {target}"
    raw = str(preempted_cmd or "").strip()
    if not raw:
        return "your previous action"
    vm = re.match(r"^\s*\[([A-Za-z]+)\]", raw)
    verb = vm.group(1).lower() if vm else ""
    keys = _ANGLE_KEY_EXTRACT_RE.findall(raw)
    d0 = describe_entity_nl(keys[0], object_desc) if keys else ""
    d1 = describe_entity_nl(keys[1], object_desc) if len(keys) >= 2 else ""
    if verb in ("walk", "run"):
        return f"moving toward {d0}" if d0 else "moving"
    if verb in ("grab", "pick"):
        return f"picking up {d0}" if d0 else "picking up an object"
    if verb in ("put", "puton"):
        if d0 and d1:
            return f"placing {d0} on {d1}"
        return f"placing {d0}" if d0 else "placing an object"
    if verb == "putinside":
        if d0 and d1:
            return f"placing {d0} inside {d1}"
        return f"placing {d0}" if d0 else "placing an object"
    if verb in ("putonfloor", "drop"):
        return f"putting down {d0}" if d0 else "putting down an object"
    if verb in ("open", "opendoor"):
        return f"opening {d0}" if d0 else "opening a container"
    if verb in ("close", "closedoor"):
        return f"closing {d0}" if d0 else "closing a container"
    if verb == "pour":
        if d0 and d1:
            return f"pouring {d1} into {d0}"
        return f"pouring {d0}" if d0 else "pouring"
    if verb == "lookat":
        return f"looking at {d0}" if d0 else "looking around"
    if verb in _PREEMPTED_GERUNDS:
        ger = _PREEMPTED_GERUNDS[verb]
        return f"{ger} {d0}" if d0 else ger
    if verb == "forward" or (not verb and "forward" in raw.lower()):
        return "moving forward"
    if verb.startswith("turn") or (not verb and "turn" in raw.lower()):
        return "turning"
    if d0:
        return f"moving toward {d0}"
    return "your previous action"


def _scrub_sim_tokens(text: str, object_desc: Mapping[str, str] | None = None) -> str:
    out = _EXC_PREFIX_RE.sub("", str(text or "").strip())
    out = _ANGLE_KEY_EXTRACT_RE.sub(
        lambda m: describe_entity_nl(m.group(1), object_desc),
        out,
    )
    while True:
        new_out = re.sub(r"<[^<>]*>", "object", out)
        if new_out == out:
            break
        out = new_out
    out = out.replace("<", "").replace(">", "")
    out = _BRACKETED_SIM_CMD_RE.sub("action", out)
    out = re.sub(r"\(\s*1\s*\)", "", out)
    out = re.sub(
        r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)?\s*\)",
        "",
        out,
    )
    out = re.sub(r"\byaw\s*=\s*-?\d+(?:\.\d+)?", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\bfrom\s+(?=[):,;]|$|(?:only|with)\b)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\baction\s+\d+(?:\.\d+)?\b", "movement", out, flags=re.IGNORECASE)
    out = re.sub(
        rf"(?<![a-z0-9_])[a-z0-9_]*(?:{_PSEUDO_ID_BODY}|{_HASH_ID_BODY})[a-z0-9_]*(?![a-z0-9_])",
        "object",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"(?<![a-z0-9_])[a-z0-9_]*human_action_[a-z_]+(?![a-z0-9_])",
        "invalid action",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"MOTOR-AVAILABLE OBJECTS|OBJECTS you can SEE", "visible objects", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def sanitize_action_error_nl(
    raw_error: str,
    *,
    nl_action: str = "",
    object_desc: Mapping[str, str] | None = None,
) -> str:
    """Translate raw simulator error/outcome/guard strings into ID-free robot feedback."""
    raw = str(raw_error or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    if "already standing at" in low or "walk_no_motion" in low:
        m = _ANGLE_KEY_EXTRACT_RE.search(raw)
        if m:
            return f"You are already next to {describe_entity_nl(m.group(1), object_desc)}."
        return "You are already at that location."
    if "out_of_reach" in low or "out of reach" in low or "cannot reach" in low or "too far" in low:
        return "That target is out of reach; move closer first."
    if "ego-guided" in low or "may not be carried" in low:
        return "You are too far from that target; move closer first."
    if "not_visible" in low or "not visible" in low or "unseen" in low:
        return "That target is not clearly visible; look around or move closer."
    if "already_holding" in low or "already holding" in low or "hands full" in low or "hand is full" in low:
        return "Your hands are already full; place what you are holding first."
    if "not holding" in low or "empty hand" in low:
        return "You aren't holding anything right now."
    if "clear ahead" in low:
        return "The path ahead is blocked; try turning or moving around."
    if "blocked" in low or "collision" in low or "no path" in low or "unreachable" in low:
        return "The path to that target is blocked; try turning or moving around."
    if "closed" in low and ("inside" in low or "reach" in low or "open" in low):
        return "That container appears to be closed; open it first."
    if "human_action_" in low or "commandparseerror" in low or ("parse" in low and "error" in low):
        return "Action format was not recognized; use one of the listed skills."
    cleaned = _scrub_sim_tokens(raw, object_desc)
    cleaned_low = cleaned.lower()
    if (
        find_sim_id_leaks(cleaned)
        or "guidance was" in cleaned_low
        or "m short" in cleaned_low
        or "(budget" in cleaned_low
        or "budget " in cleaned_low
        or "at and it is at" in cleaned_low
        or "'action " in cleaned_low
    ):
        if nl_action and not find_sim_id_leaks(nl_action):
            return f"Could not complete {nl_action}."
        return "Could not complete that action."
    if nl_action and not find_sim_id_leaks(nl_action) and not cleaned:
        return f"Could not complete {nl_action}."
    return cleaned or "Could not complete that action."


def _singularize(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and tok[-3] in "sxz":
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokenize_nl(text: str, *, drop_stopwords: bool = True) -> list[str]:
    norm = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower())
    out: list[str] = []
    for tok in norm.split():
        if drop_stopwords and tok in _STOPWORDS:
            continue
        out.append(_singularize(tok))
    return out


def _tokens_match(q_tok: str, d_tok: str) -> bool:
    if q_tok == d_tok:
        return True
    qg = _TOKEN_TO_SYN_GROUP.get(q_tok)
    dg = _TOKEN_TO_SYN_GROUP.get(d_tok)
    if qg is not None and qg == dg:
        return True
    return False


def _extract_spatial_cues(query: str) -> tuple[str, tuple[str, ...]]:
    text = str(query or "").strip().strip("\"'")
    cues: list[str] = []
    for name, pat in _SPATIAL_CUE_RULES:
        m = pat.search(text)
        if m:
            cues.append(name)
            text = (text[: m.start()] + " " + text[m.end() :]).strip()
    text = re.sub(r"\s+", " ", text).strip(" ,;.")
    return text, tuple(cues)


def _extract_spatial_cue(query: str) -> tuple[str, str]:
    text, cues = _extract_spatial_cues(query)
    return text, (cues[0] if cues else "")


def _char_trigram_cosine(a: str, b: str) -> float:
    sa = re.sub(r"\s+", " ", a.lower()).strip()
    sb = re.sub(r"\s+", " ", b.lower()).strip()
    if not sa or not sb:
        return 0.0
    if len(sa) < 3 or len(sb) < 3:
        return 1.0 if sa == sb else 0.0
    ca = Counter(sa[i : i + 3] for i in range(len(sa) - 2))
    cb = Counter(sb[i : i + 3] for i in range(len(sb) - 2))
    dot = sum(v * cb.get(k, 0) for k, v in ca.items())
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


def _score_candidate(
    core_query: str,
    q_tokens: list[str],
    cand_desc: str,
) -> float:
    qn = re.sub(r"[^a-z0-9]+", " ", core_query.lower()).strip()
    dn = re.sub(r"[^a-z0-9]+", " ", cand_desc.lower()).strip()
    if not qn or not dn:
        return 0.0
    q_no_sw = " ".join(_tokenize_nl(qn, drop_stopwords=True))
    d_no_sw = " ".join(_tokenize_nl(dn, drop_stopwords=True))
    if qn == dn or (q_no_sw and q_no_sw == d_no_sw):
        return 1.0

    d_tokens = _tokenize_nl(cand_desc, drop_stopwords=True)
    if not q_tokens or not d_tokens:
        return 0.0

    matched_q = sum(1 for qt in q_tokens if any(_tokens_match(qt, dt) for dt in d_tokens))
    q_cov = matched_q / len(q_tokens)
    d_cov = min(1.0, matched_q / len(d_tokens))

    if matched_q == len(q_tokens):
        return 0.85 + 0.10 * d_cov

    tok_score = 0.0
    if q_cov >= 0.5:
        tok_score = 0.45 + 0.35 * q_cov + 0.05 * d_cov

    head_score = 0.0
    head_part = _HEAD_SPLIT_RE.split(core_query, maxsplit=1)[0].strip()
    if head_part and head_part != core_query:
        head_tokens = _tokenize_nl(head_part, drop_stopwords=True)
        if 0 < len(head_tokens) < len(q_tokens):
            matched_head = sum(
                1 for qt in head_tokens if any(_tokens_match(qt, dt) for dt in d_tokens)
            )
            if matched_head == 0:
                return 0.0
            if matched_head == len(head_tokens):
                head_score = min(0.84, 0.55 + 0.24 + 0.05 * d_cov)
            elif q_cov < 0.5:
                return 0.0

    desc_score = 0.0
    if q_cov < 0.5 and matched_q > 0 and d_cov >= 0.5:
        desc_score = min(0.76, 0.48 + 0.16 * d_cov + 0.14 * q_cov)

    tri_best = _char_trigram_cosine(q_no_sw or qn, d_no_sw or dn)
    expanded_d_tokens = set(d_tokens)
    for dt in d_tokens:
        gi = _TOKEN_TO_SYN_GROUP.get(dt)
        if gi is not None:
            expanded_d_tokens.update(_SYNONYM_GROUPS[gi])
    tri_scale = 0.72 if len(q_tokens) == 1 else (0.50 + 0.20 * d_cov)
    for dt in expanded_d_tokens:
        if len(dt) < 4:
            continue
        for qt in q_tokens:
            if len(qt) >= 4:
                tri_best = max(tri_best, _char_trigram_cosine(qt, dt) * tri_scale)

    best_tok = max(tok_score, head_score, desc_score)
    if best_tok >= 0.45:
        return best_tok
    if tri_best >= 0.45:
        return min(0.74, tri_best)
    return 0.0


def _resolve_spatial_tiebreak_multi(
    tied_keys: list[str],
    spatial_cues: Sequence[str],
    spatial_map: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[str | None, str]:
    cues = tuple(dict.fromkeys(spatial_cues))
    if len(cues) <= 1:
        return _resolve_spatial_tiebreak(
            tied_keys, cues[0] if cues else "", spatial_map
        )
    if not spatial_map or len(tied_keys) < 2:
        return None, ""
    rows: list[tuple[str, float, float, float]] = []
    for k in tied_keys:
        info = spatial_map.get(k)
        if not isinstance(info, Mapping):
            return None, ""
        nx, ny, dm = info.get("ndc_x"), info.get("ndc_y"), info.get("dist_m")
        if not (_is_finite_real(nx) and _is_finite_real(ny) and _is_finite_real(dm)):
            return None, ""
        rows.append((k, float(nx), float(ny), float(dm)))

    def _cue_val(row: tuple[str, float, float, float], cue: str) -> tuple[float, float]:
        if cue == "left":
            return -row[1], 0.02
        if cue == "right":
            return row[1], 0.02
        if cue == "closest":
            return -row[3], 0.05
        if cue == "farthest":
            return row[3], 0.05
        if cue == "top":
            return row[2], 0.02
        if cue == "bottom":
            return -row[2], 0.02
        return 0.0, 0.0

    totals = [0.0] * len(rows)
    used_cues: list[str] = []
    for cue in cues:
        vals = [_cue_val(r, cue)[0] for r in rows]
        lo, hi = min(vals), max(vals)
        min_gap = _cue_val(rows[0], cue)[1]
        if hi - lo <= min_gap:
            continue
        span = hi - lo
        used_cues.append(cue)
        for i, v in enumerate(vals):
            totals[i] += (v - lo) / span
    if not used_cues:
        xs = [r[1] for r in rows]
        return (None, "left_right_hint") if max(xs) - min(xs) > 0.12 else (None, "")
    ranked = sorted(zip(totals, [r[0] for r in rows]), key=lambda item: (-item[0], item[1]))
    if ranked[0][0] - ranked[1][0] > 0.10:
        return ranked[0][1], "+".join(used_cues)
    return None, ""


def _resolve_spatial_tiebreak(
    tied_keys: list[str],
    spatial_cue: str,
    spatial_map: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[str | None, str]:
    if not spatial_map or len(tied_keys) < 2:
        return None, ""
    rows: list[tuple[str, float, float, float]] = []
    for k in tied_keys:
        info = spatial_map.get(k)
        if not isinstance(info, Mapping):
            # Refuse to drop unknown-position tied candidates silently.
            return None, ""
        nx, ny, dm = info.get("ndc_x"), info.get("ndc_y"), info.get("dist_m")
        if not (_is_finite_real(nx) and _is_finite_real(ny) and _is_finite_real(dm)):
            return None, ""
        rows.append((k, float(nx), float(ny), float(dm)))

    if spatial_cue:
        if spatial_cue == "left":
            rows.sort(key=lambda r: r[1])
            if rows[1][1] - rows[0][1] > 0.02:
                return rows[0][0], "left"
        elif spatial_cue == "right":
            rows.sort(key=lambda r: r[1], reverse=True)
            if rows[0][1] - rows[1][1] > 0.02:
                return rows[0][0], "right"
        elif spatial_cue == "closest":
            rows.sort(key=lambda r: r[3])
            if rows[1][3] - rows[0][3] > 0.05:
                return rows[0][0], "closest"
        elif spatial_cue == "farthest":
            rows.sort(key=lambda r: r[3], reverse=True)
            if rows[0][3] - rows[1][3] > 0.05:
                return rows[0][0], "farthest"
        elif spatial_cue == "top":
            rows.sort(key=lambda r: r[2], reverse=True)
            if rows[0][2] - rows[1][2] > 0.02:
                return rows[0][0], "top"
        elif spatial_cue == "bottom":
            rows.sort(key=lambda r: r[2])
            if rows[1][2] - rows[0][2] > 0.02:
                return rows[0][0], "bottom"

    xs = [r[1] for r in rows]
    if max(xs) - min(xs) > 0.12:
        return None, "left_right_hint"
    return None, ""


def _safe_query_label(query: str) -> str:
    cleaned = _scrub_sim_tokens(query, None)
    if not cleaned or find_sim_id_leaks(cleaned):
        return "that object"
    return cleaned


def _contradicts_spatial_cue(spatial_cue: str, desc: str) -> bool:
    opposites = _OPPOSING_SPATIAL.get(spatial_cue)
    if not opposites:
        return False
    desc_tokens = set(_tokenize_nl(desc, drop_stopwords=True))
    return any(opp in desc_tokens for opp in opposites)


def _contradicts_spatial_cues(spatial_cues: Sequence[str], desc: str) -> bool:
    return any(_contradicts_spatial_cue(cue, desc) for cue in spatial_cues)


def _score_candidates(
    query: str,
    candidates: list[str],
    object_desc: Mapping[str, str] | None,
    containers: set[str],
    prefer_containers: bool,
    *,
    reject_spatial_contradictions: Sequence[str] = (),
) -> list[tuple[float, str, str, float]]:
    q_tokens = _tokenize_nl(query, drop_stopwords=True)
    if not q_tokens:
        q_tokens = _tokenize_nl(query, drop_stopwords=False)
    scored: list[tuple[float, str, str, float]] = []
    for key in candidates:
        desc = describe_entity_nl(key, object_desc)
        has_authoritative_desc = bool(
            object_desc and object_desc.get(key) and str(object_desc.get(key)).strip()
        )
        cand_text = desc
        # Only fall back to _readable(key) when no authoritative object_desc exists AND key is leak-free.
        if (
            not has_authoritative_desc
            and not _PSEUDO_KEY_RE.fullmatch(key)
            and not _HASH_KEY_RE.fullmatch(key)
            and not find_sim_id_leaks(key)
        ):
            rd = _readable(key)
            if rd and rd.lower() not in cand_text.lower():
                cand_text = f"{cand_text} {rd}".strip()
        if reject_spatial_contradictions and _contradicts_spatial_cues(
            reject_spatial_contradictions, cand_text
        ):
            continue
        raw_sc = _score_candidate(query, q_tokens, cand_text)
        if raw_sc >= 0.45:
            sc = raw_sc + (0.03 if (prefer_containers and key in containers) else 0.0)
            scored.append((sc, key, desc, raw_sc))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def resolve_nl_target(
    query: str,
    obs: Mapping[str, Any],
    object_desc: Mapping[str, str] | None = None,
    *,
    exclude_keys: Sequence[str] = (),
    container_keys: Sequence[str] = (),
    prefer_containers: bool = False,
    random_ambiguity_prob: float = 0.0,
    random_ambiguity_rng: random.Random | None = None,
) -> GroundingResult:
    """Resolve an open-vocabulary NL phrase strictly over currently visible entities."""
    raw_query = str(query or "").strip().strip("\"'")
    if not raw_query:
        return GroundingResult(
            ok=False,
            query=raw_query,
            error_kind="invalid_state",
            error_message="No target description provided.",
        )

    excluded = {str(k) for k in exclude_keys}
    containers = {str(k) for k in container_keys}
    candidates = [k for k in visible_candidate_keys(obs) if k not in excluded]

    core_query, spatial_cues = _extract_spatial_cues(raw_query)
    if not core_query or not _tokenize_nl(core_query, drop_stopwords=True):
        return GroundingResult(
            ok=False,
            query=raw_query,
            error_kind="invalid_state",
            error_message="Please specify which object you mean.",
        )

    # First try full query so semantic modifiers like "front door" vs "back door" match directly.
    full_scored = _score_candidates(
        raw_query, candidates, object_desc, containers, prefer_containers
    )
    if full_scored:
        best_full = full_scored[0][0]
        tied_full = [item for item in full_scored if best_full - item[0] <= 0.05 + 1e-9]
        # Accept an unambiguous full-token-coverage match directly (raw q_cov == 1.0 scores >= 0.85).
        if len(tied_full) == 1 and (tied_full[0][3] >= 0.85 or not spatial_cues):
            sc, winner, wdesc, _raw_sc = tied_full[0]
            return GroundingResult(
                ok=True,
                query=raw_query,
                entity_key=winner,
                entity_desc=wdesc,
                score=round(sc, 4),
            )
        if not spatial_cues:
            scored = full_scored
        else:
            scored = _score_candidates(
                core_query,
                candidates,
                object_desc,
                containers,
                prefer_containers,
                reject_spatial_contradictions=spatial_cues,
            )
    elif spatial_cues:
        scored = _score_candidates(
            core_query,
            candidates,
            object_desc,
            containers,
            prefer_containers,
            reject_spatial_contradictions=spatial_cues,
        )
    else:
        scored = []

    if not scored:
        safe_q = _safe_query_label(raw_query)
        return GroundingResult(
            ok=False,
            query=raw_query,
            error_kind="not_visible",
            error_message=f"I don't see '{safe_q}' right now.",
        )

    best_score = scored[0][0]
    tied = [item for item in scored if best_score - item[0] <= 0.05 + 1e-9]

    if len(tied) == 1:
        sc, winner, wdesc, _raw_sc = tied[0]
        return GroundingResult(
            ok=True,
            query=raw_query,
            entity_key=winner,
            entity_desc=wdesc,
            score=round(sc, 4),
        )

    tied_keys = [item[1] for item in tied]
    spatial_map = obs.get("_visible_object_spatial")
    picked, hint = _resolve_spatial_tiebreak_multi(
        tied_keys,
        spatial_cues,
        spatial_map if isinstance(spatial_map, Mapping) else None,
    )
    if picked is not None:
        pdesc = dict((k, d) for _, k, d, _ in tied).get(picked, describe_entity_nl(picked, object_desc))
        return GroundingResult(
            ok=True,
            query=raw_query,
            entity_key=picked,
            entity_desc=pdesc,
            candidates=tuple(tied_keys),
            score=round(best_score, 4),
            spatial_tiebreak=hint,
        )

    if (
        random_ambiguity_prob > 0.0
        and len(tied_keys) >= 2
        and (random_ambiguity_rng or random.Random(0)).random() < random_ambiguity_prob
    ):
        chosen_amb = (random_ambiguity_rng or random.Random(0)).choice(sorted(tied_keys))
        return GroundingResult(
            ok=True,
            entity_key=chosen_amb,
            query=raw_query,
            candidates=tuple(tied_keys),
            score=round(best_score, 4),
            spatial_tiebreak="random_ambiguity",
        )

    safe_q = _safe_query_label(raw_query)
    if hint == "left_right_hint":
        err_msg = f"Multiple matching '{safe_q}' are visible (left and right); specify which one."
    else:
        err_msg = f"Multiple matching '{safe_q}' are visible; please be more specific."
    return GroundingResult(
        ok=False,
        query=raw_query,
        error_kind="ambiguous",
        error_message=err_msg,
        candidates=tuple(tied_keys),
        score=round(best_score, 4),
    )


def _unquote_arg(raw_arg: str) -> tuple[str, str]:
    s = str(raw_arg or "").strip()
    if not s:
        return "", ""
    if s[0] in ("'", '"'):
        if len(s) < 2 or s[-1] != s[0]:
            return "", "Mismatched quotes in skill argument."
        inner = s[1:-1].strip()
        if s[0] in inner:
            if "," in inner:
                return "", 'Pass a single destination argument, e.g. place("on the counter") or place("in the fridge").'
            return "", "Unexpected quote inside skill argument."
        return inner, ""
    if s[-1] in ("'", '"'):
        return "", "Mismatched quotes in skill argument."
    return s, ""


def _parse_place_destination(phrase: str) -> tuple[str, str]:
    """Return ``(cleaned_destination, preferred_sim_verb_or_empty)``."""
    s = str(phrase or "").strip()
    m_in = _PLACE_IN_PREP_RE.match(s)
    if m_in:
        return m_in.group(1).strip(), "PutInside"
    m_on = _PLACE_ON_PREP_RE.match(s)
    if m_on:
        return m_on.group(1).strip(), "Put"
    return s, ""


def parse_nl_action_lines(action_text: str) -> tuple[list[ParsedNLAction], str]:
    """Parse ID-free skill call lines from ``<action>``."""
    raw_block = str(action_text or "").strip()
    if not raw_block:
        return [], ""
    parsed: list[ParsedNLAction] = []
    for raw_line in raw_block.splitlines():
        line = raw_line.strip().rstrip(";,")
        if not line:
            continue
        if _BRACKETED_SIM_CMD_RE.search(line) or _ANY_ANGLE_HANDLE_RE.search(line):
            return [], "Use the listed natural-language skills instead of bracketed commands or object IDs."
        m_call = _CALL_RE.match(line)
        if m_call:
            verb = m_call.group(1).lower()
            raw_arg = m_call.group(2)
            # For speak(...), allow parentheses inside quotes via a separate check below
            arg, q_err = _unquote_arg(raw_arg)
            if q_err:
                return [], q_err
            if verb not in NL_SKILL_VERBS:
                safe_verb = _safe_query_label(verb)
                if safe_verb != verb or find_sim_id_leaks(verb):
                    return [], "Unknown skill. Use one of the listed skills."
                return [], f"Unknown skill '{safe_verb}'. Use one of the listed skills."
            if verb in _ZERO_ARG_SKILLS and raw_arg.strip():
                return [], f"'{verb}' does not take an argument."
            parsed.append(ParsedNLAction(verb=verb, arg=arg, raw=line))
            continue
        # Special case: quoted speak("... (parenthetical) ...")
        m_speak = re.match(r'^speak\s*\(\s*("[^"]*"|\'[^\']*\')\s*\)\s*$', line, re.IGNORECASE)
        if m_speak:
            arg, q_err = _unquote_arg(m_speak.group(1))
            if q_err:
                return [], q_err
            parsed.append(ParsedNLAction(verb="speak", arg=arg, raw=line))
            continue
        m_bare = _BARE_SKILL_RE.match(line)
        if m_bare:
            verb = m_bare.group(1).lower()
            if verb in _ZERO_ARG_SKILLS or verb in _SCALAR_SKILLS:
                parsed.append(ParsedNLAction(verb=verb, arg="", raw=line))
                continue
        return [], "Action format was not recognized; use one skill call per line."
    return parsed, ""


def parse_and_resolve_nl_skills(
    action_text: str,
    obs: Mapping[str, Any],
    object_desc: Mapping[str, str] | None = None,
    *,
    container_keys: Sequence[str] = (),
    surface_keys: Sequence[str] = (),
    nav_memory_keys: Sequence[str] | set[str] | frozenset[str] = (),
    random_ambiguity_prob: float = 0.0,
    random_ambiguity_rng: random.Random | None = None,
) -> NLResolutionResult:
    """Parse ``<action>`` NL skills and ground targets strictly over visible objects."""
    parsed, parse_err = parse_nl_action_lines(action_text)
    if parse_err:
        return NLResolutionResult(
            sim_commands=(),
            nl_actions=(),
            grounding_results=(),
            error_message=parse_err,
        )

    held_sim = sorted(str(k) for k in (obs.get("held") or ()) if str(k).strip())
    containers = {str(k) for k in container_keys}
    surfaces = {str(k) for k in surface_keys}
    sim_cmds: list[str] = []
    groundings: list[GroundingResult] = []
    stop_req = False
    done_req = False
    inline_speak = ""

    for act in parsed:
        verb = act.verb
        if verb == "stop":
            # stop() halts immediately — discard any queued commands in the same block.
            return NLResolutionResult(
                sim_commands=(),
                nl_actions=tuple(parsed),
                grounding_results=tuple(groundings),
                stop_requested=True,
                inline_speak=inline_speak,
            )
        if verb == "done":
            done_req = True
            sim_cmds = []
            groundings = []
            continue
        if verb == "speak":
            inline_speak = act.arg
            continue
        if done_req:
            continue
        if verb == "look_around":
            sim_cmds.append("[LookAround]")
            continue
        if verb == "look_scan":
            sim_cmds.append("[LookScan]")
            continue
        if verb in _SCALAR_SKILLS:
            sim_verb = {"turn_left": "TurnLeft", "turn_right": "TurnRight", "forward": "Forward"}[verb]
            if not act.arg:
                sim_cmds.append(f"[{sim_verb}]")
            else:
                if "_" in act.arg:
                    return NLResolutionResult(
                        sim_commands=(),
                        nl_actions=tuple(parsed),
                        grounding_results=tuple(groundings),
                        error_message=f"'{verb}' expects a plain numeric argument.",
                    )
                try:
                    val = float(act.arg)
                except ValueError:
                    return NLResolutionResult(
                        sim_commands=(),
                        nl_actions=tuple(parsed),
                        grounding_results=tuple(groundings),
                        error_message=f"'{verb}' expects a numeric argument.",
                    )
                if not math.isfinite(val) or val <= 0.0:
                    return NLResolutionResult(
                        sim_commands=(),
                        nl_actions=tuple(parsed),
                        grounding_results=tuple(groundings),
                        error_message=f"'{verb}' expects a positive number.",
                    )
                formatted = str(int(val)) if val.is_integer() else f"{val:g}"
                sim_cmds.append(f"[{sim_verb}] {formatted}")
            continue

        if verb == "pick":
            if held_sim:
                hdesc = format_held_nl(held_sim, object_desc)
                gr = GroundingResult(
                    ok=False,
                    query=act.arg,
                    error_kind="invalid_state",
                    error_message=f"Your hands are already full holding {hdesc}.",
                )
                groundings.append(gr)
                return NLResolutionResult(
                    sim_commands=(),
                    nl_actions=tuple(parsed),
                    grounding_results=tuple(groundings),
                    error_message=gr.error_message,
                )
            gr = resolve_nl_target(
                act.arg,
                obs,
                object_desc,
                exclude_keys=held_sim,
                random_ambiguity_prob=random_ambiguity_prob,
                random_ambiguity_rng=random_ambiguity_rng,
            )
            groundings.append(gr)
            if not gr.ok:
                return NLResolutionResult(
                    sim_commands=(),
                    nl_actions=tuple(parsed),
                    grounding_results=tuple(groundings),
                    error_message=gr.error_message,
                )
            sim_cmds.append(f"[Grab] <{gr.entity_key}> (1)")
            held_sim = [gr.entity_key]
            continue

        if verb == "place":
            if not held_sim:
                gr = GroundingResult(
                    ok=False,
                    query=act.arg,
                    error_kind="invalid_state",
                    error_message="You aren't holding anything to place.",
                )
                groundings.append(gr)
                return NLResolutionResult(
                    sim_commands=(),
                    nl_actions=tuple(parsed),
                    grounding_results=tuple(groundings),
                    error_message=gr.error_message,
                )
            if len(held_sim) > 1:
                gr = GroundingResult(
                    ok=False,
                    query=act.arg,
                    error_kind="invalid_state",
                    error_message="Multiple items are held; only single-item placement is supported.",
                )
                groundings.append(gr)
                return NLResolutionResult(
                    sim_commands=(),
                    nl_actions=tuple(parsed),
                    grounding_results=tuple(groundings),
                    error_message=gr.error_message,
                )
            dest_phrase, prep_verb = _parse_place_destination(act.arg)
            if prep_verb == "" and held_sim[0] not in (containers | surfaces):
                held_gr = resolve_nl_target(
                    dest_phrase,
                    {**obs, "_visible_object_keys_full": held_sim, "_visible_object_spatial": None},
                    object_desc,
                )
                if held_gr.ok and held_gr.score >= 0.85:
                    dest_probe = resolve_nl_target(
                        dest_phrase,
                        obs,
                        object_desc,
                        exclude_keys=held_sim,
                        container_keys=container_keys,
                    )
                    if not dest_probe.ok or dest_probe.entity_key not in (containers | surfaces):
                        held_desc = describe_entity_nl(held_sim[0], object_desc)
                        gr = GroundingResult(
                            ok=False,
                            query=act.arg,
                            error_kind="invalid_state",
                            error_message=(
                                f"You are already holding {held_desc}; pass the destination to "
                                'place(...), e.g. place("on the counter") or place("in the fridge").'
                            ),
                        )
                        groundings.append(gr)
                        return NLResolutionResult(
                            sim_commands=(),
                            nl_actions=tuple(parsed),
                            grounding_results=tuple(groundings),
                            error_message=gr.error_message,
                        )
            gr = resolve_nl_target(
                dest_phrase,
                obs,
                object_desc,
                exclude_keys=held_sim,
                container_keys=container_keys,
                prefer_containers=(prep_verb == "PutInside"),
                random_ambiguity_prob=random_ambiguity_prob,
                random_ambiguity_rng=random_ambiguity_rng,
            )
            groundings.append(gr)
            if not gr.ok:
                return NLResolutionResult(
                    sim_commands=(),
                    nl_actions=tuple(parsed),
                    grounding_results=tuple(groundings),
                    error_message=gr.error_message,
                )
            if prep_verb:
                put_verb = prep_verb
            elif gr.entity_key in containers and gr.entity_key not in surfaces:
                put_verb = "PutInside"
            elif gr.entity_key in surfaces:
                put_verb = "Put"
            else:
                default_pv = str(obs.get("put_verb") or "PutInside")
                put_verb = "Put" if default_pv == "Put" else "PutInside"
            sim_cmds.append(f"[{put_verb}] <{held_sim[0]}> (1) <{gr.entity_key}> (1)")
            held_sim = []
            continue

        if verb in _TARGET_SKILLS:
            sim_verb = {
                "go_to": "Walk",
                "open": "Open",
                "close": "Close",
                "look_at": "LookAt",
            }[verb]
            exclude = held_sim if verb == "go_to" else ()
            gr = resolve_nl_target(
                act.arg,
                obs,
                object_desc,
                exclude_keys=exclude,
                container_keys=container_keys,
                prefer_containers=(verb in ("open", "close")),
                random_ambiguity_prob=random_ambiguity_prob,
                random_ambiguity_rng=random_ambiguity_rng,
            )
            if (
                not gr.ok
                and gr.error_kind == "not_visible"
                and verb == "go_to"
                and nav_memory_keys
            ):
                mem_obs = {
                    **obs,
                    "_visible_object_keys_full": sorted(
                        {str(k) for k in nav_memory_keys if str(k).strip()}
                    ),
                    "_visible_object_spatial": None,
                }
                mem_gr = resolve_nl_target(
                    act.arg,
                    mem_obs,
                    object_desc,
                    exclude_keys=exclude,
                    container_keys=container_keys,
                    prefer_containers=False,
                )
                if mem_gr.ok:
                    gr = mem_gr
                elif mem_gr.error_kind == "ambiguous":
                    gr = GroundingResult(
                        ok=False,
                        query=mem_gr.query,
                        error_kind="ambiguous",
                        error_message=(
                            f"Multiple previously seen '{_safe_query_label(act.arg)}' "
                            "match from memory, none currently in view; look around "
                            "or move to see which one you mean."
                        ),
                        candidates=mem_gr.candidates,
                        score=mem_gr.score,
                    )
            groundings.append(gr)
            if not gr.ok:
                return NLResolutionResult(
                    sim_commands=(),
                    nl_actions=tuple(parsed),
                    grounding_results=tuple(groundings),
                    error_message=gr.error_message,
                )
            sim_cmds.append(f"[{sim_verb}] <{gr.entity_key}> (1)")

    return NLResolutionResult(
        sim_commands=tuple(sim_cmds),
        nl_actions=tuple(parsed),
        grounding_results=tuple(groundings),
        stop_requested=stop_req,
        done_requested=done_req,
        inline_speak=inline_speak,
    )

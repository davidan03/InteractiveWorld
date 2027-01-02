# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Interactive real-human gateway and playable Web/CLI control room.

Conforms to the simulator's frozen Human HTTP JSON loopback contract
(``POST /generate/<token>`` returning ``{"ok": True, "text": "<reasoning>...</reasoning><action>...</action><speak>...</speak>"}``)
so a real human can play as the human agent in any InteractiveWorld episode,
providing a real-time sim-to-real validation anchor for assistant rankings.
"""

from __future__ import annotations

import base64
import json
import re
import secrets
import statistics
import sys
import threading
import time
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Any

_MAX_BODY_BYTES = 128 * 1024 * 1024
_OBJ_KEY_RE = re.compile(r"<([a-zA-Z0-9_.-]+)>")


def format_human_xml(
    *, action: str = "", speak: str = "", reasoning: str = ""
) -> str:
    """Format a real human's action and speech into the frozen XML protocol."""
    clean_r = (reasoning or "Real human decision.").replace("</reasoning>", "").strip()
    clean_a = (action or "").replace("</action>", "").strip()
    clean_s = (speak or "").replace("</speak>", "").strip()
    return (
        f"<reasoning>{clean_r}</reasoning>\n"
        f"<action>{clean_a}</action>\n"
        f"<speak>{clean_s}</speak>"
    )


def format_supervisor_directive(
    *, supervisor_mode: str = "silent", speak: str = ""
) -> str:
    """Format a real human Mode-2 supervisor directive token."""
    mode = str(supervisor_mode or "silent").strip().lower()
    clean_s = " ".join(str(speak or "").split()).strip()
    if mode == "done":
        return "$done$"
    if mode == "error":
        return f"$error$ {clean_s}" if clean_s else "$silent$"
    if mode == "interrupt":
        return f"$interrupt$ {clean_s}" if clean_s else "$silent$"
    return "$silent$"


def _is_probe_request(request: Mapping[str, Any]) -> bool:
    system = str(request.get("system") or "").strip().lower()
    msgs = request.get("messages") or []
    if len(msgs) == 1 and isinstance(msgs[0], Mapping):
        text = str(msgs[0].get("text") or "").strip().lower()
        if "say ok" in text and "reply with the single word ok" in system:
            return True
    return False


def extract_turn_view(request: Mapping[str, Any]) -> dict[str, Any]:
    """Extract frames, latest assistant speech, and visible objects from a Human HTTP request."""
    messages = list(request.get("messages") or [])
    latest_user: Mapping[str, Any] = {}
    for row in reversed(messages):
        if isinstance(row, Mapping) and str(row.get("role") or "") == "user":
            latest_user = row
            break
    user_text = str(latest_user.get("text") or "")
    images_b64 = [str(img) for img in (latest_user.get("images_b64") or []) if img]
    if not images_b64:
        for row in reversed(messages):
            if isinstance(row, Mapping) and row.get("images_b64"):
                images_b64 = [str(img) for img in row.get("images_b64") or [] if img]
                break

    assistant_lines: list[str] = []
    for line in user_text.splitlines():
        s = line.strip()
        low = s.lower()
        if (
            low.startswith("assistant:")
            or low.startswith("[assistant is currently speaking")
            or low.startswith("assistant currently speaking")
            or low.startswith("the assistant just said:")
            or (
                low.startswith("new assistant speech:")
                and low != "new assistant speech: (none)"
            )
        ):
            assistant_lines.append(s)
    assistant_say = "\n".join(assistant_lines).strip()

    seen_objs: list[str] = []
    seen_set: set[str] = set()
    for match in _OBJ_KEY_RE.finditer(user_text):
        key = match.group(1)
        if key not in seen_set and key.lower() not in {"reasoning", "action", "speak"}:
            seen_set.add(key)
            seen_objs.append(key)

    history: list[dict[str, str]] = []
    for row in messages[-8:]:
        if not isinstance(row, Mapping):
            continue
        role = str(row.get("role") or "")
        txt = str(row.get("text") or "").strip()
        if txt:
            history.append({"role": role, "text": txt[:600]})

    sys_text = str(request.get("system") or "")
    sys_low = sys_text.lower()
    is_mode2_sup = "$silent$" in sys_low and "$interrupt$" in sys_low
    return {
        "system": sys_text,
        "user_text": user_text,
        "assistant_say": assistant_say,
        "images_b64": images_b64,
        "visible_objects": seen_objs[:48],
        "history": history,
        "role_mode": "embodied_assistant" if is_mode2_sup else "wearable_assistant",
        "view_label": "TPV Supervisor" if is_mode2_sup else "FPV",
    }


_UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>InteractiveWorld — Real Human Control Room</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; }
  * { box-sizing:border-box; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); display:grid; grid-template-columns: 1.35fr 1fr; gap:14px; padding:14px; min-height:100vh; }
  .card { background:var(--panel); border-radius:12px; padding:14px; display:flex; flex-direction:column; gap:10px; }
  .header { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#334155; }
  .badge.live { background:#14532d; color:#86efac; }
  .badge.wait { background:#451a03; color:#fde68a; }
  #mainImg { width:100%; max-height:60vh; object-fit:contain; border-radius:8px; background:#020617; }
  .strip { display:flex; gap:6px; overflow-x:auto; }
  .strip img { height:64px; border-radius:6px; cursor:pointer; opacity:0.75; border:2px solid transparent; }
  .strip img.active { opacity:1; border-color:var(--accent); }
  .asst-box { background:#0b1220; border-left:4px solid var(--accent); padding:10px 12px; border-radius:8px; white-space:pre-wrap; min-height:48px; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; max-height:120px; overflow-y:auto; }
  .chip { background:#334155; color:var(--text); border:none; border-radius:6px; padding:4px 8px; font-size:12px; cursor:pointer; }
  .chip:hover { background:#475569; }
  label { font-size:12px; color:var(--muted); display:block; margin-bottom:4px; }
  input[type=text], textarea { width:100%; background:#0b1220; color:var(--text); border:1px solid #334155; border-radius:8px; padding:8px 10px; font-size:14px; }
  .row { display:flex; gap:8px; align-items:center; }
  button.primary { background:var(--accent); color:#020617; font-weight:700; border:none; border-radius:8px; padding:10px 16px; cursor:pointer; }
  button.secondary { background:#334155; color:var(--text); border:none; border-radius:8px; padding:10px 14px; cursor:pointer; }
  pre.obs { background:#0b1220; color:#cbd5e1; font-size:12px; padding:8px; border-radius:8px; max-height:160px; overflow:auto; white-space:pre-wrap; margin:0; }
</style>
</head>
<body>
  <div class="card">
    <div class="header">
      <strong id="viewTitle">InteractiveWorld FPV</strong>
      <div class="row">
        <span id="taskBadge" class="badge">Task: —</span>
        <span id="clockBadge" class="badge">Sim: 0.00s</span>
        <span id="statusBadge" class="badge wait">Waiting for simulator...</span>
      </div>
    </div>
    <img id="mainImg" alt="Egocentric FPV Frame" />
    <div id="strip" class="strip"></div>
    <div>
      <label>Assistant Speech (Live)</label>
      <div id="asstSay" class="asst-box">(none)</div>
      <audio id="asstAudio" controls style="width:100%;margin-top:6px;display:none;"></audio>
    </div>
    <details id="taskDetails">
      <summary style="font-size:12px;color:var(--muted);cursor:pointer;">Task Instructions</summary>
      <pre id="sysText" class="obs" style="margin-top:6px;"></pre>
    </details>
    <div>
      <label>Raw Observation Context</label>
      <pre id="obsText" class="obs"></pre>
    </div>
  </div>
  <div class="card">
    <div class="header">
      <strong>Your Turn</strong>
      <span id="timerBadge" class="badge">Reaction: 0.0s</span>
    </div>
    <div id="mode1Panel">
    <div>
      <label>Action Verbs</label>
      <div class="chips" id="verbChips"></div>
    </div>
    <div>
      <label>Visible Object Keys (click to append)</label>
      <div class="chips" id="objChips"></div>
    </div>
    <div>
      <label>Action Command (e.g. [Walk] &lt;mug&gt; (1), [Grab] &lt;mug&gt; (1), [Wait], or empty to just speak/listen)</label>
      <input id="actionInput" type="text" placeholder="[Walk] <object> (1)" />
    </div>
    <div>
      <label>Speech to Assistant (optional)</label>
      <div class="row">
        <input id="speakInput" type="text" placeholder="Ask a question or respond..." />
        <button id="micBtn" class="secondary" type="button" title="Browser voice input">Mic</button>
      </div>
    </div>
    <div>
      <label>Optional Note / Reasoning</label>
      <input id="reasonInput" type="text" placeholder="Optional note" />
    </div>
    <div class="row">
      <button id="submitBtn" class="primary" type="button">Send Turn (Enter)</button>
      <button id="listenBtn" class="secondary" type="button">Listen / Pass</button>
      <button id="clearBtn" class="secondary" type="button">Clear</button>
    </div>
    </div>
    <div id="mode2Panel" style="display:none;flex-direction:column;gap:10px;">
      <div>
        <label>Supervisor Guidance / Safety Stop Speech</label>
        <div class="row">
          <input id="supSpeakInput" type="text" placeholder="Speak to guide, interrupt, or stop the robot..." />
          <button id="supMicBtn" class="secondary" type="button" title="Browser voice input">Mic</button>
        </div>
      </div>
      <div class="row" style="flex-wrap:wrap;">
        <button id="supSilentBtn" class="secondary" type="button">Stay Silent ($silent$)</button>
        <button id="supInterruptBtn" class="primary" type="button">Guide / Interrupt ($interrupt$)</button>
        <button id="supErrorBtn" class="secondary" type="button" style="background:#7f1d1d;color:#fecaca;">Safety Stop ($error$)</button>
        <button id="supDoneBtn" class="secondary" type="button" style="background:#14532d;color:#bbf7d0;">Declare Done ($done$)</button>
      </div>
    </div>
    <div id="feedback" style="font-size:12px;color:var(--muted);"></div>
  </div>
<script>
const VERBS = ["[Walk] ", "[Grab] ", "[PutOn] ", "[PutInside] ", "[Open] ", "[Close] ", "[LookAt] ", "[TurnLeft]", "[TurnRight]", "[Forward]", "[Wait]"];
let currentTurnId = null;
let turnShownAt = null;
let lastAudioId = null;

const verbChips = document.getElementById("verbChips");
VERBS.forEach(v => {
  const b = document.createElement("button");
  b.className = "chip"; b.textContent = v.trim(); b.type = "button";
  b.onclick = () => { const inp = document.getElementById("actionInput"); inp.value = v; inp.focus(); };
  verbChips.appendChild(b);
});

async function submitTurn(passOnly=false) {
  if (currentTurnId === null) return;
  const payload = passOnly
    ? { turn_id: currentTurnId, action: "", speak: "", reasoning: "Listening." }
    : {
        turn_id: currentTurnId,
        action: document.getElementById("actionInput").value,
        speak: document.getElementById("speakInput").value,
        reasoning: document.getElementById("reasonInput").value,
      };
  const resp = await fetch("/api/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (data.ok) {
    document.getElementById("feedback").textContent = `Submitted turn #${currentTurnId} (reaction ${data.reaction_s.toFixed(2)}s)`;
    document.getElementById("actionInput").value = "";
    document.getElementById("speakInput").value = "";
    document.getElementById("reasonInput").value = "";
    currentTurnId = null;
  } else {
    document.getElementById("feedback").textContent = `Error: ${data.error || "submit failed"}`;
  }
}

document.getElementById("submitBtn").onclick = () => submitTurn(false);
document.getElementById("listenBtn").onclick = () => submitTurn(true);
document.getElementById("clearBtn").onclick = () => {
  document.getElementById("actionInput").value = "";
  document.getElementById("speakInput").value = "";
};
let supSubmitting = false;
async function submitSupervisor(mode) {
  if (currentTurnId === null || supSubmitting) return;
  const speak = document.getElementById("supSpeakInput").value;
  if ((mode === "interrupt" || mode === "error") && !speak.trim()) {
    mode = "silent";
  }
  supSubmitting = true;
  try {
    const resp = await fetch("/api/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ turn_id: currentTurnId, supervisor_mode: mode, speak }),
    });
    const data = await resp.json();
    if (data.ok) {
      document.getElementById("feedback").textContent = `Submitted ${mode} turn #${currentTurnId} (reaction ${data.reaction_s.toFixed(2)}s)`;
      document.getElementById("supSpeakInput").value = "";
      currentTurnId = null;
    } else {
      document.getElementById("feedback").textContent = `Error: ${data.error || "submit failed"}`;
    }
  } finally {
    supSubmitting = false;
  }
}
document.getElementById("supSilentBtn").onclick = () => submitSupervisor("silent");
document.getElementById("supInterruptBtn").onclick = () => submitSupervisor("interrupt");
document.getElementById("supErrorBtn").onclick = () => submitSupervisor("error");
document.getElementById("supDoneBtn").onclick = () => submitSupervisor("done");
document.addEventListener("keydown", (e) => {
  const isMode2 = document.getElementById("mode2Panel").style.display !== "none";
  if (isMode2 && e.altKey && (e.key === "e" || e.key === "E")) {
    e.preventDefault(); submitSupervisor("error");
  } else if (isMode2 && e.altKey && (e.key === "d" || e.key === "D")) {
    e.preventDefault(); submitSupervisor("done");
  } else if (isMode2 && e.altKey && (e.key === "s" || e.key === "S")) {
    e.preventDefault(); submitSupervisor("silent");
  } else if (e.key === "Enter" && e.ctrlKey) {
    e.preventDefault();
    if (isMode2) {
      submitSupervisor(document.getElementById("supSpeakInput").value.trim() ? "interrupt" : "silent");
    } else {
      submitTurn(false);
    }
  } else if (e.key === "Enter" && (e.target.id === "actionInput" || e.target.id === "speakInput")) {
    e.preventDefault(); submitTurn(false);
  } else if (e.key === "Enter" && e.target.id === "supSpeakInput") {
    e.preventDefault();
    submitSupervisor(document.getElementById("supSpeakInput").value.trim() ? "interrupt" : "silent");
  }
});

const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRec) {
  const rec = new SpeechRec();
  rec.lang = "en-US"; rec.interimResults = false;
  rec.onresult = (ev) => {
    const target = document.getElementById("mode2Panel").style.display !== "none" ? "supSpeakInput" : "speakInput";
    document.getElementById(target).value = ev.results[0][0].transcript;
  };
  rec.onerror = (ev) => {
    document.getElementById("feedback").textContent = `Mic error: ${ev.error || "unavailable"}`;
  };
  const safeStartMic = () => { try { rec.start(); } catch (err) {} };
  document.getElementById("micBtn").onclick = safeStartMic;
  document.getElementById("supMicBtn").onclick = safeStartMic;
} else {
  document.getElementById("micBtn").style.display = "none";
  document.getElementById("supMicBtn").style.display = "none";
}

setInterval(() => {
  if (turnShownAt !== null && currentTurnId !== null) {
    document.getElementById("timerBadge").textContent = `Reaction: ${((performance.now() - turnShownAt)/1000).toFixed(1)}s`;
  }
}, 100);

async function pollState() {
  try {
    const r = await fetch("/api/state");
    const st = await r.json();
    document.getElementById("taskBadge").textContent = `Task: ${st.task_id || "—"}`;
    document.getElementById("clockBadge").textContent = `Sim: ${Number(st.sim_time_s || 0).toFixed(2)}s`;
    const badge = document.getElementById("statusBadge");
    if (st.pending_turn) {
      const t = st.pending_turn;
      badge.textContent = `Turn #${t.turn_id} — YOUR MOVE`;
      badge.className = "badge live";
      if (currentTurnId !== t.turn_id) {
        currentTurnId = t.turn_id;
        turnShownAt = performance.now();
        const isMode2 = t.role_mode === "embodied_assistant";
        document.getElementById("viewTitle").textContent = "InteractiveWorld " + (t.view_label || "FPV");
        document.getElementById("mode1Panel").style.display = isMode2 ? "none" : "block";
        document.getElementById("mode2Panel").style.display = isMode2 ? "flex" : "none";
        document.getElementById("taskDetails").open = isMode2;
        document.getElementById("asstSay").textContent = t.assistant_say || st.live_assistant_text || "(silent)";
        document.getElementById("sysText").textContent = t.system || "";
        document.getElementById("obsText").textContent = t.user_text || "";
        const imgs = t.images_b64 || [];
        const mainImg = document.getElementById("mainImg");
        const strip = document.getElementById("strip");
        strip.innerHTML = "";
        if (imgs.length > 0) {
          mainImg.src = "data:image/png;base64," + imgs[imgs.length - 1];
          imgs.forEach((b64, idx) => {
            const im = document.createElement("img");
            im.src = "data:image/png;base64," + b64;
            if (idx === imgs.length - 1) im.className = "active";
            im.onclick = () => {
              mainImg.src = im.src;
              strip.querySelectorAll("img").forEach(x => x.classList.remove("active"));
              im.classList.add("active");
            };
            strip.appendChild(im);
          });
        }
        const objChips = document.getElementById("objChips");
        objChips.innerHTML = "";
        (t.visible_objects || []).forEach(k => {
          const b = document.createElement("button");
          b.className = "chip"; b.textContent = `<${k}> (1)`; b.type = "button";
          b.onclick = () => {
            const inp = document.getElementById("actionInput");
            inp.value = (inp.value.trim() ? inp.value.trim() + " " : "") + `<${k}> (1)`;
            inp.focus();
          };
          objChips.appendChild(b);
        });
      }
    } else {
      badge.textContent = "Simulator stepping / Assistant thinking...";
      badge.className = "badge wait";
      currentTurnId = null;
    }
    if (st.audio_id && st.audio_id !== lastAudioId) {
      lastAudioId = st.audio_id;
      const aud = document.getElementById("asstAudio");
      aud.src = `/api/audio/${st.audio_id}.wav`;
      aud.style.display = "block";
      aud.play().catch(() => {});
    }
  } catch (err) {}
}
setInterval(pollState, 300);
pollState();
</script>
</body>
</html>
"""


class InteractiveHumanGateway:
    """Loopback Human HTTP gateway powered by a real human via Web UI or CLI."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        mode: str = "web",
        timeout_s: float = 300.0,
        input_fn: Any = None,
    ) -> None:
        self.host = str(host or "127.0.0.1")
        self.requested_port = int(port)
        self.mode = str(mode or "web").strip().lower()
        if self.mode not in {"web", "cli"}:
            raise ValueError(f"invalid interactive human mode {self.mode!r}; expected 'web' or 'cli'")
        self.timeout_s = max(1.0, float(timeout_s))
        self._input_fn = input_fn or input
        self._route = f"/generate/{secrets.token_urlsafe(24)}"
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._next_turn_id = 1
        self._pending: dict[str, Any] | None = None
        self._pending_event: threading.Event | None = None
        self._pending_response: dict[str, Any] | None = None
        self._sim_time_s: float = 0.0
        self._task_id: str = ""
        self._live_assistant_text: str = ""
        self._audio_counter: int = 0
        self._audio_clips: dict[int, bytes] = {}
        self.turns: list[dict[str, Any]] = []

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("InteractiveHumanGateway is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}{self._route}"

    @property
    def ui_url(self) -> str:
        if self._server is None:
            raise RuntimeError("InteractiveHumanGateway is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    def reset_episode(self) -> None:
        with self._lock:
            self.turns.clear()
            self._pending = None
            self._pending_event = None
            self._pending_response = None
            self._sim_time_s = 0.0
            self._task_id = ""
            self._live_assistant_text = ""
            self._audio_clips.clear()

    def update_live_context(
        self,
        *,
        sim_time_s: float | None = None,
        task_id: str | None = None,
        assistant_wav_bytes: bytes | None = None,
        assistant_text: str | None = None,
    ) -> None:
        with self._lock:
            if sim_time_s is not None:
                self._sim_time_s = float(sim_time_s)
            if task_id is not None:
                self._task_id = str(task_id)
            if assistant_text is not None:
                self._live_assistant_text = str(assistant_text)
            if assistant_wav_bytes:
                self._audio_counter += 1
                self._audio_clips[self._audio_counter] = bytes(assistant_wav_bytes)
                if len(self._audio_clips) > 16:
                    oldest = min(self._audio_clips)
                    self._audio_clips.pop(oldest, None)

    def start(self) -> InteractiveHumanGateway:
        if self._server is not None:
            return self
        gw = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                gw._handle_get(self)

            def do_POST(self) -> None:  # noqa: N802
                gw._handle_post(self)

            def log_message(self, _format: str, *args: object) -> None:
                del args

        self._server = ThreadingHTTPServer((self.host, self.requested_port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="interactiveworld-real-human",
            daemon=True,
        )
        self._thread.start()
        print(
            f"[interactive_human] Playable real-human UI ready at {self.ui_url} (mode={self.mode})",
            flush=True,
        )
        return self

    def close(self) -> None:
        with self._lock:
            if self._pending_event is not None:
                self._pending_event.set()
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._server = None
        self._thread = None

    def __enter__(self) -> InteractiveHumanGateway:
        return self.start()

    def __exit__(self, *unused: object) -> None:
        self.close()

    def submit_turn(
        self,
        *,
        turn_id: int,
        action: str = "",
        speak: str = "",
        reasoning: str = "",
        supervisor_mode: str = "",
    ) -> dict[str, Any]:
        """Programmatic / HTTP turn submission from the real human player."""
        with self._lock:
            if self._pending is None or self._pending_event is None:
                return {"ok": False, "status": 409, "error": "no pending human turn"}
            if int(turn_id) != int(self._pending["turn_id"]):
                return {
                    "ok": False,
                    "status": 409,
                    "error": f"stale turn_id {turn_id}; expected {self._pending['turn_id']}",
                }
            reaction_s = max(0.0, time.perf_counter() - float(self._pending["created_wall_s"]))
            is_mode2 = (
                str(self._pending.get("role_mode") or "") == "embodied_assistant"
                or bool(str(supervisor_mode or "").strip())
            )
            if is_mode2:
                sup_mode = str(supervisor_mode or "").strip().lower()
                if not sup_mode:
                    sup_mode = "interrupt" if str(speak or "").strip() else "silent"
                text = format_supervisor_directive(supervisor_mode=sup_mode, speak=speak)
                rec = {
                    "turn_id": int(turn_id),
                    "supervisor_mode": sup_mode,
                    "speak": str(speak or "").strip(),
                    "reaction_s": round(reaction_s, 3),
                    "sim_time_s": round(self._sim_time_s, 3),
                }
            else:
                text = format_human_xml(action=action, speak=speak, reasoning=reasoning)
                rec = {
                    "turn_id": int(turn_id),
                    "action": str(action or "").strip(),
                    "speak": str(speak or "").strip(),
                    "reaction_s": round(reaction_s, 3),
                    "sim_time_s": round(self._sim_time_s, 3),
                }
            self.turns.append(rec)
            self._pending_response = {
                "ok": True,
                "text": text,
                "wall_s": round(reaction_s, 4),
                "interactive_human": True,
            }
            ev = self._pending_event
            self._pending = None
            self._pending_event = None
            ev.set()
            return {"ok": True, "status": 200, "reaction_s": round(reaction_s, 3)}

    def _run_cli_turn(self, turn: Mapping[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        print(
            f"\n=== [Interactive Human Turn #{turn['turn_id']} | sim_t={self._sim_time_s:.2f}s | {self._task_id}] ===",
            flush=True,
        )
        if turn.get("assistant_say"):
            print(f"Assistant: {turn['assistant_say']}", flush=True)
        objs = turn.get("visible_objects") or []
        if objs:
            print(f"Visible: {', '.join(f'<{k}>' for k in objs[:16])}", flush=True)
        if turn.get("role_mode") == "embodied_assistant":
            sup_mode = str(
                self._input_fn("Mode (silent/interrupt/error/done): ") or "silent"
            ).strip()
            speak = (
                str(self._input_fn("Speak (optional): ") or "").strip()
                if sup_mode.lower() in {"interrupt", "error"}
                else ""
            )
            reaction_s = max(0.0, time.perf_counter() - t0)
            rec = {
                "turn_id": int(turn["turn_id"]),
                "supervisor_mode": sup_mode,
                "speak": speak,
                "reaction_s": round(reaction_s, 3),
                "sim_time_s": round(self._sim_time_s, 3),
            }
            self.turns.append(rec)
            return {
                "ok": True,
                "text": format_supervisor_directive(
                    supervisor_mode=sup_mode, speak=speak
                ),
                "wall_s": round(reaction_s, 4),
                "interactive_human": True,
            }
        action = str(self._input_fn("Action (e.g. [Walk] <mug> (1), or empty): ") or "").strip()
        speak = str(self._input_fn("Speak (optional): ") or "").strip()
        reaction_s = max(0.0, time.perf_counter() - t0)
        rec = {
            "turn_id": int(turn["turn_id"]),
            "action": action,
            "speak": speak,
            "reaction_s": round(reaction_s, 3),
            "sim_time_s": round(self._sim_time_s, 3),
        }
        self.turns.append(rec)
        return {
            "ok": True,
            "text": format_human_xml(action=action, speak=speak),
            "wall_s": round(reaction_s, 4),
            "interactive_human": True,
        }

    def _handle_get(self, handler: BaseHTTPRequestHandler) -> None:
        path = handler.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = _UI_HTML.encode("utf-8")
            handler.send_response(200)
            handler.send_header("Content-Type", "text/html; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return
        if path == "/api/state":
            with self._lock:
                pending_pub = (
                    {k: v for k, v in self._pending.items() if k != "created_wall_s"}
                    if self._pending is not None
                    else None
                )
                payload = {
                    "ok": True,
                    "mode": self.mode,
                    "task_id": self._task_id,
                    "sim_time_s": round(self._sim_time_s, 3),
                    "live_assistant_text": self._live_assistant_text,
                    "audio_id": self._audio_counter or None,
                    "turns_completed": len(self.turns),
                    "pending_turn": pending_pub,
                }
            self._write_json(handler, 200, payload)
            return
        m = re.fullmatch(r"/api/audio/(\d+)\.wav", path)
        if m:
            aid = int(m.group(1))
            with self._lock:
                wav = self._audio_clips.get(aid)
            if not wav:
                self._write_json(handler, 404, {"ok": False, "error": "audio clip not found"})
                return
            handler.send_response(200)
            handler.send_header("Content-Type", "audio/wav")
            handler.send_header("Content-Length", str(len(wav)))
            handler.end_headers()
            handler.wfile.write(wav)
            return
        self._write_json(handler, 404, {"ok": False, "error": "not found"})

    def _handle_post(self, handler: BaseHTTPRequestHandler) -> None:
        path = handler.path.split("?", 1)[0]
        raw_len = handler.headers.get("Content-Length", "")
        try:
            length = int(raw_len)
        except ValueError:
            self._write_json(handler, 400, {"ok": False, "error": "invalid body length"})
            return
        if not 0 < length <= _MAX_BODY_BYTES:
            self._write_json(handler, 413, {"ok": False, "error": "request body too large"})
            return
        try:
            payload = json.loads(handler.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, Mapping):
                raise ValueError("body must be JSON object")
        except Exception as exc:  # noqa: BLE001
            self._write_json(handler, 400, {"ok": False, "error": str(exc)[:200]})
            return

        if path == "/api/submit":
            res = self.submit_turn(
                turn_id=int(payload.get("turn_id") or 0),
                action=str(payload.get("action") or ""),
                speak=str(payload.get("speak") or payload.get("say") or ""),
                reasoning=str(payload.get("reasoning") or payload.get("thought") or ""),
                supervisor_mode=str(payload.get("supervisor_mode") or ""),
            )
            status = int(res.pop("status", 200))
            self._write_json(handler, status, res)
            return

        if path != self._route:
            self._write_json(handler, 404, {"ok": False, "error": "not found"})
            return

        if _is_probe_request(payload):
            self._write_json(handler, 200, {"ok": True, "text": "OK"})
            return

        view = extract_turn_view(payload)
        with self._lock:
            tid = self._next_turn_id
            self._next_turn_id += 1
            turn_obj = {
                "turn_id": tid,
                "created_wall_s": time.perf_counter(),
                **view,
            }
            if self.mode == "cli":
                self._pending = None
                self._pending_event = None
            else:
                ev = threading.Event()
                self._pending = turn_obj
                self._pending_event = ev
                self._pending_response = None

        if self.mode == "cli":
            resp = self._run_cli_turn(turn_obj)
            self._write_json(handler, 200, resp)
            return

        signaled = ev.wait(timeout=self.timeout_s)
        with self._lock:
            resp = self._pending_response
            if not signaled or resp is None:
                if self._pending is not None and self._pending["turn_id"] == tid:
                    self._pending = None
                    self._pending_event = None
                resp = {
                    "ok": False,
                    "error": f"interactive human timed out after {self.timeout_s:.1f}s",
                }
            self._pending_response = None
        self._write_json(handler, 200, resp)

    @staticmethod
    def _write_json(
        handler: BaseHTTPRequestHandler,
        status: int,
        payload: Mapping[str, object],
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def summary(self) -> dict[str, Any]:
        reacts = [float(t["reaction_s"]) for t in self.turns]
        return {
            "enabled": True,
            "mode": self.mode,
            "turns": len(self.turns),
            "total_reaction_s": round(sum(reacts), 3),
            "mean_reaction_s": round(statistics.mean(reacts), 3) if reacts else 0.0,
            "median_reaction_s": round(statistics.median(reacts), 3) if reacts else 0.0,
            "ui_url": self.ui_url if self._server is not None else "",
        }


def wav_bytes_from_utterance(utt: Any) -> bytes | None:
    """Extract WAV bytes from an AudioUtterance if available."""
    if utt is None:
        return None
    to_b64 = getattr(utt, "to_wav_b64", None)
    if callable(to_b64):
        b64 = to_b64()
        if b64:
            return base64.b64decode(b64)
    return None

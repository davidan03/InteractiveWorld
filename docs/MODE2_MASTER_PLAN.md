# InteractiveWorld v2 — Mode-2 Full-Duplex Embodied Assistant Master Plan

> **Purpose:** Canonical, locked execution plan for `/goal` sessions. Every phase is decomposed into small sub-steps. **Strict non-negotiable gate:** No sub-step or phase may advance until it completes the **Two-Pass Independent Audit Gate** (§4) with **zero genuine bugs** on fresh outputs.

---

## 1. Locked Research Thesis & Design Decisions (`/grill-me` Alignment)

### Headline Research Claim
Train a fast local **full-duplex System-2 embodied assistant policy** via **SFT → DAgger → Latency- & Staleness-Aware Asynchronous RL** in real-time simulation that outperforms both turn-based baselines and **frontier API teachers as the System-2 driver** on real-time interruptibility, mid-motion safety preemption, speech/silence timing, and task completion — then transfers **zero-shot** onto a real humanoid's System-1 continuous-action VLA / skill stack.

### Locked Decision Tree (All 6 Branches + Q&A Rationale)

| # | Design Branch | Locked Decision | Rationale & Answered Questions |
|---|---|---|---|
| **1** | **Primary Direction (Mode 1 vs Mode 2)** | **Pivot main direction to Mode 2** (embodied robot assistant + voice-only human supervisor) once Mode 1 certifies the shared v2 duplex engine. | In Mode 1, half the debugging burden was the fragile embodied human simulator (`qwen35-9b-v6pd`). In Mode 2, *our trained policy IS the embodied agent*, so every improvement directly moves physical task success, preemption latency, and safety with clean credit assignment. |
| **2** | **Voice-Only Human vs Two-Body Embodied Human** | **Keep the Mode-2 human voice-only** for core v2; defer a lightweight **kinematic/scripted human avatar** (rendered bystander/obstacle, no second manipulating agent) until after RL beats baselines in sim. | Full two-body co-manipulation requires rewriting Isaac Sim's single-body physics, IK, nav-grid, dual RTX rendering (2× cost), and all TaskPack evaluators — too large in scope and confounds assistant evaluation. A kinematic avatar later closes the "person-in-frame is OOD" visual/obstacle shift at ~10% of the cost. |
| **3** | **Sim-to-Real Observation & Action Interface** | **Pure egocentric RGB + live voice + ID-free natural-language skills** (`pick("red mug")`, `place("on counter")`, `go_to("silver cart")`, `turn(...)`, `look_at(...)`, `stop`, `speak(...)`, `done`). **Zero** simulator object lists or `<item_N> (1)` handles in policy prompt/output. | Humanoid hardware access is confirmed (exact platform TBD before Sub-step 4.2). This ID-free NL skill "waist" acts as an asynchronous **full-duplex System-2 interface** that can drive either scripted nav/grasp primitives or a lightweight language-conditioned **System-1 continuous-action VLA** (e.g., 50M–3B at 20–200 Hz) with hard real-time `stop()` hold/retract preemption and System-2 mid-action visual supervision for completion/stall detection. Training on `<item_N> (1)` causes simulator-ID memorization and kills zero-shot transfer. |
| **4** | **Policy Backbone & Voice Boundary** | **Phases 1.4 → 2.3 (locked):** Cached `Qwen3.5-9B` with **frozen vision encoder + LoRA** on plugged-in streaming Whisper ASR / Kokoro TTS (~140–350ms TTFT on L40S, preserving raw `audio_wav_b64` / `audio_only` hooks). **Phase 2 → 3 Native Audio-Vision Omni Spike (Sub-step 3.2, 1-day L40S check):** Benchmark **`MiniCPM-o 4.5` (~9B dense)** first and **`Qwen3-Omni-30B-A3B` Thinker** second (`MiniCPM-o 5.5` 35B-A3B / `Qwen2.5-Omni-7B` secondary) using **native audio+vision input (`--audio-boundary-mode audio_only` raw WAV + egocentric RGB) + text `<action>`/`<speak>` output via Kokoro**. **Go/no-go rule:** Switch to the native audio-vision Thinker ONLY if it co-hosts cleanly with Isaac Sim on 1× L40S at **≤400ms TTFT** and LoRA-trains cleanly; otherwise remain on `Qwen3.5-9B` + Whisper/Kokoro. **Teacher:** Frontier/larger models (e.g., `GPT 6.3 Astra`) for SFT/DAgger distillation and initial supervisor calibration. **Human supervisor:** Off-the-shelf local VLMs across diverse personas (NO human LoRA unless GAUGE fidelity calibration fails). | In full-duplex embodied control, **latency IS policy quality**: `9B` runs at ~140–350ms TTFT on a single L40S/robot GPU for real-time safety stops. Larger dense models (e.g., 27B) add 1–3s+ latency, multiply RL cost, and won't fit locally on robot hardware; only scale dense params if `9B` saturates *after* RL rewards and loop are proven. Native audio-vision Thinker input + text `<action>`/`<speak>` via Kokoro captures ~90% of omni benefits (kills Whisper ASR lag and perceives vocal urgency/prosody/overlap) without multi-stage `vLLM-Omni` Talker RL overhead. Frozen vision encoder preserves zero-shot real-world camera/lighting generalization. Mode-2 human only speaks natural language (no `<action>` grammar), so off-the-shelf VLMs + diverse personas avoid overfitting to one human style. |
| **5** | **Task Suite & Train/Eval Split** | **Train (SFT/DAgger/RL):** Existing 59 short-horizon TaskPacks (`NARRATE`: 20, `FIND`: 17, `WATCH`: 22) run **headless** with a fast local vLLM supervisor (no 3–5s API RTT or video encoding during rollouts). **Held-out OOD Eval:** `ORCHESTRATE` (16), `GUIDE` (26), `ASK` (19), plus unseen personas & unseen supervisor models. | `benchmark/tasks/manifest.json` already contains 120 TaskPacks — no new task generator is needed to start. Short-horizon families keep RL rollout time tractable (~2–5 min/ep headless vs 30–90 min on `ASK`). Confirmed humanoid access (mobile egocentric camera + navigation + standing manipulation) matches the existing Isaac Sim suite directly, so no custom tabletop-arm task branch is needed. |
| **6** | **Training Loop & Realism Sequencing** | **Latency- & Staleness-Aware Asynchronous RL:** Frontier-teacher SFT → DAgger on student rollouts → Iterative batched GRPO/DPO (`K=4–8` parallel headless Slurm rollouts/task, 2–4 outer rounds) with **randomized inference/speech latency jitter**, **staleness-aware credit assignment**, and **speed–safety Pareto rewards** (early safety-stop vs. premature stop, mid-motion self-preemption); ablated against turn-based RL and single-supervisor RL, and evaluated for cross-latency transfer across onboard, LAN, and cloud RTT regimes. **Realism gate:** (1) Harden ID-free Mode 2 & prove baseline gap on clean audio first → (2) add multi-voice + background noise + streaming ASR-error augmentation before SFT/RL → (3) defer kinematic human avatar until RL beats sim baselines. | Asynchronous Slurm rollout batches match Isaac Sim's multi-minute episodes cleanly without brittle live-sim-inside-trainer coupling. Explicitly training over randomized latency and action staleness turns full-duplex timing from an engineering wrapper into a core algorithmic contribution that generalizes across deployment latency regimes. Gating realism upgrades avoids Trap #3 (spending weeks on sim polish before proving the core research signal). |

---

## 2. Known Research Traps & Mandatory Guardrails

1. **"Just SayCan / VLM-over-skills (2022)" Trap:**
   - *Guardrail:* Never optimize only for turn-based task success. Every benchmark table, reward function, and real-world demo must spotlight **asynchronous full-duplex capabilities** where turn-based VLMs demonstrably fail: mid-motion preemption (`stop`/replan mid-walk or mid-grasp), safety-stop reaction latency, acting while streaming speech, barge-in/talk-over hygiene, and knowing when *not* to speak.
2. **Sim-to-Real Claim Overreach Trap:**
   - *Guardrail:* Frame zero-shot transfer honestly as transferring a **full-duplex System-2 embodied interaction & skill-control policy** onto the humanoid's System-1 continuous-action VLA / perception & skill stack, benchmarked apples-to-apples against turn-based and untuned frontier VLMs on the exact same real hardware.
3. **Over-Engineering Before Proving Signal Trap:**
   - *Guardrail:* Do not build audio augmentation, RL loops, or kinematic avatars before Phase 2 proves a clear, statistically grounded baseline gap between turn-based / untuned `Qwen3.5-9B` / frontier duplex policies on Mode 2.
4. **Supervisor Reward Hacking Trap:**
   - *Guardrail:* Never run RL against a single fixed supervisor model/persona or rely solely on an LLM judge. Use **verifiable simulator/physics rewards** (sub-goal completion, safety-stop compliance latency, mid-action preemption latency, forbidden-action avoidance, redundant-speech/talk-over penalty) across **≥2 distinct supervisor models + multiple personas**, and evaluate on held-out unseen supervisors/personas + real humans.

---

## 3. Ensuring Real Human Fidelity with Mode-2 Supervisor VLMs

We **never assume** an off-the-box local VLM ranks assistants the way real humans do. Fidelity is enforced through a 4-pillar empirical protocol using `scripts/evaluate_human_fidelity.py`:

1. **Pillar 1 — Two-Stage Reference Anchor (Frontier Teacher Unblocks SFT/DAgger; Real-Human Anchor Hard-Gates RL):**
   - **Stage A — Frontier-teacher anchor (unblocks Sub-steps 3.2–3.4):** Run a frontier API teacher supervisor (e.g., `GPT 6.3 Astra`) across the **3–4 assistants of clearly spaced quality** (strong frontier duplex, untuned `Qwen3.5-9B`, slow/high-latency duplex, and turn-based baseline) so SFT and DAgger can proceed without waiting on human availability.
   - **Stage B — Real-human anchor (HARD GATE before Sub-step 3.5 RL):** Prepare and run a ready `interactive_human` session for **15–25 short Mode-2 episodes** (~1–2 min each, ~30 min total) across the same 3–4 reference assistants. **Online RL (Sub-step 3.5) MUST NOT launch** until the local supervisor pool passes Pillar 2 GAUGE fidelity ($\rho \ge 0.85$, calibrated ΔMCR & mid-action barge-in timing) against this real-human anchor.
   - Record reference assistant rankings, task completion, mid-action barge-in timing, utterance length, and safety-stop rates for both anchors.
2. **Pillar 2 — Quantitative Fidelity Gate (`scripts/evaluate_human_fidelity.py`):**
   Evaluate candidate local supervisor VLMs (e.g., `Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen2.5-VL-32B`) + persona prompts on the exact same 3–4 reference assistants against the frontier teacher first (`GPT 6.3 Astra`), then re-verify against the real-human anchor once collected:
   - **Rank-order preservation (GAUGE):** Spearman ρ / Kendall τ vs reference (`ρ ≥ 0.85`, zero rank inversions between strong vs broken/slow assistants).
   - **Outcome calibration:** ΔMCR and safety-violation rate MAE tightly aligned with the reference (rejects overly passive "yes-man" supervisors and overly harsh ones).
   - **Duplex behavioral dynamics:** Mid-action barge-in rate & latency (does it interrupt *before* a mistake completes, rather than politely waiting until after?), words/utterance, speech/silence ratio.
   - **Protocol & observability hygiene:** `_KEY_LEAK_RE == 0` (zero simulator ID / private-goal leaks), zero out-of-view hallucinations.
3. **Pillar 3 — Anti-Reward-Hacking Diversity:**
   - During SFT/DAgger/RL, rotate across **≥2 supervisor model checkpoints + multiple personas** (e.g., `safety_stepper`, `speed_demon`, `classic_novice`).
   - Hold out at least **≥1 unseen supervisor model family + ≥2 unseen personas** strictly for final OOD evaluation.
4. **Pillar 4 — Conditional Escalation Ladder:**
   - If out-of-the-box local VLMs pass Pillars 1–2 → keep them unfinetuned (cheaper, broader diversity).
   - If they fail a specific metric (most common: excessive politeness / delayed mid-action stops) → (a) tighten persona & urgency prompts and re-audit, (b) evaluate a stronger local VLM (`27B`/`32B`), (c) only if still failing Pillars 1–2, run targeted LoRA SFT on the real-human + frontier-teacher supervisor transcripts.

---

## 4. Mandatory Two-Pass Verification Gate (Applies to EVERY Sub-Step)

**HARD RULE:** Never move to the next sub-step or phase just because unit tests pass or a job exited `0`. Every sub-step below MUST pass ALL four gates in order:

1. **Gate A — Real-Boundary Tests:** Pass full test suite in **both** host Python and `/mmfs1/gscratch/krishna/dan29/bin/isaac-python-5.1` container (with `APPTAINERENV_TMPDIR=/tmp`, `APPTAINERENV_PYTHONPATH="$PWD"`, proxy vars unset, `/mmfs1/gscratch/krishna/dan29/bin` on `PATH`), testing real integration boundaries (real `IOCapture`, real `SimClock`, real `ffmpeg` where applicable, real CLI passthrough).
2. **Gate B — Fresh Live Execution:** Run fresh live outputs/rollouts/training artifacts for the exact sub-step on target hardware (`cse/gpu-l40s` or validated GPU partition). Never inspect stale pre-fix outputs.
3. **Gate C — Two Independent Adversarial Audits (in Parallel):**
   - **Independent Auditor #1 (Traces, Harness, Protocol, Metrics / Training Data & Rewards):** Fresh `self` subagent (read-only) inspecting all JSON logs, `io_capture`, prompts, state transitions, timing invariants, and hunting openly for any unintended bug.
   - **Independent Auditor #2 (A/V, CFR, AAC PTS, Subtitles / Independent Full-Stack or Distribution Forensics):** Second fresh `self` subagent (read-only) independently auditing A/V sync (`ffmpeg -f framecrc`, `volumedetect`, SRT↔VTT) + full-stack trace/data lookover.
4. **Gate D — Zero-Bug Loop:**
   - If **EITHER** auditor finds **ANY** genuine bug (excluding explicitly documented out-of-scope upstream simulator physics contracts):
     1. Fix the root cause cleanly (minimal targeted diff).
     2. Add a real-boundary regression test that fails without the fix and passes with it.
     3. Re-pass Gate A (host + `isaac-python-5.1` + real `ffmpeg`), commit & push.
     4. **Rerun fresh live outputs (Gate B)** and **restart BOTH independent audits from scratch (Gate C)**.
   - Advance to the next sub-step **ONLY** after **two consecutive independent audits on the freshest batch report 0 genuine bugs**. Never advance prematurely.

---

## 4.1 Mandatory Step-by-Step User Reporting Protocol

At **every step and sub-step transition** (start, major audit result, bug-loop rerun, and completion), post a **precise, concise, at-a-glance update** (3–5 lines max — no walls of text, no filler) in this format:

```text
[Sub-step X.Y — <Short Title>] <STATUS: IN_PROGRESS | AUDITING | FIXING | DONE>
- Done/Verified: <1 crisp line: key result, test counts, or audit verdict>
- Issues/Bugs: <"None" or concise count + 1-line root cause>
- Next: <exact next action / sub-step>
```

Keep each line scannable so the user can tell immediately where we are, whether a gate passed or looped, and what is running next.

---

## 5. Granular Phase & Sub-Step Breakdown

### Phase 0 — Certify Shared v2 Full-Duplex Engine (Close Out Mode 1)
*Goal: Certify shared `SimClock`, streaming speech, barge-in, talk-over, `IOCapture`, and 12 fps CFR A/V muxing bug-free before pivoting 100% to Mode 2.*

- **Sub-step 0.1 — Complete & Dual-Audit `v2_realtime_av_364e642` (8/8 shards)** *(IN PROGRESS)*
  - **Scope:** Monitor jobs `44998446`, `44998453`–`44998459` on `cse/gpu-l40s` (`lun_NARRATE`, `sol_ASK`, `sol_NAR`, `sol_ORC`, `sol_FIN`, `sol_WAT`, `lun_GUI`, `sol_GUI`).
  - **Two-Pass Gate:** Run two fresh independent audits on all 8 runs (`scripts/audit_v2_batch.py` + independent trace/harness & `ffmpeg` CFR/AAC/SRT↔VTT forensics). Loop fixes + fresh rerun until **0 genuine v2 bugs** across both audits.
- **Sub-step 0.2 — Deliver Verified Mode-1 AV Videos & Freeze Mode 1**
  - **Scope:** Copy the 8 verified `v3_*.mp4` files to the conversation artifact directory, update `v2_batch4_videos.md`, and freeze Mode-1-only human tuning.
  - **Two-Pass Gate:** Verify all 8 copied MP4s are readable, non-corrupt (`ffmpeg -i` + size match), and links resolve cleanly.

---

### Phase 1 — Embodiment-Agnostic, ID-Free Mode-2 Interface
*Goal: Strip all simulator-only object lists and `<item_N> (1)` handles from Mode-2 assistant I/O so the policy operates strictly on egocentric RGB + voice + natural-language skills.*

- **Sub-step 1.1 — Mode-2 Codebase Audit & ID-Free NL Skill Spec**
  - **Scope:** Deep read of `_run_embodied_assistant_episode` (`simulator/interaction/episode_loop.py`), `_embodied_assistant_messages` / `_parse_embodied_assistant` (`simulator/interaction/agent_protocol.py`), `scripts/v2_mode2_shard.sh`, and Mode-2 tests (`simulator/tests/test_embodied_assistant.py`). Document every remaining sim-only artifact (`_objlist_block`, `<item_N>` handles, `held` IDs, `last_cmd_error` IDs, `preempted_walk` IDs) and lock exact NL skill schema (`go_to`, `pick`, `place`, `open`, `close`, `look_at`, `turn_left`, `turn_right`, `forward`, `look_around`, `stop`, `speak`, `done`).
  - **Two-Pass Gate:** Two independent read-only spec/code audits confirming zero overlooked sim-ID leak paths in prompts, error messages, preemption notices, or `IOCapture` logs.
- **Sub-step 1.2 — Sim-Side Open-Vocab NL Grounding Resolver**
  - **Scope:** Implement an ID-free resolver (`simulator/interaction/nl_grounding.py` or equivalent module) that maps assistant NL target descriptions (e.g., `"red mug"`, `"silver cart"`) onto currently **visible** simulator entities using `object_desc` + visibility metadata (mirroring a real robot's open-vocab detector), returning realistic ID-free errors when unseen (`"I don't see 'red mug' right now"`) or ambiguous (`"Multiple matching mugs are visible; specify which one"`). Sanitize `held`, `last_cmd_error`, and `preempted_walk` to natural-language descriptions (zero `<item_N>` tokens).
  - **Two-Pass Gate:** Host + `isaac-python-5.1` unit/integration tests covering exact match, synonym/partial match, unseen target rejection, ambiguity error, and zero `<item_N>` leakage anywhere in prompt/error strings; dual independent code + test audit.
- **Sub-step 1.3 — Wire `--assistant-object-interface nl_id_free` & Explicit `stop` Preemption**
  - **Scope:** Wire `--assistant-object-interface nl_id_free` (default for Mode 2) into `_embodied_assistant_messages`, `_parse_embodied_assistant`, and `_run_embodied_assistant_episode`, including clean mid-motion `stop`/cancel handling, streaming supervisor voice/barge-in/talk-over, and `IOCapture` provenance. Preserve backwards compatibility for any legacy tests/flags.
  - **Two-Pass Gate:** Full host + `isaac-python-5.1` test suite + dry-run CLI passthrough of `scripts/v2_mode2_shard.sh`; dual independent code + integration-boundary audit.
- **Sub-step 1.4 — Single-Task Live GPU Preflight (ID-Free Mode 2)**
  - **Scope:** Run 1–2 short live Isaac Sim Mode-2 episodes (`NARRATE-12801` + `WATCH-14014` with `safety_stepper`) on GPU with full AV recording.
  - **Two-Pass Gate:** Two independent audits verifying zero `<item_N>` leaks in assistant prompts/outputs/errors, clean NL target resolution, working mid-motion preemption, 0 `capture_errors`, true 12 fps CFR + exact `1024` AAC PTS + 100% SRT↔VTT. Fix & rerun until 0 bugs.

---

### Phase 2 — Harden Mode 2, Validate Supervisor Fidelity & Prove Baseline Gap
*Goal: Certify Mode 2 bug-free at batch scale, prove headless rollout speed supports RL, verify local supervisor GAUGE fidelity, and establish a clear turn-based vs duplex baseline gap.*

- **Sub-step 2.1 — Representative Live Mode-2 Batch & Zero-Bug Double Audit**
  - **Scope:** Run a representative 6–8 episode Mode-2 batch across short-horizon families (`NARRATE`, `FIND`, `WATCH`) and multiple personas (`safety_stepper`, `speed_demon`, `classic_novice`) with full AV recording.
  - **Two-Pass Gate:** Two independent full-stack + A/V/CFR/AAC/SRT audits across all runs. Fix every surfaced Mode-2 bug, add regression tests, rerun fresh batch, and repeat until **2 consecutive independent audits report 0 genuine bugs**.
- **Sub-step 2.2 — Headless Rollout Throughput Optimization & Benchmark**
  - **Scope:** Measure wall-clock time breakdown (Isaac startup, physics/render, local vLLM supervisor, TTS/ASR, disk I/O) on headless Mode-2 runs (`--video-mode off`, local vLLM supervisor on GPU). Implement safe speedups (e.g., skipping video/PNG encoding & `IOCapture` disk dumps during RL rollouts, persistent Isaac worker across episodes if not already batched, optimal tick cap) without altering physics or duplex timing semantics. Target: **≤2–5 min/episode headless** on L40S.
  - **Two-Pass Gate:** Verify headless vs recorded runs produce identical timing/eval semantics (zero dropped checks, zero metric drift); dual independent audit of timing logs and parity tests.
- **Sub-step 2.3 — Mode-2 Baseline Matrix (Proving the Research Signal)**
  - **Scope:** Evaluate 3–4 spaced assistants on a fixed Mode-2 validation subset (short-horizon + held-out sample):
    1. Frontier VLM — **full-duplex** (upper reference / teacher candidate)
    2. Frontier VLM — **turn-based ablation** (no mid-motion preemption / no streaming barge-in)
    3. Untuned `Qwen3.5-9B` — **full-duplex** (student starting point)
    4. Untuned `Qwen3.5-9B` — **turn-based**
  - **Metrics (report n & variance across seeds):** Task completion, safety-stop compliance rate, mid-action preemption latency (s), forbidden-action rate, redundant talk-over rate, valid NL-grounding rate.
  - **Two-Pass Gate:** Two independent audits confirming fair apples-to-apples configs, zero eval-leak bugs, and a clear, measurable gap justifying SFT+DAgger+RL.
- **Sub-step 2.4 — Frontier-Teacher Calibration (`GPT 6.3 Astra`) + Real-Human Anchor Prep (Hard-Gates RL)**
  - **Scope:** Calibrate candidate local VLM supervisors (`Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen2.5-VL-32B`) first against a **frontier API teacher supervisor (e.g., `GPT 6.3 Astra`)** across the 3–4 reference assistants from 2.3 using `scripts/evaluate_human_fidelity.py` (Spearman ρ / Kendall τ, ΔMCR, mid-action barge-in latency, `_KEY_LEAK_RE == 0`). Execute Pillar 4 escalation ladder only if out-of-the-box VLMs fail the fidelity bar. Lock the provisional **train supervisor pool (≥2 models + personas)** and **held-out eval supervisor + personas** so **SFT/DAgger (Sub-steps 3.2–3.4) proceed without stalling**. Simultaneously prepare the ready `interactive_human` session (15–25 short Mode-2 episodes, ~30 min total) — **completing and passing Pillar 2 against this real-human anchor is a HARD GATE before Sub-step 3.5 RL launches**.
  - **Two-Pass Gate:** Two independent audits of calibration scripts, split hygiene (zero train/eval leakage), and frontier-calibrated GAUGE/fidelity metrics — followed by the same 2-pass audit on the real-human anchor episodes prior to Sub-step 3.5 RL.

---

### Phase 3 — Audio Augmentation + SFT → DAgger → Batched Iterative RL
*Goal: Train `Qwen3.5-9B` (frozen vision encoder + LoRA) to beat turn-based and base `Qwen3.5-9B` baselines (and approach/beat frontier teacher) across unseen tasks, personas, and supervisors.*

- **Sub-step 3.1 — Multi-Voice, Background-Noise & Streaming-ASR Error Augmentation**
  - **Scope:** Add configurable audio augmentation on the Mode-2 supervisor→assistant voice boundary: multiple Kokoro voices + speaking speeds (`0.8×–1.25×`), realistic room/ambient noise mixing (controlled SNR), random mid-sentence hesitation/pause jitter, and real streaming Whisper ASR transcripts (including partial/cut-off prefixes). Verify zero impact on deterministic clean-eval mode when disabled.
  - **Two-Pass Gate:** Real `ffmpeg`/audio/ASR unit & container tests + live Mode-2 noisy-audio preflight; two independent audits checking SNR bounds, clean ASR/transcript logs, and zero audio corruption or timing drift.
- **Sub-step 3.2 — Frontier-Teacher Mode-2 Trajectory Collection, Dataset Curation & Pre-SFT Visual Gate**
  - **Scope:** Run the 1-day Phase 2 → 3 native audio-vision omni feasibility spike on 1× L40S: benchmark **`MiniCPM-o 4.5` (~9B dense)** first and **`Qwen3-Omni-30B-A3B` Thinker** second (`MiniCPM-o 5.5` 35B-A3B / `Qwen2.5-Omni-7B` secondary) using **native audio+vision input (`--audio-boundary-mode audio_only` raw WAV + egocentric RGB) + text `<action>`/`<speak>` output via Kokoro**. **Go/no-go rule:** adopt the native audio-vision Thinker ONLY if it co-hosts cleanly with Isaac Sim at **≤400ms TTFT** and LoRA-trains cleanly; otherwise keep `Qwen3.5-9B` + Whisper/Kokoro. Collect filtered Mode-2 trajectories across the 59 train TaskPacks (`NARRATE`/`FIND`/`WATCH`) using the train supervisor pool + audio augmentation. Build Mode-2 SFT dataset builder (`scripts/build_mode2_sft_dataset.py` with Tinker/LlamaFactory export) ensuring: strictly ID-free RGB + voice/audio + NL skill format, frozen vision encoder config, zero `<item_N>` leaks, balanced mix of silent/speak/stop/preempt/clarify turns.
  - **HARD USER GATE (Pre-SFT Trajectory Inspection):** Before launching Sub-step 3.3 SFT, present curated Mode-2 trajectories + synced A/V videos (both zero-shot student and frontier teacher) to the user for visual inspection and **explicit sign-off**.
  - **Two-Pass Gate:** Two independent data-quality audits on the built JSONL/parquet shards (schema check, image path/count integrity, 0 `<item_N>` leaks, turn-type balance, train/held-out task ID disjointness) + explicit user sign-off on inspected trajectories/videos.
- **Sub-step 3.3 — Stage 1: SFT LoRA (Frozen Vision Encoder), Warm-Start Sweep & Eval**
  - **Scope:** Run a structured **SFT hyperparameter & training-config sweep** on a train/validation split (coordinate sweep / compact grid, not blind brute force) to find the best warm-start recipe for DAgger/RL: **learning rate & scheduler**, **LoRA rank/alpha & target modules** (LLM-only vs. LLM + multimodal projector, vision encoder frozen), **epochs / effective batch size**, **assistant-turn loss masking & `<action>`/`<speak>` weighting**, and **frame/context window cap**. Log every run's exact command, config, seed, git SHA, checkpoint path on scratch, and validation metrics (including failed/diverged runs transparently). Select the best warm-start checkpoint strictly by validation metrics (never held-out OOD test splits), then run multi-seed eval on held-out tasks + unseen personas/supervisors.
  - **Two-Pass Gate:** Two independent audits of the full sweep table & validation selection (zero test-split leakage), training logs, checkpoint serving latency (TTFT target ≤400ms on L40S), and full eval traces (0 harness/format bugs, real gain over untuned student baseline).
- **Sub-step 3.4 — Stage 2: DAgger Rollouts & Retraining**
  - **Scope:** Roll out the SFT `Qwen3.5-9B` student in Mode 2 to surface on-policy compounding errors (missed mid-action stops, grounding retries, talk-over loops); query frontier teacher for corrective labels on visited student states (`collect_dagger_labels.py` adapted for Mode 2); retrain LoRA and evaluate.
  - **Two-Pass Gate:** Two independent audits of DAgger label alignment, zero leakage from held-out splits, and multi-seed eval traces vs SFT.
- **Sub-step 3.5 — Stage 3: Latency- & Staleness-Aware Asynchronous RL (GRPO / DPO, 2–4 Rounds)**
  - **HARD USER GATE (Pre-RL Real-Human Fidelity):** Before launching Round 1 of RL, the `interactive_human` real-human anchor (15–25 short Mode-2 episodes, Sub-step 2.4) MUST be collected and pass Pillar 2 GAUGE fidelity ($\rho \ge 0.85$, calibrated ΔMCR and mid-action barge-in timing) against our local supervisor ensemble.
  - **Scope:** Implement verifiable Mode-2 composite reward function (task sub-goal completion + safety-stop compliance + speed–safety Pareto preemption-latency bonus − premature-stop penalty − forbidden-action penalty − redundant-speech/talk-over penalty). Per round: launch `K=4–8` parallel headless Slurm rollouts per training task across randomized train supervisors/personas/audio-noise **with randomized inference/speech latency jitter** → apply **staleness-aware credit assignment** (crediting/penalizing decisions relative to observation/action staleness and mid-motion self-preemption) → audit reward distribution & check for reward hacking → run batched GRPO/DPO LoRA update (frozen vision encoder) → evaluate on held-out OOD families (`ORCHESTRATE`/`GUIDE`/`ASK`) + unseen personas + unseen supervisor model **plus cross-latency transfer across onboard, LAN, and cloud RTT regimes**. Include ablations vs. **turn-based RL** and **single-supervisor RL** to isolate the latency-aware & anti-gaming contributions.
  - **Two-Pass Gate (PER RL ROUND):** Two independent audits of rollout validity, reward-hacking diagnostics (e.g., silent-stalling, premature `$done$`, spamming `stop`), latency-transfer curves, and held-out OOD eval metrics before launching the next round.

---

### Phase 4 — Real-World Zero-Shot Transfer Preparation & Deployment
*Goal: Close remaining sim-to-real visual gap (if needed) and evaluate the trained Mode-2 checkpoint zero-shot on real hardware.*

- **Sub-step 4.1 — Kinematic Human Avatar (High-Priority for Humanoid Deployment)**
  - **Scope:** High-priority before real-world humanoid demos/evals (a mobile humanoid operating around real humans will encounter people in-frame and near its nav path), while still deferred until after Phase 3 RL beats sim baselines: add a static/waypoint-walking kinematic human avatar to a fraction of Mode-2 Isaac Sim scenes as a rendered visual/nav obstacle (still voice-only supervisor), run a short LoRA fine-tune/eval round, and verify zero regression on empty-room tasks.
  - **Two-Pass Gate:** Two independent audits of live rendered scenes/AV videos (avatar visibility, collision sanity, CFR/A/V sync) and eval metrics.
- **Sub-step 4.2 — System-2 → System-1 Continuous-VLA Bridge & Live Mic/Speaker**
  - **Scope:** Write the thin humanoid adapter connecting our full-duplex System-2 `Qwen3.5-9B` policy to a lightweight language-conditioned **System-1 continuous-action VLA** (for fine-grained manipulation) + locomotion controller, plus live streaming microphone ASR & TTS playback: (a) deterministic prompt/skill mapper translating canonical NL skill calls (`go_to`, `pick`, `place`, `open`, `close`, `stop`, `speak`) to System-1's expected language prompt templates, (b) immediate `stop()` preemption triggering System-1 hold/retract and active-goal swap without retraining System 2, (c) System-2 mid-action visual polling (`--assistant-poll-interval-s`) to detect System-1 completion or stalls (training on stalled/partial-progress states during Phase 3 DAgger/RL), and (d) locking non-blocking hardware details before 4.2 (exact humanoid platform & APIs, onboard vs tethered LAN GPU inference + head-camera height/FOV/resolution/mic-speaker setup, and safe real-user eval tasks). Verify hard real-time `stop()` preemption latency end-to-end on hardware.
  - **Two-Pass Gate:** Two independent audits (dry-run mock hardware + recorded real-robot smoke logs/video) checking end-to-end latency, safety-stop cutoff, and zero prompt/format mismatch vs sim.
- **Sub-step 4.3 — Zero-Shot Real-World Benchmark Evaluation**
  - **Scope:** Evaluate the sim-trained `Qwen3.5-9B` checkpoint **zero-shot** (no real-world fine-tuning) against turn-based and untuned VLM baselines on matched real-world interactive tasks (mid-action safety stops, mid-execution goal changes, ambiguous object clarification, talk-over) with real human users.
  - **Two-Pass Gate:** Two independent audits of logged real-world episodes, timing metrics, and statistical significance (`n` and variance reported; all failed runs reported transparently).

---

## 6. Operational & Engineering Constraints (Always Enforced)

- **Compute & Storage (Hyak):** Use scratch storage (`/mmfs1/gscratch/cse/dan29/...` and `TMPDIR=/tmp`) for all runs, checkpoints, datasets, and logs — never home or repo. Use dedicated `cse/gpu-l40s` (non-preemptible) when `ckpt-all` or `krishna` is congested (note: verify node RAM before targeting `rtx6k`). Never cancel, modify, or requeue Slurm jobs not launched in the current session.
- **Evaluation Integrity:** Never modify evaluation code, metrics, or held-out test splits unless explicitly requested by the user. Always record command, config, seed, git commit, and output path. Report every failed or diverged run transparently; never claim improvements from a single seed (report `n` and variance).
- **Git Hygiene:** Commit after every self-contained, verified sub-step (`davidan03` + `Co-authored-by: Antigravity <antigravity@google.com>`), stage only modified files (never `git add -A` / `git add .`), never commit data/checkpoints/logs, push to `origin/feat/latency-and-audio`.

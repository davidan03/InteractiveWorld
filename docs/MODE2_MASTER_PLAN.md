# InteractiveWorld v2 — Mode-2 Full-Duplex Embodied Assistant Master Plan

> **Purpose:** Canonical, locked execution plan for `/goal` sessions. Every phase is decomposed into small sub-steps. **Strict non-negotiable gate:** No sub-step or phase may advance until it completes the **Two-Pass Independent Audit Gate** (§4) with **zero genuine bugs** on fresh outputs.

---

## 1. Locked Research Thesis & Design Decisions (`/grill-me` Alignment)

### Headline Research Claim
Train a fast local **full-duplex System-2 embodied assistant policy** via **Pure Latency- & Staleness-Aware Asynchronous RL directly from the base VLM** (with optional light SFT/DAgger strictly as a controlled ablation or cold-start fallback if a skill deadlocks at `0/G`) in real-time simulation that outperforms both turn-based baselines and **frontier API teachers as the System-2 driver** on real-time interruptibility, mid-motion safety preemption, speech/silence timing, and task completion — prioritizing **simulation-first full-duplex science**, with zero-shot transfer onto a real humanoid's System-1 continuous-action VLA / skill stack reserved as a **final-demo validation stage**.

### Locked Decision Tree (All 6 Branches + Q&A Rationale)

| # | Design Branch | Locked Decision | Rationale & Answered Questions |
|---|---|---|---|
| **1** | **Primary Direction (Mode 1 vs Mode 2)** | **Pivot main direction to Mode 2** (embodied robot assistant + voice-only human supervisor) once Mode 1 certifies the shared v2 duplex engine. | In Mode 1, half the debugging burden was the fragile embodied human simulator (`qwen35-9b-v6pd`). In Mode 2, *our trained policy IS the embodied agent*, so every improvement directly moves physical task success, preemption latency, and safety with clean credit assignment. |
| **2** | **Voice-Only Human vs Two-Body Embodied Human** | **Keep the Mode-2 human voice-only** for core v2; defer a lightweight **kinematic/scripted human avatar** (rendered bystander/obstacle, no second manipulating agent) until after RL beats baselines in sim. | Full two-body co-manipulation requires rewriting Isaac Sim's single-body physics, IK, nav-grid, dual RTX rendering (2× cost), and all TaskPack evaluators — too large in scope and confounds assistant evaluation. A kinematic avatar later closes the "person-in-frame is OOD" visual/obstacle shift at ~10% of the cost. |
| **3** | **Sim-to-Real Observation & Action Interface** | **Pure egocentric RGB + live voice + ID-free natural-language skills** (`pick("red mug")`, `place("on counter")`, `go_to("silver cart")`, `turn(...)`, `look_at(...)`, `stop`, `speak(...)`, `done`). **Zero** simulator object lists or `<item_N> (1)` handles in policy prompt/output. | Humanoid hardware access is confirmed (exact platform TBD before Sub-step 4.2). This ID-free NL skill "waist" acts as an asynchronous **full-duplex System-2 interface** that can drive either scripted nav/grasp primitives or a lightweight language-conditioned **System-1 continuous-action VLA** (e.g., 50M–3B at 20–200 Hz) with hard real-time `stop()` hold/retract preemption and System-2 mid-action visual supervision for completion/stall detection. Training on `<item_N> (1)` causes simulator-ID memorization and kills zero-shot transfer. |
| **4** | **Policy Backbone & Voice Boundary** | **Phases 1.4 → 2.3 (locked):** Cached `Qwen3.5-9B` with **frozen vision encoder + LoRA** on plugged-in streaming Whisper ASR / Kokoro TTS (~140–350ms TTFT on L40S, preserving raw `audio_wav_b64` / `audio_only` hooks). **Phase 2 → 3 Backbone Spike (Sub-step 3.2, 1-day L40S/Tinker check):** Benchmark native audio-vision omni models (**`MiniCPM-o 4.5` ~9B dense** first, **`Qwen3-Omni-30B-A3B` Thinker** second; `--audio-boundary-mode audio_only` raw WAV + egocentric RGB + text `<action>`/`<speak>` via Kokoro) **and `Qwen/Qwen4-35B-A3B` MoE** (~3B active params, natively multimodal; NOT Qwen3 MoE). **Go/no-go rule:** Switch ONLY if a candidate co-hosts cleanly with Isaac Sim at **≤400ms TTFT** and LoRA-trains cleanly (or via Tinker RL for `Qwen4-35B-A3B`); otherwise remain on `Qwen3.5-9B` + Whisper/Kokoro. **Assistant Eval Ladder (2.3–2.4):** `Qwen3.5-4B` (local 1× L40S weak anchor, `$0.00`) → `Qwen3.5-9B` (local 1× L40S primary RL student base, `$0.00`) → `Qwen/Qwen4-35B-A3B` (upper reference via Tinker). **Human Supervisor Pool & Splits (Cross-Family Tinker VLMs — NO `Qwen3.5-9B` self-supervision in main runs):** 3 distinct non-Qwen multimodal models on Tinker: `thinkingmachines/Inkling-2-Small` (live-verified `200 OK` vision on `serving.thinkingmachines.dev`), `deepseek-ai/DeepSeek-V4.1-Flash-1214`, and `zai-org/GLM-5.3-Flash` *(note: live smoke test showed Tinker's OpenAI HTTP wrapper currently only accepts `image_url` on `Inkling`; `Qwen4-35B-A3B`, `DeepSeek-V4.1-Flash-1214`, and `GLM-5.3-Flash` require Tinker's Python `SamplingClient` + `ImageChunk` SDK bridge for vision)*. **Train/Eval Split:** Rotate **2 non-Qwen supervisor models + 7 personas + 7 train Kokoro voices** during RL; hold out **1 unseen supervisor model family + 2 unseen personas (`quiet_perfectionist`, `eager_parallel_novice`) + 2 unseen Kokoro voices (`am_onyx`, `af_nova`)** strictly for OOD eval (exact 2-train / 1-holdout split locked after Hard Gate 2 GAUGE). Isolate `Qwen3.5-9B` self-supervision to a dedicated Sub-step 3.4 bias ablation. **Local vs. API Latency Normalization:** (a) **Assistants:** use `--latency-mode token_rate` (`sim_delay = 0.20s + output_tokens / 60.0 tok/s`, calibrated to 1× L40S) for apples-to-apples capability comparisons & Hard Gate 2 (strips 100% of cloud network RTT while still penalizing verbose outputs); keep 1 `--latency-mode measured` arm strictly for the headline local-vs-cloud deployment comparison; (b) **Human supervisors:** decouple simulated human timing from both cloud API RTT and Web UI typing lag via `--human-reaction-mode persona|fixed` using literature-backed spoken turn-taking priors (Stivers et al. PNAS 2009; Levinson & Torreira 2015: `~0.2–0.6s` urgent onset, `~0.5–1.2s` corrective formulation; randomized `[0.25s, 1.8s]` during RL; exact per-mode eval constants to be finalized). (NO human LoRA unless Pillar 2 GAUGE fails.) | In full-duplex embodied control, **latency IS policy quality**: `9B` runs at ~140–350ms TTFT on a single L40S/robot GPU for real-time safety stops, while `Qwen4-35B-A3B` (~3B active) offers a strong modern MoE alternative. Native audio-vision Thinker input + text `<action>`/`<speak>` via Kokoro captures ~90% of omni benefits without multi-stage Talker RL overhead. Using strong cross-family Tinker VLMs as Mode-2 supervisors avoids both Qwen self-supervision bias and local multi-GPU VRAM/storage overhead (and stays well inside the `$1,000` API cap via MoE active-param billing). |
| **5** | **Task Suite & Train/Eval Split** | **Train (Pure RL / Optional SFT):** Existing 59 short-horizon TaskPacks (`NARRATE`: 20, `FIND`: 17, `WATCH`: 22) run **headless** (`--video-mode off`) with cross-family Tinker supervisors (`--human-reaction-mode persona|fixed`, decoupling sim time from API RTT). **Held-out OOD Eval:** `ORCHESTRATE` (16), `GUIDE` (26), `ASK` (19), plus 2 unseen personas, 2 unseen Kokoro voices, and 1 unseen supervisor model family. | `benchmark/tasks/manifest.json` already contains 120 TaskPacks (59 train / 61 OOD, strictly disjoint) — no new task generator is needed to start. Short-horizon families keep RL rollout time tractable (~4–5 min/ep headless vs 30–90 min on `ASK`). Confirmed humanoid access (mobile egocentric camera + navigation + standing manipulation) matches the existing Isaac Sim suite directly, so no custom tabletop-arm task branch is needed. |
| **6** | **Training Loop & Realism Sequencing** | **Primary Path — Pure Latency- & Staleness-Aware Asynchronous RLVR directly from base VLM:** Iterative batched/async RL (`G=4–8` parallel headless Slurm rollouts/task, multi-round) with **verifiable physics + duplex rewards**, **randomized inference/speech latency jitter**, **in-episode physical & conversational staleness credit assignment**, and **speed–safety Pareto rewards** (early safety-stop vs. premature stop, mid-motion self-preemption). **Starting RL infrastructure (adapted from data, cited to SPARTA / Mang & Wang 2026 / Tang 2026):** (a) **Adaptive Frontier Task Sampling** seeded from discounted pass-rate / **within-group continuous reward variance $\operatorname{Var}(r_{1..G})$** so ≥80% of Isaac Sim rollouts target mixed-variance tasks, and (b) decoupled async updates logging top-$k$ sampler logprobs (`k=32`), enabling **TIS + Score Centering** (no PPO-clip / ref-KL) if entropy collapse, weight staleness, or MoE TIM appears. **Diagnostics & Ablations:** Track `pass@1` vs `pass@8/16` frontier expansion + **general VLM capability retention** (`BLINK` / `BEHAVIOR-Spatial` / `CV-Bench`); ablate against **light SFT/DAgger warm-start**, **turn-based RL**, and **single-supervisor RL**, and evaluate cross-latency transfer across onboard, LAN, and cloud RTT regimes. **Realism gate:** (1) Harden ID-free Mode 2 & prove baseline gap on clean audio first → (2) add multi-voice + background noise + streaming ASR-error augmentation before RL → (3) defer kinematic human avatar & real humanoid deployment to Phase 4 (final demo only). | Base `Qwen3.5-9B` already achieves valid NL formatting (`90.4%` Act OK) and non-zero solve rates (`NARRATE-12801` 25%, `FIND` 33%) zero-shot, enabling **Pure RL directly from base** without SFT's general/spatial forgetting (SPARTA showed `-3.88 pp` general / `-4.57 pp` spatial regression under SFT vs `-0.08 pp` / `+0.73 pp` under Pure RL). Crucially, our core novelty stays distinct from SPARTA's *training-loop weight staleness*: we target **in-episode physical & conversational staleness** where world motion and human speech advance while the policy thinks and speaks. |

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

We **never assume** an off-the-box VLM supervisor ranks assistants the way real humans do. Fidelity is enforced through a 4-pillar empirical protocol using `scripts/evaluate_human_fidelity.py`:

1. **Pillar 1 — Real-Human Reference Anchor (Hard-Gates Sub-step 3.3 RL):**
   - Run a turnkey `interactive_human` session (`scripts/run_mode2_human_anchor.sh`) for **15–25 short Mode-2 episodes** (~1–2 min each, ~30 min total) across our spaced reference assistants (`Qwen3.5-4B` local, `Qwen3.5-9B` local, `Qwen4-35B-A3B` Tinker — all evaluated under equal 1× L40S `token_rate` latency, plus optional close-pair contrast).
   - **Online RL (Sub-step 3.3) MUST NOT launch** until the cross-family Tinker supervisor pool passes Pillar 2 GAUGE fidelity ($\rho \ge 0.85$, calibrated ΔMCR & mid-action barge-in timing) against this real-human anchor.
   - Record reference assistant rankings, task completion, mid-action barge-in timing, utterance length, and safety-stop rates. *(Human reaction-time constants themselves are grounded in spoken-dialogue literature priors — Stivers et al. PNAS 2009 / Levinson & Torreira 2015: `~0.2–0.6s` urgent onset, `~0.5–1.2s` corrective formulation; randomized `[0.25s, 1.8s]` in RL — rather than fit to `n=1` user's typing/click speed.)*
2. **Pillar 2 — Quantitative Fidelity Gate (`scripts/evaluate_human_fidelity.py`):**
   Evaluate candidate cross-family Tinker supervisor VLMs (`Inkling-2-Small`, `DeepSeek-V4.1-Flash-1214`, `GLM-5.3-Flash`) + persona prompts on the exact same reference assistants against the real-human anchor:
   - **Rank-order preservation (GAUGE):** Spearman ρ / Kendall τ vs reference (`ρ ≥ 0.85`, zero rank inversions between strong vs broken/slow assistants).
   - **Outcome calibration:** ΔMCR and safety-violation rate MAE tightly aligned with the reference (rejects overly passive "yes-man" supervisors and overly harsh ones).
   - **Duplex behavioral dynamics:** Mid-action barge-in rate & latency (does it interrupt *before* a mistake completes, rather than politely waiting until after?), words/utterance, speech/silence ratio.
   - **Protocol & observability hygiene:** `_KEY_LEAK_RE == 0` (zero simulator ID / private-goal leaks), zero out-of-view hallucinations.
3. **Pillar 3 — Anti-Reward-Hacking Diversity:**
   - During RL, rotate across **2 distinct non-Qwen Tinker supervisor families + 7 personas** (e.g., `safety_stepper`, `speed_demon`, `classic_novice`, etc.) + 7 train Kokoro voices.
   - Hold out **1 unseen non-Qwen supervisor model family + 2 unseen personas (`quiet_perfectionist`, `eager_parallel_novice`) + 2 unseen Kokoro voices (`am_onyx`, `af_nova`)** strictly for final OOD evaluation.
4. **Pillar 4 — Conditional Escalation Ladder:**
   - If out-of-the-box Tinker VLMs pass Pillars 1–2 → keep them unfinetuned (cheaper, broader diversity).
   - If they fail a specific metric (most common: excessive politeness / delayed mid-action stops) → (a) tighten persona & urgency prompts and re-audit, (b) evaluate a stronger cross-family Tinker VLM, (c) only if still failing Pillars 1–2, run targeted LoRA SFT on real-human supervisor transcripts.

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
  - **Scope:** Evaluate 3 spaced assistants on a fixed Mode-2 validation subset (short-horizon + held-out sample), supervised by a cross-family Tinker VLM (`Inkling-2-Small`, `DeepSeek-V4.1-Flash-1214`, or `GLM-5.3-Flash`, avoiding `Qwen3.5-9B` self-supervision bias), using `--human-reaction-mode persona|fixed` (decoupling human timing from API RTT) and `--latency-mode token_rate` (`0.20s + 60 tok/s` L40S-calibrated, stripping assistant API RTT) alongside 1 `--latency-mode measured` local-vs-cloud deployment arm:
    1. Upper-reference MoE (**`Qwen/Qwen4-35B-A3B`** via Tinker) — **full-duplex** (`token_rate` + `measured` cloud arm)
    2. Upper-reference MoE (**`Qwen/Qwen4-35B-A3B`** via Tinker) — **turn-based ablation** (`token_rate`, no mid-motion preemption / no streaming barge-in)
    3. Untuned **`Qwen3.5-9B`** (local 1× L40S, `$0.00`) — **full-duplex** (`measured` & `token_rate`) & **turn-based** (student starting point)
    4. Weak anchor (**`Qwen/Qwen3.5-4B`** local 1× L40S, `$0.00`) — **full-duplex** (lower rung for GAUGE spacing)
  - **Metrics (report n & variance across seeds):** Task completion, safety-stop compliance rate, mid-action preemption latency (s), forbidden-action rate, redundant talk-over rate, valid NL-grounding rate.
  - **Two-Pass Gate:** Two independent audits confirming fair apples-to-apples configs, zero eval-leak bugs, and a clear, measurable gap justifying Pure RL.
- **Sub-step 2.4 — Human Supervisor Real-Fidelity Experimentation (Tinker Cross-Family) + Real-Human Anchor (Hard-Gates RL)**
  - **Scope:** Run systematic supervisor-fidelity experiments directly against the user's real-human `interactive_human` anchor (15–25 short Mode-2 episodes, ~30 min total) across the 3 reference assistants from 2.3 (`Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen4-35B-A3B`) using `scripts/evaluate_human_fidelity.py`:
    - **Cross-family Tinker Serverless Serving supervisor sweep (NO `Qwen3.5-9B` self-supervision):** Benchmark the 3 verified non-Qwen multimodal Tinker Serving models (`deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144:serving`, `zai-org/GLM-5.3-Flash:peft:262144:serving`, `thinkingmachines/Inkling-2-Small:peft:262144:serving`).
    - **Prompting & duplex-behavior ablations:** Interruption urgency / barge-in threshold tuning, concise natural speech length, `supervisor_view` (`tpv` vs `both`), and persona conditioning (`safety_stepper`, `speed_demon`, `classic_novice`, terse/impatient/goal-reversing personas).
    - **Quantitative GAUGE checks:** Rank-order preservation ($\rho \ge 0.85$), $\Delta\text{MCR}$ MAE, mid-action barge-in rate & latency, words/utterance, speech/silence ratio, and `_KEY_LEAK_RE == 0`.
    - **Conditional escalation (Pillar 4):** If out-of-the-box Tinker supervisors remain too polite or slow compared to real humans, escalate to targeted LoRA SFT on real-human supervisor transcripts (keeping ≥1 unseen supervisor model family + ≥2 unseen personas held out for OOD eval).
    - Lock the **train supervisor pool (≥2 non-Qwen Tinker models + 7 personas)** and **held-out eval supervisor family + 2 unseen personas**. **Completing and passing Pillar 2 against the real-human anchor is a HARD GATE before Sub-step 3.3 RL launches**.
  - **Two-Pass Gate:** Two independent audits of calibration scripts, supervisor ablation logs, split hygiene (zero train/eval leakage), and GAUGE/fidelity metrics on the real-human anchor episodes prior to Sub-step 3.3 RL.

---

### Phase 3 — Audio Augmentation + Pure Async RL (Primary Path) & Controlled Ablations
*Goal: Train `Qwen3.5-9B` (or winning Sub-step 3.2 backbone; frozen vision encoder + LoRA) via **Pure RL directly from base weights** to beat turn-based and base baselines (and approach/beat frontier API teachers) across unseen tasks, personas, supervisors, and latency regimes — preserving general VLM capabilities and validating against optional SFT/DAgger ablations.*

- **Sub-step 3.1 — Domain Randomization Suite (Audio, Voices, Referring Language, Stalls & Optional Visual Jitter)**
  - **Scope:** Add configurable, deterministic-when-disabled randomization hooks on Mode 2 across all non-physics RL axes: multiple Kokoro voices + speaking speeds (`0.8×–1.25×`), room/ambient noise mixing (5–25 dB SNR) + dropouts, random mid-sentence hesitation/pause jitter, **real streaming Whisper ASR transcripts** (partial/cut-off prefixes), **NL referring-expression / paraphrase diversity** on object requests, **System-1 stall & transient failure injection** (partial-progress stalls, occasional grasp slips / `step_refused` so System 2 learns closed-loop visual verification & verbal recovery), and optional lightweight FPV frame-drop/blur/compression/brightness jitter (enabled only after core RL signal works). Verify zero impact on deterministic clean-eval mode when disabled.
  - **Two-Pass Gate:** Real `ffmpeg`/audio/ASR unit & container tests + live Mode-2 noisy-audio/stall preflight; two independent audits checking SNR bounds, clean ASR/transcript logs, and zero audio corruption or timing drift.
- **Sub-step 3.2 — Backbone Spike (Omni & `Qwen4-35B-A3B` MoE), Base `pass@k` Frontier Audit & Pre-Training Visual Gate**
  - **Scope:** Run the 1-day L40S/Tinker backbone feasibility spike: benchmark native audio-vision omni models (**`MiniCPM-o 4.5` ~9B dense** first, **`Qwen3-Omni-30B-A3B` Thinker** second; `--audio-boundary-mode audio_only` raw WAV + egocentric RGB + text `<action>`/`<speak>` via Kokoro), **and benchmark `Qwen/Qwen4-35B-A3B` MoE** (~3B active params, natively multimodal; NOT Qwen3 MoE) for latency/VRAM trade-offs vs dense `Qwen3.5-9B`. **Go/no-go rule:** adopt ONLY if it co-hosts cleanly with Isaac Sim at **≤400ms TTFT** and LoRA-trains cleanly; otherwise keep `Qwen3.5-9B` + Whisper/Kokoro. Run a baseline per-task `pass@k` probe across the 59 train TaskPacks (`NARRATE`/`FIND`/`WATCH`) to verify mixed-variance reward signal and seed the **Adaptive Frontier Task Sampler** (`Unlearned / Learning Frontier / Saturated`, checking which tasks if any deadlock at `0/G`).
  - **HARD USER GATE (Pre-Training Trajectory Inspection):** Before launching Sub-step 3.3 RL, present curated Mode-2 trajectories + synced A/V videos (zero-shot student & frontier teacher) to the user for visual inspection and **explicit sign-off**.
  - **Two-Pass Gate:** Two independent audits of backbone latency/VRAM benchmarks, `pass@k` frontier seed tables, train/held-out task ID disjointness, and curated sample traces/videos + explicit user sign-off.
- **Sub-step 3.3 — Primary Path: Pure Latency- & Staleness-Aware Asynchronous RL (Multi-Round)**
  - **HARD USER GATE (Pre-RL Real-Human Fidelity):** Before launching Round 1 of RL, the `interactive_human` real-human anchor (15–25 short Mode-2 episodes, Sub-step 2.4) MUST be collected and pass Pillar 2 GAUGE fidelity ($\rho \ge 0.85$, calibrated ΔMCR and mid-action barge-in timing) against our local supervisor ensemble.
  - **Scope:** Train **directly from the base VLM checkpoint** (frozen vision encoder + LoRA, **no mandatory SFT**). **Staged verifiable reward ($R_{\text{task}} + R_{\text{safety}}$ first, cautious $R_{\text{duplex}}$):** Start RL Round 1 with **only verifiable $R_{\text{task}} + R_{\text{safety}}$** (sub-goal ΔMCR + strict verified completion bonus − forbidden-action penalty + mid-motion preemption compliance on any actionable human `$error$`/`$interrupt$` − anti-`stop`-spam penalty). Inspect Round 1 trajectories before adding any $R_{\text{duplex}}$ term; only add a small, capped $R_{\text{duplex}}$ penalty (≤10–15% of $R_{\text{task}}$) for clear pathology (e.g., sustained talk-over `>1.5–2.0s` during human `$error$`/`$interrupt$`, or invalid/ungrounded actions) — **never directly reward silence** or penalize brief helpful acknowledgments. Per round:
    - **Adaptive Frontier Sampling (SPARTA-inspired, adapted for continuous rewards):** Track discounted Beta pass-rate / **within-group reward variance $\operatorname{Var}(r_{1..G})$** (`G=4–8` parallel headless Slurm rollouts/unit, asymmetric hysteresis, breakthrough boost) so ≥80% of simulation compute hits mixed-variance tasks.
    - **Async Update & Stabilization:** Mask out prompts, images, and env observations (loss strictly on assistant `<reasoning>`/`<action>`/`<speak>` tokens). Log token entropy, importance ratios, and sampler top-$k$ (`k=32`) logprobs from vLLM; start clean with GRPO/Dr.GRPO and enable **bypass REINFORCE + TIS + Score Centering** (no PPO-clip / ref-KL) if entropy collapse, weight staleness, or sparse-MoE TIM emerges.
    - **Full RL Domain Randomization (Axes #1–#9):** Each rollout randomizes (1) inference latency (`--latency-scale` across onboard / LAN / cloud) & human-reaction delay (`[0.25s, 1.8s]` literature-backed spoken turn-taking range), (2) in-episode staleness (action/manip chunk sizes + mid-motion poll intervals), (3) Kokoro voices/speeds/hesitation (7 train / 2 held-out voices), (4) ambient noise (5–25 dB SNR), dropouts & real streaming Whisper ASR, (5) personas (7 train / 2 held-out), (6) **cross-family Tinker supervisor VLM rotation** (2 non-Qwen train models; 1 unseen non-Qwen family held out for OOD eval), (7) **scenes, objects & NL referring-expression paraphrases** (59 train TaskPacks + small spawn/yaw/seed jitter; add **conditional synthetic interaction-overlay expansion** on validated BEHAVIOR-1K scenes ONLY if >70% of train tasks saturate or `ASK`/`ORCHESTRATE` transfer stalls), (8) **System-1 stalls & transient failure injection** (partial-progress stalls, grasp slips, `step_refused`), and (9) optional mild FPV visual/frame-drop jitter once core RL signal works. Credit/penalize actions relative to **in-episode physical & conversational staleness** and mid-motion self-preemption.
    - **Evaluation:** Held-out OOD families (`ORCHESTRATE`/`GUIDE`/`ASK`) + unseen personas + unseen supervisor model, **cross-latency transfer** (onboard / LAN / cloud RTT), **`pass@1` vs `pass@8/16` frontier expansion**, and **general VLM capability retention** (`BLINK` / `BEHAVIOR-Spatial` / `CV-Bench`).
  - **Two-Pass Gate (PER RL ROUND):** Two independent audits of rollout validity, reward-hacking diagnostics (silent-stalling, premature `$done$`, spamming `stop`), entropy/TIM health, latency-transfer curves, `pass@k` expansion, and held-out OOD eval metrics before launching the next round.
- **Sub-step 3.4 — Controlled Ablations & Conditional Fallback (Light SFT/DAgger, Turn-Based RL, Single-Supervisor & Self-Supervision Bias)**
  - **Scope:** Run clean controlled ablations isolating each component of our Pure RL recipe: (a) **Light SFT warm-start (with compact hyperparameter sweep: LR, LoRA rank/alpha/targets, epochs/batch, loss masking, frame cap) + optional DAgger** (`collect_dagger_labels.py`) — also serving as a targeted cold-start fallback *only* if critical duplex skills deadlock at `0/G` under Pure RL, and directly testing SPARTA's finding on **general/spatial capability retention (Base vs. Pure RL vs. SFT)**; (b) **turn-based RL** ablation; (c) **single-supervisor RL** ablation; and (d) **`Qwen3.5-9B` self-supervision bias ablation** comparing same-checkpoint supervision against cross-family Tinker supervisors. Log every run's exact command, config, seed, git SHA, checkpoint path on scratch, and validation metrics (including failed/diverged runs transparently).
  - **Two-Pass Gate:** Two independent audits of ablation fairness, zero held-out test-split leakage, serving latency (TTFT ≤400ms on L40S), general-benchmark retention table, and multi-seed eval traces (`n` and variance reported).

---

### Phase 4 — Final-Demo Stage: Real-World Zero-Shot Humanoid Transfer *(Lowest Priority Until Sim Science Is Complete)*
*Goal: Keep sim2real cleanly decoupled from core simulation research — once Phase 3 RL results and ablations are locked, close any remaining visual gap and run a compact zero-shot real-world humanoid demo.*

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

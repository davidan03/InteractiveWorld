# InteractiveWorld v2 — Mode-2 Full-Duplex Embodied Assistant Master Plan

> **Canonical Execution Plan:** Single source of truth for `/goal` sessions and handoffs.
> **Hard Gate Rule (§4):** No sub-step advances until two fresh independent read-only audits report **0 genuine bugs** on live outputs.
> **Hard API Budget Cap:** `$1,000` total (`$21.56` spent pre-Phase 1; stop and reassess if cap reached).

---

## 1. Locked Research Thesis & Architecture

**Claim:** Train a fast local **full-duplex System-2 embodied assistant policy** via **Pure Latency- & Staleness-Aware Asynchronous RLVR directly from base weights** (frozen vision encoder + LoRA; light SFT/DAgger strictly as controlled ablation/fallback) in real-time simulation that beats both turn-based baselines and frontier API teachers on mid-motion safety preemption, speech/silence timing, interruptibility, and task completion — prioritizing **simulation-first full-duplex science**, with real humanoid transfer (Phase 4) reserved strictly as a **final-demo stage**.

### Locked Design Decisions
- **Direction & Embodiment:** Mode 2 (embodied robot assistant + voice-only human supervisor). Defer a lightweight kinematic human avatar (rendered bystander/obstacle, still voice-only) to Phase 4.1.
- **Sim-to-Real Interface:** Pure egocentric RGB + live voice + ID-free natural-language skills (`go_to`, `pick`, `place`, `open`, `close`, `look_at`, `turn_left`, `turn_right`, `forward`, `look_around`, `stop`, `speak`, `done`). **Zero** simulator object lists or `<item_N> (1)` handles in assistant prompt/output. Acts as a System-2 waist over either scripted primitives or a System-1 continuous-action VLA (Phase 4.2).
- **Policy Backbone & Voice Boundary:**
  - *Current default:* Local cached `Qwen3.5-9B` (1× L40S, `$0.00`, frozen vision + LoRA) with streaming faster-Whisper ASR + Kokoro TTS (~140–350ms TTFT; raw `audio_wav_b64` / `audio_only` hooks preserved).
  - *Sub-step 3.2 1-day backbone spike:* Benchmark `MiniCPM-o 4.5` (~9B dense omni), `Qwen3-Omni-30B-A3B` Thinker (`--audio-boundary-mode audio_only`), and **`Qwen/Qwen4-35B-A3B`** MoE (~3B active; NOT Qwen3 MoE). Switch **only** if a candidate co-hosts cleanly at ≤400ms TTFT and LoRA-trains cleanly (or via Tinker RL for `Qwen4-35B-A3B`).
- **Assistant Eval Ladder (2.3–2.4, 5 slots for Hard Gate 2):**
  1. Weak anchor: `Qwen/Qwen3.5-4B` FD (local 1× L40S, `$0.00`).
  2. Student base: `Qwen/Qwen3.5-9B` FD + TB close-pair (local 1× L40S, `$0.00`, primary RL student).
  3. Upper reference: `Qwen/Qwen4-35B-A3B` FD + TB close-pair (via Tinker `SamplingClient` bridge).
- **Cross-Family Human Supervisor Pool & Splits (NO `Qwen3.5-9B` self-supervision in main runs):**
  - *3 live-verified non-Qwen Tinker Vision VLMs:* `thinkingmachines/Inkling-2-Small:peft:262144:serving` (`$0.30/$1.00`, direct HTTP, or 64K `thinkingmachines/Inkling-2-Small` via bridge w/ `disable_thinking=True`), `deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144` (`$0.35/$1.40`), `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` (`64K`, `$0.57/$1.44`) — plus optional `moonshotai/Kimi-K2.6` (`$2.205/$5.49`) OOD holdout *(all vision-verified via `scripts/tinker_oai_vision_bridge.py` + `tinker` SDK; `GLM-5.3-Flash` dropped after live probe confirmed Tinker has no vision renderer for it)*.
  - *Train / OOD split:* Rotate **2 non-Qwen supervisor models** (default `Inkling-2-Small` + `DeepSeek-V4.1-Flash-1214`) **+ 7 personas + 7 Kokoro train voices** during RL; hold out **1 unseen supervisor family** (default `Nemotron-3.5-Super-VL-120B`) **+ 2 unseen personas** (`quiet_perfectionist`, `eager_parallel_novice`) **+ 2 unseen voices** (`am_onyx`, `af_nova`) strictly for OOD eval (exact 2/1 split finalized after Hard Gate 2 GAUGE). Test `Qwen3.5-9B` self-supervision only as a Sub-step 3.4 bias ablation.
- **Local vs. API Latency Normalization:**
  - *Assistants:* `--latency-mode token_rate` (`sim_delay = 0.20s + output_tokens / 60.0 tok/s`, calibrated to 1× L40S) for apples-to-apples capability evals & Hard Gate 2 (strips cloud RTT while still penalizing verbosity); keep 1 `--latency-mode measured` arm for the headline local-vs-cloud deployment comparison.
  - *Human supervisors:* `--human-reaction-mode persona` decouples sim timing from API RTT and Web UI typing lag using literature-backed spoken turn-taking priors (Stivers et al. PNAS 2009; Levinson & Torreira 2015): locked eval split **`0.40s` base ÷ persona speed for urgent `$error$`** (`[0.25s, 0.70s]`) and **`0.80s` base ÷ persona speed for corrective `$interrupt$`** (`[0.45s, 1.40s]`, capped `1.5s`), randomized across `[0.25s, 1.80s]` during RL.
- **Policy-Driven Full-Duplex Preemption (#1):** Decouple simulator harness auto-cancel from policy `stop()` — keep `active_walk_cmd` running when human speech arrives (delivering utterance + active skill/elapsed time on the next poll tick) so the *policy* decides `stop()`/replan vs. continue; include ~15–20% non-blocking backchannels/additive utterances where stopping is penalized (Full-Duplex-Bench v1.5).
- **Task Suite & Splits (`benchmark/tasks/manifest.json`, 120 TaskPacks, strictly disjoint):**
  - *Train (59 short-horizon, headless `--video-mode off`):* `NARRATE` (20), `FIND` (17), `WATCH` (22).
  - *Held-out OOD Eval (61):* `ORCHESTRATE` (16), `GUIDE` (26), `ASK` (19).
- **Pure RLVR Strategy (#2):** Base VLM + Dr.GRPO/GRPO with **verifiable critic-free discounted per-turn return-to-go** $G_t = \sum_{k \ge t} \gamma^{k-t} r_k$ (UserRL / SWEET-RL / GiGPO) rather than smearing one episode scalar across all turns; enable bypass REINFORCE + TIS + Score Centering if entropy collapse / staleness / MoE TIM appears; `AdaptiveFrontierSampler` (≥80% compute on mixed-variance tasks); verifiable physics+safety rewards (`R_task + R_safety` first; cautious capped `R_duplex ≤ 15%` only after inspecting Round 1). Track `pass@1` vs `pass@8/16`, cross-latency transfer, `<reasoning>` visual-grounding faithfulness, and general VLM retention (`BLINK` / `BEHAVIOR-Spatial` / `CV-Bench`).

---

## 2. Non-Negotiable Guardrails

1. **Anti-"Just SayCan" Guardrail:** Always spotlight full-duplex metrics where turn-based VLMs fail (mid-motion preemption, safety-stop latency, acting while streaming speech, talk-over hygiene).
2. **Honest Sim2Real Scope:** Claim zero-shot transfer of a **full-duplex System-2 interaction & skill-control policy** onto a humanoid's System-1 VLA/skill stack, compared apples-to-apples on the same hardware.
3. **Anti-Reward-Hacking:** Never train on a single supervisor model/persona or LLM-judge-only rewards; use verifiable simulator/physics checks across ≥2 non-Qwen supervisor models + 7 personas, and evaluate on unseen families/personas/tasks + real humans.

---

## 3. Real-Human Fidelity Protocol (`scripts/evaluate_human_fidelity.py`)

- **Pillar 1 — Real-Human Anchor (Hard Gate 2, before RL 3.3):** User runs 20 short Mode-2 `interactive_human` episodes (~30 min via `scripts/run_mode2_human_anchor.sh`: 4 tasks × 5 slots) across spaced reference assistants (`4B` FD, `9B` FD/TB, `Qwen4-35B-A3B` FD/TB under L40S `token_rate`, yielding two matched FD-vs-TB close pairs, #3). Add a tiny **10–15 ep post-RL real-human spot-check** on the final RL checkpoint.
- **Pillar 2 — GAUGE Quantitative Gate:** Candidate Tinker supervisors must match the real-human anchor on macro rank-order ($\rho \ge 0.85$, zero inversions), **close-pair agreement (`close_acc` at $|\Delta r| \le 0.15$)**, ΔMCR / safety-violation MAE, mid-action barge-in rate & timing distribution (interrupts *before* mistakes complete), speech/silence ratio, and `_KEY_LEAK_RE == 0`.
- **Pillar 3 — Diversity & Holdouts:** ≥2 non-Qwen train supervisors + 7 personas; ≥1 unseen family + 2 unseen personas held out strictly for OOD eval.
- **Pillar 4 — Conditional Escalation:** Keep unfinetuned if Pillars 1–2 pass; otherwise (a) tighten urgency/persona prompts, (b) swap stronger cross-family model, (c) targeted LoRA SFT on real-human transcripts only if still failing.

---

## 4. Two-Pass Verification Gate & Reporting (Every Sub-Step)

1. **Gate A (Tests):** Pass full relevant tests in host Python **and** `$ISAAC_PYTHON` container (`APPTAINERENV_TMPDIR=/tmp`, `APPTAINERENV_PYTHONPATH="$PWD"`, proxy unset) + real CLI/ffmpeg checks.
2. **Gate B (Live Run):** Fresh live execution on target GPU hardware (`ckpt-all` / `cse` / `krishna` per `hyakalloc`).
3. **Gate C (Dual Audit):** Two fresh independent read-only subagents audit (1) traces/protocol/rewards/metrics and (2) A/V CFR/AAC/SRT↔VTT + full-stack forensics.
4. **Gate D (Zero-Bug Loop):** Any genuine bug → minimal fix + regression test + Gate A + commit/push + fresh Gate B + restart Gate C until **both report 0 genuine bugs**.
5. **User Updates (§4.1):** At every sub-step transition, emit a 3–5 line summary:
   `[Sub-step X.Y — <Title>] <STATUS> | Done/Verified | Issues/Bugs | Next`.

---

## 5. Execution Roadmap & Status

| Phase / Sub-Step | Status | Scope & Exit Criteria |
| :--- | :---: | :--- |
| **Phase 0 (0.1–0.2)** | **DONE** | Mode-1 shared v2 duplex engine certified & frozen (`8/8` AV videos delivered). |
| **Phase 1 (1.1–1.4)** | **DONE** | ID-free Mode-2 NL grounding (`nl_grounding.py`), `stop()` preemption, live preflight (`e1587ba`, dual Gate C PASS). |
| **2.1 — Live Mode-2 Batch** | **DONE** | `8/8 CLEAN` Mode-2 batch across `NARRATE`/`FIND`/`WATCH` & personas (`5fd0052`, dual Gate C PASS). |
| **2.2 — Headless Throughput** | **DONE** | Headless CUDA audio + multi-rollout resettle (`4.7–6.6m/ep`, `19/19` resettles `|v|<0.001`, `3dde991`, dual Gate C PASS). |
| **2.3 — Baseline Matrix** | **GATE B QUEUED** | Paired local `Qwen3.5-9B` FD vs TB certified (`76ed6dc`, `16/16 CLEAN`, dual Gate C PASS: `95.1s` vs `227.5s` sim, 2.4× speedup). **Remaining:** Cross-family Tinker-supervised 5-slot ladder (`4B` FD, `9B` FD/TB, `Qwen4-35B-A3B` FD/TB under `token_rate` + 1 `measured` cloud arm) + dual Gate C PASS. |
| **2.4 — Supervisor Fidelity & Hard Gate 2** | **READY** | User runs ~30-min `run_mode2_human_anchor.sh` (5 slots × 4 tasks = 20 eps); sweep Tinker supervisors (`Inkling-2-Small`, `DeepSeek-V4.1-Flash-1214`, `Nemotron-3.5-Super-VL-120B` 64K) + urgency/view prompts via `evaluate_human_fidelity.py`; pass Pillar 2 GAUGE ($\rho \ge 0.85$) and lock 2-train/1-OOD split. **HARD GATE before 3.3 RL.** |
| **3.1 — Domain Randomization** | **GATE B QUEUED** | Default-OFF audio/voice/noise/hesitation/partial-ASR (`audio_aug.py`), System-1 stalls/slips (including **silent-failure / no-oracle-ambiguity mode** on 30–50% of RL rollouts, #4), policy-driven preemption + non-blocking backchannels (#1), supervisor paraphrase, FPV frame-drop. Exit: dual Gate C PASS. |
| **3.2 — Backbone Spike, `pass@k` & Hard Gate 1** | **PENDING** | 1-day benchmark of `MiniCPM-o 4.5`, `Qwen3-Omni-30B-A3B` Thinker (with **expressive TTS prosody modulation** on `$error$` vs backchannels for fair acoustic eval, #5), and `Qwen4-35B-A3B` MoE (≤400ms TTFT + LoRA go/no-go); 59-task `pass@k` probe (`mode2_passk_probe.py`, ready) seeding `AdaptiveFrontierSampler`; **HARD GATE 1:** user visual sign-off on curated Mode-2 A/V traces. |
| **3.3 — Pure Latency- & Staleness-Aware Async RL** | **GATED (1 & 2)** | Multi-round Pure RL directly from base VLM (frozen vision + LoRA). Round 1: `R_task + R_safety` only (`stop_spam` capped at `-1.0`); inspect before adding capped `R_duplex ≤ 15%`. Full DR axes #1–#9 (latency/staleness/audio/voices/personas/cross-family supervisors/scenes+paraphrases/stalls/FPV drop). Eval OOD (`ORCHESTRATE`/`GUIDE`/`ASK` + unseen family/personas/voices), cross-latency transfer, `pass@1` vs `pass@8/16`, and `BLINK`/`CV-Bench`. Dual Gate C per round. |
| **3.4 — Controlled Ablations** | **PENDING** | (a) Light SFT/DAgger warm-start (compact hyperparam sweep + retention comparison; also conditional fallback if skills deadlock at `0/G`), (b) turn-based RL, (c) single-supervisor RL, (d) `Qwen3.5-9B` self-supervision bias ablation, (e) latency-free (`--latency-mode off`) RL vs. latency-aware RL. |
| **Phase 4 (4.1–4.3) — Final-Demo Sim2Real** | **DEFERRED** | Lowest priority until sim science completes: 4.1 kinematic human avatar → 4.2 System-2→System-1 humanoid VLA bridge + live mic/speaker → 4.3 zero-shot real-world demo. |

---

## 6. Operational Constraints (Always Enforced)

- **Compute & Storage:** Put all runs/checkpoints/logs on scratch (`/mmfs1/gscratch/scrubbed/dan29/...` for transient runs, `TMPDIR=/tmp`) — never home or repo. Pick emptiest suitable partition via `hyakalloc`/`sinfo` (`ckpt-all`, `cse`, `krishna`). Always pass `TASK_IDS_COLON=A:B` (never comma-separated `TASK_IDS`) in `sbatch --export`. Never cancel/modify non-session Slurm jobs.
- **Evaluation Integrity:** Never modify eval code, metrics, or held-out splits unless asked. Record command, config, seed, git SHA, and output path for every run. Report failed runs transparently; report `n` and variance.
- **Git & Safety:** Commit every self-contained verified change as `davidan03` with `Co-authored-by: Antigravity <antigravity@google.com>`; stage only changed files; push to `origin/feat/latency-and-audio`; never print/commit secrets or delete files without approval.

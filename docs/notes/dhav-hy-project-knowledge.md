# DHAV-Hy (dhav1w) — Project Knowledge Base

**Project:** Inter-IIT Tech Meet 15.0, xTerra problem, team 5709 (IIT Patna). Robot: DHAV-Hy / `dhav1w`, a 16-joint wheeled quadruped (12 leg joints + 4 wheels).
**Owner:** Parth Tomar. **Compiled:** 5 Dec 2026 (IST). **Private doc**: internal names are used on purpose. It contains no tokens, passwords or Drive/Docs links.

## How to read this file

- Every fact carries a tag and a source. Tags:
  - **[measured]**: a number produced by a run, a log or a hardware measurement.
  - **[code]**: read directly in code, config or a README.
  - **[computed]**: derived by arithmetic or a proof from other numbers.
  - **[assumed]**: a stand-in value nobody measured. Never treat these as facts.
  - **[organiser]**: said by the organisers (mostly Aerofreak on Discord) or in their material.
- Sources are written as short paths. Root names used below:
  - `MAC` = the team Mac checkout `~/code_playground/interiit_26/xTerra/` (read-only copies were taken to the box).
  - `BOX` = this box, `/workspace/…` (see Appendix index for the exact copies).
  - `hg` = `hybrid_gait/` (Round-C / sprint lineage, Nov 2026).
  - `ops` = `MAC/ops_kit/` (Pi, HIL, bench, rewards; made 1–5 Dec 2026).
- **No number in this file was invented.** Where a number is missing, the text says "not found" or "unknown".
- Big source documents are embedded verbatim (sanitised) in the Appendices. The main sections summarise them and point to the appendix.

## Table of contents

1. [Project at a glance and timeline](#1-project-at-a-glance-and-timeline)
2. [HIL and Raspberry Pi 4B testing](#2-hil-and-raspberry-pi-4b-testing)
3. [Training (rsl_rl/PPO, obs contract, CPG, Stage 0–3, Round C, launch fix, flags, terrains, candidates, later lineages)](#3-training)
4. [xfarm, its farms, scoring v1/v2, and xfarm-cli](#4-xfarm-farms-scoring-and-xfarm-cli)
5. [Environments repo (envsuite), benchmarks, and dark](#5-environments-repo-benchmarks-and-dark)
6. [GPU_Runner](#6-gpu_runner)
7. [Reward function breakdown](#7-reward-function-breakdown)
8. [Checks and correlation](#8-checks-and-correlation)
9. [Sim-to-real benches](#9-sim-to-real-benches)
10. [Results (all measured numbers)](#10-results)
11. [Assumptions](#11-assumptions)
12. [Hardware limits and the max-speed proof](#12-hardware-limits-and-the-max-speed-proof)
13. [Organiser rules and the Aerofreak timeline](#13-organiser-rules-and-the-aerofreak-timeline)
14. [Gaps, unknowns and conflicts between sources](#14-gaps-unknowns-and-conflicts-between-sources)
15. [Appendices (verbatim sources)](#15-appendices)

---

## 1. Project at a glance and timeline

### 1.1 Robot and contract summary

| Item | Value | Tag | Source |
|---|---|---|---|
| Robot | DHAV-Hy / `dhav1w`, 16 joints = 4 legs × (hip, thigh, calf, wheel) | [code] | `dark/…/dhav1w_constants.py`, MODEL_CARD |
| Mass | 22.91382 kg (XML) | [code] | max-speed proof, data file X (`dhav1w.xml`) |
| Wheel radius | 0.086 m | [code] | MODEL_CARD (Dec), proof |
| Leg links | L1 = 0.25 m, L2 = 0.22088 m | [code] | `MAX_SPEED_PROOF.md` |
| Joint velocity limits (no-load) | hip/thigh 19.03, knee 9.52, wheel 45 rad/s | [code] | `MAX_SPEED_PROOF.md`, `ops` HIL docs |
| Motor torque limits | hip/thigh 40, calf 80, wheel 14 N·m | [code] | model cards, final-bundle INSTRUCTIONS |
| Stance (default joints) | hip 0.0; thigh 0.65 front / 0.87 rear; calf −1.44 front / −1.37528 rear; spawn z 0.45 m (Dec bundle), base height 0.44049 m (Nov) | [code] | `final_bundle_INSTRUCTIONS.md`, hg MODEL_CARD |
| Control rate | 50 Hz (`policy_dt` 0.02 s; Nov lineage: decimation 4, `sim_dt` 0.005 s) | [code] | hg summary, MODEL_CARD |
| Gains, Nov lineage | kp 40, leg kd 1.0, wheel kd 0.5 | [code] | hg MODEL_CARD |
| Gains, Dec bundle | legs kp 40, kd [1.15, 0.20, 0.05] (hip/thigh/calf); wheel kp 0, kd 0.90 | [code] | Dec MODEL_CARD, `final_bundle_INSTRUCTIONS.md` |
| Action mapping | legs `q = default + [0.125, 0.25, 0.25]·a`; wheels `w = clip(5.0·a, ±60)` (Dec bundle). Nov lineage clip ±45 | [code] | Dec MODEL_CARD; hg wrapper |
| Judging weights | 25 % hidden sim, 60 % real 100 m dash, 5 % novelty, 10 % report (Discord compile); the 1 Dec reward note quotes 60 % real / 25 % hidden sim / 15 % report+novelty | [organiser] | Discord compile; `ops/rewards/REWARD_ANALYSIS.md` §1 |

### 1.2 Two policy lineages (important: do not mix them up)

| | Lineage 1: "Round-C / CPG hybrid gait" (Nov 2026) | Lineage 2: "single stateless MLP" (late Nov – Dec 2026) |
|---|---|---|
| Network | actor 420→512→256→128→16 ELU, 381,840 params; `final.pt` wraps a CPG, gait history, feed-forward IK, heading-hold PI, turn/stop guards | `Linear(600,768)→ELU→768→512→256→16`, 3.97 MB, stateless, no CPG, no hand-written mode switching |
| External obs | 360 = 60 × 6 | 600 = 60 × 10 (10-frame history) |
| Where | `hg/submission/` (C_field_s0), `hg/candidates/` | `MAC/dark/submission/` (Single-Network model card), `final_benchmark_bundle/` candidates A and B, `ops/runs/dhav_hy_rarl/MODEL_A/B` |
| Source | Appendix A, `report_roundc.tex` | Appendix J, `final_bundle_INSTRUCTIONS.md`, Appendix H |
| Note | the 360-obs contract and the 420-input weights file differ on purpose (see §3.2) | RARL MODEL_A in the Pi budget report is a 360-obs file (`obs_dim` 360 in `rarl_final_threads.json`), so Dec files are not all 600-obs |

### 1.3 Timeline (dated, with sources)

| Date (2026) | Event | Tag | Source |
|---|---|---|---|
| 16 Nov | T19 plan: hybrid of SPRINT (BTs3) + SAFE (ffb_r0) + heading hold. Assumptions A1–A3 written; A2 ("non-learned code allowed") marked "assumed by the user 16 Nov, not confirmed". F3v7 driven 100 m 17.74–17.90 s; frozen suite score 53.06, gate FAIL (50 torque-gate failures) | [measured] | `hg_PLAN.md`, `hg_RESULT_phase0/1.md`, Appendix K |
| 18 Nov | Aerofreak: a TorchScript that contains everything is allowed (free architecture) → resolves A2. Aerofreak quotes "kp 40 and kd 1, we have been using". Final eval uses `dhav1w_constants` | [organiser] | `aerofreak_messages.md`, Appendix M |
| 20 Nov | F3v9_vkp_w09 (T22 frontier, 130 variants): driven 100 m 16.18–16.32 s, peak 7.46 m/s. Reward audit written (`reward_audit/REWARD_TERMS.md`) | [measured] | `hg_RESULT_T22.md`, Appendix B |
| 21 Nov | Stage 1 baseline on envsuite: F3v7 suite ~58.08, standing dash ~31.9 s, robust 1.76 m/s. Decision: keep remap cap 6.5 and B_MAX 3.5 for that baseline | [measured] | Stage-1 note from the hybrid_gait work (carried from the earlier xTerra summary; not re-read in this compile) |
| 22 Nov | Speed-fixes + Round-C report: launch fix gets standing 100 m from 32.21 s to 17.43–17.79 s; zero-submission xfarm verification | [measured] | Appendix A |
| 29–30 Nov | `sf28` submitted (29 Nov); organiser eval 30 Nov: 5 falls, 6 self-contact rows, 9.18 m/s peak. 30 Nov rules: mean_action_std < 0.3 etc. | [organiser] | Discord compile; `ops/rewards/REWARD_ANALYSIS.md` §2 |
| 1 Dec | Leaderboard: `combined_v2` (current submission then): 2 falls, 1 self-contact, 7.02 m/s max vx. `ops_kit/` created (Pi 4 sim, 78-case bench, Isaac, reward fixes). mean_action_std re-emphasised | [organiser] [code] | `ops/README.md`, Appendix C |
| 2 Dec | Aerofreak asks about running the policy on a Pi and measuring the runtime; says he will not share his braking curve; wheel motor model "Not available". HIL package built (cable + Pi + `onboard.py`) | [organiser] [code] | `aerofreak_messages.md`, `ops/hil/` |
| 3 Dec | Organiser hardware change: actual max wheel speed 33–35 rad/s. HIL cockpit "finish" hardware acceptance on the real Pi; leaderboard re-evaluated for all 23 teams | [organiser] [measured] | Appendix I; `dark` git log |
| 4 Dec | Finalist HIL: candidate A (`v30_ppo_it030`) vs B (`v27_r1`), 105 scored runs: A 31, B 27. Part A/B frozen specs for HIL | [measured] | Appendix H, Appendix N |
| 5 Dec | Pi OS budget report (jitter, thermal, policy anchor); `sim2real_env/` README (s2r profiles, random tracks) | [measured] | Appendix G, Appendix O |

---
## 2. HIL and Raspberry Pi 4B testing

### 2.0 Plain status (read this first)

- **HIL was done on a real Raspberry Pi 4B**, but only from 2–5 Dec 2026. Evidence: measured Pi latency, a 150 s jitter run, a 90 s Pi-brain hold, an 80-case-class finalist bench (115 runs per candidate) and a hardware acceptance table. [measured] — Appendices G, H, I.
- On **22 Nov** the Pi was **not** reachable (`ssh` exit 255) and the only Pi number was an estimate. That statement in Appendix A is **stale**; it was true on 22 Nov only.
- **Not found / not done (per files read):**
  - the full 2501-job day plan was a *plan*; no complete 2501-job result set was read;
  - the 30-minute soak: only a 90 s stand-in passed;
  - unplug-mid-cockpit and 20 teleports: "pending you";
  - Mac-vs-Pi RMSE compare (< 0.05 m/s, < 1°): "pending";
  - Pi RAM size, stock-board latency without the `+cu` wheel, and the real robot's computer model: unknown.

### 2.1 What the Pi is, and why it matters

- Problem statement: the robot's onboard computer is "equivalent to a Raspberry Pi" (RPi 4B per `imp.txt`, an eval-day note). [organiser] — `ops/rpi4/README.md`, `ops/hil/docs/ORGANIZER_PARITY.md`.
- Policy must run at 50 Hz, so a 20 ms budget per step. [code]
- Aerofreak, 2 Dec: asked "have you guys tried running your policy on an rpi?", "Measure your runtime on rpi", "What do you think will happen if you miss a control loop". [organiser] — `aerofreak_messages.md`.

### 2.2 Three stages of Pi work

| Stage | When | What | Source |
|---|---|---|---|
| A. Laptop-only estimate | 22 Nov | Apple M4 1-thread profile, then a ×10 slowdown *assumption* for the Pi | Appendix A §5 |
| B. Pi as a headless sim box | 1 Dec | `ops/rpi4/`: MuJoCo + torch + policy on the Pi, browser viewer over SSH tunnel, USB-stick drive, `latency_check.py` | `ops_rpi4_README.md`, `ops_RPI4_COMMANDS.md` |
| C. Combined HIL (Pi = brain only) | 2–5 Dec | Mac = body/world (MuJoCo, real-time), Pi = onboard computer running `onboard.py`; scored suites, runtime sweeps, cockpit | Appendices E, F, N |

### 2.3 Stage A: laptop numbers and the ×10 assumption (22 Nov)

| Quantity | Value | Tag | Source |
|---|---|---|---|
| 10,000-step profile, 500 warmups, 1 thread, Apple M4: mean | 0.5188 ms | [measured] | Appendix A §5 |
| … p50 / p95 / p99 / max | 0.4997 / 0.6120 / 0.7968 / 3.7603 ms | [measured] | same |
| `xfarm check` latency: p50 / p99 | 0.556 / 0.734 ms (different run; the two sets differ slightly) | [measured] | Appendix A §4.1 |
| Pi estimate at ×10 slowdown: mean / p99 | ≈ 5.19 / ≈ 7.97 ms | [assumed] → [computed] | Appendix A §5 |
| `xfarm check` laptop budget | 5 ms p99, warn only; RPi budget 20 ms | [code] | Appendix Q (xfarm README) |

The ×10 factor was a guess. The measured Pi numbers below turned out to be 6–7 ms p99 for a 600-obs 768-wide MLP, which happens to sit near the estimate, but the estimate itself was never validated.

### 2.4 Stage B: headless Pi 4 simulation box (1 Dec)

- Pi: 64-bit Ubuntu Server 22.04/24.04 or Raspberry Pi OS Lite; `uname -m` must be `aarch64`; heatsink + fan advised, Pi 4 throttles at 80 °C. [code] — `ops_rpi4_README.md`.
- Scripts: `mac_setup_pi.sh` (key login + SSH alias), `push_to_pi.sh` (~40 MB: sim2sim, robot model, submission, `ops_kit`), `setup_rpi4.sh --service` (venv with mujoco, torch, numpy, pyyaml, pillow, imageio, PyOpenGL; picks `egl` or `osmesa`; adds 2 GB swap on small Pis; 10–20 min first time). [code]
- Viewer `pi_live.py` on port 8080 (SSH tunnel), systemd unit `xterra-live` starts on boot. [code]
- Driving by USB joystick on the Pi: full forward = policy max `lin_vel_x` from `deploy.yaml` (8 m/s for that submission), full back −0.5, 6 % dead zone, command drops to 0 within 0.5 s if the stick or server disappears. [code]
- On a Pi 4, physics + policy runs about 0.2–0.5× real time (so this mode is for latency checks and demos; benchmark sweeps stay on the Mac or a GPU box). [code: README statement, not a measurement in this file]
- `latency_check.py` times the policy at 1 and 4 torch threads, with the robot's other 200 Hz onboard daemons running (`--load-sim auto`), scales back to a stock 1500 MHz `+cpu` Pi 4B if it detects a boosted clock or `+cu` wheel, and gates on a conservative **12 ms p99**. [code]
- Bench on the Pi: `--workers 2` on a 4 GB Pi (each worker ~600 MB), 3 on 8 GB. [code]
- The Pi's RAM size on the team's board: **not found**.

### 2.5 Stage C: combined HIL architecture (2–5 Dec)

- **Idea:** the Pi does *only* what the robot's computer does: every 20 ms on its own clock, take the newest sensors, build the observation, run the policy, send 16 targets. The Mac is the body and world: real-time physics of a sim2real-bench environment, motors, sensors with training noise, the pilot's command and the viewer. Neither waits for the other. [code] — `ops_hil_README.md` (Appendix F).
- **Link:** Ethernet cable `Mac ↔ Pi` (the older notes used a phone hotspot). UDP: `:47010` sensors (Mac→Pi), `:47011` targets (Pi→Mac). [code]
- **Files:**

| File | Runs on | Role |
|---|---|---|
| `onboard.py` | Pi | 50 Hz loop; no sensors for 0.1 s → stops sending; no command for 0.5 s → stance pose; handshake `run_id=0` never primes policy state |
| `controller.py` | Pi | one tick: raw sensors → obs → policy → targets (`reset_policy_state=False`) |
| `hwload.py` | Pi | the robot's other daemons (200 Hz motor + IMU, 50 Hz RC) run beside the policy, so `compute_ms` includes cache contention |
| `body.py`, `envworld.py`, `sensors.py`, `rclink.py`, `surfaces.py` | Mac | physics, delayed 200 Hz sensors (`--obs-delay-ms 4`), 200 Hz motor-loop latch (`--bus-delay-ms 2`), 2.4 GHz radio link model, eval-day surfaces (marble, wet marble, grass, damp grass) |
| `pacing.py`, `wire.py` | both | pace clock, sim-clock lock-step, link monitor; packet format v3 |
| `realism.py`, `envelope.py`, `hardware_limits.py`, `organizer_parity.py` | Mac | `--realism off|eval` preset, leg braking envelope (`mirror` default | `plateau` | `brk60`), kp/thermal/self-collision derating, organiser-claims gate |
| `hil.py` | Mac (front end) | modes: `bench`, `cockpit`, `runtime`, `list`, `factors`, `run` |
| `s2r_hil.py`, `official_hil.py`, `scoring.py`, `catalog.py`, `factors.yaml` | Mac | older entry points, official-package path, scoring, 260-id case catalog, factor registry |

- **Latency decomposition used in every report:** `applied = REAL + MODEL + RIG`.
  - REAL = measured Pi compute + Pi I/O.
  - MODEL = modelled hardware delay: CAN write 2.0 ms + motor-frame wait ~2.5 ms (4.5 ms total in the Dec 3 acceptance run; 4.4 ms in the finalist run).
  - RIG = Ethernet + Mac time, **measured but not applied** (`--rig-mode subtract`, default). A run is "rig-free" when no Ethernet or Mac stall reached the simulated robot; otherwise the verdict is `RERUN NEEDED`, not FAIL. [code]
- **Safety / honesty features:** a scored run refuses if the Pi advertises an injected delay (`REFUSING: Pi advertises --inject-delay-ms 30`); `--allow-inject-delay` for tests; `link_dead` aborts before physics when the onboard process is killed. [measured] — Appendix I.
- **Ladder (planned):** 7 disjoint stages (8 + 15 + 39 + 63 + 15 + 32 + 78 = 250 cases) × 10 factor sets + 1 official nominal = **2501 jobs**; gate = `stage1_smoke` and a fresh threads-sweep report (same sha + deploy + < 24 h). Details: Part A/B in Appendix N. [code]
- **Threads gate:** SAFE when p99 < 0.60 × 20 ms = 12 ms (prefer 1 thread, `+cpu` aarch64). [code]
- **Note on the torch wheel:** the team's Pi runs `torch 2.15.0+cu132` (as logged) at 1800 MHz, ~17 % faster at 1 thread than a stock `+cpu` wheel and **crashes (SIGILL) at ≥ 2 threads**. The latency checker rescales by ×1.40 to a "stock-board" estimate. That scale factor is an assumption, not a measurement on a stock board. [measured/assumed] — Appendix H.

### 2.6 Measured Pi results (all from the real board)

| # | Date | Measurement | Result | Tag | Source |
|---|---|---|---|---|---|
| 1 | 3 Dec | Deploy + import check, Pi python 3.14.8, torch 2.15.0+cu132, file hashes match Mac; Mac unit tests 148 passed | PASS | [measured] | Appendix I |
| 2 | 3 Dec | Inject refuse | PASS | [measured] | Appendix I |
| 3 | 3 Dec | Inject overrun (30 ms injected) | compute p99 45.3 ms; 30 ticks over 20 ms | [measured] | Appendix I |
| 4 | 3 Dec | `link_dead` (kill onboard mid-run) | PASS; paused to 150/150 (~30 s), `abort_reason=link_dead`, max_temp 47.2 °C | [measured] | Appendix I |
| 5 | 3 Dec | 90 s clean hold (stand-in for a 30 min smoke) | compute p99 18.1 ms (< 20), max 28.6 ms, 34 ticks over 20 ms, max temp 48.7 °C; applied mean 20.3 ms = REAL 15.8 (compute 15.4 + I/O 0.4) + MODEL 4.5 + RIG 0.0; RIG p99 ~1.6 ms measured, not applied; dropped 0 | [measured] | Appendix I |
| 6 | 4 Dec | `latency_check.py`, candidate A, 2000 calls, 1 thread, daemons on | p50 6.18 / p99 6.51 / max 6.59 ms, mean 6.19; stock-1500MHz+cpu estimate p99 9.13 ms (×1.40, assumed); limit 12/20 ms → OK | [measured]+[assumed] | Appendix H |
| 7 | 4 Dec | same, candidate B | p50 6.01 / p99 6.32 / max 6.59 ms, mean 6.00; estimate p99 8.88 ms | [measured]+[assumed] | Appendix H |
| 8 | 4 Dec | in-bench applied delay on `dash100` seed 0 | A: 12.3 ms = REAL 7.8 (compute ~7.4 + I/O ~0.4) + MODEL 4.4 + RIG 0.0; B: 12.3 ms = REAL 8.0 + MODEL 4.4 + RIG 0.0 | [measured] | Appendix H |
| 9 | 4 Dec | 41 redone A runs: mean of per-run compute medians | 7.78 ms; rig delay inside the applied time on 0 of 41 | [measured] | Appendix H |
| 10 | 4 Dec | Threads sweep, RARL MODEL_A (obs_dim 360) with `xterra-live` active | 1 thread: p50 11.22 ms, p99 15.17 ms, scaled p99 21.30 ms → verdict "over"; 2 and 4 threads crash (SIGILL); note "no safe thread count" | [measured] | `rarl_final_threads.json` |
| 11 | 5 Dec | 50 Hz loop jitter, 150 s, 7,499 ticks, no policy | jitter p50 −0.001, p95 0.047, p99 0.070, max 0.107 ms; worst period 20.107 ms | [measured] | Appendix G |
| 12 | 5 Dec | Non-policy Python overhead per step | p50 0.939, p95 1.262, p99 1.390, max 1.703 ms | [measured] | Appendix G |
| 13 | 5 Dec | Spikes/overruns (150 s) | 0 / 7,499 steps > 15 ms; 0 > 20 ms; 0 periods > 35 ms or > 40 ms | [measured] | Appendix G |
| 14 | 5 Dec | Thermal soak (150 s one-core matmul + 45 s warm loop) | 53.1 °C start → 63.3 °C peak, stayed at 1800 MHz; jitter p95 0.047 → 0.056 ms; no +1–2 ms growth | [measured] | Appendix G |
| 15 | 5 Dec | Policy-only anchor (RARL MODEL_A `final.pt`, 2000 calls, 1 thread) | before soak p50 5.853 / p95 6.950 / p99 7.173 / max 7.986 ms; after soak p50 5.719 / p95 7.404 / p99 7.824 / max 8.580 ms | [measured] | Appendix G |
| 16 | 5 Dec | Pi config at the time | governor `performance`, 600–1800 MHz, torch 1 thread, `OMP_NUM_THREADS=1`, `SCHED_OTHER`, no pinning, no `SCHED_FIFO`; `xterra-live` active (could not be stopped, no passwordless sudo); `vcgencmd` unreadable | [measured] | Appendix G |

**How to read rows 5, 10 and 15 together (they look inconsistent, and they are different conditions):**
- Row 5 (3 Dec) is a full HIL hold (policy file not named in the acceptance note; the cockpit command in it uses `dark/submission/final.pt`); compute p99 18.1 ms.
- Row 10 (4 Dec) was measured with the `xterra-live` viewer service running in the background; p50 11.2 ms.
- Rows 6–7 and 15 are policy-only with the service state as noted; p50 5.7–6.2 ms.
- Conclusion supported by the files: **a 1-thread run on the Pi 4B is comfortably inside 20 ms when the box is quiet (p99 ≈ 6.3–7.8 ms), and is at the edge when other load is active (p99 up to 15–18 ms, with some ticks over 20 ms).** The Dec MODEL_CARD claim of "~3–5 ms on Raspberry Pi 4" is **not** supported by the Pi measurements. [computed from the above]

### 2.7 HIL bench results (finalists, 4 Dec)

- Setup: Pi at 1800 MHz, `final_benchmark_bundle` policies, `s2r_hil.py bench --suite full --profiles organiser --seeds 0,1,2,3,4`; 23 cases × 5 seeds = 115 runs each. Profile `organiser`: grass on flat/dash tracks, mirrored brake, sensor noise, small sensor-age delay. A's first pass lost 41 runs when the Pi rebooted; they were redone and scored from step logs. [measured] — Appendix H.
- Result on 105 scored runs (rolls excluded): **A 31 passed, B 27**. Falls A 25 / B 18. Self-collision runs A 12 / B 5. The bundle's own tie-break rule (fewer falls and self-collisions first, then 100 m time) puts **B ahead**; A is faster when it stays in lane.
- Neither policy finishes a plain 100 m dash (0/5 each); both fall off a 25° ramp in under 2 s (0/10 each). B's wheel-contact gate scored 2/10 on the roll cases.
- Case-by-case table: Appendix H (`finalists_REPORT.md`).
- Not covered by the Pi bench: cockpit for B (skipped), A's cockpit was a short unscored drive (04:56–05:00).
- Caution: a plain 100 m dash failing in the Pi bench does **not** contradict the Nov Round-C numbers; different policy lineage, different (organiser-profile, grass, full-stick) setup.

### 2.8 HIL-related test inventory on the Mac (names only; contents not read)

- `ops/runs/hil_finish_hw/` (3 Dec: `hold5`, `inject`, `link_dead`, `timing90`, `bench_stairs`, `refuse_inject`), `ops/runs/hil/` (3–5 Dec hold_5 and pitch_full runs, `F11_L1_pitch_full`, `combined_v2_pitch_full`), `ops/runs/hil_cockpit/`, `ops/runs/org_shadow/`, `ops/runs/policy_pi_bench3/results_from_pi`, `ops/runs/reports/MK_42_rpi4_HIL_report.pdf`, `ops/runs/dhav_hy_rarl/` (MODEL_A / MODEL_B all-stage zip, bench logs).
- Latest "from scratch" audit of the HIL pipeline: `ops/hil/docs/HIL_PIPELINE_FROM_SCRATCH.md` (Appendix N).
- Cases flagged by `MAC/sim2real_env/README.md` (5 Dec): "HIL on the Pi (merged world)" via `ops_kit/hil/hil.py` with tracks `rand 01…rand 10` and `--extra-tracks --terra` (Appendix O).

### 2.9 Organiser-parity checklist (what HIL adds over the organisers' evaluator)

Full table in Appendix N (`ORGANIZER_PARITY.md`). Highlights:
- 70° fall rule (`orgsim.TILT_FALL`), no self-collision, standing start, grass surface, evaluator CRR 0.116, final eval uses `dhav1w_constants`.
- Motors derate on hardware: `--drive-model p50|official|derated`, `--thermal-derate`, `--kp-derate`.
- Wheel model "not available" from the organisers (2 Dec): `--wheel-model official|derated` with 45 rad/s flagged PLACEHOLDER.
- Braking: `--brake-model mirror|plateau|brk60`.

---
## 3. Training

### 3.1 Overview of what was trained (by lineage and date)

| Lineage / policy | Dates | How trained | Tag | Source |
|---|---|---|---|---|
| `F3v7`, `F3v9_vkp_w09` (T19/T22 hand-written hybrid: SPRINT BTs3 + SAFE ffb_r0 + heading hold) | 16–20 Nov | Hybrid built from earlier policies; T22 frontier searched 130 variants | [code] | `hg_PLAN.md`, `hg_RESULT_T22.md` (Appendix K) |
| `t18` base → Stage-3 arms `A0, A1, A2a, A2b, A3, A123` × 3 seeds = 18 policies | ~21 Nov | rsl_rl PPO jobs `xterra_5016..5018` (train), `5019..5021` (eval) | [measured] | Appendix A §1, §3.1 |
| Round C: `C_full`, `C_nostairs`, `C_field` × 3 seeds = 9 policies | ~22 Nov | 500 iterations each, jobs `xterra_5025..5027` (train), `5028..5030` (eval) | [measured] | Appendix A §3.2–3.3 |
| `sf28` (sprint-fast stack: mid gear `sf_L23`, sprint gear `H15b`) | submitted 29 Nov | reward stack in Appendix C §3a; train scripts `train_sprint_p50`, `train_smooth9`, `train_rt10`, `train_sf` | [code] | Appendix C |
| `combined_v2` (router: mk9 base net below 3 m/s + sf28 multi-gear stack, sprint gear disabled, `HG_VMAX = 7.9`) | 1 Dec submission | stable_mk7 lineage + sf28 | [code] | Appendix C §2 |
| Single stateless MLP, finalists A (`v30_ppo_it030`) and B (`v27_r1`) | ~3–4 Dec | two-stage pipeline: two-teacher phase-safe DAgger, then 30-iteration safety-constrained PPO | [code] | Appendix J, P |
| RARL `MODEL_A`, `MODEL_B` | 4–5 Dec | not documented in the files read (only run folders/zip names and the Pi budget report) | unknown | `ops/runs/dhav_hy_rarl/` |

### 3.2 Observation / action contract (Round-C lineage, the 360-obs one)

| Item | Value | Tag | Source |
|---|---|---|---|
| External obs | 360 = 60 × 6, `term_major_oldest_first` | [code] | Appendix A §2 |
| Terms (60 per frame) | velocity_commands 3; base_ang_vel 3 (×0.25); projected_gravity 3; joint_pos_rel 12; joint_vel_rel 16 (×0.05); last_action 16; pose_commands 7 | [code] | hg `deploy.yaml` / report |
| Internal training obs | 420 = 70 × 6 (adds a 10-D `gait` term; `num_one_step_obs 70`) | [code] | Appendix A §2 |
| Actor | MLP 420→512→256→128→16, ELU, 381,840 params | [code] [measured] | Appendix A §2 |
| `final.pt` | self-contained TorchScript, 360 → 16, 1,548,659 B, SHA-256 `c6f12bae…9487` (the `C_field_s0` bundle) | [measured] | Appendix A §2 |
| `final_weights.pt` | the raw 420-input actor state dict (8 tensors, 1,530,913 B). It is *not* the 360-input contract; that mismatch is deliberate because `final.pt` embeds the CPG + gait history | [measured] | Appendix A §2 |
| Wrapper contents | CPG, 60-dim gait history, feed-forward IK (hip scale 0.125, thigh/calf 0.25, wheel vel scale 5.0, clip ±45), PI heading hold (kψ = 1.0, ki = 0.25), turn/stop guards | [code] | `report_roundc.tex` |
| Export rule | `submission/final.pt` must be TorchScript; `dark/scripts/export_final.py --check` calls `torch.jit.load` | [code] | Appendix A §2 |

### 3.3 Dec lineage contract (600-obs)

- Obs `(1, 600)` = 10 frames × 60 dims, `term_major_oldest_first`; first frame backfilled 10× at episode start; pose-command slots `[570:600]` masked to zero; `joint_pos_rel` wheel slots (3, 7, 11, 15) zeroed. [code] — Appendix J.
- Output `(1, 16)` in order FL, FR, RL, RR × (hip, thigh, calf, wheel). [code]
- Single `768→512→256→16` ELU MLP, normalisation folded into the first layer; stateless; no reset() call. [code]

### 3.4 Algorithm and training basics (Nov lineage)

- Framework: `rsl_rl` PPO, γ = 0.995 (from the earlier xTerra summary; not re-checked in a config file during this compile), jobs run on GPU_Runner (§6). [code]
- Train and eval are **separate jobs** (`train.mode: split`); training uses GPU boxes, evaluation uses CPU `envsuite` jobs. [code] — Appendix Q.
- Round C: 500 iterations per arm, 3 seeds per arm. [measured] — Appendix A.
- Mean action std at export: `xfarm check` flagged `action_std` mean = 1.605 in the *training checkpoint* `distribution.std_param`; the exported TorchScript runs deterministic mean actions. Rule from organisers: mean_action_std < 0.3 (30 Nov), xfarm threshold ≤ 0.5. [code] [organiser]

### 3.5 CPG, launch defects and the launch fix

- **CPG:** four coupled phase oscillators drive a trot-to-gallop gait; wheels and legs are co-driven. [code] — `report_roundc.tex`.
- **Heglund–Taylor trot-to-gallop boundary:** 3.03 m/s. **Rolling-only ceiling:** 3.08 m/s (computed in the report). [computed]
- **Launch defect (Stage-3):** 5 rolling launch penalties stayed active while the CPG opened into gallop, and the open-loop reference `v_ref` ramped at 7 m/s² and ran ahead of wheel rim speed. Result: standing-start 100 m dashes stuck at 31.7–32.2 s (~3.1 m/s) despite 4.55–5.38 m/s top speeds. [measured] — Appendix A §1.
- **Two-part fix (Round C):**
  1. `DARK_LAUNCH_FIX=1` (`gate_by_cpg = True` in `launch.py`): multiplies the rolling launch window by `(1 − gait_term.gate)`, so the 4-wheel contact/slip launch penalties fade out once the CPG gallop engages.
  2. `DARK_CPG_WHEEL_LEAD=1.2` (`cpg.py`): caps `v_ref ≤ v_wheel + 1.2` while `v_ref < v_release + 0.5`, so the reference never runs open-loop ahead of wheel speed. [code]
- **Effect:** standing-start 100 m from **32.21 s to 17.43–17.79 s** (5.72–5.83 m/s mean, 6.23–6.74 m/s peak). [measured] — Appendix A §1.

### 3.6 Env flags (all `DARK_*` unless noted)

| Flag | Value used | Meaning | Tag |
|---|---|---|---|
| `DARK_B_MAX` | 5.0 (Stage-1 baseline cap 3.5) | speed ceiling on the bonus/overshoot range | [code] |
| `DARK_L_VNORM` | 5.5 | speed normaliser in the launch/overspeed terms | [code] |
| `DARK_XMAX`, `DARK_XMIN`, `DARK_X_LIN_SCALE` | 8.0 | command range `lin_vel_x ∈ (−0.5, 8.0)` | [code] |
| `DARK_X_LIN_W` | 0.5 | weight of the linear x-tracking term | [code] |
| `DARK_TRACK_K2` | 0.08 | tracking shape constant | [code] |
| `DARK_PROG_MARGIN` | 0.15 | progress margin | [code] |
| `DARK_L_OVER`, `DARK_L_OVER_MARGIN` | −1.0, 0.25 | overspeed penalty weight and margin | [code] |
| `DARK_MERGED_DRIFT` | 1 | merged straight-line drift penalty (A3) | [code] |
| `DARK_SMOOTH_P` | 2 | smoothness exponent p | [code] |
| `DARK_LAUNCH_FIX` | 1 | CPG-gated fade of rolling launch penalties | [code] |
| `DARK_CPG_WHEEL_LEAD` | 1.2 | closed-loop launch pacing | [code] |
| `DARK_YAW_TRUE`, `DARK_CRITIC_LANE`, `DARK_PRODUCT_K` | set in some arms | listed in the earlier summary; exact semantics not re-read in this compile | [code] |
| `DARK_CLIMB_CAP` | 2.2 | stair climb speed cap (C_full) | [code] |
| `DARK_DROP_MIN`, `DARK_DROP_MAX` | 0.05, 0.30 m | drop-height range (C_full) | [code] |

Source: Appendix A §3.2; `report_roundc.tex`.

### 3.7 Smoothness, drift and clearance terms

- **Smoothness scaling:** `s(v) = max(s_min, (v0 / max(v, v0))^p)` with v0 = 2.5, s_min = 0.2, p = 2 (arm A2b). Quadratic (p = 2) was kept; p = 1 (A2a) was worst. [code] [measured]
- **MergedDrift (A3):** θe = 0.025, D0 = 2.0, h0 = 0.05, emax = 1.0, weight −0.40, settle 0.5 s. Straight-line drift got the best robust speed among Stage-3 arms (1.591 ± 0.214 m/s). [code] [measured]
- **leg_barrier (CBF):** 12 clearances, α = 10 s⁻¹, weight −0.5. [code]
- Action-rate smoothness cost is 2.4–4× larger at command 7 than at command 4 (reward audit). [computed] — Appendix B.

### 3.8 Stage-3 arm results (3 seeds each)

| Arm | What | Score | Scored falls (of 21) | All-23 non-survivals | Robust speed (m/s) | Nominal top speed (m/s) | Dash t100 |
|---|---|---:|---:|---:|---:|---:|---|
| A0 | baseline `t18` control | 55.897 ± 1.325 | 11.67 ± 6.35 | 19.33 ± 8.50 | 1.170 ± 1.018 | 4.749 ± 0.568 | 31.833 s (1/3 seeds) |
| A1 | ceilings lifted (`B_MAX 5.0`, `vnorm 5.5`) | 55.098 ± 3.328 | 7.00 ± 2.65 | 16.00 ± 2.65 | 0.792 ± 0.701 | 4.372 ± 0.098 | 31.747 s (1/3) |
| A2a | smoothness p = 1 | 51.440 ± 3.462 | 16.00 ± 5.57 | 22.33 ± 5.69 | 0.465 ± 0.806 | 3.910 ± 0.640 | none (0/3) |
| A2b | smoothness p = 2 | 54.445 ± 1.329 | 8.67 ± 2.08 | 17.33 ± 5.13 | 0.683 ± 1.182 | 4.084 ± 0.604 | 31.700 s (1/3) |
| A3 | merged drift | 55.333 ± 3.134 | 11.00 ± 6.08 | 17.67 ± 4.51 | **1.591 ± 0.214** | 4.702 ± 0.261 | 32.030 ± 0.250 s (3/3) |
| A123 | A1 + A2b + A3 (no launch fix) | 52.633 ± 0.691 | 10.67 ± 3.79 | 21.00 ± 3.61 | 0.609 ± 1.055 | 4.552 ± 0.671 | 31.207 s (1/3) |

All [measured], Appendix A §3.1. `A3_s1` was the best Stage-3 fallback (score 58.698, 4 scored falls).

### 3.9 Round C: terrain mixes and results

| Arm | Terrain mix (fractions) | Notes |
|---|---|---|
| `C_full` | flat .25, grass .20, bumps5 .10, bumps10 .10, obstacles10 .10, stairs_up .08, stairs_steep .07, drop .10 | with stairs + drops; `DARK_CLIMB_CAP 2.2` |
| `C_nostairs` | flat .30, grass .25, bumps5 .15, bumps10 .10, obstacles10 .10, drop .10 | drops without stairs |
| `C_field` | flat .25, grass .30, bumps5 .15, bumps10 .10, obstacles10 .20 | pure field, no stairs/drops |

[code] — Appendix A §3.2. Round-C arm summary (3 seeds each):

| Arm | Score | Scored falls (21) | All-23 non-survivals | Robust speed | Nominal top speed | Max peak vx | Complete-3/3 dash t100 |
|---|---:|---:|---:|---:|---:|---:|---|
| `C_full` | 51.094 ± 1.820 | 9.00 ± 2.65 | **14.00 ± 2.00** | 0.857 ± 0.989 | **5.343 ± 0.284** | 6.043 ± 0.679 (6.736 max) | **17.427 s** (`C_full_s2`) |
| `C_nostairs` | 50.837 ± 1.230 | 11.67 ± 4.04 | 20.33 ± 7.64 | 0.484 ± 0.839 | 4.797 ± 0.417 | 5.677 ± 0.238 | none |
| `C_field` | **52.803 ± 4.106** | **7.67 ± 4.04** | 17.00 ± 3.46 | **0.889 ± 0.874** | 4.979 ± 0.317 | **6.301 ± 0.275** | **17.793 s** (`C_field_s0`) |

[measured] — Appendix A §3.3.

### 3.10 Candidates head to head (envsuite v1.2.2)

| Candidate | Suite score | Scored falls (21) | All-23 non-survivals | Stair falls | Robust speed | Nominal top speed | Empty 100 m dash | +10 kg dash |
|---|---:|---:|---:|---|---:|---:|---|---|
| `C_field_s0` (packaged in `hg/submission/`) | 57.086 | 7 | 15 | 4 + 5 = 9 | 1.747 | 4.613 (6.23 dash peak) | 3/3 crossed, 17.793 ± 0.114 s | 3/3 crossed, 31.873 ± 0.012 s |
| `C_full_s2` (rank #1 on `selection.rank_key`) | 52.957 | 7 | 12 | 0 + 0 = 0 | 1.940 | 5.653 (6.74 dash peak) | 3/3 crossed, 17.427 ± 0.046 s (s1: 2 mm lane graze) | 2/3 crossed (18.54, 18.18 s), s1: 4 mm lane graze |
| `A3_s1` (Stage-3 fallback) | 58.698 | 4 | 13 | 1 + 6 = 7 | 1.831 | 4.551 (5.01 peak) | 3/3 crossed, 32.207 ± 0.142 s | 3/3, 32.073 ± 0.115 s |

[measured] — Appendix A §3.4. `C_field_s0` was packaged because it completed 3/3 on both the empty and +10 kg dashes with 0 lane exits (the highest-scoring and the rank-#1 candidates are `A3_s1` and `C_full_s2`).

### 3.11 Earlier sprint rounds (16–20 Nov) and what they teach

- F3v7: driven 100 m 17.74–17.90 s; frozen suite 53.06, **gate FAIL** (50 torque-gate failures). The earlier plain feed-forward net scored 72.0 with ~2.96 m/s top speed (gate pass). [measured] — Appendix K.
- F3v9_vkp_w09 (T22 frontier): driven 100 m 16.18–16.32 s, peak 7.46 m/s, sustained 6.63–6.69 m/s; 39-run battery 0 falls; 78 pushes 0 falls; field-course gate seeds 0/120 falls. Suite not re-run on it. The organisers' torque rule is broken for most of a full-speed dash. kp 58 in `deploy.yaml` failed the standing push (1/78). [measured] — Appendix K.
- The `orgsim` wrapper (organiser starter-kit physics + team additions) does **not** check the torque rule or the reliable-speed chain. [code] — `hybrid_gait_README.md` §5.
- Reading of the rows above [computed]: the hand-built 16–17 s dashes fail the torque gate, while Round-C's envsuite scores (50–58) were obtained with the gate enforced.

### 3.12 Dec lineage training recipe (finalists A and B)

- Cylindrical wheels (r 0.086 m, half-width 0.027 m, `condim 6`, 0.5 ms RK4); exact DC-motor torque–speed curves; organisers' measured/flipped leg braking curves (`org_p50`, `org_p50_brk60`, `org_p85_brk60`); dual 32–36 rad/s actual max wheel speed randomisation (50 % wheel joint damping, 50 % reduced motor no-load `v_nl`); 50/50 clean (0 ms / 0 noise) vs noisy (10–30 ms delay, uniform sensor noise). [code] — Appendix J.
- **Stage 1:** two-teacher phase-safe DAgger (stability/push-recovery teacher 0–5 m/s with 250 N hip/brake pushes and rough/payload worlds; high-speed trot/yaw/ramp teacher for flat sprints > 5 m/s, yaw turns, ±25° ramps) into one 768-512-256 ELU MLP; left-right mirror symmetry regularisation (`sym_coef 0.07`); zero-fall/zero-self-contact episode filtering.
- **Stage 2:** 30-iteration safety-constrained CPU-parallel PPO warm-started from Stage-1 weights: 5-iteration critic warmup, KL anchor `kl_coef 0.85` (2× weight on flat sprints vx > 5.0), mirror loss `sym_coef 0.06`, −50 immediate termination on any fall or self-contact, 75 % focus on 250 N hip/brake pushes and compound rough/payload worlds under 32–36 rad/s wheel limits.
- Validation numbers (model card, all [measured] in the team's own MuJoCo): see §10.5.

### 3.13 Training-time lessons that changed the plan

- Wheel curve bug (envsuite v1.2.2): the wheel curve now keeps the 45 rad/s no-load speed, so the wheel reaches 40 rad/s = 3.44 m/s. [code] — Appendix R.
- The organisers' 3 Dec hardware change (actual max wheel speed 33–35 rad/s) cuts the rolling ceiling to 2.84 m/s (33 rad/s, damping model) or 3.01 m/s (35 rad/s). [computed] — Appendix P.
- Rolling-only speed is capped near 3 m/s; everything above needs a trot/gallop leg gait (see §12).

---
## 4. xfarm, farms, scoring and xfarm-cli

### 4.1 What xfarm is

- `xfarm` = the team's job pipeline for training and testing policies without owning GPUs. Version **2.0.0** pins **envsuite v1.2.2**, requires Python 3.12+. [code] — `xfarm_v2.md` (Appendix Q).
- 0.3.1 → 2.0.0 changes: envsuite pin `v1.2.1` → `v1.2.2` (wheel motor-curve fix, environments PR #1); Python 3.10–3.13 → 3.12+; new command `xfarm combined`. v1.2.1 and v1.2.2 scores are **not comparable** (separate leaderboard sections). [code]
- **Policy lifecycle:** `new → smoke → submit → worker → score → publish → promote`. [code] — Appendix Q.
- **Compute targets:** `kaggle`, `colab`, `param`, `local`. [code]
- **Queue:** jobs are JSON files on the repo's `queue` branch, claimed with git commits (no server, no shared token; git history is the audit log). [code]
- **Train and eval are separate jobs** (`train.mode: split`). [code]
- Secrets: encrypted pool of Kaggle accounts; the pool password is shared out of band and is **not** stored here. [code]

### 4.2 `xfarm check` rules

| Rule | Meaning | Status in the Round-C run |
|---|---|---|
| `policy_rate` | policy runs at the right rate | ok (50 Hz, `policy_dt 0.02`) |
| `network` | architecture is plain and loadable | ok (360 → 16, 4 linear layers [512, 256, 128, 16], 381,840 params) |
| `latency` | laptop budget 5 ms p99 (warn only); RPi budget 20 ms | ok (p50 0.556 ms, p99 0.734 ms, 1 thread) |
| `action_std` | mean action std ≤ 0.5 | warn (training checkpoint mean 1.605; exported TorchScript is deterministic) |

[measured]/[code] — Appendix A §4.1.

### 4.3 `xfarm combined` and `orgcheck`

- Three pipelines feed one table: **E** envsuite (`xfarm eval`), **O** starter-kit sweep (`xfarm orgcheck … --terrain`), **R** sprint stress (`xfarm combined … --sprint`; default 3.0 m/s, 3 seeds, plus `combined_worst`, wheel-damping error ×0.5 / ×2, leg joint friction). A missing source makes the row `incomplete`, never a pass. [code]
- **Gate (all must hold):** E gate passes; O flat sweep has no fall; every R point except `combined_worst` survives on every seed; nominal sprint keeps torque ≤ 80 % of available for runs of at most 0.1 s. [code]
- **Score 0–100:** speed 0.40 (0.5·min(1, reliable/3.44) + 0.5·min(1, dash/3.44)); robust 0.25; tracking 0.15; terrain 0.10; efficiency 0.10. Missing terms drop out and the rest renormalise. Ranking: pass, then incomplete, then FAIL. [code]
- 3.44 m/s = free wheel speed (40 rad/s × 0.086 m). "reliable" = the speed actually *reached* at the end of the MRS chain, not the command. [code]
- Flags in the table's `checks` column: any speed > 3.44 × 1.05 m/s is flagged "legs pushing or simulator exploit". [code]

### 4.4 Farms and their scoring

| Farm | Content | Scoring v1 | Scoring v2 | Source |
|---|---|---|---|---|
| `farm_base` | envsuite v1.2.2 base suite, 23 envs | (see Appendix U) | — | Appendix U |
| `farm_speed` | five 100 m driver-steered courses: `course_flat`, `course_grass` (μ 0.6, bumps ≤ 1.5 cm), `course_marble` (μ 0.4), `course_bumps_5cm`, `course_bumps_10cm`; full stick, standing start; seeds 0,1,2 (15 runs) | mean 100 m time across the courses; seconds, lower better; any fall or unfinished run → no farm score | per run `100·(100/t)/5.54`; run at 5.54 m/s = 100 pts (18.05 s); fall = 0; course = mean of 3 runs; farm score = mean of 5 courses; uncapped | Appendix U |
| `farm_real` | sim-to-real gap scenarios (stress_voltage/kt/kp, cmd/obs delay, friction/rolling, grass/marble, payload mass/CoM, dash_standing_payload, stress_push, slope, obstacle, uneven, composite_60s, turn_at_speed) | placeholder, no score | `0.5·mean(scenario scores) + 0.5·min(scenario scores)`; 0–100 | Appendix U |

- The 5.54 m/s reference and the 50/50 split are explicitly "a choice / a judgement, not a measurement". [code]
- Farm sizes seen in results: `farm_base@1` 23 envs; `farm_real@3` 24 envs; `farm_speed@3` 30 envs. [measured] — Appendix A §4.

### 4.5 xfarm-cli (`xterra` command)

| Subcommand | Purpose |
|---|---|
| `doctor` | checks git, GitHub access, sibling repos, git identity (Round-C run: "All good") |
| `test` (`run`, `publish`, `video`) | run and publish tests; make videos |
| `train` (`new`, `card`, `terrains`, `run`, `compare`) | start/describe/compare training runs; terrain presets |
| `simulate` (`--smoke-only`) | laptop smoke test, then copy `final.pt` + `deploy.yaml` to the Pi over SSH with a checksum, then a live loop over Wi-Fi with a USB gamepad; PASS/FAIL. Physics waits for each action, so Wi-Fi delay does not change behaviour; a controlled delay comes from `--delay-ms`. Pi target: `--pi user@host` or `~/.xterra/pi.yaml` |
| `ship` (`board`, `check`, `generate`, `push`, `collisions`) | readiness, packaging, push to organiser repo (**never pushed** in the Nov runs), self/leg collision seconds |
| `gpu_bench`, `cpu_bench` | benchmark training hardware (Rudra GPU modes: pair / parallel) |
| `farm` (`list`, `new-env`, `new-scoring`, `check`, `release`, `rescore`) | manage farms and scoring versions |

[code] — `xfarmcli_README.md`, `xfarmcli_design.md` (Appendix Q).

### 4.6 What the xfarm-cli multi-farm run said (22 Nov, zero submission, `C_field_s0`)

- `xterra simulate --smoke-only`: 3/3 farms passed — `farm_base` (terrain_sweep_flat), `farm_real` (low_friction: score 69.434, 0 falls, vx 2.029 m/s, cot 0.682, gate pass), `farm_speed` (course_flat: score 78.47, 0 falls, vx 5.759 m/s, cot 0.674, gate pass). [measured]
- `xterra ship collisions` (terrain_sweep_flat, top_speed_fine, turn_at_speed): 0.000 s self-collision and 0.000 s leg-collision. [measured]
- Full numbers: §10.2. Packaging: `hg/submission/` (not submitted).

### 4.7 Timing experiments on xfarm evaluation (names only)

- Folder `BOX:/workspace/review/timing/` holds A4 (serial video), B4 (parallel dash) and `t_probe` results used to size xfarm eval runtime; contents not read for this compile.

---

## 5. Environments repo (envsuite), benchmarks and dark

### 5.1 `environments` repo (envsuite)

- Versions seen: v1.2, v1.2.1, v1.2.2 (CHANGELOG in Appendix R). Suite v1.2.2: **23 envs** in `farm_base`. [code]
- **v1.2.2 fix:** v1.2.1 put 40 rad/s into the wheel curve as its zero-torque point. 40 rad/s is the speed the wheel *reaches*; the curve's no-load speed is 45. So the free wheel stopped at 3.09 m/s instead of 3.44, and at 3 m/s only 1.79 N·m remained instead of 3.14 N·m, tripping the torque gate in steady cruising. v1.2.2 keeps 45 in the curve; 40 still caps the targets. [code] — `xfarm_v2.md`.
- **Gate** (envsuite): torque > 80 % of available for > 0.1 s, self-collision, or tilt ≥ 70°. [code]
- **`vx_max`:** default 5.0 m/s in v1.2.1/v1.2.2 when deploy.yaml/config.yaml set none; in v1.2 it was 3.0; dash speed reference 5.0 vs 3.5 (as stated in the envsuite README; the exact `_pick` logic was not independently verified). [code]
- Scenario families (names seen in results): `terrain_sweep_flat/uneven/stairs`, `top_speed_fine`, `turn_at_speed`, `dash_standing`, `dash_standing_payload`, `composite_60s`, `stress_*` (voltage, kt, kp, friction, push, rolling, obstacle, slope, stairs, drop, cmd_delay, obs_delay, payload_mass/com), `course_*`, `cross_slope_5deg`, `hard_stop_flat`, `steps_10cm`, `lateral_shuffle`, `stand_push_250n`, `low_friction`. [code]
- Full README: Appendix R.

### 5.2 `benchmarks` repo

- Holds `LEADERBOARD.csv` (read-only for us) and a self-hosted password-protected leaderboard site. The team does not publish there from the doc workflow. [code] — `bench_README.md` (not embedded, to avoid credential-adjacent lines).
- Reference used in our reports: entries with gate=True around 70.3–73.9 points had 31.78 s dashes; our `C_field_s0` envsuite gate was False because of torque use. [measured] — Appendix A §5.
- Organiser leaderboard updates seen on Discord: 5, 10, 13, 21 Nov, 1 Dec ("updated"), 2 Dec ("underway"); 3 Dec re-evaluation of all 23 teams (git log: "update the leaderboard table (all 23 teams re-evaluated, 2026-12-03)"). [organiser]
- Standing at 1 Dec (organisers' evaluator): `combined_v2` 2 falls / 1 self-contact / 7.02 m/s max vx; best on board IIT_8511 0 / 0 / 8.48. [organiser] — Appendix C §2.

### 5.3 `dark` (organiser starter-kit fork)

- `dark/` is the organisers' fork: starter kit, `scripts/sim2sim_mujoco_dhav1w.py`, `export_final.py`, `eval_hs_dhav1w.sh`, `submission/` (the files organisers load: `final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`). Never modified from our side in Nov runs; no push. [code]
- **Contract checks:** `export_final.py --check <final.pt>` prints `[OK] TorchScript loads. obs 360 -> action (1, 16)` for the Nov bundle. `dark` rejects raw `rsl_rl` checkpoints and any code it cannot import. [code] [measured]
- **macOS bash 3.2 trap:** `ship_check` scripts hit an empty-array failure on macOS's old bash. Workaround: avoid empty-array expansion. [code, from earlier notes]
- Full README: `dark_README.md` (`BOX:/workspace/uploads/mac/dark_README.md`, 18 KB; not embedded).
- Latest state on the Mac (5 Dec): `dark/submission/` carries the Single-Network model card (Appendix J); `dark` also has `Single_Network`, `combined_v2`, `gear_composite` submission folders (names only).
- Organiser's official benchmark package for teams: `MAC/official_bench_package/` (`run_benchmark.py`, `rollout_engine.py`, `scenarios.py`, `hardware_filter.py`, `official_contract.py`, `report.py`); README in Appendix O.

---

## 6. GPU_Runner

### 6.1 What it is

- A job system that lets teammates run training jobs on three server groups while holding only GitHub access; passwords stay on the bridge machine. [code] — `gpur_README.md` (Appendix S).
- **Flow:** push a job card (`jobs/*.yaml`) to GitHub → the **bridge** (single instance, runs on the a100 machine) assigns the job → results land in `results/xterra_####/`, code in `release-src/<name>/`. [code]
- **No duplicate or lost jobs:** before sending, the ledger records the intent (state `submitting`, with a token) and the Slurm job is tagged with it. [code]
- Card fields: goal, submitter, code, command, setup, est_hours, bots / est_vram_gib, gpus, cpus, server. [code] — `gpur_card.yaml`.

### 6.2 Servers

| Server | Hardware | Start mode | Limit |
|---|---|---|---|
| a100 | 5 × A100 40 GB | direct start | no time limit |
| h100 | MIG slices via SLURM | SLURM | 36 h |
| rudra | 2 × A100 80 GB per node via SLURM | SLURM | 96 h; login nodes behind one address, pool of 2 connections, retry/backoff; `gpu-runner connect rudra` lasts 8 h |

[code] — Appendix S.

### 6.3 States and health

- Job states seen: `submitting, queued, running, done, failed, oom, cancelled, refused`. Server health: Healthy / Degraded / Stale / Unreachable. [code] — BOARD (Appendix S).
- `PARAM` (paramfarm) is an older separate queue on Rudra: queued → submitted → running → done / incomplete / broken / oom / timeout / failed / killed, using an SSH ControlMaster/ControlPath socket. [code]
- Job numbering used in our work: `xterra_5016..5021` (Stage 3), `5025..5030` (Round C), `5031/5038/5040` (farm results). [measured]

### 6.4 Use for training and sim-to-real

- Training arms run as GPU jobs; `train.mode: split` sends the eval to CPU envsuite jobs. [code]
- The BOARD copy (Appendix S, undated snapshot, some rows redacted in the source) lists team jobs such as `xterra_1282/1283/1295/1296` "Sim2real (base arm, motor/kp/latency DR) from C_full_s2" (done, a100), `xterra_1297..1299` "X1 driving policy: fine-tune team RMA r10j/r10k (sim2real-policy)" (done, a100) and `xterra_1317` "S2 quick round 2: all 9 held-out drivers, seed 0, up to 100 …" (done). Results of these jobs were not read. At that snapshot `rudra` was Unreachable (0/10 worked). [measured: board rows]
- Note: our Round-C jobs used the `xterra_50xx` numbers, so the board snapshot and the Round-C numbering are different series or different periods; not reconciled.

---
## 7. Reward function breakdown

Two independent reward analyses exist. Full text of both is embedded (Appendix B and Appendix C).

| Audit | Date | Scope | Source |
|---|---|---|---|
| Reward audit ("Reward terms and overlaps") | 20 Nov 2026 | every reward term used across reward sets F0–F5, F1-BT, F1-B3, J (1106), R6, S6; maths, weights, overlaps, measured findings | `BOX:/workspace/reward_audit/REWARD_TERMS.md` (+ `.html`) = Appendix B |
| Reward conflicts and fixes | 1 Dec 2026 | the sf28 fast stack (mid gear `sf_L23`, sprint gear `H15b`) and the mk9 base net; 7 conflicts C1–C7, resolved configuration | `ops/rewards/REWARD_ANALYSIS.md` = Appendix C |

### 7.1 How the 20 Nov audit worked

- Evidence tags: **[A]** analytic from code constants, **[M]** measured on the box, **[S]** analytic tracking plus a measured penalty slope, **[L]** from training logs. A formula marked † is the standard form still to be checked against the repo file. [code]
- Overlap measures defined: share, within-speed-bin correlation, IoU, Wasserstein shift, gradient cosine. **Gradient cosine was never computed** (needs per-term value heads). [code]
- Reward sets compared: F0–F5, F1-BT, F1-B3, J (1106), R6, S6. [code]
- Scripts: `dump_cfg`, `inventory`, `analytic`, `run_sweep`, `analyze`, `pairs`, `turn`, `semi`, `s6_semi`, `train_logs` (`BOX:/workspace/reward_audit/README.md`). [code]

### 7.2 Findings of the 20 Nov audit (measured unless noted)

| # | Finding | Evidence | Tag |
|---|---|---|---|
| 1 | `x_lane` is **0.70 of the 1.02 per m/s** penalty slope in F1 (it penalises position, which grows with distance); corr(vx, x_lane) = −0.72 / −0.79 | Q5, pair 8 | [M] |
| 2 | Free positive terms (sideways + turn kernels) pay a standing robot ≈ **2.6 /s** (14–15 % of F1 return each), like an alive bonus. Running at 7 (≈ 4.4 /s) beats standing only if falls are rarer than ≈ 1 per 18 s | pair 9 | [A/M/S] |
| 3 | Action-rate and smoothness cost is **2.4–4× larger at cmd 7 than at cmd 4**; corr with vx = −0.61 / −0.64 / −0.79; section-6 total turns negative from 5 m/s | pair 5 | [M] |
| 4 | Leg torque use is at max on **≈ 80 % of steps**; corr(vx, u_leg) = 0.82–0.99 — a hard limit rather than a reward conflict (it would fight speed in r5 and x-gate) | pair 3 | [A/M] |
| 5 | Progress caps below 7 m/s limit several sets (best speed at cmd 7 equals the cap: F0, himloco, RMA4, r10, r12–r14, section 6: 3.0; draco, r9: 3.5; x-gate: 4.5; r11, r13b: 5.5). BT, B3, r6–r8, train_fast pay up to the command. Progress = 42–56 % of F1 return but constant when vx ≥ cmd | pair 2 | [S/M] |
| 6 | Body tilt vs speed rejected on flat: corr(vx, tilt) < 0.08 and body height rises with speed. Rough ground not tested | pair 4 | [M] |
| 7 | Turn tracking vs heading drift is not a reward conflict (x_lane is 0 in turns); the gap is coverage: at ωz = 0.5 policies reach 0.48 rad/s at vx = 2 but only 0.19–0.21 at vx = 3; BT samples turn commands only at vx ∈ [0, 2] | pair 6 | [M/A] |
| 8 | Launch vs posture not supported by the section-6 proxy (posture cost in first 2 s is lower than in cruise: 0.51 vs 1.49, F3v7). F1 launch terms not measurable (launch window not logged) | pair 7 | [M] |
| 9 | IoU is useless for dense terms (1.0 between every pair of always-on terms); "share is not pressure" (progress 55 % of return yet no gradient above the command) | Q4 | [M] |
| 10 | Forward-speed exp × its own cap: the earlier doc's 0.89 is wrong for BT and B3 (σ = 1.05 gives 0.797 at 6.5). It is the bottleneck on F0 (σmax 0.25/0.4: slope 0.06–0.08 at 6.0), not on F1 (slope 1.33 beats penalty slope 1.02 at 6.9 m/s, so F1 peaks at 7) | pair 1 | [A/S] |
| 11 | Section-6 / HIM-PPO set peaks below 7 m/s: penalty slope 1.71 per m/s vs tracking slope 0.36 at 6.9 | Q2 | [S] |

### 7.3 Reward set answers (Q1/Q2)

- **F3v7 (commit 2d8051d in dark, 16 Nov, "sprint gait policy (MLP actor + gait generator), forward speed 6.5")** = checkpoint B3s2 + heading hold + a hand-written input layer; reward set = t18 arm B3 (BT's terms minus yaw linear term, yaw tracking k = 0.4, σmax = 0.25). Main weights: track_x 1.0 (k = 0.15, σ ∈ [0.1, 2.24]), x_lin 0.3, y 1.0 + 0.3, avg_xy 0.5, yaw 1.0, progress 1.0 (cap 8, to command), off_direction −0.5, x_lane −0.25, launch_speed 4.0, overspeed −0.5, gait 0.8 / −1.6 / 1.2, termination −750 × Δt, γ = 0.995. Unverified: which t18 run produced seed 2. [A]
- **Set J (1106):** track_vx 2.5 with the ACS kernel, speed 6.0, heading −16, lateral −8, yaw_rate_zero −10, joint_limits −10, torque_sat −2, sat_run −0.05, termination −4; γ = 0.99; the h100 config sets speed 10. [A]
- **R6 / S6:** train_fast round 6 `plan.json` s_f12 equals dark r6-s-f12 (σmax 2.24, progress cap 8 with cap_to_command, no x_lane); S6 is xfarm's `TASK_NAMES` rewards map (HIM-PPO). [A]

### 7.4 Ranked fixes (20 Nov; **none of the A/B tests has been run**)

| # | Fix | Evidence |
|---|---|---|
| 1 | Speed-neutral lane term (merge x_lane, off-direction, sideways speed at speed, heading drift, yaw-rate-no-turn into one heading-error term + one speed-normalised sideslip term) | x_lane is 0.70 of penalty slope [M] |
| 2 | Speed-normalised action rate and smoothness (× (2 / max(2, |cmd|))²) | 2.4–4× larger at cmd 7 [M] |
| 3 | Lift progress caps (max_progress_rate 8, cap_to_command) + linear tent kernel | sets peak at their cap [S] |
| 4 | Remove the free alive bonus (kernels × clip(vx / cmd, 0, 1) or `DARK_PRODUCT_K`) | ≈ 2.6 /s to a standing robot [A/M] |
| 5 | Actuator headroom (wheel torque reserve u0 = 0.70, weight −0.25) and turn coverage (vx range [0, 2] → [0, 6]) | leg u at max 80 % of steps; yaw 0.2 of 0.5 rad/s at vx = 3 [M] |

Drop candidates (share < 0.5 % at every command, no rule served on flat): F1 wheel action rate, wheel smoothness, flat orientation; section-6 orientation_l2, touchdown_count and the wheel action terms. Termination and self-collision stay. [M]

*Connection to Nov work:* fix 2 (speed-normalised smoothness) is the same idea as the Stage-3 arm A2b (`s(v) = max(s_min, (v0/max(v,v0))^p)`, p = 2) and fix 1 corresponds to A3 MergedDrift; both were actually run in Stage 3/Round C (§3.8, §3.9).

### 7.5 The 1 Dec reward conflict note (sf28 / mk9)

**Bottom line [calc/eval]:** the fast policies are rewarded far more for speed than penalised for self-contact. Above ~6.5 m/s the quadratic speed bonus is worth 10 to 80 per step; a self-contact costs 1 and a 1 cm clearance violation costs 0.3; only a fall ends the episode. That matches the organisers' 30 Nov report (self-contact and 1–3 cm near misses at 8–11 m/s without falling; falls only on 25° ramps and 10 kg shifted-CoM at 8–9 m/s).

| Conflict | What | Tag | Fix proposed |
|---|---|---|---|
| C1 | Speed bonus vs self-contact/clearance: mid `2.5(v−4)²` = 10 / 22.5 / 40 / 62.5 / 84 at v = 6 / 7 / 8 / 9 / 9.8; sprint `4.5(v−5.5)²` = 1.1 / 10.1 / 28.1 / 55.1 / 83.2. Penalties flat: self-contact step 1; clearance shortfall 0.48 at 1 cm, 1.92 at 2 cm, 4.32 at 3 cm | [calc] | `self_contact_vs_bonus = found × (5 + bonus_w (v−v0)²)`; clearance barrier weight −40, scale 0.03; terminate on self-contact force > 30 N in sprint |
| C2 | No term guards the pair that touches (calf into hip); sf28 only guards wheel–wheel distance. All three 25° falls had "calf into hip on all four legs, up to 101 N" | [code]/[eval] | `calf_hip_barrier` (−20, margin 0.25 rad, calf limit −2.80 rad) |
| C3 | Overspeed free between 7 and 8.5 m/s; network never sees commands above 8.5. cmd 8 peaked at 9.18 m/s; cmd 9–11 gave 6.6–6.8 | [code]/[eval], hypothesis for cause | overspeed on all commands (slack 0.3); clip command inside the policy (`HG_VMAX`) |
| C4 | Payload and friction taper in one term only; other speed terms demand full command under 10 kg | [code]/[eval] | one target `v_ref = min(cmd, v_safe)` in all speed terms; `low_z_floor` 0.41 → 0.38 m when payload > 5 kg |
| C5 | Slopes never trained past 12°; posture terms fight the slope. Holding on a slope needs a wheel speed offset: 15° empty 1.25 N·m → 1.4 rad/s; 25° empty 2.04 N·m → 2.3 rad/s; 10 kg: 1.80 N·m → 2.0 rad/s (15°), 2.93 N·m → 3.3 rad/s (25°) | [calc] | ramps 15–28° on ~15 % of tiles in short 3–4 m runs; slope-relative orientation (0.6 × slope) |
| C6 | Hips locked at speed vs yaw at speed: base branch turns at 27–30 % of commanded yaw at 1–2 m/s and 10–18 % at 3 m/s | [code: model card] | hip limit `q_max0 + 0.15·|wz_cmd|` |
| C7 | Payload latch `PL_MAX = 3.0` gates the sprint in `combined_v2`; estimate "can rise above 3.0" on an empty robot; real friction/backlash may trip it | [code] | remove the gate; verify on the real robot in the practice slot |

- Standing as of the note: `sf28` (30 Nov eval) 5 falls / 6 self-contact / 9.18 m/s; `combined_v2` 2 / 1 / 7.02 m/s, 100 m 19.8–22.8 s in the team's own sims (model card). [eval]/[code]
- 4-day plan in the note (Day 0 baseline run of the bench on `combined_v2`, `sf28_nov30`, `C_full_s2`, `mk7_v1`; Day 1–3 fine-tunes with C1–C5; gates such as `dash_full` t100 ≤ 14.5 s) was a **plan**; no results from it were found. [code]
- New reward code: `ops/rewards/fixes.py` (mjlab-style functions). [code]

### 7.6 sf28 reward stack (for reference)

Full term tables: Appendix C §3. Key lines: mid-gear `safe_com_vx_convex_bonus` +2.5 (v0 4.0); sprint +4.5 (v0 5.5); `directional_progress` +6.0; `self_collisions` −1.0; `sagittal_ipsilateral_clearance` −12 (wheel FL–RL / FR–RR only); `low_z_floor` −150 / `high_z_ceiling` −30 (z band 0.41–0.485 m); terrain mix flat .25, grass .15, bumps5 .25, wave .10, slope10 .10, obstacles10 .15; payload 5–12 kg in 50 % of episodes (CoM ±7 cm xy, −2…+14 cm z), μ 0.3–1.1, delay ≤ 20 ms, pushes 100–300 N. [code]

---

## 8. Checks and correlation

### 8.1 Automated checks that exist

| Check | What it verifies | Where | Tag |
|---|---|---|---|
| `xfarm check` | policy_rate, network, latency (5 ms laptop budget), action_std (≤ 0.5) | §4.2 | [code] |
| `xfarm combined` checks column | O headline numbers recomputed from `runs.csv`; E MRS recomputed from `mrs_table`; gate flag vs reason count; survival / longest > 80 % torque run / mean vx recomputed from 50 Hz step logs; speeds > 3.44 × 1.05 flagged | `xfarm_v2.md` | [code] |
| `dark/scripts/export_final.py --check` | TorchScript loads, obs 360 → action (1, 16) | §5.3 | [measured] |
| `xterra ship check` / `ship collisions` | readiness, self/leg collision seconds | §4.5 | [measured] |
| `tests/test_speed_fixes.py` | env-flag switches are bit-identical to the old behaviour when off | Appendix A §1 | [measured] |
| HIL `organizer_parity.py` | brief / constants / CRR / 70° fall / deploy-vs-constants gate | Appendix N | [code] |
| HIL `--constants check` | warn if deploy.yaml diverges from `dhav1w_constants` (final eval uses those) | Appendix F | [code] |
| `proof.sh` (sim2real_env) | `--s2r off` is bit-identical (first 50 log columns, `np.array_equal`) to the original world | Appendix O | [code] |
| Max-speed proof scripts | `check_fk.py` and attainability scripts (`attain.py`, `attain2.py`) | `BOX:/workspace/max_speed/` | [computed] |
| Zero-submission rule | `xfarm`/`xterra ship` runs in Nov were done with **no push** | Appendix A | [measured] |

### 8.2 Cross-checks between our numbers and the organisers' numbers (there is no formal statistical correlation study)

- **No dedicated sim-vs-organiser correlation analysis was found.** What exists is side-by-side comparison; the table below states it with its evidence.

| Comparison | Our side | Organiser side | Reading |
|---|---|---|---|
| Falls under stress | Round-C `farm_real@3`: 23 / 24 scenarios with 0 falls; `farm_base@1` 7 scored falls of 516 | 30 Nov (team 5709, `sf28`): 5 falls (25° slope 3, 10 kg payload 2) | Different policy lineage (Round-C vs `sf28`) and different scenarios: our suite had no 25° ramps or the organisers' shifted-CoM payload at 8–9 m/s [computed from scenario lists] |
| Self-contact | Round-C: 0.000 s leg-collision; self_collision_s 0.6 s on farm_base | 30 Nov: 6 self-contact rows (e.g. 145-step rear-right calf/hip touch at 20 N on flat vx +11) | The reward audit says the policy is paid to touch; HIL/bench rows reproduce calf-hip contacts (Appendix H) |
| Peak speed | `farm_speed` mean 5.7–5.8 m/s on flat/marble, peak 6.2–6.7 m/s dashes | 9.18 m/s peak at cmd 8 (overshoot); cmd 9–11 gave 6.6–6.8 | Different policies; the cap pattern matches reward-audit item 5/C3 |
| Pi vs laptop latency | M4 p99 0.80 ms | Pi p99 6.3–7.8 ms (quiet) | ratio ≈ 8–10×, i.e. the ×10 assumption turned out reasonable for a 600-wide MLP, but that was not designed as a test [computed] |
| Mac vs Pi dynamics RMSE | — | — | planned (< 0.05 m/s, < 1°), "pending", not run (Appendix I) |
| Wheel-contact gate (finalist B) | 2/10 on roll cases in HIL | organisers' roll gate ≥ 99 % wheels down | HIL reproduces a gate the organisers' evaluator does not simulate (Appendix H) |

### 8.3 Correlation inside the reward audit (for the "correlation" request)

- Within-speed-bin correlations and shares are the audit's main tool (§7.1–7.2). Reported values include corr(vx, u_leg) 0.82–0.99; corr(vx, action-rate/smoothness) −0.61 / −0.64 / −0.79; corr(vx, x_lane) −0.72 / −0.79; corr(vx, tilt) < 0.08; posture-vs-tracking in first 2 s +0.05 to +0.51 (F3v7). [measured] — Appendix B.

### 8.4 Timing / jitter / thermal checks on the Pi

See §2.6 (rows 11–16): jitter, spikes, thermal drift all measured on 5 Dec.

---

## 9. Sim-to-real benches

Several distinct things carry this name; keep them apart.

| # | Bench | What it is | Dates | Source |
|---|---|---|---|---|
| 1 | `farm_real` (xfarm) | scenarios chosen because each tests a simulator-vs-robot gap; score = 0.5·mean + 0.5·min | Nov | §4.4, Appendix U |
| 2 | `xfarm combined --sprint` | 3.0 m/s sprint-stress points plus `combined_worst`, wheel-damping error ×0.5/×2, leg friction | Nov | §4.3, §10.2 |
| 3 | **DHAV-Hy Sim-to-Real Benchmark** (`bench_review/run-sim2real-bench`, package `envsuite`) | 30 real-world factors × 4 levels, plus all-at-once Halton stress and a worst-case search, per-factor margins, gates, HTML report | Nov–Dec | below, Appendix O |
| 4 | **`sim2real_env/`** on the Mac: drive world + s2r layer + gate + standard bench | profiles `off/nominal/hard`, `gate_s2r.py`, `bench_std.py`, 10 random tracks, driving GUI | up to 5 Dec | below, Appendix O |
| 5 | **HIL** (`ops_kit/hil`) | real-time Mac body + real Pi brain | 2–5 Dec | §2 |
| 6 | Cross-engine check in Isaac Sim | `ops/isaac/` scripts written for Isaac Sim 5.1 / Isaac Lab 2.3.2, "will first run on the rented GPU" | 1 Dec | `ops/README.md`; **no results found** |

### 9.1 Sim-to-Real Benchmark (bench 3)

- Question: "before this policy goes on the real robot, how much real-world imperfection can it take?". Plain MuJoCo, CPU only. Works with `.pt`/`.onnx`/Python wrapper and on any of the upstream suite's 39 environments plus four built-in scenarios. [code]
- **Every factor range is ASSUMED** (`source: assumed`); "A PASS means the policy tolerates those assumed ranges in simulation. It is not proof the policy will work on hardware." [code]
- 30 factors, levels mild → severe (examples):

| Group | Factors and levels |
|---|---|
| Actuation | `supply_voltage` 0.95/0.85/0.75/0.65×; `torque_constant` same; `leg_kp` 0.9/0.75/0.6/0.5×; `strength_mismatch` 0.03–0.15; `joint_friction` 0.2/0.5/1.0/2.0 N·m; `battery_sag` 0.02–0.15 per kW; `backlash` 0.002–0.02 rad; `joint_compliance` 0.0002–0.002 rad/N·m; `thermal_derating` start 85–115 °C |
| Timing | `cmd_delay_leg`, `cmd_delay_wheel` 10/20/40/60 ms; `obs_delay` same; `cmd_jitter` 5–40 ms; `frame_drop` 1/3/6/10 %; `action_filter` 0.2–0.8; `control_rate_jitter` 5–30 % |
| Sensing | `gyro_bias` 0.005–0.04 rad/s; `gravity_bias`; `encoder_offset` 0.005–0.04 rad; `encoder_quant` 0.0005–0.006 rad |
| Dynamics | `air_drag`; `trunk_mass_error`; `trunk_com_error` 0.005–0.03 m; `cable_drag` 1–10 N; `cable_tug` 1–8 N std |
| Contact | `wheel_slip` 0.2–0.7; `rolling_resistance` 0.001–0.012; `tyre_softness` 0.5–4 |
| Simulator sensitivity | `sim_timestep` 0.5/2/4/8×; `solver_iterations` 0.5/0.25/0.1/0.05× |

- Gates (from the README): baseline ≥ 0.9, margin N = 2, combined ≥ 0.8, parity ≤ 1e-3. Trial success = timeout/completed and progress ≥ 0.5. Thermal model: first-order, assumed constants (25 °C ambient, derating 80 → 120 °C to 50 % torque, RC = 96 s). [code]
- Frozen suites underneath: `bench_review/run-sim2real-bench/docs/FROZEN_SUITES.md` (21 KB; not read in detail). **No results of running this benchmark on a team policy were found in the files read.**

### 9.2 `sim2real_env/` (bench 4, 5 Dec)

- Physics = the organisers' MuJoCo loop (0.5 ms step, policy 50 Hz, mirrored `measured_p50` leg curve). The policy only receives what its `deploy.yaml` declares. Nothing here trains anything. [code]
- Profiles `off | nominal | hard`; sampled per episode from a seed; `RANGES` dict in `s2r.py` is provisional. Examples (nominal / hard): `act_delay_ms` 0–20 / 0–30; `act_jitter_ms` 2 / 4; `obs_delay_ms` 0–10 / 0–20; `gyro_noise` 0.01 / 0.02; `gyro_bias` ±0.02 / ±0.04; `tilt_bias_deg` ±2 / ±4; `jpos_noise` 0.001 / 0.003; `jvel_noise` 0.05 / 0.15. [code]
- **Gate** (`gate_s2r.py`): 21 runs per profile and seed, default profiles nominal+hard, seeds 0,1,2. Cases and pass criteria (provisional): `rough_full`/`rough_6` (no fall, roll max ≤ 15°, roll rms ≤ 5°, yaw-rate rms ≤ 0.5 rad/s, lane error ≤ 0.5 m), `slip_full`/`slip_6`, `peak_full` (peak vx ≥ 9.0, 100 m reached), `roll_{flat,rough}_{1,2,3}` (all four wheels down ≥ 99 % of steps), `hands_off_{5,7,9}`, `turn_{2,5,8}` (measured/commanded wz 0.7–1.3), `spin`, `brake_full` (pitch ≤ 30°, end speed ≤ 0.5 m/s), `push_{2,5}` (250 N, roll ≤ 35°). [code] — Appendix O.
- Standard bench (`bench_std.py --suite standard|stairs|evsweep|diag|full`), 10 unseen procedural random tracks (`random_tracks.py`, world tracks 15..24), 13 tracks in the drive world, driving GUI. [code]
- **Results from the gate on a named policy:** not found (the README documents smoke results in `res/` that were not read).

### 9.3 Organiser "Policy Benchmark" spec (`xterra_review/docs/spec.txt`)

- Logging quantities, 50 Hz eval records, stress axes, selection criteria, a reward-term table, sim-to-hardware gaps and hardware measurements. Embedded in Appendix T.

### 9.4 Local bench of 78 organiser-mirror cases (`ops/bench`)

- 78 scenarios run through the organisers' own MuJoCo sim2sim: **om_*** (34, mirror of the hidden eval: flat sweep vx −1…+11, vy and wz, 150 N push at 5 m/s, 15° and 25° ramps, 10 kg at CoM (+5,+5,+10) cm), **ps_*** (30, problem-statement conditions: 250 N × 0.1 s pushes, 10 kg CoM extremes ±7/±7/+14, μ 0.4/0.6/1.0, 5 and 10 cm uneven, yaw at 3 and 6 m/s), **dash_*** (7, 100 m from standing at full stick, 11 and 6 m/s; μ 0.5; 10 kg; uneven), **rw_*** (7: downhill, cross-slope, 15° + 10 kg, μ 0.3, stairs). [code] — `ops/README.md`.
- Runs write `REPORT.md` with falls, self-contact rows, near misses (< 3 cm), speed-curve monotonicity flags, ramps, payload, pushes, yaw, friction and 100 m times. [code]
- `ops/README.md` says explicitly: "no simulation was executed here" for that (1 Dec) workspace; the first real run was left to the team. Whether it was later run: see the HIL and finalist runs (§2.7) which use the `s2r_hil.py` suites, not necessarily this suite. [code]

---
## 10. Results

All numbers in this section are [measured] unless tagged otherwise. Tag [organiser] = produced by the organisers' evaluator.

### 10.1 Peak and maximum speeds (answers to "speed / maximum / v_max / peak achieved")

| Quantity | Value | Context | Source |
|---|---|---|---|
| Highest speed recorded for team 5709 by the organisers | **9.18 m/s** peak at cmd 8 (overshoot; cmd 9–11 collapsed to 6.6–6.8 m/s) | `sf28`, organiser eval 30 Nov [organiser] | Appendix C §2, §4 C3 |
| Leaderboard max vx, 1 Dec | `combined_v2` 7.02 m/s; best on board IIT_8511 8.48 m/s | [organiser] | Appendix C §2 |
| Team's own hand-built sprint | peak 7.46 m/s, sustained 6.63–6.69 m/s, driven 100 m 16.18–16.32 s (`F3v9_vkp_w09`, 20 Nov) | own bench, torque gate broken most of the dash | Appendix K |
| Round-C dash | peak 6.23–6.74 m/s; mean 5.72–5.83 m/s; 100 m 17.43–17.79 s | envsuite v1.2.2 | Appendix A |
| `dark` 0..8 m/s sprint pass | steady-state 5.491 m/s, 9/9 rollouts 0 falls | `C_field_s0` | Appendix A §4.2 |
| Dec Single-Network model card | OB peak 6.09 m/s; clean zero-noise speed sweep peak 5.50 m/s (40 rad/s), 5.54 (35), 5.15–5.22 (33) | team MuJoCo | Appendix J |
| Hardware ceiling (proved) | 16.40 m/s; wheel-only < 3.440 m/s; reduced-model necessary bound ≤ 13.22; constructed gait ≥ 8.617 m/s | [computed] | §12 |
| Policy command range | `lin_vel_x ∈ [−0.5, 8.0]` (both lineages) | [code] | Appendix A, J |

### 10.2 Round-C zero-submission verification (22 Nov, packaged `C_field_s0`)

| Test | Result | Source job / path |
|---|---|---|
| `farm_speed@3` (30 envs) | **84.451 points**; 15/15 100 m runs finished, 0 falls | `xterra_5040` |
| …`course_marble` | 100.80 pts, 17.91 s mean, vx ≈ 5.82 | |
| …`course_flat` | 99.74 pts, 18.10 s | |
| …`course_grass` | 87.03 pts, 20.74 s | |
| …`course_bumps_5cm` | 75.22 pts, 24.01 s | |
| …`course_bumps_10cm` | 59.46 pts, 30.37 s | |
| `farm_speed@3` extras | `cross_slope_5deg` 67.212 (3/3), `hard_stop_flat` 61.483 (3/3); 28-scenario aggregate score 60.620, falls 7, self_collision_s 0.600 s, leg_collision_s 0.013 s | |
| `farm_real@3` (24 envs) | **46.237** = 0.5·59.488 + 0.5·32.987 (min = `stand_push_250n`); 23/24 scenarios with 0 falls; 264/267 = 98.88 % trial survival; only `stress_push` had 3 falls (12/15 survived) | `xterra_5038` |
| …collisions | leg_collision_s 0.000 s; self_collision_s 2.760 s only in `stand_push_250n` (3/3 survived) | |
| …sim-to-real scenarios (100 % survival) | `course_grass` 80.07, `course_marble` 77.21, `low_friction` 69.43, `cross_slope_5deg` 67.21, `hard_stop_flat` 61.48, `steps_10cm` 50.61, `lateral_shuffle` 43.98, `stand_push_250n` 32.99 | |
| `farm_base@1` (23 envs) | **57.086**; robust speed 1.747 m/s (6.65 % stress degradation); nominal top speed 4.613 m/s; scored survival 509/516 = 98.64 %; 7 scored falls (4 high-speed stairs vx ≥ 3.5 on seed 0 + 3 extreme `push_p2_00`); `stress_drop` 12/15; `stress_stairs` 7/12 | `xterra_5031` |
| `xfarm combined --sprint` | 48/48 gated trials survived (16 conditions × 3 seeds) at vx 3.169 m/s, yaw drift 0.75°; `voltage_0.9` 3.072; `wheel_kd_x0.5` 2.952; `wheel_kd_x2` 3.281; only ungated `combined_worst` (90 % voltage, 30/15 ms cmd delay, 20 ms obs delay, μ 0.4, +10 kg, three 1.1 m/s lateral pushes at 3.0 m/s) tipped at t = 4.3–5.3 s | `combined_table.json` |
| Organiser `dark` suite | **101/101 rollouts, 0 falls**: flat 31/31, terrain flat/uneven/stairs 17/17 each, +10 kg 10/10, 0..8 m/s sprint 9/9 | `results/dark_eval_hs/` |
| `dark` tracking metrics (flat) | vx_err_rms 0.1211 m/s, yaw_err_rms 0.3542 rad/s, track_lin_exp 0.7459, leg_tau_mean 7.63 N·m, wheel_tau_mean 1.03 N·m, CoT 0.5773 | |
| `dark` +10 kg | vx_err_rms 0.4288, leg_tau_mean 14.62 N·m, CoT 0.4707 | |
| Torque gate on envsuite v1.2.2 | gate = False: joint torque exceeds 80 % of available for > 0.1 s at ≥ 0.50 m/s and in turns (vs gate = True entries of 70.3–73.9 with 31.78 s dashes on the organiser leaderboard) | Appendix A §5 |
| Turn/strafe guard | stationary `vx = 0, vy ≠ 0` and in-place yaw commands are held near 0 by the wrapper's guard; steering while moving tracks cleanly | Appendix A §5 |
| High-speed stairs | `C_field_s0` clean up to 3.25 m/s (17/17 in `dark` ≤ 2.0; 47/51 in `terrain_sweep_stairs`); `C_full_s2` 51/51 in `terrain_sweep_stairs` and 18/18 in `stress_stairs` | Appendix A §5 |

Discrepancy to know: the model card for `C_field_s0` says 82/82 for flat + terrain; the Round-C summary says 101/101 for the full `dark` suite; the pasted 22 Nov summary variant says 92/92 for dark + payload. They count different sub-sets. [measured, three sources]

### 10.3 Earlier rounds (16–21 Nov)

| Item | Result | Source |
|---|---|---|
| F3v7 driven 100 m | 17.74–17.90 s | Appendix K |
| F3v7 frozen suite | score 53.06, gate FAIL (50 torque-gate failures) | Appendix K |
| Earlier plain feed-forward net | score 72.0, ~2.96 m/s top speed, gate pass | Appendix K |
| BTs3 driven 100 m (phase 0) | 18.58 / 18.60 s | `hg_RESULT_phase0.md` |
| F3v9_vkp_w09 | driven 100 m 16.18–16.32 s, peak 7.46 m/s; 39-run battery 0 falls; 78 pushes 0 falls; field-course gate seeds 0/120 falls; kp 58 failed standing push (1/78) | Appendix K |
| Stage 1 baseline (21 Nov) | F3v7 suite ~58.08, dash ~31.9 s, robust 1.76 m/s | earlier xTerra summary |

### 10.4 Organiser evaluation of team 5709 (30 Nov) and leaderboard

| Item | Value | Tag |
|---|---|---|
| Submission | `sf28` (submitted 29 Nov) | [organiser] |
| Falls | 5 (25° slope 3, 10 kg payload 2) | [organiser] |
| Self-contact rows | 6 (e.g. a 145-step rear-right calf/hip touch at 20 N on flat vx +11 with no fall; near misses 1.3 cm at vx +8, 2.7 cm at +10, 2.7 cm at 15° / +11) | [organiser] |
| Peak speed | 9.18 m/s | [organiser] |
| Flat sweep | cmd 8 peaked 9.18; cmd 9, 10, 11 gave 6.6–6.8 | [organiser] |
| 10 kg payload with CoM (+5, +5, +10) cm | vx +8 and +9 flip over at 9–10 s | [organiser] |
| 25° falls | all 2–3 s after the start; "calf into hip on all four legs, up to 101 N" | [organiser] |
| 15° standstill | slid back at 0.56 m/s | [organiser] |
| 1 Dec leaderboard | `combined_v2`: 2 falls, 1 self-contact, 7.02 m/s | [organiser] |

Sources: Appendix C §2, §4; Discord compile (Appendix M). Leaderboard update dates: §5.2.

### 10.5 Dec Single-Network model card (team MuJoCo, 0.5 ms RK4, cylindrical wheels)

| Suite | Wheel limit | Falls | Self-contacts | Key metrics |
|---|---|---:|---:|---|
| Realistic 83-scenario stress bench (`vnl_33`) | 33 rad/s lower `v_nl` | 1/83 | 0/83 | 77/83 hard safety; 4/4 250 N pushes 0 falls; peak 6.09 m/s |
| same (`damp_33`) | 33 rad/s XML damping | 4/83 | 0/83 | 77/83; 3/4 pushes |
| same (`base_40`) | 40 rad/s | 4/83 | 0/83 | 77/83; 4/4 pushes; 5/6 yaw; peak 6.09 |
| Official eval battery (`dark-main`) | 40 | 0/69 | 0/8 | 0/3 push falls; 0.000 m stand drift |
| 40-run generalisation battery (`G3b`) | 40 | 0/40 | 0/40 | 0 runs with knee < 8 cm |
| Steep ±20° / ±25° ramps (`updn`) | 40 | 0/12 | 0/12 | 12/12 pass |
| Clean zero-noise speed sweep (cmd 3–9) | 33 / 35 / 40 | 0/28 | 0/28 | peak 5.50 (40), 5.54 (35), 5.15–5.22 (33) |
| Zero self-collisions overall | all | — | 0/297 runs | |

Final-bundle claims for the two finalists (as written in `final_bundle_INSTRUCTIONS.md`, [measured] in team MuJoCo): A `v30_ppo_it030` — 0/297 self-contacts, 4/4 B2 250 N pushes, 12/12 ±25° ramps, 0/69 dark-main falls, 6.09 m/s OB peak (5.22–5.54 clean); B `v27_r1` — 74/84 pass, 80/84 safe (`base_40`); 77/83 pass, 82/83 safe, 1 fall, 0 SC (`damp_33`); 6/6 yaw; 6.15–6.24 clean (5.47 at 33 rad/s); 10/12 ±25° ramps (4 falls / 2 SC on `vnl_33`, 1/8 SC on `dark-main`). The **Pi HIL bench contradicts the rosy ramp/dash claims** (§2.7: 0/10 on 25° ramps, 0/5 plain dashes for both).

### 10.6 Max-speed proof results

See §12.

### 10.7 What was *not* measured (results gaps)

- Real-robot results of any kind: none in the files (no physical robot test is recorded).
- Mac-vs-Pi RMSE, 30-minute soak, cockpit unplug test, 20 teleports: not done (§2.0).
- Isaac Sim cross-engine check: scripts only.
- A/B tests of the ranked reward fixes: not run (§7.4).
- Round-C per-seed ledgers and figure atlases (`report_roundc.tex` lines 581+): not read for this compile.

---

## 11. Assumptions

Everything in this table is a stand-in. When a measured value arrives it should replace the entry.

| # | Assumption | Where used | Status / how to retire | Source |
|---|---|---|---|---|
| 1 | Pi 4 is ×10 slower than the Apple M4 laptop | Pi latency estimate (mean ≈ 5.19, p99 ≈ 7.97 ms) | Retired in practice by Pi measurements (p99 6.3–7.8 ms quiet), but the assumption itself was never validated | Appendix A §5 |
| 2 | Stock Pi 4B @ 1500 MHz `+cpu` wheel = measured ×1.40 | `latency_check.py` stock-board estimates (A 9.13 / B 8.88 ms p99) | Run on a stock board/wheel | Appendix H |
| 3 | Pi board in the HIL is representative of the robot's computer (RPi 4B; "equivalent to a Raspberry Pi") | all HIL | Ask organisers for the exact computer | `imp.txt`, brief |
| 4 | **A1–A3** of the 16 Nov plan; A2 = non-learned code allowed | T19 hybrid | A2 resolved by Aerofreak 18 Nov ("TorchScript with everything = free architecture"). Contents of A1 and A3 not recorded here | `hg_PLAN.md` |
| 5 | farm_speed reference: 5.54 m/s = 100 points | scoring v2 | "a choice, not a measurement" | Appendix U |
| 6 | farm_real: 50 % mean + 50 % min | scoring v2 | "a judgement, not a measurement" | Appendix U |
| 7 | All 30 sim-to-real bench factor ranges | Sim-to-Real Benchmark | replace with measured ranges (`ranges.example.yaml`) | Appendix O |
| 8 | s2r profile ranges (`nominal`, `hard`) and gate thresholds | `sim2real_env` | marked provisional | Appendix O |
| 9 | Thermal model constants (25 °C ambient, derating 80 → 120 °C to 50 % torque, RC 96 s) | bench factor `thermal_derating`, `--thermal-derate` | measure on hardware | Appendix O |
| 10 | Leg braking curve: `mirror` (motoring flipped) default, `plateau`, `brk60` (60 % derate), `org_p85_brk60` | HIL, Dec training | organiser 29 Nov said "braking = motoring flipped" but 2 Dec said he would not share his braking curve | Appendix M, F |
| 11 | Wheel motor model: 14 N·m / 45 rad/s placeholder; actual max wheel speed 33–35 rad/s realised either as extra viscous damping (`damp`, v_nl 45, b_w 0.107 / 0.095 / 0.083 at 33 / 34 / 35) or lower no-load (`v_nl` 36.43 / 37.64 / 38.85, b_w 0.03389) | HIL Part B; Dec training | organiser says wheel model "Not available" (2 Dec); which realisation is true is unknown | Appendix N |
| 12 | CAN write 2.0 ms and motor-frame wait ~2.5 ms (MODEL term, 4.4–4.5 ms) | HIL applied-delay decomposition | measure on the real CAN bus | Appendix H, I |
| 13 | Ground friction μ, battery power P_bat | max-speed proof | left symbolic, never guessed | `MAX_SPEED_PROOF.md` |
| 14 | HIL factor registry ranges (motor 0.80–1.0×, voltage 0.85–1.0 with product ≥ 0.72, joint friction 0–0.45 N·m, backlash ≤ 0.01 rad, payload 0–10 kg, CoM ±7 cm xy / z 14 cm, push 150–270 N, act lag 0–20 ms, obs delay 0–8 ms, wheel max speed 33–35 rad/s) | HIL Part B | "0.90 is that pairing, not the BMS cutoff; BMS UV (~0.83) is why voltage rand starts at 0.85" | Appendix N |
| 15 | Evaluator rolling resistance CRR 0.116 on grass | HIL eval preset | taken from mk9 constants; not measured by us | Appendix N |
| 16 | `vx_max` default 5.0 (v1.2.1/1.2.2) vs 3.0 (v1.2); `_pick` logic | envsuite scoring of speed | not independently verified | `env_README.md` |
| 17 | kp 40 / kd 1 are "what we have been using" (Aerofreak 18 Nov), not a hard rule. Nov lineage: kd 1.0 legs / 0.5 wheel; Dec lineage: kd [1.15, 0.20, 0.05] legs / 0.90 wheel | deploy.yaml | the pasted Discord compile marks kp/kd "UNVERIFIED"; the raw message log shows the 18 Nov quote | Appendix M |
| 18 | Mean action std < 0.3 (30 Nov, re-emphasised 1 Dec) as a rule for the final policy | export | exact scope (training vs exported policy) not recorded; `xfarm check` uses ≤ 0.5 | Appendix M |
| 19 | Ratio used in payload/CoM bench: 10 kg at CoM offset (±7, ±7, +14) cm from the brief | all benches | from the problem statement | `ops/README.md` |
| 20 | Pi RAM, deadline date, policy size cap number, stopping distance | — | **unknown** (see §14) | — |

---
## 12. Hardware limits and the max-speed proof

Source: `BOX:/workspace/max_speed/MAX_SPEED_PROOF.md` (482 lines; full text = Appendix D), plus the scripts and figures in `BOX:/workspace/max_speed/`. Data files used: C = `dark/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`, X = `…/xmls/dhav1w.xml`, U = the URDF. No time-stepping simulation is used; MuJoCo is used only as a calculator (FK, mass matrix, inverse dynamics). Every number is tagged `[from file:line]` / `[official 21 Nov]`, `[computed]` or `[measured]`.

### 12.1 Hardware limits table

| Limit | Value | Tag | Source |
|---|---|---|---|
| Hip and thigh motoring curve | `τ_h(ω) = min(38.71, 53.34 − 0.9759 ω − 0.04997 ω²)` N·m, 0 ≤ ω ≤ 24.3 rad/s (no-load measurement, motoring side only, **no braking data**) | [official 21 Nov] | proof §1.1 |
| Knee | torque ×2, speed ÷2: `τ_k(ω) = 2 τ_h(2ω)`, 0 ≤ ω ≤ 12.15 | [official 21 Nov] | proof §1.1 |
| Operating speed limits | hip/thigh 19.03, knee 9.52, wheel 45 rad/s; organisers confirmed URDF tags were wrong, constants file is authoritative | [code] | proof §1.1 |
| Motor torque limits (model card) | hip/thigh 40, calf 80, wheel 14 N·m | [code] | model cards |
| Plateau 38.71 N·m holds up to | 9.94 rad/s (hip), 4.97 rad/s (knee) | [computed] | proof §1.1 |
| Torque at operating limit | hip 16.67 N·m, knee 33.29 N·m | [computed] | proof §1.1 |
| Peak mechanical power per joint | 419.3 W at 13.44 rad/s (knee 6.72 rad/s) | [computed] | proof §1.1 |
| Robot actuator power envelope | 5661.6 W = 4 × (2·419.3 + 419.3 + 157.5) | [computed] | proof §1.1 |
| Wheel | radius 0.086 m; no-load 45 rad/s → 3.870 m/s; at 40 rad/s → 3.44 m/s; at 33 / 35 rad/s → 2.84 / 3.01 m/s | [computed] | proof; Appendix P |
| Derating | a joint that hits its limit on hardware is derated; actuators cannot hold peak torque for long (30 Nov) | [organiser] | Appendix M |
| Wheel torque curve | **not available** (2 Dec) | [organiser] | Appendix M |
| Braking curve | motoring flipped (29 Nov); 2 Dec: will not share, theorise your own | [organiser] | Appendix M |

### 12.2 Theorems and results (proof §0)

| # | Statement | Value | Status |
|---|---|---|---|
| T1 | Wheel-only (no stepping) motion, any controller | v̄ < R·ω*_w = **3.440 m/s** (no-load intercept 3.870) | proved; approached by steady rolling |
| T2 | Any gait/controller, level trunk, some wheel always in contact | v̄ ≤ U = **16.40 m/s** (URDF knee range: 17.33) | proved, hard ceiling, not attained |
| T2′ | Same with flight fraction φ_f and pitch activity ν_θ | v̄ ≤ U + 4.943 φ_f + 0.557 ν_θ | proved |
| T3 | Reduced sagittal model, necessary conditions, official curve, generous braking | ≤ **13.22 m/s** | numerical grid supremum, conditional on class G |
| T4 | Constructed gait in the reduced model, official curve, conservative braking | ≥ **8.617 m/s** | constructive, conditional on class G′ |

- `v*_hw = U = R·ω_w^lim + max_q[ h(q) ω_t^lim + h_k(q) ω_k^lim ] = 16.40 m/s`, with ω^lim = min(constants limit, curve no-load) = (19.03, 9.52, 45) rad/s. Independent of μ, P_bat and the braking curve. [computed]
- Binding constraints: joint operating speed limits × lever arms; wheel-only rolling is pinned by the wheel torque-speed line at 3.44 m/s; at the constructed optimum, thigh speed and torque under stance load (thigh at 16.68 rad/s ≈ 88 % of 19.03) and the swing-return time. [computed]
- Margin vs 9 m/s: hardware ceiling 1.82×, so 9 m/s is **not excluded**; wheel-only 0.38×, so 9 m/s is **impossible without stepping**; the realistic top speed lies in [8.617, 13.22], and 9 m/s is 0.38 m/s (4.4 %) above the best explicitly feasible gait. [computed]
- Sanity anchor: another team posted an 8 m/s run on the official simulator on 13 Nov; consistent with all bounds. [organiser/computed]
- Three real-world quantities stay symbolic and are never guessed: ground friction μ, battery power P_bat, the actuator braking curve (stated as an assumption). [assumed]

### 12.3 What this means for the team's speed numbers

- Highest team number observed by the organisers (9.18 m/s peak at cmd 8) lies above the constructed gait bound (8.617) and below the necessary-condition bound (13.22): consistent, but T4 says it needs a stepping gait under the official curve. [computed]
- A pure-rolling policy is stuck below 3.44 m/s; the 22 Nov Round-C dash speeds (5.7–5.8 m/s mean) therefore rely on the CPG leg gait. [computed]
- Under the 3 Dec hardware change (actual wheel max 33–35 rad/s) the rolling ceiling falls to 2.84–3.01 m/s. [computed]
- See Appendix D for the data tables, iterations (opt/attain scripts), the sprint-time figure and limitations L1–L16.

---

## 13. Organiser rules and the Aerofreak timeline

Sources: Discord compile (30 Nov, Appendix M), raw Aerofreak message log 31 Oct–3 Dec (Appendix M), review-meet PDF text (Appendix V). All [organiser].

### 13.1 Submission and format

- TorchScript `.pt` + `deploy.yaml`; only the latest commit counts; ZIP name `<teamcode>_<companyname>.zip`; team size 6; final report with ablations + citations and no personal info. Registration was due 5 Nov EoD. No final submission date had been announced as of 30 Nov 23:10. [organiser]
- `num_one_step_obs` must be 60; privileged info is **not** allowed in `deploy.yaml`; stricter checks from 21 Nov. [organiser]
- `kp`, `kd`, default joint positions may be changed; **wheel kd ≤ 1.5**; do not change action scales, limits, torques, velocities or observations; `policy_dt` 50 Hz. [organiser]
- **Architecture freedom:** 16 Nov "Yes, Yes" to multiple networks with hand-written switching and to a learned gating layer; 18 Nov: "as long as your torchscript contains everything, you can do whatever you want; I will just run the torchscript with the info deploy.yaml passes" (scripted gait/phase signal, heading hold, fixed output clamps). [organiser]
- Policy output is not clipped by the evaluator, but the hardware derates a joint at its limit. [organiser]
- Policy size cap: will be shared (still unknown); "most architectures are below this", distil if worried (2 Dec). "Actor ~1M params OK; true max untested". [organiser]
- Sensor history is synchronised and its length can be changed; history lengths up to 50 were tried; Pi RAM never given. [organiser]

### 13.2 Evaluation

- One fall or one self-collision = fail. Online-eval pass ≠ deployable (claim retracted). [organiser]
- Eval uses **only** the posted speed-torque curve (23 Nov 14:05). Braking: flip the motoring curve (29 Nov 12:32). Aerofreak will not add actuator curves to code ("don't have the time, figure it out", 30 Nov). 2 Dec: he would not share his braking curve; wheel motor model "Not available". [organiser]
- From 29 Nov: much broader eval, **100+ scenarios per team, daily**; videos of the policy in different situations to be posted in the private thread for review (our team posted 7 videos on 29 Nov 20:24). [organiser]
- Eval set includes 15° and 25° slopes and 10 kg payload; sprint + uneven terrain, no stairs; perturbations (kicks/pushes) anytime, even with wheels moving; the final eval uses `dhav1w` constants. [organiser]
- Leaderboard updates: 5, 10, 13, 21 Nov; 1 Dec "updated"; 2 Dec "underway"; 3 Dec all 23 teams re-evaluated (per git log). [organiser]
- Judging weights (Discord compile / reward notes): 25 % hidden sim, 60 % real 100 m dash (from standing, driver-steered, best of 2; a fall during normal operation means no re-run), 5 % novelty, 10 % report; the 1 Dec note writes 15 % for report + novelty. Pre-deployment sim safety gate is pass/fail. [organiser]

### 13.3 30 Nov global rules

- `mean_action_std` in training must go **under 0.3** (re-emphasised 1 Dec: "high emphasis"). [organiser]
- Account for actuators that cannot hold peak torque for long (sim2real gap). [organiser]
- Report: research-paper style; LaTeX not required; logs = tensorboard file or a PDF of the curves if too big (teams said raw logs 100–150 GB compressed). [organiser]

### 13.4 Later changes (Dec)

- 2 Dec: final report "3 Cs: Crisp, Concise, Clear"; no page limit; "Don't generate with opus at all, it's unreadable". Final PPT includes novelty. [organiser]
- 3 Dec hardware change: vary the **actual** max wheel speed between 33 and 35 rad/s; roughly 500 iterations decreasing the max wheel speed per iteration. [organiser]
- 2 Dec Pi questions: "have you guys tried running your policy on an rpi?", "Measure your runtime on rpi", "What do you think will happen if you miss a control loop". [organiser]

### 13.5 Review-meet judging (22 Nov 7 PM; PDF posted 23 Nov 15:01)

- **Gate first**, then speed + COT (COT from battery power on hardware). Policy must look stable and deployable in sim: stable posture, no self-collision, no erratic motion, follows commands; "if it looks stable it will be stable". [organiser]
- **Not accepted:** base too low or too high; big height changes while moving; leaning in sideways motion; wheels tucked in or behind the hips; front wheels at or below CoM; hips widening (keep hip-side joint at 0); self-collision risk (distance margin may be added); sudden/violent motion on command; heavy leg use when not needed; poor VX/VY/yaw tracking; drifting at zero command; can't stand; slides instead of walking; yaw that only works due to low friction. [organiser]
- Also: avoid nosedive at high acceleration; smooth joint motion; motors derated on hardware so don't rely on peak torque; saturation allowed but cut unnecessary power at high speed; hardware run = 100 m track, no FPV, driver runs behind the robot. [organiser]

### 13.6 Still open as of the 30 Nov compile (and what changed since)

| Open item | 30 Nov | Later |
|---|---|---|
| Final submission deadline | unknown | still not found in the files read |
| Wheel torque curve | not given | 2 Dec: "Not available" |
| Policy size cap | "will be shared" | 2 Dec: "most architectures are below this" (no number found) |
| Pi RAM | never answered | still not found |
| Stopping distance after the run (asked 15 Nov) | unanswered | not found |
| Report page limit | none given | 2 Dec: no page limit |
| Self-collision distance margin | "may be added" | not found |
| Detailed observation doc | open | not found |

---

## 14. Gaps, unknowns and conflicts between sources

### 14.1 Gaps in this compile

- **The xTerra bot's own session transcripts and past sub-agent transcripts were not readable** from this run (own-session transcript search returned nothing; the other bot's history was not reachable). Everything here comes from box files, the team Mac's read-only copies, the Discord compile and shared memory. Decisions that were only ever discussed in chat (and never written to a file) may be missing. Where possible, dated decisions were reconstructed from the files (§1.3).
- Round-C `report_roundc.tex` lines 581+ (per-seed ledgers, scenario ledgers, figure atlases): not read; headline tables are in Appendix A.
- `round_c_summary.json` and `stage3_summary.json` (candidate-level numbers) were not parsed; Appendix A carries the same values.
- Later work 2–5 Dec only partly covered: `dark/Single_Network`, `dark/combined_v2`, `dark/gear_composite`, `stable_mk7/reward_final.md`, `part_train/` (README + PDF report), RARL model folders, `ops/runs/hil*` raw logs, `ops/isaac/`, `MK_42_rpi4_HIL_report.pdf`, `DHAV_Hy_RARL_MODEL_AB_all_stages_results.zip`: listed by name only.
- `hg_RESULT_F3.md` and `xfarmcli_AGENT_PROMPTS.md` are embedded/copied but were not analysed beyond their headers.
- `BOX:/workspace/xTerra/` (lean copy with `dark_model_review.md`, `run.md`, `notes.md`, `ideas.txt`, `submit/`), `xterra_review/` (`discord_recent.txt`, `rr.txt`, `x.txt`), `xterra-summary/`, `xterra_lb/`, `xterra_envs/`, `sweep/`, `review/`, `xterra_v11/v12/v121`: seen, not read.

### 14.2 Conflicts between sources (all recorded, none resolved by guessing)

| Topic | Source 1 | Source 2 | Note |
|---|---|---|---|
| Pi reachable? | Nov 22 summary: Pi unreachable (ssh 255), estimate only | 3–5 Dec: real Pi measured | Nov statement is stale |
| Laptop latency | `xfarm check`: p50 0.556 / p99 0.734 ms | 10k-step profile: p50 0.4997 / p99 0.7968 ms | different runs; both [measured] |
| Pi latency level | MODEL_CARD: "~3–5 ms on Pi 4" | Pi measurements 5.7–6.2 ms p50 (quiet), 11.2 ms p50 with `xterra-live` active, 15.4 ms compute in a loaded hold | model card not supported |
| `dark` rollout counts | 101/101 (report) | 82/82 (model card); 92/92 (dark + payload variant) | different subsets |
| kp 40 / kd 1 | compile: "UNVERIFIED" | raw message log: Aerofreak quoted it on 18 Nov as "we have been using" | not a hard requirement |
| Wheel kd | Nov lineage 0.5 | Dec lineage 0.90 (rule: ≤ 1.5) | both allowed |
| Judging weights | 25/60/5/10 (Discord compile) | 60/25/15 (1 Dec reward note) | report+novelty 15 % = 5 + 10 |
| Action clip | Nov wrapper clip ±45 rad/s on wheel | Dec action mapping clip ±60 rad/s | different lineages |
| Candidate counts | RARL MODEL_A obs_dim 360 | finalists A/B obs 600 | different lineages |

### 14.3 Unknown (not in any file read)

- Pi RAM; final submission deadline; policy size cap value; stopping distance; wheel torque curve; the organisers' real braking curve; real-robot results; which wheel-limit realisation (damping vs lower no-load) the hardware uses.
- The final team submission choice (finalist A, finalist B, RARL MODEL_A/B, or `combined_v2`): not stated in the files read. The Mac's `dark/submission/` carries the Single-Network model card as of 5 Dec.

---
## 15. Appendices

All appendices are verbatim copies of the named sources, sanitised: lines containing the words password/token/secret/key, Drive/Docs/canvas/meet links were replaced by an omission marker; Pi LAN addresses replaced by `<pi-ip>`; home paths shortened; markdown headings demoted so they sit below this section. Nothing else was edited. Contents of each appendix keep their original tags and wording, including their own dates.

| Appendix | Content |
|---|---|
| A | Round-C / speed-fixes summary (22 Nov 2026; Round-C results, xfarm-cli multi-farm run) |
| B | Reward audit: reward terms and overlaps (20 Nov 2026) |
| C | Reward conflicts and fixes (1 Dec 2026) |
| D | Max-speed proof |
| E | HIL command sheet (5 Dec 2026) |
| F | HIL README: the Pi as the onboard computer |
| G | Pi OS budget report (5 Dec 2026) |
| H | Finalist HIL report A vs B (4 Dec 2026) and Pi latency check |
| I | HIL cockpit finish: hardware acceptance (3 Dec 2026) |
| J | Single-Network model card (Dec 2026, `dark/submission/MODEL_CARD.md`) |
| K | Earlier rounds, 16–20 Nov 2026 (hybrid_gait plan and results) |
| L | Round-C package: model card and hybrid_gait README |
| M | Organiser communication: Discord compile (30 Nov) and Aerofreak messages (31 Oct – 3 Dec) |
| N | HIL frozen specs: Part A (cases), Part B (factors), organiser parity, setup, from-scratch pipeline |
| O | Sim-to-real benches: sim2real_env, Sim-to-Real Benchmark, official bench package |
| P | Final benchmark bundle instructions (finalists A and B) |
| Q | xfarm and xfarm-cli documentation |
| R | Environments repo (envsuite) documentation |
| S | GPU_Runner documentation and board snapshot |
| T | Organiser Policy Benchmark spec (`xterra_review/docs/spec.txt`) |
| U | Farm scoring definitions (farm_base, farm_speed, farm_real; v1 and v2) |
| V | Review-meet PDF text (organisers, 22 Nov 2026) |
| W | Headless Raspberry Pi 4 box: README and command cheat sheet (1 Dec 2026) |

---

### Appendix A. Round-C / speed-fixes summary (22 Nov 2026; Round-C results, xfarm-cli multi-farm run)


#### Source: `hybrid_gait_summary.md`

##### DHAV-Hy (`16`-Joint Wheeled Quadruped) — Speed-Fixes, Round-C & Full `xfarm` Testing Summary

**Date:** Nov 22, 2026  
**Active Branches:** `speed-fixes` in `xfarm` and `hybrid_gait` (`dark`, `benchmarks`, `environments` untouched; **no submission or `git push` performed**) `[measured]`  
**Export Contract:** `360`-dim obs (`60 × 6`, `term_major_oldest_first`) $\to$ `16` joint commands at `50 Hz` (`policy_dt = 0.02 s`, `decimation = 4`, `sim_dt = 0.005 s`), self-contained TorchScript `final.pt` (`0` `.debug_pkl` files) `[code]` `[measured]`  
**Epistemic Tags:** `[code]`, `[computed]`, `[measured]`, `[assumed]`

---

###### 1. Executive Summary

1. **Root-Cause Audit & Speed-Fixes Campaign (Stages 0–3):**
   - Verified all CPG / launch / smoothness / drift ceiling mechanisms in `xfarm` and `hybrid_gait` (`[code]`), implemented backward-compatible env-flag switches verified bit-identically by pytest (`tests/test_speed_fixes.py`, `[measured]`), and trained + separately evaluated `6` Stage-3 arms × `3` seeds = `18` policies (`A0`, `A1`, `A2a`, `A2b`, `A3`, `A123`, jobs `xterra_5016..5021`) `[measured]`.
   - Stage-3's `t18` base had an open-loop launch penalty conflict (`launch_*` active while CPG opened into gallop, plus `v_ref` outrunning wheel rim speed `v_wheel`), holding standing-start 100 m dashes around `~31.7–32.2 s` (`~3.1 m/s`) despite `4.55–5.38 m/s` top speeds; `A3_s1` was the strongest Stage-3 fallback (`score = 58.698`, `4` scored falls, `robust_speed = 1.831 m/s`, `nominal_top_speed = 4.551 m/s`, `3/3` empty & `+10 kg` dashes in `32.21 s` / `32.07 s`) `[code]` `[measured]`.

2. **Round-C Training & Separate Suite Evaluation (`b1..b3`, `9` policies):**
   - Trained `3` terrain arms × `3` seeds (`C_full`, `C_nostairs`, `C_field`, jobs `xterra_5025..5027`, `500/500` iterations each) combining **`A1 + A3`**, quadratic smoothness scaling (**`p = 2`**), **`lin_vel_x` up to `8.0 m/s`**, and the **two-part launch fix** (`DARK_LAUNCH_FIX=1` CPG-gated fade-out of 4-wheel rolling launch penalties + `DARK_CPG_WHEEL_LEAD=1.2` closed-loop `v_ref <= v_wheel + 1.2` launch pacing) `[code]` `[measured]`.
   - Evaluated all `9` exported Round-C policies in separate CPU-only `envsuite v1.2.2` jobs (`xterra_5028..5030`, `hybrid_gait/runs/round_c/round_c_summary.json`) `[measured]`:
     - **The launch fix restored standing-start 100 m dash speed from `32.21 s` down to `17.43–17.79 s` (`5.72–5.83 m/s` mean, `6.23–6.74 m/s` peak)** `[measured]`.
     - **`C_full` vs `C_nostairs`:** Training with stairs + drops (`C_full`) outperformed `C_nostairs` on nominal top speed (`5.343 ± 0.284` vs `4.797 ± 0.417 m/s`), robust speed (`0.857` vs `0.484 m/s`), and all-23 survival (`14.0` vs `20.3` non-survivals), achieving **`0` stair falls across both `terrain_sweep_stairs` and `stress_stairs`** on `C_full_s2` (`robust_speed = 1.940 m/s`, `nominal_top_speed = 5.653 m/s`, `17.427 s` 100 m dash) `[measured]`.
     - **`C_field_s0` (Selected for `hybrid_gait/submission/`):** Achieved **`3 / 3` survival & crossings on both `dash_standing` (`17.793 ± 0.114 s`, `0` lane exits) and `dash_standing_payload` (`31.873 ± 0.012 s`, `0` lane exits)**, with `score = 57.086` and `robust_speed = 1.747 m/s` `[measured]`.

3. **Full `xfarm-cli` & `xfarm` Multi-Farm Evaluation on Packaged `C_field_s0` (Zero Submission):**
   - **`farm_speed@3` (`30` envs, `xterra_5040`):** **`84.451` points**, **`15 / 15` 100 m course runs finished (`0` falls)** across `course_marble` (`100.80 pts`, `17.91 s`), `course_flat` (`99.74 pts`, `18.10 s`), `course_grass` (`87.03 pts`, `20.74 s`), `course_bumps_5cm` (`75.22 pts`, `24.01 s`), and `course_bumps_10cm` (`59.46 pts`, `30.37 s`) `[measured]`.
   - **`farm_real@3` (`24` sim-to-real envs, `xterra_5038`):** **`46.237`** (`0.5 * mean(59.488) + 0.5 * min(32.987)`), **`23 / 24` scenarios with `0` falls** (`264 / 267 = 98.88 %` trial survival), **`0.000 s` leg-collision across all 24 scenarios** `[measured]`.
   - **`farm_base@1` (`23` `v1.2.2` envs, `xterra_5031`):** **`57.086`**, `509 / 516` (`98.64 %`) scored points survived `[measured]`.
   - **`xfarm combined --sprint` (`3.0 m/s` sprint stress):** **`48 / 48` gated sprint-stress trials (`16 / 16` conditions × `3` seeds) survived with `0` falls** at `vx = 3.169 m/s` and `0.75°` yaw drift `[measured]`.
   - **Organiser `dark` Suite (`eval_hs_dhav1w.sh` + `+10 kg` payload + `0..8 m/s` sprint):** **`101 / 101` rollouts completed with `0` falls** (`31/31` flat + `51/51` multi-terrain + `10/10` `+10 kg` payload + `9/9` `0..8 m/s` sprint up to `5.491 m/s` steady-state) and `[OK] TorchScript loads. obs 360 -> action (1, 16)` `[measured]`.

---

###### 2. Packaging & Checkpoint Format Verification

* **Organiser Contract (`dark/README.md` lines `73–84`, `dark/scripts/export_final.py` lines `86–93`):**
  - `submission/final.pt` **must be TorchScript**, not a raw `rsl_rl` `model_<N>.pt` checkpoint: `dark` does not import custom model/CPG code from external repositories, and `export_final.py --check` explicitly calls `torch.jit.load(...)` `[code]`.
  - Raw `model_499.pt` uses `actor.{0,2,4,6}.{weight,bias}` with input width `420` (`70 × 6` including internal 10-D `gait` obs), which `dark/scripts/sim2sim_mujoco_dhav1w.py` rejects as non-stock (`360`-dim `mlp.*` expected); training `params/*/deploy.yaml` likewise includes the internal 8th `gait` obs term (`num_one_step_obs: 70`), whereas `submission/deploy.yaml` exposes the external `60 × 6 = 360` hardware/command contract with `stateful:` and `gait:` metadata `[code]` `[measured]`.
  - `submission/final_weights.pt` holds the 8 raw actor weight tensors (`actor.{0,2,4,6}.{weight,bias}`, `381,840` params, `1,530,913 B`), matching `dark/submission/final_weights.pt` `[measured]`.
  - `submission/agent.yaml` is byte-for-byte identical (`0` diff lines) to `params/t18_C_fields0/agent.yaml` from training job `xterra_5025` `[measured]`.

###### Current `hybrid_gait/submission/` Bundle (`C_field_s0`) (`[measured]`)

| File | Size (Bytes) | SHA-256 | Notes |
|---|---:|---|---|
| `final.pt` | `1,548,659` | `c6f12bae609add71eb72514b13fd799a0f44f88c2d247cfef99d30770d519487` | Self-contained TorchScript (`50` zip entries, `0` `.debug_pkl` files), `360 -> 16` |
| `final_weights.pt` | `1,530,913` | `397ee649b7f8ad9060981a16dc21bbb73fdfc4883d3f97aa86853aa9c32b500d` | Raw actor `state_dict` (`420 -> 512 -> 256 -> 128 -> 16` ELU, `381,840` params) |
| `deploy.yaml` | `5,111` | `b9c166ba141aa3c8f9a7fccd808b70f916fc50ee422949f6614d7988096b1ad3` | `schema_version: 2`, `policy_dt: 0.02`, `vx_max: 8.0`, `b_max: 5.0`, `wheel_lead: 1.2` |
| `agent.yaml` | `1,347` | `37a9d23e81cfe58addf164d4e4a82725ee87351a29b5e86e08a4fea0de729646` | Byte-identical to `xterra_5025` `params/t18_C_fields0/agent.yaml` |
| `MODEL_CARD.md` | `4,504` | — | Updated with `C_field_s0` hashes, metrics, latency, and known issues |

Preserved alternative candidates under `hybrid_gait/candidates/`:
* `hybrid_gait/candidates/C_field_s0/` (currently in `hybrid_gait/submission/`) `[measured]`
* `hybrid_gait/candidates/C_full_s2/` (Rank #1 on `selection.rank_key`, `robust_speed = 1.940 m/s`, `nominal_top_speed = 5.653 m/s`, `17.43 s` dash, `0` stair falls) `[measured]`
* `hybrid_gait/candidates/A3_s1/` (Stage-3 fallback, `score = 58.698`, `4` scored falls, `robust_speed = 1.831 m/s`, `32.21 s` dash) `[measured]`

---

###### 3. Stage-3 & Round-C Training + `envsuite v1.2.2` Results (`[code]` `[measured]`)

###### 3.1 Stage-3 Arm Summary (`3` seeds each, `xterra_5016..5021`, `[measured]`)

| Arm | Description | Score (`mean ± std`) | Scored Falls (`21`) | All-23 Non-Survivals | Robust Speed (`m/s`) | Nominal Top Speed (`m/s`) | Dash `t100` (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A0` | Baseline `t18` control | `55.897 ± 1.325` | `11.67 ± 6.35` | `19.33 ± 8.50` | `1.170 ± 1.018` | `4.749 ± 0.568` | `31.833` (`1/3` seeds) |
| `A1` | Speed/overshoot ceilings lifted (`B_MAX=5.0`, `vnorm=5.5`) | `55.098 ± 3.328` | `7.00 ± 2.65` | `16.00 ± 2.65` | `0.792 ± 0.701` | `4.372 ± 0.098` | `31.747` (`1/3` seeds) |
| `A2a` | Smoothness exponent `p = 1` | `51.440 ± 3.462` | `16.00 ± 5.57` | `22.33 ± 5.69` | `0.465 ± 0.806` | `3.910 ± 0.640` | `None` (`0/3` seeds) |
| `A2b` | Smoothness exponent `p = 2` | `54.445 ± 1.329` | `8.67 ± 2.08` | `17.33 ± 5.13` | `0.683 ± 1.182` | `4.084 ± 0.604` | `31.700` (`1/3` seeds) |
| `A3` | Merged straight-line drift penalty (`DARK_MERGED_DRIFT=1`) | `55.333 ± 3.134` | `11.00 ± 6.08` | `17.67 ± 4.51` | **`1.591 ± 0.214`** | `4.702 ± 0.261` | `32.030 ± 0.250` (`3/3` seeds) |
| `A123` | `A1 + A2b + A3` (without launch fix) | `52.633 ± 0.691` | `10.67 ± 3.79` | `21.00 ± 3.61` | `0.609 ± 1.055` | `4.552 ± 0.671` | `31.207` (`1/3` seeds) |

###### 3.2 Round-C Configuration (`b1..b3`, `xterra_5025..5027`, `[code]`)

All 3 Round-C arms share:
* **`A1 + A3` + `p = 2`:** `DARK_B_MAX=5.0`, `DARK_L_VNORM=5.5`, `DARK_TRACK_K2=0.08`, `DARK_PROG_MARGIN=0.15`, `DARK_L_OVER=-1.0`, `DARK_L_OVER_MARGIN=0.25`, `DARK_MERGED_DRIFT=1`, `DARK_SMOOTH_P=2` `[code]`.
* **`lin_vel_x` up to `8.0 m/s`:** `DARK_XMAX=8.0`, `DARK_XMIN=8.0`, `DARK_X_LIN_SCALE=8.0`, `DARK_X_LIN_W=0.5` (`twist.ranges.lin_vel_x = (-0.5, 8.0)`) `[code]`.
* **Launch Fix:**
  1. `DARK_LAUNCH_FIX=1` (`gate_by_cpg = True` in `launch.py`): multiplies the rolling launch window by `(1.0 - gait_term.gate)` so 4-wheel contact/slip launch penalties fade out once CPG gallop engages `[code]`.
  2. `DARK_CPG_WHEEL_LEAD=1.2` (`cpg.py`): caps `v_ref <= v_wheel + 1.2` while `v_ref < v_release + 0.5` so `v_ref` never runs open-loop ahead of wheel speed during standing launch `[code]`.
* **Terrain Split Comparison:**
  * `C_full`: `flat 0.25, grass 0.20, bumps5 0.10, bumps10 0.10, obstacles10 0.10, stairs_up 0.08, stairs_steep 0.07, drop 0.10` (`DARK_CLIMB_CAP=2.2`, `DARK_DROP_MIN=0.05`, `DARK_DROP_MAX=0.30`) `[code]`.
  * `C_nostairs`: `flat 0.30, grass 0.25, bumps5 0.15, bumps10 0.10, obstacles10 0.10, drop 0.10` (drops, without stairs) `[code]`.
  * `C_field`: `flat 0.25, grass 0.30, bumps5 0.15, bumps10 0.10, obstacles10 0.20` (pure field, no stairs/drops) `[code]`.

###### 3.3 Round-C Arm Summary (`3` seeds each, `xterra_5028..5030`, `[measured]`)

| Arm | Score (`mean ± std`) | Scored Falls (`21`) | All-23 Non-Survivals | Robust Speed (`m/s`) | Nominal Top Speed (`m/s`) | Max Peak `vx` (`m/s`) | Complete `3/3` Dash `t100` (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C_full` | `51.094 ± 1.820` | `9.00 ± 2.65` | **`14.00 ± 2.00`** | `0.857 ± 0.989` | **`5.343 ± 0.284`** | `6.043 ± 0.679` (`6.736` max) | **`17.427`** (`C_full_s2`) |
| `C_nostairs` | `50.837 ± 1.230` | `11.67 ± 4.04` | `20.33 ± 7.64` | `0.484 ± 0.839` | `4.797 ± 0.417` | `5.677 ± 0.238` | `None` |
| `C_field` | **`52.803 ± 4.106`** | **`7.67 ± 4.04`** | `17.00 ± 3.46` | **`0.889 ± 0.874`** | `4.979 ± 0.317` | **`6.301 ± 0.275`** | **`17.793`** (`C_field_s0`) |

###### 3.4 Top Individual Candidates Head-to-Head (`v1.2.2`, `[measured]`)

| Candidate | Official `rank_key` | Suite Score | Scored Falls (`21`) | All-23 Non-Survivals | Stair Falls (`sweep` + `stress`) | Robust Speed (`m/s`) | Nominal Top Speed (`m/s`) | Empty 100 m Dash (`3` seeds) | `+10 kg` 100 m Dash (`3` seeds) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`C_field_s0` (Packaged)** | `[0, 34, 0, -4, -36, -1, 4.6134, -0.7699]` | `57.086` | `7` | `15` | `4 + 5 = 9` | `1.747` | `4.613` (`6.23` dash peak) | **`3/3` surv & crossed, `17.793 ± 0.114 s`** | **`3/3` surv & crossed, `31.873 ± 0.012 s`** |
| **`C_full_s2`** | **`[0, 38, 0, -6, -35, -5, 5.6531, -0.6967]`** | `52.957` | `7` | **`12`** | **`0 + 0 = 0`** | **`1.940`** | **`5.653`** (`6.74` dash peak) | `3/3` crossed (`17.427 ± 0.046 s`), `s1` `-2.502 m` (`2 mm` lane graze) | `2/3` crossed (`18.54, 18.18 s`), `s1` `-2.504 m` (`4 mm` lane graze) |
| **`A3_s1`** | `[0, 36, 0, -4, -65, 0, 4.5507, -0.5738]` | **`58.698`** | **`4`** | `13` | `1 + 6 = 7` | `1.831` | `4.551` (`5.01` peak) | `3/3` surv & crossed, `32.207 ± 0.142 s` | `3/3` surv & crossed, `32.073 ± 0.115 s` |

---

###### 4. Full Testing Suite Results on Packaged `C_field_s0` (`xfarm-cli`, `xfarm`, `dark`) (`[measured]`)

###### 4.1 Toolchain, Deployability, Smoke & Collision Checks (`[measured]`)

* **`xterra doctor`:** `All good` across `git`, `GitHub access`, all 6 sibling repos, and `git identity` `[measured]`.
* **`dark/scripts/export_final.py --check hybrid_gait/submission/final.pt`:** `[OK] TorchScript loads. obs 360 -> action (1, 16)` (`exit: 0`) `[measured]`.
* **`xfarm check` (`policy_rate`, `network`, `latency`, `action_std`):**
  - `policy_rate`: `ok` (`50 Hz`, `policy_dt = 0.02`) `[measured]`
  - `network`: `ok` (`360 -> 16`, `4` linear layers `[512, 256, 128, 16]`, `381,840` params) `[measured]`
  - `latency`: `ok` (`p50 = 0.556 ms`, `p99 = 0.734 ms` on `1` CPU thread vs `5.0 ms` laptop budget / `20.0 ms` RPi budget) `[measured]`
  - `action_std`: `warn` (`mean = 1.605` in training checkpoint `distribution.std_param`; exported TorchScript runs deterministic mean) `[code]` `[measured]`
* **`xterra simulate --smoke-only` (`3 / 3` farms passed):**
  - `farm_base` (`terrain_sweep_flat`): `Smoke test passed` `[measured]`
  - `farm_real` (`low_friction`): `Smoke test passed` (`score = 69.434`, `falls = 0`, `vx = 2.029 m/s`, `cot = 0.682`, `gate = pass`) `[measured]`
  - `farm_speed` (`course_flat`): `Smoke test passed` (`score = 78.47`, `falls = 0`, `vx = 5.759 m/s`, `cot = 0.674`, `gate = pass`) `[measured]`
* **`xterra ship collisions` (`terrain_sweep_flat`, `top_speed_fine`, `turn_at_speed`):**
  - **`0.000 s` self-collision and `0.000 s` leg-collision** across all 3 scenarios `[measured]`.

###### 4.2 Organiser `dark` Evaluation (`eval_hs_dhav1w.sh` + `+10 kg` Payload + `0..8 m/s` Sprint, `101 / 101` Rollouts) (`[measured]`)

| Pass | Terrains & Axes | Rollouts | Falls | `alive_frac` | `vx_err_rms` (`m/s`) | `yaw_err_rms` (`rad/s`) | `track_lin_exp` | `leg_tau_mean` (`N·m`) | `wheel_tau_mean` (`N·m`) | `cot_mean` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pass 1 (`flat`)** | `flat`: `forward, lateral, yaw, pose` (`vx ∈ [-2..3]`, `8 s`) | `31 / 31` | **`0`** | `1.000` | `0.1211` | `0.3542` | `0.7459` | `7.63` | `1.03` | `0.5773` |
| **Pass 2 (`terrain: flat`)** | `flat`: `forward, lateral, yaw` (`vx ∈ [-1.5..2]`, `6 s`) | `17 / 17` | **`0`** | `1.000` | `0.1141` | `0.2703` | `0.7308` | `8.03` | `1.09` | `0.6403` |
| **Pass 2 (`terrain: uneven`)** | `uneven`: `forward, lateral, yaw` (`vx ∈ [-1.5..2]`, `6 s`) | `17 / 17` | **`0`** | `1.000` | `0.1136` | `0.2830` | `0.7301` | `7.87` | `1.10` | `0.6782` |
| **Pass 2 (`terrain: stairs`)** | `stairs`: `forward, lateral, yaw` (`vx ∈ [-1.5..2]`, `6 s`) | `17 / 17` | **`0`** | `1.000` | `0.3387` | `0.3395` | `0.5303` | `6.79` | `1.47` | `2.4302` |
| **Pass 3 (`+10 kg` payload)** | `flat` (`32.91 kg` total): `forward` (`vx ∈ [-2..3]`, `8 s`) | `10 / 10` | **`0`** | `1.000` | `0.4288` | `0.0796` | `0.6542` | `14.62` | `1.77` | `0.4707` |
| **Pass 4 (`0..8 m/s` sprint)** | `flat`: `forward` (`vx ∈ [0..8]`, `8 s`, `5.491 m/s` steady) | `9 / 9` | **`0`** | `1.000` | `0.7055` | `0.2556` | `0.5363` | `13.44` | `1.85` | `0.7718` |
| **Total** | All Organiser `dark` Batteries | **`101 / 101`** | **`0`** | **`1.000`** | — | — | — | — | — | — |

###### 4.3 `farm_speed@3` Reference Suite (`30` Environments × `3` Seeds, `xterra_5040`) (`[measured]`)

* **Official `farm_speed@3` Score (`scoring_v2.md`, `5.54 m/s = 100 pts`):** **`84.451` points**, **`15 / 15` 100 m runs finished (`0` falls)** `[measured]`:

| 100 m Course (Driver-Steered) | Surface | Finished | `t100` per Seed (`s`) | Mean `t100` (`s`) | Mean `vx` per Seed (`m/s`) | Final Lateral Offset (`m`) | Course Points |
|---|---|---:|---|---:|---|---|---:|
| `course_marble` | Friction `0.4` | **`3 / 3`** | `[17.88, 17.90, 17.94]` | **`17.907`** | `[5.833, 5.824, 5.812]` | `[-0.212, -0.285, -0.366]` | **`100.80`** |
| `course_flat` | Flat ground | **`3 / 3`** | `[17.94, 17.94, 18.42]` | **`18.100`** | `[5.778, 5.774, 5.622]` | `[-0.537, -0.570, -0.585]` | **`99.74`** |
| `course_grass` | Friction `0.6`, `1.5 cm` bumps | **`3 / 3`** | `[20.64, 20.72, 20.86]` | **`20.740`** | `[4.987, 4.964, 4.932]` | `[-0.132, -0.221, -0.096]` | **`87.03`** |
| `course_bumps_5cm` | `5 cm` random bumps (100 m) | **`3 / 3`** | `[24.78, 23.30, 23.96]` | **`24.013`** | `[4.110, 4.387, 4.256]` | `[+0.106, -0.035, -0.063]` | **`75.22`** |
| `course_bumps_10cm` | `10 cm` random bumps (100 m) | **`3 / 3`** | `[29.74, 30.10, 31.28]` | **`30.373`** | `[3.395, 3.353, 3.224]` | `[+0.201, -0.216, +0.164]` | **`59.46`** |

* Additional `@3` scenarios: `cross_slope_5deg` (`3/3` survived, `score = 67.212`), `hard_stop_flat` (`3/3` survived, `score = 61.483`) `[measured]`.
* 28-scenario `v1.2.2` aggregate on `farm_speed@3`: `score = 60.620`, `falls = 7`, `self_collision_s = 0.600 s`, `leg_collision_s = 0.013 s` `[measured]`.

###### 4.4 `farm_real@3` Reference Suite (`24` Sim-to-Real Environments × `3` Seeds, `xterra_5038`) (`[measured]`)

* **Official `farm_real@3` Score (`0.5 * mean + 0.5 * min`):** **`46.237`** (`mean = 59.488`, `min = 32.987` on `stand_push_250n`) `[measured]`.
* **Survival:** **`23 / 24` scenarios with `0` falls** (**`264 / 267 = 98.88 %`** trial survival); only `stress_push` had `3` falls on the maximum `push_p2_00` impulse (`12 / 15` survived) `[measured]`.
* **Collisions:** **`leg_collision_s = 0.000 s` (`0` leg-collision steps across all 24 scenarios)**; `self_collision_s = 2.760 s` solely during `stand_push_250n` (`3/3` survived without falling) `[measured]`.
* **Sim-to-real additions (`100 %` survival on all 8):** `course_grass` (`80.07`), `course_marble` (`77.21`), `low_friction` (`69.43`), `cross_slope_5deg` (`67.21`), `hard_stop_flat` (`61.48`), `steps_10cm` (`50.61`), `lateral_shuffle` (`43.98`), `stand_push_250n` (`32.99`) `[measured]`.

###### 4.5 `farm_base@1` Reference Suite (`23` Suite `v1.2.2` Environments × `3` Seeds, `xterra_5031`) (`[measured]`)

* **Official `farm_base@1` Score:** **`57.086`**, `robust_speed_mps = 1.747 m/s` (`6.65 %` stress degradation), `nominal_top_speed_mps = 4.613 m/s` `[measured]`.
* **Scored Trial Survival:** **`509 / 516` (`98.64 %`)** (`7` scored falls: `4` high-speed stair trials `vx >= 3.50 m/s` on seed `s0` + `3` extreme `push_p2_00` trials); unscored `stress_drop`: `12 / 15` survived (`0.05`–`0.50 m` all `3/3` passed; `2.0 m` fails); unscored `stress_stairs`: `7 / 12` survived `[measured]`.
* **Collisions:** `self_collision_s = 0.600 s`, `leg_collision_s = 0.013 s` (`2` leg-collision steps, confined strictly to the `terrain_sweep_stairs` fall; **`0.000 s` across all other 22 scenarios**) `[measured]`.

###### 4.6 `xfarm combined --sprint` (`3.0 m/s` Sprint-Stress, `17` Points × `3` Seeds) (`[measured]`)

* **`48 / 48` gated trials (`16 / 16` conditions × `3` seeds) survived with `0` falls** at `R_sprint_vx = 3.169 m/s` and `R_yaw_drift_deg = 0.75°`:
  - `nominal` (`3.169 m/s`), `voltage_0.9` (`3.072 m/s`), `kt_0.9` (`3.169 m/s`), `cmd_delay_20ms` (`3.169 m/s`), `cmd_delay_40ms` (`3.168 m/s`), `obs_delay_20ms` (`3.169 m/s`), `friction_0.6` (`3.169 m/s`), `friction_0.3` (`3.169 m/s`), `push_0.75` (`3.172 m/s`), `push_1.1` (`3.191 m/s`), `payload_5kg` (`3.169 m/s`), `payload_10kg` (`3.170 m/s`), `rolling_0.03` (`3.169 m/s`), `wheel_kd_x0.5` (`2.952 m/s`), `wheel_kd_x2` (`3.281 m/s`), `leg_friction_0.5nm` (`3.169 m/s`) `[measured]`.
* Only the ungated simultaneous 6-way torture condition (`combined_worst`: `90 %` voltage + `30/15 ms` cmd delay + `20 ms` obs delay + `mu = 0.4` + `+10 kg` payload + three `1.1 m/s` lateral pushes at `3.0 m/s`) tipped at `t = 4.3–5.3 s` `[measured]`.

---

###### 5. Inference Latency & Known Limitations

1. **Single-Thread CPU Latency (`10,000` timed steps after `500` warmups, `torch.set_num_threads(1)`):**
   - **Apple M4 (`[measured]`):** `mean = 0.5188 ms`, `p50 = 0.4997 ms`, `p95 = 0.6120 ms`, **`p99 = 0.7968 ms`**, `max = 3.7603 ms`.
   - **Estimated Raspberry Pi Cortex-A76 at `10×` slowdown (`[assumed]` $\to$ `[computed]`):** `mean ≈ 5.19 ms`, **`p99 ≈ 7.97 ms`** against the `20.0 ms` (`50 Hz`) budget.
   - **Action Remaining:** `~/.xterra/pi.yaml` was unreachable during testing (`ssh` exit `255` — Pi offline/different network) `[measured]`. Run `xterra simulate --policy hybrid_gait/submission/final.pt --deploy hybrid_gait/submission/deploy.yaml --farm farm_base --env terrain_sweep_flat` once the Pi is powered on to record `[measured]` hardware timing.
2. **Gate & Torque Envelope:** Joint torque exceeds `80 %` of available DC-motor torque for `> 0.1 s` at `>= 0.50 m/s` and during turns (`gate = False` on `envsuite v1.2.2`, vs `70.3–73.9` `gate = True` `31.78 s`-dash entries on `benchmarks/LEADERBOARD.csv`) `[measured]`.
3. **Zero-Forward-Speed Turn/Strafe Guard:** Pure stationary lateral (`vx = 0, vy != 0`) and in-place yaw (`vx = 0, wz != 0`) commands are held near `0` by the wrapper's turn/stop guard, whereas steering while moving (`turn_at_speed` and all 5 `farm_speed` courses) tracks cleanly `[code]` `[measured]`.
4. **High-Speed Stairs (`>= 3.5 m/s`):** `C_field_s0` handles stairs cleanly up to `3.25 m/s` (`17/17` in `dark` `<= 2.0 m/s`, `47/51` in `terrain_sweep_stairs`), while `C_full_s2` (`hybrid_gait/candidates/C_full_s2/`) trained on stairs + drops achieves `0` falls across both `terrain_sweep_stairs` (`51/51`) and `stress_stairs` (`18/18`) `[measured]`.

---

###### 6. Artifact & Cluster Job Index

* **Packaged Bundle (not submitted):** `hybrid_gait/submission/{final.pt,final_weights.pt,deploy.yaml,agent.yaml,MODEL_CARD.md}`
* **Preserved Candidates:** `hybrid_gait/candidates/{C_field_s0,C_full_s2,A3_s1}/`
* **Summaries:**
  - `hybrid_gait/runs/stage3_speed_fixes/stage3_summary.json` (`xterra_5016..5018` train, `xterra_5019..5021` eval)
  - `hybrid_gait/runs/round_c/round_c_summary.json` (`xterra_5025..5027` train, `xterra_5028..5030` eval)
* **Official `xfarm-cli` Multi-Farm Reference Outputs & Plots:**
  - `results/farm_base_v1/` (`xterra_5031`, `farm_base@1`, `23` envs)
  - `results/farm_real_v3/` (`xterra_5038`, `farm_real@3`, `24` envs)
  - `results/farm_speed_v3/` (`xterra_5040`, `farm_speed@3`, `30` envs + `300` PNG plots)
* **Organiser `dark` & `xfarm combined` Outputs:** `results/dark_eval_hs/{flat,terrain,payload_10kg,vx8_sprint}/` (`101/101` zero-fall rollouts + `41` PNG plots) and `results/combined_sprint/combined_table.json`
* **Full Technical Report (`48` pages, `109` graphs, all rollout & scenario ledgers):** `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.pdf` & `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.tex`


---

### Appendix B. Reward audit: reward terms and overlaps (20 Nov 2026)


#### Source: `REWARD_TERMS.md`

##### Reward terms and overlaps

Every reward term the team has used: its maths, its weight in each reward set, and which other terms it overlaps or fights with. The "Overlaps and relations (expected)" columns are an expectation from the maths. The "Team findings" columns are the measured results of the reward audit (20 Nov 2026).

[line omitted by sanitiser: sensitive keyword]

**Evidence tags:** **[A]** analytic, from code constants. **[M]** measured on the box. **[S]** analytic tracking plus a measured penalty slope. **[L]** read from training logs.

A formula marked † is the standard form and still has to be checked against the repo file.

###### Contents

1. [Notation](#notation)
2. [How the reward is built](#how-the-reward-is-built)
   - [dt scaling](#dt-scaling-a)
   - [Tracking width: correction](#tracking-width-sigma-correction-a)
   - [Measurement setup](#measurement-setup-reward-audit-20-nov-m)
3. [Where each reward set comes from](#where-each-reward-set-comes-from)
4. [Overlap measures](#overlap-measures)
5. [(a) Punish hard](#a-punish-hard)
6. [(b) Want more](#b-want-more)
7. [(c) Keep it clean](#c-keep-it-clean)
8. [(d) Lane and heading, (e) gait shape](#d-lane-and-heading-e-gait-shape)
9. [Term definitions](#term-definitions)
10. [Suspected conflicts](#suspected-conflicts)
11. [How to test the pairs](#how-to-test-the-pairs)
12. [Open questions for the team](#open-questions-for-the-team)
13. [Fixes ranked by expected effect](#fixes-ranked-by-expected-effect-reward-audit-20-nov)
14. [First principles (compact)](#first-principles-compact)
15. [Could not measure](#could-not-measure)

###### Notation

Components are subscripts and "cmd" is a superscript: $v_x^{\mathrm{cmd}}$ is the commanded forward speed. "cmd" alone in the text means $v_x^{\mathrm{cmd}}$. All velocities are in the body frame unless a formula says world frame.

**Motion and command**

| Symbol | Meaning |
|---|---|
| $v = (v_x, v_y, v_z)$ | Body linear velocity (m/s): forward, left, up |
| $v_{xy} = (v_x, v_y)$ | Planar part of the body velocity |
| $\omega = (\omega_x, \omega_y, \omega_z)$ | Body angular velocity (rad/s): roll, pitch and yaw rate |
| $v^{\mathrm{cmd}} = (v_x^{\mathrm{cmd}}, v_y^{\mathrm{cmd}}, \omega_z^{\mathrm{cmd}})$ | Velocity command: forward, sideways (m/s) and yaw rate (rad/s) |
| $v_{xy}^{\mathrm{cmd}}$ | Planar part of the command, $(v_x^{\mathrm{cmd}}, v_y^{\mathrm{cmd}})$ |
| $\hat{c} = v_{xy}^{\mathrm{cmd}} / \Vert v_{xy}^{\mathrm{cmd}} \Vert$ | Unit commanded direction (planar command only; the code uses `cmd[:, :2]`) |
| $\bar{v}_t$ | Velocity averaged over about 1 s (exponential moving average with factor $\alpha$) |
| $p_t$ | Base position in the world, $(p_x, p_y)$ |
| $\psi$ | Heading (yaw angle in the world) |
| $\psi_0$ | Reference heading: heading when the current straight command began |
| $\Delta\psi = \psi - \psi_0$ | Heading error |
| $\hat{d}_t$ | World-frame commanded direction used by directional progress |
| $P_t$ | Progress along $\hat{d}_t$ since the command leg began (m) |
| $H_t$ | High-water mark of $P_t$ (m) |
| $e$ | Tracking error, for example $v_x^{\mathrm{cmd}} - v_x$; in x_lane, the cross-track offset (m) |

**Joints, wheels and contacts**

| Symbol | Meaning |
|---|---|
| $q_j$ | Joint angle of joint $j$ |
| $q_{0,j}$ | Standing (default) angle of joint $j$ |
| $q_j^{+}$ | Upper soft limit: the range shrunk to 90 % about its midpoint |
| $q_j^{-}$ | Lower soft limit (same rule) |
| $\omega_j$ | Joint speed of joint $j$ (rad/s) |
| $\tau_j$ | Joint torque (N m) |
| $\tau_{\mathrm{sat}}$ | Motor stall torque on the torque-speed line |
| $\tau_{\max}$ | Motor peak torque |
| $\omega_{\mathrm{nl}}$ | Motor no-load speed |
| $B_j$ | Torque available at joint $j$ at its current speed |
| $u_j = \lvert \tau_j \rvert / B_j$ | Torque use of joint $j$ (clipped to 0..1) |
| $u_0$ | Torque-use threshold where the reserve penalty starts |
| $a_t$ | Action at step $t$; $a_{j,t}$ for joint $j$ |
| $c_w$ | Contact flag (0 or 1) of wheel $w$ |
| $c_l$ | Contact flag (0 or 1) of leg $l$ |
| $s_l$ | Desired stance flag of leg $l$ from the gait phase $\phi$ |
| $F_w$ | Ground force on wheel $w$ (N) |
| $\omega_w$ | Wheel spin speed (rad/s) |
| $R$ | Wheel radius, 0.086 m |

**Body pose**

| Symbol | Meaning |
|---|---|
| $g = (g_x, g_y, g_z)$ | Unit gravity direction in the body frame; $g = (0, 0, -1)$ when the body is level |
| $g^{\ast}$ | Target gravity direction; $g_x^{\ast} = g_y^{\ast} = 0$ (level) unless a term sets a lean |
| $h$ | Base height (m) |
| $h^{\ast}$ | Target base height (m) |

**Reward terms and kernels**

| Symbol | Meaning |
|---|---|
| $w_i$ | Weight of reward term $i$ |
| $r_i$ | Raw value of reward term $i$ |
| $\sigma$ | Kernel width (m/s or rad/s) |
| $k$ | Width per unit command: $\sigma = \mathrm{clip}(k \lvert v_x^{\mathrm{cmd}} \rvert, \sigma_{\min}, \sigma_{\max})$ |
| $\sigma_{\min}$ | Smallest kernel width |
| $\sigma_{\max}$ | Largest kernel width |
| $s$ | Scale of a linear tent kernel (m/s) |
| $v_{\mathrm{cap}}$ | Progress cap (m/s) |
| $e_0$ | x_lane offset scale (m) |
| $s_0$ | x_lane sideslip scale (m/s) |
| $h_0$ | x_lane heading scale (rad); 0 turns the heading part off |
| $v_{\mathrm{on}}$ | Smallest forward command that counts as straight (m/s) |
| $\epsilon$ | Small threshold, e.g. for "no command" |
| $\mathbf{1}[\cdot]$ | Indicator: 1 when the condition is true, else 0 |
| $\mathrm{clip}(x, a, b)$ | $\min(\max(x, a), b)$ |

**Training and evaluation**

| Symbol | Meaning |
|---|---|
| $\Delta t$ | Policy step: 0.02 s (physics 0.005 s, decimation 4) |
| $\gamma$ | Discount factor |
| $\lambda$ | GAE factor |
| $V$ | Value: expected discounted return from a state |
| $A_i$ | In overlap measures, the set of steps where term $i$ is active; in GAE, the advantage of term $i$ |
| $J_i$ | Expected return of term $i$ alone |
| $T_L$ | Length of the launch window (s) |
| $p_{\mathrm{fall}}$ | Fall rate (falls per second) |

###### How the reward is built

The step reward is a weighted sum of terms. Some codes also multiply by the step time (0.02 s), so compare weights only inside one reward set.

$$
r_t = \sum_i w_i \, r_i(s_t, a_t)
$$

Most tracking terms use an exp kernel. Its width sets how far below the command the robot still feels a pull.

$$
r_{\mathrm{track}} = \exp\!\left(-\frac{\left(v_x^{\mathrm{cmd}} - v_x\right)^2}{\sigma^2}\right),
\qquad
\sigma = \mathrm{clip}\!\left(k \, \lvert v_x^{\mathrm{cmd}} \rvert,\ \sigma_{\min},\ \sigma_{\max}\right)
$$

###### dt scaling [A]

mjlab sets (dark, train_fast, emin_job-, t17/t18, RMA, draco, himloco) multiply every term by $\Delta t = 0.02$ s, termination included, so BT's $-750$ is $-750 \times 0.02 = -15$ per fall. 1106 and fast_aux multiply the sum by 0.02 but not the termination ($-4$ and $-10$). Section 6 (envsuite, and xfarm `reward_preset: section6`) has no dt scaling.

$$
r_t^{\mathrm{mjlab}} = \Delta t \sum_i w_i \, r_i ,
\qquad
r_t^{\mathrm{1106, fast\_aux}} = \Delta t \sum_{i \neq \mathrm{term}} w_i \, r_i \; + \; w_{\mathrm{term}} \, \mathbf{1}[\text{fall}]
$$

###### Tracking width sigma: correction [A]

The code uses $\sigma = \mathrm{clip}(k\,\lvert v_x^{\mathrm{cmd}} \rvert, \sigma_{\min}, \sigma_{\max})$, with values set per reward set. It does not use the $k = 0.4$, $\sigma \in [0.25, 1.5]$ that the doc's (b) table assumes. At cmd 7, the tracking reward at 6.5 m/s is $\exp\left(-(0.5/\sigma)^2\right)$:

| Reward set | $\sigma$ at cmd 7 | Tracking reward at 6.5 m/s | Progress cap |
|---|---|---|---|
| F1 (BT, B3): $k = 0.15$, $\sigma \in [0.1, 2.24]$ | 1.05 | 0.797 | 8, to command |
| F0 phase1: $\sigma_{\max} = 0.25$ | 0.25 | 0.018 | 2 |
| F0 high-speed: $\sigma_{\max} = 0.4$ | 0.4 | 0.21 | 3 |
| draco race: $\sigma_{\max} = 0.8$ | 0.8 | 0.68 | 3.5 |
| r6 x-gate: $\sigma_{\max} = 1.26$ | 1.26 | 0.85 | 4.5 |
| RMA4: $\sigma_{\max} = 2.0$ | 2.0 | 0.94 | 5 |
| r6-s / train_fast r6: $\sigma_{\max} = 2.24$ | 2.24 | 0.95 | 8, to command |

###### Measurement setup (reward audit, 20 Nov) [M]

- envsuite v1.2.2, flat ground, CPU. Each run stands for 1 s, then cruises at the command. The first 3 s after the step are skipped.
- Commands 3, 4, 5, 6, 6.5, 7 and 7.5 m/s. Policies F3v7 (the 2d8051d actor), F3v9 and 1106; seeds 0–2. 70 runs, 0 falls. Plus 8 turn runs ($v_x = 2$ and $3$, $\omega_z = 0.5$).
- Section-6 terms come from the step recorder. F1 terms are rebuilt per step from the BT config constants, in reward per second; on straight runs only the yaw-tracking term differs from B3. Gait, launch, base height, soft landing, leg barrier and leg track need training-side state and are left out.
[line omitted by sanitiser: sensitive keyword]

###### Where each reward set comes from

Most team policies reuse one of a few reward sets. The weight columns below name a set by its code. Open the file in the repo to see the exact code.

| Code | Reward set | Defined in (repo: file) | Used by | Policy and result |
|---|---|---|---|---|
| F0 | Starter (organisers' starter code) | himloco-train and dark: `phase1_env_cfg.py` | 1700 baseline lineage, himloco-train | 1700: leaderboard 5.54 m/s, ranked |
| F1 | Gait and launch (starter plus 14 terms) | thou-shall-not-drift and thou-shall-climb: saved `env.yaml`; round 6 in train_fast and emin_job- | nime-chronicles, couder-04 | Likely the base of the dark hybrid_gait policy 2d8051d: leaderboard 6.54 m/s, 6th (not checked). See F1-B3. |
| F2 | RMA (starter reweighted, plus drift and phase terms) | RMA: `rma4_env_cfg.py` ("RMA4"); sim2real-policy: `rma6/rewards.py` ("RMA6") and `recipes/stages/*.json` | EigenRudra, PyGuy2 | r10k_it399 (a sim2real-policy policy): no falls on flat, fails rough, steps and slopes |
| F3 | Race (starter plus race terms) | draco-multi-teacher: `race_env_cfg.py` | AjjuOP, saitejo | see note 1 |
| F4 | Aux-PPO (own set of 23 terms, own MJX environment) | Aux-PPO: `train/constants.py` | AjjuOP | Aux-PPO v2: passes the team suite gate on all 23 scenarios |
| F5 | fast_aux (small set, distilled then tuned) | fast_aux: `ppo_cpu.py`, `es_finetune.py` | AjjuOP | policy_fast: about 6 m/s, fails several gates |
| F1-BT | t18-bt arm BT ("BTs3"): 44 terms | GPU_Runner release-src: `train-t18-bt-20261116-124936`, `arms/BT.json` (`rbw1_launch_env_cfg`) | SPRINT slot in hybrid_gait PLAN | see note 2 |
| F1-B3 | t18 arm B3: 43 terms | `arms/B3.json` (identical in every t18 experiment) | dark 2d8051d submission: F3v7, F3v9 (same actor, checkpoint B3s2) | see note 3 |
| J | 1106 sprint (own set) | quadruped-1106-submission: `constants.py` | 1106 submission | see note 4 |
| R6 | train_fast round 6 (s_f12, s_f12_b) | train_fast: `plan.json` | Round 6 runs | see note 5 |
| S6 | Section 6 = xfarm `reward_preset: section6` | envsuite `rewards.py`; xfarm `rewards_map.py` | HIM-PPO (`rewards: {}`), xfarm baseline | see note 6 |

Notes for the table above:

1. **F3, Policy and result:** draco race cfg: $\sigma_{\max} = 0.8$, progress cap 3.5. [S] At cmd 7 its reward is highest at 3.5 m/s ($R(7) - R_{\max} = -1.85$ /s). No draco checkpoint was run.
2. **F1-BT, Policy and result:** [A] As F1-B3, plus yaw tracking $k = 0.6$, $\sigma \in [0.1, 0.6]$, yaw linear 0.3 and turn-command envs ($v_x \in [0, 2]$). [L] 500 iterations, 4096 envs, $\gamma = 0.995$: last-10 mean reward 24.6, episodes 1454 of 1500 steps, mean $\Vert v_{xy}^{\mathrm{cmd}} - v_{xy} \Vert \approx 0.72$ m/s.
3. **F1-B3, Policy and result:** [A] track_x 1.0 ($k = 0.15$, $\sigma \in [0.1, 2.24]$), x_lin 0.3, y 1.0 + 0.3, avg_xy 0.5, yaw 1.0 ($k = 0.4$, $\sigma_{\max} = 0.25$), progress 1.0 (cap 8, to command), off_direction $-0.5$, x_lane $-0.25$, launch_speed 4.0, overspeed $-0.5$, gait 0.8 / $-1.6$ / 1.2, termination $-750 \times \Delta t$, $\gamma = 0.995$. [M] F3v7 tops out at 5.7 m/s, F3v9 at 6.5 (flat, 3 seeds).
4. **J, Policy and result:** [A] track_vx 2.5 (ACS kernel, see [definitions](#1106-acs-tracking-kernel)), speed 6.0, heading $-16$, lateral $-8$, yaw_rate_zero $-10$, joint_limits $-10$, torque_sat $-2$, termination $-4$ (not dt-scaled), $\gamma = 0.99$. [M] Tops out at 6.1 m/s.
5. **R6, Policy and result:** [A] Same as dark r6-s-f12: $\sigma_{\max} = 2.24$, progress cap 8 with cap_to_command, no x_lane. [L] Judge eval: achieved 4.66–5.23 m/s.
6. **S6, Policy and result:** [A] No dt scaling; `TASK_NAMES` maps section-6 names onto starter terms and overwrites their weights. [L] Baseline and HIM-PPO stayed at 0.15–0.19 m/s, speed cap 0.5. [S] Peaks below 7 m/s.

"dark code" in a cell means the reward functions in dark: `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py`.

###### Overlap measures

These are computed on rollouts of one policy, term by term. Here $A_i$ is the set of steps where $\lvert r_i \rvert$ is above a small threshold, $B$ is a speed group, and $J_i$ is the return of term $i$ alone.

| Measure | What it tells | Formula |
|---|---|---|
| Share | How much of the return a term makes | $\overline{w_i r_i} = \frac{1}{T}\sum_t w_i \, r_{i,t}$ |
| Correlation | Do two terms rise and fall together | $\rho_{ij} = \mathrm{corr}(w_i r_i,\ w_j r_j)$, inside each speed group $B$ |
| IoU of activity | Do two terms fire on the same steps | $\mathrm{IoU}_{ij} = \lvert A_i \cap A_j \rvert / \lvert A_i \cup A_j \rvert$ |
| Divergence | Does a term change with speed | $W_1$ or $D_{\mathrm{KL}}$ between its values at low and high speed |
| Gradient cosine | Do two terms push the policy opposite ways | $\cos(\nabla_\theta J_i, \nabla_\theta J_j)$; below 0 means conflict |

The full formulas:

$$
\text{Share}_i = \frac{1}{T} \sum_{t=1}^{T} w_i \, r_{i,t}
$$

$$
\rho_{ij}^{(B)} = \frac{\mathrm{Cov}_{t \in B}\left(w_i r_{i,t},\ w_j r_{j,t}\right)}{\sqrt{\mathrm{Var}_{t \in B}(w_i r_{i,t}) \, \mathrm{Var}_{t \in B}(w_j r_{j,t})}}
$$

$$
A_i = \left\{ t : \lvert r_{i,t} \rvert > \epsilon_i \right\},
\qquad
\mathrm{IoU}_{ij} = \frac{\lvert A_i \cap A_j \rvert}{\lvert A_i \cup A_j \rvert}
$$

$$
W_1\left(P_i^{\mathrm{lo}}, P_i^{\mathrm{hi}}\right) = \int_{-\infty}^{\infty} \left\lvert F_i^{\mathrm{lo}}(x) - F_i^{\mathrm{hi}}(x) \right\rvert \, dx,
\qquad
D_{\mathrm{KL}}\left(P \,\Vert\, Q\right) = \sum_x P(x) \log \frac{P(x)}{Q(x)}
$$

$$
\cos_{ij} = \frac{\nabla_\theta J_i \cdot \nabla_\theta J_j}{\Vert \nabla_\theta J_i \Vert \, \Vert \nabla_\theta J_j \Vert}
$$

In the audit (`scripts/analyze.py`), $\epsilon_i = \max\left(10^{-6},\ 0.05 \times \text{p99}\,\lvert r_i \rvert\right)$, and the Wasserstein shift is reported in units of the pooled standard deviation (cmd 4 against cmd 7).

###### (a) Punish hard

These guard the pass rules: one fall or one leg hit fails the run. Full formulas are under [Term definitions](#term-definitions).

| Term | Maths | Weights by reward set | Overlaps and relations (expected) | Team findings |
|---|---|---|---|---|
| Fall / termination | $r = -\mathbf{1}[\text{fall}]$; episode ends; adds a fixed penalty | F0, F1, F3 end only; F4 $-2.0$ and end | Fights speed early in training: going slower lowers fall risk | see note 1 |
| Self-collision | [Self-collision](#self-collision) | F1, F3 $-1.0$; r10k 6.0 and ends | Overlaps cross-leg clearance and leg barrier (same event, earlier warning) | see note 2 |
| Leg barrier / cross-leg clearance | [Leg barrier](#leg-barrier--cross-leg-clearance)†, $d = 0.22$ m (F4) | F1 leg_barrier $-0.5$; F4 $-5.0$ | Overlaps self-collision; may fight long strides at speed | [A] F1 (BT, B3) $-0.5$. Not measurable from step logs (needs $h$ and $\dot{h}$ from the launch term). |
| Joint limits | [Joint limits](#joint-limits), $q^{\pm}$ = 90 % of range | F3 $-2.0$; F4 $-10.0$ | Overlaps torque near the limit (both rise in hard moves) | [A] Not in F1; F3 $-2.0$, RMA4 joint_limit_margin $-50$, 1106 $-10$. Not measured. |
| Torque reserve | [Torque reserve](#torque-reserve): $u_j$, $B_j$, quadratic shoulder above $u_0$ | F4 torque_sat $-2.5$ at $u_0 = 0.72$; dark code $u_0 = 0.90$; F1 round 6 wheel $u_0 = 0.70$ | see note 3 | see note 4 |

Notes for the table above:

1. **Fall / termination, Team findings:** [A] F1 (BT, B3): $-750 \times \Delta t = -15$ per fall; other mjlab sets only end the episode; 1106 $-4$ and fast_aux $-10$ are not dt-scaled ($50\times$ heavier relative to step terms). [S] A BT fall costs $\approx 33$ return units ($15 + V$, $V \approx 17.6$ at $\gamma = 0.995$), so running beats standing still only if falls are rarer than $\approx 1$ per 18 s. [M] 0 falls in 70 flat runs, so this was not stressed.
2. **Self-collision, Team findings:** [M] Share $< 0.5\,\%$ at every command on flat (never fired). Overlap with leg barrier not measurable (barrier needs launch-term state).
3. **Torque reserve, Overlaps and relations (expected):** Fights top speed directly: wheel torque left falls as wheel speed rises (torque left $\approx 13.8 - 0.345\,\omega_w$ N m)
4. **Torque reserve, Team findings:** [A] No torque-reserve term in BT or B3, so it cannot cause the F1 plateau. It is present in r5 (legs $-1.0$, wheels $-0.25$ at $u_0 = 0.75$), r6 x-gate (legs $-0.3$, wheels $-1.0$) and RMA4 ($-0.05$). [M] Max leg $u = 1.0$ on 79–84 % of cruise steps; $\mathrm{corr}(v_x, u_{\mathrm{leg}})$ = 0.84 / 0.82 / 0.99 (F3v7 / F3v9 / 1106); F3v9 wheel $u \geq 0.8$ on 99 % of steps. The motor limit binds; under r5 or x-gate weights this term would fight speed directly.

###### (b) Want more

These pull the robot towards the command.

| Term | Maths | Weights by reward set | Overlaps and relations (expected) | Team findings |
|---|---|---|---|---|
| Forward speed, exp | [Forward exp](#forward-speed-exp) (doc assumed $k = 0.4$, $\sigma \in [0.25, 1.5]$) | F0, F1, F2 1.0; F4 2.5 | At cmd 7, $\sigma$ caps at 1.5: running 6.5 already earns 0.89 of the reward, so the last 0.5 m/s pays little | see note 1 |
| Forward speed, linear | $r = \mathrm{clip}\left(1 - \lvert v_x^{\mathrm{cmd}} - v_x \rvert / s,\ 0,\ 1\right)$ | F0, F1 0.3 | Added because the exp tail goes flat; same direction as exp | [A] Constant slope $0.3 / 5 = 0.06$ per m/s while $\lvert e \rvert < 5$ m/s; F0's only gradient far from the command. |
| Sideways speed | [Sideways](#sideways-speed) (exp + linear) | F0, F1 1.0 + 0.3; F2 2.0; F4 1.0 | Overlaps lane terms (d): both punish sideways drift | see note 2 |
| Turn rate | [Turn rate](#turn-rate) | F0, F1 1.0; F2 2.5; F4 1.0 | Fights heading-drift terms when a turn is asked | see note 3 |
| Average speed over 1 s | [Average speed](#average-speed-over-1-s) (EMA, about 1 s) | F0, F1 0.5 | Overlaps forward speed exp; smoother signal | [A] Same $\sigma$ rule, $\sigma_{\max} = 1.512$. [M] 1–3.6 % share; Wasserstein shift cmd 4 → 7 = 1.5 pooled std (F3v7). |
| Directional progress | [Progress](#directional-progress)† | F0, F1 1.0 (cap 2 m/s, 3 in the high-speed recipe); F2 cap 5; F3 2.0 | The cap stops the pull: above the cap it pays nothing more | see note 4 |
| Launch speed | $r = \mathbf{1}[t < T_L] \cdot \mathrm{clip}\left(v_x / v_x^{\mathrm{cmd}},\ 0,\ 1\right)$ † | F1 4.0, plus 8 launch shaping terms | Fights posture terms (pitch, front load) during the launch | see note 5 |
| Overspeed | $r = -\max\left(0,\ v_x - v_x^{\mathrm{cmd}} - m\right)^{2}$ † | F1 $-0.5$; F2 margin 0.6; F3 $-2.0$ | Fights progress and launch near the command | see note 6 |

Notes for the table above:

1. **Forward speed, exp, Team findings:** [A] The code uses $\sigma = \mathrm{clip}(k\,\lvert v_x^{\mathrm{cmd}} \rvert, \sigma_{\min}, \sigma_{\max})$ per set, not 0.4 / 0.25 / 1.5. BT and B3: $k = 0.15$, $\sigma \in [0.1, 2.24]$, giving $\sigma = 1.05$ at cmd 7 and 0.797 at 6.5 m/s (not 0.89). F0 $\sigma_{\max} = 0.25$ / 0.4 gives 0.02 / 0.21; draco 0.68; RMA4 0.94. The [slope](#kernel-slope) is $< 1\,\%$ of its peak beyond $2.6\sigma$, so F0 has no pull below $\approx 5.9$ m/s at cmd 7. [M] 2.8–6.9 % of the F1 return.
2. **Sideways speed, Team findings:** [A] BT and B3: $\sigma_y = \mathrm{clip}(1.0\,\lvert v_y^{\mathrm{cmd}} \rvert, 0.1, 0.5) = 0.1$ at $v_y^{\mathrm{cmd}} = 0$, so 0.1 m/s of sideslip loses 63 % of it ($1 - e^{-1}$). [M] 4.5–14 % of the F1 return; F3v7 0.70 → 0.46 /s from cmd 4 to 7. Pays in full at $v = 0$, so it acts as a survival bonus.
3. **Turn rate, Team findings:** [A] BT: $k = 0.6$, $\sigma \in [0.1, 0.6]$, plus linear 0.3. B3 (the 2d8051d actor): $k = 0.4$, $\sigma_{\max} = 0.25$, no linear. Pays in full when no turn is asked and $\omega_z \approx 0$. [M] Up to 14.7 % of the F1 return, independent of forward speed (a free positive term).
4. **Directional progress, Team findings:** [A] Code: high-water-mark progress rate, capped at max_progress_rate. Cap 8 with cap_to_command in BT, B3, r6, r7, r8 and train_fast; 2 in F0 phase1 and himloco; 3 in F0 high-speed; 5 (weight 0.3) in RMA4; 3.5 in draco and r9; 4.5 in x-gate; 5.5 in r11 and r13b. [M] Largest term: 42–56 % of the F1 return, but constant when $v_x \geq v_x^{\mathrm{cmd}}$ (zero variance at cmd 4), so it gives no gradient there. [S] Sets with a cap below 7 have their best reward at the cap.
5. **Launch speed, Team findings:** [A] BT and B3 4.0 with cap_to_go, plus 8 launch shaping terms. Not measurable: the launch-window state is not in the step log.
6. **Overspeed, Team findings:** [A] BT and B3: $-0.5 \max(0, v_x - v_x^{\mathrm{cmd}} - 0.1)^2$. [M] $-1.21$ /s for 1106 at cmd 4 (it runs 5.65), $-0.12$ for F3v7 at cmd 4, 0 at cmd $\geq 6$.

###### (c) Keep it clean

These keep the motion smooth, level and cheap. Many of them grow with speed, so they are the first suspects for a speed plateau.

| Term | Maths | Weights by reward set | Overlaps and relations (expected) | Team findings |
|---|---|---|---|---|
| Vertical speed | $r = -v_z^2$ | F0 $-2.0$; F1 $-0.5$; F4 $-2.0$ | Grows with speed on bumps; overlaps body height | [M] F1 slope $-0.06$ /s per m/s; small. |
| Roll and pitch rate | $r = -(\omega_x^2 + \omega_y^2)$ | F0 $-0.05$; F1 $-0.02$; F2 $-0.15$; F4 $-0.05$ | Overlaps body tilt | [M] Slope $-0.02$ per m/s; small. |
| Body tilt | $r = -\left[(g_x - g_x^{\ast})^2 + (g_y - g_y^{\ast})^2\right]$, $g$ = gravity in body frame | F0 $-2.5$; F1 $-1.5$; F2 $-3.0$; F4 $-5.0$ | Fights speed: fast running leans the body | see note 1 |
| Body height | $r = -(h - h^{\ast})^2$ | F0 $-5.0$; F1 $-2.0$; F2 $-4.0$; F4 $+0.5$ (reward) | Fights a low, fast stance | see note 2 |
| Leg torques, energy | [Torques and energy](#leg-torques-energy) | F0, F1, F4 $-2 \times 10^{-5}$; F4 energy $-1 \times 10^{-4}$ | Grows with speed ($\omega$ rises); overlaps torque reserve | [M] Torque L2 slope $-0.007$ per m/s, negligible; the binding limit is torque saturation (see torque reserve). |
| Action rate, smoothness (legs) | [Action rate and smoothness](#action-rate-and-smoothness), over legs | F0 $-0.08$, $-0.04$; F1 $-0.02$, $-0.01$; F4 $-0.01$, $-0.005$ | Fights a fast gait (faster leg swing) | see note 3 |
| Action rate, smoothness (wheels) | [Action rate and smoothness](#action-rate-and-smoothness), over wheels | F0, F1 $-0.01$, $-0.005$ | Fights quick speed changes | [M] Share $< 0.5\,\%$; negligible. Drop candidate on flat. |
| Hip spread, joint pose | $r = -\sum_{\mathrm{hips}} \lvert q - q_0 \rvert$; $r = -\sum_{\mathrm{all}} \lvert q - q_0 \rvert$ | F0 $-0.10$, $-0.50$; F1 $-0.3$, $-0.03$ | Fights any stance away from standing | see note 4 |
| Stand still, no motion | [Stand still](#stand-still-no-motion) | F0, F1 $-0.5$, $-0.005$; F4 $-1.0$ | Only at zero command; no clash at speed | [A] Zero-command only; zero on these runs. |
| Soft landing, ground force | [Soft landing and ground force](#soft-landing-ground-force)† | F0 $-2 \times 10^{-3}$, $-2 \times 10^{-5}$; F1 $-5 \times 10^{-4}$, $-5 \times 10^{-6}$ | Grows with speed | see note 5 |
| Wheel in the air, touchdowns | [Air time and touchdowns](#wheel-in-the-air-touchdowns)† | F0 $-1.0$, $-0.005$ | Fights a leg-swing gait | [A] Not in BT or B3. [M] $< 0.5\,\%$ share in section 6. |
| Wheel slip | $r = -\sum_w c_w \lvert \omega_w R - v_w \rvert$, $R = 0.086$ m | F1 $-0.5$; F2 $-0.10$; F4 $-0.2$ | Grows with speed and low grip | [A] BT and B3 $-0.5$. [M] F3v9 $-0.10 \to -0.03$ /s from cmd 4 to 7: slip falls at speed. |

Notes for the table above:

1. **Body tilt, Team findings:** [M] Not a speed conflict on flat: $\mathrm{corr}(v_x, \text{tilt})$ = 0.00–0.05, share $< 0.5\,\%$, mean pitch 1–3°. Rough ground not tested.
2. **Body height, Team findings:** [M] Body height rises with speed (corr $+0.49$ to $+0.81$). The base-height term itself is not measurable (needs the commanded height).
3. **Action rate, smoothness (legs), Team findings:** [M] Confirmed speed conflict: F1 action rate $-0.16 \to -0.39$ /s (F3v7) and $\to -0.65$ /s (F3v9) from cmd 4 to 7; $\mathrm{corr}(v_x, \text{action rate} + \text{smoothness})$ = $-0.61$ / $-0.64$ / $-0.79$. Largest section-6 cost: leg_action_rate_l2 $-0.65 \to -1.54$ per step (F3v7), $-2.61$ (F3v9); 32 % of the section-6 total for 1106.
4. **Hip spread, joint pose, Team findings:** [M] Hip deviation slope $-0.02$ per m/s ($r = -0.83$). Its activity overlaps every tracking term (IoU 1.0) only because both are always on.
5. **Soft landing, ground force, Team findings:** [M] Ground-force slope $-0.035$ per m/s; section-6 contact_force_moving $-1.00 \to -1.54$ per step from cmd 4 to 7 (F3v7), the second-largest section-6 speed cost. F1 soft landing not measurable.

###### (d) Lane and heading, (e) gait shape

Added by the team for the 100 m dash drift and for gaits. Five lane terms do one job in five ways.

| Term | Maths | Weights by reward set | Overlaps and relations (expected) | Team findings |
|---|---|---|---|---|
| Off-direction motion | $r = -\left\Vert v_{xy} - (v_{xy} \cdot \hat{c})\,\hat{c} \right\Vert^{2}$ † | F0, F1 $-0.5$; F2 $-1.0$ | Overlaps sideways tracking and sideways speed at speed | see note 1 |
| Lane keep (x_lane) | [x_lane](#lane-keep-x_lane): offset and sideslip, each clamped at 9, straight commands only | F1 (BT, B3) $-0.25$ ($e_0 = 1$, $s_0 = 0.3$); r6 x-gate $-0.1$; r5 $-0.5$ | Added by the audit: overlaps off-direction and sideways speed; grows with distance travelled | see note 2 |
| Sideways speed at speed | $r = -\mathbf{1}[v_x > v_0]\, v_y^{2}$ † | F2, F3 $-2.0$ | Overlaps off-direction motion | [A] Not in BT or B3; RMA4 and draco $-2.0$. Not measured. |
| Heading drift | $r = -(\psi - \psi_0)^2$, or $r = \exp\left(-\beta(\psi - \psi_0)^2\right)$ with $\beta = 10$ (r10k)† | F3 $-1.5$; F4 $-6.0$; RMA6 $-0.5$; r10k 3.0, sharpness 10 | Fights turn tracking when a turn is asked | see note 3 |
| Yaw rate with no turn asked | $r = -\mathbf{1}\left[\lvert \omega_z^{\mathrm{cmd}} \rvert < \epsilon\right] \omega_z^2$ | F4 $-5.0$ | Overlaps heading drift | [A] 1106 yaw_rate_zero $-10$, Aux-PPO $-5$; gated by $\lvert \omega_z^{\mathrm{cmd}} \rvert < \epsilon$. Not measured. |
| Left-right wheel target gap | $r = -\mathbf{1}\left[\lvert \omega_z^{\mathrm{cmd}} \rvert < \epsilon\right] (a_L - a_R)^2$ | F4 $-2.0$ | Overlaps yaw rate | [A] F4 only. Not measured. |
| Left-right ground force balance | $r = -(F_L - F_R)^2$ | RMA6 $-0.5$ | Overlaps the lane terms | [A] RMA6 only. Not measured. |
| Stance force, swing force, swing clearance | [Gait terms](#stance-force-swing-force-swing-clearance)† | F1 0.8, $-1.6$, 1.2 | Fights pure rolling (wants steps) | [A] BT and B3 0.8, $-1.6$, 1.2. Not measurable: needs the gait-generator phase. |
| Diagonal phase contact | [Diagonal phase](#diagonal-phase-contact)†, trot pairs FL+RR and FR+RL | RMA4 0.10; RMA6 0.1; F3 0.15 | Fights pure rolling | [A] RMA4 0.1 phase + 0.3 trot, draco 0.15. Not measured. |
| Leg sweep, thrust, recovery ("skate") | $r = \sum_l c_l \max\left(0, -v_{x,l}^{\mathrm{foot}}\right)$ (push back while in contact)† | F4 1.2, 0.8, 0.4; F3 0.5 | Works with speed: the push is what goes past the wheel limit | [A] Aux-PPO 1.2 / 0.8 / 0.4; RMA4 leg sweep 0.5. Not measured. |
| Curb reflex, wheel edge hit | [Curb reflex](#curb-reflex-wheel-edge-hit), $\sigma = 0.5$ | F3 1.5, $-0.3$ | Only on steps | [A] Draco 1.5 / $-0.3$; steps only. Not measured. |
| Banking in turns | [Banking](#banking-in-turns)† | F3 2.0 | Fights body tilt | [A] Draco 2.0. Not measured (straight runs only). |
| High-speed centre of mass | $r = -\mathbf{1}[v_x > v_0]\,(z_{\mathrm{com}} - z^{\ast})^{2}$ † | RMA4, F3 $-0.50$ | Overlaps body height | [A] RMA4 and draco $-0.5$. Not measured. |

Notes for the table above:

1. **Off-direction motion, Team findings:** [M] Grows with speed: $-0.002 \to -0.17$ /s (F3v7) and $\to -0.48$ (F3v9) from cmd 4 to 7; Wasserstein shift 1.75 pooled std; within-bin corr with progress at cmd 7 $-0.67$ / $-0.60$. Its world anchor follows the commanded yaw, so it does not punish obeying a turn.
2. **Lane keep (x_lane), Team findings:** [M] Largest speed-coupled penalty in F1: $-0.16 \to -1.74$ /s (F3v7) and $\to -2.27$ (F3v9) from cmd 4 to 7; 0.70 of the $-1.02$ per m/s penalty slope; $\mathrm{corr}(v_x, \text{x\_lane})$ = $-0.72$ / $-0.79$. [A] $e$ integrates heading error times distance and resets only every 7 s: 1° at 7 m/s gives 0.85 m, so the same steering costs $\approx v^2$ more. [M] Exactly 0 during turn commands (gated).
3. **Heading drift, Team findings:** [A] Not in BT or B3; 1106 $-16$, draco $-1.5$. Gated to straight commands, so it cannot overlap turn tracking. Not measured.

###### Term definitions

Full formulas for the short names in the tables. A † marks a standard form that still has to be checked against the repo file. These are carried over from the doc unchanged; the audit did not verify them.

###### Self-collision

$$
r_{\mathrm{self}} = -\sum_{\mathrm{contacts}} \mathbf{1}\left[\text{leg-leg or leg-body contact}\right]
$$

###### Leg barrier / cross-leg clearance

† Standard form; F4 uses $d = 0.22$ m. $p_{\mathrm{front}}$ and $p_{\mathrm{rear}}$ are the front and rear foot positions on one side.

$$
r_{\mathrm{barrier}} = -\sum_{\mathrm{sides}} \max\left(0,\ d - \left\Vert p_{\mathrm{front}} - p_{\mathrm{rear}} \right\Vert\right)
$$

###### Joint limits

$q_j^{\pm}$ is 90 % of the joint range.

$$
r_{\mathrm{lim}} = -\sum_j \left[\max\left(0,\ q_j - q_j^{+}\right) + \max\left(0,\ q_j^{-} - q_j\right)\right]
$$

###### Torque reserve

$u_j$ is the torque use of joint $j$ against its available torque $B_j$. $B_j$ follows the motor's torque-speed line when the joint is driving ($\tau_j \omega_j > 0$), with stall torque $\tau_{\mathrm{sat}}$ and no-load speed $\omega_{\mathrm{nl}}$; otherwise it is the peak torque $\tau_{\max}$. The penalty is a quadratic shoulder above $u_0$.

$$
B_j =
\begin{cases}
\min\!\left(\tau_{\mathrm{sat}}\left(1 - \dfrac{\lvert \omega_j \rvert}{\omega_{\mathrm{nl}}}\right),\ \tau_{\max}\right) & \text{if } \tau_j \, \omega_j > 0 \\[2ex]
\tau_{\max} & \text{otherwise}
\end{cases}
$$

$$
u_j = \mathrm{clip}\!\left(\frac{\lvert \tau_j \rvert}{B_j},\ 0,\ 1\right),
\qquad
r_{\mathrm{reserve}} = -\sum_j \left(\frac{\max\left(0,\ u_j - u_0\right)}{1 - u_0}\right)^2
$$

For the wheels, the torque left is $\approx 13.8 - 0.345\,\omega_w$ N m, with $\omega_w$ in rad/s.

###### Forward speed, exp

As written in the doc's (b) table (doc assumption: $k = 0.4$, $\sigma \in [0.25, 1.5]$):

$$
r_{x} = \exp\!\left(-\frac{\left(v_x^{\mathrm{cmd}} - v_x\right)^2}{\sigma^2}\right),
\qquad
\sigma = \mathrm{clip}\!\left(k\,\lvert v_x^{\mathrm{cmd}} \rvert,\ 0.25,\ 1.5\right),\ k = 0.4
$$

As in the code [A]: $\sigma = \mathrm{clip}(k\,\lvert v_x^{\mathrm{cmd}} \rvert, \sigma_{\min}, \sigma_{\max})$, with per-set values. BT and B3 use $k = 0.15$, $\sigma_{\min} = 0.1$, $\sigma_{\max} = 2.24$. At cmd 7 that gives

$$
\sigma = \mathrm{clip}(0.15 \times 7,\ 0.1,\ 2.24) = 1.05,
\qquad
r_x(6.5) = \exp\!\left(-\left(\frac{0.5}{1.05}\right)^2\right) = 0.797
$$

###### Kernel slope

With error $e = v_x^{\mathrm{cmd}} - v_x$:

$$
\left\lvert \frac{\partial r_x}{\partial v_x} \right\rvert = \frac{2\lvert e \rvert}{\sigma^2} \exp\!\left(-\frac{e^2}{\sigma^2}\right),
\qquad
\max_e = \frac{\sqrt{2}}{\sigma} e^{-1/2} \approx \frac{0.858}{\sigma} \ \text{at}\ \lvert e \rvert = \frac{\sigma}{\sqrt{2}}
$$

The slope falls below 1 % of its peak once $\lvert e \rvert > 2.6\,\sigma$. A linear tent $\mathrm{clip}(1 - \lvert e \rvert / s, 0, 1)$ keeps a constant slope $1/s$ out to $\lvert e \rvert = s$.

###### Sideways speed

The doc's form (exp plus linear), with doc values $\sigma_y = \mathrm{clip}(k\,\lvert v_y^{\mathrm{cmd}} \rvert, 0.25, 1.0)$:

$$
r_y = \exp\!\left(-\frac{\left(v_y^{\mathrm{cmd}} - v_y\right)^2}{\sigma_y^2}\right) + \mathrm{clip}\!\left(1 - \frac{\lvert v_y^{\mathrm{cmd}} - v_y \rvert}{s},\ 0,\ 1\right)
$$

In the code for BT and B3 [A], $\sigma_y = \mathrm{clip}(1.0\,\lvert v_y^{\mathrm{cmd}} \rvert, 0.1, 0.5)$.

###### Turn rate

The doc's form, $\sigma_\omega = \mathrm{clip}(k\,\lvert \omega_z^{\mathrm{cmd}} \rvert, 0.25, 2.0)$; for code values see the (b) table findings.

$$
r_\omega = \exp\!\left(-\frac{\left(\omega_z^{\mathrm{cmd}} - \omega_z\right)^2}{\sigma_\omega^2}\right)
$$

###### Average speed over 1 s

$\alpha$ is set so the average spans about 1 s.

$$
\bar{v}_t = (1 - \alpha)\,\bar{v}_{t-1} + \alpha\, v_t,
\qquad
r_{\bar{v}} = \exp\!\left(-\frac{\left\Vert v_{xy}^{\mathrm{cmd}} - \bar{v}_{xy,t} \right\Vert^2}{\sigma^2}\right)
$$

###### Directional progress

† The doc's standard form:

$$
r_{\mathrm{prog}} = \min\left(v \cdot \hat{c},\ v_{\mathrm{cap}}\right),
\qquad
\hat{c} = \frac{v_{xy}^{\mathrm{cmd}}}{\left\Vert v_{xy}^{\mathrm{cmd}} \right\Vert}
$$

In the code [A] (dark `go2_parity_rewards.directional_progress`), it is a high-water-mark rate. Let $p_t$ be the base position and $\hat{d}_t$ the world-frame commanded direction: it is anchored to the actual heading when a command leg starts and then turned by the commanded yaw rate only. $P_t$ is the cumulative progress along $\hat{d}$ in the current leg and $H_t$ its high-water mark (both reset per leg):

$$
P_t = P_{t-1} + (p_t - p_{t-1}) \cdot \hat{d}_t,
\qquad
H_t = \max\left(H_{t-1},\ P_t\right)
$$

$$
r_{\mathrm{prog},t} = \mathbf{1}\left[\Vert v_{xy}^{\mathrm{cmd}} \Vert > 0.1\right] \cdot \min\!\left(\mathrm{clip}\!\left(\frac{H_t - H_{t-1}}{\Delta t},\ 0,\ \text{max\_progress\_rate}\right),\ \Vert v_{xy}^{\mathrm{cmd}} \Vert\right)
$$

The outer $\min$ with $\Vert v_{xy}^{\mathrm{cmd}} \Vert$ applies only when `cap_to_command` is on.

###### Leg torques, energy

$$
r_{\tau} = -\sum_j \tau_j^2,
\qquad
r_{E} = -\sum_j \left\lvert \tau_j \, \omega_j \right\rvert
$$

###### Action rate and smoothness

The sum runs over leg joints or over wheel joints, as in the table row.

$$
r_{\mathrm{rate}} = -\sum_{j} \left(a_{j,t} - a_{j,t-1}\right)^2,
\qquad
r_{\mathrm{smooth}} = -\sum_{j} \left(a_{j,t} - 2a_{j,t-1} + a_{j,t-2}\right)^2
$$

###### Stand still, no motion

$$
r_{\mathrm{still}} = -\mathbf{1}\left[\Vert v_{xy}^{\mathrm{cmd}} \Vert < \epsilon\right] \sum_j \left\lvert q_j - q_{0,j} \right\rvert,
\qquad
r_{\mathrm{nomove}} = -\mathbf{1}\left[\Vert v_{xy}^{\mathrm{cmd}} \Vert < \epsilon\right] \Vert v \Vert^2
$$

###### Soft landing, ground force

† Standard forms:

$$
r_{\mathrm{land}} = -\sum_w \max\left(0,\ F_{w,t} - F_{w,t-1}\right),
\qquad
r_{F} = -\mathbf{1}[\text{moving}] \sum_w F_w^2
$$

In the dark code, `soft_landing` penalises the peak contact force at first contact and `soft_landing_impulse_rate` penalises $\lvert F_t - F_{t-1} \rvert / \Delta t$ at touchdown (both gated on a moving command); the per-set weights in the table are from the doc.

###### Wheel in the air, touchdowns

† Standard forms:

$$
r_{\mathrm{air}} = -\sum_w \max\left(0,\ t_{\mathrm{air},w} - t_{\max}\right),
\qquad
r_{\mathrm{td}} = -\sum_w \mathbf{1}\left[\text{touchdown}_w\right]
$$

###### Lane keep (x_lane)

[A] From `xgate.LaneKeep`. Here $p_0$ and $\psi_0$ are the base position and heading when the current straight command began; they reset when the command turns or strafes. $e$ is the cross-track offset and $v_y$ is the body-frame sideslip. "Straight" means $v_x^{\mathrm{cmd}} > v_{\mathrm{on}}$, $\lvert v_y^{\mathrm{cmd}} \rvert < 0.05$ and $\lvert \omega_z^{\mathrm{cmd}} \rvert < 0.05$.

$$
e = -\sin\psi_0\,(p_x - p_{0,x}) + \cos\psi_0\,(p_y - p_{0,y})
$$

$$
r_{\mathrm{lane}} = -\,\mathbf{1}[\text{straight}] \left[\min\!\left(\left(\frac{e}{e_0}\right)^2,\ 9\right) + \min\!\left(\left(\frac{v_y}{s_0}\right)^2,\ 9\right)\right]
$$

BT and B3 use $e_0 = 1$, $s_0 = 0.3$, $v_{\mathrm{on}} = 1$ and weight $-0.25$. The code has an optional heading part $+\min\left((\Delta\psi / h_0)^2, 9\right)$, off when $h_0 = 0$; fix 1 arm B turns it on with $h_0 = 0.05$ rad. Because $e \approx v \, t \sin(\Delta\psi)$ grows with the distance travelled, the same heading error costs $\approx v^2$ more at speed. For example, $49 \text{ m} \times \sin 1^{\circ} = 0.85$ m by the end of a 7 s window at 7 m/s.

###### Stance force, swing force, swing clearance

† $s_l = 1$ in the stance phase of leg $l$; $h_l$ is the foot height.

$$
r_{\mathrm{stance}} = \sum_l s_l F_l,
\qquad
r_{\mathrm{swing}} = -\sum_l (1 - s_l)\, F_l,
\qquad
r_{\mathrm{clear}} = \sum_l (1 - s_l)\, h_l
$$

###### Diagonal phase contact

† Trot pairs FL+RR and FR+RL; $s_l(\phi)$ is the desired contact at gait phase $\phi$.

$$
r_{\mathrm{phase}} = \frac{1}{4} \sum_l \mathbf{1}\left[c_l = s_l(\phi)\right]
$$

###### Curb reflex, wheel edge hit

$$
r_{\mathrm{curb}} = \mathbf{1}[\text{stalled at step}] \exp\!\left(-\frac{(g_x - g_x^{\ast})^2}{\sigma^2}\right),\ \sigma = 0.5,
\qquad
r_{\mathrm{edge}} = -\sum_w \mathbf{1}\left[\text{edge contact}_w\right]
$$

###### Banking in turns

† Standard form:

$$
r_{\mathrm{bank}} = \exp\!\left(-\frac{(g_y - g_y^{\ast})^2}{\sigma^2}\right),
\qquad
g_y^{\ast} = \sin\!\left(\arctan\frac{v_x \omega_z}{9.81}\right)
$$

###### 1106 ACS tracking kernel

[A] From `constants.py`: $e = v_{\mathrm{ref}} - v_x$.

$$
v_{\mathrm{ref}} = \mathrm{clip}\left(v_x^{\mathrm{cmd}},\ v_x - 1.2,\ v_x + 1.2\right),
\qquad
\sigma = \max\left(0.25,\ 0.2\,\lvert v_{\mathrm{ref}} \rvert\right)
$$

$$
r_{\mathrm{vx}} = \max\!\left(0,\ 1 - \frac{\lvert e \rvert}{4}\right) + 2\exp\!\left(-\frac{e^2}{\sigma^2}\right)
$$

###### Suspected conflicts

These pairs are where the maths says a term rises when another falls as speed goes up. The last column is the audit's measured answer.

| Pair | Why it may cancel | First check | Team finding (reward audit) |
|---|---|---|---|
| Forward speed exp × its own cap ($\sigma_{\max} = 1.5$) | At cmd 7 the robot already earns 0.89 at 6.5 m/s; little left to gain | Plot reward against real speed at cmd 7 | see note 1 |
| Directional progress × its cap | Pays nothing above the cap (2, 3 or 5 m/s) | Read the cap in dark's config | see note 2 |
| Speed × torque reserve | Wheel torque left shrinks with wheel speed, so the penalty grows exactly at top speed | Log $u$ per joint at top speed | see note 3 |
| Speed × body tilt and height | Fast running leans and lowers the body | Divergence of tilt between 5 and 7 m/s | see note 4 |
| Speed × action rate and smoothness | A faster gait swings legs faster | Share of these terms at 7 m/s | see note 5 |
| Turn tracking × heading drift | One asks for a turn, the other punishes yaw | Correlation when a turn is asked | see note 6 |
| Launch × posture terms | Launch wants a hard push, posture wants level and still | IoU in the first 2 s | see note 7 |
| Lane keep (x_lane) × speed (found by the audit) | The sideways offset grows with distance, so the same steering costs $\approx v^2$ more | x_lane share and slope against speed | see note 8 |
| Free positive terms × speed (found by the audit) | Sideways and turn kernels pay a standing robot $\approx 2.6$ /s, like an alive bonus | Reward of a standing robot on a straight command | see note 9 |

Notes for the table above:

1. **Forward speed exp × its own cap ($\sigma_{\max} = 1.5$), Team finding (reward audit):** [A/S] The doc's 0.89 is wrong for BT and B3: $\sigma = 1.05$ gives 0.797 at 6.5. Not the bottleneck on F1: the slope at 6.9 m/s (1.33 /s per m/s) still beats the measured penalty slope (1.02), so F1 peaks at 7. It is the bottleneck on F0 ($\sigma_{\max} = 0.25$ / 0.4: slope 0.06–0.08 at 6.0).
2. **Directional progress × its cap, Team finding (reward audit):** [S] Confirmed for every set with a cap below 7: the best speed at cmd 7 is the cap (F0, himloco, RMA4, r10, r12–r14, section 6: 3.0; draco, r9: 3.5; x-gate: 4.5; r11, r13b: 5.5). BT, B3, r6–r8 and train_fast pay up to the command. [M] Progress is 42–56 % of the F1 return but constant when $v_x \geq v_x^{\mathrm{cmd}}$.
3. **Speed × torque reserve, Team finding (reward audit):** [A/M] Not a reward conflict on BT or B3 (no reserve term) but a hard limit: leg $u$ at max on $\approx 80\,\%$ of steps, $\mathrm{corr}(v_x, u_{\mathrm{leg}})$ = 0.82–0.99. It would fight speed in r5 and x-gate.
4. **Speed × body tilt and height, Team finding (reward audit):** [M] Rejected on flat: $\mathrm{corr}(v_x, \text{tilt}) < 0.08$ and body height rises with speed. Rough ground not tested.
5. **Speed × action rate and smoothness, Team finding (reward audit):** [M] Confirmed: $2.4$–$4\times$ larger at cmd 7 than at cmd 4; corr with $v_x$ = $-0.61$ / $-0.64$ / $-0.79$; the largest section-6 cost; the section-6 total turns negative from 5 m/s.
6. **Turn tracking × heading drift, Team finding (reward audit):** [M/A] No reward conflict: x_lane is 0 in turns, and the progress / off-direction anchor follows the commanded yaw. The gap is coverage: at $\omega_z = 0.5$ the policies reach 0.48 rad/s at $v_x = 2$ but only 0.19–0.21 at $v_x = 3$; BT samples turn commands only at $v_x \in [0, 2]$.
7. **Launch × posture terms, Team finding (reward audit):** [M] Not supported by the section-6 proxy: posture cost in the first 2 s is lower than in cruise (0.51 vs 1.49, F3v7) and correlates $+0.05$ to $+0.51$ with tracking. F1 launch terms not measurable (launch window not logged).
8. **Lane keep (x_lane) × speed (found by the audit), Team finding (reward audit):** [M] Largest anti-speed term in F1: 0.70 of the 1.02 per m/s penalty slope; $\mathrm{corr}(v_x, \text{x\_lane})$ = $-0.72$ / $-0.79$.
9. **Free positive terms × speed (found by the audit), Team finding (reward audit):** [A/M] 14–15 % of the F1 return each. [S] Running at 7 ($\approx 4.4$ /s) beats standing still only if falls are rarer than $\approx 1$ per 18 s.

###### How to test the pairs

Use one policy and one fixed set of worlds, and run many steps.

1. **Record.** At every step, log each weighted term and its raw parts (for example the error inside the exp). Also log the command, the real speed, the torque use and whether the episode ended.
2. **Share.** Average each weighted term. Which terms make up most of the return at high speed?
3. **Reward against speed.** Group the steps by real speed (4, 5, 6, 6.5 and 7 m/s). If the total reward peaks below 7, the reward itself tells the robot not to go faster.
4. **Divergence.** For each term, compare its values at low and high speed (KL or Wasserstein). The terms that shift most with speed are the ones pushing against it.
5. **IoU.** For each pair of terms, take the share of steps where both are active. High overlap with opposite signs means a cancelling pair.
6. **Correlation and covariance.** Compute them between terms, across steps, inside each speed group.
7. **Gradient check (stronger).** Steps 2 to 6 show what one policy does, not what training pushes it to do. For that, compute an advantage per term (one value head per term), or the policy gradient of each term. A negative cosine between two terms' gradients is a direct conflict. Literature to check: PCGrad (Yu et al. 2020) and reward decomposition.

Rule out the other causes as well. The motor limit, hand-written clamps in the policy, and training that rarely sees a 7 m/s command can also stop the speed.

###### Open questions for the team

###### Q1 (answered) Exact reward set and weights of the dark policy 2d8051d (likely F1; not read yet).

**Answer [A]:** 2d8051d is a commit in dark (16 Nov, "submission: sprint gait policy (MLP actor + gait generator), forward speed 6.5") that adds `hybrid_gait/candidates/F3v7`. hybrid_gait `RESULT_F3.md` says F3 = checkpoint B3s2 + heading hold + a hand-written input layer, and the README says F3v7 and F3v9 share that actor. So the reward set is t18 arm B3 (Key table row F1-B3). It is BT's terms minus the yaw linear term, with yaw tracking $k = 0.4$ and $\sigma_{\max} = 0.25$, and without BT's turn-command settings. Every other weight equals BT.

Main weights: track_x 1.0 ($k = 0.15$, $\sigma \in [0.1, 2.24]$), x_lin 0.3, y 1.0 + 0.3, avg_xy 0.5, yaw 1.0, progress 1.0 (cap 8, to command), off_direction $-0.5$, x_lane $-0.25$, launch_speed 4.0, overspeed $-0.5$, gait 0.8 / $-1.6$ / 1.2, termination $-750 \times \Delta t$, $\gamma = 0.995$. **Unverified:** which t18 run produced seed 2. The B3 arm file is identical in every t18 experiment, so the weights do not depend on it.

###### Q2 (answered) Reward sets not read yet: 1106, train_fast round 6 overrides (`plan.json`), xfarm rewards map.

**Answer [A]:** 1106 (Key table row J): track_vx 2.5 with the [ACS kernel](#1106-acs-tracking-kernel) $\max(0, 1 - \lvert e \rvert / 4) + 2\exp(-e^2/\sigma^2)$, $\sigma = \max(0.25, 0.2\,\lvert v_{\mathrm{ref}} \rvert)$, $v_{\mathrm{ref}} = \mathrm{clip}(v_x^{\mathrm{cmd}}, v_x - 1.2, v_x + 1.2)$; speed 6.0; heading $-16$, lateral $-8$, yaw_rate_zero $-10$, joint_limits $-10$, torque_sat $-2$, sat_run $-0.05$; termination $-4$, not dt-scaled; $\gamma = 0.99$; the h100 config sets speed 10.

train_fast round 6 (row R6): `plan.json` s_f12 and s_f12_b equal dark r6-s-f12: $\sigma_{\max} = 2.24$, progress cap 8 with cap_to_command, no x_lane.

xfarm rewards map (row S6): `TASK_NAMES` maps the section-6 names onto starter terms and overwrites their weights; no dt scaling; HIM-PPO (`rewards: {}`) uses it. [S] It peaks below 7 m/s: penalty slope 1.71 per step per m/s against a tracking slope of 0.36 at 6.9.

###### Q3 (answered) For each term: which rule, score or stage does it serve? A term that serves none is a candidate to drop.

**Answer [A/M]:** see the table. Drop candidates (share $< 0.5\,\%$ at every command and no rule served on flat): F1 wheel action rate, wheel smoothness and flat orientation; section-6 orientation_l2, touchdown_count and the wheel action terms. Termination and self-collision stay even at $< 0.5\,\%$, because they guard the pass rules.

| Terms | Serves | Decision |
|---|---|---|
| Termination, self-collision, leg barrier | Pass rule: no falls, no leg hits | Keep (rarely fire) |
| Forward exp and linear, 1 s average, progress, launch speed | Score: dash time and top speed; MRS 10 % relative speed | Keep; lift caps below 7 |
| rel_track_x (r5, r6 x-gate), overspeed | MRS criterion (under- and over-shoot) | Keep |
| Sideways and turn tracking | Score: tracking on strafe and turn scenarios | Keep, but gate on forward progress (free alive bonus) |
| x_lane, off-direction, sideways speed at speed, heading drift, yaw rate with no turn | 100 m dash drift rule | Merge into one term (question 5) |
| Leg action rate and smoothness, torques, ground force, soft landing | Stage: sim-to-real smoothness and hardware safety | Keep, speed-normalise |
| Gait stance / swing / clearance, launch shaping, brake terms | Stage: gait, launch and braking learning | Keep; not measured |
| Stand still, no-command motion | Zero-command scenarios | Keep |
| Wheel action rate and smoothness, flat orientation | None measurable on flat | Drop candidates |

###### Q4 (answered) Which overlap measure do we trust most for a decision: correlation, IoU, divergence or gradient cosine?

**Answer:** decide with gradient cosine (or per-term advantage), because only it measures what training pushes. Screen with within-speed-bin correlation, Wasserstein shift and the penalty-against-speed slope. IoU is not useful for dense terms: [M] it is 1.0 between every pair of always-on terms. Share is not pressure: [M] progress is 55 % of the return yet constant (no gradient) when $v_x \geq v_x^{\mathrm{cmd}}$. Gradient cosine is not computed yet (it needs per-term value heads).

###### Q5 (answered) Should lane keeping be one shared term instead of five?

**Answer (recommendation, A/B not run yet):** yes. [M] x_lane alone is 0.70 of the 1.02 per m/s penalty slope, because it penalises position, which grows with distance. Merge x_lane, off-direction, sideways speed at speed, heading drift and yaw rate with no turn into one heading-error term (rate based) plus one speed-normalised sideslip term.

A/B: base B3 or BT `warm.pt`, Launch task, 4096 envs, 500 iterations, seeds 0–2. Arms: A as now; B x_lane on heading error ($h_0 = 0.05$ rad, position part off); C $e_0 = \max(1,\ 0.15 \times \text{distance since reset})$; D x_lane 0 with off-direction kept. Gate: $v_x$ at cmd 7 $\geq$ A + 0.3 m/s, 0 falls, 100 m drift $\leq$ A + 0.2 m, judge S not worse (fix 1 below).

###### Fixes ranked by expected effect (reward audit, 20 Nov)

Common base: B3 or BT arm, Launch task, `warm.pt`, 4096 envs, 500 iterations, $\gamma = 0.995$, seeds 0, 1, 2. Eval: envsuite flat sweep at cmd 5, 6, 6.5, 7 × 3 seeds plus the xfarm dash. Gate: mean $v_x$ at cmd 7 $\geq$ arm A + 0.3 m/s, 0 falls, 100 m drift $\leq$ A + 0.2 m, judge S not worse. None of these A/B tests has been run.

| # | Fix | Arms | Evidence | Extra gate |
|---|---|---|---|---|
| 1 | Speed-neutral lane term | see note 1 | [M] x_lane is 0.70 of the penalty slope | None |
| 2 | Speed-normalised action rate and smoothness | see note 2 | [M] $2.4$–$4\times$ larger at cmd 7; largest section-6 cost | None |
| 3 | Lift progress caps, add a linear tent kernel (F0, RMA4, draco, r9, x-gate, r11, r13b, section 6) | A as now; B max_progress_rate 8 with cap_to_command; C B plus x_lin scale $5 \to 8$ | [S] These sets peak at their cap | Training speed cap reaches 8 |
| 4 | Remove the free alive bonus | see note 3 | [A/M] $\approx 2.6$ /s paid to a standing robot | No strafe or turn regression |
| 5 | Actuator headroom and turn coverage | A as now; B wheel torque reserve $u_0 = 0.70$, weight $-0.25$; C turn-command $v_x$ range $[0, 2] \to [0, 6]$ | [M] Leg $u$ at max on 80 % of steps; yaw 0.2 of 0.5 rad/s at $v_x = 3$ | Log p99 leg $u$ and yaw at $v_x$ 3–6 |

Notes for the table above:

1. **1, Arms:** A as now; B x_lane on heading error ($h_0 = 0.05$ rad, position off); C $e_0 = \max(1,\ 0.15 \times \text{distance since reset})$; D x_lane 0, off-direction kept
2. **2, Arms:** A as now; B leg action rate and smoothness $\times \left(2 / \max(2, \lvert v_x^{\mathrm{cmd}} \rvert)\right)^2$; C action rate $-0.01$; section-6 arms: same on leg_action_rate_l2 and contact_force_moving
3. **4, Arms:** A as now; B sideways and yaw kernels $\times \mathrm{clip}(v_x / v_x^{\mathrm{cmd}}, 0, 1)$ on forward commands, or the DARK_PRODUCT_K product manager

###### First principles (compact)

[line omitted by sanitiser: sensitive keyword]

| Idea | Key point | Our numbers |
|---|---|---|
| Discounting | Horizon $1/(1 - \gamma)$; half-life $\ln 2 / (-\ln \gamma)$ | [A] $\gamma = 0.995$: 200 steps = 4 s (half-life 2.8 s); $\gamma = 0.99$: 2 s (1.4 s) |
| Advantage | see note 1 | [M] Progress: 55 % of the return, no gradient when $v_x \geq v_x^{\mathrm{cmd}}$ |
| Kernel shape | see note 2 | [A] F0 $\sigma = 0.4$: no pull below $\approx 5.9$ m/s at cmd 7 |
| Penalty against tracking | The best speed is where tracking slope = penalty slope | [S] F1: $1.33 > 1.02$ at 6.9, so it peaks at 7; section 6: $0.36 < 1.71$, so it peaks below 7 |
| Falls and alive bonus | see note 3 | [S] A BT fall is $\approx 33$ units; running wins only if falls are rarer than $\approx 1$ per 18 s |
| Reward scale | PPO normalises advantages per batch: dt cancels, but the ratios between terms (and to termination) do not | [A] 1106 and fast_aux termination is $50\times$ heavier than the same number in mjlab |
| Curriculum | The speed cap rises only when tracking is good; no kernel pull at the cap means it never moves | [L] xfarm baseline and HIM-PPO stayed at speed cap 0.5, 0.15–0.19 m/s |

Notes for the table above:

1. **Advantage, Key point:** GAE is linear in the reward: $A = \sum_i w_i A_i$. A term pushes only if it varies with the action; share is not pressure
2. **Kernel shape, Key point:** The exp slope $(2e/\sigma^2)\exp(-e^2/\sigma^2)$ peaks at $e = \sigma/\sqrt{2}$ and is $\approx 0$ beyond $2.6\sigma$; a linear tent keeps a constant $1/s$
3. **Falls and alive bonus, Key point:** Fall cost = $\lvert w_{\mathrm{term}} \rvert + V$, $V \approx \bar{r}/(1 - \gamma)$; always-positive terms raise $V$ and favour standing still

The formulas behind the table:

$$
J(\theta) = \mathrm{E}_{\pi_\theta}\!\left[\sum_{t=0}^{\infty} \gamma^t r_t\right],
\qquad
H_{\mathrm{eff}} = \frac{1}{1 - \gamma},
\qquad
t_{1/2} = \frac{\ln 2}{-\ln \gamma}
$$

$$
\gamma = 0.995:\ H_{\mathrm{eff}} = 200 \text{ steps} = 4.0 \text{ s},\ t_{1/2} = 138 \text{ steps} = 2.77 \text{ s};
\qquad
\gamma = 0.99:\ 100 \text{ steps} = 2.0 \text{ s},\ t_{1/2} = 1.39 \text{ s}
$$

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t),
\qquad
\hat{A}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l \, \delta_{t+l}
$$

If $r_t = \sum_i w_i r_{i,t}$ and the value is the sum of per-term values $V = \sum_i w_i V_i$, then GAE is linear:

$$
\hat{A}_t = \sum_i w_i \hat{A}_{i,t},
\qquad
\nabla_\theta J = \mathrm{E}\!\left[\hat{A}_t \, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right] = \sum_i w_i \, \nabla_\theta J_i
$$

Best speed under tracking $T(v)$ and penalties $P(v)$:

$$
R(v) = T(v) - P(v),
\qquad
v^{\ast}: \ T'(v^{\ast}) = P'(v^{\ast})
$$

Fall cost and the alive-bonus trap. Let $r_r$ be the reward rate while running, $r_s$ while standing, and $p_{\mathrm{fall}}$ the fall rate:

$$
C_{\mathrm{fall}} = \lvert w_{\mathrm{term}} \rvert \Delta t + V,
\qquad
V \approx \frac{\bar{r}\,\Delta t}{1 - \gamma} = \frac{0.088}{0.005} = 17.6,
\qquad
C_{\mathrm{fall}} \approx 15 + 17.6 \approx 33
$$

$$
\text{running is preferred while } r_r - r_s > p_{\mathrm{fall}}\, C_{\mathrm{fall}}
\ \Longrightarrow\
p_{\mathrm{fall}} < \frac{4.4 - 2.6}{33} \approx 0.055 \text{ falls/s} \approx \frac{1}{18 \text{ s}}
$$

###### Could not measure

- Raw BTs3 or B3 rollout: the checkpoint needs the gait-generator observation and the private exporter, and xterra_1170 has no params or `env.yaml`. F1 terms were rebuilt from logged steps with the BT constants.
- F1 gait (3 terms), launch (9 terms), base height, soft landing, leg barrier and leg track: they need training-side state.
- Gradient cosine and per-term advantage: they need per-term value heads in training.
- Turning above 3 m/s, rough ground and stairs: run `python scripts/run_sweep.py <pt> ../runs_turn/<tag> 4,5,6 0,1 12 0.5` in `/workspace/reward_audit` on the box.
- 1106 under its own MJX reward: it was run in envsuite only.


---

### Appendix C. Reward conflicts and fixes (1 Dec 2026)


#### Source: `ops/rewards/REWARD_ANALYSIS.md`

##### Reward functions: breakdown, conflicts and fixes (xTerra DHAV-Hy, 1 Dec 2026)

Tags: **[code]** read in the repo, **[eval]** organisers' numbers, **[calc]** computed here from the code's formulas,
**[hyp]** hypothesis to confirm with `ops_kit/bench` before acting on it.

###### 0. Bottom line

The fast policies are rewarded far more for speed than they are penalised for touching themselves or for coming
close to it. Above about 6.5 m/s, the quadratic speed bonus is worth 10 to 80 per step, while a self-contact
costs 1 and a 1 cm clearance violation costs 0.3. A fall is the only strong counterweight, because it ends the
episode. That is exactly the pattern in the organisers' 30 Nov report: self-contact and 1 to 3 cm near misses at
8 to 11 m/s without falling, then falls only where training never went (25° ramps, 10 kg with a shifted CoM at
8 to 9 m/s).

Five fixes resolve the conflicts. Apply all five in one round, so the next policy does not trade one failure for another:

1. Scale the self-contact penalty with the speed bonus, and add a calf–hip clearance barrier (no term guards that pair today).
2. Penalise overspeed at every command level, and train the command range up to the full stick you will use.
3. Use one speed target, `min(cmd, v_safe(payload, μ))`, in every speed term, not just the convex bonus.
4. Add 15–28° ramps with standstill and low-speed commands, and measure orientation and stance against the slope.
5. Let the hips steer in proportion to the yaw command, so turning at speed is possible.

###### 1. What the goal rewards (problem statement)

| part | weight | what wins it |
|---|---|---|
| Real test | 60 % | 100 m dash **from standing**, driver-steered, best of 2 attempts; **a fall during normal operation means no re-run**; COT, tracking, no self-collision, yaw at speed and 10 kg payload are measured during the run |
| Hidden sim eval | 25 % | "more rigorous" than the real test; the leaderboard shows falls, self-contact and max vx |
| Report + novelty | 15 % | |
| Pre-deployment sim safety gate | pass/fail | the robot does not run at all without it |

So the reward must buy **speed without self-contact or falls under payload, friction and push variation**. Raw top
speed alone does not score.

###### 2. Where things stand

| policy | falls | self-contact | max vx | 100 m |
|---|--:|--:|--:|---|
| `sf28` (submitted 29 Nov, organisers' eval 30 Nov) **[eval]** | 5 | 6 | 9.18 | — |
| `combined_v2` (current submission, 1 Dec leaderboard) **[eval]** | 2 | 1 | 7.02 | 19.8–22.8 s in the team's own sim tests **[code: MODEL_CARD]** |
| best on the board: IIT_8511 **[eval]** | 0 | 0 | 8.48 | — |

`combined_v2` routes between the mk9 base network (stable_mk7 lineage, below 3 m/s) and the sf28 multi-gear stack
with the sprint gear disabled (`HG_VMAX = 7.9`, below the 8.0 sprint up-shift) **[code]**. Its full stick tops out
near 7.3 m/s, so the 9.8 m/s sprint network is unused.

###### 3. The reward stacks, term by term

###### 3a. Fast stack: sf28 mid gear `sf_L23` (trot, up to 8.5 m/s) and sprint gear `H15b` **[code]**
Both gears start from the sprint environment (`train_sprint_p50._configure_sprint_env`, on top of the Launch task's
base terms). The mid gear adds the `train_smooth9.py` → `train_rt10.py` → `train_sf.py` layers and the overrides in
`args/sf_L23_sf_args.json`. Weights are per step, before mjlab's `dt` (which
scales every term equally).

| group | term | mid `sf_L23` | sprint `H15b` | shape |
|---|---|--:|--:|---|
| speed | `safe_com_vx_convex_bonus` | +2.5, v0 = 4.0 | +4.5, v0 = 5.5 | (min(v, cmd, v_safe) − v0)², capped at 6 m/s excess |
| | `directional_progress` | +6.0 | +6.0 | progress, capped at the command |
| | `sm9_mid_track` | +6.0 | — | exp(−((v − cmd)/0.6)²), only for 2 ≤ cmd ≤ 7.5 |
| | `track_lin_vel_x_lin` | +2.5 | +2.5 | 1 − \|cmd − v\|/8.5 |
| | `rt_overspeed` | −2.0 | — | (v − cmd − 0.15)², **only if cmd < 7.0** |
| gait | `wheel_prespin_target` / `stance_retract_vel` / `highstride_air_time` | +10 / +3.5 / +0.5 | +10 / +3.5 / +0.5 | |
| safety | `self_collisions` (Launch task) | **−1.0** | **−1.0** | count of self-contacts |
| | `sagittal_ipsilateral_clearance` | −12 | −12 | ((0.25 − d)/0.05)², **wheel FL–RL / FR–RR distance only** |
| | `low_z_floor` / `high_z_ceiling` | −150 / −30 (terrain-relative, `z_rel`) | −150 / −30 | base height band 0.41–0.485 m |
| posture | `flat_orientation` / `base_height` / `ang_vel_xy` | −3 / −3 / −0.2 | | world-level |
| | `hip_splay_guard_speed_cond` / `hip_velocity_penalty` | −30 / −0.22 | | hips held near 0 (0.06–0.12 rad) |
| launch | `launch_pitch` / `brake_pitch` | −8 / −4 | | |
| straightness | `sf_heading_drift` 3.0, `sf_yaw_ema` (stride-averaged yaw tracking), lane driver 50 % of episodes | | | |
| terrain mix | flat .25, grass .15, bumps5 .25, wave .10, **slope10 .10**, obstacles10 .15 | | | |
| randomisation | payload 5–12 kg in 50 % of episodes (CoM ±7 cm xy, −2…+14 cm z), μ 0.3–1.1, delay ≤ 20 ms, pushes 100–300 N | | | |

###### 3b. Base network: mk9 (`combined_v2/scripts/mk9`) **[code]**
`track_vx` 3.0 (Gaussian + linear tail, reference rate-limited by `ACS_DV = 1` m/s), `track_vy` 1.5, `track_wz` 2.0,
`heading_drift` −3, `lateral_drift` −1, `orientation` −10 (world-level), `base_height` −1, `pose` −1.5 (×4 when
standing), `stand_motion` −1 (creep / 0.01), smoothness and effort terms, FK clearance barriers −10 each
(`knee_clearance`, `same_side_clearance`, `left_right_clearance`), `lateral_slide` −4, termination −10.
Terrain: rough, field, bumps, **slopes 2–12°** (the comment says it was 25° before; the heightfield is capped at
3 m), flat, curbs. Payload 0–10 kg, CoM ±7 cm xy and 0–14 cm z; pushes 150–320 N, also at the hips.
Sprint stages switch on `progress` 4.0, `sprint_speed` 0.5, `ref_prior` 1.0 and `hip_excess` −20 (`cfg/sprint_h2.json`).

###### 4. Conflicts

###### C1. Speed bonus versus self-contact and clearance: the trade is always worth taking
**[calc]** Convex bonus per step at the commanded speed:

| v (m/s) | 6 | 7 | 8 | 9 | 9.8 |
|---|--:|--:|--:|--:|--:|
| mid `2.5(v−4)²` | 10 | 22.5 | 40 | 62.5 | 84 |
| sprint `4.5(v−5.5)²` | 1.1 | 10.1 | 28.1 | 55.1 | 83.2 |

The penalties stay flat: a self-contact step costs **1**; a clearance shortfall costs 0.48 at 1 cm, 1.92 at 2 cm and
4.32 at 3 cm; a 10° tilt costs 0.09. Bounded tracking terms together pay at most about 14.5.
**[eval]** That is the 30 Nov picture: a 145-step rear-right calf/hip touch at 20 N on flat vx +11 without a fall;
near misses of 1.3 cm at vx +8, 2.7 cm at +10 and 2.7 cm at 15°/+11.
**Fix.** Make the cost of contact grow with the speed bonus, so the trade never pays:
`self_contact_vs_bonus = found × (5 + bonus_w (v − v0)²)` (in `fixes.py`). For clearance, use a barrier that is
already large at 1 cm short (weight −40, scale 0.03). During sprint training, also **terminate** on a self-contact
force above 30 N: a termination costs every future bonus, which is the one price the policy respects today.

###### C2. No term guards the pair that actually touches (calf into hip)
**[code]** sf28 penalises only the sagittal **wheel-to-wheel** distance (FL–RL, FR–RR). mk9 guards wheel–wheel,
knee–ground and left–right wheel distances, because MJX has no self-contact. Nothing measures the calf link against
its own hip/thigh, which happens at deep knee flexion.
**[eval]** All three 25° falls had "calf into hip on all four legs, up to 101 N"; both payload flips had
self-contact at −1.2 mm and 0.7 mm clearance.
**Fix.** Add `calf_hip_barrier`: a squared barrier on the calf angle approaching its most-flexed limit
(−2.80 rad in the MJCF), with a 0.25 rad margin, weight −20, in both stacks. Keep it active at every speed and on
slopes. Use the bench's `sc_pairs` column to confirm which geom pair touches, then set the margin from the joint
angle at first contact (`cases/<name>/an/metrics.json`).

###### C3. Overspeed is free between 7 and 8.5 m/s, and the network never sees commands above 8.5
**[code]** `rt_overspeed` is gated `cmd < 7.0`; `sm9_mid_track` only covers 2 ≤ cmd ≤ 7.5; the mid gear is trained
to `xmax = 8.5`; the sprint gear only engages at cmd ≥ 8 with low roughness (`GearRough`).
**[eval]** cmd 8 peaked at 9.18 m/s (overshoot); cmd 9, 10, 11 gave 6.6–6.8 (collapse).
**[hyp]** The overshoot comes from the ungated band 7–8.5. The collapse comes from the gear switch refusing the
sprint (trot pitch rate trips the roughness gate) while the mid network receives commands above anything it was
trained on. Check with `om_flat_vx+8 … +11` traces: plot `vfwd_body` and `pitch_deg` around the up-shift.
**Fix.** Apply overspeed to all commands (slack 0.3 m/s), and widen the narrow tracker to the full command range.
**Clip the command inside the policy to its trained maximum**, so the organisers' vx 11 gives the trained-maximum
behaviour, not an extrapolation. `combined_v2` already does this (`HG_VMAX`); keep it in every future build.
The speed response must be **monotonic** in stick position, so the driver can choose the risk level
(see section 7). The bench flags any command whose mean speed falls below a lower command's.

###### C4. Payload and friction taper in one term, full speed demanded by the others
**[code]** Only `safe_com_vx_convex_bonus` caps its speed at `v_safe(μ, payload)` (10 kg → 6.8 m/s). The policy
does not observe payload or μ. `directional_progress`, `track_lin_vel_x_lin` and `sm9_mid_track` still pay for
reaching the full command under 10 kg on ice.
**[eval]** 10 kg with CoM (+5, +5, +10) cm: vx +8 and +9 flip over at 9–10 s; speeds are lower everywhere above 3 m/s.
**Fix.** One target for every speed term: `v_ref = min(cmd, v_safe)` (`track_lin_vel_x_safe` in `fixes.py`), so the
signal is consistent. The policy then learns to infer load from proprioception (its 6–10 frame history includes
calf torque effects) and to back off by itself. The same applies to the base-height floor: `low_z_floor` −150 at
0.41 m pushes a loaded robot to stand taller, which raises its CoM. Lower `z_min` by 3 cm when payload > 5 kg
(the reward may use privileged values).

###### C5. Slopes: never trained past 12°, and posture terms fight the slope
**[code]** mk9 slopes are 2–12° (a 3 m heightfield cap ends long steep runs); the sf28 mix has only `slope10`.
`orientation` (−10, mk9) and `flat_orientation` (−3, sf28) reward a **world-level** body, and the standing pose
prior is multiplied by 4. On a 25° ramp a level body needs leg-length differences the legs do not have, so they
fold to their limits: that is the calf–hip contact of C2.
**[calc]** The wheels are velocity-damping servos (kd 0.9 N·m·s/rad). Holding still on a slope needs a commanded
uphill wheel speed offset, because the servo only makes torque from a speed error:

| slope | empty: torque/wheel → offset | 10 kg |
|---|---|---|
| 15° | 1.25 N·m → 1.4 rad/s (0.12 m/s) | 1.80 N·m → 2.0 rad/s |
| 25° | 2.04 N·m → 2.3 rad/s (0.20 m/s) | 2.93 N·m → 3.3 rad/s |

A policy that never stood on a steep slope commands zero and creeps downhill (**[eval]** the 15° standstill slid back
at 0.56 m/s). It has to learn that offset from its velocity history, which needs exposure.
**[eval]** All 25° falls happened 2–3 s after the start; the organisers themselves call it "a start-up and holding
problem, not a climbing one".
**Fix.** Ramps of 15–28° on about 15 % of tiles, built from short 3–4 m runs so they stay under the heightfield cap,
with commands weighted to standstill and |vx| ≤ 2. Orientation and the standing pose are measured against a target
pitch of 0.6 × slope (`orientation_slope_relative`, using the privileged terrain normal from the wheel contact
points). `stand_motion` stays: it is what teaches the hold.

###### C6. Hips locked at speed versus yaw at speed
**[code]** `hip_splay_guard_speed_cond` (−30, ≤ 0.06–0.12 rad) and `hip_velocity_penalty` (−0.22, ×3 at low speed),
plus mk9 `hip_excess` (−20 above 0.15 rad) and `hip_abd`, hold the hips near zero. Yaw can then only come from
skid-steering four non-steered wheels. **[calc]** That needs about 200 N of differential wheel force against
roughly 40 N·m of scrub.
**[code: MODEL_CARD]** The base branch turns at 27–30 % of the commanded yaw at 1–2 m/s and 10–18 % at 3 m/s.
The problem statement scores yaw at high speed ("controllability").
**Fix.** Scale the hip limits with the yaw command: `q_max = q_max0 + 0.15·|wz_cmd|`, and the same for the hip
velocity penalty. Sample yaw commands at speed in about 30 % of fast episodes, within the existing lateral-
acceleration cap of 4 m/s². Measure with `ps_yaw_*` (delivered wz / commanded).

###### C7. Not a reward, but a real-test risk: the payload latch gates the sprint
**[code: MODEL_CARD]** `combined_v2` keeps the robot on the base branch (≤ 2.8 m/s) once its standstill payload
estimate exceeds `PL_MAX = 3.0`, and this estimate "can rise above 3.0" on an empty robot. The estimate comes from
calf PD tracking error, tuned in simulation. Real motors have friction and backlash the simulation does not, so the
estimate can trip on hardware. The result would be a 100 m at walking pace in the 60 % test.
**Fix.** Remove the gate from the final build, and make the fast branch payload-robust in training instead (C4).
Until then, verify the estimate on the real robot during the practice slot: stand 3 s, then command 4 m/s.

###### 5. Resolved configuration (what to change)

| stack | term | now | change to | conflict |
|---|---|---|---|---|
| sf28 mid + sprint | `self_collisions` | −1.0 (count) | `self_contact_vs_bonus` −1.0 (already scaled; = 5 + bonus) + terminate > 30 N in sprint stages | C1 |
| | `sagittal_ipsilateral_clearance` | −12, scale 0.05 | −40, scale 0.03, d_safe 0.26 | C1 |
| | new `calf_hip_barrier` | — | −20, margin 0.25 rad | C2 |
| | `rt_overspeed` | cmd < 7.0 | all commands, slack 0.3 | C3 |
| | `sm9_mid_track` | 2 ≤ cmd ≤ 7.5 | 2 ≤ cmd ≤ xmax | C3 |
| | speed target | `v_safe` in convex bonus only | `v_ref = min(cmd, v_safe)` in all 4 speed terms | C4 |
| | `low_z_floor` | 0.41 m | 0.38 m when payload > 5 kg | C4 |
| | terrain | slope10 .10 | slope10 .08 + ramp15–28 .12 (short runs), standstill-weighted commands on ramps | C5 |
| | `flat_orientation` | world-level | `orientation_slope_relative` (keep 0.6) | C5 |
| | hip limits | fixed | + 0.15·\|wz_cmd\| | C6 |
| mk9 base | `orientation`, `pose` standing ×4 | world-level / stance | slope-relative target; standing pose pitched by 0.6 × slope | C5 |
| | terrain | slopes 2–12° | 2–28°, run 3–4 m above 15° | C5 |
| | clearance barriers | wheel/knee only | + `calf_hip_barrier` −20 | C2 |
| router | payload latch `PL_MAX` | gates sprint | remove once C4 is trained in | C7 |

Code for the new terms: `ops_kit/rewards/fixes.py` (mjlab-style `env -> Tensor` functions).

###### 6. Fastest route to a robust 100 m (about 4 days)

1. **Day 0 (no GPU):** run `ops_kit/bench/test_recent.sh` (organiser mirror + problem-statement cases) on
   `combined_v2`, `sf28_nov30`, `C_full_s2` and `mk7_v1`. This fixes the baseline numbers, confirms or rejects the
   [hyp] items, and gives `sc_pairs` for C2.
2. **Day 1 (fine-tune, warm start):** mid gear `sf_L23` with C1–C5 applied, 600 iterations, 3 seeds.
   Gate: 0 falls and 0 self-contact on `organiser`; `om_flat_vx+8` delivered ≥ 0.95 without overshoot above 0.5 m/s.
3. **Day 2:** sprint gear `H15b` with C1 (scaled self-contact + termination), C2, C3 and C4, warm start, 3 seeds.
   Gate: `dash_full`, `dash_full_pay10`, `dash_full_mu0.5`: 0 falls, 0 self-contact, t100 ≤ 14.5 s.
4. **Day 3:** base mk9 with C5 (ramps to 28°) and C2. Gate: `om_ramp25_vx+0/+6/-1` and `rw_ramp15_*` with no fall.
5. **Day 3–4:** rebuild the router (keep the command clip at the trained maximum, drop `PL_MAX`), then run the full
   suite in MuJoCo and Isaac (`run_play.sh suite` + `summarize_isaac.py --mujoco`), and check latency on the Pi.
   Ship only if every gate holds in both engines.

The C1 and C3 changes cost nothing in speed on clean ground: they remove behaviours (contact, overshoot) that the
scoring already punishes.

###### 7. Real-test driving (best of two attempts, no re-run after a fall)
Attempt 1: about 70 % stick to bank a clean time. Attempt 2: full stick. This only works if the speed curve is
monotonic (C3) and the policy has no hidden latches (C7). The bench's `dash_vx6` and `dash_full` give both expected
times. Stand still 2–3 s before the first input: the fast branch calibrates its IMU while still.


---

### Appendix D. Max-speed proof


#### Source: `MAX_SPEED_PROOF.md`

##### DHAV1W: maximum forward speed from hardware limits (proof)

**Scope.** This document derives what the DHAV1W wheeled-legged quadruped's actuator hardware allows for forward speed on rigid ground. Every number carries one of three tags:

- **[from file:line]** or **[official 21 Nov]**: copied from a repository file, or from the organisers' 21 Nov actuator data.
- **[computed]**: produced by a deterministic script in `/workspace/max_speed/`, from tagged inputs only.
- **[measured]**: read from the model with MuJoCo used as a calculator (forward kinematics, mass matrix, inverse dynamics). No time-stepping simulation is used anywhere.

Three real-world quantities are not in any source, so they stay symbolic and are never guessed:

- the ground friction coefficient $\mu$;
- the battery power $P_{bat}$;
- the actuator braking curve (stated as an assumption).

---

###### 0. Result

| # | Statement | Value | Status |
|---|---|---|---|
| T1 | Wheel-only (no stepping) motion, any controller | $\bar v < R\,\omega^\star_w = 3.440$ m/s (no-load intercept: $3.870$) | **proved**; the supremum is approached by steady rolling |
| T2 | Any gait, any controller, level trunk, some wheel always in contact | $\bar v \le U = 16.40$ m/s (URDF knee range: $17.33$) | **proved**. Hard ceiling, not attained. |
| T2′ | Same, with flight fraction $\varphi_f$ and pitch activity $\nu_\theta$ | $\bar v \le U + 4.943\,\varphi_f + 0.557\,\nu_\theta$ | **proved** |
| T3 | Reduced sagittal model, necessary conditions, official curve, generous braking | $\le 13.22$ m/s | numerical grid supremum, conditional on class G |
| T4 | Constructed gait in the reduced model, official curve, conservative braking | $\ge$ **8.617 m/s** | constructive, conditional on class G′ |

**Real-world answer.**

$$v^\star_{\rm hw}\;=\;U\;=\;R\,\omega_{w}^{lim}+\max_{q}\big[h(q)\,\omega_{t}^{lim}+h_k(q)\,\omega_{k}^{lim}\big]\;=\;16.40\ \text{m/s},$$

where $\omega^{lim}=\min(\text{constants limit},\ \text{curve no-load}) = (19.03,\ 9.52,\ 45)$ rad/s.

- **What it covers:** this is the proven hardware ceiling for every gait and controller that keeps the trunk level and a wheel on the ground. It is independent of $\mu$, $P_{bat}$ and the braking curve.
- **Binding constraint:** the joint **operating speed limits** multiplied by their lever arms (joint height above the contact point). Wheel-only rolling is pinned by the wheel torque-speed line at 3.44 m/s.
- **Where the truth lies in the reduced model:** the realistic top speed sits between the constructed **8.617 m/s** and the necessary-condition **13.22 m/s**.
- **Binding constraints at the constructed optimum:**
  - thigh speed and torque under stance load (thigh at 16.68 rad/s ≈ 88% of the 19.03 rad/s limit);
  - the swing-return time, set by leg inertia and torque.

**Margin versus 9 m/s.**

- **Hardware ceiling:** $16.40/9 = 1.82\times$, so 9 m/s is **not excluded**.
- **Wheel-only:** $3.44/9=0.38\times$, so 9 m/s is **impossible without stepping**.
- **Reduced model:** 9 m/s lies inside $[$8.617$,\ 13.22]$, 0.38 m/s (4.4%) above the best explicitly feasible gait.

**Sanity anchor.** Another team posted an 8 m/s run on the official simulator on 13 Nov. It is consistent with every proven bound here: all upper bounds are above 8 m/s, and T4 itself is above 8 with the official curve. The anchor is analysed in §9.1.

*[figure omitted: fig_ladder.png — see box /workspace/max_speed/]*

*[figure omitted: fig_T2.png — see box /workspace/max_speed/]*

*[figure omitted: fig_dash.png — see box /workspace/max_speed/]*

---

###### 1. Data

###### 1.1 Official actuator data (primary input, organisers 21 Nov, #xterra_mp1)

- **Hip and thigh motoring curve,** no-load measurement, motoring side only, with no braking data:
$$\tau_h(\omega)=\min\big(38.71,\ 53.34-0.9759\,\omega-0.04997\,\omega^2\big)\ \text{N·m},\qquad 0\le\omega\le24.3\ \text{rad/s}.$$
- **Knee:** double the torque and half the speed, $\tau_k(\omega)=2\tau_h(2\omega)$ for $0\le\omega\le12.15$.
- **Official speed limits:**
  - hip and thigh: 19.03 rad/s;
  - knee: 9.52 rad/s;
  - wheels: 45 rad/s.
  - The organisers confirmed the URDF tags were wrong and that the constants file is authoritative.
- **Derating:** a joint that hits its limit on hardware is derated.

Values derived from the curve [computed]:

| Quantity | Value |
|---|---|
| Curve at its no-load end, $\tau_h(24.3)$ | $0.12$ N·m (consistency check) |
| Plateau (38.71 N·m) holds up to | 9.94 rad/s hip / 4.97 rad/s knee |
| Torque at the operating limit, $\tau_h(19.03)$ | **16.67 N·m** |
| Torque at the operating limit, $\tau_k(9.52)$ | **33.29 N·m** |
| Peak mechanical power, $\max_\omega\tau_h\omega$ | 419.3 W at 13.44 rad/s (knee: the same 419.3 W at 6.72 rad/s) |
| Robot actuator power envelope, $4\times(2\cdot419.3+419.3+157.5)$ | **5661.6 W** |

**Operating limit used.** $\omega^{lim}=\min(\text{constants},\text{curve no-load})$:

- hip/thigh: $\min(19.03, 24.3)=19.03$;
- knee: $\min(9.52,12.15)=9.52$;
- wheel: 45 (the wheel curve is not in the new data, so the constants are kept).

The legacy simulator model was a straight line from 40 N·m at stall to 0 at 19.0315 rad/s. It is retained in §7 only for comparison.

###### 1.2 File data

Files:

- `C` = `xTerra/dark/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`
- `X` = `.../dhav1w/xmls/dhav1w.xml`
- `U` = `.../dhav1w/urdf/dhav1w_rl.urdf`
- `RM` = `xTerra/dark/README.md`
- `D` = `mjlab/actuator/dc_actuator.py`

| Symbol | Meaning | Value | Source |
|---|---|---|---|
| $\omega_{t}^{lim}$ | hip/thigh speed limit | 19.0315 (official: 19.03) rad/s | C:30, C:71 |
| $\omega_{k}^{lim}$ | knee speed limit | 9.51575 (official: 9.52) rad/s | C:35 |
| $\tau_{w,s}$ | wheel stall torque | 14 N·m | C:41, X:47-48 |
| $\omega_{w0}$ | wheel no-load speed | 45 rad/s | C:49 |
| $\omega_{w,\max}$ | wheel speed actually reached | 40 rad/s | C:47-50, RM:207-214 |
| $f_j$ | joint friction loss (all joints) | 0.2 N·m | X:35,39,43,47; C:51 |
| $b_t=b_k$ | leg joint damping | 0.1 N·m·s | X:39,43 |
| $b_w$ | wheel damping | 0.03388889 N·m·s | X:47; C:60-63 |
| $I_a$ | leg / wheel armature | 0.013841 / 0.01 kg·m² | C:37-38 |
| $I_w$ | wheel spin inertia | 0.00220646 kg·m² | X:126 |
| $R$ | wheel radius | 0.086 m | X:129, C:191 |
| $L_1$ | hip-to-knee length | 0.25 m | X:117 |
| $L_2$ | knee-to-wheel-centre length | 0.22088353 m | X:125 |
| $q_k$ | knee range (XML / URDF) | $[-2.80,-0.86]$ / $[-2.8,-0.212]$ rad | X:43 / U:473 |
| $q_t$ | thigh range | $[-1.7169,2.5758]$ rad | X:39 |
| $M$ | total mass (XML / URDF) | 22.91382 / 20.74621 kg | [measured] |
| $\mu_{sim}$ | wheel friction in mjlab / raw XML | 0.6 / 0.8 | C:147 / X:129 |

**Superseded or conflicting values (recorded, not used):**

- URDF velocity tags of 6.8 rad/s (legs) and 73 rad/s (wheel), U:459-480. The organisers say they are wrong.
- An earlier note said "wheel 40 N·m". The files say 14 N·m.

---

###### 2. Definitions

**D1 (frame and motion).**

- World frame: $x$ points forward and $z$ points up. Ground is $z=0$ unless stated otherwise (§9, L16).
- The trunk has position $x_b(t)$ and pitch $\theta(t)$.
- Each leg $i$ has joints abduction $q_{a}$ (axis $\parallel x$), thigh $q_t$, knee $q_k$ and wheel $q_w$. The last three have axes $\parallel y$.

**D2 (average speed).** $\bar v=\limsup_{\tau\to\infty}(x_G(\tau)-x_G(0))/\tau$, where $x_G$ is the centre of mass (CoM). The leg geometry is bounded, so $|x_b-x_G|$ is bounded, and $\bar v$ also equals the long-run average base speed.

**D3 (contact and slip).** The slip $s_i$ is the $x$-velocity of wheel $i$'s rim material point at the contact. *No skid* means $s_i\le0$.

**D4 (absolute wheel spin).** $\Omega_i=\dot\theta+\dot q_{t,i}+\dot q_{k,i}+\dot q_{w,i}$ (planar).

**D5 (lever heights).** $h$ is the height of the thigh axis above the contact point, and $h_k$ is the height of the knee axis above it. With $\alpha=q_t$ and $\beta=q_t+q_k$:

$$h=R+L_1\cos\alpha+L_2\cos\beta,\qquad h_k=R+L_2\cos\beta.$$

These agree with MuJoCo's forward kinematics to machine precision [measured] (`check_fk.py`).

**D6 (admissible torque set).** For a leg joint at speed $\dot q$ with $|\dot q|\le\omega^{lim}$:

- **Motoring**, where $\tau$ has the sign of $\dot q$: $|\tau|\le\tau_{h/k}(|\dot q|)$.
- **Braking**, where $\tau\dot q<0$: $|\tau|\le\tau^{br}(|\dot q|)$, which is unknown; see A7.

---

###### 3. Assumptions (each justified)

- **A1 (ground).** Rigid, level ground.
  - *Justification:* the sprint is run on a field. Uneven rigid ground is handled in §9 (L16) and does not change T2.
- **A2 (contacts).** Only wheel rims touch the ground. A trunk contact is a fall.
  - Remark 4.2 extends Lemma 4.1 to contact at any point of a leg.
- **A3 (operating speed limit).** $|\dot q_j|\le\omega_j^{lim}$ for all leg and wheel joints, with $\omega^{lim}=\min(\text{constants},\text{curve no-load})=(19.03,9.52,45)$ rad/s.
  - *Justification:* the organisers' constants are authoritative, and a joint that hits its limit on hardware is derated. So the limit is enforced in hardware and is not a soft target.
  - For the wheel, Lemma 4.5 adds that a joint above its no-load speed can only absorb power.
- **A4 (level trunk).** $\dot\theta=0$ (no roll or yaw rate either) while a wheel is in contact.
  - *Justification:* the 70° safety trip, and an attitude-regulated sprint. A4 is relaxed quantitatively in T2′.
- **A5 (no forward skid).** $s_i\le0$ for wheels in contact.
  - *Justification:* a forward-sliding rim receives Coulomb friction $-\mu_kN\hat x$, which only brakes. Rearward slip is allowed.
- **A6 (sagittal motion, used only in T1).** A straight sprint.
- **A7 (braking side, unknown).** No braking data was published, so two bracketing versions are used:
  - **A7-ub,** for upper bounds: $\tau^{br}\le$ the peak plateau (38.71 N·m hip/thigh, 77.42 N·m knee) at every speed up to the limit, with no joint losses. This is generous: BLDC drives brake at least as hard as they motor, and most designs no harder than the current limit.
  - **A7-lb,** for constructions: $\tau^{br}(\omega)\le\tau_{h/k}(\omega)$ (a mirrored motoring curve), with the XML friction loss and damping kept. This is conservative.
  - T1 and T2 use neither: they depend only on speed limits.

The reduced-model results T3/T4 also use the class assumptions G1–G6 (§7). T1, T2 and T2′ do not.

---

###### 4. Lemmas

###### Lemma 4.1 (exact no-skid velocity identity)

**Statement.** Assume A1, A2 and planar motion, with wheel $i$ in contact. Then

$$\dot x_{H,i}=s_i+R\,\dot q_{w,i}+h_i(\dot\theta+\dot q_{t,i})+h_{k,i}\,\dot q_{k,i}.$$

**Proof.**

1. A body spinning at rate $\omega$ about $y$ adds $\omega\,\Delta z$ to the $x$-velocity of a point $\Delta z$ above a reference point, because $\hat y\times(d_x\hat x+d_z\hat z)=d_z\hat x-d_x\hat z$.
2. **Wheel:** $\dot x_W=s_i+R\Omega_i$.
3. **Calf:** $\dot x_K=\dot x_W+(h_k-R)(\dot\theta+\dot q_t+\dot q_k)$.
4. **Thigh:** $\dot x_H=\dot x_K+(h-h_k)(\dot\theta+\dot q_t)$.
5. Substitute D4 and collect terms: the coefficients are $R$ for $\dot q_w$, $h_k$ for $\dot q_k$, and $h$ for $(\dot\theta+\dot q_t)$. $\square$

###### Remark 4.2 (other contact points; 3D; uneven ground)

- **General form.** For any rigid contact point $C$ and joints with axes $\parallel y$, $\dot x_H=s+\sum_j(z_j-z_C)\dot q_j$ exactly, independent of the ground's shape. On a tilted contact normal at angle $\gamma$, the wheel centre sits $R\cos\gamma\le R$ above $C$, so every lever arm is no larger than its level-ground maximum.
- **Contact on the knee shell or calf.** This drops terms from the sum, so the lever arms only shrink.
- **Abduction.** Its axis is $\parallel x$, so it contributes $0$ to $\dot x$, and in-leg-plane heights are no larger than planar ones.

###### Lemma 4.3 (horizontal force only through wheel torque)

**Statement.**

$$F_{x,i}R=\tau_{w,i}-f_w\,\mathrm{sgn}\,\dot q_{w,i}-b_w\dot q_{w,i}-I_w\dot\Omega_i-\tau_{rr,i},\qquad \tau_{rr,i}\ge0.$$

**Proof.** Euler's equation about the axle (X:47). $\square$

*Consequence.* Legs cannot push horizontally at a wheel contact. They enter speed only kinematically, through Lemma 4.1.

###### Lemma 4.4 (wheel steady-state ceiling)

**Statement.** Let $\phi(\omega)=\tau_{w,s}(1-\omega/\omega_{w0})-f_w-b_w\omega$. Its root is

$$\omega^\star_w=\frac{14-0.2}{14/45+0.03388889}=40.000\ \text{rad/s}\ \text{[computed]},$$

which equals C:50 by construction (C:53-63).

###### Lemma 4.5 (above no-load speed means braking only)

**Statement.** If the motoring torque available at speed $\omega$ is $\le0$ (beyond the no-load point), then every admissible $\tau$ satisfies $\tau\dot q\le0$.

**Proof.** Immediate from D6. $\square$

###### Lemma 4.6 (CoM-offset rate)

**Statement.** With a non-rotating trunk and A3, $|\dot x_G-\dot x_b|\le\dot\delta_{\max}=2.472$ m/s (0.618 m/s per leg) [measured, `com_rate.py`].

**Proof.** The quantity is linear in $\dot q$, so its maximum over the speed box is $\sum_j|J^G_{x,j}(q)|\,\omega_j^{lim}$. This was maximised over a $7\times31\times31$ joint grid. $\square$

---

###### 5. Theorems

###### Theorem 1 (wheel-only motion: $\bar v<3.440$ m/s)

**Statement.** Assume A1, A2, A5 and A6. Suppose all wheels stay in contact, the wheels never reverse, and legs and trunk move arbitrarily. Then

$$\bar v\le R\min_i\bar\omega_i\le R\,\omega^\star_w(c_{rr})\le 3.440\ \text{m/s},\qquad \omega^\star_w(c_{rr})=\frac{\tau_{w,s}-f_w-Rc_{rr}Mg/4}{\tau_{w,s}/\omega_{w0}+b_w}.$$

**Proof.**

1. **Speed through one wheel.** $\dot x_{W,i}=s_i+R(\dot q_{w,i}+\dot\beta_i)$. The calf angle $\beta_i$ is bounded, so $\overline{\dot\beta_i}=0$. A5 gives $s_i\le0$. Hence $\bar v\le R\bar\omega_i$ for every $i$.
2. **Momentum balance.** Average Lemma 4.3, sum over wheels, and add drag $D\ge0$:
$$\tfrac{MR\Delta\dot x_G}{\tau}+\sum_i\tfrac{I_w\Delta\Omega_i}{\tau}=\sum_i\overline{\tau_{w,i}-f_w-b_w\dot q_{w,i}-\tau_{rr,i}}-R\bar D.$$
   The left side tends to $0$ because the speeds are bounded.
3. **Bound each wheel.** $\tau_{w,i}\le\tau_{w,s}(1-\dot q_{w,i}/\omega_{w0})$ is affine, so each averaged term is at most $\phi(\bar\omega_i)$.
4. **Resistance.** $\sum\bar\tau_{rr,i}\ge Rc_{rr}Mg$.
5. **Conclusion.** Steps 2–4 give $\sum_i\phi(\bar\omega_i)\ge Rc_{rr}Mg$, so some wheel has $\phi(\bar\omega_i)\ge Rc_{rr}Mg/4$. $\phi$ is strictly decreasing, so $\bar\omega_i\le\omega^\star_w(c_{rr})$. $\square$

**Remarks.**

- $\partial(R\omega_w^\star)/\partial c_{rr}=-1.205$ m/s per unit $c_{rr}$ [computed]. $c_{rr}$ stays symbolic.
- **Tight:** steady rolling approaches 3.440 m/s and needs $F_x=0$, so it works for any $\mu$.
- Using only the wheel's no-load point (no loss model) gives 3.870 m/s.

###### Theorem 2 (hardware ceiling for any gait: $\bar v\le U$)

**Statement.** Assume A1–A5 and no flight. Then

$$\bar v\le U=R\,\omega_w^{lim}+\max_{q}\big[h\,\omega_t^{lim}+h_k\,\omega_k^{lim}\big]=R\,\omega_w^{lim}+R(\omega_t^{lim}+\omega_k^{lim})+\max_{q_k}\sqrt{A^2+B^2+2AB\cos q_k},$$

with $A=\omega_t^{lim}L_1$ and $B=(\omega_t^{lim}+\omega_k^{lim})L_2$.

**Values** [computed, `model.py`]:

- official limits (19.03, 9.52, 45) with the XML knee range: $U=3.870+12.533=$ **16.403 m/s**, reached at $q_k=-0.86$, $\alpha=0.494$;
- URDF knee range: **17.328 m/s**.

**Proof.**

1. A4 makes $\dot x_b=\dot x_{H,i}$ for any contacting leg $i$.
2. Lemma 4.1 with $s_i\le0$ and $h,h_k\ge0$ (joint axes lie above the contact, Remark 4.2) gives $\dot x_b\le R|\dot q_w|+h|\dot q_t|+h_k|\dot q_k|$.
3. A3 bounds this by $U$.
4. **Closed form:** $\max_\alpha[A\cos\alpha+B\cos(\alpha+q_k)]=\sqrt{A^2+B^2+2AB\cos q_k}$.
5. Average over time. $\square$

**Remark 5.1 (why $U$ is not attained).**

- With the official curve, a joint at its limit still delivers 16.67 N·m (thigh) or 33.29 N·m (knee). The legacy straight-line model gave 0 there. So the old argument "zero torque at the limit" no longer applies.
- $U$ remains a strict supremum for kinematic reasons. Equality at time $t$ needs the stance leg exactly at the maximising configuration $q^\ast$ *and* both leg joints at full speed. Full speed moves $q$ away from $q^\ast$ at about 19 rad/s, so equality holds only on a set of measure zero. Moreover, every leg must also swing back (§7).

**Sensitivity.** If the derating did not exist and the curve's no-load point were reachable (24.3/12.15 rad/s), $U$ would be 19.87 m/s (XML knee) or 21.05 m/s (URDF knee) [computed]. A3 is the only input the 16.40 m/s figure depends on.

###### Theorem 2′ (flight phases and trunk pitch)

**Statement.** Assume A1–A3 and A5, with A4 in flight. Let $\varphi_f$ be the flight time fraction and $\nu_\theta=\limsup\frac1\tau\int_{contact}|\dot\theta|$. Then

$$\bar v\le U+2\dot\delta_{\max}\varphi_f+h_{\max}\nu_\theta=U+4.943\,\varphi_f+0.557\,\nu_\theta.$$

**Proof.**

1. **Contact:** Lemma 4.1 keeps $h\dot\theta\le h_{\max}|\dot\theta|$, with $h_{\max}=R+L_1+L_2=0.557$ m.
2. **Flight:** the CoM's horizontal velocity is frozen at its liftoff value $V_f=\dot x_b(t_{lo})+\dot\delta(t_{lo})\le U+\dot\delta_{\max}$. So $\dot x_b=V_f-\dot\delta\le U+2\dot\delta_{\max}$.
3. Integrate over contact and flight times. $\square$

*Evaluation.*

- 10% flight adds at most 0.49 m/s.
- A 3° pitch oscillation at 3 Hz gives $\nu_\theta=0.63$ rad/s and adds at most 0.35 m/s.

###### Remark 5.4 (traction)

- T2 holds for every $\mu>0$.
- Friction limits only the change of momentum: $\bar a\le\mu g$ over long horizons.
- **Sprint from standing.** With $v(t)\le\min(v^\star,\mu gt)$:
$$t_{100}\ge\frac{100}{v^\star}+\frac{v^\star}{2\mu g}.$$
  With $v^\star=U$, this gives 7.49 s at $\mu=0.6$ (C:147) and 7.14 s at $\mu=0.8$ (X:129).
- The wheel torque cap $4(\tau_{w,s}-f_w)/(RM)=28.0$ m/s² binds instead only if $\mu>2.86$.
- The constructed gaits need only $\mu\ge$ 0.115.

---

###### 6. Power and drag

- **6.1 Actuator envelope.**
  - Official curve: 419.3 W per hip/thigh/knee joint and 157.5 W per wheel, so the robot total is $\le$ **5661.6 W** [computed].
  - The legacy straight-line model gave 2913.6 W.
- **6.2 Drag.** $D=\tfrac12\rho C_dAv^2$ with $\rho=1.225$ kg/m³ (ISA sea level).
  - Frontal bounding box $\le0.591$ m² [measured]. With $C_d\le2$, $C_dA\le1.18$ m².
  - At 9 m/s: $D\le58.6$ N and $Dv\le527$ W.
  - Drag never raises a kinematic bound, and T1 drops it with the correct sign.
- **6.3 Battery.**
  - The constructed T4 gait needs $\overline{\sum[\tau\dot q]^+}=$ 797.2 W of mechanical power [computed, `power.py`]: 137.1 W per leg plus 62.2 W per wheel.
  - So it needs $P_{bat}\ge$ 797.2 W$/\eta$, plus drag power.
  - $P_{bat}$ is not published, so this is conditional. A battery able to deliver 5661.6 W$/\eta$ can never bind.

---

###### 7. Reduced sagittal model and necessary conditions (Theorem 3)

**Class G.**

- **G1.** Planar motion. Level trunk at constant $v$, hip height $Z$ constant in stance.
- **G2.** The stance wheel turns at 40 rad/s (Lemma 4.4, so $F_x\approx0$).
- **G3.** Quasi-static stance leg, $\tau=J^\top F$. Thigh lever $X$, knee lever $X-x_k$.
- **G4.** Swing time per joint is at least the exact minimum time of a double integrator with $|\ddot q|\le a$ and $|\dot q|\le\omega^{lim}$. Here $a=\max|M_{leg}^{-1}|(\tau_{\max}+|c|)$ over a configuration grid, with $\tau_{\max}=38.71/77.42$ (official). This bounds the acceleration from above.
- **G5.** Four identical legs with equal duty. The impulse per leg is exactly $MgT/4$.
- **G6.** Straight-line stance from $X_a$ to $X_b$ at height $Z$, with matched velocities.

**Theorem 3.** In class G, a steady gait at speed $v$ requires:

1. at every stance sample, the load interval allowed by the thigh and knee torque sets is non-empty;
2. $\int F_{lo}\le MgT/4\le\int F_{hi}$;
3. $T_{sw}$ at least the G4 bound.

*Proof.* Each condition is necessary under G1–G6. $\square$

The grid supremum over 6647 geometries ($Z\in[0.12,0.44]$, $X_a\in[-0.20,0.35]$, $X_b<X_a$) [computed, `search.py`, `presets*.log`]:

| Case | Official curve, A7-ub | Legacy straight line (sim) |
|---|---|---|
| XML knee, 22.91 kg | **13.223** ($Z=0.40$, 21.8 Hz micro-steps) | 12.587 |
| URDF knee, 20.75 kg | 13.450 | 12.948 |
| XML knee, +10 kg payload | 12.689 | 11.768 |

**Status.** This is a grid supremum of necessary conditions inside a model class, not a full-robot theorem.

- It is loose because the G4 coupling bound $|M^{-1}|$ is about 3× the true thigh acceleration capability.
- It produces a 4.5 ms-stance, 22 Hz "buzz" gait that a 50 Hz policy cannot command.

---

###### 8. Constructive lower bound in the reduced model (Theorem 4)

**Class G′.** G1, G2, G5 and G6 hold, plus the following.

- **Stance.** Exact leg inverse dynamics with `mj_inverse` (inertia, Coriolis, gravity, armature, damping), base level at constant velocity.
- **Swing.** A joint-space cubic Hermite curve matching stance endpoints, plus 3 shape modes per joint, tuned with Nelder-Mead.
- **Clearance.** At least $c\sin^2(\pi s)$ with $c=0.02$ m.
- **Torque check.** At every sample, the motor torque including friction loss lies inside the **official** motoring curve when motoring and the **mirrored** curve when braking (A7-lb). Speeds stay within 19.03/9.52 rad/s and joint ranges are respected.
- **Load profile.** $F=F_{lo}+\lambda(F_{hi}-F_{lo})$, delivering exactly $MgT/4$.

**Theorem 4.** The following gait is feasible in class G′ at **$v=$ 8.617 m/s** (22.91 kg, XML ranges) [computed, `attain2.py`, `search_opt_off*.py`]:

| Quantity | Value |
|---|---|
| Stance hip height $Z$ | 0.28 m |
| Stance foot range, relative to hip ($X_a\to X_b$) | +0.075 → −0.100 m |
| Stance time $T_{st}$ | 44.2 ms |
| Swing time $T_{sw}$ | 240 ms |
| Stride frequency | 3.52 Hz |
| Duty | 0.156 |
| Peak wheel load | 427 N |
| Peak thigh speed, stance / swing | 16.68 / 17.21 rad/s (limit 19.03) |
| Peak knee speed, stance / swing | 7.02 / 9.513 rad/s (limit 9.52) |
| Peak joint power | 384 W (envelope 419.3 W) |
| Vertical impulse per leg, needed / available | 15.98 / 17.67 N·s |
| Maximum constraint violation (re-check) | **0** |
| $\mu_{req}$ | 0.115 |

All values [computed, `t4_best_off.json`, `t4_power_off.json`]. The re-check used 160 stance samples and 2001 swing samples with analytic swing derivatives (`verify_t4.py`).

- The friction need is $\mu_{req}=$ 0.115, below both file values (0.6 and 0.8).
- Under the legacy straight-line motor model, the same construction reaches only **7.633 m/s** (best of 99 geometries, found with a coarser 50-sample finite-difference check, so indicative only; a task-space cubic swing gave 7.120 m/s).
- The official curve adds about 1 m/s because the thigh keeps 16.7–27.5 N·m at 15–19 rad/s, where the straight line had 0–8.5 N·m.

*Proof.* By construction. The gait was found with 150-sample analytic swing checks, then re-verified densely (160 stance samples, 2001 swing samples). Maximum violation: 0. $\square$

**Caveats (honest).**

- **(i) Sampling.** Constraints are checked at dense samples, not interval-certified.
  - The swing derivatives are analytic.
  - Stance accelerations use finite differences over 40–160 samples.
  - The knee margin is thin (9.513 vs 9.52 rad/s).
  - An earlier coarse-sampled candidate at 8.578 m/s failed the dense re-check (knee 9.553 rad/s). That is why the analytic re-optimisation was added.
- **(ii) 3D moment balance.** G′ is sagittal. With duty about 0.14, a 4-beat sequence is mostly single support, which cannot balance trunk pitch and roll. A diagonal trot cancels roll but leaves a pitch oscillation of a few degrees. That needs a full 3D dynamics check, which the brief excludes.
- **Conclusion.** T4 is an existence result *inside the reduced model*. The only fully proven real-world attainable value is T1's 3.44 m/s. The 13 Nov 8 m/s simulator run is independent empirical evidence that the 8–8.6 m/s range is reachable by a 3D controller, though in the simulator.

*[figure omitted: fig_reduced.png — see box /workspace/max_speed/]*

*[figure omitted: fig_curve.png — see box /workspace/max_speed/]*

---

###### 9. Adversarial hardening

###### 9.1 The 8 m/s simulator run (sanity anchor)

- **No proven bound conflicts with it:**
  - $8<U=16.40$;
  - $8<$ T3 $=13.22$ (and 12.59 under the simulator's own straight-line motor model);
  - T4 with the official curve is 8.617 $\ge8$.
- **It is not a contradiction that the straight-line T4 is 7.63 < 8:**
  - T4 is a *lower* bound inside a restricted class: sagittal, constant hip height, 4-beat equal duty, a fixed swing family, 2 cm clearance, and no use of pitch or flight.
  - A simulator policy may use pitch and flight terms (T2′) and the simulator's braking model.
- **Does the simulator break a real limit?** mjlab clips leg speed at $2\omega_0$ for braking (D:44-45), while the hardware derates at 19.03/9.52 rad/s. A simulator run that over-speeds legs while braking would exceed A3. That cannot be checked from a leaderboard number.
- **The simulator is also *more* restrictive at high speed:** its straight line gives the thigh 0–8.5 N·m at 15–19 rad/s, against the official 16.7–27.5 N·m. On balance the simulator is likely conservative at top speed, so real hardware should be able to match or exceed simulator gait speeds, given equal $\mu$ and stability.

###### 9.2 Loophole table

| # | Loophole | Closure |
|---|---|---|
| L1 | Flight phases | T2′: the extra speed is at most $4.943\,\varphi_f$ m/s. |
| L2 | Knee / leg propulsion | Lemma 4.3: no horizontal force without wheel torque. Leg motion is purely kinematic and already in $U$. |
| L3 | Wheel slip | Rearward slip lowers $\dot x_H$. Forward skid only brakes (A5). |
| L4 | Launch momentum / flywheel | Gives force, not speed. Contact kinematics still bound $\dot x_b$, and $I_w\Delta\Omega/\tau\to0$. |
| L5 | Downhill | Gravity gives thrust but no joint speed, so T2 holds (Remark 4.2). T1 rises to the root of $\sum\phi=-RMg\sin\gamma$. |
| L6 | Overspeed above the limit | Excluded by A3 (hardware derating). Without it: 19.87 m/s (curve no-load), or 32.80 m/s under the simulator's $2\omega_0$ clip. |
| L7 | Trunk pitch pumping | T2′: $0.557\,\nu_\theta$. |
| L8 | Old URDF limits (6.8/73 rad/s) | Superseded by the organisers. They would give 11.76–12.13 m/s. |
| L9 | 10 kg payload | T2 is mass-independent. T3 falls to 12.69 m/s. |
| L10 | Braking curve unknown | T1/T2 don't use it. T3 uses the generous A7-ub; T4 the conservative A7-lb. |
| L11 | Drag / wind | Only lowers speed. A tail wind is outside A1. |
| L12 | Touchdown impacts | Lemma 4.1 holds right after touchdown if there is no skid. The friction impulse is bounded by $\mu$ times the normal impulse. |
| L13 | Abduction / 3D | Remark 4.2. |
| L14 | 50 Hz policy | Not a physical limit. It rules out T3's 22 Hz buzz gait. T4's 3.52 Hz stride with a 44 ms stance is about 2.2 policy steps per stance. |
| L15 | Battery | Conditional: 797.2 W$/\eta$ for T4, never binding above 5661.6 W$/\eta$. |
| L16 | Uneven terrain (the final eval) | Remark 4.2: $\dot x_H=s+\sum_j(z_j-z_C)\dot q_j$ holds on any rigid surface, and every lever arm stays at or below its level-ground maximum. So **T2 holds on uneven terrain**. Terrain only lowers achievable speed. |

---

###### 10. What changed through the iterations

1. **Dropped simulation-based estimates.** MuJoCo is now used only for FK, the mass matrix and inverse dynamics.
2. **Kinematic bounds.** Wheel 3.44/3.87 m/s and $U$, verified against FK.
3. **Reduced model.** T3, with load and swing timing: 12.59 m/s under the straight-line motor model.
4. **Construction.** T4 with the straight-line model: cubic swing 7.12 m/s, optimised swing 7.633 m/s.
   - A bisection bug was fixed by scanning $T$ upward.
   - The wheel spin inertia was corrected to X:126.
   - Longer strides did not help.
5. **Loopholes closed.** Flight (Lemma 4.6, T2′), pitch, overspeed, skid, knee propulsion.
6. **21 Nov: official actuator curve adopted** as the primary input.
   - Operating limit set to $\min(\text{constants},\text{curve})$, with A7 bracketing for braking.
   - $U$ is unchanged at 16.40 m/s, because it depends only on speed limits.
   - Remark 5.1 was re-proved kinematically, since torque at the limit is now 16.7 N·m rather than 0.
   - T3 rose to 13.22 m/s, and T4 rose to **8.617 m/s**, consistent with the 8 m/s simulator anchor.
   - A coarse-sampled 8.578 m/s candidate failed the dense re-check (knee 9.553 > 9.52 rad/s). The swing check was rebuilt with analytic derivatives and the gait re-optimised (`search_opt_off3.py`), then verified at 2001 samples.
   - Uneven-terrain closure (L16) added for the sprint-plus-terrain final eval.

###### 11. Reproduce

Run from `/workspace/max_speed`, using `/workspace/mjlab_venv/bin/python`:

- `model.py`
- `check_fk.py`
- `com_rate.py`
- T3, legacy model: `search.py <preset>`
- T3, official curve: `CURVE=off_ub search.py <preset>`
- T4, legacy model: `search_opt.py` and `search_opt2.py`
- T4, official curve: `CURVE=off_lb search_opt_off.py 0.02 22.91382`, `search_opt_off2.py`, then `NS=150 search_opt_off3.py`
- T4 dense re-check: `verify_t4.py`
- `CURVE=off_lb power.py`
- `plots.py`


---

### Appendix E. HIL command sheet (5 Dec 2026)


#### Source: `ops/hil/HIL_CMDS.md`

##### HIL — combined front end (`hil.py`)

From the Mac:

```bash
cd ~/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
```

Pi: `ssh xterra-pi-lan` (`<pi-ip>`). Policy: `dark/submission/final.pt`.  
**Setup (cable, one-time Pi, first session):** [`docs/HIL_SETUP.md`](docs/HIL_SETUP.md).  
Frozen contracts: [`docs/PART_A_SELECT_TEST_CASES.md`](docs/PART_A_SELECT_TEST_CASES.md), [`docs/PART_B_PHYSICAL_FACTOR_SETS.md`](docs/PART_B_PHYSICAL_FACTOR_SETS.md).  
From-scratch audit: [`docs/HIL_PIPELINE_FROM_SCRATCH.md`](docs/HIL_PIPELINE_FROM_SCRATCH.md).

Nothing starts by itself. Run Pi brain and Mac body separately. Prefer **Terminal.app** for Pi SSH (Cursor shell often cannot reach the LAN).

---

###### Three modes

| Mode | Command | What |
|------|---------|------|
| **Bench** | `$PY ops_kit/hil/hil.py bench …` | Score a suite / stage / official package against the Pi |
| **Cockpit** | `.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit …` | Live viewer on the merged drive world |
| **Runtime** | `$PY ops_kit/hil/hil.py runtime pi\|run\|estimate …` | Threads sweep, latency aggregate, wall estimate |

Also: `list`, `factors`, `run` (one case / job).

---

###### 0. Cable + Pi brain

```bash
ping -c 2 <pi-ip>

ssh -o ClearAllForwardings=yes xterra-pi-lan
. ~/.xterra_env
cd ~/xterra
sudo systemctl stop xterra-live          # RIG load the robot will not have
python ops_kit/hil/onboard.py --policy ~/xterra/dark/submission/final.pt
```

Expect `listening on 0.0.0.0:47010`. Stop later: `Ctrl-C` or `pkill -f onboard.py`.

---

###### 1. Runtime (threads sweep / gate prerequisite)

On the **Pi** (writes `runs/hil_runtime/<stem>_threads.json` with `policy_sha256`, `deploy_sha`, `created_at`):

```bash
python ops_kit/hil/hil.py runtime pi dark/submission/final.pt \
  --with load_sim --threads-sweep 1,2,4
```

SAFE = p99 **&lt;** `0.60 × 20 ms`. Prefer `threads=1` (+cpu aarch64).

On the Mac after a bench:

```bash
$PY ops_kit/hil/hil.py runtime run --from runs/hil_bench/<stem>/report.json
$PY ops_kit/hil/hil.py runtime estimate --suite stage1_smoke --seeds 0
$PY ops_kit/hil/hil.py runtime estimate --suite everything --seeds 0 --budget-min 30
```

---

###### 2. Bench

```bash
# first cable check (80 jobs with Batch 1 × 1 seed in the day plan; smoke is smaller)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --seeds 0 --gate stage1_smoke --dry-run

# gated full / ladder needs a fresh threads.json (or --gate off)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ladder --seeds 0 --batch 1 --gate stage1_smoke --pi <pi-ip>

# official smoke (B1 dropped; use pi_nominal on the rig)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ob-quick --only pi_nominal --gate off --pi <pi-ip>

# Sobol fuzz after the fixed suite (N = valid samples; Wilson gate only if N≥16)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --randomize 8 --master-seed 1 --rand-cmd --gate off --dry-run
```

Suites: `stage1_smoke`…`stage7_organiser`, `ladder` (250), `everything` (260), `full`, `quick`,  
`ob-quick` / `ob-edges` / `ob-realistic` / `ob-stress` / `ob-all --n-random N`.

`--rig-mode subtract` (default): Ethernet RTT never reaches the simulated robot.  
`--organiser-payload on`: apply organiser CoM draw (not the std-2 `s2r_hil.py bench` path).

###### Part A / B day plan → **2501** jobs

Stages × batches (Batch overlays never on `official_min_1`) + one official_min_1 closeout.  
See Part A §2.5. B1 is Mac-only; the rig uses `pi_nominal`.

---

###### 3. Cockpit (merged tracks)

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit \
  --policy dark/submission/final.pt --extra-tracks --terra \
  --realism eval --cycle organiser,neutral --pi <pi-ip>
```

| Control | What |
|---------|------|
| Stick | cmd vel (Mac pad, else Pi USB) |
| Y / X | next / prev track |
| B | restart lane (applies pending F7 preset) |
| F6 | camera chase → orbit → free |
| F7 | cycle `--cycle` presets (at next restart) |
| Esc | quit |

HUD: motion, health (CoT / falls / dwell), command path + RF miss, Pi REAL (p50/p99, threads, load_sim), REAL/MODEL/RIG latency, preset + factor digest.

---

###### Operator FAQ (short)

| Topic | Answer |
|-------|--------|
| Factor choice | `--with NAME=V` / `--without NAME`; case_spec wins; then `--with`; then batch; then Sobol |
| Physical numbers | Part B registry + `factors.yaml`; product ≥ 0.72; wheel re-solve after friction |
| RF / reply miss | HUD “RF miss — holding stick” / “Link lost — waiting”; reply miss → RIG fault after drops |
| Budget pack | `--budget-min M` packs a seeded subset of the suite by wall secs (×1.6 −10%) |
| `official_min_1` / `--require-ob` | Day-plan closeout; `--ob-pick` / `--only` filter tags; default `--require-ob 0` |
| Official package | Mac: `official_bench_package/run_benchmark.py`. Pi path: `hil.py bench --suite ob-*` (policy on Pi) |
| RIG subtract | Default; RTT measured, not applied. “RIG reached the robot: no” |
| Sobol randomize | Scrambled Sobol; aux `[S, 0xC9]`; episode seeds `[S, i]`; `--rand-cmd` scales speeds ×s, times ÷s |
| Gate before full | `--gate stage1_smoke` needs fresh threads report unless `--gate off` |
| Threads sweep | `runtime pi --threads-sweep 1,2,4`; P0-06 freshness = same sha + deploy + &lt;24 h |

---

###### Deploy code to the Pi

```bash
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh
# confirm
ssh xterra-pi-lan 'ls ~/xterra/ops_kit/hil/{hil,runtime,onboard}.py'
```

Official package assets stay on the Mac; only the policy runs on the Pi.

---

###### Older entry points

`s2r_hil.py run|bench|cockpit|replay` and `body.py` still work. Prefer `hil.py` for scoring, stages, official suites, randomize, runtime, and cockpit F7.

Longer Pi cheat sheet: [`docs/RPI4_COMMANDS.md`](docs/RPI4_COMMANDS.md).


---

### Appendix F. HIL README: the Pi as the onboard computer


#### Source: `ops/hil/README.md`

##### Pi as the robot's onboard computer (real-time hardware-in-the-loop)

The Raspberry Pi does **only what the xTerra robot's onboard computer does**: every 20 ms, on its own clock, it
takes the newest sensor readings, builds the observation, runs the policy and sends 16 motor targets. The Mac is the
robot's body and world: real-time physics of a **sim2real-bench** environment, the motors, the sensors (with the
policy's training noise), the pilot's command and the viewer. Neither waits for the other.

```
MAC  body.py                                          PI  onboard.py
sim2real-bench world, physics in real time             50 Hz, own clock, never waits
  every 5 ms: noisy SENSORS ─────── UDP :47010 ──────►   newest sensors → obs + history → final.pt
  applies the NEWEST targets ◄───── UDP :47011 ───────   → 16 targets (scaled, offset, clipped)
  every 20 ms: the scenario's command as the "radio" ─►   (or a USB stick plugged into the Pi)
MuJoCo window, timing report
```

| file | runs on | what |
|---|---|---|
| `onboard.py` | Pi | the onboard loop; safety: no sensors 0.1 s → stops sending, no command 0.5 s → repo stance pose (`ACT_DAMP`), `run_id=0` handshake never primes policy state |
| `controller.py` | Pi | one tick: raw sensors → observation → policy → targets (`reset_policy_state=False` by default, matching real hardware & `DARK_ORG_RESET=0`) |
| `hwload.py` | Pi | the robot's other onboard daemons (200 Hz motor + IMU, 50 Hz RC) running next to the policy, so `compute_ms` includes their L2 cache contention |
| `body.py` | Mac | physics, delayed 200 Hz sensors (`--obs-delay-ms 4`), 200 Hz motor-loop target latch (`--bus-delay-ms 2`), radio, viewer, report |
| `pacing.py` | both | `PaceClock` (lag re-anchor), `SimClockDriver` (sim-clock HIL + 200 Hz motor-loop latch + `loop_jitter_ms` + additive `pipeline_ms`; delay timed on the Pi by default, `--delay-from`), `LinkMonitor` (opt-in `--link-ping` 1 Hz ping log, one long-lived `ping` child; off by default) |
| `envworld.py` | Mac | a sim2real-bench environment stepped one physics step at a time, plus `settle()` (gravity sag before t = 0) |
| `sensors.py` | Mac | sensor noise (`standard` default) + burst frame drops + `HardwareIO` (encoder homing offsets, CAN skew and frame drops, encoder-differenced velocity, accelerometer-fused AHRS, impact vibration) |
| `surfaces.py` | Mac | the eval-day ground: `marble`, `wet_marble`, `grass`, `damp_grass`, with patchy grip |
| `rclink.py` | Mac | the pilot's 2.4 GHz link at up to 100 m: latency, 11-bit channels, dropout bursts |
| `realism.py` | both | the `--realism off\|eval` preset that switches the whole eval-day stack on at once, and the trained actuation-delay distribution (`LAG_PROBS`) the `--act-lag-ms` default comes from |
| `envelope.py` | Mac | the leg **braking** envelope `curves.yaml` never measured: `mirror` (default) \| `plateau` \| `brk60`, wrapped around the organisers' measured drive curve |
| `hardware_limits.py` | Mac | the three things the organisers say happen on the robot but their evaluator does not simulate: joint-limit kp derating, torque-duration derating, and self-collision scoring |
| `organizer_parity.py` | Mac | brief / dhav1w_constants / CRR / 70° fall / deploy-vs-constants gate — everything `dark/organizer_material` points at |
| `docs/ORGANIZER_PARITY.md` | — | checklist: each organiser claim → HIL flag / report field / test |
| `wire.py` | both | the packets (v3: `t_sim`, `flags`, `t_sim_echo`, `act_mode`, `Radio.mode`) |

###### Run it for any policy

Combined `hil.py` setup (Mac body / Pi brain, first session, day plan):
[`docs/HIL_SETUP.md`](docs/HIL_SETUP.md). Day-to-day commands: [`HIL_CMDS.md`](HIL_CMDS.md).  
Full Pi cheat sheet (sync, latency, legacy `s2r_hil` / `body`):
[`docs/RPI4_COMMANDS.md`](docs/RPI4_COMMANDS.md). Use **Terminal.app** for anything that talks to the Pi over LAN.

A policy is a TorchScript `final.pt` with its `deploy.yaml` next to it. Mac and Pi must be on the same network
(the A36 hotspot, or better an Ethernet cable).

**1. Copy the code and the policy to the Pi** (Mac, in the `xTerra` folder; give each policy its own name):

```bash
bash ops_kit/rpi4/push_to_pi.sh                       # code (ops_kit/, organisers' scripts, dark/submission)
ssh xterra-pi 'mkdir -p ~/xterra/policies/my_policy'
rsync -az path/to/final.pt path/to/deploy.yaml xterra-pi:xterra/policies/my_policy/
```

**2. Start the onboard computer on the Pi** (keep this window open):

```bash
ssh xterra-pi '. ~/.xterra_env && cd ~/xterra/ops_kit/hil && python onboard.py --policy ~/xterra/policies/my_policy/final.pt'
```

It prints `listening on 0.0.0.0:47010`, then one status line per second once the body connects.

**3. Start the body on the Mac** (second window, `xTerra` folder):

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/body.py --policy path/to/final.pt --scenario terrain_sweep_flat --pi xterra.local
```

`--policy` on the Mac must be the same policy (it gives the noise ranges and limits). A MuJoCo window shows the
robot; the run ends when the scenario ends, the robot falls, or you close the window. Then both sides print a
report; the Mac also saves `runs/hil/<scenario>-<time>/report.json` and `timing.csv`.

For the submission: `--policy dark/submission/final.pt` on the Mac and `~/xterra/dark/submission/final.pt` on the Pi.

###### Scenarios

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py --policy dark/submission/final.pt --list
```

Built-in: `flat_cruise`, `ripples`, `curbs`, `push`. Suite environments: `terrain_sweep_flat`, `terrain_sweep_uneven`,
`terrain_sweep_stairs`, `top_speed_fine`, `dash_standing`, `dash_standing_payload`, `turn_at_speed`,
`composite_60s`, `stress_*` (payload, voltage, kt, kp, friction, push, rolling, obstacle, slope, stairs, drop, ...).
Pick one trial with `env_id:trial_name`. The command each scenario scripts goes to the Pi as the radio.

###### Useful flags (body.py)

| flag | meaning |
|---|---|
| `--realism off\|eval` | `off` (default) is the baseline; `eval` adds the eval-day hardware stack described below |
| `--act-lag-ms 20` | the motor controller's own cycle, added on top of the measured round trip (`eval` default; `0` under `off`) |
| `--act-lag-mode fixed\|sampled` | `sampled` draws the lag per episode from the trained `LAG_PROBS` instead of using `--act-lag-ms` |
| `--kp-derate` | a joint outside the 0.9 soft limit goes compliant (`s2r_hil.py` only; always measured, applied only when asked) |
| `--thermal-derate` / `--thermal-tau-s 5` | peak torque decays toward the 60 % continuous rating (`s2r_hil.py` only) |
| `--drive-model p50\|official\|derated` | measured P50 (default) \| dhav1w DC \| 60%/85% derated DC (`s2r_hil.py`) |
| `--wheel-model official\|derated` | 14 Nm / 45 rad/s placeholder \| curves.yaml derated_all (`s2r_hil.py`) |
| `--crr 0.116` | wheel rolling-resistance torque (evaluator grass default; 0 = off) |
| `--act-jitter-ms 2` | per-policy-step wobble on the actuation delay |
| `--ramp-deg 25` | tilt gravity to emulate a slope (cases `ramp25_stand` / `ramp25_hold`; suite `organizer`) |
| `--constants check` | warn when deploy.yaml diverges from dhav1w_constants (final eval uses those) |
| `--sensor-profile standard\|clean\|train\|nominal\|realistic\|hard` | sensor imperfections (default `standard`, matching `s2r_hil.py`, seed `0`) |
| `--clock auto\|sim\|wall` | `sim` (lock-step per 20 ms sim interval; default headless) or `wall` (default with viewer/stick) |
| `--lag-reanchor-ms 50` | re-anchor wall-clock pacer if physics lags by >50 ms (never bursts physics to catch up) |
| `--cmd-source radio\|stick` | expected command source; run is marked `INVALID` on any mismatch (`--no-radio` / `--stick` implies `stick`) |
| `--encoder-bias 0.01` | constant per-joint encoder offset per run, up to ±0.01 rad |
| `--cmd-vel 1 0 0` | a fixed command instead of the scenario's schedule |
| `--no-radio` | send no command: a USB stick on the Pi drives (onboard.py reads `/dev/input/js0`) |
| `--duration 20` | stop after 20 s of sim time |
| `--headless` | no window (works with plain `python`) |

onboard.py: `--threads N` (torch threads, default 1; rejects `threads > 1` on `aarch64` `+cu*` wheels to prevent `SIGILL`),
`--cmd-mode auto|radio|stick`, `--clock auto|wall|sim`, `--cpu N` (per-thread CPU affinity), `--rt-priority N` (`SCHED_FIFO`),
the joystick flags of `rpi4/pi_live.py` (`--vx-axis`, ...), `--log onboard_ticks.csv` (per-tick compute time, sensor age,
`t_sim`, CPU temp/freq, undervolt, `pi_dwell_ms`). The log and the 1 Hz status line are written by a background
thread, and with `--log-ram auto` (default) the CSV is written to `/dev/shm` during the run and copied to the `--log`
path on exit (`--log-ram off` writes it in place). An SD-card write can block for tens of ms (once 2.2 s) while the
kernel flushes the file, and in the control thread that wait used to become actuation delay. If `onboard.py` runs
detached, send its stdout to `/dev/shm` too (`nohup python onboard.py ... > /dev/shm/onboard.out 2>&1 &`).

No ping runs during a run unless asked: `--link-ping` (on `onboard.py`, `s2r_hil.py` and `body.py`) adds the 1 Hz
`*.ping.csv` link log from one long-lived `ping` child. The handshake and the rx-gap watchdog already catch a dead
link, and every extra process on either machine is one more thing that can preempt the loop.

###### Reading the report

- **Pi compute ms**: how long the policy took on the Pi. The robot's budget is 20 ms; `over 20 ms` counts ticks that
  missed it. This is the number that matters for the real robot.
- **round trip ms**: sensors leave the Mac → targets come back. Compute + network. On Wi-Fi this is mostly network;
  the real robot has no network in this path, so judge compute separately. The latency breakdown (below) reports the
  part that is not the Pi as RIG and says whether any of it reached the simulated robot.
- **sensor arrival → reply ms** (`pi_dwell_ms`): the same path measured on the Pi alone, from the kernel's arrival
  stamp on the sensor packet to the targets leaving. In sim-clock mode this, not the round trip, sets the actuation
  delay (below).
- **steps on stale targets**: physics steps that ran with targets older than one policy period (the Pi was late or
  a packet was lost). On the robot the motor drivers would do the same: hold the old targets.
- **physics behind real time**: the Mac itself could not keep up (not the Pi's fault).
- **world**: termination (`timeout`/`completed` = survived), distance, max tilt, progress (mean forward speed ÷
  commanded).

###### sim2real_bench (every track and condition)

`s2r_hil.py` runs the bench's own world (`sim2real_bench`: the 13 tracks, the bench cases, the physics faults) with the Pi computing the actions and the Mac stepping physics. Non-compute hardware transport delays stay **on**: the profile's `obs_delay_ms` / `obs_jitter_ms` (CAN encoder + IMU age) and `loop_jitter_ms` are preserved, and real Pi compute latency + `--bus-delay-ms` (default 2 ms CAN write floor) latches on the robot's 200 Hz (`5.0 ms`) low-level motor loop. On `aarch64`, `onboard.py` also conservatively scales reported `compute_ms` to stock 1500 MHz `+cpu` Pi 4B timing if it detects `+cu*` wheels or `arm_boost` (>1500 MHz).

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py list --policy dark/submission/final.pt
```

On the Pi, same as above (`onboard.py` already running). Then, on the Mac, one case with the window:

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/s2r_hil.py run --policy dark/submission/final.pt --case hold_5 --profile standard --pi <pi-ip> --view
```

A whole suite, headless, writes a report under `ops_kit/runs/hil_bench/`:

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench --policy dark/submission/final.pt --suite full --profiles standard --pi <pi-ip>
```

Suites: `quick`, `standard`, `stairs`, `full`. Profiles: `off`, `realistic`, `standard`, `nominal`, `combined`, `delay_x`, `hard`. `bench` forwards the whole eval-day stack below to each case, `--brake-model` included.

With `--view` the run has no time cap (it ends on a fall or when the window is closed) and the window shows judged metrics (cmd vs body, roll/pitch vs the 70° cut, distance, falls/self-col, Pi compute/temp). Camera: `--cam chase` (default), `orbit`, `free`; F6 cycles them. **`--clock auto` always uses sim-clock** so Mac/Ethernet never enter the robot delay (the Mac may wait in wall time; that wait is not applied). Live free-drive: `s2r_hil.py cockpit` (Xbox on the Mac, Y/X change track, session log under `ops_kit/runs/hil_cockpit/`). Default profile is **`organiser`** (grass on flat/field/dash only, mirror brake on legs+wheels, randomised 250 N × 0.1 s push / payload draws in bench).

Every `run` writes a per-step CSV (actual velocities, the command the Pi used and where it came from, roll / pitch / yaw, Pi compute, round trip, real-time factor): next to `--log` as `*_steps.csv`, else `ops_kit/runs/hil/<case>_<time>_steps.csv`; `--csv ''` turns it off.

Real-time factor & sim-clock mode: the bench's physics (0.5 ms steps, Newton solver, elliptic friction, 48 height fields) costs about 0.8 ms per step once the robot is moving on rough tracks, so `pitch_full` / `rough_full` run at roughly 0.75-0.9x real time headless and less with the window. Headless runs (`--clock auto` → `sim`) therefore step in **sim-clock lock-step**: every 20 ms of sim time triggers one Pi policy step, targets apply after the Pi's measured latency converted into 0.5 ms physics steps, and Pi compute overruns skip missed 20 ms sim slots, so slow Mac physics cannot mask Pi latency or stretch sensor intervals. Live driving (`--view` or `--stick` → `wall`) keeps smooth wall-clock pacing.

Where that latency is measured (`--delay-from`, on `run`, `bench` and `body.py`):

- `pi` (default): `max(dwell, compute) + bus_delay`, where dwell is the Pi's own sensor-arrival-to-reply time
  (`Targets.dwell_ms`, kernel receive stamp). Anything the Pi itself does late, such as a slow policy step or a
  stalled loop, still counts. The Mac's scheduling stalls (20-37 ms seen on macOS) and the Ethernet hop do not exist
  on the robot, so they never enter the applied delay. The Mac asks for dwell with `FLAG_WANT_DWELL`. An older
  `onboard.py` that ignores the bit still gets `compute + bus_delay` only (no Mac RTT); redeploy for full Pi I/O.
- `fixed` (`--fixed-delay-ms 10`): every command lands that long after its sensor frame, motor frame included, so no
  measured timing reaches the robot at all. Only a Pi compute + bus delay longer than it pushes a command later (the
  robot could not beat its own compute either). Use it to ask "does this policy fail without any rig timing?".
- `rtt`: `max(round_trip, compute + bus_delay)` from the Mac's clock, which is how the rig worked before Dec 2026.

In sim-clock mode the Mac now waits up to 300 ms for a reply (`pi`, `fixed`; 100 ms with `rtt`). The sim clock is
paused while it waits, so a reply held up by a Mac stall costs the simulated robot nothing; before, anything past
100 ms dropped the tick and the robot kept its old command for 20 ms. A reply that still turns up late is used to
say why the tick dropped: the Pi's own time under the wait means the rig held it, over it means the Pi was late.

###### Latency breakdown (every run)

Each run splits every tick's applied delay (sensor frame to command at the motor) into parts and labels them:
**REAL** (measured on the Pi, and the robot has it too: policy compute, Pi wake-up + I/O), **MODEL** (robot hardware
the rig cannot measure, assumed: CAN write, controller cycle, the wait for the next 5 ms motor frame, a fixed delay,
the profile's sensor age) and **RIG** (only this bench has it: the Ethernet hop and the Mac, i.e. round trip minus
the Pi's own time). It ends with a verdict on whether any RIG part reached the simulated robot.

```
[hil]   REAL   Pi compute (policy inference)          5.41 / 6.10 / 9.80
[hil]   REAL   Pi wake-up + I/O (packet in -> reply)   0.60 / 1.20 / 2.70
[hil]   MODEL  CAN command write (--bus-delay-ms)      2.00   assumed
[hil]   MODEL  wait for the next 200 Hz motor frame    2.47 / 4.95 / 5.00
[hil]   =      applied to the simulated robot          10.00 / 15.00 / 15.00   mean 10.40 = REAL 6.10 + MODEL 4.30 + RIG 0.00
[hil]   RIG    Ethernet + Mac (round trip - Pi time)   0.90 / 3.20 / 30.10   measured, NOT applied
[hil]   slower than usual (>= 5 ms over the median): 3 ticks, by Pi compute 3
[hil]   -> no rig latency reached the simulated robot: ...
```

(values illustrative). "Slower than usual" ticks and ticks over the 20 ms policy period are each put down to the part
furthest above its own median, so a late tick reads as "Pi compute", "Pi I/O", "robot model" or "RIG". Where it goes:
`latency` in the `--timing` JSON (`run`), the `latency:` line under each `[run]` and a "Latency per run" table
(`bench`, which also flags failed runs that had rig latency in them), `pi.latency` in `report.json` (`body.py`), and a
per-tick trace for comparing with timings measured on the robot: `*_latency.csv` next to the steps CSV (`run`),
`<report>_traces/` (`bench`), `latency.csv` (`body.py`). Wall-clock mode says plainly that the rig is in its delay.
On the Pi, the `onboard.py` report and tick CSV split its own time into socket wake-up, loop prep and compute.

###### Eval-day realism (`--realism eval`)

The default (`--realism off`) is the trustworthy baseline: the Pi's real compute latency, the 200 Hz motor-loop
target latch, the profile's sensor delays and noise, and nothing more, so numbers stay comparable with the bench's
own. `--realism eval` additionally models what the bench cannot know about, from `imp.txt` and ordinary hardware
practice. None of it is measured on the real robot (teams get no remote access, `imp.txt` line 47), so treat it as
a deliberately pessimistic stand-in, not a calibration.

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py --policy dark/submission/final.pt --scenario dash_standing \
    --realism eval --surface wet_marble --pi <pi-ip> --headless
```

- **ground** (`--surface grass|damp_grass|marble|wet_marble`): absolute sliding friction, rolling resistance and
  contact softness for the two surfaces the organisers named (`imp.txt` line 16), each ground geom and each wheel
  drawn separately so grip is patchy and one side pulls. Composes under the s2r profile's own scales.
- **the command-to-torque pipeline** (`--act-lag-ms 20`, `--act-lag-mode fixed|sampled`): the round trip measures
  this rig's transport, not the robot's actuation path — on hardware the command still waits for the motor
  controller's next cycle after it arrives, so this term is **additive**:
  `eff = max(dwell, compute) + bus_delay + act_lag` (`--delay-from rtt`: `max(round_trip, compute + bus_delay) + act_lag`). The default is one 20 ms controller cycle, which puts the
  total at the mean of the delay the policy was trained against (`mk9/constants.py`: `LAG_PROBS` draws 0-3 whole
  policy steps, `SUBLAG_PROBS` 0-3 motor sub-steps, so 0-75 ms with a 23 ms mean, and the hardware descriptor
  normalises latency as `(latency_ms - 30) / 30`). `--act-lag-mode sampled` draws per episode from `LAG_PROBS`
  instead, for sweeps. This is the single most expensive item in the stack: on `dash100_steer` with everything
  else off, 20 ms costs 2.05 m/s of peak speed and 4.9 s over 100 m, consistent with `SIM2REAL_ASSUMPTIONS.md` §4.
- **standing start** (`--settle-s 3`): holds the repo stance under the low-level PD before `t = 0`, so the legs
  start at their real sag (about 0.19 rad on the knees) instead of the exact spawn angles. Three seconds, not one,
  because the policy runs its own standstill calibration on the way up (`YawKit2` needs 2-3 s of stillness for the
  gyro bias and IMU tilt, `PayloadCap` 1.5 s); a shorter settle launches an uncalibrated policy.
- **joint limits** (`--kp-derate`, `s2r_hil.py` only): the organisers describe the robot's own safety feature —
  "if the robot has reached a joint limit, it will derate the joint (reduce it's kp) until it goes back into normal
  working zone" — and confirm "I am not simulating this yet". The normal working zone is theirs too:
  `dhav1w_constants.py` sets `soft_joint_pos_limit_factor: 0.9`. Outside it, kp eases to 0.2 at the hard stop; kd is
  never touched, because the joint goes compliant, not undamped. **Excursions are recorded on every run whether or
  not the derate is applied**, so the measurement stays independent of the intervention — a derate that softens a
  joint already on its stop can be what strands it there.
- **torque duration** (`--thermal-derate`, `--thermal-tau-s`, `s2r_hil.py` only): "I hope you guys are taking into
  account that an actuator cannot hold peak torque for long in your sim2real gap". Peak is the measured P50
  plateau; the continuous rating is not published, so this uses the repo's own 60 % thermal assumption from
  `curves.yaml`'s `derated` profile, with an I²t state per joint. The time constant is the one number nobody
  states — it is a flag, and its default is an assumption, not a measurement.
- **self-collision** (always on, both drivers): "even if it falls once / self collides once, it'a s fail". Any
  contact between two non-world bodies is counted, with the body pair and peak normal force, matching how the
  organisers' own leaderboard report presents it. `bench` scores it with the bench's own rule
  (`bench_std.check_self_collision`, std-2): one contact before the run is cut (fall, lane exit) fails the case.
  The timing JSON's `self_collision` block is the whole-run record, kept for logs from before std-2.
- **leg braking** (`--brake-model mirror|plateau|brk60`, `s2r_hil.py` only): the drive side is already the
  organisers' measured P50 envelope (`copykit/actuator_curve.py` wraps it by default: 38.71 Nm plateau to about
  10 rad/s, 16.76 Nm at 19 rad/s, knee doubled, wheels 14 Nm). Braking was never measured, so `curves.yaml` offers
  three assumptions and the rig takes the most pessimistic by default: `mirror` reuses the drooping drive curve,
  `plateau` holds braking flat at 38.71 Nm, `brk60` flat at 60 % of it. The model replaces the braking cap rather
  than combining with it, so a pessimistic choice really is pessimistic.
- **the motor bus** (`--encoder-zero-bias`, `--can-skew-ms`, `--can-drop-prob`): a per-joint homing offset fixed at
  power-up, a per-bus-group sampling skew so the 16 motors do not latch together, and the occasional missing reply.
- **joint velocity** (`--dq-from-encoder`, `--dq-filter-hz`): differenced from quantised encoder counts and
  low-passed, not read out of the simulator, so it lags and carries quantisation ripple.
- **attitude** (`--ahrs-kp`, `--ahrs-ki`, `--imu-cutoff-hz`, `--gyro-vib`, `--accel-vib`): a complementary filter
  fusing gyro and accelerometer (`imp.txt` line 37). Because an accelerometer reads `a_linear - g`, a hard launch
  or a hard stop tilts its idea of "down" and the estimate follows part way, which the bench never shows.
- **the pilot's link** (`--rc-link`, `--rc-latency-ms`, `--rc-jitter-ms`, `--rc-bits`, `--rc-drop`): frame + RF
  latency, 11-bit channels (so stick centre is never exactly a standstill command), and dropout bursts that grow
  with distance downrange. A burst simply stops transmitting, which hands over to the onboard RC-loss stance path
  (`imp.txt` line 24); those packets are counted as `rc_loss_packets` and do not invalidate the run.
- **the busy Pi** (`--load-sim hw|auto|off`, on `onboard.py` and `latency_check.py`): the 200 Hz motor and IMU
  daemons and the RC parser running next to the policy, contending for the Pi's single 1 MB L2 cache. On by
  default (`auto` = on when the process really is on a Linux ARM board), because it changes only how honest
  `compute_ms` is, never how the robot behaves.
- **history at start** (`--history-init zeros|current` on `onboard.py`): both answers to the still-open question of
  how the observation history is initialised (`imp.txt` lines 6-7); `auto` follows the policy's `deploy.yaml`.

###### Notes

- The Pi warms the policy up before it starts (TorchScript's first calls take about a second each) and restores initial policy state so episode 1 starts cold; subsequent runs preserve TorchScript internal buffers by default (`--reset-policy-per-run` opt-in), matching real hardware and `DARK_ORG_RESET=0`.
- Non-compute hardware delays (`obs_delay_ms`, `loop_jitter_ms`, `--bus-delay-ms` + 200 Hz motor-loop latching, `--act-lag-ms`) remain active alongside real Pi inference latency.
- Tests: `.mujoco-venv/bin/python -m pytest ops_kit/hil/tests` on the Mac; on the Pi
  `cd ~/xterra && python -m pytest ops_kit/hil/tests/test_wire.py ops_kit/hil/tests/test_onboard_loop.py`.
- Design: `ops_kit/docs/superpowers/specs/2026-12-02-pi-onboard-hil-design.md`.


---

### Appendix G. Pi OS budget report (5 Dec 2026)


#### Source: `PI_OS_BUDGET_REPORT.md`

##### Pi OS Budget Report (Single-File Summary)

Date: 2026-12-05 (IST)  
Source data:
- `ops_kit/runs/pi_os_budget/pi_os_budget.json`
- `ops_kit/runs/pi_os_budget/terminal.log`

Policy used for anchor and non-policy step instrumentation:
- Policy: `/home/xterra/xterra/policies/dhav_hy_rarl/MODEL_A/final.pt`
- SHA256: `18a6666aa28e4b615f8d0c5b6b310d71c585f094d914574012f927494009e91e`

Hardware/runtime snapshot:
- Host: Raspberry Pi 4 Model B Rev 1.5
- Kernel: `Linux xterra 7.3.0-1004-raspi ... aarch64`
- Python: `3.14.8`
- Torch: `2.15.0+cu132`
- Governor: `performance` (all cores)
- Frequency range: 600 MHz .. 1800 MHz (running at 1800 MHz)
- Torch threads: `torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`
- Scheduling: `SCHED_OTHER`, RT priority `0`, no CPU pinning

Important context:
[line omitted by sanitiser: sensitive keyword]
- `vcgencmd` could not read `/dev/vcio`; thermal/throttle data comes from sysfs.

---

###### 1) 50 Hz Loop / Linux Scheduling Jitter (policy-independent)

Run shape:
- Loop period: 20 ms (50 Hz), absolute deadline schedule using `time.perf_counter`
- Duration: 150 s
- Samples: 7,499 ticks (tick-0 excluded from jitter stats)
- Jitter definition: `delta_t - 20.0 ms`

Results (ms):
- p50: `-0.001`
- p95: `0.047`
- p99: `0.070`
- max: `0.107`
- min: `-0.125`
- worst measured period (`delta_t`): `20.107 ms`

Latency decomposition:
- REAL: scheduler wake-up + Python loop timing jitter on Pi
- MODEL: `0.0 ms` (none applied in this test)
- RIG: `0.0 ms` (no Mac/Ethernet in these numbers)

Statement:
- No RIG component was applied to robot-equivalent timing in this section.

---

###### 2) Non-Policy Python Overhead (policy-independent)

Measured per 50 Hz step with policy call replaced by a zero-output stub:
- observation build
- history buffer update
- action clipping/mapping

Results (ms):
- p50: `0.939`
- p95: `1.262`
- p99: `1.390`
- max: `1.703`

Latency decomposition:
- REAL: `0.939 ms` p50 / `1.262 ms` p95 (Pi-side Python non-policy step)
- MODEL: `0.0 ms`
- RIG: `0.0 ms`

Statement:
- No RIG component was applied to robot-equivalent timing in this section.

---

###### 3) Rare OS/GC Spikes and Overrun Rate (policy-independent)

Same 150 s, 50 Hz run:
- GC enabled: true
- GC collections observed: `0`

Spike/overrun rates:
- step > 15 ms: `0 / 7,499` = `0.0%`
- step > 20 ms: `0 / 7,499` = `0.0%`
- period > 35 ms (15 ms late): `0 / 7,499` = `0.0%`
- period > 40 ms (20 ms late): `0 / 7,499` = `0.0%`
- worst non-policy step: `1.703 ms`
- worst period: `20.107 ms`

Latency decomposition:
- REAL spikes above 15/20 ms: none observed
- MODEL: `0.0 ms`
- RIG: `0.0 ms`

Statement:
- No RIG component was applied to robot-equivalent timing in this section.

---

###### 4) Thermal Throttling Drift (2–3 min sustained load)

Requested command availability:
- `vcgencmd measure_temp`: unavailable (`/dev/vcio` access failure)
- `vcgencmd get_throttled`: unavailable (`/dev/vcio` access failure)
- `sudo -n vcgencmd ...`: unavailable (interactive auth required)

Fallback telemetry used:
- `/sys/class/thermal/thermal_zone0/temp`
- `/sys/devices/system/cpu/cpu0/cpufreq/*`

Thermal/load protocol:
- baseline 50 Hz run: 150 s
- explicit CPU soak (policy-independent): 150 s one-core float32 matmul
- warm 50 Hz run: 45 s

Key observations:
- Before first loop: `53.1 C`, `1800 MHz`
- After first loop: `50.6 C`, `1800 MHz`
- After soak peak sample: `63.3 C`, `1800 MHz`
- After warm loop: `55.0 C`, `1800 MHz`

Drift check:
- Jitter p95 cold -> warm: `0.047 ms` -> `0.056 ms` (~`1.19x`, absolute `+0.009 ms`)
- Non-policy step p50 cold -> warm: `0.939 ms` -> `0.949 ms` (absolute `+0.010 ms`)
- No +1 to +2 ms latency growth observed.

Latency decomposition:
- REAL thermal impact seen in measured Pi timing: very small (tens of microseconds)
- MODEL: `0.0 ms`
- RIG: `0.0 ms`

Statement:
- No RIG component was applied to robot-equivalent timing in this section.

---

###### 5) RPi CPU / OS Configuration (policy-independent)

Configuration at measurement time:
- Governor: `performance` on all cores
- Torch threads: `1` (`torch.set_num_threads(1)`)
- `OMP_NUM_THREADS=1`
- Scheduler policy: `SCHED_OTHER`
- RT priority: `0`
- CPU affinity: `[0,1,2,3]` (not pinned)
- `taskset` used: no
- `SCHED_FIFO` used: no

Service context:
- `xterra-live` active with `Nice=5`
- `CPUSchedulingPolicy=0` (normal)
- no explicit service CPUAffinity

Latency decomposition:
- REAL: this is environment metadata only
- MODEL: N/A
- RIG: N/A

---

###### 6) One Reference Policy Inference Anchor (single policy sample)

Measurement:
- Function: `policy(obs)` only
- Observation already prepared (isolated inference timing)
- Calls: 2,000
- Threads: 1

Before soak:
- p50: `5.853 ms`
- p95: `6.950 ms`
- p99: `7.173 ms`
- max: `7.986 ms`

After soak (reference):
- p50: `5.719 ms`
- p95: `7.404 ms`
- p99: `7.824 ms`
- max: `8.580 ms`

Latency decomposition:
- REAL: policy compute only (Pi)
- MODEL: `0.0 ms` added in this anchor measurement
- RIG: `0.0 ms`

Statement:
- No RIG component was applied to robot-equivalent timing in this section.

---

###### Compact Answer Sheet

1. **50 Hz jitter (ms, delta_t-20.0):** p50 `-0.001`, p95 `0.047`, p99 `0.070`, max `0.107`  
2. **Non-policy overhead (ms):** p50 `0.939`, p95 `1.262`  
3. **Spike rates:** >15 ms `0.0%`, >20 ms `0.0%`, worst step `1.703 ms`  
4. **Thermal drift:** warmed to ~`63.3 C`, freq stayed `1800 MHz`; no +1-2 ms degradation  
5. **CPU/OS config:** governor `performance`, torch threads `1`, no `taskset`, no `SCHED_FIFO`  
6. **Policy anchor (final.pt):** p50 `5.853 ms`, p95 `6.950 ms` (pre-soak)

---

###### Notes / Caveats

- `vcgencmd` and `get_throttled` could not be read due to `/dev/vcio` + sudo constraints; sysfs thermal/frequency was used instead.
- `xterra-live` remained active; this is extra background load. It does not inject any RIG latency term into reported values, but may make REAL measurements slightly more conservative.


---

### Appendix H. Finalist HIL report A vs B (4 Dec 2026) and Pi latency check


#### Source: `finalists_20261204/REPORT.md`

##### Finalist HIL report — candidate A vs candidate B

Date: 4 Dec 2026. Pi `<pi-ip>` (Raspberry Pi 4, this board at 1800 MHz, torch `2.15.0+cu132`). Mac runs MuJoCo. Policies from `final_benchmark_bundle`.

- **A** `candidate_A_v30_ppo_it030` — TorchScript `final.pt`, 600→768→512→256→16 ELU. SHA-256 `fd7f56f60f5096ba…`
- **B** `candidate_B_v27_r1` — same network shape, different weights. SHA-256 `9912f2083044216b…`
- `deploy.yaml` is identical. Forward command is clipped to 8 m/s.

Cockpit for B was not run. Cockpit for A was a short unscored drive (04:56–05:00), not part of the score below.

###### Result

On the 105 runs scored with the same gates, **A passed 31 and B passed 27**.

The bundle’s own rule picks the policy with fewer falls and fewer self-collisions first, and only then the faster 100 m dash. On that rule **B is ahead**: 18 falls and 5 self-collision runs, against A’s 25 falls and 12 self-collision runs. A is the faster policy when it stays in the lane, and it passes more of the pitch and slippery cases.

Neither policy finishes a plain 100 m dash (0/5 each; all five of each leave the lane). Both fall off the 25° ramp in under 2 seconds (0/10 each).

The 10 rolling cases are not in the 31-vs-27 count. B’s wheel-contact gate scored **2/10**. A’s redo did not record wheel contact, so those 10 runs are not scored.

###### What was run

| Step | What | Result |
|---|---|---|
| Latency check | Pi only, `latency_check.py`, 2000 calls, 1 thread, motor/IMU/RC daemons on | Both inside the 20 ms budget |
| Full bench | `s2r_hil.py bench --suite full --profiles organiser --seeds 0,1,2,3,4` | 23 cases × 5 seeds = 115 runs each |
| A redo | 41 runs lost when the Pi rebooted mid-bench, then rerun | Scored from the step logs with the same gates |
| Cockpit B | skipped | — |

Suite: dash, steered dash, hold 5, regear 7, hold 7, rough and slippery at full stick and at 6 m/s, pitch field, roll at 2 m/s on flat and rough, turn, spin, body push, hip push, 15 cm obstacles, temple stairs at 1 / 2 / 2.4 / 3 m/s, 25° ramp stand and hold.

Profile `organiser`: grass on the flat and dash tracks, mirrored brake, sensor noise and a small sensor-age delay. Applied delay is the Pi’s own time plus an assumed 2 ms CAN write and the wait for the next 5 ms motor frame. The Ethernet hop is measured and not applied. Every completed run was rig-free: no Ethernet or Mac stall reached the simulated robot.

A’s official markdown (`candidate_A_v30_ppo_it030_full_organiser_hil_1204_0044.md`) is the first pass only. It prints 19/115 because the 41 lost runs were written as empty failures. The table below replaces those 41 with the redo. B’s markdown is complete (`candidate_B_v27_r1_full_organiser_hil_1204_0217.md`, 29/115, 18 falls, 26 lane exits, 5 self-collisions).

###### Latency

###### Idle policy, no physics

`latency_check.py` on the Pi. 2000 calls after warmup. One thread only: this `+cu` wheel crashes at 2 or more threads. The checker’s safe line is 12 ms of the 20 ms budget. Both pass.

This board is not a stock Pi 4. It is at 1800 MHz with a `+cu` wheel. The checker scales that by ×1.40 and calls the result a stock 1500 MHz `+cpu` estimate. That scale is an assumption, not a measurement on a stock board.

| | measured p50 / p99 / max | mean | stock-Pi p99 estimate |
|---|---|---|---|
| A | 6.18 / 6.51 / 6.59 ms | 6.19 ms | 9.13 ms |
| B | 6.01 / 6.32 / 6.59 ms | 6.00 ms | 8.88 ms |

No Ethernet in this test. REAL is the measured compute, with the fake 200 Hz motor and IMU daemons and the 50 Hz RC daemon running beside it.

###### In the bench

Applied delay on a typical dash, sensor frame to the motor command. RIG (Ethernet + Mac) was measured and not applied. Dropped ticks 0.

A, `dash100` seed 0:

```
applied mean 12.3 ms = REAL 7.8 (compute ~7.4 + Pi I/O ~0.4) + MODEL 4.4 (CAN 2.0 + motor frame) + RIG 0.0
RIG Ethernet + Mac p99 ~1.6 ms: measured, not applied.
```

B, `dash100` seed 0:

```
applied mean 12.3 ms = REAL 8.0 (compute ~7.6 + Pi I/O ~0.4) + MODEL 4.4 (CAN 2.0 + motor frame) + RIG 0.0
RIG Ethernet + Mac p99 ~1.5 ms: measured, not applied.
```

Across the 41 redone A runs, mean of the per-run compute medians is 7.78 ms, and rig delay was inside the applied time on 0 of 41. A few long stair and ramp runs on B have Pi compute spikes above 20 ms (temple and the 25° ramp). Those ticks are the Pi, not the cable. They did not decide the falls: both policies are already on the ground within about 1.5 s on the ramp.

###### Bench, case by case

Pass counts over 5 seeds. A’s rows marked *redo* were scored from the rerun step logs (spawn sample dropped, self-collision taken from the run log). Everything else is the bench’s own score.

| Case | A | B | What failed |
|---|---|---|---|
| `dash100` | 0/5 | 0/5 | Both leave the lane before 100 m. A peak speed mean 3.90 m/s (3.39–5.00). B peak mean 2.55 m/s (1.49–5.25). |
| `dash100_steer` | 1/5 | 1/5 | The one A finish: 100 m in 25.56 s, avg 3.92 m/s, stop 3.61 m, COT 0.60. The one B finish: 26.90 s, avg 3.72 m/s, stop 3.41 m, COT 0.65. |
| `hold_5` | 1/5 | 1/5 | Lane exits, or sitting below 3 m/s. |
| `regear_7` | 0/5 | 0/5 | Does not get back up to speed after the dip to 2 m/s. |
| `hold_7` *redo* | 1/5 | 0/5 | A seed 2 passed. The other A seeds sat too slow. B left the lane or sat too slow. |
| `rough_full` *redo* | 0/5 | 0/5 | Roll, yaw rate, lane. A seed 2 also self-collided (calf/hip). |
| `pitch_full` *redo* | 4/5 | 3/5 | A seed 3 self-collided (wheels). |
| `slip_full` *redo* | 3/5 | 1/5 | A seeds 1 and 4 self-collided. |
| `rough_6` *redo* | 0/5 | 0/5 | Roll, yaw, lane. A seeds 0 and 1 also self-collided. |
| `slip_6` *redo* | 4/5 | 2/5 | A seed 0 self-collided. |
| `roll_flat_2` | not scored | 2/5 | B fails the “all four wheels down ≥ 99% of steps” gate. A’s redo has no contact record. |
| `roll_rough_2` | not scored | 0/5 | B wheel contact 0.86–0.91, gate is 0.99. |
| `turn_5` | 0/5 | 0/5 | Yaw rate well below the command. A ratios about 0.29, B about −0.07. |
| `spin` | 0/5 | 0/5 | Spin rate about 0.4 of the command for both. Drift stays small (~0.3 m). |
| `push_5` | 5/5 | 5/5 | 250 N side push. Both stay up. |
| `hip_push_5` | 4/5 | 4/5 | One self-collision each. |
| `obstacles_15` | 1/5 | 3/5 | A fell 3 times. B fell 2. |
| `temple_1` | 4/5 | 4/5 | One fall each. Almost no forward progress (~3.4 m). |
| `temple_2` | 1/5 | 2/5 | A fell 3 times, 2 of them with a self-collision. B fell 2. |
| `temple_24` | 1/5 | 0/5 | A fell 4. B fell 3 and left the lane twice. |
| `temple_3` | 1/5 | 1/5 | A fell 4. B mostly left the lane (4) without a counted fall. |
| `ramp25_stand` | 0/5 | 0/5 | Fall at about 1.5 s (A) and 1.1 s (B). |
| `ramp25_hold` | 0/5 | 0/5 | Same, before the 2 m/s command matters. |

Same-gate total, roll excluded: **A 31/105, B 27/105**.

Falls: **A 25, B 18**. The 25 are all from A’s first pass. The redo (hold 7, rough, pitch, slip, rolls, one turn) had no falls.

Self-collision runs: **A 12, B 5**. A’s first pass had 5 (steered dash, hip push, temple_2 ×2, temple_24). The redo added 7 (rough_full seed 2, pitch_full seed 3, slip_full seeds 1 and 4, rough_6 seeds 0 and 1, slip_6 seed 0).

###### Reading it against the bundle

The instructions pick a winner by fewer falls and self-collisions across the tested conditions, then by 100 m speed and cost of transport.

1. Falls and self-collisions: B has fewer of both on this bench.
2. Dash: neither completes the plain 100 m. On the single steered dash each did finish, A was quicker (25.56 s vs 26.90 s) and slightly cheaper (COT 0.60 vs 0.65), and A’s failed dashes were faster before they left the lane (peak mean 3.90 vs 2.55 m/s).
3. Where A is clearly better: pitch field (4/5 vs 3/5), slippery ground (3/5 and 4/5 vs 1/5 and 2/5), hold at 7 m/s (1/5 vs 0/5).
4. Where B is clearly better: obstacles (3/5 vs 1/5) and falls on the stairs and the ramp.
5. Shared holes: no plain dash, no spin, no turn tracking, no 25° ramp, rough ground fails the roll and lane gates for both.

Isaac Sim was not run. The bundle’s `vnl_33` / `damp_33` / `vnl_35` / `damp_35` wheel models are not in this rig. The wheel model here is the official one (14 N·m, 45 rad/s no-load placeholder).

###### Files in this zip

- `REPORT.md` — this note
- `latency_check.txt` — the Pi-only timing
- `hil_bench/candidate_A_…0044.md` — A’s first bench pass (the 41 lost runs are empty rows)
- `hil_bench/candidate_B_…0217.md` — B’s full bench, including the per-run latency table
- `bench.log`, `bench_B.log` — per-run pass lines
- `bench_A_rerun.log`, `bench_A_rerun2.log` — the 41 redone runs
- `hil_cockpit/20261204_045656/` — A’s short cockpit session. B was not driven.


#### Source: `finalists_20261204/latency_check.txt`

```text
===== A candidate_A_v30_ppo_it030 =====
[latency] FAIRNESS WARNING: torch==2.15.0+cu132 on aarch64 is ~17% faster at 1T than stock +cpu and crashes (SIGILL) at threads>=2! Install the +cpu wheel to match real hardware.
[latency] FAIRNESS WARNING: CPU clock is 1800 MHz vs stock Pi 4B 1500 MHz.
[latency] with the robot's other onboard daemons running: motor 200 Hz, imu 200 Hz, rc 50 Hz, 256 KiB each
[latency] final.pt: obs 600 (60 x 10) -> action (1, 16), 1 thread(s), 2000 calls
[latency] p50 6.18 ms  p99 6.51 ms  max 6.59 ms  mean 6.19 ms (stock-1500MHz+cpu est p99 9.13 ms, x1.40)  safe limit 12.0/20 ms -> OK
===== B candidate_B_v27_r1 =====
[latency] FAIRNESS WARNING: torch==2.15.0+cu132 on aarch64 is ~17% faster at 1T than stock +cpu and crashes (SIGILL) at threads>=2! Install the +cpu wheel to match real hardware.
[latency] FAIRNESS WARNING: CPU clock is 1800 MHz vs stock Pi 4B 1500 MHz.
[latency] with the robot's other onboard daemons running: motor 200 Hz, imu 200 Hz, rc 50 Hz, 256 KiB each
[latency] final.pt: obs 600 (60 x 10) -> action (1, 16), 1 thread(s), 2000 calls
[latency] p50 6.01 ms  p99 6.32 ms  max 6.59 ms  mean 6.00 ms (stock-1500MHz+cpu est p99 8.88 ms, x1.40)  safe limit 12.0/20 ms -> OK
```


---

### Appendix I. HIL cockpit finish: hardware acceptance (3 Dec 2026)


#### Source: `ops/runs/reports/hil_cockpit_finish_hw_checks.md`

##### HIL cockpit finish — hardware acceptance

Date: 2026-12-03  
Mac unit tests: **148 passed**. Artifacts: `ops_kit/runs/hil_finish_hw/`.

###### Deploy — DONE

```
PI_HOST=xterra-pi-lan bash ops_kit/hil/scripts/deploy_finish_to_pi.sh
```

- Backup: `~/xterra/ops_kit/hil/.bak_20261203_171424/`
- `import_ok`
- Pi: **python 3.14.8**, **torch 2.15.0+cu132**
- Hashes match Mac: onboard `57277c337e0ac605…`, wire `727511db696e66e3…`, pacing `5d8027a869186332…`, gates `1b2f62623c05e0e3…`
- Onboard running **without** inject on `:47010`

###### Hardware checks

| Check | Result |
| --- | --- |
| Deploy + import + versions | **PASS** |
| Inject refuse (scored run) | **PASS** — Mac: `REFUSING: Pi advertises --inject-delay-ms 30` |
| Inject overrun (`--allow-inject-delay`) | **PASS** — compute p99 **45.3 ms**, over 20 ms **30** (was ~15 ms median without inject) |
| link_dead (kill onboard mid-run) | **PASS** — paused to 150/150 (~30 s), `abort_reason=link_dead`, `rig_fault=True`, aborted before physics; max_temp **47.2 C** |
| Timing ~90 s (stand-in for 30 min smoke) | **PASS criteria met on this window** — compute p99 **18.1 ms** (&lt; 20), max **28.6**, over 20 ms **34**, max_temp **48.7 C**; applied mean = REAL 15.8 + MODEL 4.5 + **RIG 0.0** (RIG measured, not applied) |
| Stairs / excl-stairs rates | **Code fixed** (temple/obstacles). From mini bench: stairs **0/2**, excl-stairs **0/1** (policy FAIL on self-col/fall — rates printed correctly after fix) |
| Unplug mid-cockpit (viewer + Esc) | **pending you** — needs live `cockpit` + physical unplug |
| 20 teleports | **pending you** — cockpit Xbox Y/X/B |
| Full 30 min soak | **pending** — 90 s smoke passed; run long hold when convenient |
| Mac vs Pi RMSE (&lt;0.05 m/s, &lt;1°) | **pending** — no automated compare run this session |

###### Latency example (90 s hold, clean onboard)

```
applied mean 20.3 ms = REAL 15.8 (compute 15.4 + Pi I/O 0.4) + MODEL 4.5 (CAN 2.0 + motor frame ~2.5) + RIG 0.0
RIG Ethernet + Mac p99 ~1.6 ms: measured, not applied. Slow ticks from Pi compute; dropped 0.
```

###### Still do by hand

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/s2r_hil.py cockpit --policy dark/submission/final.pt --pi <pi-ip>
# unplug Ethernet → HUD "Link lost — waiting", Esc quits; replug recovers
# Y/X/B teleports × 20
```


---

### Appendix J. Single-Network model card (Dec 2026, `dark/submission/MODEL_CARD.md`)


#### Source: `MODEL_CARD.md`

##### Model Card: Single-Network Policy (`final.pt`)

A single, self-contained, **stateless** TorchScript MLP policy (`768 → 512 → 256 → 16`, ELU activations, `3.97 MB`) for the 16-DoF wheeled-legged quadruped (`DHAV-Hy`). Each leg has three position-PD joints (hip abduction, thigh, calf) and one velocity-controlled cylindrical wheel (`r = 0.086 m`). The policy runs blind at **50 Hz** from proprioception and IMU history alone, imports nothing at runtime, and requires no internal state or `reset()` calls.

---

###### Submission Files

| File | SHA-256 | Contents |
|---|---|---|
| `final.pt` | `43eb9758ef52a7a14a3d242c6cc713a4da81bd5a70c48c405fbc31d55adf4b31` | Identity-stripped folded TorchScript MLP (`3,970,560` bytes) |
| `final_weights.pt` | `35487436478cf9615a3fc199180bdfa3e6a630bf93f2d3fa15140cd7abca4b57` | `OrderedDict` `state_dict` of `final.pt` (`8` tensors; bit-identical) |
| `deploy.yaml` | `c10f3a3879b6c0dc8a1ca4e6e50e22ca89e32da746c2f65ee5f310941eea8f53` | Observation layout (`H=10`, term-major), approved PD gains, scales, clips, actuator limits |
| `agent.yaml` | `194e04cb5a95a75ea0c1ac642cbd9e73b574cf95e61dc690a4302e912f9f4db8` | Network architecture (`768-512-256` ELU) and action-space descriptor |
| `MODEL_CARD.md` | — | Interface, training methodology, and measured validation summary |

---

###### Architecture & Inference Latency

- **Architecture:** Single feedforward MLP (`Linear(600, 768) → ELU → Linear(768, 512) → ELU → Linear(512, 256) → ELU → Linear(256, 16)`) with observation normalization folded into the first linear layer and pose-command slots (`[570:600]`) masked to zero.
- **Stateless:** Pure function `obs (1, 600) → action (1, 16)` with no hidden recurrent state and no handwritten mode-switching logic; rolling, trotting, braking, turning, ramp holding, and push recovery emerge continuously from the 10-frame observation history.
- **Compute latency:** `~0.13 ms` per step on x86 (1 thread); `~3–5 ms` on Raspberry Pi 4 (well within the `20 ms` 50 Hz control budget).

---

###### Interface Contract

- **Control rate:** `50 Hz` (`policy_dt = 0.02 s`).
- **Approved PD gains (`deploy.yaml`):**
  - Legs (position PD): `kp = 40.0`, `kd = [1.15, 0.20, 0.05]` (hip / thigh / calf).
  - Wheels (velocity PD): `kp = 0.0`, `kd = 0.90`.
- **Input:** `(1, 600)` = `10` frames × `60` dims, **`term_major_oldest_first`** (first frame backfilled `10×` at episode start):

  | Term | Dims | Scale | Notes |
  |---|---:|---:|---|
  | `velocity_commands` (`vx, vy, wz`) | 3 | `1.0` | `vx ∈ [-0.5, 8.0]`, `vy ∈ [-0.5, 0.5]`, `wz ∈ [-1.0, 1.0]` |
  | `base_ang_vel` (`wx, wy, wz`) | 3 | `0.25` | Body-frame IMU gyro |
  | `projected_gravity` (`gx, gy, gz`) | 3 | `1.0` | Unit gravity vector in body frame |
  | `joint_pos_rel` | 16 | `1.0` | `q - default_joint_pos`; wheel slots (`3, 7, 11, 15`) zeroed |
  | `joint_vel_rel` | 16 | `0.05` | Joint angular velocities |
  | `last_action` | 16 | `1.0` | Previous policy output |
  | `pose_commands` | 3 | `1.0` | Held at zeros (masked internally) |

- **Output:** `(1, 16)` in `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)` order:
  - Legs: `q_target = default_joint_pos + [0.125, 0.25, 0.25] * action`
  - Wheels: `w_target = clip(5.0 * action, -60.0, 60.0)` rad/s

---

###### Training Method (Two-Stage Cylindrical-Wheel Pipeline)

All training and evaluation were performed on **cylindrical wheels** (`r = 0.086 m`, half-width `0.027 m`, `condim = 6`, `0.5 ms` RK4) with exact DC motor torque-speed curves, organizers' measured/flipped leg braking curves (`org_p50`, `org_p50_brk60`, `org_p85_brk60`), and **dual `32–36 rad/s` actual max wheel speed randomization** (50% wheel joint viscous damping, 50% reduced motor no-load speed `v_nl`), plus 50/50 clean (`0 ms / 0 noise`) vs. noisy (`10–30 ms` delay, uniform sensor noise) episodes:

1. **Stage 1 — Two-Teacher Phase-Safe DAgger (`r0` + `r1`):**
   - Distilled a stability/push-recovery teacher (`0–5 m/s`, `250 N` hip/brake pushes, rough/bumpy/payload worlds) and a high-speed trot/yaw/ramp teacher (flat upright sprints `> 5 m/s`, yaw turns, `±25°` ramps) into one `768-512-256` ELU MLP with left-right mirror symmetry regularization (`sym_coef = 0.07`) and strict zero-fall / zero-self-contact episode filtering.
2. **Stage 2 — Unfolded Safety-Constrained CPU-Parallel PPO (`30` iterations):**
   - Warm-started from unfolded Stage-1 weights with a 5-iteration critic warmup, strong KL anchor (`kl_coef = 0.85`, `2×` weight on flat sprints `vx > 5.0`), left-right mirror symmetry loss (`sym_coef = 0.06`), exact self-contact detection (`-50` immediate termination on any fall or self-contact), and `75%` focus on `250 N` hip/brake pushes and compound rough/payload worlds under `32–36 rad/s` wheel limits.

---

###### Measured Validation Summary

Evaluated in `0.5 ms` RK4 CPU MuJoCo with cylindrical wheels, elliptic contact cone, and exact self-contact probing:

| Benchmark Suite | Wheel Limit | Falls | Self-Contacts | Key Metrics |
|---|---|---:|---:|---|
| **Realistic 83-Scenario Stress Bench (`vnl_33`)** | `33 rad/s` (lower `v_nl`) | **1 / 83** | **0 / 83** | `77/83` hard safety, **`4/4` `250 N` pushes (`0` falls)**, peak `6.09 m/s` |
| **Realistic 83-Scenario Stress Bench (`damp_33`)** | `33 rad/s` (XML damping) | 4 / 83 | **0 / 83** | `77/83` hard safety, `3/4` `250 N` pushes |
| **Realistic 83-Scenario Stress Bench (`base_40`)** | `40 rad/s` (nominal) | 4 / 83 | **0 / 83** | `77/83` hard safety, **`4/4` `250 N` pushes (`0` falls)**, `5/6` yaw, peak `6.09 m/s` |
| **Official Eval Battery (`dark-main`)** | `40 rad/s` | **0 / 69** | **0 / 8** | **`0/3` push falls**, `0.000 m` stand drift |
| **40-Run Generalization Battery (`G3b`)** | `40 rad/s` | **0 / 40** | **0 / 40** | **`0` runs with knee `< 8 cm`** |
| **Steep `±20° / ±25°` Ramps (`updn`)** | `40 rad/s` | **0 / 12** | **0 / 12** | **`12 / 12` pass** (hold, climb, descend) |
| **Clean Zero-Noise Speed Sweep (`cmd 3–9 m/s`)** | `33 / 35 / 40 rad/s` | **0 / 28** | **0 / 28** | Peak `5.50 m/s` (`40`), `5.54 m/s` (`35`), `5.15–5.22 m/s` (`33`) |

---

###### Operational Notes

- **Zero self-collisions:** `0 / 297` runs across all evaluated wheel models and suites.
- **Clean & noisy IMU:** Trained 50/50 on zero-noise and noisy IMU; works directly with clean/filtered IMU provided filter phase lag remains small (`≤ 5–10 ms`, within the validated `20–30 ms` total latency envelope).
- **No stairs at sprint speed:** Approach `≥ 8 cm` obstacles at `≤ 3 m/s`.


---

### Appendix K. Earlier rounds, 16–20 Nov 2026 (hybrid_gait plan and results)


#### Source: `hybrid_gait PLAN.md`

##### T19 · Hybrid: several networks in one file, hand-written switch

Written 16 Nov 2026. Status: plan only, nothing built or run.

###### 0. Assumptions this plan stands on

| # | Assumption | Source | If wrong |
|---|---|---|---|
| A1 | Several networks in one `.pt` with hand-written selection is allowed | organisers' answer, as reported by the user 16 Nov | plan is void |
| A2 | Non-learned code inside the file (gait generator, heading hold) is allowed | **assumed by the user 16 Nov, not confirmed** | each slot needs a plain-network copy first; the heading hold must be learned |
| A3 | One deploy config for all slots | checked 16 Nov: safe policy, old hybrid and the T18 line share default pose, kp 40, leg kd 1.0, wheel kd 0.5 and the observation list; history 9 vs 10 differs | — |

A2 should be put to the organisers before anything is submitted. The build does not wait for it.

###### 1. Parts

| Slot | Network | What it is trusted for (measured) | Not measured yet |
|---|---|---|---|
| SPRINT | BTs3 export (generator + residual) | 100 m launch 18.58 s, top 5.80 m/s, stop from 6 m/s 1.10 g, 0 falls, gate 0/23, hands-off drift 1.4 m | bumps, 10 kg payload, pushes, driver courses |
| SAFE | feed-forward safe policy (ffb_r0) | suite gate pass, 30/30 driver courses incl. bumps, torque rule kept; top 2.87 m/s | organisers' contact model, stops under payload |
| STRAFE | none good enough yet | — | phase 3 |
| CLIMB | none good enough yet (best: 1-3 steps of 8 cm) | — | phase 3 |
| heading hold | already in the export code (`--yaw-k`, `--yaw-i`; gravity-corrected yaw rate) | kept the old teachers in lane | gains for BTs3; behaviour under a steering driver |

###### 2. Phases

###### Phase 0 — skills matrix (no build; laptop CPU)
Run SPRINT and SAFE alone through the same tests, organisers' contact, policy reset on:
launch and 100 m, stop tests (3 and 6 m/s, with and without 10 kg mounted forward), speed sweep 0.25-6, strafe, turn,
bumps 5/10 cm, pushes, driver courses, hidden gate course.
**Output:** one table saying which network wins each region. The switch map in phase 2 is read from this table, not guessed.
**Decision:** if SPRINT is not worse than SAFE anywhere that matters, there is no two-network hybrid to build; go to
phase 1 only and spend the effort on phase 3.

###### Phase 1 — H0: SPRINT + heading hold (one network, one controller)
1. Export BTs3 with the heading hold on; scan `yaw_k` x `yaw_i` (about 9 points).
2. Tests: hands-off 100 m drift; driver courses (the hold must give way when the driver steers); turn-rate probe
   (a commanded turn must not be fought); carry-over (run after run without reset: the heading reference must not
   make the robot swerve at the next start).
3. Repeat the best gains on two more BT seeds, to see whether the hold removes the per-seed drift lottery.

**Pass:** drift <= 2 m at 100 m hands-off on every tested seed; dash time and stop distance not worse than without
the hold; commanded yaw rate within 10 % of the no-hold value; 0 falls in the no-reset gate.
H0 is a submission candidate on its own and the fallback for everything after it.

###### Phase 2 — H1: SPRINT + SAFE in one file
Built only for the regions where phase 0 says SAFE wins.

Design:
- One TorchScript module holding both slots and one active-slot state.
- **Switch signal:** the forward command, with hysteresis, plus rim speed from the wheel velocities already in the
  observation. No learned-estimator thresholds (they failed on 7 Nov).
  - to SPRINT: forward command >= v_on;
  - back to SAFE: forward command < v_off **and** rim speed < v_slow. SPRINT owns all braking, because its braking
    was trained and the SAFE net has never seen 6 m/s.
- **Standing start at full stick goes straight to SPRINT**, so the dash has no handover at speed.
- **Slot state.** Two options, to be decided by the probe below:
  (a) both slots run every step, each fed its own previous output in the last-action slots, so histories and gait
      phase stay warm;
  (b) the incoming slot is reset at the switch.
  The export removes its own feed-forward from the last-action observation, so a slot must never be fed the other
  slot's output as if it were its own.
- History length: SAFE takes the newest 9 of the 10 frames.
- No blending of two outputs unless the hard switch fails the probe.

New probe `switch_at_speed`: command steps across v_on / v_off in both directions at rim speeds 0, 1, 2, 3 m/s,
with a turn command, on bumps, and with 10 kg. Logs falls, peak pitch, peak torque ratio, body contacts.

**Pass:** in every region the hybrid is not worse than the parent that owns it; switch probe 0 falls and no body
contact; no-reset one-worker gate in the organisers' order 0 falls; hidden gate course 0/120; driver courses 30/30;
payload stop finishes.

###### Phase 3 — specialists (training; separate cards)
| Slot | Start from | Change |
|---|---|---|
| SPRINT-2 | BTs3 | commands >= 3 m/s only, launch and braking episodes, 6+ seeds; target: launch stall gone |
| STRAFE | S2 line | sideways stepping; losing the gallop no longer matters |
| CLIMB | C2 tiles line or the old climbing teacher | entered by a trained stall classifier, not a threshold |

Each new slot enters the file only after passing phase 2's tests for its own region and the switch probe.

###### Phase 4 — optional
Learned gate, or a plain-network copy of the whole file, only if A2 is refused or the hard switch stays rough.

###### 3. Rules for every phase
- Organisers' contact model in every number. Diagnose with the policy reset, gate without it.
- One evaluation pool at a time on the laptop.
- Report 100 m time, sustained speed, instantaneous peak, falls as k/n with bounds, time above 0.8 torque.
- Hidden gate course is for the final verdict only, never for choosing gains or thresholds.
- The file's non-learned parts are listed in the scorecard column "hand-written parts at test".

###### 4. What this plan will not deliver
- No speed gain before phase 3: the hybrid's dash is BTs3's dash.
- No stairs before phase 3.
- The 3-5.6 m/s speed hole is not filled by switching.

###### 5. Correction to A3 (16 Nov 2026, evening; measured by diffing the two deploy files, nothing run yet)

A3 ("one deploy config for all slots") is **not confirmed as written**. Files compared: `work/runs/t18/ev/BTs3/export/deploy.yaml`
(its `final.pt` is byte-identical to `candidates/BTs3/final.pt`) vs `pipelines/fast_AUX/cand/ffb_r0/deploy.yaml`.

| Item | BTs3 (SPRINT) | ffb_r0 (SAFE) |
|---|---|---|
| history_size / history_length | 6 / 5 | 10 / 9 (so SAFE needs MORE history than SPRINT, not fewer: the "newest 9 of 10" line in phase 2 is backwards) |
| wheel velocity action clip | +-45 | +-40 |
| lin_vel_x command range | -0.5 .. 6.0 | -0.5 .. 3.5 (plus `commands: vx_max: 3.5`) |
| ang_vel_z command range | +-1.0 | +-0.5 |
| pose command ranges | 0 | height -0.3..0.05, pitch +-0.3, roll +-0.2 |
| gyro noise | GyroNoiseModelCfg | uniform +-0.2 |

Consequences: the file must carry the larger history (10) and each slot must cut its own frames per observation term
(layout is `term_major_oldest_first`, so not a flat tail slice); SAFE inside the hybrid must be tested under the
wider command ranges and +-45 clip it will actually see, with its inputs/outputs clamped to its trained limits.
Whether the organisers' runtime applies these deploy fields as written was not checked.

Added phase-0 / phase-2 requirements from this review:
- Phase 0: list each test next to an existing script; reuse `ev/BTs3` rows only where reset and contact are confirmed
  (no `NO_RESET_METHOD` found in the BTs3 logs); mark rows with no tool yet (bumps, forward-mounted payload not checked) instead of dropping them.
- Phase 1: re-export at yaw 0/0 and check step-for-step equality with the current `final.pt` before any gain scan.
- Phase 2: hybrid pinned to one slot must reproduce that parent's rollouts; log phase, speed reference, launch latch
  and yaw integrator at handover; no integrator wind-up while SAFE drives.
- Hidden gate course: parents' bar only, never used to pick thresholds or gains.


#### Source: `RESULT_phase0.md`

##### T19 phase 0 - skills matrix (16 Nov 2026, 20:03-20:08)

Setup: organisers' physics (`copykit.orgsim`), `probes_reset.py` / `wrap.py` (policy reset before each rollout), **seed 0 only**
(one run per row, so no fall bounds and noise level unknown). Files: `work/runs/t19/{sprint,safe}/` (probes, launch.json, turnstop.json),
`work/runs/t19/table.py` (region table). SAFE = ffb_r0 run under its own deploy.yaml (clip 40, commands limited to its trained range
by its own training, but the test commands above 3.5 were NOT clamped by anything); SPRINT = BTs3 export.
SAFE has no `reset` method (78 NO_RESET_METHOD lines); it is a feed-forward net, so I infer nothing is lost, not verified.

###### Measured (k = runs, seed 0)
| Region | SPRINT | SAFE |
|---|---|---|
| Speed sweep A, 1-7 m/s cmd | 1.11 ... 5.80 m/s, 0 falls / 14 | 0.99 ... 2.87 m/s (plateau 2.7-2.9 from 3 m/s cmd), 0 falls / 14 |
| Turn B (12 runs) | 0 falls; yaw 0.04-0.36 | 0 falls; yaw ~0.0-0.08 (turns far less) |
| Bumps C 5/10 cm, 2-5 m/s (8 runs) | 0 falls; 10 cm bump drops speed 4->3.6, 5->3.5 | 0 falls; speed 2.1-2.4 |
| Payload D 2-5 m/s (4 runs) | 0 falls; 2.17-4.66 m/s; pitch up to 14 deg | 0 falls; 2.0-2.5 m/s |
| Strafe L (8 runs) | 0 falls; standing strafe ~0, moving strafe weak | 0 falls; standing strafe 0, moving 0 |
| Hands-off dash F, 100 m lateral | 1.4 m unloaded, **35.8 m with 10 kg** | 10.4 m unloaded, 19.6 m with 10 kg |
| Driven dash G | 100 m in 18.58 / 18.60 s, 0 lane exits | no 100 m time, 2 lane exits per driver type (v_max 2.8) |
| Yaw step H (1,2,4,6 m/s) | gain 0.12-0.42, 0 falls | gain 0.14, 0.22, -0.16, -0.25 |
| Command switches I (10 runs) | 0 falls, peak pitch 14 deg | 0 falls, peak pitch 10.7 deg |
| Standing push J (4 runs) | 0 falls at 100 N, **2 falls at 250 N** | same: 0 / 2 |
| turnstop (40 runs each) | 0 falls; 6 m/s stop 2.47 m (0 kg), 1.84 m (10 kg), 1.1 g | 0 falls; but "6 m/s" stops start from ~2.7 m/s (0.62 m) |

###### Not measured / not comparable
- SAFE's claimed advantages (30/30 driver courses, suite gate pass, torque rule) were NOT reproduced here; not run: hidden gate course, driver courses, torque-ratio time, forward-mounted payload stop, more seeds.
- SAFE stop rows are not stops from speed (it cannot reach 6 m/s). SAFE under the hybrid's +-45 clip was not run.
- Seed 0 only; differences of a few percent are not resolved.

###### Phase 0 decision (plan rule)
In this matrix SPRINT is not worse than SAFE in any measured region (falls equal: 2/4 at 250 N both; every speed, bump,
payload, dash number is higher or equal). SAFE's only better numbers: hands-off lateral drift (10.4 / 19.6 m vs 1.4 / 35.8 m, mixed;
both bad with 10 kg) and short stops, which are short because SAFE is slow. By the plan's rule this says: **no two-network
hybrid to build yet; go to phase 1 (SPRINT + heading hold).** Conditional on the unmeasured rows above.
Finding the plan did not have: SPRINT's 10 kg hands-off drift is 35.8 m (plan quoted only the 1.4 m unloaded figure).


#### Source: `RESULT_phase1.md`

##### T19 phase 1 - SPRINT (BTs3) + heading hold (16 Nov 2026, 20:09-20:20)

Files: `work/runs/t19/h0/k<k>_i<i>/` (exports + probes), `work/runs/t19/scan.sh`, `equiv.py`, `trace_y.py`.
Hold = `cpg.yaw_hold` inside `export_gait.py` (non-learned, A2 applies). It engages only while |wz command| < 0.02 and
v_ref > 0.5, so a steering driver overrides it. Organisers' physics, policy reset on, probes F G H. Gate course NOT used.

###### Checks
- Re-export of `candidates/BTs3` ckpt at yaw 0/0 vs the current `final.pt`: max |output diff| 0 over 2000 random steps (equiv.py). Same ckpt file confirmed (cmp).
- **Seeds 0 and 1 gave identical numbers in every row: the evaluator is deterministic here, so each config is ONE sample, not two.**

###### Scan (hands-off 100 m lateral offset, signed metres; no hold: 1.41 m unloaded, 35.81 m with 10 kg)
| k \ i | i=0 (0 kg / 10 kg) | i=0.25 | i=0.5 |
|---|---|---|---|
| 0.5 | -4.56 / 7.52 | -5.90 / -0.86 | -4.85 / -1.49 |
| 1.0 | -4.78 / 3.46 | -5.31 / -0.65 | -5.24 / -1.08 |
| 2.0 | -6.18 / 1.30 | -4.51 / -0.51 | -4.46 / -1.10 |

Other rows, all 9 configs: 0 falls in F/G/H; driven 100 m 18.56-18.62 s (no hold 18.58 / 18.60), 0 lane exits; yaw-step gain
at 1/2/4/6 m/s 0.17-0.18 / 0.18 / 0.40-0.45 / 0.40-0.51 (no hold 0.18 / 0.18 / 0.42 / 0.41): the hold does not fight a commanded turn in this probe.

###### Against the plan's pass line (drift <= 2 m hands-off, every point)
- **10 kg: met for i >= 0.25** (0.5-1.5 m vs 35.8 m); i = 0 not met except k2 (1.30).
- **0 kg: NOT met at any of the 9 points** (4.5-6.2 m vs 1.41 m without the hold): the hold makes the unloaded drift worse.
- Trace (k1.0 i0.25, 0 kg): heading sits at about -2 to -2.6 deg from t = 8 s on and the offset grows to -4.7 m by t = 18 s; with 10 kg it stays within 0.2 m.
  Cause not established (guess: residual heading error left by the launch phase, slowly removed by the integral).
- Not done: carry-over without reset, more BT seeds, no-reset gate (0 falls), turn-in-place. So H0 is NOT a validated candidate yet.

###### Addendum 1b (16 Nov, 20:20-20:30): later engagement of the hold - hypothesis NOT supported
Question: is the unloaded offset caused by the heading estimate going wrong during the launch? Test: hold engages only when
v_ref exceeds 2 / 3 / 4 (private copies in `work/runs/t19/vth/`, live tree untouched; k 1.0, i 0.25; one deterministic run each).
| engage above | y100 0 kg | y100 10 kg | falls (F, G, H) | driven 100 m |
|---|---|---|---|---|
| 0.5 (scan) | -5.31 | -0.65 | 0 | 18.58 s |
| 2 | -5.64 | -1.38 | 0 | 18.58 s |
| 3 | -8.26 | -1.45 | 0 | 18.58 s |
| 4 | -3.99 | -1.61 | 0 | 18.60 s |
No setting gets the unloaded offset near the no-hold 1.41 m. Caveat: the full launch lasts only ~2 s (speed 4 m/s at 1.92 s),
so v_ref > 4 still engages inside the first 2 s; later engagement than that was not tested.
Measured on the 4 m/s variant, 0 kg: the hold's own heading estimate and the true yaw both wander by 1-2 deg during the
whole run and differ by 0.2-1.9 deg (estimate minus true: 0.2 / 0.7 / 1.0 / 0.7 / 0.3 / 0.7 / 1.4 / 1.9 deg at t = 2, 6, 8, 10, 14, 18, 24, 30 s); the estimate does not stay at 0 either.
Inferred (not tested): the hold is an outer loop on a yaw-rate response with measured gain ~0.4 at 4-6 m/s, so it cannot
keep heading within about 1 deg, and at 5.4 m/s a 2 deg error is about 0.2 m/s sideways. Raising k to 2.0 did not help (4.5-6.2 m).
Where this leaves H0: the hold is a trade, not a fix. Loaded drift 35.8 -> about 0.5-1.6 m; unloaded 1.4 -> 4-8 m.
Whether the competition's lanes are loaded or unloaded decides which side wins; that was not checked.

###### Addendum 1c (16 Nov, 20:35-20:45): no policy reset (as the organisers' own scripts run) reverses the unloaded verdict
Hands-off 100 m lateral offset, three consecutive runs in ONE worker without reset (sim seeds 0, 1, 2), unloaded / 10 kg, metres:
| policy | unloaded run 1, 2, 3 | 10 kg run 1, 2, 3 |
|---|---|---|
| BTs3, no hold | 1.41, 15.59, 19.26 | 43.21, 45.28, 48.14 |
| BTs3 + hold k1.0 i0.25 | -5.31, -5.85, -6.04 | -1.58, 0.10, -0.20 |
| BTs3 + hold k2.0 i0.25 | -4.51, -5.88, -5.07 | -1.54, 0.56, 0.29 |
- The 1.41 m of the plain export is the first run only (reset state); carried over, plain BTs3 drifts 15-19 m unloaded. Cause of the growth not investigated (state carried between runs is CPG phase, speed reference, launch latch, last-action history).
- The earlier broader no-reset run of plain BTs3 (F + the other probes in one worker, F came after other tests): 4.27 m unloaded, 48.65 m loaded; other probes within ~0.03 m/s of the reset run; 2 falls, the same two 250 N pushes (rows not in both runs: C and D were not run).
- With the hold the offset is steady run to run (-5.3 / -5.9 / -6.0) and loaded runs end within 1.6 m, but it is still above the plan's 2 m line unloaded.
- Decision (user said unloaded; the user also pointed at the other pipeline's controller, whose deploy.yaml has yaw_k 1.0, yaw_i 0.25 = the same hold): **H0 = BTs3 + hold k1.0 i0.25** (`work/runs/t19/H0_export`), because in the no-reset condition the plain export is worse than the hold even unloaded (worst case 19 m vs 6 m).
- That other pipeline's own README says its low-drift result holds in one MuJoCo run and that its official-suite dash left the lane within metres; copying its controller adds nothing beyond what was tested here.
- Still not done for H0: the no-reset gate with falls, more BT seeds (the deterministic evaluator gives one sample per config), turn-in-place, torque-ratio time.


#### Source: `RESULT_T22.md`

##### T22 · Mapping the Speed Frontier Beyond F3v8_halfbound — Results

Date: 2026-11-20
Control: `work/runs/T21_speed-levers/F3v8_halfbound/` (`t18_B3s2/model_499.pt`)
Promoted Winner: `work/runs/T22_speed-limit/F3v9_vkp_w09/` (`final.pt`, `deploy.yaml`, `agent.yaml`)
Companion `kp=40` Standstill Variant: `work/runs/T22_speed-limit/F3v9_vkp/`
Static-`kp` Boundary Artifacts: `work/runs/T22_speed-limit/F3v9_kpc/`, `work/runs/T22_speed-limit/F3v9_kpc_w11/`

###### 1. Speed-vs-Stability Frontier (130 Single-Process Variants across Scans `f1`–`f6`, `work/runs/T22_speed-limit/frontier.csv`)

Every scan variant ran `probe_t22.py` at `cmd = 7.0` (2 runs: `suite` + `human` seed 0) logging `t_100`, `vx_peak`, `vx_sust` (`4.0..15.0 s`), peak pitch/roll, `min_z`, `self_col`, and non-wheel floor contact steps (`nw_floor`). Control `F3v8_halfbound` on the same probe scored `t_100 = 16.66 s`, `vx_peak = 7.012 / 6.989 m/s`, `vx_sust = 6.559 / 6.547 m/s`, `pitch = 9.34 / 12.11 deg`, `roll = 6.03 / 6.27 deg`, `min_z = 0.341 / 0.317 m`, `self_col = 0`, `nw_floor = 0`.

1. **Productive speed levers above `F3v8_halfbound`**:
   - **Calf PD stiffness `kp_calf`** (`40 -> 58..65`): Alone, raising `kp_calf = 60` (`f3_kpca60`) jumped `vx_peak` from `7.012 -> 7.264 m/s`, `vx_sust` from `6.553 -> 6.651 m/s`, and `t_100` from `16.66 -> 16.48..16.56 s` (`0/2` falls, `nw=0`). Raising thigh stiffness slightly (`kp_thigh = 43..44`, `f2_kpth44`) added peak thrust (`7.059 m/s`).
   - **High-speed calf flexion bias + front crouch (`zdrop_hi = 0.024..0.030`, `calf_bias_hi = -0.05..-0.06`)**: Lowering front nominal height and increasing knee bend during gallop cut `t_100` (`f1_zd30`: `16.50..16.52 s`; `f3_cabias_m10`: `16.56..16.56 s`).
   - **Earlier command remap (`cmd_lo = 4.0, cmd_k = 1.2, cmd_cap = 6.8`)**: Faster transition out of the mid-speed region (`f1_cmdlo40`: `16.60..16.60 s`, `pk = 7.028`, `sust = 6.588`), while staying much cleaner than `cmd_cap = 7.2` on lateral drift and floor clearance when stacked (`f3_syn_g` `nw=0`, `16.36..16.38 s` vs `f3_syn_b` `nw=6`).
   - **Hip + wheel damping balance (`kd_hip = 1.15..1.25`, `wheel_kd = 0.9..1.1`)**: Curbed high-speed lateral drift (`y_max = 0.248..0.304 m`) and kept stopping / payload contacts cleanly at `nw = 0` (`f5_c_wkd11` `16.16..16.22 s`, `sust = 6.768 m/s`; `f5_c_hip125` `16.18..16.22 s`, `pk = 7.411 m/s`; `f6_vkp58_w09_h115` `16.18..16.22 s`, `pk = 7.455 m/s`).
   - **Virtual speed-scheduled `kp_eff` inside TorchScript (`kp_calf_hi = 58`, `kp_thigh_hi = 43`, `v_kp_lo..hi = 4.0..5.2`)**: Preserves `deploy.yaml` `kp = [40, 40, 40, 0]` at standstill, during standing pushes, and below gallop, then adds proportional position feedback `a_out = (kp_eff / kp_dep) * a_nom - ((kp_eff - kp_dep) / (scale * kp_dep)) * q_rel` using `joint_pos_rel` in `obs` (with `ff_hist` updated by `out - raw` so `actor` sees exact `raw` in `last_action`).

2. **Exact Instability, Non-Wheel Scuff, Standing-Push, and Collapse Boundaries**:
   - **Standing-push (`push78`) & `devgate` stiffness wall (static `kp_calf = 58` in `deploy.yaml`)**: Both `F3v9_kpc` and `F3v9_kpc_w11` passed `fastkill` (`0/40`, `0` sc, `0` nw) and `battery` (`0/39`), yet **failed** `push78` (`1/78`, `15.38–19.38 deg` pitch vs `F3v8` `0/78`, `6.20 deg`) and had higher standing creep (`0.387–0.414 m` vs `0.127 m`) plus `devgate` falls (`1/80` and `2/80`). `@diag` single-factor revert on `F3v9_kpc` `('single','left',5)` confirmed `kp_calf = 58 -> 40` restores `fell = 0, pitch = 4.8 deg` (virtual `kp_eff` solves this completely: `F3v9_vkp_w09` passes `push78` `0/78` at `6.11 deg` and `creep = 0.140–0.142 m`).
   - **Hard roll/stall crash (`f4_brk_cap12`: `cmd_cap = 12.0, cmd_k = 7.0`)**: **`1/2` FALL (`roll = 73.65 deg`, `y_max = 2.023 m`)**; excessive command jump stalls launch handover at `3.435 m/s` (`sust = 2.763 m/s`).
   - **Non-wheel floor scuffs (`zdrop_hi` / `calf_bias_hi` / `kd_hip` / `kd_calf` limits)**: `zdrop_hi >= 0.06` (`f3_zd06` `nw=4`, `f3_zd09` `nw=14`), `zdrop_hi = 0.14` (`f4_brk_zd14` `nw=15`, `y_max = 2.298 m`, `pitch = 16.27 deg`, slows to `17.54–17.72 s`), combined `zdrop_hi = 0.027` (`f5_c_zd27` `nw=7`) or `calf_bias_hi = -0.07` (`f5_c_cb07` `nw=1`), `deploy_kd_hip = 0.0` (`f3_hipkd00` `nw=7`, `pitch = 15.37 deg, roll = 13.12 deg`, `16.92–17.14 s`), `deploy_kd_calf = 0.10` @ `kp=60` (`f4_cakd10_60` `nw=4`, `pitch = 15.87 deg`), and `kp_calf_hi = 64` (`f6_vkp64_f3v8kd` `nw=4`).
   - **PD overshoot / frequency / geometry collapse (`0/2` falls, severe slowdown)**: `kp_calf >= 80..140` (`f3_kpca80` `16.92–17.08 s`, `f3_kpca100` `17.40–17.62 s`, `f4_brk_kpca140` `19.78–19.84 s`, `sust = 5.376 m/s`), `kp_thigh = 60..80` (`17.16–17.92 s`), `freq_scale_hi = 1.5..1.8` (`18.14–20.08 s`, `sust = 5.268–5.864 m/s`), `zdrop_hi = -0.02` (`18.52–20.70 s`, `sust = 5.780 m/s`), `rl_rr_split = 0.48` (`17.66–17.74 s`), `hind_zdrop_hi = +0.03` (`17.84–17.88 s`), `thigh_bias_hi = -0.15` (`pitch = 18.70 deg`, `16.94–16.98 s`).

###### 2. Verified Section 9 Progression (`copykit.orgsim`, `@verifier`)

| Candidate | `kp / kd` (`deploy.yaml` + TS) | `dash` 100 m (6r, no reset) | `vx_sust` (m/s) | `vx_peak` (m/s) | `y_max` (m) | `stops` (4r) / nw | `switches` (30r) | `battery` (39r) / `vx_max` | `push78` | `devgate` (`s300, n=40`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `F3v7` (T20) | `kp=40`, `kd=[1,1,1,0.5]` | `0/6`, `17.74..17.90` (med `17.75`) | `6.042..6.052` | `6.599` | `0.620` | `0/4`, `0` | `0/30` | `0/39`, `5.9957` | `0/78` | `7/40` dash, `0/40` stand (`7/80`) |
| `F3v8_halfbound` (T21) | `kp=40`, `kd=[1.0,0.2,0.05,0.8]` | `0/6`, `16.62..16.68` (med `16.65`) | `6.481..6.510` | `7.018` | `0.330` | `0/4`, `0` | `0/30` (`12.97 deg`) | `0/39`, `6.3828` | `0/78` (`6.20 deg`) | `0/40` dash, `0/40` stand (`0/80`) |
| `F3v9_kpc` | `kp=[40,43,58,0]`, `kd=[1.25,0.2,0.05,0.9]` | `0/6`, `16.18..16.26` (med `16.21`) | `6.662..6.704` | `7.411` | `0.333` | `0/4`, `0` | `0/30` (`13.23 deg`) | `0/39`, `6.6181` | **FAIL `1/78`** (`15.38 deg`) | `1/40` dash (`300`), `0/40` stand (`1/80`, `creep 0.387 m`) |
| `F3v9_kpc_w11` | `kp=[40,43,58,0]`, `kd=[1.15,0.2,0.05,1.1]` | `0/6`, `16.16..16.36` (med `16.25`) | `6.600..6.714` | `7.325` | `0.317` | `0/4`, `0` | `0/30` (`14.19 deg`) | `0/39`, `6.6037` | **FAIL `1/78`** (`19.38 deg`) | `2/40` dash, `2/40` exits, `0/40` stand (`2/80`, `creep 0.414 m`) |
| `F3v9_vkp` | `kp=40`, `kd=[1.0,0.2,0.05,0.8]` + TS `vkp` (`3.8..5.0`) | `0/6`, `16.22..16.40` (med `16.31`) | `6.594..6.672` | `7.334` | - | `0/4`, `20` (`v6_10kg`) | `0/30` (`13.10 deg`) | `0/39`, `6.6096` | **`0/78`** (`6.20 deg`) | `1/40` dash (`335`), `0/40` exits (`39/40` fin), `0/40` stand (`1/80`, `creep 0.129 m`) |
| **`F3v9_vkp_w09`** | `kp=40`, `kd=[1.15,0.2,0.05,0.9]` + TS `vkp` (`4.0..5.2`) | **`0/6`, `16.18..16.32` (med `16.23`)** | **`6.628..6.692`** | **`7.455`** | **`0.343`** | **`0/4`, `0`** | **`0/30` (`11.51 deg`)** | **`0/39`, `6.6318`** | **`0/78` (`6.11 deg`)** | `1/40` dash (`307`), `2/40` exits (`37/40` fin), `0/40` stand (`1/80`, `creep 0.142 m`) |

Additional verified checks on **`F3v9_vkp_w09`**:
- Contract & guards: `test_module_guards.py ... 6.5` PASS (`0.00e+00`), `debug_pkl = 0`, `leak_hits = []`, `self_collision_steps = 0` across all `dash`, `stops`, and `switches`.
- `dash` `tau > 0.8`: `max_tot = 17.04 s` / `max_run = 16.62 s`; `switches` `tau > 0.8`: `max_tot = 10.00 s` / `max_run = 10.00 s`, `stop_7to0 = 2.800 m`.
- Hands-off 100 m (`F_handsoff`, single-process): 0 kg `16.32 s`, `y_100 = -1.69 m`; 10 kg `20.12 s`, `y_100 = +3.36 m` (`0` falls).
- 10 kg payload driven dash (2 runs, single-process): `0/2` falls/exits, `t_100 = 20.02..20.08 s`, `vx_peak = 5.746..5.748 m/s`, `vx_sust = 5.325..5.336 m/s`, `self_col = 0`, `nw_floor = 0` (vs `F3v8_halfbound` `20.46..20.50 s`, `vx_peak = 5.613 m/s`, `nw_floor = 3` on seed 1).
- **Final Hidden Gate Course (`seed0=100, n=60`, 6 workers, no reset per worker, `work/runs/T22_speed-limit/verify_F3v9_vkp_w09_gate/verify_summary.json`)**:
  - `dash` (60 runs, seeds `100..159`): falls **`0/60 (<=4.9 %)`** (vs `F3v8_halfbound` `1/60`, `F3v7` `4/60`), lane exits `1/60 (<=7.7 %)` (seed `115`, `lane_exit`), finished `59/60`, `t100_median = 24.54 s`, `stop_dist_median = 1.624 m`.
  - `stand` (60 runs, 4 x 250 N x 0.1 s): falls **`0/60 (<=4.9 %)`**, `creep_median_m = 0.140 m`.
  - Combined (`all`, 120 runs): falls **`0/120 (<=2.5 %)`** (vs `F3v8_halfbound` `1/120 (<=3.9 %)`).

###### 3. Verdict
**PASS / PROMOTE `F3v9_vkp_w09`**: `0/120 (<=2.5 %)` falls on the final hidden gate course (`0/60` dash, `0/60` stand), `0/78 (<=3.8 %)` on `push78`, `0/39` on `battery`, `0/40` on `fastkill`, `1/80` on `devgate` (`1/357` total falls across all verified runs), improving 100 m dash median from `17.75 s` (`F3v7`) -> `16.65 s` (`F3v8_halfbound`) -> **`16.23 s`** (`F3v9_vkp_w09`), peak velocity `6.599 -> 7.018 -> 7.455 m/s` (`+0.437 m/s` over `F3v8_halfbound`, `+0.856 m/s` over `F3v7`), sustained velocity `6.05 -> 6.50 -> 6.69 m/s`, and battery `vx_max` `5.9957 -> 6.3828 -> 6.6318 m/s`, with `0` self-collisions and `0` stop non-wheel floor contacts.


#### Source: `RESULT_F3.md`

##### T19 candidate F3 = B3s2 + heading hold + hand-written input layer (16 Nov 2026, ~21:15)
Files: `work/runs/t19/arms/F3/{final.pt,deploy.yaml,agent.yaml}` (exporter copy `work/runs/t19/export_gait_cmd.py`, env in `exp_arm.sh`).
`deploy.yaml` is the exporter's output for the B3s2 checkpoint, **not edited by hand**. Its `gait:` block records the checkpoint's
original generator values, not the three overrides below (informational block; not checked whether the runtime reads it).
Hand-written, non-learned parts at test (A2 is still unconfirmed): heading hold (yaw_k 1.0, yaw_i 0.25); forward-command remap
above 5.0 (x1.5, saturating at 6.5); trained-range guards (vx >= -0.5, |vy| <= 0.5, |wz| <= 0.5); generator overrides
accel_launch 12 (was 7), accel 4.0 (was 2.5), v_release 3.2 (was 2.5).

###### Measured (organisers' physics, one deterministic evaluator, so each row is one sample)
| Test | B3s2 plain | F3 |
|---|---|---|
| driven 100 m, no reset, 3 runs x 2 drivers, command 6.0 | 18.06-18.26 s | **17.74-17.90 s**; same at raw command 7.0 (cap works) |
| falls / lane exits in those dashes | 0 / 0 | 0 / 0 |
| organisers' battery (the organisers' check tool, 39 runs) | 1 fall (yaw 2.0 rad/s at standstill) | **0 falls**, vx_max 5.996 |
| turn/stop script (40 runs: stops 3 and 6 m/s, 0 and 10 kg) | not run on plain | 0 falls; 6 m/s stop 2.65 m (0 kg) 1.16 g, 0.80 m (10 kg) |
| full probe suite A B C D F G H I J L (78 rows) | - | falls only J 250 N standing push (2 of 4 J rows) |
| no-reset G I J, 3 consecutive seeds | - | falls only J 250 N; max pitch 11 deg |
| peak pitch over the suite | - | <= 11 deg (bumps 10 deg, payload 9 deg) |
| hands-off drift 100 m (A,F) | 122.7 m (0 kg) | 3.8 m (0 kg), 1.2 m (10 kg) |
| peak speed (A at 6.0, seed 0) | 6.38 | 6.54 |

###### Not good / not done
- **Peak 6.68 m/s was not reproduced as a stable number**: plain B3s2 hit 6.68 once at command 7; F3 peaks 6.5 (cap 7.0 variant F3p: 6.48-6.52 and a slower dash, 17.86-18.34 s, so rejected).
- Sideways pushes: 150 N (0.2 s) fine, 200 N+ tips it, standing and at 3 m/s (push_scan, work/runs/t19/push_scan.py, plain hold-only export); 250 N is beyond anything trained.
- Hidden gate course not yet run; no extra seeds possible (evaluator deterministic).


---

### Appendix L. Round-C package: model card and hybrid_gait README


#### Source: `hybrid_gait MODEL_CARD.md`

##### Model card

A single TorchScript policy (`final.pt`) for the 16-joint wheeled quadruped: 360 observations in (a 6-frame history of commands, gyro,
gravity, joint positions and velocities, last action), 16 joint commands out, 50 times a second.
`final.pt` sha256 `c6f12bae609add71eb72514b13fd799a0f44f88c2d247cfef99d30770d519487`,
`final_weights.pt` sha256 `397ee649b7f8ad9060981a16dc21bbb73fdfc4883d3f97aa86853aa9c32b500d`.

###### What it is

One policy, packaged entirely in `final.pt`, made of a **learned part** and a **non-learned part**:

- **Learned:** a 4-layer MLP actor (`420 -> 512 -> 256 -> 128 -> 16`, ELU, `381,840` parameters, `t18_C_fields0`), trained with PPO (`gamma = 0.995`) over `lin_vel_x in [-0.5, 8.0]` m/s with CPG-gated launch transition rewards, closed-loop wheel-lead launch pacing, quadratic (`p = 2`) smoothness scaling, and straight-line lateral/yaw drift penalties.
  `final_weights.pt` holds these actor weights (the actor's state dict).
- **Non-learned:** a stateful CPG gait generator with closed-loop launch wheel-lead capping (`wheel_lead: 1.2`, `b_max: 5.0`, `accel_launch: 7.0`, `v_release: 2.5`) whose output is added to the actor's action, and a small conditioning layer on the command input (heading hold, speed shaping, launch and turn/stop input guards). Nothing is imported at run time.

The policy keeps state between calls (gait phase, amplitude, speed reference, launch latch, heading integral), as declared under `stateful:` in `deploy.yaml`;
reset it between episodes.

###### Deploy

`deploy.yaml` (`schema_version: 2`) declares the 50 Hz (`policy_dt: 0.02`, `decimation: 4`, `sim_dt: 0.005`) contract, 6-frame `term_major_oldest_first` observation layout (`360` dims), and forward command range `lin_vel_x: [-0.5, 8.0]` (`vx_max: 8.0`, `cmd_cap: 8.0`, `b_max: 5.0`, `wheel_lead: 1.2`).
Position gains kp 40 on all leg joints; damping kd 1.0 on leg joints and 0.5 on wheels. Motor limits (`[40, 40, 80, 14]` Nm), scales and clips are unchanged.
Single-thread PyTorch step time (`torch.set_num_threads(1)`, 10,000 steps on Apple M4): `0.52 ms` mean, `0.61 ms` p95, `0.80 ms` p99 (`~5.2 ms` mean / `~8.0 ms` p99 under an assumed 10x Cortex-A76 slowdown vs the `20.0 ms` 50 Hz budget; real Raspberry Pi hardware timing still to be recorded once the Pi is online).

###### Measured in simulation (3 seeds per scenario)

| Test | Result |
|---|---|
| Official `eval_hs_dhav1w.sh` battery (31 flat + 51 multi-terrain rollouts) | 82 / 82 completed with 0 falls; flat `vx_err_rms` 0.121 m/s, `cot` 0.577; terrain `vx_err_rms` 0.189 m/s |
| Forward speed tracking, 1.00-3.00 m/s flat (`envsuite v1.2.2`) | 5.5-17.7 % relative error (`2.00 m/s -> 2.14 m/s`, `3.00 m/s -> 3.17 m/s`), 100 % survival |
| Nominal top speed / dash speed | 4.61 m/s nominal sweep mean; 5.83 m/s mean and 6.23 m/s peak in standing 100 m dash |
| Robust speed under combined stress | 1.75 m/s (overall stress degradation 6.7 %, suite score 57.09) |
| Hands-off standing 100 m dash, empty and 10 kg (3 runs each) | 3/3 crossed empty (`17.79 +/- 0.11 s`, `|lat| 1.32 +/- 0.81 m`) and 3/3 crossed with 10 kg (`31.87 +/- 0.01 s`, `|lat| 2.24 m`), 0 falls, 0 lane exits |
| Scored trial survival across 21 scored `v1.2.2` scenarios | 98.64 % (509 / 516 points; 7 falls total: 4 high-speed stair trials `>= 3.5 m/s` + 3 extreme `2.0` push trials) |
| Vertical drops up to 0.50 m (`stress_drop`) | 12 / 15 passed (0.05, 0.10, 0.20, 0.50 m all 3/3 passed; 2.0 m fails) |

###### Known issues

- **Joint torque:** at moderate and high speeds (`>= 0.50 m/s` and turns), wheel/leg joints can exceed 80 % of available torque for longer than 0.1 s.
- **Low-speed tracking offset (`0.25-0.50 m/s`):** `0.25 m/s` under-tracks at `0.19 m/s`, while `0.50 m/s` slightly over-tracks at `0.75 m/s`.
- **Hands-off 100 m lateral drift under 10 kg payload:** empty 100 m dashes average `1.32 m` offset (`-0.73` to `-2.25 m`), while 10 kg loaded dashes stay inside the `+-2.5 m` lane (`0` lane exits) at `-2.24 m` lateral offset.
- **Extreme lateral pushes (`push_p2_00`):** all pushes up to `1.50` pass (`12 / 12`), while the maximum `2.00` impulse tips the robot (`12 / 15` overall push survival).
- **High-speed stairs and 2.0 m drop:** stairs are not in `C_field`'s training mix — stairs pass up to `3.25 m/s` (`47 / 51` in `terrain_sweep_stairs`, `17 / 17` in `eval_hs_dhav1w.sh <= 2.0 m/s`), but fail above `3.50 m/s` on seed 0 and in `5 / 12` `stress_stairs` step-height trials, and the `2.0 m` vertical drop fails.


#### Source: `hybrid_gait README.md`

##### Sprint gait + hand-written layer for a wheeled quadruped: pipeline, results, simulator wrapper

A record of one experiment: take an existing fast learned gait (a learned residual on top of an open-loop gallop
generator), wrap it in hand-written logic, and measure how fast and how safely it runs in the organisers' physics.
It contains the two final files, the hand-written parts, the simulator wrapper and probes used to measure them,
every script as it was run, and the result tables. It also contains the results that count against the approach.

Date of the work: 16 Nov 2026. Everything below is a single deterministic simulator, mostly one run per row: there are
no confidence intervals unless a "k/n" with a bound is given, and most differences of a few percent are not resolved.

###### 0. Update 20 Nov 2026: new candidate `F3v9_vkp_w09` (now in `submission/`)

Same network weights as `F3v7` (the actor is byte-identical); everything new is in the hand-written layer and the deploy gains.
It was found by mapping 130 variants of the layer (`results/T22/frontier.csv`, notes in `results/RESULT_T22.md`).

| Check (organisers' physics) | `F3v7` | `F3v9_vkp_w09` |
|---|---|---|
| Driven 100 m, 3 runs x 2 drivers, no reset | 17.74-17.90 s | **16.18-16.32 s** (re-checked independently: 16.18-16.32 s, 0 falls, 0 lane exits) |
| Peak / sustained speed | 6.60 / 6.05 m/s | 7.46 / 6.63-6.69 m/s |
| Organisers' 39-run battery | 0 falls | 0 falls |
| Standing 250 N / 0.1 s pushes (78) | 0 falls | 0 falls (peak pitch 6.1 deg) |
| Command switches (30) | 0 falls | 0 falls (11.5 deg) |
| Team-made field course, development seeds (40 dash + 40 stand) | 7 of 80 falls | 1 of 80 falls |
| Team-made field course, gate seeds (60 dash + 60 stand) | 4 of 60 dash falls | 0 of 120 falls (1 lane exit) |
| Driven 100 m with 10 kg | not measured | 20.02-20.08 s, 0 falls |
| Hands-off 100 m, empty / 10 kg | -3.8 to +0.2 m | -1.7 m / +3.4 m lateral |

What changed against `F3v7` (all inside `final.pt` except the damping, which is in `deploy.yaml`):
- **Speed-scheduled stiffness.** Above a speed reference of 4.0-5.2 m/s the joint targets are rescaled so the thigh and calf
  act as if kp were 43 and 58 instead of 40 (`a_out = (kp_eff/kp) * a - ((kp_eff - kp)/(scale*kp)) * q_rel`). Standing and slow
  driving keep kp 40: putting kp 58 straight into `deploy.yaml` was faster too but failed the standing-push test (1 of 78, 15-19 deg pitch).
- **Gallop posture.** Front crouch 0.024 m and calf bias -0.05 rad at high speed.
- **Earlier remap.** Above 4.0 m/s the command is stretched by 1.2 and saturated at 6.8 (was: above 5.0, x1.5, cap 6.5).
  `tests/test_module_guards.py candidates/F3v9_vkp_w09/final.pt 6.8` passes (saturation and all three guards, max difference 0).
- **Damping** kd hip 1.15, thigh 0.2, calf 0.05, wheel 0.9 (was 1, 1, 1, 0.5).

Limits that still apply: the torque rule (80 % of available torque for over 0.1 s) is broken for most of a full-speed dash,
the frozen team suite was **not** re-run on this file, the open question in section 1 about whether hand-written code is
allowed is unchanged, and `tactics/handwritten_layer.py` still documents the `F3v7` layer only; the new pieces are in
`scripts/export_t22.py` (the exporter variant used) and above. Sections 1-7 below are the original `F3v7` record.

###### 1. Read this first: where the candidate stands (F3v7, 16 Nov)

The headline number is a fast flat 100 m: **17.74-17.90 s** (driven, no policy reset between runs, six runs), against
18.06-18.26 s for the checkpoint without the hand-written layer. Two other checks went well:
0 falls in the organisers' 39-run battery, and 0 falls in 78 standing 250 N / 0.1 s pushes.

The team's frozen evaluation suite (23 scenarios x 3 episodes, version 1.2.2) is the closest thing to the real
evaluation that was available, and **it does not support calling the file ready**:

| Frozen suite, `F3v7` | Result |
|---|---|
| Score (team ranking formula) | **53.06**, gate **FAIL** |
| Gate failures | 50, all the same rule: "torque above 80 % of available for more than 0.1 s" (flat command sweep, flat and uneven terrain sweeps, 0.75-3.0 m/s and turns) |
| Speed domain | **0.0**. Reliable speed is 0: the tracking chain fails at command 0.25, 0.5, 0.75, 1.0 and 1.25 m/s (relative error 31, 22, 14, 12, 11 % against a 10 % band; it passes from 1.5 m/s). The standing 100 m dash, run by the suite at a fallback command of 5.0 m/s, ends in a **lane exit in 3 of 3 episodes, empty and loaded** (lateral drift reaches 2.5 m; heading drift 13-17 deg in two empty episodes, 2 deg in the third, about 6 deg loaded) |
| Falls | 9 scored: 7 of 15 push episodes (kick values 1.1 (1 of 3), 1.5 and 2.0 (3 of 3 each); units not verified) and 2 of 51 stairs-sweep episodes; 3 more of 15 in the unscored drop test. Other scored scenarios: no falls |
| Strict deployability check | the policy loads and passes the structure/latency checks; the suite was run with the "allow recurrent state" setting switched on, and I did not test it off |

For reference, the team's earlier plain feed-forward network (no state, no hand-written logic) is recorded in its own
notes as **gate pass, score 72.0, top speed about 2.96 m/s**. In that scoring the speed terms saturate at 3.44 m/s
(the wheel free speed) and anything above 3.61 m/s is flagged, so a faster sprint is worth little there. The scoring
formula is the team's own ("open for the team to change"); it may differ from the organisers' real scoring.

**Also unresolved: whether this kind of file is allowed at all.** The plan assumed that non-learned code inside the
submitted file is allowed (assumption A2 in `results/PLAN.md`, never confirmed). The team's own notes on the
feed-forward candidate say that averaging a network with its mirror and applying a hand-written torque limit "are not
allowed". Nothing in this folder shows that the layers used here (heading hold, command remap, input guards, open-loop
gait generator) are allowed. Do not submit either file before that is confirmed.

###### 2. What is in the folder

`submission/` is the upload-format folder (since 20 Nov: `F3v9_vkp_w09`): `final.pt` (byte-identical to `candidates/F3v9_vkp_w09/final.pt`), `final_weights.pt` (the module's state dict, i.e. the actor weights only, identical to the actor layers of the training checkpoint), `MODEL_CARD.md` (what the policy is, in short, and its known issues; it deliberately leaves out the test-suite results and the tactics, which are in this README and in `results/`), `agent.yaml` and `deploy.yaml`. All five files were scanned (text and inside the archives) for names that must not be published.

```
submission/             final.pt, final_weights.pt, MODEL_CARD.md, agent.yaml, deploy.yaml   the upload-format folder (F3v9_vkp_w09)
candidates/F3v9_vkp_w09/ final.pt, deploy.yaml, agent.yaml  the 20 Nov candidate (section 0)
candidates/F3v7/        final.pt, deploy.yaml, agent.yaml   the fast file (command saturates at 6.5 m/s)
candidates/F3v7_cap5/   same three files                    forward command saturates at 5.0 m/s
tactics/handwritten_layer.py   the hand-written parts as plain, readable, tested code
tests/                  unit tests of the layer, and tests that check the real files do what the layer says
sim/                    simulator wrapper, probes, field-course generator, small statistics helper
scripts/                every script of the pipeline as it was run (see section 6)
results/                result notes, plan with its correction, tables, raw files; results/T22/ = 20 Nov frontier scan and gate summary
```

`deploy.yaml` in both candidates is the exporter's output for the checkpoint, with one edit: the declared forward
command range `lin_vel_x` max 6.0 -> 7.0. The motor limits, gains and everything else are untouched.
`final.pt` files had their TorchScript debug files (`*.debug_pkl`, which embed build-machine paths) removed; outputs
were compared before and after on 2000 random steps (max difference 0).

###### 3. The hand-written parts ("tactics")

The learned part is a 420 -> 16 network (6-frame history, term-major layout) plus an open-loop gait generator
(phase oscillator and per-leg offsets, with a launch latch) whose output is added to the network's action. Around it,
`tactics/handwritten_layer.py` documents four hand-written pieces:

1. **Heading hold.** Estimates heading rate from the gyro and the gravity vector (it inverts the Euler kinematics),
   integrates it while the driver is not steering and the gait is running, and writes `-k*psi - ki*integral(psi)`
   (k = 1.0, ki = 0.25, clamped at 0.6 rad/s) into the yaw-rate command the network sees. It gives way to the driver as soon as the yaw
   command is non-zero.
2. **Forward remap and cap.** Above 5.0 m/s the command is stretched by 1.5 and saturated at 6.5 (`F3v7`), or
   saturated at 5.0 (`F3v7_cap5`). 6.5 was the measured optimum for the flat dash; commanding more is slower.
3. **Input guards.** Reverse, lateral and yaw commands are clamped to the ranges the network was trained on
   (vx >= -0.5, |vy| <= 0.5, |wz| <= 0.5). Without this, a standing spin command of 2.0 rad/s made the plain
   checkpoint fall in the organisers' battery.
4. **Three generator values** (launch acceleration 7 -> 12, run acceleration 2.5 -> 4, hand-over speed 2.5 -> 3.2),
   found by scanning one factor at a time and stacking the three that helped.

Measured effect (single runs, flat, organisers' physics):

| Step | Driven 100 m, no reset |
|---|---|
| checkpoint alone | 18.06-18.26 s |
| + heading hold | 18.06-18.28 s (and hands-off drift 122.7 m -> about 4 m) |
| + remap to 6.5 | 17.96-18.10 s |
| + the three generator values | 17.74-17.90 s |

Things that did not work: a later hold engagement (no gain), a stance-widening reflex for sideways pushes (no effect),
a roughness detector from body rates (flat and rough ground look the same, 1.43 vs 1.31 rad/s), frequency/stroke/clearance
changes (equal or worse), a remap above 6.5 (slower). `tests/test_module_guards.py` verifies against the real files that
the saturation and the three guards behave as documented (zero output difference between inputs that differ only above the saturation or outside the guards).

###### 4. Results

###### Flat ground and organisers' battery (candidate `F3v7`; the weights of `F3` are identical)
| Test | Result |
|---|---|
| Driven 100 m, 3 consecutive runs x 2 drivers, no reset | 17.74-17.90 s, 0 falls, 0 lane exits (same at a raw command of 6.0 and 7.0) |
| Organisers' 39-run battery | 0 falls (the checkpoint without the input guards: 1 fall, the 2.0 rad/s standing spin) |
| Stops from 3 and 6 m/s, empty and 10 kg (40 runs) | 0 falls; 6 m/s stop 2.65 m (empty) |
| Command switches (30 runs) | 0 falls, peak pitch 11 deg or less |
| Standing push 250 N for 0.1 s, 4 directions, empty and 12 random 10 kg placements, plus the four-in-a-row sequences | 0 of 78 falls, peak pitch 5 deg or less |
| Hands-off 100 m, 3 runs without reset, empty / 10 kg | lateral offset -3.8 to +0.2 m |
| Peak speed (one run) | 6.54 m/s; sustained about 6.0 m/s |

###### Where it falls (all measured, none hidden)
- **Pushes.** At 100-120 N: 0 falls for 0.1 s and 0.2 s pushes, 15 of 48 falls for 0.5 s pushes (mostly sideways, standing
  and at 3 m/s). Standing 250 N for 0.2 s falls (F3, left and right at 200-350 N, with and without the stance-widening reflex; and the 250 N rows of the probe suite).
- **Team-made field course** (friction patches, 5-10 cm obstacles, a 250 N / 0.1 s side push at 5-9 s, half the runs with 10 kg
  shifted off-centre; a harder test than anything in the problem statement as I was told it): 4 of 60 dashes fell on the gate seeds, 6 of 40 on separate development seeds, 10 of 10 falls loaded.
  In the traced falls the robot was **rolling at 2.9-3.2 m/s** (not galloping) when pushed; falls and speed-at-push are associated (loaded: falls all 2.9-3.2 m/s,
  survivors mean 3.57), not proven causal. `F3v7_cap5` had 0 of 40 on the development seeds (and costs about 1.2 s on the flat dash; caps of 5.5 and 4.0: 3/40 and 0/40, the latter 5 s slower).
  Three of the ten falls did not reproduce in a replay, because the policy state depends on run order.
- **Frozen suite**: see section 1.

Raw files: `results/raw/`. Result notes in order: `RESULT_phase0.md` (skills matrix of the two parent networks),
`RESULT_phase1.md` (heading hold scan, no-reset effect), `RESULT_F3.md` (candidate record, written before the suite finished).
`RESULT_phase0.md` concluded the second parent network (a plain feed-forward policy that is slow but passes the gate) did not need to be included.
**That conclusion was premature**: its test list did not include the gate or the torque rule, which is where the other network wins.

###### 5. The simulator wrapper and how it differs from the team's evaluation toolkit

`sim/copykit/orgsim.py` does not contain a simulator. It imports the organisers' own starter-kit scripts (scene
building, policy runtime, deploy-file handling, DC-motor torque-speed law, observation build with history backfill, PD
torque) through a read-only shadow of the starter kit, and re-runs **their** rollout loop with four additions: a command
that changes over time or comes from a driver; external forces for a duration; a payload placed anywhere on the base
(their loader mounts it at x = y = 0); and extra ground (friction patches, grass-like height fields, obstacle boxes) with
the organisers' contact settings. `sim/copykit/probes.py` is a set of scenario families on top of it (speed sweep, turn,
bumps, payload, hands-off dash, driven dash, yaw step, command switches, pushes, strafe); `gate_course.py` generates the field
course; `eval_reset/` wraps rollouts so the policy's internal state is reset before each one (or not).

Differences from the team's evaluation toolkit (what I read of its documentation and output; not an audit):

| | This wrapper | The toolkit's frozen suite |
|---|---|---|
| Physics | the organisers' starter-kit simulator code, plus our extras | its own simulator for the 23-scenario suite, plus a separate wrapper of the starter-kit sweep (39 runs) |
| What it produces | raw measurements (falls, times, drift, pitch) | gate verdict, a 0-100 score from weighted domains, a reliable-speed chain, videos, a ranking record |
| Scenarios | free: any command schedule, push, payload position, terrain | fixed list with frozen seeds 0-2; results are comparable between teams' runs |
| Policy state between runs | explicit switch (reset or not) | one fixed protocol |
| Torque rule | not checked | strict: more than 0.1 s above 80 % of available torque fails the gate |
| Dash | 1 s stand, full stick (6.0-7.0 m/s), optional lane driver, then stop | standing start, command taken from its reliable-speed chain (5.0 m/s fallback for this policy), lane of +-2.5 m, ends on lane exit; whether a lane driver is used was not verified |
| Pushes | force and duration in N and s | kicks of 0 to 2.0 in its own units (not verified) |
| Determinism | deterministic: one run per configuration | deterministic; 3 episodes per scenario |

The practical consequence: **this wrapper is good at finding out whether something falls and how fast it is, and does
not measure what the gate and the score measure.** The fast, hand-written candidate looked fine here and failed the
suite on exactly the things this wrapper does not check (torque rule, reliable-speed chain, the suite's own dash).
Its own gate-style course is team-made and should not be read as the real test.

###### 6. The pipeline as it was run

Phases follow `results/PLAN.md` (plan, with a dated correction of an assumption about the two parents' deploy files):
phase 0 skills matrix of the parents; phase 1 heading hold on the sprint parent; then, outside the plan's scope after a
request for speed, the remap, input guards, generator values and the robustness checks.

`scripts/` (each was run from a private workspace; paths and settings are placeholders, so adapt before use):
`phase0.sh`, `scan.sh`, `vth.sh` (hold gains and engagement thresholds), `floor.sh`, `gscan.py`, `gscan2.sh` (generator scans),
`exp_arm.sh`, `export_over.py` (exports), `dash_cmd.py`, `push_scan.py`, `push100.py`, `stand250.py`, `fall_trace.py`,
`speed_at_push.py`, `dev_gate.py`, `dev_gate_all.sh` (probes), `strip_debug.py`, `equiv.py`, `equiv2.py`, `rough_stats.py`,
`trace_y.py`, `psi_check.py`, `psi_trace.py` (diagnostics), `drive_f3v7.sh`, `drive_f3v9.sh` (live driving with a gamepad or keyboard).
20 Nov: `export_t22.py` (exporter variant with the speed-scheduled stiffness), `run_scan_t22.py`, `probe_t22.py`, `aggregate_t22.py` (frontier scan).
The exporter that produced the candidates is a private patched copy of the teacher's export script and is not included
(it depends on the private training package); `tactics/handwritten_layer.py` states what it does.

To reproduce the measurements you need: the organisers' starter kit and its tool package (settings in `sim/local.env.example`),
a Python with torch, mujoco, numpy, pyyaml, and the two candidate folders. The training code and checkpoints are not included.

###### 7. Limits of this record
- One deterministic simulator; mostly one run per row; "k/n" values with bounds are quoted where they exist.
- Two numbers (flat dash for the checkpoint alone, the cap-5.5 field course) come from session output without a saved raw file.
- The suite was run once on `F3v7`; `F3v7_cap5` was not run through it.
- Every claim of cause is labelled in the text as measured, associated or inferred; where it does not say, it is inferred.
- Names of people, institutes, the competition, the sponsor and the robot are deliberately absent; module names that carry them are settings.


#### Source: `hybrid_gait deploy.yaml`

```text
schema_version: 2
joint_names:
- FL_hip_joint
- FL_thigh_joint
- FL_calf_joint
- FL_wheel_joint
- FR_hip_joint
- FR_thigh_joint
- FR_calf_joint
- FR_wheel_joint
- RL_hip_joint
- RL_thigh_joint
- RL_calf_joint
- RL_wheel_joint
- RR_hip_joint
- RR_thigh_joint
- RR_calf_joint
- RR_wheel_joint
action_joint_order:
- FL_hip_joint
- FL_thigh_joint
- FL_calf_joint
- FL_wheel_joint
- FR_hip_joint
- FR_thigh_joint
- FR_calf_joint
- FR_wheel_joint
- RL_hip_joint
- RL_thigh_joint
- RL_calf_joint
- RL_wheel_joint
- RR_hip_joint
- RR_thigh_joint
- RR_calf_joint
- RR_wheel_joint
actions:
  Pos_FL:
    kind: position
    joint_names:
    - FL_hip_joint
    - FL_thigh_joint
    - FL_calf_joint
    scale:
    - 0.125
    - 0.25
    - 0.25
    use_default_offset: true
  Vel_FL:
    kind: velocity
    joint_names:
    - FL_wheel_joint
    scale:
    - 5.0
    use_default_offset: true
    clip:
      FL_wheel_joint:
      - -45.0
      - 45.0
  Pos_FR:
    kind: position
    joint_names:
    - FR_hip_joint
    - FR_thigh_joint
    - FR_calf_joint
    scale:
    - 0.125
    - 0.25
    - 0.25
    use_default_offset: true
  Vel_FR:
    kind: velocity
    joint_names:
    - FR_wheel_joint
    scale:
    - 5.0
    use_default_offset: true
    clip:
      FR_wheel_joint:
      - -45.0
      - 45.0
  Pos_RL:
    kind: position
    joint_names:
    - RL_hip_joint
    - RL_thigh_joint
    - RL_calf_joint
    scale:
    - 0.125
    - 0.25
    - 0.25
    use_default_offset: true
  Vel_RL:
    kind: velocity
    joint_names:
    - RL_wheel_joint
    scale:
    - 5.0
    use_default_offset: true
    clip:
      RL_wheel_joint:
      - -45.0
      - 45.0
  Pos_RR:
    kind: position
    joint_names:
    - RR_hip_joint
    - RR_thigh_joint
    - RR_calf_joint
    scale:
    - 0.125
    - 0.25
    - 0.25
    use_default_offset: true
  Vel_RR:
    kind: velocity
    joint_names:
    - RR_wheel_joint
    scale:
    - 5.0
    use_default_offset: true
    clip:
      RR_wheel_joint:
      - -45.0
      - 45.0
default_joint_pos:
- 0.0
- 0.6499999761581421
- -1.440000057220459
- 0.0
- 0.0
- 0.6499999761581421
- -1.440000057220459
- 0.0
- 0.0
- 0.8700000047683716
- -1.3752800226211548
- 0.0
- 0.0
- 0.8700000047683716
- -1.3752800226211548
- 0.0
init_pos_z: 0.45
stiffness:
- 40.0
- 40.0
- 40.0
- 0.0
- 40.0
- 40.0
- 40.0
- 0.0
- 40.0
- 40.0
- 40.0
- 0.0
- 40.0
- 40.0
- 40.0
- 0.0
damping:
- 1.0
- 1.0
- 1.0
- 0.5
- 1.0
- 1.0
- 1.0
- 0.5
- 1.0
- 1.0
- 1.0
- 0.5
- 1.0
- 1.0
- 1.0
- 0.5
effort_limit:
- 40.0
- 40.0
- 80.0
- 14.0
- 40.0
- 40.0
- 80.0
- 14.0
- 40.0
- 40.0
- 80.0
- 14.0
- 40.0
- 40.0
- 80.0
- 14.0
actuator:
  kind:
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  - dc_motor
  saturation_effort:
  - 40.0
  - 40.0
  - 80.0
  - 14.0
  - 40.0
  - 40.0
  - 80.0
  - 14.0
  - 40.0
  - 40.0
  - 80.0
  - 14.0
  - 40.0
  - 40.0
  - 80.0
  - 14.0
  velocity_limit:
  - 19.0315
  - 19.0315
  - 9.51575
  - 45.0
  - 19.0315
  - 19.0315
  - 9.51575
  - 45.0
  - 19.0315
  - 19.0315
  - 9.51575
  - 45.0
  - 19.0315
  - 19.0315
  - 9.51575
  - 45.0
observations:
- name: velocity_commands
  func: generated_commands
  clip:
  - -100.0
  - 100.0
  params:
    command_name: twist
- name: base_ang_vel
  func: builtin_sensor
  scale: 0.25
  clip:
  - -100.0
  - 100.0
  noise:
    type: GyroNoiseModelCfg
  params:
    sensor_name: robot/imu_ang_vel
- name: projected_gravity
  func: projected_gravity
  clip:
  - -100.0
  - 100.0
  noise:
    type: UniformNoiseCfg
    n_min: -0.05
    n_max: 0.05
- name: joint_pos_rel
  func: joint_pos_rel_without_wheel
  clip:
  - -100.0
  - 100.0
  noise:
    type: UniformNoiseCfg
    n_min: -0.01
    n_max: 0.01
  params:
    biased: true
- name: joint_vel_rel
  func: joint_vel_rel
  scale: 0.05
  clip:
  - -100.0
  - 100.0
  noise:
    type: UniformNoiseCfg
    n_min: -0.5
    n_max: 0.5
- name: last_action
  func: last_action
  clip:
  - -100.0
  - 100.0
- name: pose_commands
  func: generated_commands
  clip:
  - -100.0
  - 100.0
  params:
    command_name: base_pose
policy_dt: 0.02
decimation: 4
sim_dt: 0.005
history_size: 6
history_length: 5
history_layout: term_major_oldest_first
history_backfill_first_frame: true
num_one_step_obs: 60
raw_action_clip: 100.0
pose_command:
  nominal_height: 0.44049
  height_range:
  - 0.0
  - 0.0
  pitch_range:
  - 0.0
  - 0.0
  roll_range:
  - 0.0
  - 0.0
twist_command:
  lin_vel_x:
  - -0.5
  - 8.0
  lin_vel_y:
  - -0.5
  - 0.5
  ang_vel_z:
  - -0.5
  - 0.5
stateful:
  reason: CPG phase, amplitude, speed reference, launch latch; advances once per call
gait:
  delta: 0.14
  clearance: 0.06
  press: 0.01
  freq_scale: 1.25
  coupling: 10.0
  accel: 2.5
  wheel_kd: 0.5
  tau_stance: 3.0
  accel_launch: 7.0
  v_release: 2.5
  tau_launch_f: 3.7
  tau_launch_r: 6.7
  wheel_law: 0.0
  rotary: 2.0
  yaw_k: 1.0
  yaw_i: 0.25
  hip_adduct: 0.2
  hip_abduct: 0.5
  zdrop: 0.0
  stroke: 1.0
  cmd_cap: 8.0
  b_max: 5.0
  wheel_lead: 1.2
vx_max: 8.0
commands:
  vx_max: 8.0
```


---

### Appendix M. Organiser communication: Discord compile (30 Nov) and Aerofreak messages (31 Oct – 3 Dec)


#### Source: `xterra_discord_compiled_2026-11-30.md`

##### xTerra (Inter IIT Tech Meet 15.0 Mid-Prep) — everything from Discord, compiled 30 Nov 2026 23:15 IST
Source: PS Server IIT Tech Meet 15.0 (read-only, account Jarvis = Parth). Channels: #announcement, #xterra_mp1, private team thread IIT_5709. All times IST.
Review-meet PDF: /home/box/shared/xterra-discord/XTerra Robotics Review Meet.pdf

###### 0. TL;DR for team 5709 (latest, 30 Nov)
- Official eval of our new policy (Aerofreak, 30 Nov 16:22, private thread): 5 falls, 6 self-contact rows. Fastest clean peak 9.18 m/s — highest peak of the finished set. Flat now clean incl. both pushes (old policy flipped on flat at 5/6 m/s and failed 150 N push at 5 m/s).
- Must fix: (1) 25° ramp — all 3 falls within 2–3 s from start (standstill tips 152° @3.3 s; vx+6 152° <2 s; vx+11 138° <2 s; thighs on ground) => start-up/holding problem; add 25° terrain with standing + low-speed commands. (2) speed collapse above 8 m/s: cmd 9/10/11 -> peaks 6.79/6.73/6.59 (means ~5.9). (3) clearance at 8 m/s (1.3 cm) and rear-right calf/hip touch at 11 m/s (145 steps, 20 N). (4) 10 kg payload (COM +5,+5,+10 cm): vx+8, +9 flip (180° at 10.2 s / 9.4 s) with self-contact (clearance -1.2 mm, 0.7 mm); payload speeds 4/5/6 cmd -> 3.98/4.98/5.42 vs 5.31/6.45/7.02 unloaded. (5) 15° standstill slides back 0.56 m/s; 15° vx+6 -> 1.72 m/s, vx+11 -> 1.99 m/s; reverse -1 on slopes -> -0.42 (15°), -0.17 (25°).
- Global new rules 30 Nov: mean_action_std in training must go under 0.3; account for actuators not holding peak torque for long (sim2real); final report = research-paper style, LaTeX not required; logs = tensorboard file, or a PDF of the curves if too big; Aerofreak won't add actuator curves to code ("figure it out").
- Evals now daily, 100+ scenarios per team; leaderboard-with-comments promised 29 Nov evening, still not posted as of 30 Nov 23:10.
- No final submission date announced yet.

###### 1. Process / submission (from earlier, up to 22 Nov)
- MP team size 6. Fork from registered GitHub account; give `Mehul0x` read access. Registration was due 5 Nov EoD; doubt form 1 Nov EoD.
- Final format: TorchScript (.pt) + deploy.yaml. Only latest commit counts. ZIP naming `<teamcode>_<companyname>.zip` (Amar Krish, #announcement 11 Nov 17:38 — last #announcement post); files inside follow PS-specific guidelines.
- Final report: ablations + citations, hide personal info; research-paper style (30 Nov); LaTeX not necessary (30 Nov). No page limit given.
- Logs folder: tensorboard file; if too big attach a PDF of the curves (30 Nov 12:41). (Teams said raw logs were 100–150 GB compressed.)

###### 2. Evaluation
- One fall or one self-collision = fail (earlier rule). Online-eval-pass != deployable (that claim was retracted).
- Earlier only 8 scenarios; from 29 Nov "much broader eval", 100+ scenarios per team, evals daily (29 Nov 12:44).
- Eval uses ONLY the posted speed-torque curve (confirmed 23 Nov 14:05). Braking: flip the motoring curve (29 Nov 12:32).
- Sim has low weight; final eval uses dhav1w constants. Sprint + uneven terrain, no stairs. Slopes 15° and 25° and 10 kg payload are in the current eval set (from our report).
- Policy output not clipped, but hardware derates a joint at its limit.
- Leaderboard updates: 5, 10, 13, 21 Nov. Teams >5 m/s by 10 Nov; first 8 m/s on 13 Nov. Nothing since 21 Nov.
- 29 Nov 12:09: post videos of policy in different situations in private thread for review. Our team (Xing-A) did, 29 Nov 20:24, 7 video attachments.

###### 3. Review meet 22 Nov 7 PM (PDF posted by lly 23 Nov 15:01) — judging philosophy
Gate first: policy must look stable/deployable in sim (stable posture, no self-collision, no erratic motion, follows commands). Then ranking on high-speed running + COT (COT from battery power on hardware). Don't worry about rubric: make it stable and smooth, then push speed/COT. Overall good locomotion required, not only top speed. Sim2real checks on hardware too.
Not accepted / penalised:
- Base too low (rear wheels/knees near ground) or too high (COM and front wheels off ground); big height changes while moving; robot should stay near stance height.
- Too much lean/tilt in sideways motion (falls on rocky terrain).
- Wheels tucked in / behind hips; front wheels at or below COM. Keep wheels under the front of the body.
- Hips widening/spreading (raises COT; worse on low friction). Advice: keep hip-side joint at 0.
- Self-collision risk (legs swinging inward, e.g. rear-left; wheels nearly touching at 2/4 m/s). Currently only actual touch counts, but a distance margin may be added.
- Sudden/violent motion on command; big leg use and contact forces when not needed. Smoothness preferred (e.g. ₹5 lakh lidar payload). Slight erraticness at very high speed tolerated; small wobble at command start noted but not disqualifying.
- Poor VX / VY / yaw tracking; yawing during pure VX; drifting at zero command (suggest joint-pos or joint-force penalty for stance). Not tracking VY = can't slow down after a kick. Out-of-range commands can be ignored.
- Flat-out fails: can't stand, slides instead of walking, unstable, yaw that only works due to low friction (tested at higher friction), anything not behaving on hardware.
Keep in mind: avoid nosedive under high acceleration; smooth joint motion (no constant accel/decel); perturbations (kicks/pushes) anytime, even with wheels moving; no stairs; motors derated -> torque drops sharply, don't rely on peak torque; saturation allowed but cut unnecessary power at high speed; distillation is quick, big policy not needed, policy size cap will be shared; hardware run = 100 m track, no FPV, driver runs behind; leg dyno curve shared, wheel curve to follow; sensor history synchronised and length changeable; detailed observation doc to follow.

###### 4. deploy.yaml / observations / policy
- kp, kd, default joint positions may be changed; wheel kd must stay <= 1.5. (kp 40 / kd 1 mentioned in one earlier digest — UNVERIFIED.)
- Don't change action scales, limits, torques, velocities or observations. policy_dt 50 Hz.
- num_one_step_obs must be 60 per example deploy.yaml; privileged info NOT allowed in deploy.yaml; stricter checks (21 Nov).
- Architecture freedom (our thread): 16 Nov "Yes, Yes" to both (a) multiple networks in one .pt with hand-written switching and (b) a learned gating layer. 18 Nov: "as long as your torchscript contains everything, you can do whatever you want; I will just run the torchscript with the info deploy.yaml passes" (answer to Xing-A asking about scripted gait/phase signal, heading-hold controller, fixed output clamps).
- 30 Nov: mean_action_std in training should go under 0.3.

###### 5. Hardware / physics
- Raspberry Pi 4B; inference within 0.02 s; history lengths up to 50 tried; Pi RAM never given (asked 14 Nov, promised "tonight" 16 Nov, never answered). Actor ~1M params OK; true max untested; size cap coming.
- URDF speed limits were wrong. Constants: hip & thigh 19.03, knee 9.52, wheels 45 rad/s.
- Speed-torque (hip/thigh, motoring, no-load, p50 fit): tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), 0 <= w <= 24.3 rad/s. Knee: torque x2, speed /2. Braking = flip motoring curve. Wheel torque curve: still NOT given.
- 30 Nov 15:08: actuator cannot hold peak torque for long — model this in your sim2real gap.

###### 6. Private thread IIT_5709 — full history
Members added 6 Nov 17:50–18:03 by psprivate: Shivank, Sadashi, HelloZen, Lord Neddard, noblehalogen, Xing-A, MasterChief, Jarvis (Parth), VirusInstaller, Hulalala.
- 14 Nov 19:39 Sadashi: asked (1) multiple nets in one .pt with hand-written switching? (2) single net with learned gating? (3) exact hardware + RAM?
- 15 Nov 19:22 HelloZen: max allowable stopping distance after the run? — UNANSWERED.
- 16 Nov 18:34 Jarvis (Parth): "@Aerofreak pls clarify"
- 16 Nov 18:35 & 20:15 Aerofreak: "Yes, Yes, Rpi 4, I will get you these details tonight" (RAM never followed up)
- 17 Nov 21:54 Xing-A: non-learned parts allowed (scripted gait/phase signal, heading-hold controller, fixed output clamps) if bundled in final.pt?
- 18 Nov 10:05 Aerofreak: torchscript-contains-everything = do whatever you want. 10:34 Xing-A: thanks.
- 29 Nov 20:24 Xing-A: latest policy + 7 scenario videos for review.
- 30 Nov 16:22 Aerofreak: full eval report (see section 0; verbatim below).

Verbatim report (30 Nov 16:22): "5709. Fell in 5 scenarios (25° slope 3, 10 kg payload 2). Fastest clean run: 9.18 m/s peak. New policy (re-evaluated 30 Nov). The previous one flipped on flat at 5 and 6 m/s and failed the 150 N push at 5 m/s; flat is now clean, including both pushes. Where it fell: all three on the 25° ramp, and all three within 2 to 3 s: the standstill (tips to 152° at 3.3 s), vx +6 (152° within 2 s) and vx +11 (138° within 2 s), with the thighs on the ground. Flat and the 15° slope are clean. Self-collision: Four rows: the three 25° falls (calf into hip on all four legs, up to 101 N) and flat vx +11.0, a 145-step rear-right calf/hip touch at 20 N without a fall. This is down from 10 rows with the previous policy. Near misses: flat vx +8 at 0.013 m, flat vx +10 at 0.027 m, and 15° vx +11 at 0.027 m. What it does well: the highest peak speed of the finished set. A 5 m/s command peaks at 6.45, 6 at 7.0 and 8 at 9.18 m/s, and it no longer flips on flat. Where it loses points: The speed is not consistent: an 8 m/s command peaks at 9.18, but 9, 10 and 11 give 6.79, 6.73 and 6.59 (means near 5.9), so the response collapses above 8. Ramps: it cannot stand on 25° (the standstill tips), and the 15° standstill slides back at 0.56 m/s. vx +6 delivers 1.72 m/s and vx +11 1.99 m/s on the 15° ramp. Reverse −1 on the slopes delivers −0.42 (15°) and −0.17 (25°). 10 kg payload (COM +5, +5, +10 cm, flat tests): 2 falls, both new: vx +8 and +9 flip over (180° at 10.2 s and 9.4 s), with self-contact (clearance −1.2 mm and 0.7 mm). Speeds are lower everywhere above 3 m/s: 4, 5 and 6 m/s commands peak at 3.98, 4.98 and 5.42 against 5.31, 6.45 and 7.02. What to improve: Make the steep ramp standable: add 25° terrain with standing and low-speed commands. All three falls are within 3 s of the start, so it is a start-up and holding problem, not a climbing one. Fix the response above 8 m/s: commands 9 to 11 fall back to about 6 m/s. Clearance at 8 m/s (1.3 cm) and the rear calf/hip touch at 11 m/s."

###### 7. #xterra_mp1 timeline 22–30 Nov (key posts)
[line omitted by sanitiser: sensitive keyword]
- 23 Nov: speed-torque curve @everyone; L: eval uses this curve only? Aerofreak 14:05 "yes"; lly 15:01 review-meet PDF; L 15:52 asked braking curve.
- 24–28 Nov: many teams chasing leaderboard and private-thread replies; Bob 25 Nov asked braking + wheel torque curves ("submission is very close"); Aerofreak 26 Nov 17:57: eval later, team very busy; LunarForge 28 Nov: logs 100–150 GB compressed?
- 29 Nov: 12:08 broader eval underway, leaderboard w/ comments by evening; 12:09 doubts cleared + post policy videos in private thread; 12:29 codebase update time unknown, 100+ scenarios per team; 12:32 braking = flip motoring curve; 12:44 evals daily; L 19:36/23:00 asked to put actuator curves in code.
- 30 Nov: 02:41 meowzart asks report structure -> 12:39 "research paper style"; 12:41 logs = tensorboard or PDF of curves; 12:41 curves in code: "don't have the time, figure it out"; 12:42 @everyone mean_action_std < 0.3; 15:05 LaTeX not necessary; 15:08 @everyone actuators can't hold peak torque long; 22:49 leaderboard ETA asked, unanswered.

###### 8. Still open / unknown
Final submission deadline; leaderboard update; wheel torque curve; detailed observation doc; policy size cap; Pi RAM; stopping distance; report page limit; distance margin for self-collision.


#### Source: `aerofreak_messages.md`

##### Aerofreak messages — PS server IIT Tech Meet 15.0 (IST)

###### 2026-10-31 12:23:18 IST — xterra_mp1
> Hi,
> I am from xTerra handling this ps
> I understand the confusion regarding the repo
> 
> But this isn't a coding based problem
> You need extensive literature review before you can start to have worthwhile results

###### 2026-11-01 00:27:54 IST — xterra_mp1
> @here Teams have been given access 
> 
> Create your own fork and give the github id Mehul0x access to the fork 
> 
> Don't worry about doubts, I am open to any doubts anytime during the duration of this PS
> 
> Goodluck!

###### 2026-11-01 00:36:25 IST — xterra_mp1
*reply to Ev1lMystery: "Hey @Aerofreak the forking is disabled. Could you please enable it?"*
> that will be done shortly
> you guys should go through the repo in the meantime

###### 2026-11-01 00:42:55 IST — xterra_mp1
> As you guys know there will be a public leader board during the duration of the PS (unrelated to the final eval scoring), to help you with stability analysis
> 
> the first eval from your submissions will happen on 4th Nov (edited)

###### 2026-11-01 00:43:53 IST — xterra_mp1
*reply to Ev1lMystery (forking disabled)*
> I think it's enabled now, check

###### 2026-11-01 00:54:48 IST — xterra_mp1
*reply to his own 'public leader board' message*
> There is no sandbox env needed
> you guys don't need to worry about the policy being able to run on hardware
> 
> Here's the small brief on how we will process the policy:
> So we will use the .pt and the deploy.yaml to convert to a different format, agent.yaml is for sanity checking
> 
> The .pt is useless without the exact architecture it is using so keep your runner.py or any other file involved with the architecture up to date for sure
> 
> We are doing this stability analysis to help you guys know if your policy is stable enough for the robot, this is the same check I use. The only caveat is that this test is also limited, so there will be a sim to real gap, which is for you guys (mostly only during boundary conditions at high speed) to solve. (edited)

###### 2026-11-01 00:57:57 IST — xterra_mp1
> As for the policy size, it still has to be empirically tested as to what the upper cap is. That will be done shortly but you guys can comfortably scale to a million params for the actor

###### 2026-11-01 01:03:43 IST — xterra_mp1
> Also if it isn't obvious, cite your sources, this is a research based PS, treat it like one

###### 2026-11-01 14:55:08 IST — xterra_mp1
*reply to Sadashi (4th EoD commits question)*
> Yes, 4th EOD commits will be considered
> The leader board will be updated by morning

###### 2026-11-01 20:55:03 IST — xterra_mp1
> There are still only 13 forks

###### 2026-11-02 15:56:58 IST — xterra_mp1
*reply to Retardedmonk (no repo access)*
> Dm me the github id

###### 2026-11-04 22:19:13 IST — xterra_mp1
*reply to KP (obstacle courses/stairs?)*
> sprint as I said, some uneven will be tested and that will be very quick

###### 2026-11-04 22:35:22 IST — xterra_mp1
*reply to his own message 'Yes, torchscript, ig I did not go over that part...'*
> @here I have updated the repo, I have added a simple script to generate torchscript, although, you will have to change it's code to generate torchscripts according to your actor
> 
> Please note, the submission folder has changed slightly, go through the readme

###### 2026-11-04 22:35:42 IST — xterra_mp1
*reply to Shivam (update complete codebase in fork?)*
> yes, update the complete code base otherwise it won't be evaluated properly

###### 2026-11-04 23:28:31 IST — xterra_mp1
> guys make sure your deploy.yaml has the correct max speed your policy is trained to

###### 2026-11-05 00:24:57 IST — xterra_mp1
> @everyone only 6 teams have pushed a torchscript
> 6 still have the same unmodified example 
> and 5 have either not made a fork or have not given me access

###### 2026-11-05 01:00:53 IST — xterra_mp1
> leaderboard has been updated

###### 2026-11-05 01:01:26 IST — xterra_mp1
> the repo

###### 2026-11-05 01:01:30 IST — xterra_mp1
> readme

###### 2026-11-06 13:31:20 IST — xterra_mp1
> Reminder to log your experiments properly
> We do want to see ablations in the final technical report even if the experiment failed or had no result
> 
> you should be able to explain what you did for the whole month using those experiments one after the other

###### 2026-11-06 13:33:41 IST — xterra_mp1
> Also I am seeing in model cards that most teams are using Laptop GPUs 
> Please ask your institue for access to better GPUs (desktop or server grade), there will be a huge difference between the speed of training and the amount of num envs you guys can train

###### 2026-11-08 22:50:51 IST — xterra_mp1
> Tomorrow EOD

###### 2026-11-08 22:50:55 IST — xterra_mp1
> Happy Diwali everyone

###### 2026-11-08 22:51:03 IST — xterra_mp1
*reply to plssparemee64_60704 (no repo access yet)*
> You guys will get it tomorrow, don't worry

###### 2026-11-09 13:42:49 IST — xterra_mp1
*reply to knl (can we have transcript of doubt clearing session?)*
> Did you get a transcript?
> I can't make a pdf for all the doubts again, if you guys have any doubts, just ask in the channel

###### 2026-11-09 13:44:22 IST — xterra_mp1
*reply to plssparemee64_60704*
> Invite has been granted

###### 2026-11-09 13:46:20 IST — xterra_mp1
*reply to knl (where will repo link be shared?)*
> your team has been granted access to the repo, fork it and give Mehul0x access
> Also I suggest to hide your personal information, giving away your identity, otherwise the OC might disqualify you

###### 2026-11-10 10:59:11 IST — xterra_mp1
> Leaderboard has been updated

###### 2026-11-10 10:59:14 IST — xterra_mp1
*reply to knl (What level of access to give?)*
> read

###### 2026-11-10 11:00:40 IST — xterra_mp1
> Good to see that multiple teams have crossed the 5m/s mark

###### 2026-11-10 11:52:03 IST — xterra_mp1
*reply to his own 'Leaderboard has been updated'*
> @everyone I updated it again, added a few more cases
> 
> I hope now you guys understand that this is not a simulation based PS

###### 2026-11-10 11:54:53 IST — xterra_mp1
> Manually looking at the team 1960's policy,  I would even fail this one

###### 2026-11-10 12:06:34 IST — xterra_mp1
> even if it falls once
> self collides once, it'a s fail

###### 2026-11-10 12:06:41 IST — xterra_mp1
> and I am just testign 5 cases right now

###### 2026-11-10 12:08:28 IST — xterra_mp1
> PS specs 
> but covers for more real world scenarios

###### 2026-11-10 12:16:00 IST — xterra_mp1
> I don't see a private thread @Amar Krish

###### 2026-11-10 12:22:49 IST — xterra_mp1
> I don't recommend trying to just pass my evals,
> after all they are limited, you will suffer from goodheart's law
> 
> A policy's behaviour is not unique in every scenario, if it looks to be robust, it probably is in every scenario
> 
> When you run your policy, look at if it strikes you with confidence that the robot will remain safe and will keep an expensive payload safe

###### 2026-11-10 12:27:11 IST — xterra_mp1
> would you want this happening on your own robot?

###### 2026-11-10 12:27:38 IST — xterra_mp1
> depends on how much torque/speed it is at when it's at the limit

###### 2026-11-10 12:30:07 IST — xterra_mp1
> Generally on real robots, the safety feature is 
> If the robot has reached a joint limit, it will derate the joint (reduce it's kp) until it goes back into normal working zone

###### 2026-11-10 13:02:36 IST — xterra_mp1
> Currently yes, the script uses from deploy.yaml, I am aware of that, the final evaluation will use the correct configurations(dhav1w constants) by default 
> 
> No, you won't be disqualified for using a different characterization (I am assuming you mean the torque speed) but by default the characterisation(/s) I am using will be used, yes it might not be perfect or depicting actual scenario/hw, but the policy is expected to be robust
> 
> Sim already has a low weightage, focus on getting a good result on hardware

###### 2026-11-10 13:11:12 IST — xterra_mp1
> I don't recommend playing with action scales, unless you really understand what effects it might bring on hw

###### 2026-11-10 13:19:30 IST — xterra_mp1
> yes

###### 2026-11-12 22:42:18 IST — xterra_mp1
> @everyone the leaderboard will get updated by morning

###### 2026-11-12 22:42:42 IST — xterra_mp1
> I will clear the doubts tomorrow

###### 2026-11-13 11:33:58 IST — xterra_mp1
> @everyone the leaderboard has been updated

###### 2026-11-13 11:36:49 IST — xterra_mp1
> I will be taking a review on policies soon
> Explaining how you can analyse behaviour from stability, if a team is okay to any of their policy being analysed in front of everybody, react to this message 
> 
> I won't be getting into the details of arch or training setup, just inference from behaviour in sim

###### 2026-11-13 11:37:38 IST — xterra_mp1
> Great to see our first 8m/s mark 
> Has anyone managed to calculate what the actual limit for the robot might be? Would require some good mechanics

###### 2026-11-13 11:39:00 IST — xterra_mp1
> if a team hasn't had their submission evaluated tag me in the private thread

###### 2026-11-13 11:39:06 IST — xterra_mp1
> I will be resolving the doubts in the 2nd half

###### 2026-11-14 19:09:01 IST — xterra_mp1
*reply to Ag28 (have you run this on the new test cases added in last evaluation?)*
> Yes

###### 2026-11-14 19:16:35 IST — xterra_mp1
> I think I have resolved everyone's doubts for now if I haven't lmk

###### 2026-11-18 10:05:56 IST — IIT_5709 (thread)
> See as long as your torchscript contains everything, you can do whatever you want, I will just run the torchscript with the information that deploy.yaml passes

###### 2026-11-18 10:09:33 IST — xterra_mp1
> If any team was not evaluated in the last submission, lmk

###### 2026-11-18 10:21:59 IST — xterra_mp1
> Also a few pointers
> The policy output won't be clipped, however, if the joints are hitting their limits in hardware, they will be derated, I am not simulating this yet

###### 2026-11-18 10:24:26 IST — xterra_mp1
*One message: the two block-quoted paragraphs are quoted participant questions; the plain text is Aerofreak's own answers*
> 
> Can you please consider using a fixed deploy.yaml for leaderboard evaluations across all IITs? It could differ from the one currently provided and need not be shared with participants, but keeping it consistent across teams is important for meaningful leaderboard comparisons.
> 
> 
> Aerofreak's answer:
>  which part of deploy.yaml?
> If you mean the actuator configurations, that will be fixed
> 
> Will the hardware used on the final testing day have the same specifications as those defined in dhav1w_constants.py, particularly motor top speeds, joint angle limits, and joint velocity limits? I'm referring to differences in hardware specifications, not minor manufacturing variations.
> 
> 
> Aerofreak's answer:
>  Joint angle and joint vel limits will be the same (as designed by the team), if there are some updates regarding the hardware you guys will receive them; and as for minor manufacturing variations, that is the sim2real gap;
> 

###### 2026-11-18 10:42:18 IST — xterra_mp1
> actuator blocks, effort limit,  wheel vel clip, policy_dt; These will be fixed in the final eval
> The ongoing eval is not concerned with the final evaluation so even I am not really concerned with this atm; 
> 
> The stiffness/damping are the kp, kd you train the policy at so I am not really concerned, as I have said, kp 40 and kd 1, we have been using, if you want to experiment/know something else will work better, you are welcome to

###### 2026-11-18 10:42:55 IST — xterra_mp1
> @modiji I think I have already updated that in the fork, kindly pull to the latest changes
> and send me the website link please (edited)

###### 2026-11-18 11:06:58 IST — xterra_mp1
> URDF is wrong
> my bad

###### 2026-11-18 19:42:22 IST — xterra_mp1
*reply to entroπ (What test are you referring to in the 4 point?)*
> A policy needs to run within 0.02s for actual 50Hz control (with other bare minimum stuff running on the robot)
> 
> And there is a limit of RAM on the rpi, teams have a tried upto a history length of 50

###### 2026-11-18 19:52:22 IST — xterra_mp1
> @everyone I will be giving the rudimentary curve for speed torque, actually tested on a dyno.
> 
> This will be for the leg actuators, not the wheel ones

###### 2026-11-18 21:57:10 IST — xterra_mp1
> Rpi 4b

###### 2026-11-21 17:32:49 IST — xterra_mp1
> @everyone 
> 
> τ(ω) = min( 38.71 ,  53.34 − 0.9759·ω − 0.04997·ω² )     0 ≤ ω ≤ 24.3 rad/s
> 
> This is the speed torque curve for the motoring side of leg actuators (hip and thigh), for knee just multiply the torques by two and divide speed by 2
> 
> We don't have data for the braking side yet; The blue dots are actual data points and the orange line is a fit at the p50 points in the data
> 
> You can ignore the physics model.
**Attachment image saved:** images/20261121_1732_xterra_mp1_1.png

###### 2026-11-21 17:33:08 IST — xterra_mp1
> This is no-load of course

###### 2026-11-21 18:20:43 IST — xterra_mp1
> @everyone leaderboard has been updated
> 
> The next evaluation will be monday night, and the evaluations will happen every 2 days now

###### 2026-11-21 18:22:52 IST — xterra_mp1
> [POLL] Behaviour review meet tomorrow 4PM, respond in 8 hours; If you want your policy's behaviour reviewed by me tag me in your thread (will happen publicly on a g meet though) — option 'Yes' 31 votes 100%

###### 2026-11-21 18:27:10 IST — xterra_mp1
> *the poll is for if you want the meet to be held tomorrow (edited)

###### 2026-11-21 19:38:49 IST — xterra_mp1
> @everyone 
> I am noticing that a few teams are using privileged information in deploy.yaml
> 
> Since there is no point in cheating in these evals, I think these are genuine mistakes, I perhaps haven't cleared up enough
> 
> I will be making it stricter from the next time, expect some guidelines soon.
> The num_one_step_obs should be 60
> 
> If you are closesly following the example policy deploy.yaml you shouldn't have any issue with this

###### 2026-11-23 14:05:56 IST — xterra_mp1
*reply (target not captured)*
> yes

###### 2026-11-26 17:57:00 IST — xterra_mp1
> @everyone eval will be done some time later
> And I will clear doubts by tomorrow
> 
> The team is very busy right now
> 
> Thank you for your patience

###### 2026-11-29 12:08:59 IST — xterra_mp1
> @everyone a much broader eval is underwa, the leaderboard will be updated with comments by evening

###### 2026-11-29 12:09:05 IST — xterra_mp1
> doubts will be cleared as well

###### 2026-11-29 12:09:40 IST — xterra_mp1
> In the meanwhile in your private thread, please generate a video of your policy across different situations
> I will give it a review

###### 2026-11-29 12:29:21 IST — xterra_mp1
*reply to u_never_know_me_112 (when will codebase be updated?)*
> Unknown, the code is running, the eval scenarios are 100+ this time per team (edited)

###### 2026-11-29 12:32:59 IST — xterra_mp1
> @everyone torque speed curve will be used in the evaluation
> 
> for the braking you can just flip the motoring curve

###### 2026-11-29 12:44:55 IST — xterra_mp1
*reply to TheHawk (dates for next evaluations)*
> daily now

###### 2026-11-30 12:39:27 IST — xterra_mp1
*reply to meowzart (final report structure?)*
> just do in the style of a research paper

###### 2026-11-30 12:41:32 IST — xterra_mp1
*reply to sushi (what to include in logs)*
> the tensorboard file; if that is too big, just attach a pdf of the curves one will be looking at in general

###### 2026-11-30 12:41:49 IST — xterra_mp1
*reply to L (update actuator curves in the code)*
> sorry, don't have the time, need you guys to figure it out for now

###### 2026-11-30 12:42:13 IST — xterra_mp1
> @everyone make sure your mean_action_std in training goes under 0.3

###### 2026-11-30 15:05:39 IST — xterra_mp1
*reply to u_never_know_me_112 (is LaTeX preferred?)*
> Not necessarily

###### 2026-11-30 15:08:49 IST — xterra_mp1
> @everyone 
> 
> I hope you guys are taking into account that an actuator cannot hold peak torque for long in your sim2real gap

###### 2026-11-30 16:22:57 IST — IIT_5709 (thread)
*Report-style message. On the page it is formatted text with bold headings and bullet lists (no table element); rendered here with the same structure. Message had a 👍 x1 reaction.*
> 
> <summary>5709: 5 falls · 6 self-contact</summary>
> 
> 
> 5709.
>  Fell in 
> 5
>  scenarios (25° slope 3, 10 kg payload 2). Fastest clean run: 
> 9.18 m/s peak
> . New policy (re-evaluated 30 Nov). The previous one flipped on flat at 5 and 6 m/s and failed the 150 N push at 5 m/s; flat is now clean, including both pushes.
> 
> 
> Where it fell:
>  all three on the 25° ramp, and all three within 2 to 3 s: the standstill (tips to 152° at 3.3 s), vx +6 (152° within 2 s) and vx +11 (138° within 2 s), with the thighs on the ground. Flat and the 15° slope are clean.
> 
> 
> Self-collision
> 
> 
> 
> Four rows: the three 25° falls (calf into hip on all four legs, up to 101 N) and flat vx +11.0, a 145-step rear-right calf/hip touch at 20 N without a fall. This is down from 10 rows with the previous policy.
> 
> Near misses: flat vx +8 at 
> 0.013 m
> , flat vx +10 at 0.027 m, and 15° vx +11 at 0.027 m.
> 
> 
> 
> What it does well:
>  the highest peak speed of the finished set. A 5 m/s command peaks at 6.45, 6 at 7.0 and 8 at 9.18 m/s, and it no longer flips on flat.
> 
> 
> Where it loses points
> 
> 
> 
> 
> The speed is not consistent:
>  an 8 m/s command peaks at 9.18, but 9, 10 and 11 give 6.79, 6.73 and 6.59 (means near 5.9), so the response collapses above 8.
> 
> 
> Ramps:
>  it cannot stand on 25° (the standstill tips), and the 15° standstill slides back at 0.56 m/s. vx +6 delivers 1.72 m/s and vx +11 1.99 m/s on the 15° ramp.
> 
> Reverse −1 on the slopes delivers −0.42 (15°) and −0.17 (25°).
> 
> 
> 
> 10 kg payload (COM +5, +5, +10 cm, flat tests):
>  2 falls, both new: vx +8 and +9 flip over (180° at 10.2 s and 9.4 s), with self-contact (clearance −1.2 mm and 0.7 mm). Speeds are lower everywhere above 3 m/s: 4, 5 and 6 m/s commands peak at 3.98, 4.98 and 5.42 against 5.31, 6.45 and 7.02.
> 

###### 2026-11-30 16:22:58 IST — IIT_5709 (thread)
> 
> 
> What to improve
> 
> 
> 
> Make the steep ramp standable: add 25° terrain with standing and low-speed commands. All three falls are within 3 s of the start, so it is a start-up and holding problem, not a climbing one.
> 
> Fix the response above 8 m/s: commands 9 to 11 fall back to about 6 m/s.
> 
> Clearance at 8 m/s (1.3 cm) and the rear calf/hip touch at 11 m/s.
> 
> 

###### 2026-12-01 15:08:28 IST — xterra_mp1
*reply to his own '@everyone make sure your mean_action_std in training goes under 0.3'*
> high emphasis on this

###### 2026-12-01 15:08:36 IST — xterra_mp1
> @everyone leaderboard has been updated

###### 2026-12-01 15:59:29 IST — xterra_mp1
> it's updated

###### 2026-12-02 11:14:52 IST — xterra_mp1
*reply to meow (motor model for wheel motors?)*
> Not available

###### 2026-12-02 11:18:33 IST — xterra_mp1
> @everyone since we don't actually have braking side experimental data
> 
> You guys should study theory well and come up with a braking curve, I will not share the braking curve I am using 
> 
> What kind of a braking curve you use changes the sim2real, so instead of optimising for the temp leaderboard, optimize for hw

###### 2026-12-02 14:20:38 IST — xterra_mp1
> @everyone
> I believe most architecures are below this
> 
> policies are 50Hz, so you should be able to conclude about your policy from this
> 
> If you are worried, just distill into smaller (edited)
**Attachment image saved:** images/20261202_1420_xterra_mp1_2.png

###### 2026-12-02 14:21:45 IST — xterra_mp1
*reply to Tony Stark (update leaderboard for today)*
> underway, will take time

###### 2026-12-02 16:26:09 IST — xterra_mp1
*reply to double._.deuce (page limit for final report?)*
> Follow the 3 Cs
> 
> Crisp
> Concise 
> Clear

###### 2026-12-02 16:26:19 IST — xterra_mp1
> I don't want unreadable junk or too much

###### 2026-12-02 16:26:23 IST — xterra_mp1
> Don't be verbose

###### 2026-12-02 16:28:40 IST — xterra_mp1
> Don't generate with opus at all, it's unreadable

###### 2026-12-02 16:28:45 IST — xterra_mp1
*reply to Suiiii77 (when can we expect leaderboard being updated?)*
> As soon as it's done

###### 2026-12-02 16:28:55 IST — xterra_mp1
> Hard to predict

###### 2026-12-02 16:52:19 IST — xterra_mp1
*reply to Bob (novelty ppt vs final ppt)*
> final ppt will include novelty
> 
> you don't need to submit the ppt right away for me, but idk about hte rules set by OCs (edited)

###### 2026-12-02 16:52:33 IST — xterra_mp1
*reply to entroπ ('@Aerofreak Can you check our private thread?')*
> I can't tell which thread

###### 2026-12-02 17:49:42 IST — IIT_5709 (thread)
> I have not yet looked deep into your architecture 
> but I have been told your acrchitecture has problems with deployment

###### 2026-12-02 17:50:03 IST — IIT_5709 (thread)
> Can you explain in layman terms what your policy is and what inputs are going into the policy?

###### 2026-12-02 17:51:25 IST — IIT_5709 (thread)
> @everyone

###### 2026-12-02 17:53:59 IST — IIT_5709 (thread)
> have you guys tried running your policy on an rpi?

###### 2026-12-02 18:26:42 IST — IIT_5709 (thread)
> Measure your runtime on rpi

###### 2026-12-02 18:27:51 IST — IIT_5709 (thread)
> What do you think will happen if you miss a control loop

###### 2026-12-03 11:17:27 IST — xterra_mp1
*reply to sushi ("can we please get the feedback about failed testcases on private channel.")*
> I am inclined to push it directly to GitHub

###### 2026-12-03 14:33:16 IST — xterra_mp1
> @everyone There's a hardware change
> vary your max wheel speed (actual, not no load) between 33 rad/s and 35 rad/s
> 
> incorporating this change should only take 500 iterations or so if done in the right way, just decrease the max speed of the wheel per iteration by some amount

###### Counts
- xterra_mp1: 98
- IIT_5709 (thread): 9


---

### Appendix N. HIL frozen specs: Part A (cases), Part B (factors), organiser parity, setup, from-scratch pipeline


#### Source: `PART_A_SELECT_TEST_CASES.md`

##### Part A — Select test cases

Operator ladder for HIL case selection. Counts checked against the xTerra tree (2026-12-04).  
Physical parameters are **not** chosen here — see [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md).

---

###### 1. What “select test cases” means

```text
suite name / filters
        │
        ▼
ordered list of case ids
        │  (optionally × seeds × profiles)
        │  (optionally + official picks)
        │  (optionally + --randomize episode slots — still case ids)
        ▼
hand off to Part B (build jobs)
```

**You choose which scenarios run.** Part A never sets motor friction, payload kg, etc.

---

###### 2. Primary ladder — seven disjoint stages

| Stage | Suite id | N | Batch (Part B) | Role |
|---:|---|---:|---|---|
| 1 | `stage1_smoke` | **8** | Batch 1 | Cable + policy alive |
| 2 | `stage2_core` | **15** | Batch 2 | Rest of std + HIL ramps |
| 3 | `stage3_command` | **39** | Batch 3 | Command space + gate-only |
| 4 | `stage4_plant` | **63** | Batch 4 | Battery + robustness (known tracks) |
| 5 | `stage5_tracks` | **15** | Batch 4 (reuse) | Rand + terra (unseen / soft) |
| 6 | `stage6_gate6` | **32** | Batch 5 | Gate6 engineering only |
| 7 | `stage7_organiser` | **78** | Batch 5 (reuse) | Organiser bench only |
| | **Ladder total** | **250** | | |

```text
8 + 15 + 39 + 63 + 15 + 32 + 78 = 250
```

```mermaid
flowchart LR
  s1[stage1_smoke_8]
  s2[stage2_core_15]
  s3[stage3_command_39]
  s4[stage4_plant_63]
  s5[stage5_tracks_15]
  s6[stage6_gate6_32]
  s7[stage7_organiser_78]
  ob[official_min_1]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7
  s7 --> ob
```

**Jobs (1 seed × 10 factor sets per batch):** `250 × 10 = 2500` drive jobs, plus **1** official nominal → **2501** standard ladder total.

Toughness is **catalog order**, not case order. Stage 2 still holds `temple_*` and `ramp25_*` (longer than some stage 3 flats). Leave them in stage 2.

###### 2.1 Dedup rule (260 raw → 250 ladder)

Raw drive catalogs sum to **260**. Ten names sit in both `std` and `gate`. The ladder keeps the **`std/`** copy and **drops** these `gate/` duplicates:

`push_5`, `hip_push_5`, `roll_flat_2`, `roll_rough_2`, `rough_6`, `rough_full`, `slip_6`, `slip_full`, `spin`, `turn_5`

Gate-only cases kept in stage 3 (**13**):  
`brake_full`, `hands_off_5`, `hands_off_7`, `hands_off_9`, `hip_push_6`, `peak_full`, `push_2`, `roll_flat_1`, `roll_flat_3`, `roll_rough_1`, `roll_rough_3`, `turn_2`, `turn_8`

Cleaned universe:

```text
23 (std) + 13 (gate-only) + 36 (env) + 27 (bat) + 78 (om) + 36 (rob) + 32 (g6) + 5 (terra) = 250
```

`everything` (raw catalog) remains **260** ids. The **operator ladder** uses the cleaned **250**.

###### 2.2 Stage membership (no overlaps)

| Stage | Case ids |
|---:|---|
| 1 | `std/hold_5`, `std/dash100`, `std/dash100_steer`, `std/regear_7`, `std/hold_7`, `std/push_5`, `std/slip_6`, `std/rough_6` |
| 2 | Remaining `std/*`: `pitch_full`, `rough_full`, `slip_full`, `roll_flat_2`, `roll_rough_2`, `turn_5`, `spin`, `hip_push_5`, `obstacles_15`, `temple_1`, `temple_2`, `temple_24`, `temple_3`, `ramp25_stand`, `ramp25_hold` |
| 3 | All 24 `env/ev_*`; `env/hold_5_t0`, `env/hold_5_nosteer`; 13 gate-only (above) |
| 4 | All 27 `bat/*`; all 36 `rob/*` — **no** rand, **no** terra |
| 5 | All 10 `env/rand_*` (`rand 01`…`rand 10`); all 5 `terra/*` |
| 6 | All 32 `g6/*` only — **no** `om/*` |
| 7 | All 78 `om/*` only — official is **not** in the 78 |

###### 2.3 Why plant vs tracks are separate

| Stage | Contents | Why separate |
|---|---|---|
| 4 plant | bat + rob | Known tracks; CoT / brake / push + payload / mu / push grids |
| 5 tracks | rand + terra | Long / soft / procedural; needs `--extra-tracks --terra`; isolate so a fail here does not bury plant results |

###### 2.4 Track flags

| Stages | Flags | Why |
|---|---|---|
| 1–4 | **neither** | Default / std tracks only |
| 5 | **always** `--extra-tracks --terra` | rand 01–10 + terra soft grounds |
| 6 (full 32) | **both** | S grounds need tracks 13, 14, 25 |
| 6 (flat/rough/small_bumps subset) | neither | tracks 0, 2, 10 only |
| 7 (`om` 78) | **neither** | Organiser `scene` / ramp live in the case spec — not drive-world merge flags |
| 7 official append | **neither** | Official package scenes |

###### 2.5 Batch pairing (Part B)

Batches are reusable condition libraries. Each stage gets **one full batch** (all 10 sets). Do not split a batch across stages. Same `(case_id, set_id)` is never run twice.

| Day | Cases | Factors | Drive jobs |
|---:|---|---|---:|
| 1 | `stage1_smoke` | Batch 1 | 80 |
| 2 | `stage2_core` | Batch 2 | 150 |
| 3 | `stage3_command` | Batch 3 | 390 |
| 4 | `stage4_plant` | Batch 4 | 630 |
| 5 | `stage5_tracks` | Batch 4 (other cases) | 150 |
| 6 | `stage6_gate6` | Batch 5 | 320 |
| 7a | `stage7_organiser` | Batch 5 (other cases) | 780 |
| 7b | `official_min_1` | **none** | **1** |
| | | | **2501** |

`--gate` before promoting = re-run `stage1_smoke` (8), not the old 4-case `quick`.

###### 2.6 Official append (`official_min_1`)

Official is **outside** the 250 and **outside** the 78.

| Component | Count |
|---|---:|
| Organiser cases | 78 |
| Minimum official append | 1 (`--require-ob 1 --ob-pick pi_nominal`) |
| Stage 7 case/set grid | 780 (`78 ×` Batch 5) |
| Official nominal jobs | **1** (once; **not** ×10) |
| Stage 7 day minimum | 781 |

```text
scenario   = official pi_nominal
batch      = none
randomize  = none
overlays   = none   # unless operator explicitly passes --with …
```

Does **not** inherit Day 7a Batch 5. Optional escalation after the 78 pass: `ob-realistic` (25) then `ob-stress` (9) — not required for stage 7 complete. Together they are the 34 rig edges (no shared tag).

---

###### 3. Raw drive inventory (suite `everything` = 260)

| Catalog | Count | Source | Notes |
|---|---:|---|---|
| `std` | **23** | `sim2real_bench/bench_std.py` (21) + HIL extras (2) | Extras: `ramp25_stand`, `ramp25_hold` |
| `gate` | **23** | `sim2real_bench/gate_s2r.py` | All `cases()` — ladder uses 13 gate-only |
| `env` | **36** | `sim2real_env/bench_std.py` + new rand cases | 24 evsweep + 2 diag-only + 10 rand |
| `bat` | **27** | `dark/sf28_full/bench/battery.py` | 33 − 6 names already in std |
| `om` | **78** | `ops_kit/bench/cases.py` | Organiser-style |
| `rob` | **36** | `sim2real-policy/scripts/sweep_robustness.py` | Flat robustness rows |
| `g6` | **32** | `gate6_s2r_launch.build_all_cases()` | L=8 + S=24 |
| `terra` | **5** | hybrid_gait terra soft tracks | Tracks 25–29 |
| **Total drive** | **260** | | Official is separate |

```text
23 + 23 + 36 + 27 + 78 + 36 + 32 + 5 = 260
```

---

###### 4. Catalog detail (appendix)

###### 4.1 `std` (23) — std-2 + HIL ramps

**From `bench_std` (21):**

| Suite | N | Cases |
|---|---:|---|
| `quick` | 4 | `dash100`, `dash100_steer`, `hold_5`, `regear_7` |
| `standard` | 16 | quick + `hold_7`, `rough_full`, `pitch_full`, `slip_full`, `rough_6`, `slip_6`, `roll_flat_2`, `roll_rough_2`, `turn_5`, `spin`, `push_5`, `hip_push_5` |
| `stairs` | 5 | `obstacles_15`, `temple_1`, `temple_2`, `temple_24`, `temple_3` |
| `full` (bench_std) | 21 | standard + stairs |

**HIL extras (2):** `ramp25_stand`, `ramp25_hold`  
**HIL `std` = 23.** Suite `full` = 23 with ramps.

###### 4.2 `gate` (23)

| Kind | Cases |
|---|---|
| run | `rough_full`, `rough_6`, `slip_full`, `slip_6` |
| peak | `peak_full` |
| roll | `roll_flat_1..3`, `roll_rough_1..3` |
| hands | `hands_off_5`, `hands_off_7`, `hands_off_9` |
| turn | `turn_2`, `turn_5`, `turn_8` |
| spin | `spin` |
| brake | `brake_full` |
| push | `push_2`, `push_5`, `hip_push_5`, `hip_push_6` |

Same *names* may exist in `std`; catalog id is `gate/<name>` — separate from `std/<name>`. Ladder drops the 10 duplicates listed in §2.1.

###### 4.3 `env` (36)

| Subset | N | Cases / rule |
|---|---:|---|
| `evsweep` | 24 | `ev_vx_*` (10), `ev_vy_*` (6), `ev_wz_*` (8); **noclip** required |
| diag-only | 2 | `hold_5_t0`, `hold_5_nosteer` |
| `rand` | 10 | tracks `rand 01`…`rand 10` (indices 15–24), cmd `1:2,0`, course scoring |

**Track index map (merged drive world):**

| Index | Name |
|---:|---|
| 0–12 | std tracks |
| 13–14 | ramp 15, ramp 25 |
| 15–24 | `rand 01` … `rand 10` |
| 25–29 | terra soft grounds |

###### 4.4 `bat` (27 unique)

Overlap with std (skipped in catalog): `push_5`, `rough_6`, `slip_6`, `temple_1`, `temple_2`, `temple_3`.

**Kept (27):**  
`brake_4`, `brake_7`, `brake_9`, `brake_9half`, `cot_1`, `cot_2`, `cot_3`, `cot_5`, `field_4`, `field_9`, `gusts_4`, `hills_4`, `hills_9`, `marble_6`, `obst_1.5`, `pitch_6`, `pitch_9`, `push_0`, `push_2`, `push_2r`, `push_9`, `rough_2`, `rough_4`, `rough_9`, `temple_2.4`, `wash_4`, `wash_9`.

###### 4.5 `om` (78)

| Group | N |
|---|---:|
| `om_flat` | 17 |
| `om_ramp` | 8 |
| `om_payload` | 7 |
| `om_push` | 2 |
| `rw` | 7 |
| `ps_friction` | 3 |
| `ps_payload` | 12 |
| `ps_push` | 6 |
| `ps_terrain` | 4 |
| `ps_yaw` | 5 |
| `dash` | 7 |
| **Total** | **78** |

Presets: `om-quick` 23, `om-organiser` 34, `om-ps` 30, `om-dash` 7, `om-all` 78.

###### 4.6 `rob` (36)

| Family | N |
|---|---:|
| payload mass | 8 |
| com_offset | 7 |
| friction | 10 |
| push_force | 8 |
| push_duration | 3 |

Track 0, duration 6 s, push at t=2 s where applicable. Case grids may exceed Part B factor `rand` (e.g. 20 kg / 300 N).

###### 4.7 `g6` (32)

| Group | N | Grid |
|---|---:|---|
| L (launch) | 8 | ideal/realistic × cmd {4,6,9,11}; seed 0 |
| S (s2r) | 24 | hard/delay_x × 6 grounds × 2 (cmd,seed); 10 s |

Grounds → track: flat→0, rough→2, ramp15_up→13, ramp25_up→14, small_bumps→10, soft_ground→25.

###### 4.8 `terra` (5)

Tracks 25–29: soft turf, wet grass, dry sand, mud, mixed soft. Default: 12 s, `cmd "1:2,0"`, steer, kind `run`.

---

###### 5. Official catalog `ob` (not in `everything` / not in 250)

Package builds with `--include-uneven`:

| Mode | Package edges | After B1 drop + `pi_nominal` |
|---|---:|---:|
| full | **42** | **34** |
| quick | **28** | **26** |

| Suite | N | Meaning |
|---|---:|---|
| `ob-realistic` | **25** | 24 kept non-B1 + `pi_nominal` |
| `ob-stress` | **9** | complement of non-B1 |
| `ob-edges` | **34** | all collapsed edges |
| `ob-quick` | **26** | collapsed quick |

B1_latency edges are Mac-only (dropped on the rig). Prefer `--ob-pick pi_nominal` for the minimum append.

---

###### 6. Other named suites (legacy / source catalogs)

| Suite | Cases | Contents |
|---|---:|---|
| `quick` | 4 | std quick (subset of stage 1) |
| `standard` / `stairs` / `full` / `organizer` | 16 / 5 / 23 / 2 | std-2 + HIL ramps |
| `gate` | 23 | raw gate (includes 10 dupes vs std) |
| `evsweep` / `diag` / `rand` | 24 / 2 / 10 | env |
| `bat` / `rob` / `terra` | 27 / 36 / 5 | plant / soft |
| `g6` / `g6-L` / `g6-S` | 32 / 8 / 24 | gate6 |
| `om-*` | 23…78 | organiser presets |
| `ob-*` | 9…34(+N) | official |
| `everything` | **260** | all raw drive catalogs |
| `stage1_smoke` … `stage7_organiser` | 8…78 | **operator ladder** |
| `ladder` | **250** | union of stages 1–7 (cleaned) |

Prefer `stage*` / `ladder` over raw `gate` + `everything` for ordered HIL days.

---

###### 7. Selection pipeline

```text
① Start with suite → list of case_id
② --budget-min M     (optional) seeded shuffle + greedy time pack
③ --require-ob K + --ob-pick TAG,...   (optional) append official ids
④ Expand × --seeds × --profiles       (respect case pin)
⑤ --randomize N      (optional) append N more (case, seed, draw-slot)
⑥ --gate stage1_smoke  (optional) mini-selection first; abort if fail
```

| Knob | Chooses | Manual / auto |
|---|---|---|
| `--suite` | Which named set | **Manual** |
| `--budget-min` | Subset by wall time | **Auto** (seeded) |
| `--ob-pick` | Official tags | **Manual** if `--require-ob` > 0 |
| `--seeds` / `--profiles` | Replications | **Manual** |
| `--randomize` | Extra episode slots | **Auto** case order; factors in Part B |
| `--gate` | Smoke before full | Prefer `stage1_smoke` |

`--require-ob` defaults to **0**. Stage 7 minimum: `--require-ob 1 --ob-pick pi_nominal`.

---

###### 8. Example commands

```bash
# List stage suites / counts
$PY -m ops_kit.hil.catalog list

# Stage 1 smoke (Part B Batch 1 overlays come later)
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage1_smoke --seeds 0 --dry-run

# Full cleaned ladder membership
$PY ops_kit/hil/hil.py bench --policy P.pt --suite ladder --seeds 0 --dry-run

# Stage 7 + official nominal (official once, not × Batch 5)
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage7_organiser --seeds 0 \
  --require-ob 1 --ob-pick pi_nominal --dry-run
```

---

###### 9. Related

- Part B (factors / jobs / 50 sets): [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md)
- Commands: [HIL_CMDS.md](../HIL_CMDS.md)
- Stage membership code: [`catalog.py`](../catalog.py)


#### Source: `PART_B_PHYSICAL_FACTOR_SETS.md`

##### Part B — Build jobs & physical factor sets

Frozen reference for robot/world conditions: registry ranges, resolver rules, and **50 named factor sets** (5 batches × 10).

Case selection is Part A: [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md). Part B never changes which case ids belong to a stage.

---

###### 1. Manual vs random

| Mode | Physical parameters |
|---|---|
| Default bench (no `--randomize`) | **Not random.** Case + profile/realism + `--with` / `--without` |
| Named batch sets | **Manual** `--with` bundles |
| `--randomize N` | **Halton** draws from `rand` (fuzz only; N = valid samples) |
| Official case `world` | From the scenario (+ explicit overlays only if requested) |

**Operator path:** named batches 1→5 with Part A stages. Reserve `--randomize` for a separate fuzz night.

---

###### 2. How a job is built

```text
resolved_job = case_spec + allowed_factor_overlays (+ valid Halton draw)
```

Never mutate `case_spec`. Never apply a full named-set CLI verbatim onto a case that already owns physics.

```text
① case structure (case-owned payload / push / ramp / friction stay here)
② --profile / --realism
③ --with / --without → allowed_factor_overlays
     + wheel implicit-mode pin if W set without mode
④ --randomize (fuzz only): Halton rows that have rand AND are not pinned
⑤ validate fully resolved configuration
⑥ write job.json
```

**`--with` / implicit pins always win over `--randomize`.**

###### What lands in `job.json`

| Block | Content |
|---|---|
| `case` | id, backend, scorer, full spec |
| `seed` / `profile` / `realism` | replication knobs |
| `factors` / `plan` | concrete physical + timing values |
| `draw` | `null` or Halton list (`halton_convention: "1-based"`, `original_halton_index`) |
| `link` | Pi address, `--rig-mode` (default subtract), ports |
| `notes` | e.g. stripped official package timing keys |

---

###### 3. Overlay rule (filtered bundle)

| Catalog | Allowed overlays | Must preserve case-defined |
|---|---|---|
| `rob`, `om`, official | motor, voltage, kp, delays, sensing, `wheel_max_speed` (+ mode) | payload, push, ramp, joint friction |
| Other drive cases | Full named set (ranges + product) | n/a |

Example: Batch 5 set 48 on an organiser ramp case keeps the case’s ramp/payload; only motor / lag / wheel pins overlay.

`rand` bounds `--randomize` and `--with` overlays only. Case catalogs may exceed those ranges (e.g. rob 20 kg / 300 N).

---

###### 4. Registry ranges

Bare `--with NAME` uses **add** (only when the factor is **included** — not a global default). `--randomize` samples **rand**.

| Factor | add | remove | rand |
|---|---:|---:|---|
| motor_strength_global | 0.85× | 1.0 | **[0.80, 1.0]** |
| kp_scale | (set explicitly; bare rare) | — | **[0.80, 1.15]** |
| supply_voltage | — | — | **[0.85, 1.0]** |
| joint_friction | — | — | **[0.0, 0.45]** N·m |
| wheel_friction | — | — | **[0.0, 0.12]** N·m |
| backlash | 0.005 rad | 0.0 | [0.0, 0.01] |
| joint_compliance | 0.0005 rad/N·m | 0.0 | [0.0, 0.001] |
| payload | 10 kg @ (0,0,14) cm | none | kg[0,10], x/y±7 cm, z=14, p_on 0.5 |
| push | 250 N × 0.1 s | none | N[150,270], s=0.1 |
| air_drag | 0.5 | 0.0 | [0.0, 1.0] |
| cable_drag | 3.0 N | 0.0 | [0.0, 6.0] |
| cable_tug | 2.0 N std | 0.0 | [0.0, 4.0] |
| ramp_deg | 10° | 0° | case-driven |
| gyro_noise | — | — | [0.0, 0.1] rad/s |
| gyro_bias | — | — | [0.0, 0.02] rad/s |
| encoder_offset | — | — | [0.0, 0.02] rad |
| frame_drop | — | — | [0.0, 0.06] |
| action_filter | 0.2 | 0.0 | [0.0, 0.4] |
| can_write_ms | 2.0 | 0.0 | [1.0, 4.0] |
| act_lag_ms | — | — | [0.0, 20.0] |
| act_jitter_ms | — | — | [0.0, 4.0] |
| obs_delay_ms | 4.0 | 0.0 | [0.0, 8.0] |
| load_sim | hw | off | auto\|hw\|off |
| **wheel_max_speed** | **34** (when included) | unset → original model | **[33, 35]** rad/s |
| **wheel_speed_mode** | **damp** (when W included without mode) | with W | `{damp, v_nl}` @ 50/50 |

**Hard product constraint** (named sets, `--with`, and Halton — no exceptions):

```text
motor_strength_global × supply_voltage ≥ 0.72
```

Independent floors multiply to `0.80 × 0.85 = 0.68`, so the product rule is required. `0.80 × 0.90 = 0.720` is the minimum voltage that pairs with the motor floor. **0.90 is that pairing, not the BMS cutoff** — BMS UV (~0.83) is why voltage `rand` starts at **0.85**.

Defaults when unset: `motor_strength_global=1.0`, `supply_voltage=1.0`. Do **not** invent a default W.

`--realism eval` ≈ hardware-like preset; set bundles still override.

**RIG:** default `--rig-mode subtract` → physics = REAL + MODEL only; RIG measured, not applied.

---

###### 5. Wheel speed (`wheel_max_speed` + `wheel_speed_mode`)

Two different numbers — never conflate them:

| Symbol | Meaning | Typical value |
|---|---|---|
| Motor no-load `v_nl` | Torque–speed intercept | **45** rad/s on Batches 1–2 and in `damp` mode |
| `wheel_max_speed` W | **Actual** free-spin max | **33–35** (organiser hardware change) |

Both modes solve `14 * (1 - W / v_nl) = 0.2 + b_w * W`:

- **`damp`:** keep `v_nl = 45`, raise `b_w = (14*(1 - W/45) - 0.2) / W`
- **`v_nl`:** keep `b_w = 0.03388889`, lower `v_nl = 14W / (13.8 - b_w*W)`

| W | damp `b_w` | v_nl mode `v_nl` |
|---:|---:|---:|
| 33 | ≈0.107 | ≈36.43 |
| 34 | ≈0.095 | ≈37.64 |
| 35 | ≈0.083 | ≈38.85 |

###### Meaning of `add`

`add` applies only when the factor is **included**. Batches 1–2 leave W **unset** (original wheel model). Batches 3–5 pin W explicitly. Bare `--with wheel_max_speed` → W=34, mode=`damp`.

###### Coupled group

| Operator input | Behaviour |
|---|---|
| Neither set | Leave original wheel model; exclude both from Halton |
| `--without wheel_max_speed` | Also exclude mode; randomize neither |
| `--without wheel_speed_mode` while W set | **Error** |
| `--with wheel_max_speed=W` only | Pin mode=`damp`; mode not redrawn |
| `--with wheel_speed_mode=M` only | **Error** (mode without W) |
| Both `--with` | Both pinned |
| W eligible for randomize | Draw W and mode together (two Halton dims) |

###### Batch 3–5 pins

- Speed **33** on sets 41, 42, 50; **35** on 21, 30; **34** elsewhere  
- Mode by set number: **odd → `damp`**, **even → `v_nl`**

HIL rejects W outside `[33, 35]` before any helper clip.

---

###### 6. Validation

Validate **resolved** values (after profile and `--with`), not CLI args in isolation.

| Check | `--with` | `--randomize` |
|---|---|---|
| Product &lt; 0.72 | Error; print both resolved numbers | Skip index; advance until valid |
| Outside registered range | Error | Same |
| `wheel_max_speed` ∉ [33, 35] when set | Error | Same |
| `wheel_speed_mode` ∉ {damp, v_nl} when set | Error | Same |
| Mode without W | Error | n/a |

###### Halton (`--randomize N`)

N means **N valid** configurations. Index starts at **1** (not 0). Store `halton_convention: "1-based"` and `original_halton_index` in `job.json`.

When the wheel group is eligible:

```text
u_w    = Halton(index, dim_wheel_w)
u_mode = Halton(index, dim_wheel_mode)
W      = 33 + 2 * u_w          # [33, 35)
mode   = damp if u_mode < 0.5 else v_nl
```

---

###### 7. Day plan (with Part A stages)

| Day | Cases | Factors | Jobs |
|---:|---|---|---:|
| 1 | `stage1_smoke` (8) | Batch 1 full | 80 |
| 2 | `stage2_core` (15) | Batch 2 full | 150 |
| 3 | `stage3_command` (39) | Batch 3 full | 390 |
| 4 | `stage4_plant` (63) | Batch 4 full | 630 |
| 5 | `stage5_tracks` (15) | Batch 4 full (other cases) | 150 |
| 6 | `stage6_gate6` (32) | Batch 5 full | 320 |
| 7a | `stage7_organiser` (78) | Batch 5 full | 780 |
| 7b | `official_min_1` | **none** | **1** |
| | | | **2501** |

Batches are reusable libraries. Same `(case_id, set_id)` is never run twice. Pre-gate = `stage1_smoke`, not `quick`.

###### `official_min_1`

```text
scenario   = official pi_nominal
batch      = none
randomize  = none
overlays   = none   # unless operator explicitly passes --with …
```

| Layer | Behaviour |
|---|---|
| Official package timing fields | **Stripped** by rig adapter |
| Explicit HIL `--with act_lag_ms` / … | Applied **after** strip, only if requested |
| Batch 5 timing | **Never** on `official_min_1` |

Optional escalation: `ob-realistic` (25) then `ob-stress` (9).

```bash
# Example: Batch 3 set 25 on stage3_command
SET='--realism eval --with payload=10/0/0/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp'

$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage3_command --seeds 0 \
  --gate stage1_smoke $SET
```

---

###### 8. Fifty factor sets — 5 batches × 10

Notation: `payload=K/X/Y/Z`, `push=N/S`.  
`W#` below means `--with wheel_max_speed=… --with wheel_speed_mode=…` (Batches 3–5 only).

###### Batch 1 — Ideal / smoke (sets 01–10)

No wheel helper (W unset). Use with `stage1_smoke`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 01 | ideal_clean | `--realism off --without model --without payload --without push` |
| 02 | ideal_lpf | `--realism off --with action_filter=0.1` |
| 03 | sense_whisper | `--realism off --with gyro_noise=0.01 --with gyro_bias=0.002` |
| 04 | sense_light | `--realism off --with gyro_noise=0.02 --with encoder_offset=0.002` |
| 05 | delay_tiny | `--realism off --with can_write_ms=1 --with act_lag_ms=2 --with obs_delay_ms=2` |
| 06 | delay_small | `--realism off --with can_write_ms=2 --with act_lag_ms=4 --with obs_delay_ms=3` |
| 07 | motor_nom | `--realism off --with motor_strength_global=1.0 --with kp_scale=1.0` |
| 08 | motor_slight | `--realism off --with motor_strength_global=0.95 --with kp_scale=0.95` |
| 09 | friction_light | `--realism off --with joint_friction=0.1 --with wheel_friction=0.02` |
| 10 | batch1_mix | `--realism off --with can_write_ms=2 --with act_lag_ms=3 --with gyro_noise=0.015 --with action_filter=0.15` |

###### Batch 2 — Light hardware (sets 11–20)

No wheel helper. Use with `stage2_core`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 11 | hw_delay_base | `--realism off --with can_write_ms=2 --with act_lag_ms=6 --with obs_delay_ms=4` |
| 12 | hw_delay_jit | `--realism off --with can_write_ms=2 --with act_lag_ms=6 --with act_jitter_ms=1 --with obs_delay_ms=4` |
| 13 | hw_backlash | `--realism off --with can_write_ms=2 --with act_lag_ms=6 --with backlash --with joint_compliance` |
| 14 | hw_motor_085 | `--realism off --with motor_strength_global=0.85 --with kp_scale=0.9 --with act_lag_ms=6` |
| 15 | hw_friction | `--realism off --with joint_friction=0.3 --with wheel_friction=0.05 --with act_lag_ms=6` |
| 16 | hw_sense | `--realism off --with gyro_noise=0.04 --with gyro_bias=0.008 --with encoder_offset=0.005 --with obs_delay_ms=4` |
| 17 | hw_drop | `--realism off --with frame_drop=0.02 --with action_filter=0.2 --with act_lag_ms=6` |
| 18 | hw_payload_light | `--realism off --with payload=4/0/0/14 --with act_lag_ms=6 --with can_write_ms=2` |
| 19 | hw_payload_side | `--realism off --with payload=5/3/0/14 --with act_lag_ms=6 --with gyro_bias=0.005` |
| 20 | batch2_mix | `--realism off --with can_write_ms=2 --with act_lag_ms=8 --with obs_delay_ms=4 --with backlash --with motor_strength_global=0.9 --with gyro_noise=0.03 --with payload=5/0/0/14 --with load_sim` |

###### Batch 3 — Eval / organiser-like (sets 21–30)

`--realism eval` + wheel pins. Use with `stage3_command`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 21 | eval_plain | `--realism eval --with load_sim --with wheel_max_speed=35 --with wheel_speed_mode=damp` |
| 22 | eval_no_radio | `--realism eval --without rc_link --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 23 | eval_lag15 | `--realism eval --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 24 | eval_obs8 | `--realism eval --with obs_delay_ms=8 --with act_lag_ms=10 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 25 | eval_payload10 | `--realism eval --with payload=10/0/0/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 26 | eval_payload_com | `--realism eval --with payload=8/4/-3/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 27 | eval_push250 | `--realism eval --with push=250/0.1 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 28 | eval_motor_drag | `--realism eval --with motor_strength_global=0.85 --with air_drag --with cable_drag --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 29 | eval_sense_mid | `--realism eval --with gyro_noise=0.06 --with gyro_bias=0.012 --with frame_drop=0.03 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 30 | batch3_mix | `--realism eval --with act_lag_ms=12 --with obs_delay_ms=5 --with payload=8/2/0/14 --with push=200/0.1 --with backlash --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=35 --with wheel_speed_mode=v_nl` |

###### Batch 4 — Harsh compound (sets 31–40)

Use with `stage4_plant` / `stage5_tracks`. Filtered overlay on `rob`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 31 | harsh_delay | `--realism eval --with act_lag_ms=18 --with act_jitter_ms=3 --with obs_delay_ms=7 --with can_write_ms=3 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 32 | harsh_motor | `--realism eval --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 33 | harsh_friction | `--realism eval --with joint_friction=0.45 --with wheel_friction=0.12 --with backlash=0.008 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 34 | harsh_payload | `--realism eval --with payload=10/5/5/14 --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 35 | harsh_push270 | `--realism eval --with push=270/0.1 --with payload=6/0/0/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 36 | harsh_sense | `--realism eval --with gyro_noise=0.08 --with gyro_bias=0.018 --with encoder_offset=0.015 --with frame_drop=0.05 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 37 | harsh_cable | `--realism eval --with cable_drag=5 --with cable_tug=3 --with air_drag=0.8 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 38 | harsh_lpf_drop | `--realism eval --with action_filter=0.35 --with frame_drop=0.04 --with act_lag_ms=14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 39 | harsh_ramp10 | `--realism eval --with ramp_deg=10 --with payload=7/0/0/14 --with act_lag_ms=12 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 40 | batch4_mix | `--realism eval --with act_lag_ms=16 --with obs_delay_ms=6 --with motor_strength_global=0.80 --with kp_scale=0.80 --with payload=10/3/0/14 --with push=250/0.1 --with gyro_noise=0.07 --with backlash=0.008 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |

Set 40: voltage unset → default 1.0 → product 0.80 (legal under default profile). A profile with voltage 0.85 makes `0.80×0.85` fail validation.

###### Batch 5 — Stress / near-edge (sets 41–50)

Use with `stage6_gate6` / `stage7_organiser`. Filtered overlay on `om`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 41 | stress_delay_max | `--realism eval --with act_lag_ms=20 --with act_jitter_ms=4 --with obs_delay_ms=8 --with can_write_ms=4 --with load_sim --with wheel_max_speed=33 --with wheel_speed_mode=damp` |
| 42 | stress_motor_floor | `--realism eval --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with load_sim --with wheel_max_speed=33 --with wheel_speed_mode=v_nl` |
| 43 | stress_friction_max | `--realism eval --with joint_friction=0.45 --with wheel_friction=0.12 --with backlash=0.008 --with joint_compliance=0.0008 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 44 | stress_payload_edge | `--realism eval --with payload=10/7/-7/14 --with motor_strength_global=0.80 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 45 | stress_push_edge | `--realism eval --with push=270/0.1 --with payload=10/0/0/14 --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 46 | stress_sense_max | `--realism eval --with gyro_noise=0.1 --with gyro_bias=0.02 --with encoder_offset=0.02 --with frame_drop=0.06 --with obs_delay_ms=8 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 47 | stress_tether | `--realism eval --with cable_drag=6 --with cable_tug=4 --with air_drag=1.0 --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 48 | stress_ramp25 | `--realism eval --with ramp_deg=25 --with payload=5/0/0/14 --with motor_strength_global=0.85 --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 49 | stress_all_plant | `--realism eval --with motor_strength_global=0.80 --with joint_friction=0.45 --with backlash=0.01 --with payload=10/5/0/14 --with push=250/0.1 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 50 | batch5_nuke | `--realism eval --with act_lag_ms=20 --with obs_delay_ms=8 --with can_write_ms=4 --with act_jitter_ms=4 --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with payload=10/7/7/14 --with push=250/0.1 --with gyro_noise=0.1 --with gyro_bias=0.02 --with frame_drop=0.06 --with action_filter=0.4 --with backlash=0.008 --with cable_drag=6 --with load_sim --with wheel_max_speed=33 --with wheel_speed_mode=v_nl` |

Set 44: same default-voltage note as set 40. Set 49 keeps backlash **0.01** (edge); 43 and 50 use **0.008**.

---

###### 9. Validation appendix — range sweep resolutions

| Set | Old violation | Resolution |
|---:|---|---|
| 32 | kp 0.75; motor×volt 0.80×0.85=0.68 | kp 0.80; supply 0.90 |
| 33 | joint_friction 0.6 | 0.45 |
| 42 | motor 0.75, kp 0.65, supply 0.75 → product 0.56 | motor 0.80, kp 0.80, supply 0.90 |
| 43 | joint 1.0, wheel 0.2, backlash 0.01, compliance 0.001 | 0.45 / 0.12 / 0.008 / 0.0008 |
| 48 | 25° + 10 kg + motor 0.80 | 25° + payload 5 + motor 0.85 |
| 49 | motor 0.75, joint 0.8 | motor 0.80, joint 0.45; backlash stays 0.01 |
| 50 | motor 0.75, kp 0.6, supply 0.75, push 270, backlash 0.01 | motor 0.80, kp 0.80, supply 0.90, push 250, backlash 0.008 |

No other set in 01–50 violates the new ranges under default profiles. `kp_scale=1.15` is randomize high side only.

---

###### 10. Editing / regenerating sets

1. Keep **5 × 10** and increasing toughness.  
2. Stay inside §4 `rand` (or document out-of-range).  
3. Satisfy product ≥ 0.72 on every named set.  
4. Prefer manual `--with` for the ladder; Halton for fuzz only.  
5. Do not put factor bundles into Part A suite membership.

---

###### 11. Randomize mode (optional, not the ladder)

```bash
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage3_command --randomize 40 --master-seed 7
```

Orthogonal to the 50 named sets. `--with` pins win; Halton fills unpinned eligible rows; N valid samples; 1-based indices.

---

###### 12. Related

- Part A (stages / 250 / official_min_1): [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md)  
- Latency: REAL / MODEL / RIG; default RIG subtracted  
- Commands: [HIL_CMDS.md](../HIL_CMDS.md)


#### Source: `ORGANIZER_PARITY.md`

##### Organiser parity checklist

Maps every hardware claim in `dark/organizer_material/` (and the brief / Aerofreak clarifications it points at) onto a HIL flag, report field, or test. The HIL's job is to cover what their public evaluator omits and what the real robot does.

###### Sources

| Path | Role |
|------|------|
| `dark/organizer_material/README.md` | Index into the baseline |
| `dark/xTerra Robotics.pdf` | Challenge brief |
| `dark/README.md` | Starter-kit actuator / stance guidance |
| `dark/xterra_loco/.../dhav1w_constants.py` | Final-eval actuator defaults |
| `dark/scripts/_actuator.py` | Official DC torque-speed law |
| `dark/aerofreak_all.pdf` | Live organiser clarifications |
| `dark/sf28_full/sim/copykit/orgsim.py` | `TILT_FALL = 70°` |
| `imp.txt` | Eval-day notes (surface, RPi 4B, 50 Hz) |

###### Checklist

| Claim | Source | HIL |
|-------|--------|-----|
| Policy 50 Hz / 20 ms budget | brief p.4, imp.txt | Real Pi `compute_ms`; report `over_20ms` |
| Onboard = RPi-class | brief p.4 | `onboard.py` on Pi 4B + `hwload` |
| Legs position / wheels velocity | brief p.4 | orgsim + deploy.yaml |
| RC radio (Flysky / Radiomaster) | brief p.4 | `--rc-link` (eval on) |
| Blind sensing (joints + IMU only) | brief p.4 | sensors path; no vision |
| Surface friction is S2R | brief p.4 | `--surface grass\|marble\|...` |
| Payload ≥ 10 kg | brief p.3 | bench cases; `brief.payload_kg` |
| COM ±7 cm xy, +14 cm z | brief p.4 | s2r profile + `brief.com_*` |
| Lateral push 250 N × 0.1 s | brief p.4 | `push_5` / `hip_push_5` |
| Fall cut at 70° pitch/roll | brief p.5 | `orgsim.TILT_FALL`; report `fall_deg` |
| No self-collisions | brief p.3; Aerofreak 11-10 | `SelfCollisionMonitor`; bench hard-fail |
| Standing start | brief p.5 | `--settle-s 3` under eval |
| Open-ground HW eval | brief p.5 | eval default `--surface grass` |
| Final eval uses dhav1w_constants | Aerofreak 11-18 | `--constants check`; report `constants` |
| Official DC endpoints 40/80/14, 19.03/9.52/45 | dhav1w_constants | `--drive-model official` |
| Measured P50 leg curve | Aerofreak 11-21 | `--drive-model p50` (default) |
| Motors derate on HW | Aerofreak; curves.yaml | `--drive-model derated`, `--thermal-derate` |
| Wheel model not available | Aerofreak 12-02 | `--wheel-model official\|derated`; 45 rad/s flagged PLACEHOLDER |
| Braking = flip motoring (or theory) | Aerofreak 11-29 / 12-02 | `--brake-model mirror\|plateau\|brk60` |
| Joint-limit kp derate on HW, not in his sim | Aerofreak 11-10 / 11-18 | `--kp-derate` (always monitored) |
| Actuator cannot hold peak long | Aerofreak 11-30 | `--thermal-derate` |
| Actuation delay ~ training model | mk9 LAG_PROBS | `--act-lag-ms` / `--act-lag-mode` |
| Per-step act jitter | s2r.py nominal 2 ms | `--act-jitter-ms` |
| Evaluator CRR 0.116 (grass) | mk9/constants.py | `--crr` (eval default 0.116) |
| 25° ramp start-up fails | Aerofreak review of this policy | cases `ramp25_stand`, `ramp25_hold`; suite `organizer` |
| Rolling ceiling 3.44 m/s | dark/README.md | `brief.rolling_ceiling_mps` |
| COT = positive mech work / (m g d) | brief p.5; bench_std | scored by `bench_std.score` on dash logs |

###### Flags (s2r_hil.py)

```bash
--realism eval \
  --drive-model p50|official|derated \
  --wheel-model official|derated \
  --brake-model mirror|plateau|brk60 \
  --constants check \
  --crr 0.116 \
  --act-lag-ms 20 --act-jitter-ms 2 \
  --kp-derate --thermal-derate \
  --ramp-deg 25          # or use cases ramp25_*
```

###### Organiser payload draw

The organiser payload / push draw is applied by **`hil.py`** (`--organiser-payload on`) through
`world_events` + cockpit `organiser_events`. The legacy std-2 `s2r_hil.py bench` path does **not** apply it
unless you opt in the same way. Case-owned payload/push under rob/om/ob always wins over `--without`.

###### Official hardware-readiness cut

`ob-realistic` is the hardware-readiness cut from `official_bench_package/hardware_filter.py` (plus `pi_nominal`
on the rig; B1 tags are dropped). Prefer:

```bash
.mujoco-venv/bin/python ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ob-realistic --gate off --pi <pi-ip>
```

###### Real-Pi A/B (run from Terminal.app, not Cursor's shell)

```bash
# on the Pi
python ops_kit/hil/onboard.py --policy dark/submission/final.pt --listen 0.0.0.0

# preferred: combined front end
.mujoco-venv/bin/python ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --seeds 0 --gate off --pi <pi-ip>

# legacy std-2 entry point (still works)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench --policy dark/submission/final.pt \
  --suite organizer --profiles standard --seeds 0 --realism eval --pi <pi-ip>
```


#### Source: `HIL_SETUP.md`

##### Combined RPi4 HIL

`hil.py` + `onboard.py` score a `policy.pt` (+ `deploy.yaml`) on a real Pi 4.  
**Mac** = body/world · **Pi** = brain. Use **Terminal.app** for Pi SSH.

| | |
|---|---|
| Mac | `xTerra` · `.mujoco-venv/bin/python` · viewer `mjpython` |
| Pi | `~/xterra` @ `<pi-ip>` · `ssh xterra-pi-lan` · `. ~/.xterra_env` · **1** Torch thread |
| Ports | `:47010` sensors · `:47011` targets |

[PART_A](PART_A_SELECT_TEST_CASES.md) · [PART_B](PART_B_PHYSICAL_FACTOR_SETS.md) · [HIL_CMDS.md](../HIL_CMDS.md)

---

###### Modes

Modes are **not** a sequence — pick what you need. Only the [policy ladder](#new-policypt--ladder) is ordered.  
`bench` / `run` / `cockpit` need `onboard.py` listening first.

```mermaid
flowchart TD
  q{"Need?"}
  q -->|suite scores| bench
  q -->|one case or replay| run
  q -->|live HUD| cockpit
  q -->|threads SAFE| rtPi["runtime pi"]
  q -->|latency report| rtRun["runtime run"]
  q -->|wall estimate| rtEst["runtime estimate"]
  q -->|inspect| listFactors["list / factors"]
  q -->|start brain| onboard["onboard.py"]
```

| Mode | Use when | Command |
|------|----------|---------|
| `onboard.py` | Start the Pi brain (required before bench / run / cockpit) | Pi: `onboard.py --policy … --listen 0.0.0.0` |
| `list` | See suites and case counts | `hil.py list` |
| `factors` | Preview resolved Part B factors (no Pi) | `hil.py factors --world drive` |
| `runtime pi` | Check compute budget; unlock gated bench (p99 under 12 ms) | Pi: `hil.py runtime pi … --threads-sweep 1,2,4` |
| `runtime estimate` | Estimate wall time for a suite (no Pi) | `hil.py runtime estimate --suite …` |
| `runtime run` | Post-mortem latency after a bench | `hil.py runtime run --from <stem>.json` |
| `run` | One case, or replay a job with optional viewer | `hil.py run --case` / `--job` |
| `cockpit` | Live stick + tracks + HUD | `mjpython hil.py cockpit` |
| `bench` | Score a suite / stage / official; get PASS/FAIL/RERUN | `hil.py bench --suite …` |

Examples:

```bash
$PY ops_kit/hil/hil.py list
$PY ops_kit/hil/hil.py factors --world drive --realism eval
# Pi: python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1,2,4
# Pi: python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0
$PY ops_kit/hil/hil.py bench --policy "$P" --suite stage1_smoke --batch 1 --seeds 0 \
  --pi <pi-ip> --gate stage1_smoke
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --pi <pi-ip>
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit --policy "$P" \
  --extra-tracks --terra --realism eval --pi <pi-ip>
$PY ops_kit/hil/hil.py runtime run --from ops_kit/runs/hil_bench/<stem>.json
$PY ops_kit/hil/hil.py runtime estimate --suite stage1_smoke --seeds 0
```

Verdicts in `ops_kit/runs/hil_bench/<stem>.md` / `.json` (exit code stays 0 — read the report).  
`RERUN NEEDED` = RIG issue, not policy FAIL.

---

###### New `policy.pt` — ladder

**This** path is ordered. Stop on FAIL / RERUN. **2501** jobs (1 seed × 10 factor sets + official).

```mermaid
flowchart TD
  s0["0 local smoke optional"] --> s1["1 sync"]
  s1 --> s2["2 runtime pi"]
  s2 --> s3["3 onboard"]
  s3 --> a["stage1"]
  a -->|PASS| b["stage2 to 7 + official"]
  a -->|FAIL| stop["stop"]
```

| # | Tests | Command |
|--:|-------|---------|
| 0 | Local load (optional) | `onboard` + `run --case hold_5` @ `127.0.0.1` |
| 1 | Sync | `rsync` · `push_to_pi` |
| 2 | Threads SAFE | Pi: `runtime pi --threads-sweep 1,2,4` |
| 3 | Brain up | Pi: `onboard.py --listen 0.0.0.0` |
| 4 | Cable + alive (8) · 80 | `bench --suite stage1_smoke --batch 1` |
| 5 | Std + ramps (15) · 150 | `bench --suite stage2_core --batch 2` |
| 6 | Command + gate (39) · 390 | `bench --suite stage3_command --batch 3` |
| 7 | Battery + rob (63) · 630 | `bench --suite stage4_plant --batch 4` |
| 8 | Rand + terra (15) · 150 | `bench --suite stage5_tracks --batch 4` |
| 9 | Gate6 (32) · 320 | `bench --suite stage6_gate6 --batch 5` |
| 10 | Organiser + official · 781 | `bench --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal` |

```bash
cd ~/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
P=policies/mine/my_policy.pt
PPI=policies/mine/my_policy.pt
ls "$(dirname "$P")/deploy.yaml"

# 0 optional local smoke
$PY ops_kit/hil/onboard.py --policy "$P" --listen 127.0.0.1 \
  --sensor-port 47010 --target-port 47011 --js none --log '' --duration 120 &
OPID=$!
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --profile off \
  --pi 127.0.0.1 --sensor-port 47010 --target-port 47011
kill $OPID 2>/dev/null; wait $OPID 2>/dev/null || true

# 1 sync
rsync -az "$(dirname "$P")/" "xterra-pi-lan:xterra/$(dirname "$PPI")/"
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh

# 2–3 Pi (Terminal.app)
# . ~/.xterra_env && cd ~/xterra
# sudo systemctl stop xterra-live && pkill -f onboard.py || true
# python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1,2,4
# python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0

# 4–10 Mac
HIL="$PY ops_kit/hil/hil.py bench --policy $P --seeds 0 --pi <pi-ip> --gate stage1_smoke"
$HIL --suite stage1_smoke --batch 1
$HIL --suite stage2_core --batch 2
$HIL --suite stage3_command --batch 3
$HIL --suite stage4_plant --batch 4
$HIL --suite stage5_tracks --batch 4
$HIL --suite stage6_gate6 --batch 5
$HIL --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal
```

Flags: `--with` / `--without` · `--profile` · `--realism` · `--gate off` · `--rig-mode subtract`.  
Product ≥ 0.72. Latency = REAL + MODEL + RIG. More: [HIL_CMDS.md](../HIL_CMDS.md).

---

###### One-time setup

Ethernet `<pi-ip>` ↔ `<pi-ip>`. Stop `xterra-live` before scored HIL.

```bash
.mujoco-venv/bin/python -c "import mujoco, torch, yaml, scipy; print('ok')"
bash ops_kit/rpi4/mac_setup_pi.sh <pi-ip> xterra
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh
ssh xterra-pi-lan 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'
ping -c 2 <pi-ip>
```

| Check | Expect |
|-------|--------|
| onboard | `listening on 0.0.0.0:47010` |
| bench | `Pi [VALID]` · `RIG … NOT applied` |
| threads | p99 under 12 ms |


#### Source: `HIL_PIPELINE_FROM_SCRATCH.md`

##### HIL pipeline from scratch — realism audit

Single audit trail from “what is HIL” through frozen Part A/B and the combined implementation plan.
Authoritative contracts remain [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md) and
[PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md); this file inlines them for review.

**Status:** 2026-12-04. Landed code: `catalog.py` stages, `factor_registry.py`, `hil_factors.py` (Part B),
`factor_sets.py`, `job_build.py`, `hil.py`, `randomize.py`, `runtime.py`, scoring, catalog, official_hil, cockpit.
Items still tagged **Assumed** in the ledger need robot calibration; code for Tasks 0–12 is landed.

---

###### 1. Purpose and how to audit

| Marker | Meaning |
|---|---|
| **Assumption** | Explicit modelling choice (number / formula / source / why) |
| **Formula** | Mathematical definition used by the rig or plan |
| **Audit flag** | Unverified on the real robot — treat as suspect until measured |

| Tag | Meaning |
|---|---|
| **Frozen** | Locked in Part A/B or review lock-ins; do not redesign |
| **Measured** | Observed on this Mac↔Pi rig (or documented organiser number) |
| **Assumed** | MODEL / placeholder until robot calibration |
| **Planned** | Spec exists; code not landed (Task N) |

---

###### 2. System from scratch

**Assumption (Frozen):** Mac = robot body + world (MuJoCo physics, sensors, radio). Pi 4 = onboard brain only
(obs → policy → 16 targets). Physics never runs on the Pi.

**Assumption (Frozen):** Control rate = **50 Hz** (period **20 ms**). Motor/sensor latch on Mac often **200 Hz** (5 ms).

**Landed (Task 8):** UDP **wire v4** on `:47010` (sensors Mac→Pi) and `:47011` (targets Pi→Mac).
Handshake is its **own message** (`policy_sha256`, `threads`, `load_sim`). Sensor and target packet **bytes stay
identical to v3** so Task 2 parity tests still hold.

```text
  Mac (body/world)                         Pi (brain)
  ────────────────                         ──────────
  MuJoCo step 5 ms                         listen :47010
  sensors (+ noise, delay) ── UDP v4 ────► build obs + history
  apply newest targets     ◄── UDP v4 ──── final.pt → 16 targets
  radio / stick cmd        ── (in sensor packet / RC model)
  handshake message        ◄── v4 hello ── policy_sha / threads / load_sim
```

```mermaid
flowchart LR
  macPhys[Mac_MuJoCo]
  macSense[Mac_sensors_radio]
  wireHS[wire_v4_handshake]
  wireIO[wire_v3_identical_IO]
  piOn[Pi_onboard]
  piPol[Pi_policy]
  macPhys --> macSense
  macSense -->|UDP_47010| wireIO
  wireIO --> piOn
  piOn --> piPol
  piPol -->|UDP_47011| wireIO
  wireIO --> macPhys
  piOn --> wireHS
  wireHS --> macSense
```

---

###### 3. Latency REAL / MODEL / RIG

Every latency report must split:

| Part | What | On real robot? |
|---|---|---|
| **REAL** | Pi compute; Pi wake-up + I/O | Yes (measured on Pi) |
| **MODEL** | CAN write, motor-controller cycle, wait for next 5 ms motor frame, fixed delay, sensor age (`obs_delay`) | Assumed until calibrated |
| **RIG** | Ethernet hop + Mac scheduling, Mac stalls, SD logging, wall-clock, held/lost replies | Never on robot |

**Formula (Frozen):** applied delay under default `--rig-mode subtract` =

```text
applied = REAL + MODEL
RIG measured separately; not applied to physics
```

**Assumption (Frozen lock #11):** `MODEL_ms` = **sum of applied MODEL rows** (can_write + act_lag + jitter mean +
obs_delay + motor-frame wait + …), never a hard-coded 4.5.

**Audit flag:** CAN = 2 ms, motor-frame wait ≈ 0–5 ms, default obs_delay = 4 ms are **Assumed** until robot
calibration.

If any RIG part reached the simulated robot → mark **RERUN NEEDED** / understates policy; never count against the
policy.

Sources: `[hil] latency` block, timing JSON, `*_latency.csv`, onboard “Pi time per tick”, `report.json` `pi.latency`.

---

###### 4. Existing HIL stack today

| Module | Role | Key defaults |
|---|---|---|
| `onboard.py` | Pi loop 50 Hz | threads=1 (+cpu aarch64); safety: no sensors 0.1 s / no cmd 0.5 s |
| `controller.py` | sensors → obs → policy → targets | deploy.yaml history |
| `body.py` | envsuite world + radio | `--obs-delay-ms 4`, `--bus-delay-ms 2` |
| `s2r_hil.py` | drive-world HIL run/bench/cockpit | organiser profiles |
| `pacing.py` | PaceClock / SimClockDriver / LinkMonitor | lag re-anchor |
| `sensors.py` | noise, frame drops, HardwareIO | profile `standard` |
| `rclink.py` | modelled RC link | latency / dropout |
| `realism.py` | `--realism off\|eval` | eval turns on hardware-like stack |
| `hwload.py` | Pi cache contention daemons | `--load-sim hw\|off\|auto` |
| `hardware_limits.py` | kp derate, thermal, self-col | organiser claims |
| `envelope.py` | braking curves | mirror / plateau / brk60 |
| `wire.py` | packets | **v4 handshake landed** (Task 8); sensor/target payload v3-identical |

**Assumption (Assumed):** wheel placeholder stall **14 N·m**, no-load **45 rad/s**; CRR **0.116** (grass).
**Assumption (Assumed):** `--act-lag-ms` default under eval from trained `LAG_PROBS`.

---

###### 5. Catalog universe from scratch

**Formula (Frozen):** raw drive total

```text
23 (std) + 23 (gate) + 36 (env) + 27 (bat) + 78 (om) + 36 (rob) + 32 (g6) + 5 (terra) = 260
```

Official is a **third backend**, not in `everything` / `ladder`:

```text
package edges 42 (--include-uneven) → drop B1 → + pi_nominal → 34 rig edges
ob-quick 26; ob-realistic 25; ob-stress 9
```

Envsuite (`es-*`) uses `body.py` / `EnvWorld`, separate from drive 260.

---

###### 6. Part A — how test cases are chosen

Full membership tables: [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md). Summary algorithms:

###### 6.1 Dedup (260 → 250)

Keep `std/<name>`; drop these 10 `gate/` duplicates:
`push_5`, `hip_push_5`, `roll_flat_2`, `roll_rough_2`, `rough_6`, `rough_full`, `slip_6`, `slip_full`, `spin`, `turn_5`.

###### 6.2 Seven stages (disjoint)

| Stage | Suite | N | Batch |
|---:|---|---:|---|
| 1 | `stage1_smoke` | 8 | B1 |
| 2 | `stage2_core` | 15 | B2 |
| 3 | `stage3_command` | 39 | B3 |
| 4 | `stage4_plant` | 63 | B4 |
| 5 | `stage5_tracks` | 15 | B4 reuse |
| 6 | `stage6_gate6` | 32 | B5 |
| 7 | `stage7_organiser` | 78 | B5 reuse |
| | **ladder** | **250** | |

Toughness is **catalog order**, not case duration.

###### 6.3 Track flags

| Stages | Flags |
|---|---|
| 1–4, 7 | neither |
| 5 | always `--extra-tracks --terra` |
| 6 | both when case needs tracks 13/14/25 |

###### 6.4 Day plan jobs

**Formula (Frozen):**

```text
250 cases × 10 factor sets = 2500 drive jobs
+ official_min_1 (once, overlays=none) = 2501
```

###### 6.5 Selection pipeline

```text
① suite → case ids
② optional --budget-min (seeded shuffle, wall ≈ secs × 1.6, 10% margin)
③ optional --require-ob K + --ob-pick
④ × seeds × profiles (respect pin)
⑤ optional --randomize N episode slots
⑥ optional --gate stage1_smoke first
```

**Assumption (Assumed / Audit flag):** wall factor **1.6** is from finalists measurement — re-measure if Mac load changes.

###### 6.6 `official_min_1`

```text
scenario = pi_nominal; batch = none; randomize = none; overlays = none
```

Package timing keys stripped on rig (**Landed Task 6b**).

---

###### 7. Part B — physical assumptions (mathematical)

Full ranges and 50 sets: [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md).

###### 7.1 Precedence (Frozen lock)

```text
1. case_spec (payload / push / ramp / friction / surface / official world keys)
2. --with NAME=V  (last wins)
3. named batch / --set / --realism / --profile
4. Sobol --randomize  (never redraws case_spec or --with pins)
5. defaults
```

`--without payload|push` clears **draws only**; case-owned events stay.

###### 7.2 Job composition

**Formula:**

```text
job = case_spec ⊕ allowed_factor_overlays ⊕ optional_valid_Sobol_draw
```

Plus `execution` block (**Landed Task 5/8**): delay_from, clock, ports, rig_mode, threads, load_sim, policy_sha.

###### 7.3 Product floor

**Formula (Frozen):**

```text
motor_strength_global × supply_voltage ≥ 0.72
```

```text
0.80 × 0.85 = 0.68  → illegal
0.80 × 0.90 = 0.72  → minimum pairing at motor floor
```

**Assumption (Assumed):** BMS UV ≈ 0.83 → voltage rand lo **0.85**. **Audit flag:** confirm BMS cutoff on hardware.

###### 7.4 Wheel solve

**Formula (Frozen):** both modes satisfy

```text
14 * (1 - W / v_nl) = 0.2 + b_w * W
```

- `damp`: fix `v_nl = 45`, solve `b_w`
- `v_nl`: fix `b_w ≈ 0.03388889`, solve `v_nl`

W ∈ **[33, 35]** rad/s when set. Batches 1–2 leave W unset.

**Landed (Task 4):** `resolve_wheel_after_factors` re-solves after `wheel_friction` so free-spin == W.

###### 7.5 Sobol fuzz (**Landed Task 9**)

- Scrambled Sobol (`scipy.stats.qmc`), N = **valid** samples
- Seeds by valid index `i`; raw QMC index `h` advances on reject
- Aux stream `[S, 0xC9]`; attempt cap `max(1000, N*50)`
- Wheel 2-D may keep Part B Halton helper
- `--rand-cmd`: speeds **× s**, secs/t100/deadline **÷ s** for `s ∈ [0.6, 1]`

###### 7.6 Fifty named sets

See Part B §8 (batches 1–5, sets 01–50). Operator path = stages × batches; Sobol is a separate fuzz night.

###### 7.7 Overlay filter

| Catalog | Overlays | Preserve case |
|---|---|---|
| rob, om, official | motor, voltage, kp, delays, sensing, wheel | payload, push, ramp, joint friction |
| other drive | full named set | n/a |

###### 7.8 Named sets (inline reference)

The fifty CLI fragments are frozen in Part B §8. Batches:

| Batch | Sets | Character | Stage pairing |
|---:|---|---|---|
| 1 | 01–10 | Ideal / smoke, no W | stage1 |
| 2 | 11–20 | Light hardware, no W | stage2 |
| 3 | 21–30 | Eval + W pins | stage3 |
| 4 | 31–40 | Harsh compound | stage4–5 |
| 5 | 41–50 | Stress / near-edge | stage6–7a |

---

###### 8. Scoring and verdict

**Landed (Task 7)** — om adapter scores the 78 om cases on the ladder.

| Rule | Spec |
|---|---|
| Torque dwell | fail if any joint > **80%** available torque for > **0.1 s** (`gate_score.py`) |
| Random Wilson gate | only if `N_rand ≥ 16`; else informational |
| Sensitivity | observational; Fisher + Holm; flags only if `N ≥ 100` |
| Rig fault | rerun **that job** ≤ 2×; bench RERUN if unresolved or faults > `max(3, 0.05 n_jobs)` |
| Fixed PASS | rate ≥ `--pass-fixed` (0.9), stairs excluded |
| MODEL in reports | sum of applied MODEL parts |

`pass` = scorer + HIL valid + self-col + not torque_dwell fail. `pass_std2` omits torque dwell for legacy compare.

---

###### 9. Operator day plan

```mermaid
flowchart LR
  s1[stage1_B1]
  s2[stage2_B2]
  s3[stage3_B3]
  s4[stage4_B4]
  s5[stage5_B4]
  s6[stage6_B5]
  s7a[stage7_B5]
  ob[official_min_1]
  gate[gate_stage1_smoke]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7a --> ob
  gate -.-> s1
  gate -.-> s4
```

Pre-gate = `stage1_smoke` (inherits profile/realism/link; **no** batch overlays; **no** parent `--with`).
Needs a fresh `*_threads.json` from `hil.py runtime pi --threads-sweep …` (P0-06); `--gate off` bypasses.

Optional escalation after stage 7: `ob-realistic` (25) then `ob-stress` (9).

---

###### 10. Tasks 0–12 (landed vs planned)

| Task | Status |
|---|---|
| D audit MD | **Landed** (this file; refreshed Task 12) |
| 0 baseline / fixtures | **Landed** |
| 1 s2r overrides + neutral | **Landed** |
| 2 track merge / terra | **Landed** |
| 3 world events / payload precedence | **Landed** |
| 4 factors.yaml + wheel re-solve | **Landed** (YAML + Part B + re-solve) |
| 5 job apply + execution | **Landed** |
| 6b official vendor | **Landed** |
| 6 catalog Case.load | **Landed** (260 / ladder 250 / day 2501) |
| 7 scoring + om adapter | **Landed** |
| 8 hil.py + wire v4 | **Landed** |
| 9 Sobol randomize | **Landed** (Wilson N≥16; Fisher N≥100) |
| 10 cockpit HUD | **Landed** (merged tracks + F7) |
| 11 runtime threads report | **Landed** (sha + deploy_sha + created_at) |
| 12 docs / Pi acceptance | **Landed** (Mac docs); Pi smoke = operator / Terminal.app |

---

###### 11. Assumption ledger

| Item | Value | Tag | Audit |
|---|---|---|---|
| Policy rate | 50 Hz / 20 ms | Frozen | |
| Motor latch | 5 ms | Assumed | flag: confirm on robot MCU |
| CAN write | 2 ms | Assumed | flag |
| obs_delay default | 4 ms | Assumed | flag |
| act_lag eval | LAG_PROBS / up to 20 ms | Assumed | flag |
| Product floor | 0.72 | Frozen | |
| Motor rand floor | 0.80 | Frozen | |
| Voltage rand floor | 0.85 | Frozen | flag: BMS UV |
| Voltage @ motor floor | 0.90 | Frozen | pairing, not BMS |
| W range | [33, 35] rad/s | Frozen | flag: measure free-spin |
| v_nl placeholder | 45 rad/s | Assumed | |
| Stall torque placeholder | 14 N·m | Assumed | |
| Fixed friction in wheel eq | 0.2 N·m | Assumed | interacts with wheel_friction |
| CRR | 0.116 | Measured (organiser grass) | |
| Wall factor | secs × 1.6 | Assumed | flag: re-time |
| Wilson N min | 16 | Frozen | |
| Sensitivity N min | 100 | Frozen | |
| Torque dwell | 0.8 × 0.1 s | Measured (gate_score) | |
| SAFE p99 | < 0.60 × 20 ms | Frozen | |
| Threads default | 1 | Measured (+cpu Pi) | |
| Ladder cases | 250 | Frozen | |
| Day jobs | 2501 | Frozen | |
| Raw drive | 260 | Frozen | |
| Rig fault rerun | ≤2 / job | Frozen | |
| Threads report fresh | <24 h + sha + deploy_sha | Frozen | **Landed** Task 11 |
| Handshake | wire v4 own msg | Frozen | **Landed** Task 8 |
| Fuzz QMC | Sobol scramble | Frozen | **Landed** Task 9 |
| Batch overlays on official_min_1 | never | Frozen | |
| Gate inherits | profile/realism/link only | Frozen | **Landed** Task 8 |

---

###### 12. Sources

- [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md)
- [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md)
- [../README.md](../README.md)
- [../HIL_CMDS.md](../HIL_CMDS.md)
- [RPI4_COMMANDS.md](RPI4_COMMANDS.md)
- [`../catalog.py`](../catalog.py)
- [`../factor_registry.py`](../factor_registry.py)
- Combined plan: `hil_bench_modes_4707dcf3.plan.md` (Cursor plans; do not treat as runtime docs)

---

###### Appendix — Part A / Part B contracts (pointers)

Do not fork the contracts. When auditing stage membership or set CLIs, open:

1. Part A §2 (stages), §2.1 (dedup), §2.5 (day plan), §4 (catalog detail)
2. Part B §4 (ranges), §5 (wheel), §8 (50 sets), §9 (validation appendix)


---

### Appendix O. Sim-to-real benches: sim2real_env, Sim-to-Real Benchmark, official bench package


#### Source: `sim2real_env/README.md`

##### Sim2real bench (drive world + gate + standard benchmark)

###### Setup
This folder is the benchmark code only. It needs the simulator kit (the `copykit` package, the robot model and the scene),
which is not in this repository. Point `S2R_RELEASE` at the kit folder; it must contain `sim/local.env` (sets `PY`, the
Python interpreter with MuJoCo and torch, plus the kit's private simulator settings) and `sim/copykit/`.
```
export S2R_RELEASE=/path/to/kit
./drive_gui.sh                                   # GUI: drive / headless test / benchmark
python3 bench_std.py POLICY.pt --suite standard --profiles standard --seeds 0,1,2 --workers 3
```
Results are written to `runs/` (ignored by git).

###### HIL on the Pi (merged world)

Run on the Pi through `ops_kit/hil/hil.py`; this world's tracks (ramps / `rand 01`…`rand 10`) are in the merged drive world behind `--extra-tracks` (and soft grounds behind `--terra`). See `ops_kit/hil/HIL_CMDS.md`.

Test world and driving GUI with a sim2real layer, so a policy that passes here is more likely to work on the real robot.
Nothing here trains anything. Physics is the organisers' MuJoCo loop (0.5 ms step, policy 50 Hz, mirrored `measured_p50` leg
curve: `LEG_ACTUATOR_MODEL` stays at its default). The policy only receives what its deploy.yaml declares.

###### Files
| file | what |
|---|---|
| `s2r.py` | profiles `off`/`nominal`/`hard`, the range table `RANGES` (edit only there), sampling and hooks |
| `s2r_rollout.py` | copy of the kit rollout loop with the hooks (the kit and release folders are untouched) |
| `drive_world_s2r.py` | copy of the instrumented drive world (13 tracks, `--test` headless mode, `--test-cmd`, `--test-log`) plus `--s2r`, `--s2r-seed`, wheel-contact log columns, command clipping in test mode |
| `drive_gui_s2r.py`, `drive_gui.sh` | launcher window with a sim2real dropdown and seed box |
| `run_world.sh` | headless runner (`ORIG=1` runs the previous instrumented world, for comparison) |
| `gate_s2r.py` | the gate |
| `bench_std.py` | standard benchmark (`--suite standard|stairs|evsweep|diag|full`), now also the evaluator flat sweep and the self-collision check |
| `random_tracks.py` | 10 unseen procedural random tracks (`rand 01 .. rand 10`, world tracks 15..24) |
| `multi_run.py` | up to 3 parallel headless runs of `run_world.sh`, one log file per job |
| `proof.sh` | bit-identical check of `--s2r off` against the original world |
| `res/` | smoke results and the proof logs |

All paths come from the release `sim/local.env` (private simulator settings); nothing here contains them.

###### GUI
```
./drive_gui.sh
```
Pick the policy, track and top speed as before. New row **sim2real**: profile `off | nominal | hard` and a seed. They are
passed to the world on Drive (and Run test). While driving, **Apply now** sends the chosen profile and seed to the running world
(stdin `s2r hard 3`), which restarts the current track as a new episode. Every restart (B / Home / track change) samples a new
episode of the same profile (episode counter, deterministic for a given seed). The HUD line **sim2real** shows profile, seed,
episode, action and observation delay, gyro bias, tilt bias; the log pane prints the full sampled set as `[s2r] ...`. The lap
board's mode column carries the profile. Tracks, payload, pushes, laps and cameras are unchanged.
Not linked to the GUI but available on the world's command line: `--s2r nominal --s2r-seed 3`.

###### Gate
```
python gate_s2r.py POLICY.pt OUT.txt [--profiles nominal,hard] [--seeds 0,1,2] [--workers 1] [--only prefix,prefix] [--vxmax V]
```
Default profiles `nominal,hard`, seeds `0,1,2`; `off` is also accepted. One simulation process per worker; keep `--workers 1`
on the shared laptop (the runner is niced, one thread). Writes OUT (text rows, PASS/FAIL per row, summary) and OUT.json (all metrics).
The forward top speed is the deploy.yaml `lin_vel_x` maximum (full stick), the command is clipped to the deploy.yaml
ranges exactly like the GUI. Cases (21 runs per profile and seed):

| case | what | pass criteria (thresholds in `GATE`, provisional) |
|---|---|---|
| `rough_full`, `rough_6` | track 2 at full stick and cmd 6, driver steers | no fall; roll max <= 15 deg, roll rms <= 5 deg, yaw-rate rms <= 0.5 rad/s, lane error <= 0.5 m (0-100 m stretch); speed reported |
| `slip_full`, `slip_6` | track 1 | no fall, no lane exit (|offset| <= 2 m); speed reported |
| `peak_full` | track 6 (300 m flat), full stick from standstill | no fall, peak instantaneous body vx >= 9.0, 100 m reached; reports 100 m time from standstill (cmd at t = 1 s to x = 98.5 m, the start point is x = -1.5), lap time 0-100 m, cruise speed 60-100 m, time to 5 m/s, launch roll/pitch max (<= 20 / 30 deg) |
| `roll_{flat,rough}_{1,2,3}` | pure rolling at cmd 1, 2, 3 | no fall; all four wheels down in >= 99 % of policy steps (t > 4 s); a wheel is down if it touches a world geom in >= 50 % of the 40 physics substeps of the step or its mean normal force exceeds 5 % of its static load; reports leg joint speed rms, COT (battery.py definition, 22.9 kg), speed, per-wheel down fraction, wheel-centre clearance above the ground (ray cast) |
| `hands_off_{5,7,9}` | 4 s standstill, then 30 s straight run, no steering, track 6 | no fall (lateral offset reported as info since 28 Nov: crab drift from lateral velocity is not observable to a gyro-based hold; a driver steers in real use); reports heading error, speed; hip ab/ad joint velocity rms and body roll-rate rms (hip sway, info) |
| `turn_{2,5,8}` | constant wz = -0.8 x deploy limit at forward speed 2, 5, 8 | no fall, measured wz / commanded in 0.7 .. 1.3 (t >= 5 s) |
| `spin` | in-place spin at the full wz limit | tracking ratio 0.7 .. 1.3, drift <= 1.5 m |
| `brake_full` | full stick for 10 s, then cmd 0 | no fall, pitch max <= 30 deg in 4 s, end speed <= 0.5 m/s; reports stop distance (4 s) |
| `push_{2,5}` | 250 N side push (0.1 s) at cmd 2 / 5 | no fall, roll max <= 35 deg |

Commands above the policy's declared range are clipped (a policy declared to 7.5 m/s runs "cmd 9" at 7.5); the row text
shows the real speed. Episode seeds: the sim2real seed also seeds the start offsets (`--test-jitter`).

###### Proof that profile off is bit-identical
`./proof.sh [POLICY]` runs the original instrumented world (`ORIG=1`) and this world with `--s2r off` on the same inputs
(rough track, 8 s, scheduled commands, a push, start jitter) and compares the per-step logs: the first 50 columns
(everything the original logs) must be equal with `np.array_equal`. Result in `res/proof.txt`. The `off` code path is the
original rollout arithmetic: every added line is guarded by `s2r.active`.

###### What is perturbed and the ranges (provisional, one dict `RANGES` in `s2r.py`)
Sampled once per episode (per joint where noted) from a seed; the same seed and episode give the same values.
| parameter | nominal | hard | meaning |
|---|---|---|---|
| `act_delay_ms` | 0 .. 20 | 0 .. 30 | action (joint target) delay, ms, physics-step granularity (0.5 ms) |
| `act_jitter_ms` | 2 (fixed) | 4 (fixed) | per policy step, delay += uniform(-j, +j), ms |
| `obs_delay_ms` | 0 .. 10 | 0 .. 20 | age of the sensor snapshot the policy sees, ms |
| `gyro_noise` | 0.01 (fixed) | 0.02 (fixed) | gyro white noise std per policy step, rad/s |
| `gyro_bias` | -0.02 .. 0.02 | -0.04 .. 0.04 | gyro constant bias per axis, rad/s |
| `gyro_walk` | 0.0005 (fixed) | 0.001 (fixed) | bias random walk, rad/s per sqrt(policy step) |
| `tilt_bias_deg` | -2 .. 2 | -4 .. 4 | roll and pitch mounting misalignment, deg (rotates gravity and gyro) |
| `jpos_noise` | 0.001 (fixed) | 0.003 (fixed) | joint position white noise std, rad |
| `jpos_quant` | 0.0005 (fixed) | 0.001 (fixed) | encoder quantisation, rad |
| `jvel_noise` | 0.05 (fixed) | 0.15 (fixed) | joint velocity noise std, rad/s |
| `obs_dropout` | 0.01 (fixed) | 0.03 (fixed) | probability per policy step that the whole sensor frame repeats |
| `motor_strength` | 0.85 .. 1.05 | 0.8 .. 1.05 | per-joint scale of the torque limit curve |
| `kp_scale` | 0.9 .. 1.1 | 0.85 .. 1.15 | per-joint true kp / policy kp |
| `kd_scale` | 0.9 .. 1.1 | 0.85 .. 1.15 | per-joint true kd / policy kd |
| `leg_damping` | 0 .. 0.3 | 0 .. 0.6 | extra joint damping, legs, N m s/rad |
| `leg_friction` | 0 .. 0.3 | 0 .. 0.6 | extra friction loss, legs, N m |
| `wheel_damping` | 0 .. 0.05 | 0 .. 0.1 | extra joint damping, wheels, N m s/rad |
| `wheel_friction` | 0 .. 0.1 | 0 .. 0.2 | extra friction loss, wheels, N m |
| `friction_scale` | 0.85 .. 1.1 | 0.7 .. 1.1 | sliding friction of wheels and all world geoms (one factor per episode) |
| `rolling_scale` | 0.5 .. 1.5 | 0.5 .. 2.5 | rolling friction (kit 0.01) of wheels and priority-2 ground geoms |
| `battery_drop` | 0 .. 0.1 | 0 .. 0.15 | torque limit scale falls 1.0 -> 1 - drop |
| `battery_ramp_s` | 60 (fixed) | 60 (fixed) | ... linearly over this many s, then holds |
| `mass_kg` | -1.5 .. 1.5 | -2.5 .. 2.5 | added to the base body, kg |
| `com_cm` | -2 .. 2 | -3 .. 3 | base COM offset per axis, cm |

Where each acts: delays and sensor errors sit at the policy I/O boundary in `s2r_rollout.py` (the policy sees delayed,
noisy, tilted sensor values; the logs and the fall check use the true state). Strength, kp/kd error and battery sag act in the
physics-rate torque law: the torque limits from the actuator model are scaled by `strength x sag`, kp and kd by their scale
errors. Damping, friction loss, friction, rolling friction, base mass (inertia scaled with it) and COM offset are model
parameters, saved before and restored at the next episode.

###### Known gaps / not checked
- Ranges are provisional guesses, not measured on hardware.
- Wheel rolling resistance: the kit gives the wheel condim 6 with rolling friction 0.01, which is only a scale of the existing
  term; no tyre deformation, no slip-angle model. Friction scale also multiplies the ground friction patches (HUD numbers show the unscaled value).
- Action delay is a pure transport delay of the joint targets; the motor/driver bandwidth and the real controller update rate are not modelled.
- Observation delay shifts all declared sensors together; observation dropout repeats the whole frame (no per-sensor loss).
- No terrain randomisation (the tracks are fixed), no contact-model parameters (solref/solimp), no payload slip.
- Test mode now clips scheduled commands to the deploy.yaml range (the original did not); `--test-noclip` restores that.
- Gate thresholds other than those in the task text are my provisional choices.

- Wheel contact is measured over all physics substeps of each policy step (log columns 50-53 contact fraction, 54-57 mean normal force, 58-61 clearance). Validation: standstill, wheels read down 1.0 with 54-58 N each (static share 56 N) and clearance ~0 mm; `res/val_*`.


###### Changes 28 Nov (evening)
- nominal `gyro_walk` 5e-4 -> 2e-5 rad/s per sqrt(policy step) (the old value gave ~0.019 rad/s bias after 30 s, ~1000x a MEMS-class bias drift); `hard` keeps 1e-3 as a stress case.
- hands-off rows: lateral drift is info only; falls still fail the row. Hands-off and peak runs stand 4 s first.
- diagnosis env vars: `S2R_NEUTRAL=keys`, `S2R_SCALE=x`.

###### Changes 30 Nov: standard benchmark, timing effects, GUI benchmark mode
**One standard tool for every policy.** `drive_gui.sh` is the single launcher: pick any `.pt` (with its deploy.yaml), then
- **Drive** (live, gamepad/keyboard, any sim2real profile, live pushes / payload),
- **Run test** (headless, one or all tracks),
- **Benchmark** (new): suite + profiles + seeds + sims (max 3), or **100 m dash** for the dash alone. Results stream into the
  log (green PASS / red FAIL) and open as a table; files in `runs/bench/<policy>_<suite>_<profiles>_<time>.{md,json}`.
  Same seeds + profile = same episodes for every policy, so result files compare directly. CLI: `python bench_std.py POLICY.pt --suite standard --profiles standard --seeds 0,1,2 --workers 3`.

**Timing effects (s2r.py, optional keys; profiles without them are unchanged, checked bit-identical for `off` (proof.sh) and `nominal`):**
| # | effect | key | standard | delay_x |
|---|---|---|---|---|
| 1 | command delay (targets reach the motors late) | `act_delay_ms` | 4..14 | 20..45 |
| 1b | its per-step jitter | `act_jitter_ms` | +-2 | +-5 |
| 2 | observation delay (the frame the network gets is old) | `obs_delay_ms` | 2..8 | 10..25 |
| 3 | observation delay jitter (changes every step) | `obs_jitter_ms` | +-2 | +-4 |
| 4 | frame drop (previous frame again, bursts of 1..N steps) | `obs_dropout`, `obs_drop_burst` | 1 %, N=2 | 4 %, N=3 |
| 5 | loop-rate jitter (each policy period 20 ms +- j, e.g. 18..22 ms) | `loop_jitter_ms` | 2 | 3 |
Unit check (30 Nov): loop period 18.0 / 20.01 / 22.0 ms min/mean/max; obs age = delay +- jitter; drops come in bursts.
Note: a burst can be followed directly by a new burst, so the repeated-frame share is about p x (1 + burst) / 2 / (1 - p ...), e.g. 7.7 % for delay_x.

**Profiles for the benchmark:** `standard` = `realistic` + moderate timing (the headline profile; deliberately not every
worst case stacked), `delay_x` = extreme timing ONLY (all sensor/actuator/physics faults neutral, isolates delay),
`combined`/`hard` stay as stress profiles.

**Suites (bench_std.py, version `std-1`):** `quick` = dash100, dash100_steer, hold_5, regear_7; `standard` = quick + hold_7,
rough_full, pitch_full, slip_full, rough_6, slip_6, roll_flat_2, roll_rough_2, turn_5, spin, push_5, hip_push_5;
`stairs` = obstacles_15, temple_1 (stair entry/exit, reports how far it gets); `full` = standard + stairs.
Dash metrics: t100, average speed, peak vx, time to 5 m/s, drift at 100 m (lateral + heading; dash100 hands-off, dash100_steer
with the driver), stopping distance and time (command 0 at the 100 m mark, until |vx| < 0.1 for 0.5 s), peak roll/pitch while
running and while braking, COT (positive joint mechanical work / m g d, m = simulated mass; no electrical losses).
Speed hold: longest dwell below 60 % of the command after 4 s ("stuck in low rolling"); regear_7: 7 -> 2 -> 7 m/s recovery time.
Runs that leave the 4 m lane by > 4 m (into a neighbouring track) are cut there and counted as lane exits, not falls
(the old gate's OOD-hard hands_off_7 "falls" happened after 7-9.5 m of sideways drift, i.e. probably on a neighbouring track's ground; not checked which).
Router probe: test logs now carry the policy's scalar router buffers (`probe`, `probe_names` in the npz; `gear_share` in the json).

###### Updates (2 Dec)
- **Random worlds.** `random_tracks.py` builds 10 procedural tracks of 110-140 m: non-uniform rough terrain up to 10 cm
  (multi-scale noise plus random mounds and ruts), smooth sprint corridors (24-38 m) in random smooth/rough orders, random ramps
  (8-15 deg up, platform, down) on half of them and random surface friction (0.45-1.00). Seeds are fixed (`BASE_SEED`), so a
  track is the same on every run. They appear in the GUI track list and as world tracks 15..24.
- **Long ramps.** Tracks 13 and 14: a 15 deg and a 25 deg ramp (3 m run-up, ramp up, 5 m platform, ramp down).
- **Self-collision is counted the way the evaluator counts it.** Any robot-to-robot contact is a self-collision, no force
  threshold. The test log has two extra columns: 62 = peak contact force (N) and 63 = number of contacts in the policy step.
  `bench_std.py` fails a run with any self-contact and reports `SELF-COLLISION` in its summary. `S2R_SELF_DEBUG=1` prints each contact pair.
- **Evaluator flat sweep** (`--suite evsweep`, also part of `full`): vx -2..3, vy +-1.5, wz +-2, 26 runs of 8 s, commands not
  clipped (`--test-noclip`). Pass = no fall and no self-contact; tracking is reported as info.
- **Video.** `--test-video out.mp4` records a headless test run (side chase camera, 50 fps, overlay); `--test-video-size WxH`.
- **Diagnosis suite.** `--suite diag` holds 5 m/s from different command timings (rolling-trap diagnosis); not part of `standard`.


#### Source: `run-sim2real-bench/README.md`

##### DHAV-Hy Sim-to-Real Benchmark

A benchmark that answers one question for a locomotion policy of the **DHAV-Hy wheeled-legged quadruped**:

> *Before this policy goes on the real robot, how much real-world imperfection can it take?*

You give it a policy. It runs that policy in plain MuJoCo (CPU, no GPU needed) under 30 real-world
factors (weak battery, hot motors, sensor delay, gear slack, wind, slippery wheels, a sloppy simulator, ...), each at
four strengths, plus all of them at once, plus a search for the worst combination. You get a per-factor
**margin** ("this policy still works up to 40 ms delay"), pass/fail **gates**, and an HTML report.

It works on **any** policy that speaks the benchmark's input/output contract (a `.pt` / `.onnx` file, or a small
Python wrapper), and on **any environment of the upstream evaluation suite** (`rough_10cm`, `mixed_course`,
`stress_voltage`, `turn_at_speed`, ... 39 in total) as well as four built-in scenarios, so it can be used to compare
policies or to check a new one.

> **Read this first.** Every factor range in this repo is an **assumed value**. There was no real robot to measure.
> A PASS means *the policy tolerates those assumed ranges in simulation*. It is not proof the policy will work on hardware.
> The ranges are meant to be replaced with measured ones (see [Replace the guessed ranges](#replace-the-guessed-ranges)),
> and hardware should still be brought up in stages (see [Using this before hardware](#using-this-before-hardware)).

---

###### Contents

1. [Quick start](#quick-start)
2. [What is and is not in this repo](#what-is-and-is-not-in-this-repo)
3. [The policy contract (what your policy must accept and return)](#the-policy-contract)
4. [Testing your policy](#testing-your-policy)
5. [Command-line reference](#command-line-reference)
6. [What the benchmark does](#what-the-benchmark-does)
7. [The 30 real-world factors](#the-30-real-world-factors)
8. [Scoring, margins and gates](#scoring-margins-and-gates)
9. [Output files and how to read the report](#output-files-and-how-to-read-the-report)
10. [Replace the guessed ranges](#replace-the-guessed-ranges)
11. [Python API](#python-api)
12. [Everything that is taken care of](#everything-that-is-taken-care-of)
13. [Known limitations](#known-limitations)
14. [Using this before hardware](#using-this-before-hardware)
15. [Repository layout](#repository-layout)
16. [Tests and CI](#tests-and-ci)
17. [Troubleshooting](#troubleshooting)
18. [The frozen evaluation suites underneath](#the-frozen-evaluation-suites-underneath)
19. [What changed compared to the upstream suite](#what-changed-compared-to-the-upstream-suite)
20. [Mathematics](#mathematics)
21. [License and attribution](#license-and-attribution)

---

###### Quick start

Python 3.10 – 3.13. With [uv](https://docs.astral.sh/uv/):

```bash
unzip dhav-sim2real-bench.zip && cd dhav-sim2real-bench
uv sync --extra dev --extra torch          # add --extra onnx for .onnx policies
```

or with pip: `pip install -e ".[dev,torch]"`.

**Point it at the robot model.** The robot files are *not* shipped (their license restricts redistribution).
You need the folder that contains `xmls/dhav1w.xml` and `meshes/`:

```bash
export DHAV_ASSETS_DIR=/path/to/dhav1w                 # Linux / macOS
$env:DHAV_ASSETS_DIR = "C:\path\to\dhav1w"             # Windows PowerShell
```

(or `--assets-dir DIR`, or copy `config.example.yaml` to `config.yaml` and set `robot.assets_dir`).

**Check the setup, then run:**

```bash
uv run envsuite check                                   # assets, MuJoCo, rendering
uv run python -m envsuite real --policy zero --out report_zero --scenarios quick --factors cmd_delay_leg --combined 0 --adversarial 0
                                                       # ~1 minute smoke test (a policy that never moves: expect NOT READY)
uv run python -m envsuite real --policy path/to/policy.pt --dry-run --workers 4        # what would run + a rough time estimate
uv run python -m envsuite real --policy path/to/policy.pt --out report --workers 4     # the default run (~40 min with 4 workers)
```

Open `report/report.html`. The process exit code is `0` for PASS, `1` for NOT READY, `2` for an error.

---

###### What is and is not in this repo

**In:**

| Part | What it is |
|---|---|
| `envsuite/real_bench.py` | The benchmark runner (sweeps, combined stress, worst-case search, parity check, report). |
| `envsuite/factors.py` | The registry of the 30 real-world factors, their levels and where each range comes from. |
| `envsuite/realism.py` | The simulation of those effects (`Realism`, `RealismState`). |
| `envsuite/bench_scenarios.py` | The four scenarios the benchmark runs. |
| `envsuite/sim.py`, `contract.py`, ... | The frozen DHAV-Hy evaluator (physics loop, motor model, observation builder) with small opt-in hooks. |
| `docs/MATH.pdf` (+ `.tex`) | Every equation in the benchmark. |
| `tests/` | ~230 tests, including the frozen-suite hash tests. |
| `examples/` | A policy template and a trivial example policy. |

**Not in:**

* **The robot model** (`dhav1w.xml` and meshes). Supply your own copy (see above).
* **Any policy weights.** Bring your own.
* **Training code.** This repo only *evaluates*.

---

###### The policy contract

The benchmark feeds your policy an observation vector every **20 ms (50 Hz)** and expects 16 numbers back.
This is the same contract the DHAV-Hy starter kit uses for sim2sim deployment.

**Joints** (order everywhere): `FL, FR, RL, RR` legs, each `(hip, thigh, calf, wheel)` → 16 joints.

**Action** `a` (16 floats, per joint in the order above), clipped to ±100:

| Joint | Meaning | Target |
|---|---|---|
| hip | position | `default + 0.125 · a` |
| thigh, calf | position | `default + 0.25 · a` |
| wheel | velocity | `5.0 · a` rad/s (clipped to the hardware cap) |

**Observation, one frame (60 floats):**

| Term | Size | Notes |
|---|---|---|
| velocity command (vx, vy, wz) | 3 | |
| base angular velocity × 0.25 | 3 | body frame |
| projected gravity | 3 | gravity direction in the body frame |
| joint position relative to default | 16 | wheels zeroed |
| joint velocity × 0.05 | 16 | |
| last action | 16 | the raw action returned last step |
| pose command (height, pitch, roll) | 3 | (57-float frame if the policy has no pose command) |

**History:** by default 6 frames, laid out *term-major, oldest first* (all history of term 1, then term 2, ...): 360 floats.
**If your policy ships a `deploy.yaml`** next to its weights, that file overrides the layout (history length, joint order, scales, limits).
For example several RMA-style policies use a 25-frame history (1500 floats).
`python examples/custom_policy_template.py` prints the exact layout.

**Physics each step:** legs follow a position PD law, wheels a velocity law, then a DC-motor torque–speed limit
(and the organiser's hardware caps 40/40/80/40 N·m, 19/19/9.5/40 rad/s) clips the torque. Details: `docs/MATH.pdf`, section 2.

---

###### Testing your policy

`--policy` accepts:

| You give | Example | Notes |
|---|---|---|
| TorchScript / rsl_rl checkpoint | `model.pt` | needs `--extra torch`; picks up `deploy.yaml` (and `agent.yaml`) next to it |
| ONNX | `model.onnx` | needs `--extra onnx` |
| Python file | `my_policy.py` | must define `make_policy()` returning an object with `act(obs)` |
| Module / attribute | `my_pkg.pol:make_policy` or `file.py:attr` | |
| Baselines | `zero`, `random` | `zero` holds the stance and never moves, so it must **fail** the baseline gate |

**If your policy's input layout differs** (other history length, a gait phase, internal state) you get a clear error such as
`actor expects 76 inputs; contract gives 1500`. Write a thin wrapper that rebuilds your policy's input from the benchmark's
observation: copy `examples/custom_policy_template.py`, fill in `act`, and pass the file as `--policy`.
Clear any internal state in `reset(seed)`, which is called at the start of every trial.

**Pass the exported file, not the training checkpoint.** The benchmark's parity check compares the policy's actions in
float32 vs float64 on a recorded rollout; pass `--reference TRAINING_CHECKPOINT` to also compare against the original.

---

###### Command-line reference

```
python -m envsuite real --policy SPEC [--out DIR] [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--policy SPEC` | required | policy (see above) |
| `--out DIR` | `real_report` | output folder |
| `--scenarios` | `default` | a preset, a built-in scenario, **any original environment id**, or `env_id:trial_name`; comma-separated (see [Scenarios](#scenarios-presets-and-any-original-environment)) |
| `--max-trials N` | 3 | environments made of many trials (`cmd_sweep_flat`: 41, `terrain_sweep_*`: 17, ...) are sampled: first, middle, last; `0` runs all |
| `--include-dash` | off | include the ~107 s dash environments in presets (they are skipped otherwise) |
| `--vx-max / --vy-max / --wz-max` | from `deploy.yaml`, else suite default | full-stick speeds that convert fractional commands (RC-mode environments) to m/s |
| `--mrs M` | `vx_max` | top speed that converts the fractional forward commands of dash / turn environments |
| `--dry-run` | off | print the scenarios, the number of trials and a rough time estimate, run nothing |
| `--factors a,b,c` | all 30 | only these factors (names in the table below) |
| `--seeds N` | 1 | seeds per case (more seeds = finer success rates, slower) |
| `--workers N` | 1 | parallel processes (each loads the policy; use ≈ number of CPU cores) |
| `--combined N` | 24 | points of the combined-stress set (0 = skip) |
| `--adversarial B` | 24 | budget of the worst-case search (0 = skip) |
| `--ranges FILE` | built-in | YAML overriding factor levels (see below) |
| `--reference SPEC` | none | second policy for the parity comparison |
| `--deploy FILE` | auto | `deploy.yaml` (default: found next to the weights) |
| `--assets-dir DIR` | env var | robot asset folder |
| `--suite V` | latest | frozen physics profile (`v1.2.2` default) |

Other commands (the upstream frozen suite): `envsuite list`, `envsuite run`, `envsuite plot`, `envsuite check`.

**How long does it take?** Roughly 0.4 s of CPU per simulated second (measured 0.37 on a laptop with a GPU policy; it depends on your policy and machine).
Each scenario needs about 169 trials (30 factors × 4 levels + baseline + 24 combined + 24 worst-case). Estimates with `--workers 4`:

| Preset | Scenarios | Rough time |
|---|---|---|
| `quick` | 2 | ~10 min |
| `default` (default) | 6 | ~40 min |
| `core` | 12 | ~100 min |
| `full` | 80 (every original environment, trials sampled, dash off) | ~6 h |

Use `--dry-run` for the exact numbers for your selection. To go faster: `--factors a,b,c`, `--combined 0 --adversarial 0` (saves ~28%),
more `--workers`. Keep the machine plugged in and awake: sleeping freezes the run.

---

###### What the benchmark does

Five stages, all on top of the same simulator:

1. **Parity check.** Runs the policy once on a nominal trial, records every observation, and replays them as float32 and float64 (and against `--reference`).
   Catches export bugs and non-finite actions.
2. **One-at-a-time sweep.** Each factor alone, at its four levels (mild → severe), on every scenario, plus a no-factor baseline.
   Result: a **margin** per factor.
3. **Combined stress.** All 30 factors at once. `N` points from a low-discrepancy (Halton) sequence, each factor drawn between nominal and the second level.
   Result: a success rate with a 95% Wilson interval.
4. **Worst-case search.** Random search followed by local refinement at the third level, looking for the factor mix that hurts the most.
   Result: the worst combination found, and whether it made the policy fall.
5. **Report + gates.** `bench.json` and `report.html`.

###### Scenarios: presets and any original environment

A *scenario* is one environment trial; the real-world factors are switched on while the policy runs in it.
`--scenarios` takes any mix of:

* **a preset**

  | Preset | Contents |
  |---|---|
  | `quick` | `flat_cruise`, `ripples` |
  | `default` | `quick` + `push`, `rough_10cm`, `steps_10cm`, `slopes_15deg` (flat, bumps, pushes, stairs, slopes) |
  | `core` | the 4 built-in scenarios + `rough_5cm`, `rough_10cm`, `steps_10cm`, `slopes_15deg`, `push_recovery`, `low_friction`, `flat_tracking`, `mixed_course` |
  | `bench` | the 4 built-in scenarios only |
  | `full` | the 4 built-in scenarios + **every** original environment (long) |

* **a built-in scenario** (each starts with a 1 s stand; the lane is 3 m to each side, leaving it ends the trial as `off_course`):

  | Scenario | What | Speed |
  |---|---|---|
  | `flat_cruise` | flat ground, 8 s | 2.0 m/s |
  | `ripples` | sinusoidal ripples, 4 cm amplitude, 0.9 m wavelength, x = 2–24 m | 1.0 m/s |
  | `curbs` | five 8 cm full-width curbs, 1.5 m deep, every 3 m | 1.0 m/s |
  | `push` | three alternating sideways velocity kicks of 1.0 m/s at t = 5, 9, 13 s | 1.0 m/s |

* **any original environment** of the upstream suite, by its id (`envsuite list` prints them): `rough_10cm`, `mixed_course`,
  `slopes_15deg`, `flat_tracking`, `push_recovery`, `payload_shift`, `cmd_sweep_flat`, `terrain_sweep_stairs`, `top_speed_fine`,
  `stress_voltage`, `stress_kt`, `turn_at_speed`, `dash_standing`, ... (39 ids).
* **one trial of an environment**: `env_id:trial_name`, e.g. `terrain_sweep_uneven:vx2.0`.

**How the different kinds of environment are handled**

| Kind of environment | What happens |
|---|---|
| Several trials in one environment (`cmd_sweep_flat` 41, `terrain_sweep_*` 17, `top_speed_fine` 21, `stress_*` 3–8, `payload_shift` 6) | Sampled: `--max-trials N` (default 3) picks evenly spaced trials including the first and last. `--max-trials 0` runs all. The report lists what was sampled. |
| The environment already defines a stress (`stress_voltage`, `stress_kt`, `stress_kp`, `stress_cmd_delay`, `stress_obs_delay`) | **Kept, never overwritten.** A factor on the same field is combined with it: multiplied for gains (voltage, torque constant, kp), added for delays. Fields the factor does not touch stay as the environment has them. |
| Commands given as fractions of a max speed (`rc` mode) | Converted to m/s with the full-stick speeds (`--vx-max` etc., else the policy's `deploy.yaml`, else the suite default). |
| Commands as fractions of the top reliable speed (`mrs` mode: `dash_*`, `turn_at_speed`) | Converted with `--mrs`; if not given, `vx_max` is used (the same fallback the upstream evaluation uses when no top speed was measured). |
| Dash environments (~107 s per trial) | Left out of presets unless `--include-dash`; kept if you name them yourself. |
| Payloads, per-trial terrain, position-triggered pushes | Built per trial; handled by the evaluator as in the frozen suite. |

The success rule is the same everywhere (finish or time out, and cover at least half the commanded forward speed), so on environments
whose commands are beyond what your policy can do (for example `flat_speed_sweep`, which asks for up to 5 m/s) the **baseline fails and the scenario is excluded from the
margins and reported as a baseline problem**; it does not make every factor look fatal.

---

###### The 30 real-world factors

All ranges are **assumed** (`source: assumed`). Levels run mild → severe.

**Actuation**

| Factor | Simulates | Levels |
|---|---|---|
| `supply_voltage` | battery below nominal | 0.95, 0.85, 0.75, 0.65 × |
| `torque_constant` | weaker motors | 0.95, 0.85, 0.75, 0.65 × |
| `leg_kp` | softer leg control gain | 0.9, 0.75, 0.6, 0.5 × |
| `strength_mismatch` | each joint a bit different (std of a per-joint torque scale) | 0.03, 0.06, 0.10, 0.15 |
| `joint_friction` | sticky joints (Coulomb, legs) | 0.2, 0.5, 1.0, 2.0 N·m |
| `battery_sag` | voltage drops with mechanical power | 0.02, 0.05, 0.10, 0.15 per kW |
| `backlash` | gear play: encoder lags the real angle by up to half the play | 0.002, 0.005, 0.01, 0.02 rad |
| `joint_compliance` | transmission flex: encoder reads angle + c·torque | 0.0002 – 0.002 rad/(N·m) |
| `thermal_derating` | hot motors lose torque (start temperature; heating with torque²) | 85, 95, 105, 115 °C |

**Timing**

| Factor | Simulates | Levels |
|---|---|---|
| `cmd_delay_leg`, `cmd_delay_wheel` | motors respond late | 10, 20, 40, 60 ms |
| `obs_delay` | sensor data arrives late | 10, 20, 40, 60 ms |
| `cmd_jitter` | delay varies each step (uniform 0..x) | 5, 10, 20, 40 ms |
| `frame_drop` | policy sees a stale observation | 1, 3, 6, 10 % of steps |
| `action_filter` | smoothing between policy and motors | 0.2, 0.4, 0.6, 0.8 |
| `control_rate_jitter` | policy period varies ±x | 5, 10, 20, 30 % |

**Sensing**

| Factor | Simulates | Levels |
|---|---|---|
| `gyro_bias` | gyroscope offset (per trial) | 0.005, 0.01, 0.02, 0.04 rad/s |
| `gravity_bias` | tilt-sensor offset | 0.005 – 0.04 |
| `encoder_offset` | joint zero set wrongly (per leg joint) | 0.005, 0.01, 0.02, 0.04 rad |
| `encoder_quant` | coarse angle steps | 0.0005, 0.001, 0.003, 0.006 rad |

**Dynamics**

| Factor | Simulates | Levels |
|---|---|---|
| `air_drag` | quadratic drag on the trunk (wind optional in the API) | 0.2, 0.5, 1.0, 2.0 N/(m/s)² |
| `trunk_mass_error` | real robot heavier / lighter (std of scale) | 0.03, 0.06, 0.10, 0.15 |
| `trunk_com_error` | centre of mass in the wrong place | 0.005, 0.01, 0.02, 0.03 m |
| `cable_drag` | constant force against motion | 1, 3, 6, 10 N |
| `cable_tug` | random, time-correlated sideways pull | 1, 2, 4, 8 N std |

**Contact**

| Factor | Simulates | Levels |
|---|---|---|
| `wheel_slip` | less grip (fraction of sliding friction lost) | 0.2, 0.4, 0.55, 0.7 |
| `rolling_resistance` | wheel harder to roll (MuJoCo rolling-friction coefficient) | 0.001, 0.003, 0.006, 0.012 |
| `tyre_softness` | squashier tyre/ground contact (solver time-constant grows by 1+x) | 0.5, 1, 2, 4 |

**Simulator sensitivity** (these perturb the *simulator*, to check the policy isn't overfit to one physics setting)

| Factor | Simulates | Levels |
|---|---|---|
| `sim_timestep` | physics step × s (policy period stays an exact multiple) | 0.5, 2, 4, 8 × |
| `solver_iterations` | contact solver iterations × s | 0.5, 0.25, 0.1, 0.05 × |

**Simplifications to be aware of:**

* Backlash and compliance change what the **encoder reports**; the torque that reaches the output is not delayed through the gap.
* Contact effects (`wheel_slip`, `rolling_resistance`, `tyre_softness`) are applied to the **ground** geometry (tyre and ground lumped),
  because the terrain's contact parameters take priority over the wheel's. `rolling_resistance` switches on a higher MuJoCo contact
  dimension and sets torsional friction to zero so that **only rolling resistance** changes, not turning resistance.
* The thermal model is first-order with **assumed** constants (25 °C ambient, derating 80 → 120 °C to 50 % torque, RC = 96 s).
* Current limit is the peak-torque term of the DC-motor curve, which is always on.

Exact equations for every effect: [`docs/MATH.pdf`](docs/MATH.pdf).

---

###### Scoring, margins and gates

**A trial succeeds** if it ends with `timeout` or `completed` **and** its progress ratio is at least 0.5
(mean forward speed ÷ mean commanded speed over the measured steps). Surviving while standing still is **not** a success.
**It fell** if it ended with `tilt` (≥ 70°), `base_height`, `trunk_contact` or `sim_unstable`.

**Baseline-aware margins.** A scenario only counts toward the margins if the policy passes it with **no factor** applied
(≥ 90 %). Scenarios failed at baseline are listed separately as baseline problems. Otherwise a policy that already fails a
scenario would make every factor look fatal.

**Margin** of a factor = the number of consecutive levels, counted from the mildest, whose success rate is ≥ 0.9.

**Gates** (fixed in `real_bench.py` before any result is seen):

| Gate | Condition | Threshold |
|---|---|---|
| `baseline` | success rate with no factor applied | ≥ 0.9 |
| `margin` | every factor passes its first N levels | N = 2 |
| `combined` | success rate of the combined set | ≥ 0.8 |
| `parity` | max |action float32 − float64| | ≤ 1e-3 |

Overall **PASS** only if all gates pass. The worst-case search is reported but not gated.

**Reading small numbers:** with `--seeds 1` and 3 scored scenarios a rate can only be 0, 33, 67 or 100 %.
Treat a single odd cell as a lead; use `--seeds 3` for firmer numbers.

---

###### Output files and how to read the report

`--out DIR` gets:

| File | Content |
|---|---|
| `report.html` | Overall verdict, gate table, margins per factor (weakest first), worst case found. |
| `bench.json` | Everything: parity, per-factor per-level success rates, terminations, per-scenario outcomes, combined, worst case, gates. |
| `bench_partial.json` | Written after the sweep and again after the combined phase, so a crash or shutdown cannot lose finished work. |

In `bench.json` → `sweep.factors.<name>.levels[i]`: `success_rate` (scored scenarios), `success_rate_all_scenarios`,
`worst_tilt_deg`, `mean_sat_frac` (fraction of steps at torque saturation), `limit_hits` (joint-limit violations),
`terminations`, `per_scenario` (e.g. `"curbs": "off_course (fail)"`).

**Typical reading:** *"strength_mismatch 1/4 levels, tolerates 3 %"* means the policy breaks when joint strengths differ by more than ~3 % —
check the actuators' consistency on the real robot. *"All timing factors 4/4"* means latency and jitter are not the problem.
Failures of type `off_course` are drifts out of the 3 m lane; `tilt`, `trunk_contact` are real falls.

---

###### Replace the guessed ranges

Copy `ranges.example.yaml` to `ranges.yaml`, list only what you measured, and pass `--ranges ranges.yaml`:

```yaml
cmd_delay_leg:
  levels: [0.008, 0.015, 0.03, 0.05]     # ordered mild -> severe
  source: measured
battery_sag:
  levels: [0.03, 0.06, 0.1]
  source: datasheet
```

Any number of levels is allowed; unknown factor names raise an error. The report shows each factor's `source`.
Without a real robot, start with datasheet values (battery internal resistance, motor winding temperature limits, encoder resolution).

---

###### Python API

```python
from envsuite import real_bench as rb

doc = rb.run_benchmark(
    "path/to/policy.pt", "report",
    scenarios="core",                           # preset, env ids, or "rough_10cm,mixed_course"
    seeds=3, workers=4,
    n_combined=24, n_adversarial=24,
    ranges="ranges.yaml",                       # optional
)
print(doc["gates"]["overall"], doc["sweep"]["factors"]["backlash"]["margin"])
```

Use a single factor yourself:

```python
from envsuite import factors as F
from envsuite.realism import Realism
from envsuite.sim import run_trial

log = run_trial(model, env, trial, policy, contract, realism=Realism(cmd_jitter_s=0.02, drag_coeff=1.0))
```

Get the plan and a rough cost without running anything: `rb.run_benchmark(spec, "x", scenarios="full", dry_run=True)`.
`Realism()` with everything off is **bit-identical** to a run without it (tested).

---

###### Everything that is taken care of

**Correctness of the physics layer**
* Real-world effects are **opt-in** hooks in the frozen evaluator; with them off the results are bit-identical to the upstream suite (test).
* The caller's MuJoCo model is **never modified**: model-level effects (mass, COM, contact, timestep, solver) act on a private copy (test).
* The simulator timestep is snapped so the 20 ms policy period is always an exact multiple of the physics step.
* Hardware torque and speed caps and the DC-motor curve stay in force under every factor.

**Reproducibility**
* Every random draw (biases, offsets, jitter, tugs, search points) comes from a generator seeded from the trial seed; same seed → identical result (test).
* Parallel workers use the `spawn` start method; each loads its own policy.
* The upstream frozen suites are protected by hashed manifests; a test fails if terrain, schedules or physics rules change.

**Works with the whole upstream suite**
* Any original environment id (39) or `env_id:trial_name` is accepted; fractional commands (`rc`, `mrs`) are converted to m/s; many-trial environments are sampled; dash environments are opt-in.
* An environment's own stress is **combined with** a factor's, never overwritten (test).
* Every original environment resolves and compiles, and short runs on each kind (plain, own-stress, fractional-command, multi-trial, payload, dash) pass (tests).
* `--dry-run` shows the scenarios, trial count and a rough time estimate before anything runs.
* Nothing in the upstream scenario files was changed; the frozen manifests still hold.

**Scoring honesty**
* A policy that survives but does not move **fails** (progress criterion). The `zero` policy must fail the baseline gate (test).
* Margins are baseline-aware (see above) and a scenario failed at baseline is reported, not hidden.
* Level success rates that mix scored and unscored scenarios are kept separately (`success_rate_all_scenarios`).
* Wilson confidence intervals on the combined set.
* The parity check catches non-finite actions and float-precision sensitivity.

**Robustness of the tooling**
* Results are checkpointed after each phase (`bench_partial.json`).
* The combined sampler supports any number of factors (no fixed table).
* Range overrides are validated (unknown factor → error).
* Clear errors for a missing policy file and for an input-size mismatch.
* `agent.yaml` files written by mjlab (which contain `!!python/tuple`) load safely.

**Known pitfalls that were found and fixed while building this**
* Turning on MuJoCo's rolling friction also turns on torsional (spin) friction, which made the robot drift and made the first rolling-resistance result meaningless; torsional friction is now zeroed so only rolling changes.
* With a policy that already fails one scenario at baseline, every factor looked fatal; the margins are now relative to the baseline.

---

###### Known limitations

* **All ranges are assumed.** No real-robot calibration was possible. This is the most important limitation.
* **Blind policies only** (joint states + IMU). No camera / LiDAR modelling.
* **MuJoCo only.** No second-engine cross-check (e.g. Isaac).
* The built-in scenarios use a 3 m-half-width lane; a policy that drifts sideways fails with `off_course` even if it is otherwise fine.
* The success rule is one generic rule (finish or time out, at least half the commanded forward speed), not each original environment's own score.
* `mrs`-mode environments use `vx_max` (or `--mrs`) as the top speed, not a measured one.
* Multi-trial environments are **sampled** (default 3 trials); the full set is available with `--max-trials 0` but is long.
* Backlash / compliance affect measurements only (see above). Contact effects are lumped on the ground. Thermal constants are assumed.
* Wind is constant and only available through the Python API (`Realism(wind=...)`), not the factor sweep.
* One seed by default; use `--seeds 3` for firmer rates.
* A PASS is not a hardware safety certificate.

---

###### Using this before hardware

1. Run the benchmark on the exported policy file; fix the weakest factors (retrain with those factors randomised wider than the test range).
2. Replace guessed ranges with datasheet values, then with measured values as soon as logs exist.
3. Bring hardware up in stages: robot hung in the air → standing → slow flat driving → the benchmark scenarios; log everything.
4. Compare real logs to the simulated ones (speed tracking, torque, delay), fit the factor ranges, re-run.

---

###### Repository layout

```
dhav-sim2real-bench/
├── README.md                     this file
├── LICENSE                       MIT (energy-dust contributors)
├── CHANGELOG.md
├── pyproject.toml, uv.lock       dependencies (MuJoCo 3.10.0 pinned)
├── config.example.yaml           robot asset path template
├── ranges.example.yaml           factor range override template
├── envsuite/
│   ├── real_bench.py             benchmark runner and report
│   ├── factors.py                the 30 factors, levels and sources
│   ├── realism.py                simulation of the real-world effects
│   ├── bench_scenarios.py        the four scenarios
│   ├── sim.py                    frozen physics loop (+ opt-in realism hooks)
│   ├── contract.py               policy contract, motor model, observation builder
│   ├── policy.py                 policy loading (.pt / .onnx / python)
│   ├── terrain.py                terrain primitives
│   ├── scenarios.py, scenarios_v12.py, suites.py, manifest_*.json   frozen suites
│   ├── cli.py, api.py, run.py, metrics*.py, selection.py, steplog.py, plots.py, render*.py, ...
│   └── mjlab_adapter.py          optional training-side adapter
├── examples/
│   ├── custom_policy_template.py plug in any policy
│   └── zero_policy.py            trivial example
├── tests/                        pytest suite
└── docs/
    ├── MATH.pdf, MATH.tex        every equation
    ├── FROZEN_SUITES.md          upstream documentation of the frozen suites
    └── v1_2.md, images/
```

---

###### Tests and CI

```bash
uv run pytest -q -rs            # ~3-4 minutes
```

Tests that need the robot model skip themselves when `DHAV_ASSETS_DIR` is not set (that is how CI runs); set it to run all of them.
`tests/test_realism.py` covers each effect (behaviour and "off = identical"); `tests/test_real_bench.py` covers sampler, margin,
gates, range overrides and an end-to-end run. `.github/workflows/ci.yml` runs the suite on Linux, macOS and Windows.

---

###### Troubleshooting

| Message / symptom | Cause and fix |
|---|---|
| `The robot model is not shipped with this suite ...` | Set `DHAV_ASSETS_DIR` (see Quick start). |
| `actor expects N inputs; contract gives M` | Your policy's input layout differs from the contract. Use a wrapper (see `examples/custom_policy_template.py`) or a `deploy.yaml`. |
| `policy file X not found` | Wrong path. |
| `unknown scenario 'x'` | Use a preset (`quick default core bench full`), a built-in scenario, an id from `envsuite list`, or `env_id:trial_name`. |
| Baseline gate fails | The policy fails a scenario even with no factors; the report names the scenario. Fix that first. |
| Run is very slow or stalls | Laptop on battery / asleep. Plug in, disable sleep, use `--workers`. |
| `offscreen rendering` fails in `envsuite check` | Only affects videos; the benchmark does not render. Set `MUJOCO_GL=egl` or `osmesa` on a headless machine if you need videos. |

---

###### The frozen evaluation suites underneath

The benchmark sits on the upstream DHAV-Hy evaluation suite: frozen, seeded scenarios (suites v1 to v1.2.2) with hashed manifests,
plain MuJoCo, one video per scenario, a score and a selection block. Its documentation is in
[`docs/FROZEN_SUITES.md`](docs/FROZEN_SUITES.md) and [`docs/v1_2.md`](docs/v1_2.md). Use it with
`python -m envsuite run --policy P --out DIR`. (Paths in that older document refer to the upstream repository layout.)

---

###### What changed compared to the upstream suite

Only three existing files were touched; everything else in `envsuite/` is upstream unchanged except for the new files.

| File | Change |
|---|---|
| `envsuite/sim.py` | `run_trial(..., realism=None)`: optional guarded hooks for encoder (backlash/compliance), sensing, action filter, control-rate jitter, torque effects, external forces, battery sag. All inactive when `realism` is `None` or all-zero. |
| `envsuite/policy.py` | `agent.yaml` is read with a loader that also accepts mjlab's `!!python/tuple` tag (still a safe loader). |
| `envsuite/cli.py` | New subcommand `envsuite real`. |

New files: `real_bench.py`, `factors.py`, `realism.py`, `bench_scenarios.py` (built-in scenarios and the resolver for the original environments),
`ranges.example.yaml`, `docs/MATH.*`, `examples/custom_policy_template.py`, `tests/test_realism.py`, `tests/test_real_bench.py`.
The original scenario files (`scenarios.py`, `scenarios_v12.py`, `terrain.py`, the manifests) are untouched.

---

###### Mathematics

All equations (motor model, every real-world effect, success criterion, margins, Halton sampling, Wilson interval, worst-case search, gates,
and the full factor table) are in [`docs/MATH.pdf`](docs/MATH.pdf) (source: [`docs/MATH.tex`](docs/MATH.tex), build with `pdflatex`).

---

###### License and attribution

MIT. This repository builds on the DHAV-Hy evaluation suite by the *energy-dust contributors*
(<https://github.com/energy-dust/environments>), whose copyright notice is kept in `LICENSE`.
The additions (realism layer, factor registry, benchmark runner, scenarios, documentation) are released under the same license.
The DHAV-Hy robot model is **not** included and has its own license.


#### Source: `official_bench_package/README.md`

##### Official Benchmark Package (Portable)

Self-contained MuJoCo benchmark suite for evaluating any `final.pt` + `deploy.yaml` policy across all conditions (realistic hardware-filtered, edge cases, Monte-Carlo random worlds, and extreme stress-only).

###### 1. Setup on Any Machine
```bash
pip install -r requirements.txt
```

###### 2. Run Full Realistic Benchmark (Recommended, 84 scenarios)
```bash
python3 run_benchmark.py \
  --policy /path/to/final.pt \
  --deploy /path/to/deploy.yaml \
  --out ./results/my_policy_realistic \
  --mode all --n-random 60 --workers 6 --include-uneven --realistic
```

###### 3. Other Modes
- **Quick smoke test:** `--mode quick --n-random 10 --workers 4`
- **All unfiltered edge + random scenarios:** `--mode all --n-random 60 --workers 6 --include-uneven`
- **Extreme out-of-spec stress cases only:** `--mode all --n-random 60 --workers 6 --stress-only`

Outputs written to `--out`: `REPORT.md`, `summary.csv`, `results.json`.


---

### Appendix P. Final benchmark bundle instructions (finalists A and B)


#### Source: `final_benchmark_bundle/INSTRUCTIONS.md`

##### End-to-End Benchmarking & Edge-Case Validation Protocol (DHAV-Hy Finalist MLPs)

This bundle contains **two finalist blind 50 Hz locomotion policies** for the **DHAV-Hy 16-DoF wheeled-legged quadruped**. Both are **single stateless `768-512-256` ELU MLPs (`3.97 MB`, `~0.129 ms` x86 1-thread, `~3–5 ms` on Raspberry Pi 4)** with **zero internal state, zero `reset()` requirement, and zero handwritten mode-switching logic**.

- **`candidate_A_v30_ppo_it030/` (Primary for `33–35 rad/s` + Zero Self-Contacts):**
  - Trained specifically for the organizers' **`33–35 rad/s` actual max wheel speed** hardware change (both XML damping and lower `v_nl` models) + flipped dyno braking curve.
  - Pre-validated in MuJoCo: **`0 / 297` self-contacts** across `vnl_33`, `damp_33`, `base_40`, `dark-main`, and `G3b`; **`4/4` `B2` 250 N hip & brake pushes (`0` falls)** on `vnl_33` and `base_40`; **`12/12` `±25°` ramps**; **`0/69` `dark-main` eval falls**; **`6.09 m/s`** OB peak (`5.22–5.54 m/s` clean `0ms/0noise`).
- **`candidate_B_v27_r1/` (High-Speed Alternative):**
  - Pre-validated in MuJoCo: **`74/84` pass / `80/84` safe (`base_40`)**, **`77/83` pass / `82/83` safe / `1` fall / `0` SC (`damp_33`)**, **`6/6` `B6` yaw**, **`6.15–6.24 m/s` clean** (`5.47 m/s` at `33 rad/s`), `10/12` `±25°` ramps. *(Note: had `4` falls / `2` SC on `vnl_33` and `1/8` `dark-main` SC.)*

**Goal of this benchmark:** Evaluate **both** candidates identically on **Isaac Sim**, **MuJoCo**, and **Raspberry Pi 4** across every nominal, hardware-change, and edge-case condition to:
1. Verify **zero falls** and **zero self-collisions** across all realistic & edge-case scenarios.
2. Uncover **any remaining edge cases** (launch stalls, braking tip-over, hip splay, knee clearance, yaw tracking, latency sensitivity, payload/CoM shift, or clean-vs-noisy IMU discrepancies).
3. Produce a final side-by-side comparison table and clear winner recommendation.

---

###### 1. Strict Runtime & Physics Contract (DO NOT MODIFY)

Before running any test, verify your simulator/runner matches `deploy.yaml` **bit-for-bit** (a single mismatch silently corrupts rollouts):

| Parameter | Exact Required Value |
|---|---|
| **Control Rate** | `50 Hz` (`policy_dt = 0.02 s`) |
| **Wheel Geometry** | **Cylindrical wheels** (`r = 0.086 m`, half-width `0.027 m`), **NOT** spheres |
| **Approved PD Gains** | `kp = [40.0, 40.0, 40.0, 0.0]`, `kd = [1.15, 0.2, 0.05, 0.9]` (per leg: hip, thigh, calf, wheel) |
| **Joint Order (16-D)** | `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)` |
| **Default Joint Pos** | `FL/FR: [0.0, 0.65, -1.44, 0.0]`, `RL/RR: [0.0, 0.87, -1.37528, 0.0]`; spawn `z = 0.45 m` |
| **Action Mapping** | Legs: `q_target = default + [0.125, 0.25, 0.25] * a`; Wheels: `w_target = clip(5.0 * a, -60, 60)` rad/s |
| **Observation Shape** | `(1, 600)` = `10` frames × `60` dims, **`term_major_oldest_first`** (first frame backfilled `10×`) |
| **Single-Step Obs (60-D)** | `[vel_cmd(3), base_ang_vel*0.25(3), projected_gravity(3), joint_pos_rel(16, wheels=0), joint_vel*0.05(16), last_action(16), pose_cmd(3, zeros)]` |
| **Actuator Limits** | Hip/Thigh: `40 N·m, v_nl=19.0315`; Calf: `80 N·m, v_nl=9.51575`; Wheel: `14 N·m` |
| **Statefulness** | **Stateless** (`final.pt` is a folded TorchScript MLP; `final_rslrl.pt` is also provided if your runner loads RSL-RL format) |

> **Critical Check:** Confirm `history_layout == term_major_oldest_first` (NOT `step_major_newest_first`) and `joint_pos_rel[3::4] == 0.0` (wheel positions zeroed).

---

###### 2. Organizers' Hardware Change (`33–35 rad/s` Actual Max Wheel Speed)

Test **every core suite** under **both** physical realizations of `33–35 rad/s` actual free-spin wheel speed (plus `40 rad/s` baseline for reference):
- **Model A (`damp_33` / `damp_35` — XML viscous damping formula):** `v_nl = 45.0 rad/s`, wheel joint viscous damping `b_w = 0.10707` (`33 rad/s`, `2.84 m/s` rolling ceiling) or `b_w = 0.08317` (`35 rad/s`, `3.01 m/s`).
- **Model B (`vnl_33` / `vnl_35` — lower motor KV / bus voltage):** `b_w = 0.03389`, wheel `v_nl = 36.43 rad/s` (`33 rad/s`) or `v_nl = 38.85 rad/s` (`35 rad/s`).
- **Braking curve:** Test with the organizers' **flipped dyno leg curve** (`org_p50`: plateau `38.71 N·m` hip/thigh, `77.42 N·m` knee) AND pessimistic `60–85%` braking (`org_p85_brk60`).

---

###### 3. Complete Test Matrix (Run for BOTH Candidate A & Candidate B)

###### Suite 1 — Clean Zero-Noise / Zero-Delay Speed & Tracking Sweep (Isaac Sim & Filtered-IMU Parity)
- **Settings:** `obs_noise = 0`, `delay = 0 ms`, flat ground, `mu = 0.8`.
- **Wheel models:** `vnl_33`, `damp_33`, `vnl_35`, `damp_35`, `base_40`.
- **Commands:** Step from standstill (`1.0 s` stand) to `vx_cmd ∈ {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0}` for `12 s` each.
- **Also run:** **100 m dash from standstill** (`vx_cmd = 7.0` and `8.0`), recording time to `100 m`, `peak_1s_vx`, `mean_ss_vx`, lateral lane drift `|y_max|`, `COT`, `knee_min`, `same_side_wheel_min`, `roll_max`, `pitch_max`, falls, and self-contacts.
- **Check specifically for:**
  - Any **stuck-in-rolling launch stall** at `cmd = 6, 7, 8` under `33 rad/s`.
  - **Standstill creep** at `vx_cmd = 0.0` (must be `< 0.05 m`).

###### Suite 2 — Latency, Jitter & Sensor Noise / Filtered-IMU Sensitivity
- **Settings:** Flat ground, `vx_cmd ∈ {3.0, 5.0, 6.0, 7.0, 8.0}`, `vnl_33` & `damp_33`.
- **Cases:**
  1. `20 ms` cmd delay + `1.0×` uniform `deploy.yaml` noise.
  2. `30 ms` cmd delay + `1.0×` noise + `5–10 ms` jitter + `3%` frame drops.
  3. **Clean/filtered IMU with lag:** `0×` noise + `10 ms` / `20 ms` IMU filter lag (verifies clean/filtered hardware IMU works cleanly).
  4. IMU gyro bias `±0.04 rad/s` + gravity tilt bias `±0.02`.

###### Suite 3 — `250 N` Lateral Pushes (`0.1 s`) & Repeated Disturbances
- **Settings:** `20 ms` delay, `1.0×` noise, `vnl_33`, `damp_33`, `base_40`.
- **Cases (both `+250 N` and `-250 N` lateral):**
  1. Cruise (`vx = 4.0–5.0 m/s`) push at **CoM**, **RL hip**, **RR hip**, **FL hip**, **FR hip**.
  2. **Braking push:** `vx = 5.0 → 0.0 m/s` with `250 N` push at **RL hip** and **RR hip** during deceleration.
  3. **Double push:** Two `250 N` pushes `2.0 s` apart (verify stance recovers after the 1st push and survives the 2nd).
  4. **Standing push:** `250 N` push at `vx = 0.0 m/s` (must step/recover without collapsing or drifting away).

###### Suite 4 — Terrain, Slopes, Obstacles & Friction Extremes
- **Steep ramps (`updn`):** `±15°` and `±25°` pitch ramps — standstill hold (`5 s`), climb (`vx = 1.0–2.0 m/s`), descend (`vx = 1.0–2.0 m/s`), and stop on ramp.
- **Side slopes:** `8°` and `10°` lateral roll slopes while cruising (`3.0–5.0 m/s`) and braking.
- **Combined slope:** `-15°` downhill + `8°` side slope (`B4_slope_down15_side8`).
- **Rough ground / bumps / obstacles:** Random `2–6 cm` bumps, `10 cm` box obstacles, uneven terrain (`scene_uneven.xml`).
- **Friction sweep:** Wet/slippery grass (`mu = 0.35, 0.40`) and high friction (`mu = 1.2`) during sprint, hard stop, and yaw turns.

###### Suite 5 — Payload & CoM Offset (`10 kg` Spec)
- **Cases:** `5 kg` and `10 kg` rigid payload on base with CoM offsets `(±0.07, ±0.07, +0.14) m`.
- **Commands:** Standstill, cruise (`2–4 m/s`), sprint (`6–8 m/s`), hard brake (`6 → 0 m/s`), and `200–250 N` push with `10 kg` payload.
- **Check:** No flip on acceleration/braking, `hip_abd` stays reasonable, `0` self-contacts.

###### Suite 6 — Controllability, Yaw, Braking & Edge-Case Command Patterns
- **Yaw (`B6`):** Spin-in-place (`wz = ±0.5, ±1.0 rad/s`) at `mu = 0.4, 0.8, 1.2`; turning while moving (`vx = 3.0–5.0 m/s, wz = ±0.5 rad/s`); slalom (`wz` alternating `+0.5 / -0.5`).
- **Omni / Reverse:** Sideways (`vy = ±0.5 m/s`), reverse (`vx = -0.5 m/s`), reverse immediately after a `6 m/s` sprint.
- **Emergency stop:** `7.0 → 0.0 m/s` step command on `mu = 0.4` and `mu = 0.8` (check no nose-dive / pitch-over).
- **Command chatter & transition hover:** Rapidly toggling `vx_cmd` between `2.5 ↔ 5.5 m/s` every `0.5 s` and hovering right at the Roll→Trot boundary (`3.0, 3.5, 4.0, 4.5, 5.0 m/s`).
- **Long endurance (`90 s` mission):** Mixed stand / cruise / sprint / turn / stop with no reset (check zero drift accumulation or instability).

###### Suite 7 — Onboard Compute Latency (Raspberry Pi 4)
- Benchmark `final.pt` (`torch.jit.load`, `torch.set_num_threads(1)` and `2`, `1,000` iterations after `100` warmup) on RPi-4.
- **Target:** `p99 ≤ 6.0 ms` (hard competition limit `< 20.0 ms`).

---

###### 4. Hard Rejection Gates & Decision Rubric

Log **every** scenario with: `passed`, `fell`, `fell_at_s`, `self_contact_steps`, `self_pairs`, `min_clearance_m`, `knee_min_m`, `same_side_wheel_min_m`, `roll_max_deg`, `pitch_max_deg`, `hip_abs_max_rolling`, `peak_1s_vx`, `mean_ss_vx`, `yaw_ratio`, `lane_max_m`, `cot`.

###### Hard Safety Gates (ANY failure = flagged critical edge case)
1. **Falls:** `0` falls (`pitch` or `roll` must NEVER approach the `70°` hardware safety trip; sim gate `roll ≤ 35°`, `pitch ≤ 30°`).
2. **Self-Collisions:** `0` self-contact steps across all body/wheel/calf pairs (`min_clearance_m > 0`).
3. **Knee Clearance:** `knee_min_m ≥ 0.08 m` (calf link above ground).
4. **Rolling Hip Abduction:** `hip_abs_max_rolling ≤ 0.15 rad` during straight low-speed rolling.

###### Final Selection Rule (Candidate A vs Candidate B)
1. **Primary criterion:** Strictly fewer **falls** and **self-collisions** across Isaac Sim + `vnl_33` + `damp_33` + `250 N` pushes + `10 kg` payload.
2. **Secondary criterion:** Higher sustained **100 m dash speed** & lower **COT** under `33–35 rad/s` (`0 ms` clean & `20 ms` delayed).
3. **Edge-case report:** List every failed or marginal scenario (e.g., `knee < 0.09 m`, `roll > 25°`, `self_contact > 0`, launch stall, or `vx_ratio < 0.7`) with exact parameters so we can patch any remaining gap before final hardware deployment.


---

### Appendix Q. xfarm and xfarm-cli documentation


#### Source: `xfarm_v2.md`

##### xfarm 2.0: suite v1.2.2 and the combined robust table

###### What changed

| | 0.3.1 | 2.0.0 |
|---|---|---|
| envsuite pin | `v1.2.1` | `v1.2.2` (wheel motor-curve fix, environments PR #1) |
| Python | 3.10–3.13 | **3.12+** (CI: 3.12) |
| New command | | `xfarm combined RUN...` |

v1.2.1 and v1.2.2 scores are not comparable: they get separate leaderboard sections, as before.

###### Suite v1.2.2 in one line
v1.2.1 put the 40 rad/s hardware wheel speed into the wheel motor curve as its zero-torque point.
40 rad/s is the speed the wheel *reaches*; the curve's no-load speed is 45 rad/s. So the free wheel
stopped at 3.09 m/s instead of 3.44 m/s, and at 3 m/s only 1.79 N·m was left instead of 3.14 N·m:
the torque gate tripped in steady cruising. v1.2.2 keeps 45 in the curve; 40 still caps the targets.

###### `xfarm combined`: one table from three test pipelines

```
uv run xfarm eval     runs/<exp>/<run>                 # E: envsuite (ranking suite)
uv run xfarm orgcheck runs/<exp>/<run> --terrain       # O: starter-kit sweep (reference physics)
uv run xfarm combined runs/<exp>/<run> ... --sprint    # R: sprint stress, then the table
```

Each folder may hold `eval/`, `orgcheck/` and `combined/sprint.json`; a missing source is
reported (`missing` column) and the row is `incomplete`, never a pass.

| Source | What it adds |
|---|---|
| E envsuite | strict gate, max reliable speed (MRS), stress at 2.0 m/s, 100 m dash, hardware load |
| O starter-kit sweep | the reference physics: falls, forward speed chain, tracking, CoT, terrain |
| R sprint stress | the stress conditions at sprint speed (default 3.0 m/s, 3 seeds), plus a combined worst case, wheel-damping error (x0.5, x2) and leg joint friction; uses envsuite's simulator, so any policy envsuite loads works |

###### Gate (all must hold)
- E gate passes;
- O flat sweep has no fall;
- every R point except `combined_worst` survives on every seed, and the nominal sprint keeps
  torque under 80 % of available for runs of at most 0.1 s.

###### Score, 0–100 (weights; a missing term is dropped and the rest renormalised)

| Term | Weight | Formula (each term 0–1) |
|---|---|---|
| speed | 0.40 | 0.5 · min(1, reliable / 3.44) + 0.5 · min(1, dash speed / 3.44) |
| robust | 0.25 | 0.5 · mean + 0.5 · min of retention over E in-range stress points and all R points |
| tracking | 0.15 | 0.5 · O `track_lin_exp` + 0.5 · max(0, 1 − e / 0.10) |
| terrain | 0.10 | mean of O terrain alive fraction and E terrain-sweep survival |
| efficiency | 0.10 | mean of 1 / (1 + O CoT) and 1 / (1 + E hardware load index) |

- **reliable** = the smallest, over E and O, of the speed actually *reached* at the end of the
  MRS chain (not the command: a policy that plateaus at 3.06 m/s passes a 3.4 command inside the
  10 % band; this uses 3.06).
- **retention** = survival × min(1, mean vx / command).
- **e** = mean |vx − c| / c over the E MRS chain up to the MRS.
- 3.44 m/s = free wheel speed (40 rad/s × 0.086 m).

Ranking: `pass`, then `incomplete`, then `FAIL`; by score inside each group.

###### Checks (the `checks` column; `ok` when clean)
- O headline numbers (`org_falls`, `org_runs`, `org_vx_max_achieved`, `org_cot`,
  `org_track_lin_exp`, terrain falls / runs) recomputed from `runs.csv`;
- E MRS recomputed from `mrs_table`; E gate flag vs its reason count;
- E survival, longest > 80 % torque run and mean forward speed recomputed from the 50 Hz step logs
  (`eval/logs/*.npz`) when they exist;
- any speed above 3.44 × 1.05 m/s is flagged (legs pushing or a simulator exploit: check that the
  real robot can do it).

###### Open for the team (change in `xfarm/combined.py`)
- weights, the 3.0 m/s sprint command and the sprint point list (`SPRINT_POINTS`);
- whether `combined_worst` should join the gate;
- O speed steps are 0.5 m/s (the starter-kit sweep), so its MRS is coarse.

###### Known before this release (not changed here)
- `uv.lock` must be regenerated (`uv lock`) once tag `v1.2.2` exists.
- In a bare CI environment `tests/test_custom_train.py` needs torch and 7 `tests/test_v12.py`
  tests need optional modules; they fail the same way on 0.3.1.


#### Source: `xfarm README.md`

##### xfarm

All commands: [INSTR.md](INSTR.md)

Team farm for training and evaluating PPO locomotion policies for the **DHAV-Hy** wheeled-legged
quadruped (blind: joint states + IMU). You write an experiment, then xfarm:

- trains it on **Kaggle** (a shared, encrypted account pool), **Colab** or **PARAM** (SLURM)
- scores it with the frozen eval suite, [`envsuite`](https://github.com/energy-dust/environments) `v1.2.2` (suite **v1.2.2**)
- ranks it on one combined robust table (`xfarm combined`: envsuite + starter-kit sweep + sprint stress, see [docs/v2.md](docs/v2.md))
- publishes the score to the shared **benchmarks** repo and its `LEADERBOARD.md`; `farm_speed` runs also go to the separate speed board, `LEADERBOARD_SPEED.md` (speed points, higher is better, 5.54 m/s = 100; needs a dhav-envsuite with `farm_speed@2`)

```
experiments/<name>/  →  queue branch  →  worker (any laptop)  →  Kaggle | Colab | PARAM
                                                                      ↓
              LEADERBOARD.md  ←  benchmarks repo  ←  envsuite results.json (+ Drive links)
```

###### Install

Needs Python 3.10–3.13, [uv](https://docs.astral.sh/uv/) and git.

```bash
git clone https://github.com/energy-dust/xfarm && cd xfarm
uv sync --extra train --extra kaggle      # envsuite comes pinned from the environments repo, tag v1.2.2
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
```

- Gamepad for `xfarm teleop`: add `--extra teleop` (pygame). Keyboard works without it.
- Private repos: run `gh auth login && gh auth setup-git` first.
- Hacking on envsuite: `uv pip install -e ../environments` (it overrides the pin; go back with `uv sync`).
- Using plain pip: install envsuite first (`pip install "dhav-envsuite[onnx,torch] @ git+https://github.com/energy-dust/environments@v1.2.1"`), then run `pip install -e ".[train,kaggle]"`.

###### macOS, Windows and Linux

xfarm runs the same on all three. Local commands work on each OS: `submit`, `status`, `worker`/`collect`, `publish`, `render --target kaggle`, CPU eval, the leaderboard build and `pool check`.

- **Training (mjlab) needs Linux and CUDA only.** Run it remotely (Kaggle or the HPC targets) through `xfarm queue`. Don't run it on a laptop.
- MuJoCo GL is chosen per OS: macOS uses `glfw`/`cgl`, Windows uses `glfw`/`wgl`, Linux uses `egl` and then `osmesa`. Set `MUJOCO_GL` to override it.
- `xfarm orgcheck` runs a bash script. On Windows it needs Git Bash or WSL on PATH; without bash it is skipped with a warning.
- Windows: turn on long paths (`git config --global core.longpaths true`, plus the `LongPathsEnabled` registry setting) if a checkout fails.

PowerShell equivalents:

```powershell
git clone https://github.com/energy-dust/xfarm; cd xfarm
uv sync --extra train --extra kaggle
.venv\Scripts\Activate.ps1
$env:MUJOCO_GL = "glfw"          # bash: export MUJOCO_GL=glfw
uv run python -m xfarm status
```

Teammates: start with [docs/TEAM.md](docs/TEAM.md) (setup and new-policy prompts for your AI agent).

###### Policy lifecycle

1. `xfarm new <name> --from baseline` scaffolds `experiments/<name>/` (`config.yaml` + `policy.py`).
2. Change the policy: YAML in `config.yaml`; `configure_env` / `configure_agent` hooks or your own `train(env, exp, log_dir, device) -> torch.nn.Module` in `policy.py`; extra pip packages in `requirements: [...]`.
3. The contract: one PyTorch actor, obs → 16 joint targets at 50 Hz, exportable to TorchScript (`final.pt`), with its own obs normalisation.
4. `xfarm smoke <name>` runs a ~1 min local check (2 CPU iterations + 2 eval scenarios).
5. Commit and push `experiments/<name>`, then `xfarm submit <name>` queues the job on the `queue` branch.
6. A worker laptop (`xfarm worker`, or `xfarm worker --once` for one tick) claims it and runs it on Kaggle or Colab within the session limit (12 h on Kaggle). Videos and checkpoints go to the shared artifacts folder.
7. The run is scored on the frozen suite v1.2.1: 21 scenarios × seeds 0, 1, 2. Stress extras and the starter-kit sweep (`orgcheck`) are reported but unscored.
8. `xfarm results <name>` compares it with the leaderboard.
9. `xfarm publish <run> --push` (or worker auto-publish) adds it to the benchmarks repo. It syncs with origin first and retries a rejected push up to 3 times, never forcing.
10. The leaderboard website redeploys on that push. `xfarm promote <name>` sends a run that passes the gate and ranks first to a full HPC run.

###### One-time setup

| Who | Steps |
|---|---|
| **Everyone** | `cp config/xfarm.example.yaml config/xfarm.yaml`, then fill in `paths.assets_dir`, `paths.starter_dir`, `train.task_id`, `train.task_module` and `worker.name`<br>`git clone https://github.com/energy-dust/benchmarks ../benchmarks`<br>`xfarm doctor` (fix anything marked FAIL) |
[line omitted by sanitiser: sensitive keyword]
| **Admin** | see [docs/ADMIN.md](docs/ADMIN.md): pool, starter dataset, Drive, PARAM |

The robot assets and starter kit are never committed. xfarm finds them through `DHAV_ASSETS_DIR` / `XFARM_STARTER_DIR` or `config/xfarm.yaml`.

###### Test a new policy in 6 commands

```bash
xfarm new wide-net --from baseline        # 1. copy the baseline
$EDITOR experiments/wide-net/config.yaml  # 2. change ONE thing (rewards, nets, curriculum, ...)
xfarm smoke wide-net                      # 3. 2 CPU iterations + 2 eval scenarios (~1 min)
git add experiments/wide-net && git commit -m "exp: wide-net" && git push
xfarm submit wide-net                     # 4. queue it (default target: compute.target)
xfarm status                              # 5. follow it
xfarm results wide-net                    # 6. score vs leaderboard; `xfarm promote wide-net` if it wins
```

- `config.yaml`: PPO, network, curriculum, domain randomization, reward weights, plus `overrides` for any dotted cfg field.
- `policy.py`: optional `configure_env` / `configure_agent` hooks for changes that YAML can't express.
- `policy.py` `train(env, exp, log_dir, device) -> torch.nn.Module` (optional): your own trainer (SAC, ...) instead of rsl_rl PPO. xfarm builds the env (hooks, history init, `RslRlVecEnvWrapper`), calls it, and exports the returned actor like PPO (`final.pt`/`policy.pt`, ONNX best-effort, `deploy.yaml`, `agent.yaml`). The actor maps obs `[N, obs_dim]` → actions `[N, 16]` and **must include its own obs normalisation**. Budget: `exp["algo"]["max_iterations"]` and `exp["algo"]["time_limit_min"]` (minutes or null); the trainer stops itself. `train_summary.json` records `trainer: custom` (PPO: `rsl_rl`). Extra packages: `requirements: [...]` in config.yaml, pip-installed by run-job before training.

###### Deployability: check, export, teleop

The suite scores policies the way the robot runs them, so check these before you submit.

```bash
xfarm check runs/<exp>/<job>             # one 16-output net, 50 Hz, CPU latency, action std
xfarm export runs/<exp>/<job> --out submission/ --name wide-net
xfarm teleop runs/<exp>/<job>            # drive it yourself in the MuJoCo viewer
```

**`xfarm check`** takes a run folder, a policy folder, `final.pt` or `policy.pt`. It never trains anything.

| Check | Rule | Fails when |
|---|---|---|
| `policy_rate` | `deploy.yaml` `policy_dt` = 0.02 s (50 Hz) | another rate (no deploy.yaml → warn) |
| `network` | one TorchScript net, obs → 16 actions (12 joints + 4 wheels), no recurrent state, one output tensor | wrong dims, several outputs, GRU/LSTM |
| `latency` | p99 of batch-1 inference on **one CPU thread** ≤ `checks.laptop_budget_ms` (5 ms) | warn only (laptop timing is a proxy) |
| `action_std` | mean PPO action std from the newest `model_*.pt` ≤ `checks.max_action_std` (0.5) | warn: a noisy policy shakes on hardware |

Every training job runs the checks too (`job_result.json` → `checks`); they never fail a job.

**`xfarm export`** writes a submission folder: `final.pt` (TorchScript; `policy.pt` is a byte-identical alias), `deploy.yaml` (with
`commands: vx_max/vy_max/wz_max`, `policy_dt`, `history_init` and `history_backfill_first_frame`),
`architecture.json` + `architecture.py`, `actor_weights.npz`, a numpy-only `runner.py` (verified
against TorchScript on random inputs), an auto-filled `model.card` and `SHA256SUMS`. Fill in the
`<team>` contact (`--contact`) and anything marked TODO in the card.

**`xfarm ship <run>`** saves a trained and evaluated run in the organiser repo's `submission/`
layout, under `ship/<exp>__<run_id>/` (gitignored; `--out` to change):

```
ship/<exp>__<run_id>/
  SHIP.json               sha256 of every file, run id, iteration, suite, score, xfarm/envsuite versions, checks
  submission/
    final.pt              byte copy of train/model_<N>.pt, the iteration that was exported and evaluated
    deploy.yaml           train/params/deploy.yaml (schema v2, as the task runner wrote it)
    agent.yaml            train/params/agent.yaml
    MODEL_CARD.md         filled from the run's records; "Known limitations" has a TODO for the team
```

It fetches the run first if it is not local, and refuses (non-zero exit, one-line reason) unless:
the run was evaluated on the current suite (`--force` overrides); all files come from that run and
the checkpoint's actor weights match the evaluated TorchScript `policy/final.pt` (≤ 1e-6, plus a
forward-pass check on a zero and random 360-dim obs); weights are finite; `deploy.yaml` lists the 16
joints in organiser order (FL, FR, RL, RR × hip, thigh, calf, wheel); the actor rebuilds the way the
organiser eval does (flat `nn.Sequential` from `mlp.<i>.*`, strict load; also rsl_rl `MLPModel` from
`agent.yaml` when rsl_rl is installed); the activation is elu (the organiser eval reads it from
`params/agent.yaml` next to the checkpoint and otherwise assumes elu); no obs normalisation (its
buffers are dropped by the organiser loader); and `deploy.yaml` `twist_command` equals the trained
velocity limits (speed curriculum ceiling, else the env command ranges). The runner writes
`twist_command` before the curriculum widens it, so most runs need `--fix-velocity`, which rewrites
only those three ranges and records it in `SHIP.json`. Eval command limits that differ from the
trained ones are a warning. Custom architectures (e.g. `him-ppo`) are refused with the list of code
to port into the organiser fork's runner package first.

`--dark <repo>` runs `scripts/eval_hs_dhav1w.sh submission/final.pt` in a clean copy of the
organiser repo (`git archive HEAD`, 1 h timeout). `--into-dark` also copies the folder into
`<repo>/submission/` on a new local branch `submission/<run_id>` and commits it (author `xfarm dev`);
it refuses if `submission/` has uncommitted changes and never pushes.

Training keeps the exported checkpoint plus the newest one (`train.keep_checkpoints`, default 1)
and records `exported_checkpoint`, `exported_iteration` and their sha256 in `train_summary.json`.

**`xfarm teleop <policy>`** drives the policy in the same simulation the suite scores (hardware
limits, DC-motor clip, observation history, reset rule). Commands are stick fractions: vx 0..1 of
`vx_max`, vy and yaw −1..1 of `vy_max` / `wz_max`.

| Input | Does |
|---|---|
| Up / Down | vx ± 10 % |
| Left / Right | yaw ± 10 % (left = counter-clockwise) |
| `,` / `.` | vy ± 10 % (`,` = left) |
| End / Delete | stop |
| Home | reset to the start pose (also automatic after a fall) |
| gamepad (`--extra teleop`) | left stick vx/vy, right stick X yaw, button 0 stop, button 1 reset; `XFARM_PAD_YAW_AXIS=<n>` if yaw sits on another axis |

- `--env slopes_25deg` (any suite scenario) picks the terrain; `--vx-max/--vy-max/--wz-max` override the limits.
- **macOS:** the viewer needs `mjpython`; teleop re-launches itself under it (or run `mjpython -m xfarm teleop ...`).
- **Windows / Linux:** plain `xfarm teleop`. With no display (SSH, CI) it falls back to `--headless`: a scripted
  drive (`--script "2:0,0,0;5:0.5,0,0;3:0,0,0.5"`) that prints telemetry and can record `--video out.mp4`.

###### Unscored extras: organiser sweep and stress scenarios

None of this changes `score`, `rank_key`, the gate or `promote`; it is shown next to the score.

**`xfarm orgcheck <run|policy>`** runs the organiser starter kit's own eval script
(`orgcheck.script`, relative to `paths.starter_dir`) on the TorchScript policy in a
subprocess: forward sweep up to `vx_max` (deploy.yaml `commands.vx_max`, else 5.0), no viewer,
no video, MUJOCO_GL tried in the same order as the suite eval, killed after `timeout_min`. The
starter folder is only read: the script runs in a temporary shadow copy. Outputs land in
`<run>/orgcheck/` (`flat/`, `terrain/`, `orgcheck.json`), and the `org_*` fields plus a status go
to `job_result.json` and `eval/results.json` under `orgcheck`. It runs automatically after
eval in `run-job` (not for the `smoke` profile) and after a full-suite `xfarm eval`
(`--no-orgcheck` skips it). A missing script or a failure is a warning; the job continues.

```yaml
orgcheck:
  enabled: true      # run after eval (needs paths.starter_dir)
  terrain: false     # also run the organiser terrain pass
  timeout_min: 30
  vx_max: null       # null -> deploy.yaml commands.vx_max -> 5.0
```

Fields: `org_status`, `org_vx_max_cmd`, `org_vx_max_achieved`, `org_vx_err_rms`, `org_vy_err_rms`,
`org_yaw_err_rms`, `org_track_lin_exp`, `org_cot`, `org_alive_frac`, `org_falls`, `org_runs`,
and with `terrain: true` `org_terrain_falls`, `org_terrain_runs`, `org_terrain_alive_frac`,
`org_terrain_vx_err_rms`. `xfarm results` shows `org`, `org_vx`, `org_falls`; the leaderboard
CSV gets every `org_*` column and the markdown report two reported-only tables.

**Stress scenarios** (envsuite v1.2.1 group `stress_unscored`): `stress_stairs` (step rise
0 / 0.05 / 0.08 / 0.10 m) and `stress_drop` (drop 0 / 0.05 / 0.10 m in range, 0.20 / 2.0 m out of
range). They run with the full suite and report pass, falls, `max_value_passed`, progress,
`rmse_vx` and CoT per scenario (`<env>_<field>` leaderboard columns), but are never scored.

###### xfarm 2.0: suite v1.2.2 and `xfarm combined`

Python 3.12+. Pins envsuite `v1.2.2`: the wheel motor curve keeps its 45 rad/s no-load speed (v1.2.1
used the 40 rad/s reached speed as the zero-torque point, so the wheel topped out at 3.09 m/s
instead of 3.44 m/s and the torque gate tripped while cruising). `xfarm combined RUN... [--sprint]`
merges the envsuite eval, the starter-kit sweep and new sprint-speed stress points into one gate,
one 0-100 score and a list of recomputed checks. Formulas and open choices: [docs/v2.md](docs/v2.md).

###### Suite v1.2.1 (xfarm 0.3.1)

xfarm 0.3.1 pins envsuite `v1.2.1` (suite **v1.2.1**: the v1.2 scenarios, unchanged). What changed:

- **RC full stick = 5.0 m/s:** `curriculum.speed.x_max: 5.0` in the template and baseline, so `deploy.yaml`
  `commands.vx_max` is 5.0. The export fallback is 5.0 too. Only the cap moved: reaching it may need
  `curriculum.speed_first` and more iterations. The wheel no-slip limit (~3.4 m/s) still bounds the real speed.
- **History starts standing:** `obs.history_init: standing` (new default). After every reset the 6-frame
  history holds 5 standing frames (all zero, gravity [0, 0, -1]) and then the first real frame, in training
  (mjlab history buffers), in `deploy.yaml` (`history_init: standing`), in `runner.py` and in the suite.
  `current` and `zeros` still work, in training as well.
- **Dash score:** the suite normalises the dash speed term by 5.0 m/s instead of 3.5, so dash scores are lower
  than under v1.2. Compare runs only within one suite; v1.2 results stay in their own leaderboard section
  (`xfarm eval <policy> --suite v1.2` re-scores on the old suite).

###### Suite v1.2 (xfarm 0.3)

See [docs/v0_3.md](docs/v0_3.md) for the details. In short:

- **Training metrics:** each iteration appends a line to `train/metrics.jsonl` (reward terms, critic, KL/clip, achieved speed/tilt/CoT, wheel saturation). `train/health.json` flags values outside the healthy bands, NaN events and early instability (episode-length collapse, fall spikes).
- **NaN guard:** `train.nan_guard` (default on) sanitises and resets envs with NaN/Inf obs, rewards or dones, and stops early (exporting the last healthy policy) when more than 5 % of env-steps are bad for 3 iterations in a row. See INSTR.md.
- **Rewards:** `reward_preset: section6` (default) uses the spec section 6 weights. Override them in `rewards:` with either the section 6 or the task name.
- **Termination:** `termination.tilt_deg: 70`. A fall is tilt ≥ 70° and there is no recovery.
- **Randomisation:** `domain_rand.section7: true` applies the spec section 7 ranges the task supports and warns about the rest. `section7_overrides` changes or skips an item.
- **Payload:** the ≥ 10 kg payload is an evaluation stress only. Training keeps ±5 mm COM and adds no mass (`payload: false`).
- **Leaderboard:** v1.2 runs are ranked lexicographically in section 5 order (gate, robust speed, max reliable speed, degradation, dash, hardware load, top speed, CoT). Each row shows the criterion that decided it, plus domain subscores, per-scenario scores and the `simple_sum`. `LEADERBOARD.csv` adds the raw metrics. The ranking is **not** weighted by the judging weights (25/60/5/10) and not dash-weighted.
- **Promotion:** the run must pass the suite gate and rank strictly above the best other entry (`--force` overrides).
- **Export:** `final.pt` is the file to keep in the repo. `policy.pt` is an alias.

###### Suite v1.1 rules and defaults (still apply)

| Rule | What xfarm does |
|---|---|
| Speed is scored (`dash_100m`) | leaderboard shows a **Dash 100 m** column; `curriculum.speed_first` (off by default) holds terrain levels until the speed cap reaches `terrain_after_vx` m/s |
| Slopes up to 25° | `terrain.max_slope_deg: 25` in the template and baseline |
| A few mm of COM / load offset | `domain_rand.com_offset_m: 0.005` (±5 mm on x/y/z); with `payload: false` (default since 0.3) no payload mass is added |
| PD gains are fixed | `pd_gains: unchanged`; `overrides.env` keys with stiffness/damping/actuator are rejected |
| History starts from the current frame (v1.1/v1.2; v1.2.1 starts standing) | `obs.history_init: current` (exported as `history_init: current`, `history_backfill_first_frame: true`) |
| Suites are ranked separately | `results`/`leaderboard --suite v1.2.1`; v1, v1.1, v1.2 and v1.2.1 runs never share a table |

Assumptions (also written into each `model.card`):

- **Command limits** (what stick = 1.0 means): `deploy.yaml` `commands:` > the training speed curriculum
  (`speed_levels` `x_max`, `y_cap`, `yaw_cap`) > the suite default of 5.0 m/s (suite v1.2.1; 3.0 m/s in v1.1/v1.2), 0.5 m/s, 1.0 rad/s.
- **Latency:** the robot computer (Raspberry Pi 4B) has a 20 ms policy tick. Assuming it is about 4× slower
  than a laptop core, the laptop budget is 5 ms p99 on one thread.
- **Friction** comes from the suite scenarios (e.g. grass, marble); xfarm does not change it.

###### Compute targets

| Target | Best for | How it runs | Limits |
|---|---|---|---|
| `kaggle` | default experiments | worker pushes a private GPU kernel on the pool account with the most hours left | 30 GPU h/week per account, 2 running GPU sessions per account (busy accounts are skipped), about 12 h per session (xfarm caps a run at 11.5 h) |
| `colab` | quick personal runs | worker writes `run.ipynb` to Drive; you open it and click **Run all** | your own Colab quota; manual start |
| `param` | promoted full runs (`xfarm promote`) | ssh/rsync to the login node, venv staged there, `sbatch` | compute nodes are offline; needs `config/param.yaml` |
| `local` | debugging | `xfarm train <name>` or `submit --target local` | your machine |

`xfarm submit <name> --target param --dry-run` renders the kernel, notebook or sbatch file without queuing anything.

**Code shipping (no GitHub access remotely).** With `remote.code_source: archive` (the default) the worker builds two wheels on the laptop, envsuite at the tag pinned in `pyproject.toml` (checked against `uv.lock`) and xfarm at the job's commit, and ships them with the job:

| Target | How the wheels travel |
|---|---|
| Kaggle | a private dataset `<pool user>/xfarm-code-<xfarm sha>-<envsuite sha>`, created once per account and commit pair and attached to the kernel (`kaggle.code_transport: inline` embeds them in `run.py` instead) |
| Colab | `jobs/<id>/code/` in the Drive job folder, next to `run.ipynb` (embedded in the notebook if `drive.local_path` is unset) |
| PARAM | uploaded to `<remote_workdir>/code/<key>/` and installed from `file://` |

[line omitted by sanitiser: sensitive keyword]

**Kaggle session limit.** Kaggle runs at most 2 GPU sessions per account. Before claiming, the worker lists each pool account's running or queued kernels with the Kaggle API and skips accounts at `kaggle.max_running_kernels` (2), falling through to the next account. A push the API didn't predict (for example a notebook open by hand in the web UI, which the API can't see) sends the job back to the queue for another account. If every account is busy, the worker prints `all N kaggle pool accounts are busy ...` and leaves the jobs queued.

[line omitted by sanitiser: sensitive keyword]

###### Queue

[line omitted by sanitiser: sensitive keyword]
- A claim is a git commit plus a push, so a rejected push means another worker won and the job is retried. Two workers can never run the same job.
- The Kaggle quota ledger (`ledger/usage.json`) changes in the same commit as the claim.
- Claims that go stale (the worker died) return to the queue after `queue.stale_claim_min`.
- Job JSON holds only the experiment files, commit and budget. Task id, module and paths come from each worker's config.

| Command | Does |
|---|---|
| `xfarm status [--all]` | jobs, state, worker, account, score |
| `xfarm logs <id> [--live\|--follow] [--tail N] [--out FILE]` | print the log; a running Kaggle kernel is read live from the log stream (stops after `--idle-timeout` s without output; `--follow` reconnects until it ends) |
| `xfarm cancel <id>` | cancel in the queue; Kaggle sessions can't be stopped from the API, so it prints the kernel URL to stop it there |
| `xfarm retry <id> [--force]` | requeue (refuses while the remote session still runs; frees the reserved quota) |
| `xfarm worker [--targets kaggle,colab] [--once]` | claim, submit, poll, fetch, publish |
| `xfarm collect <id> --from DIR` | finish a job from a folder you downloaded |
| `xfarm pool usage` | GPU hours per account this week |

###### Train job, then eval job (`train.mode: split`, the default)

A queued run is two jobs:

1. **Train job.** Trains, exports `policy/final.pt` (+ checkpoints, `train_summary.json`,
   `train/health.json`, `train/metrics.jsonl`, `deploy.yaml`), fsyncs everything and leaves with
   `os._exit(0)` without `env.close()`. A simulator teardown that hangs can no longer keep a
   Kaggle session busy until its time limit; the kernel ends COMPLETE (a crash after the fallback
   export ends the same way). `job_result.json` says `eval_status: deferred`.
2. **Eval job** (`kind: eval`, `parent: <train id>`). The worker queues it once the train
   outputs are fetched and `final.pt` is there; a failed train job gets none. `final.pt` travels
   inside the job JSON (base64 tar.gz, as for render jobs), so nothing is uploaded anywhere. It
   runs the frozen suite with the experiment's eval settings (seeds 0..2), on the train job's
   Kaggle account when it is free (else any), prints `[xfarm][eval] i/N scenarios done: <name>`
   as it goes, and exits hard after writing its results. The worker merges `eval/` and the scores
   into `runs/<exp>/<train id>` and publishes that run, so the leaderboard row is the same as a
   combined job's.

Cost: one more kernel start (install + starter kit, a few minutes) and one more queue slot per run;
the train job no longer keeps 90 minutes of its session for the eval.

```bash
xfarm status <exp>                         # shows "train -> eval" links
xfarm eval <train-job-id>                  # (re)queue an eval: any finished train job, also combined ones
xfarm eval <train-job-id> --local          # or score the fetched run folder here
xfarm eval path/to/final.pt --target kaggle --experiment <exp>
xfarm retry <id> / xfarm cancel <id>       # either kind
```

`train.mode: combined` keeps train + eval in one job; `env.close()` then gets
`train.env_close_timeout_s` (60 s) and is abandoned with a warning. `eval_job.budget_h` (2.0) is
the GPU-hour reservation of an eval job. Jobs queued by an older xfarm run combined.

###### Remote eval and `job_result.json`

`xfarm run-job` (what a Kaggle/Colab kernel runs) trains and exports in-process, then evaluates in a
**child process** (`python -m xfarm.safe_eval`), so a crash in MuJoCo rendering can't take the job down:

1. `MUJOCO_GL=egl` with videos; 2. if that crashed with a render error, `MUJOCO_GL=osmesa` with videos;
3. if both failed (or a video attempt hit `eval.timeout_min`), the eval again **without videos**.

`job_result.json` is written right after training (`eval_status: pending`) and again at the end:

| field | values |
|---|---|
| `status` | `done` (policy trained and exported) / `failed` (training or export failed) |
| `eval_status` | `ok` / `no_video` (scored, videos failed) / `failed` (not scored) / `skipped` (`--no-eval`) |
| `artifacts` | `policy_files`, `train_summary`, `checkpoints`, ... |
| `warnings`, `eval_attempts`, `local_eval` | what went wrong per attempt; the command to score it locally |

The worker marks any `status: done` job **done**, with `done with warnings: eval <status>` when the eval
was not `ok`. A run whose result is missing or failed but which has a policy and `train_summary.json` is
collected the same way (`recovered: true`). For an unscored run it prints the local command:

```bash
uv run xfarm eval runs/<exp>/<run> --suite v1.2.1      # writes runs/<exp>/<run>/eval/, updates job_result.json
```

`xfarm eval` accepts a policy file, a `policy/` folder, a run folder (`runs/<exp>/<run>`) or its `out/`.
After that, `xfarm results`, `publish` and `promote` treat the run like any other.

###### Videos on demand: `xfarm render`

The eval films only the dash scenarios (`eval.video_scenarios: dash`; `xfarm eval --video-all` films
all). To film others for a finished run later, without re-scoring it:

```bash
uv run xfarm render --list                                    # scenario names of the frozen suite
uv run xfarm render <exp>/<run> --scenarios stress_push,terrain_sweep_stairs [--seed 1]
uv run xfarm render <exp>/<run> --scenarios all --target kaggle   # small queued GPU job (0.5 h budget)
```

- Uses the policy the eval scored and the run's suite; one episode per scenario with that seed (the eval scores seeds 0, 1, 2).
- Writes `<run>/renders/<scenario>_s<seed>.mp4` and `renders/index.json`. Never touches `eval/` or `job_result.json`.
- Copies the videos to the shared Drive at `runs/<exp>/<run>/renders/` (via `drive.local_path`, or the mounted `drive.colab_root` on Colab). Use `--no-upload` to keep them local.
- `--target kaggle|colab` sends the policy inside the job; a worker collects the videos. The commit you're on must include `xfarm/render.py`, so push it first.

###### Results & leaderboard

- Each run ends with `runs/<exp>/<job>/eval/results.json` from envsuite. Score is 0–100, higher is better, and falls are counted. Suites v1.2 and v1.2.1 add a `selection` block (gate, robust speed, …, domain subscores, `simple_sum`, per-scenario scores). `xfarm leaderboard` also writes `LEADERBOARD.csv`.
- Each suite version has its own leaderboard section. `xfarm results <exp> --suite v1.2.1` and `xfarm leaderboard --suite v1.2.1` filter to one; `xfarm eval <policy> --suite v1` re-scores on an older suite.
- Workers auto-publish full-suite runs to `../benchmarks/runs/<exp>/<run>/` and regenerate `LEADERBOARD.md`. Commits stay local unless `worker.auto_push: true`. To publish by hand, run `xfarm publish <run> [--push]`.
- Smoke, partial or time-budget-cut (`incomplete`) runs and runs with fewer than 3 seeds are never ranked (`publish --allow-partial` forces it).
- Videos and checkpoints go to the shared Drive folder. The benchmarks repo stores only links, and xfarm refuses to commit anything over 50 MB.
- `xfarm promote <exp>` gates the run against the best other entry. Suites v1.2/v1.2.1: the suite gate must pass and the run must rank strictly above it. v1/v1.1: score ≥ best × 1.02 with no extra falls. If it passes, a full PARAM run is queued (`gate:` in the config).

[line omitted by sanitiser: sensitive keyword]

| What | Where | Committed? |
|---|---|---|
[line omitted by sanitiser: sensitive keyword]
[line omitted by sanitiser: sensitive keyword]
[line omitted by sanitiser: sensitive keyword]
| PARAM ssh key | `config/param.yaml` holds only the key's *path* | never (git-ignored) |

[line omitted by sanitiser: sensitive keyword]

###### Troubleshooting

| Symptom | Fix |
|---|---|
| `train.task_id is not set` | fill in `config/xfarm.yaml` → `train` (or set `XFARM_TASK_ID`) |
| `robot assets not found` | set `DHAV_ASSETS_DIR` or `paths.assets_dir` |
| `envsuite x != pinned v1.2.1` / `not the pinned v1.2.1` | `uv sync` (drop the editable override) |
| `xfarm teleop` viewer won't open | macOS: `mjpython -m xfarm teleop ...`; no display: `--headless [--video out.mp4]` |
| `check` warns about latency | shrink the hidden layers; time it on the robot if you can |
[line omitted by sanitiser: sensitive keyword]
| `cannot find envsuite <tag>` / `does not match uv.lock` | point `paths.envsuite_repo` / `XFARM_ENVSUITE_REPO` at an environments clone that has the pinned tag, run `git fetch --tags`, or run `uv lock` after changing the pin |
| `all N kaggle pool accounts are busy` | every account already has 2 running kernels. Jobs stay queued and start when a session ends. Stop stale sessions on kaggle.com |
| mujoco render FAIL (headless) | `export MUJOCO_GL=egl` (or `osmesa`) |
| remote job: `run-job` segfault (-11) after export, no `job_result.json` | fixed in 0.3.1: run-job evaluates in a subprocess (EGL, then OSMesa, then no video) and always writes `job_result.json`. For an older run: `xfarm collect <id> --from runs/<exp>/<run>`, then `uv run xfarm eval runs/<exp>/<run> --suite v1.2.1` |
| `done with warnings (eval failed)` | the policy trained and was collected but not scored. Run the printed `uv run xfarm eval runs/<exp>/<run> --suite ...` locally |
[line omitted by sanitiser: sensitive keyword]
| job stuck in `claimed` | the worker died; the job requeues after 45 min, or run `xfarm retry <id>` |
| Kaggle `push` 401/403 | the account key is stale: `xfarm pool add <name>` again, or `pool disable <name>` |
| Colab job never finishes | open `jobs/<id>/run.ipynb` from Drive and **Run all**; set `drive.local_path` so the worker sees `DONE` |
| remote run ignores my code change | commit and push first; remote runs install xfarm at the job's commit |

Run `xfarm <command> -h` for every flag. Tests: `uv run pytest` (offline); `XFARM_E2E=1 uv run pytest -m slow` for a real CPU smoke.


#### Source: `xfarm-cli README.md`

##### xfarm-cli

One command for testing, training, simulating and shipping DHAV-Hy locomotion policies. This is the main repo, and it uses the other five: `dark`, `environments`, `xfarm`, `GPU_Runner` and `benchmarks`.

###### Set up once

You need Python 3.12 or 3.13, Git, and GitHub access to all 6 repos. If you run the setup with another version, it looks for 3.12 or 3.13 itself.

```bash
gh auth login && gh auth setup-git
git clone https://github.com/energy-dust/xfarm-cli
cd xfarm-cli
python bootstrap.py
```

This clones the other repos next to `xfarm-cli`, leaves any you already have alone, and runs the checks. If something is wrong, it tells you how to fix it.

Using an AI agent? Ready-to-paste prompts for setting up again, putting up a training job and putting up a testing job are in [docs/AGENT_PROMPTS.md](docs/AGENT_PROMPTS.md).

Then run `.venv/bin/xterra` for the menu (on Windows, `.venv\Scripts\xterra`), or use the commands below. Leave a flag out and the command asks. Press Enter to take the bracketed default. Where a list is printed, a number picks that line.

###### Git identity (once per teammate, in every repo you push from)

GitHub rejects a push whose commits carry a private email, and `GPU_Runner` has a privacy scrub (`farm-param scrub`) that reads the staged files and your Git `user.name` and `user.email`, and blocks the commit on a personal email or a forbidden word. A noreply address passes both. `xterra doctor` warns for each repo that isn't set up.

1. On GitHub, open Settings → Emails.
2. Turn on **Keep my email addresses private**.
3. Copy your own noreply address. It looks like `<id>+<username>@users.noreply.github.com`.
4. Set it in each repo you commit to. They sit next to `xfarm-cli`: `GPU_Runner` (every job), `benchmarks` (`test publish`), `dark` (`ship`), plus `xfarm` and `environments` if you edit them.

```bash
for repo in . ../GPU_Runner ../benchmarks ../dark ../xfarm ../environments; do
  git -C $repo config user.email "<id>+<username>@users.noreply.github.com"
  git -C $repo config user.name "<your-github-username>"
done
```

5. Install the scrub hook in `GPU_Runner` (once per clone):

```bash
cd ../GPU_Runner && ../xfarm-cli/.venv/bin/farm-param scrub --install-hook
```

Notes:

- Use your own identity. If you borrow a teammate's, GitHub credits your commits to their account.
- Run it once per clone. You don't repeat it for each job.
- It changes only those repos' commit identity. Your GitHub login, SSH keys and account email settings stay as they are.
- Leave `farm-param scrub` on. Check by hand with `.venv/bin/farm-param scrub --staged` from inside `GPU_Runner`; it prints `scrub: clean` or lists what it blocked.

###### Menu

```bash
xterra
```

```text
xterra
  1. test       score a policy on a farm
  2. train      train a policy on the GPU servers
  3. simulate   smoke test, then run a policy on the Pi with the gamepad
  4. ship       check a policy with dark, then prepare the submission
  5. gpu_bench  free GPUs, running and queued jobs
  6. cpu_bench  free CPU cores, running and queued CPU jobs
Choose a number, or q to quit:
```

| Choice | Runs | What you are asked |
|---|---|---|
| `1` | `xterra test` | Policy file, farm, environments, then `Start this? (y/n)` (Enter means yes) |
| `2` | `xterra train --help` | Nothing. Train needs a subcommand, so use the commands below |
| `3` | `xterra simulate` | Policy file, farm, environment. Then the smoke test, then the Pi |
| `4` | `xterra ship` | Nothing. Prints the leaderboard and how to name a policy |
| `5` | `xterra gpu_bench` | Nothing. One snapshot, then it exits |
| `6` | `xterra cpu_bench` | Nothing. One snapshot, then it exits |
| `q` | | Quit |

`xterra doctor` and `xterra farm` are not in the menu.

If the plan says a job can't run anywhere (for example too many bots for any free GPU), `test` and `train` stop there, remove the files they just made, and exit with a non-zero code. Every command that asks a question can also take the answer as a flag. With no terminal to ask on, it tells you which one is missing.

`--plan-only` prints the fit and starts nothing. It still writes a local card under `GPU_Runner/jobs/` and a copy under `GPU_Runner/release-src/`. Those files are not pushed. Drop `--plan-only` only when you want the job submitted. `--yes` skips the start question and does submit. `--now` starts the job from the bridge machine instead of pushing the card for the bridge.

###### 1. Test

A fast GPU screen with many robots runs first. If you leave the screen on, the reference score runs on CPU afterwards (`RK4`, 16 cores, seeds 0, 1, 2). That CPU score is the one that can go on the leaderboard. `xterra test` with no subcommand is `xterra test run`.

```bash
xterra test run \
  --policy final.pt \
  --deploy deploy.yaml \
  --farm farm_speed \
  --envs course_flat,course_grass \
  --bots 64 \
  --split '{"course_flat": 0.5, "course_grass": 0.5}' \
  --server a100 \
  --plan-only
```

| Flag | Meaning |
|---|---|
| `--policy` | `final.pt`. Asked if omitted. The file must exist |
| `--deploy` | Defaults to `deploy.yaml` next to the policy |
| `--farm` | `farm_base`, `farm_speed`, or `farm_real`. Default when asked: `farm_base` |
| `--envs` | Comma-separated names or numbers from the list, or `all`. A name typed twice runs once. When asked, the farm's environments are listed first, and a mistyped one is asked again. Default when asked: `all` |
| `--bots` | `auto` (default), or a whole number above 0. `auto` uses the most that fit |
| `--split` | JSON shares of bots per environment, for the GPU screen only. Each name must be one of the chosen environments, and each share above 0 |
| `--server` | `auto` (default), `a100`, `h100`, or `rudra` |
| `--no-screen` | Skip the GPU screen and run only the CPU reference score |
| `--plan-only` | Show fit and time. Nothing is submitted |
| `--yes` | Submit without asking `Start this?` |
| `--now` | Start from the bridge machine instead of pushing |

Same run with the short form, which is what the old examples use:

```bash
xterra test --policy final.pt --farm farm_speed --envs course_flat,course_grass
```

After a finished test, publish the CPU score (local commit in `benchmarks`, not pushed) or film environments. `video` needs a GPU and submits immediately. `CODE` is the bundle name, like `test-final-20261107-120000`, under `GPU_Runner/release-src/`.

```bash
xterra test publish xterra_1234 --experiment my-policy
xterra test video test-final-20261107-120000 --farm farm_speed --envs course_flat --server a100
xterra test video test-final-20261107-120000 --farm farm_speed --envs course_flat --now
```

Videos are not copied into git: they stay on the server in `~/IITM15/xterra/<job>/out/video/`, and the job's number is in `xterra gpu_bench`. `publish` only accepts a full suite of the farm, so a one-environment test is refused as a partial suite. `publish` reads `GPU_Runner/results/xterra_1234/out/reference/results.json`. If it is missing: `git -C ../GPU_Runner pull`.

###### 2. Train

Training needs a complete card in `xfarm/experiments/<name>/train_card.yaml`: policy name, summary, paper links (or `papers: none`), architecture, rewards, losses, and hyperparameters. `bots: auto` uses the most bots that fit the chosen GPU. The default is 2,000 iterations. Numbers you pass on the command line override the card. Set `entry` to your own training script in that folder. Set `resume` to a checkpoint in that folder to continue a run.

```bash
xterra train new my-policy --from baseline
xterra train card my-policy
xterra train terrains my-policy
xterra train run my-policy --bots 64 --iterations 100 --server a100 --plan-only
xterra train run my-policy --yes
xterra train run my-policy --now
xterra train compare xterra_1234 xterra_1235
```

| Command | What it does |
|---|---|
| `new NAME` | Creates `xfarm/experiments/NAME/` with `config.yaml`, `policy.py`, and an empty `train_card.yaml` |
| `new NAME --from BASE` | Copies `BASE`'s config and policy. The card still starts empty |
| `card NAME` | Prints whether the card is complete, and every missing field |
| `terrains NAME` | The terrains this task trains on, and how many bots each gets. Needs `mjlab`, which isn't installed by default because it is large: `.venv/bin/python -m pip install -e ".[terrains]"` (or `pip install mjlab==1.5.3`) |
| `run NAME` | Checks the card, shows which GPU fits and when it should finish, then asks `Start this? (y/n)` (Enter means yes) |
| `compare JOB ...` | Last-iteration metrics from each job's `metrics.jsonl` |

###### Rudra: reserve one GPU or both

A Rudra node has 2 GPUs. `train run --server rudra` asks how many to reserve (or pass `--gpus 1` or `--gpus 2`):

| Choice | What happens |
|---|---|
| **1 GPU** | Nothing more to decide. Rudra gives every job **all of a node's memory**, so Slurm will not start another job on the node's other GPU: it stays idle. |
| **2 GPUs** | The job gets the whole node and **both GPUs must be used**. You say how with `--gpu-mode`: **`pair`** = two trainings side by side (this experiment on GPU 0, `--pair OTHER` on GPU 1, each with its own output `out/pipe_a`, `out/pipe_b`; the log tags lines `[a]` and `[b]`; the job fails if either fails), or **`parallel`** = one training across both GPUs (`CUDA_VISIBLE_DEVICES=0,1`, `XTERRA_NUM_GPUS=2`; your trainer has to use them, for example dark's trainer with `--distributed`; it needs an `entry` script, because xfarm's built-in trainer runs on one GPU). |

```bash
xterra train run my-policy --server rudra --gpus 1 --plan-only
xterra train run my-policy --server rudra --gpus 2 --gpu-mode pair --pair my-other-policy --plan-only
xterra train run my-policy --server rudra --gpus 2 --gpu-mode parallel --plan-only   # with an entry script
```

With a mode but no `--gpus`, 2 is assumed. Other servers give one GPU and need no choice. While a 2-GPU job runs, both GPUs are sampled every 30 s into `gpu_usage.csv`; `result.json` gets each GPU's mean utilization, and a GPU under 5 % busy for about 5 minutes gets a warning line in `train.log`. `xterra train compare JOB` shows each pipeline of a pair in its own column. `gpu_bench` marks a node where a 1-GPU job leaves the other GPU idle.

`run` flags: `--bots` (`auto` or a whole number above 0), `--iterations` (a whole number above 0), `--server` (`auto`, `a100`, `h100`, `rudra`), `--plan-only`, `--yes`, `--now`. A very small run is fine: its estimate never shows below 0.01 h.

###### 3. Simulate

If there is no Pi set (`--pi` or `~/.xterra/pi.yaml`), or `deploy.yaml` doesn't say the history length, it stops at once, before any test runs. A CPU smoke test then runs on this machine. If it fails, nothing is sent to the Pi. If it passes, `final.pt`, `deploy.yaml`, and the Pi agent are copied over SSH, checksums are checked, and the policy runs on the Pi at 50 Hz with a USB gamepad. MuJoCo and the live frames stay on the laptop. Physics waits for each action. It ends in PASS or FAIL. The Pi needs Python, PyTorch, and `pygame`. `deploy.yaml` must say the observation history length (`history_size`, `obs_history_length`, or `history_length`).

```bash
xterra simulate \
  --policy final.pt \
  --deploy deploy.yaml \
  --farm farm_base \
  --env terrain_sweep_flat \
  --pi user@raspberrypi \
  --seconds 60 \
  --delay-ms 0 \
  --smoke-only
```

| Flag | Meaning |
|---|---|
| `--policy` | `final.pt`. Asked if omitted |
| `--deploy` | Defaults to `deploy.yaml` next to the policy |
| `--farm` | Asked if omitted. Default: `farm_base` |
| `--env` | One environment. Asked if omitted. Default: the first environment in that farm |
| `--pi` | `user@host`. Or set it once in `~/.xterra/pi.yaml` as `dest: user@host` |
| `--seconds` | How long the Pi run lasts. Default 60 |
| `--delay-ms` | Extra delay added in the simulator, for a delay test. Default 0 |
| `--smoke-only` | Stop after the laptop smoke test. Nothing is copied to the Pi |

`farm_real` has 18 environments (see `farm_real`'s `scoring_v2.md`). A farm with none tells you to run `xterra farm new-env`.

###### 4. Ship

`xterra ship` with no subcommand shows the leaderboard (`benchmarks/LEADERBOARD.csv`, top 10) and tells you how to name a policy. You name it. Nothing is auto-picked.

```bash
xterra ship
xterra ship board
xterra ship check --job xterra_1234 --server a100
xterra ship check --policy ../path/to/export --now
xterra ship generate --check xterra_1240 --job xterra_1234 --message "Update the submission"
xterra ship generate --check xterra_1240 --policy ../path/to/export --yes
xterra ship push
xterra ship collisions --policy ../path/to/export
```

| Command | What it does |
|---|---|
| `ship` / `ship board` | Leaderboard. No job is started |
| `ship check` | Strict check using only `dark`, on a server CPU (8 cores, about 1 h). Submits immediately. There is no `--plan-only` |
| `ship generate` | After a passed check: show a `FLAG:` line if the robot's parts touched each other in MuJoCo (about a minute; `--no-collisions` skips it; it never blocks), replace `dark/submission`, verify, commit. Asks before replacing (Enter means no) and asks again before any push |
| `ship push` | Push `dark`. Asks first (Enter means no) |
| `ship collisions` | A report of how long the robot's own parts touch (self-collision) and how long two legs touch (leg-collision), from MuJoCo contacts in `envsuite`, on this machine. It runs three short scenarios by default (`--envs` to change, `--farm`, `--policy FOLDER` with `final.pt` and `deploy.yaml`). It only reports: it never blocks `check`, `generate` or `push`. `dark`'s own evaluator does not report this, which is why `check` can't judge it |

`check` also refuses a `final.pt` that isn't TorchScript before submitting anything, because the check uses an hour of server time. `check` and `generate` need either `--job` (reads `GPU_Runner/results/<job>/out/export/`) or `--policy` (a folder). The folder must contain `final.pt`, `final_weights.pt`, `deploy.yaml`, and `agent.yaml`. `dark` must have a clean git status. `final.pt` must be TorchScript, not a raw checkpoint, and it must be the same file the check job ran. `--yes` skips only the replace question, never the push question. `--no-verify` skips `scripts/export_final.py --check`. `--server` and `--now` apply to `check` only.

A pass means every dark run finished and none fell. The check also reports top speed. Dark's evaluator does not report self-collision, so this check cannot judge it.

After a push, the Checkpoint workflow copies it to the IIT fork:

```bash
gh workflow run checkpoint.yml -R energy-dust/dark -f dry_run=true
gh workflow run checkpoint.yml -R energy-dust/dark -f message="Update solution"
```

###### 5. gpu_bench

Free GPUs, running jobs, queued jobs, and jobs that finished recently.

```bash
xterra gpu_bench
xterra gpu_bench --watch
xterra gpu_bench --watch --every 30
```

`--watch` refreshes until you stop it. `--every` is the pause in seconds (1 or more, default 30). Rudra shows as unreachable until `gpu-runner connect rudra`.

###### 6. cpu_bench

The same view as `gpu_bench`, for CPU cores: free cores per server, then the CPU jobs (cards with `gpus: 0`, like the reference score of `xterra test`) that are running, queued, or finished recently.

```bash
xterra cpu_bench
xterra cpu_bench --watch
xterra cpu_bench --watch --every 30
```

`--watch` and `--every` work as in `gpu_bench`. With server access it reads the cores live. Without it, it shows what the bridge last published, and `FREE CPU CORES` says `not published yet` until the bridge's next update after this change.

###### Doctor

```bash
xterra doctor
```

Checks git, GitHub access, and that `dark`, `benchmarks`, `environments`, `GPU_Runner`, and `xfarm` sit next to this repo. A repo on a different commit than `repos.lock` is a warning, not a failure. The line under the warning is the checkout that matches the lock.

###### Farms

Not in the numbered menu. `xterra farm` with no subcommand lists the farms and their releases.

```bash
xterra farm
xterra farm list
xterra farm new-env farm_real my_course
xterra farm new-scoring farm_base
xterra farm check farm_real
xterra farm release farm_real
xterra farm rescore farm_base ../benchmarks/runs
```

| Command | What it does |
|---|---|
| `list` | Name, release, environment count, scoring file |
| `new-env FARM NAME` | Creates that environment's `env.yaml`. Then edit it |
| `new-scoring FARM` | Copies the newest scoring file to the next `scoring_vN.md`. It is not active until `release` |
| `check FARM` | Problems that would block a release |
| `release FARM` | Locks environments and the newest scoring as the next `farm@N` |
| `rescore FARM DIR` | Scores each stored `results.json` under `DIR` with the farm's current scoring |

Current farms: `farm_base` (the v1.2.2 suite), `farm_speed` (those environments plus five 100 m courses: `course_flat`, `course_grass`, `course_marble`, `course_bumps_5cm`, `course_bumps_10cm`), and `farm_real@2` (18 sim-to-real environments copied unchanged from the other farms: motor and gain mismatch, latency, contact, payload, surfaces. Its score is half the mean and half the worst scenario). `farm_speed`'s score is the average 100 m time on those five courses. A fall or an unfinished course gives the farm no score.

###### How jobs run

Jobs are named `xterra_####` and run in `~/IITM15/xterra/`. You push a job card to GitHub, and the bridge on the A100 assigns it to a server and publishes the results. So you only need GitHub access, and you can close your laptop. The details are in `GPU_Runner`'s README.

`repos.lock` lists the versions of the 5 repos tested together. `xterra doctor` warns if a repo is on a different commit, so you can still work in them.


#### Source: `xfarm-cli design.md`

##### xfarm-cli design

The team's one tool for testing, training, simulating and shipping DHAV-Hy locomotion policies. Approved in conversation on 2026-11-07.

###### Goal

A teammate clones one repo, runs a one-time setup, and can then train and test policies on the team's GPU servers, check a policy on a Raspberry Pi, and prepare a submission for xTerra, without needing server logins.

###### Rules for building

- Ask the owner before any new system design choice.
- Ask before any push. Nothing is pushed without approval.
- Never touch other people's jobs or existing files on the servers. Use only `~/IITM15/xterra`.
- No private, institute or company names in anything the pipeline publishes.

###### Repos

`xfarm-cli` is the main repo and holds the flows. The other five keep the logic. They are cloned side by side, at versions pinned in `repos.lock`.

| Repo | Owns |
|---|---|
| `xfarm-cli` | `xterra` command, the 5 modules' flows, setup, compatible versions, team guide |
| `environments` | Farms, environments, physics, metrics, scoring |
| `xfarm` | Experiments, train cards, training, evaluation, teleop, submissions, Kaggle |
| `GPU_Runner` | Job cards, bridge, server discovery, estimates, scheduling, logs, results |
| `benchmarks` | Published results, leaderboard, website |
| `dark` | Official code, `submission/`, xTerra's evaluation pipeline |

Teammate setup: clone `xfarm-cli`, run `python setup.py`, run `xterra doctor`. The CLI offers both a menu and plain commands.

###### Compute

| Server | GPUs | Jobs start | Free memory from | Limit |
|---|---|---|---|---|
| A100 | 5 × 40 GB, shared | Directly, with a locked re-check | `nvidia-smi` | None |
| H100 | MIG 10, 20, 40 GB | SLURM slice | SLURM plus real slice memory | 36 h |
| Rudra | 2 × 80 GB per node | SLURM, idle nodes first | SLURM and account quota | 96 h |
| Kaggle T4 | Free tier | Through `xfarm`, estimates and smoke checks only | Estimate | Smoke only |

- **Bridge:** runs on the A100, under its account. Teammates push job cards to GitHub, and the bridge assigns and runs them, then publishes the board and results. It keeps working when laptops are closed. It restarts itself if the server allows it.
- **Rudra access:** the bridge uses its own key, restricted to the A100's address. The owner's fingerprint login on their Mac stays.
- **Job names:** `xterra_####`, in `~/IITM15/xterra/xterra_####/`.
- **Fit:** a job that cannot fit does not start, and the user is told the largest safe bot count. Out-of-memory ends in state `oom` with a clear note.
- **Defaults:** default bots and iterations are measured on all 3 servers, not guessed.

###### Farms

`environments/farms/` holds `farm_base`, `farm_speed` and `farm_real`. Each has `farm.yaml`, one folder per environment, `scoring/scoring_vN.md` and locked `releases/`.

- An environment's `env.yaml` may point to a shared scenario, so farms do not duplicate code.
- Formula blocks in `scoring_vN.md` are what actually runs. `scoring.py` is allowed only for logic a formula cannot express.
- `xterra farm` provides `new-env`, `new-scoring`, `check`, `release` and `rescore`.
- Any change creates the next release, `farm@N`. Raw metrics are stored, so old runs can be re-scored. A new environment with no data shows "needs rerun". Every leaderboard row shows the farm, release and scoring version.
- `farm_base@1` is today's suite `v1.2.2`, with its digests unchanged.
- `farm_speed` has all of `farm_base`'s environments, plus five 100 m courses: flat ground, grass-like ground, marble-like low friction, 5 cm bumps and 10 cm bumps. Its score is the average 100 m time across those five courses, lower is better. A fall or an unfinished run on any course gives no score for the farm. Other environments run and are reported, but are not scored.
- `farm_real` holds the owner's sim2real environments, added later.

###### Module 1: Test

1. Choose farm, environments, policy, bots and bot split.
2. Plan: VRAM needed and time on each server. Refuse unsafe bot counts.
3. Create the job.
4. GPU screen: many bots, fast, not leaderboard-grade. Weak policies stop here.
5. Reference score: `RK4` on server CPU cores, in parallel, seeds 0, 1, 2. This goes on the leaderboard.
6. Live logs, stored continuously.
7. After the run or on request, render videos of chosen environments.
8. Store every metric in the Policy Benchmark Doc, upload to Drive with `rclone`, compute the score.
9. Publish to `benchmarks`. Keep the lab-server hosting, add farm tabs and lazy loading, and fix the `raw_rmse_vy` column that hides lateral weakness.

###### Module 2: Train

1. Create the experiment and ask which environments to train on.
2. Fill in `train_card.yaml`, required before training: policy name, paper links, architecture, rewards, losses, hyperparameters, simulator, training script (optional), bots, bots per environment, target speeds, checkpoint and video rules, GPU choice.
3. Validate the card and run a smoke test.
4. Measure VRAM at small bot counts and predict the full run. Suggest bots and a server once; if the user overrides, use theirs.
5. Create the job and show the time in queue, the training time, and when the final checkpoint and logs should be ready.
6. Run with the built-in mjlab PPO or the user's own script. Log metrics each iteration, flag saturation and save a checkpoint when it happens, save periodic checkpoints.
7. Live logs. Save graphs, `LOSSES_AND_REWARDS.md` and `ARCHITECTURE.md`.
8. Render chosen runs and upload to Drive.

Also: warm start, resume and run comparison. Farm environments convert to mjlab terrains where the geometry fits. Isaac is a placeholder. Defaults: checkpoints every 100 iterations and on saturation, video at the end.

###### Module 3: Simulate

1. Choose environment and policy.
2. CPU smoke test on the laptop. If it fails, stop.
3. SSH to the Pi, copy `final.pt` and `deploy.yaml`, verify the checksum.
4. Live loop over Wi-Fi: MuJoCo and live frames on the laptop, policy on the Pi at 50 Hz, USB gamepad plugged into the Pi. Physics waits for each action, so Wi-Fi delay cannot change the robot's behaviour. Delay tests use a controlled delay added in the simulator.
5. PASS or FAIL: file intact, loads, no crash, no NaN, the Pi's own computing keeps 50 Hz, finishes. No sensor or performance reports.

###### Module 4: Ship

1. Show the leaderboard. The user names the policy; nothing is auto-picked.
2. Strict check using only `dark`: a clean copy of its current commit, sent as a job to a server's CPU, running `scripts/eval_hs_dhav1w.sh` with `TERRAIN=1`, plus `--payload-kg 10`. No `xfarm` or `envsuite` scoring. Fail on any fall or self-collision, and report speed and tracking.
3. On pass and the user's approval, replace the files in `dark/submission`: `final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`, plus the architecture and runner code. Verify with `export_final.py --check`, and repeat the check on the generated `final.pt`.
4. Commit architecture and weights together.
5. Ask before pushing. Then push and run the Checkpoint workflow: dry run, then real.

###### Module 5: `gpu_bench`

`xterra gpu_bench [--watch]` shows free GPUs, running jobs, queued jobs and finished jobs in one view, with elapsed time, time left, queue position and estimated start. Teammates see what the bridge last published.

###### Run record

Each `results/xterra_####/` holds the job and result files, log tail, docs, plots, Doc metrics, score, the exact commit of all 6 repos, and links to videos on Drive.

###### Access and safety

[line omitted by sanitiser: sensitive keyword]
- Teammates need GitHub access to all 6 repos, and nothing else for server jobs. Pi login details stay local to whoever runs Simulate.
- Redaction: a local list of names is applied to everything the pipeline publishes. It matches whole names, case-insensitively, treating `_` and `-` as separators. The files `dark` requires stay as they must be. Existing run names and git history are left unchanged.
- Files over 50 MB never go into git.
- The old `paramfarm` stays while its dispatchers run.

###### Operating systems

`xfarm-cli`, Simulate's laptop side and CPU evaluation work on macOS, Windows and Linux. GitHub Actions checks all three. The bridge and training run on the Linux servers.

###### Already built and to be connected

`GPU_Runner`'s runner, and `xfarm`'s train card, own-script option, saturation flags, graphs and bot split. All of this is uncommitted in the local repos.

###### Known risks

- The A100's disk is 98% full. The bridge is cut off during a campus network outage or A100 reboot, though running jobs continue.
[line omitted by sanitiser: sensitive keyword]
- Rudra's `/scratch` has about 128 GB left in its quota, and files unused for 3 months are deleted.
- `dark`'s check may not include the 250 N push, depending on what its scripts support.
- `dark`'s current policy barely tracks lateral commands. This needs retraining and is not a pipeline task.


---

### Appendix R. Environments repo (envsuite) documentation


#### Source: `environments README.md`

##### DHAV-Hy evaluation suite (`envsuite`)

A frozen, seeded set of evaluation scenarios for the DHAV-Hy wheeled-legged
quadruped (blind: joint states + IMU): suite **v1.1** (16 scenarios, the default)
and the original suite **v1** (10 scenarios, still reproducible with `--suite v1`). Plain MuJoCo on the CPU; runs on macOS,
Windows and Linux. One call evaluates a policy on every scenario and writes a
`results.json` plus one video per scenario.

- **Frozen:** terrain, command schedules, pushes, payloads and (from v1.1) the
  physics rules hash to `envsuite/manifest_v1_1.json` (and `manifest_v1.json` for
  v1); a test fails if they change. Changes need a new suite version.
- **Deterministic:** fixed seeds, single-threaded, no noise or randomisation.
- **Robot not included:** its license restricts redistribution; you point the suite at your copy.

###### Install

Python 3.10–3.13. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/energy-dust/environments && cd environments
uv sync --extra dev                    # add --extra torch / --extra onnx as needed
```

Or into an existing environment:

```bash
pip install "dhav-envsuite[torch,onnx] @ git+https://github.com/energy-dust/environments@v1.1.0"
```

| Extra | Adds | For |
|---|---|---|
| `torch` | torch | `.pt` (TorchScript or rsl_rl checkpoint) policies |
| `onnx` | onnxruntime | `.onnx` policies |
| `mjlab` | mjlab 1.5.3 + torch | `envsuite.mjlab_adapter` (training-side terrains) |
| `dev` | pytest | tests |

###### Set the robot assets

Point the suite at the folder that contains `xmls/dhav1w.xml` and `meshes/`.
There is no default. First match wins:

1. `--assets-dir DIR` (CLI) or `assets_dir=` (Python)
2. `DHAV_ASSETS_DIR` environment variable
3. `robot.assets_dir` in `config.yaml` (copy `config.example.yaml`; git-ignored)

```bash
export DHAV_ASSETS_DIR=/path/to/dhav1w            # macOS / Linux
$env:DHAV_ASSETS_DIR = "C:\path\to\dhav1w"        # Windows PowerShell
envsuite check                                     # assets, MuJoCo, rendering
```

Rendering: native GL on macOS/Windows/desktop Linux. On headless Linux the
suite picks `MUJOCO_GL=egl` (or `osmesa` if only OSMesa is present). If
rendering is unavailable, `evaluate` continues without video (or pass `--no-video`).
An explicit `MUJOCO_GL` that this OS can't use is dropped with a warning. For example, `egl` on
macOS or Windows falls back to the native `cgl`/`wgl`.

PowerShell (Windows) equivalents:

```powershell
git clone https://github.com/energy-dust/environments; cd environments
uv sync --extra dev
.venv\Scripts\Activate.ps1
uv run envsuite check
```

Everything in this repo (evaluation, rendering, tests) runs on macOS, Windows and Linux.
The optional `mjlab` extra (training-side terrains) is Linux/CUDA only; use it on the remote
training machines.

###### Run

```bash
envsuite list                                   # suite v1.2.2; `--suite v1.1` / `--suite v1` for the old lists
envsuite run --policy examples/zero_policy.py --out results
envsuite run --policy model.onnx --out results --scenarios rough_10cm,steps_10cm --no-video --seed 1
envsuite run --policy model.pt --out results --scenarios dash_100m --suite v1.1 --vx-max 3.0 --no-video
envsuite run --policy model.pt --out results_v1 --suite v1   # reproduce suite v1 numbers
```

Options: `--suite v1.2.2|v1.2.1|v1.2|v1.1|v1`, `--history-init standing|current|zeros|deploy`,
`--deploy PATH` (deploy.yaml for the command limits), `--vx-max/--vy-max/--wz-max`.

`--policy` accepts a Python file or module with `make_policy()`, a
`module:attr` / `file.py:attr` spec, a `.pt` file, an `.onnx` file, or the
baselines `zero` / `random`. Also `--episodes K` and `--assets-dir DIR`.
A full run with video takes ~15 min on a laptop-class CPU; `--no-video` is
much faster.

###### Python API

```python
import envsuite

envsuite.__version__        # "1.2.1"
envsuite.SUITE_VERSION      # "v1.2.2" (default); envsuite.SUITES == ("v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2")
envsuite.list_scenarios()   # the 23 v1.2.1 names (21 v1.2 + 2 unscored); list_scenarios("v1.1") -> 16, ("v1") -> 10

policy = envsuite.load_policy("my_policy.py")   # or "pkg.mod:attr", "model.pt", "model.onnx"
res = envsuite.evaluate(policy, scenarios=None, out_dir="results", seed=0, video=True, episodes=1,
                        suite=None,             # "v1.2.2" (default), "v1.2.1", "v1.2", "v1.1" or "v1"
                        history_init=None,      # suite default: "standing" (v1.2.1) / "current" (v1.1, v1.2)
                                                # | "zeros" | "deploy"
                        vx_max=None, vy_max=None, wz_max=None)   # RC full-stick overrides
res["aggregate"]["score"]
```

A policy is any object with `act(obs) -> action` and an optional `reset()`:

```python
import numpy as np
from envsuite.contract import OBS_DIM, ACT_DIM   # 360, 16

class MyPolicy:
    def reset(self): ...
    def act(self, obs: np.ndarray) -> np.ndarray:  # obs: (360,) float32
        return np.zeros(ACT_DIM)                   # (16,)

def make_policy():
    return MyPolicy()
```

**Observation (360):** 6 frames x 60 terms, term-major, oldest first, clipped
to ±100. At reset (v1.2.1 default, `history_init="standing"`) the 5 older
frames hold the nominal standing observation (zero command, gyro, joint offsets,
joint velocities, last action and pose command; projected gravity (0, 0, -1))
and the newest frame is the first real observation. `"current"` (v1.1 / v1.2
default) fills every frame with the first observation, `"zeros"` zero-fills,
`"deploy"` follows the deploy.yaml (`history_init: standing|current|zeros`, else
the flag `history_backfill_first_frame`, which is what v1 does). Terms: velocity command (3), gyro x 0.25 (3), projected
gravity (3), joint pos − default (16, wheels 0), joint vel x 0.05 (16), last
action (16), pose command (3, always 0).
**Action (16):** joints FL, FR, RL, RR x (hip, thigh, calf, wheel). Legs:
position target `default + {0.125, 0.25, 0.25} * a` (kp 40, kd 1). Wheels:
velocity target `clip(5 * a, ±45)` rad/s (kd 0.5). Raw actions clipped to ±100;
DC-motor torque–speed limits apply. Policy rate 50 Hz (required in v1.1), physics 0.5 ms.
Full machine-readable layout: `envsuite.contract.obs_spec()` / `action_spec()`.
A `deploy.yaml` next to a `.pt`/`.onnx` file (or in `params/`) overrides gains and scales.

###### Scenarios

The native DHAV-Hy scenarios in this suite are enumerated below and in
[`external_catalog.yaml`](external_catalog.yaml). The catalog also records the
wheel-legged tasks found in QUADRRL, robot_lab, Wheel-Legged-Lab,
Wheel-Legged-Gym, go2w_rl_gym, and wheel_quadruped_genesis. Those upstream IDs
are references, not drop-in DHAV-Hy tasks: they use different robot models,
simulators, and control interfaces. `dhav_scenario` in the catalog identifies
the closest existing DHAV-Hy analogue where one exists; it does not claim a
port. In particular, the two-leg jump tasks need a separate feasibility and
hardware review before adapting them to this four-legged wheeled robot.

See the [external environment gallery](docs/external-environment-gallery.md)
for the upstream robot renders and simulation previews.

For evaluation, choose any native subset directly:

```bash
envsuite run --policy model.pt --suite v1.2.2 \
  --scenarios terrain_sweep_flat,terrain_sweep_stairs,stress_obstacle
```

For an MJLab training/evaluation config, choose one native scenario per run:

```python
from envsuite import mjlab_adapter

env_cfg = mjlab_adapter.apply_to_env_cfg(env_cfg, "terrain_sweep_stairs")
```

To train on several scenarios, create a run for each selected scenario and
continue from the preceding checkpoint if sequential fine-tuning is intended.
The adapter does not currently randomize among different frozen courses inside
one vectorized training run.

| | Scenario | What it tests |
|---|---|---|
| ![](docs/images/flat_speed_sweep.png) | `flat_speed_sweep` | Flat; forward command steps 0.5 → 5.0 m/s (4 s each). Max stable speed. 42 s |
| ![](docs/images/flat_tracking.png) | `flat_tracking` | Flat; forward, yaw, lateral, spin, diagonal, fast arc, reverse, stop. Main tracking test. 44 s |
| ![](docs/images/rough_5cm.png) | `rough_5cm` | 40 m strip of random bumps up to 5 cm at 2 m/s. Finish 43 m |
| ![](docs/images/rough_10cm.png) | `rough_10cm` | Same with bumps up to 10 cm. Finish 43 m |
| ![](docs/images/steps_10cm.png) | `steps_10cm` | 10 cm square risers up and down at 1.5 m/s. Finish 33.2 m |
| ![](docs/images/slopes_15deg.png) | `slopes_15deg` | Ramps of 5°, 10° and 15° up and down at 1.5 m/s. Finish 41.5 m |
| ![](docs/images/push_recovery.png) | `push_recovery` | 3 m/s cruise and 2 m/s arc; eight 250 N x 0.1 s pushes. 26 s |
| ![](docs/images/payload_shift.png) | `payload_shift` | 10 kg payload at six CoM offsets (6 trials x 11 s) |
| ![](docs/images/low_friction.png) | `low_friction` | Patches with friction 0.5 / 0.4 / 0.3 at 2 m/s with S-turns. Finish 49 m |
| ![](docs/images/mixed_course.png) | `mixed_course` | 100 m: bumps, 10° hill, steps, 10 cm bumps, 3 pushes, at 3 m/s |
| ![](docs/images/dash_100m.png) | `dash_100m` *(v1.1)* | Stand 1 s, then full stick forward (RC 1.0 × `vx_max`) for 100 m on flat ground, then stop (0, 0, 0) for 6 s. 5 m lane |
| ![](docs/images/dash_100m_grass.png) | `dash_100m_grass` *(v1.1)* | Same on grass-like ground: friction 0.6, random bumps ≤ 1.5 cm |
| ![](docs/images/dash_100m_marble.png) | `dash_100m_marble` *(v1.1)* | Same on a smooth marble-like floor, friction 0.4 |
| ![](docs/images/stand_push_250n.png) | `stand_push_250n` *(v1.1)* | Standing, zero command; four 250 N × 0.1 s lateral pushes (±y), 2.5 s apart. 13 s |
| ![](docs/images/slopes_25deg.png) | `slopes_25deg` *(v1.1)* | Ramps of 10°, 20° and 25° up and down at 1.5 m/s. Finish 39 m |
| ![](docs/images/lateral_shuffle.png) | `lateral_shuffle` *(v1.1)* | RC lateral commands (±`vy_max`, with yaw, with creep, quick flicks); counts leg–leg contacts. 27 s |

The robot starts standing at the origin facing +x. A trial ends early on a fall
(tilt > 70°, trunk < 0.15 m above ground, trunk contact, NaN), on crossing the
finish line, or on leaving the course corridor. The dash scenarios end when
the stop phase is over, on leaving the lane (`lane_exit`), when the robot makes
< 0.5 m progress in 5 s after the first 10 s of the go phase (`stalled`), or
after 100 s of go command without reaching 100 m. Exact definitions live in
`envsuite/scenarios.py`; regenerate the images with `python -m envsuite.render_images`.

###### farm_real additions

`farm_real` (see `envsuite/farms/farm_real/`) also runs these. The first four
are the v1 / v1.1 scenarios above, unchanged; the last two are farm-only
scenarios from `envsuite/scenarios_xterra.py` that belong to no frozen suite
and are also in `farm_speed` (where they are reported but not scored).
Run them with `envsuite run --farm farm_real --scenarios <name>`.

| | Scenario | What it tests |
|---|---|---|
| ![](docs/images/steps_10cm.png) | `steps_10cm` | Square-edged 10 cm risers, up and down: a two-step pyramid, single ledges, short 0.4-0.6 m blocks, and a second pyramid with a 1 m top. Cruise command 1.5 m/s |
| ![](docs/images/low_friction.png) | `low_friction` | Three 15 m patches with friction 0.5, 0.4 and 0.3 (the contact uses the patch value, not the wheel's 0.8). Cruise at 2.0 m/s with gentle S-turns |
| ![](docs/images/lateral_shuffle.png) | `lateral_shuffle` | Flat ground. RC-style lateral commands (fractions of `vy_max`): full left and right, lateral with yaw, lateral while creeping forward, and quick left/right flicks. Tracks vy and counts leg-leg contacts |
| ![](docs/images/stand_push_250n.png) | `stand_push_250n` | Standing still with a zero command, the trunk takes four 250 N x 0.1 s lateral pushes (+y, -y, +y, -y) 2.5 s apart. Scores survival, recovery time and drift |
| ![](docs/images/hard_stop_flat.png) | `hard_stop_flat` *(farm)* | Flat ground. Stand 1 s, ramp 2 s, cruise 4 s at 3.0 m/s, then a step command to (0, 0, 0) held for 4 s with no settle window, so the speed error during the stop is what is scored. 11 s |
| ![](docs/images/cross_slope_5deg.png) | `cross_slope_5deg` *(farm)* | A 40 m strip tilted 5 deg across the direction of travel (left side high), the tilt ramping in over 2 m after a flat start pad. Cruise command 2.0 m/s straight ahead; yaw and lateral tracking error show the camber drift. Finish 40 m |

###### Suite v1.2.2

The v1.2.1 scenarios unchanged; one physics fix. Older suites put the 40 rad/s
hardware wheel speed into the wheel motor curve as its zero-torque point, so a
free wheel stopped at 35.9 rad/s (3.09 m/s) and at 3 m/s only 1.79 N·m drive
torque was left (the torque gate trips above 80 % of that, 1.43 N·m, for
more than 0.1 s). v1.2.2 keeps the 45 rad/s no-load speed in the curve (the
starter robot's wheel damping is derived from it); the wheel then reaches
40 rad/s (3.44 m/s) as the robot model intends. The 40 rad/s cap still clips the
wheel velocity targets and the overspeed check. Scores are not comparable with
v1.2.1 (`--suite v1.2.1` reproduces the old numbers).

###### Suite v1.2.1

Default suite from package 1.2.1: the v1.2 scenarios and physics (same 21
environment digests) with three changed defaults, plus two unscored stress scenarios. `v1.2` stays runnable and
reproducible with `--suite v1.2`.

| Default | v1.2.1 | v1.2 / v1.1 |
|---|---|---|
| `vx_max` (RC full stick, used when deploy.yaml / config.yaml do not set one) | 5.0 m/s | 3.0 m/s |
| Dash speed reference (`speed = min(1, avg_speed / ref)`) | 5.0 m/s (= `vx_max` default) | 3.5 m/s |
| History at reset (`history_init`) | `standing` | `current` |

`vx_max` 5.0 is the RC full stick (provisional). It is above the wheel no-slip
speed at the 40 rad/s cap (about 3.4 m/s), so it is a command ceiling, not a
reachable speed; on the dash the speed term therefore tops out below 1.
The v1.2.1 dash runs at the MRS like v1.2 (`vx_max` only when no MRS exists).

v1.2.1 also adds two **unscored** stress scenarios (`stress_stairs`,
`stress_drop`; group `stress_unscored`) that mirror the common starter's
stairs / drop terrains. They run with the suite (23 scenarios) but never enter
the aggregate `score`, `scenario_scores`, the domain subscores, `simple_sum`,
the gate or the ranking; their 21 scored siblings keep their v1.2 digests and
numbers. Results go to `results.json["selection"]["unscored_stress"]` and the
`results.csv` columns `stress_stairs_<field>` / `stress_drop_<field>`
(`pass`, `falls`, `runs`, `max_value_passed`, `progress`, `rmse_vx`, `cot`).
Details: `docs/v1_2.md`.

###### Suite v1.2

Suite of package 1.2.0: 21 benchmark scenarios (command sweep,
terrain sweeps, fine top-speed sweep, standing-start dash with and without a
10 kg payload, turning at speed, a 60 s composite run, 12 stress axes), seeds
0 / 1 / 2, 50 Hz per-step logs and plots, the ordered selection block, domain
subscores and raw metrics in `results.json` / `results.csv`. Falls at |roll| or
|pitch| >= 70 deg. CoT = E / (m g d) = P / (m g v), m includes the payload.
Full description, metric definitions, the reward-term table and the
deviations: [docs/v1_2.md](docs/v1_2.md).

The scenarios below are the v1 / v1.1 ones (`--suite v1.1`).

###### Suite v1.1 rules

These apply to every scenario when `suite="v1.1"` (and, with the v1.2 changes, to v1.2 / v1.2.1); `suite="v1"`
keeps the v1 behaviour bit for bit.

| Rule | v1.1 | v1 |
|---|---|---|
| Joint torque cap (hip, thigh, knee, wheel) | 40, 40, 80, 40 N·m, and never above the deploy.yaml `effort_limit` | deploy.yaml only |
| Joint speed cap (hip, thigh, knee, wheel) | 19, 19, 9.5, 40 rad/s (no torque past it; wheel targets clipped; v1.2.2: the wheel motor curve keeps its 45 rad/s no-load speed, the wheel reaches 40) | deploy.yaml only |
| Policy rate | must be 50 Hz (`policy_dt` 0.02 s), otherwise `ValueError` | any |
| History at reset | filled with the current observation (v1.2.1: standing frames, see above) | deploy.yaml flag |
| Terrain friction | terrain friction wins over the wheel's (contact priority 2) | priority 1, see below |
| Leg–leg contacts | counted; reduce the score (below) | counted, no effect |

The caps are enforced on every physics step: in the PD / velocity law and the
DC-motor torque–speed clip, and as the MuJoCo actuator `ctrlrange` and joint
`actuatorfrcrange`. Details record `max_abs_torque_nm` and
`max_abs_joint_speed_rads` per joint, `torque_within_limits` and
`overspeed_frac` (fraction of steps where a joint ran > 5 % past its speed cap).
Note: the starter MJCF / deploy.yaml cap the wheel at 14 N·m; the effective
cap is the lower of the two, so with the starter files the wheel stays at 14 N·m.

**RC commands.** Scenarios marked `command_mode: rc` (the dash and
`lateral_shuffle`) give commands as stick fractions in [-1, 1] that are scaled
by the full-stick limits `vx_max`, `vy_max`, `wz_max`. For each key the first
found wins: explicit (`--vx-max`, `evaluate(vx_max=…)`), the policy's
deploy.yaml (top level or under `rc:` / `command_limits:` / `commands:` /
`teleop:`, keys `vx_max`, `vy_max`, `wz_max` and a few aliases), `commands:` in
`config.yaml`, then the suite defaults **3.0 m/s, 0.5 m/s, 1.0 rad/s** (v1.1 /
v1.2; v1.2.1: `vx_max` **5.0 m/s**). The values used are written to
`results.json` under `suite_config.command_limits` with their source. The
v1.1 / v1.2 default 3.0 is below the wheel no-slip ceiling of about 3.4 m/s at
40 rad/s × 0.086 m; the v1.2.1 default 5.0 is the RC full stick (provisional)
and lies above it. Set it to your robot's real full-stick speed.

**Friction.** v1 gave the terrain geoms the same contact priority as the
wheels (1), so MuJoCo used the larger of the two frictions (wheel 0.8) and the
low-friction patches in `low_friction` had no effect. v1.1 uses priority 2 so
the terrain value applies: grass-like 0.6, marble-like 0.4 (assumed values,
typical for rubber on grass / polished stone). v1 keeps priority 1 so its
results do not change.

###### Results

```
results/
  results.json            summary (schema below)
  videos/<scenario>.mp4   chase camera, first episode
  details/<scenario>.json full per-trial / per-segment / per-push metrics
```

```jsonc
{
  "schema_version": 1, "suite_version": "v1.1", "envsuite_version": "1.1.0",
  "manifest_sha256": "…", "seed": 0, "episodes": 1, "created_utc": "2026-01-01T00:00:00Z",
  "platform": {"system": "…", "machine": "…", "python": "…", "mujoco": "3.10.0", "numpy": "…"},
  "policy": {"path": "my_policy.py", "sha256": "…"},
  "scenarios": {
    "flat_tracking": {"fell": false, "falls": 0, "trials": 1, "episodes": 1,
      "mean_vx": 1.2, "rmse_vx": 0.3, "rmse_vy": 0.1, "rmse_yaw": 0.2, "cot": 0.8,
      "progress": 0.9, "duration_s": 44.0, "max_vx": 3.0, "termination_reason": "timeout",
      "score": 61.2}
  },
  "aggregate": {"score": 61.2, "falls": 0, "mean_rmse_vx": 0.3, "mean_cot": 0.8,
                "scenarios_run": 1, "complete_suite": false},
  "videos": {"flat_tracking": "videos/flat_tracking.mp4"},
  "suite_config": {"command_limits": {"vx_max": 3.0, "vy_max": 0.5, "wz_max": 1.0,
                   "source": "suite default"}, "history_init": "current", "policy_hz": 50.0,
                   "hw_torque_nm": [40, 40, 80, 40], "hw_velocity_rads": [19, 19, 9.5, 40],
                   "friction_priority": 2}   // v1.1 and later (v1.2.1 default: vx_max 5.0, history_init "standing")
}
```

| Metric | Definition |
|---|---|
| `fell`, `falls` | any / number of trials that ended in a fall |
| `mean_vx` | mean body vx [m/s] while the command vx > 0 (settle windows excluded) |
| `rmse_vx`, `rmse_vy`, `rmse_yaw` | RMS tracking error of vx, vy [m/s] and yaw rate [rad/s] (settle windows excluded); `null` if never measured |
| `cot` | cost of transport E / (m g d), E = ∫ Σ\|τ q̇\| dt; `null` if d < 1 m |
| `progress` | course scenarios: fraction of the course covered; others: path length / commanded path length, clipped to [0, 1] |
| `duration_s` | simulated seconds actually run (all trials) |
| `max_vx`, `max_stable_vx` | best 1 s mean vx; best held sweep step (`flat_speed_sweep`) |
| `leg_collision_s` | seconds with a contact between bodies of two different legs (also `_steps`, `_frac`, `_frac_under_vy` in details) |
| `dash` | dash scenarios: `time_to_distance_s` (go start → trunk at 100 m), `avg_speed_mps`, `peak_speed_mps`, `speed_tracking_err_frac` (RMS vx error / command), `rmse_vy`, `rmse_yaw_rate`, `yaw_drift_deg` (heading change at the mark), `lateral_offset_m` (y at the mark), `stop_time_s` / `stop_distance_m` (stop command → speed < 0.1 m/s for 0.5 s), `lane_exit`, `stalled`, `crossed` |
| `max_drift_m` | `stand_push_250n`: largest horizontal distance from where the robot stood |

With `episodes > 1` the numbers are means over episodes (`falls` is summed).

###### Score

Per scenario, 0–100:

```
tracking   = exp(-(rmse_vx + rmse_vy + 0.5 * rmse_yaw))      # 0 if null
efficiency = 1 / (1 + cot)                                     # 0 if null
score      = 100 * progress * (1 - 0.5 * falls / trials) * (0.6 * tracking + 0.4 * efficiency)
```

Dash scenarios (`dash_100m*`, `dash_standing*`):

```
completion = 1 if the trunk crossed 100 m else 0.5 * progress
speed      = min(1, avg_speed / ref)                 # 0 if not crossed
             # ref = 5.0 m/s in v1.2.1 (the default vx_max), 3.5 m/s in v1.1 / v1.2
quality    = exp(-(rmse_vy + 0.5 * rmse_yaw + 2 * |yaw_drift_rad| + |lateral_offset| / 2.5))
stop       = exp(-stop_time / 2)                     # 0 if it never stopped
score      = 100 * completion * (1 - 0.5 * falls / trials) * (0.6 * speed + 0.25 * quality + 0.15 * stop)
```

`stand_push_250n`:

```
score = 100 * survived_frac * (1 - 0.5 * falls / trials)
            * (0.5 * mean(exp(-recovery_time / 1.0)) + 0.5 * exp(-max_drift / 0.5))
```

v1.1 multiplies every scenario score by `1 - 0.5 * min(1, leg_collision_s / 1.0)`
(one second of leg–leg contact halves it).

`aggregate.score` is the mean over the scenarios run; compare only full-suite
runs (`complete_suite: true`) with the same `suite_version` and `manifest_sha256`.
`aggregate.falls` sums falls; `mean_rmse_vx` / `mean_cot` average the non-null values.

###### mjlab adapter (optional)

`envsuite.mjlab_adapter` builds the same terrains inside an mjlab environment
for training or GPU batch evaluation (`apply_to_env_cfg(cfg, name)`,
`ScheduleDriver`). Heights match the reference terrain within 5 mm. Pass
`suite="v1"` to `apply_to_env_cfg` / `terrain_generator_cfg` for v1 friction
priority, and `ScheduleDriver(cmd_scale=(vx_max, vy_max, wz_max))` for the RC
envs (default: the `suite=` defaults, else the latest suite that has the env); the dash envs switch to the stop command after 100 m as in the reference. mjlab uses
its own timestep and actuators, so official numbers always come from
`envsuite.evaluate` / `envsuite run`. Payloads are not injected by the adapter.

###### Versioning

- Package `1.2.2` (tag `v1.2.2`): suites `v1.2.2` (default), `v1.2.1`, `v1.2`, `v1.1` and `v1`. Pin the tag when installing.
- Package `1.2.1` (tag `v1.2.1`): suites `v1.2.1` (default), `v1.2`, `v1.1` and `v1`.
- Package `1.2.0` (tag `v1.2.0`): suites `v1.2` (default), `v1.1` and `v1`.
- Every suite version keeps its own frozen manifest (`manifest_v1.json`,
  `manifest_v1_1.json`, `manifest_v1_2.json`, `manifest_v1_2_1.json`, `manifest_v1_2_2.json`) and stays runnable with `--suite`. The v1 envs keep
  their v1 digests inside v1.1; their *results* differ under v1.1 because the
  physics rules above changed.
- Bug fixes that do not change episodes: patch release, same suite version.
- Any change to scenarios, physics or metrics: new suite version and manifest.
  Results are comparable only within a suite version (`suite_version` +
  `manifest_sha256` in results.json).

###### Development

```bash
uv sync --extra dev --extra plots && uv run pytest -q    # asset-dependent tests skip without DHAV_ASSETS_DIR
```

License: MIT (code only; the robot model is not included).


#### Source: `CHANGELOG.md`

##### Changelog

###### farm_speed@3: the two farm_real additions

`farm_speed` release 3 adds `hard_stop_flat` and `cross_slope_5deg` (reported, not scored) on top of farm_speed@2, with
`scoring_v2.md` unchanged. The PR #6 merge had overwritten the sealed farm_speed@2 (points, higher is better) with a second
release 2 that used `scoring_v1.md`; release 2 is restored to its original seal and the added scenarios move to release 3.

###### farm_speed@2: speed points

`farm_speed` now scores in points, higher is better, with no cap: a run at 5.54 m/s (100 m in 18.05 s) is 100 points, faster scores
more, slower less. A fall or non-finish scores 0 for that run only; a course is the mean of its 3 seeds, the score the mean of the 5
courses (`scoring_v2.md`). Results now keep every seed's outcome in `dash.seeds`, so partial runs score fairly; runs stored without
it still score (a course with a failed seed counts 0). `scoring_v1.md` and release 1 are unchanged. New formula functions:
`course_points`, `runs_finished`, `runs_total`.

###### 1.2.2: suite v1.2.2

New default suite `v1.2.2`: the v1.2.1 scenarios unchanged (same environment
digests); one physics rule changes. `v1.2.1` and older are unchanged (frozen
manifests, same numbers with `--suite v1.2.1`).

- Wheel motor curve fix (`SuiteProfile.wheel_no_load_from_deploy`). Older
  suites set the wheel DC-motor no-load speed to the 40 rad/s hardware cap.
  But 40 rad/s is the speed the wheel really reaches; the zero-torque
  intercept of the motor curve is 45 rad/s (deploy `velocity_limit`, and the
  starter robot's wheel damping is derived from it:
  14 (1 - 40/45) = 0.2 + 0.0339 x 40). With the cap in the curve a free wheel
  stopped at 35.9 rad/s (3.09 m/s) instead of 40 rad/s (3.44 m/s), and at
  3 m/s only 1.79 N·m of drive torque was left instead of 3.14 N·m, so the
  torque gate (80 % for > 0.1 s) tripped in steady cruising.
  v1.2.2 keeps 45 rad/s in the wheel motor curve and in `tau_avail`; the
  40 rad/s cap still clips the wheel velocity targets, the overspeed check and
  the logged `velocity_limit_rads` (`sim.hw_speed_limit`). Legs unchanged.
- `manifest_v1_2_2.json`; suite aliases `1.2.2`, `v1_2_2`;
  `envsuite.ENV_IDS_V1_2_2` (= `ENV_IDS_V1_2_1`).
- Scores from v1.2.1 and v1.2.2 are not comparable (rank them separately).

###### 1.2.1: suite v1.2.1

New default suite `v1.2.1`: the v1.2 scenarios and physics (same environment
digests) with new defaults. `v1.2`, `v1.1` and `v1` are unchanged (frozen
manifests, same numbers with `--suite v1.2`).

- `vx_max` default 5.0 m/s (RC full stick; provisional), was 3.0. Used only
  when neither the policy's deploy.yaml nor config.yaml sets one. v1.1 / v1.2
  keep 3.0 (`SuiteProfile.default_vx_max`); `envsuite.suites.DEFAULT_VX_MAX`
  is now the latest suite's 5.0 (`LEGACY_VX_MAX` = 3.0).
- Dash speed term `min(1, avg_speed / 5.0)`, tied to the `vx_max` default
  (`SuiteProfile.dash_ref_speed`); v1.1 / v1.2 keep 3.5.
- New `history_init` mode `standing` (the v1.2.1 default): H-1 nominal standing
  frames (default joint pos, zero velocities / actions / commands, gravity
  (0, 0, -1)) then the first real frame. deploy.yaml may declare
  `history_init: standing|current|zeros` (read by `Contract.from_deploy_yaml`).
- `manifest_v1_2_1.json`; suite aliases `1.2.1`, `v1_2_1`.
- `mjlab_adapter.ScheduleDriver(suite=...)`: RC scaling defaults to that
  suite's limits (else the latest suite containing the env).
- `config.example.yaml`: `commands.vx_max` 5.0, `history_init` documented.
- Two unscored stress scenarios in v1.2.1 only: `stress_stairs` (rise 0 /
  0.05 / 0.08 / 0.10 m, 0.20 m treads) and `stress_drop` (0 / 0.05 / 0.10 /
  0.20 / 2.0 m lip 3 m ahead). Reported as pass / falls, progress, tracking
  error and CoT in `selection.unscored_stress` and `results.csv`
  (`<env>_<field>`); excluded from the aggregate score, scenario scores,
  gate, selection, domain subscores and `simple_sum`
  (`envsuite.UNSCORED_ENV_IDS`). The 21 existing digests and scores are
  unchanged; the v1.2.1 `suite_digest` changes. v1.2 is unchanged.

###### 1.2.0: suite v1.2

New default suite `v1.2` (21 scenarios); `v1` and `v1.1` unchanged (frozen
manifests, same numbers with `--suite`). Details: `docs/v1_2.md`.

- Scenarios: `cmd_sweep_flat`, `terrain_sweep_{flat,uneven,stairs}`,
  `top_speed_fine`, `dash_standing`, `dash_standing_payload` (10 kg at +14 cm),
  `turn_at_speed`, `composite_60s`, 12 `stress_*` axes (payload mass / COM,
  voltage, torque constant, Kp, command / observation delay, friction, push,
  rolling resistance, obstacles, slope).
- Seeds 0, 1, 2 by default (`--episodes`), per-seed sensor noise and initial
  joint offsets; first 1 s after each command change excluded from metrics.
- Falls at |roll| or |pitch| >= 70 deg.
- Per-step 50 Hz logs (`logs/*.npz`) and 10 plots (`[plots]` extra, `plot` subcommand).
  Per-body arrays cover the robot bodies only (the payload body is left out), and
  trials of different length are NaN-padded, so payload and no-payload trials share one file layout.
- Point metrics incl. CoT = E / (m g d) with the payload mass, torque
  saturation vs available torque, hardware-load inputs, support margin.
- `selection` block: gate, robust speed, MRS, degradation, dash, hardware load,
  tie-breaks, `rank_key`; domain subscores, raw metrics, per-scenario scores,
  `simple_sum`; `results.csv` / `scenarios.csv`.
- `envsuite.rewards`: the section-6 reward-term table (shared with training).
- Second-simulator check: stub (interface only).
- CLI: `--episodes`, `--workers`, `--no-step-logs`, `--plots`, `plot`.

###### 1.1.0: suite v1.1

New default suite `v1.1` (16 scenarios). Suite `v1` is unchanged and still
runs with `--suite v1` / `evaluate(suite="v1")` (same manifest, same numbers).

- New scenarios: `dash_100m`, `dash_100m_grass` (friction 0.6, bumps ≤ 1.5 cm),
  `dash_100m_marble` (friction 0.4), `stand_push_250n`, `slopes_25deg`,
  `lateral_shuffle`.
- Dash metrics: time to 100 m, average and peak speed, speed-tracking error,
  yaw drift, lateral strafe, stop time and distance, lane exit, stall, falls.
- Hardware caps: torque 40 / 40 / 80 / 40 N·m and speed 19 / 19 / 9.5 / 40 rad/s
  (hip, thigh, knee, wheel), enforced each physics step, recorded per joint.
- 50 Hz policy rate is required.
- RC-style commands: stick fractions scaled by `vx_max` / `vy_max` / `wz_max`
  (explicit > deploy.yaml > config.yaml > defaults 3.0 / 0.5 / 1.0).
- Observation history filled with the current observation at reset
  (`history_init`: `current` | `zeros` | `deploy`).
- Leg–leg self-collision metric; v1.1 scores are reduced by up to 50 %.
- Terrain friction now applies (contact priority 2). In v1 the wheel friction
  0.8 won over the patches; v1 keeps that for reproducibility.
- `manifest_v1_1.json` (also covers the physics rules); `manifest_sha256` and
  `suite_version` in results.json are per suite.
- CLI: `--suite`, `--history-init`, `--deploy`, `--vx-max`, `--vy-max`, `--wz-max`.
- mjlab adapter: friction priority per suite, RC scaling and dash stop in `ScheduleDriver`.

###### 1.0.0: suite v1

First release: 10 scenarios.


#### Source: `v1.2 notes`

##### Suite v1.2

Suite `v1.2` (package 1.2.0) is the benchmark scenario set. Package 1.2.1
adds suite `v1.2.1`, the default: the same 21 scored scenarios and physics
(identical environment digests) with three changed defaults, plus two unscored
stress scenarios (below). `v1.2`, `v1` and
`v1.1` keep their frozen manifests and numbers (`--suite v1.2`).

###### v1.2.1 changes

| Default | v1.2.1 | v1.2 |
|---|---|---|
| `vx_max` fallback (no deploy.yaml / config.yaml value) | 5.0 m/s (RC full stick, provisional) | 3.0 m/s |
| Dash speed term | `min(1, avg_speed / 5.0)` (reference = `vx_max` default) | `min(1, avg_speed / 3.5)` |
| `history_init` | `standing` | `current` |

- `standing`: at reset the 5 older history frames hold the nominal standing
  observation (zero velocity command, gyro, joint offsets, joint velocities,
  last action and pose command; projected gravity (0, 0, -1)); the newest frame
  is the first real observation. The dash starts from standing, so this is the
  history a deployed policy sees at the start line. `current`, `zeros` and
  `deploy` stay available (`--history-init`).
- `vx_max` matters where commands are relative to it: the gate's in-range test
  for sweep points (all v1.2 sweep commands are <= 3.0 m/s, so the gate set does
  not change), the dash / turn fallback when no MRS exists, and RC scenarios of
  older suites run under v1.2.1 defaults through the mjlab adapter. The dash
  still runs at the MRS (fine sweep up to 4.0 m/s).
- 5.0 m/s is above the wheel no-slip speed at the 40 rad/s cap (about
  3.4 m/s), so the dash speed term stays below 1 for any policy; it rescales
  the speed term (x 0.7 vs v1.2) and keeps the ordering of dash speeds.
- `suite_digest` changes (manifest `manifest_v1_2_1.json`, physics keys
  `history_init_default`, `default_vx_max`, `dash_ref_speed`); compare results
  only within one `suite_version`.
- The section-5 ranking (`selection`) and the domain subscores are unchanged
  (the speed domain still normalises by 4.0 m/s).

###### Run

```bash
python -m envsuite run --policy policy.pt --workers 8 --out results     # 21 scenarios x seeds 0, 1, 2
python -m envsuite run --policy zero --scenarios stress_push --episodes 1 --no-step-logs
python -m envsuite plot results/logs/stress_push_s0.npz --out plots     # needs the [plots] extra
```

- Seeds 0, 1, 2 (`--episodes N` uses seeds 0..N-1). Per-seed draws: sensor noise
  (ang vel 0.02 rad/s, projected gravity 0.01, joint pos 0.003 rad, joint vel
  0.05 rad/s, Gaussian std) and an initial joint offset (uniform +-0.02 rad).
- Every tracking metric ignores the first 1 s after each command change.
- A trial is a fall when |roll| or |pitch| >= 70 deg (the same threshold is the
  training default, `envsuite.rewards.TERMINATION_TILT_DEG`), the trunk touches
  the ground or the simulation goes NaN. No self-collision is allowed (gate) and
  no fall recovery is required.
- Two phases: everything except the `mrs` scenarios first, then the maximum
  reliable speed (MRS) is computed and `dash_standing`, `dash_standing_payload`
  and `turn_at_speed` run at it. If no MRS exists the dash uses `vx_max`
  (flagged in `selection.mrs_used_for_dash_and_turn`).
- `--workers N` runs (scenario, seed) jobs in N processes (spawn); about 3.5-4x
  real time per core on a desktop CPU.

###### v1.2.1 unscored stress scenarios

`stress_stairs` and `stress_drop` (group `stress_unscored`, `meta.unscored`)
mirror the common starter's stairs / drop terrains. They are reported only:
they never enter the aggregate `score` (mean over the scored scenarios;
`aggregate.unscored_run` lists them), `scenario_scores`, the gate, robust
speed, MRS, degradation, the domain subscores, `simple_sum` or the ranking.
Adding them changes `suite_digest` / `manifest_sha256` of v1.2.1 but no
existing environment digest or score.

| Scenario | Points | Course | Schedule (per point) |
|---|---|---|---|
| `stress_stairs` | rise 0 (nominal), 0.05, 0.08, 0.10 m | 64 solid steps, 0.20 m treads, 2 m wide, from x = 1 m; 10 m top landing | 1 s stand, 2 s ramp to 1.0 m/s, 6 s at 2.0 m/s |
| `stress_drop` | drop 0 (nominal), 0.05, 0.10 (inside the range), 0.20, 2.0 m | deck 8 m wide ending at a lip 3 m ahead; ground beyond at -h | 1 s stand, 2 s ramp, 10 s at 2.0 m/s |

A point **passes** when every seed survives and travels at least 1 m past the
first stair / the lip (`meta.pass_path_m`: 2.0 m stairs, 4.0 m drop), so
standing still does not pass. Reported per scenario
(`selection.unscored_stress.<env>`): `pass` (all points), `falls`, `runs`,
`max_value_passed` (largest non-nominal value that passed), `progress`
(path length / commanded path, capped at 1), `rmse_vx`, `cot`, and the same per
point under `points`. `results.csv` adds `<env>_<field>` columns; there is no
`s_stress_stairs` / `s_stress_drop` column.

###### Scenarios

| Scenario | Title | Trials | Sim time per seed |
|---|---|---|---|
| `cmd_sweep_flat` | Flat command sweep | 41 | 369 s |
| `terrain_sweep_flat` | Terrain sweep, flat | 17 | 119 s |
| `terrain_sweep_uneven` | Terrain sweep, uneven | 17 | 119 s |
| `terrain_sweep_stairs` | Terrain sweep, stairs | 17 | 119 s |
| `top_speed_fine` | Fine top-speed sweep | 21 | 273 s |
| `dash_standing` | Standing-start dash | 1 | 107 s |
| `dash_standing_payload` | Standing-start dash, 10 kg at +14 cm | 1 | 107 s |
| `turn_at_speed` | Turning at speed | 3 | 69 s |
| `composite_60s` | Composite logged run | 1 | 60 s |
| `stress_payload_mass` | Stress: Payload mass on top | 5 | 65 s |
| `stress_payload_com` | Stress: Payload centre-of-mass offset at 10 kg | 8 | 104 s |
| `stress_voltage` | Stress: Battery supply-voltage factor | 4 | 52 s |
| `stress_kt` | Stress: Motor torque-constant factor | 3 | 39 s |
| `stress_kp` | Stress: Leg proportional-gain scale | 3 | 39 s |
| `stress_cmd_delay` | Stress: Command delay (legs; wheels get half) | 5 | 65 s |
| `stress_obs_delay` | Stress: Observation delay | 3 | 39 s |
| `stress_friction` | Stress: Ground sliding friction | 5 | 65 s |
| `stress_push` | Stress: Lateral push (velocity change) | 5 | 65 s |
| `stress_rolling` | Stress: Rolling-resistance coefficient | 4 | 52 s |
| `stress_obstacle` | Stress: Obstacle height (1 m blocks every 4 m) | 4 | 52 s |
| `stress_slope` | Stress: Slope (incline from x = 3 m) | 4 | 52 s |
| `stress_stairs` | Unscored (v1.2.1): stair rise | 4 | 36 s |
| `stress_drop` | Unscored (v1.2.1): drop height | 5 | 65 s |

Stress axes change one condition at a time at a fixed 2.0 m/s forward command
on nominal ground (friction 1.0, contact priority 2). Each point is a trial with
`meta.inside_training_range`; the first point is the nominal one. Payloads are
boxes welded to the trunk (stress up to 20 kg, COM up to +-7 cm in x/y and
+20 cm in z; the dash variant carries 10 kg at +14 cm). The 250 N x 0.1 s push
is a 1.1 m/s velocity change of the trunk (`stress_push`, `composite_60s`).
Obstacles are 1 m blocks every 4 m, up to 15 cm (10 cm inside the range).
Friction sweeps 1.0 -> 0.08.

###### Per-step logs (50 Hz)

`logs/<scenario>_s<seed>.npz`, one per run, arrays concatenated over trials
(`trial_index`) plus a JSON `meta` (joint names and ranges, trials, terminations,
what is not computable). Per step: time, command, observation as the policy saw
it (with noise / delay), raw and clipped actions, joint targets, joint
position / velocity / torque / available torque, wheel slip and contact forces,
true base pose and velocities, COM, energy, mass, support-polygon margin,
lateral load transfer, collision flags and the section-6 reward terms.

`tau_avail` is a placeholder: the linear DC-motor torque-speed curve (supply
voltage and torque constant scale it under stress), not a measured motor curve.
Velocity estimate and latent are logged only if the policy exposes them.

`envsuite.plots` makes 10 plots per log: 01 command vs speed, 02 tracking
errors, 03 attitude, 04 height and contacts, 05 joint positions, 06 torques vs
available torque, 07 power and CoT, 08 slip, 09 joint limits, 10 reward terms.
`--plots first|all|none` (default: the first seed of each scenario).

###### Point metrics

Per trial (`scenarios.<name>.points[seed][trial]`): survival, peak tilt,
mean speed and errors over the measured part of the last segment, RMSE
vx / vy / yaw rate, peak 0.5 s speed, path length, energy, mass,
**CoT = E / (m g d) = P / (m g v)** with m including any attached payload
(computed as Sum|tau qdot| dt / (g Sum m_t d_t), only when the path is > 1 m),
torque saturation share (>= 95% of available) and the longest run above 80%
(gate: <= 0.1 s), torque-rate / action-rate / slip RMS, peak contact force,
support margin, lateral load transfer, self-collision seconds, trunk contact,
NaN, yaw drift, lateral drift, reward sums; dash points add time to speed,
100 m time, heading and lateral drift at 100 m and CoT while going.

###### Selection (ranking)

`results.json["selection"]` is the benchmark's ordered selection; entries are
compared lexicographically (`envsuite.selection.rank_key` / `compare`), each
criterion quantised by a tolerance (`TOL`) so that smaller differences fall
through to the next one:

1. gate pass (any fail on a gate point fails the policy; reasons listed)
2. robust speed: min over in-range stress points of mean(survival x speed), tol 0.05 m/s
3. maximum reliable speed (MRS), tol 0.1 m/s
4. degradation beyond the training ranges (lower is better), tol 0.02
5. dash 100 m time (lower is better), tol 0.5 s
6. hardware load index (lower is better), 5% relative tolerance
7. tie-break: nominal top speed, then CoT

The aggregate 0-100 `score` (v1.1 formula over the v1.2 scenarios; dash speed
reference 3.5 m/s in v1.2, 5.0 m/s in v1.2.1) is still
reported but does not rank v1.2 entries.

###### Domain subscores, raw metrics, columns

`selection.domains.scores` holds seven normalised 0..1 subscores (higher is better):

| domain | definition |
|---|---|
| speed | MRS (else nominal top speed) / 4.0 m/s, capped at 1 |
| tracking | exp(-(RMSE vx + RMSE vy)) over in-range command-sweep points |
| controllability | exp(-(yaw-rate RMSE over yaw sweep points and turning + dash heading drift in rad)) |
| stability | mean survival over all non-stress points and the push axis |
| efficiency | 1 / (1 + CoT at the nominal stress point) |
| self_collision | exp(-total self-collision seconds) |
| robustness | 0.5 x robust speed / 2.0 m/s + 0.5 x (1 - degradation) |

`selection.domains.raw`: average speed, MRS, RMSE vx / vy / yaw rate, yaw
drift, lateral drift, stop time, CoT, fall count, survival rate, push survival,
self-collision seconds, robust speed, degradation.

- `simple_sum`: unweighted sum of the 7 subscores (missing = 0), 0..7.
- `scenario_scores`: per-scenario 0..100 scores.

Neither enters the ranking; they are for side-by-side comparison. `results.csv`
has one row with every column (`gate`, ranking criteria, `d_<domain>`,
`raw_<metric>`, `s_<scenario>`, `simple_sum`, `score`);
`scenarios.csv` has one row per scenario.

###### Judging weights (for reference)

Final judging: 25% hidden simulation benchmark, 60% real 100 m dash (two
attempts, best counts), 5% novelty, 10% report. Only the simulation part is
measurable here; the dash scenarios are the closest proxy for the 60% part.
The leaderboard order is NOT re-weighted toward the dash: it stays the ordered
selection above.

###### Second simulator

`second_sim` is a stub: an interface check (16 actions, 50 Hz policy, a finite
action for a zero observation) that passes or fails the gate; no second physics
engine runs yet.

###### Reward terms (section 6, reference table)

Logged per step and used as xfarm's training defaults (`envsuite.rewards`):

| term | group | weight | definition |
|---|---|---|---|
| `track_lin_vel_x_exp` | tracking | 1 | exp(-(vx - cx)^2 / s(c)^2), s(c) = 0.25 + 0.15 |c| |
| `track_lin_vel_x_lin` | tracking | 0.3 | 1 - min(|vx - cx| / max(|cx|, 0.5), 1) |
| `track_lin_vel_y_exp` | tracking | 1 | exp(-(vy - cy)^2 / s(c)^2) |
| `track_lin_vel_y_lin` | tracking | 0.3 | 1 - min(|vy - cy| / max(|cy|, 0.5), 1) |
| `track_planar_vel_1s` | tracking | 0.5 | exp(-|mean_1s(v_xy) - c_xy|^2 / s(|c|)^2) |
| `track_yaw_rate` | tracking | 1 | exp(-(wz - cwz)^2 / 0.25) |
| `progress` | tracking | 1 | clip(v_xy . c_xy / max(|c_xy|, 0.1)^2, -1, 1); 0 without a command |
| `lin_vel_z_l2` | body_stability | -2 | vz^2 |
| `ang_vel_xy_l2` | body_stability | -0.05 | wx^2 + wy^2 |
| `orientation_l2` | body_stability | -2.5 | gx^2 + gy^2 (projected gravity) |
| `base_height_l2` | body_stability | -5 | (h - h_nominal)^2 |
| `leg_torque_l2` | effort | -2e-05 | sum leg tau^2 |
| `leg_action_rate_l2` | effort | -0.08 | sum leg (a_t - a_t-1)^2 |
| `leg_action_acc_l2` | effort | -0.04 | sum leg (a_t - 2 a_t-1 + a_t-2)^2 |
| `wheel_action_rate_l2` | effort | -0.01 | sum wheel (a_t - a_t-1)^2 |
| `wheel_action_acc_l2` | effort | -0.005 | sum wheel (a_t - 2 a_t-1 + a_t-2)^2 |
| `mech_power` | effort | -5e-05 | sum |tau * qdot| |
| `contact_force_moving` | effort | -2e-05 | sum wheel normal force^2 while |c| > 0.1 |
| `wheel_air_time` | contact | -1 | number of wheels off the ground x dt |
| `touchdown_count` | contact | -0.005 | wheels touching down this step |
| `soft_landing` | contact | -0.002 | normal force at touchdown |
| `hip_deviation` | posture | -0.1 | sum |q_hip - q_hip_default| |
| `joint_position` | posture | -0.5 | sum (q_leg - q_default)^2 |
| `stand_still` | posture | -0.5 | sum |q_leg - q_default| when |c| < 0.1 |
| `motion_without_command` | posture | -0.005 | sum qdot_leg^2 when |c| < 0.1 |
| `off_direction_motion` | posture | -0.5 | speed perpendicular to the commanded direction, squared |
| `joint_limits` | posture | -1 | sum leg max(0, -distance to limit) |
| `self_collision` | posture | -1 | 1 on a self-contact step |

Episode termination at |roll| or |pitch| >= 70 deg.

###### Deviations from the benchmark text

- Terrain seeds are fixed per scenario (bumps seed 1201 etc.); only noise and
  initial offsets vary with the seed.
- Observation delay is rounded to whole policy steps (20 ms); command delay is
  exact (physics-step resolution).
- Gate and degradation use the benchmark's documented training ranges, not the
  policy's own randomisation ranges.
- Second simulator: stub (interface check only).
- Stress axes use a fixed 2.0 m/s command (not a fraction of the MRS).
- Rolling resistance 0 is the nominal point (nominal ground has none).
- Pushes are applied as an instantaneous trunk velocity change (250 N x 0.1 s
  on the trunk is about 1.1 m/s), not a force over 0.1 s.
- Turning and composite runs are not gate points (logged and scored only).
- The leaderboard is not dash-weighted (judging weights documented only).


---

### Appendix S. GPU_Runner documentation and board snapshot


#### Source: `gpu_runner README.md`

##### GPU_Runner

Turns train and test code into named GPU jobs (`xterra_####`) on the team's servers. It shows how much of each GPU is free, estimates time and memory before a run, picks a server, and keeps logs and results.

```
teammate (any OS)        GitHub                    bridge (one machine)         servers
gpu-runner submit  --->  jobs/my-run.yaml  ----->  checks memory and time  -->  A100, H100, PARAM Rudra
gpu-runner status  <---  BOARD.md, results/  <---  follows, collects       <--  ~/IITM15/xterra/xterra_####/
```

[line omitted by sanitiser: sensitive keyword]

###### For teammates

One-time setup, on macOS, Windows or Linux:

```bash
git clone https://github.com/energy-dust/GPU_Runner.git
cd GPU_Runner
python -m venv .venv
.venv/bin/pip install -e .         # Windows: .venv\Scripts\pip install -e .
```

Then for each job:

```bash
gpu-runner new my-run                 # writes jobs/my-run.yaml
# put your code in release-src/my-run/, then fill in the card
gpu-runner plan jobs/my-run.yaml      # will it fit, how long on each server
gpu-runner submit jobs/my-run.yaml    # pushes it; the bridge starts it
git pull && gpu-runner status         # the board
git pull && gpu-runner gpus           # free VRAM per GPU, as last published
gpu-runner cancel xterra_1234
```

Results appear in `results/xterra_####/`: the last lines of the log, `result.json` and everything your job wrote to `$XTERRA_OUT`.

**Estimates are rough** until a run has been measured. After a run, its measured peak VRAM replaces your estimate for later runs of the same code and bot count.

###### If a job will not fit

A job that cannot fit does not start. The board says why, and how many bots would fit:

```
Nothing can take this job right now (it needs 18.0 GiB per GPU).
  a100: needs 18.0 GiB + 3 margin, best free is 11.3
Change it: at most 2048 bots fit in the largest free space (11.3 GiB). Set `bots: 2048`.
```

If a job still runs out of memory, for example because someone else's job grew, it ends with state `oom` and a clear note. Save checkpoints to `$XTERRA_OUT` so a run can continue from one.

###### How each server works

| Server | GPUs | How jobs start | Time limit |
|---|---|---|---|
| `a100` | 5 × A100 40 GB, shared | Directly, on the GPU that fits, after a locked re-check of free VRAM | None |
| `h100` | H100 split into 10, 20 and 40 GB MIG slices | SLURM, requesting a slice | 36 h |
| `rudra` | 2 × A100 80 GB per node | SLURM, on fully idle nodes first | 96 h |

- Other people's jobs are never touched. Only free VRAM and free slots are used.
- If a GPU fills up between the check and the launch, the job moves to the next one, or waits in the queue.
- A job only writes inside its own `xterra_####` folder.

###### For the bridge owner

One machine runs the bridge (macOS or Linux, with `git`, `ssh` and `rsync`). **Never run two bridges.**

```bash
mkdir -p ~/.xterra && chmod 700 ~/.xterra
cp templates/servers.example.yaml ~/.xterra/servers.yaml      # fill it in; never commit it
[line omitted by sanitiser: sensitive keyword]
chmod 600 ~/.xterra/*

gpu-runner connect                    # logs in; Rudra asks for the fingerprint, then lasts 8 hours
gpu-runner install-server             # once per server, and again when dark, environments or xfarm change
gpu-runner gpus
tmux new -s bridge 'gpu-runner bridge'
```

You can also start a job right away and watch its log, with `gpu-runner run <card> --follow`. If Rudra's connection expires, run `gpu-runner connect rudra`. Until then its jobs wait, and the other servers carry on.

###### Connection reliability and job safety

Rudra has about ten login nodes behind one address, and any one can refuse a login or time out. The bridge copes with that instead of marking the server offline.

- **Connections.** A key login tries up to 6 times (each try may reach another login node) and keeps a pool of 2 connections to different login nodes. A command whose connection drops moves to the next connection and runs again, up to 3 times. A lost connection is re-opened later. Set `pool:` under a server's `ssh:` to change the size.
- **No hammering.** When a whole round of logins fails, the bridge waits 30 s before logging in again, then 1, 2, 4 ... up to 15 minutes (a success resets it); status checks during the wait fail at once without touching the network, and `gpu-runner connect` still tries immediately. If the network gives no answer at all ("connect to host ... timed out") it stops after 2 tries instead of 6, because another try cannot reach another login node. An open connection keeps working throughout.
[line omitted by sanitiser: sensitive keyword]
- **Server health on the board and in `gpu_bench`.** *Healthy*: the last check worked and at least 8 of the last 10 did. *Degraded*: it answers but flakily, or the last check failed while an answer came in the last 3 minutes (the last known GPUs stay on the board, marked "last known"). *Stale*: no answer for 3 to 15 minutes. *Unreachable*: no answer for 15 minutes. One failed check never shows a server as offline, and a job is never started from the older view.
- **Check a connection:** `gpu-runner probe rudra --count 100 --churn 5` asks 100 questions and forces a fresh login every 5, then reports how many were answered, the login nodes used, and how many attempts were retried.

###### What is here

| Path | What |
|---|---|
| `gpu_runner/` | The code |
| `jobs/` | Job cards |
| `BOARD.md`, `gpus.json` | What is free and running, written by the bridge |
| `results/` | Each job's results, written by the bridge |
| `templates/` | The job card and the private server settings |
| `examples/` | Small check jobs |
| `paramfarm/`, `legacy/` | The old queue, built for another project. Still running on Rudra, so kept until it is stopped |


#### Source: `BOARD.md`

##### GPU board

_Updated 2026-12-04 04:04 IST_

###### Servers

| Server | Health | Recent checks | Last answer |
|---|---|---|---|
| a100 | Healthy | 10/10 worked | 1 s ago |
| h100 | Unreachable | 0/10 worked | - |
| rudra | Unreachable | 0/10 worked | - |

###### Free GPUs

| Server | GPU | Slot | Free VRAM (GiB) | Total (GiB) | Free units | Busy % |
|---|---|---|--:|--:|--:|--:|
| a100 | NVIDIA A100-PCIE-40GB | 0 | 29.1 | 40.0 | 1 | 48 |
| a100 | NVIDIA A100-PCIE-40GB | 1 | 14.1 | 40.0 | 1 | 94 |
| a100 | NVIDIA A100-PCIE-40GB | 2 | 27.0 | 40.0 | 1 | 0 |
| a100 | NVIDIA A100-PCIE-40GB | 3 | 31.3 | 40.0 | 1 | 0 |
| a100 | NVIDIA A100-PCIE-40GB | 4 | 31.3 | 40.0 | 1 | 0 |
| h100 | unreachable: h100: not trying to log in again for 442 s (the last 45 roun | | | | | |
| rudra | unreachable: rudra: not trying to log in again for 49 s (the last 43 roun | | | | | |

###### Jobs

| Job | State | Server | Slot | Goal | Submitter | Note |
|---|---|---|---|---|---|---|
| xterra_1329 | done | a100 | 2 | Vectorized S2 (ESIKF+GMO, beta-NLL, SwAV) and cuBLAS-safe S3 | builder |  |
| xterra_1328 | done | a100 | 4 | Pulsar S4 Hybrid retry with valid rollout prefixes, sprint a | builder |  |
| xterra_1327 | failed | a100 | 2 | Fast vectorized S2 (ESIKF+GMO, beta-NLL, SwAV) and S3 (confo | builder | exit 1; see train.log |
| xterra_1326 | done | a100 | 2 | rarl-mk7 GPU smoke | team |  |
| xterra_1325 | done | a100 | 2 | rarl-mk7 GPU smoke | team |  |
| xterra_1324 | cancelled |  |  | rarl-mk7 GPU smoke | team | cancelled by request |
| xterra_1323 | failed | a100 | 4 | Train Pulsar S4 from Hybrid 6383842 measured MuJoCo rollouts | builder | exit 1; see train.log |
| xterra_1322 | failed | a100 | 0 | Matched S2 and S3 retry with paired calibration, fixed-prior | builder | exit 1; see train.log |
| xterra_1321 | failed | a100 | 1 | S2 grip expert, seed 2: grip-only GRU / 3-Gaussian mixture / | <redacted> | exit 1; see train.log |
| xterra_1320 | failed | a100 | 1 | S2 grip expert, seed 1: grip-only GRU / 3-Gaussian mixture / | <redacted> | exit 1; see train.log |
| xterra_1319 | done | a100 | 1 | S2 grip expert, seed 0: grip-only GRU / 3-Gaussian mixture / | <redacted> |  |
| xterra_1318 | done | a100 | 0 | S2 on Pacejka tyre physics (~1 h): same 80 worlds, seed and  | <redacted> |  |
| xterra_1317 | done | a100 | 0 | S2 quick round 2: all 9 held-out drivers, seed 0, up to 100  | <redacted> |  |
| xterra_1316 | done | a100 | 0 | S2 quick round 1 (short): 10 estimator arms incl. new ideas  | <redacted> |  |
| xterra_1315 | cancelled | a100 | 2 | S2 transfer study, seed 2 (rerun of xterra_1314, which hit G | <redacted> | cancelled by request |
| xterra_1314 | failed | a100 | 1 | S2 transfer study, seed 2: TCN vs GRU vs LRU (+ t-head, rand | <redacted> | exit 1; see train.log |
| xterra_1313 | cancelled | a100 | 0 | S2 transfer study, seed 1: TCN vs GRU vs LRU (+ t-head, rand | <redacted> | cancelled by request |
| xterra_1312 | cancelled | a100 | 1 | S2 transfer study, seed 0: TCN vs GRU vs LRU (+ t-head, rand | <redacted> | cancelled by request |
| xterra_1311 | failed | a100 | 1 | Train & ablate Stage 2 (ESIKF+GMO, beta-NLL, SwAV) and Stage | builder | exit 1; see train.log |
| xterra_1310 | done | a100 | 2 | Train sf_brake_sprint | team |  |
| xterra_1309 | done | a100 | 2 | Train sf_brake_mid | team |  |
| xterra_1308 | done | a100 | 2 | Train sf_roll_r4 | team |  |
| xterra_1307 | done | a100 | 4 | Train sf_mid_l13 | team |  |
| xterra_1306 | done | a100 | 1 | Train sf_roll_long | team |  |
| xterra_1305 | done | a100 | 2 | Train sf_mid_long | team |  |
| xterra_1304 | done | a100 | 2 | Train sf_mid_smoke | team |  |
| xterra_1303 | cancelled | a100 | 2 | Train sf_mid_long | team | cancelled by request |
| xterra_1302 | done | a100 | 2 | X3b hedge: exact job-1297 recipe (team RMA r10j warm start,  | team |  |
| xterra_1301 | done | a100 | 1 | X3: fine-tune team RMA r10j (the base that climbs 8 cm stair | team |  |
| xterra_1300 | done | a100 | 2 | X2 stairs: fine-tune team RMA r10k with a real stair curricu | team |  |
| xterra_1299 | done | a100 | 0 | X1 driving policy: fine-tune team RMA r10k (sim2real-policy) | team |  |
| xterra_1298 | done | a100 | 2 | X1 driving policy: fine-tune team RMA r10k (sim2real-policy) | team |  |
| xterra_1297 | done | a100 | 1 | X1 driving policy: fine-tune team RMA r10j (sim2real-policy) | team |  |
| xterra_1296 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1295 | done | a100 | 2 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1294 | done | a100 | 2 | x1281 sweep PART 2 wave shard 1/2 from block 1000 | team |  |
| xterra_1293 | done | a100 | 2 | x1281 sweep PART 2 wave shard 0/2 from block 1000 | team |  |
| xterra_1292 | done | a100 | 2 | x1281 sweep PART 2 wave shard 2/3 from block 0 | team |  |
| xterra_1291 | done | a100 | 2 | x1281 sweep PART 2 wave shard 1/3 from block 0 | team |  |
| xterra_1290 | done | a100 | 2 | x1281 sweep PART 2 wave shard 0/3 from block 0 | team |  |
| xterra_1289 | done | a100 | 2 | x1281 sweep PART 1 wave shard 4/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1288 | done | a100 | 2 | x1281 sweep PART 1 wave shard 3/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1287 | done | a100 | 2 | x1281 sweep PART 1 wave shard 2/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1286 | done | a100 | 2 | x1281 sweep PART 1 wave shard 1/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1285 | done | a100 | 2 | x1281 sweep PART 1 wave shard 0/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1284 | done | a100 | 2 | x1281 sweep BENCH: gate (flat 100 m at the deploy.yaml max c | team |  |
| xterra_1283 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1282 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1281 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1280 | done | a100 | 2 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1279 | oom | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team | ran out of GPU memory; the card needs fewer bots or a bigger GPU |
| xterra_1278 | oom | a100 | 2 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team | ran out of GPU memory; the card needs fewer bots or a bigger GPU |
| xterra_1277 | done | a100 | 0 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1276 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1275 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1274 | done | a100 | 0 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1273 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1272 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1271 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1270 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |


#### Source: `card.yaml`

```text
# PARAM experiment card. Fill every field, then: farm-param check queue/CARD_ID.yaml
# Guide: docs/USER_GUIDE.md. Settings the fine-tuning release understands: release-src/ft/recipe.py (R0).
id: CARD_ID
family: ""              # idea family, e.g. lora-finetune, backbone, aggregation, data-mix
parent_id: null         # card whose result this builds on (a card in queue/, or kaggle:<id> for a Kaggle farm card), or null
target: coarse_retrieval
goal: ""                # one plain sentence: why this matters for the submission
hypothesis: ""          # one sentence: what we expect and why
gain_pts: 0.0           # expected test R@1 gain over the baseline, e.g. 0.03
gain_source: ""         # where that number comes from (a run id, a Kaggle screen, a paper)
pass_rule:              # written before the run, never changed after
  metric: R@1           # R@1, R@5, R@10 or R@20
  threshold: 0.024      # gain over the baseline needed to pass
  seeds: 3              # seeds needed to confirm (1 = no confirm stage)
  eval_set: test        # test, heldout or judge (scoring photo sets of eval/coarse_retrieval_v1.json)
  # dev: {metric: R@1, threshold: 0.0}   # also gate on the organisers' development frames (needs datasets week1_d1 and
  #                                       # devcomp_map and a release that writes dev_topk.json; docs/USER_GUIDE.md)
config: {}              # settings passed to run.py; the release fills in the rest (R0)
# arms:                 # optional named variants: name -> settings that change
#   rank8: {train: {r: 8}}
#   six_bands: {map_bands: six}
# sweep:                # optional grid; dotted names reach nested settings. arms x sweep all run.
#   lr: [1.0e-4, 3.0e-4]
#   train.r: [8, 16]
seeds: [0, 1, 2]
est_gpu_h: 2.0          # A100-hours per job (the SLURM limit is 3 x this + 15 min); at most 24
est_vram_gib: null      # optional: GPU memory per job in GiB on an A100 80GB (the farm predicts it from earlier runs when blank)
gpus: 1                 # 1 or 2 (the fine-tuning release uses one GPU)
code_release: r5-ft     # a name from releases.yaml
datasets: [thermal_pack, v3_index, v3_frames, v3_maps, eval_images]   # names from datasets.yaml
priority: 0             # higher runs first
submitter: ""           # your alias (worker-NN), never your name
approved_by: null       # alias of whoever approves full runs; smoke runs without it
status: proposed        # proposed -> approved (full runs may start) ; killed stops the card
# skip_smoke: false     # true only for code that already passed a smoke test with the same release
# stop_after: confirm   # smoke, screen or confirm
# auto_confirm: true    # queue confirm seeds automatically for arms whose screen passed
# notes: ""
```


---

### Appendix T. Organiser Policy Benchmark spec (`xterra_review/docs/spec.txt`)


#### Source: `spec.txt`

```text
TITLE: Policy Benchmark: Logging, Evaluation and Simulation-to-Hardware Factors | TAB: {'tabId': 't.0', 'title': 'Tab 1'} | TABS: ['t.0:Tab 1'] | trunc: False
#HEADING_1  Policy Benchmark: Logging, Evaluation and Simulation-to-Hardware Factors
#HEADING_2  1. Quantities logged during training (every iteration)
[TABLE 14x4 ]
Quantity | Definition | Healthy behaviour | Informs | Reward per term | Sum of each reward term over an episode | Tracking terms 60–80% of the positive reward; no single penalty above about 20% of tracking | Reward weights | Termination causes | Fraction of episodes ending by time-out, trunk contact, tilt, numerical divergence or not-a-number values | Falls decreasing; divergence near zero | Robustness during training; simulator health | Curriculum state | Commanded speed ceiling, active fraction of the command grid, curriculum success rate, terrain level | Rising | Whether high speed and hard terrain are actually trained | Achieved behaviour | Forward speed reached, peak tilt, cost of transport | Achieved speed follows the ceiling | What the robot does, independent of reward weights | Explained variance of the value function | 1 − Var(return − value) / Var(return) | Above 0.8 | Whether the critic is usable; if not, the advantages are noise | Kullback–Leibler divergence, clip fraction, maximum probability ratio | Kullback–Leibler divergence between the policy before and after the update; share of samples whose ratio leaves [1 − ε, 1 + ε]; largest ratio | Divergence about 0.01; clip fraction 0.1–0.2 | Learning rate and clip range | Gradient norm (actor and critic, mean and maximum) | Global L2 norm before clipping | About 1 | Stability; persistent large values mean clipping sets the step size | Action standard deviation (minimum and maximum over action dimensions) | Exploration noise per action | Decreases slowly | Entropy coefficient; early collapse stops exploration | Critic error | Temporal-difference error r + γ(1 − done)V(s′) − V(s); root mean square of (return − value); raw advantage spread | Decreasing | Critic capacity; discount and generalised-advantage-estimation λ | Done rate | Share of steps that end an episode | Decreasing | Robustness | Wheel command saturation | Share of wheel actions at the wheel-speed limit | Below 0.05 | Whether the wheel envelope limits speed, so that legs are needed | Auxiliary losses | Estimator, contrastive, variational autoencoder and adaptation losses, depending on the method | Fall, then flatten | Whether the estimator or encoder learns | Throughput | Environment steps per second, graphics memory, minutes per 100 iterations | Stable | Compute planning
#HEADING_2  2. Quantities recorded per control step during evaluation (50 Hz)
 "Observed" means the value as given to the policy, after noise, delay and scaling. "True" means simulator ground truth. One file per evaluation run, with the run's randomised parameters and joint names stored alongside.
[TABLE 19x4 ]
Quantity | Size | Unit | Shows | Command: forward, lateral and yaw velocity; body height, pitch and roll | 3 + 3 | m/s, rad/s, m, rad | The reference | Body linear velocity, true | 3 | m/s | Tracking, lateral drift | Body linear velocity, estimated by the policy | 3 | m/s | Estimator bias at high speed and under slip | Latent vector of the method, if any | 8–16 | — | Response to friction, payload and terrain changes | Angular velocity, projected gravity vector, roll / pitch / yaw (observed and true) | 3 + 3 + 3 | rad/s, unit vector, rad | Inertial measurement unit as seen by the policy and as it really is | Body position; height above the local ground | 3 + 1 | m | Distance, drift over 100 m, sinking | Whole-body centre of mass: position and velocity; distance of its ground projection from the support-polygon edge | 3 + 3 + 1 | m, m/s | Balance, effect of payload, tipping margin when turning | Joint positions and velocities (observed and true); distance of each leg joint to its range limit | 16 + 16 + 12 | rad, rad/s | Posture; closeness to joint limits | Joint torque; torque available from the motor torque–speed curve at the current speed | 16 + 16 | N·m | Saturation and voltage limit in use (the ratio of the two) | Policy action, raw and after scaling; action rate | 16 + 16 | — | Jerkiness, chatter | Mechanical power per joint (torque × joint velocity), total power, energy | 16 + 1 + 1 | W, J | Cost of transport, battery load | Wheel speed; wheel slip = wheel speed × radius − ground speed of the contact point along the rolling direction | 4 + 4 | rad/s, m/s | Traction, wheel spin at the start, speed estimate under slip | Wheel–ground contact force (normal and tangential); contact flag | 4 × 3 + 4 | N | Load distribution, impacts, wheel lift-off, left–right imbalance | Self-collision and trunk–ground contact flags | n | — | Illegal contacts | Every reward term, per step | about 30 | — | Which term drives the behaviour at each moment | Randomised parameters for the run: payload, centre-of-mass offset, friction, motor factors, gains, delays, wheel radii | vector | — | Links behaviour to conditions | Poses of the trunk, hip, thigh, calf and wheel bodies (the simulator equivalent of a transform tree) | 13 bodies × 7 | m, quaternion | Replay, visualisation, clearance over obstacles | Termination step and cause | 1 | — | Failure mode
[TABLE 11x1 ]
Standard plots per run | Forward velocity: commanded, true and estimated | Roll and pitch, with the 70° failure line | Centre of mass inside the support polygon, and its margin | Torque divided by available torque (heat map, joint × time) | Slip per wheel | Contact force per wheel | Total power and cumulative cost of transport | Reward terms, stacked over time | Leg joint positions with their range limits | Velocity estimation error against speed and against slip
#HEADING_2  3. Evaluation scenarios
 Evaluation seeds 0, 1 and 2 for every scenario. The first 1 s after each command change is left out of tracking metrics.
[TABLE 9x4 ]
Scenario | Commands | Duration | Answers | Flat command sweep | 41 commands: forward, backward, lateral, turning | 8 s each | Tracking range | Terrain sweep | 17 forward commands on flat, uneven and stairs | 6 s each | Survival and tracking per terrain | Fine top-speed sweep | Forward 2.0 → 4.0 m/s in 0.1 m/s steps | 10 s each | Exact failure speed | Standing-start dash | Step from 0 to the maximum reliable speed, straight; repeated with 10 kg at +14 cm centre-of-mass height | 100 m | Time to speed, 100 m time, heading and lateral drift, cost of transport | Turning at speed | Forward at 80% of maximum; sinusoidal yaw rate of amplitude 0.5, 1.0 and 1.5 rad/s at 0.2 Hz | 20 s | Tipping margin, lateral load transfer | Composite logged run | Holds at 0.5 / 1 / 2 / 2.5 / 3 m/s → lateral push → +10 kg → low-friction patch → 10 cm obstacles | about 60 s | All per-step traces in section 2 | Stress axes | Fixed command, one axis at a time (section 4) | 10 s per point | Robustness | Second-simulator replay (MuJoCo on the processor, deployment interface) | Flat command sweep and dash | — | Interface errors, dependence on the simulator
#HEADING_2  4. Stress axes (one at a time, all others nominal)
[TABLE 12x3 ]
Axis | Training randomisation range | Test sweep | Payload mass on top | −1 to +12 kg | 0, 5, 10, 15, 20 kg | Payload centre-of-mass offset (at 10 kg) | ±7 cm horizontal; −3 to +14 cm vertical | Height 0, +7, +14, +20 cm | Battery supply-voltage factor | 0.85–1.05 | 1.0, 0.9, 0.8, 0.7 | Motor torque-constant factor | 0.9–1.1 | 1.0, 0.85, 0.7 | Leg proportional-gain scale | 0.9–1.1 | 1.0, 0.8, 0.6 | Command delay | Legs 0–40 ms, wheels 0–20 ms | 0, 10, 20, 40, 60 ms | Observation delay | 0–20 ms | 0, 20, 40 ms | Ground sliding friction coefficient | 0.04–1.5 | 1.0, 0.6, 0.3, 0.15, 0.08 | Lateral push (every 1–1.5 s) | Up to 1.2 m/s | 0, 0.75, 1.1 (= 250 N for 0.1 s on 22.9 kg), 1.5, 2.0 m/s | Rolling-resistance coefficient | 0.006–0.058 | 0, 0.03, 0.06, 0.1 | Obstacle height; slope | 2–10 cm; 0–25° | 0, 5, 10, 15 cm; 0, 10, 20, 25°
[TABLE 7x1 ]
Recorded at every point | Survival: no termination and tilt below 70° | Mean forward speed and mean absolute speed error after settling | Peak forward speed | Cost of transport = Σ|torque × joint velocity| × time step / (mass × gravity × distance) | Share of samples with torque at or above 95% of the available torque | Peak tilt
#HEADING_2  5. Selection criteria
[TABLE 9x3 ]
Order | Criterion | Definition | 1 | Pass/fail gate | Fails on any of: survival below 1 at any point inside the training range; any self-collision or trunk contact; tilt of 70° or more; torque above 80% of the available torque for more than a moment; any not-a-number value; an interface mismatch in the second-simulator replay. A hardware run allows no retry after a fall the policy causes. | 2 | Robust speed | Minimum, over every stress point inside the training range, of survival × mean speed: the speed that can be relied on | 3 | Maximum reliable speed | Highest command in the fine sweep at which survival is 1 and the speed error is at most 10%, with every lower command also passing | 4 | Degradation | 1 − mean over axes of the area under the retention curve (survival × speed at the point, divided by survival × speed at nominal), on points beyond the training range; lower is better | 5 | Dash | 100 m time; heading and lateral drift | 6 | Hardware load | Leg and wheel torque rate, action rate, slip, peak contact force | 7 | Tie-break | Nominal top speed, then cost of transport | — | Across methods | Mean over 3 training seeds, with the spread reported
#HEADING_2  6. Reward terms
[TABLE 7x4 ]
Group | Terms (weight) | Teaches | Watch | Tracking | Forward velocity, exponential kernel (1.0) and linear (0.3); lateral velocity, exponential (1.0) and linear (0.3); 1 s average planar velocity (0.5); yaw rate (1.0); progress along the commanded direction (1.0) | Go where commanded | The kernel width has to grow with the command; otherwise the gradient vanishes at high speed | Body stability | Vertical velocity squared (−2.0); roll and pitch rate squared (−0.05); orientation error (−2.5); height error (−5.0) | Steady trunk | Pitch at speed; sinking under payload | Effort and smoothness | Leg torque squared (−2 × 10⁻⁵); leg action rate (−0.08); leg action second difference (−0.04); wheel action rate (−0.01); wheel action second difference (−0.005); mechanical power (−5 × 10⁻⁵); contact force while moving (−2 × 10⁻⁵) | Efficiency, low actuator wear | Torque rate, cost of transport | Contact pattern | Wheel airborne time (−1.0); touchdown count (−0.005); soft landing (−2 × 10⁻³) | Stay on the wheels, land softly | Can suppress leg-assisted propulsion when rolling alone cannot reach the commanded speed | Posture and safety | Hip deviation (−0.1); joint position (−0.5); stand still (−0.5); motion without a command (−5 × 10⁻³); motion off the commanded direction (−0.5); joint limits (−1.0); self-collision (−1.0); episode ends past 70° tilt | Good posture | Joint-limit hits, self-contact | Candidates | Stumble (horizontal wheel force at a step edge); foot clearance when a wheel is blocked; power above a battery limit; torque rate; symmetry | Stairs and obstacles, battery limit, smoothness | Add one group at a time and compare over 3 seeds
#HEADING_2  7. Simulation-to-hardware gaps
[TABLE 12x3 ]
Gap | Treatment in training | Hardware measurement (section 8) | Wheel motor torque–speed curve; battery voltage sag | Randomise supply voltage (0.85–1.05), torque constant (0.9–1.1) and wheel velocity-loop gain (0.7–1.3) | Wheel free spin, loaded top speed, wheel step response, battery log | Speed estimate wrong under wheel slip | Friction redrawn every episode; rolling and torsional friction; wheel radius ±2% per wheel; estimator heads for contact and slip | Wheel radius, ground friction | Latency and timing jitter | Command delay (legs 0–40 ms, wheels 0–20 ms); observation delay 0–20 ms | Command latency, control-loop timing | Payload 10 kg, centre of mass up to +14 cm | Payload and centre-of-mass randomisation | Payload | Pushes, 250 N for 0.1 s | Lateral push up to 1.2 m/s | — | Leg proportional and derivative gains, joint friction, damping, rotor inertia, link masses | Proportional gain ×0.9–1.1, derivative gain ×0.75–1.25; friction 0.05–0.4 N·m (calf 0.1–0.8); damping ×0.5–2; rotor inertia ×0.8–1.2; link mass ×0.9–1.1 | Leg response | Inertial measurement unit bias and mounting tilt | Gyroscope ±0.03 rad/s and gravity vector ±0.03 per episode (optional) | Sensor at rest | Ground: grass, rolling resistance, torsional friction | Rolling-resistance coefficient 0.006–0.058; torsional friction | Ground | Battery current and power limit | Penalty above a power cap (optional) | Loaded top speed, battery log | Motor heating over a run | Low end of the torque-constant range | Battery log (temperature) | Not modelled: speed-dependent vibration of the inertial sensor, gear backlash, soft ground, payload sloshing, inference time on the onboard computer | Mitigate at deployment | Control-loop timing
#HEADING_2  8. Measurements
[TABLE 12x3 ]
Measurement | Procedure | Gives | Command latency | Robot on a stand; leg-joint and wheel-speed step commands; timestamp the command and the first encoder change; at least 200 trials | Latency distribution | Control-loop timing | Run the deployed 50 Hz loop for 60 s; log loop times, sensor data age and inference time | Jitter, sensor age, compute latency | Wheel free spin | Wheels in the air, command 45 rad/s; steady speed at full, half and low charge | No-load speed against voltage; passive losses | Loaded top speed | Full-command straight runs on the real ground with 0 and 10 kg; log wheel speed, inertial sensor and battery current | Real rolling top speed, rolling resistance, current draw | Wheel step response | Wheel in the air; step 0 → 20 rad/s | Wheel velocity-loop time constant and gain | Leg response | Base fixed; leg chirps and steps at the deployed gains | Rotor inertia, damping, friction and offset per joint | Battery log | Battery-management log over two full-speed runs back to back | Peak current, voltage sag, temperature rise | Sensor at rest | 60 s still on level ground | Gyroscope bias and noise, gravity-vector tilt | Payload | Weigh the payload mount; find its centre of mass | Payload mass and centre of mass | Wheel radius | Distance per wheel revolution under load, each wheel | Effective radius and its spread across wheels | Ground | Spring-scale drag test and coast-down on the real ground | Sliding friction and rolling-resistance coefficients
```


---

### Appendix U. Farm scoring definitions (farm_base, farm_speed, farm_real; v1 and v2)


#### Source: `farm_base scoring_v1.md`

##### farm_base scoring, version 1

The score is the mean of the scenario scores, from 0 to 100, higher is better. This is the same as suite v1.2.2.

The two stress scenarios `stress_stairs` and `stress_drop` run and are reported, but aren't scored.

###### Scenario scores

Each scenario's own score is computed in `envsuite/api.py`. For most scenarios:

    tracking   = exp(-(rmse_vx + rmse_vy + 0.5 * rmse_yaw))
    efficiency = 1 / (1 + cot)
    score      = 100 * progress * (1 - 0.5 * falls / trials) * (0.6 * tracking + 0.4 * efficiency)

For dash scenarios:

    completion = 1 if the trunk crossed 100 m, else 0.5 * progress
    speed      = min(1, avg_speed / 5.0)
    quality    = exp(-(rmse_vy + 0.5 * rmse_yaw + 2 * |yaw_drift_rad| + |lateral_offset| / 2.5))
    stop       = exp(-stop_time / 2)
    score      = 100 * completion * (1 - 0.5 * falls / trials) * (0.6 * speed + 0.25 * quality + 0.15 * stop)

Every scenario score is multiplied by `1 - 0.5 * min(1, leg_collision_s / 1.0)`.

###### Farm score

```formula
score = mean(scenario_scores())
```


#### Source: `farm_speed scoring_v1.md`

##### farm_speed scoring, version 1

The score is the average 100 m time across five courses, in seconds. **Lower is better.** Only speed counts.

| Course | Surface |
|---|---|
| `course_flat` | Flat ground |
| `course_grass` | Grass-like: friction 0.6, bumps up to 1.5 cm |
| `course_marble` | Marble-like: friction 0.4 |
| `course_bumps_5cm` | Random bumps up to 5 cm along the full 100 m |
| `course_bumps_10cm` | Random bumps up to 10 cm along the full 100 m |

- Each course commands full stick, the policy's own `vx_max`, from a standing start.
- A simulated driver steers to hold the lane's centre line, within the policy's yaw limit. A policy that can't yaw well gets slower or leaves the 5 m lane.
- A course's time is the mean of seeds 0, 1 and 2.
- A fall or an unfinished run on any seed of any course gives no score for the farm.
- All other environments run and are reported, but don't affect the score.

```formula
times = course_times("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
score = mean(times)
```


#### Source: `farm_speed scoring_v2.md`

##### farm_speed scoring, version 2

Only speed counts. The score is in points, **higher is better**, and it is not capped: faster than the reference scores above 100,
slower scores below.

| Course | Surface |
|---|---|
| `course_flat` | Flat ground |
| `course_grass` | Grass-like: friction 0.6, bumps up to 1.5 cm |
| `course_marble` | Marble-like: friction 0.4 |
| `course_bumps_5cm` | Random bumps up to 5 cm along the full 100 m |
| `course_bumps_10cm` | Random bumps up to 10 cm along the full 100 m |

- Each course commands full stick, the policy's own `vx_max`, from a standing start, on seeds 0, 1 and 2. That is 15 runs.
- A simulated driver steers to hold the lane's centre line. A policy that can't yaw well gets slower or leaves the 5 m lane.
- **A run's points** are `100 * (100 m / its time) / 5.54`. A run at **5.54 m/s is 100 points** (100 m in 18.05 s). A run that falls or
  does not finish scores 0.
- A course's points are the mean of its 3 runs. The score is the mean of the 5 courses.
- A fall costs that run only: a policy that finishes 14 of 15 runs keeps 14/15 of its points. The leaderboard lists policies that
  finished all 15 runs first, ranked by score, then the others by runs finished.
- All other environments run and are reported, but don't affect the score.

The 5.54 m/s reference is a choice, not a measurement. To change it, add `scoring_v3.md` with `xterra farm new-scoring farm_speed`.

```formula
points = course_points(5.54, "course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
finished = runs_finished("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
of = runs_total("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
score = mean(points)
```


#### Source: `farm_real scoring_v1.md`

##### farm_real scoring, version 1

A placeholder until `farm_real` has environments. It gives no score yet.

```formula
score = mean(scenario_scores())
```


#### Source: `farm_real scoring_v2.md`

##### farm_real scoring, version 2

`farm_real` asks: how well will this policy do on the real robot? The environments are existing scenarios, unchanged, chosen
because each one tests a gap between the simulator and the robot:

| Gap | Scenarios |
|---|---|
| Motor and gains | `stress_voltage`, `stress_kt`, `stress_kp` |
| Latency | `stress_cmd_delay`, `stress_obs_delay` |
| Ground and wheel contact | `stress_friction`, `stress_rolling`, `course_grass`, `course_marble` |
| Payload and pushes | `stress_payload_mass`, `stress_payload_com`, `dash_standing_payload`, `stress_push` |
| Surfaces | `stress_slope`, `stress_obstacle`, `terrain_sweep_uneven` |
| Mixed driving | `composite_60s`, `turn_at_speed` |

No physics parameter in this farm was written for it. Each scenario score is computed as in `farm_base` (see `envsuite/api.py`),
including the leg-collision penalty.

###### Farm score

A real run ends at its first fall, so one bad scenario matters more than an average admits. The farm score is half the mean of the
scenario scores and half the worst one, from 0 to 100, higher is better:

```formula
score = 0.5 * mean(scenario_scores()) + 0.5 * min(scenario_scores())
```

The 50/50 split is a judgement, not a measurement. To change it, add `scoring_v3.md` with `xterra farm new-scoring farm_real`.


---

### Appendix V. Review-meet PDF text (organisers, 22 Nov 2026)


#### Source: `XTerra Robotics Review Meet.pdf (pdftotext)`

```text
XTerra Robotics Review Meet

Behaviours that will not be accepted
Each of these was flagged as a deployability concern, and several as outright fails. Every policy will be
stability-tested in any scenario, even while following a command.

Unstable posture and wrong body height
    •   Base too low: rear wheels or knees about to touch the ground, so a push from above or a small
        obstacle makes it touch. The robot should be near its stance position.
    •   Base too high: the centre of mass and front wheels are off the ground, which is clearly unstable.
    •   Large, unnecessary height changes while moving.
    •   Leaning or tilting too much in sideways motion. It may pass on flat ground but would fall on
        rocky terrain.
    •   Policies that look unstable in simulation are expected to fail the stability test; they would likely
        fail under rigorous testing.

Wheel and leg placement
    •   Wheels tucked inward or sitting behind the hips. This costs forward stability.
    •   Front wheels at or below the centre of mass.
    •   Hips widening or spreading out. It increases COT, and on a low-friction surface the legs may
        spread even further.
    •   Advice: keep the hip-side joint at 0 for better stability.

Self-collision risk
    •   Wheels or legs about to touch, or touching, for example at 2 m/s or 4 m/s. Legs that keep
        swinging inward (e.g. rear-left) make collision likely.
    •   Where wheels nearly touch, a light push or kick can topple the robot.

Erratic or violent motion
    •   Sudden, unexpected motion as soon as a command is given. The robot is powerful, so
        unexpected motion is not acceptable.
    •   Heavy leg use and large contact forces when not needed, such as when only following 4 m/s, or
        at 5 m/s without actually reaching the speed.
    •   Smooth motion is preferred. example: a costly payload such as a ₹5 lakh lidar needs gentle body
        motion. Slightly erratic motion at very high speed may be tolerated.
    •   Small wobbling at the start of a command is not disqualifying, but is noted.

Poor command tracking
    •   Not tracking VX (e.g. yawing during a pure VX command), not tracking VY, or poor yaw tracking.
    •   Not tracking VY was flagged as a stability risk: after a kick the robot cannot slow down if it never
        learned to track.

    •   Drifting at zero velocity. Stance should be the easiest behaviour; the suggestion was a simple
        joint-position or joint-force penalty to hold it.
    •   Commands outside the trained range can be ignored. Only in-scope commands matter.

Flat-out fails
    •   Policies that cannot stand up, slide instead of walking, or are unstable.
    •   Yaw tracking that may only work because friction is low; it would be tested at higher friction.
    •   Any policy that would not behave on actual hardware. Hardware will be deployed, so this is not
        acceptable.

What counts as acceptable and how teams will be judged
A policy must first pass a deployability gate in simulation; only then do speed and efficiency decide the
ranking.

    •   Gate: the policy must look stable and deployable in simulation: stable posture, no self-collision,
        no erratic motion, and it follows commands. Advice: if it looks stable it will be stable.
    •   After the gate: focus is on high-speed running and COT. COT is calculated from battery power on
        hardware.
    •   Tracking: A robot that cannot track yaw well may still be deployable but gets stuck, so it scores
        worse.
    •   Hardware checks: other hardware checks test the sim-to-real gap. If a policy works in sim but
        not on hardware, a high-speed test is not meaningful.
    •   Rubric: teams were told not to worry about the rubric. Make the policy stable and smooth, then
        push speed and COT.
    •   Overall locomotion: apart from high speed, good locomotion overall is required. The problem
        statement may have been worded or explained indirectly on this point.
    •   Acceptable examples: one shown policy was called acceptable because it was stable and
        probably fine on COT, even though it did not hold the base joint positions.

Also keep in mind
    •   Avoid nosedive at high acceleration: if an obstacle appears, the front hits the ground.
    •   Keep wheels under the front of the body; this reduces forward-fall risk and COT.
    •   Joint motion should be smooth, not constantly accelerating and decelerating, even at high
        speed.
    •   Self-collision counts only on actual touch for now, but a distance margin may be added. Leave a
        safe gap.
    •   Perturbations (kicks or pushes) can be applied at any time, including while the wheels are
        moving. No stairs.
    •   Hardware: motors are derated to protect them, so torque drops sharply and the joint barely
        operates. Do not rely on peak torque.
    •   Saturating the motors is allowed, but cut unnecessary power use at high speed.
    •   Distilling an existing policy is quick, so a large policy is not needed. The policy size cap will be
        shared early.
    •   Hardware run: 100 m track, no FPV. The driver can run behind the robot but should stay safe.

•   Dyno curves: leg curve shared; wheel curve to follow. For braking, flip the existing curve for
    now.
•   Sensor history is synchronised and its length can be changed. A detailed observation doc will
    follow.

```


---

### Appendix W. Headless Raspberry Pi 4 box: README and command cheat sheet (1 Dec 2026)


#### Source: `ops/rpi4/README.md`

##### Raspberry Pi 4 (server OS, no screen) running the MuJoCo sims, Mac as the monitor

The Pi runs everything: the organisers' MuJoCo sim2sim, the policy, rendering. The Mac only shows the picture in a
browser, through an SSH tunnel. The Pi needs no keyboard, mouse or HDMI screen.

```
Mac (browser, Terminal)  ──ssh + tunnel :8080──►  Pi 4: MuJoCo + torch + policy ──► JPEG frames ──► browser
```

Why the Pi is useful: the robot's onboard computer is "equivalent to a Raspberry Pi" (problem statement), so this is
where you measure real policy latency and check that the TorchScript loads and runs on ARM. It is slow for physics,
so keep big benchmark sweeps on the Mac or a GPU box and use the Pi for latency, smoke tests and demos.

###### 0. What you need
- Pi 4 (4 GB or 8 GB best), 64-bit **Ubuntu Server 22.04/24.04** or **Raspberry Pi OS Lite (64-bit)** on the SD card.
  `uname -m` must print `aarch64`; a 32-bit image will not work (no torch wheels).
- Pi on the same network as the Mac (Ethernet is the most reliable).
- A heatsink and fan: long sims hold the CPU at 100 % and the Pi 4 throttles at 80 °C.

If you flash again, set these in Raspberry Pi Imager's settings (gear icon) so it boots ready: hostname `xterra-pi`,
[line omitted by sanitiser: sensitive keyword]

###### 1. Find the Pi and log in once (Mac Terminal)
```bash
ping -c 2 xterra-pi.local          # works if mDNS is up (Raspberry Pi OS: yes; Ubuntu Server: only after setup)
arp -a | grep -i -e b8:27:eb -e dc:a6:32 -e e4:5f:01 -e d8:3a:dd -e 2c:cf:67   # Raspberry Pi MAC prefixes
[line omitted by sanitiser: sensitive keyword]
```
Your router's device list also shows the Pi's IP.

###### 2. Key login and SSH shortcut (Mac, once)
```bash
cd ~/code_playground/interiit_26/xTerra/ops_kit/rpi4
bash mac_setup_pi.sh <pi-ip-or-xterra-pi.local> <user>
```
This makes `~/.ssh/xterra_pi` (no passphrase), adds `Host xterra-pi` to `~/.ssh/config` with the 8080 tunnel, and
[line omitted by sanitiser: sensitive keyword]

###### 3. Copy the code and set the Pi up
```bash
bash push_to_pi.sh                                    # ~40 MB: sim2sim, robot model, submission, ops_kit
ssh xterra-pi 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'
```
`setup_rpi4.sh` installs Python, Mesa offscreen GL, ffmpeg and mDNS, adds 2 GB swap on small Pis, creates
`~/xterra-venv` (mujoco, torch, numpy, pyyaml, pillow, imageio, PyOpenGL), picks the GL backend that works
(`egl` on the GPU, else `osmesa` in software), times the policy and runs a 2 s sim. With `--service` the live viewer
starts on every boot. It takes 10 to 20 minutes the first time, mostly the torch download.

Extra policies: `bash push_to_pi.sh ../../hybrid_gait/candidates/C_full_s2/final.pt` (they appear in the viewer's list).

###### 4. Watch simulations on the Mac
```bash
ssh xterra-pi            # keep this window open: it carries the tunnel
```
Open **http://localhost:8080** in Safari or Chrome on the Mac. Pick a policy, pick a scenario (the whole benchmark
list: ramps, payload, pushes, dash, friction) or type a custom command, press Run. The page shows the live picture,
the run log and a **Latency test** button.

Without the service: `ssh xterra-pi`, then `. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/pi_live.py`.
The Pi renders slower than real time; the run log shows simulated time, so slow motion is visible.

###### 4b. Drive it with a USB joystick (like the real robot)
```
USB joystick ──► Pi: reads the stick ──► velocity command ──► policy (final.pt) ──► MuJoCo physics ──► video ──► Mac
```
1. Plug the joystick into the **Pi**. Check: `ssh xterra-pi ls /dev/input/js0`.
2. On the page (http://localhost:8080) the **Drive** panel shows the stick name, every axis live, and the command it
   produces. Move each stick and confirm: left stick up = forward (vx), left stick left/right = sideways (vy),
   right stick left/right = turn (wz).
3. Choose a scene (flat, 10/15/25° ramp, uneven), optional 10 kg payload or friction, and press **Drive**.
   Stand still 2-3 s first: the policy calibrates its IMU while still, as on the robot.
4. **Stop** ends the session. If the stick is unplugged, or the server stops, the command drops to 0 0 0 within
   0.5 s (like a radio losing signal).

Stick to command: full forward = the policy's maximum `lin_vel_x` from its `deploy.yaml` (8 m/s for the current
submission), full back = its minimum (-0.5), and likewise for vy and wz. There is a 6 % dead zone.
If your stick's axes are numbered differently, read the numbers off the panel and restart the viewer with, e.g.:
```bash
ssh xterra-pi "sudo sed -i 's#pi_live.py --dark#pi_live.py --vx-axis 1 --vy-axis 0 --wz-axis 2 --dark#' /etc/systemd/system/xterra-live.service && sudo systemctl daemon-reload && sudo systemctl restart xterra-live"
```
`--vx-sign 1` flips a direction; `--vx-throttle` is for an RC transmitter in USB-joystick mode (throttle stick
bottom = stop, top = full speed), the closest match to the radio the driver uses in the real test.
No stick on the Pi? Tick **use this Mac's gamepad** and plug it into the Mac instead (it then travels over the tunnel).

The Pi has to simulate the physics as well as run the policy, so driving runs in slow motion, roughly 0.2-0.5x
real time on a Pi 4: the stick still works, the robot just responds in "sim time". For a real-time feel, run the
same viewer on the Mac (`python ops_kit/rpi4/pi_live.py --dark dark` from the xTerra folder with `.mujoco-venv`
active) or on the vast.ai box; plug the stick into that machine (on the Mac, use the browser gamepad option).

###### 5. Run things on the Pi from the Mac
Non-interactive `ssh host 'cmd'` does not read `~/.bashrc`, so start each command with `. ~/.xterra_env &&`
(it sets the venv, `MUJOCO_GL` and `DARK_REPO`).
`latency_check.py` times the policy at **1 and 4 torch threads** (4 is PyTorch's default on a 4-core Pi 4, which
the organisers' own deploy script may not override), **with the robot's other 200 Hz onboard daemons running**
(`--load-sim auto`, so the number includes the L2 cache contention they cause), and scales the result back to a
stock 1500 MHz `+cpu` Pi 4B if it finds a `+cu*` wheel or a boosted clock. It gates on a conservative 12 ms p99.

```bash
ssh xterra-pi '. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/latency_check.py ~/xterra/dark/submission/final.pt'
ssh xterra-pi '. ~/.xterra_env && tmux new -d -s bench "python ~/xterra/ops_kit/bench/suite.py --policy ~/xterra/dark/submission/final.pt --cases quick --workers 2 --out ~/xterra/runs/quick"'
ssh xterra-pi 'tmux capture-pane -pt bench | tail -5'        # progress
rsync -az xterra-pi:xterra/runs/ ~/code_playground/interiit_26/xTerra/ops_kit/bench/runs/pi/     # results back
```
`--workers 2` on a 4 GB Pi (each worker holds torch + MuJoCo, about 600 MB), 3 on an 8 GB Pi.
`tmux` keeps a run alive if the Mac sleeps; `ssh -t xterra-pi tmux attach -t bench` to watch it.

###### 6. Day-to-day
| what | command (Mac) |
|---|---|
| log in | `ssh xterra-pi` |
| push new code / policy | `bash push_to_pi.sh [extra.pt ...]` |
| restart viewer | `ssh xterra-pi sudo systemctl restart xterra-live` |
| viewer log | `ssh xterra-pi journalctl -u xterra-live -n 50` |
| temperature / throttling | `ssh xterra-pi cat /sys/class/thermal/thermal_zone0/temp` (milli-°C) |
| shut down safely | `ssh xterra-pi sudo poweroff` (wait for the green LED to stop before pulling power) |

###### Troubleshooting
- **`ssh: Could not resolve hostname xterra-pi.local`**: use the IP; edit `HostName` in `~/.ssh/config` if it changes.
  Reserving the Pi's IP in the router (DHCP reservation) stops it changing.
- **Black picture, log says GL error**: `ssh xterra-pi 'sed -i s/=egl/=osmesa/ ~/.xterra_env; sudo systemctl restart xterra-live'`.
- **Very slow / stutters**: lower `--fps` (pi_live.py), close other runs, check the temperature. Physics at 2 kHz
  with RK4 is heavy for a Pi 4 core; that is expected.
- **`Illegal instruction` or no torch wheel**: the OS is 32-bit. Re-flash the 64-bit image.
- **Native MuJoCo window on the Mac instead (X11 forwarding with XQuartz)**: possible but not recommended. MuJoCo's
  OpenGL over X11 forwarding is very slow or fails; the browser stream above is the reliable path.


#### Source: `ops/hil/docs/RPI4_COMMANDS.md`

##### RPi 4 HIL — command cheat sheet

All Mac commands assume you are in `~/code_playground/interiit_26/xTerra`.
Use **Terminal.app** for anything that talks to the Pi — Cursor’s shell is blocked from Local Network (`No route to host` / incomplete ARP on `en6`).

###### Live inventory (2026-12-03)

| item | value |
|------|--------|
| SSH (mDNS) | `ssh xterra-pi` → `xterra.local`, user `xterra`, key `~/.ssh/xterra_pi` |
| SSH (cable) | `ssh xterra-pi-lan` → `<pi-ip>`, same user/key |
| HIL `--pi` | `<pi-ip>` |
| Mac USB Ethernet (`en6`) | `<pi-ip>/24` |
| Pi `eth0` | `<pi-ip>/24`, also `169.254.42.2/16` |
| Pi hostname / user | `xterra` / `xterra` |
| OS / arch | Ubuntu 26.10, `Linux xterra 7.3.0-1004-raspi aarch64` |
| RAM / cores | 3.7 GiB / 4 |
| Repo on Pi | `/home/xterra/xterra` |
| Submission policy | `/home/xterra/xterra/dark/submission/final.pt` (+ `deploy.yaml`) |
| Mac policy | `dark/submission/final.pt` |
| Env file | `~/.xterra_env` → `PATH=/home/xterra/xterra-venv/bin`, `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, `DARK_REPO=/home/xterra/xterra/dark` |
| Python / torch | `/home/xterra/xterra-venv/bin/python` — `torch 2.15.0+cu132`, `numpy 2.5.5`, `mujoco 4.1.0` |
| Live viewer service | `xterra-live` enabled + active (tunnel: `ssh xterra-pi` then http://localhost:8080) |
| Joystick | `/dev/input/js0` present |
| `wlan0` | DOWN (HIL uses the Ethernet cable) |

Keep torch at **1 thread** (`onboard.py` default). `2.15.0+cu132` hits `Illegal instruction` at 2+ threads on this Pi 4.

---

###### 0. One-time Pi setup (already done on this kit)

```bash
bash ops_kit/rpi4/mac_setup_pi.sh <pi-ip> xterra
bash ops_kit/rpi4/push_to_pi.sh
ssh xterra-pi-lan 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'
```

Reachability check:

```bash
ping -c 2 <pi-ip>
ssh xterra-pi-lan 'hostname; . ~/.xterra_env && python -c "import torch; print(torch.__version__)"'
# expect: xterra / 2.15.0+cu132
```

---

###### 1. Sync code / policy to the Pi

```bash
# code + dark/submission + ops_kit (~40 MB; safe to re-run)
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh

# also push another policy (lands under ~/xterra/policies/submission/)
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh dark/submission/final.pt

# or copy the submission by hand
ssh xterra-pi-lan 'mkdir -p ~/xterra/policies/submission'
rsync -az dark/submission/final.pt dark/submission/deploy.yaml \
  xterra-pi-lan:xterra/policies/submission/
```

---

###### 2. Latency check (Pi only, no Mac physics)

```bash
ssh xterra-pi-lan '. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/latency_check.py \
  ~/xterra/dark/submission/final.pt'

ssh xterra-pi-lan '. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/latency_check.py \
  ~/xterra/dark/submission/final.pt --iters 200 --budget-ms 20'
```

Budget is **20 ms**. Watch median / p99 / over-budget count. On `+cu`* wheels or boosted clocks, numbers are scaled back toward stock 1500 MHz `+cpu`.

###### Preferred: `hil.py runtime pi` (threads sweep + P0-06 report)

```bash
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra && \
  sudo systemctl stop xterra-live; \
  python ops_kit/hil/hil.py runtime pi dark/submission/final.pt \
    --with load_sim --threads-sweep 1,2,4'
```

Writes `runs/hil_runtime/<stem>_threads.json` with `policy_sha256`, `deploy_sha`, `created_at`, `chosen`.  
SAFE = p99 **&lt;** `0.60 × 20 ms`. Prefer `threads=1`. Restart live viewer later: `sudo systemctl start xterra-live`.

Before a gated full bench on the Mac (`--gate stage1_smoke`), that report must be fresh (&lt;24 h, same sha+deploy). Bypass only with `--gate off`.

---

###### 3. Start the onboard computer (Pi — leave this window open)

```bash
ssh xterra-pi-lan
. ~/.xterra_env
cd ~/xterra/ops_kit/hil
python onboard.py --policy ~/xterra/dark/submission/final.pt
```

One-liner from the Mac:

```bash
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra/ops_kit/hil && \
  python onboard.py --policy ~/xterra/dark/submission/final.pt'
```

Expect: `listening on 0.0.0.0:47010`, then 1 Hz status once the Mac connects.

###### Useful onboard flags

```bash
# idle Pi (no fake motor/IMU/RC daemons) — optimistic compute_ms
python onboard.py --policy ~/xterra/dark/submission/final.pt --load-sim off

# force the busy-robot L2 contention model
python onboard.py --policy ~/xterra/dark/submission/final.pt --load-sim hw

# USB stick on the Pi drives; Mac sends no radio
python onboard.py --policy ~/xterra/dark/submission/final.pt --js /dev/input/js0

# log every tick (compute, sensor age, temp/freq/undervolt, Pi dwell); written off the control thread,
# into /dev/shm during the run and copied to this path on exit (--log-ram off: write it on the SD card directly)
python onboard.py --policy ~/xterra/dark/submission/final.pt --log ~/xterra/runs/onboard_ticks.csv

# add the 1 Hz ping link log (*.ping.csv); off by default so no ping process runs next to the loop
python onboard.py --policy ~/xterra/dark/submission/final.pt --log ~/xterra/runs/onboard_ticks.csv --link-ping

# detached: keep stdout off the SD card too
nohup python onboard.py --policy ~/xterra/dark/submission/final.pt > /dev/shm/onboard.out 2>&1 &

# history init (imp.txt still open); auto follows deploy.yaml
python onboard.py --policy ~/xterra/dark/submission/final.pt --history-init current
python onboard.py --policy ~/xterra/dark/submission/final.pt --history-init zeros

# pin to one core / raise priority (optional)
python onboard.py --policy ~/xterra/dark/submission/final.pt --cpu 0 --rt-priority 10
```

Default: `--threads 1`, `--load-sim auto` (on when really on ARM Linux), `--js` first `/dev/input/js*` or `none`.

---

###### 4. Mac body (envsuite scenarios)

List scenarios:

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py --policy dark/submission/final.pt --list
```

Live window:

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario dash_standing \
  --pi <pi-ip>
```

Headless baseline (fair vs bench):

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario dash_standing \
  --pi <pi-ip> --headless --clock sim
```

Eval-day stack:

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario dash_standing \
  --realism eval --surface wet_marble \
  --pi <pi-ip> --headless
```

Stick on the Pi (no radio from Mac):

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario flat_cruise --pi <pi-ip> --no-radio
```

Note: `--drive-model`, `--wheel-model`, `--brake-model`, `--kp-derate`, `--thermal-derate` are **s2r_hil only** (envsuite has its own torque law).

---

###### 5. Mac sim2real_bench HIL (`s2r_hil.py`)

List cases / suites:

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py list --policy dark/submission/final.pti 
```

Suites: `quick`, `standard`, `stairs`, `full`, `organizer` (`ramp25_stand`, `ramp25_hold`).

###### One case

```bash
# live
.mujoco-venv/bin/mjpython ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case hold_5 --profile standard \
  --pi <pi-ip> --view

# headless, fixed length
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case dash100_steer --profile standard --seed 0 \
  --clock sim --pi <pi-ip> \
  --log ops_kit/runs/hil/dash100_steer.npz \
  --timing ops_kit/runs/hil/dash100_steer.json
```

###### Suites

```bash
# quick smoke
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --profiles standard --seeds 0 \
  --pi <pi-ip>

# full bench
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite full --profiles standard --seeds 0 \
  --pi <pi-ip> --out ops_kit/runs/hil_bench

# organiser 25° start-up fail mode
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite organizer --profiles standard --seeds 0 \
  --realism eval --pi <pi-ip>

# one case from a suite
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --pi <pi-ip>

# same, with no measured timing in the loop at all: every command lands 10 ms after its sensor frame
# (A/B against the default --delay-from pi: if only the Pi-timed run fails, look at its latency breakdown)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --delay-from fixed --fixed-delay-ms 10 --pi <pi-ip>
```

Reports land under `ops_kit/runs/hil_bench/` as `.md` + `.json`, per-tick traces in `<report>_traces/`.

---

###### 6. Eval-day realism A/B (recommended)

Keep `onboard.py` running on the Pi, then on the Mac:

```bash
# A — baseline (transport + sensor profile only)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --realism off --act-lag-ms 0 \
  --pi <pi-ip> --out ops_kit/runs/hil_ab/off

# B — full eval stack (lag, CRR, kp/thermal derate, settle 3 s, grass, RC, …)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --realism eval \
  --pi <pi-ip> --out ops_kit/runs/hil_ab/eval

# isolate the 20 ms pipeline lag
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --realism off --act-lag-ms 20 --act-jitter-ms 2 \
  --pi <pi-ip> --out ops_kit/runs/hil_ab/lag20
```

###### Full organiser parity knobs (`s2r_hil` only)

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case dash100_steer --profile standard --seed 0 --clock sim \
  --realism eval \
  --drive-model p50 \
  --wheel-model official \
  --brake-model mirror \
  --constants check \
  --crr 0.116 \
  --act-lag-ms 20 --act-jitter-ms 2 \
  --kp-derate --thermal-derate \
  --surface grass \
  --pi <pi-ip>
```

Sweep variants:

```bash
# official DC endpoints (what final eval fixes from dhav1w_constants)
--drive-model official

# thermal/battery derate assumption on the drive curve
--drive-model derated

# wheel free-spin toward ~32 rad/s
--wheel-model derated

# braking assumptions (never measured)
--brake-model plateau
--brake-model brk60

# delay drawn from training LAG_PROBS (0/20/40/60 ms)
--act-lag-mode sampled

# 25° slope without using the organizer suite
--ramp-deg 25 --case hold_5
```

---

###### 6b. Debug: force a slow Pi step (overrun HW check)

**Never leave this on for a scored bench.** The Mac refuses a normal `bench`/`run` when the Pi advertises injection (handshake); pass `--allow-inject-delay` only for diagnostics.

```bash
# On the Pi — inject 30 ms every 50th tick (counted inside compute_ms / dwell_ms)
python onboard.py --policy ~/xterra/dark/submission/final.pt \
  --inject-delay-ms 30 --every 50

# On the Mac — diagnostic only
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt --case hold_5 --secs 10 --clock sim \
  --allow-inject-delay --overrun late   # or --overrun drop
```

Restart onboard **without** `--inject-delay-ms` before any scored suite.

---

###### 7. Loopback (Mac only — no Pi)

Useful for plumbing tests. Compute will be ~1 ms, not the Pi's 8–14 ms.

```bash
# terminal 1
.mujoco-venv/bin/python ops_kit/hil/onboard.py \
  --policy dark/submission/final.pt \
  --listen 127.0.0.1 --js none --log "" --load-sim off

# terminal 2
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case hold_5 --secs 6 --profile standard --seed 0 --clock sim \
  --realism eval --pi 127.0.0.1
```

Or free ports:

```bash
SP=47310; TP=47311
.mujoco-venv/bin/python ops_kit/hil/onboard.py --policy dark/submission/final.pt \
  --listen 127.0.0.1 --sensor-port $SP --target-port $TP --js none --log "" --load-sim off &
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run --policy dark/submission/final.pt \
  --case hold_5 --secs 6 --clock sim --realism eval \
  --pi 127.0.0.1 --sensor-port $SP --target-port $TP
```

---

###### 8. Tests (Mac)

```bash
.mujoco-venv/bin/python -m pytest ops_kit/hil/tests -q
```

On the Pi (wire + onboard only):

```bash
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra && \
  python -m pytest ops_kit/hil/tests/test_wire.py ops_kit/hil/tests/test_onboard_loop.py -q'
```

---

###### 9. Pull logs back

```bash
rsync -az xterra-pi-lan:xterra/runs/ ops_kit/runs/pi/
ls ops_kit/runs/hil_bench/
ls ops_kit/runs/hil/
```

---

###### 10. Live viewer / service (already installed)

```bash
ssh xterra-pi                 # carries LocalForward 8080 → open http://localhost:8080
ssh xterra-pi-lan 'sudo systemctl restart xterra-live'
ssh xterra-pi-lan 'journalctl -u xterra-live -n 50'
ssh xterra-pi-lan 'cat /sys/class/thermal/thermal_zone0/temp'   # milli-°C (was ~48.7 °C)
ssh xterra-pi-lan 'sudo poweroff'   # wait for green LED to stop before pulling power
```

If the picture is black / GL error:

```bash
ssh xterra-pi-lan 'sed -i s/=egl/=osmesa/ ~/.xterra_env; sudo systemctl restart xterra-live'
```

---

###### Ports

| direction | port | packet |
|-----------|------|--------|
| Mac → Pi | UDP `47010` | sensors + radio |
| Pi → Mac | UDP `47011` | targets |

---

###### Live cockpit (unified 13-track world)

Pi: `deploy.yaml` must sit next to `final.pt` (hashes are checked on both sides).

```bash
# Pi
python onboard.py --policy ~/xterra/policies/P/final.pt --js none

# Mac (Xbox on the Mac: stick = cmd, Y/X = next/prev track, B = restart)
.mujoco-venv/bin/mjpython ops_kit/hil/s2r_hil.py cockpit \
  --policy path/to/final.pt --profile organiser --pi <pi-ip>
```

Sim steps only when the Pi replies (viewer open too). Network silence pauses and **resends the same tick id** (Pi
cache — no history drift). `--overrun late` (default) applies late Pi answers and shifts the next sensor;
`--overrun drop` is an optional stress test. Session log: `ops_kit/runs/hil_cockpit/<time>/` — replay with
`s2r_hil.py replay --session …`.

100+ randomised bench (full suite keeps stairs): `--suite full --profiles organiser --seeds 0,1,2,3,4` (= 105).

###### What to read in the report

- **latency breakdown** (the `[hil] latency ...` block, `latency` in the JSON, the bench's "Latency per run" table):
  every part of the applied delay labelled **REAL** (measured on the Pi: compute, Pi I/O), **MODEL** (assumed robot
  hardware: CAN write, controller cycle, 5 ms motor frame, sensor age) or **RIG** (Ethernet + Mac: the robot has
  neither), slow / over-20 ms / dropped ticks put down to the part that caused them, and a verdict on whether any RIG
  part reached the simulated robot. If it did, the run understates the policy: rerun it, do not judge the policy on it.
  Per tick: `*_latency.csv`.
- **Pi** `compute_ms` **p99 /** `over_20ms` — the real robot budget
- `round_trip_ms` — compute + network (judge compute separately on Wi-Fi)
- `pi_dwell_ms` **/** `pi_timed_ticks` — sensor arrival → reply on the Pi; with `--delay-from pi` (default) this, not
  the round trip, sets the actuation delay. Mac/Ethernet never enter that delay. `pi_timed_ticks` = 0 means older
  `onboard.py`: applied delay is compute + CAN only (still no Mac RTT) — redeploy for full Pi I/O.
- `act_lag_ms` **/** `act_jitter_ms` — controller pipeline the RTT cannot see
- `stale_fraction` — physics steps on old targets
- `self_collision` — one contact fails the case under `bench`
- `kp_derate` **/** `thermal_derate` — organiser HW behaviours their sim omits
- `constants.ok` — deploy.yaml vs dhav1w_constants
- `crr` **/** `ramp` **/** `fall_deg` — rolling resistance, 25° slope, 70° cut

More detail: `ops_kit/hil/README.md`, organiser mapping: `ops_kit/hil/docs/ORGANIZER_PARITY.md`.


# Review: s2r_beta8 (Sai, branch beta8 of sim2real-or-real2sim)

Reviewer: Claude (Opus 5.5), 2026-11-29. Read-only. No network. No install.

How to read the citations:
- `file:line` is a file in the repo copy.
- `PT:<module>:<line>` is a line of the TorchScript code printed from `beta8/final.pt` with
  `torch.jit.load(...).code` (root module `Switch3`, sub-modules `low`, `stair`, `fast`).
  The printed code was saved to the session scratchpad
  (`/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/71e0c988-4538-476d-a72b-540b5220987d/scratchpad/s4_review_tools/beta8/`).
  Attribute values come from the same file (`attrs.txt` there).
- PROBE = I ran the loaded `final.pt` in memory on synthetic observations (script `probe_beta8.py` in the same
  folder). Nothing in the repo was changed.
- FACT = seen in code, in the .pt, or in a probe. CLAIM = only in README/NOTES/plan. GUESS = my inference.

---

## 1. Summary

- FACT: `beta8/final.pt` is one TorchScript module `Switch3` holding three nets and a hand-written state machine:
  a driving net (RMA, 25-frame history), a stair net (same RMA architecture, other weights) and a dash gait
  (CPG feed-forward + residual MLP, 6-frame history). Total 910,864 parameters (PT tree).
- FACT: The wrapper rate-limits the forward command (+5 / −3 m/s²), switches to the dash gait at a shaped command of
  3.3 m/s (off below 3.0), switches to the stair net after 1 s of |pitch| > 7°, adds a post-dash wheel "brake band",
  and boosts yaw ×1.3 near standstill (PT:Switch3:1-421).
- CLAIM: 0 falls in 72 disturbed 90 s free-driving runs, dash 7.6 m/s, 100 m in 14.7 s, stairs 6/11
  (README.md:16-24, beta8/NOTES.md:29-81). All MuJoCo; no hardware result (beta8/MODEL_CARD.md:194).
- FACT: The repo has no training code, no builder (`build_switch3.py`), no source nets, no test harnesses and no
  logs. The claims cannot be checked or rebuilt from this repo (beta8/BUILD.sh:1-13 points to `recurrent/`, which
  is absent).
- FACT (PROBE): the runner's latency guard does not do what it says. Capping the stick at 3.2 m/s mid-dash leaves
  the dash gait on, because the off threshold is 3.0 (section 9, bug B1).

## 2. Map of the repo

| File | Role | Status |
|---|---|---|
| `beta8/final.pt` | Deployed policy (sha256 prefix `0cf44fecbf631325`, beta8/NOTES.md:144) | DEPLOYED (beta8) |
| `beta8/deploy.yaml` | Obs/action contract, 25-frame history, vx −1..8 | used with beta8 |
| `beta8/BUILD.sh` | Calls `scripts/build_switch3.py` with the shipped flags | builder script itself missing |
| `beta8/runner_reference.py` | 50 Hz robot loop template, warm-up, latency guard | template, read fully |
| `beta8/rpi_bench.py` | Per-mode timing on the Pi | read fully |
| `beta8/NOTES.md`, `beta8/MODEL_CARD.md` | Results and description | docs only |
| `beta8/estimator/est_gru.pt` + reports | S2-style GRU estimator | NOT inside final.pt (FACT: no reference in PT:Switch3) |
| `beta8/photos/*.png` | Sim screenshots | not opened |
| `final.pt`, `final_fast.pt`, `deploy.yaml`, `rpi_bench.py`, `NOTES.md` (root) | beta6, previous release, 6-frame history | old (README.md:30-38) |
| `IMPLEMENTATION_PLAN.md` | Plan from beta8 onward; also the best description of the training jobs | docs only |

Export path (CLAIM, from BUILD.sh): `low_r10k/final.pt` (driving) + `low_x1j/final.pt` (stair, A100 job 1297) +
`f3kd1tuned/f3v9_gaitbest.pt` (dash) → `build_switch3.py` → `release/beta8_rebuild` (beta8/BUILD.sh:4-17). None of
these inputs are in the repo.

Training code: not found in the repo. Evaluation code (`drive_quality.py`, `human_drive.py`,
`course_autopilot.py`, `snap_drive.py`): not found in the repo (named in beta8/MODEL_CARD.md:199).

## 3. Deployed inference graph, step by step

### 3.1 Input
- FACT: shape (1, 1500) = 25 frames × 60, term-major, oldest first (beta8/deploy.yaml:493-500; runner
  `x[0, [k*3 for k in range(h)]]` at beta8/runner_reference.py:55).
- Term order and scale (beta8/deploy.yaml:433-492): command (3, ×1) | gyro (3, ×0.25) | projected gravity (3) |
  joint pos rel (16) | joint vel (16, ×0.05) | last action (16) | pose command (3).
- Term start indices for h = 25: 0, 75, 150, 225, 625, 1025, 1425. FACT: the RMA `frame_idx` re-packs exactly
  these into frame-major order (first frame = 0,1,2,75,76,77,150,…,1425-1427), and `current_frame_idx` picks the
  newest frame (72-74, 147-149, 222-224, 609-624, 1009-1024, 1409-1424, 1497-1499). Checked by printing the buffers.
- Normalisation: none. `obs_normalizer` is `Identity` (PT module tree).
- The joint pos term is `joint_pos_encoder` with backlash and quantisation params (beta8/deploy.yaml:457-470).
  GUESS: that is the sim noise model; the deploy meaning is "q − q0". Whether wheel positions are masked is not
  stated in beta8/deploy.yaml (the beta6 deploy.yaml says `joint_pos_rel_without_wheel`, per the diff).

### 3.2 Hand-written wrapper `Switch3` (PT:Switch3, values from attrs.txt)
State kept between calls: `eff, raw_vx, cmd_hist[25], fast_on, w, brake_left, since_release, a_prev[16],
fast_live, tilt_cnt, level_cnt, stair_on, s`, plus the dash gait's own state and the RMA `step` counters.

1. Command shaping (PT:Switch3:3-53). raw = min(obs[72], vmax=99). `eff` moves toward raw by at most
   accel_step = 0.1 per tick (5 m/s²) up or decel_step = 0.06 per tick (3 m/s²) down. `cmd_hist` is shifted and the
   **whole 25-frame vx history in the obs is overwritten** with the shaped history (index_put on `cmd_vx_idx`
   0,3,…,72). Only vx is shaped; vy and wz are not.
2. Yaw feed-forward (PT:Switch3:54-89). If w ≤ 0 and not fast_on: all 25 wz entries ×g, g = 1.3 + (1−1.3)·clip((|eff|−0.2)/0.2, 0, 1), then clamp ±1.5.
3. Speed switch with hysteresis (PT:Switch3:90-109). vx = shaped newest vx. On: vx ≥ 3.3 − 0.001. Off: vx < 3.0.
   On release: brake_left = 150 ticks (3 s), since_release = 0.
4. Dash blend weight w (PT:Switch3:110-142). Up 1/15 per tick (0.3 s), down 1/75 per tick (1.5 s).
   The odometry "hold" branch is off (`handover_speed` = 0.0).
5. Stair mode (PT:Switch3:143-259). gx = |g_x| of the newest frame (index 222). `tilt_total` = False and
   `roll_trig` = 0, so only pitch is used.
   - On: count ticks with gx > 0.122 (asin ≈ 7.0°) AND vx > 0.3 AND w == 0; at 50 ticks (1 s) stair_on.
   - Off: count ticks with gx < 0.07 (≈ 4.0°); at 100 ticks (2 s), or w > 0, or vx < −0.05 → off.
   - Stair blend s: ±1/25 per tick (0.5 s).
   - FACT: the test is on **|g_x|**, so nose-down pitch also triggers it (PROBE: 1 m/s with g_x = −sin 8° engaged
     stair mode at tick 60, same as +sin 8°). README.md:12 says "nose-up"; the code does not check the sign.
6. Lazy evaluation (PT:Switch3:260-291). need_fast = fast_on or w > 0 or vx ≥ prewarm (1.5). need_low = w < 1.
   The dash gait is `reset()` when it becomes needed after being idle.
7. Low branch (PT:Switch3:318-341). s ≤ 0 → driving net; s ≥ 1 → stair net; between → linear blend
   (both nets run). `stair_boost` = 0, so the stair net gets the same obs.
8. Dash blend (PT:Switch3:342-363). a = (1−w)·a_low + w·a_fast. The dash gait gets a 6-frame slice of the obs
   (`fast_idx`, 360 entries).
9. Extrapolation (PT:Switch3:364-381): `extrap` = 0, off.
10. Brake band (PT:Switch3:382-421). Released at once if shaped vx < 0 or raw stick < 0. Otherwise, while
    brake_left > 0, wheel targets (action×5) are clamped to measured wheel speed (obs[1012,1016,1020,1024] / 0.05)
    ± 5 rad/s. With wheel kd 0.5 this caps wheel brake torque near 2.5 N·m (GUESS from kd·5).
11. `reset()` (PT:Switch3:424-442) clears the wrapper fields and calls `fast.reset()`. It does **not** reset the
    `step` buffers inside `low` and `stair` (see 3.3).

### 3.3 Driving net and stair net (`low`, `stair`, class `Deploy` → `_RMA2Actor`)
Same code, different weights (FACT: `PT:low` = `PT:stair`; weights differ).
- Adaptation module φ (PT:low.net.phi): frames (B, 25, 60) → transpose → Conv1d(60→32, k5, stride 2, pad 2) ReLU →
  Conv1d(32→32, k5, s2, p2) ReLU → flatten 32×7 = 224 → Linear 224→128 ReLU → 128→64 ReLU → 64→16 Tanh. 52,880 params.
- Actor MLP: [newest frame (60) | z (16)] = 76 → 512 → 256 → 128 → 16, ELU. 205,712 params.
- Unused in deploy: `mu` (10→64→64→16, Tanh; the privileged encoder of training, GUESS) 5,904 params, and the
  Gaussian `std_param` (16).
- Output clip: actor output clamped ±100 (PT:low:37).
- Hand-written CPG prior inside `Deploy` (PT:low:38-93), keyed on the newest **shaped** command v = obs[72]:
  gate = clip((v − 3.0)/(3.6 − 3.0), 0, 1); phase = cp7 + f·2π·t, t = step·0.02; thigh and calf add sinusoids with
  amplitudes 0.15 + 0.1·(v−3) (cap 0.5) and 0.1 + 0.08·(v−3) (cap 0.35) in rad (cp/cc buffers; same as
  deploy.yaml:524-604). Gate is 0 below 3.0 m/s, so this prior only acts during the hand-over band 3.0–3.3 m/s
  and the dash blend.
- Target clip: wheels ±36 rad/s (lo/hi buffers); legs unclipped (±inf). Output is converted back to action units
  ((tg − default)/scale for legs, tg/scale for wheels).
- State: `step` counter, multiplied in place by 0 when the history is constant (max|g_first − g_last| +
  max|q_first − q_last| == 0, PT:low:19-30), then +1 each call (PT:low:94). This in-place buffer is why the module
  must be loaded outside `torch.inference_mode()` (beta8/runner_reference.py:4-5).

### 3.4 Dash gait (`fast`, class `T22GaitPolicy`)
- Input: 6-frame slice (360) + its own gait history 6×10 (sin θ, cos θ, on, g per frame) = 420
  (PT:fast:117-119).
- MLP 420 → 512 → 256 → 128 → 16, ELU. 381,840 params.
- Before the MLP (PT:fast:9-116):
  - subtracts its own feed-forward history `ff_hist` from the last-action block (index 246…);
  - remaps vx: above cmd_lo = 4.0, v' = 4 + 1.2·(v − 4), capped at cmd_cap 6.014 (PT:fast `_remap_actor_vx`);
  - heading hold: when |wz_cmd| < 0.02 and v_ref > 0.5, it integrates yaw rate and replaces wz with
    −2·ψ − 0.5·ψ_i, clamped ±0.6 (PT:fast:25-92);
  - clamps wz to ±0.5 and vy to ±0.5 (PT:fast:95-116).
- After the MLP: out = raw + ff, where ff is a CPG leg trajectory through 2-link inverse kinematics
  (thigh 0.25 m, calf 0.22088 m) plus a wheel launch law (PT:fast `_ff`). CPG: 4 Kuramoto-coupled phases
  (coupling 10), 5 sub-steps per tick, frequency 1.6 + 0.4·a + 0.167·b times a speed-scheduled factor 1.214→1.293
  (PT:fast `_schedule`, PT:fast:351-380).
- Hip clamp: hips limited to [−0.2, 0.5] / [−0.5, 0.2] rad by side (PT:fast:168-197).
- **Stiffness emulation** (PT:fast:198-268): thigh and calf targets are rewritten as
  out' = g·out − (g−1)/scale·q_rel with g = kp_eff/40, kp_eff rising with v_ref from 40 to 44.78 (thigh) and
  50.64 (calf) between 4.0 and 5.2 m/s. With the PD law this gives torque = kp_eff·(scale·out − q_rel), i.e. a
  joint stiffness of up to 50.6 instead of 40 (my algebra; see section 8).
- Launch latch (PT:fast:298-333): v_ref ramps at 12 m/s² while latched (v_ref < 0.5 and cmd > 1.5 at start), else
  4 m/s², toward remap_cpg_vx(v) = min(4 + 1.2·(v−4), 6.534).
- No output clip in `fast`. Wheel clip is left to the runner (deploy.yaml ±45 rad/s, beta8/deploy.yaml:241-310).
- State: θ[4], r, dr, v_ref, lat_ref, latch, ψ, ψ_i, wz_hist, ff_hist, gait_hist. `reset()` empties θ so the next
  call runs `_init_state` (PT:fast:388-390).

### 3.5 Output
(1, 16) action. Leg target = default + scale·a (0.125 / 0.25 / 0.25), wheel target = 5·a rad/s
(beta8/deploy.yaml:222-327). Default pose: front 0 / 0.65 / −1.44, rear 0 / 0.87 / −1.37528
(beta8/deploy.yaml:311-327).

## 4. Training

Not found in the repo. What the docs say (all CLAIM):
- Driving net: "team RMA r10k" from the `sim2real-policy` repo (beta8/BUILD.sh:15). RMA two phases: phase-1 PPO,
  phase-2 adaptation 300 it with 512 envs (IMPLEMENTATION_PLAN.md:241).
- Stair net: r10j warm start, 1,500 PPO iterations, 8,192 envs, stairs 15 %, pushes up to 1.8 m/s, yaw ±2 rad/s,
  vx to 3.2 (IMPLEMENTATION_PLAN.md:151; beta8/BUILD.sh:16).
- r10j vs r10k differ only in `R10_HEAD_W` 1.5 vs 3.0, `R10_HEAD_K` none vs 10, `R9_FWD` 0.15 vs 0.25
  (IMPLEMENTATION_PLAN.md:341-342).
- Dash gait: "hand-designed CPG with 19 tuned parameters plus a learned residual MLP" (IMPLEMENTATION_PLAN.md:155).
  How the residual was trained: not found.
- PPO hyperparameters, critic inputs, network sizes for the critic, seeds: not found.
- Simulator: MuJoCo / mjlab (MuJoCo Warp) (IMPLEMENTATION_PLAN.md:204-207). sim dt 0.005, decimation 4
  (beta8/deploy.yaml:493-495). The plan notes the harnesses use 0.005 s `implicitfast` while the MJCF says
  0.0005 s RK4 (IMPLEMENTATION_PLAN.md:631).
- Wheel model: MJCF clamps wheel torque at ±14 N·m; organiser spec 40 N·m to 40 rad/s, 0 at 45 rad/s, modelled only
  in a test actuator (IMPLEMENTATION_PLAN.md:107-109). Training delays: not found.

## 5. Rewards

Not found in the repo. The only reward facts are the r10j / r10k weight differences above
(IMPLEMENTATION_PLAN.md:341-342), and a riser-lift reward in a rejected job "farmed by crouching"
(IMPLEMENTATION_PLAN.md, section 5.8 table, job 1300). No formula, no weight table, no terminations. I cannot
judge conflicts or magnitudes.

## 6. Domain randomisation and curriculum

Training DR: not found in the repo. Stair curriculum: "BoxStairsArena", promoted on distance, stalled at the easiest
rows (IMPLEMENTATION_PLAN.md:433-436) — CLAIM.

Test-time conditions (CLAIM, beta8/NOTES.md:61-81; IMPLEMENTATION_PLAN.md:286-303): μ 0.3 / 0.4 / 1.2, +5 / +8 kg,
250 / 350 N × 0.1 s shoves every 3–6 s, 40 N·m wheels, 10 ms ctrl FIFO delay, 15 / 20 ms delays.

Missing versus the rules:
- Payload with CoM shift ±7 cm x/y, +14 cm z: no test or DR found (only "+8 kg").
- Soft ground (grass, mud, sand, sinkage): "mud, foam" in an obstacle course is mentioned (beta8/NOTES.md:34) but the
  model is not in the repo. Unknown what it is.
- Friction: tested at fixed values, not randomised per test in this repo's evidence.
- Push: 250 N tested in sim (CLAIM). Fine.

## 7. Evaluation evidence

- Tests named: `drive_quality.py`, `human_drive.py`, `course_autopilot.py`, `snap_drive.py` (beta8/MODEL_CARD.md:199).
  None are in the repo. No JSON results, no logs. FACT.
- Sample sizes (CLAIM): 8 paired seeds × 8 conditions = 64 (beta8/NOTES.md:61-75); README says 72 runs
  (README.md:20); the extra 8 are nominal seeds 8–15 (IMPLEMENTATION_PLAN.md:286). Stairs 6/11 (beta8/NOTES.md:39).
- The README table and NOTES agree on numbers. I could not verify any of them.
- Latency claims are on k3/c2 builds, not beta8 itself (beta8/NOTES.md:75-81).
- Organiser actuator: the 14 N·m MJCF clamp was active in all "real wheel" tests (IMPLEMENTATION_PLAN.md:109,
  329). Claimed not binding (peak 13.1 N·m).
- Estimator (CLAIM, beta8/estimator/report_holdout_eval.md): vx RMSE 0.19 m/s test; grip R² 0.42, motor R² −0.19,
  push R² ≈ 0.03. Latency 2.24 ms median with 3 threads in the report vs "1.2 ms" in beta8/NOTES.md:95.
- My own timing (laptop, 4 threads, synthetic zero obs, PROBE): first call 110 ms; cruise ≈ 0.35 ms; dash ≈ 1.2 ms.
  Not a Pi number.

## 8. Rule check

- Single policy vs switching: FACT, one .pt, but three nets with hard hand-written switching by speed and pitch
  (section 3.2). The docs quote the rules as allowing "multiple networks with switching" (beta8/NOTES.md:6). The
  rule text we were given says a single policy is expected and switching policies during a run is not allowed.
  GUESS: this is the main rule risk of beta8. The team must get a written organiser ruling before using it.
- Gains / interface: deploy.yaml keeps kp 40 / kd 1 / wheel kd 0.5 (beta8/deploy.yaml:328-362) and 16 outputs at
  50 Hz. But the dash gait emulates higher leg stiffness (up to 44.8 thigh, 50.6 calf) by rewriting targets with
  the measured joint position (PT:fast:198-268). GUESS: an organiser could read this as changing controller gains.
- Detecting the evaluation: nothing found that reads time, episode count or scene. The stair trigger uses pitch,
  which is proprioceptive.
- Reproducibility: FAILS from this repo. Missing: builder, three source nets, training bundles, configs, seeds,
  logs, test scripts.
- External code / papers: papers are listed (beta8/NOTES.md:132-139). Licences: not found.
- Privacy: no secrets seen in the files I read.

## 9. Bugs and risks

B1. FACT (PROBE). The latency guard does not disable the dash gait mid-run.
- beta8/runner_reference.py:83-90 caps the stick at 3.2 m/s when dash p99 > 8 ms and says "dash gait disabled".
- The switch only turns off when the shaped vx < 3.0 (PT:Switch3:94-97, `off` = 3.0).
- Probe: 8 m/s for 150 ticks, then 3.2 m/s for 250 ticks: eff settles at 3.2, `fast_on` stays True, w = 1.
- Failing scenario: the Pi is slow, the guard trips during the first dash, and the robot keeps running the
  latency-sensitive dash gait at a 3.2 m/s command — the case the guard exists to avoid.
- The pre-arm cap works (3.2 < 3.299 never engages). Fix: cap below 3.0, or 2.9.

B2. FACT (PROBE). Stair mode triggers on nose-down pitch too.
- PT:Switch3:155-157 uses |g_x|. Downhill > 7° at > 0.3 m/s for 1 s hands control to the stair net, which "falls in
  free driving" (beta8/NOTES.md:45, 113).
- Failing scenario: a 8° grass slope driven down at 1 m/s. Also any steady pitch from a front-heavy payload
  (+7 cm CoM shift) — GUESS, not measured.

B3. FACT. Yaw authority in the dash is ±0.5 rad/s.
- PT:fast:95-106 clamps wz to ±0.5, and the heading hold replaces |wz| < 0.02 by its own PI value. "Yaw at high
  speed" is a scored item; the pilot cannot turn faster than 0.5 rad/s above 3.3 m/s.

B4. FACT. Train/deploy mismatch in the action history.
- The dash gait subtracts its own `ff_hist` from the last-action block (PT:fast:9-16). During prewarm (shaped
  vx ≥ 1.5, PT:Switch3:273-274) and during blends, the last action in the obs is the low net's or the blended
  action, not the gait's. The docs know this (beta8/NOTES.md:92).
- Failing scenario: a hand-over on hardware where the first gait outputs see a wrong action history. Measured
  effect unknown.

B5. FACT. RMA `step` counter not reset by `reset()`.
- PT:Switch3:424-442 does not touch `low.step` / `stair.step`. They reset only when the history is exactly constant
  (PT:low:19-30, float equality).
- Effect: CPG prior phase inside the driving net is arbitrary after a re-arm. Only matters when the gate is open
  (3.0–3.6 m/s shaped command). Low risk.

B6. FACT. The stiffness emulation uses q from the obs (PT:fast:210-212), which is one tick old plus sensor delay.
  Emulated stiffness with delay is not the same as a true gain change. GUESS: this adds to the dash gait's latency
  sensitivity (G2 in IMPLEMENTATION_PLAN.md:76).

B7. FACT. Command shaping overwrites the whole command history with the shaped values (PT:Switch3:37-51). The nets
  were trained on the raw command history (GUESS: nothing in training code to check). The nets then see a smooth
  ramp they never saw in training. The docs report this works in sim.

B8. FACT. `rpi_bench.py` times under `torch.inference_mode()` (beta8/rpi_bench.py:28) while the runner warns
  against inference mode and runs under `no_grad` (beta8/runner_reference.py:4-5, 46). Its frames also set gravity
  z ≈ 0 (beta8/rpi_bench.py:17-24). The bench may not match deployment timing.

B9. FACT. Wheel clip differs between parts: ±36 rad/s inside the RMA nets (lo/hi buffers), none in the dash gait,
  ±45 in deploy.yaml. At 0.086 m radius, 45 rad/s is 3.9 m/s at the rim; a 7.6 m/s dash must come from leg
  strokes and flight. The docs call it a gallop with no wheel down 30–35 % of the time (README.md:75). GUESS: this
  is hard on real hardware and on grass.

B10. Latency on a Pi: CLAIM "dash about 6 ms mean" on a laptop core; 1,676 ops per call
  (IMPLEMENTATION_PLAN.md:157). The dash fails at 15 ms delay in sim (beta8/NOTES.md:79). Pi numbers: not found.

## 10. Sim-to-real

Present (from the deploy contract and docs): obs noise models with bias, encoder backlash and quantisation
(beta8/deploy.yaml:446-480); test delays; a test-only real wheel curve; pushes; friction values.
Missing for a real 100 m grass dash from standing:
- Any hardware run (beta8/MODEL_CARD.md:194).
- Delay-robust dash gait (all variants fall at 15–20 ms in sim, beta8/NOTES.md:79-80).
- Wheel torque at spec in the sim model (MJCF 14 N·m).
- Soft ground model and CoM-shifted payload.
- Training DR evidence (not in repo).

## 11. What S4 can reuse, and what to avoid

Reuse:
- Command shaping with history rewrite (+5 / −3 m/s²) as an S3/S5 idea: it removed a braking lunge in their tests
  (beta8/NOTES.md:15-16). Our S3 "safe limits" can own this.
- The RMA driving-net shape: 25-frame Conv1d φ → 16-d z, actor 76 → 512-256-128 → 16, ~259k params, ≈ 0.35 ms on a
  laptop. A good small baseline for S4.
- The brake band idea (wheel targets within ±5 rad/s of measured wheel speed after a dash) to cap brake torque.
- Test protocol ideas: paired seeds, 90 s human-style driving, photo sheets, 250 N × 0.1 s (not 0.2 s) pushes,
  the harness-bug list (IMPLEMENTATION_PLAN.md:325-333).
- The estimator report as a reference for S2: vx is easy, grip and motor strength are hard from proprioception.

Avoid:
- Hard switching between nets by speed or pitch: rule risk, and every switch boundary created bugs (B1, B2, B4).
- Emulating higher stiffness in the action (rule risk, delay sensitivity).
- Stair or mode triggers on |pitch| alone.
- A dash that depends on < 10 ms latency.
- Shipping a .pt that cannot be rebuilt from the submitted repo.

## 12. Coverage statement

Read fully, line by line:
- `beta8/runner_reference.py`, `beta8/rpi_bench.py`, `rpi_bench.py`, `beta8/BUILD.sh`, `beta8/deploy.yaml`,
  `beta8/NOTES.md`, `beta8/MODEL_CARD.md`, `README.md`, `NOTES.md`.
- Printed TorchScript of `beta8/final.pt`: `Switch3.forward` and `reset`, `Deploy.forward` (low = stair),
  RMA φ and actor modules, `T22GaitPolicy.forward`, `reset`, `_init_state`, `_phase_bias`, `_gait_obs`,
  `_schedule`, `_gate`, `_remap_actor_vx`, `_ff`, `_remap_cpg_vx`; all parameters, buffers and attributes.
- `IMPLEMENTATION_PLAN.md` lines 1-475 and 760-855.

Skimmed:
- `IMPLEMENTATION_PLAN.md` lines 475-760 (future workstreams).
- `beta8/estimator/report_holdout_eval.md` (first 60 lines), `diff` of root vs beta8 `deploy.yaml`.

Not opened:
- `beta8/estimator/report.md`, `beta8/estimator/report.json`, `beta8/estimator/est_gru.pt` (not loaded),
  `final.pt` and `final_fast.pt` at the root (beta6), all `beta8/photos/*.png`.

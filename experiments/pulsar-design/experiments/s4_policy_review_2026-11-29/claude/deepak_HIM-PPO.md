# Review: deepak_HIM-PPO (Deepak Nagar) — checkpoint only

Reviewer: Claude (Opus 5.5), 2026-11-29. Read-only. No network. No install.

How to read the citations:
- `file:line` is a file in the repo copy.
- `PT:root:<line>` / `PT:base:<line>` is a line of the TorchScript code printed from `submission/final.pt`
  (`InterceptPolicy.forward` and `DeployPolicy.forward`). Printed code and attribute dumps are in the session
  scratchpad (`/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/71e0c988-4538-476d-a72b-540b5220987d/scratchpad/s4_review_tools/deepak/`).
- PROBE = I ran the loaded `final.pt` in memory on synthetic observations (`probe_deepak.py` in the same folder).
- FACT = seen in the .pt or a file. CLAIM = only in the model card. GUESS = my inference.

---

## 1. Summary

- FACT: The repo holds only `README.md` (one line, `# HIM-PPO`), `submission/final.pt`, `deploy.yaml`,
  `agent.yaml` and `MODEL_CARD.md`. No training, environment, reward or evaluation code.
- FACT: `final.pt` is a wrapper `InterceptPolicy` around a recurrent net `DeployPolicy`: 10-frame Conv1d encoder →
  GRUCell(256) → MLP actor 572 → 512 → 512 → 256 → 16. 1,553,464 parameters; 1,532,688 do real work (section 3).
- FACT: The wrapper adds a decel limiter (3.5 m/s²), a command remap above 3.05 m/s (to 4.1…7.0 m/s), a calf bias in
  "trot", a brake pitch-back bias and a gyro yaw-hold on the wheels (PT:root:1-206).
- CLAIM: 0/35 falls, speeds to "5.0+ m/s", 10 kg payload (submission/MODEL_CARD.md:8, 16, 90). No logs back this.
  The card's own table tops out at 3.51 m/s measured, one run per row (MODEL_CARD.md:83-90).
- FACT: The card and `agent.yaml` do not describe the deployed net (no GRU, wrong sizes; section 8).
- FACT (debug info in the .pt): the base net was built from `/data/USER/TEAM/pulsar/Ajitesh/dagger/fap_e/fast_aux/model.py`
  and wrapped by `/home/USER/Inter_IIT/deep-main/tools/intercept_policy.py`. So the base is from another member's
  "dagger" workspace, not a PPO run of this repo. The name "HIM-PPO" is not backed by anything in the file.

## 2. Map of the repo

| File | Role | Status |
|---|---|---|
| `submission/final.pt` | Deployed policy, TorchScript, 6.26 MB | DEPLOYED (only checkpoint) |
| `submission/deploy.yaml` | Contract: 10-frame history, vx −0.5..5.6, vx_max 8, stateful GRU | read fully |
| `submission/agent.yaml` | rsl_rl PPO runner config (MLP, no RNN) | does not match final.pt |
| `submission/MODEL_CARD.md` | Claims | read fully |
| `README.md` | Title only | — |

Export path, training path, evaluation path: not found in the repo. The card names
`scripts/eval_policy_dhav1w.py` and `scripts/eval_hs_dhav1w.sh` (MODEL_CARD.md:81, 106), which are not in the repo.

## 3. Deployed inference graph

### 3.1 Input
- FACT: (1, 600) = 10 frames × 60, term-major, oldest first. `unpack_obs_frames` slices 0-30, 30-60, 60-90, 90-250,
  250-410, 410-570, 570-600 into (B, 10, 60) frame-major (printed `fast_aux/model.py`). Order: command 3, gyro 3,
  gravity 3, joint pos 16, joint vel 16, last action 16, pose command 3 (deploy.yaml:426-487; history 10 at
  deploy.yaml:491-495).
- Scales (deploy.yaml:434-475): gyro ×0.25, joint vel ×0.05, others ×1. Joint pos is `joint_pos_rel_without_wheel`.
- Normalisation: none in the graph.
- The root computes H = last dim / 60 (PT:root:6-11), but `unpack_obs_frames` hardcodes 10. Any other H crashes.

### 3.2 Wrapper `InterceptPolicy` (values from the .pt attributes)
State: `step_counter`, `filtered_vx_cmd`, `prev_vx_cmd`, `integrated_yaw` (buffers), plus `base.hx` (GRU state).
There is **no `reset()` method** (method list = `forward` only).

1. Init (PT:root:28-36): on the first call ever (step_counter ≤ 1) the filter is set to the raw command.
   The saved buffers hold 7.0 (left from export) but step_counter is 0, so the first call overwrites them.
2. Decel limiter (PT:root:39-61): if raw < filt − 0.05, filt = max(raw, filt − 3.5·0.02). Acceleration is
   **not** limited. The whole 10-frame vx history in the obs is overwritten with filt.
3. "Trot" remap (PT:root:62-74): if filt ≥ 3.05, every vx in the history is set to
   clip(4.1 + 0.75·(filt − 3.1), 4.1, 7.0). PROBE table: 3.04 → 3.04, **3.05 → 4.10**, 4.0 → 4.775, 5.1 → 5.6,
   8.0 → 7.0.
4. Base net (PT:root:75-76), section 3.3.
5. Brake pitch-back (PT:root:77-111): if raw < filt_prev − 0.5 and filt_prev > 2: front thigh +0.05, front calf −0.05,
   rear thigh −0.05, rear calf +0.05 (action units; ×0.25 → 0.0125 rad).
6. Trot calf bias (PT:root:112-125): if filt ≥ 3.05, all four calves +0.16 action (= +0.04 rad).
7. Yaw hold (PT:root:126-161): if |raw wz| < 0.05 and filt > 0.5: integrate gyro z (newest frame /0.25) × 0.02,
   clamp ±0.4 rad; steer = clip(0.15·ψ/5, ±0.4) action; left wheels (3, 11) += steer, right wheels (7, 15) −= steer.
   Else ψ = 0.
8. Torque envelope (PT:root:162-205): **disabled** (`enable_torque_clip` = False). If on, it would clip thigh/calf
   targets to a DC-motor curve with margin 0.85.
9. Output: no clip in the graph. Runner clips wheels at ±40 rad/s (deploy.yaml:235-304).

### 3.3 Base net `DeployPolicy` (PT:base:1-48)
- Encoder: Conv1d(60→128, k3, pad 1) ELU → Conv1d(128→128, k3, pad 1) ELU → flatten 128×10 = 1280 →
  Linear 1280→256 ELU = `feat`. 72,448 + 327,936 params.
- `cur` = newest frame (60).
- GRUCell(input 316 = feat 256 + cur 60, hidden 256). 440,832 params. Hidden state `hx` is kept in a buffer and
  updated in place each call (PT:base:35-37). Saved `hx` norm is 0.0.
- `LinearIntegrator` (`integ`): its state sizes are 0 (f1, u2, f2, u1.2 have 0 outputs), so it returns empty
  tensors. But `u1.0` (316→64, 20,288 params) still runs every call. Dead compute. FACT.
- Actor: [hx 256 | feat 256 | cur 60 | s1 0 | s2 0] = 572 → 512 → 512 → 256 → 16, ELU. 691,472 params.
- `SteerLayer`: Linear 60→8 added to hips and wheels; all weights and bias are 0.0 (norm 0.0). A no-op. FACT.

### 3.4 Switches
- One input-side switch at filt ≥ 3.05 (remap + calf bias), no hysteresis (PT:root:62, 112).
- Brake bias, gated as above, no hysteresis.
- Yaw hold, gated on raw wz and filt.

## 4. Training

Not found in the repo. Only `agent.yaml`: seed 42, 24 steps/env, max 1,200 iterations, resume from run `.*warm200`,
PPO epochs 5, mini-batches 8, lr 1e-3 adaptive, γ 0.99, λ 0.95, entropy 0.01, desired KL 0.01, clip 0.2, grad
norm 1.0, actor and critic MLP 512-256-128 ELU, no RNN, std init 1.0 (agent.yaml:1-69). This config cannot produce
the deployed GRU net (FACT: architecture differs). Critic inputs, privileged info, simulator settings, delays,
actuator model: not found. The task id is named in the card: `organisers-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`
(MODEL_CARD.md:14). The source path suggests DAgger-style distillation (GUESS from the folder name `dagger`).

## 5. Rewards

Not found in the repo. Nothing to tabulate.

## 6. Domain randomisation and curriculum

Not found in the repo. Only obs noise in deploy.yaml: gyro ±0.2, gravity ±0.05, joint pos ±0.01, joint vel ±0.5,
uniform (deploy.yaml:440-475). The card says friction is "modeled nominally around μ ≈ 0.8-1.0"
(MODEL_CARD.md:97) — CLAIM; that reads as a fixed-friction assumption, which the rules forbid. Payload with CoM
shift, 250 N push, soft ground, latency: not found.

## 7. Evaluation evidence

- CLAIM only: one run per speed (0/1 falls), "0/10" uneven, "0/35" battery (MODEL_CARD.md:83-90). No logs, seeds,
  or scripts in the repo.
- Measured top speed in the table: 2.970-3.510 m/s at a 3.5 m/s command (MODEL_CARD.md:88). The "5.0+ m/s" claim
  (MODEL_CARD.md:8, 58) has no number behind it.
- Actuator: deploy.yaml has wheel effort 14 N·m and wheel clip ±40 rad/s (deploy.yaml:235-304, 357-373). Whether the
  tests used the organiser actuator: not stated.
- My laptop timing (4 threads, synthetic obs, PROBE): 0.56 ms mean, 0.82 ms p99. Not a Pi number.

## 8. Rule check

- Single policy: one net; the wrapper changes the command and adds biases but does not switch nets. Lower rule risk
  than a multi-net design.
- Gains / interface: kp/kd buffers match deploy.yaml; torque clip is off. 16 outputs, 50 Hz.
- Evaluation detection: nothing found.
- Reproducibility: FAILS. No training code, env, rewards, DR, logs, seeds that match the net, no teacher/DAgger
  source. The card's architecture text (MODEL_CARD.md:17-20: "10-frame convolutional extractor + actor MLP
  [512, 256, 128]") and agent.yaml do not match the .pt (GRU 256, actor 512-512-256). The card does not mention the
  GRU at all; deploy.yaml does (deploy.yaml:519-526).
- Provenance: the base net path points to another member's workspace (section 1). Credit and declaration needed.
- Privacy: the .pt debug info carries internal server paths and user names (`/data/USER/TEAM/pulsar/...`,
  `/home/USER/...`). If this file goes to an org repo, that leaks names and "pulsar". FACT.
- Licences and papers: not found.

## 9. Bugs and risks

D1. FACT (PROBE). State is never reset between runs.
- No `reset()`; deploy.yaml says `reset_required: false` (deploy.yaml:522-526). `filtered_vx_cmd`, `hx`,
  `integrated_yaw` carry over. `step_counter` only re-initialises the filter on call 1 of the loaded module.
- Probe: 100 ticks at 5 m/s, then a "new run" at stick 0 on the same module: filt starts at 4.93 and falls
  0.07 per tick; for ≈ 0.6 s the net still sees a "trot" command ≥ 4.1 m/s and gets the +0.16 calf bias, while
  the robot stands still.
- Failing scenario: the evaluator or our robot stack keeps the module loaded between the two hardware attempts or
  between sim episodes. The robot starts the next run with a phantom high command and a stale GRU state.

D2. FACT. Command discontinuity at 3.05 m/s.
- PT:root:62-74: filt 3.04 → net sees 3.04; filt 3.05 → net sees 4.10, in all 10 history frames at once.
- No hysteresis: a stick hovering at 3.05 flips the net's command by 1.06 m/s and toggles the calf bias every tick.

D3. FACT. Command outside the stated training range.
- Twist range is vx −0.5…5.6 (deploy.yaml:508-511); the remap reaches 7.0 at full stick (PT:root:67). Raw > 5.1 m/s
  gives the net commands above 5.6. GUESS: the twist range is the training range; then full stick is
  out-of-distribution. Also `vx_max: 8.0` (deploy.yaml:518) contradicts the 5.6 range.

D4. FACT. No acceleration limit. Stick 0 → 8 jumps the net's command to 7.0 in one tick (PT:root:42-49 only handle
  raw < filt). A standing start at full stick is the real-robot dash case.

D5. FACT. Train/deploy mismatch in `last_action` (GUESS on the training side). The calf +0.16, the brake bias and
  the wheel steer are added after the net. If the robot stack feeds back the sent action as `last_action`, the
  history contains offsets the net never produced. Without training code I cannot tell if training saw them.

D6. FACT. Yaw-hold sign depends on wheel joint axes. Left wheels get +steer for positive integrated yaw
  (PT:root:149-158). That is right only if positive wheel velocity is forward on both sides. Not checkable without
  the MJCF (GUESS).

D7. FACT. Decel limiter also slows reverse. From 2 m/s forward to −0.5, the command ramps at 3.5 m/s² through zero.
  Probably fine; noted.

D8. FACT. Dead compute: `integ.u1.0` (20,288 params) runs every tick and its output is discarded; `SteerLayer`
  is zero. Small cost on a Pi.

D9. GUESS. 1.55 M parameters is above the "actor ~1 M params" guidance in our project memory
  (organiser guidance 14 Nov). Check with the organisers.

## 10. Sim-to-real

Present: obs noise (deploy.yaml:440-475), a GRU that can adapt online (GUESS), a decel limiter, a yaw hold.
Missing for a real 100 m grass dash from standing: any training DR evidence; latency modelling; actuator curve
(torque clip is off); friction randomisation (card says nominal 0.8-1.0); acceleration shaping at standstill (D4);
state reset (D1); any hardware or even logged sim result above 3.5 m/s.

## 11. What S4 can reuse, and what to avoid

Reuse:
- The net shape as one S4 candidate: 10-frame Conv1d encoder + GRUCell 256 + actor on [h, feat, cur]. It runs at
  ≈ 0.6 ms on a laptop. It is a clean "history + memory" baseline to compare against our S1/S2 inputs.
- The DC-motor torque envelope code (PT:root:162-205) as a reference for S5 guard maths (torque from target and
  measured q, q̇, clip to the speed-dependent envelope, map back). It must be tested before use; here it is off.
- A rate limiter that rewrites the whole command history, as in beta8. Ours should limit accel too.

Avoid:
- Hidden state with no reset and `reset_required: false`.
- Step remaps of the command with no hysteresis.
- Feeding the net commands outside its training range.
- Shipping a checkpoint whose card and config describe a different model.
- Leaving debug info with server paths in a submitted .pt.

## 12. Coverage statement

Read fully: `README.md`, `submission/MODEL_CARD.md`, `submission/agent.yaml`, `submission/deploy.yaml`;
the printed TorchScript of `submission/final.pt` (`InterceptPolicy.forward`, `DeployPolicy.forward`,
`LinearIntegrator.step`, `SteerLayer.forward`, `unpack_obs_frames`, GRUCell and Conv1d wrappers), all parameter
shapes, buffers and attribute values, and the source file names in the `.debug_pkl` entries.
Skimmed: none. Not opened: nothing else exists in the repo.

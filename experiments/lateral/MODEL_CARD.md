# Model card: wheel-legged RMA velocity policy (auto8, iteration 1200)

## Overview

- **Task:** RMA9 velocity task (registered in `rma6/task_rma9.py`)
- **Robot:** wheeled quadruped, 16 DoF: 12 leg joints (FL/FR/RL/RR x hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) in mjlab 1.5.3, two phases (RMA):
  1. phase 1: the policy sees privileged environment parameters (10-d) and learns with PPO;
  2. phase 2: an adaptation module (history CNN, 25 frames to a 16-d latent) is regressed onto the phase-1 latent
     (300 iterations, 512 envs), so the deployed policy needs no privileged inputs.
- **Actor:** adaptation-module latent (16) + newest 60-d frame -> MLP 512-256-128-16, ELU
  (`RMAPrivilegedMLPModel` in `rma2_model.py`)
- **Critic:** MLP 512-256-128-1, ELU (training only)
- **Control:** 50 Hz policy (`decimation` 4, `sim_dt` 0.005). Leg joints take position targets, wheels take velocity targets.
- **Intended use:** simulation research on velocity tracking (forward / sideways / yaw) for this robot, in MuJoCo.
  Not validated on hardware.

## Interfaces

The authoritative machine-readable contract is `policy/auto8_it1200/deploy.yaml`.

**Policy input: 1500 dims** = 25-frame history x 60 dims, **term-major, oldest first**
(`history_layout: term_major_oldest_first`; the first frame is back-filled after reset). Per frame:

| term | dims | scale / noise (training) |
|---|---|---|
| velocity command (vx, vy, wz) | 3 | none |
| base angular velocity | 3 | x0.25, uniform +-0.2 |
| projected gravity | 3 | uniform +-0.05 |
| joint positions rel. to default (wheels zeroed) | 16 | uniform +-0.01 |
| joint velocities | 16 | x0.05, uniform +-0.5 |
| last action | 16 | none |
| base-pose command (height, pitch, roll) | 3 | none |

**Output: 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each leg hip, thigh, calf, wheel. The first three
are position targets and the fourth a wheel velocity target. The TorchScript export (`final.pt`) maps
`obs [1, 1500] -> action [1, 16]` and includes target clipping; its soft-start ramp is off (`--ramp 0`). Keep the
history ordering exactly as above: a wrong ordering has the same shape and fails silently.

## Training

- **Chain:** rma4 base (2000 it) -> c1_selfcoll (1500) -> c2_strong (800) -> c4_lateral (1000) -> **auto8 (2250)**.
  Configs are in `configs/`; the checkpoint used is iteration **1200** of auto8, followed by 300 phase-2 iterations.
- **auto8 phase 1:** 2048 envs, 24 steps per env per iteration, 2250 iterations (about 110 M environment steps),
  LR 1.5e-4 adaptive-KL (`desired_kl` 0.01), 5 epochs, 8 minibatches, gamma 0.99, lambda 0.95, entropy 0.006,
  clip 0.2, seed 42. About 64 minutes of wall clock.
- **Randomisation (`R9_DR=1`):** payload, CoM, supply voltage, torque constant, kp / kd, command and observation delay,
  friction, pushes up to 1.2 m/s, joint friction / damping / rotor inertia, link mass, wheel radius, rolling resistance,
  terrain roughness and slopes. Ranges are listed in the README.
- **Reward shaping for lateral/yaw:** vy reward x3, yaw reward x2.5, self-collision weight 6 with termination,
  leg-crossing termination at 0.15 m, track-width reward weight 60 at 0.28 m, low-speed command share 0.35.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0, rsl-rl-lib 5.4.0, PyTorch 2.13.0, Python 3.12
- **Hardware:** 1x NVIDIA GeForce RTX 5050 Laptop GPU

**Checkpoint selection:** iteration 1200 was chosen from a sweep of the run. Iteration 1500 tracked 9/10 sideways+yaw
commands and iteration 1800 failed 2 of 63 gate cases (`results/sweep_auto8.md`). Long runs drifted worse late in training.
The iteration-1200 phase-1 file was not kept; only the exported policy is shipped.

## Evaluation (simulation, CPU MuJoCo)

Numbers are from this repo's evaluator (`scripts/eval_policy_*.py`, `scripts/gate_score.py`), not the official suite.

**Gate scorer, 63 cases:** 0 failures (no fall, self-collision, trunk contact, tilt >= 70 deg, torque > 80 % of available for
> 0.1 s, or NaN). Cases: command sweep, uneven ground, 8 cm stairs, payload, CoM, friction, pushes up to 270 N,
observation delay, and one-at-a-time hardware gaps at their training extremes. Forward commands above the declared
3.5 m/s (4-7 m/s) are reported but not counted; they show self-collision and torque violations, and 7 m/s falls.

**Tracking (mean measured velocity vs command):**

| Axis | flat | uneven |
|---|---|---|
| Lateral +-0.5 / +-1.0 m/s | -0.45 / 0.48 / -1.01 / 1.03 | -0.44 / 0.48 / -1.00 / 1.00 |
| Yaw +-1.5 rad/s | -1.46 / 1.39 | -1.46 / 1.39 |
| Forward 1.0 / 2.0 m/s | 1.00 / 1.95 | 0.94 / 1.83 |

Figures: `results/flat/tracking.png`, `results/uneven/tracking.png`, and the other plots beside them.

## Limitations

- **Stairs are not climbed.** The robot stops at the first 8 cm step; one lateral +1.0 stairs run fell.
- **Forward speed saturates near 2.5 m/s.** The 0.5 m/s forward command reads 0.44 (12 % low), so "maximum reliable
  speed" scores 0.0 against a 10 % window.
- **Low-rate yaw under-turns:** about 40 % low at +-0.5 rad/s, 10-16 % low at +-1.0 rad/s.
- **Not tested:** IMU bias, torsional friction, slopes in the evaluator; no hardware runs.
- **Reproducibility:** retraining gives a similar policy, not a bit-identical one.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `policy/auto8_it1200/final.pt` | TorchScript policy, `[1,1500] -> [1,16]` | `3668c1c043bfb8102050818360b8a718ca3d6df563bf7d5758136d511e91a59e` |
| `policy/auto8_it1200/deploy.yaml` | deployment contract (joint order, gains, scales, history layout) | `4fd9853a88b75b2d9dd2bf7fe903fbfbf347b0107e76c4359d77eb767918fa20` |
| `policy/auto8_it1200/agent.yaml` | PPO / model configuration | `07d18135fee7bacd62a860212d8864ecbb1f28c3de37bcaae25a36b6c5c23cbd` |
| `policy/auto8_it1200/env.yaml` | full environment configuration | `60654918380a0de8de11de4af9ec1d7cfb31574b4c9f9829ecc9cfc622460d97` |
| `policy/auto8_it1200/spec.json` | training knobs (warm-start path is repo-relative) | `b9b858373358a34d6f17f5353ab0ada84594dada88605a9df317fe60321e645b` |

## License

Code: Apache-2.0. The robot description named in `NOTICE` is under a separate non-commercial licence; see the README
and `NOTICE`.

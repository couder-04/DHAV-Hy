# Model card — DHAV-Hy high-speed locomotion

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) via `HIMPPO`, with the HIM
  estimator auxiliary losses (`estimation_loss_coef` 1.0, `swap_loss_coef` 0.1)
- **Actor:** HIM estimator `360 → 256 → 128 → 19` (3-D base velocity +
  16-D L2-normalized latent), then actor MLP `79 → 256 → 128 → 16`, ELU
- **Critic:** MLP `414 → 512 → 256 → 128 → 1`, ELU
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

This card describes the policy currently in `submission/final.pt`. It is an
honest record of a run that did **not** converge: the policy does not locomote.

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term
holds its own 6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

The HIM actor consumes this 360-d history directly: the estimator maps it to
the 19-d latent, and the actor MLP receives the newest 60-d frame concatenated
with that latent (79-d input). Term-major ordering is part of the contract.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target.

**Critic observation — 414 dims**, privileged: proprioception plus true base
linear velocity and terrain features. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml`.

## Training

- **Command:** `NUM_ENVS=1024 MAX_ITER=2000 scripts/train_hs_dhav1w.sh`
- **Run:** `hs_scratch_1024_20261104_191226`, from scratch (seed 42)
- **Environments:** 1024 · **iterations:** 2000 · **steps/iter:** 24 →
  49,152,000 environment steps
- **Wall clock:** ~42m44s, ~1.3 s/iteration
- **PPO:** LR 1e-3 adaptive-KL (`desired_kl` 0.01), epochs 5, minibatches 8,
  γ 0.99, λ 0.95, entropy 0.01, clip 0.2
- **Curriculum:** terrain levels (distance-based) and a fleet-wide forward
  speed cap intended to scale 0.5 → 1.0 m/s with mean terrain level
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.16
- **Hardware:** 1× NVIDIA GeForce RTX 5050 Laptop (8 GB), CUDA 13.2 driver

Checkpoint selection: `model_400` is used because it is marginally the least
degenerate checkpoint. `model_1000`, `model_1500` and `model_1999` produce
byte-identical saturated rollouts (their raw actions differ but all clip to the
same targets), and `model_1999` has a worse mean reward than `model_400`.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | HIM actor-critic checkpoint, iteration 400 | `ce1312c3574527d9a4e1d9dbf51ce770fcdc16f8c86e56ff8b636b503118b722` |
| `deploy.yaml` | action/observation/gain contract (schema v2) | `e92744b0e2029d8aa691649650bd11a19817b005c75b554c8ed9be7c7d69a691` |
| `agent.yaml` | runner config, including ELU and HIM network classes | `88918cb7031e4124d75d8c892a2c57e8d0279403dd76e19a89305a227e837bcc` |

The HIM architecture requires `sim2sim_mujoco_dhav1w.py`'s HIM-aware loader;
the stock loader in this repository only reconstructed a plain MLP actor and
rejected these weights (`policy input width 79 is not a multiple of … 60`).
That loader was extended as part of this submission.

## Evaluation

Flat-terrain command battery (41 commands, 8 s each, 2.5 s transient
discarded), from `analysis/hs_dhav1w/.../model_400/flat/summary.csv`:

| Metric | Value |
|---|---:|
| `vx_err_rms` | 0.3498 m/s |
| `yaw_err_rms` | 0.3344 rad/s |
| `track_lin_exp` | 0.671 |
| `alive_frac` | 1.00 |
| falls | 0 / 41 |
| `height_err_rms` | 0.3135 m (robot ~0.127 m vs nominal 0.44049 m) |
| `progress_m` | -0.0507 m |

Local GPU speed sweep (`scripts/mjlab/eval_speed_sweep.py`, 128 envs,
mild-rough play terrain):

| cmd vx | achieved mean | reach ≥90% | fell frac |
|---:|---:|---:|---:|
| 0.5 | -0.011 | 0.003 | 0.000 |
| 1.0 | -0.012 | 0.000 | 0.001 |
| 1.5 | -0.015 | 0.000 | 0.002 |
| 2.0 | -0.014 | 0.000 | 0.001 |
| 2.5 | -0.030 | 0.000 | 0.098 |
| 3.0 | -0.014 | 0.000 | 0.001 |

Mean `|tau|/cap` was 0.76; 75% of samples had at least one joint above 90% of
its torque cap, p99 worst joint at 1.00. The wheels sat at ~40 rad/s. In other
words: the policy is saturated and stationary, not fast.

### Local scoring proxy

The official hidden simulation score is not distributed. The published split
is 25% hidden sim, 60% real 100 m dash, 5% novelty presentation, 10% technical
report. On the only local proxies available, the speed/locomotion portion of
this policy scores **effectively zero**: achieved speed is ~0 m/s at every
command and the robot is collapsed, although it does not terminate (0 falls).

## Why the run stalled

- The terrain curriculum stayed at level 0 for the entire run
  (`terrain_level_mean = 0`).
- The speed curriculum's allowed cap is `x_min + (x_max - x_min) *
  terrain_fraction`, so at terrain level 0 the cap is pinned to 0.5 m/s.
- The speed cap only advances after `rel_err_ema_x < 0.10` for several
  consecutive measurements. The observed relative error stayed ≈1.0, well
  above even the 0.30 regression threshold, so the cap never moved.
- Mean reward improved until ~iteration 400, then degraded
  (-174 → -297); action-rate/smoothness penalties grew and action noise rose
  from 1.01 to 1.40. The policy collapsed into saturated actions instead of
  tracking.

## Known limitations

- **It does not locomote.** Achieved body-frame vx is ~0 m/s at every
  commanded speed, including 0.5 m/s.
- **It collapses.** Steady-state height is ~0.13 m versus the 0.44049 m
  nominal stance.
- **Actions are saturated.** Most joints sit near their torque/velocity caps,
  so the motion is not controllable.
- **Lateral and yaw are not tracked.** Full-battery yaw error is 0.334 rad/s.
- **The curriculum never advanced.** Speed cap stayed at 0.5 m/s and terrain
  level at 0, so the run never saw the high-speed regime it was meant to learn.
- **Undertrained and unstable.** 2000 iterations is far short of the README's
  guidance for a from-scratch high-speed policy; the reward worsened after
  iteration ~400.
- **HIM/stock-interface mismatch.** The registered task builds a HIM actor
  while the shipped evaluator rebuilt a plain MLP; this submission includes the
  HIM-aware loader.
- **Not hardware-validated.** Simulation only. No push-recovery, payload, or
  terrain evaluation was completed for this checkpoint.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

Training:

```bash
NUM_ENVS=1024 MAX_ITER=2000 scripts/train_hs_dhav1w.sh
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics. Policy weights: iteration 400 of run
`hs_scratch_1024_20261104_191226`.

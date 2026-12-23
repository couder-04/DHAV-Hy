# Model Card: Single-Network Policy (`final.pt`)

A single, self-contained, **stateless** TorchScript MLP policy (`768 → 512 → 256 → 16`, ELU activations, `3.97 MB`) for the 16-DoF wheeled-legged quadruped (`DHAV-Hy`). Each leg has three position-PD joints (hip abduction, thigh, calf) and one velocity-controlled cylindrical wheel (`r = 0.086 m`). The policy runs blind at **50 Hz** from proprioception and IMU history alone, imports nothing at runtime, and requires no internal state or `reset()` calls.

---

## Submission Files

| File | SHA-256 | Contents |
|---|---|---|
| `final.pt` | `43eb9758ef52a7a14a3d242c6cc713a4da81bd5a70c48c405fbc31d55adf4b31` | Identity-stripped folded TorchScript MLP (`3,970,560` bytes) |
| `final_weights.pt` | `35487436478cf9615a3fc199180bdfa3e6a630bf93f2d3fa15140cd7abca4b57` | `OrderedDict` `state_dict` of `final.pt` (`8` tensors; bit-identical) |
| `deploy.yaml` | `c10f3a3879b6c0dc8a1ca4e6e50e22ca89e32da746c2f65ee5f310941eea8f53` | Observation layout (`H=10`, term-major), approved PD gains, scales, clips, actuator limits |
| `agent.yaml` | `194e04cb5a95a75ea0c1ac642cbd9e73b574cf95e61dc690a4302e912f9f4db8` | Network architecture (`768-512-256` ELU) and action-space descriptor |
| `MODEL_CARD.md` | — | Interface, training methodology, and measured validation summary |

---

## Architecture & Inference Latency

- **Architecture:** Single feedforward MLP (`Linear(600, 768) → ELU → Linear(768, 512) → ELU → Linear(512, 256) → ELU → Linear(256, 16)`) with observation normalization folded into the first linear layer and pose-command slots (`[570:600]`) masked to zero.
- **Stateless:** Pure function `obs (1, 600) → action (1, 16)` with no hidden recurrent state and no handwritten mode-switching logic; rolling, trotting, braking, turning, ramp holding, and push recovery emerge continuously from the 10-frame observation history.
- **Compute latency:** `~0.13 ms` per step on x86 (1 thread); `~3–5 ms` on Raspberry Pi 4 (well within the `20 ms` 50 Hz control budget).

---

## Interface Contract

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

## Training Method (Two-Stage Cylindrical-Wheel Pipeline)

All training and evaluation were performed on **cylindrical wheels** (`r = 0.086 m`, half-width `0.027 m`, `condim = 6`, `0.5 ms` RK4) with exact DC motor torque-speed curves, organizers' measured/flipped leg braking curves (`org_p50`, `org_p50_brk60`, `org_p85_brk60`), and **dual `32–36 rad/s` actual max wheel speed randomization** (50% wheel joint viscous damping, 50% reduced motor no-load speed `v_nl`), plus 50/50 clean (`0 ms / 0 noise`) vs. noisy (`10–30 ms` delay, uniform sensor noise) episodes:

1. **Stage 1 — Two-Teacher Phase-Safe DAgger (`r0` + `r1`):**
   - Distilled a stability/push-recovery teacher (`0–5 m/s`, `250 N` hip/brake pushes, rough/bumpy/payload worlds) and a high-speed trot/yaw/ramp teacher (flat upright sprints `> 5 m/s`, yaw turns, `±25°` ramps) into one `768-512-256` ELU MLP with left-right mirror symmetry regularization (`sym_coef = 0.07`) and strict zero-fall / zero-self-contact episode filtering.
2. **Stage 2 — Unfolded Safety-Constrained CPU-Parallel PPO (`30` iterations):**
   - Warm-started from unfolded Stage-1 weights with a 5-iteration critic warmup, strong KL anchor (`kl_coef = 0.85`, `2×` weight on flat sprints `vx > 5.0`), left-right mirror symmetry loss (`sym_coef = 0.06`), exact self-contact detection (`-50` immediate termination on any fall or self-contact), and `75%` focus on `250 N` hip/brake pushes and compound rough/payload worlds under `32–36 rad/s` wheel limits.

---

## Measured Validation Summary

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

## Operational Notes

- **Zero self-collisions:** `0 / 297` runs across all evaluated wheel models and suites.
- **Clean & noisy IMU:** Trained 50/50 on zero-noise and noisy IMU; works directly with clean/filtered IMU provided filter phase lag remains small (`≤ 5–10 ms`, within the validated `20–30 ms` total latency envelope).
- **No stairs at sprint speed:** Approach `≥ 8 cm` obstacles at `≤ 3 m/s`.

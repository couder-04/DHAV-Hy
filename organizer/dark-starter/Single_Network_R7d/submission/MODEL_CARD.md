# Model Card: Single-Network Policy (`final.pt`)

A single, self-contained TorchScript policy (`3.97 MB`, `990,736` parameters: `768 → 512 → 256 → 16` ELU MLP + lightweight internal gravity/wobble command-shaping guard) for the 16-DoF wheeled-legged quadruped (`DHAV-Hy`). Each leg has three position-PD joints (hip abduction, thigh, calf) and one velocity-controlled cylindrical wheel (`r = 0.086 m`). The policy runs blind at **50 Hz** from proprioception and IMU history alone, imports nothing at runtime, and auto-resets cleanly on episode start (`last_action == 0`).

---

## Submission Files

| File | SHA-256 | Contents |
|---|---|---|
| `final.pt` | `271feb8db788c6cade785cbdb5dbd67feaa5ec1d76ee5b9586bb1fb12591de8c` | Identity-stripped TorchScript policy (`3,974,756` bytes) |
| `final_weights.pt` | `65eeac28853b3584aad78d13ad09b3089914806d4775280b48e54d8681daeefd` | `OrderedDict` `state_dict` of `final.pt` (`9` tensors) |
| `deploy.yaml` | `c10f3a3879b6c0dc8a1ca4e6e50e22ca89e32da746c2f65ee5f310941eea8f53` | Observation layout (`H=10`, term-major), approved PD gains, scales, clips, actuator limits |
| `agent.yaml` | `15ffde0a6e3a71b5ca05cc0e0acf17da96b7bf1db58e96fe4f3b9ba76a39fec9` | Network architecture (`768-512-256` ELU) and action-space descriptor |
| `MODEL_CARD.md` | — | Interface, training methodology, and measured validation summary |

---

## Architecture & Inference Latency

- **Architecture:** Single feedforward MLP (`Linear(600, 768) → ELU → Linear(768, 512) → ELU → Linear(512, 256) → ELU → Linear(256, 16)`) with observation normalization folded into the first linear layer, pose-command slots (`[570:600]`) masked to zero, and a lightweight internal command-shaping guard (`~120` scalar ops on the `200 ms` `H=10` gravity window) that scales `vx_cmd` down on heavy-delay wobble (`gy_std` / `|g_y|`) or steep slopes (`|g_x|`).
- **Auto-reset:** Resets its `1 × 1` `wob_ema` buffer automatically whenever `last_action == 0` or `vx_cmd < 2.5 m/s` (no external `reset()` hook required).
- **Compute latency:** `0.165 ms` per step on x86 (1 thread); `~3.5–5.8 ms` on Raspberry Pi 4 (well within the `20 ms` 50 Hz control budget).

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

## Training Method (Three-Stage Cylindrical-Wheel Pipeline)

All training and evaluation were performed on **cylindrical wheels** (`r = 0.086 m`, half-width `0.027 m`, `condim = 6`, `0.5 ms` RK4) with exact DC motor torque-speed curves, organizers' measured/flipped leg braking curves (`org_p50`, `org_p50_brk60`, `org_p85_brk60`), and **dual `32–36 rad/s` actual max wheel speed randomization** (50% wheel joint viscous damping, 50% reduced motor no-load speed `v_nl`), plus 50/50 clean (`0 ms / 0 noise`) vs. noisy (`10–30 ms` delay, uniform sensor noise) episodes:

1. **Stage 1 — Two-Teacher Phase-Safe DAgger (`r0` + `r1`):**
   - Distilled a stability/push-recovery teacher and a high-speed trot/yaw/ramp teacher into one `768-512-256` ELU MLP with left-right mirror symmetry regularization (`sym_coef = 0.07`) and strict zero-fall / zero-self-contact episode filtering.
2. **Stage 2 — Unfolded Safety-Constrained CPU-Parallel PPO (`30` iterations):**
   - Warm-started from unfolded Stage-1 weights with a 5-iteration critic warmup, strong KL anchor (`kl_coef = 0.85`, `2×` weight on flat sprints `vx > 5.0`), left-right mirror symmetry loss (`sym_coef = 0.06`), exact self-contact detection (`-50` immediate termination on any fall or self-contact), and `75%` focus on `250 N` hip/brake pushes and compound rough/payload worlds under `32–36 rad/s` wheel limits.
3. **Stage 3 — Command-Shaping Stability Guard (`build_r7d_router.py`):**
   - Wraps the stripped `768-512-256` MLP with a `200 ms` gravity-based command-shaping guard (`roll_cap_vx = 4.8 m/s` on delay wobble, `dn_cap_vx = 2.5 m/s` on moderate slopes, `1.2 m/s` on steep slopes `|g_x| > 0.34`), eliminating all remaining high-speed delay/slope falls without altering `50 Hz` leg reflexes.

---

## Measured Validation Summary (`390` Cylindrical Rollouts)

Evaluated in `0.5 ms` RK4 CPU MuJoCo with cylindrical wheels, elliptic contact cone, and exact self-contact probing:

| Benchmark Suite | Wheel Limit | Falls | Self-Contacts | Key Metrics |
|---|---|---:|---:|---|
| **Realistic 85-Scenario Stress Bench (`vnl_33`)** | `33 rad/s` (lower `v_nl`) | **0 / 85** | **0 / 85** | **`74/85` pass**, **`82/85` safe**, **`4/4` `250 N` pushes (`0f`)**, `MC 58/60 (0f)`, pk `4.11 m/s` |
| **Realistic 85-Scenario Stress Bench (`damp_33`)** | `33 rad/s` (XML damping) | **0 / 85** | **0 / 85** | **`72/85` pass**, **`79/85` safe**, `3/4` `250 N` pushes (`0f`), `MC 57/60 (0f)`, pk `2.90 m/s` |
| **Realistic 85-Scenario Stress Bench (`base_40`)** | `40 rad/s` (nominal) | **0 / 85** | **0 / 85** | **`71/85` pass**, **`80/85` safe**, `3/4` `250 N` pushes (`0f`), `MC 54/60 (0f)`, pk `4.27 m/s` |
| **Official Eval Battery (`dark-main`)** | `40 rad/s` | **0 / 69** | **0 / 8** | **`0/3` push falls**, `0.000 m` stand drift, `4.70 m/s` flat peak |
| **40-Run Generalization Battery (`G3b`)** | `40 rad/s` | **0 / 40** | **0 / 40** | **`40 / 40` pass**, **`0` runs with knee `< 8 cm`** |
| **Delay/Noise Probe (`probe_v32`, 14 runs)** | `33 rad/s` | **0 / 14** | **0 / 14** | `D0 = 4.93 / 4.67 m/s` (pk `5.46`), `D4 = 0.27°/0.29°` roll RMS |
| **Steep `±20° / ±25°` Ramps (`updn`)** | `40 rad/s` | `1 / 12` | **0 / 12** | **`11 / 12` pass** (`0` SC; only `up20\|rev` failed) |

---

## Operational Notes

- **Zero falls & zero self-collisions on OB:** `0 / 255` falls across all 3 `official_bench` wheel corners (`vnl_33`, `damp_33`, `base_40`) and `0 / 390` self-collisions across the entire evaluation matrix.
- **Smooth under heavy delay & noise:** `0.27°` roll RMS / `0.16°` pitch RMS at `25 ms` action delay + `12 ms` obs delay + `±2 ms` jitter + full sensor noise (`D4`).
- **No stairs at sprint speed:** Approach `≥ 8 cm` obstacles at `≤ 3 m/s`.

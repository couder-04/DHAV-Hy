# MODEL_A — Bounded-Adversary RA-RL + Real2Sim High-Speed Policy

## Overview
- **Artifact:** `MODEL_A/final.pt` (self-contained TorchScript `nn.Module`, `1,618,689` parameters, zero `std` / `std_param` tensors)
- **Contract:** Input `(1, 360)` or `(360,)` `term_major_oldest_first` 6-frame observation -> Output `(1, 16)` or `(16,)` raw actions; zero-`last_action` episode auto-reset (`autoreset_parity = 0.0`).
- **Base & Training Method:** Warm-started from the high-speed `8.9 m/s` 25-frame TCN rotary-gallop policy (`model_a_plus_i799.pt`), trained with **Bounded-Adversary Risk-Averse RL (RA-RL)** (`s: 0.15 -> 1.0`, `F_max = 125*s N`, rolling 2.0 s impulse `J_max = 23.8*s Ns`, adversary league + random `140-240 N` pushes) and full **Real2Sim Domain Randomization**:
  - `0-10 ms` shared observation transport delay (`joint_pos_rel`, `joint_vel`, `base_ang_vel`, `projected_gravity`)
  - `0-25 ms` action delay + `15-30 Hz` IMU LPF & `0-25 ms` extra IMU delay
  - `+-12%` independent per-joint motor asymmetry, joint `dof_armature` & `dof_frictionloss` DR, `+-0.03 rad/s` gyro bias, `+-2 deg` tilt
  - Strict **`32-35 rad/s`** wheel-speed training band from iteration 0, fixed `g = 9.81 m/s^2`, no lag filter on steady sprint.
- **Deployment Architecture (`--smooth-switch --band-rough --ttc-lookahead 0.050`):**
  - 300 ms $C^1$ Hermite smoothstep (`3w^2 - 2w^3`) skill blending across Roll / Mid / High-Speed TCN / Stair / Lateral policies with transition-only leg slew cushion (zero lag in steady gallop), band-separated rough-terrain detector, and bidirectional analytic 2D-FK ipsilateral-wheel TTC barrier (`0.050 s`).

## Verified Benchmarks (`0.5 ms` RK4, `kd=deploy`, `p50`, `--workers 1`)
- **Pi 4B Inference Latency (idle CPU, 2000 iters):** `0.413 ms` mean / `0.725 ms` p99 -> **`Pi4B_6x_p99 = 4.35 ms` (< 5.0 ms)**.
- **Diagnostics (`33.0 rad/s`, `vnl`):** **`0/5` falls** (`imu_lpf15_delay20ms` PASS `5.13/7.51 m/s, sc=0`; `straight_drift_100m` `5.21/7.97 m/s, y=1.45 m`; `115` SC total).
- **Quick Battery (`33.0 rad/s`, `vnl`):** **`0/7` falls, `12` SC** (`flat_dash100_0ms`: **`6.28/8.30 m/s, sc=0`**; `flat_dash100_20ms`: **`6.08/8.14 m/s`**; `hidden_sim_stress`: **`0` SC**).
- **Quick Battery (`33.0 rad/s`, `damp` wheel physics):** **`0/7` falls, `163` SC** (`flat_dash100_0ms`: `5.87/7.96 m/s, sc=0`; `flat_dash100_20ms`: `5.45/7.86 m/s, sc=0`).
- **Hardware-Stress (`33.0 rad/s`):** **`0/6` falls, `0` SC total** (stiction+armature `8 ms`, `+-12%` L/R motor asymmetry, battery sag `35->31`, zero-cmd jitter, crouch perturbed start, `10 ms` obs + `20 ms` action delay sprint).
- **Transitions & Smoothness (`33.0 rad/s`):** **`0/5` falls, `0` SC total** (`accel_0_to_9`, `brake_9_to_0`, `regear_cycle_2_8_2_8`, `flat_rough_flat_8ms`, `turn_and_yaw_5ms`).
- **Unseen OOD Multi-Seed Generalization (`seeds 9500 / 9600 / 9700`, `33.0 rad/s`, `vnl`):**
  - `seed 9500`: `0/7` falls, `12` SC (`dash0=6.28/8.30`, `dash20=6.08/8.14`)
  - `seed 9600`: `0/7` falls, `13` SC (`dash0=6.28/8.30`, `dash20=6.08/8.14`)
  - `seed 9700`: `0/7` falls, `12` SC (`dash0=6.28/8.30`, `dash20=6.08/8.14`)
- **Wheel-Speed Band Edges (`seed 9500`, `vnl`):** `32.0 rad/s`: **`0/7` falls** (`dash0=5.98/7.92`); `35.0 rad/s`: **`0/7` falls, `22` SC** (`dash0=6.60/8.46, sc=0`; `dash20=5.44/7.53, sc=0`).
- **Extreme Earth (`33.0 rad/s`):** `1/6` falls (`storm_300n_50ms_delay` only; `steep_slope25_wet_15kg` PASS).
- **Downhill 92-Scenario Core Matrix (`seed 9500`, `33.0 rad/s`):** **`90/92` PASS** (including `dh25_wet_s+-8_pl10_d30_brake5` with `0` SC).

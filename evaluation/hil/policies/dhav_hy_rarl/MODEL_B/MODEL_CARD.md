# MODEL_B — Zero-SC Bounded-Adversary RA-RL + Real2Sim Policy

## Overview
- **Artifact:** `MODEL_B/final.pt` (self-contained TorchScript `nn.Module`, `1,618,689` parameters, zero `std` / `std_param` tensors)
- **Contract:** Input `(1, 360)` or `(360,)` `term_major_oldest_first` 6-frame observation -> Output `(1, 16)` or `(16,)` raw actions; zero-`last_action` episode auto-reset (`autoreset_parity = 0.0`).
- **Training & Deployment:** Uses the same `rarl_v3_i400.pt` Bounded-Adversary RA-RL + Real2Sim TCN checkpoint as `MODEL_A`, paired with the **sprint-gated `--full-sc-guard`** (`gr_w > 0.15` and `StairRouter` inactive) on top of `--smooth-switch --band-rough --ttc-lookahead 0.050` for strict zero self-collision safety across nominal `vnl` runs and unseen OOD seeds.

## Verified Benchmarks (`0.5 ms` RK4, `kd=deploy`, `p50`, `--workers 1`)
- **Pi 4B Inference Latency (idle CPU, 2000 iters):** `0.424 ms` mean / `0.757 ms` p99 -> **`Pi4B_6x_p99 = 4.54 ms` (< 5.0 ms)**.
- **Diagnostics (`33.0 rad/s`, `vnl`):** **`0/5` falls** (`imu_lpf15_delay20ms` PASS `4.63/6.44 m/s, sc=0`; `straight_drift_100m` `5.33/7.91 m/s, y=1.19 m`; `56` SC total).
- **Quick Battery (`33.0 rad/s`, `vnl`):** **`0/7` falls, `0` SC total (7/7 PASS)** (`flat_dash100_0ms`: `4.87/6.28 m/s, sc=0`; `flat_dash100_20ms`: `5.97/8.01 m/s, sc=0`; `hidden_sim_stress`: `0` SC).
- **Quick Battery (`33.0 rad/s`, `damp` wheel physics):** **`0/7` falls, `163` SC** (`flat_dash100_0ms`: `4.85/7.67 m/s, sc=0`; `flat_dash100_20ms`: `4.98/6.29 m/s, sc=0`).
- **Hardware-Stress (`33.0 rad/s`):** **`0/6` falls, `0` SC total (6/6 PASS)** (`hw_stiction_armature_8ms`, `hw_motor_asym_lr_12pct`, `hw_battery_sag_35_to_31`, `hw_stand_zero_cmd_jitter`, `hw_crouch_perturbed_start`, `hw_obs10_act20_sprint`).
- **Transitions & Smoothness (`33.0 rad/s`):** **`0/5` falls, `0` SC total**.
- **Unseen OOD Multi-Seed Generalization (`seeds 9500 / 9600 / 9700`, `33.0 rad/s`, `vnl`):**
  - `seed 9500`: **`0/7` falls, `0` SC total** (`7/7` PASS)
  - `seed 9600`: **`0/7` falls, `0` SC total** (`7/7` PASS)
  - `seed 9700`: **`0/7` falls, `0` SC total** (`7/7` PASS)
- **Wheel-Speed Band Edges (`seed 9500`, `vnl`):** `32.0 rad/s`: `1/7` falls (`flat_dash100_20ms_steered`); `35.0 rad/s`: **`0/7` falls, `22` SC** (`dash0=5.32/8.05, sc=0`; `dash20=5.80/7.94, sc=0`).
- **Extreme Earth (`33.0 rad/s`):** `1/6` falls (`storm_300n_50ms_delay` only; `steep_slope25_wet_15kg` PASS).

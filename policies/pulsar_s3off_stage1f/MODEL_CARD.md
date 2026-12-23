# Model card — Pulsar Stage 2.2 (`U4B_u360`, `S3OffPipelinePolicy`)

Full 65-scenario, 86-scenario `official_bench --realistic`, `torque_dwell`, Dec 6 leaderboard context, and all-16-joint telemetry are recorded in [REPORTS.md](../REPORTS.md). Previous sprint champion `R4A_v2_u120` is preserved in [`backup_R4A_v2_u120/`](../backup_R4A_v2_u120/).

A single blind neural network driving the 16-joint wheeled quadruped (`DHAV-Hy`) at **50 Hz**. One TorchScript file (`final.pt`), **360 observations in** (`6` frames × `60`, `term_major_oldest_first`), **16 joint commands out**.

Inside `final.pt` is `S3OffPipelinePolicy` (`src/deep/s4/export/pipeline.py`):
- Frozen **S2 streaming belief estimator** (`belief_fast`, `120,688` parameters)
- **S3 limiter disabled** (`0` parameters)
- Single **DeterministicActor** (`512-256-128-16` ELU MLP + squashed-Gaussian mean head, `274,320` parameters)
- **Total:** `395,008` parameters (`<= 1,000,000` actor limit), `285,313` buffers, **zero** `conv1d`, **zero** multi-network switching/router.

## Submission Files & SHA-256

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `submission/final.pt` | `2,816,191` | `cdfebd5059f95643278ebc6c683e335e409cc506834845dece96b199fde078b1` |
| `submission/final_weights.pt` | `2,745,646` | `f7f9ed66d4a615c868b9d03c43f3d06df681cd41aac142713225f8a268def6e0` |
| `submission/deploy.yaml` | `4,519` | `80b5eff50d4c1e5d44fd415a97c3b3f69293c66c652af64bdec8ec79aeb45a48` |

## Static & Latency Verification (Local 1-Thread x86 CPU)

- `has_conv1d = False`
- `reset_vs_fresh = 0.0` (exact match after `reset()`)
- **Latency (1,000 calls, `OMP_NUM_THREADS=1`, core-pinned):** `0.504 ms` median / `0.885 ms` p99 (`0.659 ms` / `0.737 ms` on Vast CPU in [`config/U4B_u360_export_report.json`](../config/U4B_u360_export_report.json))

## Deploy Contract (`submission/deploy.yaml`)

- Control rate: **50 Hz** (`policy_dt = 0.02 s`), `sim_dt = 0.001 s`
- Physical velocity commands (`scale = 1.0`): `lin_vel_x: [-2.0, 11.0]` m/s (`vx_max = 11.0`), `lin_vel_y: [-1.5, 1.5]` m/s, `ang_vel_z: [-2.0, 2.0]` rad/s
- Official PD gains: `kp = 40.0`, leg `kd = 1.0`, wheel `kd = 0.5`; wheel clip `[-35.0, 35.0]` rad/s; `dyno_p50` DC curves

## Benchmark Summary

- **Core-37 (`eval/U4B_u360_65_results.json`):** **`0` falls / `0` self-contacts** (`30/37` strict bench pass):
  - Speed & lane: `dash_v9_d0 = 8.61`, `flat_v9_d0 = 8.53`, `dry_grass_v11_rpi4 = 8.49 (pk 8.55, lane 0.75 m)`, `flat_v6_d0 = 6.65`, `flat_v7_d0 = 8.17`, `flat_v11_d0 = 8.12`, `dash_v11_d0 = 8.11 (lane 2.39 m)`, `indoor_marble_v11_rpi4 = 6.99 (lane 0.77 m)`, `stairs_v1p5 = 0.55 (0f/0SC)`, `up25_v0 = -0.01 (lane 0.02 m)`.
- **Harsh `B1–B9` (28 stress runs):** **`17/28` pass** (`3` falls, only **`1` self-contact** across all 65 runs!).
- **86-Scenario `official_bench --realistic` (`eval/U4B_u360_official_bench_realistic_REPORT.md`):** **`43/86` full gate pass** (up from `38/86` on `R4A_v2_u120`), **`53/86` hard safety**, **`15` falls** (down 25% from `20`), `B1_latency 2/2`, `B2_pushes 3/4`, `B4_slopes 4/5` (`0` falls), `B5_estop 1/1`.
- **Thigh Saturation:** `FL_thigh sat_avg = 5.8%` (down ~7x vs `R4A_v2_u120`). Note: `RL_calf` brief `0.22 s` dwell remains on `>8 m/s` gallop runs; `hip_splay` / `yaw_ratio` on `B6_yaw` & `B8` remain open gaps documented in `REPORTS.md`.

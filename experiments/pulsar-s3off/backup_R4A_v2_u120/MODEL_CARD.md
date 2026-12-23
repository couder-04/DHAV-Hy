# Model card — Pulsar Stage 2 (`R4A_v2_u120`, `S3OffPipelinePolicy`)

Full 65-scenario benchmark comparison, Dec 6 official leaderboard context, and all-16-joint telemetry are recorded in [REPORTS.md](../REPORTS.md).

A single blind neural network driving the 16-joint wheeled quadruped (`DHAV-Hy`) at **50 Hz**. One TorchScript file (`final.pt`), **360 observations in** (`6` frames × `60`, `term_major_oldest_first`), **16 joint commands out**.

Inside `final.pt` is `S3OffPipelinePolicy` (`src/deep/s4/export/pipeline.py`):
- Frozen **S2 streaming belief estimator** (`belief_fast`, `120,688` parameters)
- **S3 limiter disabled** (`0` parameters)
- Single **DeterministicActor** (`512-256-128-16` ELU MLP + squashed-Gaussian mean head, `274,320` parameters)
- **Total:** `395,008` parameters (`<= 1,000,000` actor limit), `285,313` buffers, **zero** `conv1d`, **zero** multi-network switching/router.

## Submission Files & SHA-256

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `submission/final.pt` | `2,816,191` | `42c9bba387ac6e2fc6a57da96c5f5cb861a0aea2b235bccda133e90b174e646c` |
| `submission/final_weights.pt` | `2,745,646` | `9184bbda7dc4a9510f25d64b2b4e80c4a884a028ee93ac56b82c14d180c3cc23` |
| `submission/deploy.yaml` | `4,519` | `80b5eff50d4c1e5d44fd415a97c3b3f69293c66c652af64bdec8ec79aeb45a48` |

## Static & Latency Verification (Local 1-Thread x86 CPU)

- `has_conv1d = False`
- `reset_diff = 0.0` (exact match after `reset()`)
- **Latency (1,000 calls, `OMP_NUM_THREADS=1`):** `0.466 ms` median / `0.780 ms` p99 (`0.495 ms` / `1.381 ms` on re-load check; `0.661 ms` / `0.701 ms` on Vast CPU in `config/R4A_v2_u120_export_report.json`)

## Deploy Contract (`submission/deploy.yaml`)

- Control rate: **50 Hz** (`policy_dt = 0.02 s`), `sim_dt = 0.001 s`
- Physical velocity commands (`scale = 1.0`): `lin_vel_x: [-2.0, 11.0]` m/s (`vx_max = 11.0`), `lin_vel_y: [-1.5, 1.5]` m/s, `ang_vel_z: [-2.0, 2.0]` rad/s
- Official PD gains: `kp = 40.0`, leg `kd = 1.0`, wheel `kd = 0.5`; wheel clip `[-35.0, 35.0]` rad/s; `dyno_p50` DC curves

## 65-Scenario Real-P50 Benchmark Summary (`eval/R4A_v2_u120_65_results.json`)

- **Core-37:** **`0` falls / `0` self-contacts** (`30/37` strict bench pass; remaining 7 are pitch/hip_splay/knee thresholds without fall or SC).
  - High-speed (`v_late` / `peak_1s`): `raw_v11 = 8.58`, `dash_v9_d0 = 8.55`, `dash_v11_d0 = 8.59 (8.60)`, `flat_v9 = 8.50 (8.55)`, `flat_v11 = 8.57 (8.59)`, `dry_grass_v11_d0 = 8.58`, **`dry_grass_v11_rpi4 = 8.64 (8.69)`**, `indoor_marble_v11_d0 = 7.11`, `indoor_marble_v11_rpi4 = 6.70`.
  - Steep ramps & stairs (`5/5` `0f / 0SC`): `up25_v0 = 0.00` (lane `0.02 m`!), `up25_v6 = 0.71`, `up25_vm1 = -0.60`, `up15_vm1 = -0.44`, **`stairs_v1p5 = 0.53` (`0%` calf hit)**.
  - Hip pushes (`3/3` `0f / 0SC`): `hip_push_walk_2 = 1.97`, `hip_push_run_5 = 2.24`, `hip_push_run_6 = 2.31`.
- **Harsh `B1–B9` (28 stress scenarios):** **`15/28` strict bench pass**, `3` falls (`B2_push_RL_hip_250N_medium/harsh`, `B3_down10_pl10_b4_d25`), `2` SC runs (`B1_cmd_delay_40ms=1`, `B2_push_RR_hip_250N_harsh=1`).
- **Context vs Dec 6 Official Organiser Leaderboard (`energy-dust/dark` `4491d58`):** Clean (`0f/0SC`) #1 is Team `6522` at `8.19 m/s` (Team `5709` `07f8a6f` at `3f/3SC`, `6.19 m/s`). `R4A_v2_u120` clears `8.50–8.69 m/s` with `0f/0SC` across Core-37.

## Known Limits Targeted in Ongoing Round 6 / Multi-Teacher Runs

- Mid-band commands `flat_v4–v6` (`2.08–2.31 m/s`) stay in rolling mode.
- Rear/front calves still brush `-0.86 rad` at high speed (`FL 12.8%`, `FR 12.8%`, `RL 12.4%`, `RR 19.4%`).
- Harsh off-center `250 N` RL-hip push and `10 kg` payload on `10°` downhill fall (`B2_RL`, `B3_down10_pl10`).

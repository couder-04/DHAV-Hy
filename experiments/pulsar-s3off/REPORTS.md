# Pulsar S3-off Benchmark & Training Record (`pulsar-s3off-stage1f`)

Private record repository for the Pulsar single-network 50 Hz TorchScript locomotion policy (`S3OffPipelinePolicy`), trained on the real P50 actuator curve (`dyno_p50`, wheel speed cap `33–35 rad/s`, official gains `kp = 40`, leg `kd = 1.0`, wheel `kd = 0.5`).

---

## Policy identity (Stage 1F — `s3off_dreamteam_p50_dagger`, pre-Stage-2 PPO)

- **File:** `submission/final.pt` (`2,834,919` bytes), `submission/final_weights.pt` (`2,732,864` bytes, `83` state_dict keys)
- **SHA-256 (`final.pt`):** `fbead71a85c46f15a9ce4fa5f3445499b7257033fb0e8850936f6ff3098e687a`
- **Architecture:** Single `S3OffPipelinePolicy` (`src/deep/s4/export/pipeline.py`):
  - Frozen S2 streaming belief: `401,109` params
  - S3 limiter: `0` params (`disabled`)
  - Single `512-256-128-16` ELU `DeterministicActor`: `274,320` params
  - Total: `675,429` params (zero multi-network router, zero CPG / hand-written gait generator)
- **I/O & command contract:** `360` float32 inputs (`6` frames x `60`, `term_major_oldest_first`), `16` outputs, `50 Hz`, physical velocity commands (`scale = 1.0`): `vx in [-2.0, 11.0]` (`vx_max = 11.0`), `vy in [-1.5, 1.5]`, `wz in [-2.0, 2.0]`.
- **Verification (`export_final.py --check`, local 1-thread CPU):** `[OK] TorchScript loads`, `restart_max_gap = 0.0`, latency `1.103 ms` median / `1.983 ms` p99 / `2.141 ms` max over 1,000 calls (Colab export check: `2.258 ms` median / `2.400 ms` p99).
- **Training setup:** 8-round episode-mixing DAgger warm-started from Stage 1E (`stage1E_update-000001.pt`), `action_huber`, `beta 0.85 -> 0.10`, `256` envs x `300` ticks/round = `614,400` samples; 5 specialist teachers: `dark_53e0e011` (`low_robust`), `sf28_stair_s8` (`stair` & steep slopes), `sf28_lateral_lowb8` (`lateral`), `mid_L23` (`mid`, capped `[0, 8.5] m/s`), `sprint_H15b` (`sprint`).

---

## Stage 1E vs Stage 1F Verified Benchmark Comparison

| Suite / Metric | Stage 1E (`s3off_stateless_gallop_dagger`) | Stage 1F (`s3off_dreamteam_p50_dagger`) | Source |
|---|---|---|---|
| **8-cell `p50:35` dash** (`vcmd 4/7/9/11`, `delay 0/20 ms`) | 6/8 PASS, 0/8 falls, 2/8 SC (`sc=1`), max `8.67 m/s` (`v7_d0=8.43, v9_d0=8.60, v9_d20=8.67, v11_d0=8.53, v11_d20=8.60`) | **8/8 PASS, 0/8 falls, 0/8 SC**, max `8.65 m/s` (`v9_d0=8.65, v9_d20=8.35, v11_d20=8.36`; `v7_d0=2.50, v7_d20=2.49, v11_d0=2.57`) | `eval/dash_p50_w35_8cell.json` |
| **5-cell steep-ramp & stairs (`p50:34`)** | `up25_vm1` fell @ 3.1s; `up25_v6` `sc=11, min_knee=0.017m` | **5/5 survived, 0 falls, 0 SC**, `min_knee = 0.205–0.254 m` (`up25_v0, up25_v6, up25_vm1, up15_vm1, stairs_v1p5`) | `eval/steep_ramps_stairs_p50_w34.json` |
| **216-run `measured_mirrored` physical falls** | 13 / 216 (11 on `25°` ramps, 2 on `long_run/5_minutes`) | **0 / 216** | `eval/battery_216_summary.csv`, `eval/battery_216_full.json` |
| **216-run total self-contact ticks** | 591 | **76** (-87%; `1–4` ticks on `8.5–11 m/s` sprints) | `eval/battery_216_summary.csv` |
| **216-run total leg-hit events** | 296 | **24** (-92%; `1` event each on `25°` ramps only) | `eval/battery_216_summary.csv` |
| **`long_run/5_minutes` (2 seeds)** | 0 / 2 (fell at `65.8 s` and `73.9 s`) | **2 / 2 survived full 300 s** (`0` falls, `0` SC, `0` leg hits, `2.34 m/s` rolling, CoT `0.37`) | `eval/long_run_minutes.csv` |
| **Payloads (`30`), pushes (`12`), lateral (`4`), turn (`6`), launch-brake (`8`)** | 0 falls / 0 SC / 0 leg hits | **60 / 60 clean** (`0` falls, `0` SC, `0` leg hits) | `eval/battery_216_full.json` |
| **Wheel-cap sweep** (`33 / 34 / 35 / 45 rad/s`) | Top `8.47 m/s` | `cap 34`: `8.57 m/s` (`0` falls, `0` LH)<br>`cap 35`: `8.63 m/s` (`0` falls, `0` LH, `100m=13.38s`)<br>`cap 45`: `8.74 m/s`; `cap 33`: `8.52 m/s` (`14` falls, `12` LH) | `eval/wheel_cap_summary.csv` |
| **Organiser 66-run subset** | `10 / 66` falls, `11 / 66` SC rows, `8 / 66` LH rows, `8.03 m/s` (`flat_+8`) | **6 / 66** flagged falls (`ramp_15deg_vx_-1`, `ramp_25deg_vx_+0`, `ramp_25deg_vx_-1`, upright tilts `16.5°–34.7°`), **6 / 66** SC rows (`1–3` ticks on `flat_+9/+10/+11`, peaking `7.75–8.10 m/s`), **8 / 66** LH rows (`25°` ramps), **1** near-miss; `flat_+4..+8` rolled at `2.16–2.46 m/s` | `eval/organiser_66.csv` |

---

## Open Gaps Targeted for Stage 2 Warm-Start PPO (After Team Internal Benchmarks)

1. **Mid-band / gallop launch threshold:** `flat_+4..+8` (`2.16–2.46 m/s`), `v7_d0/d20` (`2.50/2.49 m/s`), and `v11_d0` (`2.57 m/s`) stayed in rolling mode instead of launching into gallop (`vx_error_rms` is `1.84` on `3–5`, `4.17` on `5–8`, `4.53` on `8–9`).
2. **Residual sprint self-contacts:** `1–4` ticks on `8.5–11 m/s` sprints (`76` total across 216 runs, `6/66` rows in organiser subset).
3. **`25°` ramp brake creep & leg-hit ticks:** `ramp_25deg_vx_+0` creeps slowly downhill (`-0.34..-0.39 m/s`), `25°` ramps log `1` leg-hit event per run, and `15°/25°` reverse ramps flag under organiser slide-back/fall criteria.

---

## Team Internal Benchmark Results — Stage 1F (`isaac-policy-bench`, 2026-12-06)

Source artifacts archived in [`eval/team_isaac_stage1f/`](eval/team_isaac_stage1f/):

- **`pulsar_dash_marble` (`dash_100m`, Isaac Sim, `rpi4+nominal`, `actuator_law=p50`, `cmd_vx=11.0` after `3.0 s` stand):**
  - **Safety & compute passed:** `0%` falls (`peak_tilt = 15.7°`), `0` self-contacts (`far_min_distance = 33.0 mm`, `0` steps `< 5 mm`), `0%` joint-limit touches, `CoT = 0.081`, `torque_sat = 0.0008%`, `compute_ms p50 = 2.79 ms / p95 = 3.56 ms / p99 = 5.93 ms`.
  - **Failed speed & lane tracking:** Stayed stuck in rolling mode at `mean vx = 2.466 m/s` (`peak = 2.626 m/s`, `64.2 m / 100 m`, `finished_course = false`, `rmse_vx = 5.52 m/s`) and curved steadily left at `mean wz = +0.0332 rad/s` (`+57.1°` yaw drift over 30 s, `final_y = +39.60 m`, `lane_violation = true`, `vy mean = -0.0029 m/s`).
- **`pulsar_dash_dry` (`amateur_pitch_dry`, deformable soil + uneven terrain, `rpi4+nominal`):**
  - **Safety & compute passed:** `0%` falls (`peak_tilt = 13.2°`), `0` self-contacts (`far_min_distance = 31.7 mm`, `0` steps `< 5 mm`), `torque_sat = 0.0%`, `CoT = 0.098`, `compute_ms p50 = 2.72 ms / p95 = 4.07 ms / p99 = 5.94 ms`.
  - **Failed speed & lane tracking:** Stayed stuck rolling at `mean vx = 2.303 m/s` (`peak = 2.456 m/s`, `69.6 m / 100 m`, `finished_course = false`, `rmse_vx = 5.62 m/s`, `duration = 73.0 s`) with an initial left-yaw launch kick (`wz = +0.150 rad/s` at `t = 3.5 s`, `mean wz = +0.0156 rad/s`, `+26.9°` total heading turn -> `final_y = +19.28 m`, `lane_violation = true`, `vy mean = +0.0010 m/s`).
- **Verified root cause (12-case local diagnostic, `3.0 s` stand, `d = 0 ms`, `p50:35`):**
  - `mid_L23` launches cleanly (`5.57 / 6.40 / 6.78 m/s` at `v4/v5/v7`, `|vy| <= 0.02`, `|wz| <= 0.01`, `sc = 0`) and `sprint_H15b` hits `8.95 m/s` on flat & `9.26 m/s` on dry grass (`|vy| <= 0.03`, `|wz| <= 0.01`, `sc = 0`).
  - Stage 1F's drift came from `use_mirror_augmentation = false` and `symmetry_loss_weight = 0.0`, while its rolling lock-in came from `sf28_stair_s8` taking ~39% of ticks (`steep_slope_deg = 10°`, `nominal_share = 0.68`). Both are targeted directly by **Stage 1G DAgger** warm-started from Stage 1F before Stage 2 PPO.

---

## Stage 2 Release — `R4A_v2_u120` (2026-12-06, Verified 65-Scenario Champion)

### Policy Identity

- **Files:** [`submission/final.pt`](submission/final.pt) (`2,816,191` B, sha256 `42c9bba387ac6e2fc6a57da96c5f5cb861a0aea2b235bccda133e90b174e646c`), [`submission/final_weights.pt`](submission/final_weights.pt) (`2,745,646` B, `77` tensors, sha256 `9184bbda7dc4a9510f25d64b2b4e80c4a884a028ee93ac56b82c14d180c3cc23`), [`submission/deploy.yaml`](submission/deploy.yaml) (`4,519` B, sha256 `80b5eff50d4c1e5d44fd415a97c3b3f69293c66c652af64bdec8ec79aeb45a48`)
- **Parameters:** `395,008` total (`274,320` actor `512-256-128-16` + `120,688` frozen `belief_fast` S2; `0` S3; `has_conv1d = False`, `reset_diff = 0.0`)
- **1-thread x86 CPU Latency (1,000 calls):** `0.466 ms` median / `0.780 ms` p99 (`0.661 ms` / `0.701 ms` on Vast CPU in [`config/R4A_v2_u120_export_report.json`](config/R4A_v2_u120_export_report.json))

### Official Dec 6 Leaderboard Context (`energy-dust/dark` `4491d58`, 23 teams evaluated)

- Clean (`0` falls, `0` SC) leaders: `6522` (`8.19 m/s`), `2792` (`7.68`), `IIT_8511` (`7.41`), `8914` (`7.09`), `9786` (`5.84`), `7882` (`5.37`).
- Fastest overall (dirty): `4860` (`2f/2SC`, `8.33`), `7532` (`1f/0SC`, `8.23`), `2259` (`9f/7SC`, `8.14`).
- Team `5709` (`07f8a6f`): `3f / 3SC`, `6.19 m/s`.

### Head-to-Head 65-Scenario Real-P50 (`condim 6`, `35 rad/s` wheel) Comparison

| Policy | Params (1M cap) | 1-Thread CPU | Core 37 | B1–B9 28 | `flat_v5 / v6` | `flat_v9 / v11` | `dash_v11` | `dry_grass_v11_rpi4` | `stairs / up25_v0` | HS `jerk / dact / lane` | Source |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| **`R4A_v2_u120` (Champ)** | **395,008** (`274k` act) | **0.466 / 0.780 ms** | **0f / 0SC** (`30/37`) | `3f / 2SC` (`15/28`) | 2.23 / 2.31 | **8.50 / 8.57** | **8.59** | **8.64** (`pk1s 8.69`) | **0.53 / 0.00** | 423.7 / 1.69 / 4.82m | `eval/R4A_v2_u120_65_results.json` |
| `R4C_u280` | 395,008 (`274k` act) | 0.476 / 1.188 ms | `0f / 3SC` (`27/37`) | `5f / 2SC` (`15/28`) | 2.27 / **6.78** | **8.56 / 8.68** | **8.70** | **8.63** (`max 8.93`) | **0.52 / -0.01** | 445.6 / 1.69 / 3.95m | `eval/R4C_u280_65_results.json` |
| `primary_KXB_R6_WTX` | 1,141,754 (+836k bufs) | 1.105 / 2.778 ms | **0f / 0SC** (`36/37`) | `2f / 3SC` (`21/28`) | **4.66 / 5.04** | 6.65 / 7.22 | 7.32 | 7.69 (`max 8.01`) | 0.64 / 0.04 | **313.1 / 1.50 / 3.27m** | `eval/primary_KXB_R6_WTX_65_results.json` |
| `omega1_93fb117` (`dark`) | 990,736 | 0.116 / 0.149 ms | `1f / 1SC` (`26/37`) | `2f / 0SC` (`20/28`) | 2.44 / 5.44 | 6.37 / 5.90 | 6.18 | 2.69 | **FELL** / 0.01 | 176.2 / 0.76 / 4.46m | `eval/omega1_93fb117_65_results.json` |
| `omega2_f4859af` (`dark`) | 990,736 | 0.275 / 0.700 ms | `1f / 0SC` (`33/37`) | `0f / 0SC` (`21/28`) | 2.44 / 2.44 | 2.44 / 2.44 | 2.44 | 2.65 | **FELL** / 0.01 | 35.5 / 0.13 / 1.06m | `eval/omega2_f4859af_65_results.json` |

### All-16-Joint High-Speed Summary (`R4A_v2_u120`, worst/mean over 6 HS runs)

- Hips (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 0.0%`, `sat_avg = 0.0–0.1%`, `tau_pk = 28.5–34.7 Nm`
- Thighs (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 0.0%`, `sat_avg = 11.9–40.8%`, `tau_pk = 38.7 Nm`
- Calves (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 12.8% / 12.8% / 12.4% / 19.4%` (`ov_hi = 0.15–0.17 rad`), `sat_avg = 33.3–66.9%`, `tau_pk = 77.0–77.4 Nm`
- Wheels (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 0.0%`, `sat_avg = 33.0–71.1%`, `tau_pk = 9.4–11.0 Nm`

---

## Stage 2.2 Ultimate Release — `U4B_u360` (2026-12-06, Promoted Primary Champion)

### Policy Identity

- **Files:** [`submission/final.pt`](submission/final.pt) (`2,816,191` B, sha256 `cdfebd5059f95643278ebc6c683e335e409cc506834845dece96b199fde078b1`), [`submission/final_weights.pt`](submission/final_weights.pt) (`2,745,646` B, `77` tensors, sha256 `f7f9ed66d4a615c868b9d03c43f3d06df681cd41aac142713225f8a268def6e0`), [`submission/deploy.yaml`](submission/deploy.yaml) (`4,519` B, sha256 `80b5eff50d4c1e5d44fd415a97c3b3f69293c66c652af64bdec8ec79aeb45a48`)
- **Parameters:** `395,008` total (`274,320` actor `512-256-128-16` + `120,688` frozen `belief_fast` S2; `0` S3; `285,313` buffers; `has_conv1d = False`, `reset_vs_fresh = 0.0`)
- **1-thread x86 CPU Latency (1,000 calls):** `0.504 ms` median / `0.885 ms` p99 (`OMP_NUM_THREADS=1`, core-pinned; `0.659 ms` / `0.737 ms` on Vast CPU in [`config/U4B_u360_export_report.json`](config/U4B_u360_export_report.json))
- **Sprint Backup:** [`backup_R4A_v2_u120/`](backup_R4A_v2_u120/) preserves `R4A_v2_u120` (`8.50–8.69 m/s` sprint champion).

### Master 65-Scenario + `official_bench --realistic` Comparison (vs `R4A_v2_u120` & Sai `primary_KEXT5` / `primary_KXB`)

| Policy | Params (`<=1M`) | 1-Thread CPU | Core 37 (`f/SC`) | B1–B9 28 (`f/SC/pass`) | `official_bench --realistic` (86) | `flat_v5 / v6` | `flat_v9 / v11` | `dash_v9 / v11` | `dry_grass_v11_rpi4` | `FL_thigh sat_avg` | Leg `dwell > 0.1s` (65) |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|
| **`U4B_u360` (Promoted)** | **395,008** (`274k` act) | **0.504 / 0.885 ms** | **0f / 0SC** (`30/37`) | **3f / 1SC** (**17/28**) | **43/86** (53 safe, **15f**, 7SC) | 2.25 / **6.65** | **8.53** / 8.12 | **8.61** / 8.11 (`2.39m`) | **8.49** (`pk 8.55, 0.75m`) | **5.8%** | 36/65 (`0.22s RL_calf`) |
| `U2_u330` | 395,008 | 0.663 / 0.718 ms* | `0f / 1SC` (`28/37`) | `3f / 1SC` (`15/28`) | **46/86** (**55** safe, 19f, 5SC) | 2.25 / **6.91** | 8.48 / 8.32 | **8.51** / 8.14 | 8.43 (`pk 8.47`) | **5.1%** | 35/65 (`0.22s RL_calf`) |
| `U4A_u150` | 395,008 | 0.658 / 0.686 ms* | `0f / 2SC` (`29/37`) | `5f / 3SC` (`14/28`) | 38/86 (50 safe, 20f, 7SC) | 2.27 / 2.34 | 8.49 / **8.60** | **8.58 / 8.63** | **8.61** (`pk 8.74`) | 10.4% | 32/65 (`0.22s RL_calf`) |
| `R4A_v2_u120` (Backup) | **395,008** | **0.466 / 0.780 ms** | **0f / 0SC** (`30/37`) | `3f / 2SC` (`15/28`) | 38/86 (53 safe, 20f, **5SC**) | 2.23 / 2.31 | **8.50 / 8.57** | **8.55 / 8.59** | **8.64** (`pk 8.69`) | ~40% (`FR 40.8%`) | 30/65 (`0.22–0.92s`) |
| Sai `primary_KEXT5` | 1,141,754 *(OVER 1M)* | 0.252 / 0.514 ms | `0f / 0SC` (`36/37`) | `1f / 2SC` (`22/28`) | — | **4.75** / 5.19 | 7.33 / 7.60 | 7.60 / 7.73 | 8.08 (`pk 8.17`) | ~30–40% | *(21/21 Stage 1 fail)* |
| Sai `primary_KXB` | 1,141,754 *(OVER 1M)* | 1.105 / 2.778 ms *(FAIL)* | `0f / 0SC` (`36/37`) | `2f / 3SC` (`21/28`) | — | **4.66** / 5.04 | 6.65 / 7.22 | 7.15 / 7.32 | 7.69 (`pk 7.91`) | ~30–40% | *(21/21 Stage 1 fail)* |

*\*Vast EPYC 1-thread CPU check from parallel eval log.*

### `official_bench --realistic` Category Improvement (`U4B_u360` vs `R4A_v2_u120`, 86 Scenarios)

| Category | `R4A_v2_u120` Full / Safe / Falls / SC | `U4B_u360` Full / Safe / Falls / SC | Source |
|---|---|---|---|
| `B1_latency` (2) | 1/2 / 2/2 / 0f / 0SC | **2/2** / 2/2 / 0f / 0SC | [`eval/U4B_u360_official_bench_realistic_REPORT.md`](eval/U4B_u360_official_bench_realistic_REPORT.md) |
| `B2_pushes` (4) | 1/4 / 2/4 / 2f / 0SC | **3/4** / **3/4** / **1f** / 0SC | [`eval/U4B_u360_official_bench_realistic_REPORT.md`](eval/U4B_u360_official_bench_realistic_REPORT.md) |
| `B3_compound` (3) | 1/3 / 1/3 / 1f / 0SC | 1/3 / 1/3 / 2f / 0SC | [`eval/U4B_u360_official_bench_realistic_REPORT.md`](eval/U4B_u360_official_bench_realistic_REPORT.md) |
| `B4_slopes` (5) | 1/5 / 3/5 / 1f / 0SC | **4/5** / **4/5** / **0f** / 0SC | [`eval/U4B_u360_official_bench_realistic_REPORT.md`](eval/U4B_u360_official_bench_realistic_REPORT.md) |
| `B5_estop` (1) | 0/1 / 1/1 / 0f / 0SC | **1/1** / 1/1 / 0f / 0SC | [`eval/U4B_u360_official_bench_realistic_REPORT.md`](eval/U4B_u360_official_bench_realistic_REPORT.md) |
| `B6_yaw` (6) / `B7` (1) / `B8` (1) / `B9` (3) | 4/11 / 11/11 / 0f / 0SC | 4/11 / 11/11 / 0f / 0SC | [`eval/U4B_u360_official_bench_realistic_REPORT.md`](eval/U4B_u360_official_bench_realistic_REPORT.md) |
| `MC_medium` (60) | 30/60 / 33/60 / 16f / 5SC | 28/60 / 31/60 / **12f** / 7SC | [`eval/U4B_u360_official_bench_realistic_REPORT.md`](eval/U4B_u360_official_bench_realistic_REPORT.md) |
| **Total (86)** | `38/86` / `53/86` / `20f` / `5SC` | **`43/86`** / `53/86` / **`15f`** / `7SC` | [`eval/R4A_v2_u120_official_bench_realistic_REPORT.md`](eval/R4A_v2_u120_official_bench_realistic_REPORT.md) |

### All-16-Joint High-Speed Summary (`U4B_u360`, worst/mean over 6 HS runs)

- Hips (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 0.0%`, `sat_avg = 0.0%`, `tau_pk = 26.8–34.5 Nm`
- Thighs (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 0.0%`, `sat_avg = 5.8% / 23.3% / 9.6% / 13.6%`, `tau_pk = 38.7 Nm`
- Calves (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 13.0% / 11.6% / 14.8% / 24.0%` (`ov_hi = 0.14–0.17 rad`), `sat_avg = 25.8–54.8%`, `tau_pk = 77.4 Nm`
- Wheels (`FL/FR/RL/RR`): `hit_lo = 0.0%`, `hit_hi = 0.0%`, `sat_avg = 33.6–70.9%`, `tau_pk = 9.4–11.0 Nm`




---

## Stage 3 Hardware-Safe Recurrent Release — `U11A_DAGGER` (`FastGRUPolicy`, 2026-12-06)

### Policy Identity & Verification

- **Architecture:** `FastGRUPolicy` — `GRUCell(60 -> 128)` on newest normalized frame + `MLP(488 -> 512 -> 384 -> 192 -> 16)` ELU, out-of-place `self.h = h_new` state rebind, backfilled-history auto-reset, zero `LayerNorm`/`GELU`/`Conv1d`/`.item()`.
- **Files:** [`submission/final.pt`](submission/final.pt) (`2,411,920` B, sha256 `6cc40a1e06f89f6395b329df1d88bcaf416f173399dbec3442fe9638b0107958`), [`submission/final_weights.pt`](submission/final_weights.pt) (`2,399,549` B, sha256 `95a785ca1c54a245972ffe7224e02e93dc23b1e7a7b787771446d75620a0cb25`), [`submission/deploy.yaml`](submission/deploy.yaml) (`4,519` B, sha256 `80b5eff50d4c1e5d44fd415a97c3b3f69293c66c652af64bdec8ec79aeb45a48`).
- **Parameters:** `597,328` (`<= 1,000,000`), `872` buffers, `has_conv1d = False`, `reset_vs_fresh = 0.0` (`no_grad` & `torch.inference_mode()`), `torch.inference_mode()` + `reset()` **PASS**.
- **Pinned 1-Thread x86 CPU Latency (`taskset -c 2`):** **`0.2831 ms` med / `0.6354 ms` p99** local (`0.1739 ms` / `0.1872 ms` Vast EPYC), vs `U4B_u360` `0.4909 / 1.2558 ms` local and Sai `BT2_20_R6_CBF_WIN35_WTX` `1.2199 / 2.0539 ms` idle local.

### Master Comparison (`official_bench --realistic`, Smoke Proxy `25 ms`, & Calf Impact Shock)

| Policy | Params (`<=1M`) | 1-Thread CPU | `inf_mode` | OB Realistic (`86`) | Smoke (`7` cases, `25ms`) | Hard Slams (`dq>=4`) / Max `Ek` | Speed (`hold_5` / `dash`) |
|---|---:|---|---|---|---|---|---|
| **`U11A_DAGGER` (Promoted)** | **597,328** | **0.283 / 0.635 ms** | **PASS** | **61/86** (**80 safe**, **6f**, 3SC) | **0f / 0SC / 0knee / 0str / 0dw** | **0 slams / 0.38 J (`1.42x`)** | `3.98 / 2.05 m/s` |
| `U9A_HYBRID_DAGGER` | 458,832 | 0.064 ms* | PASS | **61/86** (73 safe, 10f, 3SC) | `0f / 0SC / 0knee / 3str / 3dw` | `19 slams / 8.41 J (6.66x)` | `4.37 / 2.74 m/s` |
| `U10A_V2_u25` | 458,832 | ~0.09 ms* | PASS | `56/86` (71 safe, 9f, 4SC) | `0f / 0SC / 0knee / 2str / 2dw` | `17 slams / 4.22 J (4.72x)` | `4.51 / 2.78 m/s` |
| `U4B_u360` (`backup_U4B_u360`) | 395,008 | 0.491 / 1.256 ms | FAIL | `43/86` (53 safe, 15f, 7SC) | *(U6B proxy: 5dw, 6mech)* | `36/65 dwell > 0.1s` | `2.25 / 8.61 m/s` |
| `BT2_20_R6_CBF_EXACT_WTX` (Sai) | 1,141,754 *(OVER)* | 1.257 / 2.969 ms | **FAIL** (`zero_()`) | *(sibling `KXB` 70/86, 7f)* | `1f(push) / 3SC / 1knee / 5str / 3dw` | **`115 slams / 10.01 J (7.27x)`** | `4.45 / 6.23 m/s` |
| `BT2_20_R6_CBF_WIN35_WTX` (Sai) | 1,141,754 *(OVER)* | 1.220 / 2.054 ms | **FAIL** (`zero_()`) | — | — | — | — |

*\*Measured on same host / Vast EPYC single-thread CPU.*

### All-16-Joint High-Speed Summary (`U11A_DAGGER`, `eval/u11a_dagger_65scen/results.json`)

- **Core-37:** `36/37` pass (`0` falls, `0` SC; only `up15_vm1` `hip_splay=0.185 rad`). **`B1–B9`:** `15/28` pass (`6` falls, `2` SC). **65-scen leg dwell `> 100 ms`:** **`0 / 65`**.
- **Mechanical stops (`hit_lo / hit_hi / ov` across all 6 HS runs):** **`0.0%` on ALL 16 joints (`ov = 0.00`)**.
- **Torque saturation (`sat_avg`) & peaks (`tau_pk`):**
  - Hips (`FL/FR/RL/RR`): `0.0% / 0.0% / 0.0% / 0.0%`, `tau_pk = 9.1 / 9.0 / 12.0 / 13.2 N·m`
  - Thighs (`FL/FR/RL/RR`): `1.8% / 0.0% / 0.0% / 0.0%`, `tau_pk = 38.7 / 23.1 / 31.0 / 30.9 N·m`
  - Calves (`FL/FR/RL/RR`): `0.5% / 0.9% / 0.0% / 0.0%`, `tau_pk = 35.5 / 28.5 / 25.0 / 23.4 N·m`
  - Wheels (`FL/FR/RL/RR`): `4.7% / 9.4% / 0.8% / 0.0%`, `tau_pk = 7.9 / 4.6 / 6.0 / 5.6 N·m`

### Honest Remaining Gaps

- **High-speed sprint ceiling (`1.52–1.77 m/s` on `dash_v9/v11`, `3.24–3.47 m/s` on `flat_v4..v6`):** Stage 1 DAgger ended after 4 rounds before Stage 2 PPO could ramp high-speed commands; lane drift reaches `18–20 m` on `flat_v4..v6` (though `B1_latency 2/2` and `dash_v9/v11 0.27–0.85 m` stay in lane).
- **`B6_yaw` tracking (`0/6` yaw ratio `0.06–0.24`, `6/6` upright)** and `B2_push_RL/RR_hip_250N` (4 of the 6 `B1–B9` falls in 65-scen; `B2_pushes 3/4` on `official_bench --realistic`).

---

## Stage 3.1 Release (`U13A_DAGGER`, `FastStatelessMLP(768, 512, 256)`, 2026-12-06 21:55 IST)

- **File:** `submission/final.pt` (`3,241,653 B`, `sha256=078e7199de595ef7001c0d8988752eb815a7baa6feb232541b4dbd827a748dca`), `submission/final_weights.pt` (`3,233,495 B`, `sha256=252a098321b15841d48d9b93ab059ba8fbf1533029b134b27da75c4490876ebf`), `submission/deploy.yaml` (`4,519 B`, `sha256=80b5eff50d4c1e5d44fd415a97c3b3f69293c66c652af64bdec8ec79aeb45a48`).
- **Contract / Runtime (pinned 1-thread local `taskset -c 2`):** `806,416` params (`<= 1,000,000`), `752` buffers, `has_conv1d=False`, `rvf_nograd=0.0`, `inference_mode=PASS (rvf=0.0, 1d_diff=0.0, finite=True)`, `0.7095 ms` med / `1.8940 ms` p95 / `4.7355 ms` p99.
- **7-Case `dyno_p50` Smoke Proxy (`25 ms` delay, `eval/u13a_dagger/smoke_25ms.log`):**
  - `std_hold_5`: `fell=False, sc=0, knee=0.194m, dwell=100ms, v_m=3.89, v_pk=4.98 m/s`
  - `std_dash100`: `fell=False, sc=5, knee=0.178m, dwell=100ms, v_m=4.71, v_pk=6.31 m/s, x=62.8m`
  - `std_dash100_steer`: `fell=False, sc=1, knee=0.141m, dwell=180ms, v_m=4.26, v_pk=6.12 m/s, x=56.8m`
  - `std_regear_7`: `fell=False, sc=0, knee=0.205m, dwell=100ms, v_m=3.84, v_pk=4.75 m/s`
  - `std_hold_7`: `fell=False, sc=0, knee=0.205m, dwell=100ms, v_m=3.79, v_pk=4.75 m/s`
  - `std_push_5`: `fell=False, sc=0, knee=0.161m, dwell=80ms, v_m=3.56, v_pk=4.88 m/s`
  - `std_rough_6`: `fell=False, sc=0, knee=0.207m, dwell=100ms, v_m=3.72, v_pk=4.91 m/s`
  - **Totals:** `fell=0/7`, `sc_runs=2/7`, `knee<0.12=0/7`, `dwell>100ms=1/7`; calf shock: `95` hard slams (`dq>=4`), `max_dq=15.31 rad/s`, `6.76 J`, `462.2 N·m` (`5.97x` stall).
- **65-Scenario Suite (`eval/u13a_dagger/eval_65_results.json`):** `24/65` pass (`Core-37`: `7/37` pass, `3` falls, `7` SC; `B1–B9`: `17/28` pass, `3` falls, `1` SC; **`0/65` dwell failures**).
- **86-Scenario `official_bench --realistic` (`eval/u13a_dagger/official_bench_realistic_REPORT.md`):** `41/86` full pass | `60/86` hard safety | `17` falls | `5` SC (`B1_latency 2/2`, `B4_slopes 4/5`, `B5_estop 1/1`, `B9_uneven 1/1`, `B6_yaw 3/6`, `MC_medium 28/60 (41/60 safe)`).
- **Stage 2 PPO Notes (`U13A_u30` / `U13A_u60` & `U13B_u40` / `U13B_u80`):** `U13A_u30` reduced calf slams `95 -> 38` but regressed smoke to `1/7` fall and `5/7` dwell>100ms; `U13A_u60` had `0/7` falls but `3/7` SC (`push_5 sc=1`), `3/7` dwell>100ms, `71` slams, and slower `dash100` (`5.50 m/s`); `U13B_u40` hit `0/7` fell/SC/dwell (`5` slams) but dropped back to `2.56–2.82 m/s`, while `U13B_u80` regressed to `2/7` falls (`111` slams). `U13A_DAGGER` was therefore retained as the Stage 3.1 push.

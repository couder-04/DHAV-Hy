# Model card — Pulsar Stage 3.1 (`U13A_DAGGER`, `FastStatelessMLP`)

Full 65-scenario, 86-scenario `official_bench --realistic`, and 7-case `dyno_p50` smoke proxy + calf impact-shock audit files are recorded in [eval/u13a_dagger/](../eval/u13a_dagger/) and [REPORTS.md](../REPORTS.md). Previous Stage 2.2 champion `U4B_u360` is preserved in [`backup_U4B_u360/`](../backup_U4B_u360/), and Stage 2 sprint champion `R4A_v2_u120` is preserved in [`backup_R4A_v2_u120/`](../backup_R4A_v2_u120/).

A single blind stateless neural network driving the 16-joint wheeled quadruped (`DHAV-Hy`) at **50 Hz**. One TorchScript file (`final.pt`), **360 observations in** (`6` frames × `60`, `term_major_oldest_first`), **16 joint commands out**.

Inside `final.pt` is `FastStatelessMLP`:
- `Linear(360 -> 768 -> 512 -> 256 -> 16)` using `ELU()` activations only
- Stateless (`reset()` is a no-op; zero GRU hidden-state drift from long standstills)
- **Total:** `806,416` parameters (`<= 1,000,000` limit), `752` buffers, **zero** `conv1d`, **zero** `LayerNorm`/`GELU`, **zero** `.item()`, **zero** multi-network switching/router.

## Submission Files & SHA-256

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `submission/final.pt` | `3,241,653` | `078e7199de595ef7001c0d8988752eb815a7baa6feb232541b4dbd827a748dca` |
| `submission/final_weights.pt` | `3,233,495` | `252a098321b15841d48d9b93ab059ba8fbf1533029b134b27da75c4490876ebf` |
| `submission/deploy.yaml` | `4,519` | `80b5eff50d4c1e5d44fd415a97c3b3f69293c66c652af64bdec8ec79aeb45a48` |

## Static, `inference_mode`, & Latency Verification (Local 1-Thread x86 CPU, `taskset -c 2`)

- `has_conv1d = False`
- `reset_vs_fresh = 0.000e+00` (`no_grad` AND `torch.inference_mode()` both `0.0`)
- `with torch.inference_mode(): m.reset(); m(obs_1x360); m.reset(); m(obs_360); m.reset()` — **PASS** (`1d_diff = 0.0`, all finite)
- **Latency (1,000 calls, `OMP_NUM_THREADS=1`, core-pinned):** **`0.7095 ms` median / `1.8940 ms` p95 / `4.7355 ms` p99** local.

## Deploy Contract (`submission/deploy.yaml`)

- Control rate: **50 Hz** (`policy_dt = 0.02 s`), `sim_dt = 0.001 s`
- Physical velocity commands (`scale = 1.0`): `lin_vel_x: [-2.0, 11.0]` m/s (`vx_max = 11.0`), `lin_vel_y: [-1.5, 1.5]` m/s, `ang_vel_z: [-2.0, 2.0]` rad/s
- Official PD gains: `kp = 40.0`, leg `kd = 1.0`, wheel `kd = 0.5`; wheel clip `[-35.0, 35.0]` rad/s; `dyno_p50` DC curves

## Benchmark & Hardware-Safety Summary

- **7-Case `dyno_p50` Smoke Proxy (`25 ms` delay, `eval/u13a_dagger/smoke_25ms.log`):**
  - **Speed (no `2.25 m/s` mid-band dead-zone):** `std_hold_5 = 4.98 m/s`, `std_rough_6 = 4.91 m/s`, `std_push_5 = 4.88 m/s`, `std_regear_7 = 4.75 m/s`, `std_hold_7 = 4.75 m/s`, `std_dash100 = 6.31 m/s` (`x=62.8 m`), `std_dash100_steer = 6.12 m/s` (`x=56.8 m`).
  - **Safety:** **`0/7` falls**, **`0/7` `knee < 0.12 m`** (`min = 0.141 m`), `1/7` `dwell > 100 ms` (`180 ms` on `dash100_steer`, all others `<= 100 ms`).
- **65-Scenario Suite (`eval/u13a_dagger/eval_65_results.json`):** `24/65` pass (`Core-37`: `7/37` pass, `3` falls, `7` SC; `B1–B9`: `17/28` pass, `3` falls, `1` SC; **`0/65` torque-dwell failures**).
- **86-Scenario `official_bench --realistic` (`eval/u13a_dagger/official_bench_realistic_REPORT.md`):** `41/86` full gate pass | `60/86` hard safety | `17` falls | `5` SC (`B1_latency 2/2`, `B4_slopes 4/5`, `B5_estop 1/1`, `B9_uneven 1/1`, `B6_yaw 3/6`, `MC_medium 28/60 (41/60 safe)`).
- **Honest Remaining Gaps (active fine-tuning targets):**
  - High-speed smoke self-contact on `2/7` runs (`std_dash100` `sc=5`, `std_dash100_steer` `sc=1`) and `95` hard outward calf-stop slams (`15.31 rad/s`, `6.76 J`, `462.2 N·m` est. 3 ms shock) inherited from `primary_KXB`.
  - Lateral 250 N hip pushes (`B2_pushes 1/4`) and `10/60` `MC_medium` falls.
  - Prior conservative zero-slam build `U11A_DAGGER` (`80/86` safe, `0` slams, `3.98 / 2.05 m/s`) is preserved in git history (`90222b0`).

# Sim-to-Real Assumptions, Imperfection Model, and Audit

This document states **every physical, sensor, actuator, and control assumption** made to bridge simulation to real hardware for the 16-DoF wheeled-legged quadruped (`submission/final.pt`), separates **verified measurements** from **hardware-class estimates**, and documents the train-vs-test parity bugs found and fixed during development.

---

## 1. Core Design Philosophy

A policy trained in ideal zero-delay simulation fails immediately on physical hardware: our benchmark showed that an ideal-sim 9.3 m/s bounding policy falls under action delay alone, IMU bias/tilt alone, or per-joint motor gain spread alone. Rather than relying solely on blind domain randomization (which either destabilizes high-speed gaits or degrades tracking), we combine three layers:

1. **In-file online system identification & compensation** (zero external dependencies, inside `final.pt`):
   - Standstill MEMS gyro-bias estimation and IMU mounting-tilt alignment (`YawKit2` v3).
   - Standstill proprioceptive payload detection via calf PD tracking error (`PayloadCap` / `GearSwitchLoad`).
   - Exact left-right mirror averaging (`MirrorAvg`) to eliminate learned asymmetric policy bias.
   - Proprioceptive roughness gating (`GearRough` + `Guard2`) so high-speed gaits never run on rough terrain.
2. **Bench-matched domain randomization with clean anchor environments** (`train_sf.py`):
   - Action delay (legs **and** wheels), observation delay, per-step jitter, frame dropout, sensor noise/quantization, MEMS gyro random walk, motor strength/kp/kd spread, battery voltage sag, joint damping/friction, ground friction/rolling resistance, base mass/COM shift, and carried payload (5–12 kg).
   - 20% clean anchor environments preserve crisp gait quality while 80% perturbed environments build robustness via a performance-gated curriculum (`0.7 -> 0.85 -> 1.0`).
3. **Conservative actuator modeling (P50 torque-speed curve)**:
   - All training and evaluation use the conservative P50 torque-speed envelope for leg actuators (strictly harder than optimistic peak-torque curves; older policies stable on the optimistic curve roll > 50° and fall on rough terrain under P50).

---

## 2. Sim-to-Real Perturbation Model (`s2r.py`)

Every evaluation episode independently samples a hardware realization from one of four profiles (`off`, `realistic`, `nominal`, `hard`) at the policy I/O boundary and inside MuJoCo physics (0.5 ms integration step):

| Category | Parameter | `off` (Ideal) | `realistic` (Hardware-class est.*) | `nominal` (Main stress bench) | `hard` (Extreme stress) |
|---|---|---|---|---|---|
| **Policy I/O** | Action delay (all 16 joints) | 0 ms | `2.0 – 10.0 ms` | `0.0 – 20.0 ms` | `0.0 – 30.0 ms` |
| | Action delay per-step jitter | 0 ms | `±1.0 ms` | `±2.0 ms` | `±4.0 ms` |
| | Observation delay | 0 ms | `1.0 – 6.0 ms` | `0.0 – 10.0 ms` | `0.0 – 20.0 ms` |
| | Observation frame dropout | 0% | `0.3%` / step | `1.0%` / step | `3.0%` / step |
| **IMU** | Gyro white noise (std) | 0 | `0.005 rad/s` | `0.010 rad/s` | `0.020 rad/s` |
| | Gyro constant bias (per axis) | 0 | `±0.006 rad/s` | `±0.020 rad/s` | `±0.040 rad/s` |
| | Gyro random walk (per √step) | 0 | `2e-5 rad/s` | `2e-5 rad/s` | `1e-3 rad/s` |
| | Mounting tilt misalignment | 0° | `±1.0°` | `±2.0°` | `±4.0°` |
| **Encoders** | Joint position noise (std) | 0 | `0.0005 rad` | `0.001 rad` | `0.003 rad` |
| | Joint position quantization | 0 | `0.0002 rad` | `0.0005 rad` | `0.001 rad` |
| | Joint velocity noise (std) | 0 | `0.04 rad/s` | `0.05 rad/s` | `0.15 rad/s` |
| **Actuators** | Per-joint motor strength scale | 1.0 | `0.97 – 1.03` (× global `0.92–1.04`) | `0.85 – 1.05` (per joint) | `0.80 – 1.05` |
| | Per-joint `kp` scale error | 1.0 | `0.97 – 1.03` | `0.90 – 1.10` | `0.85 – 1.15` |
| | Per-joint `kd` scale error | 1.0 | `0.95 – 1.05` | `0.90 – 1.10` | `0.85 – 1.15` |
| | Battery sag (linear over 60 s) | 0% | `0 – 8%` | `0 – 10%` | `0 – 15%` |
| **Physics** | Extra leg joint damping | 0 | `0 – 0.03 N·m·s/rad` | `0 – 0.30 N·m·s/rad` | `0 – 0.60 N·m·s/rad` |
| | Extra leg joint dry friction | 0 | `0 – 0.20 N·m` | `0 – 0.30 N·m` | `0 – 0.60 N·m` |
| | Extra wheel damping | 0 | `0 – 0.01 N·m·s/rad` | `0 – 0.05 N·m·s/rad` | `0 – 0.10 N·m·s/rad` |
| | Extra wheel friction | 0 | `0 – 0.06 N·m` | `0 – 0.10 N·m` | `0 – 0.20 N·m` |
| | Ground/wheel sliding friction scale | 1.0 | `0.85 – 1.10` | `0.85 – 1.10` | `0.70 – 1.10` |
| | Rolling resistance scale (base 0.01) | 1.0 | `0.6 – 1.4` | `0.5 – 1.5` | `0.5 – 2.5` |
| | Base mass error (excl. payload) | 0 kg | `±1.0 kg` | `±1.5 kg` | `±2.5 kg` |
| | Base COM offset (per axis) | 0 cm | `±1.5 cm` | `±2.0 cm` | `±3.0 cm` |

*\*Honesty note: `realistic` is a hardware-class literature estimate (CAN/EtherCAT bus latencies, digital motor-driver PD loop consistency, calibrated MEMS gyro) and is **unverified against physical robot logs**. All primary promotion gates were measured against the harsher `nominal` profile.*

---

## 3. Operational Assumptions Required on Real Hardware

1. **Initial standstill window (`>= 2.0–3.0 s` on level ground)**:
   - `YawKit2` v3 assumes the robot starts stationary on approximately level ground (`|cmd| < 0.02`, max wheel velocity `< 0.35 rad/s`) so that:
     - True angular velocity is `0`, allowing exact estimation of the 3-axis gyro bias `b_g`.
     - True projected gravity is `(0, 0, -1)`, allowing computation of the axis-angle alignment rotation `R_cal` (clamped to `<= 5°`) that removes IMU mounting tilt misalignment.
   - `PayloadCap` uses the same standstill window (`>= 1.5 s`, `|cmd| < 0.05`, max wheel velocity `< 1.0 rad/s`) to average the calf PD tracking error `e = mean(0.25 * a_calf - q_rel_calf)` and latch the `heavy` flag before launch.
   - **Failure mode if violated**: Launching immediately (< 1.5 s) without standing still skips IMU calibration (leaving raw gyro bias / tilt uncompensated) and leaves `heavy = 0` even with a 10 kg payload.
2. **Stair approach speed (`<= 2.0 m/s`)**:
   - The policy is **purely proprioceptive (blind)** — no LiDAR, depth camera, or heightmap.
   - Approaching stairs at `<= 2.0 m/s` routes smoothly through the stair specialist (`exp_s8_3698`), which climbs 100+ m of stairs cleanly. Hitting a vertical step at `> 2.4 m/s` before proprioceptive detection triggers can cause a frontal tip.
3. **Calf PD gain consistency for payload detection**:
   - `PayloadCap` (`thr = 0.210 rad`) assumes leg `kp = 40 N·m/rad` and calf action scale `0.25` (so `e = tau_calf / 40`).
   - Across `nominal` seeds `0–8` (including `±1.5 kg` base mass error, `±10%` `kp` spread, and `0.85–1.05` motor strength), measured standstill `e` was **`0.1375–0.1774` empty** vs **`0.2426–0.2970` with 10 kg** — a clean `0.065 rad` gap with `thr = 0.210` dead center (`0/9` empty false positives, `9/9` 10 kg detections).
   - If the hardware uses a different `kp` or carries a significantly different base mass, `thr` must be re-calibrated.
4. **Shared command bus latency for legs and wheels**:
   - Real actuators share the fieldbus, so wheel velocity commands experience the same transport delay as leg position targets. Early training scripts only delayed leg actuators; we fixed this (`SF_WHEEL_DELAY=1`) for `R7` and `sf_L22`/`sf_L23`.
5. **Observation schema & scaling**:
   - Assumes exact 6-frame term-major oldest-first layout (`360` dims) at `50 Hz` (`policy_dt = 0.02 s`), with `base_ang_vel * 0.25`, `joint_vel_rel * 0.05`, and leg action scale `0.25` / wheel scale `5.0`.

---

## 4. Measured Sim-to-Real Sensitivity & Train/Test Parity Fixes

### Single-Factor Ablation (Full Stick, `nominal` Seed 0)
Switching off one randomized parameter group at a time on our composite policy revealed what actually costs speed under `nominal`:

| Perturbation Removed | Peak Forward Speed (`s0`) | Effect |
|---|---|---|
| Full `nominal` baseline | `6.82 m/s` | — |
| **Action + observation delays OFF** | **`8.64 m/s`** | **+1.82 m/s (dominant bottleneck)** |
| **Per-joint `kp`/`kd` spread OFF** | **`8.25 m/s`** | **+1.43 m/s (dominant yaw/drift driver)** |
| Motor strength + battery sag OFF | `6.87 m/s` | +0.05 m/s (minor) |
| Extra joint friction OFF | `6.68 m/s` | -0.14 m/s (within noise) |
| Extra joint damping OFF | `6.46 m/s` | -0.36 m/s (within noise) |

### Train-vs-Test Mismatches Found and Fixed
1. **Wheel command delay mismatch**: Training previously delayed only leg actuators while the bench delayed all 16 joints. Fixed via `SF_WHEEL_DELAY=1`.
2. **Gyro random walk 25x mismatch**: Training used `5e-4 rad/s/√step` (unrealistic ~1000x MEMS drift); matched to `2e-5 rad/s/√step` (`SF_GYRO_WALK=2e-5`) in both bench and trainer.
3. **Payload detector false positives**: `thr = 0.165` (calibrated on seed 0 alone) false-triggered on `3/9` empty nominal seeds (`s4, s5, s7`), silently capping unloaded robots to 7 m/s. Fixed to `thr = 0.210` (`0/9` false positives, `9/9` 10 kg true positives).
4. **Inner load-switch action-history bug**: Nesting `LoadSwitch` inside `GearSwitch` caused it to read the inactive mid net's action history instead of the applied roll-gear action, shifting `e` by `+0.07 rad` (`8/9` empty false positives). Fixed by `GearSwitchLoad`, which reads the real applied `obs[326:342]` prior to history substitution.
5. **Push recovery arming during high-speed braking**: Checking only `|vx_cmd| < vx_max` allowed push-stepping to arm immediately when releasing the stick from 8.8 m/s (`vx_cmd -> 0`), causing a braking fall on `s3`. Fixed with a 3.5 s post-high-speed cooldown (`t_cool`) in `PushStep2`.
6. **Deformable terrain** (separate soft-terrain world, not included in this folder): validated with a classical pressure-sinkage normal model and an exponential shear-displacement traction model on a spatial rut grid (soft turf, wet grass, dry sand, mud, mixed). Static sinkage matches the analytic pressure-sinkage value within 1–9%.

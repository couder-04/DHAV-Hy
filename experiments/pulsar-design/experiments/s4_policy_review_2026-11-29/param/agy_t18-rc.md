## 1. Experiments, Hypotheses, and Exact Arm Differences

### Experiments Run
- **FACT:** One experiment family (`t18-rc`, Round-C) ran across three training batches (`t18-rc-b1` in `pulsar_5025` for seed 0, `t18-rc-b2` in `pulsar_5026` for seed 1, `t18-rc-b3` in `pulsar_5027` for seed 2). One earlier job (`pulsar_5022`) failed before training because `train_card.yaml` was missing.
- **FACT:** Two 23-scenario evaluation jobs (`eval_v122`) are included: `pulsar_5028` (`C_full` seeds 0–2) and `pulsar_5029` (`C_nostairs` seeds 0–2). No evaluation log is provided for `C_field`.
- **FACT:** All three arms are warm-started PPO fine-tunes from a single checkpoint (`warm.pt`) combining A1 speed/CPG lifts, A2b quadratic smoothness scaling (`DARK_SMOOTH_P="2"`), A3 `MergedDrift` (`DARK_MERGED_DRIFT="1"`), `lin_vel_x` up to `8.0 m/s`, and a closed-loop CPG launch fix (`DARK_LAUNCH_FIX="1"`).

### Hypothesis
- **FACT:** `t18-rc/train_card.yaml` states the test compares three terrain mixes: stairs+drops (`C_full`) vs drops-only (`C_nostairs`) vs field-only (`C_field`).
- **GUESS:** The team hypothesized that removing stairs (`C_nostairs`) or removing both stairs and drops (`C_field`) would buy higher flat-field dash speed and tracking accuracy at the cost of stair/drop robustness.

### Exact Differences Between Arms
- **FACT:** All 66 keys in `t18-rc/arms/C_field.json` are identical across all three arms. Only 7 env vars differ (`arms/*.json`), producing 4 config changes in `env.yaml`:

| Parameter | `C_full` | `C_nostairs` | `C_field` |
|---|---|---|---|
| `DARK_TERRAINS` / `sub_terrains` | flat 0.25, grass 0.20, bumps5 0.10, bumps10 0.10, obstacles10 0.10, `stairs_up` 0.08, `stairs_steep` 0.07, `drop` 0.10 | flat 0.30, grass 0.25, bumps5 0.15, bumps10 0.10, obstacles10 0.10, `drop` 0.10 (no stairs) | flat 0.25, grass 0.30, bumps5 0.15, bumps10 0.10, obstacles10 0.20 (no stairs, no drop) |
| `DARK_DROP_MIN` / `DARK_DROP_MAX` | `0.05` / `0.30` | `0.05` / `0.30` | omitted |
| `DARK_CLIMB_TERRAINS` → `climb_terrains` | `stairs_up, stairs_steep, drop` | `drop` | `[]` |
| `DARK_CLIMB_CAP` → `climb_vx_cap` | `2.2` | `2.2` | `1.2` (default, unused) |
| `DARK_FLATOR` → `flat_orientation.weight` | `0.5` → **`-0.75`** | omitted → **`-1.5`** | omitted → **`-1.5`** |
| `DARK_STUMBLE` → `wheel_stumble.weight` | `1.0` → **`-1.0`** | omitted (term absent) | omitted (term absent) |

- **FACT:** `C_full` is not a pure terrain ablation. It changes two reward terms (`flat_orientation` and `wheel_stumble`) at the same time as adding stairs.

---

## 2. Training Setup

### Algorithm, Schedule, and Simulator
- **FACT:** Stock PPO (`rsl-rl-lib 5.4.0`) in `mjlab 1.5.3` / `mujoco 3.10.0` / `mujoco-warp 3.10.0.3` / `torch 2.14.1+cu126`, run on 2× NVIDIA A100 80GB PCIe GPUs per job.
- **FACT:** Warm-started from `warm.pt` (`DARK_WARM_ACTOR_ONLY="0"`, `DARK_CRITIC_WARMUP="30"`). Ran `500` iterations (`plan.json` and `train.log`), `4096` envs per run, `24` steps per env, `gamma = 0.995`, episode length `30.0 s`.
- **FACT:** Losses (`train_card.yaml`): PPO surrogate `1.0`, value `1.0`, entropy `0.01`. (`symmetry True` is reported by `rsl-rl-lib`, but mirror loss arm `M1` is not in `t18-rc`.)
- **FACT:** Physics runs at `200 Hz` (`sim_dt = 0.005 s`), `decimation = 4`, policy at `50 Hz` (`policy_dt = 0.02 s`). MuJoCo uses `implicitfast`, `newton` solver (`10` iters, `20` ls_iters), `elliptic` cone, `impratio = 10`, `njmax = 300`.

### Network and Action Space
- **FACT:** Asymmetric MLP actor-critic (`train_card.yaml`). Exact layer widths and activations are not in the provided files.
- **FACT:** Actions are 16-DoF residuals on a speed-scheduled CPG joint reference (`DARK_LAUNCH_BASE="gait"`, `use_default_offset: true`, `raw_action_clip: 100.0`):
  - **12 leg positions** (`Pos_FL/FR/RL/RR`): scales `0.125` (hip), `0.25` (thigh/calf); `clip: null`; PD `stiffness=40.0`, `damping=1.0`; effort limits `40.0 Nm` (hip/thigh), `80.0 Nm` (calf); velocity limits `19.0315 rad/s` (hip/thigh), `9.51575 rad/s` (calf).
  - **4 wheel velocities** (`Vel_FL/FR/RL/RR`): scale `5.0`, `clip: [-45.0, 45.0]`; `stiffness=0.0`, `damping=0.5`; effort limit `14.0 Nm`; velocity limit `45.0 rad/s`.

### Observations and History
- **FACT:** **Actor** (`enable_corruption: true`, `env.yaml` `history_length: 6`; `deploy.yaml` `num_one_step_obs: 70`, `history_size: 6`, `history_length: 5`, `term_major_oldest_first`, `history_backfill_first_frame: true` → 420 input dims):
  1. `command` (`twist`: `vx [-0.5, 8.0]`, `vy [-0.5, 0.5]`, `wz [-0.5, 0.5]`), no noise.
  2. `base_ang_vel` (`robot/imu_ang_vel`), `scale: 0.25`, gyro noise (`sigma=0.015`, `bias=0.01`, `walk=0.0003`, `walk_max=0.02`).
  3. `projected_gravity`, uniform noise `[-0.05, 0.05]`.
  4. `joint_pos` (`joint_pos_rel_without_wheel`, `biased: true`, 12 legs), uniform noise `[-0.01, 0.01]`.
  5. `joint_vel` (`joint_vel_rel`, 16 joints), `scale: 0.05`, uniform noise `[-0.5, 0.5]`.
  6. `actions` (`last_action`, 16 dims), no noise.
  7. `pose_commands` (`base_pose`: nominal height `0.44049`, height/pitch/roll ranges `[0.0, 0.0]`), no noise.
  8. `gait` (`generated_commands`, `command_name: gait`), no noise, `clip: null`.
- **FACT:** **Critic** (`enable_corruption: false`, `history_length: null`, unbiased `joint_pos`, no noise): has all 8 actor terms plus 7 privileged terms:
  - `base_lin_vel` (`scale: 2.0`), `height_scan` (`1.6 × 1.0 m`, `0.1 m` res, yaw-aligned), `foot_air_time`, `foot_contact`, `foot_contact_forces`, `foot_terrain_history` (`0.2 × 0.2 m` patches at 4 axles, `history_len=4`, `stride=2`), and `lane_state` (`DARK_CRITIC_LANE="1"`).

### Reward Terms and Weights
- **FACT:** `t18-rc/env.yaml` is truncated mid-way through `action_rate`. All visible reward terms from `env.yaml` and its diffs are below:

| Reward Term | Function | Key Params | Weight (`C_full`) | Weight (`C_nostairs` / `C_field`) |
|---|---|---|---|---|
| `track_lin_vel_x` | `track_lin_vel_x_percmd_exp` | `k=0.15, std_min=0.1, std_max=2.24` | `1.0` | `1.0` |
| `track_lin_vel_x_lin` | `track_lin_vel_x_lin` | `scale=8.0` | `0.5` | `0.5` |
| `track_lin_vel_y_lin` | `track_lin_vel_y_lin` | `scale=2.5` | `0.3` | `0.3` |
| `track_lin_vel_y` | `track_lin_vel_y_percmd_exp` | `k=1.0, std_min=0.1, std_max=0.5` | `1.0` | `1.0` |
| `track_avg_lin_vel_xy` | `track_avg_lin_vel_xy_percmd_exp` | `k=0.15, std_min=0.1, std_max=1.512, window_s=1.0` | `0.5` | `0.5` |
| `track_ang_vel_z` | `track_heading_rate_percmd_exp` | `k=0.4, std_min=0.1, std_max=0.25` | `1.0` | `1.0` |
| `lin_vel_z` | `lin_vel_z_l2` | — | `-0.5` | `-0.5` |
| `ang_vel_xy` | `ang_vel_xy_l2` | — | `-0.02` | `-0.02` |
| `flat_orientation` | `orientation_command_terrain_relative` | `sensor_names=[]`, `max_slope_deg=40.0` | `-0.75` | `-1.5` |
| `base_height` | `base_height_command` | `height_sensor_name=null` | `-2.0` | `-2.0` |
| `joint_torques` | `joint_torques_l2` | legs only (`hip/thigh/calf`) | `-2.0e-05` | `-2.0e-05` |
| `action_rate` | `action_rate_l2_term` | `Pos_FL/FR/RL/RR`, `v0=2.5, p=2.0, min=0.2` | *(truncated)* | *(truncated)* |
| `wheel_stumble` | `climb.wheel_stumble` | `wheels_ground_contact` | `-1.0` | *(absent)* |

- **FACT (from `arms/*.json`, truncated from `env.yaml`):** Additional reward/penalty env vars shared by all arms include `DARK_TERM_W="-750"`, `DARK_L_STRIKE="50.0"`, `DARK_L_STAND="2.0"`, `DARK_L_TRACK="1.0"`, `DARK_TRACK_W2="1.0"`, `DARK_GAIT_W="0.8"`, `DARK_X_LANE="0.25"`, `DARK_ATCAP="0.2"`, `DARK_L_HIP="-0.3"`, `DARK_L_BARRIER="-0.5"`, `DARK_L_YAW="-0.5"`, `DARK_L_OVER="-1.0"`, and zeroed terms `DARK_WHEEL_LAW="0.0"`, `DARK_L_ARM="0.0"`, `DARK_ZDROP="0.0"`, `DARK_YAW_I="0.0"`, `DARK_YAW_K="0.0"`.

### Domain Randomisation and Terrain / Curriculum
- **FACT — Domain Randomisation (`env.yaml`):**
  - `reset_base`: `x, y ∈ [-0.5, 0.5]`, `z ∈ [0.01, 0.05]`, `yaw ∈ [-3.14, 3.14]`, `velocity_range: {}`.
  - `reset_robot_joints`: `position_range: [0.0, 0.0]`, `velocity_range: [0.0, 0.0]` (no randomization).
  - `push_robot` (every `2.5–5.0 s`, `push_by_setting_velocity`): `vx, vy ∈ [-0.6, 0.6] m/s`, `vz ∈ [-0.4, 0.4] m/s`, `roll, pitch ∈ [-0.52, 0.52] rad/s`, `yaw ∈ [-1.0, 1.0] rad/s`.
  - `foot_friction` (startup, `abs`, `shared_random: true`, 4 wheels): sliding `[0.3, 1.2]`, torsional `[0.005, 0.04]`, rolling `[0.002, 0.02]`.
  - `encoder_bias` (startup): `[-0.015, 0.015] rad`.
  - `base_inertia` (interval `4.0–6.0 s`, `is_global_time: true`, on `base`): `alpha_range [-0.0735, 0.4309]`, `t1, t2 ∈ [-0.07, 0.07]`, `t3 ∈ [-0.03, 0.14]`, `zero_frac: 0.5`, `fixed_zero: true`.
  - Actuator lag: hip/thigh/calf `delay_min_lag=1`, `delay_max_lag=4`; wheels `0..0`. Observation delay: `0..0`.
  - No `kp`, `kt`, voltage, or slope DR exists in `env.yaml`.
- **FACT — Terrain & Curriculum (`env.yaml`):**
  - `20 × 10` grid of `24 × 24 m` tiles, `border_width=50.0 m`, `curriculum: true`, `difficulty_range: [0.0, 1.0]`, `max_init_terrain_level: 0`.
  - Sub-terrains: `flat`, `grass` (`0.005–0.015 m` noise, `scale_with_difficulty: false`), `bumps5` (`0.005–0.05 m`, `scale_with_difficulty: false`), `bumps10` (`0.005–0.10 m`, `scale_with_difficulty: false`), `obstacles10` (`12` fixed obstacles, width `0.3–1.0 m`, height `0.05–0.10 m`), `stairs_up` (rise `0.03–0.12 m`, tread `0.6 m`), `stairs_steep` (rise `0.04–0.11 m`, tread `0.2 m`), `drop` (`0.05–0.30 m`). No slope terrain.
  - Forward speed command range is `[-0.5, 8.0] m/s` from iteration 0 (`DARK_XMIN="8.0"`, `DARK_XMAX="8.0"`), capped to `2.2 m/s` on `climb_terrains`.

---

## 3. Results per Arm and Seed

### Summary Table (FACT, from `pulsar_5028` and `pulsar_5029`)

| Arm & Seed | Gate | Score | Falls | Robust | Top Speed (m/s) | MRS | Dash `go_speed` | Dash 100 m Time | Dash `vx` (m/s) | `dash_standing` Score | `dash_standing_payload` Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_full_s0` | False | 51.005 | 8 | 0.6314 | 5.0972 | 0.25 | 0.25 | None | 0.2368 | 3.1 | 3.2 |
| `C_full_s1` | False | 49.320 | 12 | 0.0000 | 5.2782 | 0.25 | 0.25 | None | 0.2429 | 1.0 | 2.4 |
| `C_full_s2` | False | 52.957 | 7 | 1.9399 | 5.6531 | 0.00 | 8.00 | **17.427 s** | 5.9523 | **69.9** | 3.6 |
| `C_nostairs_s0` | False | 52.246 | 8 | 1.4528 | 5.1612 | 0.25 | 0.25 | None | 0.2769 | 5.1 | 5.0 |
| `C_nostairs_s1` | False | 50.289 | 16 | 0.0000 | 4.3422 | 0.25 | 0.25 | None | 0.2723 | 3.4 | 3.3 |
| `C_nostairs_s2` | False | 49.977 | 11 | 0.0000 | 4.8875 | 0.50 | 0.50 | None | 0.4669 | 0.1 | 1.4 |
| `C_field` (s0–s2) | — | — | — | — | — | — | — | *(no eval log)* | — | — | — |

- **FACT (`C_full_s2` dash details):** `crossed_all=True`, `time_100m_s=17.427`, `heading_drift_deg=1.16`, `lateral_drift_m=1.426`, `cot=0.6486`, `rmse_vx=2.138`. On `dash_standing_payload`, `C_full_s2` did not fall (`fell=False`), ran `vx=5.6346 m/s`, reached `progress=0.9574`, yet scored only `3.6`.

### Scenarios That Fail (FACT)
- **`stress_push`:** Fell on **6/6** runs (scores `32.2–50.5`, progress `0.70–0.98`).
- **`stress_drop`:** Fell on **6/6** runs (scores `48.2–53.5`, progress `0.84–0.94`).
- **`terrain_sweep_stairs`:** Fell on **5/6** runs (all except `C_full_s2`, which still scored `32.9`, progress `0.8553`).
- **`stress_stairs`:** Fell on **4/6** runs (`C_full_s0`, all 3 `C_nostairs`). `C_full_s1/s2` did not fall but stalled at progress `0.5759` / `0.6504` (scores `18.5` / `23.3`).
- **`stress_slope`:** Fell on **4/6** runs (`C_full_s0/s1`, `C_nostairs_s1/s2`).
- **`stress_cmd_delay`:** Fell on **1/6** runs (`C_full_s0`, score `49.5`).
- **`terrain_sweep_uneven`:** Fell on **1/6** runs (`C_full_s2`, score `49.8`).
- **Non-fall collapses:** `dash_standing` failed to finish on **5/6** runs (`score 0.1–5.1`); `dash_standing_payload` failed on **6/6** runs (`score 1.4–5.0`); `turn_at_speed` scored `14.4–29.5` on **6/6** runs.

### Seed Spread (FACT)
- **`C_full`:** score `49.320–52.957` (spread `3.64`), falls `7–12`, top speed `5.0972–5.6531 m/s` (spread `0.56 m/s`), `robust 0.0–1.9399`, `dash_standing` score `1.0–69.9`.
- **`C_nostairs`:** score `49.977–52.246` (spread `2.27`), falls `8–16` (2× spread), top speed `4.3422–5.1612 m/s` (spread `0.82 m/s`), `robust 0.0–1.4528`, `mrs 0.25–0.5`.
- Seed variance is large for a 500-iteration fine-tune from the same `warm.pt`.

---

## 4. What Worked and What Did Not

### What Worked (FACT + Evidence)
- **Moderate-speed (~2 m/s) robustness to payload, CoM, friction, rolling resistance, obstacles, actuator gain/voltage, and obs delay:** Zero falls (**0/6**) across `composite_60s` (`64.5–71.3`), `stress_payload_mass` (`66.0–72.8`), `stress_payload_com` (`65.3–73.8`), `stress_voltage` (`63.9–70.6`), `stress_kt` (`64.6–68.7`), `stress_kp` (`63.7–69.8`), `stress_obs_delay` (`59.3–66.0`), `stress_friction` (`64.4–69.1`), `stress_rolling` (`64.5–68.8`), and `stress_obstacle` (`50.2–55.6`).
- **Straight-line 100 m dash mechanics when commanded fast (`C_full_s2`):** Completed 100 m from standing in `17.427 s` (`vx=5.9523 m/s`) with `1.16°` heading drift, `1.426 m` lateral drift, and zero falls.
- **`C_full` beat `C_nostairs` on stairs, top speed, and fall count:**
  - `terrain_sweep_stairs`: `C_full` `28.3–32.9` (2/3 fell) vs `C_nostairs` `19.5–23.4` (3/3 fell).
  - `stress_stairs`: `C_full` `15.0–23.3` (1/3 fell) vs `C_nostairs` `10.0–16.5` (3/3 fell).
  - Top speed: `C_full` `5.10–5.65 m/s` vs `C_nostairs` `4.34–5.16 m/s`.
  - Total falls: `C_full` `7–12` (mean `9.0`) vs `C_nostairs` `8–16` (mean `11.7`).
  - **GUESS:** Part of `C_full`'s higher speed likely came from halving `flat_orientation` (`-0.75` vs `-1.5`), not just from stairs.
- **`C_nostairs` tracked moderate speeds more cleanly:** On `terrain_sweep_flat` (`rmse_vx 0.30–0.47` vs `C_full 0.42–0.64`) and ~2 m/s stress tests (`rmse_vx 0.17–0.25` vs `C_full 0.21–0.31`), `C_nostairs` had tighter velocity tracking and slightly higher stress scores (`66–74` vs `64–68`).

### What Did Not Work (FACT + Evidence)
- **Zero-fall gate failed on 6/6 runs (`7–16` falls each).** Nowhere near the zero-fall requirement.
- **Push recovery failed 6/6 (`stress_push`).** Velocity-setting pushes (`±0.6 m/s`) did not prepare the robot for the push stress test.
- **Drop survival failed 6/6 (`stress_drop`),** even though both `C_full` and `C_nostairs` trained on 10% `drop` terrain (`0.05–0.30 m`).
- **Slope stability failed 4/6 (`stress_slope`).** Neither arm trained on slopes, and orientation/height rewards were not terrain-relative.
- **Stairs still failed even with stair training:** `C_full` fell 2/3 on `terrain_sweep_stairs` and 1/3 on `stress_stairs`, with `stress_stairs` progress capped at `0.56–0.65`.
- **Standing dash collapsed on 5/6 runs and payload dash failed on 6/6 runs:**
  - **FACT:** Whenever `mrs` was `0.25` or `0.5`, `dash` ran at `go_speed_mps = mrs`, tracked `0.24–0.47 m/s` cleanly (`rmse_vx 0.018–0.052`), and timed out well short of 100 m (`progress 0.07–0.28`, `score 0.1–5.1`). Only `C_full_s2` (`mrs=0.0`) ran at `go_speed_mps=8.0`.
  - **GUESS:** Poor velocity tracking in earlier sweep tests collapsed `mrs` ("max reliable speed") to `0.0–0.5 m/s`, crippling dash execution on 5/6 runs while triggering an `8.0 m/s` fallback on `C_full_s2`.
- **`8.0 m/s` speed target was unreachable:** Top speed peaked at `4.34–5.65 m/s` (`5.95 m/s` dash average on `C_full_s2`, leaving `rmse_vx=2.138 m/s`).
- **`C_field` was never evaluated** in the logs provided, so the core 3-way hypothesis was not closed.

---

## 5. Reward Terms That Fight Each Other or Look Wrong

1. **`flat_orientation` (`sensor_names: []`, `-0.75` / `-1.5`) fights stairs, slopes, drops, and fast acceleration/braking:**
   - **FACT:** The function is `orientation_command_terrain_relative`, but `sensor_names` is empty `[]` and `pose_command` pitch/roll ranges are `[0.0, 0.0]`.
   - **GUESS:** It penalizes world tilt instead of terrain-relative tilt, fighting stair climbing, `stress_slope` (4/6 fell), and forward/backward pitch during hard acceleration or braking (`DARK_BRAKE_PITCH="1.0"`).
2. **`base_height` (`height_sensor_name: null`, `-2.0`) fights elevation change:**
   - **FACT:** `base_height_command` has `height_sensor_name: null` and `nominal_height: 0.44049`.
   - **GUESS:** It tracks absolute world Z rather than height above ground, penalizing the robot for climbing stairs, descending drops (`stress_drop` 6/6 fell), or climbing slopes.
3. **`lin_vel_z` (`-0.5`) fights stairs and drops:**
   - **FACT:** `lin_vel_z_l2` has weight `-0.5` everywhere.
   - **GUESS:** Any vertical climb or drop descent produces nonzero `vz` and gets penalized.
4. **Redundant `vx` tracking terms + very wide `std_max` + unreachable `8.0 m/s` command:**
   - **FACT:** Three terms reward `vx` (`track_lin_vel_x` with `std_max=2.24`, `track_lin_vel_x_lin` with `scale=8.0`, `track_avg_lin_vel_xy` with `std_max=1.512`).
   - **GUESS:** `std_max=2.24` weakens tracking precision at speed (consistent with `rmse_vx 0.29–0.68` in `top_speed_fine` and `mrs <= 0.5`), while `track_lin_vel_x_lin` rewards pushing speed regardless of tracking error or wheel saturation.
5. **Wheels excluded from smoothness and torque penalties:**
   - **FACT:** `joint_torques` only covers `hip/thigh/calf` (no wheels), `action_rate` only covers `Pos_FL/FR/RL/RR` (no `Vel_*`), and `DARK_WHEEL_LAW="0.0"`.
   - **GUESS:** Unpenalized wheel velocity commands allow chatter and slip, raising CoT (`1.06–1.47` on `C_nostairs_s2` dash) and hurting recovery on drops and command delay.
6. **Extreme sparse weights vs per-step tracking weights:**
   - **FACT:** `DARK_TERM_W="-750"` and `DARK_L_STRIKE="50.0"` vs per-step tracking weights of `0.3–1.0` with `gamma=0.995`.
   - **GUESS:** A `-750` death penalty equals ~200–350 steps of reward, which can drive timid behavior on obstacles/stairs and inflate critic variance (consistent with high seed spread).
7. **Lane-keeping / yaw penalties may fight `turn_at_speed`:**
   - **FACT:** `DARK_X_LANE="0.25"`, `DARK_L_BARRIER="-0.5"`, `DARK_L_YAW="-0.5"` coexist with `track_ang_vel_z` (`w=1.0`, `std_max=0.25`), and `turn_at_speed` scored only `14.4–29.5` across all 6 runs.
   - **GUESS:** If lane/yaw penalties remain active during nonzero `ang_vel_z` commands, they directly penalize turning.

---

## 6. Bugs and Config Mistakes

1. **Robot self-collisions appear physically disabled in simulation**
   - **File & key:** `t18-rc/env.yaml` → `scene.entities.robot.collisions[0].contype: 1`, `conaffinity: 0`, `disable_other_geoms: true` (on `geom_names_expr: [".*_collision"]`).
   - **FACT:** Every robot collision geom has `contype=1` and `conaffinity=0`, so `(1 & 0) | (1 & 0) = 0` between any two robot links.
   - **GUESS:** `scene.sensors[4]` (`self_collision`) never detects self-collisions during training, leaving the zero-self-collision requirement completely untrained.

2. **Terrain-relative orientation reward missing sensors**
   - **File & key:** `t18-rc/env.yaml` → `rewards.flat_orientation.params.sensor_names: []`.
   - **FACT:** Empty sensor tuple passed to `orientation_command_terrain_relative`.

3. **Base height reward missing terrain height sensor**
   - **File & key:** `t18-rc/env.yaml` → `rewards.base_height.params.height_sensor_name: null`.
   - **FACT:** World Z is used instead of terrain-relative height.

4. **Confounded arm design (`C_full` changes rewards + terrain)**
   - **File & key:** `t18-rc/arms/C_full.json` → `DARK_FLATOR: "0.5"`, `DARK_STUMBLE: "1.0"` (absent in `C_nostairs.json` and `C_field.json`); `t18-rc/diff env.yaml vs ...` (`flat_orientation.weight` `-0.75` vs `-1.5`, `wheel_stumble` `-1.0` vs absent).
   - **FACT:** Terrain effect cannot be separated from reward changes.

5. **Curriculum starts at level 0 on a short warm-start, and rough terrains ignore difficulty**
   - **File & key:** `t18-rc/env.yaml` → `scene.terrain.max_init_terrain_level: 0`; `scene.terrain.terrain_generator.sub_terrains.{grass,bumps5,bumps10}.scale_with_difficulty: false`.
   - **FACT:** All 4096 envs begin at difficulty `0.0` for a 500-iteration fine-tune.
   - **GUESS:** Policies spend too little time on full `0.30 m` drops and steep stairs, explaining 6/6 `stress_drop` falls.

6. **Zero wheel actuator lag, zero obs delay DR, and zero joint reset randomization**
   - **File & key:** `t18-rc/env.yaml` → `scene.entities.robot.articulation.actuators[2].delay_min_lag: 0`, `delay_max_lag: 0` (legs use `1..4`); `observations.actor.terms.*.delay_min_lag/max_lag: 0`; `events.reset_robot_joints.params.position_range: [0.0, 0.0]`, `velocity_range: [0.0, 0.0]`.
   - **FACT:** Wheels see zero command lag and joints always reset identically.

7. **Unreachable `8.0 m/s` command ceiling with no speed curriculum**
   - **File & key:** `t18-rc/arms/*.json` → `DARK_XMIN: "8.0"`, `DARK_XMAX: "8.0"`; `t18-rc/deploy.yaml` → `twist_command.lin_vel_x: [-0.5, 8.0]`; `t18-rc/env.yaml` → wheel `velocity_limit: 45.0`, `effort_limit: 14.0`.
   - **FACT:** Observed top speed is `4.34–5.65 m/s` (`5.95 m/s` dash mean).
   - **GUESS:** `45 rad/s` wheel velocity limit caps physical speed well below `8.0 m/s`, creating permanent `~2 m/s` tracking error at top command.

8. **No slope terrain in training**
   - **File & key:** `t18-rc/env.yaml` → `scene.terrain.terrain_generator.sub_terrains` (no slope/ramp entry).
   - **FACT:** `stress_slope` fails on 4/6 runs.

9. **Mid-episode global mass/CoM jumps**
   - **File & key:** `t18-rc/env.yaml` → `events.base_inertia.mode: interval`, `interval_range_s: [4.0, 6.0]`, `is_global_time: true`.
   - **FACT:** Base mass/CoM jumps every 4–6 s synchronously across all envs instead of being held per episode.
   - **GUESS:** A real 10 kg payload is constant for the whole dash; per-episode randomization (plus occasional mid-episode shifts if desired) better matches deployment.

10. **Constant `pose_commands` wasting 18 actor input dims**
    - **File & key:** `t18-rc/deploy.yaml` → `pose_command.{height_range,pitch_range,roll_range}: [0.0, 0.0]`; `t18-rc/env.yaml` → `observations.actor.terms.pose_commands`.
    - **FACT:** Ranges are all zero, yet 3 dims × 6 history frames are fed to the actor.

11. **Eval harness `mrs == 0.0` fallback distortion**
    - **File & key:** `pulsar_5028` (`C_full_s2`: `mrs=0.0`, `go_speed_mps=8.0`, `dash_standing score=69.9`) vs all other 5 runs (`mrs=0.25–0.5`, `go_speed_mps=0.25–0.5`, `dash_standing score=0.1–5.1`).
    - **FACT:** A lower `mrs` (`0.0`) received a `32×` higher dash speed command (`8.0` vs `0.25`) and scored `+65` points higher on `dash_standing`.

12. **Metadata, logging, and GPU-packing mistakes**
    - **File & key:** `t18-rc/train_card.yaml` → `iterations: 1500` contradicts `hyperparameters: 500 iterations` and `t18-rc/plan.json` → `iterations: 500`.
    - **File & key:** `t18-rc/train_card.yaml` → `losses` cites non-existent arms `M1`, `E1`, `E2`.
    - **File & key:** `pulsar_5022/train.log` → aborted due to missing `train_card.yaml`.
    - **File & key:** `t18-rc/plan.json` → `gpus` puts 2 runs on GPU 0 (`6.06–7.52 s/it`) and 1 run on GPU 1 (`2.37–4.13 s/it`), leaving GPU 1 idle and triggering `[pulsar]` warnings in `pulsar_5025`, `pulsar_5026`, `pulsar_5027`.
    - **File & key:** `t18-rc/deploy.yaml` → `history_size: 6`, `history_length: 5` vs `t18-rc/env.yaml` → `observations.actor.history_length: 6` (verify whether deploy expects `1 + 5 = 6` or an off-by-one bug).

---

## 7. Recommendations for the New Learned Policy (S4)

### Reuse
- **Asymmetric actor-critic with privileged critic** (`base_lin_vel`, `height_scan`, `foot_contact/forces/air_time`, `foot_terrain_history`, `lane_state`) and 6-frame proprioceptive actor history with gyro walk/bias and encoder-bias noise.
- **`MergedDrift` and lane-keeping (`DARK_MERGED_DRIFT=1`, `DARK_CRITIC_LANE=1`):** Kept 100 m dash drift to `1.16°` heading and `1.43 m` lateral at `~6 m/s` on `C_full_s2`.
- **CPG + residual action interface:** Proved capable of `17.427 s` standing-start 100 m dash (`vx=5.95 m/s`, `fell=False`).
- **Friction (`0.3–1.2`) and `base_inertia` mass/CoM DR:** Gave 0/6 falls on moderate-speed payload, CoM, friction, and rolling stress tests; keep and extend to cover full 10 kg payload + CoM shift during high-speed standing dash (sampled per episode).
- **Multi-terrain training (`C_full` style):** Keep stairs and drops (which did not hurt top speed vs `C_nostairs`) for the 25% hidden sim safety test, and add explicit **slope** terrains.
- **50 Hz policy / 200 Hz MuJoCo (`implicitfast`, `elliptic` cone)** and multi-seed evaluation (≥3 seeds) on the full 23-scenario suite.

### Avoid (and Fix)
- **Do not ship with self-collisions disabled:** Fix `contype`/`conaffinity` on `.*_collision` so robot links physically collide in training, penalize/terminate self-collisions, and report self-collision counts in eval.
- **Do not leave `flat_orientation` and `base_height` without terrain sensors:** Attach terrain normal/height sensors so the robot can pitch and change elevation cleanly on slopes, stairs, and drops.
- **Do not rely on `±0.6 m/s` velocity-setting pushes alone:** Add realistic `250 N` force impulses (varied directions/durations, including during high-speed dash and with 10 kg payload) to fix 6/6 `stress_push` falls.
- **Do not start curriculum at `max_init_terrain_level: 0` on short fine-tunes:** Spawn across difficulty levels (and train longer than 500 iters if needed) so the policy masters `0.30 m` drops (`stress_drop` 6/6 fell) and steep stairs.
- **Do not command unreachable `8.0 m/s` with loose `std_max=2.24`:** Cap `lin_vel_x` near true wheel-limited top speed (~5.5–6.5 m/s) and tighten velocity tracking so `mrs` reaches full dash speed and `cmd_sweep_flat` hits 100% progress.
- **Do not leave wheels at zero lag and zero regularization:** Add wheel command delay DR (`1..4` steps), observation delay DR, and mild wheel torque/rate penalties to fix `stress_cmd_delay` falls and improve CoT.
- **Do not confound arms or skip evals:** Change one variable per arm, evaluate every arm (unlike `C_field`), pack GPUs evenly (avoid 2+1 on 2 GPUs), and fix the eval harness `mrs == 0 → 8.0 m/s` fallback before ranking checkpoints.
- **Revisit `-750` termination weight and lane-keeping gating:** Check whether `-750` drives seed variance and whether lane/yaw penalties are fighting `turn_at_speed`.

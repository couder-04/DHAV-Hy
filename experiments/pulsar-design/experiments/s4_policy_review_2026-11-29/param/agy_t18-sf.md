## (1) Experiments, Arms, and Exact Differences

### FACT
- Three training batches are logged on PARAM, all warm-started from `warm.pt` (`t18-sf/run.py`, `pulsar_5016..5018/train.log`):
  - **Batch `t18-sf-b1` (`pulsar_5016`)**: `A0` (seeds 0–2) and `A1` (seeds 0–2). Evaluated in `pulsar_5019`.
  - **Batch `t18-sf-b2` (`pulsar_5017`)**: `A2a` (seeds 0–2) and `A2b` (seeds 0–2). Evaluated in `pulsar_5020`.
  - **Batch `t18-sf-b3` (`pulsar_5018`)**: `A3` (seeds 0–2) and `A123` (seeds 0–2). **No evaluation logs provided.**
- Eleven more arm configs exist in `t18-sf/arms/` (`V1`, `B2`, `B3`, `B3L`, `B4`, `B5`, `BT`, `E1`, `E2`, `M1`, `T2`). **No training or evaluation logs are provided for them.**
- `t18-sf/train_card.yaml` describes the suite as Stage 3 speed/drift ablations covering braking, turning, left-right wheel balance (`E1`, `E2`), and left-right mirror loss (`M1`).

#### Exact differences between all 17 arms (`t18-sf/arms/*.json` and `diff env.yaml`)

**Group A (evaluated/logged in `b1`–`b3`; baseline is `A0`, which has `DARK_CRITIC_WARMUP="30"` and `B3`'s braking keys):**

| Arm | Exact diff vs `A0.json` |
|---|---|
| `A0` | Baseline (`B3` + `DARK_CRITIC_WARMUP="30"`). |
| `A1` | Changes `DARK_ATCAP_BAND`: `0.6 -> 0.2`, `DARK_L_OVER`: `-0.5 -> -1.0`. Adds `DARK_B_MAX="5.0"` (was `3.5`), `DARK_L_OVER_MARGIN="0.25"`, `DARK_L_VNORM="5.5"`, `DARK_PROG_MARGIN="0.15"` (`max_progress_rate: 8.0 -> 8.15`, `cap_margin: 0.15`), `DARK_TRACK_K2="0.08"` & `DARK_TRACK_W2="1.0"` (adds `track_lin_vel_x_tight` with `k=0.08, std_min=0.1, std_max=2.24, weight=1.0`), `DARK_X_LIN_SCALE="8.0"` (was `5.0`), `DARK_X_LIN_W="0.5"` (was `0.3`). |
| `A2a` | Adds `DARK_SMOOTH_P="1"`. |
| `A2b` | Adds `DARK_SMOOTH_P="2"`. |
| `A3` | Adds `DARK_MERGED_DRIFT="1"`. |
| `A123` | Combines `A1` + `A2a` (`DARK_SMOOTH_P="1"`) + `A3` (`DARK_MERGED_DRIFT="1"`). |

**Other arms in `t18-sf/arms/` (all have `DARK_CRITIC_WARMUP="0"`, no training/eval logs here; baseline is `V1`):**

| Arm | Exact diff vs `V1.json` |
|---|---|
| `V1` | Base config without braking, turning, wheel-balance, or mirror-loss keys (`DARK_CRITIC_WARMUP="0"`). |
| `E1` | Adds `DARK_WHEEL_EQ="0.01"`. |
| `E2` | Adds `DARK_WHEEL_EQ="0.01"`, `DARK_STRAIGHT_YAW="2.0"`. |
| `M1` | Adds `DARK_SYM_DELAY="50"`, `DARK_SYM_LOSS="0.1"`, `DARK_SYM_RAMP="150"`, `DARK_SYM_STRAIGHT="1"`. |
| `T2` | Adds `DARK_L_STOP_HOLD="6"`, `DARK_STAND_TO_TURN="0.5"`, `DARK_TURN_FRAC="0.2"`, `DARK_X_WZ="1.0"`, `DARK_YAW_LIN_W="0.3"`, `DARK_YAW_STD_K="0.6"`, `DARK_YAW_STD_MAX="0.6"`. |
| `B2` | Adds `DARK_BRAKE_GATE="1"`, `DARK_DECEL="4.0"`, `DARK_L_STOP_HOLD="6"`, `DARK_STOP_FRAC="0.3"`. |
| `B3` | `B2` + `DARK_BRAKE_PITCH="1.0"`. |
| `B3L` | **Identical to `B3.json`** (all 54 keys and values match). |
| `B4` | `B2` + `DARK_BRAKE_PITCH="3.0"`. |
| `B5` | `B2` + `DARK_BRAKE_PITCH="8.0"`, `DARK_STOP_FRAC="0.5"`. |
| `BT` | Combines `B3` + `T2` (all braking keys from `B3` plus all turning keys from `T2`). |

### GUESS (Hypotheses per arm)
- **`A0` vs `B3`**: Adding 30 critic-warmup iterations (`DARK_CRITIC_WARMUP="30"`) stabilizes value estimation right after warm-starting on changed rewards.
- **`A1`**: Stronger linear speed incentive (`DARK_X_LIN_W=0.5`, scale `8.0`), tighter x-velocity tracking (`track_lin_vel_x_tight`), narrower at-cap band (`0.2`), higher `b_max` (`5.0`), and harsher overspeed penalty (`-1.0` with `0.25` margin) push top speed toward 6–8 m/s without overshooting.
- **`A2a` / `A2b`**: Adding an action/torque smoothness penalty with exponent `p=1` (`A2a`) or `p=2` (`A2b`) reduces jitter, falls, or drift.
- **`A3`**: `DARK_MERGED_DRIFT="1"` merges drift/lane handling to reduce lateral drift during high-speed runs.
- **`A123`**: Tests whether `A1`, `A2a`, and `A3` stack additively.
- **`B2`–`B5`**: Ablate braking gate/deceleration (`B2`) and progressively stronger pitch stabilization during braking (`B3`: `1.0`, `B4`: `3.0`, `B5`: `8.0` + 50% stops). `B3L` was likely intended as a longer-iteration `B3` run (or is a copy-paste mistake).
- **`T2` / `BT`**: Add turning commands/rewards (`T2`) and combine them with braking (`BT`).
- **`E1` / `E2` / `M1`**: Reduce straight-line lateral drift via left-right wheel velocity matching (`E1`), adding a straight-yaw penalty (`E2`), or adding a ramped left-right mirror loss (`M1`).

---

## (2) Training Setup

### FACT
- **Simulator & framework**: `mjlab` + `rsl-rl-lib` (checked in `run.py`), 200 Hz physics (`sim_dt: 0.005`), 50 Hz control (`decimation: 4`, `policy_dt: 0.02`).
- **Algorithm & schedule**: Stock PPO (`train_card.yaml`), warm-started from `warm.pt` (`DARK_WARM_ACTOR_ONLY="0"`). PPO losses: surrogate `1.0`, value `1.0`, entropy `0.01`, optional mirror loss `0.1` (`M1`). `gamma = 0.995` (`DARK_GAMMA`), 24 steps per env, `num_envs = 4096`, `max_iterations = 500` (`plan.json` and all 3 `train.log` files; median `8.39–8.84 s/it`, 3 runs sharing each GPU).
- **Network**: MLP actor-critic (`train_card.yaml`). Exact layer sizes and activations are not in the provided files.
- **Action space (`deploy.yaml`, `env.yaml`)**:
  - Residual on a speed-scheduled CPG joint reference (`train_card.yaml`, `DARK_LAUNCH_BASE="gait"`, `DARK_CPG_LAUNCH="7.0"`, `DARK_CPG_RELEASE="2.5"`).
  - 12 leg position targets (`use_default_offset: true`): scales `0.125` (hip), `0.25` (thigh), `0.25` (calf). DC motor: `kp=40`, `kd=1.0`, effort limit `40 N·m` (hip/thigh, vel limit `19.0315 rad/s`) and `80 N·m` (calf, vel limit `9.51575 rad/s`), `armature=0.013841`.
  - 4 wheel velocity targets: scale `5.0`, clip `[-45.0, 45.0] rad/s`, `kp=0.0`, `kd=0.5`, effort limit `14.0 N·m`, vel limit `45.0 rad/s`, `armature=0.01`.
  - `raw_action_clip: 100.0`.
- **Observations & history (`env.yaml`, `deploy.yaml`)**:
  - **Actor (blind, `enable_corruption: true`)**: `history_length: 6` in `env.yaml` (`history_size: 6`, `history_length: 5`, `term_major_oldest_first`, `num_one_step_obs: 70` in `deploy.yaml`). Terms:
    1. `command` (`twist`, no noise)
    2. `base_ang_vel` (`robot/imu_ang_vel`, scale `0.25`, gyro noise `sigma=0.015, bias=0.01, walk=0.0003, walk_max=0.02`)
    3. `projected_gravity` (uniform noise `[-0.05, 0.05]`)
    4. `joint_pos` (`joint_pos_rel_without_wheel`, `biased: true`, uniform noise `[-0.01, 0.01]`)
    5. `joint_vel` (`joint_vel_rel`, scale `0.05`, uniform noise `[-0.5, 0.5]`)
    6. `actions` (`last_action`, no noise)
    7. `pose_commands` (`base_pose`, no noise; all ranges `[0.0, 0.0]` in `deploy.yaml`)
    8. `gait` (no noise, no clip)
  - **Critic (privileged, `enable_corruption: false`, `history_length: null`)**: Same 8 terms (clean, `joint_pos` has no `biased: true`) **plus** `base_lin_vel` (scale `2.0`), `height_scan` (`terrain_scan`: 1.6×1.0 m at 0.1 m res), `foot_air_time`, `foot_contact`, `foot_contact_forces`, `foot_terrain_history` (4 wheel-axle 0.2×0.2 m patches, `history_len=4, stride=2`), and `lane_state` (`drift.LaneState`).
- **Domain randomization visible in `env.yaml`**:
  - Observation noise on actor (listed above), `joint_pos` bias (`biased: true`), and leg actuator command lag (`delay_min_lag: 1, delay_max_lag: 4` on hip/thigh/calf; `0` on wheels; `0` on all observations).
  - The `events:` section of `env.yaml` (mass, payload, friction, push, motor randomization) is **truncated out**, so exact DR ranges are not visible.
- **Terrain & curriculum (`env.yaml`)**:
  - Generator with `curriculum: true`, `num_rows: 20`, `num_cols: 10`, `max_init_terrain_level: 0`, `size: (24, 24) m`, `border_width: 50 m`.
  - Sub-terrains:
    - `flat`: 25%
    - `grass`: 30%, noise `0.005–0.015 m`, `scale_with_difficulty: false`
    - `bumps5`: 15%, noise `0.005–0.05 m`, `scale_with_difficulty: false`
    - `bumps10`: 10%, noise `0.005–0.10 m`, `scale_with_difficulty: false`
    - `obstacles10`: 20%, `obstacle_height_mode: fixed`, height `0.05–0.10 m`, width `0.3–1.0 m`, 12 obstacles, 2.0 m platform.
  - **No stairs, no slopes, and no drops** in `sub_terrains`.

#### Visible Reward / Loss / Task Weights (`env.yaml` rewards block is truncated; values below come directly from `arms/*.json` and `diff env.yaml`)

| Key / Reward Term | A0 value | Other arm values | Source |
|---|---:|---|---|
| `DARK_TERM_W` | `-750` | Same in all arms | `arms/*.json` |
| `DARK_L_STRIKE` | `50.0` | Same in all arms | `arms/*.json` |
| `DARK_L_STAND` | `2.0` | Same in all arms | `arms/*.json` |
| `DARK_L_TRACK` (`DARK_L_TRACK_M=0.34`) | `1.0` | Same in all arms | `arms/*.json` |
| `DARK_GAIT_W` | `0.8` | Same in all arms | `arms/*.json` |
| `DARK_X_LIN_W` / `DARK_X_LIN_SCALE` | `0.3` / `5.0` | `A1`, `A123`: `0.5` / `8.0` | `diff env.yaml`, `arms/*.json` |
| `track_lin_vel_x_tight` (`DARK_TRACK_W2` / `K2`) | off | `A1`, `A123`: weight `1.0`, `k=0.08`, `std=[0.1, 2.24]` | `diff env.yaml`, `arms/*.json` |
| `DARK_TRACK_K` / `KREL` / `Y_K` / `Y_MAX` | `0.7` / `0.15` / `1.0` / `0.5` | Same in all arms | `arms/*.json` |
| `DARK_X_LANE` (`E0=1.0, S0=0.3`) | `0.25` | Same in all arms | `arms/*.json` |
| `DARK_L_BARRIER` | `-0.5` | Same in all arms | `arms/*.json` |
| `DARK_L_HIP` (`DARK_HIP_LIM=0.20`) | `-0.3` | Same in all arms | `arms/*.json` |
| `DARK_L_OVER` (`DARK_L_OVER_MARGIN`) | `-0.5` (none) | `A1`, `A123`: `-1.0` (`margin=0.25`) | `diff env.yaml`, `arms/*.json` |
| `DARK_L_YAW` | `-0.5` | Same in all arms | `arms/*.json` |
| `DARK_BRAKE_PITCH` | `1.0` | `B2`/non-B: off; `B4`: `3.0`; `B5`: `8.0` | `arms/*.json` |
| `DARK_WHEEL_EQ` | off | `E1`, `E2`: `0.01` | `arms/*.json` |
| `DARK_STRAIGHT_YAW` | off | `E2`: `2.0` | `arms/*.json` |
| `DARK_YAW_LIN_W` (`STD_K/MAX=0.6`, `X_WZ=1.0`) | off | `T2`, `BT`: `0.3` | `arms/*.json` |
| `DARK_SYM_LOSS` (`DELAY=50, RAMP=150`) | off | `M1`: `0.1` | `arms/*.json` |
| `DARK_SMOOTH_P` | off | `A2a`, `A123`: `1`; `A2b`: `2` | `arms/*.json` |
| `DARK_L_ARM` / `WHEEL_LAW` / `YAW_I` / `YAW_K` / `ZDROP` | `0.0` | `0.0` in all arms | `arms/*.json` |

### GUESS
- Given 70 one-step actor dims and standard sizes `3 + 3 + 3 + 12 + 16 + 16 + 3 = 56`, the `gait` observation term is 14 dims (making `70 × 6 = 420` actor inputs).
- Base task rewards (torques, action rate, base orientation, alive bonus, wheel slip, etc.) exist in the truncated part of `env.yaml` and are inherited from the teacher task.

---

## (3) Results per Arm and Seed

### FACT
All 12 evaluated checkpoints (`pulsar_5019`, `pulsar_5020`) failed `gate=False` with `4–21` total falls each. `A3`, `A123`, and all `V1/B*/E*/M1/T2` arms have no eval data provided.

| Arm / Seed | Score | Gate | Total Falls | Scenarios w/ `fell=True` | Top Speed (m/s) | `robust` | `mrs` | Dash `go_speed` | Dash 100 m (`time` / `lat_drift` / `CoT`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **A0_s0** | 57.11 | False | 8 | 5 | 4.73 | 1.85 | 0.0 | 8.0 | Failed (`prog=0.394, vx=3.20`) |
| **A0_s1** | 54.48 | False | 8 | 3 | 4.19 | 1.66 | 0.0 | 8.0 | Failed (`prog=0.607, vx=3.15, lat=2.265 m`) |
| **A0_s2** | 56.10 | False | 19 | 5 | 5.33 | 0.00 | 0.0 | 8.0 | **Crossed**: `31.833 s` / `2.269 m` / `0.373` |
| **A1_s0** | 58.78 | False | 8 | 5 | 4.46 | 1.04 | 0.0 | 8.0 | **Crossed**: `31.747 s` / `0.875 m` / `0.363` |
| **A1_s1** | 52.30 | False | 4 | 4 | 4.39 | 1.33 | 0.25 | 0.25 | Failed (`prog=0.265, vx=0.26`) |
| **A1_s2** | 54.22 | False | 9 | 5 | 4.27 | 0.00 | 0.25 | 0.25 | Failed (`prog=0.245, vx=0.24`) |
| **A2a_s0** | 49.13 | False | 10 | 5 | 4.32 | 0.00 | 0.25 | 0.25 | Failed (`prog=0.259, vx=0.26`) |
| **A2a_s1** | 49.77 | False | 21 | 5 | 3.17 | 0.00 | 0.25 | 0.25 | Failed (`prog=0.244, vx=0.24`) |
| **A2a_s2** | 55.42 | False | 17 | 5 | 4.24 | 1.40 | 0.0 | 8.0 | Failed (`prog=0.356, vx=3.15`) |
| **A2b_s0** | 55.97 | False | 11 | 4 | 3.39 | 0.00 | 0.0 | 8.0 | **Crossed**: `31.700 s` / `0.575 m` / `0.395` |
| **A2b_s1** | 53.84 | False | 8 | 5 | 4.50 | 0.00 | 0.0 | 8.0 | Failed (`prog=0.351, vx=3.15`) |
| **A2b_s2** | 53.53 | False | 7 | 3 | 4.36 | 2.05 | 0.0 | 8.0 | Failed (`prog=0.521, vx=3.22`) |

#### Arm Averages and Seed Spread

| Arm | Score mean (range) | Falls mean (range) | Top Speed mean (range) | Dash crossed |
|---|---|---|---|---|
| **A0** | 55.90 (54.48–57.11, Δ2.63) | 11.67 (8–19) | 4.75 m/s (4.19–5.33, Δ1.14) | 1/3 |
| **A1** | 55.10 (52.30–58.78, Δ6.48) | 7.00 (4–9) | 4.37 m/s (4.27–4.46, Δ0.19) | 1/3 |
| **A2a** | 51.44 (49.13–55.42, Δ6.29) | 16.00 (10–21) | 3.91 m/s (3.17–4.32, Δ1.15) | 0/3 |
| **A2b** | 54.45 (53.53–55.97, Δ2.44) | 8.67 (7–11) | 4.08 m/s (3.39–4.50, Δ1.11) | 1/3 |

#### Failing Scenarios Across All 12 Checkpoints
- **Universal fall failures**:
  - `stress_push`: **12/12 fell** (scores `29.2–50.6`, progress `0.67–0.94`).
  - `stress_drop`: **12/12 fell** (scores `50.3–54.7`, progress `0.83–0.93`).
- **Near-universal terrain failures**:
  - `stress_stairs`: **10/12 fell**; the 2 non-fallers (`A0_s1`, `A2b_s2`) still stalled at `progress=0.45–0.48` (scores `11.6–12.9`).
  - `terrain_sweep_stairs`: **10/12 fell**; all 12 scored only `15.6–31.1`.
  - `stress_slope`: **8/12 fell** (survived only on `A0_s0`, `A0_s1`, `A2a_s2`, `A2b_s2`).
- **Non-fall performance failures**:
  - `dash_standing`: **0/12 fell**, yet **9/12 failed to finish 100 m**. The 3 finishers took `31.70–31.83 s` (`~3.15 m/s`), never hitting `time_to_speed_s` (`None`), with `rmse_vx = 4.36–4.39 m/s`.
  - `dash_standing_payload`: **0/12 fell**, yet **6/12 failed** (`progress=0.23–0.49`, scores `0.6–4.5`).
  - `turn_at_speed`: **0/12 fell**, poor scores `14.3–39.0` (`rmse_vx = 0.90–3.04 m/s` at `go_speed=8.0`).
- **Occasional falls**: `terrain_sweep_uneven` (`1/12`, `A0_s0`), `cmd_sweep_flat` (`1/12`, `A2a_s2`).
- **Large seed spread**: Every arm spans huge variance in `falls` (`8–19` in `A0`, `10–21` in `A2a`), `robust` (`0.0` to `2.05`), `top` (`>1.1 m/s` spread in `A0`, `A2a`, `A2b`), and binary dash pass/fail.

---

## (4) What Worked and What Did Not

### FACT — What Worked
- **Baseline disturbance & model-mismatch robustness**: All 12 checkpoints had **0 falls** and `progress ≈ 0.99–1.0` on `composite_60s` (`63.2–77.1`), `stress_payload_mass` (`63.8–75.2`), `stress_payload_com` (`63.2–75.3`), `stress_voltage` (`64.5–73.5`), `stress_kt` (`63.2–72.6`), `stress_kp` (`62.8–73.6`), `stress_friction` (`62.9–72.7`), `stress_rolling` (`63.0–72.4`), `stress_cmd_delay` (`54.0–68.2`), `stress_obs_delay` (`58.8–66.8`), and `stress_obstacle` (`52.9–57.5`).
- **`A1` improved push survival progress, tracking precision, and mean falls**:
  - Lowest mean falls (`7.0` vs `A0`'s `11.67`).
  - Consistently better `stress_push` across all 3 seeds: scores `47.1–48.9` and progress `0.88–0.89`, vs `A0`'s `29.2–35.2` and `0.67–0.70` (though all still fell).
  - `A1_s0` was the highest-scoring checkpoint overall (`58.78`), with best `composite_60s` (`77.1`, `rmse_vx=0.104`), best `turn_at_speed` (`39.0`, `vx=5.39 m/s`), and much lower 100 m lateral drift (`0.875 m` vs `A0_s2`'s `2.269 m`).
- **`A2b` (`DARK_SMOOTH_P=2`) reduced falls and drift vs `A0`**:
  - Mean falls dropped (`8.67` vs `11.67`), `A2b_s2` achieved the highest `robust` (`2.048`), and `A2b_s0` achieved the lowest 100 m lateral drift (`0.575 m`) and fastest 100 m time (`31.700 s`).
- **Cluster execution (`run.py`)**: All 18 training runs across `b1`–`b3` completed 500 iterations cleanly (`exit 0`, ~8.75 s/it).

### FACT — What Did Not Work
- **None of the 4 evaluated arms passed the gate (`0/12`)** or approached zero falls (`4–21` falls/run).
- **100 m sprint speed completely stalled**: When commanded `8.0 m/s` on `dash_standing`, every checkpoint ran at only `3.14–3.22 m/s` (~31.7 s for 100 m) and 5 of those 8 runs aborted early (`progress=0.35–0.61`, `fell=False`).
- **`A2a` (`DARK_SMOOTH_P=1`) failed across the board**: Worst mean score (`51.44`), most falls (`16.0` mean, up to `21`), slowest top speed (`3.91 m/s`), `0/3` dash finishes, and the only fall on `cmd_sweep_flat`.
- **`A1` hurt top speed and triggered `mrs=0.25` collapse on 2/3 seeds**: Mean top speed dropped from `4.75` (`A0`) to `4.37 m/s`, `A1_s1`/`A1_s2` got `mrs=0.25` (`go_speed_mps=0.25`), and `A1_s0` failed `dash_standing_payload` at `progress=0.49` despite reaching `vx=4.79 m/s`.
- **`A2b` hurt speed and turning**: Mean top speed dropped from `4.75` (`A0`) to `4.08 m/s`, and `turn_at_speed` slowed to `3.14–3.54 m/s` (vs `A0`'s `3.79–4.50 m/s`).
- **Stairs, drops, slopes, and 250 N pushes remained unsolved**: `10–12/12` fell on stairs/drop/push and `8/12` fell on slopes.

### GUESS
- The `~3.15 m/s` speed ceiling on `dash_standing` matches rolling near the wheel velocity limit (`45 rad/s` × ~0.07 m wheel radius ≈ `3.15 m/s`) without transitioning into leg-assisted sprinting, whereas `turn_at_speed` and `top_speed_fine` (`4.2–5.4 m/s`) briefly trigger faster leg stride.
- Early `dash_standing` exits with `fell=False` (`progress=0.35–0.61`) are likely lane-boundary exits (note `A0_s1` drifted `2.265 m` laterally) or self-collision/timeout aborts.

---

## (5) Reward Terms That Fight Each Other or Look Wrong

### FACT + GUESS (clearly separated)
1. **Huge termination penalty vs speed tracking**
   - **FACT**: `DARK_TERM_W = -750` (`gamma = 0.995`), while forward-velocity weights are `0.3–1.0` (`DARK_X_LIN_W`, `DARK_L_TRACK`, `DARK_TRACK_W2`).
   - **GUESS**: A `-750` death penalty overwhelms speed reward, teaching a risk-averse ~3.15 m/s rolling policy that refuses to commit to dynamic leg-driven sprinting.
2. **Oversized strike reward + CPG coupling vs disturbance/terrain recovery**
   - **FACT**: `DARK_L_STRIKE = 50.0` (50× larger than `DARK_L_TRACK = 1.0`) alongside `DARK_GAIT_W = 0.8` and residual CPG reference (`DARK_LAUNCH_BASE="gait"`).
   - **GUESS**: Anchoring leg motion to a `50.0`-weighted strike term and CPG schedule restricts free leg placement needed to absorb a 250 N push, step down a drop, or climb stairs.
3. **`A1`'s tight x-tracking + doubled overspeed penalty fighting its stronger linear speed reward**
   - **FACT**: `A1` simultaneously raised linear forward weight (`0.3 -> 0.5`, scale `5 -> 8`) and `b_max` (`3.5 -> 5.0`), while adding `track_lin_vel_x_tight` (`k=0.08, weight=1.0`) and doubling `DARK_L_OVER` (`-0.5 -> -1.0`). Result: lower top speed (`4.37` vs `4.75 m/s`) and `2/3` seeds collapsing to `mrs=0.25`.
   - **GUESS**: Sharp penalties on transient speed error/overshoot fight aggressive acceleration from standing.
4. **Tight hip constraint vs lateral push recovery and turning**
   - **FACT**: `DARK_HIP_LIM = 0.20` rad (~11.5°), `DARK_L_HIP = -0.3`, and hip action scale is `0.125` (half of thigh/calf `0.25`). All `12/12` runs fell on `stress_push` and scored poorly (`14.3–39.0`) on `turn_at_speed`.
   - **GUESS**: Restricting hip abduction blocks the fast lateral recovery step needed for a 250 N side push.
5. **Action smoothness (`DARK_SMOOTH_P=1`) fighting reactive balance**
   - **FACT**: `A2a` (`DARK_SMOOTH_P=1`) increased falls (`16.0` vs `11.67`), dropped score (`51.44` vs `55.90`), and dropped top speed (`3.91` vs `4.75 m/s`).
   - **GUESS**: L1 smoothness (`p=1`) penalizes small high-frequency corrective actions too heavily compared to L2 (`p=2`), degrading balance and speed.
6. **Lane-keeping rewards on a blind actor**
   - **FACT**: `DARK_X_LANE = 0.25` and `DARK_L_BARRIER = -0.5` reward staying in a lane, but `lane_state` is only in `observations.critic` (`env.yaml`), not `observations.actor` (which only sees 6 frames = 0.12 s of proprioception).
   - **GUESS**: The blind actor cannot observe cumulative lateral position or heading over a 30 s dash, making lane-barrier penalties noisy/partially observable instead of directly correcting left-right asymmetry.
7. **Zeroed-out safety/drift terms**
   - **FACT**: `DARK_ZDROP = 0.0`, `DARK_WHEEL_LAW = 0.0`, `DARK_YAW_I = 0.0`, `DARK_YAW_K = 0.0` in all 17 arm configs; `12/12` fall on `stress_drop`.
   - **GUESS**: Leaving `DARK_ZDROP = 0.0` disables drop-specific shaping/training needed for `stress_drop`.

---

## (6) Bugs and Config Mistakes

### FACT (directly in the files)
1. **Self-collision contacts disabled in physics despite a `self_collision` sensor and zero-self-collision requirement**
   - **File & keys**: `t18-sf/env.yaml` → `scene.entities.robot.collisions[0]` (`geom_names_expr: [.*_collision]`, `contype: 1`, `conaffinity: 0`) vs `scene.sensors[4]` (`name: self_collision`).
   - **Why it is a bug**: In MuJoCo, two geoms collide only if `(contype_A & conaffinity_B) | (contype_B & conaffinity_A) != 0`. With `contype=1, conaffinity=0` on every robot collision geom, robot-to-robot self-collisions evaluate to `0` and never trigger during training.
2. **Non-wheel robot geoms are frictionless**
   - **File & keys**: `t18-sf/env.yaml` → `scene.entities.robot.collisions[0].condim` (`.*_collision: 1` vs `^[FR][LR]_wheel_collision$: 6`).
   - **Why it matters**: Legs and trunk slide frictionlessly (`condim: 1`) on obstacles/stairs/ground.
3. **Terrain curriculum enabled, but sub-terrain difficulty scaling is turned off (and stairs/slopes/drops are absent)**
   - **File & keys**: `t18-sf/env.yaml` → `scene.terrain.terrain_generator.curriculum: true`, `num_rows: 20`, `max_init_terrain_level: 0`, while `sub_terrains.{grass,bumps5,bumps10}.scale_with_difficulty: false` and `sub_terrains.obstacles10.obstacle_height_mode: fixed`.
   - **Why it is a bug**: The 20 curriculum rows do not actually ramp difficulty for `grass`, `bumps5`, `bumps10` (or height mode in `obstacles10`), and no stairs/slope/drop terrains exist at all.
4. **`B3L.json` is an exact duplicate of `B3.json`**
   - **File & keys**: `t18-sf/arms/B3L.json` vs `t18-sf/arms/B3.json` (all 54 keys/values identical).
   - **Why it is a mistake**: Either a distinguishing parameter was omitted, or `B3L` only differs in `plan.json` iterations without recording that in the arm file.
5. **Contradictory iteration count in `train_card.yaml`**
   - **File & keys**: `t18-sf/train_card.yaml` → `hyperparameters: 500 iterations...` vs `iterations: 1500` (actual runs in `t18-sf/plan.json` → `iterations: 500` and `pulsar_5016..5018/train.log` ran 500 iterations).
6. **Command velocity cap mismatch between `deploy.yaml` and training**
   - **File & keys**: `t18-sf/deploy.yaml` → `twist_command.lin_vel_x: [-0.5, 6.0]` vs `t18-sf/arms/*.json` → `DARK_XMIN: "6.0"`, `DARK_XMAX: "8.0"` (and `diff env.yaml` `max_progress_rate: 8.0 / 8.15`).
7. **Conflicting `history_length` convention between `env.yaml` and `deploy.yaml`**
   - **File & keys**: `t18-sf/env.yaml` → `observations.actor.history_length: 6` vs `t18-sf/deploy.yaml` → `history_size: 6`, `history_length: 5`.
   - **Why it is risky**: Same key name means total frames (`6`) in `env.yaml` and past frames (`5`) in `deploy.yaml`.
8. **Zero command lag on wheel actuators and zero lag on all observations**
   - **File & keys**: `t18-sf/env.yaml` → `scene.entities.robot.articulation.actuators[2]` (`.*_wheel_joint`: `delay_min_lag: 0`, `delay_max_lag: 0`) and `observations.actor.terms.*.delay_max_lag: 0` (vs leg actuators `delay_min_lag: 1, delay_max_lag: 4`).
9. **Dead zero `pose_commands` channels in actor/critic**
   - **File & keys**: `t18-sf/deploy.yaml` → `pose_command.{height_range,pitch_range,roll_range}: [0.0, 0.0]` and `t18-sf/env.yaml` → `observations.actor.terms.pose_commands` (repeated across 6 history frames = 18 constant-zero inputs).
10. **`use_default_offset: true` on velocity-controlled wheel actions**
    - **File & keys**: `t18-sf/deploy.yaml` → `actions.Vel_{FL,FR,RL,RR}.use_default_offset: true`. Harmless only while `default_joint_pos` for wheels stays `0.0`.
11. **Eval harness speed-selection cliff (`mrs=0.0` vs `mrs=0.25`)**
    - **File**: `pulsar_5019/eval summary`, `pulsar_5020/eval summary`.
    - **FACT**: Every run with `mrs=0.0` evaluates dash at `go_speed_mps=8.0`; every run with `mrs=0.25` (`A1_s1`, `A1_s2`, `A2a_s0`, `A2a_s1`) evaluates dash at `go_speed_mps=0.25`, collapsing `dash_standing`, `dash_standing_payload`, and `turn_at_speed` scores (`0.8–4.5` / `14–20`).
    - **GUESS**: A fallback rule (`if mrs == 0: use 8.0 else use mrs`) accidentally gives `mrs=0.0` runs a higher target speed and higher overall score than `mrs=0.25` runs, distorting arm comparisons.

---

## (7) What the New Learned Policy (S4) Should Reuse or Avoid

### Reuse
- **Core control, sensor, and asymmetric critic setup (FACT-backed)**: 50 Hz (`sim_dt=0.005, decimation=4`), DC motor model, `joint_pos_rel_without_wheel`, gyro bias+walk noise, actor proprioceptive history (`>=6` frames), and privileged critic (`base_lin_vel`, `height_scan`, contact forces). This base already achieved **0 falls** and `63–77` scores across payload mass/CoM, voltage, `kt`, `kp`, friction, rolling resistance, and `composite_60s`.
- **Multi-seed ablation runner (`run.py`) and 23-scenario eval suite**: Seed spread was huge (`8–19` falls in `A0`, `1/3` dash finishes); keep ≥3 seeds per arm, and evaluate `A3`/`A123`/`M1`/`E1`/`E2`/`BT` before deciding.
- **Selective elements from `A1` and `A2b`**: `A1` improved `stress_push` progress (`0.88–0.89` vs `0.67–0.70`) and cut lateral drift (`0.875 m` on `A1_s0`); `A2b` (`p=2` smoothness) reduced falls (`8.67` vs `11.67`) and cut `A2b_s0` lateral drift to `0.575 m`.
- **Left-right symmetry & wheel balance ideas (`M1`, `E1`, `E2`) (GUESS)**: Because the actor is blind and 60% of the score is a real 100 m straight dash, explicit mirror loss (`M1`) and wheel-balance regularization (`E1`/`E2`) are much better suited to zeroing lateral drift than critic-only `lane_state`.

### Avoid / Fix Before Training S4
- **Fix self-collision filtering immediately (`env.yaml`)**: Change `contype`/`conaffinity` on robot `.*_collision` geoms so self-collisions actually generate contacts and penalties during training (required for zero self-collisions).
- **Do not train only on flat/grass/bumps with a broken curriculum**: Turn on `scale_with_difficulty: true`, add **stairs, slopes, drops, and 250 N pushes** to training, and enable drop handling (`DARK_ZDROP > 0`).
- **Avoid `DARK_SMOOTH_P = 1` (`A2a`)**: Strictly worse on score, falls, top speed, and flat sweep.
- **Avoid copying `A1`'s full speed-tightening bundle**: Tight x-tracking (`k=0.08`) + `DARK_L_OVER=-1.0` reduced top speed and caused `mrs=0.25` collapse on 2/3 seeds.
- **Avoid 500-iteration warm-starts trapped in the ~3.15 m/s rolling local optimum (GUESS)**: Lower `DARK_TERM_W` (`-750`) and `DARK_L_STRIKE` (`50.0`), loosen hip limits/scale (`DARK_HIP_LIM=0.20`, hip scale `0.125`) so the legs can catch 250 N pushes and actively gallop past wheel-roll speed (~3.15 m/s), and train longer than 500 iterations.
- **Avoid zero wheel lag and zero observation lag**: Randomize wheel command delay and observation delay during training to remove the `stress_cmd_delay` / `stress_obs_delay` drop and improve sim-to-real transfer.
- **Clean up config & eval bugs**: Align `deploy.yaml` (`lin_vel_x` up to `8.0`, unambiguous `history_length`, `Vel_*` offset), drop constant-zero `pose_commands` (18 wasted inputs), remove duplicate `B3L.json`, fix `train_card.yaml` `iterations`, and fix the eval harness `mrs=0.0 -> 8.0` vs `mrs=0.25 -> 0.25` fallback bug.

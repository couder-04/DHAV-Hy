# Environments, scenarios, benchmarks, assumptions

Source: `diagrams/_ENV_SCENARIO_BENCH_ASSUMPTIONS.txt`  
Generated: 2026-12-10T00:55:35Z · root: `xTerra/` · sorted by folder name

`final_opt`, `official_bench`, Isaac, and HIL use the P50 plant. Do not mix those columns with frozen envsuite scores. If any RIG latency reached the simulated robot, the run understates the policy and must be rerun.

## Latency

| Class | Reaches the robot | Item |
|---|---|---|
| REAL | Yes. Measured on the Pi | Policy compute on the Pi |
| REAL | Yes. Measured on the Pi | Pi wake-up + I/O (sensor packet in → reply) |
| MODEL | Yes. Assumed until calibrated on the robot | CAN write (`--bus-delay-ms`), default 2 ms |
| MODEL | Yes. Assumed until calibrated on the robot | Motor-controller cycle (`--act-lag-ms`) |
| MODEL | Yes. Assumed until calibrated on the robot | Wait for the next 5 ms motor frame |
| MODEL | Yes. Assumed until calibrated on the robot | Profile sensor age `obs_delay_ms` |
| MODEL | Yes. Assumed until calibrated on the robot | Fixed delay (`--delay-from fixed`) |
| RIG | No. This bench only | Ethernet hop Mac↔Pi (round trip − Pi time) |
| RIG | No. This bench only | Mac physics stalls, SD-card logging, ping |
| RIG | No. This bench only | Wall-clock mode, held or lost replies |

## Hardware readiness gate

`ops_kit/hil/physical_limits.py` and `hardware_filter`.

| Limit | Value |
|---|---|
| Payload | ≤ 10 kg |
| Box CoM, horizontal | ±7 cm |
| Box CoM, height | 14 cm above the trunk |
| Push | 250 N / 25 N·s |
| Uphill slope | ≤ 25° |
| Side slope | ≤ 10° |
| Obstacle | ≤ 10 cm |
| Bumps | ≤ 6 cm |
| Floor friction | μ ≥ 0.30 (filter floor 0.35) |
| Command + sensor delay | ≤ 30 ms |
| Command to the motor | ≥ 20 ms |
| Jitter | ≤ 10 ms |
| Lost frames | ≤ 3 % |
| Leg torque | ≥ 0.70 of nominal |
| PD gain | 0.80–1.20 |
| Gyro bias | ≤ 0.04 rad/s |
| Wheel speed gate | 33–35 rad/s (r = 0.086 m) |
| Robot mass | 22.914 kg |
| Fall | \|pitch\| or \|roll\| ≥ 70° |

## Bench physics

| Rule | Value |
|---|---|
| Envsuite v1.2.2 wheel cap | 40 rad/s (~3.44 m/s free-wheel) |
| Speed sweeps | Stop at 4.25 m/s |
| Plant on final_opt / official_bench / Isaac / HIL | P50 |
| Actuator realism | P50 dyno torque curve binds before the effort ratings |
| Score mixing | Frozen envsuite scores stay in their own column |

## Folder index

| Folder | Kind | What it holds |
|---|---|---|
| `benchmarks/` | Benchmark | Frozen envsuite leaderboard, historical runs, published site |
| `dark/` | Train | 8 run `env.yaml` files; 4 training env configs |
| `deep/` | Scenarios | `long_run/5_minutes`; 4 builders; set `long_run` |
| `deep_arch/` | Scenarios | Same 4 builders as `deep/`, plus `wheel_cap_scenarios` |
| `environments/` | Catalog | 39 DHAV scenarios, 5 suite versions, 3 farms, 57 upstream repos |
| `final_benchmark_bundle/` | Benchmark | 2 candidates |
| `hil/` | Bench | 4 harnesses, 4 bench scenarios, same envsuite versions, 5 scenario sets |
| `isaac-policy-bench/` | Config | 5 config files |
| `official_bench_package/` | Bench | MEDIUM / HARSH ranges, 42 edge scenarios, random scenarios |
| `ops_kit/` | Benchmark | Vendor official bench, `ops_kit/bench`, named runs |
| `policy_pi_bench2/` | Benchmark | Pi latency and throughput harness |
| `pulsar-s3off-stage1f/` | Benchmark | `eval/*_official_bench_realistic_REPORT.md` |
| `pulsar_works/` | Benchmark | Master benchmark, eval reports, battery scenarios |
| `sim2real-bench/` | Benchmark | Sibling of `hil/sim2real-bench` envsuite |
| `sim2real_bench/` | Suites | Mac MODEL-delay suites: quick, dash, hold, course, roll, push |
| `sim2real_env/` | Benchmark | Mac S2R + Pi body (`bench_std.py`, `body.py`) |
| `train_bench/` | Benchmark | Git checkout only; no local suite files |
| `xfarm/` | Farm CLI | Envsuite farm suites |
| `xfarm-cli/` | Farm CLI | Wrapper for farm runs |
| `xterra-dhavhy-submission/` | Train | Same 4 training env configs as `dark/` |

Name-matched top-level folders with no separate inventory block: `dark-alt/`, `dark-horse/`, `deepak_HIM-PPO/`, `pulsar-design/`, `sim2real-or-real2sim/`, `sim2real-policy/`, `xfarm-v0.2.1/`.

## Envsuite membership

Same lists under `environments/` and `hil/`. A cell is in that version. v1.2 is a different set from v1 and v1.1. v1.2.2 matches v1.2.1.

| Scenario | v1 | v1.1 | v1.2 | v1.2.1 | v1.2.2 |
|---|---|---|---|---|---|
| flat_speed_sweep | yes | yes | | | |
| flat_tracking | yes | yes | | | |
| low_friction | yes | yes | | | |
| mixed_course | yes | yes | | | |
| payload_shift | yes | yes | | | |
| push_recovery | yes | yes | | | |
| rough_5cm | yes | yes | | | |
| rough_10cm | yes | yes | | | |
| slopes_15deg | yes | yes | | | |
| steps_10cm | yes | yes | | | |
| dash_100m | | yes | | | |
| dash_100m_grass | | yes | | | |
| dash_100m_marble | | yes | | | |
| lateral_shuffle | | yes | | | |
| slopes_25deg | | yes | | | |
| stand_push_250n | | yes | | | |
| cmd_sweep_flat | | | yes | yes | yes |
| composite_60s | | | yes | yes | yes |
| dash_standing | | | yes | yes | yes |
| dash_standing_payload | | | yes | yes | yes |
| stress_cmd_delay | | | yes | yes | yes |
| stress_friction | | | yes | yes | yes |
| stress_kp | | | yes | yes | yes |
| stress_kt | | | yes | yes | yes |
| stress_obs_delay | | | yes | yes | yes |
| stress_obstacle | | | yes | yes | yes |
| stress_payload_com | | | yes | yes | yes |
| stress_payload_mass | | | yes | yes | yes |
| stress_push | | | yes | yes | yes |
| stress_rolling | | | yes | yes | yes |
| stress_slope | | | yes | yes | yes |
| stress_voltage | | | yes | yes | yes |
| terrain_sweep_flat | | | yes | yes | yes |
| terrain_sweep_stairs | | | yes | yes | yes |
| terrain_sweep_uneven | | | yes | yes | yes |
| top_speed_fine | | | yes | yes | yes |
| turn_at_speed | | | yes | yes | yes |
| stress_drop | | | | yes | yes |
| stress_stairs | | | | yes | yes |
| **Count** | **10** | **16** | **21** | **23** | **23** |

## Farms and farm-only scenarios

| Farm | |
|---|---|
| farm_base | `envsuite/farms.py` |
| farm_real | `envsuite/farms.py` |
| farm_speed | `envsuite/farms.py` |

| Farm-only scenario | Source |
|---|---|
| cross_slope_5deg | `scenarios_xterra.py` |
| cruise | `scenarios_xterra.py` |
| hard_stop | `scenarios_xterra.py` |
| hard_stop_flat | `scenarios_xterra.py` |
| stop | `scenarios_xterra.py` |

## HIL scenario sets

| Set | Members |
|---|---|
| SCENARIOS_BENCH | `BENCH_SCENARIOS` / `ENV_IDS` |
| SCENARIOS_CORE | rough_5cm, rough_10cm, steps_10cm, slopes_15deg |
| SCENARIOS_DEFAULT | flat_cruise, ripples, push, rough_10cm, steps_10cm, slopes_15deg |
| SCENARIOS_FULL | `BENCH_SCENARIOS` / `ENV_IDS` |
| SCENARIOS_QUICK | flat_cruise, ripples |

| Bench scenario | Source |
|---|---|
| flat_cruise | `bench_scenarios.py` |
| ripples | `bench_scenarios.py` |
| curbs | `bench_scenarios.py` |
| push | `bench_scenarios.py` |

| Harness | Role |
|---|---|
| sim2real-bench | Envsuite CLI + real_bench (44-factor) |
| sim2real_bench | Mac S2R |
| sim2real_env | Mac S2R + body / onboard |
| ops_kit/official_bench_package | Official package |

## Mac S2R suites

`sim2real_bench/bench_std.py`. Delays here are MODEL.

| Suite | |
|---|---|
| quick | |
| dash | |
| hold | |
| course | |
| roll | |
| push | |

Delay-profile hint in that file: `s2r`.

## Training configs

| Run env (`dark/configs/runs/*/params/env.yaml`) | |
|---|---|
| wsA_ULTRA_MID_BT2 | |
| wsA_ULTRA_MID_KXB | |
| wsD_ULTRA_HIGH_BT2 | |
| wsD_ULTRA_HIGH_KEXT3 | |
| wsD_ULTRA_HIGH_KEXT4 | |
| wsD_ULTRA_HIGH_KEXT5_HARDEN | |
| wsD_ULTRA_HIGH_KXB | |
| wsD_ULTRA_HIGH_TERM_SC | |

| Training env config | In |
|---|---|
| gait_env_cfg.py | `dark/`, `xterra-dhavhy-submission/` |
| launch_env_cfg.py | `dark/`, `xterra-dhavhy-submission/` |
| phase1_env_cfg.py | `dark/`, `xterra-dhavhy-submission/` |
| phase1_highspeed_env_cfg.py | `dark/`, `xterra-dhavhy-submission/` |

## deep / deep_arch scenarios

| Item | deep/ | deep_arch/ |
|---|---|---|
| Scenario name `long_run/5_minutes` | yes | |
| Scenario set `long_run` | yes | |
| `d77_scenarios` | yes | yes |
| `long_run_scenario` | yes | yes |
| `organiser_scenarios` | yes | yes |
| `battery_scenarios` | yes | yes |
| `wheel_cap_scenarios` | | yes |

## Isaac bench configs

| File | Top keys |
|---|---|
| `configs/bench.yaml` | environments, realistic, attribution, sweep, hardware, criteria |
| `configs/environment.yaml` | terrain, surface, mud, air, slip_friction, battery, thermal, presets |
| `configs/field.yaml` | geometry, dash_track, materials, presets, rolling_presets, sweeps, zones, ground_slope_deg, visual |
| `configs/rolling_reference.json` | (none listed) |
| `configs/run.yaml` | policy, seed, seeds_per_scenario, profiles, physics, fall, obs_delay_quantisation, standstill_s, ground_models, record, scenarios |

## Official bench

| Item | Value |
|---|---|
| Robot mass | 22.914 kg |
| Actuator under `--realistic` | p50 |
| Hardware filter | Caps the official set at about 86 jobs |
| MEDIUM_RANGES | brake_k, bumps_m, c_r, cmd_delay_ms, drop_p, grav_bias, gyro_bias, jitter_ms, kd_scale, kp_scale, leg_gamma, leg_kt, leg_vnl, loop_rate, mu, obs_delay_ms, obs_noise_mult, obstacle_m, payload_kg, side_deg, slope_deg, softness_s, voltage, wheel_kt, wheel_vnl |
| HARSH_RANGES | Wider delays, noise, slopes, and payload than MEDIUM |
| Random scenarios | `build_random_scenarios` over MEDIUM and HARSH. Tags `MC_{severity}_{prog}_{idx:03d}`, `MC_{severity}` |

Edge scenarios from `build_edge_scenarios` (42).

| Group | Scenario |
|---|---|
| B1 | B1_cmd_delay_20ms |
| B1 | B1_cmd_delay_30ms |
| B1 | B1_cmd_delay_40ms |
| B1 | B1_cmd_delay_50ms |
| B1 | B1_cmd_delay_60ms |
| B1 | B1_obs20_jit15_lr0 |
| B1 | B1_obs40_jit20_lr0 |
| B1 | B1_obs20_jit40_lr0 |
| B1 | B1_obs20_jit10_lr30 |
| B2 | B2_push_com_250N_medium |
| B2 | B2_push_com_250N_harsh |
| B2 | B2_push_RL_hip_250N_medium |
| B2 | B2_push_RL_hip_250N_harsh |
| B2 | B2_push_RR_hip_250N_medium |
| B2 | B2_push_RR_hip_250N_harsh |
| B2 | B2_push_FL_hip_300N_medium |
| B2 | B2_push_FL_hip_300N_harsh |
| B2 | B2_push_brake_RL_250N_medium |
| B2 | B2_push_brake_RL_250N_harsh |
| B3 | B3_up10_pl7_b3_d20 |
| B3 | B3_down10_pl10_b4_d25 |
| B3 | B3_side8_pl10_obs8_d30 |
| B4 | B4_slope_down10 |
| B4 | B4_slope_side8 |
| B4 | B4_slope_down15_side8 |
| B4 | B4_slope_up25 |
| B4 | B4_slope_down25 |
| B5 | B5_stop_mu04 |
| B5 | B5_reverse_mid |
| B5 | B5_lateral_cut |
| B6 | B6_turn5_mu4 |
| B6 | B6_spin_mu4 |
| B6 | B6_turn5_mu8 |
| B6 | B6_spin_mu8 |
| B6 | B6_turn5_mu12 |
| B6 | B6_spin_mu12 |
| B7 | B7_roll_rough_2ms |
| B7 | B7_regear_drop_recover |
| B8 | B8_long_mission_90s |
| B9 | B9_start_tilted |
| B9 | B9_start_kicked |
| B9 | B9_official_uneven_6cm |

## Named benchmarks and runs

| Where | Name |
|---|---|
| `benchmarks/` | `LEADERBOARD.csv` / `LEADERBOARD.md` — envsuite v1.2.2 |
| `benchmarks/` | `runs/` — historical envsuite artifacts |
| `benchmarks/` | `site/` — published leaderboard |
| `final_benchmark_bundle/` | candidate_A_v30_ppo_it030 |
| `final_benchmark_bundle/` | candidate_B_v27_r1 |
| `ops_kit/` | `official_bench_package` (vendor copy) |
| `ops_kit/` | `ops_kit/bench` |
| `ops_kit/` | dhav_hy_rarl bench_A / bench_B / bench_both |
| `ops_kit/` | finalists_20261204 |
| `ops_kit/` | policy_pi_bench3 |
| `pulsar_works/` | `MASTER_BENCHMARK_ALL.md` |
| `pulsar_works/` | `eval_all/*_official_bench_realistic_REPORT.md` |
| `pulsar_works/` | `scripts/aggregate_all_bench.py` |
| `pulsar_works/` | `src/deep/s4/battery/scenarios.py`, `wheel_cap_scenarios.py` |

## Upstream analogues

Analogues only. Not registered DHAV tasks.

| Project |
|---|
| quadrrl |
| robot_lab |
| wheel_legged_lab |
| wheel_legged_gym |
| go2w_rl_gym |
| wheel_quadruped_genesis |

## Indexed upstream env repos

57 repos under `environments/` real-companies index.

| Repo | Repo | Repo |
|---|---|---|
| spot-rl-example | quadruped-wheel-titatit-rl | tita_rl |
| titatit_rl | rl_training | sdk_deploy |
| mujoco_playground | mujoco_warp | awesome-limx |
| limxdynamics | tron1-mujoco-sim | tron1-rl-deploy-python |
| tron1-rl-isaacgym | tron1-rl-isaaclab | tron2_rl_deploy_python |
| tron2_rl_lab | TRON2_YG_LAB | troncamp-web-locomotion |
| IsaacGymEnvs | IsaacLab | humanoid-gym |
| unitree_rl_gym | unitree_rl_lab | unitree_rl_mjlab |
| Genesis | mjlab | extreme-parkour |
| ABS | legged_gym | perfectlyconstrained |
| rsl_rl | rsl_rl_sac | sru-robot-deployment |
| amp-rsl-rl | morphosymm-rsl-rl | HIMLoco |
| constraints-as-terminations | constraints-as-terminations-mjlab | dribblebot |
| rapid-locomotion-rl | walk-these-ways | bam |
| parkour | Wheel-Legged-Gym | loco-mujoco |
| wheel_quadruped_genesis | quadruped_sim2sim | rl_sar |
| robot_lab | LeggedLab | go2w-roll-control-mpc |
| DreamWaQ_Go2W | HIMLoco-for-Go2W | go2w-supermimic |
| wheellegged_control | LocomotionWithNP3O | LocoWheeledLegged |

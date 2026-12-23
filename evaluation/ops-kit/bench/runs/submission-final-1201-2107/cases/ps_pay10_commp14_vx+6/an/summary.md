# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_flat.xml`
- cmd_vel: `[6.0, 0.0, 0.0]`
- cmd_pose: `[0.0, 0.0, 0.0]`
- has_pose_cmd: `True`
- pose_nominal_height: `0.44049`
- pose_height_is_deviation: `True`
- actuator_model: `auto`
- raw_action_clip: `100.0`
- body_mass: `32.91382075`
- robot_mass: `32.91382075`
- spawn: `[0.0, 0.0, 0.45]`
- spawn_yaw: `0.0`
- payload_kg: `0.0`
- payload_com_z: `0.1`
- self_contact_pairs: `{}`
- self_clearance_pair: `None`
- duration: 12.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| PASS | Actuator saturation | worst joint FL_hip_joint spends 0.0% of the run on the torque-speed bound (peak unmet 0.0 N.m) |
| PASS | Joint speed vs no-load speed | RL_wheel_joint peaks at 34.7 rad/s = 77% of its 45.00 rad/s no-load speed |
| PASS | Joint-limit margin | RR_calf_joint comes within 446 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | RL_hip_joint peaks at 16.3 N.m = 41% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 7.5) |
| PASS | Peak contact force | RL_wheel_collision peaks at 164 N = 0.5 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.02 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| PASS | Torque spectral content | FR_wheel_joint has 4.7% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RL_calf_joint peaks at 17148 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 6.00 m/s, achieved 2.54 m/s (mean error 3.46 m/s) |

## Totals

- peak mechanical power: 427 W
- mean mechanical power: 294 W
- mechanical energy: 3534 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 4.3 N.m | 11% | 0.0% | 0.4 rad/s | 2% | 768 mrad | 184 |
| FL_thigh_joint | 10.0 N.m | 25% | 0.0% | 1.1 rad/s | 6% | 1873 mrad | 183 |
| FL_calf_joint | 13.8 N.m | 17% | 0.0% | 3.8 rad/s | 40% | 507 mrad | 806 |
| FL_wheel_joint | 3.2 N.m | 23% | 0.0% | 33.5 rad/s | 74% | n/a | 36 |
| FR_hip_joint | 3.3 N.m | 8% | 0.0% | 0.4 rad/s | 2% | 802 mrad | 101 |
| FR_thigh_joint | 6.5 N.m | 16% | 0.0% | 1.1 rad/s | 6% | 1881 mrad | 159 |
| FR_calf_joint | 10.4 N.m | 13% | 0.0% | 3.8 rad/s | 39% | 506 mrad | 824 |
| FR_wheel_joint | 2.7 N.m | 19% | 0.0% | 33.8 rad/s | 75% | n/a | 35 |
| RL_hip_joint | 16.3 N.m | 41% | 0.0% | 0.4 rad/s | 2% | 628 mrad | 2865 |
| RL_thigh_joint | 8.2 N.m | 21% | 0.0% | 1.4 rad/s | 8% | 1575 mrad | 334 |
| RL_calf_joint | 26.8 N.m | 33% | 0.0% | 3.4 rad/s | 35% | 448 mrad | 4156 |
| RL_wheel_joint | 5.0 N.m | 36% | 0.0% | 34.7 rad/s | 77% | n/a | 101 |
| RR_hip_joint | 10.1 N.m | 25% | 0.0% | 0.4 rad/s | 2% | 797 mrad | 1106 |
| RR_thigh_joint | 11.2 N.m | 28% | 0.0% | 1.3 rad/s | 7% | 1622 mrad | 848 |
| RR_calf_joint | 25.6 N.m | 32% | 0.0% | 3.4 rad/s | 35% | 446 mrad | 6169 |
| RR_wheel_joint | 4.3 N.m | 31% | 0.0% | 34.5 rad/s | 77% | n/a | 103 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 146 N | 0.5 | 62% | 648.6 N.s | 51 N | 0% of stance | n/a |
| FR_wheel_collision | 134 N | 0.4 | 60% | 625.8 N.s | 22 N | 0% of stance | n/a |
| RL_wheel_collision | 164 N | 0.5 | 75% | 1284.3 N.s | 37 N | 0% of stance | n/a |
| RR_wheel_collision | 162 N | 0.5 | 81% | 1411.1 N.s | 28 N | 0% of stance | n/a |

- flight phase (no foot loaded): 1.0% of the run
- mean total normal force: 1.02 x body weight

## Efficiency

- distance: 30.5 m, mechanical energy 3534 J
- mechanical cost of transport: 0.359 (E / (m g d))
- specific energy: 3.52 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 5040 | 146 N | 92 N | 196023 N/s |
| FR_wheel_collision | 5064 | 134 N | 93 N | 200976 N/s |
| RL_wheel_collision | 4122 | 164 N | 149 N | 326578 N/s |
| RR_wheel_collision | 3171 | 162 N | 153 N | 318982 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_flat.xml`
- cmd_vel: `[8.0, 0.0, 0.0]`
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
- duration: 35.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| PASS | Actuator saturation | worst joint FL_hip_joint spends 0.0% of the run on the torque-speed bound (peak unmet 0.0 N.m) |
| PASS | Joint speed vs no-load speed | RL_wheel_joint peaks at 34.7 rad/s = 77% of its 45.00 rad/s no-load speed |
| PASS | Joint-limit margin | RR_calf_joint comes within 445 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | RL_wheel_joint peaks at 4.7 N.m = 34% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 7.5) |
| PASS | Peak contact force | RL_wheel_collision peaks at 155 N = 0.5 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.02 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| PASS | Torque spectral content | RR_wheel_joint has 3.4% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RL_calf_joint peaks at 16443 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 8.00 m/s, achieved 2.65 m/s (mean error 5.35 m/s) |

## Totals

- peak mechanical power: 424 W
- mean mechanical power: 294 W
- mechanical energy: 10279 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 6.4 N.m | 16% | 0.0% | 0.3 rad/s | 1% | 711 mrad | 1310 |
| FL_thigh_joint | 10.5 N.m | 26% | 0.0% | 1.0 rad/s | 5% | 1884 mrad | 359 |
| FL_calf_joint | 16.1 N.m | 20% | 0.0% | 3.7 rad/s | 39% | 511 mrad | 3585 |
| FL_wheel_joint | 3.3 N.m | 23% | 0.0% | 33.0 rad/s | 73% | n/a | 91 |
| FR_hip_joint | 4.5 N.m | 11% | 0.0% | 0.3 rad/s | 1% | 773 mrad | 512 |
| FR_thigh_joint | 7.8 N.m | 20% | 0.0% | 1.0 rad/s | 5% | 1889 mrad | 536 |
| FR_calf_joint | 13.3 N.m | 17% | 0.0% | 3.7 rad/s | 39% | 509 mrad | 4490 |
| FR_wheel_joint | 2.9 N.m | 21% | 0.0% | 32.9 rad/s | 73% | n/a | 86 |
| RL_hip_joint | 11.1 N.m | 28% | 0.0% | 0.3 rad/s | 1% | 733 mrad | 3766 |
| RL_thigh_joint | 8.9 N.m | 22% | 0.0% | 1.2 rad/s | 6% | 1661 mrad | 1206 |
| RL_calf_joint | 24.2 N.m | 30% | 0.0% | 3.4 rad/s | 35% | 446 mrad | 10790 |
| RL_wheel_joint | 4.7 N.m | 34% | 0.0% | 34.7 rad/s | 77% | n/a | 276 |
| RR_hip_joint | 8.1 N.m | 20% | 0.0% | 0.3 rad/s | 1% | 806 mrad | 2116 |
| RR_thigh_joint | 10.4 N.m | 26% | 0.0% | 1.2 rad/s | 6% | 1689 mrad | 2436 |
| RR_calf_joint | 23.1 N.m | 29% | 0.0% | 3.4 rad/s | 36% | 445 mrad | 12945 |
| RR_wheel_joint | 4.2 N.m | 30% | 0.0% | 34.5 rad/s | 77% | n/a | 281 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 145 N | 0.4 | 64% | 2250.0 N.s | 36 N | 0% of stance | n/a |
| FR_wheel_collision | 143 N | 0.4 | 64% | 2217.9 N.s | 38 N | 0% of stance | n/a |
| RL_wheel_collision | 155 N | 0.5 | 75% | 3476.2 N.s | 34 N | 0% of stance | n/a |
| RR_wheel_collision | 150 N | 0.5 | 77% | 3542.9 N.s | 29 N | 0% of stance | n/a |

- flight phase (no foot loaded): 0.8% of the run
- mean total normal force: 1.02 x body weight

## Efficiency

- distance: 92.8 m, mechanical energy 10279 J
- mechanical cost of transport: 0.343 (E / (m g d))
- specific energy: 3.37 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 15341 | 145 N | 104 N | 219690 N/s |
| FR_wheel_collision | 15269 | 143 N | 104 N | 220446 N/s |
| RL_wheel_collision | 12836 | 155 N | 138 N | 310222 N/s |
| RR_wheel_collision | 11723 | 150 N | 137 N | 289108 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

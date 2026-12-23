# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_flat_mu0.4.xml`
- cmd_vel: `[6.0, 0.0, 0.0]`
- cmd_pose: `[0.0, 0.0, 0.0]`
- has_pose_cmd: `True`
- pose_nominal_height: `0.44049`
- pose_height_is_deviation: `True`
- actuator_model: `auto`
- raw_action_clip: `100.0`
- body_mass: `22.91382075`
- robot_mass: `22.913820750000003`
- spawn: `[0.0, 0.0, 0.45]`
- spawn_yaw: `0.0`
- payload_kg: `0.0`
- payload_com_z: `0.1`
- self_contact_pairs: `{}`
- self_clearance_pair: `FR_calf_collision1 | trunk_collision`
- duration: 12.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint RL_calf_joint spends 42.1% of the run on the torque-speed bound (peak unmet 39.1 N.m) |
| FAIL | Joint speed vs no-load speed | RR_calf_joint peaks at 10.9 rad/s = 115% of its 9.52 rad/s no-load speed |
| FAIL | Joint-limit margin | RL_calf_joint comes within -70 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FL_thigh_joint peaks at 40.0 N.m = 100% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 7.9) |
| PASS | Peak contact force | RR_wheel_collision peaks at 557 N = 2.5 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | RR_wheel_joint has 16.9% of its torque power above the 25 Hz control Nyquist (dominant 5 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RL_calf_joint peaks at 84289 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| WARN | Forward-velocity tracking | commanded 6.00 m/s, achieved 4.63 m/s (mean error 1.37 m/s) |

## Totals

- peak mechanical power: 2132 W
- mean mechanical power: 765 W
- mechanical energy: 9182 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 10.0 N.m | 25% | 0.0% | 2.0 rad/s | 10% | 724 mrad | 250 |
| FL_thigh_joint | 40.0 N.m | 100% | 6.7% | 8.9 rad/s | 47% | 1527 mrad | 4596 |
| FL_calf_joint | 58.1 N.m | 73% | 35.2% | 9.8 rad/s | 103% | 327 mrad | 5368 |
| FL_wheel_joint | 9.1 N.m | 65% | 21.9% | 35.6 rad/s | 79% | n/a | 136 |
| FR_hip_joint | 9.8 N.m | 25% | 0.0% | 1.9 rad/s | 10% | 731 mrad | 246 |
| FR_thigh_joint | 40.0 N.m | 100% | 6.8% | 8.9 rad/s | 47% | 1525 mrad | 4579 |
| FR_calf_joint | 57.8 N.m | 72% | 35.6% | 9.8 rad/s | 103% | 331 mrad | 5345 |
| FR_wheel_joint | 9.2 N.m | 66% | 22.1% | 35.7 rad/s | 79% | n/a | 136 |
| RL_hip_joint | 13.4 N.m | 33% | 0.0% | 2.1 rad/s | 11% | 718 mrad | 313 |
| RL_thigh_joint | 33.1 N.m | 83% | 0.0% | 6.9 rad/s | 36% | 1590 mrad | 4007 |
| RL_calf_joint | 54.8 N.m | 68% | 42.1% | 10.9 rad/s | 115% | -70 mrad | 4368 |
| RL_wheel_joint | 14.0 N.m | 100% | 23.0% | 33.2 rad/s | 74% | n/a | 251 |
| RR_hip_joint | 13.4 N.m | 33% | 0.0% | 2.1 rad/s | 11% | 719 mrad | 316 |
| RR_thigh_joint | 33.0 N.m | 83% | 0.0% | 7.0 rad/s | 37% | 1589 mrad | 3977 |
| RR_calf_joint | 54.3 N.m | 68% | 41.7% | 10.9 rad/s | 115% | -66 mrad | 4366 |
| RR_wheel_joint | 14.0 N.m | 100% | 23.2% | 33.1 rad/s | 73% | n/a | 251 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 542 N | 2.4 | 29% | 692.3 N.s | 82 N | 0% of stance | n/a |
| FR_wheel_collision | 543 N | 2.4 | 29% | 688.1 N.s | 80 N | 0% of stance | n/a |
| RL_wheel_collision | 548 N | 2.4 | 27% | 660.0 N.s | 79 N | 0% of stance | n/a |
| RR_wheel_collision | 557 N | 2.5 | 27% | 666.7 N.s | 77 N | 0% of stance | n/a |

- flight phase (no foot loaded): 33.6% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 55.6 m, mechanical energy 9182 J
- mechanical cost of transport: 0.735 (E / (m g d))
- specific energy: 7.21 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1263 | 542 N | 119 N | 454437 N/s |
| FR_wheel_collision | 1181 | 543 N | 121 N | 383839 N/s |
| RL_wheel_collision | 933 | 548 N | 124 N | 369572 N/s |
| RR_wheel_collision | 917 | 557 N | 124 N | 401848 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

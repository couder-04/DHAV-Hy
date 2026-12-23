# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_flat.xml`
- cmd_vel: `[6.0, 0.0, 0.5]`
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
- self_clearance_pair: `FL_calf_collision1 | trunk_collision`
- duration: 12.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint RR_calf_joint spends 45.2% of the run on the torque-speed bound (peak unmet 54.7 N.m) |
| FAIL | Joint speed vs no-load speed | RL_calf_joint peaks at 11.3 rad/s = 119% of its 9.52 rad/s no-load speed |
| FAIL | Joint-limit margin | RL_calf_joint comes within -84 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FR_thigh_joint peaks at 40.0 N.m = 100% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 8.6) |
| PASS | Peak contact force | RR_wheel_collision peaks at 649 N = 2.9 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | RR_wheel_joint has 17.0% of its torque power above the 25 Hz control Nyquist (dominant 5 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FR_calf_joint peaks at 103459 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 6.00 m/s, achieved 4.30 m/s (mean error 1.70 m/s) |

## Totals

- peak mechanical power: 2098 W
- mean mechanical power: 718 W
- mechanical energy: 8614 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 13.5 N.m | 34% | 0.0% | 2.3 rad/s | 12% | 686 mrad | 407 |
| FL_thigh_joint | 36.3 N.m | 91% | 0.9% | 7.7 rad/s | 41% | 1431 mrad | 2746 |
| FL_calf_joint | 54.4 N.m | 68% | 36.4% | 9.8 rad/s | 103% | 495 mrad | 4652 |
| FL_wheel_joint | 8.6 N.m | 62% | 17.7% | 35.7 rad/s | 79% | n/a | 120 |
| FR_hip_joint | 9.8 N.m | 25% | 0.0% | 1.7 rad/s | 9% | 741 mrad | 212 |
| FR_thigh_joint | 40.0 N.m | 100% | 5.0% | 7.1 rad/s | 37% | 1575 mrad | 5148 |
| FR_calf_joint | 62.6 N.m | 78% | 38.4% | 10.1 rad/s | 106% | 291 mrad | 5827 |
| FR_wheel_joint | 8.2 N.m | 59% | 22.5% | 35.1 rad/s | 78% | n/a | 150 |
| RL_hip_joint | 11.8 N.m | 29% | 0.0% | 2.0 rad/s | 11% | 666 mrad | 381 |
| RL_thigh_joint | 40.0 N.m | 100% | 0.6% | 7.7 rad/s | 40% | 1542 mrad | 3859 |
| RL_calf_joint | 47.5 N.m | 59% | 41.7% | 11.3 rad/s | 119% | -84 mrad | 3737 |
| RL_wheel_joint | 14.0 N.m | 100% | 8.6% | 31.0 rad/s | 69% | n/a | 195 |
| RR_hip_joint | 13.5 N.m | 34% | 0.0% | 2.4 rad/s | 13% | 663 mrad | 366 |
| RR_thigh_joint | 39.5 N.m | 99% | 0.9% | 6.6 rad/s | 35% | 1565 mrad | 4055 |
| RR_calf_joint | 53.4 N.m | 67% | 45.2% | 10.7 rad/s | 113% | -50 mrad | 4721 |
| RR_wheel_joint | 14.0 N.m | 100% | 28.6% | 34.2 rad/s | 76% | n/a | 294 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 517 N | 2.3 | 27% | 664.3 N.s | 120 N | 0% of stance | n/a |
| FR_wheel_collision | 557 N | 2.5 | 27% | 724.9 N.s | 97 N | 0% of stance | n/a |
| RL_wheel_collision | 441 N | 2.0 | 26% | 545.6 N.s | 342 N | 0% of stance | n/a |
| RR_wheel_collision | 649 N | 2.9 | 27% | 765.7 N.s | 124 N | 0% of stance | n/a |

- flight phase (no foot loaded): 28.6% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 51.6 m, mechanical energy 8614 J
- mechanical cost of transport: 0.742 (E / (m g d))
- specific energy: 7.28 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 776 | 517 N | 114 N | 422369 N/s |
| FR_wheel_collision | 820 | 557 N | 138 N | 449949 N/s |
| RL_wheel_collision | 578 | 441 N | 151 N | 874235 N/s |
| RR_wheel_collision | 564 | 649 N | 149 N | 312661 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_flat.xml`
- cmd_vel: `[0.0, 0.0, 0.0]`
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
- push: `{'force_n': 250.0, 'dir': [0.0, 1.0, 0.0], 'start_s': 4.0, 'dur_s': 0.1}`
- self_contact_pairs: `{}`
- self_clearance_pair: `FR_calf_collision1 | trunk_collision`
- duration: 8.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| PASS | Actuator saturation | worst joint FL_hip_joint spends 0.0% of the run on the torque-speed bound (peak unmet 0.0 N.m) |
| PASS | Joint speed vs no-load speed | FR_calf_joint peaks at 6.5 rad/s = 68% of its 9.52 rad/s no-load speed |
| PASS | Joint-limit margin | FR_calf_joint comes within 353 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | FL_hip_joint peaks at 18.0 N.m = 45% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 2.6) |
| PASS | Peak contact force | FR_wheel_collision peaks at 175 N = 0.8 body weights |
| PASS | Foot slip | RL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | RL_wheel_joint has 5.4% of its torque power above the 25 Hz control Nyquist (dominant 2 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FL_calf_joint peaks at 17320 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 0.00 m/s, achieved -0.00 m/s (mean error 0.00 m/s) |

## Totals

- peak mechanical power: 104 W
- mean mechanical power: 6 W
- mechanical energy: 50 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 18.0 N.m | 45% | 0.0% | 2.1 rad/s | 11% | 576 mrad | 69 |
| FL_thigh_joint | 14.4 N.m | 36% | 0.0% | 2.0 rad/s | 10% | 1815 mrad | 30 |
| FL_calf_joint | 21.2 N.m | 26% | 0.0% | 5.5 rad/s | 57% | 500 mrad | 415 |
| FL_wheel_joint | 2.8 N.m | 20% | 0.0% | 5.0 rad/s | 11% | n/a | 5 |
| FR_hip_joint | 8.5 N.m | 21% | 0.0% | 1.8 rad/s | 9% | 759 mrad | 31 |
| FR_thigh_joint | 7.7 N.m | 19% | 0.0% | 2.6 rad/s | 14% | 1602 mrad | 34 |
| FR_calf_joint | 12.5 N.m | 16% | 0.0% | 6.5 rad/s | 68% | 353 mrad | 306 |
| FR_wheel_joint | 2.5 N.m | 18% | 0.0% | 2.5 rad/s | 6% | n/a | 4 |
| RL_hip_joint | 12.9 N.m | 32% | 0.0% | 1.9 rad/s | 10% | 686 mrad | 34 |
| RL_thigh_joint | 5.3 N.m | 13% | 0.0% | 1.4 rad/s | 7% | 1603 mrad | 18 |
| RL_calf_joint | 24.0 N.m | 30% | 0.0% | 3.9 rad/s | 41% | 447 mrad | 381 |
| RL_wheel_joint | 1.6 N.m | 12% | 0.0% | 4.0 rad/s | 9% | n/a | 1 |
| RR_hip_joint | 7.5 N.m | 19% | 0.0% | 2.3 rad/s | 12% | 708 mrad | 18 |
| RR_thigh_joint | 6.4 N.m | 16% | 0.0% | 2.3 rad/s | 12% | 1625 mrad | 16 |
| RR_calf_joint | 20.9 N.m | 26% | 0.0% | 4.9 rad/s | 52% | 430 mrad | 285 |
| RR_wheel_joint | 2.6 N.m | 18% | 0.0% | 4.8 rad/s | 11% | n/a | 1 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 153 N | 0.7 | 98% | 489.8 N.s | 60 N | 0% of stance | n/a |
| FR_wheel_collision | 175 N | 0.8 | 93% | 452.3 N.s | 31 N | 0% of stance | n/a |
| RL_wheel_collision | 166 N | 0.7 | 98% | 453.9 N.s | 83 N | 0% of stance | n/a |
| RR_wheel_collision | 154 N | 0.7 | 93% | 402.3 N.s | 57 N | 0% of stance | n/a |

- flight phase (no foot loaded): 0.3% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 0.1 m, mechanical energy 50 J
- mechanical cost of transport: 3.285 (E / (m g d))
- specific energy: 32.23 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 6 | 153 N | 130 N | 167353 N/s |
| FR_wheel_collision | 3 | 175 N | 144 N | 65965 N/s |
| RL_wheel_collision | 4 | 164 N | 145 N | 209658 N/s |
| RR_wheel_collision | 3 | 154 N | 130 N | 70141 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

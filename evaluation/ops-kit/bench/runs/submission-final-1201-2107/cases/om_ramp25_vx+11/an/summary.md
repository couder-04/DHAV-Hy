# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_ramp_25deg.xml`
- cmd_vel: `[11.0, 0.0, 0.0]`
- cmd_pose: `[0.0, 0.0, 0.0]`
- has_pose_cmd: `True`
- pose_nominal_height: `0.44049`
- pose_height_is_deviation: `True`
- actuator_model: `auto`
- raw_action_clip: `100.0`
- body_mass: `22.91382075`
- robot_mass: `22.913820750000003`
- spawn: `[15.59461680554975, 0.0, 0.45]`
- spawn_yaw: `0.0`
- scenario: `{'family': 'ramp', 'ramp_deg': 25.0, 'attitude_ref_pitch_abs_rad': 0.4363323129985824}`
- payload_kg: `0.0`
- payload_com_z: `0.1`
- self_contact_pairs: `{}`
- self_clearance_pair: `None`
- duration: 10.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| PASS | Actuator saturation | worst joint FL_hip_joint spends 0.0% of the run on the torque-speed bound (peak unmet 0.0 N.m) |
| PASS | Joint speed vs no-load speed | FR_wheel_joint peaks at 33.7 rad/s = 75% of its 45.00 rad/s no-load speed |
| PASS | Joint-limit margin | RL_calf_joint comes within 350 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | RL_wheel_joint peaks at 6.5 N.m = 46% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 7.2) |
| PASS | Peak contact force | RL_wheel_collision peaks at 220 N = 1.0 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 0.92 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| PASS | Torque spectral content | FL_thigh_joint has 1.7% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FR_thigh_joint peaks at 15986 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 11.00 m/s, achieved 0.17 m/s (mean error 10.83 m/s) |

## Totals

- peak mechanical power: 466 W
- mean mechanical power: 165 W
- mechanical energy: 1652 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 1.7 N.m | 4% | 0.0% | 0.2 rad/s | 1% | 799 mrad | 11 |
| FL_thigh_joint | 11.4 N.m | 28% | 0.0% | 1.6 rad/s | 8% | 1824 mrad | 314 |
| FL_calf_joint | 9.2 N.m | 11% | 0.0% | 2.8 rad/s | 30% | 469 mrad | 338 |
| FL_wheel_joint | 3.2 N.m | 23% | 0.0% | 33.6 rad/s | 75% | n/a | 32 |
| FR_hip_joint | 1.8 N.m | 4% | 0.0% | 0.2 rad/s | 1% | 798 mrad | 11 |
| FR_thigh_joint | 11.4 N.m | 28% | 0.0% | 1.6 rad/s | 8% | 1824 mrad | 318 |
| FR_calf_joint | 9.2 N.m | 11% | 0.0% | 2.8 rad/s | 30% | 469 mrad | 342 |
| FR_wheel_joint | 3.2 N.m | 23% | 0.0% | 33.7 rad/s | 75% | n/a | 33 |
| RL_hip_joint | 12.9 N.m | 32% | 0.0% | 0.5 rad/s | 3% | 610 mrad | 295 |
| RL_thigh_joint | 12.8 N.m | 32% | 0.0% | 1.2 rad/s | 6% | 1630 mrad | 542 |
| RL_calf_joint | 21.3 N.m | 27% | 0.0% | 6.7 rad/s | 70% | 350 mrad | 2363 |
| RL_wheel_joint | 6.5 N.m | 46% | 0.0% | 24.8 rad/s | 55% | n/a | 134 |
| RR_hip_joint | 12.9 N.m | 32% | 0.0% | 0.5 rad/s | 3% | 608 mrad | 293 |
| RR_thigh_joint | 12.9 N.m | 32% | 0.0% | 1.2 rad/s | 6% | 1630 mrad | 539 |
| RR_calf_joint | 21.4 N.m | 27% | 0.0% | 6.7 rad/s | 70% | 350 mrad | 2366 |
| RR_wheel_joint | 6.5 N.m | 46% | 0.0% | 24.8 rad/s | 55% | n/a | 134 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 94 N | 0.4 | 49% | 247.7 N.s | 71 N | 0% of stance | n/a |
| FR_wheel_collision | 94 N | 0.4 | 50% | 251.0 N.s | 71 N | 0% of stance | n/a |
| RL_wheel_collision | 220 N | 1.0 | 77% | 782.5 N.s | 81 N | 0% of stance | n/a |
| RR_wheel_collision | 220 N | 1.0 | 77% | 780.5 N.s | 81 N | 0% of stance | n/a |

- flight phase (no foot loaded): 2.3% of the run
- mean total normal force: 0.92 x body weight

## Efficiency

- distance: 10.1 m, mechanical energy 1652 J
- mechanical cost of transport: 0.728 (E / (m g d))
- specific energy: 7.14 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 3646 | 94 N | 57 N | 159718 N/s |
| FR_wheel_collision | 3594 | 94 N | 56 N | 163969 N/s |
| RL_wheel_collision | 3113 | 220 N | 113 N | 272157 N/s |
| RR_wheel_collision | 3133 | 220 N | 113 N | 274492 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

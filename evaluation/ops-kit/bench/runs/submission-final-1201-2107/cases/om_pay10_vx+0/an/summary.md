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
| PASS | Joint speed vs no-load speed | FL_calf_joint peaks at 3.9 rad/s = 41% of its 9.52 rad/s no-load speed |
| PASS | Joint-limit margin | RR_calf_joint comes within 449 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | FL_calf_joint peaks at 17.2 N.m = 21% of its 80 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 1.3) |
| PASS | Peak contact force | FL_wheel_collision peaks at 163 N = 0.5 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | FL_hip_joint has 18.8% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RR_calf_joint peaks at 14036 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 0.00 m/s, achieved -0.00 m/s (mean error 0.00 m/s) |

## Totals

- peak mechanical power: 93 W
- mean mechanical power: 1 W
- mechanical energy: 14 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 3.6 N.m | 9% | 0.0% | 0.3 rad/s | 1% | 811 mrad | 124 |
| FL_thigh_joint | 1.9 N.m | 5% | 0.0% | 1.3 rad/s | 7% | 1881 mrad | 8 |
| FL_calf_joint | 17.2 N.m | 21% | 0.0% | 3.9 rad/s | 41% | 509 mrad | 2086 |
| FL_wheel_joint | 1.1 N.m | 8% | 0.0% | 1.3 rad/s | 3% | n/a | 4 |
| FR_hip_joint | 3.2 N.m | 8% | 0.0% | 0.3 rad/s | 1% | 816 mrad | 10 |
| FR_thigh_joint | 1.8 N.m | 4% | 0.0% | 1.3 rad/s | 7% | 1887 mrad | 13 |
| FR_calf_joint | 13.6 N.m | 17% | 0.0% | 3.9 rad/s | 41% | 508 mrad | 1280 |
| FR_wheel_joint | 1.2 N.m | 8% | 0.0% | 1.2 rad/s | 3% | n/a | 10 |
| RL_hip_joint | 3.6 N.m | 9% | 0.0% | 0.3 rad/s | 1% | 813 mrad | 98 |
| RL_thigh_joint | 2.8 N.m | 7% | 0.0% | 1.3 rad/s | 7% | 1695 mrad | 33 |
| RL_calf_joint | 11.7 N.m | 15% | 0.0% | 3.0 rad/s | 31% | 451 mrad | 966 |
| RL_wheel_joint | 1.1 N.m | 8% | 0.0% | 1.1 rad/s | 2% | n/a | 2 |
| RR_hip_joint | 1.9 N.m | 5% | 0.0% | 0.3 rad/s | 1% | 816 mrad | 30 |
| RR_thigh_joint | 2.6 N.m | 6% | 0.0% | 1.3 rad/s | 7% | 1705 mrad | 13 |
| RR_calf_joint | 8.9 N.m | 11% | 0.0% | 3.0 rad/s | 32% | 449 mrad | 593 |
| RR_wheel_joint | 1.1 N.m | 8% | 0.0% | 1.2 rad/s | 3% | n/a | 3 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 163 N | 0.5 | 100% | 1191.4 N.s | 31 N | 0% of stance | n/a |
| FR_wheel_collision | 155 N | 0.5 | 100% | 1004.7 N.s | 36 N | 0% of stance | n/a |
| RL_wheel_collision | 139 N | 0.4 | 100% | 926.3 N.s | 20 N | 0% of stance | n/a |
| RR_wheel_collision | 132 N | 0.4 | 100% | 752.0 N.s | 20 N | 0% of stance | n/a |

- flight phase (no foot loaded): 0.2% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 0.0 m, mechanical energy 14 J
- mechanical cost of transport: 5.595 (E / (m g d))
- specific energy: 54.89 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1 | 163 N | 163 N | 74884 N/s |
| FR_wheel_collision | 1 | 155 N | 155 N | 74338 N/s |
| RL_wheel_collision | 1 | 139 N | 139 N | 69557 N/s |
| RR_wheel_collision | 1 | 132 N | 132 N | 68557 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

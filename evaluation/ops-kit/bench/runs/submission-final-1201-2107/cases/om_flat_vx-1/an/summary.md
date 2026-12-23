# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_flat.xml`
- cmd_vel: `[-1.0, 0.0, 0.0]`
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
- self_clearance_pair: `None`
- duration: 12.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| PASS | Actuator saturation | worst joint FL_hip_joint spends 0.0% of the run on the torque-speed bound (peak unmet 0.0 N.m) |
| PASS | Joint speed vs no-load speed | FL_calf_joint peaks at 4.3 rad/s = 45% of its 9.52 rad/s no-load speed |
| PASS | Joint-limit margin | RR_calf_joint comes within 456 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | FL_wheel_joint peaks at 2.8 N.m = 20% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 1.5) |
| PASS | Peak contact force | FR_wheel_collision peaks at 169 N = 0.8 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.01 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | FR_calf_joint has 12.6% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FL_calf_joint peaks at 11460 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded -1.00 m/s, achieved -0.46 m/s (mean error 0.54 m/s) |

## Totals

- peak mechanical power: 80 W
- mean mechanical power: 21 W
- mechanical energy: 250 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 5.4 N.m | 13% | 0.0% | 0.1 rad/s | 1% | 747 mrad | 226 |
| FL_thigh_joint | 5.5 N.m | 14% | 0.0% | 1.8 rad/s | 9% | 1885 mrad | 33 |
| FL_calf_joint | 8.9 N.m | 11% | 0.0% | 4.3 rad/s | 45% | 497 mrad | 398 |
| FL_wheel_joint | 2.8 N.m | 20% | 0.0% | 5.9 rad/s | 13% | n/a | 22 |
| FR_hip_joint | 5.4 N.m | 13% | 0.0% | 0.1 rad/s | 1% | 747 mrad | 226 |
| FR_thigh_joint | 5.5 N.m | 14% | 0.0% | 1.8 rad/s | 9% | 1885 mrad | 33 |
| FR_calf_joint | 8.9 N.m | 11% | 0.0% | 4.3 rad/s | 45% | 497 mrad | 399 |
| FR_wheel_joint | 2.8 N.m | 20% | 0.0% | 5.9 rad/s | 13% | n/a | 22 |
| RL_hip_joint | 3.1 N.m | 8% | 0.0% | 0.0 rad/s | 0% | 782 mrad | 85 |
| RL_thigh_joint | 4.4 N.m | 11% | 0.0% | 1.4 rad/s | 7% | 1706 mrad | 9 |
| RL_calf_joint | 4.8 N.m | 6% | 0.0% | 2.5 rad/s | 27% | 456 mrad | 249 |
| RL_wheel_joint | 2.2 N.m | 16% | 0.0% | 5.6 rad/s | 12% | n/a | 4 |
| RR_hip_joint | 3.1 N.m | 8% | 0.0% | 0.0 rad/s | 0% | 782 mrad | 85 |
| RR_thigh_joint | 4.4 N.m | 11% | 0.0% | 1.4 rad/s | 7% | 1706 mrad | 9 |
| RR_calf_joint | 4.8 N.m | 6% | 0.0% | 2.5 rad/s | 27% | 456 mrad | 249 |
| RR_wheel_joint | 2.2 N.m | 16% | 0.0% | 5.6 rad/s | 12% | n/a | 4 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 169 N | 0.8 | 97% | 751.9 N.s | 26 N | 0% of stance | n/a |
| FR_wheel_collision | 169 N | 0.8 | 97% | 750.7 N.s | 26 N | 0% of stance | n/a |
| RL_wheel_collision | 119 N | 0.5 | 95% | 613.6 N.s | 28 N | 0% of stance | n/a |
| RR_wheel_collision | 119 N | 0.5 | 94% | 613.2 N.s | 28 N | 0% of stance | n/a |

- flight phase (no foot loaded): 0.2% of the run
- mean total normal force: 1.01 x body weight

## Efficiency

- distance: 5.5 m, mechanical energy 250 J
- mechanical cost of transport: 0.203 (E / (m g d))
- specific energy: 1.99 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 712 | 169 N | 67 N | 135317 N/s |
| FR_wheel_collision | 750 | 169 N | 67 N | 135742 N/s |
| RL_wheel_collision | 1226 | 119 N | 56 N | 115650 N/s |
| RR_wheel_collision | 1245 | 119 N | 56 N | 115427 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

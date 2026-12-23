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
- body_mass: `22.91382075`
- robot_mass: `22.913820750000003`
- spawn: `[0.0, 0.0, 0.45]`
- spawn_yaw: `0.0`
- payload_kg: `0.0`
- payload_com_z: `0.1`
- self_contact_pairs: `{}`
- self_clearance_pair: `FL_calf_collision1 | trunk_collision`
- duration: 30.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint RL_calf_joint spends 52.3% of the run on the torque-speed bound (peak unmet 40.9 N.m) |
| FAIL | Joint speed vs no-load speed | RL_calf_joint peaks at 10.9 rad/s = 115% of its 9.52 rad/s no-load speed |
| FAIL | Joint-limit margin | RR_calf_joint comes within -73 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FL_thigh_joint peaks at 40.0 N.m = 100% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 7.9) |
| PASS | Peak contact force | FL_wheel_collision peaks at 561 N = 2.5 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | RR_wheel_joint has 17.2% of its torque power above the 25 Hz control Nyquist (dominant 5 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FR_calf_joint peaks at 90516 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| PASS | Forward-velocity tracking | commanded 6.00 m/s, achieved 5.77 m/s (mean error 0.23 m/s) |

## Totals

- peak mechanical power: 2129 W
- mean mechanical power: 913 W
- mechanical energy: 27392 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 10.0 N.m | 25% | 0.0% | 1.8 rad/s | 10% | 707 mrad | 644 |
| FL_thigh_joint | 40.0 N.m | 100% | 11.2% | 9.3 rad/s | 49% | 1512 mrad | 15936 |
| FL_calf_joint | 58.7 N.m | 73% | 44.8% | 9.7 rad/s | 102% | 325 mrad | 16385 |
| FL_wheel_joint | 9.2 N.m | 66% | 23.9% | 35.7 rad/s | 79% | n/a | 368 |
| FR_hip_joint | 10.0 N.m | 25% | 0.0% | 1.8 rad/s | 9% | 717 mrad | 643 |
| FR_thigh_joint | 40.0 N.m | 100% | 11.2% | 9.2 rad/s | 49% | 1513 mrad | 15922 |
| FR_calf_joint | 58.7 N.m | 73% | 44.8% | 9.7 rad/s | 102% | 326 mrad | 16388 |
| FR_wheel_joint | 9.2 N.m | 66% | 24.0% | 35.7 rad/s | 79% | n/a | 369 |
| RL_hip_joint | 13.4 N.m | 34% | 0.0% | 2.1 rad/s | 11% | 702 mrad | 928 |
| RL_thigh_joint | 33.2 N.m | 83% | 0.0% | 7.1 rad/s | 37% | 1590 mrad | 13010 |
| RL_calf_joint | 54.7 N.m | 68% | 52.3% | 10.9 rad/s | 115% | -70 mrad | 12670 |
| RL_wheel_joint | 14.0 N.m | 100% | 29.2% | 33.0 rad/s | 73% | n/a | 747 |
| RR_hip_joint | 13.4 N.m | 33% | 0.0% | 2.1 rad/s | 11% | 693 mrad | 931 |
| RR_thigh_joint | 33.2 N.m | 83% | 0.0% | 7.1 rad/s | 37% | 1588 mrad | 13000 |
| RR_calf_joint | 54.8 N.m | 69% | 52.2% | 10.9 rad/s | 115% | -73 mrad | 12637 |
| RR_wheel_joint | 14.0 N.m | 100% | 29.0% | 33.0 rad/s | 73% | n/a | 745 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 561 N | 2.5 | 22% | 1743.5 N.s | 117 N | 0% of stance | n/a |
| FR_wheel_collision | 559 N | 2.5 | 22% | 1748.2 N.s | 117 N | 0% of stance | n/a |
| RL_wheel_collision | 559 N | 2.5 | 20% | 1623.0 N.s | 104 N | 0% of stance | n/a |
| RR_wheel_collision | 558 N | 2.5 | 20% | 1614.1 N.s | 106 N | 0% of stance | n/a |

- flight phase (no foot loaded): 42.5% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 173.2 m, mechanical energy 27392 J
- mechanical cost of transport: 0.704 (E / (m g d))
- specific energy: 6.90 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1456 | 561 N | 144 N | 468935 N/s |
| FR_wheel_collision | 1364 | 559 N | 147 N | 397564 N/s |
| RL_wheel_collision | 1084 | 559 N | 153 N | 373114 N/s |
| RR_wheel_collision | 1146 | 558 N | 151 N | 332043 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

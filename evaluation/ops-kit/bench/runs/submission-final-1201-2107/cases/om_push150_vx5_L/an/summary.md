# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_flat.xml`
- cmd_vel: `[5.0, 0.0, 0.0]`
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
- push: `{'force_n': 150.0, 'dir': [0.0, 1.0, 0.0], 'start_s': 6.0, 'dur_s': 0.15}`
- self_contact_pairs: `{}`
- self_clearance_pair: `FL_calf_collision1 | trunk_collision`
- duration: 10.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint RL_calf_joint spends 29.6% of the run on the torque-speed bound (peak unmet 42.2 N.m) |
| FAIL | Joint speed vs no-load speed | RR_calf_joint peaks at 10.7 rad/s = 112% of its 9.52 rad/s no-load speed |
| FAIL | Joint-limit margin | RR_calf_joint comes within -63 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | RL_wheel_joint peaks at 14.0 N.m = 100% of its 14 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 7.5) |
| PASS | Peak contact force | FL_wheel_collision peaks at 577 N = 2.6 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | RR_wheel_joint has 16.2% of its torque power above the 25 Hz control Nyquist (dominant 5 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FL_calf_joint peaks at 89920 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| WARN | Forward-velocity tracking | commanded 5.00 m/s, achieved 3.85 m/s (mean error 1.15 m/s) |

## Totals

- peak mechanical power: 1953 W
- mean mechanical power: 597 W
- mechanical energy: 5975 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 10.1 N.m | 25% | 0.0% | 2.5 rad/s | 13% | 708 mrad | 180 |
| FL_thigh_joint | 39.7 N.m | 99% | 2.6% | 8.4 rad/s | 44% | 1499 mrad | 2675 |
| FL_calf_joint | 70.6 N.m | 88% | 25.5% | 10.3 rad/s | 109% | 334 mrad | 3647 |
| FL_wheel_joint | 8.9 N.m | 63% | 7.6% | 34.0 rad/s | 76% | n/a | 111 |
| FR_hip_joint | 9.4 N.m | 24% | 0.0% | 1.9 rad/s | 10% | 673 mrad | 176 |
| FR_thigh_joint | 39.8 N.m | 100% | 2.1% | 8.4 rad/s | 44% | 1500 mrad | 2616 |
| FR_calf_joint | 52.7 N.m | 66% | 25.0% | 9.6 rad/s | 101% | 313 mrad | 3142 |
| FR_wheel_joint | 8.7 N.m | 62% | 6.0% | 34.0 rad/s | 76% | n/a | 105 |
| RL_hip_joint | 11.9 N.m | 30% | 0.0% | 2.3 rad/s | 12% | 625 mrad | 203 |
| RL_thigh_joint | 33.0 N.m | 82% | 0.0% | 7.0 rad/s | 37% | 1580 mrad | 2515 |
| RL_calf_joint | 52.1 N.m | 65% | 29.6% | 10.7 rad/s | 112% | -48 mrad | 3115 |
| RL_wheel_joint | 14.0 N.m | 100% | 9.4% | 30.5 rad/s | 68% | n/a | 174 |
| RR_hip_joint | 12.8 N.m | 32% | 0.0% | 3.0 rad/s | 16% | 682 mrad | 201 |
| RR_thigh_joint | 33.2 N.m | 83% | 0.0% | 7.2 rad/s | 38% | 1580 mrad | 2732 |
| RR_calf_joint | 52.4 N.m | 66% | 27.6% | 10.7 rad/s | 112% | -63 mrad | 2957 |
| RR_wheel_joint | 14.0 N.m | 100% | 9.8% | 30.5 rad/s | 68% | n/a | 169 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 577 N | 2.6 | 37% | 601.9 N.s | 200 N | 0% of stance | n/a |
| FR_wheel_collision | 513 N | 2.3 | 36% | 559.6 N.s | 101 N | 0% of stance | n/a |
| RL_wheel_collision | 552 N | 2.5 | 33% | 552.7 N.s | 97 N | 0% of stance | n/a |
| RR_wheel_collision | 547 N | 2.4 | 33% | 534.7 N.s | 95 N | 0% of stance | n/a |

- flight phase (no foot loaded): 26.2% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 38.5 m, mechanical energy 5975 J
- mechanical cost of transport: 0.690 (E / (m g d))
- specific energy: 6.77 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1664 | 577 N | 118 N | 411878 N/s |
| FR_wheel_collision | 1628 | 513 N | 119 N | 337769 N/s |
| RL_wheel_collision | 1235 | 552 N | 109 N | 320656 N/s |
| RR_wheel_collision | 1185 | 547 N | 108 N | 418311 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

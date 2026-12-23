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
- push: `{'force_n': 250.0, 'dir': [0.0, -1.0, 0.0], 'start_s': 6.0, 'dur_s': 0.1}`
- self_contact_pairs: `{}`
- self_clearance_pair: `FL_calf_collision1 | trunk_collision`
- duration: 10.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| FAIL | Actuator saturation | worst joint RR_calf_joint spends 36.8% of the run on the torque-speed bound (peak unmet 47.9 N.m) |
| FAIL | Joint speed vs no-load speed | RR_calf_joint peaks at 11.1 rad/s = 117% of its 9.52 rad/s no-load speed |
| FAIL | Joint-limit margin | RR_calf_joint comes within -68 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FL_thigh_joint peaks at 40.0 N.m = 100% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 8.7) |
| PASS | Peak contact force | FR_wheel_collision peaks at 656 N = 2.9 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | RL_wheel_joint has 16.3% of its torque power above the 25 Hz control Nyquist (dominant 5 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | FR_calf_joint peaks at 91437 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 6.00 m/s, achieved 4.35 m/s (mean error 1.65 m/s) |

## Totals

- peak mechanical power: 2182 W
- mean mechanical power: 698 W
- mechanical energy: 6976 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 10.9 N.m | 27% | 0.0% | 2.2 rad/s | 12% | 707 mrad | 194 |
| FL_thigh_joint | 40.0 N.m | 100% | 6.1% | 8.9 rad/s | 47% | 1512 mrad | 3382 |
| FL_calf_joint | 57.7 N.m | 72% | 30.4% | 9.7 rad/s | 102% | 294 mrad | 3672 |
| FL_wheel_joint | 9.2 N.m | 65% | 19.7% | 35.2 rad/s | 78% | n/a | 110 |
| FR_hip_joint | 12.8 N.m | 32% | 0.0% | 2.6 rad/s | 14% | 716 mrad | 203 |
| FR_thigh_joint | 40.0 N.m | 100% | 5.8% | 9.2 rad/s | 48% | 1513 mrad | 3354 |
| FR_calf_joint | 80.0 N.m | 100% | 31.2% | 10.1 rad/s | 106% | 333 mrad | 4241 |
| FR_wheel_joint | 9.4 N.m | 67% | 20.2% | 36.9 rad/s | 82% | n/a | 111 |
| RL_hip_joint | 18.2 N.m | 46% | 0.0% | 3.3 rad/s | 17% | 655 mrad | 262 |
| RL_thigh_joint | 36.3 N.m | 91% | 0.0% | 7.0 rad/s | 37% | 1590 mrad | 2955 |
| RL_calf_joint | 54.4 N.m | 68% | 36.3% | 10.9 rad/s | 114% | -68 mrad | 3281 |
| RL_wheel_joint | 14.0 N.m | 100% | 19.5% | 36.5 rad/s | 81% | n/a | 193 |
| RR_hip_joint | 14.9 N.m | 37% | 0.0% | 2.6 rad/s | 14% | 645 mrad | 249 |
| RR_thigh_joint | 35.0 N.m | 88% | 0.1% | 7.0 rad/s | 37% | 1530 mrad | 2861 |
| RR_calf_joint | 57.9 N.m | 72% | 36.8% | 11.1 rad/s | 117% | -68 mrad | 3521 |
| RR_wheel_joint | 14.0 N.m | 100% | 19.8% | 32.6 rad/s | 73% | n/a | 194 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 543 N | 2.4 | 33% | 542.9 N.s | 104 N | 0% of stance | n/a |
| FR_wheel_collision | 656 N | 2.9 | 34% | 602.5 N.s | 333 N | 0% of stance | n/a |
| RL_wheel_collision | 558 N | 2.5 | 30% | 551.3 N.s | 122 N | 0% of stance | n/a |
| RR_wheel_collision | 552 N | 2.5 | 30% | 558.0 N.s | 149 N | 0% of stance | n/a |

- flight phase (no foot loaded): 30.7% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 43.5 m, mechanical energy 6976 J
- mechanical cost of transport: 0.714 (E / (m g d))
- specific energy: 7.01 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1359 | 543 N | 116 N | 468935 N/s |
| FR_wheel_collision | 1272 | 656 N | 119 N | 532573 N/s |
| RL_wheel_collision | 988 | 558 N | 116 N | 373114 N/s |
| RR_wheel_collision | 1050 | 552 N | 117 N | 332043 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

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
| FAIL | Actuator saturation | worst joint RR_calf_joint spends 55.3% of the run on the torque-speed bound (peak unmet 45.6 N.m) |
| FAIL | Joint speed vs no-load speed | RR_calf_joint peaks at 11.2 rad/s = 118% of its 9.52 rad/s no-load speed |
| FAIL | Joint-limit margin | RR_calf_joint comes within -78 mrad of a hard stop |
| WARN | Peak torque vs continuous limit | FL_thigh_joint peaks at 40.0 N.m = 100% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 8.7) |
| PASS | Peak contact force | FL_wheel_collision peaks at 543 N = 2.4 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | RR_wheel_joint has 17.4% of its torque power above the 25 Hz control Nyquist (dominant 5 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RR_calf_joint peaks at 89244 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 8.00 m/s, achieved 5.88 m/s (mean error 2.12 m/s) |

## Totals

- peak mechanical power: 2137 W
- mean mechanical power: 925 W
- mechanical energy: 27749 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 10.9 N.m | 27% | 0.0% | 1.8 rad/s | 9% | 718 mrad | 782 |
| FL_thigh_joint | 40.0 N.m | 100% | 13.1% | 9.4 rad/s | 49% | 1543 mrad | 15801 |
| FL_calf_joint | 61.2 N.m | 76% | 45.1% | 10.2 rad/s | 107% | 342 mrad | 16814 |
| FL_wheel_joint | 8.7 N.m | 62% | 43.6% | 38.0 rad/s | 84% | n/a | 321 |
| FR_hip_joint | 10.8 N.m | 27% | 0.0% | 2.0 rad/s | 10% | 712 mrad | 782 |
| FR_thigh_joint | 40.0 N.m | 100% | 13.2% | 9.4 rad/s | 49% | 1543 mrad | 15802 |
| FR_calf_joint | 61.2 N.m | 76% | 45.1% | 10.1 rad/s | 106% | 343 mrad | 16790 |
| FR_wheel_joint | 8.7 N.m | 62% | 43.5% | 38.0 rad/s | 84% | n/a | 321 |
| RL_hip_joint | 15.0 N.m | 37% | 0.0% | 2.1 rad/s | 11% | 703 mrad | 1021 |
| RL_thigh_joint | 36.3 N.m | 91% | 0.3% | 7.4 rad/s | 39% | 1605 mrad | 13077 |
| RL_calf_joint | 56.8 N.m | 71% | 55.3% | 11.2 rad/s | 118% | -77 mrad | 13502 |
| RL_wheel_joint | 14.0 N.m | 100% | 33.4% | 36.0 rad/s | 80% | n/a | 678 |
| RR_hip_joint | 15.0 N.m | 38% | 0.0% | 2.2 rad/s | 11% | 692 mrad | 1016 |
| RR_thigh_joint | 36.5 N.m | 91% | 0.3% | 7.4 rad/s | 39% | 1605 mrad | 13135 |
| RR_calf_joint | 56.5 N.m | 71% | 55.3% | 11.2 rad/s | 118% | -78 mrad | 13544 |
| RR_wheel_joint | 14.0 N.m | 100% | 33.4% | 36.0 rad/s | 80% | n/a | 679 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 543 N | 2.4 | 22% | 1743.4 N.s | 100 N | 0% of stance | n/a |
| FR_wheel_collision | 541 N | 2.4 | 22% | 1746.9 N.s | 99 N | 0% of stance | n/a |
| RL_wheel_collision | 541 N | 2.4 | 20% | 1615.8 N.s | 123 N | 0% of stance | n/a |
| RR_wheel_collision | 538 N | 2.4 | 20% | 1616.5 N.s | 125 N | 0% of stance | n/a |

- flight phase (no foot loaded): 47.1% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 176.3 m, mechanical energy 27749 J
- mechanical cost of transport: 0.700 (E / (m g d))
- specific energy: 6.87 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1718 | 543 N | 143 N | 420489 N/s |
| FR_wheel_collision | 1656 | 541 N | 145 N | 506280 N/s |
| RL_wheel_collision | 1310 | 541 N | 146 N | 441752 N/s |
| RR_wheel_collision | 1268 | 538 N | 147 N | 377442 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

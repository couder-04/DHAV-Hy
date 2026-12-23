# sim2sim analysis — dhav1w

**Overall: FAIL**

- policy: `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`
- scene: `/Users/par_04/.cache/xterra_orgm/assets/dhav1w/xmls/orgm_ramp_25deg.xml`
- cmd_vel: `[0.0, 0.0, 0.0]`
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
| PASS | Joint speed vs no-load speed | RL_calf_joint peaks at 6.5 rad/s = 68% of its 9.52 rad/s no-load speed |
| PASS | Joint-limit margin | RL_calf_joint comes within 351 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | FL_thigh_joint peaks at 10.8 N.m = 27% of its 40 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 2.2) |
| PASS | Peak contact force | RL_wheel_collision peaks at 219 N = 1.0 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 0.91 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | FL_wheel_joint has 8.3% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RR_calf_joint peaks at 15703 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 0.00 m/s, achieved 0.00 m/s (mean error 0.00 m/s) |

## Totals

- peak mechanical power: 191 W
- mean mechanical power: 2 W
- mechanical energy: 19 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 1.3 N.m | 3% | 0.0% | 0.2 rad/s | 1% | 830 mrad | 3 |
| FL_thigh_joint | 10.8 N.m | 27% | 0.0% | 1.4 rad/s | 8% | 1830 mrad | 593 |
| FL_calf_joint | 9.7 N.m | 12% | 0.0% | 2.9 rad/s | 30% | 468 mrad | 460 |
| FL_wheel_joint | 2.0 N.m | 14% | 0.0% | 1.6 rad/s | 4% | n/a | 38 |
| FR_hip_joint | 1.3 N.m | 3% | 0.0% | 0.2 rad/s | 1% | 830 mrad | 3 |
| FR_thigh_joint | 10.8 N.m | 27% | 0.0% | 1.4 rad/s | 8% | 1830 mrad | 592 |
| FR_calf_joint | 9.7 N.m | 12% | 0.0% | 2.9 rad/s | 30% | 468 mrad | 460 |
| FR_wheel_joint | 2.0 N.m | 14% | 0.0% | 1.6 rad/s | 4% | n/a | 38 |
| RL_hip_joint | 9.4 N.m | 24% | 0.0% | 0.5 rad/s | 3% | 828 mrad | 673 |
| RL_thigh_joint | 7.9 N.m | 20% | 0.0% | 1.1 rad/s | 6% | 1643 mrad | 142 |
| RL_calf_joint | 18.3 N.m | 23% | 0.0% | 6.5 rad/s | 68% | 351 mrad | 1520 |
| RL_wheel_joint | 2.8 N.m | 20% | 0.0% | 1.2 rad/s | 3% | n/a | 68 |
| RR_hip_joint | 9.4 N.m | 24% | 0.0% | 0.5 rad/s | 3% | 828 mrad | 673 |
| RR_thigh_joint | 7.9 N.m | 20% | 0.0% | 1.1 rad/s | 6% | 1643 mrad | 143 |
| RR_calf_joint | 18.3 N.m | 23% | 0.0% | 6.5 rad/s | 68% | 351 mrad | 1522 |
| RR_wheel_joint | 2.8 N.m | 20% | 0.0% | 1.2 rad/s | 3% | n/a | 68 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 102 N | 0.5 | 99% | 260.9 N.s | 66 N | 0% of stance | n/a |
| FR_wheel_collision | 102 N | 0.5 | 99% | 260.8 N.s | 66 N | 0% of stance | n/a |
| RL_wheel_collision | 219 N | 1.0 | 100% | 757.6 N.s | 75 N | 0% of stance | n/a |
| RR_wheel_collision | 219 N | 1.0 | 100% | 757.7 N.s | 75 N | 0% of stance | n/a |

- flight phase (no foot loaded): 0.3% of the run
- mean total normal force: 0.91 x body weight

## Efficiency

- distance: 0.0 m, mechanical energy 19 J
- mechanical cost of transport: 2.602 (E / (m g d))
- specific energy: 25.53 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 25 | 102 N | 29 N | 57312 N/s |
| FR_wheel_collision | 25 | 102 N | 29 N | 57956 N/s |
| RL_wheel_collision | 1 | 219 N | 219 N | 60603 N/s |
| RR_wheel_collision | 1 | 219 N | 219 N | 60625 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

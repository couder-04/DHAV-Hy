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
- self_contact_pairs: `{}`
- self_clearance_pair: `None`
- duration: 12.00 s

## Hardware constraints

| | check | detail |
|---|---|---|
| PASS | Actuator saturation | worst joint FL_hip_joint spends 0.0% of the run on the torque-speed bound (peak unmet 0.0 N.m) |
| PASS | Joint speed vs no-load speed | FL_calf_joint peaks at 4.0 rad/s = 42% of its 9.52 rad/s no-load speed |
| PASS | Joint-limit margin | RR_calf_joint comes within 447 mrad of a hard stop |
| PASS | Peak torque vs continuous limit | FL_calf_joint peaks at 9.2 N.m = 11% of its 80 N.m limit |
| PASS | Action clip | 0.00% of raw actions sit on the +-100 clip (max |a| = 1.1) |
| PASS | Peak contact force | FL_wheel_collision peaks at 153 N = 0.7 body weights |
| PASS | Foot slip | FL_wheel_collision is on the friction cone for 0% of its stance (mu=0.8) |
| PASS | Support consistency | mean total normal force is 1.00 x body weight (should average ~1.0 in steady locomotion) |
| PASS | Requested vs realised torque | max |tau_app - qfrc_actuator| = 0 N.m on FL_hip_joint; a non-zero gap means the MJCF ctrlrange/actuatorfrcrange disagrees with the deploy actuator model |
| WARN | Torque spectral content | FR_calf_joint has 18.6% of its torque power above the 25 Hz control Nyquist (dominant 0 Hz) -- energy there cannot survive real latency and filtering |
| INFO | Torque slew rate | RR_calf_joint peaks at 13099 N.m/s (no --dtau-limit given, so not graded) |
| PASS | Observation range | index 0 (velocity_commands[0]) sits on its training clip 0.0% of the run; obs at the clip means the network is being driven out of distribution |
| FAIL | Forward-velocity tracking | commanded 0.00 m/s, achieved -0.00 m/s (mean error 0.00 m/s) |

## Totals

- peak mechanical power: 80 W
- mean mechanical power: 0 W
- mechanical energy: 4 J

## Per joint

| joint | peak tau | % of limit | saturated | peak dq | % of no-load | min margin to stop | I2t |
|---|---|---|---|---|---|---|---|
| FL_hip_joint | 3.2 N.m | 8% | 0.0% | 0.1 rad/s | 0% | 836 mrad | 33 |
| FL_thigh_joint | 1.7 N.m | 4% | 0.0% | 1.3 rad/s | 7% | 1911 mrad | 1 |
| FL_calf_joint | 9.2 N.m | 11% | 0.0% | 4.0 rad/s | 42% | 500 mrad | 522 |
| FL_wheel_joint | 0.9 N.m | 6% | 0.0% | 0.8 rad/s | 2% | n/a | 6 |
| FR_hip_joint | 3.2 N.m | 8% | 0.0% | 0.1 rad/s | 0% | 836 mrad | 33 |
| FR_thigh_joint | 1.7 N.m | 4% | 0.0% | 1.3 rad/s | 7% | 1911 mrad | 1 |
| FR_calf_joint | 9.2 N.m | 11% | 0.0% | 4.0 rad/s | 42% | 500 mrad | 522 |
| FR_wheel_joint | 0.9 N.m | 6% | 0.0% | 0.8 rad/s | 2% | n/a | 6 |
| RL_hip_joint | 2.2 N.m | 5% | 0.0% | 0.1 rad/s | 0% | 837 mrad | 10 |
| RL_thigh_joint | 2.6 N.m | 7% | 0.0% | 1.3 rad/s | 7% | 1706 mrad | 14 |
| RL_calf_joint | 7.5 N.m | 9% | 0.0% | 3.1 rad/s | 33% | 447 mrad | 335 |
| RL_wheel_joint | 1.1 N.m | 8% | 0.0% | 1.1 rad/s | 3% | n/a | 1 |
| RR_hip_joint | 2.2 N.m | 5% | 0.0% | 0.1 rad/s | 0% | 837 mrad | 10 |
| RR_thigh_joint | 2.6 N.m | 7% | 0.0% | 1.3 rad/s | 7% | 1706 mrad | 14 |
| RR_calf_joint | 7.5 N.m | 9% | 0.0% | 3.1 rad/s | 33% | 447 mrad | 335 |
| RR_wheel_joint | 1.1 N.m | 8% | 0.0% | 1.1 rad/s | 3% | n/a | 1 |

## Contacts

| foot | peak normal | body wts | duty | impulse | peak tangential | on friction cone | slip |
|---|---|---|---|---|---|---|---|
| FL_wheel_collision | 153 N | 0.7 | 100% | 712.6 N.s | 15 N | 0% of stance | n/a |
| FR_wheel_collision | 153 N | 0.7 | 100% | 712.6 N.s | 15 N | 0% of stance | n/a |
| RL_wheel_collision | 131 N | 0.6 | 100% | 636.1 N.s | 14 N | 0% of stance | n/a |
| RR_wheel_collision | 131 N | 0.6 | 100% | 636.1 N.s | 14 N | 0% of stance | n/a |

- flight phase (no foot loaded): 0.2% of the run
- mean total normal force: 1.00 x body weight

## Efficiency

- distance: 0.0 m, mechanical energy 4 J
- mechanical cost of transport: 2.248 (E / (m g d))
- specific energy: 22.05 J/m/kg
- electrical: kt / winding resistance unknown -- electrical and thermal-loss numbers are NOT computable and are reported as unavailable rather than guessed

## Landings

| foot | landings | peak landing force | mean | peak dF/dt |
|---|---|---|---|---|
| FL_wheel_collision | 1 | 153 N | 153 N | 65962 N/s |
| FR_wheel_collision | 1 | 153 N | 153 N | 65965 N/s |
| RL_wheel_collision | 1 | 131 N | 131 N | 61607 N/s |
| RR_wheel_collision | 1 | 131 N | 131 N | 61609 N/s |

## Rewards

Not recomputed (`--analyze-rewards` not requested).

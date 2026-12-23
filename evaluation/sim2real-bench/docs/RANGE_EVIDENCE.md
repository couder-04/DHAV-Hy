# Evidence for the 44 factor ranges

**Read this first.** This is a check against named sources, not a proof. It shows which ranges sit inside published or measured values for *other* robots and components. It cannot show that the DHAV-Hy will stay inside them: only measurements on this robot can. Every range in `factors.py` stays `source: assumed`.

Tags: **[R]** I opened and read the source text. **[I]** a file from this project, read directly. **[M]** my own arithmetic, with the stated assumption.

Verdicts: **WITHIN** levels lie inside published ranges. **PARTLY** mild levels do, severe ones go beyond. **ABOVE** every level is beyond published values (conservative). **NO SOURCE** I found nothing usable.

Result: WITHIN 7, PARTLY 10, ABOVE 2, NO SOURCE 25 (of 44).

The PDF's 'bench' ranges and 'given' ranges are the origin of many levels. Where the PDF says 'bench' or 'range to be set by a bench test', that range was never measured, so it is not evidence.

| # | Factor | Levels | Verdict | Evidence | Still needed |
|---|---|---|---|---|---|
| 1 | `supply_voltage` | 0.95, 0.85, 0.75, 0.65 x nominal | **PARTLY** | Tan 2018 randomises battery 14.0-16.8 V = 0.83-1.0 of full [R:Tan]. A pack can never exceed its full-charge voltage, and the BMS cutoff bounds it below (3.0 V/cell vs 4.2 V full would be 0.71 [M: assumes LiPo, 3.0 V cutoff, not confirmed for this robot]). 0.95 and 0.85 sit inside Tan's range; 0.75 and 0.65 are below that estimate. | Pack chemistry, cell count, BMS cutoff voltage. This one can have a real hard bound. |
| 2 | `torque_constant` | 0.95, 0.85, 0.75, 0.65 x nominal | **PARTLY** | Tan: motor strength 80-120 % [R:Tan]. 0.95 and 0.85 are inside; 0.75 and 0.65 are beyond that range. No verified figure for magnet or winding temperature effects. | Kt from the motor datasheet at winding temperature; torque-stand measurement. |
| 3 | `leg_kp` | 0.9, 0.75, 0.6, 0.5 x nominal | **NO SOURCE** | No verified range for driver-gain error. The PDF's draft is +-20 % [I:PDF]. | Read the gains back from the real driver and compare with the commanded values. |
| 4 | `strength_mismatch` | 0.03, 0.06, 0.1, 0.15 std | **PARTLY** | Tan: motor strength 80-120 % [R:Tan]. If +-20 % is about 3 sigma then sigma = 0.067 [M]: levels 0.03 and 0.06 are inside, 0.10 and 0.15 are beyond. | Per-joint torque test on the real motors to get the actual spread. |
| 5 | `joint_friction` | 0.2, 0.5, 1, 2 N.m | **ABOVE** | Tan: motor friction 0-0.05 N.m, for a small Minitaur direct-drive motor [R:Tan]. The robot model already has 0.2 N.m frictionloss on the leg joints [I:xml]. The added 0.2-2.0 N.m is 0.5-5 % of the 40 N.m hip/thigh limit [M]. | Back-drive torque test per joint (geared actuators differ a lot from Minitaur). |
| 6 | `battery_sag` | 0.02, 0.05, 0.1, 0.15 V-frac / kW | **NO SOURCE** | No verified figure for this robot's pack. The relation V = Voc - I*R is generic physics, not a range. | Pack internal resistance and peak electrical power of the robot. |
| 7 | `backlash` | 0.002, 0.005, 0.01, 0.02 rad | **NO SOURCE** | 0.002-0.02 rad = 6.9-69 arcmin [M]. No verified datasheet figure for the DHAV-Hy actuators or comparable gearboxes was opened. | The actuator's own datasheet backlash and a measurement on the assembled joint. |
| 8 | `joint_compliance` | 0.0002, 0.0005, 0.001, 0.002 rad/(N.m) | **NO SOURCE** | No verified figure. | Torsional stiffness from the gearbox datasheet; deflection-vs-torque test. |
| 9 | `thermal_derating` | 85, 95, 105, 115 deg C at start | **NO SOURCE** | The 'torque falls 1 to 0.5 between 80 and 120 degC' curve is this benchmark's assumption; no verified source. | Motor datasheet thermal limit; log winding temperature in a real run. |
| 10 | `cmd_delay_leg` | 0.01, 0.02, 0.04, 0.06 s | **PARTLY** | Tan: latency 0-40 ms randomised, measured 3 ms (servo loop) and 15-19 ms (locomotion controller on a Jetson TX2) [R:Tan]. Li 2021 0-30 ms [R:Li]; Katayama 2025 0-10 ms [R:Katayama]; PDF given range 0-40 ms [I]. Levels 10-40 ms inside; 60 ms beyond. | Measure command-to-motion latency on the DHAV-Hy (Tan's spike-response method). |
| 11 | `cmd_delay_wheel` | 0.01, 0.02, 0.04, 0.06 s | **PARTLY** | As above; the PDF's given wheel range is 0-20 ms [I:PDF], so 10 and 20 ms are inside and 40 and 60 ms are beyond it. | Same latency measurement on a wheel. |
| 12 | `obs_delay` | 0.01, 0.02, 0.04, 0.06 s | **PARTLY** | PDF given range 0-20 ms [I]; Tan's measured latencies include sensing [R:Tan]. 10-20 ms inside; 40 and 60 ms beyond. | Measure sensor-to-policy-input age. |
| 13 | `cmd_jitter` | 0.005, 0.01, 0.02, 0.04 s | **PARTLY** | Tan states control step and latency fluctuate because the system is not real-time (control step 3-20 ms, latency 0-40 ms) [R:Tan]. Levels 5-20 ms are inside that latency range; 40 ms is beyond. | Log the real loop period and command latency distribution (p99, max). |
| 14 | `frame_drop` | 0.01, 0.03, 0.06, 0.1 prob | **NO SOURCE** | Nothing found. The PDF's 'bench 1-10 %' is an unmeasured benchmark range [I:PDF]. | Count stale or missing frames over a long real run. |
| 15 | `action_filter` | 0.2, 0.4, 0.6, 0.8 alpha | **NO SOURCE** | Nothing found. PDF 'bench factor 0.2-0.8' is an unmeasured benchmark range [I:PDF]. | Step-response test of the motor driver. |
| 16 | `control_rate_jitter` | 0.05, 0.1, 0.2, 0.3 fraction of period | **NO SOURCE** | Tan's 3-20 ms control step is for a different robot and rate [R:Tan]. PDF bench +-5-30 % is unmeasured [I:PDF]. At 20 ms, +-30 % = 14-26 ms [M]. | Log the real loop period. |
| 17 | `gyro_bias` | 0.005, 0.01, 0.02, 0.04 rad/s | **PARTLY** | 0.005-0.04 rad/s = 0.29-2.3 deg/s [M]. Katayama 2025 gyro offset +-0.005 rad/s [R:Katayama]. Datasheet zero-rate: L3GD20 +-10 deg/s (0.17 rad/s) at its 250 dps range [R:Adafruit]. Inside for a calibrated IMU; an uncalibrated low-grade MEMS gyro can be far beyond. | Which IMU, and whether it is calibrated at start-up; log gyro at rest. |
| 18 | `gravity_bias` | 0.005, 0.01, 0.02, 0.04 unit vec | **WITHIN** | Tan: IMU bias +-0.05 rad [R:Tan], which for small angles is about the same size as a unit-vector component. legged_gym gravity noise 0.05 [R:legged_gym]. | Measure the tilt-estimate error on a level stand. |
| 19 | `encoder_offset` | 0.005, 0.01, 0.02, 0.04 rad | **PARTLY** | Katayama 2025 +-0.01 rad [R:Katayama]; PDF contract +-0.01 [I]. Levels up to 0.01 match; 0.02 and 0.04 are beyond. The PDF itself calls this the weak spot. | Encoder offset after your calibration procedure, per joint. |
| 20 | `encoder_quant` | 0.0005, 0.001, 0.003, 0.006 rad | **NO SOURCE** | By arithmetic the levels correspond to 14-bit (3.8e-4 rad per step) down to 10-bit (6.1e-3 rad) encoders [M]. No verified statement of the DHAV-Hy's encoder resolution. | The robot's encoder resolution (a datasheet lookup). |
| 21 | `air_drag` | 0.2, 0.5, 1, 2 N/(m/s)^2 | **ABOVE** | No source. My estimate 0.5*rho*Cd*A is about 0.09 N/(m/s)^2 for Cd = 1, A = 0.15 m^2 [M: both assumed], so 0.2-2 is 2-20x above. | Frontal area and a drag estimate; irrelevant at low speed. |
| 22 | `trunk_mass_error` | 0.03, 0.06, 0.1, 0.15 std | **WITHIN** | Tan: mass 80-120 % [R:Tan]; Katayama 2025 +0-0.2 kg [R:Katayama]; legged_gym +-1 kg [R:legged_gym]. std 0.10 is about +-20 % at 2 sigma [M]. | Weigh the real robot with its battery and cables. |
| 23 | `trunk_com_error` | 0.005, 0.01, 0.02, 0.03 m | **WITHIN** | Katayama 2025 COM displacement +-0.05 m [R:Katayama]; levels are std 5-30 mm. | Balance the real robot and measure its centre of mass. |
| 24 | `cable_drag` | 1, 3, 6, 10 N | **NO SOURCE** | Nothing found. Only relevant if a tether is used. | Tether force measurement, or drop the factor if untethered. |
| 25 | `cable_tug` | 1, 2, 4, 8 N std | **NO SOURCE** | Nothing found. Only relevant if a tether is used. | As above. |
| 26 | `wheel_slip` | 0.2, 0.4, 0.55, 0.7 friction lost | **PARTLY** | Friction coefficient ranges: Tan 0.5-1.25 [R:Tan]; legged_gym 0.5-1.25 [R:legged_gym]; Li 2021 ratio 0.5-3.0 [R:Li]; Katayama 2025 0.1-1.0 [R:Katayama]. The model's wheel friction is 0.8 [I:xml], so the levels give 0.64, 0.48, 0.36, 0.24 [M]. Down to 0.48 is inside every range; 0.36 and 0.24 are below Tan's and legged_gym's lower bound and inside only Katayama 2025. | Measure wheel friction on the surfaces you will actually drive on. |
| 27 | `rolling_resistance` | 0.001, 0.003, 0.006, 0.012 m | **NO SOURCE** | The model's nominal rolling friction is 0.01 m [I:xml]. No verified external figure. | Coast-down test on the real surfaces. |
| 28 | `tyre_softness` | 0.5, 1, 2, 4 x contact time-constant | **NO SOURCE** | A simulator contact parameter with no direct real-world measurement. | Treat as a simulator-sensitivity test. |
| 29 | `compute_time` | 0.005, 0.01, 0.02, 0.03 s | **NO SOURCE** | Tan measured 15-19 ms on a Jetson TX2 [R:Tan]. No verified figure for this policy on a Pi 4. The PDF says 'not measured, must fit inside 20 ms' [I]. | Time the exported policy on the Pi 4 under load: p99 and max, not the mean. |
| 30 | `cmd_jitter_sticky` | 0.5, 0.8, 0.9, 0.95 prob | **NO SOURCE** | Nothing found; the 'held with a chance' delay model is this benchmark's own. | Log real command-latency sequences and check for bursts. |
| 31 | `gyro_noise` | 0.02, 0.05, 0.1, 0.2 rad/s | **WITHIN** | Randomisation literature uses +-0.1 rad/s [R:Li], 0.2 [R:legged_gym], and 0-0.05 rad [R:Tan]; the PDF contract is +-0.2 [I]. Levels 0.02-0.2 span these. | Log gyro at rest and compute its standard deviation. |
| 32 | `gyro_drift` | 0.0005, 0.001, 0.002, 0.005 rad/s/sqrt(s) | **NO SOURCE** | No verified source models gyro bias as a random walk. Over 60 s the levels give std 0.004-0.039 rad/s [M]. | Allan-variance figures from the IMU datasheet, or a long rest log. |
| 33 | `gravity_lag` | 0.02, 0.04, 0.07, 0.1 s | **NO SOURCE** | No verified value for a real robot's tilt-filter lag; it depends on the filter used. | Tilt the robot on a stand and measure the estimate's step response. |
| 34 | `joint_vel_noise` | 0.1, 0.25, 0.5, 1 rad/s | **WITHIN** | legged_gym joint-velocity noise 1.5 [R:legged_gym]; Li 2021 +-0.1 rad/s [R:Li]; PDF contract +-0.5 [I]. Levels 0.1-1.0 span these. | Log joint speed at rest. |
| 35 | `joint_vel_from_angles` | 0.25, 0.5, 0.75, 1 blend | **WITHIN** | Katayama 2025 states its hardware estimates joint velocity by finite differences of joint positions [R:Katayama], which is the effect modelled here. The blend levels are a modelling device, not a physical range. | Check how the real robot computes joint speed. |
| 36 | `leg_kp_stiff` | 1.1, 1.2, 1.4, 1.6 x nominal | **NO SOURCE** | PDF draft +-20 % [I]; no sourced range (see leg_kp). | Gain readback from the real driver. |
| 37 | `leg_kd` | 0.8, 1.2, 1.5, 2 x nominal | **NO SOURCE** | PDF draft +-20 % [I]; no sourced range. | Gain readback from the real driver. |
| 38 | `wheel_kd` | 0.8, 1.2, 1.5, 2 x nominal | **NO SOURCE** | PDF: wheel kd 0.5 or 0.6, at most 1.5 [I]; no sourced range. | Gain readback from the real driver. |
| 39 | `joint_damping` | 0.5, 2, 4, 8 x nominal | **NO SOURCE** | The model has leg damping 0.1 and wheel 0.0339 [I:xml]; no external source for the 0.5-8x range. | Free-spin deceleration test. |
| 40 | `wheel_friction` | 0.05, 0.1, 0.2, 0.4 N.m | **NO SOURCE** | Tan's motor friction 0-0.05 N.m is for a small direct-drive motor [R:Tan]; wheel torque limit is 14 N.m [I:xml]. Nothing for a geared wheel. | Back-drive torque of a wheel joint. |
| 41 | `wheel_clip` | 38, 35, 30, 25 rad/s | **NO SOURCE** | The suite clips wheel targets at 40 rad/s, some files at 45 [I:PDF]. The real limit is the motor's no-load speed at the supply voltage, a datasheet figure I do not have. That makes this a candidate for a real hard bound. | Motor no-load speed at the pack voltage. |
| 42 | `torsional_friction` | 0.005, 0.01, 0.03, 0.05 m | **NO SOURCE** | The model's nominal torsional friction is 0.02 m [I:xml]; no external source. | Measure spin resistance, or treat as simulator sensitivity. |
| 43 | `sim_timestep` | 0.5, 2, 4, 8 x timestep | **WITHIN** | Not a real-world parameter. The robot model uses 0.5 ms [I:xml]; legged_gym trains at 5 ms [R:legged_gym], so even 8x (4 ms) is below a widely used training step. | None; this tests simulator overfitting. |
| 44 | `solver_iterations` | 0.5, 0.25, 0.1, 0.05 x iterations | **NO SOURCE** | Simulator parameter; no source for how far below the default is acceptable. | None; this tests simulator overfitting. |

## Where a real worst-case bound can exist

A bound you can rely on comes from physics or from something you build in, not from a paper:

- `supply_voltage`: yes: full-charge voltage (upper) and BMS cutoff (lower).
- `wheel_clip`: yes: motor no-load speed.
- `torque_constant`: partly: stall torque and current limit.
- Delays: a firmware watchdog that rejects or replaces any command older than a limit turns an unknown latency into a bounded one.
- Current and torque: the driver's current limit bounds motor torque whatever the policy asks for.

## Sources

Only sources I opened and read are listed. Claims from search-result snippets I did not open were removed.

- [R:Tan] Jie Tan, Tingnan Zhang, Erwin Coumans, Atil Iscen et al., 2018, "Sim-to-Real: Learning Agile Locomotion For Quadruped Robots" (Table I), arXiv 1804.10332: https://arxiv.org/abs/1804.10332
- [R:legged_gym] ETH Zurich / NVIDIA `legged_gym` config (friction, mass, push, noise, dt): https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py
- [R:Li] Zhongyu Li, Xuxin Cheng, Xue Bin Peng, Pieter Abbeel et al., 2021, "Reinforcement Learning for Robust Parameterized Locomotion Control of Bipedal Robots", arXiv 2103.14295: https://arxiv.org/abs/2103.14295
- [R:Katayama] Sotaro Katayama, Yuta Koda, Norio Nagatsuka, Masaya Kinoshita et al., 2025, "Learning Bipedal Locomotion on Gear-Driven Humanoid Robot Using Foot-Mounted IMUs" (Table IV), arXiv 2504.00614: https://arxiv.org/abs/2504.00614
- [R:Adafruit] Adafruit, "Comparing Gyroscope Datasheets": https://learn.adafruit.com/comparing-gyroscope-datasheets
- [I] Sim-to-real-cases.pdf and the robot XML / deploy.yaml (this project): sim2real_release/

## Not found

Nothing usable turned up for: frame drop, action-filter (driver smoothing), cable drag and tug, tyre softness, joint compliance, gyro random-walk drift, gravity-filter lag on a real robot, Pi 4 policy inference time, and the DHAV-Hy's own battery, motor and gearbox datasheets. Backlash, motor temperature effects, encoder accuracy and battery sag also have no verified source here: figures from datasheets and blogs that I had only seen as search-result snippets were removed.

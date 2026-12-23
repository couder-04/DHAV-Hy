# HIL sim-to-real assumptions

Checked 6 Dec 2026 against the live registry, not against the older tables in `HIL_MASTER.md`.

Sources: `ops_kit/hil/factors.yaml` (93 rows), `physical_limits.py`, `realism.py` (`EVAL`), `factor_registry.py`, `sim2real_bench/s2r.py` (`RANGES`). Profile gate results are from `physical_limits.check_profile` run that day.

The rig scores a policy only when every stress in the run is one the robot can meet. Of the 93 factors, **62 are modelled and not measured on the robot**, **4 are refused**, and the rest are measured on the Pi, taken from the motor curve, or taken from the organiser spec.

Worlds in the tables below: **D** drive (`s2r_hil.py`), **E** envsuite (`body.py`), **O** official.

---

## What reaches the simulated robot

Default is `--delay-from pi` and `--rig-mode subtract`. The delay applied to physics is **REAL + MODEL**. RIG is reported and kept off the robot.

| Part | What it is | On the robot |
|---|---|---|
| **REAL** | Pi policy compute. Pi wake-up and packet I/O, from the kernel receive stamp to the reply | Measured on the board. The robot has it |
| **MODEL** | CAN write (`--bus-delay-ms`, 2 ms), controller lag (`act_lag`), wait for the next 5 ms motor frame, sensor age (`obs_delay`), and a fixed delay when `--delay-from fixed` | Assumed until calibrated |
| **RIG** | Ethernet hop, Mac scheduling, physics stalls, SD-card logging, wall-clock mode, replies the rig held or lost | Never. If any RIG part reached the robot, the run understates the policy and must be rerun |

```
pi mode:    max(dwell, compute) + bus_delay + act_lag, then latch to the next 5 ms frame
fixed mode: the chosen MODEL delay only; measured Pi time pushes a command later only when it is longer
rtt mode:   the pre-Dec path; the Mac clock is in the applied delay
```

`sim_act_delay` is refused. The Pi's own time plus CAN and the motor frame already are the action delay. Counting the profile's `act_delay_ms` as well would apply it twice.

### The delay the rig cannot see

Training lag is `LAG_PROBS` over 0–3 policy steps: mean **18 ms**, ceiling with motor substeps **75 ms** (`LAG_MAX_MS`). `SUBLAG_PROBS` (mean 5 ms) is treated as already covered by the CAN write and the 200 Hz latch.

`--realism eval` adds one **20 ms** controller cycle on top of measured Pi time and the 2 ms CAN write. Jitter under eval is **2 ms**.

The organisers say latency is not scored (`imp.txt` line 42). The rig models it anyway and labels it MODEL. On the bench, turning delays off was the largest single speed change in that ablation, about **+1.82 m/s** of peak speed (`SIM2REAL_ASSUMPTIONS.md` §4, nominal profile).

---

## Still assumed

These numbers are in use. A readiness claim stands on them until they are measured on the robot.

| # | Item | Value in use | Where | What would close it |
|---|---|---|---|---|
| A1 | CAN write | 2 ms, randomize 1–4 ms | `--bus-delay-ms` | Measure write time on the robot bus |
| A2 | Motor frame | 5 ms latch, 0–5 ms wait | 200 Hz assumption | Measure the controller cycle |
| A3 | Actuation lag | eval adds 20 ms | trained mean 18 ms, ceiling 75 ms | Calibrate command-to-torque lag |
| A4 | Sensor age | add 4 ms, randomize 0–8 ms | profile `obs_delay_ms` can replace the add | Calibrate IMU and joint age |
| A5 | Brake quadrant | `mirror` | `plateau` and `brk60` are opt-in | Measure braking torque vs speed |
| A6 | Soft ground | terra sinkage and drag | chosen in sim | Measure, or drop terra from readiness |
| — | Thermal | 60% of peak, tau 5 s | continuous rating unpublished | Measure, or drop from readiness claims |
| — | kp floor | 0.2 once past 0.9 of joint range | 0.9 is from the constants file; the floor is not | The floor was never stated |
| — | BMS floor | voltage randomize from 0.85 | cutoff guessed near 0.83 | Confirm undervoltage on the pack |
| — | Wheel balance | 0.2 N·m fixed friction | solved so free spin is 33–35 rad/s | Re-measure free spin |
| — | `realistic` profile | the whole range table | literature audit, no hardware logs | A stand-in, not a calibration |
| — | Eval sensing stack | see the preset below | `realism.py` `EVAL` | None of it is from a robot log |

Product rule, enforced on named sets, `--with`, and Sobol:

```
motor_strength_global × supply_voltage ≥ 0.72
```

Floors are motor **0.80** and voltage **0.85**, so the voltage that pairs with the motor floor is **0.90**. Both scale the torque envelope. They do not move wheel no-load speed.

### Eval preset

`--realism eval` turns all of these on at once. An explicit flag wins over the preset. Drive model stays P50. Brake model stays `mirror`.

| Knob | Eval value |
|---|---|
| Surface | grass |
| Settle | 3 s standing under the low-level PD |
| `act_lag_ms` | 20 |
| `act_jitter_ms` | 2 |
| CRR | 0.116 |
| kp derate | on |
| Thermal derate | on, tau 5 s |
| Encoder offset | 0.012 rad per joint, fixed at power-up |
| CAN skew | 2.5 ms |
| CAN drop | 0.0005 per joint per frame |
| Joint speed | differenced from the encoder, low-passed at 40 Hz |
| AHRS | kp 0.5, ki 0.05 |
| IMU cutoff | 50 Hz |
| Gyro vibration | 0.20 rad/s at full speed |
| Accel vibration | 1.50 m/s² at full speed |
| Radio | on, 18 ms, jitter 6 ms, drop 0.4%, 11-bit channels |

The 3 s settle exists because the policy's own standstill calibration wants about 2–3 s level before gyro bias and the payload latch are valid. A 1 s launch skips that.

---

## Taken as measured or as organiser spec

### Plant

| Item | Value |
|---|---|
| Leg curve | P50. Plateau **38.71 N·m**. Calf doubled by the 2:1 gear |
| Wheel stall | **14 N·m** |
| Wheel no-load | **34 rad/s**, accepted only in **33–35** |
| Rolling ceiling | 34 × 0.086 = **2.92 m/s** |
| `deploy.yaml` wheel | 45 rad/s is a placeholder. Not the scored plant |
| Grass CRR | **0.116** |

Commands of 5 / 7 / 11 m/s stay in the cases. Above no-load the wheel law brakes, and speed has to come from the legs.

### Organiser bounds (`physical_limits.py`)

| Limit | Value |
|---|---|
| Payload | 10 kg, CoM within ±7 cm, 14 cm above the trunk |
| Push | 250 N × 0.1 s = 25 N·s |
| Slope | 25°, side slope 10° |
| Slope grip | friction ≥ 1.3 × tan(slope) |
| Obstacle | 10 cm. Stairs and drops are run, then left out of the pass rate |
| Floor μ | not below 0.30 (dry marble is the slickest floor named for the venue) |
| Delay | command + sensor ≤ 30 ms |
| Jitter | ≤ 10 ms |
| Lost frames | ≤ 3% |
| Torque scale | motor × voltage ≥ 0.70 |
| PD gains | 0.80–1.20 |
| Gyro bias | ≤ 0.04 rad/s |
| Leg Coulomb friction | ≤ 0.45 N·m |
| Wheel Coulomb friction | ≤ 0.12 N·m |
| Policy period | 50 Hz / 20 ms |
| Fall cut | 70° |
| Robot mass used to turn a speed-change push into newtons | 22.9 kg |

---

## s2r profiles against the same gate

`check_profile` on 6 Dec 2026. "Inside" means the profile is neither ideal nor stress. The ranges are still sampled assumptions, except the plant and organiser rows above.

| Profile | Gate | Spread | Note |
|---|---|---|---|
| `nominal` | inside | action 0–20 ms, sensor 0–10 ms, jitter ±2 ms, drop 1% | Bench promotion profile |
| `realistic` | inside | action 2–10 ms, sensor 1–6 ms, tighter gains and friction | Literature estimate. Unverified on the robot |
| `standard` | inside | realistic plus action 4–14 ms, sensor 2–8 ms, loop jitter 2 ms | Headline timing profile |
| `organiser` | inside | standard, friction 0.85–1.15, rolling 0.9–1.2 | HIL default character for organiser ground |
| `combined` | inside | action 2–30 ms, sensor 1–12 ms, CoM ±5 cm, soft tyre | Mean action plus max sensor age is 28 ms, under the 30 ms cap |
| `off`, `neutral` | ideal | every spread and every noise is zero | Mathematical robot. Never a readiness verdict |
| `hard` | stress | delay 35 ms, torque down to 0.68, friction over both caps | `--allow-stress` only |
| `delay_x` | stress | delay 57.5 ms, jitter 12 ms, drop 4% | Timing-only extreme. Same rule |

---

## Kept out of a readiness score

| Kept out | Why |
|---|---|
| Profiles `off` and `neutral` | No delay, no noise, no parameter error |
| `hard`, `delay_x`, suites `stress` and `ob-stress` | Outside `physical_limits.py`. `--allow-stress` only |
| Stairs and drop cases | Run and reported. Unscored |
| `sim_timestep`, `solver_iterations` | Simulator knobs |
| `sim_act_delay`, `cmd_jitter_sticky` | Would double-count delay the Pi already contributes |
| A Mac-only farm rehearsal | Brain time is REAL, so a starved Mac brain reaches the robot and understates the policy |
| Wall-clock mode | The rig's own delay is in the run. The report says so |
| In-process `sim2real_bench` and bundle `s2r_rollout` | Slope and IMU on those paths were not audited. `--profile off` there is not a readiness result |

---

## The 93 factors

Class:

- **REAL** — measured on the Pi
- **MODEL** — the rig invents the number
- **ORG** — an organiser limit
- **PLANT** — a measured motor
- **REFUSED** — rejected before a job is scored

Group counts in `factors.yaml`: timing 12, sensing 23, actuation 30, dynamics 11, contact 9, link 5, onboard 1, simulator 2.

### Timing (12)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `pi_compute_ms` | REAL | D E O | measured | Policy forward pass on the Pi. Never simulated |
| `pi_io_ms` | REAL | D E O | measured | Pi wake-up plus packet I/O |
| `motor_frame_ms` | MODEL | D E O | 0–5 ms | Targets latch on the next 5 ms frame |
| `can_write_ms` | MODEL | D E O | add 2, rand 1–4 | CAN write of the 16 targets |
| `act_lag_ms` | MODEL | D E O | rand 0–20; eval 20 | Motor-controller cycle. One value for all 16 joints |
| `act_jitter_ms` | MODEL | D E O | rand 0–4; eval 2 | Per-step wobble on that cycle |
| `obs_delay_ms` | MODEL | D E O | add 4, rand 0–8 | Sensor-packet age. A profile draw can replace the add |
| `obs_jitter_ms` | MODEL | D | from profile | Jitter of sensor age. envsuite has no model of it |
| `loop_jitter_ms` | MODEL | D | from profile | Policy period is 20 ms plus this. envsuite ticks a fixed 20 ms clock |
| `action_filter` | MODEL | D E | add 0.2, rand 0–0.4 | Low-pass in the motor driver. Phase lag, not in the latency sum |
| `sim_act_delay` | REFUSED | — | refused | Would double-count action delay |
| `cmd_jitter_sticky` | REFUSED | — | refused | Sticky command jitter. Use `act_jitter_ms` |

### Sensing (23)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `can_skew_ms` | MODEL | D E | rand 0–5; eval 2.5 | Per-joint age skew across CAN frames |
| `gyro_noise` | MODEL | D E | rand 0–0.1 rad/s | White gyro noise. The profile sets the episode draw |
| `gyro_bias` | MODEL | D E O | rand 0–0.02; cap 0.04 | Constant bias per episode. Above 0.04 rad/s is stress |
| `gyro_walk` | MODEL | D E | profile / envsuite drift | Random-walk bias. `nominal` is MEMS-class |
| `tilt_bias_deg` | MODEL | D | from profile | IMU mount misalignment. Rotates gravity and the gyro axes |
| `gravity_bias` | MODEL | E O | rand 0–0.02 | Biased projected gravity. Drive uses `tilt_bias_deg` |
| `gravity_lag` | MODEL | E O | rand 0–0.07 s | Attitude-filter lag. Drive models the filter itself |
| `imu_lpf_hz` | MODEL | D E | eval 50 Hz | IMU on-chip low-pass. 0 is off |
| `ahrs_kp` | MODEL | D E | eval 0.5 | Mahony proportional gain |
| `ahrs_ki` | MODEL | D E | eval 0.05 | Mahony integral gain |
| `gyro_vib` | MODEL | D E | rand 0–0.3; eval 0.20 | Wheel-speed-scaled gyro vibration, rad/s at full speed |
| `accel_vib` | MODEL | D E | rand 0–2; eval 1.50 | Wheel-speed-scaled accelerometer vibration, m/s² at full speed |
| `jpos_noise` | MODEL | D | from profile | White joint-angle noise |
| `encoder_quant` | MODEL | D E | rand 0–0.003 rad | Encoder resolution |
| `encoder_offset` | MODEL | D E O | rand 0–0.02; eval 0.012 | Homing offset after power-up, fixed for the run |
| `jvel_noise` | MODEL | D E | rand 0–0.5 rad/s | Joint-speed noise |
| `dq_from_encoder` | MODEL | D E | eval on | Joint speed differenced from counts |
| `dq_filter_hz` | MODEL | D E | 40 Hz | Low-pass on that differentiated speed |
| `joint_vel_from_angles` | MODEL | E | rand 0–1 blend | envsuite blend of true speed and finite difference |
| `frame_drop` | ORG | D E | rand 0–0.03 | Lost sensor frame; the previous frame repeats. Cap 3% |
| `frame_drop_burst` | MODEL | D | from profile | How many policy steps a drop lasts |
| `can_drop` | MODEL | D E | rand 0–0.002; eval 0.0005 | Lost CAN joint-state frame |
| `obs_noise_mult` | MODEL | O | add 2, rand 0.5–2 | Scales the official package's sensor noise |

### Link (5)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `rc_link` | MODEL | D E | eval on | Radio between the stick and the robot |
| `rc_latency_ms` | MODEL | D E | rand 5–30; eval 18 | Pilot link delay |
| `rc_jitter_ms` | MODEL | D E | rand 0–10; eval 6 | Radio latency jitter |
| `rc_drop` | MODEL | D E | rand 0–0.01; eval 0.004 | Lost radio frames. Eval rises with distance |
| `rc_bits` | MODEL | D E | 11 | Stick channel resolution |

### Onboard (1)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `load_sim` | REAL | D E O | auto / hw / off | The other 200 Hz daemons on the Pi. Stops compute being measured on an idle board |

### Actuation (30)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `motor_strength_global` | MODEL | D E O | add 0.85, rand 0.80–1.0 | Scales the torque envelope. Does not move wheel no-load speed |
| `motor_strength` | MODEL | D | from profile | Per-joint torque scale |
| `strength_mismatch` | MODEL | E | rand 0–0.1 std | Per-joint torque spread |
| `supply_voltage` | MODEL | D E O | add 0.90, rand 0.85–1.0 | Battery voltage on the torque envelope. Floor 0.85 stands in for BMS undervoltage |
| `battery_drop` | MODEL | D | from profile | Torque scale falls from 1 toward 1 − drop over the run |
| `battery_ramp_s` | MODEL | D | often 60 s | Time over which `battery_drop` develops |
| `battery_sag` | MODEL | E | rand 0–0.1 | Voltage sag with power |
| `drive_model` | PLANT | D | `p50` | Measured leg torque–speed. envsuite takes suite plant v1.2.3 |
| `wheel_model` | PLANT | D | `official` | 14 N·m / 34 rad/s. The 45 rad/s legacy model is not a readiness result |
| `wheel_max_speed` | PLANT | D E O | 34, only 33–35 | Absolute free-spin |
| `wheel_clip` | MODEL | D E | add 35 rad/s | Lower wheel speed limit than the deploy file. 0 means the deploy limit |
| `brake_model` | MODEL | D | `mirror` | Braking quadrant was never measured |
| `kp_scale` | ORG | D E O | rand 0.80–1.15 | Leg position gain. Readiness band is 0.80–1.20 |
| `kd_scale` | ORG | D O | from profile | Damping gains together. Readiness band 0.80–1.20 |
| `leg_kp_stiff` | MODEL | E | envsuite only | Stiffer legs. Drive uses `kp_scale` |
| `leg_kd` | MODEL | E | rand 0.8–1.5 | Leg damping gain. Above 1.20 is stress |
| `wheel_kd` | MODEL | E | rand 0.8–1.5 | Wheel speed gain. Above 1.20 is stress |
| `kp_derate` | MODEL | D | eval on | Outside 0.9 of the joint range, kp falls. Floor 0.2 is assumed |
| `thermal_derate` | MODEL | D | eval on | Peak torque decays toward 60% continuous |
| `thermal_tau_s` | MODEL | D | 5 s | Seconds of overload before the derate is fully in |
| `thermal_derating` | MODEL | E | rand 85–105 °C | envsuite starts the motor hot |
| `joint_friction` | MODEL | D E | rand 0–0.45 N·m | Leg Coulomb friction. 1.0 N·m was about 5× the XML and is over the cap |
| `wheel_friction` | MODEL | D E | rand 0–0.12 N·m | Wheel-motor Coulomb friction |
| `leg_damping` | MODEL | D | from profile | Extra passive leg damping |
| `wheel_damping` | MODEL | D | from profile | Extra passive wheel damping |
| `joint_damping` | MODEL | E | scale | Scales all passive damping |
| `backlash` | MODEL | D E | add 0.005, rand 0–0.01 rad | Gear backlash seen by the motor-side encoder |
| `joint_compliance` | MODEL | D E | add 0.0005, rand 0–0.001 rad/N·m | Transmission wind-up |
| `constants` | PLANT | D E | `check` | Warns when `deploy.yaml` diverges from the measured endpoints |
| `settle_s` | MODEL | D E | eval 3 s | Stand before the case starts |

### Dynamics (11)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `mass_add_kg` | MODEL | D | from profile | Trunk mass error, separate from the payload box |
| `trunk_mass_error` | MODEL | E | rand 0–0.1 std | Trunk mass scale |
| `com_shift_cm` | MODEL | D | from profile | Trunk CoM shift. Readiness cap ±7 cm |
| `trunk_com_error` | MODEL | E | rand 0–0.02 m | Trunk CoM error |
| `payload` | ORG | D E O | 10 kg, xy ±7 cm, z 14 cm | Box on the trunk. Case-owned payload stays unless `--with` overrides it |
| `push` | ORG | D E O | 250 N × 0.1 s | Lateral impulse. Randomize draws **150–250 N**. Above 250 N or 25 N·s is stress |
| `ramp_deg` | ORG | D E O | add 10; cap 25 | Tilted gravity, body on the floor, IMU carries the slope |
| `air_drag` | MODEL | D E | add 0.5, rand 0–1 | Quadratic drag on the trunk, N per (m/s)² |
| `wind` | MODEL | D E | add 3 m/s along x | Wind the drag acts against. Requires `air_drag` |
| `cable_drag` | MODEL | D E | add 3 N, rand 0–6 | Tether drag while moving |
| `cable_tug` | MODEL | D E | add 2 N, rand 0–4 | Random tether tug |

### Contact (9)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `surface` | ORG | D E O | eval grass | marble, grass, damp grass, organiser. μ below 0.30 is stress |
| `crr` | ORG | D E | eval 0.116, rand 0–0.15 | Rolling resistance on grass |
| `friction_scale` | MODEL | D | from profile | Sliding friction of wheels and ground |
| `wheel_slip` | MODEL | E | rand 0–0.55 | Traction loss. μ still has to clear 0.30 and the slope grip floor |
| `rolling_scale` | MODEL | D | from profile | Scale on the kit rolling friction |
| `rolling_resistance` | MODEL | E | rand 0–0.006 m | Contact rolling resistance |
| `wheel_solref` | MODEL | D | combined profile 0.01–0.03 s | Tyre contact time constant |
| `tyre_softness` | MODEL | E | rand 0–2× | Softer tyre contact |
| `torsional_friction` | MODEL | E | rand 0–0.03 m | Turning resistance of the contact patch |

### Simulator (2)

| Factor | Class | Worlds | Value the rig uses | What it stands for |
|---|---|---|---|---|
| `sim_timestep` | REFUSED | — | refused | The solver time step is not a property of the robot |
| `solver_iterations` | REFUSED | — | refused | The solver iteration count is not a property of the robot |

---

## Doc drift

`HIL_MASTER.md` §11.2 still shows push randomize up to 270 N. `factors.yaml` draws **150–250 N**, which matches the 250 N cap in `physical_limits.py`. The yaml is the contract.

`HIL_MASTER.md` §19.3 says the separate `sim2real-bench` factor bench has 44 factors, each tagged `source: assumed`. That is a different harness. This file is the HIL registry of 93.

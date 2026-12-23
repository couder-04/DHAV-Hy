# D01 — Robot hardware, actuators & physical specs

Where the robot's physical limits are defined, which numbers are measured, which are
assumed. Two entries were misfiled in D01; reassigned in §7.

## 1. Authority chain

All torque numbers trace to the organiser's posts (`_aerofreak_extract/KEY_FACTS.md`).
Nothing in this workspace measures a motor; the repo implements the organiser's
published characterisation and the limits around it.

Leg envelope, fitted at the P50 points of the dyno data (2026-11-21):

```
τ(ω) = min( 38.71 ,  53.34 − 0.9759·ω − 0.04997·ω² )      0 ≤ ω ≤ 24.3 rad/s
```

Attached conditions:

- Hip and thigh directly; for the knee, "multiply the torques by two and divide speed
  by 2".
- **This curve is used in the evaluation** (2026-11-29). The braking side has no dyno
  data. On 29 Nov the organiser's rule was to flip the motoring curve; on 2 Dec he
  said he would not share the braking curve he uses. The repo default is still that
  flip.
- Evaluation **fixes** actuator block, effort limit, wheel-velocity clip and
  `policy_dt`, and uses the `dhav1w` constants by default. Teams cannot tune them.
- Baseline gains **kp 40, kd 1**.
- Max wheel speed (actual, not no-load) changed late to **33–35 rad/s**.
- Policy output is **not** clipped by the evaluator — a joint on its end stop is the
  policy's problem.
- One fall or self-collision = **fail**.
- Shipped URDF was wrong (organiser's correction, 18 Nov).
- Wheel motor model **not available**.
- Actuators **cannot hold peak torque continuously**; no time constant published.

## 2. The leg actuator law

Flipping the motoring curve for braking gives one symmetric envelope over all four
quadrants, `|τ| ≤ τ_p50(|ω|)`, joint-side:

| Joint | Plateau | Corner speed | Zero-torque root | Gear |
|---|---|---|---|---|
| hip, thigh | 38.71 N·m | 9.9361 rad/s | 24.3349 rad/s | ×1.0 |
| knee / calf | 77.42 N·m | 4.9681 rad/s | 12.1674 rad/s | ×2.0 |

- Knee is derived, not re-fitted: `τ_knee(|ω|) = 2 · τ_hip(2·|ω|)`.
- The locked effort limits (40 N·m hip/thigh, 80 N·m calf) sit above the plateaus, so
  the curve binds first at every speed.
- Worked points, used as the regression fixtures: hip 13.834 N·m at 20 rad/s, knee
  27.668 N·m at 10 rad/s, each in both signs.
- The mirror lives inside the P50 actuator. It is an assumption (HIL A5,
  `ops_kit/hil/envelope.py`), and the most pessimistic of the three brake models:
  braking droops with speed, so a hip at 19 rad/s can brake only 16.8 N·m.
  `plateau` and `brk60` are opt-in. They replace the mirrored limit with a flat cap
  — the stall plateau (38.7 N·m), or 60 % of it (23.2 N·m) — past a 0.5 rad/s ramp.
  At 19 rad/s those three disagree by about 2.3×.

Implementations of the mirrored envelope, all numerically identical:

| File | Role |
|---|---|
| `dark/sf28_full/sim/copykit/actuator_curve.py` | single source of truth, NumPy + Torch |
| `dark/sf28_full/training/unified_p50/actuator_p50.py` | mjlab actuator class for the env |
| `**/scripts/_actuator.py` | torque clipping for the sim2sim and eval recorders |
| `sim2real_bench/s2r_plant.py` | bench plant (`--plant p50`) |
| `deep/data/collection/actuators.py` | data collection (`measured_mirrored`) |
| `deep_arch/deep/data/collection/actuators.py` | same bytes as the `deep/` copy (6 Dec archive) |

`actuator_p50.py` adds what the env needs: `force_limit` scales the whole envelope
proportionally for motor-strength domain randomisation, the clips are vectorised and
NaN-safe, and `build_mjlab_mirrored_p50_actuator_cls()` lazy-imports mjlab so CPU-only
tests and TorchScript export never pull in mjlab or warp.

## 3. The wheel law

The dyno curve is leg-only and no wheel motor model was published, so wheels keep
mjlab's `DcMotorActuator` droop (`dc_motor_clip`):

```
v_corner = v_nl · (1 + effort_limit / sat)
v_c      = clamp(dq, −v_corner, +v_corner)
τ_max    = min( sat · ( 1 − v_c / v_nl),  +effort_limit )
τ_min    = max( sat · (−1 − v_c / v_nl),  −effort_limit )
```

The stock law is a parallelogram clipped by `±effort_limit`. At `v_nl` the motor
brakes at full stall torque and produces no drive torque. Parameters are
`sat = 14.0 N·m` and `v_nl = 45.0 rad/s` — the stall torque is measured, the no-load
speed is pinned to the wheel command clip, and real max wheel speed later moved to
33–35 rad/s, so the row is provisional.

HIL `brake_model=mirror` (the default) then wraps the wheels in `WheelMirrorBrake`
and sets braking magnitude equal to the drive magnitude at the current speed. Legs
are left alone: they already carry the P50 mirror. `plateau` and `brk60` touch legs
only and leave this DC wheel law in place.

Recorders resolve per-joint parameters from the checkpoint's `deploy.yaml` `actuator`
block, else from a fallback table mirroring `dhav1w_constants.py`; `--actuator-report`
prints which source each joint used, so a `deploy.yaml` predating the `actuator` block
cannot inherit table values unnoticed.

The 6 Dec pull of `isaac-policy-bench` left the P50 coefficients unchanged and added
a second law. Default `--actuator-law p50` keeps legs on the mirrored curve and
wheels on the stock asymmetric DC parallelogram (brake torque stays at the effort
limit). `--actuator-law deploy` puts every joint, legs included, on that same DC
parallelogram, which is the law the policy authors' own benchmark uses. The USD
converter now sets PhysX `MaxJointVelocity` to at least the P50 zero-torque speed
(24.3 rad/s on hip and thigh, 12.15 rad/s on the calf), so the solver does not
cut swing speed off inside the curve; `core/actuator.py` still applies the
envelope each step. `torque_law` can drop a backlash deadband out of the leg
position error. The deadband defaults to 0 and is drawn only inside the `nominal`
profile (0–0.5 deg).

## 4. What the evaluator does not simulate

`ops_kit/hil/hardware_limits.py` implements the three behaviours the organiser
describes in prose but their evaluator omits. All three unmeasured → off under
`--realism off`, on under `--realism eval`:

1. **Joint-limit kp derating** — a joint reaching its limit has kp reduced until it
   returns to the working zone, defined by the organiser's own
   `soft_joint_pos_limit_factor = 0.9`. A policy parking a joint on its end stop is
   driving a joint that has gone soft; the bench otherwise never shows it.
2. **Torque-duration derating** — peak is the measured P50 plateau; the continuous
   rating was never published, so the repo assumes **60 % torque / 85 % speed**
   (battery sag + thermal, matching MK8's `LEG_STRENGTH` lower bound). The time
   constant is the one number nobody states: a flag with an assumed default.
3. **Self-collision** — a fail per the organiser; reported by body pair with peak
   force (calf into hip on all four legs, up to **101 N**), and unscored by the bench
   until this file.

Same stack: `ops_kit/hil/physical_limits.py` gates runs whose stress the real robot
could not meet on the day (payload, push, slope, obstacle, measured motors, venue
floors) and refuses ideal/duplicate/simulator-knob cases.
`ops_kit/hil/hwload.py` reproduces the onboard work sharing the Pi 4's four A72 cores
and single 1 MB L2 with the policy (200 Hz motor CAN daemon, 200 Hz IMU/AHRS, RC
parser), so measured compute is not optimistic.

## 5. Canonical constants

`xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` — ground truth the fallback
tables mirror: DHAV 1.3 body on 0.086 m wheels, **22.914 kg**, 12 position-controlled
leg joints on the 40 N·m gear-10 actuator + 4 velocity-controlled 14 N·m wheels.
`GEAR_RATIO = 10.0`, `KNEE_REDUCTION = 2.0`, hip/knee stiffness 40, damping 1,
`ARMATURE_LEG = 0.013841`, `ARMATURE_WHEEL = 0.01`, `WHEEL_DAMPING = 0.5`. Wheel
speeds are operator spec, present as literals.

## 6. Consequences

- **The curve binds before the effort limit.** A hip commanding 40 N·m gets 38.71 N·m
  at rest and 13.834 N·m once the joint is moving at 20 rad/s; torque headroom at
  speed is far smaller than the effort limit suggests.
- **Under `mirror`, leg braking is as limited as driving.** The default envelope is
  symmetric, so a fast joint cannot be stopped harder than it can be driven:
  deceleration authority decays on the same quadratic. `plateau` and `brk60` hold
  braking flat. The stock wheel law does the opposite: near no-load it brakes at
  full stall torque. HIL `mirror` removes that wheel asymmetry.
- **Re-export old checkpoints**, otherwise fallback parameters are inherited silently.
- **Treat the wheel row as provisional.** 14 N·m is measured; 45 rad/s is a command
  clip, and real max wheel speed later moved to 33–35 rad/s.
- **Peak torque ≠ continuous rating.** The 60 % / 85 % derate is this repo's thermal
  guess, not a spec.

## 7. Corrections to D01 membership

| Entry | Problem | Moved to |
|---|---|---|
| `PARAM_Rudra_User's_Manual-IIT-Patna copy.pdf` | Not robot hardware. 104-page C-DAC **PARAM Rudra HPC cluster** manual for IIT Patna (`rudrasupport@iitp.ac.in`), the training/eval compute host. | D09 — ops, farm & compute, next to `deep/param/` |
| `go1_velocity_rl/devices/` | Not device or mock-hardware notes. Mock-PS resource extracts: RL curricula, simulator links, locomotion papers (Rudin, Margolis, Ji, CTS, Lee, Tao). | D15 — research notes & literature survey |

Added in their place, verified hardware definitions: `ops_kit/hil/hardware_limits.py`,
`ops_kit/hil/physical_limits.py`, `ops_kit/hil/hwload.py`,
`**/xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`.

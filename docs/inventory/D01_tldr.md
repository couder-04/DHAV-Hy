# D01 TLDR — actuators and physical limits

Source: `D01_hardware_actuators_writeup.md`. No motor in this workspace was measured.
Torque numbers are the organiser's posts, implemented as-is.

## Authority

| Item | Status | Value |
|---|---|---|
| Hip / thigh drive curve | Measured P50 dyno fit, 21 Nov. **Eval uses this** (29 Nov). | `τ(ω) = min(38.71, 53.34 − 0.9759·ω − 0.04997·ω²)`, `0 ≤ ω ≤ 24.3` rad/s |
| Knee / calf drive curve | Derived, not re-fitted | `τ_knee(\|ω\|) = 2 · τ_hip(2·\|ω\|)` |
| Leg braking | No dyno data. 29 Nov: flip the motoring curve. 2 Dec: organiser will not share the curve he uses. Repo default is still the flip. | `\|τ\| ≤ τ_p50(\|ω\|)` |
| Wheel motor model | Not published | Stock DC parallelogram. Stall 14 N·m measured. `v_nl` 45 rad/s is a command clip. |
| Real max wheel speed | Later hardware number | **33–35 rad/s** (actual, not no-load) |
| Continuous torque | Unpublished. Actuators cannot hold peak. | Repo guess: **60 % torque / 85 % speed** |
| Baseline gains | Organiser | **kp 40, kd 1** |
| Policy output | Eval does not clip it | A joint on its end stop is the policy's problem |
| Fail rule | Organiser | One fall or one self-collision |
| Shipped URDF | Organiser's correction, 18 Nov | Wrong |

| Eval locks (teams cannot tune) | Default |
|---|---|
| Actuator block | organiser's characterisation |
| Effort limit | hip/thigh 40 N·m, calf 80 N·m, wheel 14 N·m |
| Wheel-velocity clip | from `dhav1w` |
| `policy_dt` | 0.02 s |
| Constants | `dhav1w` |

## Leg envelope (joint side)

The curve binds before the effort limit at every speed.

| Joint | Plateau | Effort limit | Corner | Zero-torque | Gear | Fixture (both signs) |
|---|---|---|---|---|---|---|
| hip, thigh | 38.71 N·m | 40 N·m | 9.9361 rad/s | 24.3349 rad/s | ×1 | 13.834 N·m at 20 rad/s |
| knee / calf | 77.42 N·m | 80 N·m | 4.9681 rad/s | 12.1674 rad/s | ×2 | 27.668 N·m at 10 rad/s |

| Command | Delivered |
|---|---|
| Hip 40 N·m at rest | **38.71 N·m** |
| Hip 40 N·m at 20 rad/s | **13.834 N·m** |

## Brake models (HIL A5, `ops_kit/hil/envelope.py`)

`mirror` lives inside the P50 actuator and is the default. `plateau` and `brk60`
replace that limit. Hip braking at 19 rad/s:

| Model | Hip brake at 19 rad/s | Shape | Default | Joints it changes |
|---|---|---|---|---|
| `mirror` | 16.8 N·m | Same quadratic as drive | Yes. Most pessimistic. | Legs already mirrored. Wheels also flipped to match drive torque at that speed (`WheelMirrorBrake`). |
| `plateau` | 38.7 N·m | Flat stall plateau past a 0.5 rad/s ramp | Opt-in | Legs only. Wheels keep the DC law. |
| `brk60` | 23.2 N·m (60 % of plateau) | Flat past the same ramp | Opt-in | Legs only. Wheels keep the DC law. |

At 19 rad/s the three differ by about **2.3×**.

## Wheel law

Stock `DcMotorActuator` (`dc_motor_clip`). No published wheel curve.

```
v_corner = v_nl · (1 + effort_limit / sat)
τ_max    = min( sat · ( 1 − v_c / v_nl),  +effort_limit )
τ_min    = max( sat · (−1 − v_c / v_nl),  −effort_limit )
```

| | At `v_nl` | sat | `v_nl` in the DC law | Later real max |
|---|---|---|---|---|
| Stock DC | Drive torque 0. Brake torque = full stall. | 14.0 N·m | 45.0 rad/s, provisional | 33–35 rad/s |
| HIL `mirror` | Brake torque = drive torque at that speed | same | same | same |

| Recorder parameter source | How to see it |
|---|---|
| Checkpoint `deploy.yaml` `actuator` block | preferred |
| Fallback table of `dhav1w_constants.py` | used when the block is missing |
| `--actuator-report` | prints which source each joint used |

## Where the mirrored leg curve lives

Numerically the same envelope:

| File | Role |
|---|---|
| `dark/sf28_full/sim/copykit/actuator_curve.py` | Source of truth. NumPy + Torch. |
| `dark/sf28_full/training/unified_p50/actuator_p50.py` | mjlab class. `force_limit` scales the whole envelope. |
| `**/scripts/_actuator.py` | Clip for sim2sim and eval recorders |
| `sim2real_bench/s2r_plant.py` | Bench plant, `--plant p50` |
| `deep/data/collection/actuators.py` | Data collection, `measured_mirrored` |
| `deep_arch/deep/data/collection/actuators.py` | Same bytes as the `deep/` copy |
| `ops_kit/hil/envelope.py` | `plateau` / `brk60` replace the mirror. `mirror` flips wheels. |

## What the evaluator omits

All three are unmeasured. Off under `--realism off`, on under `--realism eval`.
File: `ops_kit/hil/hardware_limits.py`.

| Behaviour | Organiser said | Repo assumption |
|---|---|---|
| Joint-limit kp derate | kp falls once the joint leaves the working zone | Soft zone = **0.9** of range (`soft_joint_pos_limit_factor`). kp floor **0.2** at the hard stop. Floor was never stated. |
| Torque-duration derate | Peak cannot be held | Continuous = **60 %** of peak torque, **85 %** speed. Time constant **5 s** (`THERMAL_TAU_S`), assumed. |
| Self-collision | One contact = fail | Recorded by body pair. Calf into hip, all four legs, up to **101 N**. Unscored until this file. |

| Also in the stack | What it does |
|---|---|
| `ops_kit/hil/physical_limits.py` | Refuses a run the robot could not meet that day: payload, push, slope, obstacle, measured motors, venue floors. Also ideal, duplicate, and simulator-knob cases. |
| `ops_kit/hil/hwload.py` | Pi 4 load beside the policy: 4× A72, 1 MB L2, 200 Hz motor CAN, 200 Hz IMU/AHRS, RC parser. |

## Canonical constants

`xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`. Fallback tables copy this file.

| | Value |
|---|---|
| Body | DHAV 1.3, **22.914 kg**, wheels r = 0.086 m |
| Actuated joints | 12 position legs (40 N·m, gear 10) + 4 velocity wheels (14 N·m) |
| `GEAR_RATIO` / `KNEE_REDUCTION` | 10.0 / 2.0 |
| Leg kp / kd | 40 / 1 |
| `ARMATURE_LEG` / `ARMATURE_WHEEL` | 0.013841 / 0.01 |
| `WHEEL_DAMPING` | 0.5 |
| Wheel speeds | Operator literals, not a fit |

## Consequences

| Claim | Number |
|---|---|
| Curve binds before the effort limit | Hip 40 N·m command → 38.71 at rest, 13.834 at 20 rad/s |
| Default leg braking equals driving | Same quadratic both ways. Fast joint cannot be stopped harder than it can be driven. |
| Flat braking is opt-in | `plateau` 38.7 N·m, `brk60` 23.2 N·m at 19 rad/s |
| Stock wheel law is a parallelogram | At no-load: brake = 14 N·m, drive = 0. HIL `mirror` removes that. |
| Wheel row is provisional | 14 N·m measured. 45 rad/s is a clip. Real max is 33–35 rad/s. |
| Peak is not the continuous rating | 60 % / 85 % is this repo's guess |
| Old checkpoints | Re-export, or they silently inherit the fallback table |
| Isaac bench, 6 Dec pull | P50 numbers unchanged. `deploy` is opt-in and applies the wheel DC law to legs. PhysX joint-speed cap is raised to the P50 zero-torque speed so the curve binds first. |

## D01 membership corrections

| Entry | Problem | Moved to |
|---|---|---|
| `PARAM_Rudra_User's_Manual-IIT-Patna copy.pdf` | C-DAC PARAM Rudra HPC cluster manual, not robot hardware | D09 |
| `go1_velocity_rl/devices/` | Mock-PS RL/paper extracts, not devices | D15 |

Added: `hardware_limits.py`, `physical_limits.py`, `hwload.py`, `dhav1w_constants.py`.

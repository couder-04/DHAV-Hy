# Hardware physical ranges and limits

Readiness gate: `ops_kit/hil/physical_limits.py`.
Joint ranges and torque curves: `dhav1w.xml` and `dhav1w_constants.py`.

A run outside the readiness gate is stress: it can still be run, and it does not count toward a pass.

## Readiness gate

| Limit | Value | Source |
|---|---|---|
| Payload | 10 kg | Organiser box |
| Box CoM, horizontal | ±7 cm | Organiser |
| Box CoM, height | 14 cm above the trunk | Organiser |
| Push | 250 N, and 25 N·s (250 N × 0.1 s) | Organiser |
| Uphill slope | 25° | Organiser |
| Side slope | 10° | Official hardware filter |
| Obstacle | 10 cm | Organiser |
| Floor friction | μ ≥ 0.30 | Dry marble, slickest named venue floor |
| Slope friction | μ ≥ 1.3 × tan(slope) | Official hardware filter |
| Command + sensor delay | ≤ 30 ms | Team cap; trained delay range. Organisers set none |
| Command to the motor | ≥ 20 ms | Team floor, 6 Dec: CAN write + motor frame + controller |
| Timing jitter | ≤ 10 ms | Official hardware filter |
| Lost frames | ≤ 3 % | Official hardware filter |
| Leg torque (strength × voltage) | ≥ 0.70 of nominal | Official hardware filter |
| PD gain error | 0.80–1.20 | Official hardware filter |
| Gyro bias | ≤ 0.04 rad/s | Official hardware filter |
| Leg Coulomb friction | ≤ 0.45 N·m | Factor registry |
| Wheel Coulomb friction | ≤ 0.12 N·m | Factor registry |
| Wheel speed the gate accepts | 33–35 rad/s | Measured wheel motor (2.84–3.01 m/s at r = 0.086 m) |

The official scenario filter (`hardware_filter.py`) also keeps loop-rate error ≤ 5 %, bumps ≤ 6 cm, observation-noise multiplier ≤ 1.25, at most 2 pushes, and a floor of μ ≥ 0.35. Its slope cap in code is 25°, same as the table.

## Body and fail cuts

| Item | Value |
|---|---|
| Robot | DHAV 1.3, 22.914 kg |
| Wheel radius | 0.086 m |
| Fall | \|pitch\| or \|roll\| ≥ 70° |
| Self-collision | One contact is a fail |

## Joint ranges

Hard stops from the MJCF. The working zone is 90 % of each range about its midpoint (`soft_joint_pos_limit_factor = 0.9`). Past that, under `--realism eval`, kp eases down to 0.2 at the hard stop. Wheels have no position limit.

```
hip (abduction) x4     hard  ±0.8378 rad   ±48.0°
                       soft  ±0.754 rad    ±43.2°          effort ±40 N·m

thigh x4               hard  -1.717 .. +2.576 rad    -98.4° .. +147.6°
                       soft  -1.502 .. +2.361 rad    -86.1° .. +135.3°   effort ±40 N·m

calf x4                hard  -2.80 .. -0.86 rad      -160.4° .. -49.3°
                       soft  -2.703 .. -0.957 rad    -154.9° .. -54.8°   effort ±80 N·m

wheel x4               unlimited                                          effort ±14 N·m
```

| Joint | Hard range | Soft zone (0.9) | Rated effort |
|---|---|---|---|
| Hip (abduction), ×4 | ±0.8378 rad (±48.0°) | ±0.754 rad (±43.2°) | ±40 N·m |
| Thigh, ×4 | −1.7169 to +2.5758 rad (−98.4° to +147.6°) | −1.502 to +2.361 rad (−86.1° to +135.3°) | ±40 N·m |
| Calf, ×4 | −2.80 to −0.86 rad (−160.4° to −49.3°) | −2.703 to −0.957 rad (−154.9° to −54.8°) | ±80 N·m |
| Wheel, ×4 | unlimited | — | ±14 N·m |

Leg joint friction loss in the model is 0.2 N·m. Wheel friction loss is 0.2 N·m, viscous damping 0.0339.

## Leg torque curve (evaluation)

Measured P50 dyno fit, used in eval. The curve binds before the 40 / 80 N·m effort ratings at every speed. Braking is the same curve flipped; that is the repo default.

Hip and thigh, gear ×1:

```
τ(ω) = min(38.71, 53.34 − 0.9759·ω − 0.04997·ω²)     0 ≤ ω ≤ 24.3 rad/s
```

Calf, gear ×2, derived: `τ(|ω|) = 2 · τ_hip(2·|ω|)`

```
speed →
hip / thigh   |==== 38.71 N·m ====|···· droop ····| 0
              0              9.94 rad/s        24.33 rad/s
              13.83 N·m at 20 rad/s

calf          |==== 77.42 N·m ====|···· droop ····| 0
              0              4.97 rad/s        12.17 rad/s
              27.67 N·m at 10 rad/s
```

| Joint | Plateau | Corner | Zero torque | At a fast point |
|---|---|---|---|---|
| Hip, thigh | 38.71 N·m | 9.94 rad/s | 24.33 rad/s | 13.83 N·m at 20 rad/s |
| Calf | 77.42 N·m | 4.97 rad/s | 12.17 rad/s | 27.67 N·m at 10 rad/s |

Gains are locked: kp 40, kd 1. Armature is 0.013841 kg·m² on the legs, 0.01 on the wheels. Gear ratio 10, knee reduction 2. Policy output is not clipped; a joint on its stop is the policy's problem. `policy_dt` is 0.02 s.

Continuous rating is unpublished. The eval derate assumes 60 % of peak torque, with a 5 s thermal time constant. The 85 % speed figure is the same battery-sag assumption and is a separate speed fraction, not a hard stop.

## Wheel law in the model

The model still uses the stock DC parallelogram, separate from the 33–35 rad/s measured window above.

```
stall 14 N·m  -------- drive droops to 0 at the 45 rad/s clip
                 free-spin balance at 40 rad/s (3.44 m/s)
                 measured window the gate accepts: 33–35 rad/s
```

| Parameter | Value |
|---|---|
| Stall torque | 14 N·m, measured |
| No-load clip | 45 rad/s (command clip; unreachable) |
| Free-spin speed | 40 rad/s (3.44 m/s) |
| Action scale | 5.0 |
| Wheel damping (actuator) | 0.5 |

Under the default HIL brake model, wheel braking torque equals drive torque at that speed.

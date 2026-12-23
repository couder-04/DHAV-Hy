# D01 plots — hardware & actuators

Figures for `D01_hardware_actuators_writeup.md`. Source: `figures_src/d01_d05.py`
(`.mujoco-venv/bin/python3 figures_src/d01_d05.py`). Each caption says whether the curve is
measured or assumed; on this division almost everything on the braking side is assumed.

## 1. Leg drive envelope

![Leg drive envelope](figures/d01_leg_envelope.png)

The organiser's P50 dyno fit, `τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²)` over
0 ≤ ω ≤ 24.3349 rad/s, plotted against the effort limits the evaluator enforces. The curve is below
the effort limit at every speed, so the limit never binds: commanding 40 N·m at 20 rad/s delivers
13.834 N·m. The knee trace is **derived**, not separately fitted — `τ_knee(|ω|) = 2·τ_hip(2|ω|)` — and
reproduces the 27.668 N·m at 10 rad/s fixture used across the test suites.

**Measured**: the hip curve (organiser, 21 Nov). **Derived**: the knee curve.

## 2. Three brake models, none of them measured

![Brake models](figures/d01_brake_models.png)

No braking dyno data exists. `mirror` (the default) flips the motoring curve, per the 29 Nov ruling;
`plateau` and `brk60` are opt-ins. At 19 rad/s they disagree by a factor of 2.3 — 16.8, 38.7 and
23.2 N·m — which is the whole uncertainty band on any stopping or descent result.

**Assumed**: all three. On 2 Dec the organiser declined to publish the curve his evaluator uses.
Code: `ops_kit/hil/envelope.py`.

## 3. Wheel law

![Wheel torque law](figures/d01_wheel_law.png)

The wheel has no published curve at all, so the plant uses the stock DC parallelogram,
`τ⁺ = 14(1 − ω/45)` and `τ⁻ = max(14(−1 − ω/45), −14)`. Two things to notice: the stock law still
brakes at the full 14 N·m stall torque at no-load speed, which `mirror` removes; and the organiser's
3 Dec real maximum of 33–35 rad/s (shaded) sits well below the 45 rad/s used as `v_nl`.

**Measured**: 14 N·m stall, 33–35 rad/s real maximum. **Assumed**: `v_nl` = 45 rad/s (it is a command
clip, not a measurement) and the entire brake side.

## 4. Peak is not the continuous rating

![Thermal derate](figures/d01_derate.png)

The hatched band is this repo's thermal guess: 60 % of torque at 85 % of speed, with a 5 s time
constant. The organiser said the actuators cannot hold peak torque but never published a continuous
rating or a time constant, so the entire gap is unmeasured.

**Assumed**: the 60 % / 85 % derate and `τ_thermal` = 5 s. Code: `ops_kit/hil/hardware_limits.py`,
off under `--realism off`, on under `--realism eval`.

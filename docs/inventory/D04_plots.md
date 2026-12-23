# D04 plots — bench harnesses

Figures for `D04_bench_harness_writeup.md`. Source: `figures_src/d01_d05.py`.

## 1. Three different definitions of "fell over"

![Fall rules](figures/d04_fall_rules.png)

Tilt threshold and base-height floor per harness. The organiser trips at 70° pitch or roll; the
`official_bench_package` copies trip at 64.2°; Isaac trips at 60°. The height floors range from 0.10
to 0.15 m, and the s2r drive-world has none. A fall count means nothing unless the rule is quoted
with it.

Two asymmetries worth carrying: the organiser also fails on joint limits, which no harness checks,
and Isaac's stricter tilt comes with wheels at 45 rad/s, so its speeds are optimistic.

## 2. Realism profiles — all MODEL

![Realism delays](figures/d04_realism_delays.png)

Action and observation delay ranges for nine profiles, against the 20 ms policy step. Everything here
is **MODEL**: assumed, uncalibrated. No D04 harness puts the Pi in the loop, so the RIG part is 0
everywhere and no RIG time reached a simulated robot.

Only Isaac `rpi4` is anchored to anything measured (Pi compute p50 5.72–5.85 ms, max 8.58 ms, from
D07), and even it omits the 0.94 ms Pi I/O and the MODEL CAN write.

## 3. Four copies of the same harness, four answers

![Actuator test](figures/d04_actuator_test.png)

The torque returned for an identical 30 N·m command by four copies of `official_bench_package`. Since
the 6 Dec p50 switch the root copy and its light-matter V1 twin return NaN leg torque in 82 of 86
realistic scenarios; the WhatsApp bundle still runs the `auto` law and returns negative leg torque.

Use `ops_kit/official_bench_package`. Never compare an `auto`-law result with a P50 result.

## 4. How much each harness exercises

![Scenario counts](figures/d04_scenario_counts.png)

Scenarios per run. The READMEs disagree with the code in two places: quick is 28 where the README says
about 18, and realistic is 86 where the ops_kit README says 84. Isaac runs 108 episodes across its
15 scenarios per profile and seed.

**Counted from the code**, not from the READMEs.

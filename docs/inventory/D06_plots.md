# D06 plots — HIL stack

Figures for `D06_hil_stack_writeup.md`. Source: `figures_src/d06_d10.py`, reading
`ops_kit/runs/dhav_hy_rarl/MODEL_{A,B}/stage*/report.json` and
`ops_kit/runs/hil_finish_hw/timing90_latency.csv`.

Every latency figure below is split into **REAL** (Pi compute and Pi I/O — the robot has these too),
**MODEL** (assumed robot hardware: CAN write, the wait for the next 5 ms motor frame) and **RIG**
(bench-only: the Ethernet hop and Mac scheduling). Each caption states whether any RIG part reached
the simulated robot.

## 1. The stage ladder

![Stage ladder](figures/d06_stage_ladder.png)

The only real-Pi scored set (5 Dec), seven stages for each of MODEL_A and MODEL_B. One stage of seven
passes — `stage4_plant`. Totals are 157/243 for A and 150/243 for B.

**Measured**, from the stage `report.json` files. Settings: Pi 10.42.0.2, sim clock, 1 thread, seed 0,
realism / load-sim / gate all OFF. This used the older 250-case ladder and predates the 20 ms
command-to-motor floor now in force, so it is not a verdict on the current stack.

## 2. Applied latency per stage

![Latency split](figures/d06_latency_split.png)

Applied latency per stage, split REAL / MODEL / RIG, with MODEL_A on the left of each pair and
MODEL_B hatched on the right.

RIG is 0.00 ms in every stage — the bench RIG p99 of 1.1–6.7 ms was measured but **not applied**, so
no RIG time reached the simulated robot. The one exception is the undetected second brain running on
the Pi from 07:05 to 07:14, which means A stages 4 and 5 must be rerun before they are judged. The
MODEL part stays an assumption until the robot's CAN bus is measured.

## 3. The 90-second trace

![90 s trace](figures/d06_timing90_trace.png)

Every tick of the 3 Dec 90-second hold, which is the trace the split above is computed from, with the
per-part mean beside it.

**Measured**, per tick, from `timing90_latency.csv`.

## 4. What pushed a tick past 20 ms

![Over-20 ms ticks](figures/d06_over20.png)

Slow-tick attribution for the 5 Dec real-Pi bench. Zero ticks were dropped and every slow tick is
Pi-side or MODEL; the rig contributed nothing.

Two caveats make the REAL part optimistic rather than pessimistic: `--load-sim off` left the robot's
daemons out of the picture, and the raw 1800 MHz timing was never scaled by the assumed x1.40
stock-board factor.

## 5. The sim-to-real factor registry

![Factor registry](figures/d06_factors.png)

The registry by category and by evidence. Two thirds of it is assumption.

The six numbered assumptions are A1 CAN 2 ms, A2 the 5 ms motor frame, A3 +20 ms controller lag,
A4 +4 ms sensor age, A5 `mirror` braking and A6 soft ground. Unnumbered ones: thermal 60 % with
τ = 5 s, kp floor 0.2, BMS 0.85 and wheel balance 0.2 N·m. Source: `ops_kit/hil/factors.yaml` and
`HIL_SIM2REAL_ASSUMPTIONS.md`.

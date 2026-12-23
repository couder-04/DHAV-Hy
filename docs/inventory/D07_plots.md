# D07 plots — Pi runtime

Figures for `D07_pi_runtime_writeup.md`. Source: `figures_src/d06_d10.py`, reading
`ops_kit/runs/pi_os_budget/pi_os_budget.json` and the HIL run reports.

## 1. Compute per policy on the Pi

![Compute by policy](figures/d07_compute_by_policy.png)

Policy-forward time on the Pi, per policy. Everything measured here is **REAL** compute; MODEL and
RIG are 0 because nothing in this bench is in a loop with a simulated robot.

Measured on the team's 1800 MHz boards `xterra` and `xterra3`. The organiser's board was never
described, and the repo's stock-board assumption is x1.40. These are forward-pass numbers only: Pi
wake-up and I/O (0.2–0.4 ms), the non-policy step (p50 0.94 ms) and the MODEL CAN write plus motor
frame (about 4.5 ms) are all extra.

## 2. What consumed the 20 ms

![Budget](figures/d07_budget.png)

The 20 ms step budget for the three runs that actually had the Pi in the loop, split REAL / MODEL /
RIG.

No RIG part reached the simulated robot in any of the three (finalist A: 0 of 41 ticks), which is
what makes them usable — see the next figure for six runs where that is not true. The MODEL column
is assumption: 2.0 ms CAN write and about 2.5 ms waiting for the next 5 ms motor frame, neither
measured on the robot.

## 3. Shipped claims against measurement

![Claims versus measured](figures/d07_claims_vs_measured.png)

Every latency claim that ships in a README or model card, against what was actually measured on the
Pi. Every claim is an estimate and every one is optimistic.

The claims are x86 or scaled-laptop estimates; none is a Pi measurement and none carries a MODEL or
RIG part. `xfarm/README.md` assumes a Pi is about 4x a laptop core; the measured ratio is roughly
15–48x.

## 4. Six runs where the rig did reach the robot

![Stale runs](figures/d07_stale_runs.png)

The counterpart to the figure above, and the reason that one is worth stating explicitly. In these
six scenario runs the round trip ran far past the 20 ms step the robot was pacing to — 77 ms median
on `pi-perf-flat_cruise` against 15.5 ms of compute — and the world advanced on a stale target for
between 0.9 % and 47 % of steps. That means **RIG delay was applied to the simulated robot**.

Every one of these runs understates the policy and must be rerun before it is judged. In particular
`pi-terrain_sweep_flat` fell at 73.1° with 45.2 % stale steps and 22 replies never answered, and that
fall must not be counted against the policy. The REAL compute column is the policy's own cost and
stays valid: 15.4–20.8 ms median, 15.9–28.2 ms p99.

**Measured**, read from `ops_kit/runs/hil/*/report.json`. The three `lan-` runs are the usable end of
the range; the three `pi-` runs are not.

## 5. OS budget and thermal soak

![Soak](figures/d07_soak.png)

The 5 Dec OS-budget run: 0 overruns in 7,499 ticks, a 150 s matmul soak taking the board from 54.0 to
63.3 °C with 1800 MHz held throughout (no thermal throttling), and the before/after policy
percentiles on the MODEL_A anchor at 2,000 calls each.

**Measured**, read from `pi_os_budget.json`. REAL compute only; MODEL and RIG are 0. The report's own
caveats: the `xterra-live` viewer stayed on (no sudo), the observation was standing-only, and the
robot's daemons were not running — so the real board will be slower than this.

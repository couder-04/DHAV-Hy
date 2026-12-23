# D16 plots — tests (non-training)

Figures for `D16_tests_writeup.md`. Source: `figures_src/d16_d20.py`.

## 1. 1,491 test functions, one suite executed

![Suite sizes](figures/d16_suite_sizes.png)

Test functions and files per suite. Only `ops_kit/hil` was actually executed for this audit — 328
collected, 326 pass — and both failures come from the uncommitted 20 ms command-to-motor floor, not
from a code fault. Everything else is collected or claimed.

Counted with `rg -c '^\s*(async\s+)?def test_'`; "collected" adds parametrize expansion. The headline
1,491 counts Python functions across 142 files; the `benchmarks/site` row is Node and sits outside
that total. Nothing in any suite runs physics against the robot, Pi timing, torque duration or actor
size.

## 2. The fixtures do not agree on the wheel

![Wheel fixtures](figures/d16_wheel_fixtures.png)

Wheel no-load speed as asserted by each fixture, against D01's real 33–35 rad/s. The suites span
45, 40, 35.9 and 34 rad/s.

The leg fixtures are consistent everywhere — 13.834 N·m at 20 rad/s, knee 27.668 N·m at 10 rad/s,
plateaus 38.71 / 77.42 N·m, zero torque at 24.3349 / 12.1674 rad/s, droop 16.76 N·m at 19 rad/s.
Only the wheel row drifts, so check which suite produced a speed before comparing it with another.

## 3. Chat-claimed counts are not a series

![Growth](figures/d16_growth.png)

Test counts as claimed in the conversation log, in page order, for `environments` and `xfarm`. The
counts fall as well as rise, because they come from different machines with different extras
installed. The dashed lines are what each suite collects now.

Collected here: `environments/.venv` gives 244 in 0.57 s with 3 skipped; `xfarm/.venv` gives 341 of
342 with 1 deselected. Everything else has no project venv and was not collected.

## 4. The latency test is synthetic

![Latency test](figures/d16_latency_test.png)

`test_latency_breakdown.py` with `--delay-from pi`, and what each delay mode does to the RIG part.

The test feeds fixed replies — 5 ms compute, 6 ms Pi dwell, 30 ms round trip — so **no number here
came from hardware**. What it proves is narrow and worth having: `pi` and `fixed` keep the rig out of
the loop, and `rtt` must print "RIG LATENCY REACHED THE SIMULATED ROBOT". Under `rtt` the rig's 24 ms
does reach the simulated robot, which is exactly the condition that invalidates a run.

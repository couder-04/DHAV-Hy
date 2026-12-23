# D05 plots — bench results

Figures for `D05_bench_results_writeup.md`. Source: `figures_src/d01_d05.py`. The first two figures are
read straight out of `benchmarks/LEADERBOARD.csv`; the payload figure is read from
`thou-shall-not-fall/metrics/`.

## 1. Score does not order the board

![Leaderboard scores](figures/d05_leaderboard_scores.png)

All 70 published runs, score against published rank, coloured by the gate. Two things fall out: the
rank is lexicographic, not score-ordered, so score is display only; and the single best score on the
board belongs to a run that **fails** the gate. Only 18 of 70 runs pass.

**Measured**, read directly from `benchmarks/LEADERBOARD.csv` (published 4–8 Nov, envsuite v1.2.2).

## 2. Speed is bought with falls

![Speed versus dash](figures/d05_speed_vs_dash.png)

Left: nominal top speed against total falls (log scale) for the 69 rows that report a speed. The
shaded band is the organiser's 3 Dec real wheel ceiling, 2.84–3.01 m/s; every run on this board used
the superseded 40/45 rad/s plant, and the fastest runs are far past what the hardware can turn.
Right: only 36 of the 70 runs finished a 100 m dash at all.

**Measured** from the CSV. The band is the organiser's figure at r = 0.086 m.

## 3. Board speeds are chat claims

![Board versus bench](figures/d05_board_vs_bench.png)

Team 5709's reported speed on the organiser's board over five evaluation dates, against the board
leader where it is known. Three of the five runs fell or self-collided, which is an automatic fail.
All five sit above the real wheel ceiling.

**Claimed, not re-run**: these are organiser-board figures relayed in chat. envsuite mispredicted the
board 3 times out of 3; only the orgsim clone matched (6.54 m/s, 0 falls). No number here is a
real-robot measurement.

## 4. V4_B1 and its two fix rounds

![V4_B1 fixes](figures/d05_v4b1_fixes.png)

Passes and falls for the V4_B1 candidate and its two fix rounds across three suites, on the current
plant. Both rounds improve on the candidate and both candidates were still judged NO-GO.

Simulation only, 6 Dec, Mac MuJoCo, P50 legs, wheel 33/35 rad/s. These are diagnostic cells, not
seeded suites. The delay cells in the same run were fixed at 0/10/20/30 ms, that is REAL 0 + MODEL
fixed + RIG 0.

## 5. Payload sweep and peak speed

![Payload and peak speed](figures/d05_payload.png)

Left: mean speed at a 7 m/s command as payload rises, across the whole sweep, with no falls. Right:
the distribution of peak speed over the sweep runs, against the real wheel ceiling.

**Measured**, read from `thou-shall-not-fall/metrics/{payload,peak}.csv` — 67 peak runs and
16 payload runs, 0 falls, best 5.96 m/s and best 100 m in 18.04 s. `thou-shall-not-drift` carries
byte-identical copies of both files, so this is one dataset, not two.

The simulation used the superseded 40/45 rad/s wheel, so the clean result does not transfer, and no
real-robot measurement exists for any of it. Nor does the clean sweep survive the suite: the same
three repos score 0.113, 47.615 and 49.267 in `xfarm_eval` with 500, 60 and 77 falls, and all three
FAIL the gate.

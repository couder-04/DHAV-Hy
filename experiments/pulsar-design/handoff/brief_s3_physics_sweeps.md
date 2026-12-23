> **Absorbed into `brief_s3_tests.md` v2 (28 Nov): sweeps 1-5 = T1-T3, sweeps 6-9 = T8. Use that brief; this one is kept for the record.**

# Brief: S3 step 2, physics sweeps (no training)

From the design session, 27 Nov 2026. Design: `design/stages/03-s3-design.md`. Do not run until the user says so.
Code rules: `deep/STYLE.md`; the code goes in `deep/s3/` (new package) with tests; outputs in `pulsar_runs/`, never in
the repo. CPU only (MuJoCo, organisers' evaluator stack as used for S2 collection), one PBS/SLURM job, no login nodes.

## Goal
For each limit formula, find in simulation where falls actually start, one world value at a time, and compare with
the formula. No learning.

## Drivers (user, 28 Nov)
The standard S2 driver set: the 8 pinned drivers in `deep/data/drivers.json` (dark_submission, parttrain_C_full_s2,
shall_not_fall, auxppo_v2_hard_speed, lateral_auto8, deepak_him_ppo, dark_stair, superspeed), fetched the same way as
for the S2 collection. Report each driver separately (falls are policy-specific).

## Sweeps (every other value at nominal; 30 seeds per cell)
1. Braking: speed {2, 4, 6, 8} m/s x grip mu {0.1, 0.2, 0.3, 0.5, 0.8, 1.2} x commanded decel ramp
   {1, 2, 3, 4, 6, 8} m/s2 (and a sudden release). Measure: fall, leg hit, peak decel reached, stop distance.
2. Turning: speed {2, 4, 6} x mu {0.2, 0.5, 0.8} x wz {0.25, 0.5, 1.0, 1.5, 2.0} rad/s.
3. Slope: {-15, -8, 0, 8, 15} deg x speed {2, 4, 6, 8}; measure top speed held and falls.
4. Payload: {0, 5, 10, 20} kg x speed {2, 4, 6, 8}.
5. Delay: command delay {0, 20, 40, 60} ms x speed {2, 4, 6, 8}.
6. Reverse: vx {0, -0.25, -0.5, -1.0, -1.5, -2.0} m/s x mu {0.2, 0.5, 0.8}.
7. Pushes: dv {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.2} m/s (crosses the 1.04 m/s capture point), 0.2 s pulse,
   forward / sideways, at speed {0, 2, 4}.
8. Speed-up: commanded accel ramp {2, 4, 6, 8, 10} m/s2 from rest and from 2 m/s, mu {0.3, 0.8} (front-lift 7.7).
9. Turn roll-over: mu {0.8, 1.2} x v {3, 5} x wz up to v wz = 8 m/s2 (roll-over 5.5 vs grip).
Each episode: accelerate to the speed, hold 3 s, then the test action; 8 s total.

## Output
One CSV per sweep (one row per episode: all settings, seed, driver, fall, leg hit, peak decel, stop distance,
reached speed, tracking error per axis, off_terrain flag kept apart from fall, peak roll / pitch, peak torque share per joint); a summary table per cell: fall rate with its 95 % upper bound (3/n at 0 falls), and the formula's
predicted limit next to the first cell where falls appear. Report in `design/handoff/REPORTS.md`.

## Open for the user before running
- Node and core count; expected size: about 160 + 45 + 20 + 16 + 16 cells x 30 seeds x 2 drivers = ~15,000 episodes, plus ~2,500 for sweeps 6-9.
- Use a patch long enough that no run leaves it (Emin: 67 % of his fall flags were off_terrain).

## Answers to the implementer's 5 questions (28 Nov; PROPOSED by the design session, wait for the user's yes)
1. Motor model (user, 28 Nov: organisers' curve): the measured leg curve already in
   `deep/data/collection/actuators.py` (formula checked equal to the organisers' sheet; knee x2 torque, /2 speed).
   Wheels keep the sim model (organisers' wheel curve not given yet). Braking side (user, 28 Nov): mirror the curve,
   tau_brake(w) = leg_curve(|w|), as the organisers said; the code today allows the plateau. This file is shared with
   the S2 collection: whether round 3 data also switches is open for the user. The pilot (E1) measures
   the cost (it was ~3x slower on 24 Nov); report eps/min before E2.
2. Delays at "nominal": 0 ms on every sweep except sweep 5 (delay), so each sweep changes one thing only.
3. Ground: one flat MuJoCo plane far larger than any run (at least 200 m x 200 m: 8 s at 8 m/s plus the run-up is
   < 100 m); sweeps that need a shape (slope) use one patch of at least 150 m. off_terrain must be 0 in the pilot.
4. Test actions: sudden release = the command jumps to 0 in one tick; decel ramp = the command falls linearly at the
   ramp rate, v_cmd(t) = v0 - a t, until 0; push = a horizontal force on the trunk at the CoM, F = m dv / 0.2 s for
   0.2 s (m includes payload).
5. Slope: a tilted plane in the scene file (as in the S2 data since the 20 Nov fix), not tilted gravity.

## Seeds and compute (28 Nov, proposed)
- Stage A (pilot = coarse map): 3 seeds per cell, all 8 drivers, all 9 sweeps.
- Stage B (edge only): 30 seeds only in the cells next to the first cell with a fall or leg hit, per driver and sweep
  (and that cell itself). Why: 0 falls in 3 runs bounds the fall rate only below 63 % (95 %); a cell that really
  falls 20 % of the time shows 0 falls in 3 runs half the time (0.8^3 = 0.51). 30 runs bound it below 9.5 %.
- No GPU: the evaluator is CPU MuJoCo 3.10; a GPU engine needs a parity check first (24 Nov answer).
- Where: garuda node1-4 (128 threads, 126 GB each) through udocker (24 Nov), one PBS job per node, drivers split over
  the nodes; or param_iuac. The user picks by availability.

## Drivers and size (user, 28 Nov): all 8 drivers, 3 + 30 seed plan
- All 8 S2 drivers in every sweep (no picking screen). Stage A 3 seeds per cell; stage B 30 seeds at each driver's
  edge cell and its safe neighbour; bisection on the braking / speed-up ramp axis.
- About 365 cells per driver -> ~24,500 episodes: ~13 h on one 48-core node, ~3-4 h on garuda's 4 nodes; up to 3x
  more if the measured leg curve is slow. The pilot reports eps/min first.
- Targets (proposed, user to confirm): T1 no driver safe > 10 % beyond a formula limit (30 runs); T2 best driver's
  edge >= 0.7 x formula; T3 edges of >= 2 drivers within 15 % = physics; T4 off_terrain 0, errors 0, labels
  checked; T5 0/30 -> <= 10 % fall rate.

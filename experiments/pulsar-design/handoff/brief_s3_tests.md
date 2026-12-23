# Brief v2: S3 experiments T1-T8 on garuda (harness and analysis only; no S3 policy code, no training)

From the design session, 28 Nov 2026. Replaces v1 (kept as `brief_s3_tests_v1_2026-11-28.md`) and absorbs
`brief_s3_physics_sweeps.md` (its sweeps 1-5 are T1-T3 here, its sweeps 6-9 are T8). Everything the user decided on
28 Nov is in here; nothing else is needed to build it. Design: `design/stages/03-s3-design.md`; decisions D35-D52 in
`design/LEDGER.md`. The user starts the runs by telling you "run task 9". After you finish, write the report in
`REPORTS.md`; the user will ask the design session to review it.

## 0. What this is for (read first)
S3 is not final. These runs measure, on today's 9 policies, where falls and gate breaches start along each world axis,
so that S3's caps (formulas), safety margins and learned parts can be checked against real edges. Nothing here decides
a design question: the design session and the user decide after reading the report.

| Test | Measures | Informs |
|---|---|---|
| T1 | speed held vs grip, slope, payload, delay (command x observation) | L1 speed cap; D51 delay effect |
| T2 | braking: sudden release vs ramps, per grip | L2 brake cap; governor rate; R-b |
| T3 | turning at speed, per grip | L3 turn cap; A3 lean cap |
| T4 | grip drop ahead at full speed (dark 62d9c6a) | R4 / Delta (D38) |
| T5 | delay x leg gains (dark 62d9c6a) | L6 delay; interactions |
| T6 | S2 calibration of mu_hat - k sigma (param, CPU) | R3, conformal k (D38) |
| T7 | learned-candidate check on T1-T5 data (CPU) | Q16 / D40, D45 |
| T8 | reverse, pushes while rolling, speed-up, turn roll-over | A2 nosedive / front lift, A3, A7, push limits |

## 1. Rules (all in force; read IMPLEMENTER.md "Hard rules" too)
- Style: `deep/STYLE.md` for every line. Every Codex / agy brief you write points to it; you review their output.
- `deep` is not a scratch pad: code in the package, tests in `tests/s3/`, outputs only on the cluster.
  Commit only when the user says, as the user, no AI attribution.
- **Harness only.** The command wrapper clamps and ramps the stick outside the policy. It is test equipment: no S2,
  no belief, no limit formula inside it. Formulas appear only in `deep/s3/formulas.py`, for comparison in the report.
- **garuda** (mech_cpu, CLUSTER_USER@garuda): compute only through PBS `qsub`; nothing on the login node except qsub / qstat /
  reading files / editing our folder `${PULSAR_HOME}/`. Never delete or move anything. Container udocker `s2py`
  (python 3.12, glibc 2.36), venv `${PULSAR_HOME}/venv312`, `MUJOCO_GL=glfw`; scripts in `deep/garuda/`
  (`udocker_setup.sh`, `udocker_smoke.pbs`, `udocker_collect.pbs`, `fetch_drivers_tar.sh`). Compute nodes have no
  internet: bring code and policies as tarballs, record the code hash (git is 1.8.3 there).
- **param_iuac** for T6 only (the S2 checkpoints live there): `${PULSAR_SCRATCH}/` only, sbatch,
  never on the login node, never sync into a `pulsar_deep` folder a running job uses (round 2 may still run).
- Simulation stack = the S2 collection stack (`deep/data/collection/`), MuJoCo 3.10, CPU. Reuse its scene, actuators,
  truth (fall = tilt > 1.0 rad or height < 0.12 m, `episode_truth.py`) and runner; extend, do not fork. Actuators:
  organisers' leg curve, mirrored on the braking side (task 8); wheels W-A, the sim line (D37). Record actuator model
  name and version in every episode.

## 2. Policies (D41, user: "all the 9 drivers")
The 8 pinned drivers in `deep/data/drivers.json` (dark_submission f1597e3, parttrain_C_full_s2, shall_not_fall,
auxppo_v2_hard_speed, lateral_auto8, deepak_him_ppo, dark_stair, superspeed) plus dark 62d9c6a from `energy-dust/dark`
(find its export path at that commit; report path and md5; if it cannot be found or loaded, stop and ask; never
substitute f1597e3). Each policy runs with its own deploy contract (history length, gains, clip, declared range).
Commands are clipped only to each policy's declared range (A8); cells above a policy's declared maximum are recorded
as "out of range" and not run. Report every policy separately.

## 3. The nominal world (everything a test does not vary)
Flat plane >= 200 m x 200 m; sliding friction mu 0.8; official wheel rolling friction (0.01 m); no soft ground, bumps
or pushes; payload 0; leg kp, kd x1.0; actuators as in section 1; sensor noise at the evaluator's default levels.
Delays: two levels for T1-T3 (D51): 0 ms, and the realistic nominal held fixed (command legs 20 ms, wheels 10 ms,
observation 10 ms). T4, T5, T8: realistic nominal unless the test varies delay. Shapes (slope, grip patches) on one
patch >= 150 m long. The seed drives sensor noise only; cells of one test use the same seeds (paired).
Proposed set-up details still waiting for the user's yes (Q15): the plane / patch sizes above, the test-action
definitions in section 4, slopes as a tilted ground plane (not tilted gravity). The pilot may run on them; the full run
waits for the answer.

## 4. Episode timeline and test actions
Every episode: (1) stand 1 s at zero command; (2) run-up: command ramps to the cell's speed at 2 m/s2; (3) hold 3 s;
(4) the test action; (5) if still moving, stop ramp at 2 m/s2; (6) **standstill**: command exactly 0 for 10 s (user,
option 2). Every fall, leg hit, gate breach and metric carries a `phase` tag (stand, run-up, hold, test, stop ramp,
standstill): only `test`-phase events count for the cell's edge; stop-ramp and standstill events are reported apart.

| Test | Test action (phase 4) | Cells per policy |
|---|---|---|
| T1 | hold the speed 5 s in the cell's world. Axes, one at a time, others nominal: grip {0.04, 0.1, 0.2, 0.4, 0.8, 1.6}; slope {-15, -8, 0, 8, 15} deg; payload {0, 5, 10, 20} kg; at speed {2, 4, 6, 8} m/s and both delay levels (120 cells); plus delay grid command {0, 20, 40, 60} ms x observation {0, 10, 20, 40} ms at each speed (64 cells) | 184 |
| T2 | from {4, 6, 8} m/s to 0: release (command 0 in one tick) or ramp v(t) = v0 - a t, a {2, 3, 4, 6} m/s2; grip {0.1, 0.2, 0.4, 0.8, 1.6}; both delay levels; the standstill starts when the speed < 0.05 m/s | 150 |
| T3 | turn command steps to {0.25, 0.5, 1.0, 1.5, 2.0} rad/s for 4 s at speed {2, 4, 6, 8}, grip {0.2, 0.4, 0.8}; both delay levels | 120 |
| T4 | (dark 62d9c6a only) cross a patch edge at full speed after the hold: grip mu0 {0.8, 0.4, 0.2} -> mu0 (1 - Delta), Delta {0.25, 0.5, 0.75, 0.95}, speed {4, 6, 8}; command unchanged, 4 s on the new patch | 36 |
| T5 | (dark 62d9c6a only) hold 5 s with leg command delay {0, 20, 40, 60} ms x kp {x0.6, x1.0, x1.2}, speed {4, 7} | 24 |
| T8a | reverse: vx {-0.25, -0.5, -1.0, -1.5, -2.0} m/s from standstill, hold 5 s, grip {0.2, 0.5, 0.8} | 15 |
| T8b | push while rolling: at speed {0, 2, 4, 6, 8}, at hold + 1 s a horizontal force F = m dv / 0.2 s for 0.2 s (m incl. payload), dv {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.2} m/s, forward / sideways; watch 4 s | 70 |
| T8c | speed-up: from rest or from 2 m/s, command ramps at {2, 4, 6, 8, 10} m/s2 to 6 m/s (or the declared max), grip {0.3, 0.8} | 20 |
| T8d | turn roll-over: speed {3, 5}, turn rate so that v w_z in {2, 4, 6, 8} m/s2, grip {0.8, 1.2}, 4 s | 16 |

Total ~454 cells per policy for T1-T3 (D51), ~121 for T8, 60 more for dark 62d9c6a (T4, T5).

## 5. Seeds: find edges, do not fill grids (adaptive; keeps the quality)
Quality target, the same in every budget: for each policy and axis line, the **edge** = the hardest cell with
0 falls and 0 leg hits in 30 runs (rate <= 9.5 % at 95 %, bound `1 - 0.05^(1/n)`), next to the first cell that
fails. Four rules give that edge for far fewer runs than 30 per cell; they are free and always on:
1. **Coarse pass, 3 seeds per cell.** Order every axis line from easy to hard.
2. **Early stop.** A cell is "failing" at its first fall or leg hit; its remaining seeds are skipped (more runs cannot
   make it safe again).
3. **Monotone pruning.** Along a line, once two cells in a row fail, harder cells on that line are skipped and marked
   "pruned". To guard the assumption, 10 % of pruned cells (random, seeded) are still run with 3 seeds; any surprise
   (a pruned cell that passes) is reported and its line is run in full.
4. **Edge confirmation.** On each line the last passing cell and the one before it get 30 seeds. If the last passing
   cell fails within its 30, step back one cell and repeat (bisection on the ramp lines of T2 and T8c).
Gate metrics are recorded everywhere but do not trigger confirmation (their thresholds are open, D43).

## 6. Time budgets (user, 28 Nov: same quality in less time; 5-6 h, 10 h or 12-15 h)
The job takes `--budget-hours` and the priority list below; it fills the budget in this order and stops cleanly at
the end. Rates are unknown until the pilot: the estimates assume ~56,000 simulated seconds per hour on garuda's
4 nodes (28 Nov sweep estimate) and ~22 s per episode; the pilot replaces them with measured numbers and prints which
tier fits.

| Priority | Content | Needed for |
|---|---|---|
| P1 | dark 62d9c6a: T1-T5, adaptive (section 5), both delay levels | every S3 formula on the ranked policy; T4, T5 |
| P2 | all 9: T1 speed lines on grip and T2 braking, realistic delay, adaptive with edge confirmation | L1, L2 across policies; R-b |
| P3 | all 9: rest of T1-T3 at realistic delay, adaptive | L3, A3; T7 has 9 policies |
| P4 | all 9: the 0 ms copy of T1-T3 (D51 comparison), adaptive | delay effect on every edge |
| P5 | all 9: T8 (reverse, pushes, speed-up, roll-over), adaptive | A2, A7, push limits |
| P6 | extra 30 seeds on the second neighbour of each edge | tighter edges |

| Tier | Runs | Rough wall time | What is lost vs the full set |
|---|---|---|---|
| A, 5-6 h | P1 + P2 + P3 | ~5-6 h | 0 ms copies only for dark 62d9c6a; no T8 (pushes, speed-up, roll-over wait) |
| B, ~10 h | P1-P4 | ~9-11 h | no T8 |
| C, 12-15 h | P1-P5 (+ P6 if time is left) | ~12-15 h | nothing |
Why the quality holds in every tier: an edge is defined only by 0/30 cells next to a failing cell, and rules 1-4 run
exactly those; skipped seeds are seeds that could not change an edge. What a lower tier drops is coverage (which
policies and lines get an edge), never the strength of the edges it does report. The user picks the tier after the
pilot's measured rate. The standstill stays in every episode in every tier (user's choice); if a tier does not fit,
report it rather than shortening episodes.

## 7. Per-episode record (one row; units in column names; simulator truth at 50 Hz)
- Identity: test, cell id, all cell settings, seed, policy name + commit + md5, contract values, actuator model +
  version, code hash, delay level, out-of-range flag, pruned / early-stopped / audit flags.
- Outcome per phase: fall (time, cause: tilt / low height), leg hit (time, pair), off_terrain (must be 0; never a
  fall), gate-breach times (for later thresholds).
- Motion: top and mean speed, tracking error RMS per axis, yaw-rate error during pure vx, vy error, stop distance and
  peak deceleration (T2), peak slip per wheel.
- Gate metrics (organisers' review meet; D43): base jerk RMS (m/s3); action rate RMS and action 2nd-difference RMS;
  joint acceleration RMS (rad/s2); overshoot (%) and settling time (s, 5 % band) after each command step, per axis;
  |z - z_stance| mean / max and std(z) while |v| > 0.2 m/s (m); max |roll|, max |pitch| (rad); in braking and
  speed-up: peak pitch rate (rad/s) and minimum front-body clearance (m); mean |q_hipside| (rad); minimum
  x_front_wheel - x_CoM (m); minimum leg / wheel pair distance by forward kinematics (m, e.g. wheel-wheel vs 0.215 m);
  sum tau^2, peak contact force (N), mean mechanical power (W); COT = P / (m g v), P = sum max(tau qdot, 0)
  (+ I^2 R if modelled), only where mean |v| > 0.5 m/s.
- Torque margin (R-c, D50): per joint group, share of ticks with |tau| / tau_avail > 0.8 at nominal motor values AND at
  the lower-bound motor (k_t x0.7, voltage x0.7); peak |tau| / tau_avail.
- Standstill (10 s): horizontal position drift (m), heading drift (rad), joint deviation from stance (RMS, max per
  joint group), falls / leg hits in that phase; the same over any other zero-command stretch, with its length.
- Per-tick traces kept in a compressed side file per episode (speed along the heading, grip and slope under the robot,
  joint angles / speeds / torques, base pose and rates, command and wrapper output): needed offline for the R-b stop
  check, the counterfactual replay (T7) and later refits (D40). Keep every seed and world value.

## 8. Comparison formulas (`deep/s3/formulas.py`, report only)
Write each with a test and its source: brake grip `a <= g (mu cos(theta) - sin(theta))`; turn grip `abs(v w_z) <= mu g`;
roll-over `abs(v w_z) <= g w / (2 h)` (w 0.395 m, h 0.354 m -> 5.47 m/s2); lean `abs(v w_z + dvy/dt) <= g tan(phi)`
for phi {5, 10, 15} deg; nosedive `a_brake <= g x_f / h` and front lift `a <= g x_r / h` with x_f, x_r, h measured from
the model at stance in the pilot (G0 below); stop distance `d = v tau + v^2 / (2 a)`; R-b's stop distance with the
mirrored leg curve; push capture `dv_max ~ omega_0 b` (b: support half-width, omega_0 = sqrt(g / h)).
G0 (in the pilot job): read the robot model at stance and report CoM height h, CoM-to-front / rear wheel contact
x_f, x_r, track width w, mass with payload 0.

## 9. Code layout (proposal; keep files small, STYLE.md)
- `deep/s3/harness/`: `command_wrapper.py` (clamp to the declared range + ramps), `timeline.py` (phases per test),
  `grid.py` (cells, lines easy -> hard, paired seeds), `world_setup.py` (patch, slope, grip-change edge, push force),
  `episode.py` (one episode on the collection runner, phase tagging, atomic writes).
- `deep/s3/metrics/`: `gate.py`, `torque_margin.py`, `standstill.py`, `tracking.py`, `effort.py` (incl. COT).
- `deep/s3/edges.py` (coarse pass, early stop, pruning with the 10 % audit, confirmation, bisection);
  `deep/s3/formulas.py`; `deep/s3/analysis/` (`tables.py`, `safe_rule_check.py`, `t6_calibration.py`,
  `t7_candidates.py` with `lodo.py`, `cqr.py`, `replay.py`).
- `deep/jobs/s3_tests/` (budget planner, priority queue, node split, resume, stop rules);
  `deep/garuda/s3_tests.pbs`, and an sbatch for T6 on param.
- Tests in `tests/s3/`, synthetic only on the laptop (no simulation there): wrapper ramps exact; timeline phases;
  grid counts equal section 4; paired seeds; early stop and pruning on a fake fail map; confirmation and bisection;
  budget planner fills priorities in order and stops at the budget; every metric on a hand-made signal with a known
  answer (e.g. jerk of a known cubic, COT of a constant power); upper bound `1 - 0.05^(1/30) = 0.0950`; CQR coverage on
  synthetic data; replay on a fake trace; resume skips done episodes; stop rules fire. `tests.run_all` and
  `tests.e2e_dry` stay green.

## 10. Job robustness (lessons from 26-27 Nov)
- One output file per episode, written to a temp name and renamed; the job resumes by skipping finished episodes.
- Stop rules: the job stops itself and writes a report if the same error repeats 20 times, or > 5 % of the last 200
  episodes fail with an exception (812919's collection failed 297 times silently). Per-episode wall-time limit 5x the
  expected time. The job's exit code is non-zero on any stop (PBS once hid an import error with exit 0).
- One BLAS / OpenMP thread per worker; workers = cores - 2; RAM logged every 60 s (a report process once took 12 cores).
- Stage log (JSONL) per node: start / done per priority, eps/min, failures; a status line every 10 min.
- Pass lists inside the job, not through `--export` with commas.

## 11. Order of work
1. Code + tests (section 9). Codex writes, you check; a Codex or agy read-only review (agy: plain `agy` if the bili
   login still fails; paste files, start with "Do not use any tools ..."); fixes; `tests.run_all`, `tests.e2e_dry`.
2. Show the user a short summary of the code and the open items; commit only on the user's word.
3. Pilot (`qsub`, one node, ~1 h): G0 geometry; every policy loads (path, md5, contract); 1 seed on every cell of P1
   and on 10 cells per other policy; checks: 0 exceptions, off_terrain 0, every metric finite, phases tagged,
   standstill present, traces written; measured eps/min and the projected time of tiers A / B / C. Stop and report.
4. The user picks the tier and answers Q15; then the full job on node1-4 with `--budget-hours`.
5. T6 on param (sbatch, CPU): on the screen checkpoints (job 812102), and/or on round 2's best once job 812964 has
   ended (ask which). For grip, slope, payload, cmd_delay_ms, obs_delay_ms: coverage of mu_hat - k sigma at
   k = 1, 1.64, 2.33 on val_heldout and on the seam and grip-change slices; conformal k per head at 1 % (the
   ceil((n+1)(0.99))-th standardised error), n counted in episodes (one error per episode per slice, its worst tick),
   not ticks (D38). Reuse `deep/standard_report` and the step-4 slices.
6. T7 (CPU, after the full job; `design/stages/03-s3-design.md`, "Q16 test protocol"): leave-one-policy-out over the
   9; pass = >= 99 % of the held-out policy's edges at or above the candidate's cap, then rank by speed kept
   (cap / v_edge) against s = 1 and the measured s (D45); conformalised quantile regression for the cap correction and
   the edge regression (world truth stands in for S2; say so); counterfactual replay (falls avoided, speed removed);
   governor rate from T2, Delta from T4 vs 0.5; extrapolation guard (where data runs out).
7. Safe-rule check (CPU, with T7): per policy and cell, falls in ticks where R-b was broken vs kept (stop distance
   with the mirrored curve vs free run ahead) and where R-c was broken vs kept (both motor levels); the speed each rule
   would have cost.

## 12. Report (REPORTS.md, newest first; facts only, no verdicts)
- Job facts: ids, nodes, tier, wall time, eps/min, episodes run / early-stopped / pruned / audited, failures, code
  hash, policy md5s, actuator model.
- Per test and policy: falls / n with the 95 % bound per cell, leg hits, off_terrain, speeds; the edge per line with
  the formula's prediction next to it (section 8); the D51 shift (0 ms vs realistic delay) per edge.
- Gate metrics: median and 95th percentile per policy and test (thresholds come later).
- Standstill drift per policy; torque-margin shares at both motor levels.
- T6, T7 and the safe-rule check tables.
- Small CSVs (< 200 MB) to `design/experiments/s3_tests_2026-11-28/` (subfolders t1-t8, t6, t7, safe_rule); raw
  outputs and traces stay on garuda / param.

## 13. Open for the user (do not choose)
- Tier A / B / C after the pilot (section 6).
- Q15 set-up details (section 3): plane and patch sizes, test-action definitions, tilted ground.
- T6: screen checkpoints now, round 2's best later, or both.

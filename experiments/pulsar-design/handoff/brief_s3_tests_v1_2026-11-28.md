# Brief: S3 pre-design tests T1-T6 (garuda; no training, no S3 code)

From the design session, 28 Nov 2026. Source plan: `design/handoff/s3_tests_plan_2026-11-28.md` (side chat, 04:15).
S3 is not final. These tests decide nothing: each one gives data for one open S3 choice
(`design/stages/03-s3-design.md`). The user reviews the results on 28 Nov in the evening (~19:30).

User's words (28 Nov, ~04:10, side chat): "S3 is not finalised yet though we can queue some tests which we should do
it so lets plan all these things as test in the main chat and ask it to write for the implementor and then we will
use garuda as it takes less time let's do this". So: build, test locally, then queue on garuda. Ask the user before
any step this brief does not cover.

## Rules (all still in force)
- Code style: `deep/STYLE.md` for every line (full names with units, one purpose per file, frozen dataclass configs,
  NumPy docstrings, Black 100, ruff). Every Codex / agy brief you write points to it; you review their output.
- Code goes in `deep/s3/harness/` (new package) with tests in `tests/s3/`. `deep` is not a scratch pad: no outputs,
  logs or run folders in the repo. Commit only when the user says, as the user, no AI attribution.
- **Harness only.** The tests wrap the existing policy with a command wrapper outside the policy (it clamps and ramps
  the stick, nothing else). This is test equipment, not S3: no belief, no S2, no limit formula inside it.
- The harness is the same one `brief_s3_physics_sweeps.md` needs (sweeps 1-9). Build it once, so both briefs use it;
  the physics sweeps themselves still wait for the user.
- **garuda (mech_cpu, CLUSTER_USER@garuda):** compute only through PBS `qsub`; nothing runs on the login node (no tests, no
  installs, no simulation; only qsub / qstat / reading files / editing our own folder). Never delete or move anything.
  Our folder only: `${PULSAR_HOME}/`. Container: udocker `s2py` (python 3.12, glibc 2.36) with
  `${PULSAR_HOME}/venv312`, `MUJOCO_GL=glfw` (memory `mech-cpu-cluster`; scripts
  `design/pipeline/mech/{udocker_setup.sh, udocker_smoke.pbs, fetch_drivers_tar.sh}`). Compute nodes have no
  internet: bring code and policy as tarballs. git there is 1.8.3: use tarballs, record the code hash.
- Simulation: the same evaluator stack and actuator code as the S2 collection (`deep/data/collection/`), MuJoCo 3.10,
  CPU. Actuators as decided 28 Nov (IMPLEMENTER task 8): organisers' leg curve, mirrored on the braking side; wheels
  on the sim model. Record the actuator model name and version in every episode.

## Common setup
- Policy under test: dark 62d9c6a (combined fast + lateral + stair networks, ranked 8th at 7.28 m/s on 21 Nov),
  fetched read-only from `energy-dust/dark` at that commit. **Check first:** the pinned `dark_submission` driver in
  `deep/data/drivers.json` is f1597e3 (22 Nov), a later commit. The plan names 62d9c6a. Use 62d9c6a and report its
  export path and md5; if it cannot be found or loaded, stop and ask (do not substitute f1597e3 silently).
- Results are policy-specific: they show where this policy fails, not S4's limits.
- 30 episodes per cell, same seeds across the cells of one test (paired). 30 episodes find where falls start; they
  do not prove zero falls (0 / 30 bounds the rate below 9.5 % at 95 %; zero-fall claims need >= 300).
- Ground: one flat plane far larger than any run (>= 200 m x 200 m); shapes (slope, patches) on one patch >= 150 m.
  off_terrain must be 0; record it apart from fall (Emin F19: 67 % of his fall flags were off_terrain).
- Delays 0 ms and gains nominal except where a test changes them. Episode: accelerate to the speed, hold 3 s, then the
  test action; 8 s total unless a test says otherwise. Then (user, 28 Nov, option 2) a **standstill phase** on every
  episode that has not fallen: if the robot is still moving, the command ramps to 0 at 2 m/s2 (the gentlest T2 ramp),
  then the command is held at exactly 0 for 10 s. A `phase` field (run-up, test, stop ramp, standstill) goes with every
  fall, leg hit and metric, so a fall in the stop ramp or the standstill is never counted as a fall of the test.
- Per episode, one CSV row: test id, cell settings, seed, policy commit, actuator model, fall (time, cause), leg hit,
  off_terrain, top and mean speed, tracking error per axis, stop distance, peak decel, peak slip, peak roll / pitch,
  peak torque share per joint, all world values.

### Gate metrics, also per episode (user approved 28 Nov: "Yes, add them"; data only, no thresholds)
From `design/sources/organiser_review_meet_2026-11-28.md`, section "Gate metrics and S3 additions". Each one a
column (or a few) in the same row; units in the column name; all from simulator truth at 50 Hz unless noted.
- Smoothness: base jerk RMS ||da/dt|| (m/s3, from the base linear acceleration); action rate RMS ||a_t - a_(t-1)||
  and action second difference RMS ||a_t - 2 a_(t-1) + a_(t-2)|| (policy action units); joint acceleration RMS (rad/s2).
- Command steps (each step in the command schedule: the start ramp and every test action): overshoot (% of the
  step) and settling time (s, to within 5 % of the new command) per axis.
- Height: |z - z_stance| mean and max (m); std(z) while |v| > 0.2 m/s (m).
- Tilt: max |roll|, max |pitch| (rad); in braking: peak pitch rate (rad/s) and minimum front-body clearance (m).
- Hip-side joints: mean |q_hipside| (rad).
- Wheel placement: minimum of x_front_wheel - x_CoM along the heading (m).
- Self-collision margin: minimum leg / wheel pair distance from forward kinematics (m), not only contact flags
  (e.g. wheel-wheel against 0.215 m).
- Effort: sum of tau^2 over the episode (N2 m2 s), peak contact force (N), mean mechanical power (W).
- COT = P / (m g v) with P = sum over joints of max(tau qdot, 0) (+ I^2 R if the battery model gives it); m includes
  payload; report it only where mean |v| > 0.5 m/s.
- Derating: share of ticks with |tau| / tau_avail(w) > 0.8, per joint group (tau_avail from the actuator model in use).
- Drift at zero command, measured in the 10 s standstill phase: position drift (m, horizontal), heading drift (rad),
  joint deviation from stance (rad, RMS and max per joint group), plus falls / leg hits in that phase. Also, where free,
  the same numbers over any other zero-command stretch, with its length (s).
- Tracking: yaw-rate error during pure vx commands; vy error (m/s); both as RMS.

## Drivers (user, 28 Nov: "yes with all 8 drivers"; "all the 9 drivers with superspeed")
All 9 policies: the 8 pinned drivers (superspeed and dark_submission f1597e3 included) plus dark 62d9c6a, so both dark
commits run.
T1-T3 run with all 8 pinned S2 drivers (`deep/data/drivers.json`: dark_submission, parttrain_C_full_s2,
shall_not_fall, auxppo_v2_hard_speed, lateral_auto8, deepak_him_ppo, dark_stair, superspeed), plus dark 62d9c6a.
T4 and T5 stay on dark 62d9c6a only. Report every driver separately (falls are policy-specific).
T1-T3 are the same axes as `brief_s3_physics_sweeps.md` sweeps 1-5: build one grid, run it once, and give both briefs
their tables from the same episodes (no double runs).

Size and seeds (open for the user, see "Open"):
- 30 seeds in every cell for all 9 policies: T1-T3 ~6,300 episodes per policy -> ~57,000 + T4 / T5 ~1,800 = ~59,000
  episodes of ~20-26 s (with the standstill). Rough: ~20 h on garuda's 4 nodes (from the 28 Nov sweep estimate of
  ~56,000 simulated seconds per hour; the pilot measures the real rate).
- Proposed, as for the physics sweeps (user agreed 3 + 30 there on 28 Nov): dark 62d9c6a keeps 30 seeds everywhere;
  the other 8 drivers get 3 seeds per cell, then 30 seeds at each driver's edge cell and its safe neighbour. Rough
  total ~22,000 episodes, ~8 h.

## Delays in the tests (user, 28 Nov: "test for B and C", D51)
- T1-T3 run every cell twice: at 0 ms delay, and at a realistic nominal delay held fixed (command legs 20 ms, wheels
  10 ms, observation 10 ms; spec section 7 midpoints). Each sweep still changes one thing; the pair shows how much a
  realistic delay moves each edge.
- T1's delay axis becomes a 2-D grid: command delay {0, 20, 40, 60} ms x observation delay {0, 10, 20, 40} ms, at each
  speed (Emin: delay is the main fall driver; the two kinds act differently).
- Size: about 2.15x the T1-T3 cells (~454 cells per policy instead of ~211). Rough totals: 3 + 30 seed plan ~45,000
  episodes (~17 h on garuda's 4 nodes); 30 everywhere ~125,000 (~43 h). The seed plan is still the user's choice; the
  pilot measures the real rate first.

## The tests (each tied to the open choice it informs)
| ID | What | Grid | Informs |
|---|---|---|---|
| T1 | Speed vs world, one axis at a time | grip mu {0.04, 0.1, 0.2, 0.4, 0.8, 1.6}; slope {-15, -8, 0, 8, 15} deg; payload {0, 5, 10, 20} kg; leg delay {0, 20, 40, 60} ms; each at command 2, 4, 6, 8 m/s | L1 v_max(w): does the formula sit where falls start? |
| T2 | Braking: release vs ramp | from 4, 6, 8 m/s to 0; instant release vs ramp a = 2, 3, 4, 6 m/s2; mu {0.1, 0.2, 0.4, 0.8, 1.6} | L2 `a <= g (mu cos(theta) - sin(theta))`; Ajhithesh's 4/14 vs 0/14 on our policy |
| T3 | Turn at speed | v 2, 4, 6, 8 m/s; turn command 5 levels 0.25-2 rad/s (0.25, 0.5, 1.0, 1.5, 2.0); mu {0.2, 0.4, 0.8} | L3 `abs(v w_z) <= mu g` |
| T4 | Grip change ahead (R4) | start grip mu0 {0.8, 0.4, 0.2}, then a patch with grip mu0 (1 - Delta), Delta {0.25, 0.5, 0.75, 0.95}; at 4, 6, 8 m/s; the command stays (no slow-down) | R4: what grip drop the policy survives blind; fixed Delta 0.5 vs learned |
| T5 | Delay x gains (Emin's interaction) | leg delay {0, 20, 40, 60} ms x kp {x0.6, x1.0, x1.2}, at 4 and 7 m/s, flat, mu 0.8 | L6 delay limit; mixes, not single axes |

Test actions (as proposed for the physics sweeps, 28 Nov): instant release = the command jumps to 0 in one tick; ramp
= v_cmd(t) = v0 - a t until 0; turn = the turn command steps to its level and holds 4 s; grip change = the robot
crosses the patch edge at full speed after the 3 s hold, then runs 4 s on the new patch.

Size: T1 ~2,280, T2 ~1,950, T3 ~1,800, T4 ~1,080, T5 ~720 = ~7,800 episodes. With the stop ramp (up to 4 s from
8 m/s at 2 m/s2) and the 10 s standstill, an episode is ~20-26 s instead of 8-12 s: about 1.8-2.2x the simulated
time. The pilot measures eps/min with the standstill on; the full-job estimate is recomputed from it.

## T6: S2 calibration for S3 (R3) — CPU, no simulation; garuda or the laptop-free option the user prefers
On the screen checkpoints (job 812102) now, and on round 2's best when job 812964 ends: for grip, slope, payload,
cmd_delay_ms, obs_delay_ms report the coverage of `mu_hat - k sigma` (share of ticks with truth below the bound) at
k = 1, 1.64, 2.33, on val_heldout and on the seam and grip-change slices; and the conformal k per head at 1 % (the
ceil((n+1)(1 - 0.01))-th standardised residual, as D33 already asks). Reuse `deep/standard_report` and the step-4
slices. It informs R3: can S3 trust sigma? The data must be read in a compute job, not on a login node.

## T7: learned-candidate check (user, 28 Nov: "plan it in the tests") — CPU analysis after T1-T5, no simulation
Protocol: `design/stages/03-s3-design.md`, "Q16 test protocol". On the T1-T5 episodes only:
1. Leave-one-driver-out over the 9 policies: fit on 8, test on the held-out one; repeat for each.
2. Pass rule: on the held-out policy >= 99 % of measured edges at or above the candidate's cap; then rank by speed kept
   (cap / v_edge) against the formula with s = 1 and the measured s (D45).
3. L-a (cap correction) and L-b (edge regression): conformalised quantile regression (Romano et al. 2019) on S2-style
   features from the world values (truth stands in for S2 here; say so in the report).
4. Counterfactual replay per candidate: falls it would have avoided, speed it would have removed.
5. L-e (governor rate) from T2's survived ramps per (mu, v); L-d (Delta) from T4's survival vs grip drop per speed,
   against Delta 0.5. L-c skipped (needs terrain heads).
6. Extrapolation guard: report where the world values leave the tested range (the candidate is off there).
Output: one table per candidate (coverage on each held-out policy, speed kept, falls avoided / speed removed) in
REPORTS.md and CSVs in `design/experiments/s3_tests_2026-11-28/t7/`. Code in `deep/s3/analysis/` with tests.

## Order
1. Harness + tests (local, synthetic only; no simulation on the laptop): wrapper clamp and ramp, grid builder,
   seeds paired, CSV schema, the 95 % upper bound `1 - 0.05^(1/n)`. Codex writes, you check, Codex / agy read-only
   review, `tests.run_all`.
2. Pilot job on one garuda node (`qsub`): 1 seed per cell of T1-T5 (~260 episodes). Report eps/min, off_terrain = 0,
   errors = 0, the policy loads, the actuator model is recorded. Stop and report if any fails.
3. Full job: T1-T5 at 30 seeds, split over garuda node1-4 (one PBS job per node, tests split so all end together).
4. T6 as its own CPU job.
5. T7 (learned-candidate check) as a CPU job once T1-T5 are done.

## Report back (REPORTS.md, newest first; facts only, no verdicts)
One table per test: per cell falls / 30 with the 95 % upper bound, leg hits, off_terrain, mean and top speed, stop
distance; the first cell where falls start along each axis; job ids, nodes, wall time, eps/min, code hash, policy
md5. Small CSVs copied to `design/experiments/s3_tests_2026-11-28/` (raw outputs stay on garuda). The design
session turns them into a page for the evening review.

## Safe-rule check from the same episodes (user, 28 Nov: decide R-b and R-c by this experiment)
No extra runs. Record what lets the design session test both rules offline on every episode:
- R-b ("can always still stop"): per tick, speed along the heading, grip and slope of the patch under the robot, and
  the per-joint speeds. Offline: stop distance d(v) = v tau + integral of v dv / a_max(v), with a_max from grip and
  the mirrored leg curve; R-b holds while d(v) fits inside the free run ahead.
- R-c (torque margin from the sim-to-real gap): two derating shares per joint group, the share of ticks with
  |tau| / tau_avail > 0.8 at nominal motor values AND at the lower-bound motor (k_t x0.7, voltage x0.7), plus the
  per-tick peak |tau| / tau_avail.
The design session then reports, per policy and cell: falls in ticks where R-b or R-c was broken vs kept, and the
speed each rule would have cost.

## Data reuse (28 Nov, D40)
The per-episode CSVs and the per-cell edges are also the first labels for S3's learned candidates (Q16: cap correction, edge regression, governor rate). Keep every column listed above, the seeds and the world values, so they can be refit later without rerunning.

## Open (ask the user; do not choose)
- Seeds for the 7 extra drivers in T1-T3: 30 everywhere, or the 3 + 30 plan (see "Drivers" above).
- Whether T6 waits for round 2's best or runs now on the screen checkpoints only.

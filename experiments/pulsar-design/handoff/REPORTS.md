# Reports from the implementation sessions

Newest first. One section per task: date and time, task, what was done, numbers (tests, hashes, job IDs,
timings), what is open or needs a decision. Facts only; decisions stay with the user and the design session.

## 29 Nov 2026, 14:50 - Task 9: S3 seeds run in parallel; job 5436 cancelled, full run restarted as job 5438

**Why.** Job 5436 ran 9 episodes/min per node with 94 workers. Wall per episode was the same as in the pilot
(56 s for 21.3 s simulated), and no other user's job was on node1/node2, so on average only about 8 of 94 workers
were busy. Cause: `check_cell` (deep/s3/edges.py:43) ran a cell's seeds one after another (up to 30 for a
confirmation, 28 min per cell), and lines waited on that chain. node1 also sat 1.8 h idle at the P2 barrier.

**Change (decisions unchanged).**
- deep/s3/edges.py: optional `prefetch(cell, seed_count, is_audit)` hook. It only fills the episode cache; the
  sequential check then reads the same rows in seed order, so every decision and line report is the same.
- deep/jobs/s3_tests/stages.py: `_prefetch` sends a cell's seeds to a seed thread pool at once and cancels the
  not-yet-started seeds after the first non-passing one. It is off with 1 worker.
- deep/jobs/s3_tests/episodes.py: the episode lock is per (cell, seed), no longer per cell.
- tests/s3/test_parallel_seeds.py: 3 lines with late-seed falls; the parallel and sequential line reports are
  byte-identical, and the parallel run overlaps seeds. run_all: 426 pass, 0 FAIL. The work is uncommitted.

**Measured from 5436 (P1-P2 lines):** the longest line needs 10 checks in a row (mean 2.9 in P1, 2.2 in P2), so
the speed is now limited by the total episode count, not by any one line.

**Runs.**
- 5436 (code v5) was cancelled at 14:40. P1 and P2 were complete, and 243 of 352 P3 lines were written. Its files
  are kept in s3_runs/s3_c_envsuite_v5.
- 5438 (code v6, RUN_NAME s3_c_envsuite_v6) runs P1-P5 on node1 + node2 at 96 cores each, with noise envsuite,
  BUDGET_HOURS=5 and a 6 h walltime. In minutes 1-3 it ran about 60 episodes/min per node with 0 errors.
  ETA about 17:00-17:45.
- The new code changes the plan hash, so v6 is a fresh run under one code version. Its P1-P2 limits will be
  checked line by line against 5436.

**Check v5 against v6 (17:10).** P1: 129 of 129 lines are the same. P2: 167 of 168 are the same. The one
different line is `deepak_him_ppo` T2 (line da6b87455111e56a14218bd9): cell 3, seed 009 (1777247651) passed in v5
and fell in v6, so v6 finds a limit at cell 2 and v5 finds none. Saved traces for the same cell and seed, sampled:
7 policies 1,237 identical and 0 different; `deepak_him_ppo` 14 identical and 146 different, with 0 outcome
flips in that sample. Cause: it is the only stateful policy (deploy.yaml
`policy_state: stateful: true, kind: recurrent, state_size: 256, reset_required: false`). Its GRU hidden state
lives inside the TorchScript module and is carried between calls (org/fast_aux/fast_aux/export_student.py:39-42).
S3 workers load each policy once, so each episode starts with the memory of the worker's previous, randomly
scheduled episode. The organisers' evaluator also loads once and reuses the policy across its battery
(eval_policy_dhav1w.py:1218), but in a fixed order. **User, 29 Nov: leave it as it is and mark it for now.**
`deepak_him_ppo`'s S3 limits are marked "not reproducible (GRU state carried between episodes), about +-1 cell".
Its other results stand. Options kept for later: reset the state at each episode start, or a fixed warm-up
episode; either means rerunning about 1,500 episodes of this policy (~15 min).

**After this run (from brief_s3_tests.md):** T6 on param (CPU, S2 calibration) and T7 + the safe-rule check
(CPU analysis). Neither simulates and neither is written yet. P6 is not planned.
**Open for design:** whether action timeouts should fail the pilot, and whether T1 should search one axis only.

## 29 Nov 2026, 08:30 - Task 9 step 3: S3 pilot on garuda done; full run P1-P5 started (job 5436)

User choices (29 Nov): evaluator noise ON (`--sensor-noise envsuite`, envsuite v1.2 values); all 9 policies;
"C except P6" (`LAST_PRIORITY=5`); garuda, at most 1-2 nodes, never full nodes, nothing on the login node.
S2 mass bug: left to the design session (not touched here).

**Code (deep, uncommitted, run_all 424 pass):** envsuite noise mode (`deep/data/collection/evaluator_noise.py`:
per-tick Gaussian ang_vel 0.02 rad/s, gravity 0.01, joint pos 0.003 rad, joint vel 0.05 rad/s, +-0.02 rad leg
jitter at reset; own RNG stream per seed; source envsuite 042099b suites.py:157, sim.py:396-466); cluster fixes
found by the pilots: old PBS has no `qstat -F json` and needs `pbsdsh --`; `dhav1w.xml` has "--" in a comment
(strict XML rejects it, MuJoCo accepts it: include scan now strips comments); the S3 job accepts a manifest
without the flagship; `param/s3_tests.sbatch` (param_iuac, pilot + full in one 12 h job, tested; not used now).
Synced as garuda `${PULSAR_HOME}/pulsar_deep_v5` (deep 4b2aa6e + diff da1fa872db88, untracked 41e4d81bee0d).
Policies: GitHub copies at the pinned commits with SOURCE.json (`s3_policies/*.laptop`).

**Pilot (job 5434, node1, 96 of 128 cores, 94 workers, noise on), `s3_runs/s3_pilot_v5b/pilot_report.json`:**

| Check | Result |
|---|---|
| policies load, md5 vs SOURCE.json | 9 / 9 |
| G0 geometry | 9 / 9 measured |
| exceptions, errors, off_terrain | 0, 0, 0 |
| cells | 402 eligible run, 192 out of the policy's command range (skipped by design) |
| seed determinism (3 seeds x 3 cells per policy) | 0 identical traces for every policy: seeds differ with noise on |
| rate | 20.1 episodes/min on 94 workers = 4.7 worker-min per episode; 25,970 simulated s per hour |
| action timeouts | 7, all `auxppo_v2_hard_speed` T2 `stop_timeout` (no stop within 15 s): a policy outcome |

Status printed "failed" only because the pilot code counts action timeouts as a pilot failure; the brief's
section 11 checks all pass, so the full run was started without a second pilot. **Design question:** should an
action timeout fail the pilot, or only be listed (current brief)? Code change waits for the answer.
Rate note: per worker 2.7x slower than S2 collection on garuda (job 5399: 1.05 x 12 s episodes per worker-min
with 28 workers); likely shared cores at 94 workers + S3 trace recording.

**Projected wall time from the pilot (planner, 3 / 4 hosts):** A 15.1 / 15.4 h (25,035 episodes);
B 19.8 / 20.4 h (39,012); C 25.1 / 25.8 h (48,177). More hosts barely help: sequential edge chains bound it.

**Full run:** job 5436, node1 + node2 at 96 cores each (32 per node left free), `RUN_NAME=s3_c_envsuite_v5`,
`BUDGET_HOURS=14`, P1-P5, noise on, `EXPECTED_WALL_S=150` (episode timeout 750 s; the default 10 s gave a 50 s
timeout and failed pilot 5432). Expected: P1-P3 (about tier A) in the first 14 h; resubmit with the same RUN_NAME
to resume P4-P5 (about 11 h more). param_iuac job 814205 (same run, queued until ~18:13) cancelled by the user's rule.
Failed attempts kept (never deleted): pilots 5424, 5427, 5429 (cluster fixes), 5432 (timeout setting).

## 29 Nov 2026, 05:15 - Tasks 11 (D53), 7 (fall heads), 12 (round 3 code) done; round 3 job submitted

Code (deep, uncommitted; synced to param `pulsar_deep_r3c`, COMMIT `4b2aa6e+round3 ... diff:edbe64e6a105`).
Codex wrote most of it; three Codex runs stalled on a lost network link at ~03:50 and Claude finished the rest.
tests.run_all 416 pass, 0 FAIL; e2e_dry OK. Read-only review: not done yet (Codex link down at the time).

**Task 11, D53 mass fix (CPU job 814186, rpcn421, 55 min; code hash in COMMIT above)**
- Fact the brief's formula missed: the collector scales every robot body by the world's `link_mass` (0.9-1.1,
  scene.py), not the payload. Right mass = 22.91 x link_mass + payload_kg. Scene check (99 scenes: 11 terrain
  families x payload 0/5/20 x link_mass 0.9/1.0/1.1): body_subtreemass = that formula within 0.0042 kg.
  (A first job, 814185, used 22.91 + payload: 41.9 % "wrong"; cancelled by Claude, output left in `out/`.)
- Wrong mass (|mass_kg - right| > 0.1 kg): s2_32k 10,636 / 30,034 (35.4 %; design check 10,624); round 3
  20,163 / 57,591 (35.0 %). Both: 30,799 relabelled.
- Pushed (kicked start, or push_count >= 1 with push_dv > 0 and a push label): wrong 1,874 / right 2,348.
  Fall within 1 s of the first push: wrong 0.558 / right 0.197 (s2_32k 0.573 / 0.192; round 3 0.550 / 0.199).
- Drop list `mass_bug_push`: 1,874 episodes; per set: train 892, val_fit 112, val_score 106, val_heldout 216,
  sealed test 260 (count only, never opened).
- Relabel shift on wrong-mass episodes: per-episode max, mean 31.7, max 76,354 (the large ones are blow-up ticks
  after the cut, where the wrong mass hid a huge drag term).
- Right-mass equality test: NOT 1e-6. 5,847 right-mass episodes differ at some ticks, max 0.0011 absolute
  (max 8.5 % relative at small values; typical 1e-5..3e-4 at single ticks). Cause found: the collector's speed is
  `mj_objectVelocity` at the base body's centre of mass (world frame), while the saved vx, vy, vz come from the
  organiser's root-link velocity at the body origin; they differ by omega x r when the body rotates. The relabel
  uses vx, vy, vz (as the brief says), so it carries the same small error.
- New split (s2_32k 16 folders + round 3 146 folders, held-out driver pinned to dark_stair):
  hash 043e13f7104d0fe7727f628e15a016ca1ebdfd2bc2ee6424bd92c350ca7a5ebb; train 39,206, val_fit 4,903,
  val_score 4,905, val_heldout 10,613, sealed test 12,269, excluded 15,729 = 13,855 "shares a world group with the
  held-out driver" (round 3 matched worlds put dark_stair and other drivers on the same world) + 1,874 mass drops.
  Pack: 35,785,813 rows, manifest sha256 419cf1e2...; label fix sha256 5cdebcf5691eb65e...; clean checks verdict
  warn (no FAIL), 0 masks. Files: `pulsar_runs/s2_mass_fix_20261129/out_v2/`.
- Code: `deep/data/cleaning/mass_fix*.py`, `mass_scene_check.py`, split `--drop-list --heldout --dirs-file`
  (drops after placement; no drop list = byte-equal split), pack `--label-fix` (relabel before labels are derived;
  `label_fix.sha256` in the manifest and in every run's DONE.json), `param/s2_mass_fix.sbatch`. Tests: 5.

**Task 7, fall heads**: fall_h05 / fall_h10 read_by S3 + S5. Labels unchanged: each head masks its own horizon at
the end of a no-fall episode (0.5 s / 1.0 s; the brief said 1.0 s for both, kept as coded, open for the design
session); ticks after the fall and blow-ups are masked. Collector flag `--record-fall-context` (default off):
t_fall, t_off_terrain (base outside the terrain field or the finite plane), fall_after_off_terrain, fall_segment,
segment_seconds. In the S2 collector the floor is an infinite plane, so leaving the field cannot raise the fall
flag; only the S3 harness has a finite plane. `deep/data/analysis/fall_rates.py` (per driver / segment). Fall
scoring (base rate, PR-AUC, ROC-AUC, reliability, ECE, low tail, lead time and false alarms at p 0.1 / 0.25 / 0.5,
seed spread) in the per-run report: fall_scores.csv, fall_reliability.csv. The fall-rate table for round 3 data is
not run yet.

**Task 12 code**: F1 two-part spike heads (auto: >= 50 % of train ticks at one value; p, mu, sigma; mixture mean /
spread; two-part prior in the trainer); F2 sigma floor 1 % of the (off-spike) train std; F3 Huber above 20 nats for
the gradient, logged loss unclipped; F4 warm-up 2 %, cosine to 10 %, early stop after 20 % of the cap without a
better val_fit; F5 every run publishes `best/` (best-checkpoint calibration + val_score / val_heldout predictions,
kept for job 2) and the per-run report scores only `best/`; F6 delays read_by S3, grip_margin / torque_headroom as
Gaussian heads (sigma floor 0.005 each, Claude's choice like the other ratio heads); 57 guesses. W2 (D34): fixed
test k sqrt(1/w + 1/P), fused path (no-grad float64 scan for the reset mask + the parallel recurrence). Check vs the
per-tick loop (8 x 3,000 ticks x 12 stores, CPU): 0 mask flips; error vs a float64 run 5.1e-6 of each series'
scale (the float32 loop itself 2.2e-6), so "equal to 1e-6" holds for the masks, not for the float32 sums (different
add order). Forward 63 ms vs 316 ms on CPU; GPU speed comes from the job's probe.
- Known gap: the per-run report still scores spike heads as plain Gaussians (head_gains.csv of spike heads is
  wrong until fixed; the step 0 gate uses the trainer's two-part gains, which are right). Will be fixed and the
  reports rebuilt in a CPU job after training, as in round 2.
- Golden tests re-captured only where the head table changed on purpose (s2a: DERIVED, KIND, READER, SIGMA_FLOOR;
  training: 2 legacy report hashes, predictions equal; data_b: 2 cleaning hashes). Each was checked to be equal with
  the old head table restored.

**Round 3 job (pre-approved)**: submitted twice with `--dependency=singleton`, same output folder (only one can
run; the second resumes and exits): 814190 (iitp reservation, rpgpu009 / rpgpu015) and 814191 (any GPU node).
Both PENDING (Resources) at 05:10: rpgpu009 has another user's job until ~06:40 at most, rpgpu015 a RIME job (8 h
limit), no other node has 2 free A100s. Output `pulsar_runs/s2_round3_20261129/job/`. Step 0 result follows here.
- 05:30 update: report fix done (spike heads scored two-part in the report: -log p at the spike,
  -log(1 - p) + Gaussian NLL off it, prior from the run's checkpoint buffers; `deep/standard_report/
  spike_scoring.py`, test). run_all 418 pass, 0 FAIL. Synced to `pulsar_deep_r3d` (COMMIT
  `... two-part report diff:3f32374db90b`); 814190 / 814191 (old code, never started) cancelled and replaced by
  814192 (iitp) and 814193 (any node), same output folder, no singleton (the singleton made the second wait for the
  first to end); a laptop watcher cancels the still-pending twin once one runs. Before: 814190 had been on a user
  hold; released on the user's word.
- 06:10 update: read-only Codex review done (out_review.md in the session scratchpad). Fixed before the start:
  the W2 reset mask is now a float32 scan (the review's borderline case P = 2, reading 3.6742348670959473 now gets
  the loop's decision; test added), a W2 self-check timeout now only skips N3, and the self-check result is not part
  of the resume receipt. Already fixed: two-part report scoring. Not fixed (facts for the design session):
  (1) negative payloads: the collector takes the payload off the base before the link_mass scaling, the relabel
  adds it after, so the relabel mass is off by |payload| x (link_mass - 1) (example -0.9 kg x 0.09 = 0.08 kg, about
  0.4 % of the drag term); (2) resume corner cases (best weights after a crash between best.pt and the resume slot;
  logged averages after a mid-interval resume; a failed W2 probe is kept on resubmission; job tables of a partial
  resubmission list only that submission's runs); (3) BF16 stitched export with spike heads (round 3 uses fp32).
  run_all 419 pass, 0 FAIL. Synced to `pulsar_deep_r3e`; jobs now 814195 (iitp) and 814196 (any node); 814192 /
  814193 cancelled before they started.
- 06:28-07:10: 814195 ran on rpgpu009 06:28-06:31 and FAILED in the pre-flight (the MPS check wanted an integer,
  the daemon prints e.g. "100.0"; fixed, `pulsar_deep_r3f`). The iitp jobs on this account get a user hold within
  seconds of submission (a `rime_ops` screen on the login node, 15 days; not ours, not touched); released each time
  on the user's word. Job **814208** (r3f) runs on **rpgpu015** since 06:41; pre-flight passed (W2 GPU check: 0 mask
  flips, fused 118 ms vs loop 696 ms, fixed rule). Step 0 alone: tcn_store 17.8 upd/s, lru 9.6 upd/s, GPU 44-47 %.
- RAM: each round 3 run holds 41 GB private host RAM (RssAnon, steady), so step 1 at 3 runs per GPU (6) would need
  ~246 GB on a 187 GB node. Fix `pulsar_deep_r3g`: a run starts only if (running + 1) x 41 + 16 GB <= RAM and
  41 + 4 GB is available now (4 runs at once, 2 per GPU). Applied inside the same allocation (the node kept): old
  scheduler SIGSTOP 07:07:55 (its batch script keeps the allocation), both step 0 workers checkpointed and exited
  07:08:20, new scheduler (lock `scheduler2.lock`, log `round3_swap_814208.log`) re-ran the pre-flight and restarted
  both step 0 runs from their checkpoints at 07:10 (training code unchanged, so the resume keys match). When the
  new scheduler ends, job 814208 is cancelled by Claude (the stopped old scheduler holds it until then).
- S3 on the spare cores (user's request): not started. Step 1 holds 4 x 41 = 164 GB of 187 GB; 26 S3 workers
  (MuJoCo + torch each) do not fit without holding back round 3 runs, which the S3 brief forbids. S3 stays with its
  CPU job 814205 (queued, expected 18:13). Launcher for a later chance: `deep/param/s3_on_round3.sh`.
- 08:30-14:20, out of memory: tcn_store step 0 gate **passed** (08:30), step 1 started; W2 probe passed (7.41
  upd/s >= 5, peak 11.9 GB GPU). The 41 GB per run figure was too low: a step 1 run holds ~58 GB (N2_s2 RSS) and
  more while it joins its predictions, so 4 at once ran the 187 GB node out of RAM. Killed by numpy
  `_ArrayMemoryError` or exit -9: lru step 0 run (after all 69,660 updates, so the "lru gate failed" was a crash,
  not the rule; N4 wrongly skipped), N1_K1_s0 and N1_s0 (at data load), N1_s1, N1_s2, N3_s0, N3_s1, N3_s2 (after
  all 69,660 updates, in the prediction step), N1_K2_s0, N3_K2_s0 (early stop at 15,900, then in prediction),
  N2_K2_s0 (exit -9 after DONE.json, before `best/`). Done cleanly: N2_s0, N2_s1, N2_s2. All checkpoints are kept.
- 14:28, second swap (user's yes): `pulsar_deep_r3h` = r3g + RUN_RAM_GB 62 (2 runs at once on 187 GB); test
  updated, run_all 426 pass, 0 FAIL; the other files that differ from r3g are S3 only, none in the training code
  hash, so resume keys match. r3g scheduler (pid 3168609) SIGSTOPped, no workers left; r3h scheduler (lock
  `scheduler3.lock`, log `round3_swap2_814208.log`, screen `pulsar_r3_swap2` on login09) resumes every failed run
  from its checkpoint and re-judges the lru gate; walltime end 06:36 on 30 Nov; estimate ~7 h of work.
- 15:14, lru step 0 gate **passed** on its real numbers (D55): best at update 69,450 of 69,660 (best_fraction
  0.997), final - best 0.0058 nats, payload gain -0.276 and stickiness gain -0.132 nats (better than prior), all
  heads finite, no NaN. N4 admitted; N4_K2_s0 started on cuda:0. A prediction-only resume takes ~43 min (2,605 s,
  data load included). Peak RAM with 2 runs: 108 of 187 GB. New ETA for all runs ~00:30, reports ~01:00 (30 Nov).

## 29 Nov 2026 - Task 10 (terrain labels for round 3, S3 gap G2): check done, read only; G2 heads skipped

- Saved per episode (s2_32k part files; round 3 uses the same writer): per tick `seen` (60), `clean` (60), `sent`
  (16), `truth` (67: body velocities, height = ray distance to the terrain under the base, slope, side_slope,
  contacts, slips, grip, ...), `t`, `epi`; per episode the world row (75 values incl. `step_m`, `step_tread_m`,
  `step_count`, `bump_m`, `bump_spacing_m`, `obstacle_m`, `wave_m`, `drop_on`, `grass`, `soil_on`, ...), `seed`,
  `mass_kg`, `deck_m`, `t_tilt`, `t_low_clearance`. No base position (x, y) per tick, no heading.
- (a) Rebuild offline: the terrain layout yes (the scene rng is `default_rng(seed)` and the seed is saved; same code
  gives the same geoms). The terrain family of the WORLD yes (from the world row). But "step height met in the
  last 1 s" and "roughness rms under the robot" need where the robot was on that layout at each tick: not saved.
  Only ways: replay every episode in MuJoCo (same code, seed, driver; cost = a new collection) or dead reckoning from
  body velocities + gyro yaw (drift over 12-60 s, not exact). Per-tick terrain class has the same problem.
- (b) Collector change if wanted: per tick `step_height_met_m` (max rise of the terrain under the wheels in the last
  1 s, from the existing height ray plus wheel contact positions), `roughness_rms_m` (rms of a few ray heights
  around the base), terrain family flags from the geom hit by the ray. Cost: 4-8 extra `mj_ray` per tick (small next
  to the physics step, roughly +5 % collection time; not measured), 2 + (families) new truth columns, which changes
  the truth width (new recorded heads; old data gets NaN columns). Not made (no collector change until the user says).
- So, by the rule "G2 heads only if the labels can be built": G2 is skipped in round 3. Episode-level terrain-family
  flags could be built from the world row if the design session wants them as labels (not done).
- Round 3 data (user, 29 Nov): train on both s2_32k (round 2 data) and the round 3 collection, after D53.

## 28 Nov 2026, 21:15 - Round 2 DONE: results, reports rebuilt, round 3 data; dashboard

- Job 812964 (rpgpu015): 96 / 96 main runs done (3 W2 stopped, D34), 0 failed; fill: lru base 6x x 3 and
  lru_wide base x 3 trained; tok x 3 and mtgru x 3 failed at start (`NotImplementedError: tok/mtgru does not
  support causal stitched training`: no stitched mode for those arms; not retried, user); 102 long-run checks.
  Cancelled on the user's word at 18:31 after all training, with only 13 / 102 per-run reports done.
- Why the reports were slow: not the code. A profile of one stitched val_score file on the laptop scored all
  2,102 segments in 210 s (80 % of it reading the data). The job's CPU guard (13:16, 27 Nov) put reports on cores
  40-47 at nice 19 beside 32 collection workers; they starved. Rebuilt in CPU job 813794 (rpcn354, 12 at a time,
  no collection): 46 min, 96 / 96 + 6 / 6 per-run reports, 0 failed; job tables in `report/job/`.
- Full-data reference match (16 folders) vs `s2_reference_2026-11-26/out/`: priors, label_stats,
  kinematic_baselines, hand_stores max diff 0; ridge_baseline 2.6e-8.
- Copied back: `design/experiments/s2_round2_2026-11-27/` (231 MB: report tables, telemetry, packing, stage log,
  collection log; `dashboard_data.py` + `dash_*.json`; `summary.txt`). Round 3 data stays on param:
  `pulsar_data/s2_round3_20261127_c`, 57,591 episodes, 146 batches of 399, about 1,750-3,800 episodes per hour.
- Gain, nats per tick vs prior (mean over 53 heads, mean of 3 seeds), val_score / val_heldout:
  tcn_store base -1.242 / -1.019, tcn base -1.192 / -1.060, lru base -1.214 / -0.786, attn_full K5 -0.983 / -0.788;
  K1 (truth in) -3.18..-3.20 / -3.09..-3.12; K2 (shuffled labels) +0.05..+0.25 / +0.14..+0.26;
  lru W7 +0.000 / -0.000, tcn_store W7 -0.027 / +0.122, tcn W7 -1.112 / -1.009. Full table: `summary.txt`.
- 3-seed wins / losses vs own base (2 SE, 53 heads), val_score; val_heldout; grip-change cells (of 265):
  lru W5b 8/0; 1/5; 12/0. tcn_store W3 6/8; 2/22; 14/12. tcn_store W4 0/4; 10/1; 0/4. W9 losses: lru 26,
  tcn 14, tcn_store 23. W7 losses: lru 47, tcn 30, tcn_store 47. Others mostly 0-3. Seam and sequence-time
  slices in `summary.txt`.
- Observations for the design session (no verdicts): W7 at the prior for lru and tcn_store (gradient reversal may
  have erased the trunk: check before judging); K5 below every base (not a ceiling at this budget); K2 at or above
  the prior (no leak seen).
- Dashboard (private artifact): https://claude.ai/artifact/822EXMbrVVZiZhkBRpKkXK (runs, collection, gains, wins,
  long-run blocks). The Pulsar Pipeline page was not edited (the design session maintains it).

## 28 Nov 2026, 21:00 - Task 9 steps 1-2 (S3 harness code) and task 8 done; pilot waits for garuda access; S2 mass bug

- Round 2 code was not in `deep` (built and synced to param from /tmp worktrees, never merged; /tmp wiped). Recovered
  from param `pulsar_deep` (rsync down, read only): 19 stale pre-refactor files dropped (paths git had deleted), 83 new
  + 39 changed files restored into `deep` (uncommitted). Lost: the two local fixes of 27 Nov (report processes nice 19
  + 4 BLAS threads; smoke records RAM instead of gating) - open for the next S2 job.
- Task 8: actuator model `measured_mirrored` (braking side = leg_curve(|w|), knee x2 / /2); `measured` unchanged.
  Checked: hip/thigh braking 13.834 N m at 20 rad/s, 38.71 at 5; knee 27.668 at 10. `actuator_version` saved for
  models other than the two legacy ones (old settings byte-equal). tests/data/test_actuator_braking.py (4).
- Task 9 code (Codex wrote, Claude checked; fresh Codex read-only review, 8 high / 10 medium / 3 low findings,
  17 fixed with a test each; agy not usable: needs a new Google login): `deep/s3/` (grid, timeline, command wrapper,
  world setup, episode hook, trace, metrics: tracking / gate / effort / torque margin / standstill; edges, formulas,
  geometry G0, policies.json with dark_62d9c6a = energy-dust/dark 62d9c6a3420b48f1dcead971a76c9a87554ffb35
  `submission/`), `deep/jobs/s3_tests/` (P1-P6 planner, budget, node split, resume with hash checks, stop rules,
  pilot), `garuda/s3_tests.pbs`, `garuda/fetch_s3_policies_tar.sh`, collection hook `episode_hooks.py` (opt-in).
  P1 = 514 cells (454 T1-T3 + 60 T4/T5). tests.run_all 384 pass, 0 FAIL; e2e_dry OK; ruff clean.
  Not built yet (later brief): T6 / T7 / safe-rule analysis.
- **Bug found (S2 data, for the design session):** the collector's `mass_kg` was `mj_getTotalmass(model)`, which
  counts the `terrain` body (geom density mass). In `data_s2/s2_32k` 10,607 of 30,056 episodes (35.3 %) record
  72,979 kg up to 1.7e10 kg (robot 22.91 kg + payload). It feeds the push force (`mass_kg dv / 0.1 s`,
  episode_world.py) and the air-drag term of the resistance truth (episode_truth.py:277). Fixed in code:
  `model.body_subtreemass[base_id]`. Round 3 data (812964) used the old code: not checked yet. What to do with the
  S2 / round 3 data is open.
- Choices coded behind settings where the brief was silent (S3_CODEX_SUMMARY, scratchpad): plane 400 m, low-grip
  patch 150 m, T4 seam 0.05 m ahead of the front wheel, TEST tail 0.2 s after a terminal command, pushes in the
  heading frame, P6 = second cell toward the easy side, gate breaches empty until thresholds exist.
- Open for the user / design session: (1) sensor noise: the evaluator adds none, MuJoCo is deterministic, so with
  `--sensor-noise off` (default) the 30 seeds of a cell may be identical runs; the pilot checks bit-identity of 3 seeds
  on 3 cells per policy (part of Q15). (2) T1 edges are searched one axis at a time (e.g. no speed edge under 20 kg).
- Next: garuda pilot (one node, cores as free), needs the user's `mech_cpu` session.

## 27 Nov 2026, 23:30 - Round 2 (812964): 51 / 99 done; W2 stopped and moved to round 3 (user, D34)

- 23:05: 51 done, 0 failed (all 30 lru, K5 x 3, tcn_store base / W1 / W3 / W4 / W5a / W5b / W6-W9 / K1 / K2 for
  the first seeds); collection 34,873 episodes. Median updates/s per run (3 per GPU): lru 8.9-10.2, K5 12.8-16.9,
  tcn_store 17.6-24.0 except W2 1.1 (per-tick loop, `store_updates.py` `surprise_sums`).
- Question to the design session: `handoff/question_w2_2026-11-27.md`. Its reading: the W2 rule as briefed
  (`|z - b/P| > 3/sqrt(P)`) fires on ordinary noise (10.6 resets/s in a numpy check, median P 4.8). User: option 4
  (D34): stop W2 now, keep the folders, run W2 in round 3 with the fixed rule `|z - b/P| > 3 sqrt(1/w + 1/P)` and a
  fused fast version tested equal to the loop, plus a resets-per-second / mean-P check on no-change stretches.
- Done 23:24: a second job step (`w2_stop_812964.sh`) ends every `tcn_store_W2_s*` training process: s0 stopped at
  update 20,250, s1 at 8,500 (exit -15); s2 is ended when it starts. Folders kept; in the run table they are
  "not run, design decision D34". The other 96 runs go on; expected end ~09:00 on 28 Nov.
- Open for round 3 (code, later): fixed W2 rule + fused version + reset-rate check (question file, answer items 2-4).

## 27 Nov 2026, 13:25 - Round 2 progress (812964): 14 / 99 done, 0 failed; CPU starvation found and fixed live

- 13:15: 14 runs done (lru base, W1, W5a, W5b, W6-W9 seeds 0-1, K1/K2 seed 0), 0 failed; collection 15,322 episodes.
- lru runs had dropped to 4.5-6.6 updates/s (8.4-8.8 at 06:53), GPU use 43-52 %, load 78-83 on 48 cores: one
  `deep.standard_report` process used ~12 cores (95 threads, unlimited BLAS) and the 33 collection processes ~12.
- Live fix (no restart): CPU guard as a job step (`cpu_guard_812964.sh`, every 60 s): training on cores 0-15,
  collection 16-47, reports 40-47 at nice 19. 13:22: lru runs 9.8-10.5 updates/s, GPU 89-92 %, load 30.
- Code fix (local, for the next sync): report processes run at nice 19 with 4 BLAS / OpenMP threads.
- ETA at the recovered speed: ~18 h for the remaining ~85 runs (about 07:30, 28 Nov), then fill items and reports.

## 27 Nov 2026, 06:20 - Round 2 running: job 812964 (rpgpu015, iitp), batched + MPS, 3 runs per GPU, ETA ~24 h

- Batched job 812944 (04:35): batched alone speeds (updates/s) tcn 29.5, tcn_store 23.8, attn_full K5 19.5, lru
  10.5 (one-at-a-time was 4.7 / 4.3 / 4.6 / 1.7). Total per GPU without MPS at k = 1 / 2 / 3: tcn 29.3 / 37.2 /
  39.0, tcn_store 23.8 / 34.0 / 35.0, lru 10.5 / 18.3 / 20.3, attn_full 19.5 / 19.7 / 20.3. Collection failed
  there (PyYAML missing in the venv): installed offline from our uv cache (pyyaml 6.0.3) in an srun step of the job;
  a 3-episode test with all 8 drivers and the round 3 flags passed. Stopped after k = 3 on the user's question.
- 812949 (05:30, k = 3 without MPS): ran 6 runs; collection worked: 399 episodes in 610 s (2,354 per hour, 44
  workers), then 1,752 per hour (32 workers); 958 episodes when stopped for MPS (user: "restart").
- RAM: each training process holds ~16 GB (node 187 GB); collection workers ~0.8 GB each.
- MPS (user asked; `nvidia-cuda-mps-control -d` in the job, MPS=1): smoke 812958 at k = 3, per run updates/s:
  tcn 16.1-19.4 (13.0 without), tcn_store 15.9-18.8 (11.7), lru 9.8-10.1 (6.8), attn_full 10.1-10.6 (6.8);
  total +27..55 %. Its RAM check rejected k = 3 (peak 0.89 with the collection and the data-table step running),
  so it chose k = 1 (estimate 958 h, a bug in my check): stopped, k = 3 set by hand in packing.json + stages.jsonl,
  resubmitted as 812964. k = 4 / 5 with MPS were not measured. Code fixed locally: RAM is recorded, not gated.
- 812964: MPS on, pre-flight passed, 6 runs training, collection on (`pulsar_data/s2_round3_20261127_c`).
  Estimate at k = 3 with MPS: ~24 h for the 99 runs (tcn ~1.2 h, tcn_store ~1.2 h, lru ~1.9 h, K5 ~1.9 h per run).
- MIG (user asked): not available without admin rights (MIG mode Disabled on rpgpu015).

## 27 Nov 2026, 04:40 - Round 2: first run stopped (too slow), batching added, packing rule changed by the user

- 812917: stopped in pre-flight (my check compared the test-sealed pack, 24,779 episodes, with the folder
  total 30,056); fixed, resubmitted as 812919 on rpgpu015 (reservation iitp), pre-flight passed
  (train 16,738 / val_fit 2,103 / val_score 2,102 / val_heldout 3,755), smoke ran 1 h 09 min, then
  cancelled on the user's word ("stop the job"). No main run started; nothing deleted.
- Smoke 812919 (one sequence through the net at a time, 8 per update; updates/s, median after the first log):

  | base | alone | 2 per GPU | 3 per GPU | 4 per GPU | GPU memory per run |
  |---|---|---|---|---|---|
  | tcn_store | 4.31 | 3.34, 3.26 | 2.71, 2.66, 2.64 | - | 4.9 GB |
  | tcn | 4.66 | 3.76, 3.63 | 3.11, 3.02, 3.10 | - | 4.9 GB |
  | lru | 1.67 | 1.54, 1.58 | 1.45, 1.39, 1.46 | 1.13, 1.08, 1.09, 1.15 | 5.0 GB |
  | attn_full (K5, 60 s) | 4.59 | 3.41, 3.41 | 2.39, 2.42, 2.38 | - | 4.9 GB |

  Losses at update 300 equal across packings (same seed, same sampler). At the 70 % line: ~330 GPU-hours,
  ~7 days on 2 GPUs (walltime 4 days).
- Collection in 812919: every batch failed in 10 s (400 episodes not divisible by matched worlds K = 3); 0
  episodes. Fixed: 399 per batch, stop after 5 failed batches in a row.
- User (27 Nov): "write batching and use full gpu capacity and both gpus". Done in code:
  - batched stitched training: the sequences of a (micro-)batch are padded at the end to the longest (store pad
    row: channel-mean inputs, NaN labels) and run together, 12 s chunks of 600 ticks, state carried detached;
    `train.stitch.is_batched` (default true), `train.stitch.micro_sequences` (0 = whole batch). The stitched
    validation prediction is batched the same way (32 sequences per forward).
  - test: batched == one-at-a-time for tcn_store, tcn, lru, attn_full and with W1/W2, W3, lru W1, W7 on, mixed
    sequence lengths: losses (1e-5) for one and several chunks, gradients when no sequence is cut; micro 1 = full.
    Chunk windows are now fixed 600-tick windows (was: per-sequence 12 s time windows), so the truncation points
    can differ by a tick or so from before; the forward is the same.
  - packing rule "throughput" (user: full GPU capacity): k per GPU rises while k x slowest run speed rises and
    GPU memory < 90 %; brief B's 70 % line kept as `--packing-rule speed_floor`. Max probed: 8 per GPU.

## 27 Nov 2026, 03:00 - Round 2 job submitted: 812917 (pulsar_s2_round2), PENDING (Priority)

- User OK (27 Nov): "Full job now", any free gpu node, collection with the 8 pinned drivers. Not committed (the user
  commits); code synced to `pulsar_deep` = merged tree, COMMIT `4b2aa6e+round2-uncommitted diff:61e1b448a022`,
  411 files SHA-256 equal; patch kept locally (session scratchpad `agents/round2_final.patch`).
- Tests on that tree (laptop): `tests.run_all` **346 pass, 0 FAIL**; `tests.e2e_dry` E2E OK, LOADER PATH OK; ruff clean
  on every changed / new file. New suites: test_stitching 6, test_switches 11, test_controls 5, test_collect_round3 6,
  standard_report (data 1, scoring 2, runs 2), test_round2_job 5 (CPU dry run of the whole job).
- Fixed during the merge: two test suites left `torch.set_num_threads(1)` set (broke the training golden and S2-14 in
  later suites); W6 added `physics_inputs` to `FEATURE_GROUPS` (broke s2a golden: now `ROUND2_FEATURE_GROUPS`); the
  screen's new `--experiment` flag changed the CLI golden (help suppressed).
- Job: `param/s2_round2.sbatch` -> `python -m deep.jobs.round2`; OUT `pulsar_runs/s2_round2_20261127/`; 4-day
  walltime; pack + split of job 812102 (split SHA-256 9af9e796..., same as the design reference split).
  Stages: pre-flight (val_score 2,102 / val_heldout 3,755 episodes, pack ~30,056, disk, 2 GPUs) -> data tables
  + full-data reference match (CPU) -> smoke (tcn_store, tcn, lru, attn_full K5 at 60 s; alone, then packed k = 2..6
  per GPU with collection on; 70 % speed line, 90 % GPU memory) -> 99 runs in one queue, slowest first, share 1/k per
  GPU -> per-run report (runs + step 4) -> fill queue (extra seeds, tok / lru_wide / mtgru, lru 6x, 60 s long run)
  -> job tables (runs.csv, head_gains.csv, pairwise / wins per switch vs own base).
- Collection: round 3 flags on (matched worlds K = 3, exciting segments, OU noise, carried robot values; patch-change
  count = today's rule, as no number was given), 7 drivers read from `pulsar_cluster/drivers`, superspeed (pinned
  cade18f82f, downloaded with gh, SHA-256 checked) in `pulsar_data/round3_inputs/drivers/`, scripts read from
  `pulsar_cluster/src/stack/scripts`; out `pulsar_data/s2_round3_20261127/`; RAM ceiling 0.85 (job option).
- Batch: one sequence through the network at a time (user: "use batch size as one"), 8 sequences per update.
- Open: fill item 1 reads "within 2 SE of its base" as "no head wins on all three seeds" (please confirm);
  exciting-segment sizes are placeholders (`ExcitingSegmentOptions`); `deep/jobs/round2` duplicates some of
  `deep/jobs` (telemetry, GPU slots, dry mode), to be folded in after this job.

## 26 Nov 2026, 23:20 - Round 2 code (tasks 1-2): started; open questions for the design session / user

- In progress, nothing committed, nothing submitted. Agents (bili, tmux session `agents`), each in its own git
  worktree off 4b2aa6e: Codex part 1 (stitching D29/D30, W5 age_mode), then part 2 (W1-W4, W6-W9, K1/K2/K5, the
  `round2` matrix 69 + 21), then part 3 (round 2 node job incl. B3 queue / packing / collection / fill queue, with a
  CPU dry mode); Codex collector flags (round 3); bili claude the standard report module `deep/standard_report/`.
  Codex + agy read-only review of the merged diff after that; then tests.run_all and tests.e2e_dry.
- Questions (agents are told to keep the least committal option behind a config value until answered):
  1. **Batch in stitched mode**: an update = 8 stitched sequences (24-60 s, about 3.5x the ticks of 8 episodes), or
     the same tick count as today (about 2-3 sequences)? It sets what "69,660 updates" costs. Default in code: 8
     sequences (`train.stitch.batch_sequences`).
  2. **W5 has two modes** (capped_12s, none) but one slot in the 69-run matrix. Which one, or both (+6 runs per
     base that has W5)? Registered for now: capped_12s.
  3. **W1 on tcn_store**: its 16 stores are not tied to heads unless W4 is on. Leak all 16 stores, or only the
     ground-head stores (needs W4)? Registered for now: all. lru W1: keep cap on all units, or a subset?
  4. **D30 in training**: robot values are scored per episode segment. Should the training loss also skip robot
     heads across seams (e.g. mask them for a while after a seam), or is it scoring only? Code: scoring only.
  5. **K2 with episodes of unequal length**: donor labels cut to the receiver's length, missing ticks masked? (code
     default; flagged).
  6. **Exciting segments (collector)**: the brief gives no rates or sizes (hard brake decel, wheel-spin command,
     action-step size, how often each). Placeholders in config until given.
  7. **Report module reference match**: the laptop has about 2 GB free RAM, so the full 16-folder match cannot run
     here. Plan: match on the one-folder smoke outputs (out/smoke, out/step4/smoke) and the 30 screen runs'
     runs.csv / head_gains.csv locally; the full-data match as a short CPU job on param (needs your OK). OK?
  8. **K5 attn_full on 60 s stitched sequences**: attention over up to 3,000 ticks with chunked backprop; the
     cost is measured in the smoke stage. If it does not fit, run K5 unstitched (12 s, as in the screen)?
- **User's answers (26 Nov, 23:30)** and what the code does now. Choices marked "(delegated)" were made by the
  implementer because the user said "do / choose what is better for the model". They are provisional, each one is a
  config value, and the design session may overrule any of them.
  1. "do what is better for model" -> (delegated) **8 stitched sequences per update** (more ticks per update:
     less gradient noise, more seams seen; costs ~3.5x ticks per update, measured in the smoke stage).
  2. "both" -> **W5a capped_12s and W5b none** for tcn_store, tcn, lru: main matrix 78 runs + 21 controls = **99**.
  3. "i dont know choose the best for the model" -> (delegated) **W1 leaks all 16 tcn_store stores** (without W4
     the stores have no head assignment, so "ground-head stores only" is not defined); lru W1 caps the keep gate
     on all units. The ground-heads-only scope stays as a config value (`net.store_leak_scope`, needs W4).
  4. "idn" -> (delegated) **scoring only**: the training loss keeps every robot-head label (a mask would throw away
     labels; the seam slices will show if the robot heads suffer after a seam).
  5. "yes" -> K2: donor labels cut to the receiver's length, receiver ticks without a donor label masked.
  6. "assume for rpi 4b" -> exciting segment sizes set for the real robot whose policy runs on a Raspberry Pi 4B
     (50 Hz control); the values are kept within the drivers' existing command and action ranges and will be listed
     here when the collector code lands. Implementer's reading of the answer; please correct it if it is wrong.
  7. "no gpu test only final job run" -> the full 16-folder reference match runs inside the round 2 job (CPU
     stage, once), result in `OUT/report/reference_match.json`; locally only the one-folder smoke match.
  8. "k5 on 60s is a must" -> K5 = attn_full on 60 s stitched sequences; chunked attention made memory-efficient
     (KV cache, SDPA, micro-batching), no fallback to 12 s.

## 26 Nov 2026, 20:55 - S2 step 4, seeds 1-2 (20 screen runs) on GPU: done, outputs copied back

- Brief: handoff/brief_s2_step4_seeds12.md. Job **812665** (pulsar_s2_step4), param_iuac **rpgpu015**
  (reservation iitp; rpgpu009 was held by job 812521 rime-ns-all, the user chose rpgpu015), 2 x A100 80 GB.
  COMPLETED, exit 0, elapsed **27:00** (19:20-19:47; h1_s0 check 186 s, then 20 runs in 22.7 min).
- Code: param folder pulsar_runs/s2_step4_20261126/ (new): code/ = deep 4b2aa6e (git archive, first on
  PYTHONPATH; venv of pulsar_deep), scripts/ = copy of s2_reference_2026-11-26 (scripts, split.json,
  out/priors.csv + priors_summary.json; design originals unchanged). Changes in the copy only: `--runs-dir`,
  `--device {cpu,cuda}`, `--batch` 1..256 (job: 32 = trainer pred_batch; GPU cap tok/attn_full 32), model and
  batch stores on the device, unit conversion on the device as in deep.predict, one host copy per batch;
  Bernoulli/Gaussian losses, scalers, masks, c_k, scoring on the host as before; TF32 off; head_eval sums
  moved to host before the float64 totals. 358 files uploaded, md5 equal.
- Local test (laptop CPU, memory-capped, 4 episodes of s2_collect_5399_full): copy vs originals bit-equal on
  every HeadRows field and fit totals for h1_s0, tok_s0, attn_full_s0, mtgru_s0; --estimate path ran.
  (The 1-folder smoke was not run: ~1 GiB free while the seed-0 CPU runs were using the laptop.)
- **h1_s0 GPU check** (`--check-only`, all 16 folders): counts equal (val_fit 2103 / 965,454; val_score
  2102 / 969,563; val_heldout 3755 / 1,752,465); c_k max |diff| vs calibration.json **1.1e-15**; calibration
  report max |diff| **3.8e-8** (val_heldout bern contact_RR mean_p); logged fit gain max |diff|
  **4.94e-6 nats** (saturated); first batch vs deep.predict max difference 0.
- Runs: **20 done, 0 failed** (gpu0: tok_s1 attn_full_s2 mtgru_s1 mtgru_spread_s2 mlp5_s1 h1_s1 tcn_s1 lru_s1
  lru_wide_s1 tcn_store_s1; gpu1: the same arms with the other seed). Every run passed its own full-screen
  check: calibration max |diff| 3.1e-8 .. 1.03e-6, fit gain max |diff| 4.83e-6 .. 6.84e-6 nats. Per-run
  time 109-123 s (repredict) / 130-143 s (with scoring).
- GPU memory (nvidia-smi every 30 s): peak **10,174 MiB per scoring process** (one per GPU), 1,366 MiB for the
  check process.
- Copy-back: **design/experiments/s2_reference_2026-11-26/out/step4/<run>/** for the 20 *_s1 / *_s2 runs, 6 files
  each (repredict_summary.json, slices_score.csv, val_score_episode_sums.npz, val_heldout_episode_sums.npz,
  events_score.csv, event_windows.csv) = 120 files, 1.6 GB, md5 equal to param. Not copied: per-process
  pairwise.csv / wins.csv (10-arm subsets), logs. The design session's `--pairwise-only` is not run here.
- Open: nothing deleted on param (pulsar_runs/s2_step4_20261126/ stays). Nothing committed.

## 26 Nov 2026, 17:10 - task 6 prepared, waits for the user's approval (nothing submitted)

- Proposal: design/experiments/deep_refactor_2026-11-26/param_jobs/s2_full_job_resume.sbatch (the original
  s2_full_job.sbatch is unchanged). With the same OUT_ROOT: if inputs/pack/manifest.json and
  inputs/split.json exist, the job runs the folder / episode check and pack.verify (SHA-256 of every
  mapped file) instead of packing again; both pass -> pack skipped, the screen resumes (runs already DONE
  are skipped by the screen); either fails -> the job stops. inputs/ present without a complete pack ->
  the job stops (no overwrite). Fresh OUT_ROOT -> pack as before.
- Checked: `bash -n` passes; pack.verify(dir) exists at the cluster code commit 6423590. Not run anywhere.

## 26 Nov 2026, 17:00 - training style pass committed, by Claude

- deep/training (without job/) went from 639 ruff findings to 0; full names, annotations, NumPy-style
  docstrings, `with` for every open file. Checked after every file against the training golden (8
  sections: sampler order, lr curve, mlp5 / tcn / h1 runs, state dicts, kill + resume, legacy H1 and
  ridge runs, old checkpoint loaded by new code), the experiments golden, test_trainer, test_train_p1
  and the mutation tests: all equal / passing at every step.
- New structure: trainer.py = RunTrainer (the run loop as a class, setup order kept: seed, model,
  optimiser, checkpoint RNG) + fit; accumulation.py (AccumulateOptions, loss_sums, accumulate);
  trainer_logging.py (log record, best.pt); run_outputs.py (run, train_run, done_ok, model_record;
  trainer re-exports them); store.py (Store, StoreRows) and raw_sets.py (read sets, scalers, store
  build) under preparation.py; prediction.PredictionOptions; experiments.py is now the CLI over
  round1_plan.py (RoundBudget, RunInputs), prediction_files.py (load_pred) and run_comparison.py
  (compare); legacy/: LegacyRun + BundleRequest (run_inputs.py), FeatureNetTraining class.
- Kept on purpose: config / DONE / checkpoint / metrics key names, Store and Prepared attribute names,
  the Killed exception name, trainer.build_model and trainer.accumulate as patch points, the text
  sites tests/test_mutations.py edits (write_pred opening; guard line, site string updated to the
  renamed variables), the CLI flags of train / experiments.
- API changes (callers updated): compare(..., B=) -> bootstrap_count=; predict(model, store,
  PredictionOptions(...)); accumulate(model, store, members, pos_weight, AccumulateOptions(...));
  net_screen / fade_round(RoundBudget(...)); feature_cache.features(data, BundleRequest(...), ids,
  dirs); train_nn / train_rival / train_seq take a LegacyRun.
- The resume key changes again (hashing.CODE now lists the new training modules), as in every step.
- trainer.py is 324 lines and legacy/net_training.py 300 (both near the 300 aim, left as they are).
- Full checks: run_all **308 pass, 0 FAIL**; e2e dry OK, LOADER PATH OK. One fix on the way:
  test_s2data imported PackedSource through deep.training.trainer; it now imports it from
  deep.training.sources, where it lives.

## 26 Nov 2026, 16:30 - jobs step committed (86215be split, style pass in the next commit), by Claude

- Golden first (old code, tests/golden/test_jobs_golden.py + jobs.json, 6 sections): every task field of
  the real graph (235 tasks) and the dry graph (195) with costs and post-GATE4 spawn; a whole dry job
  (state of all 234 tasks, every DONE.json, report.json per task and the rest, status.json keys, report
  file names, telemetry header); score_pred / block_se / group_gain / win_rule / complete_rounds / LR rule
  on fixed arrays; nvidia-smi parse of a stored text; screen run list + summary (stub pool); --help text of
  job.run and job.screen. Masked: times, updates/s and what follows from it (packing, GPU use), paths,
  hashes that contain the repo path.
- Found while restyling: P6's top_arms order is the order the GATE4 tasks finish (parallel threads), so it
  is not fixed between runs (the set is). The golden now compares that list sorted; I re-captured those two
  entries from the old code (git archive 7f7a488). No code change for it; it is a record-order fact.
- Structure: deep/training/job/{tasks 1130, scheduler 603, report 334, gpu_worker, telemetry} lines ->
  deep/jobs/: graph/ (task_model, rules_loader, context GraphContext + JobInputs, builder + 3 stage
  modules + spawn, adapters by kind: preflight, data_tasks, training_runs, gpu_runs, packing, scoring,
  gates; adapters.REAL), scheduling/ (Scheduler + SchedulerOptions over mixins DependencyRules,
  GpuAccounting, TaskResults, JobEnd; call.py Call, RunningTask, GpuInterval), report/ (status_page,
  final_report FinalReport, score_tables, report_page, table_values), gpu_worker (Pool, local_pool),
  gpu_process (ProcWorker), worker_spec (WorkerOptions, WorkerSpec), telemetry (TelemetrySettings),
  dry + dry_trainer, run, screen (ScreenData). Largest file 305 lines.
- Kept on purpose: rules.json path, Task field names and GraphContext attributes (records and every
  adapter read them), the NotWired class name (it is in saved error text), adapter function names
  (pre_b0, k1, ... are graph IDs), literal train_config(ctx, arm, seed, variant) calls inside each control
  (deep.experiments.controls parses them; `python -m deep.experiments list` is byte-equal), HTML templates
  (report.html and status.html equal before / after with times masked).
- Cluster entries: deep/training/job/ now holds rules.json and 3 thin entries. param/s2_node.sbatch calls
  `python -m deep.training.job.run`; param/s2_screen.sbatch calls `python -m deep.training.job.screen`. No
  other script (garuda/, kaggle/) calls a job module. Flags unchanged. Switching the scripts to
  `python -m deep.jobs.run|screen` is a design-session decision.
- API changes inside the repo (callers updated): GraphContext(rules, out, inputs=JobInputs(...), gpus,
  pool); Scheduler(tasks, ctx, SchedulerOptions(cpus, poll_s, should_resume, ...)); Telemetry(out, gpus,
  progress, TelemetrySettings(every_s, smi, t0)); Pool(gpus, data, procs_per_gpu, is_local,
  options=WorkerOptions(device, trainer, loader)); LocalPool -> local_pool; block_se / score_pred B ->
  bootstrap_count. Default S2_LOADER is now deep.jobs.gpu_worker:default_loader (no script sets it).
- Checks: jobs golden 6/6, test_s2job 19/19, experiment registry 6/6, ruff 0 and black clean on deep/jobs,
  the entries and the golden (was 816 findings after the split). Full checks: run_all **308 pass, 0
  FAIL** (experiments golden 3/3, jobs golden 6/6); e2e dry OK, LOADER PATH OK.
- Still open (unchanged): deep/training style findings (642, from the training step); task 6 (resume fix)
  waits for approval; agy needs a new login. Nothing pushed.

## 26 Nov 2026, 14:30 - experiments registry committed (7f7a488), done by Claude (Codex limited until 16:09)

- Golden first (old code): canonical-JSON hash of every config from `experiments write` (all + factorial 42,
  all + oneoff 38, --only nets 50, --only fades 21), the 30 run configs the screen submits (pool stubbed),
  the 235 graph task ids and the 151 config.json files of the dry job (`job.run --dry`, same override as
  test_s2job). The dry configs are equal on two runs. After the step all three sections are equal.
- New deep/experiments/ (604 lines): `Experiment` frozen record (name, arm, seeds, variant, budget, stage,
  plan_section, source, is_wired, aliases); `REGISTRY` + by_name / by_stage / by_source; families read their
  source: e1_arms (graph E1/EX tasks from tasks.build(rules.json), screen arms, round-1 net screen),
  controls (S1R, S1A, K1-K5: variant and seed read from each adapter's train_config call), switches_l6,
  stress_l7, legacy_round1 (experiments.plan both switch modes + fade_round). `python -m deep.experiments
  list [--stage s2] [--source ...]`: 189 entries, 8 not wired (the 8 L7 cells).
- The three places now read one definition: screen.py ARMS / --seeds default and experiments.py H1,
  SWITCH_OFF/ON, FADE_PAIRS, NETS, ROLE, H1_NET live in the family modules; tasks.py exposes its smoke
  variant tuple as SMOKE_VARIANTS (same values). tasks.py still reads rules.json directly, as before.
- Mismatches recorded as aliases, not changed: rules.json `H1_noH5` = screen / trainer `h1`; rules
  `attn_full` = round-1 `offline_ref`; rules `tcn` .. `tok` = round-1 `A_tcn` .. `D_tok`.
- Plan section "unknown" (none written in code or notes): screen[*] (10), round1 labels_M1/M2/M3,
  round1 job1 curve_25 / curve_50, L7[*] cells (rules.json l7 has no note).
- Checks: run_all **302 pass, 0 FAIL** (new suites: experiments golden 3/3, registry 6/6); e2e dry OK; ruff
  + black clean on the new files; `experiments write` and `job.screen` flags unchanged.
- Next: jobs (tasks.py 1126 lines split into deep/jobs/), with Codex after 16:09.

## 26 Nov 2026, 13:20 - training split committed (0a1742d), done by Claude after Codex hit its limit again

- Codex stopped at 13:04 ("usage limit, try again at 4:09 PM"). Before that it captured the training golden
  from the old code (tests/golden/training.json + training_ckpt/, 1.1 MB): sampler order and lr curve,
  mlp5 / tcn / h1 runs (metrics, state dict, final checkpoint, val_score predictions, calibration, DONE),
  kill + resume, train.py legacy H1 and ridge runs, and an old-code checkpoint loaded by new code.
- I split the files by moving code verbatim (no logic edits):
  trainer.py 1441 -> 481 lines (loss_sums, accumulate, fit, _log_step, model_record, done_ok, run,
  train_run) + run_config.py (TRAIN, NOT_IN_KEY, train_cfg), hashing.py (CODE, sha_*, canon, code_hash,
  resume_key), sources.py, preparation.py, sampler.py (Sampler -> EpisodeSampler), schedule.py,
  checkpoint_io.py, prediction.py. train.py 765 -> 193 lines (CLI, _run_pack, _run) + training/legacy/
  (settings, rows, feature_cache, net_training, sequence_training, outputs, rivals). Private helpers used
  across files got public names (atomic_json, atomic_torch, autocast_context, rng_state, set_rng_state,
  trim_metrics, predict_rows). Logger names unchanged (s2.trainer, s2.train).
- CODE (hashed into the resume key) now lists the nine training modules instead of trainer.py, so the
  resume key changes again (as in every step).
- My checks: training golden 8/8 equal; run_all **293 pass, 0 FAIL**; e2e dry OK; mutation tests retargeted
  (write_pred now in legacy/outputs.py) and still catch every mutant; `python -m deep.training.train` flags
  unchanged.
- Not done from the brief (left for Codex after 16:09, or for a decision): the RunConfig dataclass tree
  (Codex's unwired draft was not kept), a `Trainer` class around fit() (fit is still one 185-line function),
  and the style pass on the moved code: ruff shows ~450 old findings (208 missing annotations, 75 long
  lines, short names like tr / prep / st kept from the old code).

## 26 Nov 2026, 12:40 - data_b committed (a370053): dataset, pack, split, clean, analysis as packages

- Codex: deep/data/dataset.py, pack.py, split.py, clean.py, analysis.py -> episodes.py, labels.py, bundles.py,
  sequence_bundles.py, pack/, split/, cleaning/, analysis/. Callers in deep/s2, deep/training, tests updated;
  param/s2_pack.sbatch only its python env-check import line. `python -m deep.data.split|pack|clean|validate`
  run with the same flags. Golden data_b: 11 sections equal, including a pack written by the old code
  (tests/golden/data_b_pack, 1.5 MB) read back by the new PackedView with equal hashes.
- Codex read-only review, fixed: (a) the packer filled NaN for a world column missing from a short
  worlds.npz row; old code raised IndexError -> restored + check `short_world_row_raises`; (b) validate used
  Path.glob (directory names taken literally) while split/load use glob.glob -> back to glob.glob;
  (c) `assert len(CHANNELS) == FRAME_SIZE` restored in analysis; one unused import removed.
- Not changed, for the design session: (1) the feature cache now pickles `deep.data.bundles.Bundle`; the
  new code reads old entries, but code from before this commit cannot read new entries -> do not share one
  S2_FEATURE_CACHE folder between old-code and new-code jobs (or version the cache key: design choice).
  (2) sequences(): next-frame targets are now computed before the history fill, not after; equal for all
  built-in fills (they do not touch frames), differs only for a custom fill that changes episode frames.
- My checks: run_all **285 pass, 0 FAIL**; e2e dry OK; ruff clean on deep/data and deep/s2. Over 300
  lines: cleaning/raw.py 342, pack/writer.py ~340, bundles.py 307.

## 26 Nov 2026, 11:55 - data_a committed (71fae5c): collection as a package

- Codex: deep/data/collect.py (880 lines) -> deep/data/collection/ (terrain, scene, actuators,
  sensor_wrapper, episode_runner, episode_world, episode_truth, config, episode_parts, cli). collect.py is now
  a 6-line CLI entry, so `python -m deep.data.collect` (kaggle/run.py, param/*.sbatch, garuda/*.pbs) is
  unchanged. Golden data_a (recorded arrays, metadata, CLI help and all 21 flags, 3 synthetic rollouts) equal.
- Codex read-only review (agy login expired, see below): one real bug fixed - the measured-leg wrapper had
  renamed its parameter `dq`, so `actuator.limits(dq=...)` raised TypeError; restored `dq` + new check
  `measured_limits_keyword_dq`. Five extra old/new rollouts (raw mode, start kick with --delays-always,
  timeout across a part flush) matched byte for byte; worker job pickles.
- Expected, not changed: trainer `CODE` now lists data/collection/sensor_wrapper.py, so the resume key of
  runs started before this refactor differs (true for every refactor step). Whether old runs need a
  compatibility path is a design question.
- My checks: run_all **271 pass, 0 FAIL**; e2e dry OK; ruff + black clean on changed files. Files over 300:
  episode_truth.py 321, cli.py 302, episode_runner.py 302, clean.py 658 (data_b), trainer.py 1402 (training).
- Laptop: root disk was full (740 KB free) from my test outputs in /tmp. Nothing deleted: old step test
  folders moved to ${HOME}/claude_scratch_overflow/oop_test_runs (root now 6.9 GB free); new
  test runs go there.
- agy (antigravity) needs a new Google login by the user: both review calls stopped with "authentication
  timed out". Codex reviews in read-only mode until then.

## 26 Nov 2026, 10:05 - s2c review fixes committed (19bdec1)

- agy (two halves): no more broken library attributes / keywords found. Its two "output key renamed" claims
  are false (old metrics.shift already returned "columns", old baselines already wrote "samples").
  Fixed: renamer leftovers in comprehension names (plots/worlds.py, plots/jobs.py), `r` -> `layer`,
  trees error text `predict(is_validation=True)`, deep/s2/__init__.py docstring. ruff clean on all deep/s2.
- Open (style only, for a later pass): functions over ~40 lines (compare_predictions 121, slice_masks 84,
  continuous 73, binary 68, _plot_amounts 111, plot_data 100, plot_gpu_timeline 93, ...), files over 300
  (evaluation/report.py 336, importance/scoring.py 344, plots/compare.py 324), NumPy docstring sections on
  most public functions; heatmap vmax = nan when all permutation scores are NaN (pre-existing).

## 26 Nov 2026, 09:50 - s2c committed (d280508), finished by Claude after Codex hit its usage limit

- Codex stopped mid-step ("usage limit, try again at 11:07"). It had captured the s2c golden from the old
  code (tests/golden/s2c.json at 09:04:51, before any new module existed) and built the packages with an
  automated token renamer. That renamer also renamed library attributes and keywords; found and fixed:
  `y.var()` -> `truths.truth_variance()`, `np.histogram(bins=)` / `histogram2d(bins=)` -> `bin_count=`,
  `scatter(s=120)` -> `slice_name=120`, `fig.colorbar(ax=)` -> `axis=`, and tests' `experiments.compare(B=)`
  -> `draw_count=` (experiments.compare still takes B). A keyword scan against the old calls finds no more.
- Old flat modules removed (evaluate, metrics, rivals, importance, plots); plot_run split into one helper per
  figure (plots/run_report.py), plot_job_graph into graph / layout / state helpers.
- My checks: run_all **259 pass, 0 FAIL** (s2c golden passes); e2e dry OK; ruff + black clean and pyright
  0 errors on the four new packages + baselines.py (3 sklearn-stub `early_stopping` ignores, 1 scipy
  spearmanr ignore). README section added. agy review running.
- Next: data_a, data_b, training, experiments, jobs need Codex (back at 11:07).

## 26 Nov 2026, 09:05 - s2b committed (networks + losses)

- Codex: nets.py, guesser.py, fades.py -> deep/s2/networks/ (16 files) + deep/s2/losses.py. My checks: run_all
  **252 pass, 0 FAIL** (s2b golden 32/32); e2e dry OK; ruff/black/pyright clean. Old-code checkpoints of all
  9 arms + both H1 models (tests/golden/s2b_ckpt, 288 KB) load strictly with equal outputs.
- Style exception kept on purpose (state_dict keys): short nn.Module names sc, ch_m, ch_s, x_m ... theta
  (full list in the s2b Codex report). A key map would allow full names: design decision.
- agy review, open for the design session (all pre-existing or unclear, not changed):
  (1) H1 Core._decode puts actions at index 1, so without F1 the order is [summary, actions, means]
      (same as old guesser.py line 161; changing it breaks checkpoints);
  (2) AttnFull periods buffer built on CPU at import (device under torch.device("cuda") contexts);
      trunk_step torch.full without float32; (3) solve_scale cache key via json default=str (numpy scalars in
      extra become strings); (5) Tokens age zeros without dtype; (7) mha drops is_causal when a mask is given;
      (8) blocks.py 363 lines, TOL name (used by tests), lazy import of private loss helpers.
  Fixed: zip(strict=True) in tcn / attention streaming loops.

## 26 Nov 2026, 08:55 - task 1: job 812102 (pulsar_s2_full) result

- State **COMPLETED**, elapsed **02:19:14** (sacct), node rpgpu009, code 6423590. Screen ended 08:19:07, exit 0.
- Runs: **30 / 30 done, 0 failed** (10 networks x seeds 0-2, 23,220 updates each, batch 8 episodes, fp32).
- Summary file (param): `pulsar_runs/s2_full_20261126_r2/screen/screen_summary.json`; keys `status`,
  `compare_vs_ref`. Compare = `experiments.compare(run, h1 same seed, split="val_score")` tallies over the
  guesses: **A = this run better, B = h1 better**, tie = within the bootstrap error. h1 runs are the reference.
- Per run (DONE.json + last metrics.jsonl line; GPU mem = `gpu_mem_mb` of the last log step; upd/s =
  `updates_per_s` of the last log step; best val_fit = score and update of checkpoint/best.pt, report only):

| run | status | updates | params | elapsed s | upd/s | GPU mem | best val_fit | vs h1: nll_gain A/tie/B | r2 A/tie/B | logloss A/tie/B |
|---|---|---|---|---|---|---|---|---|---|---|
| attn_full_s0 | done | 23220 | 438623 | 491 | 45.9 | 5037.4 | -1.1761 @ 18700 | 23/11/8 | 18/7/17 | 10/1/0 |
| attn_full_s1 | done | 23220 | 438623 | 486 | 39.6 | 5037.7 | -1.1979 @ 20050 | 27/10/5 | 22/6/14 | 11/0/0 |
| attn_full_s2 | done | 23220 | 438623 | 495 | 38.9 | 5037.7 | -1.1905 @ 16650 | 30/10/2 | 17/7/18 | 10/1/0 |
| h1_s0 | done | 23220 | 357215 | 378 | 47.6 | 4988.2 | -1.0271 @ 21250 | ref | ref | ref |
| h1_s1 | done | 23220 | 357215 | 147 | 47.4 | 4988.2 | -1.0304 @ 22750 | ref | ref | ref |
| h1_s2 | done | 23220 | 357215 | 127 | 174.9 | 4988.2 | -1.0133 @ 18350 | ref | ref | ref |
| lru_s0 | done | 23220 | 398813 | 533 | 37.1 | 5381.7 | -1.2627 @ 22900 | 30/12/0 | 19/7/16 | 9/2/0 |
| lru_s1 | done | 23220 | 398813 | 530 | 43.3 | 5381.7 | -1.232 @ 22600 | 29/11/2 | 21/6/15 | 11/0/0 |
| lru_s2 | done | 23220 | 398813 | 518 | 47.5 | 5381.7 | -1.2801 @ 22150 | 28/11/3 | 24/6/12 | 10/1/0 |
| lru_wide_s0 | done | 23220 | 398813 | 715 | 28.8 | 5381.7 | -1.2543 @ 18950 | 36/5/1 | 20/8/14 | 9/2/0 |
| lru_wide_s1 | done | 23220 | 398813 | 699 | 47.2 | 5381.7 | -1.2378 @ 22600 | 31/8/3 | 25/3/14 | 11/0/0 |
| lru_wide_s2 | done | 23220 | 398813 | 646 | 48.3 | 5381.7 | -1.2384 @ 18500 | 32/8/2 | 25/6/11 | 10/1/0 |
| mlp5_s0 | done | 23220 | 122463 | 150 | 250.8 | 4944.8 | -0.9394 @ 21250 | 6/10/26 | 8/5/29 | 0/0/11 |
| mlp5_s1 | done | 23220 | 122463 | 98 | 142.7 | 4944.8 | -0.9456 @ 17650 | 4/7/31 | 8/9/25 | 0/0/11 |
| mlp5_s2 | done | 23220 | 122463 | 90 | 244.8 | 4944.8 | -0.9474 @ 18700 | 7/6/29 | 10/4/28 | 0/0/11 |
| mtgru_s0 | done | 23220 | 400735 | 964 | 15.4 | 5081.5 | -1.0813 @ 14000 | 25/7/10 | 12/7/23 | 7/4/0 |
| mtgru_s1 | done | 23220 | 400735 | 1162 | 15.3 | 5081.5 | -1.124 @ 14450 | 24/7/11 | 11/7/24 | 6/5/0 |
| mtgru_s2 | done | 23220 | 400735 | 1317 | 14.8 | 5081.5 | -1.0348 @ 11300 | 20/13/9 | 12/4/26 | 9/2/0 |
| mtgru_spread_s0 | done | 23220 | 400735 | 793 | 24.6 | 5081.5 | -1.0418 @ 10300 | 22/10/10 | 11/5/26 | 9/2/0 |
| mtgru_spread_s1 | done | 23220 | 400735 | 871 | 23.9 | 5081.5 | -0.9898 @ 11050 | 23/8/11 | 12/4/26 | 7/3/1 |
| mtgru_spread_s2 | done | 23220 | 400735 | 846 | 34.1 | 5081.5 | -1.031 @ 12050 | 22/10/10 | 12/5/25 | 10/1/0 |
| tcn_s0 | done | 23220 | 398659 | 282 | 74.8 | 5003.9 | -1.1227 @ 21250 | 32/10/0 | 31/5/6 | 10/1/0 |
| tcn_s1 | done | 23220 | 398659 | 222 | 75.1 | 5003.9 | -1.1243 @ 22750 | 34/8/0 | 32/7/3 | 11/0/0 |
| tcn_s2 | done | 23220 | 398659 | 319 | 100.7 | 5003.9 | -1.1133 @ 18350 | 34/8/0 | 33/4/5 | 10/1/0 |
| tcn_store_s0 | done | 23220 | 400224 | 237 | 105.5 | 5015.6 | -1.1712 @ 13700 | 38/4/0 | 25/7/10 | 10/1/0 |
| tcn_store_s1 | done | 23220 | 400224 | 304 | 70.0 | 5016.5 | -1.1971 @ 15700 | 38/4/0 | 29/5/8 | 11/0/0 |
| tcn_store_s2 | done | 23220 | 400224 | 298 | 70.0 | 5015.8 | -1.1583 @ 14100 | 37/5/0 | 27/7/8 | 10/1/0 |
| tok_s0 | done | 23220 | 406383 | 1523 | 16.5 | 6804.6 | -1.1037 @ 17550 | 31/11/0 | 30/6/6 | 10/1/0 |
| tok_s1 | done | 23220 | 406383 | 1731 | 12.8 | 6800.7 | -1.1138 @ 22600 | 32/10/0 | 31/8/3 | 11/0/0 |
| tok_s2 | done | 23220 | 406383 | 1814 | 13.0 | 6801.7 | -1.1012 @ 18350 | 30/12/0 | 29/3/10 | 10/1/0 |

- Local copy of the raw files: session scratchpad `oop/job812102/raw.txt` (summary + 30 DONE.json + last
  metrics lines). No verdicts here: the design session and the user read it.

## 26 Nov 2026, 08:20 - s2a committed (targets + features packages)

- Codex: targets.py -> targets/ (heads, groups; 226 lines), features.py -> features/ (13 files, all <= 300).
  My checks: run_all **220 pass, 0 FAIL** (s2a golden 14/14; s0/s1 golden files untouched); e2e dry OK;
  ruff/black/pyright clean on the new packages. Old checkpoint loaded strictly, 17 tensors equal (Codex).
- agy review: its 5 "MUST" items are all PRE-EXISTING in the old features.py (not refactor errors), so not
  changed (fixing could change numbers). Open for the design session, Torch paths only:
  (1) np.float64 decay * torch tensor in delay_lags / events / ema: crash on CUDA, float32 -> float64 on CPU;
  (2) batched calibration size not checked in batch() / FeatureStream.step();
  (3) FeatureNormaliser.normalise on torch tensors: numpy mean/std (device / dtype);
  (4) TorchBackend.constant_like via np.asarray (CUDA tensors), where() re-wraps tensors;
  (5) peak_keep <= 0 allowed; 1e-300 log floors flush to 0 in float32.
  Also: zero-tick episodes crash the torch EMA; FeatureConfig.validate allows lag_fade_s <= 0, thin_box <= 0.
  Fixed (safe): cache thinned ages in ThinnedHistory, `is_motoring` name, GPU-sync comment, per_joint name.

## 26 Nov 2026, 07:45 - s0 committed (d2a0973), s1 committed (093a3ab), s2a running

User (asleep, /goal): continue the refactor step by step, fix errors, check end to end, commit locally per
step. Everything stays private and local (no remote, no push).
- s1 (Codex, brief step_s1.md): sense.py -> frame_layout (21 lines), physics_channels (152), fills (90),
  history (243). Checks (mine): run_all **203 pass, 0 FAIL** (s1 golden 18/18, s0 golden 13/13); e2e dry OK;
  ruff/black/pyright clean on deep/s1.
- Callers that used the hidden global fill: dataset.features, dataset.sequences, tests/run_tests.py,
  tests/s2/test_features.py. Behaviour notes (none changes a reproducible old result): train.py's legacy path
  now computes FillStatistics for `zero_after_norm` (it raised "needs the training mean" before); unseeded
  `user` fill has one rng stream per build (was a global unseeded rng); streaming with custom fades now matches
  batch exactly (old diff ~1.5e-14).
- agy (neon) review: 0 behaviour issues; fixed by me: docstrings (shape/dtype/mask/count), CopyFill float64,
  newest-row check back to the old np.allclose tolerance, _saved_int rejects bool and takes np.integer,
  averages guard, int(episode_id) seed. Not done (open): fade_times_s int->float coercion (could change saved
  JSON / cache keys); HistoryConfig.from_dict reading new field names too.
- Later steps (briefs in the session scratchpad oop/: common_rules.md + step_s2a, s2b, s2c, data_a, data_b,
  training, experiments, jobs): one Codex run each, then my checks, agy review, fixes, local commit.
- Job 812102 at 07:13: 17/30 runs DONE, 4 running, 0 failed; updates/s mlp5 251, tcn 75-101, tcn_store
  70-105, h1 47, attn_full 40-46, lru 37-43, lru_wide 29, mtgru_spread 24, tok 17, mtgru 15.

## 26 Nov 2026, 07:10 - task 2 follow-up: the 4 agy NICE items fixed (by Claude, at the user's request)

- (3,4) physics.py `world_feasibility_checks` / `count_hard_settings`: argument `world_parameters`, NumPy
  Parameters/Returns, module docstring names hard-setting counts.
- (5) sampler.py `World`: values stored as field `parameter_items: tuple[tuple[str, float], ...]` (+ a
  non-compared lookup dict); `World.from_parameters(mapping)` builds it; `.parameters` stays a read-only view;
  `__reduce__` removed (plain dataclass pickling works); `__eq__` explicit, order-independent, World only;
  `asdict(world)` now works.
- (6) `_from_unit` uniform branch wraps `float(...)` (same float64 value). Note: some drawn values are still
  `int` (patch_count, step_count, obstacle_count, start, wave_count, push_count) because they take the
  integer nominal value directly; not changed, as it could change saved files. Open for the design session.
- Tests: +2 (asdict/read-only/World != dict; `_from_unit` returns float for uniform/loguniform/int/poisson).
  `tests.run_all` **180 pass, 0 FAIL**; golden equal; e2e dry OK; ruff + black clean on s0/tests; pyright
  0 errors on deep/s0; git status file list unchanged.
- sampler.py is now 316 lines (aim 300). Splitting World into its own file would change the plan's file
  layout, so not done: open for the design session.

## 26 Nov 2026, 06:50 - task 2 (s0 review fixes) done, not committed; task 1 job 812102 running

**Job 812102** (06:16 check): RUNNING on rpgpu009, 16:46 of 12:00:00. Pack/split/clean done as in the handover.
Screen started 06:11:28; first run folders h1_s0, lru_s0, mtgru_s0, tcn_s0. Full report when it ends.

**s0 fixes**: Codex (`bili codex exec -s workspace-write`) ran brief `step_s0_fix.md` (paths moved to the deep
session scratchpad; the design copy is unchanged). s1 NOT started: it waits for the s0 commit.
- My own re-run: `tests.run_all` **178 pass, 0 FAIL** (176 + 2 World pickle/spawn tests); golden hashes equal
  (test_s0_golden.py only renamed 2 call sites: `sampler.checks` -> `world_feasibility_checks`,
  `sampler.hard_setting_count` -> `count_hard_settings`; expected hashes untouched); `tests.e2e_dry` E2E OK +
  LOADER PATH OK; ruff + black clean on deep/s0, tests/s0, tests/golden; ruff I clean on the 5 import files;
  `git status` file list equal to before; s0 files 104/279/239/299 lines.
- Files changed: deep/s0/{commands,parameters,physics,sampler}.py, deep/data/{analysis,clean,pack,split}.py,
  deep/s2/plots.py, deep/training/trainer.py (CODE hash list gains s0/__init__.py, so the code hash changes),
  tests/golden/test_s0_golden.py, tests/run_tests.py, tests/s0/test_sampler.py.
- Pre-existing, not fixed (as the brief says): 7 touched older files still fail full ruff/black.
- agy (neon) re-review: 2 MUST, 4 NICE. Both MUST checked and **not real**: plots.py passes ruff E402/F401 and
  `matplotlib.ticker` is used (line 60); analysis.py:198 is not a pyright error (the file has the same 5
  pyright errors before and after, at lines 96, 314, 348, 350, 357).
  NICE, real, open for the user: (3,4) `world_feasibility_checks` / `count_hard_settings` lack NumPy
  Parameters/Returns and take `world` not `world_parameters`; (5) `dataclasses.asdict(World)` fails
  (pickle/copy/spawn work; callers use `to_dict`); (6) `_from_unit` uniform branch returns np.float64, others
  wrap `float(...)`.
- Backup of the tree before the fix: session scratchpad `oop/worktree_before_s0fix.tgz`.

## 26 Nov 2026 — data_b refactor ready for review

- `tests.run_all` moved from 271 pass to 284 pass, 0 FAIL. The 11 golden hash sections captured before the conversion still match. The dry run printed E2E OK and LOADER PATH OK.
- The new reader verified both shards of the 1,409,908-byte old-code fixture and matched the stored arrays by hash, shape and dtype. The split hash, pack manifests, cleaning artifacts and feature-cache key also match. The cluster pack was outside local verification.
- The new API uses `episodes`, `labels`, `bundles`, `sequence_bundles`, `SplitOptions`, `PackWriter` and `cleaning`. The existing CLI paths remain available. Old Phase 1 config keys and cached Bundle class references have compatibility checks. The trainer source hash tracks the moved modules.
- Ruff and Black pass for 39 new or moved Python files. Pyright reports 0 errors and 0 warnings. The six CLI help outputs and exit statuses match the baseline. Worktree changes are scoped to data_b. No commit was made.
- The full API migration, file counts, verification and baseline lint reports are in the [data_b scratch report](/tmp/claude-1000/-home-noblehalogen-InterIIT26-deep/e9b294ab-71f1-4d3d-90e6-51ecc6fc9b91/scratchpad/oop/data_b/data_b_report.md).

# Handover to the implementation sessions (VS Code, repo `deep`)

Last updated: 26 Nov 2026, 22:30, by the design session. The design session rewrites this file when the work
changes; implementation sessions report back in `REPORTS.md` next to it (append, newest first).

## Your role

You are the **implementer and orchestrator** for the pipeline code. You work in `${PULSAR_LOCAL}/deep`,
started as `bili claude` in VS Code's terminal (billion-context: terminal only, never install its Claude plugin).
- You write code, run tests, sync code and data to the clusters, submit and watch jobs.
- Codex and agy are your coding agents, reviewers and researchers, always through bili:
  `bili codex -- exec -s workspace-write --skip-git-repo-check -C <repo> -o OUT - < BRIEF` (writes code),
  `bili codex -- exec -s read-only ...` (reviews), `bili codex -- --search exec ...` (web research),
  `bili antigravity -- -p "$(cat PROMPT)" --model gemini-4-neon-high < /dev/null` (reviews; paste the files in the
  prompt, start it with "Do not use any tools or run any commands. Everything you need is in this message.
  Answer directly."; keep it under ~120 KB). Run them in visible terminal tabs. You check what they claim.
- You do **not** decide design questions (maths, what a stage guesses, which network, which budget). Those come
  from the design session through the user. If a brief is unclear or a result needs a decision, write it in
  `REPORTS.md` and tell the user; do not choose.
- Memory is shared with the design session (this project's memory folder is a link to the pulsar one). The rules
  in memory, `~/.claude/CLAUDE.md`, `deep/CLAUDE.md` and `deep/STYLE.md` all apply.

## Hard rules (from the user, all still in force)

- Code style: `deep/STYLE.md` for every line (full names with units, one purpose per file, classes for state,
  frozen dataclass configs, NumPy docstrings, Black 100, ruff). Every Codex/agy brief points to it.
- `deep` is not a scratch pad: no outputs, logs, run folders or one-off scripts in the repo.
- Commit only when the user asks, as the user (`jayinaksha`), **no AI attribution** lines. Keep the repo local
  ("offline") until the user says push.
- param_iuac: work only inside `${PULSAR_SCRATCH}/` (ours: `pulsar_deep`, `pulsar_data`,
  `pulsar_runs`, `.uv-cache-pulsar`, `.uv-python-pulsar`). `deep` and `data` there are not ours.
- Never delete or move anything on param, garuda or any other machine until the user says so.
- Never touch other people's uv folders or jobs (RIME jobs run on the same account: never cancel them).
- No work on login nodes: only `sbatch`/`qsub`, status, reading. Checks that read many files go in a job.
- Never sync changed code into a `pulsar_deep` folder that a queued or running job uses: use a new folder
  (`pulsar_deep_v2`) or wait until the job ends.
- No simulation or real training on the laptop; tiny synthetic tests are fine.
- Never put tokens or passwords in job environments or prints.

## State now (rewritten 26 Nov 2026, 22:30, by the design session)

### Code
- `deep` main: commit `4b2aa6e` (refactor plan v2 done: s0, s1, s2a-c, data_a/b, training, experiments, jobs,
  style passes; run_all 308 pass). Nothing pushed. On param, experiments run from `pulsar_deep` (synced, commit
  stamped), never from per-job code copies (memory `param-use-pulsar-deep`).

### Results so far (S2)
- Screen job 812102 (10 arms x 3 seeds) done; full step-4 scoring done (seed 0 on the laptop, seeds 1-2 your job
  812665). Analysis scripts and outputs: `design/experiments/s2_reference_2026-11-26/` (README; `out/`,
  `out/step4/`). The design story: `design/stages/02-s2-final-design.md`; decisions D24-D33 in `design/LEDGER.md`.
- Key facts the design rests on: networks far above ridge; on the held-out driver constants (grip, motor, delays)
  are worse than the prior; after a mid-run grip change every arm fails; all episodes are ~12 s; tick_s +0.75 =
  its 1 ms floor above the label's 0.47 ms spread; 77-90 % of ticks at nominal for most constants.

### Jobs on param
- None of ours running. Folders kept: `pulsar_runs/s2_full_20261126_r2/`, `pulsar_runs/s2_step4_20261126/`.

### Lessons from today (keep them)
1. `sbatch --export=ALL,DATA=a,b,c` cuts `DATA` at the first comma. Build lists inside the job, or export the
   variable before `sbatch` and pass `--export=ALL`.
2. A pack check must compare with the **known** totals (16 folders, about 30,056 episodes), not only with the
   split (both were wrong together).
3. Interrupted rsync leaves wrong files with the right size: check SHA-256 against the source list in a job.
4. PyPI is not reachable from param login nodes. The env was built offline: `cp -aln` of the shared
   `pulsar_cluster/.uv-cache` into `.uv-cache-pulsar` (hard links, theirs untouched), then
   `UV_CACHE_DIR=... UV_PYTHON_INSTALL_DIR=... uv sync --frozen --offline`. Check: torch 2.13.0+cu126, CUDA 12.6.
5. The tmux `param` session can hang after a login-node restart. The ssh helper `_gr_ssh` in `~/.bashrc` with
   `-p 4422` (host in the design scripts) works for rsync and short commands; retry on "banner exchange" timeouts.
6. Folder `s2_collect_5401_full` has only 56 episodes (the other 15 have 2,000 each).
7. Resubmitting `s2_full_job.sbatch` with the same output folder does not resume: the split refuses to
   overwrite `split.json`. Fix this before a resubmit is needed (skip pack when `inputs/pack/manifest.json`
   is complete and matches).

## Your tasks, in order (from the S2 final design, decisions D24-D33)

1. **Round 2 code** — brief `brief_s2_round2.md` (it includes `brief_s2_stitching.md`):
   stitched 24-60 s sequences with carried state and truncated backprop (D29), robot values scored inside one
   episode (D30), switches W1-W9 behind flags, collector changes for round 3 (matched worlds, exciting segments,
   OU action noise, more patch changes). Golden tests stay equal on the old paths; a test for every new piece.
   Codex writes, you check, a Codex read-only review (agy if its login works), fixes, `tests.run_all`, `e2e_dry`.
2. **Standard report module + controls K1 / K2 / K5** (user, 26 Nov 22:45: "we build this, I want it in the
   work order"; brief `brief_s2_ceilings.md` tasks 3 and 5; tasks 1, 2, 4 are already done by the design session):
   - Report module: every training job writes runs.csv, head_gains.csv, the prior, the baselines (ridge,
     kinematic, hand stores) and the step-4 slice tables at its end. It must reproduce the design session's CSVs in
     `design/experiments/s2_reference_2026-11-26/out/` on the screen runs (same numbers to ~1e-6).
   - Controls as config flags: K1 (each guess's true value fed as an extra standardised input; one run per base
     with all truths in), K2 (labels moved to another training episode, inputs unchanged), K5 (attn_full trained to
     3x updates). They run inside the round 2 job (task 4): K1 and K2 once per base (tcn_store, tcn, lru) x 3 seeds,
     K5 x 3 seeds; 21 extra runs. K2 runs after every later training too (D26).
3. **Show the user** a short summary of the code (what each flag does) and commit locally when the user says.
4. **Round 2 job** — only after the user's OK: **one node, both GPUs full** (rpgpu009 or as the user says; 48 CPUs,
   2 x A100; brief_s2_round2.md B3: round 3 collection on the spare CPUs, then the fill queue only if
   VRAM / RAM / cores are left),
   69 runs (tcn_store 10 configs, tcn 6, lru 7; 3 seeds; 69,660 updates) + the 21 control runs of task 2, packed per GPU, plus the round 3
   collection on the spare CPUs in the same job. Sync code to `pulsar_deep` first (no running job may use it).
5. **Report** in `REPORTS.md`: per base and switch, val_score and held-out gains, seam / grip-change / long-run
   slices, 2-SE wins, runs done/failed, GPU memory, collection rate and totals. No verdicts.
6. Still open from before: the resume fix (task 6 of the old list, `param_jobs/s2_full_job_resume.sbatch`, waits for the user).
7. **Round 3: fall heads in S2 (D34, user 27 Nov)** — code now, runs with round 3 (not in the round 2 job):
   - Add two yes/no heads `fall_h05`, `fall_h10`: "the robot falls within the next 0.5 s / 1.0 s", labels from each
     episode's recorded fall time (fall cause and time are already saved per episode); ticks after the fall and
     ticks within the last 1.0 s of an episode that did not fall are masked (we can't know their future).
     Head input = the S2 history only ("danger now"); S3's own head p_fall(belief, u) is S3's work, not here.
   - Data: falls are only ~2-4 % of ticks. The round 3 collection must log near-limit driving too: keep the
     exciting segments (hard brakes, fast turns) and record the fall rate per driver and per segment type, so the
     design session can check there are enough positives before training. No change to the world ranges.
   - Scoring (in the standard report): prior / base rate, PR-AUC, ROC-AUC, calibration (reliability table in
     10 bins, expected calibration error), warning lead time before each fall (median, 10th percentile), false
     alarms per minute on episodes without a fall. Per driver and on the held-out driver.
   - Label check (Emin F19: 67 % of fall flags were the robot leaving the patch): record off_terrain apart from
     fall; it is not a fall label. Check fall_h05 / fall_h10 already exist in deep/s2/targets/heads.py (read_by S5):
     mark them read_by S3 as well.
   - Test: labels on a hand-made episode (fall at a known tick) give the right 0/1/masked pattern.
8. **Round 3 actuators (user, 28 Nov)** — collection and the S3 sweeps use the same actuator code:
   - Legs: the organisers' measured curve on the motoring side (as now) AND mirrored on the braking side:
     |tau_brake| <= leg_curve(|w|) (knee x2 torque, /2 speed), replacing today's flat plateau when braking
     (`measured_limits` in deep/data/collection/actuators.py). Test: at 20 rad/s hip/thigh braking limit 13.8 N m,
     at 5 rad/s 38.71 N m; knee at 10 rad/s 27.7 N m.
   - Wheels: keep the sim model until the design session gives a wheel curve (search running, 28 Nov).
   - Record the actuator model name and its version in every episode's metadata, so old and new data are never mixed
     silently.
9. **S3 experiments T1-T8 on garuda (+ T6 on param) — brief `brief_s3_tests.md` v2 (28 Nov)** — read it whole; it
   holds every decision (D35-D52) the build needs. Harness and analysis only, no S3 policy code. 9 policies, adaptive
   edge search (coarse 3 seeds, early stop, monotone pruning with a 10 % audit, 30-seed edge confirmation), a
   `--budget-hours` planner with priorities P1-P6 and tiers A (5-6 h) / B (~10 h) / C (12-15 h), gate metrics, 10 s
   standstill per episode, per-tick traces, stop rules. Order: code + tests -> user summary -> 1-node pilot (rates,
   G0 geometry) -> user picks the tier and answers Q15 -> full job -> T6 (param) -> T7 + safe-rule check -> report.
   garuda: qsub only, nothing on the login node, never delete, `${PULSAR_HOME}/` only, udocker s2py.
   `brief_s3_physics_sweeps.md` is absorbed (sweeps 1-5 = T1-T3, 6-9 = T8).
10. **Check (design session, 28 Nov): terrain labels for round 3 (S3 gap G2)** — read only, no new run.
   Per-tick truth (`episode_truth.py`) has no step-met / roughness / terrain-class label. Report: (a) can they be
   rebuilt offline for the round 3 data already collected (saved world values, terrain layout, per-tick base
   position)? (b) if not, what a collector change would add (columns: step_height_met_m within the last 1 s,
   roughness_rms_m under the robot, terrain family flags), and its cost. No collector change until the user says.
11. **S2 mass bug, fix A + C (D53, user 28 Nov)** — brief `brief_s2_mass_fix.md`: relabel `resistance` with the right
   mass on every episode (S2 32k + round 3), drop wrong-mass pushed episodes as a cleaning rule; raw files untouched;
   check the round 3 data in a param CPU job first. Before round 3 trains. No retraining of round 2.
12. **S2 round 3 (D54, user 29 Nov)** — brief `brief_s2_round3.md`: after tasks 11 and 7 (and 10 for G2): fixes F1-F7
   (two-part heads for spike labels, sigma floor, loss clip, LR schedule + early stop, best-checkpoint reporting, G1 / G4 /
   fall heads, D53 data), step 0 check run with automatic go / stop, then N1 tcn_store+W4, N2 tcn+W9, N3 tcn_store+W4+W2
   (fixed, fused fast version), 3 seeds each, K2 per config, K1 on N1; D55: lru + W5b also checked in step 0, N4 if it
   passes; save best-checkpoint predictions for job 2. Ask the user before submitting.
13. **Check (design session, 29 Nov): slope R2 = 0.00 in every tcn / tcn_store run** — read only, CPU, no training.
   In round 2's step-4 scoring, slope and side_slope have R2 0.00 in all 60 tcn / tcn_store runs while their gain is
   about -3 nats (lru: R2 0.4-0.9; E13 MLP 0.97). On one run (tcn_base_s0, best checkpoint): plot / table mu vs truth for
   slope and side_slope on val_score; check the head order, the unit conversion (degrees) and the scaler for those heads
   in the tcn / tcn_store output path vs lru; report what you find before round 3 trains. Also report why payload R2
   flips between ~0 and ~0.85 across seeds of the same config.
   **Order (user 29 Nov, "Yes, check first"): task 13 runs BEFORE round 3 trains.** Round 3 job 814190 is held
   (JobHeldUser) and 814191 waits on it: keep them held until task 13 is reported; if 13 finds a bug in the shared
   output / scoring path, fix it (with a test) before releasing them.
   Design clue from the copied round 2 tables (tcn_store_base_s0, val_score): slope R2 0.001 in EVERY slice (0-1 s up
   to 6-12 s, fall / no fall, grip change), coverage_1sigma 0.86, gain -3.09 nats; lru_base_s0 has the same gain
   (-3.12) with R2 0.50. Slope is 79 % at 0 (spike, std 3.7 deg). So in tcn / tcn_store mu looks nearly constant and
   the whole gain comes from sigma (narrow on flat ticks, wide on slopes). Check first: is the slope mu output
   constant (std of mu over ticks)? is it read from the right column? does the tcn path see the gravity / IMU inputs?
Later (not now): job 2 (final S2, ensemble of 3, D33), L7 / L8 / L9.

**Design state for S3 / S4 code (28 Nov; nothing to code yet beyond task 9's harness):**
- D35: hand-written parts inside the TorchScript are allowed (S3 formula layer + learned risk head + governor).
- D36: the safe rule always includes R-a (no fall / leg hit within 1 s with p >= 1 - eps).
- D37: wheels on W-A (the sim line, current code) for now. D38: S3 bounds use split-conformal k per head (counted in
  episodes, per slice) and Delta 0.5 for now. D39: risk heads need ensemble + spread, monotone in speed, low-tail
  calibration. D40: learned S3 candidates tested first, then trained jointly with S4.
- D42: S3's output contract to S4 is everything S3 computes (~33 numbers, list in LEDGER D42); when S3 / S4 code
  starts, write this contract as one frozen dataclass with fixed order and units, shared by S3 and S4.
- Review meet (sources/organiser_review_meet_2026-11-28.md): the gate metrics are already in brief_s3_tests.md.
  D43: "safe" includes the gate items. D44: eps per second. D45: s measured per cap, not a fixed 0.8. D46: the S3
  additions A1-A8 all go in (numbers open). None of this is coded until the S3 code brief exists.

## Where things are

- Design docs, logs, decisions: `pulsar-design-wt/design/` (`HANDOFF.md`, `LEDGER.md`, `DISCUSSION_LOG.md`,
  `stages/`, `experiments/`). Log every experiment and every choice there (one line in `DISCUSSION_LOG.md`).
- Test plan and job graph for S2: `design/stages/02-s2-test-plan.md`, `design/stages/02-s2-job-graph.md`.
- Data: laptop `~/InterIIT26/data_s2/s2_32k` (+ `s2_32k.sha256`), param `TEAM/pulsar/pulsar_data/s2_32k`.
- Plan v2 for the refactor: `${HOME}/.claude/plans/idempotent-gathering-giraffe.md` (top section).

## Added 26 Nov (design session, S2 final design step 2)
- New brief: `design/handoff/brief_s2_ceilings.md` (prior per head, C2 baselines, K1/K2/K5 controls, tick_s check,
  reusable standard report code). Placement on a cluster: ask the user first.
- New brief (26 Nov, S2 design step 4): `design/handoff/brief_s2_screen_slices.md` (per-guess bootstrap scoring of
  job 812102 with time / event / fall / held-out-driver / grip-change slices; events scored by event). Ask the user
  where to run it.
- New brief (26 Nov, evening): `design/handoff/brief_s2_step4_seeds12.md` — seeds 1-2 of the S2 screen re-predicted
  and sliced on rpgpu009 with the design session's analysis scripts; copy small outputs back. Ask the user first.
- New brief (26 Nov, night, decision D29): `design/handoff/brief_s2_stitching.md` — stitched 24-60 s training
  sequences with carried state, age modes, stitched validation, seam and long-run slices. Code and tests only; no
  training job until agreed.
- New brief (26 Nov, night, decision D32): `design/handoff/brief_s2_round2.md` — switches W1-W9 on tcn_store / tcn /
  lru (69 runs, stitched, 3x updates), all in one node job, plus round 3 data collected on the spare CPUs. Includes
  brief_s2_stitching.md. Code + tests first; ask the user before the job.

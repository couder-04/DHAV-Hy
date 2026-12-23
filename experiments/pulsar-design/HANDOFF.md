# Handoff for a new session (cloud or laptop)

Written 14 Nov 2026. Read this first, then `memory/MEMORY.md` and every file it lists, then
`LEDGER.md` and `DISCUSSION_LOG.md`. The `memory/` folder is a copy of the laptop session's
memory: treat it as your own memory and follow every rule in it.

## Who and what

The user leads a team building a locomotion policy for a 16-joint wheeled quadruped (blind,
50 Hz, 600 observations in, 16 actions out). Two earlier submissions were not ranked because they
fell. On 14 Nov the user decided to redesign the policy pipeline from scratch.

The user travels from 14 Nov 05:30 for about 27 hours and will work from a phone.

## How to work with the user (most important rules)

1. **Do not decide for the user.** Propose, explain, and wait. Mark something "decided" only when
   the user decided it. Build everything concept by concept.
2. **Plain language.** Short sentences, plain words, no jargon. The user reads slowly; long reports
   cost them a lot of time. Keep each note short.
3. **Publish reading material as artifacts, not .md files.** See "The pages" below.
4. **Log everything.** After every discussion update `DISCUSSION_LOG.md`; after every design choice
   update `LEDGER.md`; after every run update `EXPERIMENT_LOG.md`. The final report is written
   from these.
5. **Every choice needs five entries:** value, maths, code, source, test. Label its support:
   derived, given, measured or chosen.
6. **"status" means status only:** what runs and how far, no verdicts or recommendations.
7. **Report speed as:** average speed over 6 to 8 m/s commands, top speed, falls, leg hits.
8. **Zero falls and zero self-collisions come before speed.**
9. **Privacy.** Every repo stays private. Never print tokens. This repo must stay private.
10. **Commits:** the user's own identity, no AI attribution lines of any kind. Commit or push only
    when the user asks. Never commit the problem-statement PDF or the organisers' starter code.
11. **Never touch the official fork** (IIT-5709) or its workflows. Never run GitHub Actions.
12. **Servers** (param_iuac, H100): not reachable from a cloud session. Never run simulation or
    training on the laptop. Ask before placing any training. On PARAM scratch only change
    `pulsar_cluster`; on the H100 only `~/TEAM/pulsar/inf`; never delete anything anywhere.
    Teammates' jobs are never cancelled without the user confirming the exact job number.
13. **Kaggle** is allowed only as private, and only if the user sets up the token. Use it at most
    for small checks of a formula in simulation. Keep a list of checks to run later instead.

## Where things are in this branch

| Path | What |
|---|---|
| `design/PIPELINE.md` | The whole project on one page (draft, 16 Nov): the stages inside the robot and the build-and-prove steps |
| `design/LEDGER.md` | Decided choices (D), given rules (G), derived results (M), open drafts (O) |
| `design/DISCUSSION_LOG.md` | Every discussion so far |
| `design/EXPERIMENT_LOG.md` | Every experiment so far (E1 to E6) |
| `design/notes/` | The mechanics notes, one file per note |
| `design/tools/build_page.py` | Builds the one-page artifact from the files above |
| `design/memory/` | Copy of the laptop memory (rules, facts, state) |
| `design/reports/` | Earlier reports. The main one is `deep-review-2026-11-10.md` (long; sections 12.7 and 12.8 list reward terms; section 22 has the 30-seed results) |
| `design/policies/` | `sia_1106` (submitted 12 Nov) and `submission_2026-11-08`, each with its contract file |
| `design/reference/` | Sia's two READMEs and two job scripts used on the cluster |
| `repos/` | Team repos as submodules (may not be readable from the cloud; ask the user for access if needed) |

Not in git on purpose: the problem-statement PDF, the organisers' starter code, the organisers'
baseline policy file (policy 1700, md5 268025b3), raw result files on the cluster
(`/scratch/CLUSTER_USER/pulsar_cluster/runs/stage0/`).

## The pages (artifacts, private to the user)

- Design notes, ledger and logs: https://claude.ai/artifact/Xcx8z4PMg8gByBZjvqCiTF
- Deep review: https://claude.ai/artifact/Tsn6ZrH1VMWLAehFq6GuuZ
- Stage 0a truth table: https://claude.ai/artifact/43wtxHmLZV4SyKotdXqm7Z

To update the design page: edit the markdown files, run
`python3 design/tools/build_page.py <some/path/pulsar-design-notes.html>` (needs the `markdown`
package), then publish that file to the first URL above (pass the URL so it updates in place; read
the live page first, as the tool requires). The user comments on the page; act on comments, log
them, and resolve the threads.

## State on 14 Nov

**Done**
- Stage 0 experiments E1 to E6 (see the experiment log). Key facts: no policy is clean at full
  stick; all are clean when the stick is capped at 3.5 to 4.5 m/s (they roll at 3.2 m/s); Sia's
  policy was most likely commanded at its declared 6.0 m/s, not our 3.4 cap; it ignores turn and
  sideways commands and overshoots speed commands; no policy climbs the 8 cm stairs.
- Leaderboard 13 Nov: rank 1 at 8.43 m/s; we are not ranked (fell, self-collision, 6.05 m/s).
- Decisions D1 to D6 in the ledger.
- Note 1 (where forward push comes from), results M1 to M6, and Note 2 (what resists motion),
  results M7 to M9. All still "draft".

**State on 16 Nov**
- **Rule restated by the user (16 Nov):** Claude decides nothing. Each choice is made by the
  user, after discussion and an experiment first. Then we write it down and use it.
- The pipeline page (`PIPELINE.md`) is the map. Nothing on it is decided: the five robot
  stages (O14) and the training stages T1 to T6 (O15) are both drafts until discussed. A quick
  "yes" from the user in a question box is not a decision. The user chose to go through the robot pipeline in order,
  starting at stage 1, Sense.
- Note 3, Sense (`notes/03-sense.md`), waits for three answers: is the "not in the frame" list
  stage 2's job; how far back the network sees (A 10 frames, B 25, C 50, D memory; Claude
  suggested B, not decided); accept the three stage-1 checks. The user is reading Note 3 and will
  reply; wait for that. Next after it: stage 2, feel the ground.
- Note 3 section 3b holds a paper search (16 Nov): history lengths used by six papers, and a
  list of extra inputs we could compute inside the policy file (ledger O16). All drafts.
- The mechanics notes 1 and 2 stay as supporting material; their questions below are still open.
  Notes must stay short: the user found note 2 too hard to start.

**Open right now (from 14 Nov)**
- Three questions on Note 1 wait for the user:
  1. Is the series argument clear? (Mechanics, checked by simulator, not "accepted"; user's
     comment 16 Nov.)
  2. Wheel target clip: decided 16 Nov, ±40 for now (D8). Was: does the clip count as a value that must not
     change?
  3. Is wheel kd a free design choice up to 1.5? Answered 16 Nov: yes, free (O10).
- Three questions on Note 2 wait for the user:
  1. Is `F = R / n` clear, and is the list of parts of R complete? (Checked by simulator.)
  2. Answered 16 Nov: rolling drawn over a range, no single normal case (O11, D7).
  3. Answered 16 Nov: drag and rolling stay separate for now (O11).
- One open comment thread on the deep review page (randomisation ranges in 4.2); it is covered by
  ledger O5 and waits for step 5.

**Plan (decided order)**
Step 2, the speed ceiling from mechanics, as short notes:
1 forward push (written); 2 what resists motion (written); 3 the ceiling on flat ground and as a formula in
friction, drag, slope, payload; 4 the same under the 80 % torque rule; 5 braking, turning, sideways
(the shape of the possible command region). Then step 3 what to estimate; 4 the speed limiter;
5 training world, including one scenario-parameter table; 6 rewards; 7 network, method,
curriculum; 8 benchmark and pass rules.

On the side: a comparison table of every policy and paper (inputs, estimator, memory, gait,
actions, commands, rewards, constraints, training, randomisation, measured result), for the
policy draft. It condenses `reports/deep-review-2026-11-10.md`; it makes no decisions.

**Checks to run when servers are reachable again**
- Policy 1700's measured sideways speed at ±1.0 m/s command (data exists in
  `runs/stage0/0c/p1700/sweep/*/runs.csv`, column `vy_mean`).
- Rolling speed against wheel kd (formula M3) in the organisers' evaluator, and whether the
  official rolling friction (0.01 m, result M8) acts in full: roll at a fixed wheel target on flat
  ground and read the wheel speed.
- Read the push and drop ladder steps of the benchmark suite (experiment E4).
- Soft-contact physics check (needs a patched copy of the suite).
- Stage 1 checks (note 3 section 5): our frame equals the evaluator's frame, number by number;
  the evaluator accepts a longer history (for example 25 frames); which of `history_size` and
  `history_length` it reads; whether it adds the contract's sensor noise.
- Wheel contact (ledger M10, note 1 section 1b): does the evaluator use the official file
  (`condim 6`, 0.8 / 0.02 / 0.01) or the training config (`condim 3`, 0.6)? Does changing only the
  ground's friction change grip, given the wheel's contact priority 1?

**Added 16 Nov, later (discussion entries 26 to 31)**
- Stage 2 is now "feel the world" (whole environment and terrain, O6); stage 3 is "set the safe
  limits" (more than speed, O18). Draft wording only.
- Every training pass rule includes 0 falls and 0 self-collisions.
- The user is not yet sure of the five stages and asked about a small world model in the policy
  (O17, pipeline page "Open idea"). A paper search on it has not been done yet.
- Note 1 section 1b lists every kind of friction; found the contact mismatch above.
- New Values register (`VALUES.md`, own tab): every value with its kind. Three questions on its
  structure wait for the user.

**Added 16 Nov, afternoon (discussion entries 32 to 66)**
- Decided (user, mostly "for now"): D7 wheel contact option C (train on all builds with a friction
  vector, `condim 6`; test on every build); D8 wheel target clip ±40; D9 gyro drift in training;
  D10 command range -1 to 1 on every axis; D11 delay ranges (legs 0 to 60 ms, wheels half,
  observation 0 to 40 ms); D12 history option F (raw recent, thinned to 50, running averages, GRU
  last); D13 the three stage 1 checks. Also: wheel kd free up to 1.5 (O10); rolling resistance
  drawn over a range (O11); drag and rolling kept separate (O11).
- Found by reading code: three different wheel-contact builds (M10); suite v1.1 to v1.2.1 wheel
  motor no-load 40 (M11); both evaluators read `history_size`, no upper limit.
- Experiment E7 (laptop, load only): 10, 25, 50 frames load in both loaders.
- Not run yet: `tools/check_contacts.py` (contact check, needs the user's OK).
- Stage 1 (note 3): all questions answered, except question 1, which waits for stage 2. Next part
  of the pipeline: stage 2, when the user starts it.
- Nothing committed.

**Added 17 to 18 Nov (discussion entries 74 to 91)**
- Main reference policy is now dark 2d8051d (ranked 6th, 6.54 m/s). Decided: D16 team split T3,
  D17 "how sure" for every guess as input to stages 3 and 4, D18 G4 or a hybrid for now, D19 main
  line is one learned network (switching and hand-written parts only as a team side track).
- E8 (1b bench) done. Stage 2 is Note 5; `tools/stage2a_identify.py` written, not run.
  `tools/check_frames.py` (1a) waits for the user's `frames_match` (the one TODO(human)).
- Rewards tab (`REWARDS.md`): inventory first pass and section 6, the method to find why dark does
  not speed up at a 7 m/s command (causes C1 to C5, stats steps, per-term gradient check).
- Three team docs (Claude Docs, links in Note 6 section 7 and memory `team-docs-2026-11-18`). The
  team sees only these, never the design page.
- **Waiting on the user:** clone dark read-only to PARAM (user types the token) and run a small 2a
  trial (40 episodes); then rerun 1b on dark; then 1a. Not read yet: dark's own reward config,
  1106 rewards, train_fast plan.json, xfarm rewards map. Nothing committed.

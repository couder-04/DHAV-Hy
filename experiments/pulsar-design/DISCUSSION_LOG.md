# Discussion log

One entry per discussion: the question, the options, the outcome, the reason. Newest at the bottom.
"Decided" means the user decided it.

## 10 to 11 Nov 2026: review phase (summary)

- The first submission (8 Nov) was not ranked: fell, self-collision, max 2.98 m/s. A full review was
  written (`claude_reports/deep-review-2026-11-10.md`).
- **Decided (user):** the sprint must obey the 80 % torque rule. Do not ask the organisers about it.
- **Decided (user, 11 Nov, comment on section 3.7):** the narrow tuning objective (six commands, flat
  ground, one friction, no noise, stop or turn) is the primary suspect for the failure. Focus on
  objective design from now on.
- **Requested (user, comment on 4.4):** a list of every reward term to consider. Written as deep
  review 12.7 and 12.8. Not yet discussed.
- **Open (user, comment on 4.2):** training randomisation ranges look too narrow. Not yet answered.

## 14 Nov 2026

### 1. Start again from scratch
- **User's idea.** Redesign the policies from scratch. Use domain randomisation on all terrains.
  Predict friction, velocity, acceleration and other quantities. From them compute the maximum
  speed the ground allows, and reach it. Give a mathematical guarantee for speed as well.
  Two policies: hardware limits, and sim-to-real limits (80 % rule). Use ES only where it truly helps.
- **Working mode (decided).** Build everything together, concept by concept and line by line.
  Claude proposes and explains; the user decides. The user reads slowly, so notes stay short.
- **Claude's points.**
  1. "Guarantee" has three meanings: a physics ceiling on speed (provable), limits held by
     construction (provable), and falls (only a statistical bound from many clean runs).
  2. 10 m/s is probably not reachable. Hand estimate: about 8.5 m/s on flat firm ground at full motor
     limits, 7 to 7.5 under the 80 % rule. Rank 1 is at 8.43. To be derived properly in step 2.
  3. The robot is blind: friction shows only on slip. The estimator needs an uncertainty and the
     speed limit must start cautious.
  4. The two policies are one pipeline with one number changed.
  5. ES fits small jobs: tuning a few limiter margins against fall counts, matching the simulator
     to real logs. Not the estimator (supervised training with true labels is far better).
- **Proposed order of steps:** 1 what the organisers test; 2 speed ceiling from mechanics; 3 what
  to estimate; 4 the speed limiter; 5 training world; 6 rewards; 7 network, method, curriculum;
  8 benchmark and pass rules.

### 2. Leaderboard of 13 Nov and Sia's submission
- Rank 1: IIT_8511, 8.43 m/s. Then 6.38, 6.28, 6.25. Baseline 5.54. We (5709): fell, self-collision,
  6.05 m/s, not ranked. 22 teams, 13 ranked.
- Submitted policy: Sia's "1106" (one feed-forward network, declared stick cap 3.4).
- **Finding.** The contract had two fields: our own `commands.vx_max: 3.4` and the organisers'
  `twist_command.lin_vel_x: [-0.5, 6.0]`. The organisers' code never reads `vx_max`. Measured 6.05
  fits a 6.0 command. Tested in experiment E5: supported.
- **Lesson.** The declared forward range is what gets tested. A cap in our own field does nothing.

### 3. Organisers' guidance (pasted by the user)
- Limited stability check, more than the listed cases; one fall or self-collision fails; joints may
  soften at their limits on hardware; actor about 1 M parameters; set max speed to the training
  speed; final evaluation uses official actuator values; do not change joint limits, torque,
  velocity, observations; kp, kd, default pose are free (wheel kd at most 1.5); 50 Hz; log every
  experiment and show ablations.
- **Effect.** Claude's first guess ("they command above the declared maximum") was weakened and
  replaced by finding 2. Entered in the ledger as G1 to G9.

### 4. Generalise through emergent behaviour (user's question)
- **Question.** Instead of training for named terrains, can the policy generalise by itself, with
  decisions that depend on predicted quantities such as velocity and friction?
- **Outcome (decided, ledger D5).** Yes. Train on continuous physical quantities; let the gait
  emerge from costs (progress, energy, torque, limits). Named scenarios are only tests.
- **Limits noted.** It only fills gaps inside the trained ranges. It is blind until it touches.
  Stairs and drops need a few explicit shapes. Predicting "torque needed" is not useful; predict
  what cannot be measured.
- **Two kinds of prediction:** named quantities (checkable, feed the speed limit) and an unnamed
  learned summary.

### 5. Full joystick training (user's point)
- **Outcome (decided, ledger D2).** Train over the whole stick: forward, sideways, turn, plus the
  three pose commands. Sampling by options B + C + D.
- Options that were on the table: A uniform box; B only physically possible mixes; C growing grid;
  D scripts over time.

### 6. Draft variables and ranges (not decided; ledger O5)
Command: forward -2 to ceiling; sideways ±1.5 shrinking with speed; turn ±2.0 shrinking with speed;
height, pitch, roll over the contract's ranges. Ground: friction 0.2 to 1.2; drag 0 to 0.25;
softness 0.002 to 0.05 s; bumps 0 to 10 cm, spacing 0.3 to 6 m; slope to 25°; steps 5 to 12 cm,
drops to 30 cm. Robot: payload 0 to 12 kg, position ±10 cm and up to 15 cm high. Motors: strength
80 to 105 %, gains ±20 %. Timing: delay 0 to 60 ms. Sensing: noise and bias on gyro, joint angle,
joint speed. Pushes to 250 N for 0.2 s. Start states: standing, moving, tilted, kicked.
Cautions: most samples near normal conditions; each range needs a stated reason.

### 7. What half stick means (user's question)
- **Outcome (decided, ledger D1).** Not a choice: the command is a speed in m/s, because that is
  what the policy receives and what the organisers score. The robot runs at the command unless the
  ground allows less.

### 8. Should gamma depend on speed? (user's question)
- **Reasoning.** Gamma sets the planning horizon: 0.99 is about 2 s. Stopping from 8 m/s at
  2.5 m/s² takes 3.2 s, so 2 s is too short to learn braking. One of Sia's policies falls while
  braking.
- **Draft (ledger O4).** Fixed 0.995 first. Speed-dependent gamma is allowed mathematically but
  makes the value estimate harder; keep it as an ablation.

### 9. What Sia's work teaches (from `saipipeline1` and the 1106 repo)
Stick is not speed (3 gives 2.7 m/s, 4 and above give about 5.7); no turn or sideways response;
drift out of the lane; one policy falls while braking; stairs at speed cross in about 4 of 50 runs;
one run per test cell; critic error 30 to 1,800; a scripted foot path inside the network; built by
chained warm starts and two teachers.
**Properties a true policy needs (draft list):** speed follows the command smoothly; all three
axes work at every speed; holds a line without a driver; stops from any speed; slows itself on bad
ground; safe at every command in the declared range on every surface; limits held by construction;
no scripted motion; robust to delay, noise, payload, pushes; one recipe from scratch.

### 10. Built-in limiters (user's answer)
- **Decided (ledger D3).** "We design also": the network learns the limits; clamps are a backstop.

### 11. Why sideways ±1.0 and not ±1.5? (user's question)
- **Outcome.** ±1.0 was Claude's guess without a strong reason. Draft changed to ±1.5 (ledger O2):
  it is the organisers' evaluator default and their baseline's trained range. Caution: wheels do
  not roll sideways; rough estimate for stepping is 0.8 to 1.4 m/s; must shrink at forward speed.

### 12. Explanation standard and logging (user's instructions)
- **Decided (ledger D6).** Every choice is explained in maths and code so it can be defended.
  Five entries per choice: value, maths, code, source, test. Four kinds of support: derived, given,
  measured, chosen.
- **Decided.** Log every discussion (this file) and every experiment (`EXPERIMENT_LOG.md`) for the
  final report.
- **Requested.** The policy draft must draw on the literature and on every policy and architecture
  we tested, learned from or discussed, before our own thinking and experiments.

### 13. Where to start (decided)
- **Decided.** Start with step 2, the speed ceiling from mechanics, as a series of short notes:
  1 forward push; 2 resistance; 3 the ceiling; 4 the same under the 80 % rule; 5 braking, turning,
  sideways. Claude builds the comparison table of all policies and papers on the side.
- **Paper question.** One solid paper is realistic after hardware results; a series at top venues
  is not, as things stand. Possible contributions: physics speed ceiling with a ground-adaptive
  policy; limits by construction that the policy also learns; a benchmark with a statistical fall
  bound.

### 14. Note 1: where forward push comes from (`notes/01-forward-push.md`, draft)
- Results M1 to M6 in the ledger. Main points: wheels alone stop at 3.44 m/s; with the official
  gain and clip they roll at 3.19 m/s (matches E3); grip limits the start; wheel and leg sweep act
  in series, so speeds add and the force is the smaller of the two; `v = 10.2 - 0.0814 F`.
- Open questions put to the user: accept the series argument; does the wheel clip count as a fixed
  value; is wheel kd a free choice up to 1.5.

### 15. What defines a scenario? (user's comment on ledger row D5)
- **User's point.** If we train on physical quantities and not named terrains, we must write down
  all the parameters that define a scenario (terrain, friction, drag and so on) and consider them
  together in one place.
- **State.** The list exists only as a draft (ledger O5, entry 6 above). Missing: a stated reason
  for each range, and how the parameters are sampled together (independent or linked, how much
  weight near normal conditions).
- **Decided (user).** Keep the planned order. The scenario-parameter table is built at step 5
  (training world), after the mechanics notes. The user raised it so that it is remembered and
  logged. At step 5 the table must have, per parameter: range, reason, whether the estimator can
  sense it, which named test covers it, and how the parameters are sampled together.

### 16. Dynamic gamma range (user's comment on ledger row O4)
- **User's instruction.** Also account for a dynamic range of gamma in the future.
- **Outcome.** Ledger O4 now carries it as planned later work: gamma varying over a range with
  speed, tested as an ablation against the fixed 0.995. Claude read "dynamic range" as gamma
  changing with speed; to be corrected if the user meant something else.

### 17. Working while the user travels (14 Nov, before 05:30)
- **Decided (user).** Push the design folder, the earlier reports, the memory notes and our policy
  files to a new branch of the private pulsar repo, so a cloud session can continue. The repo must
  stay private. Done: branch `design/redesign`, with `design/HANDOFF.md` and a root `CLAUDE.md`.
- Left out on purpose: the problem-statement PDF, the organisers' starter code and baseline policy
  file, raw result files on the cluster.
- During the journey: mathematics notes and decisions only. Servers are not reachable. Kaggle only
  if the user sets it up, and only private. Simulator checks are collected in a list.

### 18. Correction to Note 1 and Note 2 written (`notes/02-what-resists.md`, draft)
- **Correction.** The official robot file gives the leg joints friction 0.2 N·m and damping
  0.1 N·m·s/rad. Note 1 had left them out. Result M6 changed from `10.2 - 0.0814 F` to
  `9.86 - 0.0787 F`; the thigh sweep tops out at 6.42 m/s, not 6.76.
- **Note 2 results (M7 to M9).** Resistance is slope + rolling resistance + drag + air + gait
  losses, shared between the legs that push. The official wheel contact has rolling friction
  built in, equal to a coefficient of 0.116, above today's training range (0 to 0.08). Two
  measurements disagree on whether it acts in full; one simulator check is needed.
- Open questions put to the user: accept the resistance model; plan for 0.116 as the normal case;
  treat drag and rolling resistance as one number.

## 16 Nov 2026

### 19. A pipeline for the project (user's request)
- **User's points.** Back at college. Note 2 was too hard to start. The project needs a clear
  pipeline, like the motor-failure project (inject failure, detect, allocate control, stable
  hover, recover, readiness level) and the geo-lock project (coarse retrieval, fine matching),
  and a defined way to train.
- **Draft written (`PIPELINE.md`, not decided).** Two pipelines. Inside the robot: sense, feel the
  ground, set the safe speed, move, guard. Building and proving: mechanics, world, train (stages
  T1 to T6 with pass rules), test ladder, submit, readiness ladder (levels 1 to 5).
- **Lesson for Claude.** The mechanics notes came before the big picture and were too dense. The
  pipeline page comes first from now on; notes are supporting material and must be shorter.

### 20. Answers on the pipeline page (user, 16 Nov)
- **Robot pipeline (five stages).** The user said: keep it if Claude thinks it is good, or change
  it. Claude kept the five stages and fixed one row. Stage 1 said "fixed by the organisers; nothing
  to test". That was wrong: the 60 numbers are fixed, but how many past frames the network keeps is
  ours to choose (organisers: "history length follows the policy input"). Added: stages 2 to 5 all
  live in the one policy file, which sees only those frames. Ledger O14 (draft; see entry 21).
- **Training stages T1 to T6.** The user answered "yes, this order". Claude first logged this as
  decided; corrected in entry 22: it is a draft until discussed (ledger O15).
- **Decided (user).** Start from scratch: go through the robot pipeline in order, beginning with
  stage 1, Sense. Claude first asked which "from scratch" meant (Sense, redoing the mechanics
  notes, or code from an empty folder); the user chose Sense.
- **Written.** Note 3, Sense (`notes/03-sense.md`, draft). The mechanics ceiling, planned as note 3,
  moves to a later note.

### 21. No decisions by Claude; experiment before deciding (user, 16 Nov)
- **User's rule.** No choice is made by Claude. We think, discuss, experiment first, and only
  then decide and use a thing. Then we write it down.
- **Correction.** In entry 20 Claude marked the five robot stages "decided" (ledger D8) because
  the user had said "keep if you think it is good". That was Claude deciding. The row is now a
  draft again (ledger O14).
- **Also explained.** The four history options of Note 3 in plain words (a rear-view window; the
  memory option is a notepad the evaluator never wipes). Claude's pick of B is a suggestion only.
- **State.** The user is reading Note 3 and will reply. Claude waits.

### 22. Training stages are not decided yet (user's comment on the pipeline page, 16 Nov)
- **User's comment.** On "T1 to T6 are the user's choice": "not yet till I discuss are my choice".
- **Outcome.** Ledger D7 removed; the training stages are a draft again (ledger O15). A quick
  "yes" in a question box is not a decision. Something is marked decided only after it was
  discussed and the user says so. Nothing on the pipeline page is decided now.

### 23. How many frames (user's comment on the pipeline page, 16 Nov)
- **User's comment.** On "last 10 frames" in the stage 1 row: "need to decide on how many frames
  to go".
- **Outcome.** The row no longer states 10 as if fixed; it points to ledger O12 and note 3. Not
  decided. Claude added a draft experiment to note 3 section 3 (not run): check that the
  evaluator accepts 25 and 50 frames, then train the same recipe with 10, 25 and 50 frames and
  compare the guesses, falls and training time.

### 24. Can we add more to the input? Paper search (user's comment on the pipeline page, 16 Nov)
- **User's comment.** On the "goes in" cell of stage 1: "we also need to consider more if we can
  add; search for this and let me know". Claude read it two ways and covered both: search the
  papers for what others feed in, and search over the frame count by experiment.
- **Papers read (six).** HIMLoco 6 frames; MUJICA (wheeled dog, almost our frame) 6 frames plus a
  memory; Go2-W navigation (same frame as ours) 1 past frame or two running averages; Walk These
  Ways 30 frames plus a clock; RMA 50 frames read by a filter over time; Lee et al. 100 frames,
  with the only direct test: longer history helped on steps and pushes, not on plain slopes.
- **Outcome.** No single answer in the literature, and no test on a fast wheeled robot, so our own
  experiment is needed. The 60 numbers stay fixed, but new numbers can be computed from them
  inside the policy file. Candidates listed in note 3 section 3b and ledger O16. Nothing decided.

### 25. The 1 M size figure (user's comment on the pipeline page, 16 Nov)
- **User's comment.** The extra inputs and the frame count are "okay for now; we will discuss at
  that time". But the 1 M is for the actor and is not final.
- **Outcome.** Claude had written of a "1 M size budget" for the whole policy, as if fixed. The
  organisers said: the actor may be about 1 M parameters, upper limit still to be tested. Note 3
  and ledger G8 now say so. Whether the history reader or estimator counts toward it is not
  known. Size is watched, not treated as a hard limit. Frame count (O12) and extra inputs (O16)
  stay open for a later discussion.

### 26. Stage 2 is the whole world, not only the ground (user's comment, 16 Nov)
- **User's comment.** On "Feel the ground": "not just ground, the entire env. and the terrain."
- **Outcome.** Draft name "Feel the world". Its list now covers the ground, the terrain shape, the
  load and pushes, and the robot's own state, each with how sure it is (ledger O6). Name and list
  are Claude's draft wording; not decided.

### 27. Stage 3 sets more than speed (user's comment, 16 Nov)
- **User's comment.** On "Set the safe speed": "not just speed, other params as well, what are
  needed to us."
- **Outcome.** Draft name "Set the safe limits". Candidate limits beyond speed, turn and sideways:
  speeding up and braking, body height and tilt, rolling or running, step rhythm, torque margin
  (ledger O18). Which ones belong in stage 3 is open.

### 28. Zero falls and zero self-collisions in every pass rule (user's comment, 16 Nov)
- **User's comment.** On "0 falls" in the training stages: "for all 0 falls plus 0 self collision".
- **Outcome.** The training stages section now states once that every stage's pass rule includes
  0 falls and 0 self-collisions (G7); the table lists only what each stage adds. T1 to T6 stay a
  draft (O15).

### 29. A small world model inside the policy? (user's comment, 16 Nov)
- **User's comment.** Not yet sure about the five stages. Could the policy simulate the next 2 to
  5 s, predict, correct, then move: a small world model inside the policy?
- **Claude's explanation.** Three ways: W1 teacher only (predict the next frames during training;
  no cost at run time), W2 short look-ahead guard (0.1 to 0.5 s, could sit in stage 5), W3 full
  planning (2 to 5 s; 100 to 250 imagined steps per real step). Limits: the robot is blind, so it
  cannot imagine ground it has not touched; all must run inside 20 ms in one file. W1 changes
  training only; W3 would replace stages 3 and 4. Papers cited from memory only; a search can
  follow.
- **Outcome.** Ledger O17, open. Draft test: same recipe with and without W1. O14 stays open.

### 30. Rolling, static and torsional friction (user's comment on note 1, 16 Nov)
- **User's comment.** "There is rolling, static and torsional friction as well."
- **Found.** Note 1 section 1b lists six kinds. The official robot file gives the wheels sliding
  0.8, torsional 0.02 m, rolling 0.01 m (`condim 6`). The training config in all four team copies
  sets `condim 3`, sliding 0.6, which turns torsional and rolling off. MuJoCo has no separate static
  value. The wheel contact has priority 1, so the ground's friction may be ignored in tests.
- **Outcome.** Ledger M10 (draft). Server checks: which contact the evaluator uses; whether ground
  friction changes grip. May explain the M8 disagreement. Nothing run.

### 31. A separate document for all values (user's comment on note 1, 16 Nov)
- **User's comment.** "We also need a proper doc format structure in a new separate doc with all
  these type of values here and beyond: given, selected, theorised, assumed etc."
- **Outcome.** New Values register (`VALUES.md`, own tab on the page, draft structure). Seven
  kinds: given, measured, derived (theory), assumed, inferred, chosen (selected), unknown. Columns:
  ID, quantity, value, kind, source, used in, check. Filled with every value from notes 1 to 3 and
  the ledger. Three questions on its structure are at its end.

### 32. All friction values as one vector (user's comment on note 1, 16 Nov)
- **User's comment.** On the friction table: "we include all these friction values as a vector
  in the system."
- **Outcome.** Note 1 section 1b now defines the friction vector
  `(mu_slide, tors, roll, static_extra, joint_dry, joint_damp)`, joint terms per joint group.
  Draft uses: drawn as a whole in the training world (O5), possibly guessed by stage 2 (O6).
  Three things to settle: `condim 6` is needed for torsional and rolling to act; values must sit
  on the wheel (priority 1); static_extra needs own code. Ledger O19, values V25. Recorded as the
  user's direction; still a draft until discussed.

### 33. Which wheel contact does the evaluator use? (user's comment on note 1, 16 Nov)
- **User's comment.** "Check and confirm or tell me how to check."
- **Checked by reading code (nothing run).** Three builds, not two: mjlab training config
  (`condim 3`, 0.6); organisers' sim2sim script (robot file as it is: 0.8 / 0.02 / 0.01, full
  rolling); environment suite v1 (floor priority 1, wheel values win) and v1.1 / v1.2 (floor
  priority 2, floor values win; nominal floor rolling 0).
- **Likely cause of the M8 disagreement:** 3.2 m/s fits a suite v1.1 / v1.2 run, 36.3 rad/s fits
  sim2sim or suite v1. E3's suite version is not recorded.
- **Possible fault found:** the suite never sets `condim` on its floor; with priority 2 the floor's
  default 3 likely wins, so floor torsional and rolling, and the rolling-resistance test, may do
  nothing.
- **How to confirm.** New `tools/check_contacts.py`: builds the five cases, stands 0.5 s with
  motors off, prints each wheel contact's `dim` and friction numbers. No policy; about a second.
  Not run: needs the user's OK (laptop rule).

### 34. Which contact build should we consider? (user's comment on note 1, 16 Nov)
- **User's question.** On the table of builds: "what should we consider in there?"
- **Options given.** A train and test on suite v1.2 only; B robot file as it is (full rolling);
  C all of them, by drawing the friction vector (O19) with `condim 6`, and test on every build.
  Claude's suggestion: C, only a suggestion. Run the contact check first.
- **Outcome.** Ledger O20, open. Note 1 section 1b has the options table.

### 35. Option C chosen (user's comment, 16 Nov)
- **User's comment.** "No, we use option C; it is done for now."
- **Decided (user, for now).** Train on all builds by drawing the friction vector with `condim 6`;
  test on every build. Ledger D7 (O20 removed). Still open: the ranges (O5, O19), the contact
  check, and how much slower `condim 6` is.

### 36. "Accept" is the wrong word for mechanics (user's comment on note 1, 16 Nov)
- **User's comment.** On "do you accept it?": "what do you mean by accept, isn't it the maths and
  mechanics?"
- **Answer.** Right. The series argument is physics, not a choice. What can be wrong is the simple
  model under it (leg near vertical, no slip, thigh only), and a simulator measurement settles
  that, not agreement. The questions now ask only whether the argument is clear.
- **Outcome.** Note 1 question 1 and note 2 question 1 reworded; the handoff too. Rule for later
  notes: ask "accept" only about choices; ask "clear?" about mechanics and name its check.

### 37. Wheel kd is free up to 1.5 (user's comment on note 1, 16 Nov)
- **User's answer.** To note 1 question 3 ("do we treat wheel kd as a free design choice up to
  1.5?"): "yes, free".
- **Outcome.** Recorded in note 1 question 3, ledger O10 and values V17: kd is a design variable
  between 0 and 1.5. Its value is still open and is set by experiment.

### 38. Wheel target clip: 45, 40 or 80 %? (user's comment on note 1, 16 Nov)
- **User's question.** "We can go till max, but is it better to use 80 % of it, so 45 or 40?"
- **Found (code read, nothing run).** Suite v1.1 and later clip wheel targets to ±40 whatever our
  file says, so 45 gains nothing there. Suite v1.1 to v1.2.1 also use 40 rad/s as the wheel's
  no-load speed, so the wheel tops out near 36 rad/s; this fits the 36.3 rad/s of 6 Nov and is a
  second candidate cause of the M8 disagreement (ledger M11). v1.2.2 uses 45 again.
- **Explained.** The 80 % rule is about torque, not the target clip; an 80 % clip (36) protects
  nothing and caps rolling near 3.1 m/s.
- **Options.** A 40, B 45, C 36. Claude's suggestion A, only a suggestion. Ledger O9, not decided.

### 39. Wheel target clip 40 (user's comment, 16 Nov)
- **User's comment.** "Use 40 for now."
- **Decided (user, for now).** Wheel target clip ±40 rad/s. Ledger D8 (O9 removed); note 1
  question 2 and values V37 updated.

### 40. Air drag: a concern now? (user's comment on note 2, 16 Nov)
- **User's question.** On "no (real robot only)" for air: "should we be concerned about this for
  now?"
- **Answer.** Probably not: about 6 N at 8 m/s costs about 0.24 m/s (3 %); the simulator has no
  air, so the score is unchanged; the planned resistance range (up to about 56 N) already covers it.
  Only matters on the real robot (readiness level 5). Claude's suggestion: no separate term now.
  Not decided. Note 2 section 2 updated.

### 41. Rolling resistance as a range (user's comment on note 2, 16 Nov)
- **User's answer.** To note 2 question 2 (official 0.116 as the normal case?): "as discussed, we
  plan for the values of the ranges."
- **Outcome.** Follows D7 (option C): no single normal case; rolling drawn from 0 to above the
  official 0.01 m. Range ends and weighting near the official value stay open (O5, O19). Note 2
  question 2, ledger O11 and the handoff updated.

### 42. Drag and rolling resistance stay separate for now (user's comment on note 2, 16 Nov)
- **User's answer.** To note 2 question 3 (treat them as one number?): "for now different, until
  we are final with one."
- **Outcome.** Two separate quantities in training, each with its own range: drag `c_d` and
  rolling `roll` (friction vector). Merging is looked at later. The estimator may still only see
  their sum (note 2 section 6). Note 2 question 3, ledger O11 and the handoff updated.

### 43. Command range and delay (user's comment on note 3, 16 Nov)
- **User's questions.** On the speed command row: "0-1 or -1 - 1?" And: if we deploy on a
  Raspberry Pi and the signal has delay, how is it treated at 20 ms per step, and what if the
  delay is 20 ms?
- **Found (code read, nothing run).** The network sees m/s and rad/s. The suite writes stick
  fractions -1 to 1 and multiplies them by our declared maxima. The suite tests command delay on
  the legs 0 to 40 ms (60 extra; wheels half) and observation delay 0 to 20 ms (40 extra).
- **Explained.** Two kinds of delay; 20 ms means every action is one full step late; compute over
  20 ms on the Pi breaks 50 Hz. Coping: train with delay wider than the test, last action in the
  frame, history, and time the network on the Pi.
- **Outcome.** Note 3 section 1b; ledger O21 (draft ranges); values V39, V43, V44.

### 44. Which sensors exist? (user's comment on note 3, 16 Nov)
- **User's question.** What about the gyro and other IMU parts: velocity sensor, accelerometer,
  magnetometer if available; and which are available?
- **Found (robot file read).** Gyro, orientation, accelerometer, velocimeter on the IMU; joint
  angle and speed; motor force; simulator-truth body sensors. No magnetometer. Only gyro, gravity
  direction (from orientation), joint angles and speeds reach the frame (G2). The velocimeter is
  simulator truth, not a real sensor.
- **Explained.** Sensors left out can still feed the critic and serve as true answers for stage 2;
  the accelerometer is the biggest loss; the magnetometer would only give heading.
- **Outcome.** Note 3 section 1a; values V45.

### 45. How the gravity direction is measured (user's comment on note 3, 16 Nov)
- **User's question.** On "scale: none" for gravity direction: "then how are we measuring this?"
- **Found (code read).** The suite computes it from the body's true orientation (`R.T @ (0,0,-1)`)
  plus optional noise; the gyro numbers likewise come from true body motion, not the IMU sensors.
- **Explained.** On a real robot the IMU filter fuses gyro and accelerometer; it drifts and lags
  during hard braking, impacts and turns. So the simulator input is cleaner than the real one;
  train with noise, slow bias and lag on it (step 5). Note 3 section 1a updated.

### 46. Measure the delay and give it as an input? (user's comment on note 3, 16 Nov)
- **User's question.** "Can we measure delay and give it as input or something?"
- **Explained.** The frame is fixed, so the evaluator gives no delay number. D1: stage 2 guesses
  it from the history (last actions against joint motion), trained against the true delay. D2:
  clock it on the Pi; impossible in the judges' simulator, so the network would see an input in
  deployment it never had in the test. D3: look ahead to when the action lands (close to W2).
- **Outcome.** Ledger O22, open. Claude's suggestion D1, with D2 as logging on the Pi to check it.
  Note 3 section 1b updated.

### 47. Why not use the accelerometer and velocity? (user's comment on note 3, 16 Nov)
- **User's question.** "Why can we not use acc and velocity etc.: is it not allowed, or not on the
  real bot, or what?"
- **Answer.** Three reasons. Not allowed: the 60 numbers stay unchanged (G2). Not possible: the
  evaluator builds the frame itself and its code rejects any other list of inputs
  (`envsuite/contract.py`). Not real: no real robot has a body-speed sensor; the accelerometer is
  real but excluded by the rules. Note 3 section 1a updated.

### 48. Delay: D1 and D3 both stay open (user's comment on note 3, 16 Nov)
- **User's comment.** "We can also go with D3 as well, but we need to wait for this and see in the
  actual pipeline."
- **Outcome.** D1 (guess the delay) and D3 (look ahead) are both candidates; the choice waits
  until the pipeline exists and both can be tried. Ledger O22 and note 3 section 1b updated.

### 49. Gyro errors with no accelerometer in the frame (user's comment on note 3, 16 Nov)
- **User's question.** How do we deal with gyro errors adding up, when we cannot add anything
  beyond the 60 numbers, especially the accelerometer?
- **Answer.** The accelerometer is already used inside the IMU's filter, which makes the gravity
  direction we receive. The network reads the gyro as a rate, so a constant error does not grow;
  only heading would drift, and heading is not in the frame. Risk remains if stage 2 adds up the
  turn rate, and from the real gravity direction lagging in braking. Remedy: train with gyro bias
  that wanders, gravity bias and lag; calibrate the gyro at start-up on the real robot.
- **Found.** The suite adds small noise only, no bias (gyro 0.02, gravity 0.01, joint angle 0.003,
  joint speed 0.05); which versions switch it on is not checked.
- **Outcome.** Note 3 section 1a; ledger O23 (draft); values V33.

### 50. Gyro drift in training (user's comment, 16 Nov)
- **User's comment.** "Okay for now; we will use the system with gyro drift in training for now
  and see the rest of the effects later."
- **Decided (user, for now).** Ledger D9: each training run gets a gyro bias that wanders slowly,
  plus noise; ranges not set. Gravity bias and lag and start-up calibration stay open (O23).

### 51. Command range -1 to 1 (user's comment on note 3, 16 Nov)
- **User's comment.** "Use -1 to 1 for now."
- **Decided (user, for now).** Ledger D10: plan for stick fractions -1 to 1 on every axis, so
  negative commands are trained too. Open: what full backward stick means in m/s, and whether the
  network sees fractions or m/s. Note 3 section 1b updated.

### 52. Delay ranges agreed (user's comment on note 3, 16 Nov)
- **User's comment.** On "legs 0 to 60 ms, observation 0 to 40 ms": "agreed".
- **Decided (user).** Ledger D11 (O21 removed): command delay legs 0 to 60 ms, wheels half;
  observation delay 0 to 40 ms; drawn per training situation.

### 53. A longer history is needed (user's comment on note 3, 16 Nov)
- **User's comment.** On "a longer history helps it judge how late its actions land": "we need
  that".
- **Outcome.** History will be longer than 10 frames; option A is out (ledger O12). How long and
  window or memory are still set by experiment; the evaluator must first be checked to accept
  the longer length (note 3 section 5, check 3).

### 54. Timing on the Raspberry Pi comes later (user's comment on note 3, 16 Nov)
- **User's comment.** On "measure the Pi": "will do after the policy lands".
- **Outcome.** The user times the network on the Pi once a policy exists. Note 3 section 1b and
  values V44 updated. Side note: an untrained network of the same shape times the same, if size
  becomes a question earlier.

### 55. What is "memory", and what is a GRU? (user's comment on note 3, 16 Nov)
- **User's question.** What does memory mean in option D, how is it different from the frames,
  and what is a GRU?
- **Explained.** A window hands the network the last N frames fresh each step; it keeps nothing.
  A memory is a small notepad the network carries from step to step and rewrites. A GRU is the
  usual layer for that notepad, with gates that decide what to keep and what to overwrite.
  Window: fixed reach, simple to train and test. Memory: small input, long reach, harder to train,
  and the evaluator never wipes the notepad between runs. Note 3 section 3 updated.

### 56. Is a memory allowed, and should it be reset every time? (user's comment on note 3, 16 Nov)
- **User's question.** "But is it allowed as well, and is it good for a general policy to reset
  all the time?"
- **Answer.** Allowed as far as we know: an earlier team GRU policy ran in the organisers'
  evaluator. The evaluator never resets the policy; our suite's reset is empty for TorchScript and
  ONNX files. A general policy should not depend on a reset, since the real robot has no runs. A
  window forgets by itself; a memory can be trained to start from leftover notepads (the earlier
  team used 60 %). Test the judges' way: many runs back to back, no reset. Note 3 section 3.

### 57. A decay function for the history (user's comment on note 3, 16 Nov)
- **User's idea.** On "input size grows with N": "what if we use a decay function with this?"
- **Explained.** Option E: E1 running averages that fade at a few speeds (e.g. 0.05, 0.2, 1 s;
  180 inputs, about 3 s reach, leftovers fade by themselves); E2 a thinned window (1, 2, 4 ... 32
  steps back). Long reach for few inputs, no reset problem, recent frames stay sharp. Catch: a
  fixed fade, where a GRU learns what to keep. Go2-W navigation uses two running averages.
- **Outcome.** Ledger O12 now lists option E; E1 and E2 can be arms of the history experiment.
  Not decided.

### 58. Memory only once it is shown to clear itself (user's comment on note 3, 16 Nov)
- **User's comment.** "Can use them when we are sure of it; it resets; needs to test in the
  pipeline."
- **Outcome.** Condition on options D and E1: used only after a pipeline test shows the state
  clears itself. Draft test in note 3 section 3: a world that leaves a strong trace, then a very
  different world with no reset; measure guess recovery time and falls and leg hits, against a
  wiped start. Ledger O12 updated.

### 59. Layered history (user's idea on note 3, 16 Nov)
- **User's idea.** Running averages and decay over the first 25 frames, a thinned window to 50,
  and a GRU trained to clear itself beyond that if needed; GRU last.
- **Answer.** Layering by age helps: recent past in detail, far past in summary. Claude's
  suggestion (only a suggestion): averages at the far end, not the near end, since averaging the
  newest frames blurs delay and impacts. Draft option F: F1 raw 10 to 25 frames, F2 every 5th frame
  to 1 s, F3 two running averages (about 1 s and 3 s), F4 GRU only if needed. Frames beyond what
  the evaluator stacks need our own buffer, which must pass the self-clear test. Test by adding
  layers one at a time.
- **Outcome.** Option F in note 3 section 3 and ledger O12. Not decided.

### 60. Declaring 50 frames in the evaluator (user's comment on note 3, 16 Nov)
- **User's comment.** "I think we can modify the states in eval from 600 to more, based on the 50
  states."
- **Checked by reading code (not run).** The organisers' script (`_resolve_obs_split` in
  `sim2sim_mujoco_dhav1w.py`) and the suite (`contract.py`) both take the frame count from
  `history_size` (the script can also infer it from the input width); neither reads
  `history_length`; no upper limit. So 50 frames (3,000 inputs) should be accepted.
- **Outcome.** Stage 1 check 3 answered by code; one real run still to confirm. Note 3 section 5,
  ledger O12, values V35, V72, V73 updated.

### 61. Averages at the far end agreed (user's comment on note 3, 16 Nov)
- **User's comment.** On "put the averages at the far end, not the near end": "okay agreed".
- **Decided (user).** Ledger D12: option F layer order is raw recent frames, thinned middle,
  running averages far back, GRU last. Layer sizes, and F against a plain window, stay open (O12).

### 62. History length checked once (user's comment on note 3, 16 Nov)
- **User's comment.** On "it needs one check first: that the evaluator accepts 25 frames": "okay,
  check it once."
- **Done.** Experiment E7 on the laptop (load and one call, no simulation): tiny random networks
  with 10, 25 and 50 frames load in the organisers' loader and in the suite's loader and give 16
  outputs. A full evaluation run with a trained policy is still to come.
- **Outcome.** Note 3 sections 3 and 5, ledger O12, values V73, experiment log E7.

### 63. What "motor effort" means (user's comment on note 3, 16 Nov)
- **User's question.** "wdym?" on the motor effort row of the extra inputs.
- **Explained.** Torque asked of each leg motor is `40 (target - angle) - 1 x speed`, all from
  numbers already in the frame; we can compute it for all 16 motors inside the policy file and
  flag motors at their limit. Lee et al. fed "target minus actual" history. The network could learn
  the sum itself; handing it over is a shortcut that may or may not help; the motor-limit part is
  more likely to help. Untested; test with and without. Note 3 section 3b updated.

### 64. Stage 2's list waits for stage 2 (user's comment on note 3, 16 Nov)
- **User's comment.** On "do you accept the list in section 2 as stage 2's job?": "will see stage
  2 when we discuss that; for now we are in stage 1."
- **Outcome.** Question 1 deferred to the stage 2 discussion. Note 3 section 6 now also shows where
  questions 2 and 3 stand (A out, F order agreed, sizes by experiment; check 3 passed for loading).

### 65. "How far back" was already answered (user's comment on note 3, 16 Nov)
- **User's comment.** On question 2 ("how far back: A, B, C or D?"): "I already answered this."
- **Correction.** Claude had written it as only partly answered. The user's answer is option F,
  the layered history (entries 59, 61). Note 3 question 2 now says answered; ledger D12 now reads
  "History: option F"; O12 keeps only the layer sizes, to be set by experiment.

### 66. Stage 1 checks accepted (user's comment on note 3, 16 Nov)
- **User's answer.** To "do you accept the three checks of section 5 as the test for stage 1?":
  "for now yes".
- **Decided (user, for now).** Ledger D13 (O13 removed). Check 3 passed for loading (E7); checks
  1 and 2 need an evaluator run. With this, all three note 3 questions are answered or deferred
  (question 1 waits for stage 2).

### 67. A clean page per stage (user, 16 Nov)
- **User.** Define stage 1 properly on its own page; Note 3 became too cluttered and hard to read;
  keep it neat and simple.
- **Done.** New `stages/01-sense.md`, its own "Stage 1" tab after Pipeline: what comes in, what is
  decided, what is still to fill, how it is tested, where it goes in the code. Note 3 stays as the
  reasoning behind it. Each later stage gets the same short page when it closes.
- **Also discussed.** Actor, critic and training method are not a robot stage; they come in step
  3 (Train), after stages 2 to 5 say what the policy must do. Each config value in the code will
  carry its ledger ID.

### 68. Stage 1 in depth: real-robot cases and sub-stages (user, 16 Nov)
- **User.** Test and finalise stages and sub-stages with experiments. For stage 1, think deeper
  about what we miss; model and decide delay, drift and the other cases; check the team org's
  private repos; check sim to real.
- **Looked at.** Team org `energy-dust` repo list (read-only, `gh`). Read `sim2real-bench`
  (30 factors, all ranges assumed), `sim2real-policy` (RMA, 25-frame history), `thou-shall-not-drift`
  and `thou-shall-not-fall` READMEs; local `xfarm/randomisation.py` (problem statement section 7
  ranges) and `realism.py`. Papers: Li and Sun 2026 (delay randomisation 0–50 ms gives 50–70 ms
  margin; 0–20 ms buys nothing), Weddington et al. 2026 (speed from encoders can be very noisy).
- **Written.** Note 4: 16 cases (timing T1–T6, sensing S1–S7, start and format F1–F3), each with a
  model, range and status; found F1 (the evaluators fill the history start differently).
  Sub-stages 1a to 1e with what each needs. Stage 1 page has a short summary of both.
- **Outcome.** Ledger O24 (cases), O25 (sub-stages); values V46, V47. Nothing run or decided.

### 69. All six timing cases go in (user's comment on the Stage 1 page, 16 Nov)
- **User's comment.** On "the other four" timing cases: "add other 4 as well".
- **Decided (user).** Ledger D14: delay jitter, frame drop, loop-rate jitter and driver smoothing
  go into training with the two delays. Starting ranges 0–20 ms, 0–5 %, ±10 %; smoothing and the
  final ranges come from sub-stages 1b and 1c. Stage 1 page and Note 4 updated.

### 70. All sensing cases go in (user's comment on the Stage 1 page, 16 Nov)
- **User's comment.** On "the rest" of the sensing cases: "add".
- **Decided (user).** Ledger D15: gyro noise, gravity bias, gravity lag, joint angle noise / wrong
  zero / coarse steps, joint speed noise, gear play and flex go into training, with D9's gyro
  drift. Starting ranges in Note 4 section 2; final ranges from sub-stages 1b and 1c. O23 now holds
  only start-up calibration on the real robot.

### 71. Start fill and precision: test them (user's comment on the Stage 1 page, 16 Nov)
- **User's comment.** On the start-and-format cases: "need to test".
- **Found (code read).** The organisers' scripts read only `history_backfill_first_frame` (the
  evaluation script defaults it to true, the sim2sim script to false) and ignore `history_init`;
  the suite reads both and `history_init` wins. Setting both in our `deploy.yaml` should give
  first-frame copies everywhere.
- **Outcome.** F1 and F2 become tests in sub-stage 1a: compare the first history each evaluator
  builds, start a trained policy from each fill (no fall or leg hit in the first 2 s), and compare
  float32 against float64 outputs (difference at most 0.001). Note 4 and the Stage 1 page updated.

### 72. Test now or at the end? Plan for 1a and 1b (user, 16 Nov)
- **User's question.** Test stage 1 now, or build the next stage first and experiment at the end?
- **Claude's suggestion (taken by the user).** Test now what needs no training: 1a (same frame,
  history, start fill, precision) and 1b/1c (which cases an existing policy survives; ranges).
  Leave 1d and 1e (training) for the end, together with the later stages.
- **User:** "Yes, plan 1a and 1b".
- **Plan written (Note 4 section 5, not run).** PARAM CPU node, `CLUSTER_USER`, only in
  `pulsar_cluster`. Policies `r10k_it399` (team `sim2real-policy`) and 1700. A setup (clone bench
  and policy repos, uv env), B 1b with 13 stage-1 bench factors x 4 levels x 6 scenarios x 3
  seeds (about 950 trials per policy, 15 to 30 min), C 1a runner script (to be shown first)
  comparing frames and start fills across evaluators, D results into `design/results/stage1/` as
  E8 and E9. Gap: the bench lacks gyro noise level, gyro drift, gravity lag, joint speed noise.
  Waiting for the user's OK.

### 73. Kaggle or Cloud Run for 1a and 1b? (user, 16 Nov)
- **User's question.** Use Kaggle or Cloud Run or something like that to test?
- **Answer.** Kaggle fits the rules (private kernel, the user's token, small checks): 4 cores,
  about 2 h for 1a and 1b. The organisers' evaluator and robot files may only come from the
  user's own private dataset; Claude does not upload them. Cloud Run does not fit (GCP dropped,
  billing closed, made for short requests). PARAM: 48 cores, about 1 h, needs the user's login.
  Comparison in Note 4 section 5. Waiting for the user's choice.

### 74. PARAM chosen; step A (setup) done (user, 16 Nov)
- **User:** "PARAM". The user logged in as `CLUSTER_USER` in tmux session `rudra` and said
  "Yes, start step A".
- **User rule:** "always use pulsar_ policy name". Every job and run folder Claude makes on PARAM
  starts with `pulsar_`. Org repo names and contents still never contain "pulsar".
- **Done, all inside `/scratch/CLUSTER_USER/pulsar_cluster`:**
  - Run folders `runs/pulsar_stage1/1a` and `runs/pulsar_stage1/1b`.
  - Cloned `energy-dust/sim2real-bench` (5ece72f, package `dhav-envsuite` 1.2.2) and
    `energy-dust/sim2real-policy` (27aeec9) into `src/`. The user typed the token with `read -rs`;
    it was passed as a header, never saved in a remote URL, and unset after.
  - uv env `pulsar_benchenv`: Python 3.12, mujoco 3.10.0, torch 2.15.0+cpu, bench installed
    editable with the torch extra. Log in `runs/pulsar_stage1/env_setup.log`.
  - Robot files: `DHAV_ASSETS_DIR` from `cluster.env`; `xmls/dhav1w.xml` found.
  - Policy 1700 found at `runs/farmspeed/p1700/code/final.pt`, md5 268025b3 (same file as E1 to
    E5). The `limc_1700` and `lime_1700` folders are our own checkpoints, not the baseline.
  - Load check through the bench (one call on zeros, no simulation): `r10k_it399` history 25,
    1500 inputs, 16 outputs; 1700 history 10, 600 inputs, 16 outputs.
- **Noted, not changed:** `sim2real-policy` has a folder `pulsar_loco`, against the
  no-"pulsar"-in-org-repos rule.
- **Next:** step B, the 1b dry-run, waiting for the user's OK.

### 75. Step B dry-run for 1b (user OK, 16 Nov)
- **User:** "Yes, dry-run". Run on the login node with `--dry-run` (nothing simulated). Output in
  `runs/pulsar_stage1/1b/dryrun_<policy>.txt`.
- **Result, both policies the same:** 6 scenarios x 159 cases = 954 trials, about 23 055 s
  simulated, about 6.4 min with 24 workers (the bench's rough figure). 159 = 13 factors x 4
  levels x 3 seeds + 3 nominal cases. Scenarios: flat_cruise, ripples, push, rough_10cm,
  steps_10cm, slopes_15deg.
- **Next:** the real 1b job, waiting for the user's OK.

### 76. 1b job submitted (user OK, 16 Nov)
- **User:** "Yes, submit". Job 809160 `pulsar_s1b`, partition `cpu`, one node, 48 cores,
  `--mem=0`, `--exclude=rpcn460`, limit 2 h. Script `runs/pulsar_stage1/1b/pulsar_s1b.sh` (md5
  d20b9256). Both policies side by side, 24 workers each; logs `run_<policy>.log`, job output
  `job_809160.out`. Pending a few minutes on priority, then running on rpcn340.
- **Account note:** the account then had 10 jobs in the queue (its limit), most of them
  teammates' GPU jobs. None were touched.

### 77. Stage 2 started (user, 16 Nov)
- **User:** "okay what now till then let's go for stage 2?" (while job 809160 runs).
- **Claude wrote Note 5** (draft, nothing decided). It covers: the draft list of guesses (O6),
  with Claude's reasoning on which can be worked out from the 60 numbers (grip only shows when it
  slips; yaw rate needs no guess); four builders G1 none, G2 hidden summary (RMA), G3 named
  guesses (concurrent estimator), G4 named plus summary (DreamWaQ, HIMLoco); and draft
  sub-stages 2a (which can we tell, CPU), 2b (which help, true values handed over), 2c (which
  builder), 2d (reaction time).
- **Questions to the user:** the list; which builders to compare; run 2a on PARAM now?
- Answers note 3 question 1 (deferred to stage 2): the list is now discussed here.

### 78. 1b result (E8, 16 Nov)
- **User:** "check the policies and param". The tmux link to PARAM froze; the user logged in
  again inside `rudra`.
- Job 809160 had finished at 19:42:59 (about 3 min). Summary copied to
  `results/stage1/E8_1b_summary.txt` (md5 checked). Logged as E8; result in Note 4 section 5b.
- In short: no falls with no factor; all timing cases survived up to 60 ms by both; encoder
  offset is the weak spot for both; gyro and gravity bias 0.04 hurt 1700. Nothing decided from
  it yet: ranges (1c) wait for the user.

### 79. 1a runner written (user: "Plan 1a", 16 Nov)
- `tools/check_frames.py`, not run. The organisers' rollout runs unchanged with a recording
  wrapper; the same raw signals go through the suite's frame builder; four start settings; fill
  kind, largest difference per term, F2. Details in Note 4 section 5, step C.
- Code reading found three differences between the evaluators: history layout when the field is
  missing (step-major against term-major), per-term against single clipping, and the suite's
  random start offsets and noise.
- The rule for "frames count as equal" is left for the user to write (`frames_match`).

### 80. New team submission on dark ranks 6th (user, 17 Nov)
- **User:** check dark for the policy from Ajhithesh; check the README scores; we are 5709.
- **Read (gh, read-only).** `energy-dust/dark` commit 2d8051d (16 Nov 17:57 UTC, author
  "submission"): "sprint gait policy (MLP actor + gait generator), forward speed 6.5", with a
  `hybrid_gait/` folder (pipeline, results, scripts). Leaderboard update 7048175 (17 Nov).
- **Team 5709 on the organisers' leaderboard:** 10 Nov 2.98 m/s, fell + self-collision, not
  ranked; 13 Nov 6.05 m/s (policy 1106), fell + self-collision, not ranked; **17 Nov 6.54 m/s,
  no fall, no self-collision, ranked 6th of 15 ranked teams (22 evaluated)**. Rank 1 IIT_8511
  8.43, rank 2 6522 8.27, rank 5 2259 7.04. The organisers' baseline is at 5.54.
- **What the policy is (its README and model card):** PPO MLP actor 420-512-256-128-16 (381 840
  parameters), 6-frame history, plus an open-loop gait generator added to the action, plus a
  hand-written layer: heading hold from the gyro, forward remap above 5.0 (x1.5, saturates 6.5),
  input guards (vx >= -0.5, |vy| <= 0.5, |wz| <= 0.5), three generator values retuned. It keeps
  state between calls (phase, speed reference, heading integral).
- **Its own measurements:** driven 100 m 17.74-17.90 s; 0 falls in the organisers' 39-run battery
  (vx 6.00 achieved at command 7.0); 0 of 78 standing 250 N / 0.1 s pushes; frozen team suite
  1.2.2: score 53.06, gate FAIL (torque above 80 % for over 0.1 s at 0.75-3 m/s and turns;
  low-speed tracking off by 11-31 %; dash lane exit 3/3; 7 of 15 push episodes fall).
- **For the redesign:** the organisers' ranking did not punish what the team suite's gate
  punishes (torque rule, low-speed tracking, lane exit). A gait generator plus a hand-written
  layer inside the file was accepted by the organisers' run. Nothing decided from this.

### 81. Use the latest dark policy for all tests (user, 17 Nov)
- **User (comment on Note 4's policy table):** "for all use the dark latest policy as it is
  scored good".
- **Done:** Note 4 section 5 now names dark `2d8051d` (`F3v7`) as the main policy for every stage
  test; r10k_it399 and 1700 stay as the E8 reference. Note 5's sub-stage 2a names it too.
- **Not done yet (needs the user's OK):** put its `final.pt` and `deploy.yaml` on PARAM (clone
  dark with the user's token, read-only), then rerun 1b on it and run 1a. Note: it keeps state
  between calls; the team's suite needed its "allow recurrent state" setting for it.

### 82. PARAM key login restored (user, 17 Nov)
- **User:** "my param fingerprint was lost or deleted from param, help me set up again".
- **Found:** the laptop side was intact (key `~/.ssh/gpu_runner_ed25519`, fingerprint
  SHA256:VLkLeCTR..., host key in `~/.paramfarm/known_hosts`). On PARAM (`CLUSTER_USER`),
  `~/.ssh/authorized_keys` held 3 other keys but not this one, so `param_iuac` fell back to the
  captcha.
- **Done:** backup `~/.ssh/authorized_keys.bak_1117`, appended the public key, set 700 / 600.
  Nothing removed. Test: a key-only login (no password, no captcha) answered `login10`.

### 83. Organisers' answers, team split, rewards (user, 17 Nov)
- **User relayed the organisers' Discord answers (16 Nov):** several networks with hand-written
  switching: yes; one network with a learned gate: yes; robot computer Raspberry Pi 4, RAM to
  come. Asked on 17 Nov, not answered: scripted gait signal, heading hold, fixed clamps. Added as
  ledger G11 to G14.
- **User's question:** can the stage 2 guesser work without the command? Answer: yes, we pick
  its inputs inside the file; leaving the command out stops it from copying the command as its
  speed guess. Kept in only for a world-model target. Draft test in Note 6 section 2.
- **User asked** how to divide the work as team lead, and what everyone in `energy-dust` has done.
  Claude read the org (commit authors since 1 Nov, README heads; read-only) and wrote Note 6:
  who did what, three split options (by stage, by world, both), and a five-step way to run the
  reward discussion (inventory, tie to rules, three groups, guesser losses outside, one change
  one test). Nothing decided.
- **Noticed, not changed:** "pulsar" appears in several org repos (READMEs of the thou-shall-*
  repos, the `benchmarks` site script, the `pulsar-bridge` committer in GPU_Runner, the
  `pulsar_loco` folder in sim2real-policy).

### 84. Team split: T3 (user, 17 Nov)
- **User:** "T3: both". Recorded as ledger D16: a core team owns stages 1, 2, 3, 5 and the
  tests; world owners own stage 4 policies and their rewards in the same pipeline. To be taken to
  the team. The draft owner list in Note 6 is not an assignment.
- Still open from Note 6: who collects the reward inventory; whether to wait for the G14 answer
  before building stages 3 and 5 as hand-written code.

### 85. Which variables, where, how others do it, what is new (user comment on Note 5, 17 Nov)
- **User:** where do we need variables, which ones, how does the literature do it, how do we
  innovate.
- **Added Note 5 section 1b:** the readers decide the list (stage 3 limits, stage 4, stage 5
  guard, tests); per guess, what others do (literature from memory and team repos, not re-read)
  and an idea of ours. Three ideas across the list: one history layer per guess speed (D12), no
  command in the guesser, physics first with the network learning the correction. Nothing
  decided; each idea to be tested in 2c.

### 86. "How sure" for every guess, and into the next policy (user comment on Note 5, 17 Nov)
- **User:** "it should be with all the variables we are predicting and it should also be the
  input to the next policy."
- **Recorded as ledger D17 (for now):** every stage 2 guess has a "how sure" number; all guesses
  and their "how sure" numbers go into stage 3 and the stage 4 policy. Form (mean and spread) not
  chosen. Tests in 2c: is the stated spread honest; policy with and without the spread inputs.
- Note 5 sections 1 and 1b updated.

### 87. G4 for now, 2a written, module-by-module plan (user, 17 Nov)
- **User:** G4 will be fine, or a hybrid of all G's. Code stage 2a for the test, then think how
  to predict things in the policy; verify stage 1 and stage 2 coded together; then make them work
  together and train; module-wise.
- **Recorded:** ledger D18 (G4 or a hybrid, for now; 2c compares).
- **Written, not run:** `tools/stage2a_identify.py` (collect with the organisers' rollout and a
  random world per episode; fit guess + spread per value for history 6 / 25 / 50, with and
  without command). Note 5 section 3.
- **Plan in Note 5 section 4:** M1 stage 1 code, M2 guesser, M3 join in one file (plus Pi 4 timing),
  M4 train stage 4 with them inside, M5 add limits and guard. Each step after the one before passes.

### 88. Do not rely on the organisers' answers; main line is one network (user, 17 Nov)
- **User (comment on Note 6 section 1):** "yes but I do not trust this, so we will train the
  policy as one as we were doing, but let the team work on this."
- **Recorded as ledger D19:** the main line is one learned network trained as one; no
  hand-written switching or layers there. Switching and hand-written parts (G11, G14) are a team
  side track, compared on the same tests. Note 6 sections 1, 4 and 6 updated. Stages 3 and 5 on
  the main line are then learned parts of the one network.

### 89. Reward inventory, first pass (user: "do it", 17 Nov)
- **User (comment on Note 6, step 1 of the reward discussion):** "do it".
- **Done:** new Rewards tab (`REWARDS.md`). Read-only from the org repos: 7 reward families (F0
  starter 26 terms, F1 gait and launch 40, F2 RMA, F3 race, F4 Aux-PPO 23, F5 fast_aux, F6 our
  RL v9), terms grouped (punish hard, want more, keep clean, lane and heading, gait shape), what
  each family's policies scored, and five plain observations. Main one: only Aux-PPO has a strong
  torque term, and only it passes the team suite's gate.
- **Not read yet:** 1106's rewards, train_fast round 6 overrides, xfarm rewards map, deepak (no
  code).

### 90. Why dark does not speed up at 7 m/s (user comment on the Rewards tab, 17 Nov)
- **User:** the latest dark policy is trained for 7 m/s but does not get faster. The user thinks
  the reward terms cancel each other, and proposes running the existing policy, recording each
  term and its parts, and using overlap (IoU), divergence, covariance and correlation to find
  the conflicts.
- **Claude's view (no decision):** a good way to see the reward. Added Rewards tab section 6:
  five causes to tell apart (terms fight, kernel stops pulling, motor limit, hand-written clamps,
  rare 7 m/s commands); the method as six steps; and a stronger form, since correlation in one
  policy's rollouts is not the training push: per-term advantages and per-term gradient cosines
  (PCGrad-style). Needs dark's reward code (not read yet).
- **Open:** which causes first, how many steps, 6b first or 6c.

### 91. Three team docs (user, 18 Nov)
- **User:** make separate docs, like Google Docs, for the team to update: one for delays and all
  sim-to-real cases; one table of every reward function with its maths and its overlap with
  others; one with the 60 numbers, every stage 2 guess, terrain randomisation ranges, what the
  actor and critic get in stages 3 and 4, and a terrain feature list that is complete from our side
  and open for others.
- **Done:** three Claude Docs, private (Note 6 section 7 has the links). Doc 1 sim-to-real; Doc 2
  rewards (overlaps are Claude's expectation from the maths, not measured); Doc 3 frame, guesses,
  actor and critic inputs, terrain features, world ranges, and a list of statistical questions for
  the team. Each table ends with an empty "Team findings" column.
- **Grouping is Claude's reading of the request** (rewards as their own doc; terrain inside Doc 3).
  Open: the user may regroup.
- **Follow-up (user, 18 Nov):** the team gets only the three docs, not the design page, so the
  docs must not point to it. Done: Doc 2's pointer to the Rewards tab is replaced by the full
  test method (7 steps); private IDs (D, O, V numbers, 1a, 1b, 2a, ledger) removed from all three
  docs. The user's own edits (titles, family codes, the 1b section) were kept.
- **Follow-up 2 (user, 18 Nov):** "why family is mentioned", "reward term should have maths not
  english", "why stage 2 work is not highlighted". Done in the docs: Doc 2 has a key table for the
  reward-set codes F0 to F5 (repo, file, users, result), and every Maths cell is now a formula
  (forms not yet checked against the repo code are marked *). Doc 3: the stage 2 guess column and
  the stage 2 rows in "who reads what" are yellow, with a team task list and the Gaussian NLL loss.

### 92. Stage 2 in depth, with the maths (user, 18 Nov)
- **User:** wants more confidence and a mathematical guarantee that stages 1 and 2 are right;
  stage 1 history frames and GRU still open; analyse the stage 2 pipeline like the stage 1 notes
  (what, why, how); and explain 2a, why it is needed, how to design it, with maths and code.
- **Done (draft, nothing decided):** Note 7. Three theory results (belief, MMSE, proper scoring
  rule) that set the target of stage 2; hard limits (grip only as a lower bound; bias floors:
  slope 1.7 deg from gravity bias, payload about 1.6 kg from encoder offset, assumed 0.1 m lever);
  the link back to stage 1 (time scale per guess gives layer sizes: 10 raw, thinned to 50, averages
  1 s and 3 s, plus a running max for grip, the one clear reason a GRU could be needed); sub-stages
  2a to 2e, each with what, why, how, maths, code and a draft pass rule; a table of what is
  guaranteed and what is only measured; five questions.

### 93. New organiser answers; RAM; what is left; stage 2 working plan (user, 19 Nov)
- **User relayed Discord (18 Nov):** recorded as ledger G13 to G20. Main points: non-learned parts
  allowed inside the TorchScript (G14); no output clipping, joints at limits derated on hardware
  (G15); actuator blocks, effort limit, wheel clip and policy_dt fixed in the final evaluation (G16);
  constants file speeds are right, URDF wrong, wheel 45 rad/s (G17); online eval has only 8
  scenarios and does not prove deployability (G18); Pi 4B, 20 ms per step, history up to 50 tried
  (G13).
- **User asked:** how much RAM 2a and stage 1 need; what is left; how to go through stage 2 (what to
  predict, how to find it, how to predict, train, test).
- **Done:** Note 7 sections 8 to 10. Memory is not a limit on PARAM (2a fit at history 50 about
  4 to 6 GB; collect about 24 GB with 48 workers). Found two problems in the 2a script's truths:
  slip is wrong when turning; torque use is not recorded. Leftovers listed for stages 1 and 2.

### 94. 2a script fixed; modular policy direction; write in story mode (user, 19 Nov)
- **User:** "Yes, fix them" (the two truth problems). Done in `tools/stage2a_identify.py`: slip
  per wheel is now rim speed minus the wheel centre's ground speed along its rolling direction;
  torque use |qfrc_actuator| / effort limit of all 16 joints is recorded (34 truths). Compiles; not run.
- **User's direction:** one scalable policy made of modules; the team builds different
  modules or sub-policies; a router picks or mixes them. Recorded as ledger O26; routing method open.
- **User's feedback:** reports were too complex and salesy; write in plain story mode and
  highlight what to remember. Saved to memory (explain-simply). Note 7 now starts with a plain
  story of 2a to 2e and a "Remember" box.

### 95. 2a trial staged on PARAM, not queued (user: "Yes, queue 2a on hm", 19 Nov)
- **Done:** dark 2d8051d policy (hybrid_gait/candidates/F3v7: final.pt md5 c6f89d65, deploy.yaml
  md5 a9fed4f5) fetched read-only with gh and copied, with `stage2a_identify.py` (md5 8ee20418) and
  job script `pulsar_s2a.sh` (hm, 48 cores, 1 h: smoke 1 episode, collect 40, fit), to
  `runs/pulsar_stage2/2a/` on PARAM; checksums match. Script change: the flat scene is now written
  once before the workers start (parallel writes clashed in E2). Names it uses checked against
  `src/stack/scripts` on PARAM.
- **Not queued:** the link to PARAM dropped before `sbatch` ran (port 4422 then closed from the
  laptop while the internet worked). Likely the login gate after many quick logins, or PARAM down.
- **User offered** Kaggle, Colab, a new GCP project, or a free "atoms matter" account. Open: all
  of these need the organisers' scripts and robot files copied there, which Claude does not upload.
- **User (19 Nov):** "I'll set up cloud" (the user copies the organisers' files). Done: our own
  files packed in `cloud_2a/` and `cloud_2a.zip` at the worktree root (not committed): the dark
  F3v7 policy, `stage2a_identify.py`, `requirements-2a.txt` (mujoco 3.10.0 as on PARAM, torch,
  numpy, pyyaml), and `run_2a_cloud.sh` (no Slurm: checks the starter layout, installs with uv,
  smoke 1 episode, collect 40, fit). The starter folder must hold `scripts/` and
  `pulsar_loco/mjlab/assets/dhav1w/` side by side (about 6.5 MB).
- **20 Nov, 00:00:** job 809529 (hm, node rphm002) hung: the Python process used no CPU for 6 min;
  even `python -c "print(1)"` hangs on that hm node (the env's Python lives in /home). Cancelled our
  own job. Requeued the same job on the cpu partition (`pulsar_s2a_cpu.sh`, adds
  `--exclude=rpcn460`) as job 809531; scheduler estimate 21 Nov 04:03 (low priority). Lesson: our
  env does not run on hm nodes; use cpu nodes (E8 ran there).

### 96. Kaggle notebook for 2a and 2b; what can run together (user, 20 Nov)
- **User:** use Kaggle for 2b or something easy and PARAM for the rest, whichever saves time;
  then: check 2c, 2d, 2e, what can be done together.
- **Done:** `physics` mode added to `tools/stage2a_identify.py` (2b: speed from wheels, slope from
  gravity, payload from knee torque by a linear fit on training episodes, grip lower bound; same
  held-out episodes as 2a; writes `stage2b_report.json`). Tested on made-up numbers only.
  Private Kaggle notebook `cloud_2a/kaggle/pulsar-stage2a.ipynb` (+ `kernel-metadata.json`,
  is_private true, internet on, no GPU): reads `GH_TOKEN` from Kaggle Secrets, fetches dark at
  2d8051d, installs mujoco 3.10.0 with uv, runs smoke, collect, fit (2a), physics (2b), prints a
  summary. The user pushes and runs it. PARAM job 809531 stays queued as a backup.
- **What runs together (Claude's reading):** 2a, 2b and most of 2c use the same data on CPU, so
  one notebook can do all three (2a's fit already covers command in/out and history 6/25/50; the
  rest of 2c, layered history and physics inputs over 3 seeds, still to add). 2e needs its own
  collection with the stage 1 cases switched on (code to write), and can run in parallel. 2d needs
  GPU training of the policy and a training pipeline that does not exist yet, and waits for 2a to 2c.
- **User: "Yes, add 2c".** Done: `design` mode in `tools/stage2a_identify.py` (md5 1849ae75):
  V0 plain 50 frames (2 700 inputs), V1 layered history (raw 10, every 5th frame to 50, averages
  alpha 0.04 and 0.013, grip running max; 1 081 inputs), V2 = V1 + the 2b physics formulas and
  their averages (1 101 inputs); no command; 3 seeds; "better than V0" only when the mean error is
  lower by more than the larger seed spread; writes `stage2c_report.json`. Input builder checked on
  made-up numbers (no training on the laptop). Notebook updated (2a, 2b, 2c). PARAM: script copied,
  job script now runs fit, physics, design with a 3 h limit; old job 809531 replaced by 809540
  (Slurm keeps the script from submit time, so an edit does not reach a queued job).
- **20 Nov, first Kaggle run (pushed by the user):** ERROR at the clone cell. `get_secret("GH_TOKEN")`
  got HTTP 400 from Kaggle's secrets service: the secret is not attached to this notebook (a
  push alone does not attach secrets). Machine: 4 CPUs. Nothing after that cell ran. Fix is on
  the Kaggle page: attach GH_TOKEN under Add-ons, then Save Version with Run All.

### 97. 2e code written (user: "Write 2e code", 20 Nov)
- **Done in `tools/stage2a_identify.py` (md5 35055377):** class `RealRobot`, drawn once per episode
  from the Doc 1 start ranges: gyro bias ±0.03 rad/s plus a slow walk and noise 0.02; gravity
  bias ±0.03, lag 20–100 ms, noise 0.01; joint zero offsets up to 0.02 rad (not wheels), readings
  rounded to 0.001 rad, noise 0.003; joint speed noise 0.05; observation delay 0–40 ms; frame drop
  0–5 %; command delay 0–60 ms (one delay for all joints; the frame's last action then shows the
  late action, a small simplification). It keeps its own history of corrupted frames, so the
  policy and the recorder see the same frames. Switch: `collect ... cases`. Two new truths:
  obs_delay_ms, cmd_delay_ms (0 in clean runs). New `cross <train> <test>` mode: train on clean
  data, test on 2e data (is the spread still honest?). Checked on made-up frames: layout round
  trip both ways, delays shift frames by the drawn steps, frame drop repeats, wheels untouched,
  gravity unit length. Not run in the simulator yet.
- Notebook updated (2a, 2b, 2c, 2e). PARAM job replaced again: 809542 (cpu, 4 h) runs all four.
  The Kaggle run that is going now uses the older script (no 2e); a fresh Run All uses the new one.
- **20 Nov: first Kaggle results (E9)** and fixes, see the experiment log. Script now (md5 b77705e9):
  slope by tilting the floor, height measured above the floor; fit with early stopping on held-back
  training episodes, weight decay, constant columns dropped, inputs clipped to ±10, and a
  straight-line (ridge) baseline per guess; wheel force capped by the motor curve (stall 14 N·m,
  no-load 45 rad/s). Notebook: dark cloned into /tmp (the first run saved the whole clone as
  output), 400 episodes. PARAM job now 809546 (400 episodes, 8 h limit).

### 98. 1b on dark as a Kaggle notebook; CPU sizing question (user, 20 Nov)
- **User:** "Yes, write 1b"; also: the team may buy a CPU machine, how many cores?
- **Done:** `tools/dark_reset_policy.py`, a bench policy wrapper for dark 2d8051d F3v7: contract
  from dark's own deploy.yaml (history 6, term-major, 60 per frame); `reset(seed)` calls the
  TorchScript's own `reset()` (checked inside the file: `reset(self)`, `forward(obs)`), so the gait
  state is cleared at every trial. Private notebook `cloud_2a/kaggle_1b/pulsar-stage1b.ipynb`
  (+ metadata, id CLUSTER_USER/pulsar-stage1b): fetches dark at 2d8051d and sim2real-bench at
  5ece72f (the E8 commit) into /tmp with GH_TOKEN, installs the bench with uv, sets
  DHAV_ASSETS_DIR to dark's dhav1w folder, runs the exact E8 command (13 factors, default
  scenarios, 3 seeds, no combined or worst-case) with a dry run first, then `summ_bench.py`.
- **CPU sizing (Claude's estimate from two small runs, not a decision):** our CPU jobs are
  MuJoCo episodes; measured on Kaggle about 2 CPU-seconds per simulated second (2a collect,
  start-up included); the bench README says 0.4. Everything we run on CPU (2a and 2e at 400
  episodes, 1b per policy) takes minutes on 16 to 32 cores. Training (2d, 1d, stage 4) needs a GPU,
  not more CPU cores.
- **20 Nov, 01:30:** PARAM job 809546 (cpu node rpcn032) hung at the first quick episode for 38 min,
  the same way as the hm job: Python at 11 MB, no CPU time. So now even cpu nodes cannot start our
  env's Python (it lives in /home/CLUSTER_USER/.local/share/uv); E8 ran on 16 Nov with the same env.
  Cancelled our own job. Kaggle runs the same work. Fix for later: an env whose Python sits in
  /scratch (UV_PYTHON_INSTALL_DIR there), then a 1-minute test job before real work.

### 99. What is left to test, and the maths for each result (user, 20 Nov)
- **User:** what is left to test; then analyse everything mathematically.
- **Done:** Note 8 (story first, Remember box): table of what is left (1a waits for frames_match;
  1b on dark, 2a, 2b, 2c, 2e running on Kaggle; 1c from 1b; 1d, 1e, 2d need a GPU and a training
  setup), and per test what is measured and the maths for trusting it: rule of three, Wilson
  interval for small pass counts (18 trials per bench level), bootstrap by episode, paired
  comparisons, calibration at 0.5/1/2 spreads (38/68/95 %), ridge as the network's floor.
  Assumptions still open listed. PARAM job 809546 cancelled (Python hangs on compute nodes).

### 100. Kaggle GPU for 1e and 2d, combined? (user, 20 Nov)
- **User:** we have Kaggle GPU for 1e and 2d; can we combine them, and run before or after the
  analysis comes?
- **Claude's reading (no decision):** yes, as one 2 x 2 grid: history (plain 6 frames vs layered,
  D12) x guesser (none vs guesses with "how sure" as actor input, trained with Gaussian NLL on the
  simulator truths inside the one network, D19). One grid answers both: the history effect (1e),
  the guesser effect (2d), and whether they help each other. 4 cells x 3 seeds = 12 trainings.
  Base: the team's xfarm farm, which already pushes private Kaggle GPU kernels over a pool of
  accounts (30 GPU h per week and 2 sessions per account, runs capped at 11.5 h) and accepts a
  custom `policy.py`. The draco RMA history-estimator notebook is a worked example of a history
  guesser. Suggested order: build the training setup and run a short smoke test now (little GPU);
  run the real grid after 2a, 2c and 2e report (expected within hours), because they decide which
  guesses go in, the layer shape, and whether the guesser trains with the real-robot problems on.
- **Open for the user:** one fixed training recipe (reward set) for all 4 cells; seeds and GPU hours;
  which pool accounts.

### 101. 1e x 2d training setup built (user: "Yes, build it", 20 Nov)
- **Done:** `experiments/g2x2/policy.py` and four xfarm cell folders (`g2x2-plain-off`,
  `g2x2-plain-on`, `g2x2-layered-off`, `g2x2-layered-on`), each `config.yaml` (from the team's
  HIM-PPO template) + the same `policy.py`.
  - `GuessActor` (subclass of rsl_rl `MLPModel`): history plain (6 frames) or layered from a
    50-frame window (raw 10, every 5th older frame, averages about 1 s and 3 s, largest wheel
    effort in the window; stateless so it exports); guesser off or on (mean and spread per true
    value, D17, fed detached into the action network; one network, D19).
  - `GuessPPO`: PPO plus one guesser pass per rollout with the Gaussian loss on a new "guess"
    observation group (true body speed and wheel contact from the critic's terms; to widen after 2a).
  - Export: our own TorchScript module that includes the layers and the guesser.
- **Checked on fake tensors (no simulation, no training):** all four cells build and act; the
  export gives the same actions as training; the guess loss reaches only the guesser; the class
  names resolve through rsl_rl. Inputs: plain 360, layered 3 000 (1 201 features). Size with
  512-256-128 plus guesser about 1.1 M parameters (organisers' rough limit about 1 M, G8; open).
- **Not done:** a real smoke test. It must run off the laptop. Two ways (user's choice): through
  xfarm (commit the four folders to the team's xfarm repo, then `xfarm submit` by a worker with
  the pool password), or a standalone private Kaggle notebook that installs xfarm and runs
  `xfarm smoke` on each cell. Also open: the one fixed reward recipe and the GPU budget per cell.
- **User: "Through xfarm" (20 Nov).** Fresh clone of energy-dust/xfarm (main 746ba92) in the
  scratchpad, new local branch `exp/g2x2`, the four cell folders added with a `train_card.yaml`
  each (xfarm's own `validate_card`: complete for all four). No "pulsar" in the new files. Not
  committed, not pushed. Found: xfarm builds remote code packs from committed sources only, so the
  folders must be committed (and pushed, so any pool worker can claim the jobs). The remote smoke is
  `xfarm submit <cell> --target kaggle --profile smoke`, run by a worker with the pool password.
- **User: "Yes, push it"; then "everything should be private" (20 Nov).** Checked first: xfarm,
  dark and sim2real-bench are private repos; our two Kaggle notebooks have is_private true; xfarm
  pushes Kaggle runs with is_private True and creates code datasets without --public (private by
  default). Committed as jayinaksha <jayinaksha_2302cm08@iitp.ac.in> (the identity of the user's
  earlier xfarm commits), no AI attribution: 4df48f3 "g2x2: grid for layered history x guesser
  (four cells)", 12 files. Pushed only the new branch `exp/g2x2`; main unchanged (746ba92).
- **20 Nov, 02:2x IST: first g2x2 smoke jobs failed** ("set train.task_id and train.task_module in
  config/xfarm.yaml"). The user's `org/xfarm/config/xfarm.yaml` was an evaluation-only config. Added
  (values from xfarm docs/TEAM.md step 4; backup `config/xfarm.yaml.bak_1120`): train.task_id
  organisers-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1, train.task_module
  pulsar_loco.mjlab.tasks.velocity.config.dhav1w, remote.assets_subdir, kaggle.starter_dataset
  parth04pt/xfarm-starter; envsuite tag and suite_version v1.2.1 -> v1.2.2 (team guide; remote
  jobs use the v1.2.2 pin anyway). `xfarm doctor`: no FAIL. The four jobs must be resubmitted.
  The user's Ctrl+C on `worker --once` did no harm (no requeue needed). Pool password 1 is correct.
- **User (20 Nov): "run smoke test on my kaggle", then "leave xfarm".** The pool password did not
  work this time (wrong password typed; pool.enc unchanged since 4 Nov). Dropped xfarm. Wrote a
  private GPU notebook `cloud_2a/kaggle_g2x2/pulsar-g2x2-smoke.ipynb` (+ metadata, id
  CLUSTER_USER/pulsar-g2x2-smoke, is_private true, GPU on, internet on): fetches dark main
  6b4e11a into /tmp with GH_TOKEN, installs dark's pins (mjlab 1.5.3, rsl-rl-lib 5.4.0, mujoco
  3.10.0), and for each cell copies mjlab's own run_train steps (task configs, our two hooks,
  64 envs, 3 iterations, the task's runner), then exports with our as_jit and runs the file once;
  one cell failing does not stop the others. Fake-tensor check repeated with rsl-rl-lib 5.4.0 and
  mjlab 1.5.3 (the Kaggle versions): all four cells pass. policy.py now keeps only the guess terms
  the critic really has (md5 39b39f93). The xfarm branch exp/g2x2 stays as pushed; not updated.

### 102. Stage 2 results (E10) downloaded and read (user, 20 Nov)
- **User:** stage 2 is over; download or should I? Claude downloaded only the reports and log.
- **Read:** see E10 in the experiment log. Plain summary: speed, height, slips, torque use and
  payload can be guessed well from the history in clean simulation; sideways speed and grip only
  partly; wheel contact weakly; delays hardly. The command is not needed. The layered history is
  better than 50 plain frames with less than half the inputs. With real-robot problems the guesser
  must be trained with them on, or its "how sure" number is far too confident.
- **Suspected faults in the test (to check before any decision):** slope and push show no signal at
  all; wheel contact base rate unknown; motor strength scaling may have no effect.
- **User: "Yes, check them" (20 Nov).** Checked from the E10 data on the laptop (numpy only, no
  simulation): wheel contact base rate 49–57 %, so 68–76 % accuracy is above chance (weak but real);
  push was applied (body speed changes 0.85 m/s along the push in 0.2 s), but the per-step force is
  nonzero on only 1.7 % of steps, too rare a target; slope was not applied (gravity reading does not
  follow the slope: correlation -0.04, a 10 deg slope should move it 0.17). Fix in
  `tools/stage2a_identify.py` (md5 e1a41cac): the floor tilt now lives in the scene file (`zaxis`
  on the floor plane, one file per worker), and every episode checks the compiled floor angle and
  stops loudly if it is off by more than 0.5 deg; new truth `push_recent` (push on or ended less than
  0.5 s ago); binary truths report base rate, hit rate and false alarms. Notebook: `QUICK_CHECK`
  (8 episodes, prints slope against gravity and push counts, skips the rest); set it to False for the
  full run.
- **20 Nov: the stage 2 quick check stopped** with NameError: `sys` was not imported in the quick-check
  cell (Claude's slip). The 1-episode smoke collect before it ran (14 s) and passed the new floor-angle
  check, the first sign the slope fix works. Fixed (`import sys` added); the user re-pushes.
- **20 Nov: both reruns succeeded** (E11b, E12): the four grid cells train and export; the slope fix
  works (gravity follows slope, correlation -0.95). Next: the full stage 2 run with QUICK_CHECK
  False (slope and push results), and the decisions for the real grid run.
- **20 Nov: user "okay do it":** notebook set to QUICK_CHECK False (400 episodes, 2a, 2b, 2c, 2e with the slope and push fixes); private; the user pushes. This will be E13.
- **20 Nov: user asked to check that xfarm's Kaggle side is updated, pull, and let it fix the errors.**
  Fetched: main moved 746ba92 -> 73906ce, including c7b3469 by couder-04, "Accept short team
  passwords when unlocking an existing pool" (the 10-character rule now applies only when a password
  is set, not when unlocking): this is the "at least 10 characters" error the user hit. xfarm sets the
  logger to tensorboard itself, so the wandb error of the plain smoke notebook cannot happen there.
  In `org/xfarm` (branch exp/g2x2): merged origin/main (c9e0baa, clean), copied the newer policy.py
  (guess-term filter) into the four cells and committed e374b9c, as jayinaksha, no AI attribution.
  All four train cards still complete. Not pushed yet (needs the user's OK). The local uv.lock change
  (from uv sync) and the config backup stay uncommitted. The four failed smoke jobs need resubmitting.
- **20 Nov: user "Yes, push it".** xfarm is private. Pushed only branch exp/g2x2: 4df48f3 -> e374b9c
  (normal push; main untouched at 73906ce). Our two new commits (c9e0baa, e374b9c) are by jayinaksha
  with no AI attribution. Noted: the team's own commit 571f556 on main (couder-04, speed
  leaderboard) carries a "Co-Authored-By: Claude" line; it was already on main and is not ours.
- **20 Nov, 03:1x IST: xfarm smoke jobs.** The user had submitted the four jobs twice (20:54 and
  21:40 UTC). Cancelled the four 21:40 duplicates (user's OK); one had just been claimed on acc08 and
  was cancelled again after the claim. First set: plain-off running (couder-04's worker, acc05),
  plain-on running (acc06), layered-off running (acc07); layered-on failed on acc08 at the code-dataset
  upload ("kaggle datasets create ... failed (0)": the command ended but Kaggle's reply did not match
  xfarm's "dataset is being created / already exists" check), so requeued it with `xfarm retry`.
  Note: these jobs were submitted at commit 4df48f3 (older policy.py, same behaviour for this task:
  the critic has both guess terms). The worker prompts for the pool password each time unless
  XFARM_POOL_PASSWORD is set (read -rs, this shell only).

### 103. Antigravity rule; xfarm export fix (user, 20 Nov)
- **User:** from now on, for deep research or any research task, use the Antigravity CLI as the
  subagents, with its swarm command, and Claude as the orchestrator; to supersede everything.
  Saved as memory `antigravity-orchestration` (and in design/memory). Found: `agy` at /snap/bin/agy
  (print mode `agy -p`, models, effort, modes, sandbox). **No `swarm` subcommand in `agy --help` and
  no agents listed:** how swarm is called is still to be confirmed with the user. Noted plainly: the
  memory is read by Claude Code in this project only (not Claude chat or Cowork), and the privacy and
  ask-first rules still apply to what is passed to agy.
- **xfarm smoke results:** plain-on and layered-off **trained on Kaggle**, then failed at the
  export: the task runner compiles the actor with `torch.jit.script` (no tracing fallback), and our
  `Layers.frames` looped over a global tuple, which TorchScript cannot. Fixed in policy.py (md5
  8c77a1f2): widths as a list attribute, `amax(dim=[1, 2])`, the guess split by slicing instead of
  `chunk` unpacking. Tested with `torch.jit.script` in the mjlab 1.5.3 / rsl-rl-lib 5.4.0 env: all
  four cells compile, match the training forward, save, load and reset. Committed c5942f2 on
  exp/g2x2 in org/xfarm (jayinaksha, no AI attribution); **not pushed**. layered-on failed again at the
  code-dataset upload on acc08. plain-off still running on couder-04's worker at the old commit and
  will likely fail the same way at export. All four smoke jobs need resubmitting at c5942f2.
- **20 Nov: user "Yes, push it".** Pushed exp/g2x2 e374b9c -> c5942f2 (private repo, normal push, main untouched at 73906ce, no AI attribution). Next: resubmit the four smoke jobs at c5942f2.
- **20 Nov: user added Codex CLI and an order of preference:** Opus 5.5 medium (orchestrator, thinking), then Codex CLI (`codex exec`, config already gpt-6.2-sol, high), then Antigravity `agy` (gemini-4-neon-high or gemini-4-hydrogen-high; both in `agy models`). Memory updated. Swarm still not found.
- **20 Nov, user:** use the CLIs wisely, one by one or in parallel as Claude judges, in a proper manner. Memory updated: sequential when steps depend, parallel when independent, one clear task per agent, cross-check before passing on; swarm optional.
- **20 Nov, 04:1x IST, smoke at c5942f2:** submitted once (good). layered-off running on acc09,
  layered-on running on acc01. plain-off and plain-on failed at the code-dataset upload on **acc08
  (deepak00008)**, the same account as before; a teammate's own plain-off job (couder-04, 22:31 UTC)
  failed there too. So acc08 cannot create datasets (the command ends with code 0 but without
  Kaggle's "is being created" reply), and since it never runs anything it always has the most hours
  left, so the worker keeps choosing it. Way out: `xfarm pool disable acc08` in the user's checkout
  (changes the local pool file only; do not commit it; tell couder-04), then `xfarm retry` the two jobs.

### 104. Full stage 2 with fixes (E13) read (user: "2a is successful", 20 Nov)
- See E13. Plain summary: slope is now clearly learnable (0.97); payload and grip got harder because
  slope, payload and grip all show up as the same thing (more effort); push is still not detected,
  because the guesser's mean-and-spread output is the wrong tool for a rare yes/no event; the layered
  history with the physics inputs is the best design so far; with real-robot problems the guesser must
  be trained with them on. One small bug found: the 2b slope formula has the wrong sign.
- **20 Nov, user:** use agy and codex not only for deep analysis but for token efficiency, productivity and quality: any sizable task goes to them, Claude plans, judges and merges. Memory updated.
- **20 Nov, 04:2x IST: xfarm smoke at c5942f2.** layered-off (acc09) and layered-on (acc01)
  **trained and exported on Kaggle** (the TorchScript fix works). Their split-mode eval jobs failed
  with "400 Bad Request" on SaveKernel: in split mode xfarm packs final.pt into the eval script as
  base64 ("a few hundred kB" by design); our layered final.pt is 3.1 MB (782k params), so the eval
  run.py was 5.1 MB (layered-off) and 7.4 MB (layered-on) against about 33 KB for train scripts, and
  Kaggle refuses it. Fix (local, git-ignored, backup `config/xfarm.yaml.bak_1120b`): `train.mode:
  combined` (train and eval in one Kaggle session, the policy never travels). Worth telling couder-04:
  split mode cannot evaluate policies of more than about 1 MB. plain-off and plain-on failed again on
  acc08 (dataset create), so acc08 still needs `xfarm pool disable acc08`. Next: resubmit all four.

### 105. Three-way analysis of E13 (user: "use high and discuss ... among yourself, agy, claude and codex", 20 Nov)
- Same brief to Codex (`codex exec`, gpt-6.2-sol, high, read-only sandbox) and Antigravity (`agy -p`,
  gemini-4-neon-high, plan mode, sandbox), in parallel; Claude wrote its view first. Both answered
  (about 400 words each; saved in results/stage2/analysis_E13/). Merged in Note 8 section 4.
- Checked their two concrete points: the formulas use only the 60-number frame (yes); the push base
  rate 6.8 % against the expected 5.8 % is because it is measured on the 80 held-out episodes (about 46
  with a push), not a bug.
- Agreement on the core; one split for the user: payload and grip in the first policy test or not.
- The user's effort switch to high must be made in the app (a session cannot change its own effort).
- **20 Nov, user:** if xfarm still causes issues, use Kaggle directly for GPUs. Our own GPU notebook path already works (E11b: all four cells train and export on a T4); it can grow into the real grid run notebook. Own account: about 30 GPU h per week, 2 GPUs per session.
- **20 Nov, 04:3x IST: xfarm check (user: "use my terminal").** acc08 disabled by the user (8 accounts). Our four smoke jobs (22:54 UTC) all run in **combined** mode at c5942f2, on acc02-acc05 (layered-on claimed by couder-04's worker). The 400 eval failure in the terminal (eval-2839) belongs to couder-04's own split-mode plain-off job (his code 0b4b3b2), not ours; same cause (policy too big for split mode).

### 106. Stage 2 Findings report; team review checked (user, 20 Nov)
- **User:** not satisfied with the research and analysis; wanted everything in stage 2 analysed in
  depth with every graph, and what is left.
- **Done:** `tools/stage2_report_figs.py` (14 figures and numbers from the raw E13 data and the
  E10/E13 reports, no training), `tools/build_stage2_report.py`, report source
  `reports/stage2_findings.src.html` and built page `reports/stage2_findings.html`; published as the
  private artifact "Stage 2 Findings" (https://claude.ai/artifact/XbNZcMJspHdopj9YzWDfDJ).
- **New findings from the raw data:** (1) at commands over 4 m/s the driver either follows the
  command (76 episodes, mean slope -5.1 deg) or stays near 3 m/s (63, mean +5.2 deg): slope alone
  sorts 95 %; (2) driver falls: clean 10/400, all after side pushes (0/86 front or back); with
  real-robot problems 67/400, 21 with no push; (3) the body tilts about 0.011 per degree of slope
  (a rigid body 0.0175), plus a forward lean of about 0.05; (4) mean knee effort per episode follows
  the command (0.57) and slope (0.27) more than payload (0.11).
- **Codex fact-check before publishing** (results/stage2/analysis_E13/factcheck_*): three real errors
  corrected (honest spread on 16 of 37 values, not most; torque use 0.67-0.89; command delay weak
  0.16); one Codex point wrong (fall table adds to 400, not 420).
- **Images:** the `.src.html` holds placeholders; the built `.html` and the artifact embed all 14.
- **Team review (pasted by the user):** see the reply; key conflicts with our data: motor strength
  R2 0.72 (ours about 0), push 0.48 (ours 0.06 as a flag), payload 0.30 (ours 0.76 clean); its
  ranges (motor 0.85-1.15, payload 0-8 kg, grip 0.4-1.2, 30 N push) are not our run's, it names
  "slip ratio at indices 8-11" which do not exist in the 60-number frame, and its examples are
  single illustrative values. Checked our side: the motor-strength change does reach the actuator
  (`_actuator.limits` reads effort and sat every step), so our near-zero result stands for 80-100 %.
  Asked for: their run, code and data to compare.
- **20 Nov, user:** use agy gemini-4-hydrogen-high for routine tasks (like teammate reviews), gemini-4-neon-high and Codex gpt-6.2-sol high for harder ones. Asked about "Opus ultra": there is no ultra level; the top efforts are xhigh and max, chosen in the app picker. Memory updated.
- **20 Nov, user asked to connect ultracode with codex/agy:** yes; launched workflow wf_68561cc6-d50 (team-review-verify, 10 agents): extract claims from each teammate review (agy hydrogen if missing), verify each claim twice (sources directly; Codex gpt-6.2-sol high via codex exec), synthesize. Memory updated with the pattern.

## 20 Nov — teammate work check (Sai, Ajhithesh, Rudraneel, Deepak)
- Method: ultracode workflow (extract claims, direct source check, Codex check, synthesis). The Codex check was blocked by the permission system inside the workflow, so each claim has one check. Ajhithesh summarised by agy, then his main numbers were checked by hand against RESULT_T22.md and README.md.
- Sai: 13/13 claims hold. 5.1 m/s dash (main setting), ~6.2 m/s fastest. Knee brush on hard stops from ~4.6 m/s. Brake cap in training is unclear (files disagree).
- Ajhithesh: F3v9_vkp_w09 = frozen F3v7 + hand-written layers + speed-scheduled kp in TorchScript. 100 m 16.23 s, peak 7.455 m/s, 0/120 hidden gate, 1/80 devgate. Risks: tau>0.8 for max_run 16.62 s on the dash; A2 (hand-written layers allowed) never confirmed, his README says do not submit before it is.
- Rudraneel: 11/12 hold; C8 corrected (phase arg is used; unused var is p). Capped ~2.5 m/s (wheel cap 32 rad/s x 0.086 m, forward reward 0).
- Deepak: no new reward files found in what was shared.
- Report: reports/team_review_2026-11-20.html (artifact). No decisions taken.

## 20 Nov — Sai's stage 2 guesser audit (energy-dust/stage2-policy, 831ee4f + 89f05d8)
- User: check Sai's pushed stage 2 code, put the analysis in the repo; reports must be real engineering (maths, code lines), not marketing language. Saved as memory engineering-reports.
- Method: read all target, split, model, loss and metric code myself; independent audits by Codex (gpt-6.2-sol) and agy neon; agy hydrogen checked tables against JSON. Nothing re-run (data and weights are git-ignored).
- Findings (file:line in the report):
  - Split by window, not episode (collect_rollouts.py:510, dataset.py:205); P(episode absent from train) ~ 0.2^150; cmd (obs 0-2) and pose cmd (obs 57-59) are constant per episode and act as a fingerprint -> R2 of per-episode constants (grip 0.667, payload 0.296, slope 0.907, motor 0.721) is not evidence. Motor 0.721 vs our held-out ~0.
  - Height label: plane normal sign wrong (line 136), error 2 x sin(theta), up to ~1.85 m; metadata max 1.871 m. Stairs: world z.
  - Slip label vs body vx only (lines 148-155): pure rolling reads 0.37/0.59 at vx 0.5, wz 1.5.
  - 40 episodes, 4 s, vx <= 4.74 m/s, 6 sloped episodes, no noise/delay, 24.5 % padded windows, checkpoint picked and reported on same val.
  - Holds: NLL head, multi-scale encoder (293,540 params by hand count). guesser_v2 unused.
- Proposed tests (not run, user/Sai decide): episode split on his data; fingerprint removed; fix height and slip; 400+ episodes with noise/delays and a 6-8 m/s driver; push as weighted classifier.
- Report: reports/stage2_sai_review_2026-11-20.html (artifact).
- 21 Nov, cross-check: first audit run lost when the session restarted (scratchpad wiped); rerun with outputs kept in reports/sai_stage2_audit/. Codex agrees on split leak (seed replay: 40/40 episodes in both sets, 1,497/1,560 val windows adjacent to train), height sign, slip, 42 push-active val frames, 293,540 params. Codex corrected two of my points: "best layer" is a 0.015-R2 parsimony rule (evaluate.py:305-322), not a contradiction; the suite trained 25 epochs at batch 128 (train_all.py). New: two multiscale runs (R2 0.347 vs 0.548, same config); height mean sigma 0.026 vs error std 0.117; thinned span 900 ms not 500 ms; README commands not reproducible. Our own seed replay reproduces 7,800 windows and 4 stairs episodes; the 6 slope episodes give an estimated height-label error up to +1.83 m (fits the 1.871 m max), but the +0.142 rad episode predicts negative labels the data does not show (min -0.064 m), so per-episode size is estimated, not proven.
- agy: neon and hydrogen produced no output 4 times (headless "command" permission auto-denied, even with files pasted and --mode plan). --dangerously-skip-permissions not used. Fixing needs an allow rule in agy's settings: user's decision.
- 21 Nov, user chose the agy prompt fix ("Do not use any tools..."): agy neon and hydrogen then ran (no settings changed). Both agree with the top findings. New and confirmed by me: PD torque computed only at 50 Hz and held across substeps (collect_rollouts.py:279-358); no fall termination; report prose is a hard-coded template in evaluate.py:400-430 (says "held-out episodes" whatever the data); push label leads obs by one tick. One check only: NLL spike mechanism on push frames; unchecked: stairs friction. hydrogen's "best layer" mismatch is explained by the 0.015 parsimony rule. Report republished (v3). Global CLAUDE.md agy rule updated with the no-tools line.

## 21 Nov — back to stage 2: E13 state and a self-audit with Sai's checklist
- Report: reports/stage2_state_2026-11-21.html (artifact). Nothing run.
- E13 passes Sai's failure checks (episode split + separate early-stop episodes, no command in headline run, evaluator rollout with per-substep PD, floor-normal height, wheel-centre slip, no padding).
- Found in our own test:
  - 4a: 2e command delay is unobservable by construction. eval_policy_dhav1w.py:463 sets last_action = returned action; RealRobot.action returns the delayed action, so the frame shows a_applied, not a_sent. "Delay ~0" (E10 0.16, E13 ~0) is not evidence. Fix: write a_sent into frame cols 41-56 in RealRobot.frame (needs new collect).
  - 4b: spread over-confident on clean held-out data (inside 1 sd 0.49-0.61 vs 0.683; ~36 % too small at 0.54). Fix: per-target scale c_k = sqrt(mean z^2) on validation episodes.
  - 4c: slip label = omega*r - v_c.d with omega in the input, so slip R2 0.95 is mostly speed. Compare with baseline omega*r - vx_hat.
  - 4d: motor strength enters only via clip(tau*, +-s tau_max); no saturation -> p(s|history)=p(s) -> R2<=0 expected. Check: motor R2 by saturation share (u>=0.95).
  - 4e: ridge beats the network on calf torque use (0.90-0.93 vs 0.80-0.87) -> recipe under-trains; fix before 2c comparisons.
  - Consistency: R2 ~ 1-(RMSE/sigma_prior)^2 matches for payload (0.765) and slope (0.972); motor RMSE 0.062 > prior 0.058. Approx 95 % ranges (n=80 episodes): payload 0.76+-0.09, grip 0.56+-0.15, slope 0.97+-0.01.
- Also confirmed: team evaluator recomputes PD each substep (eval_policy_dhav1w.py:515-525); Sai report updated (v4).
- Open for the user: which guesses to keep (O6) now or after offline checks; order (offline Kaggle run on saved E13 data first, or new collect with delay fix + 8 m/s first); budget; payload and grip in or out.

## 22 Nov — new way of working; restart the pipeline from stage 1
- User: long artifacts are too hard to follow ("by the moment i try to think i forget the before"). Wants ONE tabbed page, short story + maths, explained not documented; records in md files written by Claude. Then rebuild the whole pipeline from stage 1, all maths from our and team's work, fast and deep. Memory: one-tabbed-explainer.
- User asked Claude to look up how Claude is meant to work with users. Read Anthropic's constitution and Claude Code best practices (web-fetch). Summary on tab 0: honest about uncertainty, not sycophantic, respects the user's decisions, asks only when truly ambiguous, over-caution is a failure; user side: pass/fail checks, say what done looks like, stop early, /clear between tasks, short CLAUDE.md.
- Built reports/pipeline_explainer.html (artifact): tab 0 How we work, tab 1 Sense. Stage 1 maths record appended to stages/01-sense.md section 8 (worked examples marked as such).
- 22 Nov, user: do not ask whether the work is right and never suggest moving to the next stage; stay on the current stage (now Stage 1) until the user gives the call. Memory: user-sets-the-pace.
- 22 Nov, user asked for nested pages reachable only from a stage. Added sub-page s1-mem (frames and memory-length maths) under Stage 1, with back link; record in stages/01-sense.md section 9. Fixed [hidden] override in page CSS.
- 22 Nov, user gave the call for stage 2 and asked for a series of nested pages when content is large. Built Stage 2 overview + 8 sub-pages (why, what, payload, grip, build, test, E13, traps) with prev/next; record in stages/02-feel-the-world.md. Memory one-tabbed-explainer updated (series of pages).

## 22 Nov — leaderboard, build-by-hypothesis, code step 1
- dark: new submission 62d9c6a (20 Nov): combined fast + lateral + stair networks with a hand-written switch, history 6, full stick 7.5. Leaderboard 21 Nov: 5709 8th at 7.28 m/s (17 Nov 6th at 6.54); top 6522 8.59. Ranked despite one joint > 80 % torque for 16.58 s -> the organisers likely do not use the 0.1 s rule (inference). Memory leaderboard-2026-11-21.
- User: teacher/story style, short; build line by line, code by code; per stage: literature -> hypotheses -> build -> train -> checkpoint, for 2-4 designs. Memory teach-and-build-by-hypothesis.
- Stage 2 series page 9 "The build plan": H1 layered + MLP (E13; Ji 2022), H2 1-D conv over time (Kumar 2021 RMA; Sai), H3 small GRU (Note 3 F4), H4 named + summary (Nahrendra 2023, Long 2024). Win rule: difference > 2 x bootstrap SE, else tie and the smaller net wins (proposal on the page, user decides).
- Fixed my Stage 1 tab: F2 over 0.2-1 s at every 5th frame is 8 frames (480 inputs), total 1,200, not 300 / 1,020.
- Code step 1: design/pipeline/sense.py (frame slices, LayeredHistory: push, features, size). reset() left as TODO(human): how to fill the memory at episode start (stage 1 open item, sub-stage 1a).
- 22 Nov, user comment on the plan page: papers are not everything; show our maths and our improvements, test our versions. Rewrote the plan: page 9 + one page per idea (s2-h1..h5): H1 age layers (T* trade-off), H2 conv only on F1 (filter = derivative/lag detector), H3 GRU replaces F3 (learned fade; self-clear test), H4 physics features (PD torque, omega*r, -asin g_x; E13 2c 23/36), H5 summary trained to predict next frame. Each: our maths, our change, falsifiable prediction. Replied in the artifact thread.
- 22 Nov, user comment: not settled on H2-H5; H1 is okay. Marked H1 'agreed as baseline', H2-H5 'draft, not settled' on the plan and idea pages; nothing beyond H1 is built until worked through with the user. Replied in thread.

## 22 Nov — worlds and ranges; H1 planned in maths and code
- User: H1 is really stage 1 (history) but keep it in S2 with the S2 prediction; build it mathematically, then code, then test. New topic: standardise domain/terrain randomisation; it must work everywhere and be tested on a series of ranges; check what the team and we did 10-20 Nov.
- Survey (record: stages/worlds-and-ranges.md): spec section 7 via xfarm, dark env_cfgs (9 Nov), hybrid_gait stair README, envsuite stress axes (release 3), our O5 draft, D11, O11, D15, E8, E13. Gaps: stress tests only at 2 m/s; half of section 7 untrained in xfarm; push units mixed (use dv = F dt/m); slope and speed must be linked.
- Pipeline page: new tab "Worlds & ranges" (5 pages); Stage 2 pages s2-h1m/c/l (H1 maths, code plan, limits). Corrected my own log-uniform claim before publishing (44 % below 0.2, not half).
- 22 Nov, user: is H1 not the same as E13? Yes, essentially: H1 = E10/E13 2c "V1_layered" (stage2a_identify.py:302-314: raw 10 + every 5th to 50 + 2 EMAs + grip running max, 1,081 inputs, same 256-128 MLP, episode split). Counted from stage2c JSON vs plain 50 (2,700 inputs), better/tie/worse beyond seed spread: E10 V1 22/13/1, E13 V1 7/29/1, E13 V2 (+physics) 23/14/0. Differences from sense.py: E13 EMAs alpha 0.04/0.013 = T 0.49 s / 1.53 s (the code comment "~1 s and ~3 s" is wrong), E13 drops cmd and pose (cols 3:57), E13 adds a grip running max, E13 starts EMAs at the first frame and drops the first 49 steps. H1 pages corrected: not new; left to learn = errors on, fade lengths, command in/out, new parts (yes/no heads, c_k, bootstrap, runtime code).
- 22 Nov, user: how is the S2 network made, how is randomisation done, how is it trained (data, MuJoCo?), MLP vs classical vs DL? Added S2 pages s2-net (architecture, 344,996 weights for K=18), s2-data (collect in MuJoCo with driver F3v7, then fit offline; 400 episodes worked, 40 failed), s2-rand (E13 collector: friction scale, payload child body 10 cm up via _scene_load.load_model, floor tilt checked, effort/sat scale, 0.2 s push, RealRobot wrapper), s2-kind (ridge vs MLP from E13: near-linear guesses ~equal, payload 0.53 -> 0.76, ridge beats MLP on knee torque; options incl. Kalman; must fit in TorchScript).
- 22 Nov, user asked for the full list of world parameters with ranges and a proper randomised distribution for training S2. Added Worlds pages w-list1..3 and w-dist (proposal, every range traced to spec 7 / team tests / D-decisions / physics); recorded in stages/worlds-and-ranges.md. Fixed a rebuild bug (duplicate sections) before publishing (v12).
- 22 Nov, user (artifact comment): friction to 1.6 and every range = widest of what is tested or built. Applied on w-list1..3; recorded as DECIDED in stages/worlds-and-ranges.md; w-dist still draft. Replied in thread.
- 22 Nov, user: what guarantees 50 Hz, what if it fluctuates on the real robot, how do gait frequency etc. cope? Added Stage 1 sub-page s1-rate: exact in sim (40 x 0.5 ms in simulated time; policy_dt from deploy.yaml); real robot only if C_max < 20 ms (to measure, G13); tick-counted clock f/(1+eps); delay phase margin; PD runs between ticks; handled by training jitter +-30 % (E8 survived); period observable from frames. Record stages/01-sense.md section 10.
- 22 Nov, user (comment): is log-uniform continuous friction sampling, based on entropy/statistics, right? Answered: yes, continuous (fixed points only for test ladders); p(mu) ~ 1/mu = max entropy in log mu = Jeffreys scale prior, justified by F = mu N acting as a ratio; caveat that max-entropy depends on the parameterisation; adaptive weighting a later option. Added 'Why log-uniform' step to w-standard.
- 22 Nov, user (comment): why not lognormal or Poisson; is it max entropy; does it differ per variable? Answered + table on w-standard: bounds only -> uniform (slope, delays, biases, steps, payload kg); bounds + ratio -> log-uniform (friction, gain/motor factors); E/Var of log x -> lognormal (unbounded, thins edges: mu<0.08 11 % vs 19 %); counts -> Poisson (option for pushes/ground changes per episode). Noted honestly that no entropy optimisation was computed; the form follows from the stated constraints.
- 22 Nov, user (comment): do the list-2/3 parameters need distributions too? Yes: added a Draw column to w-list2 and w-list3 (log-uniform for ratio factors, uniform for bounded amounts, Poisson(2) for pushes per episode, Gaussian random walk for gyro drift, command-change time uniform 2-6 s or exponential mean 4 s - user's choice). Recorded in stages/worlds-and-ranges.md.
- 22 Nov, user: final test on a football field (grass, mud, sticky mud, sand); model as parameter ranges; but keep a robust general policy, not optimised for the field. Memory final-test-football-field. Added Worlds pages w-field (surface vectors, ASSUMED ranges), w-soil (Bekker, Mohr-Coulomb, Janosi, rut bound), w-fieldsim (MuJoCo mapping + 4 field measurements); soft field = 25 % share in the draft terrain mix. Literature values mostly not verifiable (Wong table unavailable); marked assumed.
- 22 Nov, user (comment): draw worlds from a max-entropy / physically possible distribution over the defined ranges, not discrete percentages. Rewrote w-dist: uniform over feasible set by rejection sampling; checks mu >= tan|theta| (rejects 41 %), torque, v_max; terrain no longer categorical; curriculum knob d for policy training. Proposal; replied in thread.
- 22 Nov, user (comment on s1-rate): consider the timing items in their respective stages. Created stages/carry-forward.md (items per stage: worlds, S2 dt_hat candidate + delay cue, S3 delay and soft-ground in v_max, S4 measured-time gait clock + jitter pass rule, S5 watchdog, build G13 WCET) and a 'Carried into the stages' table on s1-rate.
- 22 Nov, user (comment): no field measurements possible; find ranges from Rudraneel's work and literature, plus distributions; add to the three list pages after confirmation. Done: Rudraneel has no soft ground (ranges logged); team grass = mu 0.6 + 1.5 cm bumps; literature (Wong soil table via NASA TM, vehicle rolling tables, rubber-grass) worked through Bekker for our wheel; stickiness only bounded by cohesion. Pages w-field and w-fielddist rewritten/added; w-fieldsim measurement section removed. Waiting for user's confirmation before adding to w-list pages.
- 22 Nov, user (comment): agrees with max-entropy worlds; doubt whether it optimises speed or needs a separate setup; S2 now and later training must use the same standard. Answered + page w-speed (proposal): p(w,c) = p_maxent(w) p(c|w); speed-biased commands inside v_max(w) (16 % -> 58 % near the limit); speed score v/v_max(w); one generative standard for S2 data (d=1, commands to 8 m/s), S4 training (curriculum d), tests; optional declared re-weighting of fast worlds.
- 22 Nov, user: check list pages 1-3 against D1/D2/D3 (Google Drive) and team members' work. Done (record in stages/worlds-and-ranges.md): docs have no team findings/comments; D2 has the 20 Nov reward audit; new or wider items mainly from Ajhithesh (Aux-PPO softness, grip patches, battery resistance, discrete delay draw; gate course grass bumps 2 cm, payload COM to 21 cm) and D3 (side slope 8 deg, waves, Perlin, curbs, random stairs, air drag, start states); contract noise missing on page 3; D1/D3 older than the decided widest ranges. Nothing applied yet; waiting for user's OK.
- 22 Nov, user: 'Add all to the pages'. Applied all cross-check items; list split into 4 pages (ground, terrain shapes, robot/motors/pushes, timing/sensing/commands/start); soft-ground family included; recorded in stages/worlds-and-ranges.md (APPLIED). Published v23. D1/D3 docs not changed.
- 22 Nov, user (comment): drop test too? Yes; widened drop to 0-2.0 m (suite 2.0 m point, starter cliff default 2.0 m), log-uniform from 1 cm; physics note added; replied in thread.
- 22 Nov, user: update S2 with the defined worlds and ranges. S2 pages updated: s2-data (collection on p(w) and speed-biased p(c|w), several drivers, errors on in half, 2,000 episodes proposed), s2-rand (E13 vs standard table), new s2-targets (9 new truth candidates + keep rule), s2-h1c (worlds.py, collect.py steps). Published v25.
- 22 Nov, user: discuss code first. Added S2 pages s2-c1..c3 (start fill, command in/out, fade lengths) with options, maths, evidence; nothing decided. Scratchpad generators were lost on session restart; added design/tools/explainer_series.py (load/rebuild a page series from the HTML; round-trip tested with 0 diff lines).
- 23 Nov, user (comment on s2-what): how do we model grip, motor strength and delay? Answered in thread (no page change): sim side = geom mu logU 0.04-1.6 + patches; s = k_t x voltage, tau = clip(PD, +-s tau_max); action queue 0-60 ms legs (half wheels) = 0-120 substeps. Guesser side: NLL falls back to prior spread when no evidence (ln mu 1.06, ln s 0.175, delay 17 ms); history mostly gives a lower bound (no slip -> mu >= mu_used; no saturation -> s >= max|tau*|/tau_max); delay seen only when the action changes fast. Three options to compare offline, none decided: M1 belief on true value (current H1), M2 censored labels, M3 observable targets (grip margin, torque headroom). Limit: no force sensor or accelerometer, so mu_used must itself be inferred.
- 23 Nov, user (comment on s2-what): values could be tuned by intentional slipping; no answer yet on M1-M3, must test and settle. Logged as option M4 (active probes): push-pull grip probe at standstill mu = tau_slip/(r N), measurable up to 14/(0.086*56) = 2.9 unloaded, 1.55 at +20 kg (wheel limit 14 N m, dhav1w.xml / _actuator.py:38); same ramp gives s if the clip comes before slip; action step gives delay (first-frame response ~(20-d)/20). Costs: time, zero-falls risk (standstill/slow straight only), sand digging, grip patches change mid-run. M1-M4 open; settle by offline test with/without probe segments.
- 23 Nov, user (comment on s2-payload, E13 result): log correlation, covariance, divergence, "ioc" (read as ROC/AUC), recall, "discande" (read as distance) and all other metrics. Found: E13 saved only summary metrics (results/stage2/*_E13_400.json), no per-sample predictions, so these cannot be computed for E13 without a re-run (needs OK). Replied with the metric set for H1 evaluate.py (accuracy; mixing via error covariance/correlation, partial correlation, MI, bootstrap test; belief NLL/z/coverage/CRPS/KL; yes/no confusion, precision, recall, F1, ROC-AUC, PR-AUC, Brier, ECE; Mahalanobis/chi2, Wasserstein, train-test shift; settle time, detection delay); all by episode bootstrap and slices. collect.py/evaluate.py must save every prediction with episode id and world vector.
- 23 Nov, user (comment on s2-e13): find ways to model and predict payload, grip, motor strength, push, delay by theory or experiment. Replied with one method (physics formula -> Cramer-Rao bound -> one-factor sim sweep -> compare network/formula/bound) and per guess: payload sum F_z = (m0+dm) g cos(theta) via J^-T tau (PD law) with slope from -asin(g_x), sweep slope/grip one at a time to prove mixing; grip mu_lb = max|F_x|/F_z with tau_w = k_d(w*-w), sweep by event type; motor via DC curve tau_max = tau_sat(1-|w|/w_nl) (scripts/_actuator.py, wheel 14 N m / 45 rad/s): saturation and top wheel speed, R2 vs f_sat; push as residual change detection (CUSUM/LR), detection vs dv curve, weighted yes/no head, PR-AUC; delay by cross-correlation of da_sent and dq, sub-frame (20-d)/20, needs a_sent in frame + action steps. Found: s2-traps says 'saved E13 data' but only summaries are local; raw may be in Kaggle output (check needs OK). All a proposal.
- 23 Nov, user (comment on s2-plan): include a world model, or is it part of stages 3/4? Answered (O17, PIPELINE.md open idea): one model f(history, a, guesses) -> next frame, usable in S2 (H5 summary; prediction residual = surprise signal for push/grip-change detection), S3 (short imagine to lower v_max), S4 (W1 auxiliary, W3 planning), S5 (W2 look-ahead guard). Limits: compounding error e1 (L^k - 1)/(L - 1), 2 s = 100 steps; blind robot cannot predict unfelt terrain; 20 ms tick. Proposal only: build/test f once in S2 with H5, measure 1-step and k = 5/25/100 errors; those decide later use. O17 still open.
- 23 Nov, user (comment on s2-plan) DECISION: H1-H5 agreed. H2 (time filters on F1) and H5 (summary trained to predict the next frame) are parts of H1; H1 outputs mu and sigma (confidence) for every guess to the next stages (summary m to Stage 4). H3 (GRU in place of F3) and H4 (physics features) are tested with/without as separate switches: 4 runs H1, H1+H3, H1+H4, H1+H3+H4. Claude had wrongly kept H2-H5 as drafts. Pages updated (s2 overview, s2-plan, s2-h1 diagram, s2-h2..h5 status, s2-h1l, s2-net size note), published v27. Noted: H2/H5 predictions cannot be checked unless switched off once (user's call).
- 23 Nov, user (same thread): test H2 and H5 with off as well. Done: all four (H2, H3, H4, H5) are on/off switches on the H1 core. Run designs on s2-plan: full factorial 2^4 = 16 runs (effect = mean on - mean off, 8 runs per side, error bar /sqrt(8); shows pair interactions) or 5 one-off runs; choice open (user). Published v28.
- 23 Nov, user (comment on s2-c1): "too intuitive to start from C" - read as choosing option C (zeros + bias correction) for the averages; asked to correct if meant otherwise. Page s2-c1 marked chosen (v29) with code meaning: reset avg=0, n=0; push avg <- a avg + (1-a) x, n += 1; features F3 = avg/(1-a^n). C also changes push() and features(). Open: raw-frame fill for F1/F2 older than n (copies of frame 0, or zeros + a count input). sense.py not changed; reset() TODO(human) stays with the user. history_backfill_first_frame still set explicitly.
- 23 Nov, user (comment on s2-c2 "Why it can hurt"): model the command as a max-entropy distribution? Proposal added (v30): draw raw c independent of w (max entropy for fixed marginals, I(c;w) = 0), record raw c in frame cols 0-2, driver runs u = min(c, v_max(w)) (Stage 3 clamp); piecewise-uniform c ~ 0.5 U[6.4,8] + 0.5 U[-2,8] keeps P(u >= 0.8 v_max(w)) at 58/70/78 % for v_max 8/5/3. Found a leak in the w-speed proposal: p(c|w) makes I(c;w) > 0 (fast command -> easy world), absent at test; note added to w-speed. Finite-sample fingerprint still handled by 2-6 s changes, ~2,000 episodes, episode split, use_cmd flag. Open (user): command in/out; whether this replaces p(c|w).
- 23 Nov, user (comment on s2-h1m): not sure the architecture works; which layer solves what and how much; why only an ELU MLP; how confident? Answered + new page s2-h1v (page 17, v31, proposal): confidence table (history holds speed/height/slope: yes, R2 >= 0.97; layers vs raw: mostly tie 7/29/1; layer roles: unmeasured; MLP vs ridge from stage2a_report_E13_400.json L50_nocmd: MLP +0.23 payload, +0.17 vy, +0.09 grip, ridge better on contact -0.02..-0.06 and calf torque -0.03..-0.11; Gaussian head doubtful for censored grip/strength). Layer tests: ablation (7 subsets), permutation importance, memory profile |d mu_k / d x_age| vs T*. ELU = inherited rsl_rl default, untested; rivals ridge, GBT, MLP act x width x depth, MDN head, H2/H3. Win rule, offline.
- 23 Nov, user (comment on s2-c3): or find some exponential decay factor? Proposal added (v32): A theory T*_k = (sigma_k^2 dt / 4 r_k^2)^(1/3) from measured noise and drift; B bank of 7 fades T_i = 0.1*2^i s (0.1-6.4), learned weights, read-out T_eff,k = sum w_i T_i / sum w_i (420 F3 inputs, 1,500 total; neighbour corr 2 sqrt2/3 = 0.94); C learned a = sigmoid(theta) per channel with forward sensitivity g_t = (s_{t-1} - x_t) + a g_{t-1}. A vs B cross-check; fixed pairs kept as baseline; only H3 GRU adapts T online. Open.
- 23 Nov, user (s2-c3 thread) DECISION: does not pick A/B/C by hand; the training-pipeline experiments decide. Page v33: 7 fits on the H1 core (4 fixed pairs + A theory T* + B bank + C learned a), full metric set, unseen episodes, win rule. Proposal (user's call): run the 7 first, then the winner goes into the 16 switch runs (else 112).
- 23 Nov, user (comment on s2-h1v): agrees with the three layer tests (ablation, permutation, memory profile) for now; why MLP and not cross-attention or something else? Page v34: tests marked agreed; new section 4 cross-attention (one learned query per guess over 50 frame tokens or 20 layered tokens; alpha_k(age) = learned, input-dependent memory profile; ~89 k weights vs MLP 345 k; 0.58 M MACs on 50 tokens, 0.28 M on 20, MLP 0.35 M). Catches: one attention layer is a weighted average of linear projections (needs MLP/H2/H4 for derivatives and products); data-hungry, no evidence at our data size. Also noted state-space models (S4/Mamba-style) as learned exponential banks. Rival list still a proposal.
- 23 Nov, user: "code the stage 2 fully, save it in the branch, I review"; then "log everything and draw graphs", "graphs for all". Written in design/pipeline/ (about 3,000 lines): sense.py (option C, fade bank, use_cmd, H4 physics channels, batch == streaming; raw_fill() left as the one TODO(human)), worlds.py (all list 1-4/4 parameters with law and sim status, Bekker soil, feasibility checks, Sobol + rejection, independent / conditional commands), targets.py (truth registry, readers, M1/M2/M3 labels), collect.py (E13-style wrapper on the organisers' rollout: terrain body with tilt, spheres, obstacles, stairs, drop deck; model/runtime changes; sensors, delays, drops; sent action in the frame; probes; all truths), dataset.py, guesser.py (H1 core + H2 filters + H5 summary/decoder, MDN, attention, GRU and learned-fade sequence models), rivals.py (ridge, numpy logistic, trees need scikit-learn), metrics.py (full metric set), evaluate.py (report, slices, mixing, permutation, memory, win rule), fades.py (method A), train.py (logs per epoch, checkpoint with scalers, report, graphs), experiments.py (47 factorial / 36 one-off runs; compare; study), plots.py (graphs for worlds, data, runs, comparisons, studies). Checks: tests/run_tests.py 12/12 pass with stand-in fills; sample graphs (made-up data) in experiments/s2_code_check_2026-11-23/. Nothing run in simulation, nothing trained, nothing committed. Found: 20 % rejection (grip vs slope), nominal-share spikes, stickiness up to ~15 N, attention 14 k weights.
- 23 Nov, user (comment on s2-code): is scikit-learn allowed? Answered in thread: as an offline training/analysis tool nothing in the organiser guidance we hold (14 Nov) restricts libraries; Kaggle has it; adding to pyproject (uv add) needs the user's OK, not done. Not allowed inside the submission: one TorchScript policy (xfarm INSTR.md:185) and D19 one learned network, so trees are only a measuring stick for MLP under-fit. Option: drop the trees rival (46 runs need only numpy/scipy/torch). User decides.
- 23 Nov, user (comment on s2-code): "meaning?" of the raw_fill line. Answered in thread with a worked example (at tick 3, F1 = 6 fill slots + f0..f3; all real by tick 10 for F1, tick 49 for F2; only the first 1 s of each episode; same rule in training and on the robot; options copies vs zeros + count). Page line reworded, published v36.
- 23 Nov, user (comment on s2-code): what are we doing now, and the differences (command mode, hold)? Answered: collect.py defaults --cmd-mode independent, --hold uniform are typed defaults, not decisions. Independent: c drawn without w, frame holds c, driver follows min(c, v_max(w)), I(c;w)=0 (corr +0.009), coverage 58/70/78 %. Conditional: c inside v_max(w), c = u, coverage 58 % everywhere but fast command implies easy world (leak). Hold uniform 2-6 s vs exponential mean 4 s (P<1 s 22 %, P>8 s 14 %). User decides.
- 23 Nov, user (comment on s2-code): why is v_max(w) a placeholder? Answered: v_max(w) is Stage 3's job, not designed yet; S2 needs a value for the driver clamp and conditional mode, so worlds.py uses 8 m/s x min(1, V/kt). It ignores grip, slope, payload, drag, sinkage, air, bumps/steps, delay: more slips/falls in hard worlds (flagged, dropped after fall), frame command unchanged in independent mode. Noted: actuator fallback pins wheel no-load 45 rad/s (3.9 m/s rim, _actuator.py:38) while policies reach 7-8 m/s, to settle in Stage 3. User decides keep stand-in or rough bound now.
- 23 Nov, user (comment on s2-code): add Perlin, waves, battery sag; why not built? Built: smooth ground as shallow large-sphere caps (organisers warn against heightfields; R = (L^2/4 + h^2)/2h; smooth_len_m 1-4 m ASSUMED; status approx), waves as capsule crests (wave_count 0-4, wave_len_m 1-6 m ASSUMED), battery sag per tick (I = motoring power / (48 V x 0.9), sag = 1 - I R / V; stall and no-load x sag; truths bus_sag, battery_r). Found: Aux-PPO draws R_int but never applies it (train/env.py:237). Not built before = deferred, no blocker (said so). Open for user: real battery voltage/efficiency, wavelengths. Checks 13/13. Published v37.
- 23 Nov, user (comment): add scikit-learn to the library. Done: uv add scikit-learn==1.8.0 (pyproject +1 line; uv.lock + scikit-learn, joblib 1.6.0, threadpoolctl 3.8.0; nothing else changed). Trees rival smoke-checked on 3,000 made-up rows (fit/predict shapes). Not committed. Page v38.
- 23 Nov, user (comment on s2-code raw_fill): random numbers first, then learned numbers, or random only? Answered: random N(m, s) fill needs the count input; adds first-second spread on the robot; learned per-slot fill (like a learned GRU start state) is about equivalent to zeros + per-slot mask; "random then learned" a fine order, test decides. Second reading (carry the previous episode): FOUND the organisers' evaluator never resets the policy between rollouts (no reset() in eval_policy_dhav1w.py), so a stateful policy carries old frames into a new world; the policy must detect a new episode itself (cue: evaluator backfills its history with identical copies at reset, eval_policy_dhav1w.py:179). Added "first_second" slice to evaluate.py; proposed 4-fill offline comparison (copies / zeros+count / random+count / learned+mask). User decides.
- 23 Nov, user (comment on s2-code) DECISION: commands independent of the world, hold exponential (mean 4 s). Set as defaults in collect.py and worlds.command_schedule; ledger D22; s2-code and w-speed pages updated. Checks 13/13.
- 23 Nov, user (comment on s2-code): keep the v_max(w) stand-in for now, see later. Kept; wheel no-load speed question carried forward. (Claude's thread reply for D22 was declined by the user and not posted.)
- 23 Nov, user (comment on s2-code raw_fill): what about masking? Answered: 18 mask inputs m_age = 1[age < n] with zero fill; MLP input [x*m, m] (+4,608 weights), stronger than the count; attention: fake-token logits -inf (exact zero influence); random masking in training as augmentation against frame drops; needs n, so needs episode-start detection. Proposed as a 5th fill option (use_mask flag); not built, user decides.
- 23 Nov, user (comment): "yes add them" (start fills + masking). Built: sense.py use_mask (18 inputs 1[age < n]), fill_copies / fill_zeros / fill_random (training stats, seeded by episode), episode_started() (all policy-history frames identical = evaluator reset); dataset.py fill option + fill_stats; guesser.py learned_fill (+1,080 weights) and attention -inf masking (alpha = 0 checked); experiments.py "fill" study (5 runs: copies, zeros+count, random+count, zeros+mask, learned+mask) judged on the new first_second slice; plan 52 / 41 runs. Checks 14/14. raw_fill() stays the user's deployment pick. Published v40.
- 23 Nov, user (chat): why must I write raw_fill; why not random Gaussian with masking? DECISION D23: raw_fill = random Gaussian at training-frame scale + mask. Implemented (sense.set_fill_stats, raw_fill; dataset defaults fill "random", use_mask True; H1 base in experiments; fill stats saved in checkpoint). No TODO(human) left. Checks 14/14. Earlier: user asked why Claude is slow (each comment ran read/edit/14 checks/republish/reply/log); offered batching.
- 23 Nov, user (chat): is random Gaussian + mask a good idea? Answered: sound because the mask tells the network which slots are fake; random acts as augmentation; caveat first-second variation on the robot (fix: one fixed random fill saved in the checkpoint); zeros + mask is the simpler equivalent; the fill study checks it.
- 23 Nov, user: driver list from the latest dark. Fetched energy-dust/dark (read only): origin/main f1597e3 (22 Nov) submission = one TorchScript with fast, lateral and stair networks + hand-written switch, stateful with reset(), forward up to 7.5 m/s, vy and wz +-0.5. Also hybrid_gait/policies/fast (vx -0.5..7.0, +-0.5), stair (vx +-0.67, vy +-0.3, wz +-0.8), lateral (vx -1..2.5, vy +-1, wz +-1.5), candidates F3v7, F3v9*, F3v11*, aux_ppo checkpoints. collect.py now clamps the driver's command to that driver's twist_command range (the frame keeps the raw command) and calls reset() on stateful drivers at each episode. Driver choice: user.
- 23 Nov, user: runs on own PARAM Rudra (alias param, tmux session "param"), not param_iuac. Seen (read only): cpu 5 idle nodes, gpu 5 nodes mix. Nothing submitted.
- 23 Nov, user (chat): zeros + mask is sound; use it for testing, and if better we use it. Fill study now 6 runs with an explicit random+mask (D23 default) next to zeros+mask (and copies, zeros+count, random+count, learned+mask); winner on the first_second slice replaces D23 if better. Plan 53 / 42 runs.
- 23 Nov, user (chat): GPUs or hm needed now? (if GPUs, use param_iuac). Answered: collection is MuJoCo on CPU, one core per worker, ~1 GB of data for 2,000 x 12 s episodes -> param (Rudra) cpu partition, no GPU, no hm. Training: feature path ~1.5 GB (1.8 GB with the 7-fade bank) fits normal RAM; MLP runs work on CPU, GPU speeds them up, and the GRU / learned-fade sequence runs (600-step loops) really want a GPU -> param_iuac per user. hm not needed anywhere.
- 23 Nov, user: drivers? previous policy, energy-dust/part_train, or the submission as is (like a gate)? Checked part_train (private, 7c07beb, 22 Nov, read only): hybrid CPG-RL C_field_s0 in submission/ (TorchScript 360 -> 16, stateful, vx -0.5..8.0, vy/wz +-0.5; trained at sim_dt 5 ms x 4; 100 m dash 17.8 s, farm_real 23/24 zero-fall, dark suite 101/101); candidates C_full_s2 (stairs + drops, 0 stair falls), A3_s1. Answered: yes the dark submission (f1597e3) can drive as is: its switch is inside final.pt, and D19 limits our submitted policy, not data drivers. Trade-off: one driver = one motion style the guesser may learn; Stage 4's policy will move differently, so 2-3 different drivers generalise better. vy/wz +-0.5 on both submissions; only the lateral net covers wider. FYI: part_train's summary names jobs "pulsar_*" (no-pulsar rule for energy-dust repos). User decides.
- 23 Nov, user: check all git orgs (and everywhere) for drivers; train on a series of different-range policies for robustness. Surveyed (read only): orgs atoms-matter (unrelated) and energy-dust (34 repos, 20 with policies) + laptop copies; ranges from each deploy.yaml. Inventory and families recorded in stages/02-feel-the-world.md. Added plots.data per-driver chart (fall share, top speed) for a qualification smoke run. Checks 14/14. Driver choice: user.
- 23 Nov, user: "Yes, these 8" (driver shortlist). Written: design/pipeline/drivers.json (8 drivers pinned to full commits: dark f1597e3 submission + hybrid_gait stair, part_train C_full_s2, thou-shall-not-fall, our submission_2026-11-08, Aux-PPO v2_hard_speed, thou_shall_move_laterally auto8_it1200, deepak_HIM-PPO), param/fetch.sh (login node: design branch + pinned drivers, token in a header only, like cluster/setup.sh), param/smoke.sbatch (cpu partition, 48 CPUs, 24 episodes = 3 per driver, job s2_smoke). worlds.draw now assigns drivers round robin (equal episodes per driver). Checks 14/14. Nothing pushed or run: needs OK for commit + push of design/redesign (repo Jayinaksha/pulsar is PRIVATE), fetch on param, sbatch.
- 23 Nov, user: "Yes, commit + push". Committed 8d3ab85 on design/redesign (55 files: design/pipeline, records, explainer, code-check figures, pyproject/uv.lock; no attribution; secret scan clean; sai_stage2_audit, cloud_2a and older untracked reports left out) and pushed to the private Jayinaksha/pulsar (fast-forward 7d9794e..8d3ab85). Next (needs user): read -s GH_TOKEN in the param tmux, then fetch.sh, then sbatch smoke.
- 23 Nov: on param, token set by the user (read -s); design branch cloned to /scratch/.../pulsar_cluster/src/pulsar_design at 8d3ab85, no token in git config. fetch.sh then hung at GitHub password prompts: bug, the partial-clone checkout downloads blobs without the token header. Fixed locally (checkout via the header; GIT_TERMINAL_PROMPT=0 so git fails instead of prompting); not yet pushed or rerun. Told the user not to type a password.
- 23 Nov: param (user ran fetch.sh): branch 9bdd052, all 8 drivers fetched at pinned commits, no prompts; no saved credentials found on param. Login-node check: env ok (torch 2.13.0+cu126, mujoco 3.10.0, sklearn 1.8.0); all 8 drivers LOAD OK in the organisers' evaluator (jit; obs 60x6 / 60x10 / 60x25; reset() on dark_submission, parttrain_C_full_s2, shall_not_fall). Smoke job 119320 (s2_smoke, 24 episodes, cpu, racn028) submitted with the user's OK.
- 23 Nov: smoke 119320 failed at start: AttributeError eglQueryString; smoke.sbatch had MUJOCO_GL=egl, but PARAM CPU nodes have no EGL (known: memory param-eval-cluster, cluster/eval.sbatch uses glfw). Fixed (MUJOCO_GL=glfw XFARM_GL=glfw), commit 4532021 pushed, pulled on param, resubmitted as 119321.
- 23 Nov: smoke 119321 COMPLETED (5:57, racn028): 24/24 episodes, 14,169 steps, no NaN in frames or truths, 7 figures. Falls 16/24 (67 %), many in the first 2 s; per driver falls: lateral_auto8 0/3, dark_stair 1/3, parttrain 2/3, shall_not_fall 2/3, submission_2026_11_08 2/3, dark_submission 3/3, auxppo 3/3, deepak 3/3. EP 8 (dark_submission, soil + 0.?? m drop deck) blew up: vx max 4,423 m/s at 0.1 s. Saturation flag on 0.8-1.0 of the time in many episodes. Not ready for the full collect: early falls and the blow-up need a diagnosis first (user decides how).
- 23 Nov, user: falls are not the point, train the network. Agreed: guesser trains on pre-fall frames (already cut); added a physics blow-up cut (|v| > 20 m/s or non-finite) in dataset.py; full-collect array job param/full.sbatch (4 x 500 episodes, seeds 1000-1003). Commit d0d31d7 pushed; on param (token re-exported by user) submitted 119323_[0-3] on racn028/098/117/009. User asked what trains on param_iuac: the 53-run plan (fade study 7 first, then 46). Raised: data lives on param (Rudra); param_iuac is another cluster; ~1 GB must move (both logins need the user's captcha); option A train on param's own GPUs, option B move data to param_iuac. User decides.
- 23 Nov: full collect 119323: tasks 0-2 FAILED after 2 min (ValueError ParseXML empty scene_s2_w029.xml): all array tasks wrote scenes with the same names into the shared stack xmls folder on /scratch. Task 3 kept running (valid). Fix: scene name carries job id, task id and worker id; tasks 0-2 resubmitted.
- 23 Nov: collect results: 119323_3 and 119327_1 COMPLETED (500 episodes each, 164 MB each); 119327_0 and 119327_2 FAILED at 17 / 11 min with mujoco.FatalError mj_stackAlloc out of memory (many terrain contacts); they left 23 and 1 worker files (about 250 episodes, valid). Fix: MuJoCo arena 512 MB per model (spec.memory), a failing episode is dropped and the worker continues; SEED_BASE in full.sbatch. Resubmitting 2 x 400 episodes with seeds 2000-2001.
- 23 Nov: 119330_0/1 COMPLETED (20 min each, 400 episodes each, 0 dropped). Collect total about 2,050 episodes in 6 folders on param: s2_full_119323/part3 (500), s2_full_119327/part0 (about 240, partial) part1 (500) part2 (about 10, partial), s2_full_119330/part0 (400) part1 (400); about 670 MB. Waiting for the user on param_iuac.
- 23 Nov: data moved param -> laptop (~/InterIIT26/data_s2, outside git; user opened the ssh control connection) -> param_iuac (key) with overlapping upload; on param_iuac runs/pulsar_s2_data: 216 worker files, 667 MB, md5 of all files identical to the laptop copy (a6a9b043...). param GPUs all busy (est. start 24 Nov 05:12), so training goes to param_iuac (user).
- 23 Nov: training set up on param_iuac (key copy of 7345b7c pipeline + env files only; pypi blocked there, so scikit-learn/joblib/threadpoolctl wheels sent from the laptop, hashes = uv.lock). Fade jobs 810750 and 810755 (4 nodes, array) cancelled by the user: 810750 loaded only 500 episodes because sbatch --export splits DATA at commas; 810755 loaded all 2,046 episodes (1,242,593 steps; train 1309 / val 327 / test 410) but booked 4 nodes for 7 small runs.
- 23 Nov: user: no underused GPU nodes, optimise for cost and time. Changes: train.sbatch = ONE full node (2x A100 80 GB, 48 CPUs, 187 GB RAM), all plan runs at once, round robin over the 2 GPUs, start gate (each run waits for >= 25 GB free RAM, 20 s apart), node_usage log every minute; DATA exported in the shell. plan_round1 = 7 fade configs x 3 seeds + learning curve 25 % / 50 % x 3 seeds = 27 runs (curve on fades 1.0/3.0, nested train subsets, same val/test). train.py: loss summed on the GPU (no per-batch sync); sequence runs padded once and kept on the GPU (same batches); COMMIT stamp read when there is no .git. Estimates: X 1.5-1.9 GB per run, 5-8 GB RAM per run, < 2 GB VRAM per run.
- 23 Nov: round 1 (810774, one node, MPS on, 27 runs) trained fast (~0.5 s/epoch, ~35 s features) but every run kept its epoch-0 weights: val NLL 667 vs train 0.81. Diagnosis on run 000: use_FL_wheel / use_FR_wheel / use_FL_calf / use_RL_calf labels up to 2.8e6 (collect.py:444 use = |tau| / max(lim(qdot), 1e-6); lim -> 0 near no-load speed, lim taken one step after tau). Inputs fine (max |scaled x| 57). User chose A + B: in dataset.labels use > 5 -> NaN (B; tau and lim are not stored, so B is done on use itself), then clip at 2 (A). train.py guard logs per-joint counts and warns on any amount label beyond 50 train sd. Rerun as plan_round1b (fresh folder: logs append). CPU nodes on iuac never free: all checks now run inside GPU jobs.
- 23 Nov: round 1b (810784): label fix works (val NLL now 1.81-1.88, was 1e4-1e7; use_FL_calf NaN 0.035 %, clipped 0.020 %). Best val at epoch 2-5, train ~1.1 vs val ~1.85 (large gap). Fade configs within ~0.06 of each other, about the seed spread. Curve 25 %: best val 2.24-2.29 vs ~1.85 at 100 %. 19 runs crashed in the report: metrics.lag nanargmax on all-NaN (NaN use_* labels pass the std test). Fixed (drop non-finite rows, skip all-NaN); rerun as plan_round1c. Guard: one test episode has vx 4.6e6 / slip 7e9 in raw truth (features drop |v| > 20 rows, so not in scores; to confirm).
- 23 Nov: user paused PARAM work for a full review of the pipeline (worlds -> sampling -> spawn -> collect -> Stage 2 training). Published "Stage 2 as built" (design/reports/stage2_as_built.html, https://claude.ai/artifact/71sLtyPovLcku5RbDF6xXW): 8 short pages + issues I1-I9, no fixes chosen. Fall count on all 2,046 episodes (numpy on the laptop copy, no simulation): 66.7 % end early (5.7 % blow-up first), median 2.9 s (quartiles 1.5/2.9/5.4 s); 54.3 % of steps before the first bad step. 90 % of flags are tilt > 1 rad (then ~132 deg), 10 % height < 0.12 m at ~8 deg tilt (likely false). Per driver 50.6 % (lateral_auto8) to 82.5 % (shall_not_fall). Falls rise with stacked hard settings (20 rough flags; median 8 per world): 3-4 -> 37 %, 5-6 -> 56 %, 7-8 -> 66 %, >= 9 -> 74 %. Every slice of every parameter 59-82 %; commanded vx at the fall has the same spread as over all steps. Open: why easy worlds still fall 37 % (wrapper vs worlds) - settle with a nominal-world run per driver, with and without the wrapper.
- 23 Nov: user: drop PARAM for now; Kaggle for small/short tests; first goal = collect as much data as possible through a proper pipeline. Proposed: collect on Kaggle TPU v3-8 sessions for their CPU host (expected ~96 cores, to verify with nproc), train on T4. Written (not pushed): design/pipeline/kaggle_collect/run.py + kernel-metadata.json (private, TPU, internet on; clones PULSAR_REPO design/redesign, the user's STACK_REPO and the 8 drivers at run time from Kaggle Secrets; nothing private in the kernel). Modes: falltest (nominal world, no soil/errors/deck, one command per episode; wrapper arm vs raw arm = driver straight on the rollout; both measured as tilt > 1 rad at the end; prints cores and episodes/min) and collect (chunks of 4 x cores episodes, each saved when done, seed + k per chunk). collect.py: --soil-share/--errors-share/--drop-share, --fixed-cmd, --raw.
- 23 Nov: command draw question (user: why not uniform; is the current one missing something?). Current vx = 1/2 U[6.4,8] + 1/2 U[-2,8] (not Gaussian); vy, wz uniform; hold Exp(4 s). Added cmd modes "uniform" (A: every component uniform on the box) and "driver" (B: uniform on the driver's trained range inside the box); "independent" unchanged (checked bit-identical). Shares of vx in 6.4-8: 56 % / 18 % / 0 % (4 m/s driver). Fall test now runs 3 modes x 2 arms (wrapper, raw) on the same 80 nominal worlds. Turn check on the 2,046 episodes: after the driver clip no asked |vx*wz| exceeds 7.8 m/s^2; falls 77 % below 2 vs 62-64 % at 2-7.8 (early falls bias this) -> infeasible turns do not explain the falls. What the current mix misses: frame cmd = c_raw but the driver acts on the clipped u (e.g. 7.5 -> 4 m/s), a cmd-vs-speed gap caused by the driver, not the world; 29 % of raw commands ask |vx*wz| > 0.8 g (A 13 %, B 0 %). B removes the gap by construction. Choice open until the fall test.
- 23 Nov: data target. Learning curve from round 1c (3 seeds each): 327 train eps 2.263, 654 -> 2.028, 1309 -> 1.856 (fades 1.0/3.0). Fit L = Linf + a N^-alpha: gain ratio 0.732 -> alpha 0.45, Linf ~1.39; predicted val 1.73 / 1.64 / 1.57 / 1.52 / 1.49 at 4.1k / 8.2k / 16.4k / 33k / 66k total episodes; doubling gain falls below seed noise (~0.03) near 66k-131k. Caps: training RAM ~29 GB on a Kaggle GPU session -> ~40-50k episodes in float32 (4.9 kB/sample, ~80 samples/episode now); 0.33 MB/episode on disk; ~0.5 episodes/core/min -> ~125/h per 4-core session. Kaggle TPU host size unverified (sources say 4 cores / 16 GB, 9 h sessions, ~20 h/week); plan on 4-core sessions in parallel. Proposed: first 16k episodes after the fall fix, re-fit, then ~33k; upper cap 66k. Also: fades_C_learned best val 1.71-1.75 vs ~1.85 for all others (seq path scores every step, not comparable yet; needs the per-guess win rule).
- 23 Nov: user: 4 Kaggle CPU sessions + 4 Rudra CPU nodes, target 16k episodes. Split by throughput so all finish together (~2.5 h): Rudra 48 cores ~25 eps/min/node (measured) -> 14,800 (array 0-15%4, EPISODES=925, SEED_BASE=50000, CMD_MODE=<chosen>); Kaggle 4 cores ~2 eps/min/session (0.5 eps/core/min, estimate) -> 1,200 (4 private kernels pulsar-s2-collect-s0..s3, 300 each, seeds 7000 + 1000 s + k). Added CMD_MODE to full.sbatch and kaggle_collect/make_sessions.py (writes the 4 kernel folders; tested in scratch). Order: Rudra fall test (afe6a20) -> choose command mode -> commit full.sbatch -> launch both.
- 23 Nov: Rudra fall test 119526 submitted by the user (afe6a20; 3 cmd modes x wrapper/raw x 80 nominal episodes, seed 7000), pending on Resources. Kaggle kernel CLUSTER_USER/pulsar-s2-collect pushed by Claude on the user's OK (version 1; checked private, CPU, internet on); falltest at 40 episodes per arm. CLI auto-run stopped at "GH_TOKEN is not attached" as expected; the user attaches Secrets and runs it from the editor. User rule (23 Nov): PARAM and iuac only through the user's tmux until told otherwise.
- 23 Nov: pushed 3 private one-mode fall-test kernels (pulsar-s2-falltest-independent/-uniform/-driver, 80 episodes per arm, seed 7000; checked private) on the user's OK; Rudra 119526 estimated start 23:46 (0 free CPU nodes). User started pulsar-s2-collect (falltest, 40 per arm, all modes).
- 23 Nov: compared Parth's part_train C_field_s0 (7c07bebcd, 22 Nov) with dark submission f1597e3 (22 Nov), read-only from GitHub. Parth: deploy lin_vel_x up to 8.0, cmd_cap 8.0, vx_max 8.0; own organiser-suite sprint (flat, 1 run per command): vx_mean 4.59/4.99/5.28/5.49/5.48 at cmd 4/5/6/7/8 (run mean incl. acceleration; README: 5.491 m/s steady), 101/101 dark-suite rollouts 0 falls, farm_real 264/267 survival (3 falls), farm_base 100 m dash 17.79 s (5.62 m/s avg), +10 kg dash 31.87 s; one 381,840-param actor + CPG. Dark: lin_vel_x up to 7.5, fast net caps at 6.8 (+0.8 lunge); peak 7.46 m/s mean at cmd 7.5, driven 100 m 15.95 s median (6.27 m/s avg), 0 falls on organiser battery (40), 78 pushes, 200 field runs; 3 nets + switch; leaderboard 21 Nov (previous file 62d9c6a) 7.28 m/s, 8th. Harnesses differ; same organiser physics only for the eval_hs parts.
- 23 Nov: added hybrid_gait/superspeed (cade18f82, 23 Nov, AjjuOP) to the comparison (read-only, its own README and model card). Four nets + switching (fast F3v13 = dark f1597e3's fast net, same 15.84-16.18 s; sprint gallop t27 trained 5 stages imitation then RL; lateral; stair); deploy forward -0.5..11 m/s. Driven 100 m 13.50-13.60 s, peak 9.09, sustained 8.24-8.32 m/s, 0/6 falls; organisers' battery 47 commands up to 11 m/s, 0 falls, battery top 7.45 m/s; 78 pushes, 30 switches, 43+9 switch/brake probes, 40+40 field runs: 0 falls. Sprint only when cmd > 7.5, speed > ~5 m/s, flat/calm, no payload (payload top 5.5-5.7). Known: 12-22 deg roll at hand-over, 10-45 deg heading turn on stops, 7.4 m stop from sprint, > 80 % torque most of the dash, 10 cm steps at >= 7.5 m/s fall, stairs not re-tested.
- 23 Nov: team chat on hybrid_gait/superspeed (shared by the user; data only). Ajitesh (author): hip saturation not an issue, by calculation 9.5+ m/s within torque limits (unverified; model card says >= 1 joint > 80 % torque most of the dash); real sim2real gaps: actuator delay, sideways hip sway -> slip; upright stance raises front/rear leg collision risk (trade-off); organisers advised no sway; gallop "erratic not unstable", only an option; sprint only on flat, no payload; 8.2 m/s sustained flat; trained imitation then RL. Sai: motion erratic even at 6-7 m/s, joint-limit feasibility of wide hip sway, focus on real2sim, erratic policies are not deployed. Parth: per-action time on Raspberry Pi 4 must be < 20 ms (superspeed runs 4 nets per step; not measured). For our redesign (open, user decides): delays on in every world (now off in 50 % via errors_on); hip-abduction / slip as a Stage 2 guess; a 20 ms Pi-4-class latency budget for guesser + policy; speed > 7.5 m/s only if it passes the smoothness gate.
- 23 Nov: read Ajitesh's sprint pipeline (hybrid_gait/superspeed/policies/sprint/README.md) and Parth's (part_train summary.md, arms_round_c/C_field.json); READMEs and configs only, code not read. Ajitesh: mjlab + rsl_rl PPO, 4096 envs, dt 1 ms, impratio 100, narrow evaluator-matched friction DR, no_delay, MLP 512-256-128 actor/critic, 5 warm-started stages (actor+critic transfer, 40-update critic warm-up); stage 1 imitation of a MuJoCo-verified Fourier gallop with observable (q, dq) nearest-bin phase (clock phase failed), annealed 300->650 iters; physics audit of the 7.5 m/s plateau (wheel tau = 14 (1 - w/45), passive 0.0339 w + 0.2, roll ceiling 3.44 m/s, speed = wheel TD speed + axle retraction); rewards on true CoM speed (convex), wheel pre-spin, touchdown slip, stance retraction, ipsilateral clearance + FK self-collision termination (mjlab conaffinity=0 hides self-collisions), low-z floor, hip-splay guard; full-DR version lost 1.24 m/s -> specialist + router; router's blind estimates: speed from leg kinematics, payload from knee torque at standstill (6.8 / 8.7 / 10-10.8 N m at 0 / 5 / 10 kg), roughness from pitch-rate RMS. Parth: CPG + PPO, warm start, ablation arms x 3 seeds with separate suite evals and [code]/[measured]/[assumed] tags; lexicographic rank key (falls first); launch fix (CPG v_ref capped at wheel speed + 1.2; launch penalties faded when the gait engages: dash 32 -> 17.4 s); terrain mix with stairs + drops beat no-stairs (top 5.34 vs 4.80 m/s); latency p50 0.556 ms on 1 thread.
- 23 Nov: user: take the best of Ajitesh's pipeline into ours and use superspeed as a data driver. Done (not committed): drivers.json + driver 9 superspeed (energy-dust/hybrid_gait cade18f82f21, superspeed/submission; same deploy contract as dark). New truths vx_com, vy_com (whole-robot CoM velocity from mj_subtreeVel, on the level heading) added to targets.py and NEW_CANDIDATES (guess list now 53; choice to confirm); dataset.load maps truth columns by name (older data: new columns NaN); train.resolve drops guesses with no training label (logged). baselines.py: Ajitesh's blind estimators on our 2,046 episodes, test split: vx from leg kinematics raw R2 -0.18 (bias +0.91 m/s; r 0.65), with a train-fitted line R2 0.41 (vx = 0.79 est - 0.43); dark drivers on flat, clean frames: r 0.89, R2 0.44 (n 150); payload from standing knee torque R2 0.008 (standing in 43 % of test samples). -> the guesser must clearly beat vx R2 0.41. Stage 3/4/5 and build items from superspeed and part_train written to stages/carry-forward.md. Results: design/experiments/s2_baselines_2026-11-23.json.
- 23 Nov: DECIDED by the user: difficulty budget K = 16 (k ~ U{0..16} hard settings per world from the pool of all drawn parameters except the delays, plus the 3 switches soil/errors/deck, a picked switch is on; rest nominal; k saved as k_hard), curriculum later; delays always on (cmd/obs delay and jitter drawn from full range, outside the budget, no longer switched off by errors_on); drivers stay blind; stairs kept; per-guess normalised early stop; command mode after the fall test (B if it agrees). Code: worlds.draw(budget, delays_always), n_hard(), k_hard column; collect --budget --delays-always (timing_on); full.sbatch BUDGET=16 DELAYS_ALWAYS=1 defaults; Kaggle JOB budget/delays_always. Draw check (no sim): hard settings per world 48.5 -> 7.9 (0..16), rejection 20.6 % -> 0.5 %, delays on 100 % (means 30/20/20 ms), |slope| > 10 deg 42 % -> 6 %, each switch ~12 %. Old draw unchanged with budget 0.
- 23 Nov: mech_cpu (CLUSTER_USER@garuda, PBS, 4 nodes x 128 threads) test 5374: compute nodes have no internet (uv install failed); uv.lock needs glibc 2.28 for torch 2.13, mujoco 3.10, scipy 1.18, scikit-learn 1.8, the cluster has 2.17 -> stack cannot run as is; an older MuJoCo would change the physics. Options: A container (Apptainer/Singularity, ask the owner/admin), B old packages (no physics parity), C skip and use Rudra + Kaggle. Proposed C now + ask for A. Also: fetch_drivers_tar.sh exits after the first tarball (tar | head -1 under pipefail), unfixed. Nothing deleted; nothing run on the login node.
- 23 Nov: Kaggle fall tests (afe6a20, plain nominal world, one command per episode, seed 7000), wrapper arm falls (tilt > 1 rad at the end): independent 6/80 + 5/40 = 11/120 (9 %), uniform 7/80 + 3/40 = 10/120 (8 %), driver range 1/40 (2.5 %); vs 67 % on the full old worlds. Kaggle 4-core speed on the plain world 8.3-9.8 episodes/min (estimate was 2). Raw arm: 0 episodes, bug: ev.rollout called without idx (TypeError on every episode); fixed, plus JOB["arms"] to rerun the raw arm only. pulsar-s2-falltest-driver (v2) had no output.
- 23 Nov: pushed 8b8cf05 (raw-arm fix). Re-pushed the 3 per-mode fall-test kernels (private, checked) with BOTH arms, 81 episodes per arm, because the branch now has 9 drivers (a raw-only rerun would not pair with the 8-driver wrapper runs). garuda: kernel 3.10, user.max_user_namespaces = 0 -> no unprivileged containers; newuidmap present, amit has a subuid range. Needs the admin: install Apptainer, or set user.max_user_namespaces > 0. Without it: a portable-glibc loader trick is possible but fragile (only if the admin says no).
- 23 Nov: user: try udocker on garuda (Podman ruled out: rootless needs user namespaces, max_user_namespaces = 0; not installed). Written (not pushed): mech/udocker_setup.sh (login, downloads only: udocker 1.3.17, image python:3.12-slim-bookworm (glibc 2.36), wheels via pip download inside the container), mech/udocker_smoke.pbs (PBS, offline: venv from the wheels, import check, 9-episode smoke with budget 16 + delays, timed), mech/requirements_collect.txt (numpy 2.4.6, scipy 1.18.0, mujoco 3.10.0, pyyaml 6.0.3, matplotlib 3.11.0, imageio 2.37.3, torch 2.13.0 CPU build) + constraints_collect.txt (126 uv.lock pins). Fixed fetch_drivers_tar.sh (sed -n 1p instead of head -1 under pipefail).
- 23 Nov: organisers' measured leg actuator curve (shared by the user; saved design/sources/organiser_leg_torque_speed_2026-11-23.{png,md}): hip/thigh tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), 0 <= w <= 24.3 rad/s (corner 9.94, zero 24.33); knee x2 torque, /2 speed; braking side unknown (mirror for now); wheel curve to come; organisers will use it in the model. vs the sim's linear droop (sat 40, v_nl 19.03; knee 80, 9.516): equal at stall (-3 %), 2x at 10 rad/s, real still 16.8 N m at 19 rad/s where the sim gives 0. Open: switch collect.py's limit function to the measured curve before the 16k (affects use_* labels, falls, Stage 3 limits).
- 23 Nov: DECIDED by the user: collect with the organisers' measured leg curve. collect.py --actuator measured|sim (CLI default sim = old data reproducible; Rudra full.sbatch ACTUATOR=measured, Kaggle JOB actuator measured, garuda smoke measured): per episode the actuator instance's limits() is replaced (install_measured_legs) - hip/thigh min(38.71, quadratic) to 24.33 rad/s, knee x2 torque / 2 speed; torque scaled by kt, speed by V*sag/kt (ASSUMED: plateau = current limit, droop = back-EMF); braking quadrants keep the plateau (no data); wheels keep the sim's model (curve pending); removed again after each episode and on errors. Checked on a stand-in actuator (no sim): 38.58 N m at 10 rad/s, knee 77.17 at 5, wheel unchanged, 0 at 24.4 / 12.2 rad/s, kt/sag scaling and restore OK; 14 tests pass.
- 23 Nov: fall tests rerun on Kaggle (d953e98, 9 drivers, plain nominal world, one command, seed 7000, 81 per arm, paired): wrapper vs raw: mix 4/81 vs 5/81, uniform 3/81 vs 4/81, driver range 2/81 vs 1/81 -> our wrapper does not cause falls. Falls by driver: submission_2026_11_08 15 of the 19 (1-4 of 9 per arm, plain world), deepak_him_ppo 4 (0 with driver range); the other 7 incl. superspeed 0 in all 6 runs. Kaggle 4 cores: 8.1-11.3 episodes/min on the plain world. Open for the user: command mode (B lowest), and whether to keep submission_2026_11_08 as a driver.
- 24 Nov (00:0x): garuda via udocker WORKS: job 5376 on node1, container glibc 2.36, Python 3.12.16, torch 2.13.0+cpu, mujoco 3.10.0, numpy 2.4.6, scipy 1.18.0; SMOKE OK with glfw (9 x 4 s episodes on 9 workers in 70 s, mostly start-up; real throughput not measured yet). User: do not use PARAM for now; collection on Kaggle + garuda, nothing to run until the user's command.
- 24 Nov: user: collect on garuda only (Kaggle kept ready, not started); smoke with the updated settings first. garuda now: 28 of 128 threads free per node (112 in all; the account's testjobs 5372/5373 hold the rest, untouched). Written: mech/udocker_collect.pbs (1 node, 28 cores, default 196 episodes x 12 s, seed 60000, cmd mode B, budget 16, delays always, measured legs, 8 drivers) and mech/falls_summary.py (episodes/min, falls by driver and by k_hard; checked on old data s2_full_119330/part0: 70.0 % fell, median 2.9 s, as before).
- 24 Nov: garuda collect smoke 5377 (6de178d) stopped at start: the venv check [ -x bin/python ] fails under PRoot (bin/python is a symlink to the image's python). Fixed: check by importing mujoco and torch. No episodes ran.
- 24 Nov: garuda smoke 5378 (72549cd, node1, 28 workers, 196 x 12 s, seed 60000, mode B, budget 16, delays always, measured legs, 8 drivers): rc 0, 0 dropped, 555 s -> 21.2 episodes/min (0.76 per core per min), 65 MB. Fell 84/196 = 42.9 % (old full worlds 70 %), median time to fall 4.2 s, usable steps 74.5 % (was 54 %). By driver: dark_submission 13/25, parttrain 9/25, shall_not_fall 18/25, auxppo 3/25, lateral_auto8 4/24, deepak 6/24, dark_stair 14/24, superspeed 17/24. By k_hard: 0-4 44 %, 5-8 43 %, 9-12 35 %, 13-16 49 % -> falls no longer follow world difficulty. Plain-world fall test with mode B was 2.5 %; differences from k=0 worlds here: delays always on, measured legs, changing commands (hold Exp 4 s). Suspect (unproven): delays (superspeed trained with no delay falls 17/24). Throughput: 4 nodes x 28 cores ~85 episodes/min -> 16k in ~3.1 h.
- 24 Nov: user chose the fall-cause test. udocker_collect.pbs gets ARM: full (decided settings) or p0..p4 on the plain nominal world (budget 0, nominal share 1, no soil/errors/deck), mode B, seed 7000, 112 episodes each (14 per driver): p0 fixed command + sim legs + no delays (= Kaggle fall test), p1 + changing commands, p2 + measured legs, p3 + delays always (means 30/20/20 ms), p4 all three. Draw checked: every world 0 hard settings.
- 24 Nov: fall-cause test (b38be62, plain world, 112 eps, seed 7000): p1 changing commands 7/112 = 6.2 % (shall_not_fall 6/14), 240 s; p2 measured legs 0/112, but 721 s (3x slower); p3/p4 (delays) failed at start on node4: venv import check failed, error hidden by 2>/dev/null; p0 (fixed cmd, sim legs) 27 of 28 workers done, one worker stuck > 1 h on one core (job 5379 still running). User asked about the Newton engine: answered no for Stage 2 collection (GPU engine; data must come from the evaluator's MuJoCo 3.10 rollout), maybe for Stage 3 RL via MuJoCo Warp after a parity check. Codex audit of the collect pipeline (design/reports/codex_collect_audit_2026-11-24.md); checked by Claude against the code: CONFIRMED scene file names use SLURM variables only, so every PBS job writes scene_s2_local_0_wNNN.xml into the shared stack xmls folder (parallel jobs can compile each other's terrain; same bug as PARAM 119323); CONFIRMED no per-episode time limit (one hung episode holds the job); CONFIRMED delay arms not paired by seed (draw skips rng.random for drawn delays, so later draws shift); CONFIRMED runtime gains are changed before the try block (an error before the rollout leaves them on for the next episode); CONFIRMED PBS hides the import error and ends with exit 0. Plausible, not checked: measured-limit cost per call causes the 3x slowdown. No fixes made; user decides.
- 24 Nov: user: fix the confirmed audit issues and rerun. Cancelled stuck p0 5379 (qdel, our job). Fixed: scene names carry the PBS job id (run_tag: SLURM, else JOB/PBS_JOBID, else parent pid); per-episode wall-clock limit --episode-timeout 900 s (SIGALRM in the worker; a hung episode is dropped, not the job); one restore() for gains/scales/policy/measured curve, also called by the worker after a failed or timed-out episode; world draw always takes its random number, so delays_always no longer shifts later draws (old draws with delays_always off unchanged; delay arms now paired: same seeds); PBS shows the import error and returns the real exit code. Tests 14/14 pass. Not fixed (open): measured-limit speed, fall vs blow-up split, label timing, duplicate seeds.
- 24 Nov: user goal: check everything and prepare the collection with no mistakes, using a workflow with Codex and agy. Workflow collect-audit (8 agents: Codex x2, agy neon x2, agy hydrogen, 3 Claude checkers): reports in design/reports/audit_2026-11-24/. Areas: ops conditional GO, data/train conditional GO, collect NO-GO until fixed. Also: node4 cause found (PRoot seccomp mode runs commands on the host CentOS; PROOT_NO_SECCOMP=1 enters Debian 12, torch 2.13 + mujoco 3.10 load); wheel geoms have priority 1 and condim 6 (dhav1w.xml), so our friction and rolling changes act (audit "unclear" refuted). p0-p2 rerun (c122398): p0 0/112, no hang (the earlier hang was likely the scene-file clash); p1 7/112 = 6.2 %; p2 0/112 at 9.6 eps/min (3x slower).
- 24 Nov: FIXED in collect.py (data meaning or data loss): (1) cmd [0:3] and last_action [41:57] no longer pass through the obs delay/drop (the docstring's design: cmd = raw stick command, last_action = action sent; before, the driver got last_action from obs_k ticks ago and the recorded frame leaked the delay); (2) truths computed before the battery-sag update, so torque and its limit come from the same step; use = NaN when the limit is ~0 (was 1e6), saturated/headroom count a joint pushing against a ~zero limit, motor_bound only over limits > 1 N m; bus_sag column is now the sag in effect for that step; (3) mj_setConst after mass/inertia/armature changes (subtree masses for vx_com, constraint scaling); (4) parts saved every 8 episodes (part_WWW_CCC), json then npz, each written to .tmp then renamed; ProcessPoolExecutor: a killed worker is reported, the run exits 3, saved parts kept; (5) per-episode fall causes in the part json (t_tilt, t_low_clearance, MuJoCo warnings, ticks vs expected, seed); the fall column itself unchanged; (6) slip along the ground plane (axle x terrain normal), was world-horizontal. PBS: SEED required per job; PROOT_NO_SECCOMP fallback when the image check fails; summary also after a partial run. New: mech/validate.py (pairs, shapes, order, duplicates, duplicate world seeds, settings match, count), mech/launch_16k.sh (canary 4 x 400 on node1-4, seeds 81000-81003; main 8 x 1800, seeds 82000-82007; 21 eps/min/node -> ~20 min + ~2 x 90 min). Codex reviewed the diff: 3 of its 5 points fixed, n_ter defined at collect.py:394. Tests 14/14; save/load/summary/validate checked on fake data (no simulation).
- 24 Nov: OPEN for the user (not changed): (a) budget pool picks parent and child settings separately, so pushes, stairs, obstacles, waves, patches, drops, grass and sensor errors are active in only ~1.5-2 % of worlds; group them? (b) stickiness is a saved target that no physics applies: implement or drop the label; (c) the fall column still mixes tilt and low clearance (causes now logged per episode); (d) training-side fixes (fill_stats on post-fall rows, sequence path memory ~31 GB for 16k, NaN*0 in loss, cache key) can wait until after collection; (e) the measured-leg 3x slowdown (not profiled).
- 24 Nov: gate run on 4e86444 (plain world, 112 eps, seed 7000): p3 delays only 20/112 = 17.9 % fell (p0 0 %), p4 delays + changing commands + measured legs 38/112 = 33.9 %; all falls are tilt > 1 rad (no low-clearance-only, no MuJoCo warnings, no short rollouts, no drops); node1 and node2. -> delays are the main cause of the falls; dark-family drivers and superspeed fall most, lateral_auto8 and deepak 0. Duplicates 5396-5398 (second paste, same seeds) cancelled on the user's OK.
- 24 Nov: user decisions: (a) keep parent and child settings independent in the budget (no change); (b) add stickiness to the physics. Done: each tick, for each wheel within STICK_GAP_M = 0.02 m of the terrain (ray from the wheel centre), a downward force F_adh (1 - gap/0.02) on the wheel body (APPROX; F_adh = c A from Bekker, collect world_forces). Size on 4000 drawn worlds: sticky in 12.8 %, F_adh median 3.6 N per wheel (p90 5.4, max 8.8) vs 56 N weight per wheel. Tests 14/14.
- 24 Nov: user: start the collection now, 32k episodes. Garuda updated to 627598a; queued 16 jobs s2_32k_0..15 (5399-5414), 2000 episodes each, seeds 90000-90015, full settings (mode B, budget 16, delays always, measured legs, stickiness on, 8 drivers), 28 cores each, walltime 4 h; 4 run at a time (one per node). At ~21 eps/min per node: ~95 min per job, ~6.5 h total. Gate 5395 (full, 196) still finishing on node3. Validate with mech/validate.py after each wave.
- 24 Nov: user: log the bugs, the current collection pipeline and the tests in the Stage 2 artifact; analyse why S2 training "did not respond" with a workflow (Claude, agy, Codex); tell when garuda can be closed. Garuda: can be closed (32k jobs and validation job 5415 run in PBS on their own). Artifact Stage 2 As Built v3-v4: pages 9 (pipeline now), 10 (bugs B1-B14), 11 (tests), 12 (S2 analysis + networks + standard stage).
- 24 Nov: round 1c copied from param_iuac (user OK, scp with key, 642 MB, 27 runs) to ~/InterIIT26/data_s2/round1c (outside git). Analysis (numpy; design/experiments/s2_round1c_analysis/): fast-state guesses learn and rise with data (vx R2 0.67 -> 0.81 at 25 -> 100 %, slips 0.32 -> 0.65, contacts AUC 0.80); world constants stay at the mean and are flat with data (motor -0.09, battery_r -0.06, air_drag -0.05, rolling -0.03, sinkage 0.00, delays 0.00-0.08, grip 0.21); test predictions (run 004): sd(pred)/sd(true) 0.07-0.37 for constants and no gain after 6 s (motor r 0.15 -> 0.01) -> no memory over seconds. Workflow s2-analysis (5 agents; reports in design/experiments/s2_round1c_analysis/reports): confirmed causes: 1,309 worlds + no dropout + 83 % of weights in one layer (best epoch 1-5); pooled total-loss early stop incl. H5 (use_* = 38 % of the amount loss; per-guess stop decided 23 Nov not built); weighted BCE biases p; sequence path drops the mask and scores every step (its 1.71-1.75 not comparable); H5 target can be the fall frame; fill stats include post-fall rows; float64 features + full GPU padding will not fit 32k. Candidate networks (all ~0.37-0.42M weights): A TCN-DualHead, B MT-GRU (fast + slow GRU), C RG-LRU, D token transformer (3.5-5.5 ms est.); proposed standard S2 stage 0-4 (fix pipeline, baselines, screen 3 seeds, promote + held-out driver, gates incl. Pi-4 latency). User decides: which networks, what to do with the constants, the standard stage.
- 24 Nov: garuda node4: job 5401 (seed 90002) ran ~10x slower with PROOT_NO_SECCOMP (episodes > 15 min -> EpisodeTimeout), ended with 7 parts and 7 drops. Fix pasted by the user and checked: all queued 32k jobs (5403-5414, 5416 seed 90016) and validation 5415 pinned to node1-3 (verified per job); duplicate replacement 5417 (second paste, same seed) cancelled. Nodes 1-3 run at ~32 episodes/min each (5399: 936 episodes in 29 min, 0 dropped). ETA ~09:15 garuda clock (node1 carries 6 jobs).
- 24 Nov: Stage 0 training-code fixes (not committed): per-guess model selection and LR schedule (train select="per_guess", DECIDED 23 Nov; score = mean over labelled heads of val head loss - train-mean prior loss, H5 left out; pooled kept as an option; absolute plateau threshold; an epoch with a non-finite head loss is never kept; error if no epoch is finite); guesser.head_losses / prior_losses (NLL per amount, unweighted log loss per yes/no on logit - log w); next-frame target never the fall/blow-up frame (both paths; checked on old data: 8 pre-fall samples, 0 kept); fill_stats on rows before the cut only; features cast to float32 per episode; test probabilities corrected for the class weight (logit - log w), shift stored in the checkpoint. Codex reviewed the diff; its 3 real points fixed. Tests 14/14. Not done: mask in the sequence path, stride-4 scoring for the sequence path, streaming/memmap for 32k.
- 24 Nov: user: test all four networks A, B, C, D against H1; commit.
- 24 Nov: built the four candidate networks in design/pipeline/nets.py (A tcn 401,771 weights, B mtgru 400,219, C lru 402,689, D tok 379,355; H1 411,207 deployed): whole-episode causal models on the per-step channel stream, same outputs and loss/selection as H1, no stored f12 (rows gathered from ch; ~83 GB saved at 32k). Simplified vs the reports: one shared head layer, no H5, Gaussian/mixture heads. train.py net.seq_arch picks one; experiments.py --only nets writes the screen: H1, H1_noH5 (control), A-D x 3 seeds + 25 %/50 % curve points = 30 runs. Reviewed by Codex and agy (design/experiments/s2_nets_review/): both clean on causality, B's GRU gate and D's masks; fixed: NaN after a fall could poison the loss (torch.where in the loss, post-fall ch zeroed, NaN-safe normalisation), with_f12=False still built the history, C's fades started 4x too short and 1-a^2 lost precision (log-uniform 0.2-20 s, expm1), D read f12 for shape and had indistinguishable slow tokens and no age signal, sequence shuffle unseeded, A-D scored every step vs H1 every 4th (val/test now stride 4), NaN class weight / calibration for heads without labels, slow averages as one causal convolution (equal to the loop to 1e-6), need_weights=False. Checks (no training): causal, finite grads, NaN-safe, laptop 1-thread ms/step A 0.03, B 0.05, C 0.05, D 0.28 (whole-episode, not a Pi-4 streaming measurement); tests 14/14.
- 24 Nov (13:52 garuda): 32k status: 14 of 16 jobs done (11 x 2000/2000, 3 on node3 1991-1996 with 4-9 timeouts each; node3 ~10 eps/min vs ~30 on node1/2, not the seccomp fallback, likely shared with testjob 5373), 5401 partial 56; 5411 running (node3), 5414 moved to node1. Validation 5415 VALID (first parts); full validation 5418 over 15 folders: 28,039 episodes, 28,039 distinct world seeds, VALID. Per job: 37.3-40.3 % fell, median 3.8-4.1 s, usable steps 75-77 %, falls = tilt (0-2 low clearance only, 13-27 with MuJoCo warnings), ~655 MB each. User: analyse the data quality (distributions, entropy, coverage vs the set ranges, fall data use, pre-fall data, good enough for robust policy params); ask someone to work on it -> separate session.
- 24 Nov: S2 data quality of the 32k collection (design/experiments/s2_data_quality_32k/; garuda PBS 5419 analyse.py over 16 folders, numpy only; 5420 post.py corrections after a Codex + agy review). 29,022 episodes (5414 saved 0: all workers BrokenProcessPool at start; 5411 had 983 then; 5401 56), 96.7 h recorded, 74.3 h before the cut, 22.5 h after falls.
- 24 Nov (quality): draw matches the law: off-nominal 9.4-12.9 % per setting vs 9.5-12.7 % expected (E[k] 7.97, design 8/63 = 12.7 %); k_hard flat (chi2 8.4, 16 dof); rejection 0.85 % (274 of 32,274, all grip_holds_slope); H/Hmax >= 0.998, no empty bins (min 121); KS fails mu (0.038 vs 0.023, low u removed by rejection), smooth_len_m and drop_p marginal (chance level).
- 24 Nov (quality): joint coverage: a pair both off nominal in 2.03 % of worlds (395-657, median 588 per pair; every 5x5 cell >= 3 worlds, ~23 per cell); triples ~0.35 % (~100). Child effects active in 1.4-2.0 % (pushes with force 512, stairs 542, obstacles 462, waves 496, patches 408, deck > 5 cm 393, grass 562, turf 98); loop rate / smoothing / frame drops gated by errors_on: drawn 12.4-12.6 %, effective 2.03 % (588).
- 24 Nov (quality): label bug found: push_recent = 1 for zero-force pushes (pushes list from push_count even when push_dv = 0; collect.world_forces returns recent for any push time): 3,147 worlds with push_count > 0 but only 512 with push_dv > 0 (+921 kicked starts) -> ~2/3 of push-labelled episodes have no push. drop_recent fires on 1 cm decks (drop_on 3,629 worlds, only 393 drop > 5 cm). Fix possible in the loader (no recollection); not changed.
- 24 Nov (quality): labels: NaN <= 0.02 %, use_* rule touches <= 0.03 % of rows; heavy tails vy/vz/height/slips (kurtosis 9-59, maxima 18-22 m/s just below the 20 m/s blow-up rule); piles at nominal 77-98 % of rows for motor, rolling, grip, slope, payload, battery_r, air_drag, stickiness, tick_s; bus_sag nearly constant (q0.1 0.973), sinkage < 5 mm in 96 % of episodes. Fast labels tau 0.02-2 s, ICC 0.05-0.65; constants ICC 1.
- 24 Nov (quality): falls 38.5 % (11,177; median 4.0 s, quartiles 2.6/6.6; 129 blow-ups, 13 low-only); by driver 6.5 % lateral_auto8 to 64.8 % superspeed; by cmd delay fifth 19 -> 60 %, obs delay 0/20/40 ms 22/38/55 %, jitter 33 -> 45 %, k_hard 0 -> 16 33.5 -> 45 %. Logistic: cmd delay odds x2.9/sd, obs x2.4/sd, slope off x4.5, mu off x1.95. Rows before the cut per episode 140 -> 94 from lowest to highest cmd-delay tenth (-32 %), 131 -> 97 at 0 -> 40 ms obs delay. Leg parts touch ground before the cut in 7,878 episodes (27 %; 57-58 % for dark_submission and superspeed).
- 24 Nov (quality): evidence: each slow constant varies in 2,976 (payload) to 6,808 (grip) episodes; 19-25 % of those have < 4 s before the cut; motor 12.8 % and battery 15.9 % of their episodes never saturate before the cut. Falls as data: 68,621 rows with a fall within 0.5 s (2.0 %), 135,802 within 1 s; median seen tilt 0.18 rad at 1 s before (= non-fall p90), 0.25 rad at 0.5 s; AUC tilt 0.90 / tilt+gyro 0.94 at 0.5 s, 0.85 / 0.90 at 1 s. Options F1-F5 listed, none chosen.
- 24 Nov (quality): good-enough criteria C1-C5 and per-guess projection (round 1c fit m(N) = m_inf - b N^-0.45): fast states enough (vx 0.81 -> 0.92 projected), vy/vz/payload/grip/cmd_delay modest, constants flat (not data-limited), push/drop/bus_sag need label work first. Options D1 relabel, D2 child-effects batch, D3 constants-always batch, D4 more of the same (lowest value), D5 delay/driver choice. User asked why delay-driven falls matter: answered (fewer rows at high delay, shorter evidence for constants, delay guess loses its best episodes, delay-motion link may be learned); nothing decided.
- 24 Nov (quality): page published (private): https://claude.ai/artifact/F5tFm18kmjmU9yS2VagHWS (tabs Summary, 1-5, Method). post.py: gait nearest-centroid 50.1 % of 14.5k held-out episodes (8 drivers ~ 4 gait families; dark_submission and superspeed nearly the same gait); each sensor error acts in 2.0-2.2 % of worlds (572-627 episodes); bootstrap logit: cmd delay x2.69 (2.61-2.79)/sd, obs x2.19, slope off x4.31, mu off x1.90.
- 24 Nov: DECIDED by the user (artifact comment on the quality page): falls as data = F1 (a yes/no guess 'fall within H') and F4 in its 'keep and tag' form (S2 training unchanged; each row tagged with time to fall so metrics split near/far from a fall; down-weighting the last 0.5 s only tested if the split shows a problem). F2 not now. Open: H (0.5 or 1 s), and the rule for the last H s of episodes that do not fall. Code in dataset.py/train.py (owned by another session): not changed here.
- 24 Nov: user: rebuild S2 training properly (problem -> data -> inputs: frames, averages, decay -> networks: MLP, TCN, LSTM/GRU, SSM/Mamba, transformers, cross-attention, Swin -> memory -> training pipeline -> permutations -> analysis); research and audit everything with agy neon + hydrogen, Codex, and a Claude Opus high workflow; results only in the Pulsar Pipeline page (no new doc). Done: T1 problem definition (draft; open P1-P6). Research: agy neon A architectures/memory (70 KB), agy hydrogen B inputs (74 KB), agy neon D training/data/experiments (88 KB), Codex C code audit (45 KB), Codex E second view of A+B (63 KB). Workflow s2-design-verify-merge (4 Claude Opus high agents, 786k tokens): arch 31 confirmed/1 refuted/3 unclear, inputs 18/6/3, training+audit 46/5/5. Key confirmed: comparator scores 38 of 42 amount heads against the wrong truth (experiments.py:160 report order vs train.py:390 config order; checked by Claude) -> all past compare verdicts invalid; evidence-split slices impossible (A-D zero events, H1 events stride-4 only); slope/side_slope/sinkage/bus_sag change within episodes (ICC 0.81/0.59/0.55/0.49); no network keeps evidence > ~1 s except fixed fades (B slow GRU 0.99^500 = 0.0066); per-guess selection dominated by piled heads via the sigma floor (~7.5 nats vs vx ~0.8); predict() returns weighted-BCE p (shift only in test_pred); feature cache key ignores code version. Pages R0-R10 added to design/reports/pipeline_explainer.html under Stage 2 (series "S2 training, rebuilt"); record in stages/02-feel-the-world.md; files in experiments/s2_design_research_2026-11-24/. Publish to the Pulsar Pipeline artifact blocked by the auto-mode classifier (the artifact is link-shared); waiting for the user. Nothing decided; no code changed.
- 24 Nov: user: the S2 pages were too long and not a story ("always write it as a story and short and crisp"). Rewrote T1 + R0-R10 in short story form (question, a few lines, one equation, one worked number, open, Remember); details stay in stages/02-feel-the-world.md. Published v42. Comments: R5 open items unclear -> reduced to two choices (keep/drop D; one full-attention offline run as a learnability test); R10 "add olay" read as "add all": E1 gets all arms (H1, A, B, C, D, A + evidence store, B with spread slow tau 0.2-20 s, 5-frame baseline, full attention offline), ~18 runs; R6 "test" read as yes to the 5-frame baseline. Both readings stated in the threads for the user to correct.
- 24 Nov: DECIDED by the user (R10 comment 'add'): E1 arms = H1, A, B, C, D, A + evidence store, C with wider gate, B with spread slow tau 0.2-20 s, 5-frame baseline, full attention offline; 10 arms x 2 seeds = 20 runs. Page v44.
- 24 Nov: user goal: a plan to test everything, as robust as possible. Wrote stages/02-s2-test-plan.md v1 (rules, layers L0-L10 with pass rules, failure map, ~50 GPU runs), attacked by Codex and agy neon (out/plan_codex.md, plan_agy.md in experiments/s2_design_research_2026-11-24); merged as v2: test split sealed at L0 (train.py writes test_pred every run: confirmed), output contract + clocks + evaluator frame parity at L0, latency before the screen, scoring fix (piled heads) before ranking, ceilings gate the screen, all arms smoke-tested, held-out driver inside the screen, mutation tests, world-block bootstrap with a null-calibrated multi-arm win rule, per-cell pass rules with minimum episodes, new tests N1-N13 (per-wheel label fixtures, world accounting, duplicate fingerprints, driver-cap motor leak, survivor cohort, tick/budget parity, full-rate event scoring, combined stress cells, kinematic baselines, false reset, contract test, real-robot runs later, S5 guard tests later). Open: 8k-first screen, review scope, retired paths, head list, thresholds, Pi hardware. Page R11 added (short).
- 24 Nov: user: some nets may do some things and not others; where to train; param_iuac 2 GPUs + 180 GB RAM all maxed, shortest time. Answered: garuda has no usable GPU (compute nodes CPU only; T400 is on the login node) -> garuda for data/CPU layers; param_iuac A100 x2 for training. Data ~15-20 GB fits on each GPU; fill VRAM with more parallel runs (same batch/updates for fairness), not bigger batches; E1 = seed 0 on GPU0, seed 1 on GPU1, one job; per-guess winners -> options a/b/c for a composite S2. Plan section 16.
- 24 Nov: user: choose designs not only by outcome but also by their mathematical advantage. Plan section 19: theory card per arm written and frozen before runs (memory reach a^n, gradient reach, write strength, contains the Bayes-optimal statistic or not, cost, failure modes, predictions per guess group and time); after runs a theory-vs-outcome table (can/does = strong; can/does not = check training/data/scoring; cannot/does not = drop; cannot/does = suspect a leak); ties within noise go to theory, cost and fewer failure modes; user chooses from a combined page. User also asked: experiments or proper training? Answered: job 1 = experiments (full 32k runs but for comparison); job 2 = proper training of the chosen design (section 18).
- 24 Nov: user: all tests in one job (node CPUs + GPUs), GPUs maxed, least time/waste; review every decision with GPT and agy neon. Plan sections 17 (one-job layout with in-job gates), 18 (job 1 experiments vs job 2 proper training), 20 (review). Codex sol 42 KB + agy neon 26 KB (out/rev_*.md). Checked: bf16 rounds exp(-0.02/T) to 1.0 for T >= 10.3 s (torch: T=10 -> 0.9961, 10.3/15/20 -> 1.0) -> fp32 for recurrences/averages/losses. Proposed changes 20.1 (fair training: same ticks/updates/batch, cosine for all, small LR check per family; scan for C and EMA; GPU holds only training data ~7-8 GB; dependency-graph gates with stop/quarantine/mask; atomic checkpoints; full-rate event scoring, simultaneous bounds, 3rd seed planned; held-out driver needs its own split; rank only read heads past the ceiling, motor after N4; L2/N1-N4/packing on garuda first; delete dead paths; early-kill only dead runs). OPEN 20.2: VRAM-90 % rule vs busiest-GPU/fastest-finish (both reviewers advise the latter); paired seeds per GPU vs shared queue; 1/2/3 jobs; final-training hold-out. R11 updated (v46).
- 24 Nov: DECIDED by the user: one param_iuac node, one job, used fully; dependency-scheduled task graph (independent tasks in parallel, dependent ones wait); CPU tasks on the cores, GPU tasks in one shared slowest-first queue over both A100s; pack as many runs per GPU as fit without slowing each, fill remaining capacity with more seeds (>= 3 per arm), data-curve runs and controls; failed gates block only dependent tasks; everything except the final training of the chosen design runs in this job. Plan section 21; R11 updated. User was frustrated by the options offered; none now.
- 24 Nov: user: the workflow should also code the plan (Phase 1 coding workflow s2-phase1-code launched: 3 file-owning coders (comparator; dataset/targets; guesser) to a shared contract, integration on train.py + dead-code removal + mutation tests, Codex + agy review, Claude fix pass; no commits); graph review workflow s2-job-graph-review running (Codex, agy neon, agy hydrogen, Claude adversary, Claude merge). User added: data must be taken to param_iuac (staging task before the job, plan phase 5) and graphs/logging metrics a human can read (plan phase 3b, test plan section 22).
- 25 Nov: Phase 1 coding (s2-phase1-code): coders done before the session limit: comparator (evaluate.compare/experiments.compare by name and (epi,tick), hard errors, NLL/logloss/R2 with paired episode bootstrap; tests/test_compare.py 10/10, ln 2 and ln 9 exact), loader (LOADER_VERSION, full-file cache_key, event_tags full rate, fall_h05/h10 censored, push relabel, targets.SIGMA_FLOOR for 42 heads; tests/test_dataset_p1.py 6/6), guesser (logit_shift in to_units, per-head physical sigma floor, tensor loss parts, NaN-safe backward; tests/test_guesser_p1.py 6/6). Claude fixed evaluate.slice_masks to read events by name (+ age 0-1/1-3/3-6/6-12 and fall-within-1s slices); run_tests 14/14. Integration, review and fix stages resumed; graph review merge resumed.
- 25 Nov: job graph v2 (stages/02-s2-job-graph.md) from the 4-way review (57 findings: 44 confirmed, 9 unclear, 1 refuted): report always written (finally node), gates write masks.json, split.json fixed before the job, stress sets collected on spare CPUs (XC), complete seed rounds, val_fit/val_score split for calibration, N4 added, L6 -> L7/L8 chained. The 14 'user choice' items settled by the user's rules (table in section 5); none needed a new question.
- 25 Nov: Phase 1 done (s2-phase1-code, 7 agents): integration wired train.py (val_pred.npz always, test only with --final + poisoned-test seal test, real events in bundles, logit_shift, SIGMA_FLOOR, select_heads without motor, cache key), mutation tests; Codex 17 + agy 14 findings -> confirmed ones fixed with failing-first tests (fix.md). run_tests: 75 pass, 0 fail (was 14). Open items folded into the build (sealed test shard, val_fit/val_score, delete fade A + legacy path, N4). Build contract: stages/02-s2-build-contract.md. User goal: after Phase 1, build loader/split, analysis+cleaning, features, tests, reviews, GPU-ready one-node job, reviewed against the design docs.
- 25 Nov: user shared Emin's S3 initial fall-probability analysis (50k samples; artifact X6SpkvgGqYBbWBY6HvdTJW not readable from this account, checked from the pasted text). Holds: delay is the main fall driver (safe 2 steps, 50 % at 4; matches our 32k x2.7/sd), stairs down and drops hardest, one-at-a-time misses interactions (Kp x delay 3 -> 43 %), self-collision precedes falls (94 %, 0.14 s) -> S5 / fall heads. Issues: 'safe <= 10 % falls' conflicts with the zero-falls rule (need upper bound <= 1 %: >= 300 runs per cell at 0 falls); sprint 0/12 allows up to 25 % (95 %); calf 90-98 % of 80 N m exceeds the 80 % line; pushes in N / N s confound mass (use dv); 143 N is a static tipping force, not comparable with short pushes; pooled terrains mix drop-dominated falls; friction 'no effect' suspicious; slopes only to 7 deg; results are policy-specific (re-measure with S4); collision box needs a false-alarm rate; AUC validation unknown. Implication: S3 limits per terrain and per delay, delay heads important; supports the S3-risk score.
- 25 Nov 19:3x: user stopped the multi-agent approach (limit use). Build workflow stopped after Wave B. State: s2data (split/pack/clean/analysis), features.py + importance.py, nets.py (streaming, scan, new arms), trainer.py (fair sampler, fixed budget, atomic checkpoints, val_pred, DONE), s2job (tasks per graph v2, scheduler, gpu_worker, telemetry, report, dry), param/ scripts. Claude added trainer.train_run (contract C adapter, status 'done'), fixed the plan-count test. run_tests: 75 pass, 0 fail. NOT done: end-to-end dry run of s2job with the real trainer, Codex review of the build, param_iuac staging/submission.
- 25 Nov: end-to-end check on synthetic data passes (tests/e2e_dry.py: split -> pack -> trainer.train_run for mlp5 and tcn with identical updates/ticks -> val_score_pred -> experiments.compare; plus the job loader path default_loader -> train_run). Final reviews (experiments/s2_design_research_2026-11-24/r_codex.md 22 findings, r_agy.md): both say NOT ready to submit. Fixed now: sbatch inline comments on #SBATCH lines (would be rejected), fail-fast setup; train_run accepts the job's PackedView (every GPU run would have crashed). Still open (Codex critical): split/preflight + physical test seal check (S2-01), several graph tasks are NotWired stubs in real mode (C1A, C2, N1, XC, XV, WNULL, N4, L8E...) (S2-02), loader/trainer/scorer contract mismatches (S2-03/04), pack/clean issue (S2-06); agy: host RAM at 29k episodes with concurrent runs (F2), RNG resume (F3); plus ~17 high items.
- 25 Nov: added s2job/screen.py (pre-flight via PackedSource, arms x complete seed rounds over devices, trainer.train_run, compare vs h1/mlp5 per seed, screen_summary.json); tested on synthetic data: 4/4 runs done, compare ran. Usage limit reached here. Not done: param sbatch wrapper for screen.py, staging data to param_iuac, open Codex/agy items of the full graph job.

## 26 Nov 2026 — code refactor into the new local repo `InterIIT26/deep`
User: the code base has grown too much; move the pipeline into its own private repo, s0/s1/s2, training, param and
data as separate modules; plan first, then refactor. Decided by the user: the old team repo `InterIIT26/deep` moved to
`InterIIT26/deep_team` (remote unchanged); the new repo is local only (git init, no commit, no GitHub).
Who did what: Claude planned, moved the files, rewrote imports (167 lines) and the path fixes; Codex (write mode)
wrote `tests/run_all.py`, the cluster script paths and the README; agy neon reviewed (5 points: 1 refuted, frozen
uv sync restored with a new uv.lock, SRC made absolute in the 4 sbatch files, 2 noted below). No logic changes.
Map: worlds -> deep/s0; sense -> deep/s1; targets features importance guesser nets baselines rivals fades metrics
evaluate plots -> deep/s2; collect dataset + s2data/{split,pack,clean,analysis} + mech/{validate,falls_summary} +
drivers.json -> deep/data; trainer train experiments -> deep/training; s2job/* -> deep/training/job; param/ -> param/;
mech/ scripts -> garuda/; kaggle_collect/ -> kaggle/; tests -> tests/{s2,data,training}. Entry points: python -m deep....
Check: 151/151 checks pass (same as the old folder), e2e dry OK, all 13 cluster scripts pass bash -n.
Open: the clusters' fetch scripts still pull pulsar `design/redesign` (deep has no remote yet); runs from before the
move cannot resume (code hash paths changed); the Kaggle collect env now comes from deep's own lock (torch, numpy,
scipy, sklearn, matplotlib, mujoco), not pulsar's full stack — not run yet. The old folder design/pipeline stays as
the frozen reference.
26 Nov (after the refactor): Codex wrote deep/param/s2_screen.sbatch (screen job on one param_iuac node, both A100s,
same header/trap as s2_node.sbatch; env SRC PACK SPLIT OUT [CONFIG ARMS SEEDS UPDATES PER_DEVICE]); Claude read it
line by line. bash -n ok; the same python command on CPU fake data: 2/2 runs done. Not run on param_iuac yet.

## 2026-11-26 — S2 job 1 submitted on param_iuac (smoke first)
- Env: login-node PyPI downloads timed out (connect timeout, e.g. filelock 4.3.1). Fix: hard-linked (`cp -aln`) the shared
  `pulsar_cluster/.uv-cache` into our own `TEAM/pulsar/.uv-cache-pulsar` (no new disk, theirs untouched), then
  `uv sync --frozen --offline`. Check: torch 2.13.0+cu126, CUDA 12.6.
- Code on param `TEAM/pulsar/pulsar_deep` = commit 6423590 (all 84 files, one sha256 digest equal to `git archive`).
- Submitted from `pulsar_runs/submit_s2_job1_20261126.sh`: pack job 812096 (gpu partition, 1 h, split -> clean -> pack
  of 16 collect folders, held-out driver dark_stair) and smoke job 812097 (afterok, 10 arms x 1 seed x 300 updates, 3 h).
  Output: `pulsar_runs/s2_job1_20261126/{inputs,smoke}`.

## 2026-11-26 06:10 — Roles split: design here, implementation in VS Code (user)
- Design session (this workspace): maths, stages, pipeline, docs; never codes or runs jobs. Implementation:
  Claude Code in VS Code (`bili claude`) in `InterIIT26/deep`, orchestrating Codex + agy (bili) as coders,
  reviewers, researchers. New design session per stage when the user asks.
- Handover: `design/handoff/IMPLEMENTER.md` (imported by `deep/CLAUDE.md`), reports back in
  `design/handoff/REPORTS.md`. Memory shared: `~/.claude/projects/-home-noblehalogen-InterIIT26-deep/memory` is a
  link to the pulsar memory folder. Rules added to memory (`agent-roles-split`), global CLAUDE.md, both repos' CLAUDE.md.
- Handed over: the param job 812102 (full S2 screen) to watch; s0 review fixes + s1 refactor briefs (Codex run of
  them was stopped here before it edited anything); the rest of plan v2.
- Full job 812102 history: smoke 812097 ran on 1 folder (sbatch --export comma bug); 812099 failed at the split
  (2 damaged files from dropped rsync: 5400/part_018_008.npz, 5413/part_023_001.npz; re-sent, all 7,730 equal to
  s2_32k.sha256); 812102 = pack 16 folders + check + screen 10 x 3 x 23,220 updates on rpgpu009 (reservation iitp).

## 2026-11-26 — Plan for S2 (after the screen) and S3; team hints (design session)
- User: plan the rest of S2 and S3 now while job 812102 runs; S4 later; read the org repos (Emin, Ajhithesh and all) for hints, read only; compare our S2 with the team's and with our experiments.
- Read (gh, read only): stage2-policy (Sai, incl. removed safety_limits.py), hybrid_gait/superspeed (Ajhithesh = AjjuOP), stable_mk7 (Deepak, 25 Nov), part_train (Parth), thou_shall_move_laterally (Rudraneel, RMA); Emin's S3 fall analysis only from the 25 Nov log entry (artifact not readable).
- Wrote drafts: `stages/02-s2-after-screen.md` (S2-1..S2-8, hints H-a..H-h, comparison table) and `stages/03-safe-limits.md` (forms F-a/F-b/F-c, limits L1-L8 with maths and team evidence, belief lower bound, tests). Nothing decided.
- Found: Ajhithesh's measured knee torque 6.8 -> 10.8 N m for 0 -> 10 kg (~0.4 N m/kg) vs our assumed 0.245 N m/kg (s2-payload); to check in data. Open question for the user: how D19 reads for S3 (formula layer vs learned risk vs training only).
- Published the drafts on the Pulsar Pipeline page (v49, https://claude.ai/artifact/Mm2uKSvZFBRps6ySxQfrt5): Stage 2 series 'While the screen runs' (N1 what the screen leaves open, N2 our S2 against the team's) and a Stage 3 tab (now enabled) with sub-pages 'The eight limits' and 'How we would prove them'. All marked draft.
- 26 Nov, user idea: a GAN in S2. Claude's reading (nothing decided): not as the guesser (labels exist; NLL is the proper score; a GAN gives no sigma or likelihood, D17; MDN covers two-peaked beliefs); possible as (1) a driver adversary with gradient reversal so features cannot tell the driver (fits the held-out driver test; gait is readable at 50.1 % vs 12.5 % chance for 8 drivers, quality page), (2) sim-vs-real alignment once real-robot histories exist, (3) an adversarial world sampler for hard worlds (data side, later).
- 26 Nov, user: S3 literature (agy or Claude) and the term Emin used. Ran Codex --search (25 papers, links) and agy neon (22 papers) on experiments/s3_literature_2026-11-26/prompt.md in terminal tabs; Claude checked 10 arXiv IDs (all match). Both rank 'reference governor' / 'command governor' first (chance-constrained reference governor with S2 uncertainty). New finding: blind braking at mu 0.04 from 9 m/s takes 103 m, so high speed needs an operating assumption about ground ahead. Record: stages/03-s3-literature.md. Emin's term not confirmed.
- 26 Nov, user: analyse the S2 screen results and how to design the network. First reading from the 30 final head_gain records (val_fit subset): fast heads gain in every arm; constants split by memory form (tcn -> tcn_store, same net + stores: obs_delay -0.14 -> -2.93, rolling -0.13 -> -1.04, grip -0.66 -> -1.31), matching the theory cards' dilution vs b/P; payload and stickiness (piled targets) are worse than the prior in long-memory arms (stickiness +88..+103 nats); air_drag, battery_r, push/drop_recent no signal; tick_s +0.75 in every arm (head problem). Record: stages/02-s2-screen-analysis.md. Nothing decided; per-head val_score bootstrap and time/evidence slices still to run (implementer).
- 26 Nov: published 'S2 Screen Results' (Data artifact, private): https://claude.ai/artifact/R9Uod23QRj1F6J2dBVdMmi. Datasets runs.csv (30 runs) and head_gains.csv (1,590 rows: run x guess gain, c_k, group); heatmap mean / seed spread / c_k, five readings with marked numbers, training speed, every-run table. Files in session scratchpad s2screen/ (parse.py, make_csv.py). Page check: passed.
- 26 Nov: user agreed (results page thread) to score push_recent / drop_recent by event (detection rate, delay vs dv or drop height, PR-AUC, positive share) in the S2 training design; noted in carry-forward.md (Stage 2).
- 26 Nov, user: the screen tables and analysis are to be made for every training, reusing today's code (memory standard-analysis-every-training). User framing for S2: fast, slow and effort networks each win some guesses; pick the best or design a mathematical hybrid; design combinations first, then train and compare. Started the user's 7-step S2 design method (pasted from a side chat). Step 1 (output and loss): stages/02-s2-final-design.md + Pipeline page D1 (v50). Found: tick_s varies 14-26 ms (so the "near-constant" reading was likely wrong); payload and stickiness piled; fall_h05/h10 and the margins are not heads yet. Open: the output set; tick_s code check.
- 26 Nov, user: design only means discussion; no implementation code from this session, analysis scripts included (memory agent-roles-split updated). Code needs go to briefs in design/handoff/.
- 26 Nov, S2 design step 2 (ceilings): user kept the 53 guesses. Job 812102 made no C2 baselines and no K1/K2/K5 controls (pack + screen only); attn_full is beaten by a streaming arm on 34 of 53 heads, so it is not a ceiling at the 23,220-update budget. No information seen in air_drag, battery_r, push_recent, drop_recent, tick_s. Brief written: handoff/brief_s2_ceilings.md (+ pointer in IMPLEMENTER.md). Note: the 34/53 count was a one-line count on the saved table; no more code from this session.
- 26 Nov, user opinion (not a decision): the performing networks are lru, lru_wide, mtgru, tcn_store, tok and tcn. User: write and decide step by step, then move forward.
- 26 Nov: DECIDED (user) step 2: the five no-signal heads stay 'unknown' until brief_s2_ceilings.md reports (ledger D25; step 1 = D24). User corrected the rule: 'no code' means no main-pipeline code; analysis and helper scripts in the design session are fine (memory agent-roles-split corrected).
- 26 Nov, user: what do we do with the baselines and ceilings? Answer: per guess, share captured = (best - baseline)/(ceiling - baseline); baseline as the bar a network must clear (else use the formula or feed it as an input, an L6 switch); ceiling as headroom (small gap = done, big gap = better memory or longer training); K1 decides drop vs fix for the five unknowns; K2 is the leak check. Until the report: steps 3-4 use the screen numbers marked provisional.
- 26 Nov, user: how are baselines and ceilings computed; should we do it in every training; where does the report come from. Wrote the formulas (prior, ridge, kinematic, hand stores, K1, K2, K5, share captured) into 02-s2-final-design.md and brief_s2_ceilings.md. Proposal (not decided): prior + baselines + K2 in every training (cheap), K1 + K5 when the guess set or the architecture changes.
- 26 Nov: DECIDED (user): cheap reference checks after every training (prior, baselines, K2); K1 and K5 only when the guess set or architecture changes (ledger D26; memory standard-analysis-every-training updated).
- 26 Nov, S2 design step 3 (memory vs physics): five time classes A fast, B slow state, C steady constant, D rare constant, E recent event; memory per arm from the theory cards; provisional screen check per class. tick_s found constant 0.020 s by code reading (episode_truth.py:311, period = policy_dt). User asked to show the step-2 scoring formulas on the page: added D2b. Open: accept the classes; tick_s drop or relabel.
- 26 Nov: CORRECTION: tick_s label is the episode's own period policy_dt x (1 + loop_rate) (actuators.py:155 runs before episode_runner.py:125), not a fixed 0.020 s; the +0.75 is unexplained again. DECIDED (user, page comment): keep tick_s, implementer checks/records the real period (D27; brief task 4 updated). Pages D2, D3 corrected.
- 26 Nov, step 3b: user's memory-type mapping (sensory, working, episodic, semantic, procedural) checked per guess against the screen. Holds for A, B and mlp5. Not supported: 'mtgru lost (no episodic)' (GRU best on grip -1.44, motor -0.54), 'tcn_store won' (worst on piled), 'payload semantic' (mlp5 best -1.12). New: delays act episodic (store -2.93 vs GRU -1.10). Risk: never-forgetting stores vs mid-run grip patches (L7.6). Page D3b. Open: move payload and delays between classes.
- 26 Nov: user asked what to do about the never-forgetting store: four drafts F1 time leak, F2 distance leak, F3 reset on surprise, F4 two stores (02-s2-final-design.md, for step 6). User confused about what step 3 decides: clarified (class label per guess only).
- 26 Nov: DECIDED (user) step 3: keep the five classes as written in D3 (payload in D, delays in C); store forgetting F1-F4 to step 6 (ledger D28).
- 26 Nov: user agreed on forgetting, to be tested and trained: patches already in the worlds; F1-F4 as step 6 switches; L7.6 + a 'time since the true value changed' slice. Step 4 provisional: share of the mlp5-to-best gap per group vs theory cards: can/does on both groups lru, tcn_store, attn_full; GRUs partly on fast; h1/tcn/tok 'does not' on constants; effort not readable (gaps < 0.15 nats); events can/does not for all. Brief handoff/brief_s2_screen_slices.md for the full scoring.
- 26 Nov, user: the design session must do analysis itself on local data (no cluster), orchestrating Codex/agy to write the analysis code; only pipeline implementation and cluster work go to the implementer (memory agent-roles-split updated). Local check: s2_32k raw data 9.6 GB (16 folders) on the laptop; laptop 8 cores, 7 GB RAM, 11 GB free on /home, 5.2 GB on /. The 30 runs' prediction files are only on param.
- 26 Nov: user: do all analysis steps 1-4 need, here. Split rebuilt locally from the 16 raw folders: hash f3282695... equal to job 812102 (train 16,819, val_fit 2,103, val_score 2,102, val_heldout 3,755, test 5,255). Found: period_s differs per episode in part metadata (0.0240 s seen), confirming tick_s varies; one episode shows mass_kg 502.9 with deck_m 0.01 (to check). Codex (bili, workspace-write in experiments/s2_reference_2026-11-26) writing 6 analysis scripts: label_stats, priors, kinematic_baselines, hand_stores, ridge_baseline, time_scales.
- 26 Nov evening: step 2 computed locally (Codex scripts, experiments/s2_reference_2026-11-26/, split hash equal, row counts equal). Ridge far below the networks on every guess (obs_delay -0.02 vs -2.93); wheel odometry vx -0.56; leg formula and hand stores failed as built; no 1.5 s standstill in val_score; tick_s +0.75 = floor 1 ms above label spread 0.47 ms (ridge -0.22 with equal floors); H(p) ceilings: push 0.021, drop 0.052 (networks take ~35-38 %); nominal share 77-90 % for most constants (planned 20 %); grip barely changes within episodes (0.5 %).
- 26 Nov evening: user OK'd a read-only copy of the screen checkpoints: 30 runs x (final.pt, calibration.json, DONE.json, metrics.jsonl), 66 MB, to ~/InterIIT26/data_s2/screen_812102/ (outside the repos); all 90 hashed files equal to DONE.json. Prediction files (37 GB) not copied. Codex brief 2 (codex_brief_step4.md): repredict.py (trainer's prediction path, checked against calibration.json), slices_score.py (bootstrap, 2-SE on 3 seeds, slices by time, first event, near fall, held-out driver, time since grip/motor change), events_score.py.
- 26 Nov 19:0x: Codex step 4 scripts done; repredict check on h1_s0 passed (c_k diff 7.5e-8, logged fit gain diff 4.9e-6 nats). Full 30 runs estimated 6.4 h on laptop CPU; user wants speed: started seed 0 of all 10 arms in two parallel processes (tabs c16 fast half, c17 slow half), ETA ~1.2-1.5 h. Seeds 1-2 (for the 2-SE rule) after, or on the cluster.
- 26 Nov: user chose the implementer (GPU) for seeds 1-2 of step 4; brief handoff/brief_s2_step4_seeds12.md (+ pointer in IMPLEMENTER.md). Seed 0 keeps running here.
- 26 Nov night: step 4 results (26/30 runs): full val_score shows no piled blow-up (payload -2.3..-2.5); held-out driver: constants fail (grip +0.08..+9.15, motor > 0, obs_delay up to +4.67), fast states hold; after a grip change every arm fails (memory arms +3.7..+18.4); past 12 s long-memory arms break (obs_delay lru_wide +2.1, attn +3.1); push detected 77-84 % (held-out 56-72 %). Seeds 1-2 from implementer job 812665 (rpgpu015, 27 min).
- 26 Nov 21:30: all 30 step-4 runs done (seed 0 local, 1-2 GPU); 3-seed 2-SE wins vs h1: val_score tcn_store 45, tcn 41, tok 39, lru_wide 36; held-out tok 30, tcn 27, tcn_store 21, mlp5 20, recurrent 3-7. CORRECTION: the '>12 s break' was 7 episodes / 19 ticks (noise); all data episodes are ~12 s, so long runs are untested (L7.5). Page D4b corrected (v59).
- 26 Nov 21:35, user: how to learn physics not driver habits (small S3/S4 driver + fine-tune S2 later, or whole pipeline: for later); innovative solutions; research unseen-data and long-memory problems. Started research: Codex --search + agy neon on experiments/s2_generalisation_research_2026-11-26/prompt.md (3 problems: unseen driver, forgetting, long runs; plus fine-tune vs joint).
- 26 Nov night: research done (Codex --search; agy blocked by snap permissions). Codex agrees with Claude's answer; adds 'matched worlds' (each world driven by several drivers). 10 arXiv IDs verified. Recorded in 02-s2-final-design.md (Research section). Nothing decided.
- 26 Nov night, user ideas: (1) random moves / adversary minimising I(driver; data): reading = remove I(D;W) by matched worlds, OU action noise and mid-episode driver switches, DANN for I(D;Z); (2) mixture / multiple model / per-parameter memory / small net per parameter: per-constant stores, IMM per constant, experts per time class; (3) 12 s horizon enough for ground values (72 m at 6 m/s vs 2-26 m patches), robot values kept all run; stability past 12 s separate. Recorded in 02-s2-final-design.md. Nothing decided.
- 26 Nov night, user: train on random lengths up to 60 s. Options recorded: new 12-60 s collection, or stitch 12 s episodes with carried state (also trains forgetting at the seam); truncated BPTT keeps cost flat.
- 26 Nov night: DECIDED (user) D29: stitch the 12 s episodes into 24-60 s sequences for now. Steps 1-4 updated for it (02-s2-final-design.md: age input range, seam label, ceilings trained stitched, all constants change at seams incl. robot values = trade-off, new seam/long-run slices; 12 s screen = baseline to beat). Brief handoff/brief_s2_stitching.md + IMPLEMENTER pointer. User asked: decrease fixed info or add learning constraints? Answered: both (data first).
- 26 Nov night: DECIDED (user) D30: robot values scored only inside one episode of a stitched sequence. Explained 'stitched sampler': no new world sampling, only how existing train episodes are joined into training sequences (EpisodeSampler). Brief task 7 added.
- 26 Nov night, S2 design step 5 (size and cost): weights ~0.4 M (mlp5 0.12 M); A100 training 2-28 min per arm; one tick 0.16-1.12 ms on one laptop thread (Pi 4 assumed 4-8x slower: 0.6-9 ms; G13 to measure); attn_full grows with run length; lru still improving at the end, other late-worse curves are on the val_fit subset. Script step5_latency.py. Page D5.
- 26 Nov night: DECIDED (user) D31: keep all candidates on cost, 3x updates next, Pi check later. Starting step 6 (switch list).
- 26 Nov night, S2 design step 6 (draft): base candidates tcn_store / tcn or tok / lru_wide; model switches W1-W9 (forgetting F1/F3/F4, per-constant stores, age cap, physics inputs, driver adversary, tick_s floor, dropout); data switches for a later collection; one base = 30 runs. Open: base(s) and first-round switches.
- 26 Nov night, user asked why tcn_store+tcn, why not all in parallel, why not collect on the GPU node's CPUs during training. Answered: bases options (tcn_store+tcn same trunk +/- stores; tcn_store+lru two memory kinds; or all three); parallel is fine (one switch per run is about comparison); rpgpu009 48 CPUs / ~176 GB free / 2 GPUs; ~10k episodes in ~7 h on ~32 spare cores (E13 rate, to confirm), for the next round, after collector changes.
- 26 Nov night: DECIDED (user) D32: three bases tcn_store, tcn, lru; W1-W9; 3 seeds; parallel one-node job; round 3 data on spare CPUs. Proposed switch-to-base mapping (W1-W4 stores; lru W1 as gate floor): 23 configs x 3 seeds = 69 runs. Brief handoff/brief_s2_round2.md + IMPLEMENTER pointer.
- 26 Nov night, user: is round 2 the final training, usable by the next stages? Answer: no, round 2 is a comparison (like job 1, test plan 18); final = job 2 (step 7): chosen design on round 2+3 data, longer, sealed test opened once, exported + latency-checked, then fine-tuned on S4 rollouts later. Round 2's best checkpoints can serve as an interim S2 for building S3/S4.
- 26 Nov night, S2 design step 7 (draft): order round 2 -> round 3 (new data) -> job 2 -> L7/L8 -> S3/S4 -> L9 -> fine-tune on S4 rollouts; interim S2 = round 2's best. Job 2: winners on val_score AND held-out, all data stitched, train to a flat full val_fit curve (cap 5x), 3 seeds best or ensemble, c_k + conformal k, K1/K5 once, sealed test once, TorchScript export. L7.1-L7.7 with draft pass rules; L8 parity/latency/determinism/frame; L9 truth / belief / none. Open: thresholds, ensemble, job 2 before or after round 3.
- 26 Nov night: DECIDED (user) D33: step 7 pass rules accepted, ensemble of 3 seeds, job 2 waits for round 3. All 7 S2 design steps now decided (D24-D33).
- 26 Nov 22:30: rewrote IMPLEMENTER.md state + tasks (round 2 code, report module, user OK, round 2 job, report); new memory s2-final-design-state (shared with the deep side).
- 26 Nov 22:40: marked brief_s2_ceilings.md tasks 1, 2, 4 as done by the design session (local data); open for the implementer: task 3 (K1/K2/K5) and task 5 (report module).
- 26 Nov 22:45, user: build the report module and K1/K2/K5, put them in the work order. Done: IMPLEMENTER.md task 2 now = report module + K1/K2/K5 as flags; the 21 control runs (K1, K2 per base x 3 seeds, K5 x 3) go into the round 2 job; brief_s2_round2.md section B2 added.

## 26 Nov 2026, 23:00 — Round 2 job on two nodes, fill queue (user request)
User: run the param jobs with the GPUs maxed on 2 GPU nodes in parallel, collect data on the CPUs in parallel, and
add more useful experiments only if VRAM / RAM room is left. Before this the work order said one node, both GPUs
packed, collection on ~32 spare cores, and no listed extra experiments. Added brief_s2_round2.md section B3 and
IMPLEMENTER.md task 4: one job per node on the same pulsar_deep commit; node A tcn_store + its controls + K5, node B
tcn + lru + their controls; collection on both nodes; a fill queue (seeds 3-4 for unclear configs; tok, lru_wide,
mtgru base on stitched data; lru at 6x; 60 s long-run stress check; CPU scoring) that starts only when room is
measured and never slows a main run below 70 % or RAM above 85 %. The user may strike or reorder fill items.
- 23:10 correction (user): we have one node with two GPUs, not two nodes. B3 and task 4 rewritten for one node:
  the 90 runs split over its two GPUs, collection on its spare cores, same fill queue and limits.
- 26 Nov 23:20 (implementer): round 2 code started by bili agents in worktrees (stitching, switches, controls, collector flags, report module, node job with B3); 8 open questions in handoff/REPORTS.md.

## 26 Nov 2026, night — Stage 3 from the start: why S3 (user request)
- User: design S3 properly on the pipeline; build it on the interim S2 checkpoints while S2 finishes, then retrain or
  fine-tune S3 on the final S2. Start from: why S3, what problem, why solve it, how S3 solves it; then what S3 must be.
- Answered (draft, nothing decided), recorded in stages/03-safe-limits.md "Why S3 at all": problem = stick vs world
  (E3 caps 3.5-4.5 clean, 5.0 -> 9/29 falls, 6.0 -> 121/163; E1/E5 no policy clean at 6-7 m/s; rank 1 8.59);
  speed changes matter (Ajhithesh ramp 0/14 vs release 4/14); separate stage because limit must move with S2,
  be testable alone, and a fall costs more than a slow-down. Requirements R1-R6: speed where safe, zero falls proved,
  survive a wrong S2 (screen: held-out constants worse than prior, all arms fail after a grip change), blind-ahead
  assumption, S4 trained behind S3, S2 swappable (named heads only).
- Open for the user: does this "why" match yours; then the form question (F-a/F-b/F-c, how D19 reads for S3).
- 26 Nov night, user: "always update things based on your memory and check the implementation and all other pages
  and use the pulsar pipeline for us". Saved as memory check-all-then-pipeline-page (shared folder + design/memory copy).
  Checked: deep main 4b2aa6e, nothing for S3 in deep yet; round 2 code in progress in agent worktrees (REPORTS 23:20,
  8 open questions), nothing submitted; interim S2 today = screen job 812102 networks (30 runs). Pipeline page v67:
  Stage 3 tab gets "Why this stage exists" + series pages 1 "Why S3" (s3-why) and 2 "What S3 must get right" (s3-needs);
  limits and proof pages become 3 and 4.
- 26 Nov night, user (comment on s3-needs, R4): "like knowing the entire world in S2 and then predicting like a world
  model inside us". Answered in the thread: S2 = felt world, world model = next frames; unfelt ground needs a prior on
  change, mu_worst = (1 - Delta) mu_lb; Delta 0.5 (worlds patches) gives 10.3 m stop from 9 m/s vs 103 m. Open: A fixed
  Delta, B learned (S2 / O17). Recorded in stages/03-safe-limits.md.
- 27 Nov, user (same R4 thread): confused whether S2 or a world model is the candidate, and whether a world model
  replaces S2 work. Answered: not rivals; S2 = "what is the world now" (b_t), world model = "what next given a"
  f(b_t, a_t), needs S2 as its encoder. A world model could take over event heads (surprise residual), give a physics
  training signal against the driver shortcut, and learn Delta for R4; it cannot give named guesses with honest sigma
  (S3 needs them) nor unfelt ground. Fact: H5 next-frame head was in the first H1; off in the screen arms and round 2
  bases. Options (open): A world model later at S4/S5; B next-frame head back in S2 (one switch, round 3 or job 2);
  C replace S2 by a latent (loses D17/D24 named guesses).

## 27 Nov 2026, 04:20 — Check of the round 2 job and the orchestrator (user request)
- sacct: 812917 FAILED after 1:46 (03:00, not in REPORTS); 812919 ran 03:08-04:18 on rpgpu015, CANCELLED by the user
  after 1:09:34; nothing of ours running now (rime-nosidon on rpgpu009 untouched).
- From the orchestrator transcript: preflight passed (train 16,738, pack 24,779, split f3282695...); smoke measured
  alone speeds tcn 4.66, tcn_store 4.31, attn_full 4.59, lru 1.67 upd/s (screen: tcn 75-101) -> ~7 days for 99 runs vs
  4-day walltime. Cause: 8 stitched sequences run one at a time per update (batch 1). GPU1 idle during smoke (3 MB,
  0 %), GPU0 99 % at 21.9 of 80 GB. Collection failed every batch (0-296, 10 s each, 0 episodes):
  "--episodes must be divisible by --matched-worlds" (K = 3); not caught by the dry test, not stopped.
- Orchestrator now writes batched sequences (user picked "Write batching"), in its scratchpad worktree.
  REPORTS.md not updated since 03:00 (still says 812917 PENDING). Two old agy processes still alive on the laptop
  (since 24 and 26 Nov).

## 27 Nov 2026 — S3 from basics, chat (forked session)
- Talked through: why S3 (stick vs world; S2 already feeds S4, so the real reasons are testability, rare cases,
  uncertainty); S3 = few outputs (speed, brake/accel, turn, sideways, maybe height/mode), many reasons.
- User: braking is S3's to limit. Fall probability lives in S2 and is planned for round 3 with the other heads;
  S3 uses both physics and learned risk. (User direction; to confirm as a D-number.)
- Emin: artifact X6SpkvgGqYBbWBY6HvdTJW not readable from this account; no Emin repo or commits in energy-dust since
  24 Nov. Asked the user for a shared link or the new text.
- Note: an S2 fall head can only warn unless it takes the candidate command u as input; S2 data has c independent of w
  (D22), so fall(history, c) is learnable there.
- DECIDED (user, 27 Nov): D34 fall risk in both stages: S2 "danger now" heads in round 3; S3 head p_fall(belief, u),
  retrained on S4 rollouts. Reason: fall risk depends on the driving policy.
- 27 Nov, user: "build it" (S3). Design session writes, not codes: stages/03-s3-design.md (7 steps; inside S3 =
  physics bound -> learned risk -> pick and smooth; world model not the S3 core) and handoff/brief_s3_physics_sweeps.md
  (step 2, single-axis sims, 2 drivers, ~15,000 episodes, CPU, not to run without the user's OK).
- 27 Nov, user: add fall heads to the implementer work order for round 3. Done: IMPLEMENTER.md task 7 (fall_h05/h10 from history, masks, near-limit data check, PR-AUC / calibration / lead time / false alarms, label test). Next: S3 step by step from step 1.
- 27 Nov: S3 step 1 written (stages/03-s3-design.md): outputs = 5 caps -> governed u in frame cols 0-2 (extras open); safe rule R-a/R-b/R-c open; S2 gaps: delay not read by S3, no terrain-shape/step head, fall heads read_by S5 only, no ground-change/surprise head, grip_margin/torque_headroom only aux. fall_h05/h10 already exist as derived heads in deep.
- 27 Nov, user forwarded the implementer's W2 question (round 2 job 812964, 51/99 done; W2 1.1 upd/s vs ~22, job end
  ~09:00 without W2, ~17:00-21:00 with). Found: the W2 threshold 3/sqrt(P) is the spread of the mean, not of a new
  reading; numpy check: 10.6 resets/s, P median 4.8 (vs 3,001) with no real change; corrected test
  3 sqrt(1/w + 1/P) gives 0.27 % per tick. Written into handoff/question_w2_2026-11-27.md. Options 1-4 open (user).
- 27 Nov, DECIDED (user): "4, fixed rule" -> D34: stop the 3 W2 runs in 812964, W2 to round 3 with test
  3 sqrt(1/w + 1/P) and fast fused code tested equal; false-reset count on no-change stretches. Answer written in
  handoff/question_w2_2026-11-27.md; brief_s2_round2.md W2 line marked.
- 27 Nov: Emin's two new pages (365yVXJGRrboNyavzxK39X, LfvLRbc4wE3tDBpcnJkYCd) not readable from this account
  (not found / not shared). Checked his pasted insights: 67 % of fall flags = drove off the terrain patch, 242 upright
  runs mislabelled; real falls 1,219; outside-range failure 4.4 % vs 2.8 % inside (no edge found); pushes 80 N x 0.2 s
  = 16 N s < 23.8 N s capture impulse (= 1.04 m/s on 22.9 kg; our worlds go to 2.2 m/s = 50 N s); reverse < -0.5 m/s
  11 % falls vs 0.1 %; beyond-spec commands: tracking error 65 % (0.8 m/s sideways), 82 % (2.5 rad/s); falls predictable,
  AUC 0.947 without interactions (unlike F3v7). Implications for S3: label off-edge exits apart from falls; reverse cap
  candidate; capability caps (sideways, turn) separate from fall caps; AUC is not calibration at eps 1 %; policy-specific.
- 27 Nov: read Emin's local copies (something_nothing/Superspeed Safe Ranges.zip -> index.html + data.json, extracted
  in scratchpad; organisers Research Findings.html F1-F19). F19: superspeed composite, 52,152 runs, 97.2 % success on
  Sai-repo stage2 ranges (11/12 terrains, drop fails LB 76 %); 67 % of fall flags off_terrain; reverse < -0.5 m/s 11 %.
  F11 = same S3 design we reached (physics on conformal bounds core, learned only tightens, governor + rate limit,
  sim table for stairs/bumps, x0.7-0.8 sim-to-real). F13 adds front-lift accel g l_r/h (7.7 m/s2), rear-lift brake,
  roll-over turn v wz <= g w/(2h) = 5.5 m/s2 (binds above mu ~0.56), slope <= atan(l_r/h), self-collision-free box.
  Checks: capture impulse 23.8 N s ok (F13 says 27, inconsistent); "stage2 ranges" = Sai's repo (mu 0.4-1.2, payload
  <= 8, push 35 N), not our worlds standard; "95 % sure >= 90 %" needs >= 29 clean runs per cell, but Part 1 has 3-5
  per cell (~8 on flat) -> only reachable by pooling; off_terrain ends runs early (later falls unseen); composite is
  hand-switched (side track per D19). data.json not inspected in detail.
- 27 Nov 23:25-23:45, user: audit all code running on param_iuac (job 812964). Snapshot = local sync_stage copy
  (COMMIT equal on param: 4b2aa6e+round2-batched ea4295132ac7 + mps/probe), 280 .py files, ~35k lines; prompts in the
  session scratchpad audit/. Run 1: user cancelled (agy needed re-login; login failed, DNS write denied under bili).
  Run 2: all 6 Codex stopped at ~3 min with "usage limit", reset 28 Nov 04:28. No findings yet.
- 27 Nov, user: add all usable things + open questions to S3, review literature, say what to do now. Done: 03-s3-design.md "Taken in" (4-part S3, Emin F13 bounds, two kinds of cap, off_terrain) and "Open" Q1-Q11; physics brief sweeps 6-9 (reverse, push to 2.2 m/s, speed-up lift, roll-over) + off_terrain + long patch; task 7 off_terrain label + read_by S3.
- 27 Nov, user: plan S3 experiments in deep, Kaggle if simple; asked whether this session can orchestrate Codex. Wrote stages/03-s3-experiments.md (deep/s3 layout, S3-E1..E6, Kaggle fits the pilot, not the full run). Orchestration question answered in chat, user decides.
- 27 Nov, user: run S3 experiments in one param CPU job. Plan updated: E1 pilot -> gate -> E2 full in one 48-core job, ~10-11 h, 24 h wall, normal memory; Kaggle not needed.
- 28 Nov, user: S3 job account decided by availability; param_iuac is the default for now (pulsar_deep / pulsar_runs rules apply).
- 28 Nov, user: garuda also possible for the S3 job (64 threads, glibc 2.17 -> PRoot fallback, PBS fixes).
- 28 Nov: implementer asked 5 questions on brief_s3_physics_sweeps (motor model, nominal delay, patch, test actions, slope). Proposed answers written into the brief; wait for the user.
- 28 Nov, user: S3 sweeps use the standard S2 drivers (8 pinned in deep/data/drivers.json) and the organisers leg curve. Checked: actuators.py leg_curve = organisers formula (38.71 plateau, knee x2 / /2); wheels sim model (no organisers curve yet); braking side uses the plateau, organisers said mirror -> open. 8 drivers x 30 seeds ~ 80k eps ~ 40 h on one node -> seed count open.
- 28 Nov, DECIDED (user): leg braking side = mirrored organisers curve for the S3 sweeps (S2 round 3 open). Proposed: 3 seeds everywhere, 30 only at the edge cells; no GPU (CPU MuJoCo); garuda 4 nodes possible.
- 28 Nov, user: round 3 + S3 use the organisers leg curve mirrored for braking (IMPLEMENTER task 8); find a standard wheel curve; rewrite S3 design for review. Codex hit its usage limit; Claude searched: no public wheel curve for similar robots (Go2-W none, B2-W 50 N m / 57 rad/s only). Options W-A sim linear (roll 3.44 m/s) vs W-B leg shape scaled (roll 3.65 m/s), Q12. stages/03-s3-design.md rewritten as a review doc (sections 1-9, Q1-Q13).
- 28 Nov, user: the single review page was too little. Replaced by a 15-page series R1-R15 on the Stage 3 tab (pipeline page v70), covering all of 03-s3-design.md, one idea per page.
- 28 Nov, user: R series must follow the 7-step plan and hold all earlier ideas. Rebuilt as R1-R21 grouped Overview / Step 1-7 / Summary (added: requirements, form question vs D3/D19, interim S2, full limit list L1-L10, soft ground + CoM speed + shared bound, S5 list, sweep page, literature faults + ABS backup, Emin F10 margins, eps per run 45 %); md section 10 added; new open Q14 (heading hold) and Q15 (sweep answers).
- 28 Nov, user: run all 8 drivers (time ~10-13 h is fine). Advantages: stronger physics-vs-policy test, near-edge fall data from 8 policies for the first S3 risk head, includes the lateral specialist, per-driver edges inform S4. Brief updated; targets T1-T5 still to confirm.
- 28 Nov: organisers review meet PDF read. Recorded in sources/organiser_review_meet_2026-11-28.md with S2/S3/S4 consequences (gate before speed+COT; safe must include posture/tilt/smoothness; nosedive and derating caps; jerk limit; pushes while rolling at speed; "No stairs" ambiguous; S4 reward list).
- 28 Nov, user (account switch): use the copy https://claude.ai/artifact/XEwafukJFUA1bdpLDjSNL1 from now on. Checked:
  it is byte-equal to the last old-account version (1795807547, incl. Stage 3 R1-R21), and the local source
  reports/pipeline_explainer.html matches it except the page wrapper. All future publishes go to the new link.
- 28 Nov, user: answer the R3 comment ("everything is allowed until it is in torchscript") here and note it. Answered in
  chat: G14 allows it, so only our own D19 blocks an S3 formula layer; three readings (strict / no hand-written gait
  or switching / dropped) for the user. Noted in stages/03-s3-design.md under the form question. Not decided.
- 28 Nov, DECIDED (user): "yes reading 2,3 allowed" -> D35: hand-written formula layers allowed inside the TorchScript
  in S3, and hand-written parts allowed in other stages; D19 marked "relaxed by D35". S3 design F-a + F-b + F-c stands.
- 28 Nov, side chat (0875cfb3) relayed the user's words (~04:10): queue S3 pre-design tests on garuda; the user has an
  exam 15-18 h and reviews in the evening. Wrote handoff/brief_s3_tests.md from s3_tests_plan_2026-11-28.md (T1-T5 sim
  on garuda via PBS + udocker s2py, dark 62d9c6a, 30 eps per cell, ~7,800 eps; T6 S2 calibration of mu_hat - k sigma,
  CPU, no sim) and IMPLEMENTER task 9. Harness only (stick clamp / ramp wrapper), shared with brief_s3_physics_sweeps.
  Flagged: pinned dark_submission is f1597e3, plan names 62d9c6a (check, do not substitute). Open: T1-T3 with the 8
  drivers too; T6 now or after round 2. Nothing decided.
- 28 Nov, user (comment on S3 R6 gaps): "remember them for round 3 for S2". Recorded G1-G5 with drafts in
  stages/02-s2-final-design.md ("Round 3: gaps carried from S3"), stages/carry-forward.md (Stage 2) and memory
  s2-final-design-state. Drafts only; round 3 design not started.
- 28 Nov, user (comment on S3 R7 outputs): should S3 pass the limits (min/max, allowed caps, over a horizon) to S4,
  not just u? Answered in the thread with options A (u only), B (u + 6 caps now), C (B over a horizon now/+0.5/+1 s,
  18 inputs; future caps only from the R4 Delta), D (+ p_fall and c - u). Recorded as "Q9 detail" in
  stages/03-s3-design.md. Not decided.
- 28 Nov, DECIDED (user, comment on S3 R7 R-a): "it must be there" -> D36: R-a (no fall / leg hit within 1 s with
  p >= 1 - eps) is always in the safe rule; R-b, R-c, eps open. Page R7 marked; ledger D36; 03-s3-design.md Q2.
- 28 Nov, user (comment on S3 R7 R-b): "use mirror curves" -> R-b's braking check uses the mirrored leg curve
  (braking torque falls with joint speed); recorded in 03-s3-design.md Q2 and page R7. Whether R-b is in the rule: open.
- 28 Nov, user (comment on S3 R7 R-c): 80 % is a symbol for the sim-to-real gap; model the gap itself. Reframed R-c
  draft as tau_used <= tau_avail_lb(w) from kt / voltage / battery / measured curve / derating ranges, optionally from
  S2's motor guess (mu - k sigma); worked: kt 0.7 end -> 70 % < 80 %. Recorded in 03-s3-design.md Q2, page R7. Open.
- 28 Nov, user (Q9 thread): S4 should decide what it reads from S3. Answered: agree in part; S3 exposes all candidate
  outputs, S4 picks by ablation (A-D) and trains with that set (R5). Carried to Stage 4; proposal, not decided.
- 28 Nov, user (Q9 thread): how is S3's job decided then? Answered: S3's contract is u satisfying the safe rule (D36),
  judged on its own tests with a stand-in S4 (safety within eps, u / v_edge for speed, caps vs measured edges); the
  caps / p_fall are by-products; then the S3 -> S4 -> re-measure -> adjust loop. Draft in 03-s3-design.md.
- 28 Nov, user (R6 gaps thread): how to choose class / network for the new heads and make sure they pass in round 3.
  Answered: class from measured T_auto and event rate (D28); no new network (round 2 winners); pre-checks (labels,
  K1/K5 ceiling); D33 pass rules + no-harm check on old heads; fallback to "unknown". Found: no step / roughness /
  terrain-class label in per-tick truth while round 3 collection runs; IMPLEMENTER task 10 (check only). Draft.
- 28 Nov, user (R6 gaps thread): "make a plan and add in the stage for design review during round 3 design". Added
  Stage 2 page D8 "Round 3 review: the five gaps S3 found" (gaps, draft fixes and classes, plan a-g, ceiling check
  first, two open items). Plan, not decided.
- 28 Nov, user (comment on S3 R10): give the speed-up / braking / turn limits to S4 as inputs too? Answered: these are
  a_accel_max, a_brake_max and the turn cap (v w)_max, part of Q9 option B; S4's ablation decides (carried to Stage 4).
  Noted why they may help S4 most (lean before a brake, bank in a turn) and that u's ramp shows only the current
  decel, not the allowed maximum. No new decision.
- 28 Nov, DECIDED (user, comment on S3 R13 wheels): "use the difficult one for now" -> D37: wheel curve W-A (the sim's
  straight line, harder than W-B); no code change. Page R13 marked; ledger; 03-s3-design.md Q12.
- 28 Nov, user (R13 thread): keep the wheel choice in memory to change later. Saved memory wheel-curve-choice (W-A now, W-B alternative, revisit triggers, what a change touches).
- 28 Nov, user (comment on S3 R16): how are k and Delta computed? Answered (split conformal k on calibration episodes, n counted in episodes; Delta fixed / measured / learned; worked 11.5 m stop). Recorded in 03-s3-design.md.
- 28 Nov, DECIDED (user, R16 thread): D38 - k by split conformal (per head, episodes, per slice), Delta 0.5 fixed for now; after S2 round 3 learn Delta from S2 and recalibrate k. Page R16, ledger, 03-s3-design.md, round 3 notes.
- 28 Nov, DECIDED (user, R17 thread): D39 - the three risk-head fixes (ensemble + spread, monotone in speed, low-tail calibration) are requirements for S2 fall heads and S3 p_fall. Page R17, ledger, 03-s3-design.md, round 3 notes.
- 28 Nov, user (R17 thread): only learned risk or more learned parts? Answered with candidates L-a..L-e (cap correction tighten-only, edge regression, terrain caps, Delta, governor rate) and guards; recorded as Q14 in 03-s3-design.md. Open.
- 28 Nov, DECIDED (user, R17 thread): D40 - log the learned S3 candidates (labels from todays policies), test them in the S3 experiments, train the useful ones together with S4 by backprop; guards kept. brief_s3_tests.md gets a data-reuse note.
- 28 Nov, user (comment on S3 R18): what exactly is the governor? Answered in the thread (last step of S3, moves u toward c by the largest safe step; worked release from 6 m/s: 0.072 m/s per tick, 1.67 s; kappa, hysteresis, reopen). Page R18 gets the plain-words line and the worked example.
- 28 Nov, user (R18 thread): decide the governor details after the experiment? Answered: yes, T1-T5 do not use it; T2 gives the ramp rates; set hysteresis / reopen from T2 + S3-E6; must be fixed before S4 trains behind S3. Noted under Q10.
- 28 Nov, side chat, user: review-meet PDF -> details of what to minimise for sim-to-real and what S3 must add.
  Answered with a metric per "not accepted" item and S3 additions (jerk-limited governor, nosedive brake cap, lateral
  lean cap, deadband/stance flag, reachable-speed cap, derating margin, post-push hold, range clamp). Appended to
  sources/organiser_review_meet_2026-11-28.md. Thresholds and geometry values open; nothing decided.
- 28 Nov, side chat (0875cfb3), user approved "Yes, add them": gate metrics added to the per-episode CSV in handoff/brief_s3_tests.md (smoothness, command steps, height, tilt / nosedive, hip-side, wheel placement, FK self-collision margin, effort, COT, derating share, zero-command drift, tracking). Data only, no thresholds; episodes not lengthened.
- 28 Nov, side chat (0875cfb3), user chose option 2: every S3 test episode gets a 10 s zero-command standstill (stop ramp at 2 m/s2 first if moving); drift measured there; phase field so stop-ramp / standstill falls are not test falls; size note: ~20-26 s episodes, ~1.8-2.2x simulated time. brief_s3_tests.md updated.
- 28 Nov, side chat summary (0875cfb3, ~04-05 h): user has an exam 15-18 h, S3 review ~19:30, wants only the open
  questions in order. Wrote stages/03-s3-review-agenda-2026-11-28.md (10 items after D35-D40). Brought the review-meet
  S3 additions A1-A8 (jerk-limited governor, nosedive / front-lift caps, lateral lean cap, deadband + stand flag, cap at
  reachable speed, torque margin both policies, hold after a push, declared-range clamp) into 03-s3-design.md as drafts.
  Organiser question logged: does "No stairs" mean no stair test or no pushes on stairs (sets Q8 priority). Audit:
  no findings; the old scratchpad audit/ folder is gone (checked), prompts to rebuild when asked.
- 28 Nov, user (chat, with the review-meet PDF): T1-T3 with all 8 drivers -> D41 (brief_s3_tests.md updated: shared
  grid with sweeps 1-5, seed plan 30 vs 3 + 30 open, ~59k vs ~22k episodes); details on what to keep small for
  sim-to-real and what S3 adds -> pipeline page S3 R22 (12 things to keep small, metric, owner) and R23 (A1-A8,
  worked: one-tick jump = 200 m/s2; lean cap at 10 deg = 1.73 m/s2); S4 gets every S3 output for now -> D42 (~33
  numbers; page R7, 03-s3-design.md, carry-forward Stage 4, IMPLEMENTER design-state note); PIPELINE.md update note;
  organiser question on "No stairs" drafted in stages/organiser-questions.md (user posts it).
- 28 Nov, user (comment on S3 R21): does not remember what was answered; open items need detail. Rebuilt R21 (decided table with D-numbers; 13 open items with choices and worked numbers, in review order); agenda file updated; learned-parts item renumbered Q14 -> Q16 (page Q14 = heading hold) in 03-s3-design.md, ledger D40, brief.
- 28 Nov, user (R21 item 1): R-b / R-c decided by the experiment now. brief_s3_tests.md gets a "Safe-rule check from the same episodes" section (no extra runs); page R21 item 1 marked; 03-s3-design.md Q2.
- 28 Nov, DECIDED (user, R21 item 2: "yes add"): D43 - "safe" includes the gate items (height band, lean, self-collision gap, smoothness) on top of no fall / leg hit; thresholds from data; risk-head labels extended. Ledger, page R21 / R23, 03-s3-design.md.
- 28 Nov, DECIDED (user, R21 item 3: "per sec"): D44 - eps per second; value open (0.1 %/s -> 1.2 % per 100 m run at 8 m/s). Ledger, page R21, 03-s3-design.md.
- 28 Nov, DECIDED (user, R21 item 4): D45 - safety factor s not a fixed 0.8; measured per cap from T1-T5 (formula error only, capped at 1.0); k and Delta cover the other sources; speed cost reported. Ledger, page R21, 03-s3-design.md.
- 28 Nov, DECIDED (user, R21 item 5: "yes add"): D46 - all review-meet additions A1-A8 go into S3; numbers open; A6 cap in, R-c in the safe rule still by experiment. Ledger, page R21 / R23, 03-s3-design.md, IMPLEMENTER design-state note (D43-D46).
- 28 Nov, DECIDED (user, R21 item 6): D47 - heading hold in S3 as a limited PI (start k 1.0, ki 0.25, cap 0.6 rad/s) for now; S4 still learns yaw; compare in tests. Ledger, page R21, 03-s3-design.md.
- 28 Nov, DECIDED (user, R21 item 7): D48 - mode hint as soft scores (roll / step / stair) that S4 learns to use; no forced mode; stair score needs round 3 terrain heads. Ledger, page R21, 03-s3-design.md.
- 28 Nov, DECIDED (user, R21 item 8): D49 - S3 safe mode when S2 looks unreliable (careful caps, ramp down, hysteresis), safe_mode flag + reason to S4 (D42 list ~35). Ledger, page R21, 03-s3-design.md.
- 28 Nov, DECIDED (user, R21 item 9): D50 - no full torque saturation in either policy; margin idea for both; so R-c is in the safe rule, tests set its size; R-b still by experiment. Ledger, page R21, 03-s3-design.md.
- 28 Nov, user (R21 item 10): Q16 first learned part decided during / after the tests. Page R21, 03-s3-design.md.
- 28 Nov, user (R21 item 11): what is Q15? Explained in the thread: the 4 proposed test-setup answers (delays 0 except delay sweep, 200 m plane / 150 m slope patch, release / ramp / push definitions, tilted ground); waiting for a yes.
- 28 Nov, user (R21 item 10 thread): test the learned candidates during the experiment. Protocol drafted in 03-s3-design.md (leave-one-driver-out, coverage then speed, conformalised quantile regression, counterfactual replay, per-candidate data, extrapolation guard).
- 28 Nov, user (R21 item 11): why 0 ms delay? Answered: options A 0 ms / B realistic fixed nominal (legs 20, wheels 10, obs 10 ms) / C both; delay sweep to vary command and observation delay; proposal B; waiting for the user. 03-s3-design.md Q15.
- 28 Nov, user (R21 item 10 thread): "plan it in the tests" -> T7 learned-candidate check added to brief_s3_tests.md (CPU analysis after T1-T5: leave-one-driver-out, 99 % coverage then speed, CQR, counterfactual replay, L-e from T2, L-d from T4, extrapolation guard); IMPLEMENTER task 9 order updated.
- 28 Nov, DECIDED (user, R21 item 11: "test for B and C"): D51 - T1-T3 at 0 ms and realistic nominal delay, 2-D delay sweep; brief size ~2.15x (3+30: ~45k eps ~17 h; 30 everywhere ~125k ~43 h). Ledger, brief, 03-s3-design.md.
- 28 Nov, user (R21 item 12): "all the 9 drivers with superspeed" -> T1-T3 on all 9 policies (8 pinned incl. superspeed and dark f1597e3, plus dark 62d9c6a): both dark commits run. Seed plan and T6 timing still open.
- 28 Nov, DECIDED (user, R21 item 13): D52 - stairs not tested; keep stair worlds and the stair score only while cheap, drop if hard in S4; steps / curbs / obstacles stay. Organiser question not asked. Ledger, page R21, carry-forward, 03-s3-design.md.
- 28 Nov, user: "are we done with the S3 experimentation part? make files and plans for the implementer, exact and
  deeper, forget nothing"; and target the same quality in less time (5-6 h / 10 h / 12-15 h). Wrote
  handoff/brief_s3_tests.md v2 (v1 kept): T1-T8 (physics sweeps absorbed; sweeps 6-9 = T8), 9 policies, nominal world,
  episode timeline with phases and standstill, exact grids (~454 + ~121 cells per policy, +60 for dark 62d9c6a),
  adaptive edge search (coarse 3 seeds, early stop, monotone pruning + 10 % audit, 30-seed confirmation, bisection),
  budget planner P1-P6 and tiers A / B / C (quality of each reported edge unchanged; lower tiers drop coverage), full
  per-episode record, comparison formulas + G0 geometry, code layout and tests, robustness / stop rules, order of work,
  report format; open: tier, Q15 set-up, T6 checkpoints. IMPLEMENTER task 9 rewritten; physics-sweeps brief marked
  absorbed.
- 28 Nov, user: "Start building" (task 9). The implementer (VS Code bili claude in deep) is not reachable from this session (not in ListAgents); gave the user the start message to paste there.
- 28 Nov, user: add a Stage 2 sub-page with the round 2 results (REPORTS 28 Nov 21:15). Added s2-r2res after D8 (base gains, 3-seed wins, notes, dashboard link https://claude.ai/artifact/822EXMbrVVZiZhkBRpKkXK); numbers checked against REPORTS.
- 28 Nov, user: mass bug first. Read-only check on s2_32k: 10,624 / 30,034 (35.4 %) wrong mass (43.5 kg to 3.2e18, tied to terrain); used in push force (1,770 pushed wrong-mass episodes, falls within 1 s of a push 24.6 % vs 9.7 %) and the resistance labels drag term (missing up to 0.044 at 8 m/s). Options A relabel / B mask after push / C drop / D recollect; round 3 data not checked. Recorded in 02-s2-final-design.md and experiments/s2_mass_bug_2026-11-28/.
- 28 Nov, DECIDED (user): D53 mass bug fix A + C (relabel resistance everywhere; drop wrong-mass pushed episodes); brief handoff/brief_s2_mass_fix.md, IMPLEMENTER task 11; round 3 data checked first in a param CPU job.

## 28 Nov 2026, 23:30 — Round 2 in full on the pipeline page (user request)
- User: the page (new account copy XEwafukJFUA1bdpLDjSNL1) must show every loss and metric of the 96 + 6 runs, not a
  summary. Built tools/r2_results_data.py (reads report/runs + fill_runs + job/wins + job/pairwise) -> reports/data/
  r2_meta.json + r2_<split>.json (seed means and spreads; 4 splits x 34 arms x 30 slices x 53 heads x gain, model
  loss, prior loss, R2, coverage 1 sigma, PR-AUC; c_k; events; all run rows; wins/losses per family).
- Page v26: five sub-pages under R2 (s2-rx1..rx5): runs, head x metric explorer, slices, events, wins. Loss rule
  for wins page: all 3 seeds' 95 % interval above 0 (mirrors the job's win rule; may differ by 1-2 from summary.txt).
- Found while building: 58 of 102 runs end > 0.5 nats above their best checkpoint (lru 30/33, lru_wide 3/3,
  tcn_store 16/36, tcn 9/27, attn_full 0/3); lru best checkpoints at a median 38 % of training. Scores use the best
  checkpoint, so results stand, but late-training instability is real (lr / clipping question for job 2).
- Not checked in a browser: this account's browser pane is not signed in; JS syntax checked with node.
- 28 Nov, user: deep dive run by run, page by page, explaining every metric. Page s2-run1 (v27): tcn_store base s0.
  Found: gain is fooled by spiky labels (slope 0 in 79 % of ticks, payload 0 in 90 %, grip 0.8 in 78 %): slope gain
  -3.09 with R2 0.001, payload -2.35 with R2 0.02; world constants worse than the prior on the unseen driver (grip
  +0.52, R2 -0.76; stickiness +1.59); constant sigmas too wide (coverage 0.87-0.97); drops found 29 % on unseen driver.
- 29 Nov, user: analyse all networks and say how to design the final round 3 (2-3 networks, not a hard cap). Analysis in experiments/s2_round2_2026-11-27/analysis_design_2026-11-29.*; findings: late divergence in every run caused by spike labels (payload, stickiness, air_drag, battery_r, tick_s ~88-98 % at one value) under Gaussian heads; per-head report numbers are final-checkpoint; tcn / tcn_store best on unseen driver, lru unstable / over-sure but best on delays; W4 and W9 help the unseen driver; long runs stable. Proposal: fixes (two-part heads, sigma floor, loss clip, LR decay, D53, G1, G4, fall heads), step 0 check, N1 tcn_store+W4, N2 tcn+W9, N3 tcn_store+W4+W2fixed, 3 seeds each. Recorded in 02-s2-final-design.md. Not decided.
- 29 Nov, DECIDED (user): D54 - round 3 = fixes F1-F7, step 0 check, N1 tcn_store+W4, N2 tcn+W9, N3 tcn_store+W4+W2 fixed, 3 seeds, K2 per config, K1 on N1; brief handoff/brief_s2_round3.md, IMPLEMENTER task 12 (after tasks 11, 7, 10).
- 29 Nov, user: "lru + tcs + tcn what about?" Answered: lru collapse likely the same spike-label bug; options (a) lru in step 0, N4 if it passes; (b) combine at the output in job 2 (per-head selection / 3-architecture ensemble); (c) hybrid net (risky). Not decided.
- 29 Nov, DECIDED (user): D55 - lru + W5b in step 0; N4 if it passes (also c_k p90 <= 1.5); job 2 may combine at the output; best-checkpoint predictions saved. Brief, ledger, IMPLEMENTER task 12, page R3 updated.
- 29 Nov, user: how accurate is every predicted value over the 96 runs? Built accuracy_per_head (R2, RMSE estimate, 1-sigma coverage, PR-AUC; known vs unseen driver). Found: slope / side_slope R2 = 0.00 in all tcn / tcn_store runs despite -3 nats gain (suspected scoring / wiring bug) -> IMPLEMENTER task 13; grip -1.0 R2 on the unseen driver; payload flips by seed. Recorded in 02-s2-final-design.md.

## 29 Nov 2026 — slope check first; CPU job under pulsar
- User: "Yes, check first" → task 13 (slope R2 = 0 in tcn / tcn_store) runs before round 3 trains. IMPLEMENTER task 13
  now says so; round 3 jobs 814190 (held) and 814191 (dependency) on param_iuac stay held until 13 reports.
- Design clue added to task 13: tcn_store_base_s0 slope R2 0.001 in every slice, coverage 0.86, gain -3.09 (lru -3.12,
  R2 0.50); slope 79 % at 0. Reading: mu nearly constant, gain from sigma on the spike. Not yet confirmed (needs the
  predictions).
- User asked what ran for ~1 h on CPU under pulsar: param_iuac job 814186 `pulsar_s2_mass_fix` (task 11, 48 CPUs,
  rpcn421, 04:11, 55 min, COMPLETED); 814185 was its cancelled first try (wrong mass formula). Nothing pulsar runs now.

## 29 Nov 2026 — are these the last S2 / S3 runs? S4 opened
- Status read: param_iuac 814208 `pulsar_s2_round3` running on rpgpu015 since 06:41 (second swap 14:28, ~7 h work
  left, walltime 06:36 30 Nov); garuda 5438 `s3_tests` (P1-P5, 2 nodes x 96 cores) since ~14:45, ETA 17:00-17:45.
  No task 13 (slope) report yet.
- Answer: neither is the last run. S2: report rebuild, job 2 (final S2), likely a refit on S4 rollouts. S3: T6, T7,
  k / Delta on final S2, learned parts relabelled on S4 rollouts, final tests with S4.
- S4 opened: `stages/04-move.md` (why, problem, inputs / outputs, draft R1-R7, open Q1-Q9). Nothing decided.

## 29 Nov 2026 — endterm guidelines; Q1 settled; S4-0 policy review added
- User: Q1 settled — anything inside one TorchScript (D56). Start S4 from Q2, but first review every team policy
  line by line (user, Sai, Ajhithesh, Deepak, Rudraneel, Parth; Sai's beta8 and Deepak's stable_mk7 are new).
- Read the endterm guidelines PDF: real dash 60 %, hidden sim 25 %; gains fixed; reproducible fork; licences;
  250 N push, 10 kg payload with CoM +-7 / +14 cm. Consequences written in stages/04-move.md.
- Repo map and review template written (stages/04-move.md, "S4-0"). The user's question list for after Q2 recorded.
- Review not started: needs the user's OK on sending team code to Codex / agy and on the run plan.
- User (29 Nov): "switching is allowed but switching between two separate torchscripts is not" -> D56 note updated.
  User also allowed Claude helpers in parallel for time and quality: used to check the Codex reviews against source.
- Review run started 15:16: Codex read-only on cleaned copies (organiser URDF, meshes, robot XML, evaluator removed;
  nime-chronicles repos not included, owner unanswered), 4 terminal tabs; agy neon literature prompt in a 5th tab.
- agy failed (not logged in: "authentication timed out"). User: replace agy with Claude or Codex for now. Literature
  now = Claude helper with web search + Codex --search (tab "literature codex"); review checks = Claude helpers.
- Claude literature helper done: literature/claude_lit.md (10 questions, 3 candidate designs A PPO+CaT, B FastSAC,
  C teacher -> DAgger student with expert mixture; 55 sources with licences; HIMLoco code is CC BY-NC-SA). Not yet
  cross-checked against Codex's search answer.
- User: no second full pass on the same repos; split the work. Six queued repos moved from Codex to 3 Claude helpers
  (dark_62d9c6a + stage2-policy; thou_shall_move_laterally + s2r_main; saipipeline1 + quadruped-1106-submission),
  output in claude/. Codex keeps 8 (hybrid_gait, stable_mk7 done ~15:40; s2r_beta8, deepak_HIM-PPO, RMA,
  sim2real-policy, part_train, train_fast). Claude design session spot-checks only the main bugs and claims.
- User on literature: S2-only vs S2+raw history will be tested (D57); world models: keep the useful parts; teacher-
  student possible but design all architectures first (major policies were plain MLPs). User is fixing agy.
- Codex hit its usage limit at 15:35 (reset 20:16): beta8, part_train, train_fast failed; RMA / HIM / codex
  literature stopped. All remaining repos moved to 3 more Claude helpers (s2r_beta8 + deepak_HIM-PPO; RMA +
  sim2real-policy; part_train + train_fast). Codex finished hybrid_gait and stable_mk7.
- User: check what was trained on param (weights, updates, policies, rewards). param_iuac: pulsar_1xxx = S2 collection
  jobs (no weights); pulsar_50xx = GPU_Runner policy jobs t18-sf-b1..3, t18-rc-b1..3 (+ eval jobs), 21-22 Nov.
- 15:40: all 6 Claude review helpers stopped on the Claude session limit (reset 18:50 IST). User: "Try again" ->
  all 6 resumed from their saved state. Param run code/configs/logs copied (no weights) to the scratchpad
  (param_runs/iuac: pulsar_5016-5029 t18 jobs + evals; param_runs/own: ball, bench, board, cand, es, ev, gate,
  sprint, early Nov); their review waits until the helpers run again.
- agy back (user). Used now: literature second opinion (neon, tab "literature agy 2") and the param-run review, 3 packs
  in parallel (neon, tab "param runs agy"): t18-sf (18 arms, part_train code, 21 Nov), t18-rc (C_full / C_field /
  C_nostairs), own PARAM early-Nov runs (bench, gate, board, es, ev, ball, cand, sprint). First fact: every t18 run
  fails the team gate (4-21 falls of 23 scenarios), top 3.2-5.7 m/s; best dash 17.4 s (C_full_s2).
- Claude review helpers resumed fine (dark_62d9c6a.md written).
- User: knowing they failed is not enough, find why, with maths. t18 analysis (param/analyse_t18.py, t18_why.md):
  falls only at push 1.5-2 m/s and 2 m drop (beyond rule: every gate fails there), slopes 20-25 deg, 5-8 cm stairs;
  falls are sideways rolls (roll 56 vs 7 deg, r 0.79); calf at its joint limit in ~90 % of all trials; 9/18 runs never
  start the standing dash; arms not distinguishable at 3 seeds.
- Reviews done so far: Codex hybrid_gait, stable_mk7; Claude dark_62d9c6a (FINDING: submitted deploy.yaml kd
  1.15/0.2/0.05/0.9 vs organiser 1.0/1.0/1.0/0.5, verified by design session), stage2-policy, saipipeline1,
  quadruped-1106 (wheel kd 0.6), s2r_beta8, deepak_HIM-PPO. Running: RMA + sim2real-policy, part_train + train_fast,
  lateral + s2r_main; agy literature and agy param packs.
- agy param reviews done (agy_t18-sf/rc, agy_own_param). Own PARAM best line was multi-teacher DAgger (dag4C_r8: 0 falls,
  0/8 switch, 6.89 m/s, gate pass) but payload 5/6 falls and -22 m dash drift (verified in summary.json);
  own_param_summary.md. agy literature second opinion done (literature/agy_lit.md).
- Claude reviews done: thou_shall_move_laterally (RMA + trot overlay; phase not integrated; wheel clip 36 rad/s caps
  ~3.1 m/s; reuse its DR set and lateral/yaw rewards) and s2r_main (2 MLPs + ~1,300-line state machine; a smooth ramp
  latches dash mode and rewrites the command to >= 5.15 m/s; beta8 NOTES.md:5 quotes an organiser line allowing
  in-file switching, matching the user's reading). Waiting: RMA + sim2real-policy, part_train + train_fast.
- User on Q2: distillation only teaches what the teacher knows; we need emergent behaviour; distillation alone is not
  the method. Recorded as draft R8 in stages/04-move.md. Literature helper asked for "Q11 beyond the teacher".
- Claude reviews done: part_train (C_field_s0: MLP residual on CPG + heading hold; no reset between rollouts -> next
  run starts with speed ref 1.15 m/s; heading hold on at deploy, off in training; launch cap trusts wheel speed) and
  train_fast (s-f12-b: same, worse reset: next run starts at 7.95 m/s ref; 10 s episodes, no termination penalty).
  Waiting: RMA + sim2real-policy; literature Q11.
- User: main focus = emergent properties for robustness; which properties, can we define them, how to train.
  Draft P1-P12 table + training mapping written in stages/04-move.md (define WHAT, not HOW). Nothing decided.
- All 14 repo reviews done (Codex 2, Claude 12) + param analyses + literature (Q1-Q11). Index and cross-cutting
  findings: experiments/s4_policy_review_2026-11-29/INDEX.md. Key claims spot-checked by the design session: dark kd,
  own-PARAM dag4C_r8 numbers, t18 eval numbers (own script). Other review claims not yet re-checked line by line.
- User: full behaviour list (turns, vy, reverse, pushes, fall sense, terrain, trot / gallop smooth for CoT, pose and
  velocity commands, dog-like) + all review-meet params + predict the organisers' ~100-test. B1-B18 and the prediction
  (from the public evaluator battery and metrics, with probabilities) written in stages/04-move.md. Correction: the
  organisers said on 14 Nov kp / kd MAY change (wheel kd <= 1.5) but the final eval uses the official actuator config
  by default; so the dark kd is a mismatch risk, not clearly a rule break. User: put all of this on the Pipeline page.
- agy behaviour list merged as B19-B33 (forgotten behaviours) in stages/04-move.md.
- Pipeline page v31 (XEwafukJFUA1bdpLDjSNL1): Stage 4 tab enabled with 9 pages (rules, reviews, param failures,
  properties P1-P12, behaviours B1-B33, organiser test guess, beyond the teacher, literature, decided / open).
- CORRECTION: "9/18 t18 runs never start the dash" was wrong; the suite commanded them at their mrs 0.25-0.5 m/s
  (fallback bug mrs 0 -> 8 m/s). Verified in eval logs (command_mode mrs; go_speed_mps). Found via agy's review.
- Verified agy finding: t18 training has self-collision physically off (robot geoms contype 1 / conaffinity 0).
- User: publish the reports as artifacts. All 22 report files read in full first (rule for files not written by the
  design session); new artifact "S4 Review Reports" https://claude.ai/artifact/JiRaoxDf8ckrkuxy4rqNNz (source
  reports/s4_reviews.html, builder tools/build_s4_reports.py), with a notes box (gains nuance, D56 switching, agy
  literature from memory). Linked from Pipeline page v32 (S4 reviews page); v32 also carries the t18 correction.
- Q2 options laid out in stages/04-move.md (Q2a-Q2f + draft experiment shape). Nothing decided.
- Comments on Pipeline page: (1) size cap: answered (14 Nov "actor ~1 M, to be tested" vs endterm "to be announced");
  page line updated; draft working rule + organiser question added (not decided). (2) delays in S1-S3: answered
  (D11 training delays, D14 timing cases, S2 delay heads read by S3, D51 S3 tests at 0 and realistic delay + 2-D sweep).
- User comment: goal = most robust, general policy; optimise on all, not on the measured list. Draft R9 in stages/04-move.md; page note added (v34).
- User: memory reset problem (deepak_him_ppo GRU state carried between S3 episodes). Proposal written: stages/memory-reset.md (harness H1-H3, design M1-M4, washout test). Nothing decided.
- 29 Nov, account switch (limits): republished on this account from the local sources: Pulsar Pipeline
  https://claude.ai/artifact/5AiJazUyGMd4Ry3ddQSeyv (= v34 content + S4 link fix) and S4 Review Reports
  https://claude.ai/artifact/5hEKcdkgTywgUU2tsUTihy. Old account links (XEwafukJ, JiRaox, 822EXM dashboard) do not open
  here; Mm2u (27 Nov copy on this account) left as is. Round 2 dashboard link on the page marked "opens only on the other account".
- Comment on P1-P3: user wants the hard limits learned explicitly; draft options added (page + stages/04-move.md).
- D58 (user): S4 learns hard limits explicitly with all three: cost critic per limit, violation-prediction aux heads, margins as inputs. Page, ledger, 04-move updated.
- Comment: reward or input per property? Draft mapping table added to Properties page and 04-move.md.
- Comment on P10: guarantee draft (construction, reset on backfill + leak, chained training, export test) added to page and 04-move.md.
- Comment on P12: distribution reporting added (page + 04-move.md).
- Comment: 'optimises on cost?' answered: CMDP max reward s.t. cost budgets (Lagrangian); equations added under D58 on the page.
- Comment on behaviours: learning channels per behaviour + 'behaviours as constraints with a scheduler' draft added (page + 04-move).
- Comment: how to guarantee behaviours: hard-by-construction vs statistical bounds, release gate, falsification (page + 04-move).
- D59 (user, 'agreed for now'): behaviour learning channels + constraint scheduler + guarantee plan. Page headings marked, ledger row added.

## 30 Nov 2026, 01:31: organiser updates (logged, nothing decided)

- User pasted the thread status and the rules now in force. Written to
  `sources/organiser_status_2026-11-30.md`. Ledger G21–G27. Questions that are still open are listed in
  `stages/organiser-questions.md`. No team choice was made.
- What changed against the 18 Nov and 28 Nov notes: eval is 100+ scenarios per team (up from 8), daily, and uses
  only the measured leg curve (Aerofreak, 23 Nov). Braking is that curve flipped (29 Nov, 12:32pm), so the
  review-meet "flip for now" is confirmed. Hardware dash is a 100 m track with no FPV camera. A policy size cap
  is still coming; distilling down is described as quick. Self-collision is still actual contact only; a minimum
  gap may be added. Slight jerkiness is tolerated only at very high speed. Front wheels stay under the front of
  the body. vy matters for kick recovery.
- Team thread: Aerofreak asked on 29 Nov for videos of the policy in different situations. Xing-A posted 7 videos
  of the latest policy in IIT_5709 at 8:24pm. No reply. Nothing else entered the thread from 22 to 28 Nov.
- Still open with the organisers: leaderboard with comments (promised Sunday evening, not up by 23:00 on 29 Nov;
  last board is 21 Nov), codebase update time ("Unknown, the code is running"), wheel torque curve, detailed
  observation doc, L's request to put the actuator curves in the code, whether the final logs folder must hold
  every log (LunarForge: 100–150 GB compressed), and the submission date (Bob: "very close" only).

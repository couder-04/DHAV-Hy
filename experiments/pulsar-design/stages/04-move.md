# Stage 4 — Move (opened 29 Nov 2026)

Design session draft. Nothing here is decided; the user decides after discussion and an experiment.

## Why S4 at all
S1, S2 and S3 only look and advise. S1 builds the history, S2 guesses the world (57 guesses, mu and sigma), S3 says
how fast and how hard it is safe to go (u and ~33 numbers, D42). None of them moves a joint. S4 is the only part that
turns all of this into the 16 joint targets every 20 ms. The score is earned or lost here.

## The problem S4 must solve
- The final score: a stability and deployability check in sim comes first. Only policies that pass are ranked,
  by top speed and COT (battery power on the real robot). Organisers, 30 Nov: do not worry about the rubric;
  be stable and smooth, then push speed and COT. Leaderboard 21 Nov: we are 8th at 7.28 m/s; top 8.59. That
  board was still the last posted one at 23:00 on 29 Nov. Eval is now 100+ scenarios per team, daily, on the
  real speed-torque curve (sources/organiser_status_2026-11-30.md).
- The final test is a football field: grass, mud (sticky), sand, sinkage (as parameter ranges).
- Today's policies reach speed by habits that fail somewhere: they do not know the world they are in. S4 gets the
  world (S2) and the safe request (S3) as inputs, so one policy can go fast where it is safe and careful where not.

## What S4 gets and gives
- In: the history (S1, 60 numbers per frame), the S2 belief (mu, sigma, p per guess), the S3 outputs (D42, ~33-35:
  u, caps now and over 1 s, torque margin, risk, c - u, stand / push-hold flags, mode scores, safe-mode flag).
- Out: 16 joint targets (12 leg + 4 wheels), then S5 guards them.
- Limits: about 1 M parameters (organisers), one TorchScript file, 20 ms per tick, no reset between rollouts.

## Draft requirements (from carry-forward and the review meet)
| # | S4 must | Source |
|---|---|---|
| R1 | follow u on vx, vy, wz | pipeline table |
| R2 | 0 falls, 0 leg hits on every world, with pushes, slips, stumbles (recovery is part of S4) | zero-falls rule |
| R3 | the gate items: height near stance, hip-side near 0, wheels under the front, no hip spread, smooth joints, stance hold at zero command, yaw at high friction, self-collision margin, COT from battery power | review meet 28 Nov |
| R4 | survive delays, +-30 % period jitter, evaluator noise; detect a new episode itself | s1-rate, s2-code |
| R5 | be trained with S2 and S3 in the loop, exactly as deployed (their errors included) | S3 R5, D42 |
| R6 | two versions: hardware limit and sim-to-real margin; no full saturation as a habit | redesign 14 Nov, D50 |
| R7 | choose the gait (roll, step, stair) using the S3 mode scores; stairs low priority | D48, D52 |

## Open questions (for the user; order to be chosen)
- Q1 SETTLED (user, 29 Nov, D56): anything is allowed inside the single TorchScript (several networks, switches,
  hand-written parts). User's reading of the guidelines (29 Nov): switching inside the one file is allowed; what is
  not allowed is switching between two separate TorchScript files during a run.
- Q2 How to train: PPO from scratch, warm start from today's best, teacher-student (teacher sees the true world,
  student sees S2), or distil the 9 policies?
- Q3 What S4 reads from S3: sets A-D ablation (D42 = all for now).
- Q4 S2 in the loop: S2 learned from the 9 old policies' driving. S4 drives differently, so S2's inputs shift.
  Frozen S2, S2 fine-tuned on S4 rollouts, or trained together?
- Q5 Action form: joint targets directly, or a residual on a gait generator (as in the 21 Nov submission); PD gains.
- Q6 Rewards and curriculum (carry-forward list: CoM speed bonus, wheel pre-spin, slip-braking, FK self-collision
  termination, phase-conflict fades, ...).
- Q7 Worlds: football-field terrains, pushes, stairs only if cheap.
- Q8 Where and how fast it trains (simulator, GPUs), and the pass rule / test ladder.
- Q9 After S4: S2 and S3 are re-checked and refit on S4's own driving (see "More runs" below).

## More runs for S2 and S3 (answer to the user, 29 Nov)
- S2: round 3 (param 814208) is a comparison, not the final S2. Still to come: report rebuild (CPU), job 2 (final S2:
  chosen config(s), ensemble of 3, conformal k, sealed test once, TorchScript; may reuse round 3 checkpoints), and
  likely a refit on S4 rollouts (Q4). Task 13 (slope R2 = 0) has no report yet; if the fault is in training, the
  slope heads of round 3 are affected.
- S3: garuda 5438 measures the edges of today's 9 policies. Still to come: T6 (conformal k on S2, CPU), T7 + the
  safe-rule check (CPU), k and Delta again on the final S2, and the learned parts (risk head, L-a..L-e) relabelled on
  S4's own rollouts, because S4's edges are not today's policies' edges. Final S3 tests run with S4.

## Endterm guidelines (organisers' PDF, read 29 Nov) — what changes for S4
- Score: hidden simulation 25 %, **real-robot 100 m dash 60 %**, novelty talk 5 %, technical report 10 %.
- The dash starts from a standing pose, a team driver uses a Flysky / Radiomaster transmitter, open ground such as a
  football field, 2 attempts, best counts. Hardware cut-off at 70 deg pitch or roll; a fall by the policy = no re-run.
- The sim safety gate on final.pt comes first: fail it and the policy is not flashed.
- Measured: top vx first; low CoT; lateral and yaw tracking (faster welcome); no falls, no self-collision; recover
  from a 250 N lateral push for 0.1 s; yaw comfortably at high speed; payload >= 10 kg with CoM shifted >= +-7 cm in
  x and y and +14 cm in z; measures for unknown friction.
- Allowed: any RL algorithm / architecture, privileged info in training only (asymmetric actor-critic), curricula,
  DR of friction, mass, CoM, motor strength, latency, noise, pushes; history and recurrent nets at 50 Hz on a Pi.
- Not allowed: perception; switching policies during a run; assuming fixed friction; reverse-engineering or
  detecting the hidden evaluation; changing the robot model, **controller gains** or the 16-output 50 Hz interface.
- Reproducibility: training scripts, env + reward code, curriculum, DR, configs, seeds, logs in the private fork;
  final.pt must be reproducible from the repo. Every paper, codebase, pretrained model and dataset declared with its
  licence. Policy size cap still to be announced. Leaderboard on final.pt every 4 days.
- Consequences to discuss: (1) PD gains are fixed, so Q5 is only "direct targets vs residual on a generator";
  (2) the carry-forward item "detect a new episode from identical frames" must not look like detecting the
  evaluation setup; (3) distilling from teammates' policies needs those teachers reproducible from the repo too;
  (4) the whole S1-S5 training chain (S2 data, S3 tests, S4) ends up in the fork; (5) 60 % is real: sim-to-real and
  the standing start count more than the sim top speed.

## S4-0: review of every team policy, line by line, from scratch (user, 29 Nov)
Each repo gets its own review with the same template: what it does; inputs, history, outputs; every network and
switch inside the .pt; training (algorithm, every reward term with its weight, DR ranges, curriculum, seeds);
claimed results vs the evidence in the repo; sim-to-real measures; guideline check (single TorchScript, gains,
reproducible, no eval detection, licences); bugs with file:line; reward terms that fight each other; what S4 can reuse.

| Person | Repo (energy-dust, private) | Last push | Note |
|---|---|---|---|
| Ajhithesh (AjjuOP) | hybrid_gait | 29 Nov | new root: 9-stage TorchScript, sprint 9.8 m/s ideal, stairs, soft-terrain tracks (turf, wet grass, sand, mud) |
| Sai (saitejo) | sim2real-or-real2sim, branch beta8 | 28 Nov | NEW: RMA driving net + stair net + CPG dash + command shaping, estimator, RPi bench; "in development" |
| Sai | stage2-policy | 20 Nov | an S2-style guesser (18 privileged targets, mu and sigma) |
| Sai | saipipeline1, quadruped-1106-submission | 8 / 15 Nov | older pipeline; the 12 Nov submission |
| Deepak (Deepak Nagar) | stable_mk7 | 25 Nov | NEW: submission + scripts |
| Deepak | deepak_HIM-PPO | 12 Nov | checkpoint only (no source) |
| Rudraneel (Rudraneel Shee) | RMA, sim2real-policy, thou_shall_move_laterally | 4-20 Nov | RMA ("rmra") policies, lateral policy |
| Parth (couder-04 / Parth Tomar) | part_train, train_fast | 22 / 16 Nov | 48-page report; s-f12 policy |
| Jayinaksha (user) | dark (62d9c6a, 21 Nov submission), xfarm, deep | 23 Nov | hybrid_gait line + lateral + stair + switch |
| ? (nime-chronicles) | thou-shall-climb / -not-drift / -not-fall | 10-12 Nov | owner to confirm: include or not |

## User's S4 questions to answer in order (29 Nov), after Q2
- Training method: PPO vs AuxPPO vs others (SAC / off-policy, model-based, distillation); Rudraneel's RMA as an option.
- Gait methods: rolling, trotting, galloping, CPG, gait generators, and how one policy holds all of them.
- Actor, critic, and any reward / auxiliary networks: inputs, outputs, sizes.
- Reward functions that do not cancel each other or cause chaos (seen in all previous policies); Deepak's reward work.
- Coverage: every situation from our domain randomisation is trained and tested.
- Inputs: do S1's raw 60 numbers (history) go straight to S4 as well, since S2 and S3 may miss information? total
  input count from S1 + S2 + S3.
- World models: used or not; if yes, how.
- Training feedback: how the standard randomisation is used, how positive / negative rewards and penalties are given.
- Evaluation: matching the organisers' evaluator (now run every day on ~100 metrics, per the user) and our own suite.

## User notes on the literature answer (29 Nov)
- D57: the ablation "S2 guesses only" vs "S2 guesses + raw history" will be run.
- World models: keep the parts that are useful (next-frame prediction already sits in S2; other useful pieces to be
  named in the architecture step), not a full Dreamer-style planner.
- Teacher-student is possible, but the architecture of every network (teacher, student, critic, any reward / aux
  networks) must be designed first. Note: the major team policies so far used plain MLPs.

## User point on Q2 (29 Nov): distillation alone is not enough
"Distillation and imitation of a teacher only teach what the teacher knows. We need a pipeline where new behaviour
can emerge; distillation cannot be used directly for this purpose only." Recorded as a requirement for Q2:
- R8 (draft): the S4 training method must let behaviour emerge beyond any teacher (the learning signal comes from the
  task and the rules, not only from copying). Teachers, if used, are a start or a guide, not the ceiling.
- Our own evidence: multi-teacher DAgger (dag4C_r8) 6.89 m/s, 0 falls, but inherited the teachers' payload failures
  (5/6) and -22 m drift; BC-anchored PPO fine-tune s2E_200 0 falls but 2.9 m/s; anchor-floor 0.5 fine-tune rl9flat_0
  6.96 m/s, 1 leg hit, not stress-tested.
- Options to weigh (literature follow-up running, "Q11" in literature/claude_lit.md): RL on the deployed observation
  with a privileged critic (no teacher); DAgger then RL fine-tune; teacher-guided RL that balances imitation and the
  task reward (e.g. kickstarting, TGRL) with the imitation weight fading; single-stage concurrent / HIM-style training.

## Which properties must emerge, can we define them, and how to train (draft, 29 Nov; nothing decided)
Idea: we define WHAT must hold (a testable property of a trajectory), never HOW (gait, recovery motion). RL finds the
how; that is the emergent part. A property is a predicate phi(trajectory) or a per-step constraint g(s, a) <= 0.
Robustness = the property holds for every disturbance xi in the set Xi we care about: P_xi(phi) >= 1 - delta.

| # | Property | Formal test (draft) | Threshold source | Kind |
|---|---|---|---|---|
| P1 | never fall | max_t max(abs roll, abs pitch) < theta_fall and base height > h_min | hardware cut 70 deg; our margin to decide | hard constraint |
| P2 | no leg / self hits | leg-collision steps = 0, wheel-wheel distance >= margin | rules, review meet | hard constraint |
| P3 | joints and motors inside limits | q in [q_min + m, q_max - m]; tau <= curve(w); no full saturation as a habit | organiser limits; D50; calf finding (t18: ~90 % at limit) | hard / soft |
| P4 | smooth motion | jerk and action-rate below a bound | review meet "no erratic motion" | soft constraint |
| P5 | follow the safe command | mean abs(v - u) <= eps on vx, vy, wz | S3 gives u | task reward |
| P6 | go fast | reach u_max that S3 allows; dash time | 60 % of score | task reward |
| P7 | start from standing and stop | standing dash completes; stop distance and tilt bounded | dash rule | task + test |
| P8 | recover | after a disturbance at t0: abs roll < 10 deg and speed error < eps again by t0 + T | push 250 N x 0.1 s = 1.09 m/s on 22.9 kg | robustness |
| P9 | hold heading | lateral drift over 100 m <= lane half-width | lane; dag4C_r8 drifted 22 m | task + test |
| P10 | same behaviour without reset | outcome of run k independent of run k-1 | evaluator never resets (s2-code note) | test |
| P11 | low CoT | CoT from battery power | rules | soft reward / tie-break |
| P12 | all of the above under Xi | payload 10 kg, CoM +-7 / +14 cm; unknown friction; grass / mud / sand; slope; 5-10 cm steps; delays; noise; official gains; +-30 % period jitter | rules + football field + our DR | robustness set |

What we cannot and should not define: the gait (roll, trot, gallop), the exact recovery motion, when to switch
gaits. These are the emergent "how". Style rewards that fix them (the 42-term t18 setup) block emergence and fight.

How to train, whether or not a property is defined:
1. Defined hard properties (P1-P3) -> constraints, not rewards: constraints as terminations (CaT) or a Lagrangian;
   S3's caps are the same limits at the command level.
2. Defined task properties (P5-P7, P9) -> the only positive rewards (few terms, no fixed gait).
3. Robustness (P8, P12) -> train over Xi with a curriculum that moves to where properties fail (automatic or
   adversarial domain randomisation), rule-level cases always present, beyond-rule cases as stretch.
4. Undefined or hard-to-define behaviour -> left free; checked only through outcomes (the tests above).
5. Emergence check -> each property tested on disturbances NOT trained (e.g. push 1.5 m/s when trained to 1.1;
   unseen ground). A property that holds there was learned, not memorised.
6. Teachers optional: as a start or a fading guide only (R8); the deployed observation is what RL trains on.

## Behaviours S4 must show (user list 29 Nov + review meet + rules; tests in the P-table above)
| # | Behaviour | Source | Test (draft) |
|---|---|---|---|
| B1 | follow vx forward and backward, vy sideways, yaw rate, alone and combined, from the joystick | user, rules | per-axis sweeps; RMSE and exp-tracking (organiser evaluator) |
| B2 | change command smoothly: no jerk, no overshoot, no nosedive when speeding up or braking | user, review meet | jerk, action-rate, overshoot / settling, peak pitch |
| B3 | follow pose commands (height, pitch, roll) at standstill and while moving, if declared | user, evaluator pose axis | height / pitch / roll error RMS |
| B4 | stand still at zero command: no drift, legs at stance, no needless effort | review meet | drift over 10 s, joint deviation |
| B5 | start from standing and accelerate hard but clean | rules (dash) | standing dash time, time to speed |
| B6 | absorb pushes (250 N x 0.1 s) at any speed, also while rolling and turning | rules, review meet | P8 recovery test at 0-8 m/s |
| B7 | sense that a fall is coming and act (slow, widen, lower) | user | fall-risk head lead time; falls 0 |
| B8 | handle terrain in general: grass, mud, sand, bumps, slopes, 5-10 cm steps, curbs, low friction | user, football field | terrain sweeps; slope and step levels |
| B9 | roll, trot and gallop as needed, with smooth changes, choosing the gait that lowers CoT | user | gait-change jerk; CoT vs speed curve |
| B10 | never collide with itself, keep wheels and legs apart, keep hip-side near 0, wheels under the front | review meet | self-collision distance margin, hip spread, wheel placement |
| B11 | protect its joints and wheels: away from joint limits, no full saturation habit, no hard wheel strikes | organisers 14 Nov, D50 | limit margin, saturation share, peak contact force |
| B12 | carry 10 kg with CoM +-7 / +14 cm without changing the above | rules | payload cells of every test |
| B13 | yaw comfortably at high speed and at high friction | rules, review meet | yaw at speed, yaw at mu 1.0-1.2 |
| B14 | keep heading on a straight dash | dash, dag4C_r8 drift | lateral drift per 100 m |
| B15 | behave the same in run k as in run 1 (no reset from the evaluator) | evaluator | back-to-back runs |
| B16 | low cost of transport (battery power) and no needless leg use at 4-5 m/s (roll there) | rules, review meet | CoT, leg torque at 4-5 m/s |
| B17 | ignore commands outside the declared range without strange motion | review meet | out-of-range command test |
| B18 | stand up / recover posture after a stumble (fall recovery itself not required) | review meet "cannot stand up" | posture back in band after a stumble |

## Predicting the organisers' daily test ("~100 metrics / terrains", user 29 Nov) — intuition with probabilities

Correction (user, 30 Nov): it is 100+ scenarios per team, up from 8, run daily, on the real speed-torque curve.
The probability table below was a guess from the public evaluator and is kept as the earlier reading.
Evidence: the public evaluator `scripts/eval_policy_dhav1w.py` (organiser repo zip): battery = forward vx
{-2,-1,-0.5,0,0.5,1,1.5,2,2.5,3}, lateral vy {-1.5..1.5} (7), yaw {-2..2} (9), pose axes height / pitch / roll at
5 points each when the policy declares pose ranges; terrains flat, uneven (6 cm), stairs (8 cm), drop opt-in;
payload option (CoM z 0.10); 6 s per command, first 2.5 s discarded; about 45 metrics per run; "fell" = upright
(tilt below ~64 deg) for < 95 % of the run or mean height < 0.1 m. Leaderboard columns: fall, self-collision, max vx.
Organisers 14 Nov: PS-spec scenarios plus real-world conditions, sprinting and some uneven terrain; "do not optimise
only for listed cases". Endterm: push, payload + CoM, friction, yaw at speed, CoT. Review meet: gate items.

What "~100" most likely is (design-session guess):
| Reading | Why | P (guess) |
|---|---|---|
| ~100 runs = command battery x terrains | 26-41 commands x 3 terrains = 78-123 runs | 0.45 |
| ~100 metric columns | summarize() gives ~45 per run, plus gate items and aggregates | 0.35 |
| ~100 world variants (friction x payload x push x terrain) | "real-world conditions" | 0.20 |

What is likely inside (design-session guess):
| Item | P |
|---|---|
| forward / lateral / yaw sweeps on flat | 0.95 |
| runs without reset between them | 0.90 |
| speed above 3 m/s up to the declared vx_max (sprint) | 0.90 |
| uneven terrain (6 cm bumps) | 0.90 |
| 10 kg payload with CoM shift | 0.85 |
| 250 N lateral push, also while rolling | 0.85 |
| standing start / dash | 0.80 |
| friction low and high (yaw at high friction) | 0.75 |
| pose axes, only if the policy declares pose ranges | 0.60 |
| stairs 8 cm | 0.50 |
| motor derating / actuator spread, delay, noise | 0.50 |
| drop | 0.30 |
Metrics (from the evaluator): fall, self-collision (each a hard fail), vx / vy / yaw RMSE and exp-tracking, CoT,
power, energy, leg / wheel torque mean, peak and rate, action rate, jerk, wheel speed and slip, GRF total, peak and
asymmetry, height mean and std, pitch / roll RMS, pose errors, progress, ascent.
Consequence: S4 is judged on the whole command range (README: "evaluate the whole command range, not your best
point"), on smoothness metrics (action rate, jerk, torque rate) and on CoT, not only on falls and top speed.
Open for the user: declare pose ranges (then tested on them) or keep them at 0.

### Behaviours teams often forget (from agy, experiments/.../literature/agy_behaviours.md; GUESS until tested)
| # | Behaviour | Why it matters for us |
|---|---|---|
| B19 | resist a 1-2 % cross-slope (crowned football pitch) on the dash | slow sideways drift out of the lane |
| B20 | handle a slippery painted line under one wheel at launch or braking | asymmetric spin-out |
| B21 | grass drag and wheel scrub in turns and vy | hip torque spikes; not in rigid contact models |
| B22 | hill-hold at zero command on 5-10 deg without creeping or rocking | review meet "slides" |
| B23 | re-centre the stance after stopping | review meet posture items |
| B24 | the dash bookends: no wheelie at launch, no nosedive in the stop after the line | 60 % of the score |
| B25 | wheel torque falls near top wheel speed (back-EMF, battery sag) | stall or pitch late in the dash; ties to S3 wheel curve W-A |
| B26 | small commands (0.1 m/s) and smooth human joystick ramps, not only step commands | jitter; ramps differ from sim steps |
| B27 | dirty start: not exactly flat, not exactly nominal joints; history warm-up at start | startup kick |
| B28 | downhill braking and speed holding | nosedive, runaway |
| B29 | no wheel-hop resonance on small bumps at speed | oscillation at 4-5 m/s |
| B30 | left-right symmetry | turns one way better; lean on straights |
| B31 | safe when lifted (no contact): no wheel spin-up or leg flailing | handlers lift the robot while enabled |
| B32 | pose commands combined with speed and turns | belly strike, self-collision |
| B33 | no hidden-state drift over minutes | long runs, no reset |

## Correction (29 Nov, same day)
- Earlier note "9 of 18 t18 runs never start the standing dash" was wrong: the team suite commanded those dashes at
  their measured max reliable speed of 0.25-0.5 m/s (suite fallback: mrs 0 -> 8 m/s). Fixed in t18_why.md and the page.
- New fact: self-collision is physically off in the t18 training config (contype 1, conaffinity 0 on all robot geoms).

## Q2: how to train S4 — options laid out (29 Nov; nothing decided)
Six parts. Each has options; the user decides after discussion and an experiment.
- Q2a Where the learning signal comes from (R8): (A) no teacher: asymmetric actor-critic RL on S1+S2+S3, critic sees the
  true world; (B) teachers as a start: multi-teacher DAgger into the S4 network, then RL with a fading (DAPG) or
  adaptive (TGRL / ADVISOR) teacher weight; (C) one stage: concurrent teacher-student (CTS), both trained by RL.
- Q2b Algorithm: PPO (all our tooling, all strong locomotion papers) vs FastSAC / FastTD3 (faster, said to hold up under
  frequent pushes; not shown on wheeled robots) -> one head-to-head on the same setup.
- Q2c Limits (P1-P4): additive penalties (what failed before) vs CaT (falls / leg hits end the episode; torque, lean,
  slip raise the end chance; limits from S3) vs constrained RL (Lagrangian, IPO).
- Q2d Coverage (P12): uniform randomisation vs a grid over (friction x payload/CoM x soil x push x delay) with weak
  cells sampled more (ADR / failure replay) vs adversarial pushes; rule-level cases always on.
- Q2e S2 and S3 inside training: run the real S2 / S3 online so S4 sees their errors (plus sigma noise / dropout);
  S2 refit on S4 driving later (Q4).
- Q2f Fix-first list from the reviews (applies to every option): self-collision physically on; official gains;
  integrated gait phase if any (no f(cmd)*t); explicit reset handling; episodes >= one 100 m dash; pushes >= 1.1 m/s
  lateral and 10 kg payload with CoM shift in training; left-right symmetry loss; our tests command fixed speeds.
Draft experiment shape (teach-and-build rule: 2-4 designs, same suite, 3 seeds each): A (PPO + CaT, D57 ablation
inside), B (DAgger start + fading vs adaptive teacher weight), C (CTS) only if A and B plateau; FastSAC vs PPO on A.

## User goal (29 Nov, comment on the rules page)
"Our goal should be literally a most robust and generalised policy; rather than optimising on this we optimise on all."
Recorded as draft R9: S4 is trained and tested on the whole robustness set (P12, B1-B33 and beyond-rule cases); the
organisers' measured list is the minimum to pass, not the target. Consequence for Q2d: coverage over the full set with
weak cells sampled more; held-out (never trained) cases to check generalisation.

## User (29 Nov, comment on P1-P3): "it should learn that explicitly"
Draft options (not decided): (1) a cost critic per hard limit (constrained RL: Lagrangian / IPO / P3O), so the policy
learns the expected violation of each limit, not only a lost return; (2) auxiliary heads in S4 that predict "limit
broken within 0.5 / 1 s" per limit (like S2's fall_h05 / fall_h10); (3) limit margins (distance to fall angle,
joint limit, torque curve, self-collision distance) as S4 inputs. Test against CaT termination-only (Q2c).
- DECIDED D58 (user, 29 Nov): all three, together. Open inside D58: which constrained-RL method, and whether CaT
  terminations stay on top of the cost critics (to test in Q2c).

## Reward, cost or input per property (draft, 29 Nov; user asked "reward or input?")
Mapping added to the Properties page (draft, not decided): P5 main reward (P6 through it); small rewards P4, P9, P11;
P1-P3 costs + aux heads (D58); P7 tracking in launch / stop episodes; P8, P10, P12 emerge from training design and are
tested. Inputs only from S1 / S2 / S3 (deployable): tilt, FK wheel distances, joint margins, S2 risk / headroom /
push / power heads, S3 caps and risk, u. True values only for the critic.

## P10 (no reset) guarantee (draft, 29 Nov; user: "how will you guarantee that?")
(1) By construction: outputs that depend only on the last H frames are identical to a fresh start after H ticks, and
from tick 0 given the evaluator's backfill. (2) Stateful parts (S2 stores / recurrence, S3 governor, integrators, S4
memory): reset when all history frames are identical (declared backfill), plus a leak so leftover state < eps after
T s. (3) Chained episodes in training. (4) Export test: sprint then standing test on the same loaded file vs a fresh
load; pass = equal actions (stateless) or within eps after T s.

## P12 performance distribution (user, 29 Nov: "we need a distribution of how well it does")
Report per property over Xi (Sobol-spread draws): per-cell fall rate with 95 % upper bound; v / v_max(w) quantiles
p5 / p50 / p95 and worst cell; same quantiles for tracking, CoT, jerk, torque margin; a performance profile (share of
worlds reaching >= x); 3-5 seeds with IQM and bootstrap intervals; 2-D heat maps; never-trained cells separate.

## How each behaviour is learned (user, 29 Nov: "not just testing; learn it by reward, cost or something new")
Draft: each B1-B33 mapped to channels R reward, C cost with budget (D58), A violation head, I input, K command sampler,
W world sampler, S structure (table on the Behaviours page). New idea (draft): behaviours as constraints with a
scheduler: each behaviour test phi_B gives a cost E[1 - phi_B] <= d_B with its own multiplier lambda_B, and
P(scenario B) is proportional to its failure rate plus a floor, so weak behaviours get trained more. Not decided.

## Guarantee for behaviours (user, 29 Nov: "how will we guarantee this?") — draft
Two kinds: hard by construction (S5 clip to limits, S3 bounded command, reset + leak, equivariant net: B11 at output,
B15, B17, B30, part of B2) and statistical (failure rate upper bound at 95 % per behaviour and cell: 0 in n -> 3/n;
Clopper-Pearson). Release gate (all bounds under budgets, no regression), adversarial falsification feeding new
scenarios, held-out cells, budgets tracked in training. Real robot: no proof, only wide worlds and real tests.
- DECIDED D59 for now (user 29 Nov): behaviour channels, behaviours-as-constraints scheduler, guarantee plan; revisit after first S4 runs.

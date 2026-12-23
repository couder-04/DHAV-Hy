# Pulsar: review of our policies, benchmarks and pipeline, and a plan (2026-11-10)

Scope: what I read on the laptop only (team repos under `repos/`, `dark/`, the organisers' starter zip,
earlier reports, memory notes). Nothing was run. Items marked **[guess]** are my reasoning, not measured.
Items marked **[not checked]** need the servers.

---

## 1. Answers to the open questions

| Question | Answer |
|---|---|
| Do we have the organisers' 5.54 m/s baseline? | No. The policy in the starter zip is a "worked example", top speed 1.0 m/s. |
| Is farm_speed the organisers' test? | No. A teammate (couder-04) wrote it on 8 Nov. Its scoring file says the 5.54 reference "is a choice, not a measurement". Its five courses are our guess. |
| What are the organisers' five scenarios? | Unknown. Their own evaluator has four terrains (flat, uneven 6 cm, stairs 8 cm, drop) and a payload option. The problem statement adds 10 cm obstacles, a 250 N push and unknown friction. **[guess]** the five come from this list. |
| Why "max vx 2.98"? | **[guess]** 2.9 to 3.0 m/s is the speed of pure wheel rolling (wheels near 36 rad/s). It is what our policy does when the running gait breaks. farm_speed shows the same thing on bumps, grass and marble ("slows to about 2.8"). |
| Why did the four sprint fine-tunes collapse to 2.9 m/s? | **[guess]** same reason. The sprint gait is a narrow trick found on flat ground. PPO adds action noise, the gait breaks, falls are punished, so training retreats to plain rolling. See 3.1. |
| Emin's x-gate-flat results | Still not in his repo (only five of six experiments are). |
| H100 job 9528 | **[not checked]** There is no H100 entry in the laptop's SSH config. Tell me how you log in and I will read the queue. |

---

## 2. First principles: what sets the speed

Robot numbers (from the organisers' files): mass 22.9 kg, wheel radius r = 0.086 m, thigh 0.25 m,
calf 0.221 m, hip-to-axle length in stance L = 0.355 m, body height h = 0.44 m, hips 0.2235 m front and
back, half track about 0.198 m. Control at 50 Hz (one command every 20 ms).

### 2.1 The speed equation

While a wheel is on the ground, the body speed is

    v_body = r * w_wheel * (1 - slip) + v_sweep

- `r * w_wheel` is rolling. The wheel reaches 40 rad/s at most, so rolling alone gives 3.44 m/s on paper
  and about 2.5 to 3.1 m/s measured.
- `v_sweep` is how fast the leg swings the wheel backwards under the body, about `L * w_thigh`.
  The thigh's no-load speed is 19.03 rad/s, so the paper limit is 0.355 x 19 = 6.8 m/s.

So everything above 3 m/s comes from the legs "running" while the wheels roll. Our 7.6 m/s is
3.1 (wheels) + 4.5 (legs, thigh at 12.7 rad/s = 67 % of its limit).

### 2.2 The force limit (this is what really caps us)

Motors lose torque as they spin faster: `torque_available = stall * (1 - w / w_noload)`.

Push force one wheel can give, after its own friction losses, `F = (14 (1 - w/45) - 0.2 - 0.0339 w) / r`:

| Wheel speed | 20 rad/s | 30 rad/s | 36.3 rad/s | 40 rad/s |
|---|---|---|---|---|
| Push force per wheel | 80 N | 40 N | 15 N | 0 N |

Thigh at 8.5 m/s: it must sweep at (8.5 - 3.1) / 0.355 = 15.2 rad/s, which is 80 % of its limit.
Torque left: 40 x 0.2 = 8 N·m, so about 23 N per leg.

With two legs on the ground, the total push at 8.5 m/s is about 30 N. That gives only 1.3 m/s² of
acceleration on perfect ground. Grass-like rolling drag (5 % of weight) is 11 N, a third of it.

**What this means:**
- 8.5 m/s on flat, firm ground is at the edge of the motors. Possible on paper, with almost no reserve.
- 8.5 m/s on grass, bumps or sand is not available from these motors. No training can change that.
- The honest goal is "as fast as the ground allows, never falling": about 7.5 to 8.2 on flat, lower on
  each rough surface **[guess, to be measured]**.

### 2.3 The timing limit

One leg stroke covers about 0.355 m. At 7.6 m/s the foot is on the ground for 83 ms, which is 4 control
ticks. At 8.5 m/s it is 66 ms, about 3 ticks. A 20 to 60 ms delay (which the real robot will have) is
1 to 3 ticks. So the gait must be a learned rhythm that runs ahead of its sensors. This is the main
sim-to-real risk, and the real 100 m dash is 60 % of the marks.

### 2.4 Stopping and turning limits

- **Stopping.** The robot tips forward if it brakes harder than `g * x_front / h` = 9.81 x 0.23 / 0.44 =
  5.1 m/s². On marble (friction 0.4) the grip limit is 3.9 m/s². A safe brake is about 2.5 m/s²:
  7.6 m/s to zero in 3 s and 11.6 m. farm_speed gives 30 m and 6 s, so gentle braking is enough.
  Our submission falls here because the command jumps from full to zero and the network was never
  taught that jump.
- **Turning.** The robot rolls over sideways above `g * half_track / h` = 4.4 m/s² of side
  acceleration. Side acceleration is `v * yaw_rate`. A safe 2.5 m/s² means yaw rate <= 2.5 / v:
  0.83 rad/s at 3 m/s, 0.33 rad/s at 7.6 m/s. Policy 1700 accepts 1 rad/s at 3 m/s (3 m/s²), close to
  the limit, and rolls. The allowed turn rate must shrink as speed grows.
- **Bumps.** A 10 cm bump is taller than the wheel radius (8.6 cm). A wheel cannot roll over it; the
  leg must lift. A blind robot at 7 m/s reaches it with no warning. Speed on bumps must be lower, and
  the policy must feel the roughness and slow down by itself.

---

## 3. Review of each policy (maths, code, what works, what fails)

All share: 60 numbers per time step (command 3, gyro 3, gravity 3, joint positions 16, joint speeds 16,
last action 16, pose command 3), 16 outputs, legs position-controlled (kp 40, kd 1), wheels
speed-controlled (kd 0.5).

### 3.1 Our submission (dark main, 21e0ecae): distilled conv + GRU

How it was made (`dark/sprint_router/`, `dark/distill/`):
1. Sprint network: Ajitesh's conv + GRU policy, then **evolution strategies** on its last layer
   (`es_speed.py`). Each try runs 6 commands for 8 s. Score = mean speed at commands >= 6 m/s,
   minus 6 per fall, minus 6 per leg hit, minus low-speed tracking error.
2. Teacher: a router. Sprint network for straight commands >= 4.5 m/s, policy 1700 otherwise.
3. Student: DAgger (student drives, teacher labels) into one network. Loss = action error + torque barrier.

Problems found in the code:
- The tuner runs **only on flat ground, one seed, no noise, no delay, nominal friction**. The gait is
  fitted to one exact world. This explains the break on bumps, grass and marble.
- The tuner has **no stop, no turn at speed, no command change**. Those are exactly the failures.
- Two different networks are glued at 4.5 m/s. The student copies both but nothing teaches the join
  (the 3.5 to 4.5 m/s gap, falls when the command drops).
- The 80 % torque rule is broken for 1 to 1.7 s in the sprint.

Works: 7.6 m/s on flat for 100 m; gate pass on the suite (which only commands up to 4.25 m/s).

### 3.2 dark-alt (dag4C_r8)

Same family, better teacher for braking and turning. Passes flat 3/3 at 7.06 m/s with the stop.
Fails bumps, grass, marble, standing dash. Dash drift about 22 m sideways without the driver.
Same root cause: sprint skill learned on flat only.

### 3.3 Ajitesh's Aux-PPO (repos/Aux-PPO/train) — the training pipeline

Simulator: his own MJX environment (not the organisers' mjlab task).
Network: a 1D CNN reads 10 steps (600 numbers) and predicts velocity (3) and a 16-number summary `z`;
the actor gets `[current 60, velocity, z]` with the estimator cut off from the actor's gradient.

Loss:

    L = L_PPO + 1.0 * L_value - 0.005 * entropy + 2.0 * L_mirror + c_anchor * L_anchor
    L_mirror = || actor(mirror(obs)) - mirror(actor(obs)) ||²          (left-right symmetry)
    L_anchor = mean( [advantage < 0.25] * || mean - old_policy_mean ||² ),  c from 0.5 to 0.05
    L_estimator = MSE(velocity) + 0.5 * [MSE(slip) + BCE(contact) + MSE(env params) + MSE(terrain)]

Good parts (keep these):
- Estimator with side tasks, symmetric loss, deploy-time mirror averaging.
- Wide randomisation: friction 0.3 to 1.0 with patches, rolling drag, soft ground, motor strength,
  gains, payload to 10 kg with COM shift, pushes to 250 N, delay 0 to 60 ms, voltage sag.
- Terrain curriculum over rough, steps, bumps, slopes, field; tracking reward with a speed-scaled width.

Problems found in the code:
1. **Sprint commands are always straight.** `vy = wz = 0` whenever a sprint is sampled
   (`env.py:_sample_cmd`). The policy never sees a turn command at speed. This matches 1700 rolling
   over under the driver's steering.
2. **Sprint-to-stop is almost never trained.** Commands change every 5 s at random; zero is 8 %
   of non-sprint samples. A full-speed-to-zero step is rare.
3. **Top command is 4.8 m/s**, and the wheel target is clipped at 38 rad/s. It cannot learn 7+ m/s.
4. **The skating reward follows a hidden clock.** `skate_sweep` and `skate_clearance` reward a 2.6 Hz
   rhythm tied to episode time, but the policy is not given the clock. The reward depends on something
   the policy cannot see, so learning is noisy. At 7+ m/s the stride needs about 6 Hz, not 2.6.
5. **Different simulator from the judge.** Trained in MJX, judged in CPU MuJoCo with the organisers'
   contact settings. The "cross_leg_clearance" term exists only because leg hits differ between the two.
6. **Stairs are not a real terrain type** (steps and bumps only), and falls on stairs follow.
7. `CAT_P_MAX = 0`: the constraint-as-termination idea is switched off. The 80 % torque rule is only a
   soft penalty.
8. Mass is hard-coded (22.914) in the contact estimate; termination penalty is small (-2) next to the
   tracking reward (up to 7.5 per step x 0.02).
9. One training seed; best checkpoint picked by hand.

### 3.4 HIM, DRACO, RMA4 (short; details in policy-methods-maths-2026-11-04.md)

| Policy | Idea | Works | Fails |
|---|---|---|---|
| HIM s3 + mirror | velocity + contrastive latent estimator | most robust to stress | reliable speed only 2.3 m/s, overshoots at low speed |
| DRACO | constraints as terminations, skating reward, realism block | best realism model, the right idea for speed above rolling | wheels missing from the torque constraint; cheetah weights need a clock not in the export |
| RMA4 | teacher with privileged info, CPG rhythm added to actions | good high-speed reward terms | CPG lives in the env, not the exported network, so it is lost at test time; only 2000 of 16000 iterations |
| 1700 (Aux-PPO) | see 3.3 | zero falls up to 3.5 m/s straight | rolls over under steering at 3 m/s |

### 3.5 One pattern behind every failure

Each policy was tested only on what it was trained on. The tuner optimised flat sprint and we checked
flat sprint. Nothing forced "full stick + steering + stop + rough ground" during training.

---

## 4. Our benchmarks: what they measure and what they miss

| Benchmark | Measures | Misses |
|---|---|---|
| Organisers' sweep (eval_hs) | fixed commands for 8 s, flat (to 3 m/s), terrain (to 2 m/s) | changes of command, long runs, steering |
| envsuite v1.2.2 gate | 23 scenarios, torque rule, leg hits, falls | commands above 4.25 m/s, so the sprint is never tested |
| bench_v2 (92 runs) | battery, switches, dash, payload, push | full-stick courses on rough ground, steering driver, end stop |
| farm_speed | 5 courses x 3 seeds at full stick with driver and stop, plus stress tests | it is our guess; no stairs course, no drop course, only 3 seeds |

Other problems:
- The leaderboard's top five rows are the same numbers (MRS 3.50, dash 31.78 s). The suite cannot tell
  our policies apart, because it stops at 4.25 m/s.
- envsuite set the wheel's zero-torque speed to 40 instead of 45 (fixed on the v1.2.2 branch; our
  local checkout is that branch, farm_speed lives on a separate unmerged branch).
- Three seeds cannot show "zero falls". With 15 clean runs, the true fall rate could still be 18 %.
  To claim under 2 % we need about 150 clean runs per course.

### What the benchmark should be (proposal: "farm_all")

A policy is safe only if it has zero falls and zero leg hits on every item:
1. Organisers' set: flat, uneven 6 cm, stairs 8 cm, drop, payload 10 kg with COM shift, 250 N push,
   each across the full declared command range, not only up to 3 m/s.
2. farm_speed's five courses with driver and stop, 30+ seeds each.
3. Command changes: sprint to stop, sprint to turn, reverse, stop to sprint, random joystick.
4. Fine control: 0.1 to 1 m/s forward, back, sideways, turn on the spot, height and tilt commands.
5. General surfaces: sand-like (soft, high drag), gravel (small random bumps, loose), forest (roots =
   sparse 5 to 10 cm bars), slopes up/down/side, stairs up and down, low friction 0.2 to 0.4.
6. Real-robot checks: delay 0 to 60 ms, motor strength 80 %, voltage sag, sensor noise and bias.
Report per item: falls, leg hits, average speed at 6 to 8 m/s commands, top speed, time over 100 m.

---

## 5. Training pipeline changes for xfarm

Design rule: the benchmark and the training world are built from the same scenario files. If a
scenario is in farm_all, training samples from the same family. No more "tested on what we never trained".

1. **Scenario-driven training.** Read the farm `env.yaml` files and generate training terrains and
   command scripts from them (wider ranges than the test).
2. **Command generator.** Replace "new random command every 5 s" with scripts: ramps, steps to zero,
   full stick with small steering noise (a driver model), reverse, joystick random walk.
   Always include turn commands during sprints, limited by `|wz| <= a_lat / v`.
3. **One simulator for training and judging.** Train in the organisers' mjlab task (same contacts,
   same motors), or prove MJX matches with a transfer test before every long run.
4. **Hard constraints, not soft penalties.** Turn constraints-as-terminations on, with the gate's own
   numbers: torque over 75 % for 0.1 s, any leg hit, tilt, with wheels included.
5. **Rhythm inside the network.** Give the policy a phase clock whose frequency it controls (or rely on
   the GRU), and export it inside `final.pt`. Never keep a clock in the environment.
6. **Roughness-aware speed.** Add an estimator head for ground roughness and grip; let the policy (or a
   governor in the export, like `xfarm/deploy_wrap.py`) lower the speed limit when the ground is bad.
7. **Command shaping in the export.** Slew the command inside the policy: braking at most 2.5 m/s²,
   yaw rate at most 2.5 / v. `xfarm/slew.py` and `deploy_wrap.py` already hold most of this.
8. **Robust selection.** Every checkpoint is gated automatically on a fast subset of farm_all; the full
   set with 30+ seeds runs before anything is called a candidate. Train 3 seeds; keep the worst-case score.
9. **Records.** Each run stores code version, config, seed, and the farm results next to the weights.
10. **No flat-only tuning.** If evolution strategies are used again, score over random terrain,
    friction, delay, noise and command scripts, many seeds per candidate.

---

## 6. Proposed solution and order of work

**Stage 0 (no training, days 1-2): know the truth.**
- Build the table: every policy x (organisers' flat/uneven/stairs/drop/payload/push + farm_speed).
- Run 30 seeds for the three main policies. Fix the drop-test failure cause (3/15 for all).

**Stage 1 (no training, days 2-3): a safe policy in hand.**
- Wrap dark-alt with command shaping: brake slew, yaw limit by speed, speed cap. Find the highest cap
  with zero falls on all of farm_all. **[guess]** this lands near 3 to 3.5 m/s.
  It would be ranked, though below the leaders. It is the fallback.

**Stage 2 (training, week 1): one robust sprint policy.**
- PPO in the judge's simulator, warm-started from the submission's network, with: command scripts
  (stop, steer at speed), rough-ground courses at speed, randomisation from Aux-PPO, hard constraints,
  roughness head, phase clock in the network.
- Curriculum: first make the 7 m/s gait survive noise and delay on flat, then grass, marble, 5 cm
  bumps, then 10 cm bumps with the speed limit the policy chooses itself.
- Gate at each step: zero falls on the matching farm_all items.
- Protection against the "collapse to rolling": keep a speed-above-rolling bonus, low starting action
  noise, and an anchor to the sprint gait that fades.

**Stage 3 (week 2): speed and generality.**
- Push flat top speed from 7.6 toward 8+ by lowering wheel speed slightly in stance (more push force,
  section 2.2) and tuning stride frequency.
- Add sand, gravel, forest, stairs up/down, fine control. Distil into one network if several experts
  are used, with DAgger on the same scenario scripts.

**Stage 4: sim-to-real.** Delay, motor and sensor randomisation at full strength; a second simulator
check; the real dash allows two attempts only.

What "8.5+ everywhere" becomes: 8+ on flat is the stretch goal; elsewhere the goal is the fastest safe
speed for that ground, chosen by the policy.

---

## 7. Decisions needed from you

1. Is farm_all (section 4) the benchmark we want? Anything to add or drop?
2. Stage 1 fallback: do you want a slow but ranked policy ready first?
3. Stage 2 simulator: organisers' mjlab task (my recommendation) or Ajitesh's MJX environment?
4. H100 login detail, and what to do with job 9528.
5. May I read the result files on param_iuac for the Stage 0 table?

---

## 8. Update: H100 read (10 Nov, read only)

Job 9528 (pulsar_sprint_a) was not waiting. It ran 06:30 to 11:58 and finished all 2000 iterations.
Its log (`inf/sprint/sprint_a_9528.out`) shows why this recipe collapses:

| Sign in the log | Value | Meaning |
|---|---|---|
| Episodes ended by the torque rule | 0.5 at start, then 8 to 11 for the whole run | The 80 % torque stop ends more episodes than anything else (time-out 6, falls 1 to 1.7). |
| `speed_bonus` reward | exactly 0.0000 from start to end | The reward meant to pay for speed never paid anything. Either a bug or a condition never met. |
| Speed tracking error | 0.2, then 2.3 to 3.1 m/s | Robots asked for 6 to 8 m/s end up 2 to 3 m/s short. |
| Command grid success | 2 % | Almost no command is met. |
| Learning rate | fell to its floor (1e-5), policy update size 0.0000 | The policy stopped changing after about iteration 1000. |
| KL per update | 0.044 (very high), ratio max 10 | Updates were unstable, which is what pushed the learning rate to the floor. |
| GPU memory | 6 GB of the 20 GB slice | The job used under a third of the slice. |

Cause, in plain words: the sprint gait needs more than 80 % torque for 1 to 1.7 s. This recipe ends the
episode when that happens (`BW_CAT_TORQUE=1`). So every sprint is cut off, the speed reward pays zero,
and the only safe behaviour left is rolling at about 2.9 m/s. This replaces the **[guess]** in section 1.

What it means for Stage 2:
- The torque rule and the sprint conflict directly. Either the sprint must be re-learned to stay under
  80 % (lower wheel speed in stance, section 2.2), or the rule must be phased in slowly after the gait
  is stable, with the speed reward verified to be non-zero first.
- Check every reward term is alive in the first 20 iterations before a long run.

param_iuac: three login tries timed out (port 4422 closed from here). The farm_speed result files
and the paused sprint runs are still unread.

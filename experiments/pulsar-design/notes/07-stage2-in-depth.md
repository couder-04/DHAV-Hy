# Note 7: Stage 2 in depth: what, why, how, and what we can prove

Status: draft for discussion, 18 Nov 2026. Asked by the user: more confidence and a mathematical
guarantee that stages 1 and 2 are right; what 2a is, why it is needed, how we design it, and the
maths and code of everything. Nothing here is decided unless it carries a D number. Numbers
marked **(assumed)** are Claude's estimates and need a check.

## 0. The story in plain words (read this first)

Think of stage 2 as a blind person sitting inside the robot. Every 20 ms they get 60 numbers.
From these they must say: how fast am I really going, am I carrying something, is the ground
slippery, am I on a slope. And for each answer, how sure they are.

Before we trust this person, we test them in five steps.

**2a. Can it be known at all?** We drive the robot with the dark policy in the simulator, over
many random worlds. The simulator knows the true answer for everything. We save the 60 numbers
and the true answers. Then we train a small network to guess the answers from the saved numbers,
and check it on runs it has not seen. If even this network cannot guess, say, the payload, the 60
numbers do not hold it, and we drop it from the list. The result is one table: for each value,
how close the guess is, and whether its "how sure" number is honest.

**2b. Is the network as good as it can be?** For some values we can write the answer by hand
with physics: speed from wheel spin, slope from gravity, payload from knee effort. Sensors have
fixed errors, so even a perfect method has a smallest possible error, the floor. We compare three
numbers: the hand formula, the network, the floor. Near the floor: stop working on that value.
Far from it: the network or the history is too small.

**2c. Which design is better?** On the same saved data, we try one change at a time: with or
without the stick command, with or without the physics formula helping, different history
lengths. We keep a change only if it clearly helps over 3 seeds.

**2d. Does it help the robot?** Being right is not enough. We train the real policy twice, with
and without the guesses, on the GPU. We keep stage 2 only if the policy with guesses has no more
falls or leg hits, and does better on at least one of: payload, slopes, pushes, slippery ground.

**2e. Does it still work with real-robot problems?** Real sensors are late and a little wrong.
We redo 2a with those problems switched on. The guesses may get worse. That is fine, as long as
the "how sure" number grows with the error and does not stay falsely confident.

**Your new direction (19 Nov, ledger O26).** One scalable policy made of modules. Team members
build different modules or sub-policies, and a router picks or mixes them. Stage 2 fits in as one
module: the guesser. Its guesses can also be what the router reads to pick. Still open: how the
routing works, a learned gate trained with the rest, or a hand-written switch.

> **Remember**
> - 2a = can it be known. 2b = are we near the best possible. 2c = which design.
>   2d = does it help the robot. 2e = does it survive the real robot.
> - 2a, 2b, 2c and 2e run on CPU (PARAM). Only 2d needs a GPU.
> - Nothing has run yet. The 2a script is fixed: slip is now right when turning, and torque use
>   of all 16 joints is recorded.
> - Grip can only be known as "at least this much". Slope cannot be better than about 1.7°.
>   Payload cannot be better than about 1.6 kg (a rough figure: the knee lever arm is a guess).

The sections below hold the maths and the code behind each step.

## 1. The idea in one line

Stage 2 turns the history `H_t` (stage 1) into a guess `μ_t` and a "how sure" spread `σ_t` for
every quantity `z` the robot cannot measure (Note 5 section 1). Stages 3 and 4 read both (D17).

```
H_t = (frames t-L+1 .. t)  ──►  guesser g(H_t)  ──►  (μ_t, σ_t) for each z  ──►  stage 3, stage 4
```

## 2. Why stage 2 exists: the maths behind it

Three results from the theory. They are what "doing it right" means for stage 2.

**2a. The best a blind robot can know is the belief.** A blind robot is a partly observed
problem (a POMDP). Theory (Åström 1965; Kaelbling, Littman and Cassandra 1998) says the best
policy needs the history only through the belief `p(z | H_t)`: the spread of worlds that fit
what it has felt. Stage 2 is that belief, summed up as a mean and a spread per quantity. So a
good stage 2 loses nothing the policy could have used, as long as the Gaussian summary fits.

**2b. The guess with the smallest error is the conditional mean (a theorem).** Of all functions
of the history, the one with the lowest squared error is

```
μ*(H) = E[z | H]          (MMSE estimator)
```

Training with squared error, or with the Gaussian loss below, pushes the network towards it. So
the target of the training is the best possible guess, not just a good one.

**2c. The Gaussian loss makes the spread honest (a theorem).** We train with

```
L = Σ_k [ (z_k − μ_k)² / (2 σ_k²) + log σ_k ]       (Gaussian negative log-likelihood)
```

This is a proper scoring rule: its minimum over `σ` is at `σ² = E[(z − μ)² | H]`, the true error
size. A spread that is too small, or too large, costs more. So "how sure" is honest by
construction, if the network is big enough and the data covers the worlds.

**What these do not promise.** That our network is big enough; that the simulator's worlds match
the real robot; that the policy uses the guesses well. Each of these gets its own test below.

## 3. What can and cannot be guessed: hard limits

A guess can only be as good as the history allows. Two kinds of limit.

**3a. Unobservable: two worlds give the same history.** Then no estimator can tell them apart,
however large. Example: grip. While no wheel slips, the history is the same for grip 0.6 and
grip 1.2. Only a lower bound can be known:

```
μ_lb(t) = max over s ≤ t of  |F_x,s| / F_z,s
```

the most grip the robot has used so far without slipping.

**3b. Bias floors: a constant sensor error looks like a real change.** A fixed bias in a sensor
cannot be averaged away, so it sets a floor on the error. These floors tell us when to stop
improving the network: once the guess error reaches the floor, only better sensors help.

| Guess | How it shows in the frame | Noise per reading | Bias that sets the floor | Floor (best possible) |
|---|---|---|---|---|
| Slope | gravity direction `g_x = sin θ` | contract ±0.05 | gravity bias ±0.03 (Doc 1, S3) | asin(0.03) ≈ **1.7°** |
| Body speed (wheels gripping) | `v ≈ R · mean(ω_wheel)`, R = 0.086 m | ±0.5 rad/s → 0.025 m/s per wheel | slip (not a sensor bias) | the slip speed itself |
| Payload | knee torque from the PD law (below) | 0.23 N·m per knee | encoder offset 0.02 rad (Doc 1, S5) | about **1.6 kg** (assumed lever arm) |
| Grip | lower bound above | 0.03 per reading | none, but the max of noisy values is biased up | only what was used |
| Delay | lag between last action and joint motion | — | frame step 20 ms | 20 ms, finer by interpolation |

**Payload, worked out.** The frame has no torque, but the PD law gives it from what is in the
frame: the target comes from the last action, the angle from the joint reading.

```
τ_knee = kp · (q0 + s · a − q) − kd · q̇          kp = 40, s = 0.25 (calf), kd = 1.0
```

- Angle noise ±0.01 (uniform, σ ≈ 0.0058) gives torque noise 40 × 0.0058 ≈ 0.23 N·m.
- Extra mass m adds weight m·g shared by 4 legs. With a lever arm ℓ from knee to wheel contact,
  the knee torque grows by `g · ℓ / 4` per kg. With ℓ ≈ 0.1 m **(assumed)**: 0.245 N·m per kg.
- Noise only: one knee, one reading gives 0.23 / 0.245 ≈ 0.9 kg; four knees 0.47 kg; averaged
  over N frames 0.47 / √N, so 0.07 kg at N = 50.
- Encoder offset 0.02 rad gives a torque bias 40 × 0.02 = 0.8 N·m, which is 3.3 kg on one knee and
  about 1.6 kg over four knees with random offsets. **This bias, not noise, is the floor.**
- This fits the 1b bench result: encoder offset was the weak spot of both tested policies.

**Grip, worked out.** Wheel force comes from the wheel's speed loop: `τ_w = kd_w · (5 · a_w − ω_w)`,
`F_x = τ_w / R`. With kd_w = 0.5 and speed noise 0.29 rad/s, the force noise is about 1.7 N on
`F_z ≈ 56 N` per wheel (22.9 kg / 4), so 0.03 in grip per reading. Two things follow:

- At cruise on flat ground each wheel only uses about 6.5 N (26 N rolling resistance / 4), so
  grip 0.12. **Grip is learned only while speeding up, braking or turning.**
- The maximum of N noisy readings sits about `σ · √(2 ln N)` above the truth (3.5σ ≈ 0.1 for
  N = 500). So the bound must take the max of a smoothed force, not of raw readings.

## 4. The link back to stage 1: how many frames, and is a GRU needed

Stage 1 left two things open: the size of each history layer (O12, sub-stage 1e) and whether the
GRU (D12, layer F4) is needed. Stage 2 gives the answer in numbers, because each guess needs a
window long enough to see it, and long enough to average its noise down to its floor.

| Guess | Changes over | Window it needs | Layer (D12) |
|---|---|---|---|
| Wheel contact | 20 ms | 1–2 frames | raw |
| Push | 0.2 s | 10 frames | raw |
| Delay | up to 60 ms plus response | 5–10 frames | raw |
| Body speed | 0.1–0.5 s | 5–25 frames | raw and thinned |
| Slope | seconds | about 1 s | thinned, running average |
| Total resistance | steady speed, about 1 s | 50 frames | running average |
| Payload | constant per run | N ≥ 50 to reach the floor | slow running average |
| Grip lower bound | grows only, kept for the run | the whole run | **a running maximum, not an average** |

What follows (a proposal, for the user to decide after the 2a test):

1. **Raw layer: 10 frames (0.2 s).** Covers contact, push and delay.
2. **Thinned layer: every 5th frame out to 50 (1 s).** Covers speed changes and slope.
3. **Running averages: about 1 s and 3 s.** A running average with factor α counts like about
   `2/α` frames, so α = 0.04 is about 1 s and α = 0.013 about 3 s. Covers resistance and payload.
4. **A running maximum for grip.** An average cannot hold a maximum. This is either one small
   hand-computed feature (a max of the smoothed wheel force ratio) or the GRU's job. **This is the
   one clear reason the GRU could be needed.** If the running maximum feature covers it, the GRU
   stays out.

## 5. The sub-stages: what, why, how, maths, code, pass rule

### 2a. Can each guess be worked out from the history? (identifiability)

- **What.** Drive the dark policy (2d8051d) in the organisers' rollout on random worlds. Record the
  frame and 18 true values every step. Fit one small network per setting and measure how well
  each guess is learned.
- **Why.** Before we build any guess into the policy, we must know that the history holds it.
  A guess that cannot be learned only adds noise to the policy. 2a also gives the first real
  numbers to compare with the floors in section 3.
- **How (code: `tools/stage2a_identify.py`, written, not run).**
  - `collect`: one random world per episode: grip ×0.3–1.2, payload 0–10 kg, slope ±10°, motor
    strength 0.8–1.0, a 100–200 N push for 0.2 s in half the episodes, command vx 0–6.5, vy and
    wz ±0.3, 6 s each. A recorder sits in front of the policy and logs the newest frame plus the
    18 truths: vx, vy, vz, height, 4 contacts, 4 slips, grip, payload, slope, motor, push x, y.
  - `fit`: histories of 6, 25 and 50 frames, with and without the command. An MLP 256–128 gives
    `μ` and `log σ²` for all 18, trained with the Gaussian loss of section 2c. Split by episode,
    20 % held out.
- **Maths of the report.** For each guess:

```
RMSE = sqrt(mean((μ − z)²))
R²   = 1 − mean((μ − z)²) / var(z)          (1 = perfect, 0 = no better than the average)
coverage(1σ) = share of |μ − z| ≤ σ         (68 % if honest; 95 % for 2σ)
```

  With n held-out episodes, the coverage is known to about ±1.96·√(p(1−p)/n). Steps inside one
  episode are not independent, so n counts episodes, not steps: 40 episodes give ±14 %,
  400 give ±4.6 %.
- **Pass rule (draft).** A guess is "learnable" when R² ≥ 0.8 on held-out episodes and 1σ coverage
  is within 60–76 %. Below R² 0.5 it is dropped or kept only as a lower bound (grip).
- **Size.** A first trial of 40 episodes (about 12 000 steps) shows the code works; a real
  answer needs about 400 episodes. CPU only, on PARAM.

### 2b. Does the learned guess reach the physics floor?

- **What.** Compute the hand-written physics estimates of section 3 on the same 2a data, and
  compare three errors per guess: physics formula, learned network, floor.
- **Why.** It tells us where the remaining error comes from. Network near the floor: done, only
  better sensors help. Network far above the floor but physics close: the network is too small or
  has too little history. Both far above: the floor estimate is wrong, or something is missing.
- **How (code to write, about 60 lines; sketch):**

```python
# frame layout (Doc 3): 0-2 cmd, 3-5 gyro x0.25, 6-8 gravity, 9-24 q, 25-40 qdot x0.05,
# 41-56 last action, 57-59 pose. Joint order per leg: hip, thigh, calf, wheel (FL, FR, RL, RR).
KNEE, WHEEL = [2, 6, 10, 14], [3, 7, 11, 15]
R, KP, KD, S_CALF, KD_W, S_W = 0.086, 40.0, 1.0, 0.25, 0.5, 5.0

def speed_from_wheels(f):            # body speed while wheels grip
    w = f[:, 25:41][:, WHEEL] / 0.05
    return R * w.mean(1)

def slope_from_gravity(f):           # body pitch in degrees; slope = this minus the pitch
    return np.degrees(np.arcsin(np.clip(f[:, 6], -1, 1)))   # the leg angles explain

def knee_torque(f, q0):              # PD law; joint angles in the frame are offsets from q0
    q, qd, a = f[:, 9:25][:, KNEE], f[:, 25:41][:, KNEE] / 0.05, f[:, 41:57][:, KNEE]
    return KP * (S_CALF * a - q) - KD * qd

def grip_lower_bound(f, m=22.9, alpha=0.1):
    w, a = f[:, 25:41][:, WHEEL] / 0.05, f[:, 41:57][:, WHEEL]
    fx = np.abs(KD_W * (S_W * a - w)) / R                  # wheel force, N
    fx = ema(fx, alpha)                                    # smooth before the max (section 3)
    return np.maximum.accumulate(fx.max(1) / (m * 9.81 / 4))
```

- **Pass rule (draft).** For each kept guess, the network's error is at most 1.5 × the larger of
  the floor and the physics formula's error.

### 2c. Design choices, one at a time

- **What.** Test the open choices of Note 5 on the 2a data, each against a plain guesser:
  command in or out (Note 6 section 2); physics first, network second (the network learns only
  the correction to the formulas of 2b); each guess on its own history layer (section 4).
- **Why.** Each is a claim that it helps. We keep only what the numbers show.
- **How.** Same data, same split, same seeds; change one thing; report the same table as 2a.
  For the command test, report the speed error during slips and pushes, where copying the
  command fails.
- **Pass rule (draft).** Keep a change only if it lowers held-out RMSE by more than the
  run-to-run spread over 3 seeds.

### 2d. Do the guesses help the policy?

- **What.** Train the same policy recipe with and without the guesses and their spreads as input.
- **Why.** 2a to 2c show that the guesses are right. Only 2d shows they are useful. This is the
  test that the whole of stage 2 earns its place.
- **How.** GPU training, same seeds, judged on the usual gate: 0 falls and 0 leg hits on every
  test, then speed (average over 6–8 m/s commands, top speed).
- **Statistics.** A clean run of n trials only proves the fall chance is below about 3/n (rule of
  three): 900 clean trials mean below 0.34 %.
- **Pass rule (draft).** With guesses: no more falls or leg hits than without, on all tests, and
  better on at least one of: payload, slopes, pushes, low grip.

### 2e. Do the guesses survive the real-robot cases?

- **What.** Repeat 2a with the stage 1 cases on (delays, biases, encoder offset, frame drop).
- **Why.** The floors of section 3 come from exactly these cases. A guesser trained only on clean
  frames will be over-sure on the robot.
- **How.** Same scripts, with the stage 1 case models switched on, at the ranges of Doc 1.
- **Pass rule (draft).** Coverage stays within 60–76 % with the cases on: the spread must widen,
  not the error grow unseen.

## 6. What we can call guaranteed, and what we cannot

| Claim | Kind | How we know |
|---|---|---|
| The trained guess aims at the best possible guess | theorem (MMSE) | section 2b |
| The spread aims at the true error size | theorem (proper scoring rule) | section 2c |
| No guess can beat its bias floor | maths | section 3b |
| Grip is only knowable as a lower bound | maths (unobservable) | section 3a |
| Our network gets close to the target | measured, not proven | 2a, 2b |
| The guesses make the policy better | measured, not proven | 2d |
| The fall chance is below 3/n after n clean trials | statistics | rule of three |
| The real robot matches the simulator | not provable here | stage 1 cases, 2e |

## 7. Questions for the discussion

1. Are these five sub-stages, in this order, the plan? (2a first, then 2b and 2c on the same data,
   then 2d on the GPU, then 2e.)
2. The draft pass rules (R² ≥ 0.8, coverage 60–76 %, 1.5 × floor): keep, change, or set after 2a?
3. Stage 1 layer sizes: take section 4's proposal (10 raw, thinned to 50, averages 1 s and 3 s,
   running max for grip) as the starting point for the 1e experiment?
4. GRU: keep it out unless the running maximum feature fails?
5. The payload floor depends on the knee lever arm (assumed 0.1 m). Should we measure it from the
   robot file before 2b?

## 8. The working plan for stage 2 (user, 19 Nov)

The user's order: what to predict, how to find the true values, how to predict, train the
network, test it. Each step ends in a decision by the user.

| Step | Question | What we have | What is missing | Decision for the user |
|---|---|---|---|---|
| 1 What to predict | which guesses go in | the list (Note 5 section 1), the readers (Note 5 section 1b), the limits (section 3) | the 2a numbers | keep or drop each guess after 2a |
| 2 How to find the truth | where each true value comes from in the simulator | table below | two fixes in the 2a script (below) | approve the truth definitions |
| 3 How to predict | the guesser's build | G1 to G4, D18 (G4 or a hybrid); physics first (section 5, 2b) | the 2c results | which build |
| 4 Train it | data, loss, size | Gaussian loss (section 2c); the 2a data | the history layer sizes (section 4) | layer sizes and network size |
| 5 Test it | is it right, does it help | 2a to 2e (section 5) with draft pass rules | runs | pass rules |

**Where each true value comes from (step 2).** Simulator fields used by `stage2a_identify.py`.

| Truth | Source in MuJoCo | Right as written? |
|---|---|---|
| vx, vy, vz | base-link velocity in the body frame (`root_link_lin_vel_b`, the organisers' helper) | yes |
| height | base z in the world | yes on flat ground only; on rough ground it must be height above the ground under the base |
| contact (4) | a contact between each wheel collision geom and the floor | yes |
| slip (4) | rim speed `ω_w · R` minus the body's forward speed | **no**: wrong when turning or when the legs move the wheel. Fix: rim speed minus the speed of the wheel's contact point along the wheel's heading |
| grip, payload, slope, motor | the world drawn for the episode | yes |
| push x, y | the force applied this step | yes |
| torque use per joint | not recorded | **add**: `qfrc_actuator / effort limit`, needed for stage 3 and the 7 m/s question |

## 9. How much memory (RAM) the tests need

Worked out from the scripts. All runs go on PARAM CPU nodes; none on the laptop.

| Run | What takes memory | Size | Where |
|---|---|---|---|
| 1a frame check | one rollout of 100 steps, the policy, MuJoCo | under 1 GB | one CPU job |
| 1b rerun on dark | the bench, as in E8 | as E8: one CPU node, about 3 minutes | one CPU node |
| 2a collect | each worker: MuJoCo + policy, about 0.5 GB **(assumed)**; data: 320 bytes per step | 48 workers: about 24 GB; 400 episodes × 300 steps = 120 000 steps = 38 MB of data | one CPU node |
| 2a fit, history 50 | 120 000 samples × 50 frames × 57 numbers × 4 bytes = 1.4 GB, plus two copies while scaling | about 4–6 GB at the peak | same node |
| The policy on the Pi 4B | history 50 × 60 = 3 000 inputs; an actor of about 1 M parameters = 4 MB in float32 | a few MB; about 1 ms per step **(assumed)**, well inside 20 ms | Pi 4B (G13) |

A 48-core PARAM CPU node has far more memory than this, so memory does not limit any of these tests.

## 10. What is left in stages 1 and 2

**Stage 1**

| Item | State | Needs |
|---|---|---|
| 1a frame and history check | script written (`tools/check_frames.py`), not run | the user's `frames_match` (one TODO), then one CPU job |
| 1b on dark 2d8051d | done on 1700 and r10k (E8) | rerun on dark; dark is stateful, so check the bench resets it |
| 1c ranges for each case | waits for 1b on dark | — |
| 1d training with the cases keeps the speed | not started | GPU |
| 1e history layer sizes | proposal in section 4 | decision on the starting sizes, then GPU |
| GRU | out unless the grip running max fails (section 4) | decision |
| Wheel limit | settled: 45 rad/s (G17); the wheel clip will be fixed by the organisers (G16) | check D8 (±40) against the official clip once known |

**Stage 2**

| Item | State | Needs |
|---|---|---|
| Guess list | draft (Note 5) | 2a numbers |
| 2a | script written, not run | the two truth fixes (section 8), the dark policy on PARAM, the user's OK |
| 2b | sketch (section 5) | 2a data |
| 2c, 2d, 2e | planned | 2a and 2b; 2d needs GPU |

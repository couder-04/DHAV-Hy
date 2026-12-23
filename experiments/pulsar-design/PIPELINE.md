# The pipeline (draft for discussion)

Status: draft, 16 Nov 2026. Nothing here is decided: not the five robot stages (ledger O14),
not the training stages T1 to T6 (ledger O15). Choices are made by the user, after discussion
and an experiment. It puts the whole project on one page, the
way the motor-failure project has "inject, detect, allocate, hover, recover" and the geo-lock
project has "coarse retrieval, fine matching".

There are two pipelines. The first is what runs inside the robot. The second is how we build it
and prove it.

## A. Inside the robot, 50 times a second

```mermaid
flowchart LR
  S[1 Sense] --> F[2 Feel the world]
  F --> L[3 Set the safe limits]
  J[Joystick] --> L
  L --> M[4 Move]
  F --> M
  M --> G[5 Guard]
  G --> W[Motors]
```

| Stage | Plain meaning | Goes in | Comes out | How we test it alone |
|---|---|---|---|---|
| 1 Sense | Read the robot's own sensors | Gyro, gravity direction, joint angles and speeds, last action, the stick. 60 numbers per frame. How many past frames: not decided (ledger O12, note 3); every policy so far used 10 | A short history of motion | The 60 numbers are fixed. How many past frames we keep is our choice (note 3). Test: our training code builds the same frames as the organisers' evaluator |
| 2 Feel the world | Work out what cannot be measured about the whole environment and the terrain, not only the ground | The history | Ground: grip, slip, total resistance. Terrain shape: slope, bumps, steps, drops met so far. Load and hits: payload and where it sits, a push. The robot itself: body speed, height, which wheels touch, how strong the motors are. For each, how sure it is | Compare each guess with the simulator's true value |
| 3 Set the safe limits | Decide what is safe here: not only speed, but every quantity the next stage must respect | The stick and the guesses from stage 2 | The speed, turn and sideways request the robot will really follow (the smaller of "what the stick asks" and "what this world allows"). Candidates for more limits: how hard to speed up and brake, body height and tilt, rolling or running, step rhythm, torque margin kept back | Compare with the hand formulas from the mechanics notes |
| 4 Move | The learned policy: choose the gait and the 16 joint targets | The history, the guesses, the safe request | 16 joint targets | Tracking error on all three stick axes; falls; leg hits |
| 5 Guard | A backstop that stops the motors and joints from leaving their limits | The 16 targets | 16 targets inside the limits | Count how often it has to act (should be almost never) |

All five stages live in the one policy file we hand in. It sees only these frames.

**Update 28 Nov (stages 3 and 4).** Stage 3 is designed as physics caps + a terrain table + a learned fall-risk head +
a governor (D35 allows the hand-written parts). Its safe rule always includes R-a: no fall or leg hit within 1 s with
probability >= 1 - eps (D36). It hands S4 everything it computes for now, about 33 numbers (u, the caps now and over
the next 1 s, the torque margin, the risk, c - u, stand / push-hold flags; D42). After the organisers' review meet the
gate comes first (stable posture, no self-collision, no erratic motion, follows commands), then speed and COT; S3 adds
a smooth governor, nosedive and lean caps, a stand deadband, a reachable-speed cap and a torque margin (draft A1-A8).
Details: Pulsar Pipeline page, Stage 3 tab, R1-R23.

The names "Feel the world" and "Set the safe limits" and the lists in their rows are Claude's draft
wording after the user's comments of 16 Nov ("not just ground: the entire environment and the
terrain"; "not just speed: other parameters as well, what we need"). Which guesses and which limits
we really keep is settled in the stage 2 and stage 3 discussions (ledger O6, O18).

Recovery from a push, a slip or a stumble is not a separate box. It is part of stage 4, but it is
tested as its own item.

**How this lines up with the motor-failure pipeline**

| Motor-failure project | This project |
|---|---|
| Inject the failure | Inject the world: friction, drag, bumps, slope, payload, pushes, delay (pipeline B, step 2) |
| Detect the failure | Feel the world (stage 2) |
| Allocate control | Set the safe limits, then move (stages 3 and 4) |
| Stable hover | Stable running at the requested speed |
| Recover | Recover from pushes, slips and stumbles |
| Readiness level | Readiness ladder (pipeline B, step 6) |

## B. How we build it and prove it

| Step | Plain meaning | What it produces | State |
|---|---|---|---|
| 1 Mechanics | Work out by hand what the robot can do: top speed, braking, turning, on each kind of ground | Formulas and target numbers | Notes 1 and 2 drafted; 3 to 5 to write |
| 2 World | Write down every quantity that defines a situation, and its range | One scenario table | Draft list only |
| 3 Train | Teach the policy in stages, each with a pass rule | A trained network | Not started |
| 4 Test | Prove it does not fall, with many runs | Fall counts and speeds | Tools exist; 6 experiments done on old policies |
| 5 Submit | Check the contract file, then hand in | A submission | Not started |
| 6 Readiness | Climb a ladder from "works in our simulator" to "works on the robot" | A level, 1 to 5 | Not started |

### Step 3 in detail: the training stages

Each stage adds one skill. We move on only when its pass rule holds.

**Every stage, every pass rule: 0 falls and 0 self-collisions (leg hits)** (user's comment, 16 Nov;
the organisers' rule G7). The table lists only what each stage needs on top of that.

| Stage | Skill | Where | Pass rule (draft), on top of 0 falls and 0 self-collisions |
|---|---|---|---|
| T1 | Roll and steer: follow the stick forward, sideways and in turns | Up to 3 m/s, every ground | All three axes followed, in 30 runs per ground |
| T2 | Change gait: go from rolling to running smoothly | 3 to 5 m/s | Speed follows the command with no jump |
| T3 | Sprint: reach the ceiling from the mechanics notes | Good ground | Within 10 % of the ceiling; stops cleanly from top speed |
| T4 | Slow down by feel: bad ground, bumps, steps, kerbs | Every ground and shape | Slows itself |
| T5 | Take a hit: pushes, payload, delay, sensor noise | Everything | Stays up and recovers |
| T6 | Two versions: official motor limits, and the 80 % torque rule | Everything | Both pass T1 to T5 |

### Step 4 in detail: the test ladder

| Rung | Runs | Purpose |
|---|---|---|
| Smoke | 20 training steps | Catch a broken setup in minutes |
| Quick | 30 runs per test | Find common falls |
| Full | 900 clean runs | Claim a fall chance under 0.34 % |
| Organisers' evaluator | at the declared maximum, every terrain, with payload | Match what the judges run |

### Step 6 in detail: the readiness ladder

| Level | Meaning |
|---|---|
| 1 | The formula is checked against the simulator |
| 2 | Clean in our own test suite |
| 3 | Clean in the organisers' evaluator at the declared maximum |
| 4 | Clean with delay, noise and a second physics engine |
| 5 | Clean on the real robot |

## Open idea: a small world model inside the policy (user's question, 16 Nov)

The user is not yet sure about the five stages (sense, feel, set limits, move, guard, then test).
The question: could the policy carry a small model of the world, imagine the next 2 to 5 s, and
correct itself before it moves? Ledger O17. Nothing decided.

**What a world model is.** A small network that answers: "if I do this action now, what will the
next frames look like?" It learns this from the same training runs. We already have every sensor
it would need, so it adds no input.

**Three ways to use one**, from cheap to costly:

| Way | What it does | Cost per step | Catch |
|---|---|---|---|
| W1 Teacher only | During training, the policy must also predict the next frames. Prediction is thrown away at the end; it only makes the policy understand the world better | none at run time | It does not plan; it only helps learning |
| W2 Short look-ahead | Before each step, imagine 0.1 to 0.5 s ahead for the planned action. If it predicts a fall or a leg hit, pick a safer action. This could sit in stage 5, Guard | a few small passes | Needs to be right exactly in the rare dangerous moments |
| W3 Full planning | Try many actions, imagine 2 to 5 s ahead for each, pick the best | 100 to 250 imagined steps for every real one, every 20 ms | Errors grow with each imagined step; much slower; harder to train |

**Two limits that matter for us.**

1. **The robot is blind.** It can imagine its own body well, but it cannot imagine a step or a
   bump it has not touched yet. So looking 2 to 5 s ahead mostly predicts the ground it already
   felt. That makes W3 weaker for us than for a robot with a camera.
2. **Time and file.** Everything must run inside the one policy file within 20 ms, on whatever
   computer the organisers use. The memory the evaluator never clears (note 3, option D) also
   applies if the model keeps state.

**What others did** (from memory, not re-read yet; a proper paper search can follow): HIMLoco and
DreamWaQ train the policy to predict the next state (close to W1); DayDreamer learned a real robot
walk with a full world model (close to W3, but slow walking).

**Where it fits.** W1 changes training, not the five stages. W2 widens stage 5. W3 would replace
stages 3 and 4 with "imagine, compare, choose". So the answer could change the pipeline, which is
one more reason O14 stays open.

**How we could test it (draft, not run, needs your OK):** train the same recipe with and without
W1, compare falls, leg hits and how well stage 2 guesses. W2 and W3 only after that.

## Answers (16 Nov)

1. Five stages: still draft. Claude kept them and fixed one row; the user decides after reading.
2. Training stages T1 to T6: still draft. The user's first answer was "yes, this order", but it is
   not a choice until it is discussed.
3. First part: the robot pipeline in order, starting with stage 1, Sense (note 3).

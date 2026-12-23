# Note 5: Stage 2, feel the world

Status: draft for discussion, 16 Nov 2026. Nothing here is decided. Started while the 1b bench
job runs (user: "let's go for stage 2").

**What it does.** From the history (stage 1), guess what the robot cannot measure about itself and
the world. Stages 3 (set the safe limits) and 4 (move) use the guesses.

Three questions to settle, in order:

1. **What** do we guess? (section 1)
2. **How** do we build the guesser? (section 2)
3. **How** do we test it? (section 3)

## 1. What to guess

The draft list (ledger O6), with one plain test for each: can it be worked out from the 60
numbers at all? The **Can we tell?** column is Claude's reasoning from the mechanics, not measured.
Sub-stage 2a measures it.

| Group | Guess | Can we tell from the history? | Who uses it |
|---|---|---|---|
| The robot | Forward and sideways body speed | Mostly: wheel speed × radius plus leg motion gives it while wheels grip. Slip breaks it | stage 3 (speed limit), stage 4 |
| | Body height | Yes: leg angles give it on flat ground | stage 3 (height limit) |
| | Which wheels touch | Yes: a wheel in the air spins freely, its motor effort drops | stage 4, guard |
| | Motor strength left | Weakly: compare effort asked with motion got | stage 3 (torque margin) |
| | Delay (D1, ledger O22) | Likely: last actions against when the joints really move | stage 4 |
| Ground | Grip (friction) | **Only when it slips.** On a grippy road it is invisible until the limit is reached. Best case: "at least this much" | stage 3 (braking, turning) |
| | Slip | Needs body speed, which itself needs grip: the two are guessed together | stage 3, stage 4 |
| | Total resistance | Yes, as one lump: wheel effort at steady speed. Rolling, drag and slope mix together | stage 3 (top speed) |
| | Friction parts (O19 vector) | Probably not one by one; only as lumps | maybe none |
| Terrain | Slope | Yes: gravity direction gives body tilt, leg angles split it into slope and body pitch | stage 3, stage 4 |
| | Bumps, steps, drops met so far | Only after touching them (blind). Past only, never ahead | stage 4 |
| Load and hits | Payload mass and where it sits | Yes, slowly: joint effort when standing and rolling | stage 3, stage 4 |
| | A push | Partly: a sudden turn or tilt with no command behind it | stage 4 (recovery) |
| Each guess | How sure it is: **one for every guess (user, 17 Nov; D17)** | Can be trained as a second number per guess | **input to the next stages**: stage 3 and stage 4 get every guess and its "how sure" number |
| Extra | A learned summary (no name) | Whatever else helps; no true value to check | stage 4 |

**Two things to see in this table.**

- **Grip is the hard one.** The robot learns its grip only by losing it. So stage 3 cannot ask
  "how much grip is there?". It can only ask "have I seen slip yet, and how much grip did that
  show?".
- **Yaw rate needs no guess.** The gyro measures it directly.

## 1b. Where each guess is needed, how others do it, what we could do new

User's question (17 Nov): where do we need variables, which ones, how does the literature do it,
and how do we innovate? A guess is worth building only if a later stage reads it. So the table
starts from the reader.

**Where they are needed (the reader decides the list).**

| Reader | Needs | Why |
|---|---|---|
| Stage 3, set the safe limits | body speed, grip seen so far, total resistance, slope, payload, motor strength left, how sure each is | every limit is "the most this world allows": a speed limit needs a speed, a braking limit needs grip |
| Stage 4, move | the same, plus wheel contact, push, bumps met, delay | to pick the gait and correct it |
| Stage 5, guard | wheel contact, push | to act fast when something goes wrong |
| Tests only | everything named | each guess is checked against the simulator's true value |

**How others do it, and our idea for each.** The literature column is from memory and from the
team's repos, not re-read; a paper check can follow.

| Guess | How others do it | What we could do new |
|---|---|---|
| Body speed | a network trained on the true speed: concurrent estimator (Ji et al. 2022), HIMLoco, DreamWaQ | **physics first, network second**: wheel speed × radius plus leg motion gives a speed (note 1, M5); the network learns only the correction for slip. Smaller, and right by construction while wheels grip |
| Wheel contact | contact probability from a network (Ji et al. 2022); from foot force with a threshold in classic state estimation | from motor effort (note 3, section 3b): a wheel in the air needs almost no torque |
| Grip | hidden inside a learned summary (RMA); tyre slip models in cars | **a lower bound that only grows**: "at least this much grip, seen when we last slipped", slowly forgotten. It is honest about what can be known (section 1) |
| Total resistance | not named in legged work; in cars, from drive torque at steady speed | wheel effort at steady speed, one lump. Stage 3 reads it for top speed |
| Slope | from the gravity direction; classic robots fit a plane through the foot positions | the gravity direction minus the body pitch the legs explain |
| Payload | inside RMA's learned summary (mass and centre of mass were among its true values) | from joint effort while standing and rolling, on the slow layers of the history (D12) |
| Push | a disturbance observer (classic robot arms and legs) | the gap between the motion we expect for our last action and the motion we got |
| Delay | usually not guessed; trained over a range (Li and Sun 2026) | D1: compare last actions with when the joints really moved (O22) |
| How sure | rarely done in locomotion; two outputs per guess, or several guessers that vote | **D17:** every guess has a "how sure" number, and both go into stage 3 and the stage 4 policy. Stage 3 is careful when it is low; the policy learns what low means |

**Three ideas that go across the whole list.**

1. **Match each guess to a history layer (D12).** Fast guesses (contact, push) read the raw
   recent frames. Slow ones (payload, grip, resistance) read the thinned frames and the running
   averages. Each guess gets only what it needs.
2. **Leave the command out of the guesser** (Note 6, section 2). The guesser then cannot copy the
   command as its speed.
3. **Physics where we have it, learning for the rest.** Speed, contact and resistance have
   formulas from notes 1 to 3. The network learns what the formula misses.

Each idea is tested in sub-stage 2c against a plain guesser on the same recipe.

## 2. How to build the guesser

Four families, all used on legged robots. The team has run two of them before (RMA in
`sim2real-policy`, HIMLoco in the `him_s2r` runs).

| Option | How it works | Named guesses we can check? | Seen in |
|---|---|---|---|
| G1 None | The policy reads the history and learns everything inside itself | No | plain PPO with history (policy 1700) |
| G2 Hidden summary | Training step 1: a teacher sees the true world and squeezes it into a few numbers. Step 2: the robot's guesser learns to produce the same numbers from the history | No, only the summary | RMA (Kumar et al. 2021) |
| G3 Named guesses | The guesser is trained to output real quantities (speed, height, contact...) against the simulator's true values, at the same time as the policy | Yes | Concurrent estimator (Ji et al. 2022) |
| G4 Named + summary | G3 plus a learned summary for the rest | Yes, for the named part | DreamWaQ (Nahrendra et al. 2023), HIMLoco (Long et al. 2024) |

**What changes between them, in plain words.**

- **Can we check it?** Only G3 and G4 give numbers we can hold against the truth. Stage 3 needs
  named numbers (a speed limit needs a speed). So G1 and G2 would leave stage 3 with nothing to
  read.
- **One training run or two?** G2 needs two steps (teacher first, then guesser). G3 and G4 train
  in one run.
- **Size.** The guesser is a small network inside the policy file. Whether it counts toward the
  1 million actor parameters is not known (ledger G8).
- **The world-model idea (O17, W1)** fits here: "predict the next frames" is one more training
  target for the guesser. HIMLoco already does something close.

**Chosen for now (user, 17 Nov; ledger D18): G4, or a hybrid of G1 to G4.** G4 already holds
named guesses and a learned summary; 2c checks it against the others.

## 3. How to test it (draft sub-stages)

| Sub-stage | Question | How | Needs |
|---|---|---|---|
| 2a Which can we tell | which guesses are possible from the history at all? | drive the dark `2d8051d` policy (user, 17 Nov) in the simulator with the world varied, record history and true values, fit a small network per quantity, read the error | CPU only, no policy training |
| 2b Which help | which guesses make the robot better? | train with the **true** values handed to the policy (the best case), then remove them one by one | GPU training |
| 2c Which builder | G1 to G4 on the same recipe | falls, leg hits, speed, guess error | GPU training |
| 2d How fast it reacts | after the grip or load changes, how long until the guess is right? | change the world mid-run, time the guess | after 2c |

2a can run on the PARAM CPU nodes like 1b. It answers the **Can we tell?** column with numbers
instead of reasoning. The runner script would need to be written and shown first.

**2a as written (17 Nov, `tools/stage2a_identify.py`, not run).** Part 1 drives one policy with
the organisers' rollout, unchanged, on flat ground. Every episode gets a random world: grip, a
payload of 0 to 10 kg, a slope of -10 to 10 deg (made by tilting gravity), motor strength, and in
half the episodes a 100 to 200 N push. At each step it records the frame the policy got and 18
true values: body speed (3), height, wheel contact (4), wheel slip (4), grip, payload, slope,
motor strength, and the push. Part 2 trains one small guesser per setting: history 6, 25 or 50
frames, with or without the command. Each guesser outputs a guess and a "how sure" spread for
every value (D17). Reported on held-out episodes: the error, the share explained (R²), and how
often the truth lies inside one spread (68 % if the spread is honest). Not covered yet: rough
ground, steps and delay.

## 4. Building it module by module (user, 17 Nov)

The user's plan: test each stage on its own, then join them, then train. Draft order:

| Step | Module | Checked by |
|---|---|---|
| M1 | Stage 1 code: build the history layers (D12) from the evaluator's frames | 1a (same frames as both evaluators), E7 (length accepted) |
| M2 | Stage 2 code: the G4 guesser, trained on 2a's recorded data | 2a's errors and spreads |
| M3 | Join M1 and M2 in one policy file, without a stage 4 policy yet | the guesses run inside the evaluator on recorded episodes; time per step on a Pi-4-like CPU (G13) |
| M4 | Train stage 4 with M1 and M2 inside the training world | falls, leg hits, speed, guess error during training |
| M5 | Add stage 3 limits and stage 5 guard (hand-written, G11) | same tests, plus how often the guard acts |

Each step starts only when the one before passes.

## 5. Questions for the discussion

1. Is the list in section 1 the right one? Anything to add or drop?
2. Which builders (G1 to G4) do you want in the comparison?
3. Should 2a run now on PARAM, as 1b does?

# Note 8: What is left to test, and how we read each result with maths

Status: 20 Nov 2026, draft. Asked by the user: what is left to test, and then analyse everything
mathematically. Nothing here is decided.

## 0. The story in plain words

Right now three things run. On Kaggle, the stage 2 notebook (2a, 2b, 2c, 2e with 400 episodes)
and the stage 1 notebook (1b on dark). On PARAM, nothing: our Python cannot start on the compute
nodes any more, so the job was cancelled.

When a result comes back, a number alone is not enough. We need to know how sure we can be of it.
A guesser that looks good on 8 test episodes may look bad on 80. A policy that never fell in 18
trials may still fall 1 time in 10. So every test below has two parts: what it measures, and the
maths that says how far we can trust it.

The maths is the same few tools again and again:

- **Counting failures:** if nothing failed in n tries, the true failure chance is still below
  about 3/n (rule of three, 95 %).
- **A rate with an error bar:** for a pass rate p from n tries, the error bar is about
  ±1.96·√(p(1−p)/n). For small n we use the Wilson interval instead, which never goes below 0 or
  above 1.
- **Resampling (bootstrap):** draw the test episodes again at random with replacement, 1 000
  times, and recompute the number each time. The spread of those 1 000 numbers is its error bar.
  We resample whole episodes, not single steps, because steps inside one episode are alike.
- **A fair comparison:** two versions differ only when the gap between them is larger than their
  error bars, and both were tested on the same episodes (paired).

> **Remember**
> - Running now: Kaggle stage 2 (400 episodes) and Kaggle 1b on dark. PARAM: nothing (Python hangs there).
> - Every result gets an error bar, from counting, a rate formula, or resampling by episode.
> - Two versions differ only when the gap is bigger than the error bars, on the same episodes.

## 1. What is left to test

| Test | Question | State | Needs |
|---|---|---|---|
| 1a | do our frames and history match every evaluator's? | script ready | your `frames_match`, then one short CPU run |
| 1b on dark | which real-robot problems does dark survive? | **running on Kaggle** | — |
| 1c | the training range for each problem | waits for 1b | no new run |
| 1d | does training with the problems keep the speed? | not started | GPU, a training setup |
| 1e | how big each history layer should be | partly inside 2c (CPU) | full test needs a GPU |
| 2a | can each guess be worked out? | **running on Kaggle** (400 episodes) | — |
| 2b | how good are the hand physics formulas? | **running on Kaggle** | — |
| 2c | which input design is best? | **running on Kaggle** | — |
| 2e | does the "how sure" number stay honest with real-robot problems? | **running on Kaggle** | — |
| 2d | do the guesses help the policy? | not started | GPU, a training setup, 2a–2c results |

## 2. How each result will be read

### 1a: frames and history

- **Measure:** the largest difference, number by number, between our frame and each evaluator's
  frame, for each term (command, gyro, gravity, joints, last action). Same for the whole history.
- **Maths:** none beyond the maximum. Same code on the same computer gives the same float32
  numbers, so the expected difference is 0; any difference above 1e-6 is a real mismatch, not noise.
  Precision check (F2): float32 against float64 actions, pass at a largest difference of 0.001.

### 1b on dark: which problems it survives

- **Measure:** for each problem and strength, the share of trials that pass, on the scenarios dark
  passes with no problem added. Each strength has 6 scenarios × 3 seeds = 18 trials at most.
- **Maths:** 18 trials is few. 18 out of 18 passed only tells us the failure chance is below
  3/18 ≈ 17 %. A pass rate of 15/18 has a Wilson interval of about 61 % to 94 %. So we compare dark
  with 1700 and r10k only where the intervals do not overlap.
- **Then 1c:** for each problem, the training range should go past the strongest level the tests use,
  so the policy has seen worse than it will meet. Levels that already pass at 100 % with no training
  are low on the list.

### 2a: can each guess be worked out

- **Measure:** for each guess, the error (RMSE), R² (1 = perfect, 0 = no better than always
  guessing the average), and the share of truths inside one "how sure" spread.
- **Maths:**
  - With 400 episodes, 80 are held out. The error bar on the "inside one spread" share is about
    ±1.96·√(0.68·0.32/80) ≈ ±10 %. So an honest spread shows 58–78 %, not exactly 68 %.
  - Error bars on R² and RMSE come from resampling the 80 held-out episodes.
  - The straight-line fit (ridge) is the floor for the network. If the network does worse than a
    straight line, the network setup is the problem, not the data.
  - World values (grip, payload, slope, motor) are one number per episode. For them the real sample
    size is the number of episodes (320 for training), not the number of steps.
- **Decision rule (draft):** keep a guess when R² ≥ 0.8 with its lower error bar above 0.6; keep grip
  only as a lower bound.

### 2b: the hand physics formulas

- **Measure:** the same error and R² for each formula, on the same held-out episodes as 2a.
- **Maths:** three numbers per guess: formula, network, floor (Note 7 section 3). The ratio
  network/formula says whether learning adds anything; network/floor says how much is left to gain.
  In clean simulation the sensor-bias floors are near zero; they matter in 2e.
- **Known result to check:** wheel speed alone should explain little of dark's body speed, because
  dark pushes with its legs past the wheel top speed (45 rad/s ≈ 3.9 m/s at the rim).

### 2c: which input design

- **Measure:** the error per guess for plain, layered, and layered plus physics, each over 3 seeds.
- **Maths:** the same held-out episodes for all three (a paired comparison). A version is better for
  a guess only when its mean error is lower by more than the larger spread over seeds. 3 seeds is a
  small number, so a narrow win is "not shown", not "worse".

### 2e: real-robot problems

- **Measure:** two runs. Trained clean and tested with problems; trained and tested with problems.
- **Maths:** a calibration check. For an honest Gaussian spread, the share of truths inside 0.5, 1
  and 2 spreads should be 38 %, 68 % and 95 %. Trained clean and tested with problems, we expect the
  shares to drop (over-sure). Trained with problems, they should come back near 38/68/95.
- **What it decides:** whether the guesser must be trained with the stage 1 problems switched on.
  The expected answer is yes, and 2e shows how much.

### 2d: do the guesses help the policy (later, GPU)

- **Measure:** falls, leg hits, and speed (average over 6–8 m/s commands, top speed), with and
  without the guesses as input.
- **Maths:** falls and leg hits by counting (rule of three: 0 falls in 900 trials means below
  0.34 %). Speed with an error bar over training seeds (at least 3). The guesses help only if falls
  and leg hits do not rise and speed or a hard case (payload, slope, push, low grip) improves by more
  than the seed spread.

## 3. What is still an assumption

| Assumption | Where | How we check it |
|---|---|---|
| knee lever arm 0.1 m | payload floor (Note 7 section 3) | measure it from the robot file |
| each worker needs about 0.5 GB | RAM estimate | read the Kaggle or PARAM memory use |
| step-major history is newest first | `stage2a_identify.py` | not needed for dark (term-major); check before another policy |
| the bench wrapper resets dark correctly | `tools/dark_reset_policy.py` | the 1b run itself: no trial should start mid-gait |

## 4. Three-way reading of E13 (Claude, Codex, Antigravity; 20 Nov)

The user asked for the results to be discussed between Claude, Codex (gpt-6.2-sol, high) and
Antigravity (gemini-4-neon-high). All three got the same brief (`results/stage2/analysis_E13/brief.md`);
their full answers are in the same folder. Claude wrote its own view before reading theirs.

**The story.** All three read the results the same way at the core. The guesser can learn the robot's
own motion well: speed, height, slope, slips. It struggles where the world hides itself: grip shows only
when a wheel slips, and slope, load and grip all look like "the motors work harder". Pushes are real but
the test asked the question the wrong way. And the biggest open risk is not in these numbers at all:
every frame came from one driver policy, so the guesser may have learned that policy's habits.

| Question | Claude | Codex | Antigravity | Agreed? |
|---|---|---|---|---|
| Anything misleading? | 2a has one seed per setting, and 2c's seed spread is large (forward speed 0.241 ± 0.048), so 2a gaps under about 0.1 are noise. World values count as 320 training episodes, not 120 000 steps | One driver; commands only to 6.5 m/s, so 6–8 m/s untested; check formula inputs and push count | 320 episodes for 3 000 inputs means overfitting; one driver; the 2c gain comes from the physics inputs, not the layering | **yes**: one driver, few episodes, sprint speeds untested |
| Keep | speeds, height, slope, slips, contact as a probability; payload and grip with their spreads | speeds, height, slip; slope after a fault test; contact as a probability; payload and grip **not** in the first policy test | speeds, height, slope, slip, a redesigned push; payload and grip cautiously | mostly; **split on payload and grip** |
| Drop | motor strength, delays, push force per step | motor strength, delays, push flag as it is | motor strength, delays | **yes** |
| Slope, load, grip blur | slope is now known well, so give the network "effort left after slope" as a physics input; let grip stay a lower bound | vary all three across the same commands (uphill, downhill, braking); if still mixed, one learned summary | physics inputs (static leg effort, effort against acceleration); one "total resistance" summary | **yes**: physics inputs, or one combined summary |
| Pushes | a yes/no classifier with weighted loss; also a "surprise" signal (motion the last action does not explain) | onset classifier with hard negatives (braking, slip, touchdown); report catches, false alarms per minute, delay | predict the speed jump or "pushed now" with up-weighted push steps | **yes**: a proper weighted detector, judged by catches and false alarms |
| Over-sure spread | train with the real-robot problems on; scale each spread on separate calibration episodes | the same: one multiplier per output, check 68 % and 95 % | the same, plus a spread floor | **yes** |

**What all three put next, in order (for the user to decide):**

1. **Offline fixes on CPU, no new physics needed for most:** push detector, spread calibration,
   "effort after slope" input, fix the 2b slope sign, episodes with commands up to 8 m/s, and
   whole-episode resampling for error bars.
2. **Cross-policy check:** test the guesser trained on dark's frames on frames from another policy
   (for example 1700). If it breaks, the guesser must be trained inside the new policy's own training,
   which the 1e × 2d grid already does.
3. **A short closed-loop pilot before the full grid:** guesser off against on, same history and inputs,
   a few seeds; falls and leg hits first, then speed; plus the Pi 4 timing (20 ms).

> **Remember**
> - All three agree: speed, height, slope, slips are learnable; motor strength and delays are not.
> - The real open risk: one driver policy, and no data at 6–8 m/s.
> - Pushes need a proper detector; spreads need a calibration step.
> - Open choice for the user: payload and grip in the first policy test, or not.

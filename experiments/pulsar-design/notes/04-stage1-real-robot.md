# Note 4: Stage 1 in depth: what the real robot does to the frame

Status: draft for discussion, 16 Nov 2026. Asked by the user: think deeper about stage 1, list
what we miss, model each case, and plan experiments to decide them. Nothing here is decided
unless it carries a D number.

**Sources.** Problem statement section 7 ranges, as copied in the team's `xfarm/randomisation.py`
(given). The environment suite tests (`envsuite/scenarios_v12.py`, given). The team's private
repo `sim2real-bench`, 30 factors (its own README says every range is assumed). The team repo
`sim2real-policy` (RMA policies, 25-frame history, trained on those factors). Two papers read:
Li and Sun 2026 (2610.32277), Weddington et al. 2026 (2607.26434).

## 1. The idea in one line

Between the real sensors and the network, the 60 numbers get late, noisy, biased, stale or
coarse. Each such effect is one "case". For each case we need: a model, a range, a reason for
the range, and a test that shows the policy survives it.

## 2. The cases

Status: **D** = decided, **P** = proposed here (not decided), **M** = missing so far.

**Timing**

| Case | What happens | Model | Range: given / proposed | Status |
|---|---|---|---|---|
| T1 Command delay | targets reach the motors late | delay buffer on the targets | given 0–40 ms legs, 0–20 wheels; ours 0–60, wheels half | D11 |
| T2 Observation delay | the frame is old | delay buffer on gyro, gravity, joints | given 0–20 ms; ours 0–40 | D11 |
| T3 Delay jitter | the delay changes every step | redraw the delay each step, or hold it with a chance | bench 5–40 ms; start 0–20 | D14 (range by 1b) |
| T4 Frame drop | the same old frame arrives twice | repeat the last frame with a chance | bench 1–10 % of steps; start 0–5 % | D14 (range by 1b) |
| T5 Loop-rate jitter | the 20 ms step is sometimes 18, sometimes 24 | vary the control period | bench ±5–30 %; start ±10 % | D14 (range by 1b) |
| T6 Driver smoothing | motor drivers smooth the targets | low-pass on targets | bench 0.2–0.8; range from 1b | D14 (range by 1b) |

**Sensing**

| Case | What happens | Model | Range | Status |
|---|---|---|---|---|
| S1 Gyro noise | random jitter | add noise each step | contract ±0.2; suite σ 0.02; start: contract value | D15 (range by 1b) |
| S2 Gyro bias and drift | a slowly wandering offset | bias per run + slow random walk | given IMU bias ±0.03; bench 0.005–0.04 rad/s; start ±0.03 | D9 (range by 1b) |
| S3 Gravity bias | the robot thinks it leans a little | offset per run | given ±0.03; bench 0.005–0.04; start ±0.03 | D15 (range by 1b) |
| S4 Gravity lag | the IMU filter lags in braking and impacts | low-pass on gravity direction | none anywhere in team code; start 20–100 ms (assumed) | D15 (range by 1b) |
| S5 Joint angle errors | noise, wrong zero, coarse steps | noise + offset per joint + rounding | contract ±0.01; bench offset 0.005–0.04 rad, steps 0.0005–0.006 rad; start: offset 0–0.02, steps 0.001 | D15 (range by 1b) |
| S6 Joint speed noise | real speed is often worked out from angles, so it is noisy | noise, or compute speed from angles in simulation too | contract ±0.5 rad/s; start: contract value | D15 (range by 1b) |
| S7 Gear play and flex | the encoder reads a slightly different angle than the real one | angle lags by half the play; angle + c × torque | bench play 0.002–0.02 rad; flex 0.0002–0.002 rad/(N·m); start: play 0–0.01, flex 0–0.001 | D15 (range by 1b) |

**Start and format**

| Case | What happens | Model | Range | Status |
|---|---|---|---|---|
| F1 History start fill | the evaluators fill the history differently at the start | train with all three fills | organisers' script: copies of the first frame; suite v1.1 and v1.2: same; suite v1.2.1: standing frames. Our `deploy.yaml` can set `history_init`; the organisers' scripts ignore it (see below) | to test (1a) |
| F2 Number precision | float32 on the Pi against float64 | compare outputs | bench gate: difference ≤ 0.001 | to test (1a) |

**F1 and F2 are tested, not modelled (user, 16 Nov: "need to test").** What the code says about F1
(read, not run): the organisers' scripts read only `history_backfill_first_frame` and ignore
`history_init`; the evaluation script defaults it to true, the sim2sim script to false. The suite
reads both, and `history_init` wins. So if our `deploy.yaml` sets
`history_backfill_first_frame: true` and `history_init: current`, all of them should start with
copies of the first frame. The tests, in sub-stage 1a:

1. **F1 start fill.** Log the first history each evaluator builds with our file and compare. Then
   start a trained policy many times from each fill (first-frame copies, standing frames, zeros):
   no fall and no leg hit in the first 2 s.
2. **F2 precision.** Run the same frames through the policy in float32 and float64: largest
   difference at most 0.001, and the same result on the Pi.
| F3 Command steps | the stick jumps or ramps | part of the command model (D2) | not stage 1 | later |

## 3. What the papers add

- **Train delay wider than needed.** Li and Sun 2026: policies trained without delay survive only
  20 to 30 ms, and fail within one 10 ms step beyond it. Training with 0 to 50 ms moved the margin
  to 50 to 70 ms, at a small cost in accuracy. A 0 to 20 ms range sits inside what an untrained
  policy already tolerates, so it buys nothing. This supports D11 (0 to 60 ms).
- **Joint speed from cheap encoders can be very noisy.** Weddington et al. 2026 measured speed
  noise of 3.17 rad/s when speed is worked out from angles at 25 Hz, and found that beyond some
  noise the network does better ignoring the channel. Our robot's encoders are unknown, so S6
  matters until measured.
- **Memory type and delay.** The same paper found an LSTM handled a 76 ms delay where a GRU did
  not train. One robot, one study; it is a note for F4 of D12, not a result for us.

## 4. Sub-stages and experiments to decide them

Stage 1 is finished when each case has a model, a range and a passed test. Proposed order (none
run; each needs your OK, and steps 1b to 1e need a server):

| Sub-stage | Question | How | Needs |
|---|---|---|---|
| 1a Fidelity | do we build the same frame and history as each evaluator? | record states in the evaluator, rebuild the frame in our code, compare all 60 numbers; all three start fills | one evaluator run |
| 1b Which cases matter | how much of each case does an existing policy already survive? | run `sim2real-bench` on an existing team policy (for example `sim2real-policy/r10k_it399`), all timing and sensing factors, 4 levels each | CPU server, no training |
| 1c Set the ranges | ranges per case | given range where one exists; otherwise the bench level just above where 1b breaks, so training covers it with room | 1b's result |
| 1d Does training on them work | does a policy trained with the cases keep its speed? | same small recipe, cases off against on; compare falls, leg hits, speed and bench margins | GPU training |
| 1e History sizes | how big is each layer of D12? | sweep in the same recipe | GPU training |

Pass rule (draft): every case passes at least its given range with zero falls and zero leg hits,
and the bench margin covers our training range.

## 5. Exact plan for 1a and 1b (asked by the user, 16 Nov; not run, needs your OK)

**Where.** PARAM Rudra, account `CLUSTER_USER`, CPU partition `cpu`, one 48-core node per job.
Only inside `/scratch/CLUSTER_USER/pulsar_cluster`. Usual settings: `--mem=0`,
`--exclude=rpcn460`, `MUJOCO_GL=glfw`. No GPU, no training.

**Or on Kaggle (user's question, 16 Nov).** Allowed by our rules for small checks like these, as a
**private** kernel with your token. Cloud Run is out: GCP was dropped and its billing is closed,
and it is made for short web requests, not hour-long jobs.

| | PARAM CPU node | Kaggle private kernel |
|---|---|---|
| Cores | 48 | 4 |
| Time for 1a + 1b | about 1 h | about 2 h (fits the 12 h limit) |
| Login | you log in (captcha) | your Kaggle token, already on the laptop |
| Organisers' evaluator and robot files | already on scratch | **only from your own private dataset**: Claude may not upload the organisers' code or robot files anywhere |
| Team repos (bench, policy) | cloned with your GitHub token | your token as a Kaggle secret, or a private dataset (needs your OK to upload) |
| Privacy | stays on scratch | check after every push that kernel and datasets are private |

**Which policies.** From 17 Nov (user: "for all use the dark latest policy as it is scored
good"): the main policy for every stage test is the latest dark submission. The two below stay as
the reference already measured in E8.

| Policy | Why |
|---|---|
| **dark `2d8051d` (`F3v7`), main from 17 Nov** | ranked 6th on the organisers' leaderboard, 6.54 m/s, no fall, no self-collision. MLP actor plus gait generator plus hand-written layer; 6-frame history; keeps state between calls. Not yet on PARAM; not yet run in 1a or 1b |
| `r10k_it399` from team repo `sim2real-policy` | trained on all its modelled factors; 0 falls, 0 leg contacts in its own suite run; 25-frame history |
| `1700`, the organisers' baseline (already on the cluster from E1 to E5) | trained without these cases |

**Step A. Setup, once (about 15 min).** You log in. In `$ROOT/src`, clone `sim2real-bench` and
`sim2real-policy` from the team org (you type a GitHub token with `read -rs`; it is unset after).
Make a uv environment for the bench (CPU torch). Point it at the robot assets already listed in
`$ROOT/cluster.env`.

**Step B. Sub-stage 1b (one job, about 15 to 30 min).** First a `--dry-run` for the exact trial
count and time. Then, on one node, both policies side by side, 24 workers each:

    python -m envsuite real --policy <final.pt> --scenarios default \
      --factors cmd_delay_leg,cmd_delay_wheel,obs_delay,cmd_jitter,frame_drop,action_filter,control_rate_jitter,gyro_bias,gravity_bias,encoder_offset,encoder_quant,backlash,joint_compliance \
      --seeds 3 --workers 24 --combined 0 --adversarial 0 --out $ROOT/runs/stage1/1b/<policy>

That is the 13 bench factors that belong to stage 1, at the bench's 4 levels each, on its 6 default
scenarios, 3 seeds: about 950 trials per policy. Combined and worst-case searches are off; stage 1
looks at one case at a time. The bench's parity gate also gives F2 (float32 against float64).

What we read from it: for each case, the strongest level each policy survives at 90 % or more, and
whether that covers our starting range. That sets the ranges (1c).

**Gap.** The bench has no factor for gyro noise level, gyro drift (a wandering bias), gravity lag
or joint speed noise. Those four are tested later in our own training world (1d), or added to the
bench as a small extension if you prefer.

**Step C. Sub-stage 1a (one job, about 10 min).** A small runner script (to be written in
`design/tools/`, shown to you first) that leaves every evaluator file unchanged. It loads one policy
through the organisers' evaluation script and through the suite, and records for the first 100
steps the frame each one hands the policy, plus the simulator state. It does this for four start
settings: `history_backfill_first_frame` true or false, and `history_init` current or standing.
Then it compares:

1. the 60 numbers between the evaluators, and against a frame rebuilt from the simulator state
   (check 1);
2. the history layout and the start fill (check 2 and F1).

**Step C as written (16 Nov, `tools/check_frames.py`, not run).** It runs the organisers'
rollout unchanged on flat ground for 100 steps at 1 m/s, with a recording wrapper around the
network. The same raw signals then go through the suite's frame builder. Same state into both
builders, so physics differences cannot show up. Per start setting it reports: which fill each
evaluator used (copies, standing, zeros), the largest difference per term, and F2 (actions in
float32 against float64). Run on PARAM from a private copy of the organisers' scripts (they write
scene files), with `pulsar_benchenv`, both policies, a few minutes on the login node or one short
job.

**Found while reading the code (not run):**

1. **History layout.** With no `history_layout` in `deploy.yaml`, the organisers' scripts assume
   the old step-major order and the suite assumes term-major. So a file without the field gets a
   different input order in each. Our earlier `deploy.yaml` files all set it to term-major.
2. **Clipping.** The organisers' scripts clip each term by its own limits from `deploy.yaml`. The
   suite uses one limit for all terms.
3. **Start state.** The suite starts with small random joint offsets and adds sensor noise. The
   organisers' scripts start exactly at the default pose, without noise.

**Step D. Results.** Copy the reports and logs back to `design/results/stage1/`, log them as
experiments E8 (1b) and E9 (1a), and write the answers into Note 4 and the Stage 1 page.

**What I need from you.** An OK for steps A to C, the two policies (or others), and your login
and token at step A.

## 5b. Result of 1b (E8, 16 Nov; job 809160)

Both policies, 13 factors, 4 levels, 6 scenarios, 3 seeds. Success counted on the scenarios each
policy passes with no factor. Full table: `results/stage1/E8_1b_summary.txt`.

| | r10k_it399 | 1700 |
|---|---|---|
| Scenarios passed with no factor | flat, ripples, push (fails rough, steps, slopes) | all but rough 10 cm |
| Falls with no factor | 0 of 18 | 0 of 18 |
| Factors survived at every level (100 %) | 12 of 13 (all but encoder offset) | 10 of 13 |
| Below 100 % | obs delay 60 ms: 0.89; encoder offset 0.04 rad: 0.78 | gyro bias 0.04: 0.87; gravity bias 0.04: 0.87; encoder offset: 0.93 already at 0.005 rad, 0.60 at 0.04 |
| Joint limit hits in the sweep | 12 098 | 0 |

**What it says, in plain words.**

- Timing (T1 to T6) is not where either policy breaks, up to 60 ms delay and 10 % frame drop.
- **A wrong joint zero (encoder offset) is the weak spot for both.** 1700 already loses some runs
  at 0.005 rad.
- Gyro and gravity bias at 0.04 hurt 1700, the policy trained without them.

**Limits.** The bench's ranges are assumed. There are only 3 seeds. r10k is scored on fewer
scenarios. The parity result of 0.0 likely means both runs were float32, so F2 is not really
tested. Leg contacts and speed at 6 to 8 m/s were not read.

## 6. Questions for the discussion

1. Is the list of cases in section 2 complete, or do you see more?
2. Do you agree with the order of sub-stages 1a to 1e?
3. For 1b, may we use `sim2real-bench` from the team org as the stage 1 test harness?

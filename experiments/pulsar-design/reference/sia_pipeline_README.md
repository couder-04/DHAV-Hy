# sai_pipeline1

A training bundle, five trained policies and a head-to-head comparison for a 16-joint wheeled quadruped (22.9 kg) that has to run a straight 100 m dash as fast as possible without falling, stay in lane, keep joint torque legal, and stop cleanly.

Every policy here is **one plain feed-forward network**: 600 observations in, 16 joint commands out, 50 Hz, no memory, no gearbox or switching, no hand-written rules at deploy.
Everything was measured **in simulation only**. Nothing here has run on hardware, and no policy passes every rule (see "Limitations").

## 1. Which policy for what

| Policy | Where it comes from | 100 m dash at full stick | Brakes after the line | Everything course | Use it for |
|---|---|---|---|---|---|
| `a100_it1839` | the 3-stage recipe on a 80 GB A100, 16,384 robots; the best saved checkpoint, at 1,839 of the 2,090 iterations the run trained | 17.9 s | stops in 2.8 m, no fall | **5 of 6** runs complete | best all-round policy in the repo-like tests |
| `h100_it1677` | the same recipe on a 20 GB H100 slice, 8,192 robots; the last checkpoint saved before the job's time limit, stage 2 iteration 250 (1,677 of the 2,000 planned) | 18.7 s | stops in 3.0 m, no fall | **5 of 6** runs complete | obstacles and braking; but the dash **drifts 5.2 m** out of the lane |
| `h100_it1142` | the same recipe, end of stage 1 (1,427 iterations in total) | 18.0 s | stops in 3.0 m, no fall | 0 of 6 | fast and brakes, weak on obstacles |
| `d2_1500` | the earlier stride network, 1,500 PPO iterations | 18.7 s | stops in 2.4 m, no fall | 3 of 6 | the most predictable base |
| `d2m_1500` | `d2` continued for 1,500 more iterations (3,000 in total) | **17.7 s** | **falls while braking** | 2 of 6 | fastest raw dash; do not use without a stop fix |

Numbers are the repo-like physics, one run per cell; the full tables are in `comparisons/RESULTS.md`. Two policies do well on obstacles and braking: `a100_it1839` and `h100_it1677`. Both come with a warning: **the A100 policy crossed only 1 of 8 in the 12-dash suite test and fell in 7 (see 3.3), and the H100 final checkpoint ends its dash 5.2 m off-centre**, outside the 2.5 m lane. Going from stage 1 to stage 2 on the H100 slice took the course from 0 of 6 to 5 of 6, so the rougher-terrain stage clearly helps obstacles; it also cost speed (18.7 s against 18.0 s).

## 2. What is in this repo

```
README.md                      this file
START_HERE.md                  the original training-bundle instructions
policies/<name>/policy.pt      the five exported networks (TorchScript, 600 in, 16 out) + CARD.md
comparisons/RESULTS.md         dash, brake, course and stairs tables, generated from the raw files
comparisons/DARK_AND_FARM.md   dark's evaluator and the farm scores (farm_base, farm_speed) for all five policies
comparisons/raw/               the per-run result files the tables are built from
comparisons/deploy/            the two deploy contracts the policies are run with
comparisons/build_results.py   rebuilds RESULTS.md from raw/
comparisons/build_dark_and_farm.py   rebuilds DARK_AND_FARM.md from raw/dark_eval and the farm results
sprint/                        training code, environment, evaluator (gauntlet.py) and the test scripts
  dash_brake.py                100 m dash, then a stop command; reports time, drift, stop distance, falls
  dash_run.py                  plain 100 m dash
  everything_course.py         the straight course with hurdles, stairs, ramp, deck, curb and a stop
  obstacle_course.py           the older stairs / ramp course used for the stairs sweep
  pipeline/run_final.py        the long training launcher (3 stages, time budget, judging)
pulsar_loco/                   the robot model (bundled)
farm_suite/                    the evaluation suite copy used for the suite tests
submission/                    the starting network the lineage began from
BUNDLE_MANIFEST.json           a SHA-256 for every file of the original bundle
```

Three third-party documentation or licence files are not in this repo (an asset licence and two suite files), so their `BUNDLE_MANIFEST.json` entries show as missing. The code is unchanged.

## 3. Results

### 3.1 Dash and brake (repo-like physics, stick 6.5)

| Policy | Time to line | Peak speed | Stop distance after the line | Fell | Max tilt | End offset (lane limit 2.5 m) |
|---|---|---|---|---|---|---|
| `a100_it1839` | 17.9 s | 6.07 m/s | 2.8 m | no | 15 deg | -1.0 m |
| `h100_it1677` | 18.7 s | 5.79 m/s | 3.0 m | no | 17 deg | **+5.2 m (outside the lane)** |
| `h100_it1142` | 18.0 s | 6.07 m/s | 3.0 m | no | 16 deg | -2.2 m |
| `d2_1500` | 18.7 s | 5.82 m/s | 2.4 m | no | 19 deg | 1.7 m |
| `d2m_1500` | 17.7 s | 6.13 m/s | does not stop | **yes**, 1.5 s after the line, tilt 70 deg | 70 deg | 4.5 m |

Braking decelerations from about 5.8 to 6.0 m/s are about 6 to 7 m/s^2, close to the pitch-over limit for this body (about 7.5 m/s^2 from `g * l_r / h`).
Plain dash times by stick for `d2` and `h100`, and stops by stick, are in `comparisons/RESULTS.md` sections 2 and 3.

### 3.2 The everything course

A straight 4 m lane with low side rails: flat run-up, three 6 cm hurdles, 10 cm stairs up / landing / down, a 10 degree ramp to a 0.3 m deck and down, a 10 cm curb, a flat run, then a stop command at about 114 m. Run from standing at a constant stick of 2 or 3, with the whole course shifted by 0, 1.3 and 2.6 m to change the stride phase at each obstacle (6 runs per policy).

| Policy | Completed (passed every obstacle and stopped) |
|---|---|
| `a100_it1839` | 5 of 6 (stick 2: 3 of 3; stick 3: 2 of 3) |
| `h100_it1677` | 5 of 6 (stick 2: 3 of 3; stick 3: 2 of 3; the one failure is a fall on the landing) |
| `d2_1500` | 3 of 6 |
| `d2m_1500` | 2 of 6 |
| `h100_it1142` | 0 of 6 |

At stick 4 and above, no policy completes the course (the stairs stop or topple them). The per-run failure points are in `comparisons/RESULTS.md` section 4.

### 3.3 Suite and evaluator tests on the training runs

**The A100 run's own judging** (its checkpoint at stage 1, iteration 1,125; checkpoint `a100_it1839`):

| Check | Result |
|---|---|
| A: 12 full-stick suite dashes (all cross, no fall, torque run at most 0.1 s, drift within 2.5 m) | **failed**: 1 of 8 crossed, 7 falls, 5.90 m/s mean, peak 6.25, torque run 0.18 s, drift 1.86 m |
| B: standalone repo-like dash | passed: 5.59 m/s mean, 6.02 peak, end drift -1.2 m |
| C: repo evaluator at 3 / 4 / 5 / 6.5 | passed, no falls: 2.7 / 5.81 / 5.89 / 6.01 m/s |
| D: suite gate | not run (A failed) |

I did not isolate why 7 of 8 suite dashes fail. In my own single suite dash with the H100 policy the run ended in a **lane exit** rather than a fall, and the suite counts a lane exit as a failed dash; I suspect lane exits, but I have not checked these 8.

**The H100 policy in the suite** (suite v1.2.2, one seed, a partial scenario set; the total score and gate printed on a partial set mean nothing, so they are not quoted):

| Scenario | Iteration 750 | Iteration 1,142 |
|---|---|---|
| Standing dash, 6.5 command | 6.07 m/s mean, **lane exit at 72 m** | 5.93 m/s, **lane exit at 37 m** |
| Turn at speed (0.5, 1.0, 1.5 rad/s) | score 35.7, upright, does not follow the turn | score 35.5, same |
| 60 s composite (accelerate, turn, stop) | n/a | **completes**, score 84.7 |
| Slope 0 / 10 / 20 / 25 deg | score 73.0, no falls | 73.5, no falls |
| Lateral push | score 43.1, tips at 1.5 and 2.0 | 42.9, same |
| Obstacle blocks 0 / 5 / 10 / 15 cm | 55.6, slows on 15 cm | 50.9, 0.9 m/s on 15 cm |
| Stairs 0 / 5 / 8 / 10 cm (0.2 m treads, unscored) | n/a | 8.2; stuck at 0.15 m/s from 5 cm up |

### 3.4 Stairs sweep

50 runs: five networks, five sticks, two run-ups (10 cm risers, 1 m treads, 41 to 43 m flat run-up). Table in `comparisons/RESULTS.md` section 5. The findings:

- **Stick is not speed.** At stick 3 the robots run 2.7 to 2.8 m/s. At any stick of 4 or above they jump to about 5.7 m/s (`d2`), 5.9 to 6.1 m/s (`d2m`) and 5.8 to 6.0 m/s (H100). Sticks 4, 5, 5.5 and 6.5 are the same speed to within 0.3 m/s.
- **A crossing is mostly timing.** Shifting the run-up by 1.4 m (one stride) turns a pass into a fall for the same network. At the high speeds only about 4 of 50 runs cross: `d2` 2, `d2` + heading hold 1, `d2m` 0, H100 it 750 0, H100 it 1,142 1.
- **How it crosses when it does:** it arrives at about 5.7 m/s, slows to 2.2 to 2.6 m/s on average over the five steps (down to about 1.3 m/s), with the front legs folded up and reaching to plant the wheel on each riser, the body staying flat, then it speeds back up on the way down. It is momentum and a stride that happens to line up, not a separate stair gait.
- **Launch failures:** several cells show an approach speed of 0.0. The robot did not start from standing at all, so those failures say nothing about the stairs.
- **At stick 3** (about 2.7 m/s) the two H100 checkpoints cross at both run-ups; `d2` and `d2m` cross at one.
- The `d2` + heading-hold file gives numbers identical to plain `d2` in this tool, so the hold is probably not active in it.

### 3.5 dark's evaluator and the farm scores

Full tables: `comparisons/DARK_AND_FARM.md`. Run on a CPU on the same five policies with the same deploy contract.

**dark's evaluator** (`scripts/eval_policy_dhav1w.py`, flat command sweep and terrain passes):

- **Speed reached** matches the stick finding: commands 4 and above give about 5.6 to 6.1 m/s (d2 5.7, d2m 5.9 to 6.1, H100 it 1,142 5.9 to 6.0, H100 final 5.6 to 5.7, A100-run 5.8 to 6.0); no falls in any forward command.
- **Yaw and sideways commands at a standstill give no response** for any policy: the largest yaw rate reached was 0.01 rad/s for commands up to 2 rad/s, and the largest sideways speed 0.00 for commands up to 1.5 m/s. I measured it directly at speed too: at 5.7 to 6.0 m/s a 0.5 rad/s command gives 0.01 to 0.02 rad/s for the A100-run policy and d2m, and about 0.08 rad/s (16%) at 3 m/s.
- **Terrain:** all five cross the 6 cm bump field at every command. On 8 cm stairs none climbs at commands of 1 or 2 (they stop at the first step, about 1.1 m); only the A100-run policy gets partway at command 3 (4.6 m, 1.4 m climbed). On 12 cm stairs none climbs.

**Farm scores** (latest suite v1.2.2):

| Policy | farm_base score | farm_base falls | farm_speed courses completed (of 5) | farm_speed score |
|---|---|---|---|---|
| `d2_1500` | 60.6 | 13 | 0 (all lane exits) | none |
| `d2m_1500` | 63.3 | 19 | 1 (bumps 5 cm) | none |
| `h100_it1142` | 59.7 | 14 | 2 (flat, grass) | none |
| `h100_it1677` | 59.4 | 17 | 3 (grass, marble, bumps 5 cm) | none |
| `a100_it1839` | **65.1** | **11** | 2 (grass, bumps 5 cm) | none |

- **No policy gets a `farm_speed` score.** The score needs all five courses finished with no fall and no lane exit, and the lane-keeping driver cannot hold the lane because the networks do not respond to its turn commands. The suite gate also fails for every policy.
- The best `farm_base` score is the A100-run policy (65.1, 11 falls). `d2m` scores nearly as high (63.3) but has the most falls (19).
- `turn_at_speed` scores 71 for `d2m` and the A100-run policy against 32 to 38 for the others. That does not come from steering (the yaw response above is about zero); I did not find what raises the score.
- `dash_standing` scores only 3 to 10 for every policy because the dash ends in a lane exit before the line.

## 4. The training recipe (`sprint/pipeline/final_plan.py`, switches in `sprint/constants.py`)

Three-stage PPO, warm-started from `d2m`:

| Piece | Setting |
|---|---|
| Lane-keeping driver in sprint episodes, so the network meets turn commands at 5 to 6.5 m/s | `SPRINT_DRIVER_PROB` 0.6, `DRIVER_WANDER` 1.5, reward `driver_track` 6 |
| Distillation of a low-speed network below 4.02 m/s (teacher labels once per rollout on the CPU; released where PPO finds better actions; faded within each stage) | `DISTILL_COEF` 1.0 / 0.7 / 0.5, teacher `sprint/h100/g3_low.pt` |
| Second teacher: the frozen starting network, copied on settled straight sprints | `DISTILL2_COEF` 1.0 / 0.7 / 0.5 |
| Wheel braking bound of about 5.7 m/s^2 and a pitch penalty while stopping | `WHEEL_BRAKE_LIMIT` 0.2, `brake_pitch` -2 |
| No lane termination in training (with it on, half the sprint episodes ended for drift and learning stalled) | `SPRINT_LANE_HALF_WIDTH` 0 |
| Friction 0.45 to 1.0, lateral pushes, bumps, curbs in later stages, stairs at low commands | stage config |

Architecture: an estimator (convolutional encoder over a 10-frame, 60-feature history, with auxiliary heads and a phase estimate), a rolling-gait actor and a stride actor blended by a speed-dependent weight, a fixed foot-path feed-forward term, run on the frame and its left-right mirror and averaged, and a wheel limiter (torque headroom plus brake bound) built into the export. A separate privileged critic is used in training only.

**Measured training speed:**

| Hardware | Robots | Seconds per iteration |
|---|---|---|
| 80 GB A100 | 8,192 | 8.7 (stage 0), 8.8 (stage 1) |
| 80 GB A100 | 16,384 | about 12.7 (the whole 7 h 8 m run) |
| 20 GB H100 slice | 8,192 | 13 (stage 0), 26 (stage 1), 24 (stage 2) |

So 7,000 iterations at 8,192 robots on a full A100 is about 17 hours.

**What the two training runs did:**

- *H100 slice, 2,000-iteration plan (285 / 1,142 / 573):* sprint falls under 1% throughout, top speed about 5.7 m/s in stages 0 and 1 and 5.5 in stage 2; cut off by the job's time limit part-way through stage 2.
- *A100, 16,384 robots, 5,000-iteration plan with a 7-hour budget:* stage 0 finished (714 iterations at about 11.9 s each), stage 1 reached **1,376** iterations (about 11.8 s each, 272 minutes), then the 7-hour budget stopped it; stage 2 never ran. That is 2,090 iterations in total. The launcher then judged the saved checkpoints (every 125 iterations) and picked stage 1 iteration 1,125 (1,839 in total) as the best; that checkpoint is `a100_it1839`. Late in stage 1 the run got worse, not better: at iteration 1,376 the sprint-fall rate was 9% (0.5% at the end of stage 0) and the top speed had dropped from 5.8 to 5.5 m/s, which is why the judge did not pick a later checkpoint.

## 5. Limitations

**About the policies**
1. **No steering at sprint speed.** The turn response is about zero at every checkpoint tested (iterations 150 and 285 of the real run, 750, 1,142), and the turn-at-speed score is about 35. The robot stays upright and keeps going straight. A symmetric wheel differential, an inside-wheel slowdown and a per-side stride-length term were each tried on the base network and gave only a sideways slide, not yaw.
2. **Drift.** The suite dash ends in a lane exit (72 m, then 37 m for the H100 policy at two checkpoints), and the final H100 checkpoint ends its repo-like dash 5.2 m off-centre. In training, the lateral-drift penalty went from -0.445 to -0.472, the heading-drift penalty from -0.043 to -0.066, the yaw-rate penalty from -0.151 to -0.193, and the largest sideways offset in a batch from 7.0 to 10.3 m. The reward for tracking the driver's turn commands rose from 0.61 to 0.68 but the reward for following the turn rate stayed at 0.70. Lane termination is off in training, so drifting costs only a reward term.
3. **The suite dash test fails** for the A100 policy (1 of 8 crossed, 7 falls, torque run 0.18 s against 0.1 s).
4. **Stairs and hurdles at speed are mostly luck** (about 4 of 50 high-speed stair runs cross). Obstacles are reliable only at about 2 to 3 m/s, and the H100 checkpoint at iteration 1,142 falls on a 6 cm hurdle at 3 m/s.
5. **`d2m` falls while braking** from sprint speed, and drifted 4.5 m sideways.
6. **Strong lateral pushes** (1.5 and above in the suite) tip the H100 policy over; the 15 cm obstacle block slows it to about 1 m/s.
7. **Training got worse late in stage 1 on the A100 run** (sprint falls 9% and top speed 5.5 m/s at iteration 1,376). Finishing the run was not shown to make the policy better; stage 2 was never reached there, and on the H100 slice stage 2 lowered the critic error and took the course from 0 of 6 to 5 of 6, but also lowered the top speed to about 5.5 m/s in training and made the dash 0.8 s slower with a 5.2 m drift.
8. **The critic error is huge** during stages 0 and 1 (value loss 30 to 1,800, against 0.5 to 9 in every earlier run, then about 160 in stage 2). I did not isolate the cause. My leading suspicion is the driver's wander together with lane termination off, so that out-of-tile episodes are bootstrapped from a wrong value; I could not test it because the comparison runs were cancelled.
9. **No `farm_speed` score for any policy** (five surfaces, a lane-keeping driver, any fall or lane exit voids it): the networks do not follow turn commands, so the driver cannot keep the lane; see 3.5. The suite gate fails for all five.

**About the tests**
10. One run per cell; the stride-phase sensitivity is large, so single cells are partly luck.
11. The repo-like physics and the suite physics differ. A clean stop here does not imply a clean stop there (an earlier suite test had `d2` falling after the line in 11 or 12 of 12 runs).
12. The stair, hurdle and ramp geometry is my own design, not an official course.
13. Simulation only.

**About the rules**
14. This bundle takes the single-network route (no gearbox, no heading hold, no memory). An earlier approach used `d2` with a low-speed network and a heading hold; whether that is allowed under the rules was not settled, which is why the training distils the low-speed network into the one network. `sprint/gearbox2.py` and `sprint/headinghold3.py` are kept only as an optional fallback.
15. The recipe contains a fixed foot-path feed-forward term (`StrideFF`). Whether a scripted gait term counts as a "hand-written rule" depends on the rules; I did not check.

## 6. Reproduce

```bash
# train (new machine, Python 3.12, one GPU with about 17 GB free for 8,192 robots)
bash sprint/pipeline/SETUP_RECOVERY.sh
CUDA_VISIBLE_DEVICES=0 .venv_recovery/bin/python -u sprint/pipeline/run_final.py \
    --go --envs 8192 --iterations 7000 --hours 20 --workers 16 --out sprint/pipeline/out/my_run

# tests (CPU; use any policy .pt and a deploy contract from comparisons/deploy/)
cd sprint
python dash_brake.py       --policy ../policies/a100_it1839/policy.pt --deploy ../comparisons/deploy/deploy_stick6.5.yaml --v 6.5 --out dash.json [--video dash.mp4]
python everything_course.py --policy ../policies/a100_it1839/policy.pt --deploy ../comparisons/deploy/deploy_stick6.5.yaml --v 2.0 --shift 0.0 --out course.json [--video course.mp4]
python ../comparisons/build_results.py   # rebuild comparisons/RESULTS.md after adding raw files

# dark's evaluator (CPU), from a checkout of the dark repo
python scripts/eval_policy_dhav1w.py --policy policies/a100_it1839/policy.pt --deploy-cfg comparisons/deploy/deploy_stick6.5.yaml \
    --terrain flat --axes forward lateral yaw --vx 0 1 2 3 4 5 6 6.5 --duration 12 --transient 6 --out out/flat

# farm scores (CPU), from the evaluation suite in farm_suite/environments_latest (set DHAV_ASSETS_DIR to the robot asset folder)
python -m envsuite run --policy policies/a100_it1839/policy.pt --deploy comparisons/deploy/deploy_stick6.5.yaml --farm farm_base --no-video --no-step-logs --plots none --workers 6 --out out/farm_base
python -m envsuite run --policy policies/a100_it1839/policy.pt --deploy comparisons/deploy/deploy_stick6.5.yaml --farm farm_speed --no-video --no-step-logs --plots none --workers 6 --out out/farm_speed
```

`--video` needs `MUJOCO_GL=egl` or `osmesa` and `imageio`. `START_HERE.md` has the full training instructions, and `--hours H` makes the run stop cleanly at a time budget and judge the checkpoints saved so far.

## 7. Provenance

The five `policy.pt` files are the exports saved by the training runs and the earlier lineage; `policies/*/CARD.md` gives each one's checksum. Raw per-run result files are under `comparisons/raw/` so every table can be rebuilt and checked.

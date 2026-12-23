# Review: train_fast (Parth, couder-04) — policy `s-f12-b` (DHAV-Hy round 6)

Reviewer: Claude (Opus), read-only, 29 Nov 2026. No network. No files in the repo changed.

Short names used below:
- `SRC/` = `training/source/experiments/dhav-r6-s-f12/dark/`.
- `RUN/` = `training/run/runs/dhav-r6-s-f12/20261115-222105/`.
- `env.yaml` = `RUN/s-f12-b/params/env.yaml`, the training dump of the deployed track.
- `TS:` = TorchScript code inside `policy/final.pt`. I printed it with `torch.jit.load` and unzipped it.

Tags: **FACT** = seen in code, logs or a run I did. **CLAIM** = only in README or docs. **GUESS** = my inference.

This repo is an earlier generation (round 6, 15 Nov) of the same code base as `part_train`. The code package is called `pulsar_loco` here and `tpkg` there. The CPG has no b_max, wheel_lead, lateral step or bound gait yet (`SRC/pulsar_loco/mjlab/gait/cpg.py` vs part_train `cpg.py`, diff).

---

## 1. Summary

- FACT: `policy/final.pt` (sha1 `b0749591…`) is byte-identical to `RUN/s-f12-b/final/export/final.pt`. It is the export of `RUN/s-f12-b/best.pt`, iteration 1600 (`training/best_s-f12-b.json`: k 1600, S 23.78).
- FACT: one 420→512→256→128→16 ELU MLP. I counted 381,840 parameters. It sits inside a CPG feed-forward wrapper with a heading hold (TS `GaitPolicy`; `SRC/scripts/export_gait.py:30-155`).
- FACT: the gait uses CPG frequency ×1.2 and a rotary gallop above 3 m/s (TS attributes `freq_scale 1.2`, `rotary 1.0`).
- FACT: trained with PPO in mjlab: 16,000 envs, warm start from `r8_1000.pt`. Two seeds ran in parallel. The run stopped at iteration 3127, "no gain since 1600" (`training/progress.jsonl:61`).
- CLAIM / FACT: the README headline (farm_speed 86.08, suite 55.97, gate FAIL, 56 falls, 12.5 s self-collision, `README.md:12-23`) is backed:
  - 86.08 is in `results/farm_speed/job/train.log:165`;
  - the rest is in `results/farm_speed/results.csv:2` (`gate False`, `score 55.966`, `raw_fall_count 56`, `raw_self_collision_s 12.54`, `robust_speed 0.0`).
- The README is honest about the failures: lane exits in both standing dashes, push survival 60 %, stairs.
- Main risks:
  1. Module state is not reset between rollouts. After a sprint, the next rollout starts with v_ref about 8 m/s (my test).
  2. There are no command guards at all.
  3. Systematic sideways drift at speed.
  4. There is no termination penalty and episodes are 10 s.

## 2. Map of the repo

**Build the deployed file:** `SRC/scripts/export_gait.py` (207 lines, read fully).
- It loads the checkpoint with `export_final.build_stock_actor` (`:171-181`).
- It reads every gait parameter from the run's own `params/env.yaml` (`:158-168`). This is better than part_train.
- It writes `deploy.yaml` from the run's `params/deploy.yaml`, dropping the internal `gait` observation (`:184-198`).
- `SRC/scripts/export_final.py` (171 lines): stock actor builder and contract check (skimmed).

**Train (call chain, FACT):**
- `training/source/train_job.py:168` → `python -m xfarm train dhav-r6-s-f12`. `xfarm` is **not in the repo**.
- → `training/source/experiments/dhav-r6-s-f12/run_dhav.py:49` → `SRC/scripts/kaggle_supervisor.py`. This is a trainer plus judge loop, one thread per track.
- → `SRC/scripts/train_hs_dhav1w.sh` (`kaggle_supervisor.py:252`) → `SRC/scripts/mjlab/train.py --task organisers-Mjlab-Velocity-Launch-Dhav1w` (`kaggle_supervisor.py:247`).
- Note: `training/job/card.yaml` names a different task id (`…-HighSpeed-Dhav1w-Phase1`). The supervisor overrides it.
- Task code: `SRC/pulsar_loco/mjlab/tasks/velocity/...`. Read for this review: `gait.py` and `cpg.py` (mostly identical to the part_train files, which I read line by line); env settings come from the `env.yaml` dump.
- `training/experiment/{config.yaml,policy.py}`: an xfarm template.
  - `policy.py:147-154` hooks are no-ops.
  - `config.yaml` values (4096 envs, γ 0.99, 3000 iterations, seed 42) are **not** the run's values: the run used 16,000 envs, 4000 max iterations and seed 1 (`policy/agent.yaml:1-3`, `env.yaml:3`).
  - GUESS: config.yaml is mostly unused. The DARK_* overrides are in `plan.json`.
- `training/experiment/plan.json`: the real knobs (`common` env overrides, tracks, judge weights, cmd 5.0).

**Evaluate:**
- `SRC/scripts/launch_eval.py`, `show_collisions.py` (judge inputs, skimmed).
- `results/farm_speed/test_bundle/envsuite` (the team suite, bundled; not opened in depth).
- `results/farm_speed/*` holds the outputs.

**Doc stubs (empty):** `training/experiment/{architecture,hyperparameters,losses,rewards}.md` are 0 lines. `ARCHITECTURE.md` and `LOSSES_AND_REWARDS.md` are short summaries.

**Checkpoints (FACT):**
- `RUN/best.pt` (track s-f12, iteration 1100).
- `RUN/s-f12-b/best.pt` (iteration 1600, **deployed**).
- `SRC/../warm/rotary/r8_1000.pt` (warm start, iteration 1000).
- Exports `RUN/final/export/final.pt` (s-f12, sha1 `e4d8c5c6…`) and `RUN/s-f12-b/final/export/final.pt` = `policy/final.pt`.

## 3. Deployed inference graph (TS = `export_gait.py:118-155`)

**Input (FACT):** the same 360 layout as part_train: 6 frames × 60, term-major, oldest first. Blocks: cmd 0-17, gyro ×0.25 18-35, gravity 36-53, joint pos 54-149, joint vel ×0.05 150-245, last action 246-341, pose cmd 342-359 (`export_gait.py:26-27,74`; `policy/deploy.yaml`). No normalisation.

**Steps per call (FACT, TS):**
1. Re-initialise the state if the batch size changed (`:119-121`). The phase starts at `phase_bias(0)` and the rest at 0 (`:90-102`).
2. Subtract the stored feed-forward history from the last-action block (`:124-126`).
3. Heading hold, yaw_k 1.0 and yaw_i 0.25, read from `env.yaml:2217-2218`:
   - ψ̇ = −(wy·gy + wz·gz)/max(gy²+gz²,0.25);
   - ON when |wz_cmd|<0.02 and v_ref>0.5; then out = clamp(−ψ−0.25∫ψ, ±0.6);
   - the result rewrites the wz of all 6 frames (`:128-136`).
4. **No clamps on vx, vy or wz.** No forward cap or remap (TS forward has none; compare part_train `export_policy.py:221-245`).
5. Actor input: 360 + 6×10 gait features = 420. MLP 420-512-256-128-16, ELU (`:137-139`).
6. Feed-forward:
   - thigh and calf from IK of the foot path, divided by 0.25;
   - wheels = `[g·0·run + (1−g)(v_ref/0.086 + lead/0.5)]/5`, so a wheel FF exists only during the launch latch (wheel_law 0, `env.yaml:2215`);
   - no hip FF (`:107-116`).
7. Hip clamp: left [−0.2, 0.5], right [−0.5, 0.2] rad, applied in action units /0.125 (`:141-144`).
8. CPG step (`cpg.advance`, TS):
   - v_ref ramps toward clamp(vx,min 0) at 2.5 m/s², or 7.0 m/s² while latched;
   - latch set at v_ref<0.5 and v_cmd>1.5; cleared at v_ref≥3.0, v_ref≥v_cmd−0.05 or v_cmd<0.5;
   - gait amplitude gated to 0 below v_release 2.5 while latched;
   - schedule gallop span fixed at 3.5, so the stride schedule saturates at 6.5 m/s (TS `schedule`: `b = clamp(v−3, 0, 3.5)`);
   - **there is no wheel-speed cap** on v_ref (`:148-152`).
9. Evaluator output mapping: legs default + {0.125, 0.25, 0.25}·a; wheels 5·a, clipped ±45 rad/s (`policy/deploy.yaml`, same as part_train).

**Switches (FACT):**
- launch latch;
- trot to rotary-gallop blend at sigmoid((v−3.03)/0.15);
- heading hold on/off.
No hysteresis besides the ramps.

**State:** θ, r, dr, v_ref, latch, ψ, ψ_i, wz_hist, ff_hist, gait_hist.

**Reset:** only `reset()` or a batch-size change (`:86-88,119-121`).

## 4. Training

- FACT, PPO (rsl_rl). `policy/agent.yaml`: lr 1e-3 adaptive (KL 0.01), γ **0.99**, λ 0.95, entropy 0.01, 24 steps/env, max 4000 iterations, seed 1, init std 1.0. `README.md:138` also lists clip 0.2, value 1.0, 5 epochs × 8 mini-batches.
- FACT: the actor is an MLP 512-256-128 on 420 inputs. The critic is asymmetric (`config.yaml:33`). I did not count its input size for this run.
- FACT: warm start from `r8_1000.pt`, iteration 1000. Only its params folder is shipped (`warm/rotary/params/*`). **How r8 was trained is not in the repo.**
- FACT: environment and simulator:
  - 16,000 envs (`env.yaml:3`); episode **10 s** (`env.yaml:1503`, set by `DARK_L_EP=10.0`, `plan.json:131`, `launch_env_cfg.py:112`);
  - dt 0.005, decimation 4 (`env.yaml:1,1461`);
  - DC-motor actuators: legs kp 40 / kd 1, 40/40/80 N·m; wheels kd 0.5, 14 N·m (`env.yaml:174-216`);
  - leg delay 1-4 physics steps, wheel delay 0 (`env.yaml:175-176,192-193,209-210`).
- FACT, selection:
  - Every 100 iterations the newest checkpoint is exported and judged. Older new ones are skipped (`kaggle_supervisor.py:272`).
  - The judge runs one standalone MuJoCo run, 6 s at cmd 5.0, with "nominal", "10kg_z14" and "go_at_spawn", plus low-command runs at 0.25/1/2.5/4 m/s (`:47-60`; `plan.json:91,98-103`).
  - Score S = predicted 100 m time + penalties (`:121-176`). The lowest S wins (`:291-297`).
  - Stop rules: "fell twice", "no gain for 1500 iterations" (patience), negative reward for 100 iterations, or episode length under 200 (`:179-198,298-302`; `plan.json:93-95`).
- FACT, final training log for s-f12-b: iteration 3127/4000, mean reward 22.09, mean episode length 490.28 of 500 (`RUN/logs/s-f12-b_s_f12_b.tail.log`). The wall time was 21,817 s and peak VRAM 39.7 GB (`training/job/result.json`).
- FACT: the deployed checkpoint std is 1.03-2.18 in action units, with wheels about 2.1-2.2 (my print of `best.pt`).

## 5. Rewards

FACT: the active terms come from `env.yaml:1504-2048`. `scale_rewards_by_dt: true` (`:2253`), so each value is ×0.02 per step.
The formulas are the same functions I read in part_train (`rewards.py`, `gait.py`, `launch.py`, `brake.py`), under the `pulsar_loco` names here. Differences from part_train are marked.

| term | weight | note |
|---|---|---|
| track_lin_vel_x (per-cmd exp) | 1.0 | |
| track_lin_vel_x_lin | **0.3** (part_train 0.5) | |
| track_lin_vel_y_lin | 0.3 | |
| track_lin_vel_y (per-cmd exp) | 1.0 | |
| track_avg_lin_vel_xy | 0.5 | |
| track_ang_vel_z | 1.0 | **body wz** (`track_ang_vel_z_percmd_exp`); part_train uses the heading rate |
| lin_vel_z / ang_vel_xy | −0.5 / −0.02 | |
| flat_orientation / base_height | −1.5 / −2.0 | base height in world z |
| joint_torques | −2e-5 | |
| action_rate / smoothness (legs) | −0.02 / −0.01 | the speed-scaling params of this old code version were not checked |
| wheel_action_rate / smoothness | −0.01 / −0.005 | |
| soft_landing, joint_deviation_hip, joint_pos_penalty, stand_still, no_command_motion | −0.0005, −0.3, −0.03, −0.5, −0.005 | |
| directional_progress / off_direction | 1.0 / −0.5 | |
| ground_reaction_force_moving | −5e-6 | |
| gait_stance_force / swing_force / swing_clearance | 0.8 / −1.6 / 1.2 | |
| wheel_rolling_slip | −0.5 | |
| launch_speed | 4.0 | launch window |
| overspeed | **−0.5** (part_train −1.0) | |
| launch_support / front_load / grip_balance / pitch / slip / jerk | −3 / −1.5 / −1.5 / −1 / −1 / −0.2 | **not gated by the CPG gate** (the gate_by_cpg fix came later) |
| launch_heading | −0.5 | ((Δyaw/0.35)²) clamp 4 (part_train `launch.py:512-515` shows the same function) |
| launch_stand_pose | 2.0 | |
| self_collisions / leg_barrier / leg_track | −1.0 / −0.5 / 1.0 | |
| brake_undershoot / brake_pitch / brake_slip / brake_rear_load / brake_straight | −0.5 / −1.0 / −1.0 / −1.5 / −0.5 | brake functions not in my part_train read; formulas not checked |
| **termination** | **absent** | FACT: no `is_terminated` term in `env.yaml` |

**Terminations (FACT, `env.yaml:2049-2075`):** timeout, trunk contact, bad root state (|ω|>20, |v|>12), tilt >60°, self-strike >50 N.

**Effects (GUESS, from the formulas):**
- There is no termination penalty, and an episode lasts only 10 s (500 steps). A fall therefore costs only the reward that would have followed, at most about 10 s of it.
  - The supervisor itself watches for "the return goes negative … ending the episode early pays more than surviving" (`kaggle_supervisor.py:179-198`).
  - With a mean return of 22.09 per 490 steps, survival is paid only weakly. This fits the 60 % push survival and the 56 falls.
- 10 s episodes are shorter than the 17-18 s dash. The policy never trains the second half of a 100 m run, where the heading and lateral error has grown.
- Same fights as in part_train: speed vs smoothness, gait-schedule stepping vs rolling, launch_speed (up to +6/step in the window) as the dominant dense term.
- The launch terms here are not faded by the gait gate. Part_train's own report calls this "the launch choke" (`part_train/summary.md:14`).

## 6. Domain randomisation and curriculum

FACT (`env.yaml`):

| item | value | line |
|---|---|---|
| friction | 0.3-1.2, startup | 1243-1309 |
| pushes | velocity set ±0.6 xy, ±0.4 z, ±0.52 roll/pitch, ±1.0 yaw, every 2.5-5 s | 1215-1240 |
| trunk mass and CoM | α −0.0735..0.4309, CoM ±0.07 / ±0.07 / −0.03..0.14 m, zero_frac 0.5, every 4-6 s | 1375-1449 |
| encoder bias | ±0.015 rad | 1312-1372 |
| leg delay | 1-4 physics steps; observation delays 0 | 175-210, 434-660 |
| obs noise | gyro uniform ±0.2 (`policy/deploy.yaml:261-263`), others as in part_train | |
| terrain | flat 0.7, random_rough 0.3 (noise 0.5-5 cm) | 97-115 |
| commands | vx −0.5..6.0 in the dump, vy ±0.5, wz ±0.5; 50 % at-cap envs (band 0.1); 50 % heading-controlled | 2077-2116 |
| speed curriculum | `speed_from_gait_tracking`, x_start 6.0 → x_max 8.0 | 2233-2239 |
| brake schedule | prob 0.25, run 2-5 s, decel 2.5 | 2183-2199 |

GUESS: the run's real top command could have risen to 8 m/s through the curriculum. The dump shows only the start value. The judge always commands 5.0.

**Missing for the rules (FACT absent):**
- No Kp/Kd or motor-strength DR, no wheel or observation delay.
- No soft ground, no friction patches.
- No 250 N push: 25 N·s = 1.09 m/s on 22.9 kg (arithmetic). Training pushes are at most 0.6 m/s per axis.
- Only 30 % rough tiles, up to 5 cm, and no stairs, slopes or drops. This matches the falls on stairs, slopes and drops in `README.md:91,101-102`.

## 7. Evaluation evidence

- FACT: the stored results are from the team's `envsuite` farm_speed release 3. The suite is bundled in `results/farm_speed/test_bundle/envsuite`. `README.md:184-193` shows a re-run command; I did not run it (no robot assets).
- FACT, results:
  - `results/farm_speed/results.csv:2`: gate False, score 55.966, falls 56, self-collision 12.54 s, robust speed 0.0, survival 0.896, push survival 0.6, nominal top speed 4.42.
  - `job/train.log:165`: farm_speed score 86.079.
  - `scenarios.csv:134-136`: course_flat 3/3 completed, mean vx 5.85-5.86.
  - `scenarios.csv:146-148`: dash_standing: seed 0 completed with lateral −2.404 m, seeds 1-2 `lane_exit` at −2.51 / −2.50 m.
- FACT: these match the README. The README's own judgement (speed domain 0, self-collision domain 0) is also correct per `results.csv`.
- FACT: the training-time judge is not the official suite. It is one 6 s run per checkpoint (section 4). The best S 23.78 at 1600 was chosen out of 57 judged checkpoints (`saturation_report.json`, rows 57). GUESS: that is a strong winner's-curse risk, since S moves 24→57→24 between neighbouring checkpoints (`README.md:150-158`).
- FACT: `train.log` tail: "orgcheck ok (unscored): vx_max 5.0074/5.0 m/s, vx_err 0.1893, falls 4/35" for s-f12-b. So the team's clone of the organiser battery had 4 falls in 35 rollouts.
- Organiser actuator settings: deploy.yaml has the official values. The suite's actuator law was not checked (not opened).
- Seeds: 3 per scenario, near-identical (course_flat vx 5.854-5.860), so they are not independent conditions (GUESS).

## 8. Rule check

- **Single policy:** yes, one TorchScript file with one network. FACT: there is internal mode logic (launch latch, trot-to-gallop blend, heading-hold on/off) inside one module, the same as in part_train.
- **Gains, model, interface:** unchanged (`policy/deploy.yaml` vs `env.yaml:174-216`).
- **Detecting the evaluation:** nothing found in the module.
- **Reproducibility.** FACT gaps:
  1. `xfarm` is not in the repo (`train_job.py:168`).
  2. How `r8_1000.pt` was trained is not in the repo.
  3. The robot assets are not shipped (`run_dhav.py:37-44` copies them from the server).
  4. Per-step logs are only in a GitHub release (`README.md:180`).
  5. `training/experiment/config.yaml` does not match the run.
  6. Judge-based selection plus checkpoint skipping (`kaggle_supervisor.py:272`) means the chosen iteration depends on wall-clock timing.
  GUESS: `final.pt` can be re-exported from `RUN/s-f12-b/best.pt` with `export_gait.py`. The training itself is not reproducible from this repo alone.
- **Papers and licences:** `ARCHITECTURE.md:11-13` and `train_card.yaml:4` say "none". The same CPG and PMTG lineage as part_train is cited in the code docstrings (`cpg.py` header). There is a robot `LICENSE` under assets (`SRC/pulsar_loco/mjlab/assets/dhav1w/LICENSE`); its content was not opened.

## 9. Bugs and risks

1. **State carries over between rollouts (worse than part_train).** FACT, my test: after 300 calls at vx = 8, the first call of a new rollout without `reset()` had v_ref = 7.95 and gait amplitude r = 1.0.
   - The module has no wheel-lead cap and no command cap. A standing test after a sprint therefore starts with the CPG in full gallop at an 8 m/s reference while the robot stands still.
   - The reference ramps down only at 2.5 m/s², which takes about 3.2 s (`export_gait.py:119-121,148-152`).
   - GUESS: a fall is likely if the hidden battery reuses the module. Part_train's `orgsim.py:150-153` says the organiser battery does reuse it.
2. **No input guards.** FACT: the TS forward has no clamp on vx, vy or wz (`export_gait.py:118-155`). Training covered |vy|, |wz| ≤ 0.5 and vx up to 6 (curriculum up to 8) (`env.yaml:2091-2099`).
   - Scenario: a standing spin command of 2.0 rad/s goes straight to the network.
   - Part_train's docstring says this "made the unguarded policy fall" (`part_train/tactics/handwritten_layer.py:64-65`). That is a CLAIM about a sibling policy; for this one it is a GUESS.
   - A vx above 6.5 m/s also feeds v_ref beyond the schedule's span: the gallop part saturates (`b ≤ 3.5`), but rim_opt and v_leg still grow with v.
3. **Systematic lateral drift at speed.** FACT: all three standing dashes drift to the same side, by −2.40, −2.51 and −2.50 m (`scenarios.csv:146-148`). The payload dash exits the lane in 3/3 runs (`README.md:69`).
   - The heading hold corrects the heading estimate but not lateral position.
   - The yaw reward tracks body wz, not the heading rate (`env.yaml` track_ang_vel_z func, `track_ang_vel_z_percmd_exp`).
   - GUESS: the rotary gallop phase pattern is left-right asymmetric (FL 0, FR 0.1, RL 0.6, RR 0.5, TS `phase_bias` with rotary 1). This plausibly gives a steady side force or yaw moment. A 10 s training episode never sees the far end of a 17 s run.
4. **No termination penalty** (section 5). FACT: absent. GUESS: this causes the weak push, slope and stair survival.
5. **Self-collision 12.5 s** in `cmd_sweep_flat` (`README.md:115`; `results.csv`). FACT: `self_collisions` has weight only −1.0, ×dt.
6. **Launch penalties not gated by the gait** (section 5). FACT: these are the plain launch-window terms. GUESS: they fight the gait opening, which part_train fixed later.
7. **Judge-based selection on one run** (section 7).
8. **Heading hold integrates noisy and biased gyro data** (`export_gait.py:128-136`). This is the same gyro-bias scenario as in part_train (about 9 m lateral over 18 s at 0.01 rad/s bias). Here the hold was also on in training, so there is no train/deploy mismatch, but there was no gyro-bias DR either.
9. **Numerics:** the heading-rate clamp, the IK clamp, and no NaN guard in the module (same as part_train). Latency, FACT (my run): 0.99 ms per call on this workstation, one thread. Not measured on a Pi.

## 10. Sim-to-real

- Present (FACT): observation noise, encoder bias, leg delay, DC-motor law, friction 0.3-1.2, trunk mass/CoM DR, velocity pushes, 30 % rough tiles up to 5 cm, a gravity-based heading hold.
- Missing for the 100 m grass dash: everything listed for part_train (soft ground, slip-aware launch, wheel and observation delays, motor strength, gyro bias, a 250 N push, a reset on start), plus:
  - (a) the episode is shorter than the dash;
  - (b) no lateral-position feedback;
  - (c) the same-side drift already fails the ±2.5 m lane in sim.

## 11. What S4 can reuse and what to avoid

**Reuse**
- `export_gait.py`'s rule of reading all wrapper parameters from the run's `env.yaml` (`:158-168,193`). This prevents train/deploy mismatch of hand-written parts. Its comment at `:165-167` ("never add a wheel feed-forward to a policy that was not trained with it") is the right discipline.
- The supervisor pattern (`kaggle_supervisor.py`):
  - judge every N iterations in standalone MuJoCo;
  - a fixed, written score formula (`:13-21,121-176`);
  - collapse detection (`:179-198`);
  - per-checkpoint CSV (`:216-239`).
  Reuse it with more episodes and seeds per judgement.
- The low-command tracking penalty and the lane projection to 100 m in the judge (`:152-162`). These are good cheap proxies for the official metrics.
- DR settings and the actuator config (same as part_train).

**Avoid**
- A module without input guards. A module whose reset relies only on `reset()` or a batch change.
- Episodes shorter than the task (10 s for a 17 s dash).
- No termination cost.
- Selecting on a single 6 s judge run.
- Asymmetric gait patterns without a lateral-position term in the reward or a lateral estimate.
- Docs that do not match the run (`config.yaml`, empty md files).

## 12. Coverage

- **Read fully, line by line:** `README.md`, `training/{ARCHITECTURE.md,LOSSES_AND_REWARDS.md,train_card.yaml,best_s-f12-b.json,saturation_report.json}`, `training/experiment/{config.yaml,plan.json,policy.py}`, `training/source/experiments/dhav-r6-s-f12/run_dhav.py`, `training/source/train_job.py`, `training/job/{run.sh,job.sbatch,card.yaml,result.json}`, `SRC/scripts/train_hs_dhav1w.sh`, `SRC/scripts/export_gait.py`, `SRC/scripts/kaggle_supervisor.py:1-60,121-336`.
  - The TorchScript of `policy/final.pt`: `GaitPolicy` and the `cpg` functions `schedule`, `advance`, `phase_bias`.
  - `env.yaml`: rewards list (names and weights), terminations, commands, curriculum and events, plus the actuator, terrain and noise fields (grep).
- **Skimmed:** `SRC/pulsar_loco/mjlab/gait/cpg.py` (diff against part_train's copy, which I read in full), `SRC/pulsar_loco/mjlab/tasks/velocity/mdp/gait.py` (grep for reset, yaw hold, advance and clipping lines; it is structurally the same as the part_train file I read), `launch_env_cfg.py` (grep), `training/progress.jsonl` (stop lines), the training tail log, `results/farm_speed/{results.csv,scenarios.csv,results.json scores}`, `results/farm_speed/job/train.log` (score line).
- **Not opened:**
  - reward function bodies in this repo's `rewards.py`, `go2_parity_rewards.py`, `launch.py`, `brake.py`; formulas are taken from the part_train copies where they exist, and brake_undershoot, brake_slip, brake_rear_load and brake_straight are not checked;
  - `SRC/scripts/{sim2sim_mujoco_dhav1w.py,_analytics.py,auto_live_lab.py,live_controller*.py,generate_baseline_report.py,launch_eval.py,show_*}`, `SRC/scripts/mjlab/*`;
  - `commands.py`, `observations.py`, `domain_randomization.py`, the other env cfgs, `rl/*`, `deploy/mjlab_writer.py`, `SRC/../tests/test_brake_ref.py`;
  - `results/farm_speed/test_bundle/envsuite`, all plots, `results/earlier_attempts`, the s-f12 sibling track's results, the GPU usage CSVs.

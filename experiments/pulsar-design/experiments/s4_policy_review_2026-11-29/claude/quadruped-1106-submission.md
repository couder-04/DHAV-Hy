# Review: quadruped-1106-submission (Sai, saitejo), the 12 Nov submission

Reviewer: Claude (Opus), read-only, no network. Paths are relative to the repo root. `TC/` = `training_code/`.
Labels: **FACT** = seen in code, config or by loading `final.pt`. **CLAIM** = only in README / notes. **GUESS** = my inference.

This repo shares most of its code with `saipipeline1`. I checked the differences file by file with `diff`. Where the
code is the same, the details are in `saipipeline1.md`. Here I give the 1106 line numbers and what is different.

---

## 1. Summary

- Deployed file: `final.pt`. Its sha256 is `50c92293…813c` and matches `README.md:3` (FACT, computed). It is one stateless TorchScript, 600 in and 16 out, with 364,046 parameters (FACT, loaded).
- Structure: the same as saipipeline1. A history Conv1d estimator, two MLP actors blended by `alpha`, the hand-written `StrideFF` gait and wheel law, mirror averaging, and a hand-written wheel limiter (FACT, `TC/sprint/model.py:282-346`). The README line "no hand-written logic at run time" (`README.md:5`) is therefore false (FACT).
- New against saipipeline1: wheel yaw gain `k_yaw = 8` (was 2), and limiter `rho = 0.85` (was 0.95) (FACT, loaded attributes). Training "v2" resumes job 1103 with turn rewards, dashes over stairs / bumps / field clutter, and DR switched back on: payload up to 4 or 8 kg, pushes 50-220 N, 0-2 step delay (FACT, `TC/sprint/pipeline/final_plan.py:33-68`).
- Deploy settings: full stick is `vx_max 3.4` and wheel damping is **0.6**, not the trained 0.5 (FACT, `deploy.yaml:160-176,339`). The cap 3.4 limits the stride blend to α ≤ 0.78 (FACT, worked from `alpha()` with `v_on 2.7`, `v_full 3.6`). Changing damping is a gain change, which the rules forbid (see 8).
- Headline claims: 5.1 m/s dash, 8 of 8 obstacle runs clear, farm_speed 29.4 s, 58 starter runs without a fall (CLAIM, `README.md:21-33`). **No result file, log or report backs any of them.** The repo has no `report.txt`, no metrics and no raw results (FACT, `find`: the only JSON files are configs and suite manifests).
- `final.pt` is stage-0 iteration 1250 of a 2000-iteration stage (CLAIM, `README.md:7`). Rebuilding it needs job 1103's training checkpoint, which lives on a server and is not in the repo (FACT, `TC/run_job.sh:19-26`).

## 2. Map of the repo

- **Deployed:** `final.pt`, `deploy.yaml`. Alternatives: `alternatives/deploy_fastest_cap6.5_wheelkd0.6.yaml` (`vx_max 6.5`) and `deploy_gatepass_cap3.1_wheelkd0.35.yaml` (`vx_max 3.1`, wheel kd 0.35) (FACT, by `diff`).
- **Export path, FACT:** `TC/sprint/train.py` → `model.py` `export_policy` (`DeployPolicy` at `model.py:282`) at every save. `TC/sprint/pipeline/run_final.py:196` calls `finalize.py --raw` (no wrapper), and `finalize.py:154-159` picks the best candidate and copies it to `final/final.pt`.
- **Train, FACT:** `TC/run_job.sh` → `run_final.py` (`STAGES` env at `:136-144`) → `train.py`, `env.py`, `ppo.py`, `model.py`, `gait.py`, `terrain.py`, `mjx_model.py`. Configs: `constants.py` ← `h100/cfg_h100.json` ← `pipeline/recovery_plan.py` ← `pipeline/final_plan.py` (v2 block `:33-68`).
- **Warm start, FACT:** the newest `model_*.pt` of job 1103 on the server (`run_job.sh:20-26`). Fallback: `make_warm.py` builds one from `pipeline/resume_assets/policy_1103_stage1_2125.pt` (actor + estimator) and the critic from `recovery_assets/d2m_model_1500.pt` (`run_job.sh:28-33`, `make_warm.py`). Which path job 1106 used is not recorded in the repo.
- **Evaluate:** `TC/sprint/gauntlet.py`, `steer_test.py`, `finalize.py` (judge A-E), the suite copies `TC/sprint/h100/envsuite_pkg` and `TC/farm_suite/environments_latest`.
- **Dead / old:** `pipeline.py` steps that call the missing `clocktop.py` (`pipeline.py:32`); `gearbox2.py`, `headinghold3.py`; `scripts/export_final.py` (organisers' stock-MLP exporter).
- **Checkpoints:** `final.pt` (deployed). `resume_assets/policy_1103_stage1_2125.pt` (1103 policy: `rho 0.85`, `brake_rho 0.2`, no `k_yaw`, FACT loaded). `recovery_assets/d2m_model_1500.pt`. `submission/final_weights.pt` (anchor parent). `h100/g3_low.pt` (teacher, a two-network switch).

## 3. Deployed inference graph (FACT, printed TorchScript of `final.pt`)

The input layout, estimator, actor sizes, blend, IK gait, mirror and limiter are the same as saipipeline1, section 3. Line numbers here are in `TC/sprint/model.py`:

1. Input `(B,600)` term-major, oldest first, regrouped into 10 frames of 60 (`:324-329`). The order is cmd, gyro×0.25, gravity, q − q0 (wheels 0), dq×0.05, last action, pose (0). This matches `deploy.yaml:246-315` (term_major_oldest_first, history 10, backfill).
2. Estimator → `v_hat` (3), `z` (16, unit norm), phase (2, unit norm) (`:67-70`, `:303-306`).
3. `alpha = clip((min(cmd_vx, v_rim+0.6) − 2.7)/0.9, 0, 1)`, where `v_rim` is the mean positive wheel speed × 0.086 (`:309-310`, `:112-114`). **With `vx_max 3.4`, α ≤ 0.778**, so the stride never reaches full amplitude at full stick.
4. Actors: `actor` 81→512→256→128→16 (208,272 params), `actor_stride` 81→256→128→16 (55,952) (FACT, loaded).
5. `StrideFF` (`:146-194`), with the same gait constants as the saipipeline1 policies (`S .2024`, `f 4.857`, `D .2249`, `h .230`, `wheel_margin 33.1`, …, FACT). The wheel law is `om = clip((max(v,3)+0.3−u)/0.086 + 33.1, 0, 45)` (`:187`). `speed_cap 0`, so the branch at `:180-185` is unused. Yaw term `8·(gyro_z − cmd_wz)` (`:188`), left = om + yaw, right = om − yaw.
6. Mirror average (`:330-332`).
7. Wheel limiter (`:333-346`): upper `min(w + 0.85·max(14(1−w/45),0.5)/0.5, 45)/5`, brake floor `w − 0.2·clip(14(1+w/45),0,14)/0.5`. The constant 0.5 is the trained wheel kd.
8. No state, no reset logic. One call took about 2.4 ms on one laptop core (FACT, measured on `final.pt`). No Pi timing exists.

## 4. Training (job 1106 = "v2b", CLAIM `TC/V2_NOTES.md:99-103`, `README.md:52-62`)

- Command: `ITERS=7000 BUDGET_H=14 ENVS=8192 STAGES=1:2000,2:5000 bash run_job.sh` (CLAIM, `README.md:61`). The run's stage folder 0 uses config index 1 and folder 1 uses index 2 (FACT, `run_final.py:136-161`). `final.pt` = folder stage 0, iteration 1250, so it ran under the **config-index-1** settings below.
- Algorithm: the same PPO + mirror loss + anchor + two distillation teachers + estimator as saipipeline1 (FACT, `TC/sprint/ppo.py`). New: a critic warm-up. For the first `CRITIC_WARMUP_ITERS` updates (40, or 120 on the fallback path) the actor loss is multiplied by 0 (`ppo.py:134-135,200`, `run_job.sh:27-32`, `run_final.py:151`). The anchor and the low-speed teacher are copied only on straight commands (`ppo.py:177-186`).
- Hyperparameters: LR `1e-5`, range `[5e-6, 4e-5]` (`recovery_plan.py:28`, `final_plan.py:50`). `CLOSED_FRAC 0.75` (`recovery_plan.py:29`, index 1). `DISTILL_COEF 0.3`, `DISTILL2_COEF 0.5` (`final_plan.py:49`). Seed 11 (`run_job.sh:17`). Everything else as in saipipeline1, section 4.
- Teacher 2 is the warm-start network itself, i.e. job 1103 (`train.py:154-157`). The notes say 1103 never turned (CLAIM).
- Simulator and actuator: unchanged (MJX, pyramidal cone, sphere wheels, wheel-only contact, DC-motor clip). Delay is now 0 steps (p 0.7) or 1 step (p 0.3) (`final_plan.py:58`, used at `env.py:474`).

## 5. Rewards (effective for config index 1; formulas at `TC/sprint/env.py`, all × 0.02)

Weights are merged in order: `constants.py` → `cfg_h100.json` → `recovery_plan.py:34-35` → `final_plan.py:16` → `final_plan.py:61-67`. The last writer wins.

| Term | Formula line | Weight | Note |
|---|---|---|---|
| track_vx | 555 | 2.5 | ACS reference |
| speed | 557 | 10 | `clip(vx,0,cmd)/4`, dashes |
| track_vy | 558 | **2** | v2 |
| track_wz | 564 | **4** | σ 0.35 when turning (`TRACK_WZ_STD`, `final_plan.py:40`) |
| yaw_rate_zero | 565 | **−4** | was −10 in the 1106 recovery plan |
| heading_drift | 574 | **−6** | straight only |
| lateral_drift | 577 | **−2.5** | straight only |
| driver_track | 591 | **+8** | driver episodes (75 %) |
| brake_pitch | 590 | −4 | `final_plan.py:16` |
| stop_motion | 587 | −0.5 | |
| transition_smooth | 597 | **−0.02** | `4α(1−α)(Σ(a−a₋₁)² + ωy²)` |
| abad_mirror | 632 | −2 | now only when straight |
| sat_run | 633 | **−0.1** | |
| torque_sat | 631 | −2 | `constants.py` default |
| cross_leg_clearance | 626 | **−10** | wheel centres only |
| others | — | as saipipeline1 table | lin_vel_z −2, orientation −5, base_height +.5, stand_still −1, joint_limits −10, action_rate −.01, action_smooth −.005, wheel_target_diff −2, stance_slip −.05, touchdown −.5, stride_gear +.5, contact_sched +1, leg_torques −2e-5, energy −1e-4, ang_vel_xy −.05 |
| termination | 640-648 | −4 once | knee check off (`recovery_plan.py:25`) |

**Fights / scale (GUESS from the formulas):** `speed` (up to 15 per step at 6 m/s) still dominates. `track_wz` 4 and `driver_track` 8 pay for the same yaw-rate match twice in driver episodes. `yaw_rate_zero` −4 still acts whenever |cmd_wz| < 0.05, which is most of each driver episode. The −4 termination is about 8 steps of dash reward. **Gaming:** as in saipipeline1, the speed term pays any speed up to 6.2, so stick ≠ speed.

## 6. Domain randomisation and curriculum (config index 1, the one `final.pt` trained under)

| Parameter | Range | Source |
|---|---|---|
| Friction | U(0.45, 1.0) × patch (0-0.5) | `final_plan.py:9`, `env.py` |
| Rolling resistance | 0 with p 0.8, else U(.07, .14) | `final_plan.py:10` |
| Solref | U(0.012, 0.03) | `final_plan.py:55` |
| Payload | U(0, 4) kg; non-nominal in 70 % of resets | `final_plan.py:53,56` |
| COM | ±0.03 m xy, 0-0.14 m z | `final_plan.py:56`, `constants.py` |
| Motor / gains / supply | U(.90, 1.03) / U(.90, 1.10) / U(.93, 1.0) | `final_plan.py:54-55` |
| Push | y ±U(50, 150) N, x ±60 N, 0.1 s every 5-10 s | `final_plan.py:57` |
| Delay | 0 steps (0.7), 1 step (0.3) | `final_plan.py:58` |
| Noise | gyro .08, grav .03, q .008, dq .2 | `final_plan.py:59-60` |
| Dash tiles | flat .40, curbs .15 (to level 6 = 8.7 cm), stairs .15 (3-7 cm, cmd ≤ 5.0), bumps .10, field clutter .15 (rocks, angled kerbs, slabs, boards to level 5) | `final_plan.py:44-48`, `env.py:368-380`, `terrain.py:105-147` |
| Commands | dashes 6.2 or U(4.7, 6.2); yaw ±0.5 in 35 %; driver 75 %, wander 2 m; others ≤ 3.0, wz ±1.2 | `final_plan.py:41-43`, `env.py:240-242` |

**Not covered for the rules (FACT on the ranges):** payload ≥ 10 kg (max 4 here, 8 in config index 2). COM ±7 cm (±3 cm here). A 250 N push (max 150 N here, 220 in index 2). Soft or sinking ground. Delays above 1 step at this checkpoint.

## 7. Evaluation evidence

- **FACT:** the repo has no evaluation outputs. Every number in `README.md:21-33` and `V2_NOTES.md:73-97` is a CLAIM. The README says "one run each" (`README.md:19`).
- The README results use **wheel kd 0.6**, and a second table uses the trained 0.5 with a 3.5 cap (`README.md:19-33`). `gauntlet.py` and the suite read damping from the deploy yaml (FACT, `TC/sprint/gauntlet.py:117`). So the 0.6 results are not at the official actuator settings.
- The judge itself is in the code: 12 suite dashes, the repo-like dash, the repo evaluator at 3/4/5/6.5, the suite gate, and a steer test (`finalize.py:97-119`). Its output (`report.txt`) is not included. The README admits the torque-time rule fails (CLAIM, `README.md:41`).

## 8. Rule check

- **Single policy:** yes, one stateless network. Inside it are the continuous α blend of two actors, the scripted gait, and the limiter (FACT). It is not a discrete switch. Whether hand-written gait code is allowed is not settled in the repo.
- **Gains changed: yes, FACT.** `deploy.yaml:160-176` sets wheel damping to 0.6 (trained and official 0.5, `TC/sprint/constants.py:81`). The README calls it a deliberate change (`README.md:14`). The rules forbid changing controller gains. If the organisers apply their own damping (GUESS), the policy runs at 0.5, which matches training but not the README numbers. The limiter's `/0.5` (`model.py:336,339`) then fits again. At 0.6 it allows 1.02× the available torque instead of 0.85×.
- **Evaluation detection:** none found in the policy. Training copies the team suite's lane driver (`env.py:694-704`). That is suite-fitting, not organiser detection (GUESS).
- **Reproducibility: not possible from this repo alone (FACT).** It needs job 1103's `model_*.pt` (`run_job.sh:21`). Otherwise it falls back to `make_warm.py`, which gives a different critic and a longer warm-up, and the repo does not say which path ran. Also missing: job 1103's own config and code version, any logs, the robot asset dir (`DHAV_ASSETS_DIR`, `run_job.sh:10`), and the gait-search code behind the GAIT constants. Versions are pinned in `README.md:60`.
- **Licences / sources:** `TC/LICENSE`, `TC/farm_suite/environments_latest/LICENSE`. No declared paper or codebase list. Organiser naming (`pulsar_loco`, `PULSAR_OUT`) appears in paths (`run_job.sh:8,16`).

## 9. Bugs and risks (files that build or train `final.pt`)

1. **Deploy gain change breaks the trained wheel loop.** `deploy.yaml:164` sets kd 0.6 against `model.py:336,339` (limiter hard-coded to kd 0.5) and training kd 0.5 × U(0.9, 1.1). Scenario: at kd 0.6 the brake floor gives 1.2× the trained braking torque, and the upper limit stops protecting torque headroom. Neither was trained. Separately, it is a rule breach.
2. **Full stick 3.4 is outside the trained command set.** Dashes are trained at 6.2 or U(4.7, 6.2), and other episodes at ≤ 3.0 (`env.py:240-242`, `constants.py:176`). A steady 3.4 is seen only during ramps. α is capped at 0.78 at deploy (section 3). Scenario: the README says it "drifts with the stick held straight" (CLAIM, `README.md:37`). The policy at α 0.78 runs a gait mix that training rarely held steady (GUESS).
3. **Knee contact is still invisible in training.** `recovery_plan.py:25` (`MIN_KNEE_Z −1`) and wheel-only collision (`mjx_model.py`). Scenario: a hard stop from 4.6 m/s. The README reports knees brushing the ground (CLAIM, `README.md:40`), which is a leg-hit fail.
4. **Shared grad clip with a large value loss** (`ppo.py:200-203`): the same as saipipeline1, bug 2. The warm-up only delays it.
5. **Yaw law gain 8 on a noisy gyro.** `model.py:188`. Deploy gyro noise is ±0.2 rad/s (`deploy.yaml:260-263`), so up to ±1.6 rad/s of random left/right wheel target difference at full α. Training noise was ±0.08 (±0.64). The mirror average does not remove it, because the noise is in the input (GUESS on effect).
6. **Mirror averaging at deploy only** (`model.py:330-332`), while training uses the un-averaged action. Same as saipipeline1, bug 4.
7. **The judge picks `final.pt` from mid-stage** (stage 0, iteration 1250 of 2000, CLAIM). The ranking key (`finalize.py:155-156`) puts suite dashes crossed before speed. The suite is the team's own, so this selects for that suite.
8. **Stale `xpos` on the first step after reset** (`env.py` reset, the same code as saipipeline1, bug 5). Low impact.
9. **Pi latency** not measured. 2.4 ms on a laptop core (FACT). Many small ops (GUESS: a Pi core will be several times slower).

## 10. Sim-to-real

**Present:** moderate DR (above), 0-1 step delay, sensor noise below deploy level, the DC-motor clip, outdoor-clutter tiles (rocks, angled kerbs, slabs, boards; `terrain.py:105-147`), stairs and bumps at dash speed, a turn-command curriculum and a driver.

**Missing for a 100 m standing-start dash on grass:** soft or sinking ground and grass drag (none; the env docstring mentions "grass drag" at `env.py:12`, but I found no such force in the step code), the cylinder wheel shape, leg collision, the evaluator's elliptic cone, payload ≥ 10 kg, a 250 N push, IMU bias, battery sag at speed (no-load speed is not scaled), and any hardware test. The heading is unobservable, so it depends on the driver.

## 11. What S4 can reuse, and what to avoid

**Reuse:**
- **Critic warm-up after a reward change** (`ppo.py:134-150,199-200`): cheap and correct.
- **Stage-wise DR ramp** written as one table per stage (`final_plan.py:53-60`). Use it as a template, but at the rule levels.
- **Outdoor clutter tile generator** (`terrain.py:105-147`): obstacles that are not full width and are angled, so one side hits first.
- **Gating teacher / anchor losses to straight commands** (`ppo.py:177-186`), so turn skill is not copied away.
- **Judge ranking that puts safety counts first** (`finalize.py:155-156`). S4 should rank on falls and leg hits first.

**Avoid:**
- Tuning deploy gains after training (`deploy.yaml` kd 0.6). This breaks a rule and the trained loop.
- Deploying at a command that training never held (3.4). S3 caps must stay inside the trained command set, or S4 must train across it.
- Hard-coded actuator constants inside the export (`model.py:335-339`).
- Disabled knee termination and wheel-only contact.
- Claims without stored results. S4 must store a report and raw files with each checkpoint.

## 12. Coverage

- **Read fully, line by line (for this repo, mostly as diffs against saipipeline1, which I read in full):** `README.md`, `TC/V2_NOTES.md`, `TC/START_HERE.md` (diff), `TC/run_job.sh`, `TC/sprint/pipeline/final_plan.py`, `make_warm.py`, `finalize.py`, and the diffs of `constants.py`, `model.py`, `ppo.py`, `env.py`, `terrain.py`, `recovery_plan.py`, `run_final.py`, `preflight_recovery.py`. `deploy.yaml` in full, and both alternatives by diff.
- **Read in part:** `TC/sprint/gauntlet.py` (the saipipeline1 copy, lines 1-300), `pipeline.py`.
- **Loaded with torch (read-only):** `final.pt` (code, attributes, parameters, timing), `resume_assets/policy_1103_stage1_2125.pt` (attributes).
- **Not opened:** `TC/scripts/*` except `export_final.py` (header only), both `envsuite` copies, `TC/farm_suite`, `selftest.py`, `test_*.py`, `steer_test.py`, `repo_eval.py`, `gearbox2.py`, `headinghold3.py`, `SETUP_RECOVERY.sh`, `BUNDLE_MANIFEST.json`, `submission/final_weights.pt`, `g3_low.pt` (inspected only in saipipeline1).

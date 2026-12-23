# Review: saipipeline1 (Sai, saitejo)

Reviewer: Claude (Opus), read-only, no network. Paths are relative to the repo root.
Labels: **FACT** = seen in code, config, raw result files or by loading the TorchScript. **CLAIM** = only in README / docs / cards.
**GUESS** = my inference, not checked by running anything.

Read-only Python was used only to load the `.pt` files (`torch.jit.load`), print their code and attributes, count
parameters, and time one call on this laptop CPU. Nothing was trained or simulated.

---

## 1. Summary

- The repo is a training bundle plus five exported policies for a 100 m dash: `policies/{a100_it1839,h100_it1677,h100_it1142,d2_1500,d2m_1500}/policy.pt` (FACT, `policies/SHA256SUMS`). There is no single `final.pt`. The README calls `a100_it1839` the "best all-round" one (CLAIM, `README.md:12`).
- Each policy is one stateless TorchScript (600 in, 16 out). It holds a learned history encoder, two MLP actors blended by a speed-based weight `alpha`, a hand-written stride feed-forward term (`StrideFF`, inverse kinematics plus a balance loop plus a wheel law), mirror averaging, and a hand-written wheel torque limiter (FACT, `sprint/model.py:78-336`).
- Training is PPO in MJX, warm-started from `d2m`, with a parent anchor, distillation from a low-speed teacher, a second teacher (the warm-start network), and a mirror loss (FACT, `sprint/ppo.py:133-238`, `sprint/pipeline/run_final.py:171-194`).
- The README states "no hand-written rules at deploy" (CLAIM, `README.md:5`). The export contradicts this: `StrideFF` and the wheel limiter are fixed code inside the graph (FACT, `sprint/model.py:302`, `:323-336`). The README admits it later (`README.md:149`, `:187`).
- The README says training used "lateral pushes" and a "payload" range (CLAIM, `README.md:147`, `START_HERE.md:33`). The active config sets lateral push to 0-1 N (FACT, `sprint/pipeline/final_plan.py:15`), payload to 0 kg (FACT, `sprint/pipeline/recovery_plan.py:20`) and command delay to 0 steps (FACT, `sprint/h100/cfg_h100.json` `LAG_PROBS [1,0,0,0]`, not overridden). So these claims are not backed.
- The dash and brake numbers in `README.md:52-56` match the raw files (FACT, e.g. `comparisons/raw/a100_check/dash.json`: `t_line 17.9`, `stop_distance_m 2.84`, `y_end -1.04`). Every cell is one run with no noise and no delay (FACT, `sprint/gauntlet.py:196-223`). The README states no policy passes every rule (CLAIM, `README.md:6`). Yaw and lateral response is about zero (CLAIM, `README.md:118`; raw files are in `comparisons/raw/dark_eval/`).

## 2. Map of the repo

**Build the deployed `.pt` (export path), FACT:**
- `sprint/model.py:349-354` `export_policy` wraps `ActorCritic` in `DeployPolicy` and runs `torch.jit.script`. `sprint/train.py:281-284` calls it at every save.
- `sprint/pipeline/finalize.py:157-160` copies the chosen candidate to `final/final.pt`. `run_final.py:220` passes `--raw`, so the gearbox / heading-hold wrapper in `finalize.py:35-47` is skipped. That wrapper calls `gearbox.py`, which does not exist in the repo (FACT, file list). So the wrapper path is dead.
- `scripts/export_final.py` is the organisers' stock-MLP exporter (FACT, `scripts/export_final.py:1-30`). It is not used for these policies.

**Train, FACT:** `sprint/pipeline/run_final.py` (launcher, 3 stages) -> `sprint/train.py` -> `sprint/env.py` (MJX env, reward, DR), `sprint/ppo.py`, `sprint/model.py`, `sprint/gait.py`, `sprint/terrain.py`, `sprint/mjx_model.py`, `sprint/command_curriculum.py`, `sprint/return_targets.py`. The config chain is `sprint/constants.py` defaults <- `sprint/h100/cfg_h100.json` <- `sprint/pipeline/recovery_plan.py` <- `sprint/pipeline/final_plan.py` (FACT, `recovery_plan.py:9`, `final_plan.py:7`).

**Evaluate, FACT:** `sprint/gauntlet.py` ("repo-like" CPU MuJoCo), `sprint/dash_brake.py`, `sprint/everything_course.py`, `sprint/obstacle_course.py`, `sprint/steer_test.py`, `sprint/pipeline/finalize.py` + `pipeline.py` + `repo_eval.py` (judge), the suite copies `sprint/h100/envsuite_pkg` and `farm_suite/environments_latest`, and `comparisons/build_*.py`.

**Dead / old, FACT:** `sprint/pipeline/pipeline.py` steps `calibrate/gcal/finish/cfg` call `clocktop.py`, `gait_d2_snapA.json` and `seed_gaits/`. None of these is in the repo (`pipeline.py:19,32,73`). `sprint/gearbox2.py` and `sprint/headinghold3.py` are the "fallback" (CLAIM, `README.md:186`). `sprint/selftest.py`, `test_recovery.py` and `test_timeout_state.py` are tests. `scripts/sim2sim_mujoco_dhav1w.py` is the organiser-style evaluator copy.

**Checkpoints, FACT (sha256 checked for `a100_it1839`, it matches `CARD.md`):**

| File | Role |
|---|---|
| `policies/a100_it1839/policy.pt` | README's best all-round policy. Stage 1 iteration 1125 of the A100 run (CLAIM, card). `rho 0.95`, `brake_rho 0.2` (FACT, loaded). |
| `policies/h100_it1677/policy.pt`, `h100_it1142/policy.pt` | H100 run (CLAIM). `rho 0.95`, `brake_rho 0.2` (FACT). |
| `policies/d2_1500`, `d2m_1500` | Older lineage. No `brake_rho` attribute, so no brake limiter (FACT, loaded). |
| `sprint/pipeline/recovery_assets/d2m_model_1500.pt` | Training checkpoint used as the warm start (`run_final.py:80`). |
| `submission/final_weights.pt` | Parent checkpoint used by the anchor loss (`run_final.py:188`). |
| `sprint/h100/g3_low.pt` | Distillation teacher. It is itself a two-network switch at `obs[27] > shift` (FACT, printed code), 1,371,486 parameters. |

## 3. Deployed inference graph (all five share the structure; FACT from `sprint/model.py` and printed TorchScript)

1. **Input** `(B, 600)`, term-major, oldest first (`model.py:314-319`). Blocks: cmd `0:30`, gyro×0.25 `30:60`, projected gravity `60:90`, joint pos − default (wheels zeroed) `90:250`, joint vel×0.05 `250:410`, last action `410:570`, pose command (zeros) `570:600`. History is 10 frames. There is no normalisation layer. Scales come from the obs side (`env.py:285-304`, `constants.py:101-102`). It is regrouped to `(B, 10, 60)` frames.
2. **Estimator** (`model.py:40-75`): Conv1d(60→64,k3)-ELU-Conv1d(64→32,k3)-ELU-Flatten-Linear(320→128)-ELU. Then `vel_head` MLP 128→64→3, `z_head` Linear 128→16 + L2 normalise, and a separate `phase_net` Conv(60→48)-Conv(48→24)-Linear(240→64)-Linear(64→2), normalised (`model.py:296`). The aux heads (slip, contact, env, terrain) are in the file but unused at deploy.
3. **Actor input** `x = [newest frame 60, v_hat 3, z 16, phase 2] = 81` (`model.py:298`, `constants.py:123`).
4. **Blend weight** `alpha = clip((min(cmd_vx, v_rim + 0.2 + 0.4) − v_on)/(v_full − v_on), 0, 1)` with `v_on 2.7`, `v_full 3.6` (FACT, attributes). `v_rim` is the mean of positive wheel speeds × 0.086 m (`model.py:299-300`, `:110-112`). This is a hand-written mode change from rolling to striding, driven by the command and the measured wheel speed. It is continuous, with no hysteresis.
5. **Networks**: `actor` MLP 81→512→256→128→16 (ELU), 208,272 params. `actor_stride` MLP 81→256→128→16, 55,952 params (FACT). Output `(1−α)·actor + α·actor_stride + StrideFF` (`model.py:302`).
6. **StrideFF** (hand-written, `model.py:144-184`): phase `phi = atan2(sin,cos)/2π`. Hub path with stance fraction `D 0.2249`, stroke `S 0.2024 m`, frequency `2 + (4.857−2)α` Hz, swing lift `h 0.230 m`, `lead 0.380`, `kap −0.384`, `arc 0.059`, `dyn −0.136` (FACT, attributes). Then 2-link IK, PD-inversion terms, and a pitch/roll balance offset `dz` clipped ±0.07 m. Wheels: `om = clip((max(v,3)+0.3 − u)/0.086 + 33.13, 0, 45)` and yaw term `2·(gyro_z − cmd_wz)`, left = om + yaw, right = om − yaw, scaled by α/5 (`model.py:176-180`). At full α, `u = S·f/D = 4.37 m/s` (computed from the attributes).
7. **Mirror averaging**: the whole step runs again on the left-right mirrored history, and the result is mirrored back and averaged (`model.py:320-322`). The signs are `cmd [1,−1,−1]`, `gyro [−1,1,−1]`, `grav [1,−1,1]`, `pose [1,1,−1]`, the joint permutation `PERM` with hip sign −1 (`model.py:268-291`).
8. **Wheel limiter** (hand-written, `model.py:323-336`): `w = max(dq_wheel,0)`, `tau_avail = max(14(1−w/45), 0.5)`, upper target `min(w + rho·tau_avail/0.5, 45)/5`, and brake floor `w_signed − brake_rho·clip(14(1+w/45),0,14)/0.5`. This hard-codes wheel kd = 0.5 and the W-A torque line.
9. **No state** between calls. There is no reset detection (not needed). The phase comes only from the 10-frame history.
10. **Size**: 364,046 parameters stored, of which 361,309 are used at inference. Two forward passes per call because of the mirror. One call took 2.43 ms on one thread of an i5-1135G7 (FACT, measured here). No Pi timing exists in the repo.

## 4. Training

- **Algorithm**: PPO with clipped surrogate, GAE, advantage normalisation, adaptive-KL learning rate per minibatch, unclipped value loss (FACT, `ppo.py:50-61`, `:140-156`). On top: mirror loss weight 2.0 (`ppo.py:158-162`), parent anchor `ANCHOR_COEF 2.0` (`ppo.py:164-174`), distillation from `g3_low.pt` (`ppo.py:176-180`), a second teacher (`ppo.py:182-191`), and a supervised estimator on its own optimiser (`ppo.py:198-221`).
- **Hyperparameters** (FACT, `constants.py:296-311` unless overridden): `NUM_STEPS 24`, `NUM_EPOCHS 5`, `NUM_MINIBATCHES 4`, `GAMMA 0.99`, `LAM 0.95`, `CLIP 0.2`, `VALUE_COEF 1.0`, `ENTROPY 0.005`, `DESIRED_KL 0.015`, `MAX_GRAD_NORM 1.0`. LR is `1e-5` with range `[5e-6, 2e-5]`, `EST_LR 3e-5`, `PHASE_LR 1e-4` (`recovery_plan.py:28-29`). `EST_COEF` is `vel 1, slip .5, contact .5, env .5, terrain .5, phase 2` (`constants.py:311`). Distill coefficients are 1.0/0.7/0.5 per stage, annealed to 40 % (`final_plan.py:12`, `run_final.py:177`, `train.py:190-192`). Seed is `11 + stage` (`run_final.py:76,187`).
- **Actor obs**: noisy history (`env.py:285-304`). **Critic obs**: clean frame 60 + privileged 38 (lin vel, contacts, friction, patch, payload, COM, push, lag, crr, softness, motor, terrain under wheels, 15-point height scan) + phase sin/cos + alpha = 101 (`env.py:312-344`, `constants.py:114-116`). Critic MLP is 101→512→256→128→1.
- **Stages** (FACT, `run_final.py:171-194`): 1/7, 4/7 and 2/7 of `--iterations`. Each stage warm-starts weights only (not optimiser) from the last stage's `model_n.pt`. The phase input switches from the env clock to the estimate (`CLOSED_FRAC` 0.5 / 0.75 / 1.0, `recovery_plan.py:29`) over a 250-iteration ramp (`run_final.py:189`, `train.py:189`). CLAIM: the A100 run did 714 + 1,376 iterations and stopped on time; the H100 run did 285 + 1,142 + 250 (`README.md:163-164`). No training logs are in the repo.
- **Simulator** (FACT, `mjx_model.py`): MJX, `dt 0.005`, decimation 4 (50 Hz), implicitfast, **pyramidal cone, impratio 1, 8 solver iterations** (`mjx_model.py:89-94`, `constants.py:46-47`). Wheels are spheres, not cylinders. Only the wheels collide. No self-collision and no leg-ground contact (`mjx_model.py:48-65`). Rolling resistance `−crr·r·N·tanh(ω)` with N = m·g/4 (`env.py:480-481,507`).
- **Actuator** (FACT, `env.py:496-500`): PD legs kp 40 kd 1, wheels kd 0.5. DC-motor clip `sat·(±1 − v/vnl)` capped at effort: wheel 14 N·m / 45 rad/s, hip/thigh 40 / 19.03, calf 80 / 9.52. Gains are scaled by `kp_k, kd_k` and torque by `motor_k·v_supply`. `v_supply` does not change the no-load speed (`env.py:491-493`).
- **Delay**: the code supports 0-3 step lag (`env.py:460-461`). The config gives 0 steps always (`cfg_h100.json` `LAG_PROBS`).

## 5. Rewards

All terms are multiplied by `POLICY_DT = 0.02`. The termination penalty −4 is added unscaled (FACT, `env.py:621,633`). The weights are the effective ones after `cfg_h100.json` → `recovery_plan.py:34-35` → `final_plan.py:16`.

| Term | Formula (env.py line) | Weight | Gate |
|---|---|---|---|
| track_vx | `max(0,1−|e|/4) + 2·exp(−e²/σ²)`, e = vx − clip(v_goal, vx±1.2), σ = max(.25, .2|v_ref|) (538-542) | 2.5 | v_goal ≤ 1.8 when nose-up g_x < −0.2 |
| speed | `clip(vx, 0, cmd)/4` (544) | 10 | sprint and cmd > 0.1 |
| track_vy | `exp(−(vy−cmd_vy)²/0.0625)` (545) | 1 | — |
| track_wz | `exp(−(ωz−cmd)²/σ²)`, σ 0.05 if cmd≈0 else 0.5 (550-551) | 2 | — |
| yaw_rate_zero | `ωz²` (552) | −5 | |cmd_wz| < 0.05 |
| heading_drift | `sin²(yaw − ref_yaw)` (561) | −8 | straight (vy, wz cmd ≈ 0) |
| lateral_drift | `vy² + 0.25·clip(cross,±2.5)²` (564) | −3 | straight |
| lin_vel_z | `(1−0.5α)·vz²` (567) | −2 | — |
| ang_vel_xy | `ωx² + ωy²` (568) | −0.05 | — |
| orientation | `(1−0.5α)(gx²+gy²)` (569) | −5 | — |
| base_height | `exp(−(h−h_t)²/0.025 or 0.01)` (570-571) | +0.5 | — |
| stand_still | `Σ(q−q0)²` legs (573) | −1 | |cmd| < 0.1 |
| stop_motion | `|v_xy|² + .25ωz²` (574) | −0.25 | |cmd| < 0.1 |
| brake_pitch | `4 sin²pitch + .05ωy²` (575-577) | −2 | sprint, cmd < 0.5, |vx| > 0.5 |
| driver_track | `exp(−(ωz−cmd)²/0.0625)` (578) | +6 | driver episode, cmd > 0.1 |
| joint_limits | soft-limit violation (90 % range) (579-580) | −10 | — |
| action_rate | `(1−0.8α)Σ(a−a₋₁)²` (582) | −0.01 | RELAX_SMOOTH 0.8 |
| action_smooth | 2nd difference (583) | −0.005 | same |
| wheel_target_diff | L/R and F/R wheel target differences (586-592) | −2 | straight |
| stance_slip | `Σ contact·(v_hub − rim)²` (598) | −0.05 | — |
| touchdown | same at touchdown (600-601) | −0.5 | — |
| stride_gear | `α Σ contact·clip(v_sweep,0,3)/4` (603) | +0.5 | — |
| contact_sched | `α·mean(contact matches reference)` (605-606) | +1 | — |
| cross_leg_clearance | `max(0.205 − d_same_side, 0)²/0.01` (609-612) | −5 | — |
| leg_torques | `(1−.65α)Στ²` (615) | −2e-5 | — |
| energy | `(1−.65α)Σ|τ·q̇|` (616) | −1e-4 | — |
| torque_sat | squared excess over 0.8 of available torque, legs (504, 617) | −1 | — |
| abad_mirror | `(q_FLhip + q_FRhip)² + (q_RL + q_RR)²` (618) | −1 | always on |
| sat_run | `Σ clip(run − 4, 0, 5)²` (619) | −0.02 | — |
| termination | tilt > 70°, base < 0.12 m, base > 0.8 m, non-finite (626-633) | −4 once | knee check off (see 9) |

**Size of terms (GUESS, worked from the formulas, not measured).** At a 6 m/s dash with cmd 6.2, `speed` gives 10·1.5 = 15 per step and `track_vx` at most 7.5. The positives add to about 25 before ×0.02, so about 0.5 per step. The termination penalty of −4 is worth only about 8 steps (0.16 s) of dash reward. A fall late in an episode costs little next to the speed it earned. `speed` dwarfs the posture and smoothness terms.

**Fights (FACT on the code, GUESS on the effect):** `abad_mirror` (always on) and `yaw_rate_zero` / `heading_drift` all push against yaw, while `track_wz` and `driver_track` reward it. The 1106 notes call this the reason it "never turned" (CLAIM, `quadruped-1106 V2_NOTES.md:73`). `speed` pays up to the command, but the `alpha` ramp makes any cmd ≥ about 3.6 give full stride, so stick and speed come apart (README.md:104). `action_rate` is relaxed by 80 % at full α.

**Gaming (GUESS):** `speed` uses `clip(vx, 0, cmd)`, and `cmd` is 6.2 for most dashes, so any speed is paid and no tracking error is punished above the robot's top speed. `contact_sched` and `stride_gear` pay the hand-written gait itself. `cross_leg_clearance` measures wheel centres only, so a knee or calf hit is not seen.

## 6. Domain randomisation and curriculum (effective values for the deployed runs)

| Parameter | Range used | Source |
|---|---|---|
| Wheel friction | U(0.45, 1.0) × (1 − patch·noise), patch U(0, 0.5), 2 m cells, clip [0.05, 2] | `final_plan.py:9`, `env.py:205-206` |
| Ground friction | wheel geom has priority 1, so wheel μ is used | `mjx_model.py:56` |
| Rolling resistance | 0 with p = 0.8, else U(0.07, 0.14) | `final_plan.py:10`, `env.py:270` |
| Contact solref time constant | U(0.015, 0.025) | `recovery_plan.py:21` |
| Payload | **0 kg** | `recovery_plan.py:20` |
| COM shift | ±0.07 m xy, 0-0.14 m z, in 40 % of resets (NOMINAL 0.6) | `constants.py:205-206`, `recovery_plan.py:20` |
| Motor strength | U(0.95, 1.0); supply U(0.97, 1.0) | `recovery_plan.py:22` |
| Kp / Kd scale | U(0.95, 1.05) | `recovery_plan.py:22` |
| Delay | **0 steps** | `cfg_h100.json` LAG_PROBS |
| Obs noise (uniform half-width) | gyro 0.04, gravity 0.02, q 0.006, dq 0.1 (deploy.yaml: 0.2 / 0.05 / 0.01 / 0.5) | `recovery_plan.py:23` |
| Push | **y 0-1 N, x ±1 N**, 0.1 s every 5-10 s | `final_plan.py:15`, `cfg_h100.json` |
| Commands | dashes 85 %: cmd 6.2 (80 %) or U(4.7, 6.2), yaw ±0.25 in 15 %; others U(−0.5, 3.0), vy ±0.5, wz ±1; maneuvers (stop / 2 m/s / turn ±0.2) in 20 % (stage 0) or 40 % | `env.py:235-252`, `recovery_plan.py:15-27`, `run_final.py:189` |
| Driver | 60 % of dashes, wander 1.5 m, period 10 s | `final_plan.py:11`, `env.py:680-690` |
| Terrain | 7 tile types × 10 levels; dashes 100 % / 85 % / 75 % flat, 0 / 10 / 10 % curbs up to level 3 / 3 / 6 | `terrain.py`, `recovery_plan.py:31-33` |
| Speed curriculum | off (`CURRICULUM_STEP 0`, level 1.0) | `recovery_plan.py:14`, `run_final.py:189` |

**Missing for the rules (FACT that it is absent):** a ≥ 10 kg payload with COM shift (payload is 0). A 250 N push (max 1 N). Any delay. Soft ground: no sinkage, no viscous drag. `solref` only softens contact. Grass, mud and sand are not modelled. Sensor noise is 2.5-5× below the evaluator's deploy.yaml noise. "Unknown friction" is covered down to about 0.23 effective.

## 7. Evaluation evidence

- **FACT:** `comparisons/raw/` holds one JSON per run for dash / brake / course / stairs, and dark's evaluator outputs. The README dash numbers match them (checked `a100_check/dash.json`). The farm-score source files are not in the repo (`.gitignore` excludes `comparisons/raw/farm/`; `build_dark_and_farm.py:4` says "not kept in git"). Only `raw/farm_summary.json` remains. So the farm table (`README.md:123-129`) can be checked only against that summary, not against the raw suite outputs.
- **Sample size:** one run per cell, no seeds (CLAIM `README.md:180`; FACT, `gauntlet.py` has no randomness). The 12-dash suite test for A100 says "1 of 8 crossed" (CLAIM, `README.md:81`). Its raw output is not in the repo.
- **Physics:** `gauntlet.py` reads gains, effort and velocity limits from the deploy yaml (`gauntlet.py:115-121`). It applies the DC-motor clip every physics step (`:243-247`). It adds **no obs noise and no delay** (`:197-215`). It ends a run only on tilt > 70° or base z < 0.12 (`:235`), and it counts self-contact (`:258-265`). The repo deploy yamls use the official kd (wheel 0.5) (FACT, `comparisons/deploy/deploy.yaml`).
- **Unsupported claims:** "lateral pushes" and "payload" in training (see 1). The "10 kg dash" tier exists in `gauntlet.py:59`, but I found no raw result for it.

## 8. Rule check

- **Single policy:** one TorchScript per policy, no state. It contains an internal continuous blend between two actors plus a scripted gait, driven by `cmd_vx` and wheel speed (FACT, `model.py:299-302`). It is not a discrete switch. Whether the hand-written `StrideFF` and the wheel limiter count as allowed "hand-written logic" is open. The author says so too (CLAIM, `README.md:187`). The teacher `g3_low.pt` is a two-network switch, but only at training time (FACT).
- **Gains / model / interface:** the repo deploy yamls keep stiffness 40/40/40/0 and damping 1/1/1/0.5 (FACT). The 16-output 50 Hz interface is unchanged. The training model swaps wheel cylinders for spheres and turns off non-wheel collisions (`mjx_model.py`). That is training-only.
- **Evaluation detection:** nothing in the policy reads anything but the 600 obs. The training "driver" copies the farm suite's lane driver (CLAIM, `START_HERE.md:23`). Training rewards and the judge were tuned toward the team's own suite. That is not organiser-test detection, but it is suite-fitting (GUESS).
- **Reproducibility:** missing are the robot model (by design), training logs and metrics, the A100/H100 run configs as run (rebuildable from code + `final_plan.py`), and the lineage before `d2m` (how `d2`, the gait search and `g3_low.pt` were made; `pipeline.py` references `clocktop.py` and the gait search, which are not here). MJX/JAX GPU runs are not bit-deterministic (GUESS). `torch.manual_seed` and the JAX key are set (`train.py:108`, `env.py:145`).
- **Licences / sources:** `LICENSE` (Apache-2.0 text, 201 lines) at the root; `farm_suite/environments_latest/LICENSE`. Papers are cited only loosely ("record-run papers", `env.py:543`; "legged_gym style", `constants.py:235`). No list of used codebases or papers was found.

## 9. Bugs and risks (files that build or train the deployed policy)

1. **Knee-ground termination is off.** `recovery_plan.py:25` sets `MIN_KNEE_Z=-1.0`, so `env.py:628` never fires. MJX also has no leg collision (`mjx_model.py:60-65`). Scenario: on a hard stop or a curb, the knee goes through the ground in training with no cost. In the evaluator that is a leg hit, which is a fail. The 1106 README reports "front knees brush the ground" (CLAIM).
2. **Actor and critic share one gradient-norm clip.** `ppo.py:192-195` clips `ac_parameters()` (actor + critic + log_std) at 1.0 together, with an unclipped value loss weighted 1.0. The README reports value loss 30-1800 (CLAIM, `README.md:176`). With a value gradient that large, the clip scales the actor gradient down by the same factor (GUESS on size). That fits "training got worse / no steering learned".
3. **Wheel limiter hard-codes kd = 0.5.** `model.py:326,329` and `env.py:447,451` divide by 0.5. If the deploy yaml damping is changed (1106 does this, kd 0.6), the limit no longer means `rho` of available torque. Scenario: kd 0.6 and rho 0.95 allow 1.14× available torque, so the motor clip, not the limiter, sets the torque.
4. **Train/deploy mismatch from mirror averaging.** Training samples from the un-averaged `mean_action` (`model.py:214-223`, `train.py:206-207`). Deploy averages with the mirror (`model.py:320-322`). The mirror loss (`ppo.py:162`, weight 2) only pushes toward symmetry. Scenario: any remaining asymmetry, for example a learned correction for yaw drift, is halved at deploy. This is GUESS on size; the drift in `README.md:170` fits it.
5. **Reset leaves stale `xpos`.** `env.py:396` replaces qpos/qvel on `d0` without forward kinematics. The first step after a reset uses `d0.xpos` (nominal pose at the world origin) for `wground0`, `in_contact` and `wx_rel0` (`env.py:477-487`). Scenario: on an RSI dash start, `v_sweep` and `stride_gear` for step 1 are wrong. That is one sample per episode (low impact).
6. **Termination penalty is small** next to the per-step speed reward (see 5). A fall at the end of an episode is cheap (GUESS from the formulas).
7. **Noise is far below deploy.** Gyro noise 0.04 in training vs 0.2 in deploy.yaml (`recovery_plan.py:23` vs `comparisons/deploy/deploy.yaml` `base_ang_vel noise`). The wheel yaw law adds `2·(gyro_z − cmd)` to the wheel targets (`model.py:178`). So deploy gyro noise gives ±0.4 rad/s of random wheel difference that was never seen in training.
8. **Command coverage gap.** Dashes use cmd 6.2 or U(4.7, 6.2), and others use ≤ 3.0 (`env.py:240-242`, `constants.py:176`). A steady cmd in (3.0, 4.7) is seen only during ramps. That fits "stick is not speed".
9. **`v_supply` scales torque but not no-load speed** (`env.py:491-493`). That is the wrong model for battery sag at high wheel speed (low impact; the range is 0.97-1.0).
10. **Pi latency.** 2.43 ms per call on a laptop core (FACT, measured). A Pi 4 core is several times slower (GUESS). The many small ops (10 IK calls × 2 for the mirror) cost more than the matrix multiplies. Not measured on a Pi.

## 10. Sim-to-real

**Present:** obs noise (small), a DC-motor torque-speed clip on every joint, a gain and motor spread of ±5 %, friction 0.45-1.0 with patches, rolling resistance, contact softness, a privileged critic, an estimator with auxiliary heads, and a brake limiter (about 5.7 m/s², CLAIM `final_plan.py:14`).

**Missing for a 100 m dash from standing on grass:** delay (0 steps), payload (0 kg), real pushes, soft or sinking ground, a cylinder wheel shape (spheres in training), leg and knee collision, the elliptic cone used by the evaluator (pyramidal in training), IMU bias, and a battery or thermal model. There is no hardware result (CLAIM, `README.md:6`). The heading is unobservable, so a straight 100 m depends on the operator (CLAIM, `README.md:169-170`).

## 11. What S4 can reuse, and what to avoid

**Reuse:**
- The **DC-motor clip + policy-time wheel limiter** idea (`env.py:443-453`, `model.py:323-336`), but with kd read from config, not hard-coded.
- **Timeout bootstrapping from the true pre-reset state** (`return_targets.py`, `env.py:737-741`, `train.py:214-216`).
- **Mirror sign tables** for this robot (`model.py:268-291`, `ppo.py:80-95`). Use them for a symmetry loss or data augmentation. I would not do output averaging at deploy (see bug 4).
- The **estimator layout**: a history Conv1d encoder with supervised velocity / contact / friction / terrain heads, on its own optimiser (`model.py:40-75`, `ppo.py:198-221`). This maps directly onto S1/S2.
- **Terrain heightfield tiles** with a per-env level and friction patches (`terrain.py`, `env.py:196-206`).
- **Judge rule**: screen every checkpoint, and do not assume the last is best (`run_final.py:197-218`).

**Avoid:**
- Disabled knee termination and wheel-only collision while scoring leg hits as fatal (bug 1).
- A shared grad-norm clip with a huge value loss (bug 2). Normalise returns or clip the critic separately.
- "Recovery" configs that silently turn DR off: no delay, no payload, 1 N pushes (section 6). S4 needs these at the rule levels (10 kg, ±7/+14 cm COM, 250 N for 0.1 s).
- Always-on anti-yaw terms (`abad_mirror`, strong `heading_drift`) next to turn rewards (section 5).
- A `speed` reward of `clip(vx, 0, cmd)` with cmd fixed at 6.2. It decouples stick and speed. S3 caps need a policy that tracks the command.
- Hand-written gait constants baked in from an outside gait search that is not in the repo (`cfg_h100.json` GAIT). They cannot be rebuilt.

## 12. Coverage

- **Read fully, line by line:** `README.md`, `START_HERE.md`, `sprint/model.py`, `sprint/constants.py`, `sprint/gait.py`, `sprint/env.py`, `sprint/ppo.py`, `sprint/train.py`, `sprint/return_targets.py`, `sprint/command_curriculum.py`, `sprint/mjx_model.py`, `sprint/terrain.py`, `sprint/h100/cfg_h100.json`, `sprint/pipeline/run_final.py`, `final_plan.py`, `recovery_plan.py`, `finalize.py` (the 1106 copy, which differs only in judge ranking and the steer test), `pipeline.py`, `policies/*/CARD.md`, `policies/SHA256SUMS`, `comparisons/deploy/*.yaml` (by diff), `comparisons/RESULTS.md` (sections 1-5).
- **Read in part:** `sprint/gauntlet.py` (lines 1-300), `scripts/export_final.py` (header and function list), `comparisons/build_dark_and_farm.py` (grep), `comparisons/raw/a100_check/dash.json`.
- **Loaded with torch (read-only):** all five `policies/*/policy.pt`, `sprint/h100/g3_low.pt`.
- **Not opened:** `sprint/selftest.py`, `test_recovery.py`, `test_timeout_state.py`, `dash_brake.py`, `dash_run.py`, `everything_course.py`, `obstacle_course.py`, `steer_test.py`, `gearbox2.py`, `headinghold3.py`, `preflight_recovery.py`, `repo_eval.py`, `SETUP_RECOVERY.sh`, `scripts/` except `export_final.py`, both `envsuite` copies, `farm_suite/`, `comparisons/DARK_AND_FARM.md`, most `comparisons/raw/*.json`, `pulsar_loco/.../dhav1w_constants.py`, `BUNDLE_MANIFEST.json`.

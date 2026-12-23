# Review: part_train (Parth, couder-04) — policy `C_field_s0`

Reviewer: Claude (Opus), read-only, 29 Nov 2026. No network. No files in the repo changed.
Paths are relative to the repo root unless they start with `TS:`. `TS:` means the TorchScript code inside
`submission/final.pt`. I unzipped it to a scratch folder and printed it with `torch.jit.load`.
`env.yaml` means `training/logs_round_c/t18-rc-b1/params/t18_C_fields0/env.yaml`. That is the training dump of the deployed run.

Tags: **FACT** = seen in code, logs or a run I did. **CLAIM** = only in README, summary, model card or report.
**GUESS** = my inference.

---

## 1. Summary

- FACT: one TorchScript file, `submission/final.pt` (sha256 `c6f12bae…`). It holds a 420→512→256→128→16 ELU MLP. I counted 381,840 parameters. Around the MLP sit a hand-written CPG gait generator, a heading-hold loop and command clamps (TS forward; `scripts/export_policy.py:88-281`).
- FACT: the network outputs a residual. It is added to a CPG feed-forward: thigh and calf offsets from a foot path and inverse kinematics, plus wheel speeds during the launch only (`export_policy.py:189-211,247-249`).
- FACT: trained with PPO in mjlab for 500 iterations, warm-started from `checkpoints/warm.pt`. 4096 envs, field terrain, commands up to 8 m/s (`training/run.py:86-89`, `env.yaml:2172-2233`).
- CLAIM: farm_speed@3 84.451, 15/15 courses, 0 falls; organiser `dark` battery 101/101 with 0 falls; 100 m dash 17.79 s (`README.md:12-17`).
- FACT (backed): the 84.45 score and the 17.793 s dash are in `results/farm_speed_v3/results.json:46833` and `results/farm_speed_v3/results.csv:2`. The dark battery has `alive_frac 1` in all four `results/dark_eval_hs/*/summary.csv`.
- FACT (gap): the same `results.csv:2` says `gate=False`, aggregate score 60.62 and 7 falls over 28 scenarios. The headline uses only the course subset. The summary admits this (`summary.md:144`).
- Main risks: (1) the module state is not reset between rollouts (shown below). (2) The heading hold is ON at deploy but was OFF in training. (3) The wheel-lead launch cap trusts wheel speed, so it fails when the wheels spin. (4) The torque gate fails.

## 2. Map of the repo

**Build the deployed file (export path)**
- `scripts/export_policy.py` (338 lines, read fully). It loads the raw checkpoint (`:54-77`) and the CPG from `training/code/tpkg/mjlab/gait/cpg.py` (`:26,36-51`). It wraps them in `GaitPolicy` (`:88-281`), scripts the module and removes `.debug_pkl` (`:304-309`). It writes `deploy.yaml` from `submission/deploy.yaml` (`:27,312-325`), so it needs its own output as input.
- `scripts/strip_debug.py`, `scripts/equiv.py`, `scripts/equiv2.py`: small helpers (skimmed).
- `scripts/export_stage3.py` (606 lines): batch exporter for Stage-3 arms (skimmed).

**Train**
- `training/run.py` (read fully): it starts several `scripts/mjlab/train.py` runs per GPU. Each arm's environment variables come from `arms/<arm>.json` (`:80-93`).
- `training/code/scripts/mjlab/train.py` (521 lines, skimmed; warm start at `:468-480`).
- `training/code/tpkg/mjlab/...`: the task. Read line by line: `gait/cpg.py`, `tasks/velocity/mdp/gait.py`, the reward functions used in `env.yaml`, `launch.py:384-600`, `drift.py:27-216`, `brake.py`. The rest was skimmed (section 12).
- `training/arms_round_c/C_field.json`: the arm settings (same as `arms_stage3/C_field.json`).
- `training/batches/t18-rc-b1/plan.json`, `train_card.yaml`.
- `training/xfarm_patches/*.py`: patches to the team's `xfarm` tool. The tool itself is not in the repo (skimmed).

**Evaluate**
- `sim/copykit/orgsim.py` (read fully): a clone of the organiser rollout loop. It adds command segments, pushes, payload position and ground patches.
- `sim/copykit/probes.py`, `gate_course.py`, `stats.py` (skimmed). `sim/eval_reset/*.py` (read): wrappers that call `reset()` before each rollout.
- `tests/test_module_guards.py` (read), `tests/test_handwritten_layer.py` (skimmed), `tests/test_speed_fixes.py` (852 lines, skimmed).
- `results/*`: outputs of the team's `xfarm`/`envsuite` farms and of the organiser `eval_hs_dhav1w.sh`. The tools that made them are not in the repo.

**Dead, old or doc only**
- `tactics/handwritten_layer.py`: it describes an older config, "F3V7". Its values (remap 5.0/1.5/6.5, accel_launch 12, accel 4, v_release 3.2, `:21-23,82-85`) are **not** the values in `submission/final.pt`: cmd_lo 0, cmd_k 1, cap 8, accel_launch 7, accel 2.5, v_release 2.5 (TS attributes; `export_policy.py:296`).
- `training/arms_stage3/*` (Stage-3 arms), `candidates/A3_s1`, `C_full_s2`.

**Checkpoints (29 `.pt` files)**
- Raw rsl_rl: `checkpoints/warm.pt`, `t18_A3s1_model_499.pt`, `t18_C_fields0_model_499.pt`, `t18_C_fulls2_model_499.pt`.
- Exported: `submission/final.pt` + `final_weights.pt`; `candidates/{A3_s1(final only), C_field_s0, C_full_s2}`; `candidates/round_c_all_seeds/{C_field,C_full,C_nostairs}_s{0,1,2}` (final + weights each).
- **Deployed:** `submission/final.pt`. FACT: it is byte-identical to `candidates/C_field_s0/final.pt` and `candidates/round_c_all_seeds/C_field_s0/final.pt` (`cmp`).
- FACT: `warm.pt` and `t18_C_fields0_model_499.pt` both hold `iter 499`. Actor input 420, critic input 426, 16-dim `std_param` (my `torch.load`).

## 3. Deployed inference graph (TS forward = `export_policy.py:213-279`)

**Input (FACT).** 360 numbers: 6 frames × 60, term-major, oldest frame first (`submission/deploy.yaml:309-313`). Term blocks and index ranges:

| block | per frame | indices | scale (deploy.yaml) |
|---|---|---|---|
| velocity command (vx, vy, wz) | 3 | 0-17 | 1 |
| base angular velocity | 3 | 18-35 | 0.25 (`:256`) |
| projected gravity | 3 | 36-53 | 1 |
| joint pos minus default (wheels set to 0) | 16 | 54-149 | 1 |
| joint vel | 16 | 150-245 | 0.05 (`:286`) |
| last action | 16 | 246-341 | 1 |
| pose command (h, pitch, roll) | 3 | 342-359 | 1 |

No observation normalisation (`submission/agent.yaml:27`).
These offsets match the code: `action_start=246` (`export_policy.py:153`) and `jvel_latest_offset=230` (`:143`).

**Steps per call (FACT, TS).**
1. If the stored batch size differs from the input's, it re-initialises its state (`:214-216`). The phase starts at `phase_bias(0)`. Everything else starts at 0 (`:174-187`).
2. It subtracts the stored feed-forward history from the last-action block. The actor then sees only its own residual (`:219`). This assumes the evaluator feeds back exactly the module output. `orgsim.py:236-238` does this, after a ±100 clip.
3. vx command, all 6 frames: `where(v>0, clamp(v,max=8), v)`, then `clamp(min=-0.5)` (`:221-228`, cmd_lo 0, k 1, cap 8).
4. Heading hold (yaw_k 1.0, yaw_i 0.25): it estimates the heading rate as `-(wy·gy + wz·gz)/max(gy²+gz²,0.25)` from the newest gyro and gravity (`:229-235`; `cpg.py:171`).
   - It is ON when `|wz_cmd|<0.02` and `v_ref>0.5` (`cpg.py:185`). Then it integrates ψ and outputs `clamp(-ψ - 0.25∫ψ, ±0.6)`.
   - It is OFF otherwise. Then the state is zeroed and the driver's wz passes through (`cpg.py:186-190`).
   - The output replaces the wz in all 6 history frames with the hold's own history (`:240-241`).
5. Clamps: wz to ±0.5, vy to ±0.5 (`:244-245`).
6. Actor input = these 360 numbers + 6×10 gait features (sin θ_i, cos θ_i, gait_on, gallop blend; `cpg.py:351-358`) = 420 (`:246`).
7. MLP: Linear 420→512, ELU, 512→256, ELU, 256→128, ELU, 128→16. 381,840 parameters (counted). The output is the mean, deterministic.
8. Feed-forward (`:189-211`):
   - thigh and calf = IK(foot path) − default, divided by 0.25;
   - wheels = `[g·wheel_law·run + (1−g)(v_ref/0.086 + lead/kd)] / 5`, with wheel_law 0. So wheel FF is zero once the launch gate g = 1, and only the launch (g < 1) gets a wheel FF: front lead 3.7/0.5 = 7.4 rad/s, rear lead 6.7/0.5 = 13.4 rad/s (`cpg.py:328-348`);
   - hips: none (lat_step 0).
9. out = raw + ff. Hip actions clamped to `[lo,hi]/0.125`, with left `[-0.2, 0.5]` and right `[-0.5, 0.2]` rad (`:250-253`; `cpg.py:193-201`).
10. CPG update for the next call (`:255-278`; `cpg.advance`, `cpg.py:219-257`):
    - v_ref ramps toward the shaped vx at 2.5 m/s², or 7.0 m/s² while launch-latched.
    - In the "launch band" (`v_cmd>v_ref` and `v_ref<3.0`), v_ref is capped at `max(v_ref, mean(wheel vel)·0.086 + 1.2)`. Wheel velocity comes from the newest observed joint velocity divided by 0.05 (`:268-270`).
    - The oscillators are integrated with 5 sub-steps, coupling 10, and a critically damped amplitude r.
11. Output processing by the evaluator, not the module (`deploy.yaml:36-124`): legs get target = default + 0.125/0.25/0.25 × action. Wheels get target velocity = 5 × action, clipped to ±45 rad/s.

**Switches and modes (FACT).**
- Launch latch (`cpg.py:204-216`):
  - set when `v_ref<0.5` and `v_cmd>1.5`;
  - cleared when `v_ref≥3.0`, `v_ref≥v_cmd−0.05` or `v_cmd<0.5`;
  - while latched, gait amplitude target = `on·(1 − clamp((v_ref−2.5)/0.5,0,1))`. So it is 0 below 2.5 m/s and opens over 2.5-3.0 m/s.
- Gait on: `clamp((v_ref−0.3)/0.3,0,1)` (`cpg.py:142`).
- Trot to bound blend: sigmoid((v−3.03)/0.15) (`cpg.py:123`). With `rotary=2` the gait is a bound: fronts together, hinds half a cycle later (`cpg.py:152-153`).
- The schedule runs to 3+5 = 8 m/s (b_max 5, TS `schedule`).
- Heading hold on/off as in step 4. There is no hysteresis on any of these, only the ramps.

**State kept between calls (FACT):** θ[4], r, dr, v_ref, lat_ref, latch, ψ, ψ_i, wz_hist[6], ff_hist[6×16], gait_hist[6×10] (`:101-111`).

**Reset (FACT):** only through `reset()` or a change of batch size (`:167-169,214-216`).

## 4. Training

- FACT: algorithm is PPO (rsl_rl 5.4.0, `node_report.json` versions). Settings from `submission/agent.yaml:1-69`:
  - lr 1e-3 adaptive, desired KL 0.01, γ 0.995, λ 0.95, clip 0.2;
  - entropy 0.01, value coef 1.0, clipped value loss, grad-norm 1.0;
  - 5 epochs × 8 mini-batches, 24 steps/env, 500 iterations, seed 0;
  - scalar Gaussian std, init 1.0, range [1e-6, 4].
- FACT: actor is an MLP 512-256-128 ELU on 420 inputs. Critic is an MLP 512-256-128 ELU on 426 inputs, without corruption (`env.yaml:1053`). Critic extra terms include base_lin_vel, height_scan, foot contacts and forces, terrain history, gait and lane_state (`env.yaml:861-1040`). So the critic is privileged.
- FACT: warm start from `warm.pt` with actor + critic (`DARK_WARM_ACTOR_ONLY=0`, `C_field.json:55`). GAP: how `warm.pt` was trained is not in the repo. No config and no log for it.
- FACT: simulator mjlab 1.5.3, MuJoCo 3.10.0 / mujoco-warp (`node_report.json`). Settings:
  - timestep 0.005, implicitfast, elliptic cone, impratio 10, Newton solver (`env.yaml:1544-1555`);
  - decimation 4, so 50 Hz (`env.yaml:1`);
  - episode 30 s (`:1587`); 4096 envs (`plan.json`).
- FACT: actuators are `DcMotorActuatorCfg` (`training/code/tpkg/mjlab/assets/rbw1/rbw1_constants.py:12,78-104`):
  - legs: kp 40, kd 1, 40/40/80 N·m, velocity limits 19.03/19.03/9.52 rad/s;
  - wheels: kd 0.5, 14 N·m, 45 rad/s, so a 14(1−ω/45) line (`env.yaml:219-271`);
  - leg actuator delay 1-4 physics steps (5-20 ms); wheels 0 (`env.yaml:228-229,245-246,262-263`).
- FACT: final training log: iteration 499/500, mean reward 31.03, mean episode length 1473.7 steps out of 1500 (`training/logs_round_c/t18-rc-b1/progress/t18_C_fields0.txt`). Wall time 4139 s for the 3-run node (`node_report.json`).
- FACT: the final policy std is 1.10-2.13 in action units (my print of `std_param`). Wheel std about 2.0 means about 10 rad/s of noise. Training behaviour was very noisy compared with the deterministic deployed mean.

## 5. Rewards

FACT: `scale_rewards_by_dt: true` (`env.yaml:2354`). So each value below is multiplied by 0.02 s per step.
The "brake ramp" uses `DARK_DECEL=4.0` (`C_field.json:12`). It replaces the forward command in the x-tracking terms (`brake.py:19-39`).

| term | formula (file:line) | weight (env.yaml) | gating |
|---|---|---|---|
| track_lin_vel_x | exp(−(c_x−v_x)²/σ²), σ=clip(0.15·\|c_x\|,0.1,2.24) (`rewards.py:408-434`) | 1.0 | brake ramp ref |
| track_lin_vel_x_tight | same, k=0.08 | 1.0 | |
| track_lin_vel_x_lin | clamp(1−\|c_x−v_x\|/8,0,1) (`rewards.py:697-721`) | 0.5 | |
| track_lin_vel_y | exp(−(c_y−v_y)²/σ²), σ=clip(\|c_y\|,0.1,0.5) (`rewards.py:437-460`) | 1.0 | |
| track_lin_vel_y_lin | clamp(1−\|c_y−v_y\|/2.5,0,1) (`rewards.py:740-760`) | 0.3 | |
| track_avg_lin_vel_xy | exp on a 1 s EMA of v_xy, k 0.15, σ_max 1.512 (`rewards.py:318-354`) | 0.5 | EMA reset on new command |
| track_ang_vel_z | exp(−(c_wz−ψ̇)²/σ²), ψ̇ = gravity-projected heading rate (`drift.py:32-40`) | 1.0 | |
| directional_progress | `go2_parity_rewards.py:920` (body not read), max rate 8.15, cap to cmd+0.15 | 1.0 | \|cmd\|>0.1 |
| off_direction | `go2_parity_rewards.py:1199` (not read), lateral_scale 0 | −0.5 | |
| lin_vel_z | v_z² (`go2_parity_rewards.py:112`) | −0.5 | |
| ang_vel_xy | ω_x²+ω_y² (`:131`) | −0.02 | |
| flat_orientation | (g_x−g*_x)²+(g_y−g*_y)², gravity fallback since no sensor (`rewards.py:808-890`) | −1.5 | |
| base_height | (z_world − 0.44049)² × upright (`rewards.py:612-675`; sensor null `env.yaml:1653`) | −2.0 | |
| joint_torques | Σ τ² legs (`go2_parity_rewards.py:157`) | −2e-5 | |
| action_rate (legs) | Σ(a_t−a_{t−1})² × s(v), s=max(0.2,(2.5/max(v,2.5))²) (`rewards.py:1277-1323`) | −0.02 | speed scaled |
| smoothness (legs) | Σ(a_t−2a_{t−1}+a_{t−2})² × s(v) (`rewards.py:1326-1359`) | −0.01 | speed scaled |
| wheel_action_rate / smoothness | same on wheels, v0 3.5, p 1, min 0.5 | −0.01 / −0.005 | |
| soft_landing | `go2_parity_rewards.py:733` (not read) | −0.0005 | moving |
| joint_deviation_hip | Σ\|q_hip−q0\| (`:515`) | −0.3 | |
| joint_pos_penalty | ‖q−q0‖, ×3 when idle, × upright (`rewards.py:1405-1434`) | −0.03 | |
| stand_still | `go2_parity_rewards.py:641` (not read) | −0.5 | \|cmd\|<0.1 |
| no_command_motion | ‖v_xy‖²+w_z²+Σω_wheel² (`rewards.py:71-125`) | −0.005 | idle |
| ground_reaction_force_moving | Σ clamp(\|F\|−100,0,150)² (`rewards.py:1549-1597`) | −5e-6 | moving |
| gait_stance_force | mean_i C_i(1−e^{−(F/60)²}) (`gait.py:267-270`) | 0.8 | CPG schedule |
| gait_swing_force | mean_i (1−C_i)(1−e^{−(F/60)²}) (`gait.py:273-276`) | −1.6 | |
| gait_swing_clearance | mean_i (1−C_i)exp(−((z_axle−z_origin−R)−z_des)²/0.03²) (`gait.py:295-310`) | 1.2 | |
| wheel_rolling_slip | mean_loaded \|v_hub−ωR\| clamp 2 (`gait.py:313-332`) | −0.5 | |
| launch_speed | window·clamp(min(v_COM,v_go)/5.5,−1,1.5) (`launch.py:404-416`) | 4.0 | launch window |
| overspeed | clamp(v−c−0.25,0)² (`launch.py:419-430`) | −1.0 | |
| launch_support / front_load / grip_balance / pitch / slip | `launch.py:433-502` | −3 / −1.5 / −1.5 / −1 / −1 | window × (1−CPG gate) (`launch.py:390-394`) |
| launch_jerk | ((Δa_x,z)/10)² (`launch.py:505-509`) | −0.2 | window+pre |
| launch_stand_pose | idle · ½(e^{−e/1.5²}+e^{−e/0.4²}) (`launch.py:580-594`) | 2.0 | \|cmd\|<0.05 |
| termination | 1 on non-timeout end (mjlab `is_terminated`) | −750 | |
| self_collisions | mjlab `self_collision_cost` | −1.0 | |
| leg_barrier | Σ clamp(−(ḣ+10h),0,3)² (CBF form, `launch.py:524-536`) | −0.5 | |
| leg_track | exp(−‖track−want‖²/0.05²) (`launch.py:539-548`) | 1.0 | |
| merged_drift | min((e/(0.025·max(2,D)))²,4)+min((Δψ/0.05)²,4)+min(e²,9) (`drift.py:94-111`) | −0.4 | straight cmd, after 0.5 s (`drift.py:176-216`) |
| brake_pitch | braking·((g_x/0.15)²+(q/1.5)²) (`brake.py:52-62`) | −1.0 | v−c>0.3 |

**Terminations (FACT, `env.yaml:2145-2171`):** timeout; trunk contact >1 N; |ω|>20 or |v|>12; tilt >60°; self-contact strike >50 N (`launch.py:557-565`).

**Magnitudes (arithmetic from the weights).**
- FACT: the positive weights sum to about 13 per step before the dt factor, if every term were at its maximum. This counts launch_speed at its 1.5 cap (6.0) and the tracking group at 5.3.
- FACT: one termination costs −750 × 0.02 = −15. An episode at the logged mean return (31.03) earns about 0.021 per step. So one termination costs about as much as 700 good steps. GUESS: this pushes the policy strongly toward caution. It also matches the "survive first" behaviour in the results.
- GUESS: launch_speed (up to +6/step in a 1.5 s window) is the largest dense term in the launch. It is the term most likely to drive aggressive starts.

**Terms that fight (GUESS, from the formulas).**
- Speed vs smoothness: the speed scaling (p = 2) cuts the leg-rate penalty to 0.2× at ≥5.6 m/s. This is a direct lever that trades smoothness for speed.
- launch_speed vs overspeed and track_x: cap_to_go makes them consistent.
- gait_stance/swing_force and swing_clearance vs rolling on wheels: the CPG schedule forces stepping at speed even on smooth ground.
- base_height and flat_orientation vs the bound gait's pitch oscillation.
- merged_drift (privileged world position and heading) vs a blind actor: the actor cannot see lateral offset, so it can only learn a mean heading bias.

**Gameable (GUESS).**
- gait_swing_clearance uses axle height minus env origin (`gait.py:303`). On bumps a raised trunk or higher terrain pays it.
- base_height uses absolute world z (`rewards.py:661-662`). On heightfield terrain the target is not terrain-relative.

## 6. Domain randomisation and curriculum

FACT (`env.yaml`):

| item | value | line |
|---|---|---|
| ground friction (robot geoms, shared) | μ 0.3-1.2, torsional 0.005-0.04, rolling 0.002-0.02, once at startup | 1316-1395 |
| pushes | set base velocity x,y ±0.6, z ±0.4 m/s, roll/pitch ±0.52, yaw ±1.0 rad/s, every 2.5-5 s | 1288-1315 |
| trunk mass and CoM ("pseudo inertia") | α −0.0735..0.4309, CoM x,y ±0.07 m, z −0.03..+0.14 m; 50 % of envs fixed at nominal; re-drawn every 4-6 s (interval, global) | 1459-1535; `domain_randomization.py:38-78` |
| encoder bias | ±0.015 rad, startup | 1396-1458 |
| obs noise | gravity ±0.05, joint pos ±0.01, joint vel ±0.5 (before 0.05 scale, GUESS on order), gyro model `GyroNoiseModelCfg` | 522-636; `submission/deploy.yaml:254-293` |
| leg actuation delay | 1-4 physics steps (5-20 ms) | 228-249 |
| reset pose | x,y ±0.5 m, z +0.01..0.05, yaw ±π | 1200-1220 |
| terrain | 24×24 m tiles, 20×10 grid, curriculum: flat 0.25, grass (0.5-1.5 cm noise) 0.30, bumps5 (≤5 cm) 0.15, bumps10 (≤10 cm) 0.10, obstacles 5-10 cm 0.20 | 85-178 |
| commands | vx −0.5..8.0, vy ±0.5, wz ±0.5; 10 % standing, 50 % heading-controlled, 20 % at-cap band, 15 % strafe, 30 % stop envs, launch prob 0.8 | 2172-2233, 2254-2300 |
| speed curriculum | x_start 8.0 = x_max 8.0, so effectively off | 2338-2344 |

GUESS: the payload mass in kg cannot be read from the repo. The mass factor depends on mjlab's `pseudo_inertia` parametrisation, which is not here. It needs running code.

**Not randomised but needed for the rules (FACT: absent from `env.yaml`).**
- No Kp/Kd or motor-strength (torque/velocity limit) randomisation.
- No wheel delay and no observation delay.
- No soft or sinking ground: "grass" is rigid height noise at full condim-6 friction.
- Friction is per env and fixed for the episode. There are no patches that change under the robot.
- The 250 N push is not modelled. It is a 25 N·s impulse, so Δv = 25/22.9 = 1.09 m/s on the bare robot (FACT, arithmetic). The training push is at most 0.6 m/s per axis (0.85 m/s diagonal).
- Payload CoM ±7 cm x/y and +14 cm z is covered by the inertia DR. Whether its mass reaches +10 kg is unknown (see above).

## 7. Evaluation evidence

- FACT: every number comes from tools not in the repo: `xfarm`, `envsuite v1.2.2` and the organiser `dark` scripts. Only their outputs are stored. I could not re-run any of them.
- FACT: `results/farm_speed_v3/results.json` is tied to this policy. It holds the policy sha256 `c6f12bae…` and `"score": 84.4505998942853` at `:46833`. The course rows hold 3 seeds each, for example `course_marble` 5.81-5.83 m/s mean vx in `scenarios.csv:140-142`.
- FACT: `results/farm_speed_v3/results.csv:2`: gate False; aggregate score 60.62; 7 falls; robust speed 1.747; nominal top speed 4.613; dash 17.793 s; dash with payload 31.873 s; `raw_self_collision_s 0.6`; stress_stairs 5 falls out of 12; stress_drop 3 falls out of 15.
- FACT: organiser battery: `results/dark_eval_hs/{flat,terrain,payload_10kg,vx8_sprint}/summary.csv` have n_runs 31/51/10/9 and alive_frac 1.0. The vx8 sprint has vx_err_rms 0.705 and wheel_slip_mean 1.15. That supports "0 falls". It also shows the 0-8 m/s sprint tracks badly above about 5.5 m/s.
- CLAIM: latency of 0.519 ms on an Apple M4 and "about 5.2 ms on a Pi at 10× slowdown" (`summary.md:169-171`). The 10× factor is assumed. No Pi run exists (`summary.md:172`). FACT (my run): 1.10 ms per call on this workstation, one thread, batch 1, 2000 calls.
- CLAIM: farm_real 46.237, combined sprint 48/48, farm_base 57.086. The files exist under `results/`. I checked only `farm_speed_v3` and `dark_eval_hs` in depth.
- Organiser actuator settings: the `dark_eval_hs` runs use the organiser script, so yes (CLAIM about the script, `summary.md:28`). The farms use the team clone, which imports the organiser actuator law (`orgsim.py:1-14,247-248`).
- Sample sizes are small: 3 seeds per scenario. The 3 course seeds give near-identical times (`course_marble` 17.88/17.90/17.94 s, `summary.md:137`). GUESS: the seeds barely change the conditions, so "3/3" is closer to 1 independent sample than 3.
- FACT: the payload dash takes 31.87 s vs 17.79 s empty (`results.csv:2`). With 10 kg the policy runs at about half speed.

## 8. Rule check

- **Single policy:** yes, one TorchScript file with one network. FACT: it has internal mode logic: the launch latch (`cpg.py:204-216`), the trot-to-bound blend (`cpg.py:123,146-156`) and the heading-hold on/off (`cpg.py:185`). All are inside one module and act on the CPG reference and the command, not by swapping networks. GUESS: this fits our D35 reading. An organiser could still see the latch as a "mode switch"; it should be explained in the report.
- **Gains, model, interface:** FACT: kp 40, kd 1.0 legs / 0.5 wheels, limits 40/40/80/14, 16 outputs at 50 Hz (`deploy.yaml:143-245,306`). These match the training dump. Unchanged.
- **Detecting the evaluation:** FACT: nothing in `final.pt` reads anything but the observation. The team's evaluation-side wrappers (`sim/eval_reset/*`, the `DARK_ORG_RESET` switch `orgsim.py:150-155`) are diagnostics outside the policy.
- **Reproducibility.** FACT gaps:
  1. `warm.pt` has no training record.
  2. `xfarm`, `envsuite`, the organiser `dark` scripts and the robot MJCF are absent (by design for the MJCF; `run.py:32-49` links them from the server).
  3. The exporter hard-codes gait values instead of reading `env.yaml` (`export_policy.py:116-152`) and reads `submission/deploy.yaml` as a template (`:27,312`).
  4. GPU training is not bit-reproducible: the seed is set, but mujoco-warp is used.
  GUESS: `final.pt` could be rebuilt from `t18_C_fields0_model_499.pt` with the README command. The checkpoint could not be rebuilt from scratch.
- **External code and papers:** mjlab, rsl_rl, MuJoCo. Docstrings cite Ijspeert 2008, Bellegarda CPG-RL 2022, Iscen PMTG 2018, Siekmann 2021, Ames CBF 2019, Chane-Sane 2024, Heglund & Taylor, Hildebrand (`cpg.py:6-61`, `gait.py:1-6,267,525`, `launch.py:525,560`). FACT: `batches/t18-rc-b1/train_card.yaml:5` says `papers: none`. There is no licence file in the repo. This is a declaration gap.

## 9. Bugs and risks (files that build or train the deployed policy)

1. **State carries over between rollouts.** FACT:
   - Reset happens only on `reset()` or a batch-size change (`export_policy.py:167-169,214-216`).
   - The team's own note says the organiser battery loads once and never resets (`orgsim.py:150-153`).
   - My test: 300 calls at vx = 8, then the first call of a "new rollout" with vx = 0 and no reset. v_ref was still 1.15 m/s and gait amplitude r = 0.53. After `reset()`, v_ref was 0.
   - Failing scenario: in the hidden sim battery, a standing test that follows a sprint starts with the legs stepping at gait amplitude 0.5 and a stale ff_hist subtracted from the last action. Training always reset per episode (`gait.py:96-107`).
2. **Heading hold ON at deploy, OFF in training.**
   - FACT: `env.yaml:2320-2321` has yaw_k 0, yaw_i 0. The deployed module has yaw_k 1.0, yaw_i 0.25 (`export_policy.py:135-136`).
   - The actor never trained with the hold rewriting its wz history (`:240-241`).
   - GUESS, failing scenario: a constant gyro bias b. The hold nulls the *measured* heading rate, so the robot turns at −b in the world. With b = 0.01 rad/s, v = 5.5 m/s and t = 18 s, the lateral error is about v·b·t²/2 = 8.9 m. The lane is ±2.5 m.
   - The sim farms ran with the hold on and no gyro bias, so they cannot show this.
3. **The wheel-lead cap fails when wheels spin.**
   - FACT: the cap is `v_wheel + 1.2`, with v_wheel = mean wheel speed × 0.086 (`export_policy.py:268-270`; `cpg.py:236-238`).
   - GUESS, scenario: on wet grass the wheels spin at 30 rad/s at standstill. Then v_wheel = 2.58, the cap is 3.78, and v_ref ramps at 7 m/s² while the body does not move. The cap only helps when the wheels grip.
   - Train/deploy differences:
     - training reads the true joint velocity after the physics step (`gait.py:127-130`);
     - deploy reads the noisy observed velocity, one tick older;
     - training wheel-velocity obs noise is ±0.5 rad/s (`deploy.yaml:290-293`).
4. **Exporter constants are hard-coded.** FACT:
   - `export_policy.py:116-152` fixes delta, freq_scale, rotary, hip limits and yaw gains. They are not read from the run's `env.yaml`.
   - They match `env.yaml:2301-2329` today, except yaw.
   - Re-exporting another arm with different gait settings would silently mis-pair the network and the CPG.
   - The non-round-C branch uses accel 4 / launch 12 / release 3.2 / remap 5→1.5 (`:298`). These are not the trained values (`C_field.json:7-8`), on purpose, as a deploy-time tweak (`handwritten_layer.py:82-85`).
5. **Docs do not match the file.**
   - FACT: `tactics/handwritten_layer.py:21-23` describes F3V7 values, not the submitted ones.
   - FACT: `MODEL_CARD.md:14` and `summary.md:174` describe a "turn/stop input guard" that holds stationary strafe and yaw "near 0". The module has only clamps to ±0.5 (`export_policy.py:244-245`). No such guard exists in the TS code.
   - GUESS: the near-zero strafe and spin is the network's own behaviour.
6. **The torque gate fails.** FACT: `results.csv:2` gate False. `summary.md:173` says joints exceed 80 % of torque for more than 0.1 s from 0.5 m/s. This is a hardware-load risk on the real robot. No reward term targets the 80 % gate. Only τ² is penalised, at weight −2e-5.
7. **base_height on rough terrain.** FACT: it uses world z with no height sensor (`env.yaml:1653`; `rewards.py:661-662`). GUESS: on bump tiles the reward is biased by the local ground height. This adds noise to posture learning.
8. **Large exploration std.** FACT: std 1.1-2.1 in action units (checkpoint). GUESS: the value function learned under noise that is about 10 rad/s on the wheels and about 0.3-0.5 rad on the legs. The deterministic mean is a different policy. That is a normal PPO gap, but large here. Entropy 0.01 kept the std rising (warm 1.55 → final 1.60 on joint 0).
9. **Numerical points (FACT, all guarded):**
   - `heading_rate` divides by `max(gy²+gz², 0.25)` (`cpg.py:171`). It is safe, but wrong at large pitch or roll: above about 60° tilt the clamp biases the rate.
   - `ik` clamps `cos_c` to ±0.999 (`cpg.py:303`).
   - No NaN guard inside the module. The organiser loop zeroes non-finite actions (`orgsim.py:234-235`).
10. **Pi latency.** FACT: 1.10 ms per call here (my run). There are 4 Linear layers of about 0.38 M MACs plus a CPG with a 5-step loop and small tensor ops. GUESS: a few ms on a Pi 4/5, inside the 20 ms budget. This is not measured on a Pi.

## 10. Sim-to-real

- Present (FACT):
  - observation noise and encoder bias;
  - 5-20 ms leg actuation delay;
  - DC-motor torque-speed law for legs and wheels;
  - friction 0.3-1.2;
  - trunk mass and CoM DR;
  - velocity pushes;
  - rough tiles up to 10 cm;
  - a gravity-based heading estimate that needs no attitude filter.
- Missing for a 100 m dash from standing on grass (FACT absent; impact is GUESS):
  1. Soft or sinking ground and lower rolling efficiency. Grass is rigid noise here.
  2. Wheel slip at launch with low μ. The wheel-lead cap then loosens (bug 3).
  3. Delay on wheels and observations.
  4. Motor strength and battery sag. There is a `stress_voltage` eval only (`results.csv`), no training DR.
  5. Gyro bias, which interacts with the heading hold (bug 2).
  6. A 250 N / 0.1 s push, larger than the training pushes.
  7. Module state reset when the robot is put down (bug 1). On hardware a fresh process per run avoids this. Re-arming without a restart would not.
  8. Torque gate margin (bug 6).

## 11. What S4 can reuse and what to avoid

**Reuse**
- The 420-input layout idea: the external 360 contract plus internal gait features, with the "subtract own feed-forward from last action" trick (`export_policy.py:219,254`). It makes a residual policy consistent with the organiser's last-action feedback. It is clean and tested.
- `heading_rate` from gyro and gravity (`cpg.py:159-171`). It is cheap, needs no attitude filter, and per the docstring it removes the gallop coning bias. It is useful for S5 or as an S2 input. Pair it with a bias estimate before closing a loop on it.
- The DC-motor actuator config and the leg delay DR (`rbw1_constants.py:78-125`, `env.yaml:219-271`). They match the organiser law.
- Speed-scaled smoothness `s(v)=max(s_min,(v0/max(v,v0))^p)` (`rewards.py:1277-1290`). It is a principled way to relax action-rate costs at high speed without changing low-speed behaviour.
- `MergedDrift` (`drift.py:94-216`): one bounded lane-plus-heading cost for straight commands, with re-anchoring after turns. It is a good privileged-reward template for the dash.
- Launch-window terms gated by CPG authority (`launch.py:390-394`), plus `launch_grip_balance` (equal friction ratio per wheel, `:452-464`), `launch_front_load`, `launch_support`. These are good physics-based shaping for a standing start.
- The CBF-form `leg_barrier` (`launch.py:524-536`) and the self-strike termination (`:557-565`). The team reports 0.000 s leg collision in farm_real (CLAIM, file present).
- The payload inertia DR with CoM z up to +0.14 m and a fixed nominal half (`domain_randomization.py:38-78`).

**Avoid**
- Stateful modules without a robust reset. If S4 keeps state, reset it from the observation as well. For example, detect a rollout start from the history backfill (all 6 frames equal) or from the standing pose with zero command. Do not rely only on `reset()` or a batch-size change.
- Deploy-time controllers that were not in training: the heading hold with yaw_k 0 in training. Any S3/S5 layer that rewrites inputs must be on during training.
- Hard-coded exporter constants. Read everything from the run's `env.yaml`.
- Closed-loop logic on wheel speed as a body-speed proxy, without a slip check.
- Headline scores from course subsets. Report the full suite and the gate.
- Relying on "3 seeds" that do not change conditions.
- A termination weight so large (−15 per event against about 0.02 per step) that it may freeze exploration. GUESS: the effect is not measured.

## 12. Coverage

- **Read fully, line by line:** `README.md`, `summary.md`, `submission/MODEL_CARD.md`, `submission/deploy.yaml`, `submission/agent.yaml`, `scripts/export_policy.py`, `training/run.py`, `training/arms_round_c/C_field.json`, `training/batches/t18-rc-b1/{plan.json,train_card.yaml}`, `training/code/tpkg/mjlab/gait/cpg.py`, `training/code/tpkg/mjlab/tasks/velocity/mdp/gait.py`, `sim/copykit/orgsim.py`, `sim/eval_reset/*.py`, `tactics/handwritten_layer.py:1-85`, `tests/test_module_guards.py`.
  - The TorchScript code of `submission/final.pt`: all 18 `cpg_bmax_5_0` functions and `GaitPolicy`.
  - In `rewards.py`: lines 71-127, 190-470, 590-762, 808-895, 1237-1361, 1405-1439, 1549-1600.
  - In `launch.py`: 1-60 and 384-600. In `drift.py`: 27-42 and 94-216. In `brake.py`: 1-69. In `domain_randomization.py`: 38-78.
  - In `env.yaml`: 1-300, 478-700, 1058-1095, 1199-1566 and 1588-2354, with repetitive asset-cfg blocks filtered out.
- **Skimmed:** `rbw1_constants.py` (grep), `training/code/scripts/mjlab/train.py` (warm start), `node_report.json`, progress logs (head and tail), `results/*/summary.csv`, `results/farm_speed_v3/{results.csv,scenarios.csv,results.json head}`, `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.tex` (grep for warm start and the 84.451 claim).
- **Not opened:**
  - `go2_parity_rewards.py` bodies. Formulas in section 5 for its terms are from names and parameters only: directional_progress, off_direction, soft_landing, stand_still.
  - `commands.py`, `observations.py`, `terminations.py`, `curriculums.py`, `terrain_hf.py`, `xgate.py`, `climb.py`, `wheel_band.py`, `product_reward.py`, `symmetry.py`, `runner.py`, `logging.py`, `deploy/mjlab_writer.py`, all `config/rbw1/*_env_cfg.py`. I used the `env.yaml` dump in their place.
  - `training/xfarm_patches/*`, `scripts/export_stage3.py`, `scripts/summarize_stage3.py`, `sim/copykit/{probes,gate_course,stats}.py`, `tests/test_speed_fixes.py`, `tests/test_handwritten_layer.py`.
  - The PDF report, all PNG plots, `results/{farm_real_v3,farm_base_v1,combined_sprint}` details.
  - The candidate and other-seed checkpoints, other than `cmp` against the submission.

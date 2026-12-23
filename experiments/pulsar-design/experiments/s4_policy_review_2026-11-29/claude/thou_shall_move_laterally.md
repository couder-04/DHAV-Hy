# Review: thou_shall_move_laterally (owner Rudraneel), read-only, 29 Nov

Reviewer: Claude (Opus). Repo copy: `scratchpad/s4_clean/thou_shall_move_laterally` (no `.git`, so no history).
Paths below are relative to the repo root. "TS dump" means the deployed `policy/auto8_it1200/final.pt`
printed with `torch.jit.load(...).code` (read-only; the dump script and output are in the session scratchpad
`s4tools/dump_ts.py` and `s4dump/thou_shall_move_laterally_policy_auto8_it1200_final.pt/code.txt`; line numbers
"TS:n" refer to that dump).

Labels: **FACT** = seen in code, config or logs. **CLAIM** = only in README / MODEL_CARD / RESULTS. **GUESS** = my inference.

---

## 1. Summary

- FACT: the deployed file is `policy/auto8_it1200/final.pt`, a traced TorchScript `Deploy` module
  (`scripts/export_rma_torchscript.py:42-76`). Input `[1, 1500]` (25 frames x 60, term-major, oldest first), output `[1, 16]`.
- FACT: inside it are an RMA base policy (MLP 76-512-256-128-16, ELU), an RMA adaptation module
  (1-D CNN over the 25-frame history, 16-d latent), and a hand-written CPG overlay on thighs and calves that turns
  on only when the commanded vx is above 3.0 m/s (TS:20-96; buffers `cp`, `cc`).
- FACT: trained with rsl_rl PPO in mjlab (MuJoCo-Warp), RMA phase 1 with a 10-d privileged vector, then phase 2
  regression of the adaptation module (`scripts/run_stage.py:40-53`, `scripts/train_rma2_phase2.py:119-159`).
- CLAIM: strong lateral and yaw tracking, forward speed saturates near 2.5 m/s, no stairs, 0/63 gate failures
  (`README.md:9,23-27,144-151`, `results/RESULTS.md:16`). FACT: `policy/auto8_it1200/gate/gate.json` backs the
  0/63 figure and shows fwd3 -> 2.53, fwd4..6 -> 2.49-2.74 m/s, fwd7 falls (tilt 180).
- FACT: the repo cannot rebuild `final.pt` as shipped: `scripts/eval_policy_dhav1w.py` is imported by the export path
  (`analysis/envsuite_cpg_policy.py:14`) and by the gate (`scripts/gate_score.py:75`) but is not in the repo; the
  iteration-1200 phase-1 checkpoint was also not kept (`README.md:149-150`).
- For S4 this is a low-speed lateral/yaw specialist. It is not a dash policy: the 100 m dash part of the final score
  is out of its reach (CLAIM: saturates near 2.5 m/s; FACT: gate fwd4-fwd6 vx 2.49-2.74).

## 2. Map of the repo

Build path of the deployed file (FACT):
1. `reproduce.sh:12-25` runs `scripts/run_stage.py configs/<stage>.json` for c1_selfcoll -> c2_strong -> c4_lateral -> auto8.
2. `scripts/run_stage.py:41-43` phase 1: `scripts/train_rma9.py` (registers `rma6/task_rma9.py`, then runs `scripts/mjlab/train.py`).
3. `scripts/run_stage.py:49-50` phase 2: `scripts/train_rma9_phase2.py` -> `scripts/train_rma2_phase2.py`.
4. `scripts/run_stage.py:53` export: `scripts/export_rma_torchscript.py <out> --ramp 0`, which loads the phase-2 checkpoint
   through `analysis/envsuite_cpg_policy.py:17-39` -> `eval_policy_dhav1w.build_runtime` (missing file).
5. `scripts/run_stage.py:57-58` optional gate: `scripts/gate_score.py`.

Train-side definitions (FACT): task `organisers-Mjlab-Velocity-RMA9-Dhav1w` = `rma9_env_cfg.py` built on
`rma7_env_cfg.py` -> `rma4_env_cfg.py` -> `rma3_env_cfg.py(mode="reward")` -> `rma2_env_cfg.py` ->
`phase1_highspeed_env_cfg.py` -> `phase1_env_cfg.py`/`env_cfgs.py` (all under
`pulsar_loco/mjlab/tasks/velocity/config/dhav1w/`). Runner `rma4_rl_cfg.py` -> `rma2_rl_cfg.py`. Model
`pulsar_loco/mjlab/rl/rma2_model.py`. Action term with CPG `pulsar_loco/mjlab/tasks/velocity/mdp/rma4_actions.py`.
The fully resolved config that was used is dumped in `policy/auto8_it1200/env.yaml` and `agent.yaml`.

Evaluate (FACT): `scripts/gate_score.py` (63 cases), `scripts/eval_hs_dhav1w.sh` (calls the missing
`scripts/eval_policy_dhav1w.py` at lines 51 and 64), `scripts/sweep_robustness.py`, `scripts/analyze_best_model.py`,
`scripts/ckpt_sweep.py`, `third_party/envsuite/` (a copy of the team suite, MIT).

Dead or old (FACT unless noted): `rma6/action_term.py`, `rma6/adaptation.py` (76-d phase frame), `rma6/phase.py`,
`rma6/cpg.py`, `rma6/scheduler.py`, `rma6/rewards.py`, `rma6/symmetry.py`, `rma6/warmstart.py`, `rma6/task.py`,
`task_action.py`, `task_s2.py`, `task_rma7/8/10.py`; configs `rma_env_cfg.py`, `rma5_*`, `rma6_action_*`,
`rma8_env_cfg.py`, `rma10_env_cfg.py`; `pulsar_loco/mjlab/rl/rma_model.py`, `rma5_model.py`. None of these is on the
RMA9 import chain above (GUESS for some: I checked the imports of the chain files, not every dynamic import).
`configs/*.json` key `vx_max` (e.g. `configs/auto8.json:32`) is never read by `scripts/run_stage.py` (FACT: no match).

Checkpoints (FACT, file sizes from listing):
| File | What | Deployed? |
|---|---|---|
| `checkpoints/rma4_base_model_1999.pt` | phase-1 base, warm start of c1 (`configs/c1_selfcoll.json:22`) | no |
| `checkpoints/c1_selfcoll_model_1499.pt` | end of c1 | no |
| `checkpoints/c2_strong_model_799.pt` | end of c2 | no |
| `checkpoints/c4_lateral_model_999.pt` | end of c4, warm start of auto8 (`configs/auto8.json:27`) | no |
| `checkpoints/auto8_model_2249.pt` | end of auto8 (iteration 2249) | no; deployed is iteration 1200 |
| `policy/auto8_it1200/final.pt` | TorchScript export of auto8 it1200 + phase 2 | **yes** |

## 3. Deployed inference graph (FACT from TS dump unless marked)

Input: `obs[1,1500]`, term-major, oldest first, 25 frames. Blocks (from `rma2_model.py:21` and buffer indices):
| Block | Indices | Width | Scale / noise in training (`policy/auto8_it1200/env.yaml:452-620`, `deploy.yaml:246-307`) |
|---|---|---|---|
| velocity command (vx, vy, wz) | 0-74 | 3 | none |
| base angular velocity | 75-149 | 3 | x0.25, uniform +-0.2, obs delay 0-1 step |
| projected gravity | 150-224 | 3 | uniform +-0.05, delay 0-1 step |
| joint position rel. default, wheels zeroed, encoder-biased | 225-624 | 16 | uniform +-0.01, delay 0-1 step |
| joint velocity | 625-1024 | 16 | x0.05, uniform +-0.5, delay 0-1 step |
| last action | 1025-1424 | 16 | none |
| base-pose command (height, pitch, roll) | 1425-1499 | 3 | none |

No observation normaliser (`agent.yaml:28`, `net.actor.obs_normalizer` is `Identity`).

Step by step:
1. Reset detection (TS:20-32, `export_rma_torchscript.py:51-55`): `g = max|obs[150:153]-obs[222:225]|` (gravity,
   oldest vs newest frame), `q = max|obs[225:241]-obs[609:625]|` (joint pos, oldest vs newest). If `g+q == 0` the
   internal `step` buffer is set to 0. Time `t = step*0.02`. `step += 1` at the end (TS:95).
2. Adaptation module `phi` (TS:183-195; `rma2_model.py:130-176`): permute to frame-major `[1,25,60]`,
   Conv1d(60->32,k5,s2,p2)+ReLU, Conv1d(32->32,k5,s2,p2)+ReLU (25 -> 13 -> 7 steps, flatten 224),
   Linear 224-128 ReLU, 128-64 ReLU, 64-16 Tanh. Parameters 52,880 (computed from shapes).
3. Base policy (TS:33-38): newest frame (60 values via `current_frame_idx`) concatenated with the 16-d latent ->
   MLP 76-512-256-128-16, ELU. Parameters 205,712. Deterministic mean output; output clamped to +-100 (TS:38).
4. The privileged encoder `mu` (10-64-64-16, 5,904 params) and `std_param` (16) are also inside the file but unused at
   inference. Total stored parameters 264,512 (computed with `named_parameters`), used 258,592.
5. Target build (TS:39-41): `tg = default*is_pos + act*scale`. Scales: hip 0.125, thigh 0.25, calf 0.25, wheel 5.0
   (buffer `scale`). Defaults: front thigh 0.65, front calf -1.44, rear thigh 0.87, rear calf -1.37528, hips 0.
6. CPG overlay (TS:39-90; same formula as training `rma4_actions.py:21-48`), `v = obs[72]` = newest commanded vx:
   - `gate = clamp((v-3.0)/0.6, 0, 1)` (on above 3.0, full at 3.6, no hysteresis).
   - `f = clamp(1.5 + 0.4(v-3.0), 1.5, 4.0)` Hz; `phase = phi0 + 2*pi*f*t mod 2pi`, with phi0 = 0 (FL, RR) and pi (FR, RL): trot.
   - thigh add `gate * clamp(0.15+0.10*max(v-3,0), 0, 0.50) * sin(phase)` rad;
     calf add `gate * clamp(0.10+0.08*max(v-3,0), 0, 0.35) * sin(phase+0.20)` rad.
7. Clip (TS:91): legs unbounded (`lo/hi = +-inf`), wheels +-36 rad/s.
8. Re-encode to the action contract (TS:92-94): position `(tg-default)/scale`, wheel `tg/scale`. The evaluator then
   applies `default + scale*a` again (`MODEL_CARD.md:35-38`).
- The soft-start ramp code exists but was exported with `--ramp 0` (`run_stage.py:53`), so it is traced out.
- State kept between calls: only `step`. Reset is detected only from the observation, see bug B2.
- No mode switch, no second network. The CPG gate is the only command-dependent switch.

## 4. Training

- Algorithm (FACT): RMA two-phase. Phase 1 PPO (rsl-rl-lib 5.4.0) with actor = `pi(current frame, mu(e_t))`
  (`rma2_model.py:47-127`); critic MLP 512-256-128 on the `critic` group (`agent.yaml:41-53`).
- PPO hyperparameters for auto8 (FACT `agent.yaml:1-70`): seed 42, 24 steps/env, 2250 iterations, 2048 envs
  (`configs/auto8.json:29`), 5 epochs, 8 minibatches, lr 1.5e-4 adaptive (desired_kl 0.01), gamma 0.99, lambda 0.95,
  entropy 0.006, clip 0.2, value coef 1.0 with clipped value loss, max grad norm 1.0, Gaussian scalar std init 1.0,
  range [1e-6, 4.0], `clip_actions` 100.
- Privileged vector e_t, 10-d (FACT `observations.py:140-174`): 8 payload/mass/CoM/inertia values, wheel friction/1.5,
  motor-gain deviation/0.1. Not in e_t: delays, kd, joint friction, damping, armature, voltage, torque constant,
  terrain. The latent can only encode the first group; the rest must be handled by robustness.
- Critic inputs: the `critic` observation group (not dumped in detail here; `env.yaml` lines 620-1007 contain it).
  It includes a `terrain_scan` ray sensor (`env.yaml` sensors section) — GUESS that the critic sees height scan, since
  `rma2_env_cfg.py:212-214` swaps the critic `height_scan` function.
- Phase 2 (FACT `train_rma2_phase2.py`): on-policy rollouts with actions from `pi(current, phi(history))`
  (lines 123-133), MSE to `mu(e_t)` (line 144), Adam lr 1e-3, 4 epochs, batch 4096, 48 steps/iter, grad clip 1.0,
  seed 42, 300 iterations, 512 envs (`configs/auto8.json:33-34`).
- Stages and warm starts (FACT `configs/*.json`, `reproduce.sh`): rma4 base 2000 it (shipped checkpoint, its own
  training config is not in `configs/`) -> c1 1500 it (lr 3e-4, ent 0.003) -> c2 800 it (lr 1.5e-4) -> c4 1000 it
  (ent 0.006) -> auto8 2250 it, deployed at it 1200. Warm start copies actor and critic weights and resets the step
  counter (`rma2_rl_cfg.py:38-99`).
- Simulator (FACT `env.yaml:2081-2105`, `deploy.yaml:308-310`): MuJoCo-Warp, timestep 0.005 s, decimation 4 (50 Hz),
  implicitfast, elliptic cone, impratio 10, Newton 10 iterations, episode 14 s (`env.yaml:2131`).
- Actuators (FACT `env.yaml` scene section, about lines 195-248 of the filtered dump): hip/thigh kp 40, kd 1, effort 40,
  no-load 19.0315 rad/s; calf kp 40, kd 1, effort 80, no-load 9.51575 rad/s; wheels velocity loop kd 0.5, effort 14,
  no-load 45 rad/s; armature 0.013841 (legs), 0.01 (wheels). These match the organiser numbers in `deploy.yaml`.
  The wheel torque-speed curve is the DC-motor line from these values (the class is the mjlab DC motor actuator,
  GUESS from the `saturation_effort`/`velocity_limit` fields). Wheel command clip 36 rad/s (`rma3_env_cfg.py:39,62`).
- Delays (FACT `rma9_env_cfg.py:84-97`): actuator command delay 0-8 substeps (0-40 ms) legs, 0-4 (0-20 ms) wheels;
  observation delay 0-1 policy step on gyro, gravity, joint pos, joint vel.

## 5. Rewards

`scale_rewards_by_dt: true` (`env.yaml:3169`), so every weight below is multiplied by dt = 0.02 per step
(GUESS on mjlab semantics: the flag name and value are FACT, the multiplication is how mjlab documents it).
Weights are the resolved values in `env.yaml:2132-3040`. "cmd" = twist command, `v` = base-frame velocity.

| Term (env.yaml line) | Formula (source) | Weight | Gate / note |
|---|---|---|---|
| track_lin_vel_x (2133) | exp(-((cx-vx)/s)^2), s = clip(k|cx|, 0.1, 1.8), k = 0.4 or curriculum band k (`rewards.py:402-427,377-399`) | +2.0 | — |
| track_lin_vel_x_lin (2141) | clamp(1-|cx-vx|/5, 0, 1) (`rewards.py:727-751`) | +0.3 | — |
| track_lin_vel_y_lin (2147) | clamp(1-|cy-vy|/2.5, 0, 1) (`rewards.py:770-790`) | +0.9 | x3 by R9_VY_W |
| track_lin_vel_y (2153) | exp(-((cy-vy)/s)^2), s = clip(0.4|cy|, 0.1, 0.6) (`rewards.py:430-453`) | +4.5 | x3 by R9_VY_W (`rma9_env_cfg.py:49-52`) |
| track_avg_lin_vel_xy (2161) | exp of per-cmd error of a 1 s EMA of v_xy (`rewards.py:314-348`) | +0.5 | EMA restarts on command change |
| track_ang_vel_z (2170) | exp(-(cwz-wz)^2/s^2), s = clip(0.4|cwz|, 0.1, 0.6) (`rewards.py:351-374`) | +5.0 | x2.5 by R9_WZ_W |
| lin_vel_z (2178) | vz^2, no clamp (`go2_parity_rewards.py:112-128`) | -1.0 | — |
| ang_vel_xy (2182) | wx^2+wy^2, no clamp (`go2_parity_rewards.py:131-146`) | -0.05 | — |
| flat_orientation (2186) | orientation error vs commanded pitch/roll, terrain-relative (`rewards.py:838-...`); sensor list empty so gravity-referenced | -2.0 | — |
| base_height (2193) | (z - (0.44049 + cmd_h))^2 x clamp(-g_z,0,0.7)/0.7, world z (`rewards.py:642-705`) | -3.0 | absolute z: wrong on slopes/rough (GUESS) |
| joint_torques (2199) | sum tau^2 over legs (`go2_parity_rewards.py:157-160`) | -2e-5 | — |
| action_rate (2259) | sum (a_t-a_{t-1})^2, leg terms (`rewards.py:1307-1328`) | -0.04 | — |
| smoothness (2268) | sum (a_t-2a_{t-1}+a_{t-2})^2, legs (`rewards.py:1331-1355`) | -0.02 | — |
| wheel_action_rate (2277) | same, wheel terms | -0.005 | — |
| wheel_action_smoothness (2286) | same, wheel terms | -0.0025 | — |
| wheel_air_dwell (2295), wheel_contact_cycles (2306), joint_pos_penalty (2376) | — | 0.0 | disabled |
| soft_landing (2311) | sum peak contact force at first contact, no clamp (`go2_parity_rewards.py:733-752`) | -0.002 | |cmd|>0.12 |
| joint_deviation_hip (2318) | sum |q_hip - q0| (`go2_parity_rewards.py:515-518`) | -0.5 | — |
| stand_still (2440) | sum |q-q0| legs (`go2_parity_rewards.py:641-666`) | -2.0 | cmd<0.1 and measured<0.1 and upright |
| no_command_motion (2503) | |v_xy|^2 + wz^2 (+ wheel speed) (`rewards.py:68-...`) | -0.02 | |cmd|<0.1 |
| directional_progress (2563) | high-water-mark progress along commanded direction, rate cap 4.5 m/s (`go2_parity_rewards.py:920-...`) | +0.3 | |cmd|>0.1 |
| off_direction (2570) | clamp(back + 0.5 side, max 1.5), dead zone 0.1 (`go2_parity_rewards.py:1188-1226`) | -0.5 | |cmd|>0.1 |
| ground_reaction_force_moving (2579) | sum max(0, |F|-100)^2, excess capped 150 (`rewards.py:1545-1593`) | -2e-5 | moving |
| cost_of_transport (2588) | sum max(0, tau*w) / (m g max(|v|,0.3)) (`rewards.py:477-511`) | -0.005 | moving |
| overspeed (2595) | max(0, |v_xy| - |c_xy| - 0.5)^2 (`rewards.py:2097-2118`) | -2.0 | moving |
| wheel_track_width (2602) | max(0, 0.28 - min(front,rear L-R separation))^2 (`rewards.py:2121-2148`) | -60 | R9_TRACK_W, SEP |
| wheel_air_dwell_speed (2607) | wheel air dwell x (1-0.9 gate(v=3..3.6)) (`rma3_rewards.py:186-198`) | -1.0 | fades in gallop lane |
| joint_pos_penalty_speed (2618) | L2 leg pose error, x5 when standing, x(1-0.7 gate) (`rma3_rewards.py:201-217`) | -0.5 | — |
| leg_sweep (2685) | gate x upright x clamp(EMA(a_x - 9.81 g_x)/3, 0, 1) (`rma3_rewards.py:45-77`) | +0.5 | cmd vx 3..3.6 |
| diagonal_trot (2694) | exp sync/async of air and contact times (`rma3_rewards.py:80-109`) | +0.3 | cmd vx 3..3.6 |
| diagonal_flight (2704) | 0.5 per diagonal pair airborne > 0.02 s (`rma3_rewards.py:112-128`) | +0.15 | cmd vx 3..3.6 |
| wheel_speed_reserve (2713) | sum over loaded wheels clamp((|w|-34.5)/1.5,0,1)^2 (`rma3_rewards.py:131-154`) | -0.08 | — |
| joint_limit_margin (2775) | calf soft barrier, 0.05 rad margin, quadratic (`rma3_rewards.py:157-183`) | -50 | — |
| torque_reserve (2834) | sum ((u-0.9)/0.1)^2, u = |tau|/directional bound (`rewards.py:536-567`) | -0.05 | — |
| joint_velocity_reserve (2892) | sum (clamp((|w|/w_nl-0.85)/0.15, 0, 1))^2 (`rewards.py:570-617`) | -0.02 | — |
| com_margin_low_speed (2951) | CoM outside support polygon (`rma3_rewards.py:220-236`) | -2.0 | off in gallop lane |
| torque_over_80 (3019) | sum clamp(|tau|/(0.8 tau_avail(qd)) - 1, 0, 3), tau_avail = Tmax(1-|qd|/w_nl) (`rma6_rewards.py:15-21`) | -0.4 | R7_TORQUE_W |
| stand_hip_pose (3023) | sum |q_hip - q0| when |cmd|<0.1 (`rma6_rewards.py:33-44`) | -3.0 | command-only gate |
| straight_hold (3027) | vy^2 + 0.5 wz^2 when |cx|>1, |cy|,|cwz|<0.05 (`rma6_rewards.py:24-30`) | -0.5 | — |
| termination_penalty (3031) | 1 on non-timeout termination (`go2_parity_rewards.py:302-304`) | -3.0 | — |
| self_collisions (3035) | mjlab `self_collision_cost`, force threshold 1 N (formula not in repo) | -6.0 | — |

Terminations (FACT `env.yaml:3041-3072`): time-out 14 s; trunk-ground contact > 1 N; bad root state
(|w| > 20 rad/s, |v| > 12 m/s, joint vel > 300 rad/s, non-finite; `terminations.py:18-72`); NaN; leg crossing
(front or rear wheel L-R separation < 0.15 m, `terminations.py:75-96`); any self-collision > 1 N (`rma6_rewards.py:47-54`).

Fights, gaming and scale (derived from the formulas; no measured per-term logs are in the repo):
- Scale (derived, per second before dt): the six tracking terms sum to at most 13.2 (2.0+0.3+0.9+4.5+0.5+5.0).
  `torque_over_80` can reach 0.4 x 16 x 3 = 19.2. `wheel_track_width` at the 0.15 m crossing limit is
  60 x 0.13^2 = 1.01. `joint_limit_margin` grows fast past 0.05 rad (50 x 0.1^2 = 0.5 at 0.1 rad past the margin).
  So a torque-gate violation can outweigh all tracking reward. This is the main brake on forward speed (GUESS that it
  explains the 2.5 m/s saturation; the README offers no cause).
- `termination_penalty` -3.0 x dt = -0.06 per termination, while a full episode of tracking is worth up to about
  13.2 x 14 s = 185 (derived). The explicit penalty is negligible; the real cost of dying is lost future reward.
- Lateral weight is 3x and yaw 2.5x (`configs/auto8.json:23-24`): forward tracking is the weakest term
  (x 2.0 + 0.3), which fits the speed ceiling. Speed vs posture: `base_height` -3, `flat_orientation` -2,
  `joint_pos_penalty_speed`, `joint_deviation_hip` -0.5 all push toward the stand pose that limits stride.
- Gaming: `stand_hip_pose` (-3) and `stand_still` (-2) at |cmd| < 0.1 reward freezing the legs; with
  `rel_standing_envs` 0.2 and `rel_lowspeed_envs` 0.35 (`env.yaml:3082,3108`) more than half of the envs see slow or
  zero commands. `overspeed` uses |v_xy| vs |c_xy|, so a yaw-only command (c_xy = 0) is gated off and does not
  punish drift (FACT `rewards.py:2116`).
- Unclamped squares: `lin_vel_z`, `ang_vel_xy`, `soft_landing` have no caps in this config (FACT: no `max_*` params in
  `env.yaml:2178-2185,2311-2317`). The docstrings themselves record spikes of -3.7, -3.0 and -6.2 per step
  (`go2_parity_rewards.py:119-121,138-140,747-748`). The `_clamp_unbounded_penalties` helper the docstrings mention
  (`rewards.py:605,1583`) is not defined anywhere in the repo (FACT: grep).
- The gallop-lane terms (leg_sweep, diagonal_trot, diagonal_flight) only turn on at commanded vx 3.0-3.6 m/s; with
  `configs/auto8.json:32` vx_max 3.5 unused and the speed curriculum capped by tracking ratio, these terms see few
  samples (GUESS: the curriculum log is not in the repo, so the final cap is unknown).

## 6. Domain randomisation and curriculum

All FACT from `policy/auto8_it1200/env.yaml:1205-2079` and `rma9_env_cfg.py:70-113` unless marked.
| Parameter | Range | Mode |
|---|---|---|
| Wheel friction (shared per env) | 0.04-1.5 abs | startup (once per env for the whole run) |
| Base payload / inertia (`pseudo_inertia_with_zero_frac`) | alpha -0.0735..0.4309, CoM x,y +-0.07 m, z -0.03..+0.14 m; 20 % of envs fixed at nominal | interval 4-6 s, global time |
| Payload in kg | CLAIM -1..12 kg (`README.md:123`); the alpha-to-kg mapping is inside mjlab, not in the repo | — |
| Motor gain (kp, kd, effort) | 0.9-1.1; voltage 0.85-1.05 (saturation and no-load speed); torque const 0.9-1.1; wheel loop 0.7-1.3 | startup (`domain_randomization.py:221-314`) |
| kd | x0.75-1.25 (kp_range 1.0-1.0) | startup |
| Joint friction | hip/thigh 0.05-0.4 N m, calf 0.1-0.8 N m, wheels 0.04-0.4 N m ("rolling resistance") | startup |
| Joint damping | x0.5-2.0 legs | startup |
| Armature | x0.8-1.2 | startup |
| Link mass | x0.9-1.1 legs and wheels | startup |
| Wheel radius | x0.98-1.02 | startup |
| Encoder bias | +-0.015 rad | startup |
| Pushes | set base velocity x,y +-1.2 m/s, z +-0.4, roll/pitch +-0.52, yaw +-1.0 rad/s, every 1-1.5 s | interval |
| Command delay | legs 0-40 ms, wheels 0-20 ms | per env |
| Obs delay | 0-20 ms (0-1 step), per term | per env |
| Obs noise | see section 3 table | per step |
| Terrain | flat 0.30, random rough 0.40 (noise 0.005-0.10 m), pyramid slope 0.15, inverted 0.15, slope 0-0.4663; 20x10 tiles, curriculum, start level <= 4 | — |
| Commands | vx starts -1..2.5, cap raised by tracking ratio up to 6.0 (`rma6_curriculum.py:6-36`); vy +-1.0, wz +-1.5; resample every 7 s; 20 % standing, 35 % low-speed 0.15-0.5, 5 % at-cap, 5 % probe | — |
| Base-pose command | height -0.3..+0.05, pitch +-0.3, roll +-0.2, resample 10 s | — |

Notes:
- 250 N for 0.1 s on 22.9 kg is 25 N s / 22.9 kg = 1.09 m/s (derived), inside the +-1.2 m/s push. FACT: but the push
  is a velocity set, not a force, and it is applied every 1-1.5 s in random directions.
- Slope: README says "slopes to 26.7 deg" (`README.md:126`). 0.4663 read as radians is 26.7 deg; read as a gradient it is
  25.0 deg. GUESS: which one mjlab uses is not in the repo.
- Possible DR interaction (GUESS, needs the mjlab source): `motor_gain` scales kp and kd at startup, then `dr_kd`
  calls `pd_gains` with kp_range (1.0, 1.0). If `pd_gains` scales from the default gains, it overwrites the motor-gain kp
  spread back to nominal, while e_t[9] still reports the gain as randomised (`observations.py:169-173`).
- Not randomised but needed for the rules: soft ground (grass, mud, sand, sinkage) — none; only rigid friction.
  Torsional/rolling friction is emulated by joint friction (`rma9_env_cfg.py:76-78`); IMU bias not modelled
  (`gate.json` "untested"). Startup-mode friction means a single env never sees friction change within or across
  episodes (FACT: mode startup) — fine for coverage with 2048 envs, but no friction step change is trained.
  No stairs in training (stairs removed `rma3_env_cfg.py:264`). No wheel torque curve other than the organiser's 14 N m line.

## 7. Evaluation evidence

- Gate (FACT `policy/auto8_it1200/gate/gate.json`): 63 cases, 0 failures, one rollout per case, 8 s default
  (`scripts/gate_score.py:34`), no seed list in the JSON. Cases: fwd -1..3 (fwd4-7 reported, not counted), lat +-0.5/1,
  yaw +-0.5/1/1.5, 2 combos, uneven 0.02-0.1 m, stairs 0.08 m, payload 0/6/12 kg, CoM +-0.07 m with 10 kg, friction
  0.04/0.1/0.3/1.5, obs delay 20 ms, push 150/250/270 N for 0.1 s at 1 m/s, and one-at-a-time hardware gaps.
- Numbers in the gate JSON (FACT): fwd0.5 -> 0.44, fwd3 -> 2.53, fwd4 -> 2.58 (torque 0.16 s, 1 self-collision),
  fwd5 -> 2.74, fwd6 -> 2.49 (15 self-collisions), fwd7 falls (tilt 180, 243 self-collisions). stairs0.08 -> vx 0.0
  (passes the gate because nothing fails, but makes no progress). fric0.04 -> 0.38 m/s. "max_reliable_speed": 0.0.
- `results/*/summary.csv` (FACT): flat 41 runs, uneven 17, stairs 17 (alive 0.956 on stairs). Matches README run counts.
- `results/sweep_auto8.md:1-3`: iteration 1200 0/63, 1500 0/63 (9/10 tracked), 1800 2/63. Each is one gate run.
- CLAIM vs logs: the README tracking table (`README.md:21-25`) is consistent with the gate JSON lat/yaw values. The
  "3-4 GPU-hours" and "64 minutes" (`MODEL_CARD.md:46`, `README.md:115`) have no logs in the repo (`logs/` is
  gitignored, `.gitignore:4`).
- Organiser settings: the gate uses `third_party/envsuite` and the missing `eval_policy_dhav1w.py` /
  `sim2sim_mujoco_dhav1w.py` driver with `actuator_model="auto"` (`analysis/envsuite_cpg_policy.py:25`). The README
  itself says the official suite was not installed (`results/RESULTS.md:31`). So the tests are at the team suite's
  settings, not confirmed organiser ones. Push cases record no tilt or torque fields (gate JSON push rows).
- Sample sizes are 1 rollout per condition. No seed spread, no confidence intervals.

## 8. Rule check

- Single policy: one MLP + one adaptation module. The only switch is the CPG overlay gate at commanded vx 3.0-3.6 m/s
  (section 3, item 6). That is a hand-written prior inside one TorchScript file, not a policy switch (FACT).
- Gains / model / interface: deploy.yaml gains are the organiser ones (kp 40, kd 1, wheel kd 0.5; `deploy.yaml:143-176`);
  the output is 16 actions in the standard contract. Training DR changes kp/kd, which is allowed.
- Detecting the evaluation: no. The reset detector reads only the observation (bit-identical first and last frame).
  It depends on the runner back-filling the history at reset, which is part of the declared contract
  (`deploy.yaml:314`).
- Reproducibility: NOT reproducible as shipped (FACT):
  - `scripts/eval_policy_dhav1w.py` is missing, so export (`export_rma_torchscript.py:13,16` via `envsuite_cpg_policy.py:14`),
    gate, live viewer and eval script all fail on import.
  - The iteration-1200 phase-1 checkpoint is not shipped (`README.md:149-150`); only iteration 2249.
  - The rma4 base training config is not in `configs/`.
  - No training logs. GPU nondeterminism is acknowledged (`README.md:151`).
- External code and licences (FACT): mjlab Apache-2.0, rsl_rl BSD-3, MuJoCo/Warp Apache-2.0 (`licenses/README.md:16-26`);
  `third_party/envsuite` MIT; robot description under a non-commercial licence (`NOTICE:4-13`). Papers: RMA is named in
  docstrings and the README; arXiv:2506.05516 cited in `rewards.py:1315`. No paper list in the README.
- Note for our team: file and package names contain "pulsar" (`pulsar_loco/`, `NOTICE:1`). Our memory rule forbids
  that word in org repos; reuse would need renaming.

## 9. Bugs and risks (files that build or train the deployed policy)

B1. **Export cannot run** — `analysis/envsuite_cpg_policy.py:14` imports `eval_policy_dhav1w`, absent from the repo.
`scripts/export_rma_torchscript.py:16` builds the policy through it. Scenario: `bash reproduce.sh auto8` trains for
an hour, then fails at the export step with ModuleNotFoundError. Severity: blocks reproducibility.

B2. **Reset detection depends on back-fill and on noise** — TS:20-32 / `export_rma_torchscript.py:51-55`.
(a) If a runner zero-fills the history instead of back-filling (or keeps the old history), the oldest frame is not
equal to the newest, `step` never resets and keeps counting from the previous episode. Effect: CPG phase starts
mid-cycle on the next run; only matters above 3 m/s command. (b) Mid-run false reset: in a noise-free sim,
standing still for 25 frames gives identical gravity and joint frames, so `step` is reset every tick. Harmless below
3 m/s, but if a driver holds vx >= 3 m/s while blocked (wheels stalled against something), the CPG freezes at phase
pi/0. (c) `torch.max` runs over the whole batch (TS:24,29), so batch > 1 shares one reset flag. Deploy is batch 1.

B3. **CPG phase is not integrated** — `rma4_actions.py:31-32` (training) and TS:63-64 (deploy):
`phase = phi0 + 2*pi*f(v)*t` with `t` = time since episode start. When the command changes, f changes and the phase
jumps by 2*pi*delta_f*t. Worked example: at t = 10 s, a stick change of 0.1 m/s (delta_f = 0.04 Hz) jumps the phase by
2*pi*0.04*10 = 2.5 rad in one tick; the thigh target jumps by up to 2 x 0.16 rad (derived). Train and deploy match,
so it is not a mismatch, but it is a real bug that grows with episode length. Our final run is longer than the 14 s
training episodes (100 m at 2.5 m/s is 40 s), so `t` at deploy exceeds anything trained (`env.yaml:2131`).

B4. **No hysteresis on the CPG gate** — TS:43-49: gate = clamp((v-3)/0.6). A stick hovering at 3.0 m/s toggles the
overlay amplitude continuously. Low risk (amplitude is small near 3.0), but no dead band.

B5. **Wheel clip 36 vs 45 rad/s** — `rma3_env_cfg.py:39,62` and buffers `lo/hi = +-36`. 36 rad/s x 0.086 m = 3.1 m/s
(derived). The policy can never command wheels to the organiser 45 rad/s limit, so the deployed policy has a hard
3.1 m/s rolling ceiling unless the legs propel it. This fits the measured 2.5-2.7 m/s saturation (GUESS for the link).

B6. **Unused config knob** — `configs/auto8.json:32` `vx_max: 3.5` is never read (`scripts/run_stage.py` has no
reference). The README states commands clip at vx 3.5 (`README.md:89`) and the gate uses `vx_max` 3.5 (gate JSON),
but training's command range is set only by the curriculum (`rma6_curriculum.py:34`). Scenario: someone edits
vx_max to 5 and expects training to change; nothing changes.

B7. **Unbounded penalty terms** — `lin_vel_z`, `ang_vel_xy`, `soft_landing` without caps in `env.yaml:2178-2185,2311-2317`;
the code's own docstrings record 70-160x spikes (`go2_parity_rewards.py:119-121,138-140,747-748`). Value-loss spikes
are likely after pushes every 1-1.5 s (GUESS: no logs).

B8. **torque_over_80 assumes the joint order of `qfrc_actuator`** — `rma6_rewards.py:19` takes the last 16 columns and
pairs them with `robot.joint_names` limits (`rma6_rewards.py:9-12`). If qfrc_actuator is per-entity with only 16
joints this is fine; if it includes the 6 free-joint DoF first, the slice is also fine. It breaks only if the order of
joint names differs from qfrc order (GUESS: low risk, not verified without mjlab).

B9. **Train/deploy obs check** — FACT: the export uses `current_frame_idx` and `frame_idx` buffers copied from the
trained modules (TS buffers), and the term order in `rma2_model.py:21` matches `deploy.yaml:246-307`. I found no
order or scale mismatch. The wheel position slots are zeroed in training (`observations.py:177-200`); the deploy
contract must also send zeros there (`deploy.yaml:276` func `safe_joint_pos_rel_without_wheel`).

B10. **Latency on a Pi** — about 259k used weights, two small convs and four linears (derived). GUESS well under 5 ms on
a Pi 4 core; not measured in the repo.

## 10. Sim-to-real

Present (FACT): observation noise (section 3), observation delay 0-20 ms, command delay 0-40/0-20 ms, encoder bias
+-0.015 rad, kp/kd/voltage/torque-constant/wheel-loop spread, joint friction/damping/armature, link mass, wheel radius,
friction 0.04-1.5, payload and CoM changing every 4-6 s, velocity pushes every 1-1.5 s, rough terrain to 10 cm and slopes.
This is one of the broader DR sets in our team repos.

Missing for a 100 m dash from standing on grass:
- Speed: the policy does not exceed about 2.7 m/s in its own gate (gate JSON fwd4-fwd6). The dash needs far more.
- Soft ground: no compliant or sinking contact, no grass/mud/sand model; only rigid friction.
- Wheel motor model: organiser DC line only (14 N m); no measured real wheel curve, no thermal or battery sag beyond
  the voltage factor.
- Episode length 14 s vs a 40+ s run at its speed (bug B3).
- No hardware runs (`README.md:152`).

## 11. What S4 can reuse and what to avoid

Reuse:
1. **The DR set of `rma9_env_cfg.py:70-113` plus `rma3_env_cfg.py:134-143`** (delays split legs/wheels, per-term obs
   delay, joint friction/damping/armature, wheel radius, rolling resistance as wheel friction, voltage and torque-constant
   factors, interval payload/CoM with a fixed nominal share). It matches the benchmark gaps one by one and is cheap.
2. **Gate-aligned safety terms**: `torque_over_80` (`rma6_rewards.py:15-21`, matches the 80 % torque gate),
   self-collision cost + termination (`rma9_env_cfg.py:35-47`), leg-crossing termination and track-width penalty
   (`terminations.py:75-96`, `rewards.py:2121-2148`). These directly target the zero-falls / zero-leg-hits rule.
3. **Lateral and yaw tracking recipe**: per-command std exp kernels plus linear kernels (`rewards.py:351-453,727-790`)
   with vy x3 and yaw x2.5 gave the best lateral numbers seen in the team (CLAIM backed by gate JSON).
4. **Performance-gated speed curriculum that counts falls** (`rma6_curriculum.py:6-36`): the cap rises only when completed
   episodes track and falls count as zero. Useful for S4's speed stage.
5. **RMA adaptation CNN** (`rma2_model.py:130-176`, 52,880 params) as one baseline estimator. Note our S2 guesser
   already plays this role; this is a small reference point.

Avoid:
1. **Non-integrated CPG phase** (`rma4_actions.py:31-32`): integrate phase per step (theta += 2 pi f dt) and store it.
2. **Observation-equality reset detection** (TS:20-32): use an explicit reset or a robust reset signal and test it
   with zero-filled and back-filled histories.
3. **Wheel command clip at 36 rad/s** if S4 wants the dash: it caps rolling at 3.1 m/s.
4. **Reward scale imbalance**: `torque_over_80` (up to 19.2/s) can dwarf tracking (13.2/s max). If S4 uses it, cap it or
   pair it with S3 command limits so the policy is not taught to stop trying to go fast.
5. **Unclamped vz, w_xy, landing-force penalties**; clamp them.
6. **Unused config fields** (`vx_max`) and a build path that imports files outside the repo.
7. **Training episodes shorter than the real run** (14 s); S4 should train at least the length of a 100 m attempt.

## 12. Coverage statement

Read fully, line by line:
- `scripts/export_rma_torchscript.py`, `scripts/run_stage.py`, `scripts/train_rma9.py`, `scripts/train_rma9_phase2.py`,
  `scripts/train_rma2_phase2.py`, `analysis/envsuite_cpg_policy.py`, `reproduce.sh`.
- `pulsar_loco/mjlab/rl/rma2_model.py`, `pulsar_loco/mjlab/tasks/velocity/mdp/rma4_actions.py`,
  `rma6_rewards.py`, `rma6_curriculum.py`, `rma3_rewards.py` (lines 25-236).
- `pulsar_loco/mjlab/tasks/velocity/config/dhav1w/rma9_env_cfg.py`, `rma7_env_cfg.py`, `rma4_env_cfg.py`,
  `rma4_rl_cfg.py`, `rma3_env_cfg.py`, `rma2_env_cfg.py`, `rma2_rl_cfg.py` (lines 1-140).
- All of `rma6/` (to establish it is dead code for RMA9).
- `configs/*.json`, `policy/auto8_it1200/spec.json`, `agent.yaml`, `deploy.yaml` (lines 180-420),
  `README.md`, `MODEL_CARD.md` (identical to the copy in `policy/`), `NOTICE`, `licenses/README.md`,
  `results/RESULTS.md`, `results/sweep_auto8.md`, `results/*/summary.csv`, `pyproject.toml`, `.gitignore`.
- The TorchScript `final.pt`: full code, all buffers, all parameter shapes.

Read in part (the functions used by the deployed config only):
- `pulsar_loco/mjlab/tasks/velocity/mdp/rewards.py` (lines 1-110, 280-705, 708-900, 1300-1360, 1545-1600, 2090-2150).
- `go2_parity_rewards.py` (112-175, 300-310, 515-530, 641-700, 733-790, 920-990, 1188-1250).
- `terminations.py` (18-96), `observations.py` (140-200), `domain_randomization.py` (1-110, 215-314).
- `policy/auto8_it1200/env.yaml`: rewards, terminations, commands, curriculum, events, sim, actuators, terrain, actor
  observations (critic observations lines ~620-1007 skimmed only).
- `policy/auto8_it1200/gate/gate.json` (summary and all case rows), `scripts/gate_score.py` (grep of case builder and
  hooks), `scripts/mjlab/train.py` (grep of warm start, seed, delay hooks), `scripts/eval_hs_dhav1w.sh` (lines 1-30, 51, 64).

Not opened: `phase1_env_cfg.py`, `phase1_highspeed_env_cfg.py`, `env_cfgs.py` (their effect is captured by `env.yaml`),
`commands.py`, `curriculums.py`, `rma10_*`, `rma3_actions.py`, `rma3_metrics.py`, `rl_cfg.py`, `runner.py`,
`logging.py`, `rma_model.py`, `rma5_model.py`, other config files listed as dead in section 2, terrain generators,
`pulsar_loco/deploy/mjlab_writer.py` (only grepped), `scripts/_*.py`, `sim2sim_mujoco_dhav1w.py`,
`analyze_best_model.py`, `sweep_robustness.py`, `auto_loop.py`, `ckpt_sweep.py`, `live_cmd_viewer.py`,
`scripts/mjlab/eval_speed_sweep.py`, `play.py`, all of `third_party/envsuite/`, `results/*/runs.csv`, the PNG figures,
the `.pt` checkpoints in `checkpoints/` (not loaded), `uv.lock`, `requirements.txt`.

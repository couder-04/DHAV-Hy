# Review: sim2real-policy (Rudraneel, RMA follow-up) — read-only, from scratch

Reviewer: Claude (Opus), 29 Nov 2026. Repo copy: `scratchpad/s4_clean/sim2real-policy` (no git history).
Paths are relative to the repo root. Read-only Python was used to open checkpoints, TorchScripts
(`torch.jit.load`, `.code`) and result JSON files. Nothing was run in a simulator.

Labels: **FACT** = seen in code, config dumps, checkpoints or result files. **CLAIM** = only in README/report/
comments. **GUESS** = my inference.

Companion review: `claude/RMA.md`. Files that are byte-identical between the two repos are reviewed there and only
summarised here.

---

## 1. Summary

- FACT: Six RMA policies are shipped as **TorchScript** `models/<name>/final.pt` (`README.md:9,47`). All six have
  the same graph and the same 264,512 parameters (incl. unused `mu` and std). Default / newest: `r10k_it399`
  (`README.md:35`, `tools/live_viewer.py` default per `README.md:76`). I treat `r10k_it399` as "the deployed file"
  and note the others where they differ.
- FACT: Same architecture as the RMA repo: 25x60 history -> 1-D CNN `phi` -> z(16); MLP `pi([current 60, z])`
  512-256-128 -> 16. New: the CPG prior, the 36 rad/s wheel clip and a self-reset step clock are now **inside**
  the TorchScript (`scripts/export_rma_torchscript.py:141-170`).
- FACT: Lineage: `rma4_stability_2000` (from the RMA repo's stability run, shipped only as a checkpoint,
  `README.md:112`) -> c1 -> c2 -> c4 -> d1 (full DR) -> r10e -> r10f -> r10h -> r10j -> r10k
  (`recipes/stages/*.json`, `recipes/r10*.sh`). Each stage is 400–1500 PPO iterations.
- FACT (from `results/r10k_it399/suite_results.json`): team suite `envsuite` v1.2.2, score 61.3, 0 falls,
  max reliable speed 2.5 m/s, peak speed 2.89 m/s in `top_speed_fine`, gate **failed** (19 reasons). 100 m dash
  at 2.5 m/s: 1 of 3 runs completed, 2 of 3 left the lane (`termination_reason: lane_exit`, 2.5 m lateral).
- CLAIM vs FACT: README says r10k has "6 gate failures, 0 falls" (`README.md:21`). This is true only because the
  table excludes stairs **and the 100 m dash scenes** (`README.md:30`, `scripts/suite_cand.py:27-31`). The dash
  is the event that carries 60 % of the final score.
- FACT: The recipes cannot run from this repo: the export step imports `eval_policy_dhav1w`, which is not in the
  repo (`analysis/envsuite_cpg_policy.py:14`; `find` finds no such file).

## 2. Map of the repo

Deploy / export path (FACT):
- `recipes/common.sh:39-45` `finish` -> `scripts/suite_cand.py:53-64` -> phase 2
  (`scripts/train_rma10_phase2.py` -> `scripts/train_rma2_phase2.py`) -> `scripts/export_rma_torchscript.py`
  (wraps `analysis/envsuite_cpg_policy.py`) -> `export/final.pt` -> `envsuite run`.
- `scripts/train_rma2_phase2.py` is the RMA repo's `train_rma4_phase2.py` with only the default task and out
  name changed (diff: 3 lines).

Training (FACT):
- `recipes/common.sh:22-37` `stage` -> `scripts/train_rma10.py` (7-line wrapper that registers
  `rma6/task_rma10.py` and runs `scripts/mjlab/train.py`) or `scripts/train_rma9.py` for c1–d1.
- Env chain: `env_cfgs.py` -> `phase1_env_cfg.py` -> `phase1_highspeed_env_cfg.py` -> `rma2_env_cfg.py` ->
  `rma3_env_cfg.py` -> `rma4_env_cfg.py` (OLD version, without the RMA repo's four stability terms) ->
  `rma7_env_cfg.py` -> `rma9_env_cfg.py` -> `rma10_env_cfg.py`. Knobs come from env vars set by
  `recipes/stages/<stage>.json`.
- New reward/event modules: `mdp/rma6_rewards.py`, `mdp/rma6_curriculum.py`, `mdp/rma10_rewards.py`,
  `mdp/rma10_events.py`; LPF hook added to `mdp/rma4_actions.py:49-59`.

Evaluation (FACT): `tools/evaluate.sh` (team suite `envsuite`, cloned from `energy-dust/environments` at a
pinned commit, `tools/setup_envsuite.sh:7-8`); `results/<name>/{suite_results.json, metrics.json,
real_bench.json, torque_attribution.json, scenarios.csv}`; `report/report.tex|pdf`.

Dead / not on the shipped path (FACT by tracing imports): `rma6/` action-space CPG work (`action_term.py`, `cpg.py`,
`phase.py`, `scheduler.py`, `adaptation.py`, `symmetry.py`, `task.py`, `task_action.py`, `task_s2.py`,
`task_rma7.py`, `task_rma8.py`), `rma5_model.py`, `rma5_env_cfg.py`, `rma6_action_env_cfg.py`, `rma8_env_cfg.py`,
`train_rma6*.py`, `train_rma7*.py`, `train_rma8.py`, `play_rma6/7.py`, `sim2sim_mujoco_rma6.py`,
`eval_policy_rma6.py`, `auto_loop*.py`, `feasibility*.py`, `rma6_gait*.py`, `rma7_*.py`, `gate_score.py`,
`ckpt_sweep.py`. `eval_dash_turn.py`, `sweep_robustness.py`, `eval_pdf_parameters.py`, `eval_combined_dhav1w.py`,
`eval_rma_dhav1w.py` import the missing `eval_policy_dhav1w` and cannot run.

Checkpoints (FACT, via `torch.load` / `torch.jit.load`; each exported actor is bit-identical to its warm start,
checked with `torch.equal`):

| Model | TorchScript | Phase-1 parent (in `warmstarts/`) | Stage iters |
|---|---|---|---|
| `r10k_it399` | yes | `r10k_it399.pt` (iter 399) | 400 from r10j |
| `r10j_it499` | yes | `r10j_it499.pt` (iter 499) | 500 from r10h |
| `c4_r0` | yes | `c4_lateral_it999.pt` | 1000 from c2 |
| `r10e_it499` | yes | `r10e_it499.pt` | 500 from d1 |
| `d1_r0` | yes | `d1_full_dr_it1499.pt` | 1500 from c4 |
| `r10b_it400` | yes | `r10b_it400.pt` | stopped at 400 of 1800 (`README.md:111`) |

Also shipped: `c1_selfcoll_it1499`, `c2_strong_it799`, `r10a_it300`, `r10f_it499`, `r10h_it599`,
`rma4_stability_2000_it1999` (root; not equal to the RMA repo's `rma4_phase1_model_1998`, checked). Phase-2 `phi`
checkpoints are not shipped separately; they exist only inside each TorchScript.

## 3. Deployed inference graph (`models/r10k_it399/final.pt`, printed with `.code`)

Inputs: one tensor `obs[B, 1500]` = 25 frames x 60, term-major, oldest first (`deploy.yaml`, same layout as RMA:
command 3, gyro x0.25 3, projected gravity 3, joint pos rel (wheels 0) 16, joint vel x0.05 16, last action 16,
pose command 3). No normaliser (`agent.yaml` actor `obs_normalization: false`). The frame includes the 3-d pose
command (height, pitch, roll); the deploy side must feed it (GUESS: zeros = nominal).

Step by step (FACT, from `export_rma_torchscript.py:149-170` and the traced `.code`):
1. Episode-start detection: `g = max|obs[150:153] − obs[222:225]|` (gravity, oldest vs newest frame),
   `q = max|obs[225:241] − obs[609:625]|` (joint pos, oldest vs newest). If `g + q == 0` the buffer `step` is
   zeroed (`:150-153`). `t = step x 0.02`.
2. `z = phi(obs)`: permute to [B,25,60], Conv1d(60->32,k5,s2,p2)+ReLU, Conv1d(32->32,k5,s2,p2)+ReLU, flatten 224,
   Linear 224->128 ReLU ->64 ReLU ->16 Tanh. 52,880 params.
3. `act = clamp(pi([newest frame 60, z]), −100, 100)`; pi = 76->512->256->128->16 ELU, 205,712 params.
4. Soft-start ramp: not in the traced graph (exported with `--ramp 0`, `suite_cand.py:61`). FACT from `.code`.
5. Targets: `tg = default·is_pos + act·scale` (scale hip 0.125, thigh/calf 0.25, wheel 5.0; defaults thigh
   0.65/0.87, calf −1.44/−1.3753).
6. CPG on thigh/calf, using `v = obs[:, 72]` (newest vx command): `gate = clip((v − 3.0)/0.6, 0, 1)`,
   `f = clip(1.5 + 0.4(v − 3), 1.5, 4.0)`, `phase = (offset + 2π f t) mod 2π`, offsets FL=RR=0, FR=RL=π,
   thigh amp `min(0.15 + 0.1·max(v−3,0), 0.5)`, calf amp `min(0.1 + 0.08·max(v−3,0), 0.35)` with 0.2 rad lag
   (buffers `cp`, `cc`). For `r10b_it400` the gate is 1.2 -> 2.0 m/s (buffer `cp` column 0–1).
7. Clip `tg` to `[lo, hi]`: legs ±inf, wheels ±36 rad/s.
8. Output `a_out = (tg − default)/scale` for legs, `tg/scale` for wheels, so the standard contract
   `default + scale·a_out` gives the intended target. `step += 1`.

State between calls: `step` buffer, shape (1,) — one counter for the whole batch (FACT). Reset is detected only by
bit-identical first/last frames, which relies on the evaluator back-filling the history at reset.

Total params 264,512 (FACT). Latency on a Pi: not measured; GUESS: small (<1 ms class) at this size.

## 4. Training

Algorithm (FACT): same two-phase RMA as the RMA repo (PPO phase 1 with `mu(e_t)`; phase-2 MSE of `phi(history)` to
`mu(e_t)` while acting with `phi`), runner `RMA4Runner` = `RMA2Runner` (`rma6/task_rma10.py:3-5`,
`rma4_rl_cfg.py`).

Hyperparameters (FACT, `models/r10k_it399/agent.yaml`, `recipes/r10k_it399.sh:10`, `recipes/common.sh:11,28,43`):
lr 1.5e-4 adaptive (KL 0.01), entropy 0.003, gamma 0.99, lambda 0.95, clip 0.2, 5 epochs, 8 minibatches,
24 steps/env, 2048 envs, seed 42, 400 iterations, `clip_actions` 100. Phase 2: 300 iterations, 512 envs,
48 steps, lr 1e-3 (`suite_cand.py:41,54-55`, `train_rma2_phase2.py:62-71`). Critic 414 inputs (privileged,
no `e_t`), 512-256-128 ELU (checkpoint shapes).

Privileged vector `e_t` (FACT, `observations.py:140-174`, unchanged from RMA): payload mass, system mass, base-body
CoM and inertia (8), mean wheel friction /1.5, (motor gain − 1)/0.1. **None of the new RMA9/RMA10 factors
(delays, Kd, joint friction, rolling resistance, wheel radius, drag, LPF, thermal, sensor bias) is in `e_t`.**

Simulator (FACT, `models/r10k_it399/env.yaml` sim section, same as RMA): mjlab 1.5.3, dt 5 ms, decimation 4,
episode 14 s. Actuators: DC-motor model, Kp 40 / Kd 1 legs, wheel Kd 0.5 with 14(1 − |w|/45) N·m. Delays:
legs 0–8 physics steps (0–40 ms), wheels 0–4 (0–20 ms) (`rma9_env_cfg.py:84-92`, `env.yaml:226-261`),
observation delay 0–1 policy step on gyro/gravity/joint pos/joint vel (`rma9_env_cfg.py:93-97`).
Action low-pass filter alpha ~ U(0, 0.4) per episode on the leg targets (`rma10_events.py:235-240`,
`rma4_actions.py:49-59`).

Speed curriculum (FACT, `rma7_env_cfg.py:15-18`, `rma6_curriculum.py:60-90`): cap starts at 2.5 m/s and rises
by 0.2 when completed at-cap episodes track > 75 % of command, up to 6.0; falls count as zero tracking. The cap
lives in `env._r6_cap`, which the runner does not save (only `_xt_speed*` is persisted, `runner.py:369`), so every
warm-started stage restarts at 2.5 m/s. The reached cap is not logged in the repo.

## 5. Rewards (`models/r10k_it399/env.yaml:2376-3331`, all x dt = 0.02, `env.yaml:3460`)

Gate g(v) = `clip((vx_cmd − 1.2)/0.8, 0, 1)` for every term with `v_start/v_end` (`rma10_env_cfg.py:37-39`;
stage r10k sets 1.2/2.0). Move gate m(v) = `clip((|vx_cmd| − v_start)/0.5,0,1)·clip(|v_x|/1,0,1)`
(`rma10_rewards.py:105-110`). Terms inherited unchanged from RMA (formula in `claude/RMA.md` §5) are marked "=RMA".

| Term (env.yaml line) | Formula | Weight |
|---|---|---|
| track_lin_vel_x (2377) | =RMA, std_max 1.8 | +2.0 |
| track_lin_vel_x_lin (2385) | =RMA, scale 5 | +0.3 |
| track_lin_vel_y_lin (2391) | =RMA, scale 2.5; weight x3 by `R9_VY_W` (`rma9_env_cfg.py:49-52`) | +0.9 |
| track_lin_vel_y (2397) | =RMA, std_max 0.6; x3 | +4.5 |
| track_avg_lin_vel_xy (2405) | =RMA | +0.5 |
| track_ang_vel_z (2414) | =RMA | +2.0 |
| lin_vel_z (2422) | v_z² | −1.0 |
| ang_vel_xy (2426) | w_x²+w_y² | −0.05 |
| flat_orientation (2430) | =RMA, gravity-referenced (`sensor_names: ()`) | −2.0 |
| base_height (2437) | =RMA, absolute world z (`height_sensor_name: null`) | −3.0 |
| joint_torques (2443) | Σ τ² legs | −2e-5 |
| action_rate / smoothness (2453/2462) | legs | −0.04 / −0.02 |
| wheel_action_rate / smoothness (2471/2480) | wheels | −0.005 / −0.0025 |
| soft_landing (2505) | =RMA | −0.002 |
| joint_deviation_hip (2512) | Σ|q_hip − q0| | −0.5 |
| stand_still (2534) | =RMA | −2.0 |
| no_command_motion (2547) | =RMA, no clamps | −0.02 |
| directional_progress (2557) | =RMA, cap 4.5 m/s | +0.3 |
| off_direction (2564) | =RMA | −0.5 |
| ground_reaction_force_moving (2573) | =RMA | −2e-5 |
| cost_of_transport (2582) | =RMA | −0.005 |
| overspeed (2589) | =RMA, margin 0.5 | −2.0 |
| wheel_track_width (2596) | `max(0.28 − min L-R wheel sep, 0)²` (`rma9_env_cfg.py:58-61`) | −60.0 |
| wheel_air_dwell_speed (2601) | dwell x (1 − 0.9 g) | −1.0 |
| joint_pos_penalty_speed (2612) | =RMA x (1 − 0.7 g) | −0.5 |
| leg_sweep (2629) | g·upright·clip(EMA accel/3, 0, 1) | +0.5 |
| diagonal_trot (2638) | g·sync·anti-sync of air/contact times | +0.3 |
| diagonal_flight (2648) | g·0.5·(diagonal pair airborne) | +0.15 |
| wheel_speed_reserve (2657) | =RMA, soft 34.5 hard 36 | −0.08 |
| joint_limit_margin (2669) | =RMA, calf | −50.0 |
| torque_reserve (2678) | =RMA | −0.05 |
| joint_velocity_reserve (2685) | =RMA | −0.02 |
| com_margin_low_speed (2693) | =RMA x (1 − g) | −2.0 |
| torque_over_80 (2711) | Σ min(max(|τ|/(0.8·τ_avail(ω)) − 1, 0), 3), τ_avail = τmax(1 − |ω|/ω_nl) nominal (`rma6_rewards.py:15-21`) | −0.2 |
| stand_hip_pose (2715) | Σ|q_hip − q0| when ‖cmd‖<0.1, no upright gate (`rma6_rewards.py:33-44`) | −3.0 |
| straight_hold (2719) | (v_y² + 0.5 w_z²) when |vx_cmd|>1, vy,wz cmd ≈ 0 (`rma6_rewards.py:24-30`) | −0.5 |
| termination_penalty (2723) | 1 on non-timeout termination (`go2_parity_rewards.py:302-304`) | −3.0 |
| self_collisions (2727) | mjlab `self_collision_cost` on a base-subtree self-contact sensor (`rma9_env_cfg.py:35-44`) | −6.0 |
| trot_mode_purity (2751) | m(1.5)·Σ_{thigh,calf}(pronk² + pitch-rock² + roll²) of joint deviations (`rma10_rewards.py:185-197`) | −2.0 |
| trot_amplitude (2757) | m(1.5)·min(|trot mode of thighs|, 0.12) (`rma10_rewards.py:200-203`) | +0.5 |
| rel_vx_track (2764) | straight cmd 0.15–1.6 m/s: min(max(|v_x − c|/max(c,0.2) − 0.04, 0), 1) (`rma10_rewards.py:167-176`) | −6.0 |
| heading_drift (2769) | straight cmd: min(10·|∫w_z dt|, 1) + 0.5|w_z| (`rma10_rewards.py:143-155`) | −3.0 |
| torque_over_frac (2775) | as torque_over_80 with 0.6 instead of 0.8 (`rma10_rewards.py:158-164`) | −0.8 |

Zero weight (FACT): `wheel_air_dwell`, `wheel_contact_cycles`, `joint_pos_penalty`, `trot_diag_sync`,
`trot_pair_antiphase`, `wheel_torque_balance` (`env.yaml:2489,2500,2520,2733,2739,2745`).

Conflicts / gaming (formula FACT, behaviour GUESS):
- **Gait reward gate vs CPG gate.** Gait carrots (`leg_sweep`, `diagonal_flight`, `diagonal_trot`) and the 90 %
  relaxed air penalty turn on at 1.2–2.0 m/s, but the CPG turns on at 3.0–3.6 m/s (`rma10_env_cfg.py:29-30`,
  `r10k.json` sets GAIT 1.2/2.0, CPG default 3.0/3.6). From 2 m/s the policy is paid for wheel flight with no gait
  prior. README: "No policy uses a trot" (`README.md:117`). CLAIM consistent with this.
- **trot_mode_purity vs the pose command.** A height command (−0.30..+0.05 m) or pitch command (±0.3 rad) needs a
  common-mode or front/rear joint change, which `trot_mode_purity` charges at weight −2 once moving >1.5 m/s. The
  base_height (−3) and flat_orientation (−2) terms ask for it. Direct fight.
- `leg_sweep` pays positive acceleration only: speed oscillation is free reward (same as RMA).
- `base_height` absolute z and gravity-referenced orientation on slopes (same as RMA). The suite's own sim2real
  bench fails `slopes_15deg` and `rough_10cm` even at nominal (`results/r10k_it399/real_bench.json` gates.baseline).
- `torque_over_80/frac` use nominal limits (`rma6_rewards.py:5-6`), not the randomised ones (thermal derating to
  0.6, voltage 0.85). Under derating the real margin is smaller than the term thinks.
- Torque vs speed: at the wheel, τ_avail(ω) = 14(1 − ω/45). At 36 rad/s (3.1 m/s) only 2.8 N·m is left and 80 % is
  2.24 N·m. The 0.6 margin term pushes the wheel away from that corner, so it fights `track_lin_vel_x` at high
  speed. This matches the README's main limitation (`README.md:116`).

Terminations (FACT, `env.yaml:3332-3363`): timeout, trunk contact, bad root state, NaN, leg crossing (L-R wheel
separation < 0.15 m), self-collision (any >1 N). No 70° tilt termination (same as RMA). Non-timeout termination
costs −3.

## 6. Domain randomisation and curriculum (`models/r10k_it399/env.yaml:1244-2323`)

| Item | Range | Source |
|---|---|---|
| Wheel friction (shared by 4 wheels) | 0.04–1.5, startup | `rma9_env_cfg.py:99` |
| Trunk payload | α ∈ [−0.0735, 0.4309] (about −1/+10..10.8 kg, see RMA review), 20 % nominal, redrawn every 4–6 s | inherited |
| CoM | x,y ±0.07 m, z −0.03..+0.14 m | inherited |
| Motor gain / voltage / torque const / wheel loop | 0.9–1.1 / 0.85–1.05 / 0.9–1.1 / 0.7–1.3 | inherited |
| Kd | x0.75–1.25 all joints | `rma9_env_cfg.py:106` |
| Kp strength mismatch | x0.88–1.12 all joints | `rma10_env_cfg.py:99-100` |
| Joint friction | hip/thigh 0.05–0.4, calf 0.1–0.8 N·m | `rma9_env_cfg.py:107-108` |
| Rolling resistance (as wheel joint friction) | 0.04–0.4 N·m | `rma9_env_cfg.py:109` |
| Joint damping / armature | x0.5–2 legs / x0.8–1.2 all | `rma9_env_cfg.py:110-111` |
| Link mass | x0.9–1.1 legs and wheels | `rma9_env_cfg.py:112` |
| Wheel radius | x0.98–1.02 per wheel | `rma9_env_cfg.py:113` |
| Thermal derating | leg effort limit x0.6–1.0 | `rma10_env_cfg.py:106-107` |
| Air drag / cable drag / cable tug | ≤1 N/(m/s)², ≤6 N, OU tug std ≤4 N (τ 0.5 s) on the trunk, per episode | `rma10_events.py:210-232` |
| Action LPF | α ∈ [0, 0.4] per episode | `rma10_events.py:235-240` |
| Delays | legs 0–40 ms, wheels 0–20 ms, obs 0–20 ms | `rma9_env_cfg.py:84-97` |
| Sensor bias | gyro and gravity bias ±0.04 per episode (plus white noise ±0.2 / ±0.05); encoder offset ±0.04 rad | `rma10_env_cfg.py:81-90` |
| Encoder model | backlash ≤0.01 rad, compliance ≤0.001 rad/N·m, quantisation 0.003 rad | `rma10_events.py:243-277` |
| Push | base velocity set, x,y ±1.2 m/s, z ±0.4, roll/pitch ±0.52, yaw ±1.0, every 1.0–1.5 s | `rma9_env_cfg.py:100-102` |
| Terrain | flat 0.20, rough ≤0.10 m 0.25, slopes up/down 25° 0.12 each, discrete obstacles 4–10 cm 0.10, no stairs (`R10_STAIRS 0`) | `rma10_env_cfg.py:64-78` |
| Commands | vx cap 2.5 -> ≤6.0 (performance-gated), vy ±1.0, wz ±1.5; standing 0.20, forward-only 0.25, at-cap 0.10, low-speed 0.35, probe 0.05, heading 0.05 | `r10k.json`, `rma9_env_cfg.py:24-31`, `env.yaml:3364-3400` |

Not randomised but needed (FACT that it is absent): soft / deformable ground (grass sinkage, mud), tyre softness
(README says mjlab cannot do it per robot, `README.md:119`), sim timestep / solver, command jitter, frame drop,
control-rate jitter, battery sag (`README.md:119`); split left/right friction (shared draw); wheel delay > 20 ms.
The push is a velocity set at 1.2 m/s — above the 250 N x 0.1 s ≈ 1.09 m/s rule for the 22.9 kg robot — but very
frequent (every 1–1.5 s), so training sees almost no undisturbed running. GUESS: that can cost top speed.

Possible DR override (GUESS, mjlab source not available): `motor_gain`, `dr_kd` (kp 1.0, kd 0.75–1.25) and
`dr_strength_mismatch` (kp 0.88–1.12, kd 1.0) all set PD gains at startup (`env.yaml` events, in that order). If
mjlab's `pd_gains` scales from the default gains, the last call resets Kd to nominal and also overwrites the
`motor_gain` scaling that `e_t[9]` reports. Needs a check in mjlab.

## 7. Evaluation evidence

FACT (all from `results/*/suite_results.json`, envsuite 1.2.2, seed 0, 3 episodes per point):

| Model | Score | Falls (all) | Gate reasons (all) | Max reliable speed | Dash: completed / 3 | Dash mean vx (cmd) |
|---|---|---|---|---|---|---|
| r10k_it399 | 61.3 | 0 | 19 | 2.5 | 1 (2 lane exits) | 2.26 (2.5) |
| r10j_it499 | 64.6 | 0 | 23 | 3.1 | 2 | 2.83 (3.1) |
| c4_r0 | 68.6 | 0 | 40 | 3.1 | 3 (payload dash: 0/3) | 2.85 (3.1) |
| r10e_it499 | 65.6 | 0 | 22 | 0.0 | 3 (payload dash: 0/3) | 2.80 (3.5) |
| d1_r0 | 64.8 | 0 | 29 | 3.1 | 2 | 2.85 (3.1) |
| r10b_it400 | 62.1 | 12 | 31 | 1.75 | 3 | 1.87 (1.75) |

- The three episodes are near-copies (e.g. r10k dash runs 2 and 3: 42.46 s, 93.75 vs 93.76 m), so the
  effective sample size per point is about 1–2, not 3. FACT from the per-point rows.
- Measured speeds: r10k reaches 2.60 m/s mean at a 3.0 m/s command (13 % error) and peaks 2.89 m/s
  (`mrs_table`, `top_speed_fine`). No model exceeds 3.31 m/s peak (`README.md:23`). Compare our
  rank-1 reference of 8.43 m/s (project memory): these policies are far from competitive top speed.
- r10k gate reasons: wheel torque >80 % on uneven ground at 2.75–3.5 m/s, on stairs, payload dash, CoM payload
  (0, 0.07, 0.14), obstacles; plus dash survival <1 (lane exit) (`selection.gate.reasons`).
- Sim2real bench (`real_bench.json`): 30 factors, 1 seed, ranges "built-in (assumed)", 6 scenarios. Nominal success
  0.5: `rough_10cm`, `steps_10cm`, `slopes_15deg` fail even without a disturbance; overall gate false. Parity
  float32 vs float64: 0 difference. Max |action| in the parity run 5.39 (below the wheel clip 7.2).
- The suite is the team's (`energy-dust/environments`, `tools/setup_envsuite.sh:7`); README calls it "official"
  (`README.md:29`). CLAIM. GUESS: it is not the organiser's hidden evaluator. Its actuator settings are not
  visible here.

## 8. Rule check

- Single policy: one TorchScript, but a hand-written CPG switches in with command speed (3.0–3.6 m/s blend;
  1.2–2.0 for r10b). Continuous blend, no hysteresis. GUESS: acceptable if declared; it is part of `final.pt`.
- Gains / model / interface: unchanged (deploy contract same as RMA; output 16 actions at 50 Hz). The 36 rad/s wheel
  clip is applied inside the TorchScript, so it holds whatever the evaluator does.
- Detecting the evaluation: the reset detector reads only the observation history; it does not read the scene.
  The README/recipes tune against the team suite (`suite_cand.py` ranks candidates by suite gate and score), which
  is fine for a team suite, but the gate scenario names are hard-coded in `suite_cand.py:27-30`.
- Fixed friction: not assumed.
- Reproducibility: partial. Good: stage JSONs with every env var, recipes, warm starts for every stage,
  SHA256 sums, pinned suite commit, `uv.lock`. Missing (FACT): `scripts/eval_policy_dhav1w.py` (export cannot run),
  the training code of the root `rma4_stability_2000` run (`README.md:112`), training logs and TensorBoard files
  (`.gitignore:5-7` excludes `runs/` and `logs/`), phase-2 logs and MSE, the robot XML (removed for this review),
  the env count of past runs is only in the stage JSON (`envs1`). Stage JSONs `c1..d1` point to warm-start paths
  in another tree (`"warm": "rma4-training/logs/..."`, `c1_selfcoll.json`). README admits runs are not
  bit-identical (`README.md:109`).
- Licences: Apache-2.0 code, robot description separate (`NOTICE`, `licenses/README.md`); mjlab, rsl_rl,
  MuJoCo/Warp listed; viewer adapts `xfarm teleop` (MIT) (`README.md:126`). The RMA paper (Kumar et al. 2021) is not
  cited in `report/report.tex` (grep for "Kumar", "cite", "arXiv" finds nothing); it is cited only in
  `rma_model.py:3`.

## 9. Bugs and risks (deployed path)

1. **last_action mismatch between training and deploy.** Training feeds back the raw network action
   (mjlab `last_action`, `env.yaml` actor term `actions`). The TorchScript returns
   `a_out = (clip(default + scale·act + CPG) − default)/scale` (`export_rma_torchscript.py:159-168`). If the
   evaluator feeds `a_out` back as the last action (GUESS: the normal contract), the 16 last-action inputs differ
   from training whenever the CPG is on (vx cmd > 3.0) or a wheel raw action exceeds ±7.2 (36/5). Scenario: at a
   3.5 m/s command the thigh slots read `act + gate·A·sin(phase)/0.25`, up to ±1.0 extra, which the network never
   saw. FACT for the formula.
2. **Reset detection depends on history back-fill and is batch-global.** `export_rma_torchscript.py:150-153`.
   (a) If the evaluator zero-fills history at reset, oldest ≠ newest, the clock is not reset and continues from the
   previous episode. (b) `.abs().max()` is over the whole batch and `step` has shape (1,), so with B > 1 one env's
   reset never resets the clock and all envs share it. Scenario: a batched evaluator with 8 robots gets one shared
   CPG phase. FACT for the code; evaluator behaviour GUESS.
3. **CPG phase is `2π f(v)·t`, not integrated** (`export_rma_torchscript.py:162`; same in
   `rma4_actions.py:27-32`). A stick change of 0.1 m/s above 3 m/s at t = 30 s jumps the phase by
   2π·0.04·30 ≈ 7.5 rad. On a radio-driven 100 m dash the command moves constantly. FACT for the math.
4. **Export cannot be rebuilt.** `analysis/envsuite_cpg_policy.py:14` imports `eval_policy_dhav1w`, absent from
   the repo; `export_rma_torchscript.py:112` imports that module. Recipes fail at `finish`. FACT.
5. **Gate mismatch: gait rewards at 1.2–2.0 m/s, CPG at 3.0–3.6** (`rma10_env_cfg.py:29-39`). Rewards flight and
   leg sweep without the prior; risk of hopping on real grass. FACT config, GUESS effect.
6. **`e_t` does not cover the new DR factors** (`observations.py:140-174` unchanged). The base policy sees only the
   current frame + z = mu(e_t), so it cannot adapt to delay, drag, LPF, Kd, friction torque, thermal derating; it can
   only be robust to them. FACT.
7. **Dash lane exits hidden by the README table** (`README.md:19-30`, `suite_cand.py:27-31`): r10k 2/3,
   d1 1/3, c4/r10e payload 3/3 lane exits. FACT.
8. **Speed curriculum state is lost on warm start** (`rma6_curriculum.py:64` uses `_r6_cap`; runner persists only
   `_xt_speed*`, `runner.py:369`). Each 400–500 iteration stage restarts at 2.5 m/s. FACT; impact on top speed GUESS.
9. **Possible PD-gain DR override** (section 6). GUESS, needs mjlab.
10. **trunk_drag_cable writes the base wrench for all envs every step** (`rma10_events.py:231-232`,
    `env_ids=None`). Any other event that writes an external wrench on the base in the same step is overwritten.
    None found in r10k (pushes use velocity set). Latent risk. FACT.
11. **joint_pos_encoder masks with `q != 0`** (`rma10_events.py:271`), meant for wheel columns; a leg joint exactly
    at its default would skip compliance. Negligible. FACT.
12. **deploy.yaml command range stale**: `lin_vel_x [−1, 2.5]` (diff vs RMA, `models/r10k_it399/deploy.yaml`),
    written at runner start, not the trained cap. FACT.
13. No tilt termination, absolute-z `base_height`, gravity-referenced orientation (inherited, see RMA review).

## 10. Sim-to-real

Present (FACT): the broadest DR set of any repo I have seen in this team: delays (cmd and obs), Kd/Kp, joint
friction, rolling resistance, wheel radius, armature, link mass, thermal derating, drag/cable/tug, LPF, sensor
bias, encoder backlash/compliance/quantisation, friction 0.04–1.5, payload with mid-run redraw, frequent pushes;
self-collision termination; torque-margin rewards matched to an 80 % gate; a 30-factor bench with float parity.

Missing for a real 100 m dash on grass from standing:
- Soft ground (sinkage, sticky soil, compliant tyre) — friction and rolling resistance only.
- Straight-line holding: even after the r10k heading fix the dash leaves a 2.5 m lane in 2 of 3 runs. A driver can
  correct, but the yaw drift (4–7°) shows the heading integrator is weak.
- Speed: measured ≤ 2.9 m/s peak; the 36 rad/s clip and the wheel torque curve cap rolling at ~3.1 m/s, and no
  model has a working leg gait above that.
- Real fails on 10 cm rough ground and 15° slopes at nominal (bench), which a football field may contain in mild form.
- A reset/clock contract test against the organiser's history convention (bug 2).

## 11. What S4 can reuse, and what to avoid

Reuse:
- **The DR catalogue** (`rma9_env_cfg.py:70-113`, `rma10_env_cfg.py:80-112`, `rma10_events.py`): delays,
  rolling resistance as wheel joint friction, encoder backlash/compliance/quantisation, OU cable tug, per-episode
  sensor bias, thermal derating. Each is small, readable and matches named bench factors.
- **Torque-margin rewards on the DC-motor line** (`rma6_rewards.py:15-21`, `rma10_rewards.py:158-164`): directly
  aligned with the 80 % gate; use randomised limits instead of nominal.
- **heading_drift** with an integrated yaw error (`rma10_rewards.py:143-155`) and **rel_vx_track**
  (`:167-176`) — good ideas; the dash result says they need more weight or a closed-loop heading input.
- **Self-collision sensor + termination** (`rma9_env_cfg.py:35-47`) — needed for the zero-leg-hit rule.
- **Export pattern**: put every hand-written part (prior, clips, scaling) inside one TorchScript and return actions
  in contract units (`export_rma_torchscript.py:141-170`); plus the float32/64 parity check from the bench.
- **Candidate pipeline**: phase 2 -> export -> suite -> summary key (`suite_cand.py`), and stage JSONs that pin
  every env var (`recipes/stages/*.json`).
- **Evidence**: wheel torque, not falls, is what fails these policies at 2–3 m/s (gate reasons). S3 caps and S4
  rewards should be set from τ_avail(ω) = 14(1 − ω/45).

Avoid:
- An open-loop `f·t` CPG clock and an obs-based reset detector inside the TorchScript (bugs 2, 3). If S4 needs a
  phase, integrate it from the commanded frequency and expose it in the obs; handle reset explicitly.
- Feeding back a last action that differs from training (bug 1): either train with the same post-processing in the
  loop or keep the prior out of the last-action signal on both sides.
- Reward gates that disagree with the prior's gate (bug 5).
- A privileged vector that misses most DR factors (bug 6). For S4 the S2 world guesser should cover what DR varies.
- Reporting tables that exclude the dash.
- Push every 1–1.5 s for all of training; schedule it so top-speed running is also learned.

## 12. Coverage

Read fully, line by line: `README.md`, `recipes/common.sh`, `recipes/r10k_it399.sh`, `recipes/r10j_it499.sh`,
all `recipes/stages/*.json`, `scripts/export_rma_torchscript.py`, `analysis/envsuite_cpg_policy.py`,
`scripts/suite_cand.py`, `tools/evaluate.sh`, `tools/setup_envsuite.sh`, `scripts/train_rma10.py`,
`scripts/train_rma10_phase2.py`, `scripts/train_rma9_phase2.py`, `rma6/task_rma7.py`, `task_rma8.py`,
`task_rma9.py`, `task_rma10.py`, `rma6/task.py`, `rma6/warmstart.py`, `rma7_env_cfg.py`, `rma8_env_cfg.py`,
`rma9_env_cfg.py`, `rma10_env_cfg.py`, `mdp/rma6_rewards.py`, `mdp/rma6_curriculum.py`, `mdp/rma10_rewards.py`,
`mdp/rma10_events.py`, `licenses/README.md`, `NOTICE`, `.gitignore`. Diffed every shared file against the RMA repo
(only `mdp/__init__.py`, `rma4_rl_cfg.py`, `config/dhav1w/__init__.py`, `rma4_actions.py`, `observations.py`,
`rma4_env_cfg.py` differ, all read in the diff; the rest are identical and were reviewed in `claude/RMA.md`).
`models/r10k_it399/final.pt` code printed in full; all six exports' buffers printed.

Read in part: `models/r10k_it399/env.yaml` (rewards, events, terminations, commands, curriculum, delays),
`models/r10k_it399/deploy.yaml` (diff vs RMA), `agent.yaml`, `spec.json`; `results/*/suite_results.json`
(aggregate, selection, dash/push/friction/top-speed scenarios), `results/r10k_it399/real_bench.json` (gates,
parity, nominal, one factor), `results/SUMMARY.md`; `report/report.tex` (summary and benchmark sections, grep);
`scripts/train_rma2_phase2.py` (diff only).

Not opened: `rma6/action_term.py`, `adaptation.py`, `cpg.py`, `phase.py`, `rewards.py`, `scheduler.py`,
`symmetry.py`, `task_action.py`, `task_s2.py`, `tests/test_phase.py`; `pulsar_loco/mjlab/rl/rma5_model.py`,
`rma5_env_cfg.py`, `rma5_rl_cfg.py`, `rma6_action_env_cfg.py`, `rma6_action_rl_cfg.py`; `scripts/` files listed as
dead in section 2 plus `sim2sim_mujoco_dhav1w.py`, `_*.py` helpers, `mjlab/play.py`, `mjlab/eval_speed_sweep.py`,
`train_hs_dhav1w.sh`, `eval_hs_dhav1w.sh`, `view_rma6_action.py`; `tools/live_viewer.py`, `build_report.py`,
`build_summary.py`, `extract_metrics.py`, `torque_attribution.py`; `results/*/metrics.json`,
`torque_attribution.json`, `scenarios.csv`; `report/report.pdf`, `report/figs/*`; `uv.lock`; env.yaml of the
other five models (only their TorchScript buffers and suite results were checked). mjlab, rsl-rl and envsuite
sources are not in the repo and not installed here.

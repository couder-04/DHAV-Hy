# Review: RMA (Rudraneel, "rmra") — read-only, from scratch

Reviewer: Claude (Opus), 29 Nov 2026. Repo copy: `scratchpad/s4_clean/RMA` (no git history in the copy).
Paths below are relative to the repo root. `env.yaml` / `deploy.yaml` / `agent.yaml` mean the files in
`checkpoints/rma4_2000/`. Read-only Python was used only to open checkpoints (`torch.load`).

Labels: **FACT** = seen in code, config dumps or checkpoint contents. **CLAIM** = only in README/comments.
**GUESS** = my inference, not checked by running anything.

---

## 1. Summary

- FACT: The deployed policy is `checkpoints/rma4_2000/final.pt` (`checkpoints/README.md:8`). It is a two-phase RMA
  policy: a base MLP `pi(current 60-d frame, z)` plus a 1-D CNN adaptation module `phi(25-frame history) -> z`
  (`pulsar_loco/mjlab/rl/rma2_model.py:47-176`).
- FACT: `final.pt` is **not TorchScript**. It is a plain `torch.save` dict with `actor_state_dict`,
  `phi_state_dict`, `iter=300`, `history_size=25`, `latent_dim=16`, `env_dim=10`
  (`scripts/train_rma4_phase2.py:98-110`; `torch.jit.load` fails with "constants.pkl not found").
  The organiser interface needs a TorchScript `final.pt`. This file cannot be submitted as is.
- FACT: Leg targets get a hand-written diagonal CPG added **outside the network**, inside the training env's action
  term (`pulsar_loco/mjlab/tasks/velocity/mdp/rma4_actions.py:21-48`). It is active only for commands above
  3.0 m/s and uses episode time as its clock. It is stored as metadata in `deploy.yaml:339-419`, but no code in
  the repo rebuilds it at deploy time (no "cpg" in `scripts/sim2sim_mujoco_dhav1w.py`).
- FACT: Wheel targets are clipped to 36 rad/s (`deploy.yaml:55-58`, `rma3_env_cfg.py:162,185`), below the 45 rad/s
  organiser no-load speed. Above ~3.1 m/s the legs must add speed.
- CLAIM: README says the default run is 16,000 PPO iterations with 4096 envs and new stability rewards
  (`README.md:22-49`). The deployed checkpoint is not that run: it is "the earlier speed-only policy"
  (`README.md:173-175`), trained 2000 iterations (`agent.yaml:3,16-18`, phase-1 file iter 1998) and its
  `env.yaml` has none of the four RMA4 stability terms.
- FACT: No speed, fall or push numbers exist anywhere in the repo (no logs, no results). The eval scripts import a
  missing file `scripts/eval_policy_dhav1w.py`, so they cannot run (`scripts/eval_dash_turn.py:9`,
  `scripts/sweep_robustness.py:31`, `play_rma4.sh:6`). Headline claims are therefore unsupported.

## 2. Map of the repo

Export / deploy path (FACT):
- `scripts/train_rma4_phase2.py:98-117` writes `final.pt` (state dicts) and copies `deploy.yaml/agent.yaml/env.yaml`
  from the phase-1 run's `params/`.
- `pulsar_loco/deploy/mjlab_writer.py:156-369` writes `deploy.yaml` (obs list, gains, clips, `cpg_prior`) when the
  runner is built (`pulsar_loco/mjlab/rl/runner.py:393-403`).
- There is **no TorchScript exporter** in this repo.

Training (FACT):
- Phase 1: `train_rma4.sh` -> `scripts/mjlab/train.py` -> task `organisers-Mjlab-Velocity-RMA4-Dhav1w`
  (`pulsar_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py:72-78`), runner `RMA2Runner`
  (`rma2_rl_cfg.py:35-99`, `rma4_rl_cfg.py:7-14`).
- Env config chain (each file edits the previous): `env_cfgs.py` -> `phase1_env_cfg.py` ->
  `phase1_highspeed_env_cfg.py` -> `rma2_env_cfg.py` -> `rma3_env_cfg.py` -> `rma4_env_cfg.py`.
- Phase 2: `train_rma4_phase2.sh` -> `scripts/train_rma4_phase2.py`.
- Rewards used: `mdp/rewards.py`, `mdp/go2_parity_rewards.py`, `mdp/rma3_rewards.py` (+ `mdp/rma4_rewards.py` in
  current code, not in the deployed run). DR: `mdp/domain_randomization.py`. Privileged vector:
  `mdp/observations.py:140-174, 321-373`.

Evaluation (FACT): `scripts/sim2sim_mujoco_dhav1w.py` (MuJoCo driver, can load the RMA dict at
`:713-767` but adds no CPG), `scripts/eval_dash_turn.py`, `scripts/sweep_robustness.py` (both broken: missing
`eval_policy_dhav1w.py`). Helpers `_scene_builder.py`, `_scene_load.py`, `_contacts.py`, `_actuator.py`,
`_analytics.py`, `_rewards.py`, `_chase_cam.py`, `_replay_recorder.py`, `_pose_frame.py`.

Dead / older (FACT, registered but not on the deployed path): `rma_model.py` (single-stage RMA),
`rma_env_cfg.py`, `rma_rl_cfg.py`, `rl_cfg.py` base PPO, `rma3_actions.py` (brake mode, only for the
`RMA3-Brake` task), `rma3_metrics.py` (metrics only), `terrains/drop_terrain.py`, `terrains/stairs_terrain.py`
(stairs removed in RMA3, `rma3_env_cfg.py:387`). Most of `rewards.py` and `go2_parity_rewards.py` is unused.

Checkpoints (FACT, from `torch.load`):

| File | Content | Note |
|---|---|---|
| `checkpoints/rma4_2000/final.pt` | actor (211,632 params incl. unused `mu`) + phi (52,880) | **deployed**; phase-2 iter 300 |
| `checkpoints/rma4_phase1_model_1998.pt` | phase-1 actor+critic, iter 1998, step counter 48,000 | actor is bit-identical to the deployed actor (checked with `torch.equal`) |
| `checkpoints/rma3_phase1_model_4999.pt` | phase-1 actor+critic | file name says 4999 but stored `iter` is 999 and step counter 24,000; default warm start (`train_rma4.sh:22`) |

## 3. Deployed inference graph

Inputs, one frame = 60 numbers, history = 25 frames (0.5 s), layout term-major oldest-first
(`deploy.yaml:311-316`, `rma2_model.py:21`, `env.yaml:432-512`). Order and scaling (FACT, `env.yaml:432-512`):

| Slot | Term | Width | Scale | Train noise (uniform) |
|---|---|---|---|---|
| 0 | twist command (vx, vy, wz) | 3 | 1 | none |
| 1 | base angular velocity (IMU) | 3 | 0.25 | ±0.2 |
| 2 | projected gravity | 3 | 1 | ±0.05 |
| 3 | joint pos − default, wheel slots set to 0, encoder-biased | 16 | 1 | ±0.01 |
| 4 | joint velocity (all 16, wheels included) | 16 | 0.05 | ±0.5 |
| 5 | last action (raw, clipped ±100) | 16 | 1 | none |
| 6 | pose command (height offset, pitch, roll) | 3 | 1 | none |

- FACT: The 60-d frame includes a 3-d **pose command** (height, pitch, roll) (`phase1_env_cfg.py:416-419`). The
  organiser contract is a stick command; the deploy side must feed zeros (or nominal) here. GUESS: zeros are what
  the policy saw in `rel_default_envs=0.3` of training (`env.yaml` commands, base_pose `rel_default_envs: 0.3`).
- FACT: No observation normalisation (`agent.yaml:28`). All terms clipped to ±100.
- FACT: First frame is back-filled on reset (`deploy.yaml:314`).

Networks (FACT, shapes from `final.pt`):
- `phi`: permute to frame-major [B,25,60] (`rma2_model.py:35-44,171-175`); Conv1d(60->32,k5,s2,p2)+ReLU,
  Conv1d(32->32,k5,s2,p2)+ReLU -> 32x7=224 -> Linear 224->128 ReLU -> 128->64 ReLU -> 64->16 Tanh
  (`rma2_model.py:153-169`). 52,880 params.
- `pi`: newest frame (60) + z (16) = 76 -> 512 -> 256 -> 128 -> 16, ELU (`rma2_model.py:98-103`). 205,712 params.
  Deterministic mean output at deploy (`rma2_model.py:123`).
- `mu` (10 -> 64 -> 64 -> 16, Tanh; 5,904 params) is in the file but not used at deploy.
- Total used at deploy: 258,592 params. FACT by arithmetic from the shapes. Latency on a Pi: not measured;
  GUESS well under 1 ms of the 20 ms budget at this size.

Hand-written parts (outside the network, FACT):
- Leg action: `q_target = q_default + scale*a + gate*A*sin(phase)` per leg joint, scales hip 0.125, thigh/calf 0.25
  (`dhav1w_constants.py:181-185`, `rma4_actions.py:21-48`).
  - `gate = clip((vx_cmd − 3.0)/0.6, 0, 1)` (`rma4_actions.py:26`) — CPG is off at or below 3.0 m/s, full at 3.6.
  - `f = clip(1.5 + 0.4(vx_cmd − 3.0), 1.5, 4.0)` Hz; `phase = (offset + 2*pi*f*t) mod 2*pi`, `t` = episode step
    count x 0.02 s (`:27-32`). Offsets FL=RR=0, FR=RL=pi (`rma4_env_cfg.py:20`).
  - Thigh amplitude `clip(0.15 + 0.10*max(vx−3,0), 0, 0.5)` rad, calf `clip(0.10 + 0.08*max(vx−3,0), 0, 0.35)`
    rad with 0.2 rad lag (`:33-48`). Hip gets nothing.
- Wheel action: `w_target = 5.0*a`, clipped to ±36 rad/s (`deploy.yaml:47-58`).
- State kept between calls: the 25-frame history, last action, and the CPG clock `t`. Reset is detected by the
  env's `episode_length_buf` (training). No reset logic exists for a deployed runtime. No mode switch other than the
  CPG speed gate; no hysteresis.
- No command shaping inside the policy.

## 4. Training

Algorithm (FACT): two-phase RMA. Phase 1 = PPO (rsl-rl 5.4.0, `pyproject.toml:17-19`) with actor obs groups
`("actor","env_params")` and critic `("critic",)` (`rma2_rl_cfg.py:136-139`). Phase 2 = supervised regression of
`phi(history)` to `mu(e_t)` while the env is driven by `pi(current, phi(history))` (`train_rma4_phase2.py:119-159`).

Phase-1 PPO hyperparameters (FACT, `agent.yaml:54-70`, `rma2_rl_cfg.py:122-135`): lr 7e-4 adaptive (KL 0.01),
gamma 0.99, lambda 0.95, clip 0.2, entropy 0.005, 5 epochs, 8 minibatches, value coef 1.0 clipped, grad norm 1.0,
init std 1.0, std range [1e-6, 4.0], 24 steps/env, seed 42, `clip_actions` 100. Critic MLP 414 -> 512-256-128 -> 1
ELU, 376,833 params (from checkpoint). Envs: 4096 by script default (`train_rma4.sh:17`); the deployed run's env
count is not recorded in `agent.yaml`. GUESS: unknown.

Critic input 414 (FACT, `phase1_env_cfg.py:23-30`, `env.yaml:626-963`): noise-free actor frame (60), true base
linear velocity x2 (3), height scan 187 rays, wheel air time/contact/forces (20), foot terrain patch history (144).
Note the critic does **not** get `e_t`.

Stages (FACT): RMA2 phase-1 -> RMA3 phase-1 (`rma3_phase1_model_4999.pt`) -> RMA4 phase-1 run `rma4_cpg_1000`,
resumed to 2000 (`agent.yaml:12-18`) -> phase-2 300 iters -> `final.pt`. Warm starts reset the iteration and
step counters (`rma2_rl_cfg.py:95-99`). Critic transfer copies only same-shape tensors silently
(`rma2_rl_cfg.py:88-93`).

Phase-2 settings (FACT): 512 envs, 48 steps/iter, 4 epochs, batch 4096, Adam lr 1e-3, grad clip 1.0, seed 42,
MSE loss, deterministic actions (`train_rma4_phase2.py:62-71,128-130`). Default 3000 iters, but the deployed
file says `iter 300`. No phase-2 log is in the repo, so the final MSE is unknown.

Simulator (FACT, `env.yaml:1530-1557`, `pyproject.toml:18-22`): mjlab 1.5.3 on MuJoCo-Warp 3.10, dt 0.005 s,
decimation 4 (50 Hz), implicitfast, elliptic cone, impratio 10, Newton 10 iters. Episode 14 s.

Actuators (FACT, `dhav1w_constants.py:24-116`, `env.yaml:203-248`): DC-motor model on all 16 joints.
Hip/thigh: Kp 40, Kd 1, 40 N·m, no-load 19.03 rad/s. Calf: Kp 40, Kd 1, 80 N·m, no-load 9.52 rad/s. Wheel:
Kp 0, Kd 0.5, 14 N·m, no-load 45 rad/s, i.e. torque cap `14(1 − |w|/45)`. Leg actuator delay 1–4 physics steps
(5–20 ms), per env; wheels no delay (`env.yaml:205-206,239-240`).

## 5. Rewards (deployed run, from `env.yaml:1581-2467`)

All terms are multiplied by dt = 0.02 (`env.yaml:2588`). "Gate(v)" = `clip((vx_cmd − 3.0)/0.6, 0, 1)`
(`rma3_rewards.py:30-38`). `cmd` = twist command, `v` = base-frame velocity.

| Term (env.yaml line) | Formula (file:line) | Weight |
|---|---|---|
| track_lin_vel_x (1582) | `exp(−(cmd_x−v_x)²/s²)`, `s = clip(0.4|cmd_x|, 0.1, 1.8)` (`rewards.py:402-427`) | +2.0 |
| track_lin_vel_x_lin (1590) | `clip(1 − |cmd_x−v_x|/5, 0, 1)` (`rewards.py:727-751`) | +0.3 |
| track_lin_vel_y_lin (1596) | `clip(1 − |cmd_y−v_y|/2.5, 0, 1)` (`rewards.py:770-790`) | +0.3 |
| track_lin_vel_y (1602) | same as x with `std_max 0.6` (`rewards.py:430-453`) | +1.5 |
| track_avg_lin_vel_xy (1610) | exp kernel on a 1 s EMA of v_xy, isotropic s=clip(0.4‖cmd‖,0.1,1.2) (`rewards.py:314-348`) | +0.5 |
| track_ang_vel_z (1619) | `exp(−(cmd_wz−w_z)²/s²)`, `s=clip(0.4|cmd_wz|,0.1,0.6)` (`rewards.py:351-374`) | +2.0 |
| lin_vel_z (1627) | `v_z²` (`go2_parity_rewards.py:112-128`) | −1.0 |
| ang_vel_xy (1631) | `w_x²+w_y²` (`go2_parity_rewards.py:131-146`) | −0.05 |
| flat_orientation (1635) | `(g_x − sin p_cmd)² + (g_y + sin r_cmd cos p_cmd)²`, gravity-referenced because `sensor_names=()` (`rewards.py:838-920`) | −2.0 |
| base_height (1642) | `(z_world − (0.44049 + h_cmd))² · clip(−g_z,0,0.7)/0.7`, **absolute world z** (`rewards.py:642-705`) | −3.0 |
| joint_torques (1648) | `Σ τ²` legs (`go2_parity_rewards.py:157-160`) | −2e-5 |
| action_rate (1708) | `Σ (a_t − a_{t−1})²` leg actions (`rewards.py:1307-1328`) | −0.04 |
| smoothness (1717) | `Σ (a_t − 2a_{t−1} + a_{t−2})²` legs (`rewards.py:1331-1355`) | −0.02 |
| wheel_action_rate (1726) | as action_rate, wheel actions | −0.005 |
| wheel_action_smoothness (1735) | as smoothness, wheel actions | −0.0025 |
| soft_landing (1760) | `Σ |F| at first contact`, moving only (`go2_parity_rewards.py:733-752`) | −0.002 |
| joint_deviation_hip (1767) | `Σ |q_hip − q_def|` (`go2_parity_rewards.py:515-518`) | −0.5 |
| stand_still (1889) | `Σ |q_leg − q_def|` when cmd<0.1, |v|<0.1, upright (`go2_parity_rewards.py:641-666`) | −2.0 |
| no_command_motion (1952) | `(‖v_xy‖² + w_z² + Σ w_wheel²)` when ‖cmd‖<0.1, **no clamps set** (`rewards.py:68-121`) | −0.02 |
| directional_progress (2012) | new high-water-mark distance along commanded heading per s, capped 4.5 m/s (`go2_parity_rewards.py:920-1020`) | +0.3 |
| off_direction (2019) | `min(back + 0.5·side, 1.5)` with 0.1 dead zone (`go2_parity_rewards.py:1188-1226`) | −0.5 |
| ground_reaction_force_moving (2028) | `Σ min(max(|F_i|−100,0),150)²`, moving only (`rewards.py:1545-1593`) | −2e-5 |
| cost_of_transport (2037) | `Σ max(τω,0) / (m g max(‖v_xy‖,0.3))`, moving only, all 16 joints (`rewards.py:477-511`) | −0.005 |
| overspeed (2044) | `max(‖v_xy‖ − ‖cmd_xy‖ − 0.5, 0)²` (`rewards.py:2097-2118`) | −2.0 |
| wheel_track_width (2051) | `max(0.2 − min(front,rear L-R wheel sep), 0)²` (`rewards.py:2121-2148`) | −20.0 |
| wheel_air_dwell_speed (2056) | wheel air-dwell penalty × (1 − 0.9·Gate) (`rma3_rewards.py:186-198`) | −1.0 |
| joint_pos_penalty_speed (2067) | `‖q_leg − q_def‖₂` (×5 when standing) × upright × (1 − 0.7·Gate) (`rma3_rewards.py:201-217`, `go2_parity_rewards.py:669-691`) | −0.5 |
| leg_sweep (2134) | Gate · upright · `clip(EMA(Δv_x/dt − 9.81 g_x)/3, 0, 1)` (`rma3_rewards.py:45-77`) | +0.5 |
| diagonal_trot (2143) | Gate · exp-sync of FL/RR and FR/RL air & contact times × anti-sync of the diagonals (`rma3_rewards.py:80-109`) | +0.3 |
| diagonal_flight (2153) | Gate · 0.5·(both FL,RR in air >0.02 s + both FR,RL in air) (`rma3_rewards.py:112-128`) | +0.15 |
| wheel_speed_reserve (2162) | `Σ clip((|w|−34.5)/1.5,0,1)²` on loaded wheels (`rma3_rewards.py:131-154`) | −0.08 |
| joint_limit_margin (2224) | `Σ` squared intrusion into the last 0.05 rad of the calf range (`rma3_rewards.py:157-183`) | −50.0 |
| torque_reserve (2283) | `Σ ((u−0.9)/0.1)²₊`, u = |τ| / DC-motor bound (`rewards.py:536-567`) | −0.05 |
| joint_velocity_reserve (2341) | `Σ min(((|w|/w_nl − 0.85)/0.15)₊, 1)²` (`rewards.py:570-617`) | −0.02 |
| com_margin_low_speed (2400) | whole-body CoM + 0.1 s·v outside support polygon (+0.03 m margin)² × (1 − Gate), ≥3 contacts (`rma3_rewards.py:220-236`, `rewards.py:1961-2065`) | −2.0 |

Zero-weight in the deployed run (FACT): `wheel_air_dwell` (1744), `wheel_contact_cycles` (1755),
`joint_pos_penalty` (1825).

Not in the deployed run but in current code (FACT, `rma4_env_cfg.py:55-121`): `lateral_velocity` −2.0,
`slip_excess` −0.10, `high_speed_com` −0.50, `phase_contact` +0.10, and re-weights (track_lin_vel_y 2.0,
track_ang_vel_z 2.5, off_direction −1.0, ang_vel_xy −0.15, flat_orientation −3.0, base_height −4.0), speed
cap 3.0 -> 5.0 over 48,000 steps, `std_max` 2.0. So `final.pt` cannot be rebuilt from the current code.

Magnitudes (GUESS, from formulas, not measured): perfect tracking pays about 2+0.3+0.3+1.5+0.5+2.0 = 6.6 per
second plus up to 0.3x4.5 = 1.35 from progress and up to 0.95 from the gated gait carrots. The largest possible
penalties are base_height on raised tiles (see below), ground_reaction_force (up to 2e-5 x 4 x 150² = 1.8/s),
and stand_still (−2 x summed pose error).

Conflicts and gaming (FACT for code, GUESS for behaviour):
- `base_height` uses absolute world z (`rewards.py:691-692`; `height_sensor_name: null` at `env.yaml:1642`), but
  70 % of tiles are rough or 25° pyramid slopes (`rma3_env_cfg.py:389-396`). On a raised tile the error is the
  terrain height itself. GUESS: this pays the robot to crouch on slopes and adds noise unrelated to the action.
- `flat_orientation` is gravity-referenced (`sensor_names: ()`), so on a 25° slope it charges slope-parallel
  posture (~2 x sin²25° = 0.36/s). It fights forward progress on slopes.
- `leg_sweep` pays only positive filtered acceleration and clips negative to 0 (`rma3_rewards.py:77`). A
  speed oscillation (speed up, coast down) earns reward each cycle at no cost. Gameable.
- `diagonal_flight` pays wheels in the air, `wheel_air_dwell_speed` charges them (90 % relaxed at speed). Above
  3.6 m/s the carrot wins. This trains hopping on the wheels, which is a fall risk on grass.
- `wheel_speed_reserve` (soft 34.5) plus the 36 rad/s clip vs `track_lin_vel_x` up to 4.5 m/s: the wheels cannot
  deliver the command (36 x 0.086 = 3.10 m/s), so the policy must use the legs; README admits the result is "a
  leg-assisted running gait, not a clean symmetric diagonal trot" (`README.md:146-147`). CLAIM.
- `no_command_motion` has no clamps in the deployed config (`rewards.py:107-119` only clamp when set), the case its
  own docstring warns about (`rewards.py:91-97`).

Terminations (FACT, `env.yaml:2468-2493`): time-out 14 s, trunk-ground contact >1 N, bad root state (|w|>20 rad/s,
|v|>12 m/s, joint vel >300, non-finite), NaN, wheel L-R separation <0.08 m. **No tilt termination**: `fell_over`
(70°) is popped in `phase1_env_cfg.py:472`. The organiser cuts the run at 70° pitch/roll; training lets the robot
continue past that unless the trunk touches. No leg/self-collision termination or penalty (no self-collision
sensor: `env_cfgs.py:145-147`).

## 6. Domain randomisation and curriculum

FACT, deployed values from `env.yaml:1185-1527` unless noted:

| Item | Range | Source |
|---|---|---|
| Wheel friction (all four share one draw) | 0.1–1.5 abs, once at startup | `env.yaml:1301-1369` |
| Trunk mass via pseudo-inertia alpha | e^(2α), α ∈ [−0.0735, 0.4309]; 20 % of envs fixed at nominal; re-drawn every 4–6 s on a global timer | `env.yaml:1433-1508`, `env_cfgs.py:89-100` |
| CoM shift | x,y ±0.07 m, z −0.03..+0.14 m | `rma2_env_cfg.py:149-155` |
| Motor gain (Kp, Kd, torque limits) | 0.90–1.10 | `rma3_env_cfg.py:257-266` |
| Supply voltage (saturation, no-load speed) | 0.85–1.05 | same |
| Torque constant | 0.90–1.10 | same |
| Wheel velocity-loop gain | 0.70–1.30 | same, `domain_randomization.py:284` |
| Encoder bias | ±0.015 rad, startup | `env.yaml:1370-1432` |
| Push | set base velocity: x,y ±1.0 m/s, z ±0.4, roll/pitch ±0.52, yaw ±1.0 rad/s every 3–6 s | `env.yaml:1273-1300` |
| Leg actuator delay | 1–4 physics steps (5–20 ms) | `env.yaml:205-206` |
| Obs noise | see section 3 | `env.yaml:432-512` |
| Terrain | 24 m tiles, flat 0.30, random rough 0.005–0.10 m 0.40, pyramid slope up/down to 25° 0.15+0.15; level curriculum | `rma3_env_cfg.py:383-398`, `phase1_highspeed_env_cfg.py:85-149` |
| Commands | vx cap ramps 3.0 -> 4.5 m/s over 24,000 control steps (~1000 iters), reverse cap 1.0; vy ±1.0; wz ±1.5; 7 s resample; 5 % standing, 35 % at cap, 10 % probe above cap, 5 % low-speed; 50 % heading envs | `rma3_env_cfg.py:217-236`, `curriculums.py:48-70`, `env.yaml:2494-2566` |
| Pose command | height −0.30..+0.05 m, pitch ±0.3, roll ±0.2 rad, 10 s resample | `env.yaml` commands.base_pose |

Mass claim conflict (CLAIM vs CLAIM): `env_cfgs.py:89-92` says trunk 7.312 kg, band −1/+10 kg;
`phase1_highspeed_env_cfg.py:160-162` says 6.80–18.65 kg, i.e. −1.1/+10.8 kg. The XML is not in the copy, so I
cannot check which is right.

Not randomised, but needed for the rules (FACT that it is absent, from the files above):
- No wheel radius, rolling resistance, observation delay, or command delay (`README.md:185-188` admits this).
- No wheel actuator delay.
- No soft ground: no sinkage, no sticky/mud model, no compliant contact. Friction is the only surface variable.
- Push is a velocity set, not a force. 1.0 m/s on 22.9 kg matches 250 N x 0.1 s ≈ 1.09 m/s (`rma_env_cfg.py:321`)
  only for the unloaded robot; with +10 kg it is stronger than the real push. Fine as a bound.
- Payload is applied to the trunk body only; it is redrawn mid-episode, which is a stronger test than the rule.
- Friction is one value for all four wheels (`shared_random: true`), so left/right split friction is never seen.

## 7. Evaluation evidence

- FACT: No logs, no TensorBoard files, no CSVs, no result JSON in the repo (`.gitignore:7-8` excludes `logs/`,
  `analysis/`). No sample sizes, no seeds beyond 42.
- FACT: `scripts/eval_dash_turn.py` (100 m dash at 0/10 kg payload, turns at 0.5/1.0/1.5 rad/s) and
  `scripts/sweep_robustness.py` exist but import the missing `eval_policy_dhav1w.py`; they cannot run.
- FACT: `scripts/sim2sim_mujoco_dhav1w.py:713-767` can load `final.pt` but does not add the CPG. Any sim2sim run
  of this policy above 3.0 m/s would run a different controller from the one trained.
- FACT: README selection rules (`README.md:156-171`) list the right gates (no falls, no self-collision, <70°,
  <80 % torque) but no result is recorded against them.
- Organiser actuator settings: training uses Kp 40/Kd 1 legs and the 14(1 − w/45) wheel curve with Kd 0.5
  (`dhav1w_constants.py`). GUESS: these match the organiser model (our memory says the official wheel line is
  14(1 − w/45)); I cannot confirm, the XML was removed.
- Every speed claim (5.0 / 5.5 m/s, `README.md:29,46-47`) is a training command range, not a measured speed.

## 8. Rule check

- Single policy: one network pair, but a hand-written CPG switches on with the command speed (gate 3.0 -> 3.6 m/s,
  `rma4_actions.py:26`). It is a continuous blend inside one controller, not a policy switch. GUESS: allowed, but it
  must live inside the TorchScript and be declared.
- Gains / model / interface: unchanged in deploy (`deploy.yaml:143-176`). Training randomises Kp/Kd x0.9–1.1 —
  that is DR, not a change of deployed gains. The 36 rad/s wheel clip is the policy's own output clamp; it must be
  inside `final.pt` because the organiser will only clip at its own limit.
- Interface risk (FACT): `final.pt` is not TorchScript; the CPG and the 36 rad/s clip are outside the network.
  The CPG needs an episode clock `t` that the organiser interface does not provide; a TorchScript wrapper would
  have to count its own calls.
- Evaluation detection: nothing found that reads the scene or detects the evaluator. Terrain and contact only
  appear in rewards and the critic.
- Fixed friction: not assumed (0.1–1.5 DR).
- Reproducibility (FACT): not reproducible as shipped. Missing: the phase-1 run config for `rma4_cpg_1000` (current
  `rma4_env_cfg.py` adds four rewards not in `env.yaml`); phase-2 logs and the exact iteration count (300 vs
  default 3000); env count of the deployed run; all training logs; `eval_policy_dhav1w.py`; a TorchScript export;
  the robot XML (removed on purpose for this review). Good part: `env.yaml` and `agent.yaml` dumps are complete
  and the phase-1 parent actor is in the repo bit-for-bit.
- Licences / external code (FACT): Apache-2.0 code (`LICENSE`), robot description under a separate organisers
  licence (`NOTICE:1-13`). RMA cited as Kumar et al. 2021 (`rma_model.py:3`); arXiv:2506.05516 cited for the
  wheel rate split (`rewards.py:1315`). Uses mjlab and rsl-rl (`pyproject.toml`). Derived from "DHAV-Hy / organisers
  locomotion training repository" (`NOTICE:1-2`).

## 9. Bugs and risks (files on the deployed path)

1. **Not submittable format.** `scripts/train_rma4_phase2.py:110` saves a state dict as `final.pt`. Scenario: the
   organiser calls `torch.jit.load("final.pt")` and gets "constants.pkl not found" (I reproduced this). FACT.
2. **CPG missing at deploy.** `rma4_actions.py:21-48` adds up to 0.5 rad thigh / 0.35 rad calf sinusoids above
   3.0 m/s inside the env only. `sim2sim_mujoco_dhav1w.py` has no CPG. Scenario: command 4.0 m/s in sim2sim or on
   the robot -> the residual policy runs without its gait prior -> trained behaviour is not reproduced. FACT
   (absence), outcome GUESS.
3. **CPG phase jumps when the command changes.** `rma4_actions.py:27-32` uses `phase = 2*pi*f(cmd)*t`, not an
   integrated phase. Scenario: at t = 10 s the driver moves the stick from 3.6 to 3.7 m/s, f changes by 0.04 Hz,
   the phase jumps by 2*pi*0.04*10 ≈ 2.5 rad in one step. Thigh targets jump by up to 2·0.21 rad. The jump grows
   with time, so on a 100 m dash (~30 s) it is worse. Training sees this only at 7 s resamples. FACT for the math.
4. **Episode clock is hidden state.** The CPG uses `episode_length_buf` (`rma4_actions.py:31`). The actor never
   sees the phase (README admits, `README.md:179-182`). A deployed wrapper must reproduce the exact clock from
   reset. Scenario: wrapper started 1 s before the run -> phase offset differs from what `phi` saw. GUESS impact.
5. **base_height uses world z on raised terrain.** `rewards.py:691-692` with `height_sensor_name: null`
   (`env.yaml:1642`) on 25° pyramid tiles (`env.yaml` terrain slope_range 0–0.466). Scenario: robot on a raised
   platform gets a large constant penalty and a gradient to crouch. FACT for code, magnitude GUESS (tile heights
   come from mjlab, not in repo).
6. **No 70° tilt termination.** `phase1_env_cfg.py:472` pops `fell_over`. Scenario: robot rolls to 80° and rights
   itself; training keeps the return, the organiser scores a fall. FACT.
7. **Deploy descriptor command range is stale.** `deploy.yaml:329-332` says vx [−1, 3], but the curriculum trains
   to 4.5 m/s (`curriculums.py:66`, `env.yaml:2555-2566`). `mjlab_writer.py:281-285` captures ranges at runner
   construction, before the curriculum runs. Scenario: an eval harness that trusts deploy.yaml clamps the command
   at 3.0 and never turns the CPG fully on. FACT.
8. **Privileged vector labels do not match code.** `observations.py:333-336` say "system COM" and "system
   principal moments"; code uses the base body's `body_ipos` and `body_inertia` only (`:368-371`), and ignores
   `body_iquat`. Also `e[9]` encodes only the motor gain, not voltage, torque constant or wheel loop gain
   (`observations.py:169-173`). Not a crash; it means `z` cannot carry those factors. FACT.
9. **Phase 2 trained 300 iterations, not 3000.** `final.pt` `iter=300` vs default `train_rma4_phase2.py:64`.
   No MSE log. Scenario: under-trained `phi` gives `z_hat` far from `mu(e)` on heavy payload / low friction. Impact
   GUESS; must be measured.
10. **Critic warm start is silent.** `rma2_rl_cfg.py:88-93` copies only shape-matching tensors. Fine here (414 in
    both), but any critic change resets parts silently. FACT.
11. **Checkpoint name is wrong.** `rma3_phase1_model_4999.pt` stores `iter 999`. Confuses reproducibility. FACT.
12. **slip_excess sign (current code only).** `rma4_rewards.py:187-188` compares `w_wheel x 0.086` with body vx for
    all four wheels. If left and right wheel joint axes are mirrored, one side reads a huge slip. GUESS (XML not
    available to check). Not in the deployed run.
13. **phase_contact frequency uses signed cmd** (`rma4_rewards.py:222`) while its gate uses |cmd| (`:137`). Minor,
    current code only.

Numerical: obs clip ±100 and action clip ±100 hide runaway values (`rl_cfg.py:293-301`). Wheel std reached 2.0
in the deployed actor (`final.pt` std values 2.01/1.95/2.11/2.07 vs legs ~0.6–0.7), so wheel actions are noisy
during training but deterministic at deploy. FACT.

## 10. Sim-to-real

Present (FACT): leg actuator delay 5–20 ms; DC-motor torque–speed curve on all joints; motor gain, voltage, torque
constant, wheel-loop DR; encoder bias; IMU/joint noise; friction 0.1–1.5; payload and CoM with mid-run changes;
velocity pushes; 25° slopes and 10 cm rough ground; 0.5 s history adaptation.

Missing for a 100 m dash on grass from standing:
- Soft ground (sinkage, rolling resistance, sticky mud) — friction alone does not model grass. README even notes a
  lower grass rolling limit (29.5 rad/s, `README.md:142`) but trains with 36 everywhere.
- Observation delay, wheel delay, IMU bias/drift.
- A start-from-standing test: commands are resampled as steps every 7 s, so a standing start is trained, but the
  acceleration to top speed is never measured.
- Tilt termination at 70° and a self-collision check.
- A TorchScript export with the CPG and clock inside and a test that it matches the env action term.
- Any measured run at all.

## 11. What S4 can reuse, and what to avoid

Reuse:
- **Two-phase RMA recipe** with on-policy phase 2 driven by `z_hat` (`train_rma4_phase2.py:119-159`): simple and
  correct in shape. Our S2 guesser can replace `phi`, and the `mu(e)` latent idea fits S4 if we feed S2's mu/sigma.
- **Privileged vector pattern** `rma_env_params` (`observations.py:140-174`) — read straight from the randomised
  model. Extend it with voltage, torque constant, wheel loop gain, delay, push state, and fix the CoM label.
- **1-D CNN history encoder** (`rma2_model.py:130-176`): 52,880 params on 25 x 60, cheap on a Pi.
- **DR ideas**: DC-motor voltage / torque-constant / wheel-loop split (`domain_randomization.py:221-314`);
  mid-episode payload redraw with a fixed nominal population (`domain_randomization.py:31-97`); per-env
  leg delay.
- **Reward terms worth testing**: per-command-std exp kernels plus a linear kernel for gradient at large error
  (`rewards.py:402-453,727-790`); `torque_reserve` and `joint_velocity_reserve` on the DC-motor curve
  (`rewards.py:536-617`); whole-body CoM support margin (`rewards.py:1961-2065`); `wheel_track_width`
  (`rewards.py:2121-2148`).
- **Std cap** at 4.0 to stop the wheel entropy runaway (`rl_cfg.py:253-284`) — a real lesson with a measured story
  (CLAIM in comment: wheel std 1.18 -> 84 over 10.6k iters).
- **Runtime invariant checks** on action/joint order (`rl_cfg.py:183-205`).

Avoid:
- A time-indexed open-loop CPG outside the network, keyed on `f(cmd)·t` (bug 3, 4). If S4 wants a gait clock,
  integrate the phase, put it in the obs, and put it inside the TorchScript.
- A wheel clip below the organiser limit unless S3 sets it for a reason; it forces leg running at 3.1 m/s.
- Absolute-z height and gravity-referenced orientation rewards on non-flat terrain.
- Carrots for flight / positive acceleration only (`leg_sweep`, `diagonal_flight`): gameable, and hopping is a fall
  risk on the real field.
- Training without the 70° termination.
- Shipping a state dict; S4 must export and test TorchScript from day one.

## 12. Coverage

Read fully, line by line: `README.md`, `checkpoints/README.md`, `train_rma4.sh`, `train_rma4_phase2.sh`,
`play_rma4.sh`, `pyproject.toml`, `requirements.txt`, `NOTICE`, `.gitignore`, `checkpoints/rma4_2000/agent.yaml`,
`checkpoints/rma4_2000/deploy.yaml`, `scripts/train_rma4_phase2.py`, `pulsar_loco/mjlab/rl/rma2_model.py`,
`pulsar_loco/mjlab/rl/rma_model.py`, `pulsar_loco/mjlab/rl/runner.py`, `config/dhav1w/__init__.py`,
`rma4_env_cfg.py`, `rma3_env_cfg.py`, `rma2_env_cfg.py`, `rma_env_cfg.py`, `phase1_highspeed_env_cfg.py`,
`phase1_env_cfg.py`, `env_cfgs.py`, `rl_cfg.py`, `rma2_rl_cfg.py`, `rma3_rl_cfg.py`, `rma4_rl_cfg.py`,
`mdp/observations.py`, `mdp/domain_randomization.py`, `mdp/rma4_actions.py`, `mdp/rma3_actions.py`,
`mdp/rma3_rewards.py`, `mdp/rma4_rewards.py`, `mdp/curriculums.py`, `mdp/terminations.py`,
`assets/dhav1w/dhav1w_constants.py`, `scripts/eval_dash_turn.py`.

Read in part (only the functions used by the deployed config): `mdp/rewards.py` (lines 68-121, 194-466, 477-706,
727-790, 838-920, 1267-1357, 1436-1512, 1529-1593, 1933-2148), `mdp/go2_parity_rewards.py` (112-160, 515-543,
641-760, 920-1020, 1188-1226). `env.yaml` sections rewards, observations, events, sim, terminations, commands,
curriculum, metrics, actuators (scene lines 1-430 skimmed by grep). `scripts/mjlab/train.py` (log path, flags,
delay override). `scripts/sim2sim_mujoco_dhav1w.py` (policy loader 680-775, grep for CPG/phase).
`pulsar_loco/deploy/mjlab_writer.py` (grep). `mdp/commands.py` (grep of sampler lanes). `sweep_robustness.py`
(header). Checkpoints opened with `torch.load`.

Not opened: `mdp/rma3_metrics.py`, `pulsar_loco/mjlab/rl/logging.py`, `terrains/*.py`, `scripts/_analytics.py`,
`_rewards.py`, `_scene_builder.py`, `_scene_load.py`, `_contacts.py`, `_actuator.py`, `_chase_cam.py`,
`_replay_recorder.py`, `_pose_frame.py`, `assets/dhav1w/LICENSE`, `LICENSE`. mjlab and rsl-rl sources are not in
the repo and not installed here, so behaviour of `pseudo_inertia`, `JointPositionAction` clip order and the
terrain origin heights is GUESS.

# B0 config sources (agy gemini-4-neon-high from the design pages, 2 Dec 2026; checked by the implementer)

Adapted to the code's field names: band_weights as a list, kind 'backward' -> 'reverse', resample_interval_s [3, 8] s [REASONED], DAgger field names.

> **Note on `distillation.teacher_columns` and `distillation.teacher_updates`:** Every `null` from the template has been filled; these two keys inside the expanded `distillation` object are strictly required to be `null` (`None`) by `DistillationConfig.__post_init__` in `deep/s4/robot_config.py` whenever `team_teachers` is configured (and are whitelisted in `optional` in `load_robot_config`).

---

| key | value | tag | citation/reason |
|---|---|---|---|
| `seed` | `0` | `[REASONED]` | Standard first seed for a single best-guess full run (first of a 0/1/2 3-seed set). |
| `device` | `"cuda:0"` | `[DESIGN]` | Template `b0.example.json` fixed default. |
| `updates` | `5000` | `[REASONED]` | ~491.5M env steps (`4096×24×5000`), ~5× Ajitesh's ~1,000-iteration warm-started specialist (`DESIGN answers` Q33) to cover from-scratch multi-terrain 0–11 m/s + PPO polish. |
| `checkpoint_every` | `250` | `[REASONED]` | Saves 20 evenly spaced checkpoints (every 5% of training) for battery evaluation and rollback. |
| `output_dir` | `"<LAUNCHER>"` | `[REASONED]` | User decision: keep launcher path placeholder `"<LAUNCHER>"`. |
| `world_pool_size` | `4096` | `[REASONED]` | Matches `ppo.env_count = 4096` so every parallel robot can run on a distinct sampled world. |
| `mirror` | `true` | `[DESIGN]` | User decision (mirror on); also `s4-st-4c` §2 & `s4-st-deepak` §1 (exact mirror augmentation/averaging). |
| `wheel_terrain_height` | `true` | `[DESIGN]` | `DESIGN answers` Q34 & `deep/s4/d109_defaults.py` (add privileged terrain height under each wheel to critic). |
| `robot.robot_xml_path` | `"<LAUNCHER>"` | `[REASONED]` | User decision: keep launcher path placeholder `"<LAUNCHER>"`. |
| `robot.default_joint_positions_rad` | `[0.1, 0.65, -1.33, 0.0, -0.1, 0.65, -1.33, 0.0, 0.1, 0.87, -1.33, 0.0, -0.1, 0.87, -1.33, 0.0]` | `[REASONED]` | User decision (exact 16-DoF default joint angles). |
| `robot.leg_action_bound` | `10.3476` | `[DESIGN]` | User decision; computed per `DESIGN answers` Q25 (`max |q_limit - q_default| / leg_action_scale`). |
| `robot.contacts_per_robot` | `64` | `[REASONED]` | User decision (`64` contact slots per robot). |
| `robot.constraints_per_robot` | `256` | `[REASONED]` | User decision (`256` constraint slots per robot). |
| `backend.joint_reset_noise_rad` | `0.05` | `[REASONED]` | Small ~2.9° joint reset perturbation, comparable to the 0–0.04 rad joint-zero offset range in `s4-st-spec` §5. |
| `backend.reset_keyframe` | `"stand"` | `[DESIGN]` | Template `b0.example.json` & `s4-st-contract` §2.5 (start standing). |
| `backend.always_delay` | `true` | `[DESIGN]` | `s4-st-in` §5 ("The actor must be trained with both delays drawn, so it never assumes a fresh frame") & `s4-st-spec` §5. |
| `backend.belief_include_commands` | `true` | `[DESIGN]` | `s4-st-in` §2 (S1 60-dim frame feeding S2 includes 3 velocity commands and 3 pose commands). |
| `backend.belief_include_physics` | `false` | `[FROM S2 EXPORT]` | 2 Dec: the frozen S2 (round-4 N1_s0) export takes exactly 60 channels, the S1 frame with commands and no derived physics channels; `true` crashed the first GPU run ("S2 channels must have shape (robots, n_channels)"). |
| `backend.physics_calibration` | `{}` | `[DESIGN]` | Template `b0.example.json` fixed default (nominal calibration). |
| `environment.region_top_m_s` | `11.0` | `[REASONED]` | Matches user decision top speed `11 m/s` so the full 0–11 m/s range and high-speed teachers are active from the start. |
| `environment.heading_gain_per_s` | `0.5` | `[DESIGN]` | Template `b0.example.json`, `s4-st-spec` §2 R7 & `s4-st-r6` §1 (`c_z = 0.5 · (ψ_target - ψ)`). |
| `environment.governor_rate_deadband_m_s2` | `0.5` | `[REASONED]` | Threshold separating steady cruise (`|du/dt| ≤ 0.5 m/s²`, 5° pitch limit) from launch/brake (`10°` limit) per `DESIGN answers` Q26 & `s4-st-spec` §3 C7. |
| `world.base.nominal_share` | `0.2` | `[TEAM]` | Template `b0.example.json`; `ARCHITECTURE_AND_TRAINING.md` (dark `c787840`, via `s4-st-r4` §1: 20% clean anchor envs). |
| `world.grip_split_share` | `0.2` | `[REASONED]` | Allocates 20% of worlds to split-grip patches (balancing 20% nominal anchors and 60% standard randomized worlds; `s4-st-spec` §5). |
| `world.grip_split_ratio_range` | `[0.25, 0.75]` | `[REASONED]` | Moderate-to-strong asymmetric split ratio (1.33×–4× friction contrast or 25%–75% split span) without collapsing one side to near-zero ice every time. |
| `commands.top_speed_m_s` | `11.0` | `[REASONED]` | User decision: top speed `11 m/s` (commands 0–11 m/s). |
| `commands.band_weights` | `{"0-1": 0.1, "1-3": 0.15, "3-5": 0.2, "5-8": 0.25, "8-9": 0.15, "9+": 0.15}` | `[DESIGN]` | `s4-st-spec` §1 (6 speed bands) & `s4-st-speed` §4 (higher weight on the 3–5 m/s transition and high-speed 5–9+ m/s bands). |
| `commands.kind_shares` | `{"forward": 0.75, "backward": 0.1, "standstill": 0.15}` | `[REASONED]` | Covers forward (6 bands, 75%), reverse (`R4`, 10%), and `c=0` standstill (`C12`/`R8`, 15%) per `s4-st-spec` §2 & §5. |
| `commands.sideways_share` | `0.15` | `[REASONED]` | Gives 15% of commands non-zero `c_y` (`|c_y| ≥ 0.08`, up to ±1.5 m/s) to train `R5_sideways` without diluting forward speed (`s4-st-spec` §2 & §5). |
| `commands.turn_share` | `0.2` | `[REASONED]` | Gives 20% explicit turn commands (`|c_z| ≥ 0.08`, up to ±2.0 rad/s) for `R6_turning`, leaving 80% for straight dashes / `R7_heading` hold (`s4-st-spec` §2). |
| `commands.pose_share` | `0.1` | `[REASONED]` | Draws non-zero height/pitch/roll pose targets on 10% of commands to train `R8_pose` (`s4-st-contract` §2.5). |
| `commands.pose_margin_fraction` | `0.1` | `[REASONED]` | Keeps sampled pose targets 10% inside the feasible envelope per `s4-st-contract` §2.5 ("widest safe height, pitch and roll with a margin"). |
| `commands.resample_interval_s` | `5.0` | `[REASONED]` | 250 policy ticks at 50 Hz; long enough to accelerate to 8–11 m/s and settle or execute a full stop/turn within an episode. |
| `commands.ramp_share` | `0.3` | `[REASONED]` | 30% ramped vs 70% stepped transitions to train both smooth driver ramps and abrupt dash starts/stops (`s4-st-r6` §1). |
| `commands.ramp_rate_m_s2` | `2.5` | `[REASONED]` | Reaches 11 m/s in ~4.4 s, comfortably within nominal traction (`μg ≈ 7.8 m/s²`) and the 10° launch/brake pitch limit. |
| `commands.is_capped_by_world` | `true` | `[DESIGN]` | `s4-st-r6` §1 ("drawn inside what the world allows") & `s4-st-spec` §2 R3 (world-feasible cap `v_max(w)`). |
| `stages.belief_path` | `"<LAUNCHER>"` | `[REASONED]` | User decision: keep launcher path placeholder `"<LAUNCHER>"`. |
| `stages.limiter_path` | `"<LAUNCHER>"` | `[REASONED]` | User decision: keep launcher path placeholder `"<LAUNCHER>"`. |
| `stages.spike_values` | `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` | `[DESIGN]` | `s4-st-in` §2 (S2 round 3 has exactly 12 two-part `(p, μ, σ)` heads) + `[REASONED]` zero-inflated spike baseline `0.0`. |
| `rewards.heading_sigma_rad` | `0.2` | `[REASONED]` | ~11.5° width gives strong slope against 2–5° dash drift while staying active up to `2.6σ ≈ 30°` (`s4-st-r1` §2, `s4-st-spec` §2 R7; tighter than `r10k` `σ≈0.316` in `REWARDS.md` §2d). |
| `rewards.pose_height_sigma_m` | `0.03` | `[TEAM]` | `validation/gate_check.py` (via `s4-st-deepak` §2: height within `±0.03 m` of target; `2.6σ = 0.078 m` spans `0.41–0.485 m`). |
| `rewards.pose_pitch_sigma_rad` | `0.1` | `[TEAM]` | `validation/gate_check.py` (via `s4-st-deepak` §2 & `s4-st-spec` §3 C7: steady pitch tolerance `≤ 5° ≈ 0.087 rad`, rounded to `0.1 rad`). |
| `rewards.pose_roll_sigma_rad` | `0.14` | `[TEAM]` | `validation/gate_check.py` (via `s4-st-deepak` §2 & `s4-st-spec` §3 C7: roll tolerance `≤ 8° = 0.140 rad`). |
| `costs.torque_shaping_weight` | `0.5` | `[REASONED]` | Weights continuous shaping above 60% of `τ_avail(ω)` (`s4-st-spec` §3 C3) below the `1.0` >80%/0.1 s saturation-run indicator (`max 0.2` at 100% torque). |
| `costs.body_jerk_weight_s` | `0.02` | `[REASONED]` | Equals one 50 Hz policy tick (`Δt = 0.02 s`), dimensionally matching `d(a_body)/dt` (`m/s³ × s = m/s²`) to the `|a_z| > 1.5 g` acceleration excess in `s4-st-spec` §3 C6. |
| `actor.initial_action_std` | `1.0` | `[DESIGN]` | `s4-st-4c` §2 (standard rsl-rl PPO default `1.0`, bounded per group by `spread_caps`). |
| `actor.action_std_floor` | `0.05` | `[REASONED]` | Prevents Gaussian std collapse and numerical instability while staying well below the `0.3` G21 limit. |
| `critic.popart_statistics_step` | `0.001` | `[REASONED]` | Standard PopArt EMA step size (`β = 1e-3`) for smooth multi-head value normalization (`s4-st-plan` §2 D70/D72). |
| `critic.popart_std_floor` | `0.01` | `[REASONED]` | Prevents huge normalized return spikes on sparse near-zero safety cost heads (`C1_fall`, `C2_leg_hit`). |
| `constraint.method` | `"barrier_cat"` | `[REASONED]` | User decision: barrier penalties + CaT (constraints as terminations) together (`s4-st-r6` §1 D58, overriding B0's barrier-only default). |
| `constraint.budgets.C1_fall` | `0.0` | `[DESIGN]` | `s4-st-spec` §3 C1 & `s4-st-speed` §5 D78 (`0` falls hard budget). |
| `constraint.budgets.C2_leg_hit` | `0.0` | `[DESIGN]` | `s4-st-spec` §3 C2 & `s4-st-speed` §5 D78 (`0` leg hits / self-contacts hard budget). |
| `constraint.budgets.C3_torque` | `0.05` | `[TEAM]` | `validation/gate_check.py` (via `s4-st-deepak` §2: legs above 80% torque `≤ 5%` of time; prevents false CaT triggers from the 60% shaping tail). |
| `constraint.budgets.C4_joint_acceleration` | `130.0` | `[DESIGN]` | `s4-st-jacc` §2 & §4 J2 (`~130 rad/s²` RMS allows 3 Hz fast running gaits ~126 rad/s² without forbidding running as `5 rad/s²` would). |
| `constraint.budgets.C5a_action_jitter` | `1.0` | `[REASONED]` | Tight unscaled leg action-jitter budget across all speeds (`s4-st-spec` §3 C5a, D80/D81), permitting smooth ~3 Hz leg swing (`ΣΔa² ≈ 1`) while catching spikes/chatter. |
| `constraint.budgets.C5b_speed_scaled_jitter` | `0.25` | `[REASONED]` | Tight at rolling speeds (`|c| ≤ 2`, scale `1.0`) and automatically relaxes 25× at 10 m/s per `s4-st-spec` §3 C5b (D81). |
| `constraint.budgets.C6_body_jerk` | `1.5` | `[DESIGN]` | `s4-st-spec` §3 C6 & `s4-st-deepak` §2c (`|a_z| ≤ 1.5 g` impact and body jerk budget). |
| `constraint.budgets.C7_attitude` | `0.02` | `[REASONED]` | Tight `~1.1°` excess tolerance beyond the built-in 8° roll / 5° steady / 10° launch-brake pitch bands (`s4-st-spec` §3 C7, Q26) to avoid CaT false triggers on tiny ripples. |
| `constraint.budgets.C8_height_hips` | `0.02` | `[REASONED]` | Tight excess tolerance beyond the built-in `0.41–0.485 m` height and `0.15/0.30 rad` hip bands (`s4-st-spec` §3 C8, Q26). |
| `constraint.budgets.C9_wheels` | `0.5` | `[REASONED]` | Allows modest contact slip (`≤ 0.5 m/s` equiv.) on low-grip/sand/mud while budgeting touchdown skid and >44 rad/s back-EMF overspin (`s4-st-spec` §3 C9). |
| `constraint.budgets.C10_stance` | `0.0` | `[DESIGN]` | `s4-st-spec` §3 C10 & `s4-st-deepak` §2c (`0` short stances `< 60 ms`). |
| `constraint.budgets.C11_cost_of_transport` | `1.0` | `[REASONED]` | Bounds mechanical CoT (`s4-st-spec` §3 C11) across high-speed gallops, slopes, and 20 kg payloads without choking top speed. |
| `constraint.budgets.C12_standstill` | `0.05` | `[DESIGN]` | `s4-st-spec` §3 C12 & `validation/gate_check.py` (via `s4-st-deepak` §2: `≤ 0.05 m` drift in 10 s at `c = 0`). |
| `constraint.budgets.C13_policy_spread` | `0.3` | `[DESIGN]` | `s4-st-spec` §3 C13 & `s4-st-4c` §2 (organiser G21 hard ceiling `σ < 0.3`). |
| `constraint.parameters.weights.C1_fall` | `20.0` | `[REASONED]` | Strong terminal barrier on top of episode termination / lost `V` (`s4-st-r1` §2; scaled above `F4` `-2.0` in `REWARDS.md` §2a for high-speed reward scale). |
| `constraint.parameters.weights.C2_leg_hit` | `10.0` | `[DESIGN]` | `s4-st-r6` §2b (Deepak's clearance barrier `−10`; closely matches Ajitesh's `−12` in `unified_p50/rewards.py`, `s4-st-rest` §1). |
| `constraint.parameters.weights.C3_torque` | `2.5` | `[TEAM]` | `train/constants.py` (F4 Aux-PPO `torque_sat -2.5`, via `REWARDS.md` §2a & §4.1 — the only team family passing all 23 gate scenarios on torque). |
| `constraint.parameters.weights.C4_joint_acceleration` | `0.00001` | `[DESIGN]` | `s4-st-r6` §2b & `s4-st-jacc` §5 D82 (Deepak/Ajitesh B0 fast-band penalty `−1e-5`). |
| `constraint.parameters.weights.C5a_action_jitter` | `0.01` | `[DESIGN]` | `s4-st-r6` §2b (Deepak's smoothness weight `−0.01`; also `F1`/`F4` in `REWARDS.md` §2c) applied unscaled per D80/D81. |
| `constraint.parameters.weights.C5b_speed_scaled_jitter` | `0.02` | `[DESIGN]` | `s4-st-r6` §2b (Deepak's leg action-rate weight `−0.02`; also `F1` in `REWARDS.md` §2c) with D81 speed scaling. |
| `constraint.parameters.weights.C6_body_jerk` | `0.2` | `[TEAM]` | `thou-shall-not-drift` / `thou-shall-not-climb` `env.yaml` (F1 `jerk -0.2`, via `REWARDS.md` §2b). |
| `constraint.parameters.weights.C7_attitude` | `2.5` | `[TEAM]` | `phase1_env_cfg.py` (F0 `body tilt -2.5`, via `REWARDS.md` §2c). |
| `constraint.parameters.weights.C8_height_hips` | `4.0` | `[TEAM]` | `rma4_env_cfg.py` (F2 RMA4 `body height -4.0`, via `REWARDS.md` §2c). |
| `constraint.parameters.weights.C9_wheels` | `0.5` | `[TEAM]` | `thou-shall-not-drift` / `thou-shall-not-climb` `env.yaml` (F1 `rolling slip -0.5`, via `REWARDS.md` §2c). |
| `constraint.parameters.weights.C10_stance` | `2.0` | `[REASONED]` | Strong barrier against `< 60 ms` micro-bounce exploits (`s4-st-deepak` §2c; 2× F0's `−1.0` wheel air-time penalty in `REWARDS.md` §2c). |
| `constraint.parameters.weights.C11_cost_of_transport` | `0.2` | `[REASONED]` | Modest efficiency pressure across speed bands that will not overpower `R1–R3` tracking/speed slopes (`s4-st-r1` §2). |
| `constraint.parameters.weights.C12_standstill` | `1.0` | `[TEAM]` | `train/constants.py` (F4 Aux-PPO `stand_still -1.0`, via `REWARDS.md` §2c). |
| `constraint.parameters.weights.C13_policy_spread` | `0.5` | `[REASONED]` | Gentle barrier above the `0.3` G21 spread budget, reinforcing `ppo.spread_caps` and `ppo.entropy` decay (`s4-st-4c` §2). |
| `constraint.parameters.cat_max_p` | `0.5` | `[REASONED]` | Standard CaT maximum stochastic termination probability cap (`0.5`) so severe constraint breaches terminate smoothly without killing early exploration. |
| `ppo.env_count` | `4096` | `[DESIGN]` | User decision & `s4-st-4c` §2 (rsl-rl default `4096` robots). |
| `ppo.steps_per_update` | `24` | `[DESIGN]` | User decision & `s4-st-4c` §2 (`24` steps per update). |
| `ppo.epoch_count` | `5` | `[DESIGN]` | User decision & `s4-st-4c` §2 (`5` PPO epochs). |
| `ppo.minibatch_count` | `4` | `[DESIGN]` | User decision & `s4-st-4c` §2 (`4` minibatches). |
| `ppo.clip_ratio` | `0.2` | `[DESIGN]` | User decision & `s4-st-4c` §2 (`ε = 0.2`). |
| `ppo.discount` | `0.99` | `[DESIGN]` | User decision & `s4-st-4c` §2 (`γ = 0.99`). |
| `ppo.head_discounts` | `{"C1_fall": 0.998, "C2_leg_hit": 0.995, "C3_torque": 0.995, "C12_standstill": 0.995}` | `[DESIGN]` | `s4-st-critic` §3–4 (`γ = 0.995` → 4 s, `0.998` → 10 s; longer horizon on hard safety/standstill cost heads while rewards keep `0.99`). |
| `ppo.gae_lambda` | `0.95` | `[DESIGN]` | User decision & `s4-st-4c` §2 (`GAE λ = 0.95`). |
| `ppo.learning_rate` | `0.001` | `[DESIGN]` | User decision & `s4-st-4c` §2 (`lr = 1e-3`). |
| `ppo.desired_kl` | `0.01` | `[DESIGN]` | User decision & `s4-st-4c` §2 (adaptive KL target `0.01`). |
| `ppo.value_loss_weight` | `1.0` | `[DESIGN]` | `s4-st-4c` §2 (standard rsl-rl PPO default `1.0`). |
| `ppo.value_clip` | `0.2` | `[DESIGN]` | `s4-st-4c` §2 ("value loss clipped", matched to `clip_ratio = 0.2`). |
| `ppo.max_grad_norm` | `1.0` | `[DESIGN]` | `s4-st-4c` §2 (standard rsl-rl PPO default `1.0`). |
| `ppo.reward_weights.R1_forward_0-1` | `2.5` | `[TEAM]` | `unified_p50/rewards.py` (via `s4-st-rest` §1: linear x tracking `+2.5`) & `train/constants.py` (F4 `track_vx 2.5`, `REWARDS.md` §2b). |
| `ppo.reward_weights.R1_forward_1-3` | `2.5` | `[TEAM]` | `unified_p50/rewards.py` (`s4-st-rest` §1) & `train/constants.py` (`REWARDS.md` §2b), keeping rolling band protected (`s4-st-spec` §2). |
| `ppo.reward_weights.R1_forward_3-5` | `3.0` | `[REASONED]` | Slightly boosted above `2.5` to reinforce the harder wheel-to-leg transition band (`s4-st-speed` §4: 3–5 m/s weak band). |
| `ppo.reward_weights.R1_forward_5-8` | `3.0` | `[REASONED]` | Strong tracking weight across the primary fast-gait scoring band (`s4-st-speed` §2: 6 m/s…vx_max). |
| `ppo.reward_weights.R1_forward_8-9` | `3.5` | `[REASONED]` | Elevated weight on the target winning band `8.6–9.0 m/s` (`s4-st-speed` §5 D78). |
| `ppo.reward_weights.R1_forward_9+` | `3.5` | `[REASONED]` | Elevated weight on the `9–11 m/s` stretch band (`s4-st-speed` §5 D78 & user top speed `11 m/s`). |
| `ppo.reward_weights.R2_progress` | `3.0` | `[REASONED]` | Midpoint between `race_env_cfg.py` (`2.0`, `REWARDS.md` §2b) and `unified_p50/rewards.py` (`6.0`, `s4-st-rest` §1) for steady pull below command without swamping barriers. |
| `ppo.reward_weights.R3_high_speed` | `0.5` | `[REASONED]` | Scaled down from Ajitesh sprint's `4.5` (`s4-st-rest` §1) because `(v-5.5)²` reaches `30.25` at `11 m/s`; `0.5` gives a balanced `2.0/(m/s)` slope at `7.5 m/s` without swamping safety costs. |
| `ppo.reward_weights.R4_backward` | `2.0` | `[REASONED]` | Slightly below forward `2.5` for the narrower `−2…0 m/s` reverse range (`s4-st-spec` §2 R4 & §5). |
| `ppo.reward_weights.R5_sideways` | `2.0` | `[TEAM]` | `rma4_env_cfg.py` (F2 RMA4 `track_vy 2.0`, via `REWARDS.md` §2b), gated on `|c_y| ≥ 0.08` (`s4-st-spec` §2 R5). |
| `ppo.reward_weights.R6_turning` | `2.5` | `[TEAM]` | `rma4_env_cfg.py` (F2 RMA4 `track_wz 2.5`, via `REWARDS.md` §2b; between F4 `1.0` and Ajitesh sprint `5.0`), gated on `|c_z| ≥ 0.08` (`s4-st-spec` §2 R6). |
| `ppo.reward_weights.R7_heading` | `1.5` | `[TEAM]` | `race_env_cfg.py` (F3 `heading drift 1.5`, via `REWARDS.md` §2d), paired with the `0.5` heading driver (`s4-st-spec` §2 R7). |
| `ppo.reward_weights.R8_pose` | `1.5` | `[REASONED]` | Comparable to F1 `stand pose 2.0` (`REWARDS.md` §2b), sufficient for accurate zero-speed pose tracking (`s4-st-spec` §2 R8) without distorting locomotion. |
| `ppo.entropy.start_coefficient` | `0.01` | `[DESIGN]` | User decision (`entropy 0.01 -> 0`) & `s4-st-4c` §2. |
| `ppo.entropy.end_fraction` | `0.8` | `[REASONED]` | Reaches `0` at 80% of updates (aligned with `d109_defaults.py` `0.75` fade end), leaving 20% to tighten `σ < 0.3` for G21 (`s4-st-4c` §2). |
| `ppo.entropy.shape` | `"linear"` | `[DESIGN]` | `deep/s4/d109_defaults.py` (`shape="linear"` schedule convention). |
| `ppo.spread_caps.leg_start_cap` | `1.0` | `[REASONED]` | Matches `initial_action_std = 1.0` so early leg exploration is unclipped (`s4-st-4c` §2). |
| `ppo.spread_caps.wheel_start_cap` | `0.5` | `[DESIGN]` | `s4-st-r6` §1 (Deepak lesson 2: cap wheel std) & `s4-st-4c` §2 (`σ` capped per group, A2/D96) + `[REASONED]` `0.5` starting cap. |
| `ppo.spread_caps.end_cap` | `0.25` | `[DESIGN]` | `s4-st-spec` §3 C13 & `s4-st-4c` §2 (guarantees margin below the organiser G21 hard ceiling `σ < 0.3`). |
| `ppo.spread_caps.end_fraction` | `0.9` | `[REASONED]` | Reaches `0.25` by 90% of updates, leaving a 10% polish tail strictly inside G21. |
| `ppo.spread_caps.shape` | `"linear"` | `[DESIGN]` | `deep/s4/d109_defaults.py` (`shape="linear"` schedule convention). |
| `distillation.enabled` | `true` | `[REASONED]` | User decision: enable team-teacher distillation (`dark c787840` and `dark 494e3252`). |
| `distillation.dagger.beta.start_beta` | `0.5` | `[DESIGN]` | `DESIGN answers` Q33 & `deep/s4/d109_defaults.py` (`BetaSchedule(start_beta=0.5, ...)`). |
| `distillation.dagger.beta.decay_per_round` | `0.12` | `[DESIGN]` | `DESIGN answers` Q33 & `deep/s4/d109_defaults.py` (`decay_per_round=0.12`). |
| `distillation.dagger.beta.floor_beta` | `0.15` | `[DESIGN]` | `DESIGN answers` Q33 & `deep/s4/d109_defaults.py` (`floor_beta=0.15`). |
| `distillation.dagger.max_sample_count` | `2000000` | `[DESIGN]` | User decision (DAgger cap 2,000,000), `DESIGN answers` Q35 & `deep/s4/d109_defaults.py` (`DAGGER_SAMPLE_CAP`). |
| `distillation.dagger.labelled_robot_count` | absent = all 4096 | `[USER 3 Dec]` | User 3 Dec 01:20 IST: "use all robots as labeled". Teachers run as per-robot CPU copies in worker processes (`deep/s4/distill/per_robot_policy.py`), both teachers at once. |
| `distillation.dagger.ticks_per_round` | `96` | `[DESIGN]` | Back to the approved value: 6 rounds x 96 ticks x 4096 robots = 2.36 M, the FIFO cap keeps the newest 2 M. |
| `distillation.dagger.rounds` | `6` | `[REASONED]` | Reaches the `0.15` beta floor by round 3 (`0.5→0.38→0.26→0.15`) plus 3 student-dominant rounds (`DaggerConfig` fields not pasted). |
| `distillation.dagger.steps_per_round` | `96` | `[REASONED]` | `4096×96 = 393,216` samples/round so 6 rounds (`~2.36M`) saturate the `2M` FIFO buffer cleanly. |
| `distillation.dagger.epochs_per_round` | `5` | `[REASONED]` | Matches PPO `epoch_count = 5` for balanced supervised fitting per DAgger round. |
| `distillation.dagger.batch_size` | `4096` | `[REASONED]` | Matches `ppo.env_count = 4096` for GPU-efficient supervised updates. |
| `distillation.dagger.learning_rate` | `0.001` | `[REASONED]` | Matches PPO `learning_rate = 0.001`. |
| `distillation.teacher_columns` | `null` | `[DESIGN]` | `deep/s4/robot_config.py` (`DistillationConfig.__post_init__` requires `None` when `team_teachers` is non-empty). |
| `distillation.teacher_updates` | `null` | `[DESIGN]` | `deep/s4/robot_config.py` (`DistillationConfig.__post_init__` requires `None` when `team_teachers` is non-empty). |
| `distillation.teacher_selection` | `"per_episode"` | `[REASONED]` | Valid option in `robot_config.py` (`per_episode` vs `speed_range`); chosen over `speed_range` because `dark 494e3252`'s speed split vs `c787840` is not specified in the provided docs. |
| `distillation.team_teachers[0]` | `dark_c787840` (paths `"<LAUNCHER>"`) | `[TEAM]` | User decision (teachers = `dark c787840` and `dark 494e3252` only); `dark c787840` (`ARCHITECTURE_AND_TRAINING.md`, `s4-st-r4` §1); path keys from `robot_config.py`. |
| `distillation.team_teachers[1]` | `dark_494e3252` (paths `"<LAUNCHER>"`) | `[TEAM]` | User decision (teachers = `dark c787840` and `dark 494e3252` only); path keys (`policy_path`, `deploy_path`, `scripts_dir`) from `robot_config.py`. |

## Implementer changes (2 Dec 01:40)
- constraint.method `barrier+cat` (the code name; agy wrote `barrier_cat`). CaT on C1 fall and C2 leg hit / self-contact only: threshold 0, scale 1, max probability 1 (any event ends the episode) [REASONED: user rule 0 falls / 0 self-contacts]; all other costs barrier only (CaT max probability 0) [REASONED: their units differ; no measured termination thresholds yet].

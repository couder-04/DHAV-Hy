# D08 — Deploy & runtime contracts

This division covers the files that tell the evaluator how to run a policy: `deploy.yaml` (767 files, 89 distinct), `agent.yaml`
(601), `env.yaml` (1,246), `MODEL_CARD.md` (31), the TorchScript export contract, and the code that reads them. The package
the organiser can see is `energy-dust/dark` `origin/main` at `f4859af` (5 Dec 05:06): `final.pt` `271feb8db788` with
`deploy.yaml` `c10f3a3879b6`. **Main caveat:** the local `dark/submission/` is not that package. It holds the 4 Dec `final.pt`
(`43eb9758ef52`) and an unpushed 6 Dec `deploy.yaml` (`fabbe21fe147`). The shipped `final.pt` also keeps one state value across
calls, and its `deploy.yaml` does not declare it.

## 1. What is here and which copy is current

| Kind | Files (distinct) | Where | Role |
|---|---|---|---|
| `deploy.yaml` | 767 (89) | GPU_Runner 435, dark-horse 54, hybrid_gait 40, dark 40, ops_kit 39, xfarm 23, part_train 22; 108 are `params/deploy.yaml`, 42 sit in `*/submission/` | runtime contract the evaluator reads |
| `agent.yaml` | 601 | parent dir `export` 108, `params` 105, `policy` 61, `submission` 35 | rsl_rl runner config; organiser: "for sanity checking" (1 Nov) |
| `env.yaml` | 1,246 | 249 mjlab run dumps, 997 envsuite farm descriptors | training env record / bench scenario (§7) |
| `MODEL_CARD.md` | 31 (20) | dark, ops_kit org_shadow, stable_mk7, swarming_bots, dark-horse, policies, xfarm starter copies | human description plus file hashes |
| `model.card`; `SHIP.json`, `deploy.yml` | 1 (`xfarm/xfarm/templates/model.card`); 0 | — | template only; the others exist in code and conv log only (§8) |

Submission packages (SHA-256 prefixes; byte sizes of `final.pt`):

| Package | `final.pt` | `deploy.yaml` | `agent.yaml` | `MODEL_CARD.md` | Status |
|---|---|---|---|---|---|
| `dark` `origin/main` `f4859af`, 5 Dec 05:06 | `271feb8db788`, 3,974,756 B | `c10f3a3879b6` | `15ffde0a6e3a` | `48995da008d7` | shipped ("Add files via upload"); only in `dark/.git`, ref fetched 6 Dec 11:06 |
| `dark/submission/`, local `2c0aeb7`, 6 Dec 08:27 | `43eb9758ef52`, 3,970,560 B (4 Dec, `93fb117`) | `fabbe21fe147` | `194e04cb5a95` | `9f2f110fe828` | local `main` is 1 ahead, 4 behind; byte-equal to `ops_kit/runs/org_shadow/submission/` |
| `dark/Single_Network/submission/` | `43eb9758ef52` | `c10f3a3879b6` | `194e04cb5a95` | `7ac0d8dbd655` | 4 Dec copy |
| `final_benchmark_bundle/candidate_A_v30_ppo_it030/` | `fd7f56f60f50` | `c10f3a3879b6` | `194e04cb5a95` | MANIFEST.txt | finalist A (shipped weights) |
| `final_benchmark_bundle/candidate_B_v27_r1/` | `9912f2083044` | `c10f3a3879b6` | `194e04cb5a95` | MANIFEST.txt | finalist B |
| `hybrid_gait/submission/` (branch `speed-fixes`, uncommitted, 22 Nov) | `c6f12bae609a`, 1,548,659 B | `b9c166ba141a` (105 copies) | `37a9d23e81cf` | `d99bf645fdb6` | packaged, not submitted (conv log p. 247) |
| `swarming_bots/` (`1400a42`, 3 Dec) | `30d4af60de99`, 7,797,604 B | `16690f74bcf8` | `79eb06fa8a55` | `dc11fb02bea8` | the `dark@53e0e01` (3 Dec) submission |

The 8 MLP tensors inside `271feb8db788` equal those of `43eb9758ef52` bit for bit, and those equal candidate A (`fd7f56f60f50`,
max weight difference 0.0). The origin and local `deploy.yaml` differ only in the actuator block (§2), so merging the local
commit would also need the origin card's deploy hash line (`c10f3a…`) redone.

## 2. The template and the schema (v2)

The organiser template is `dark@b9a62dc:submission/deploy.yaml` (`53cf4105e144`, 1 Nov starter; 14 byte copies in xfarm starter
copies and `draco-multi-teacher`). `dark/xterra_loco/deploy/mjlab_writer.py` `dump_deploy_descriptor()` writes
`<log_dir>/params/deploy.yaml` from the live training env, so the twist ranges are the training command ranges. The
`organizer_kit/.../submission/deploy.yaml` (`1e4a462501c6`) is **not** the template. It is a team GRU file (clip ±40, H 10/10,
`vx_max` 7.0), byte-equal to `dark-alt/submission/` and `pulsar-design/policies/submission_2026-11-08/`.

| Field | Type / units | Template `53cf41` | Shipped `c10f3a` | Local `fabbe21f` |
|---|---|---|---|---|
| `schema_version` | int | 2 | 2 | 2 |
| `joint_names` = `action_joint_order` | 16 names: FL, FR, RL, RR × hip, thigh, calf, wheel | same in all 767 files | same | same |
| `default_joint_pos` | 16 × rad | INIT_STATE (see D02 §4) | same | same |
| `init_pos_z` | m | 0.45 | 0.45 | 0.45 |
| `stiffness` (kp) per leg | N·m/rad, hip/thigh/calf/wheel | 40, 40, 40, 0 | same | same |
| `damping` (kd) per leg | N·m·s/rad | 1, 1, 1, 0.5 | 1.15, 0.2, 0.05, 0.9 | same as shipped |
| `effort_limit` | N·m | 40, 40, 80, 14 | same | same (writer publishes the locked rating) |
| `actuator` `kind` | per joint | `dc_motor` ×16 | `dc_motor` ×16 | `mirrored_p50` ×12 + `dc_motor` wheels |
| `actuator` `saturation_effort` | N·m | 40, 40, 80, 14 | same as template | 38.71, 38.71, 77.42, 14 |
| `actuator` `velocity_limit` | rad/s | 19.0315, 19.0315, 9.51575, 45 | same as template | 24.3349, 24.3349, 12.1674, 45 |
| `actuator` `gear_mult` | — | absent | absent | 1, 1, 2, null |
| `actions` `Pos_*` | joint_position, `scale` [0.125, 0.25, 0.25], `use_default_offset` | same in all 766 with actions | same | same |
| `actions` `Vel_*` | joint_velocity, `scale` 5.0, `clip` rad/s | ±45 | ±60 | ±60 |
| `raw_action_clip` | raw action units | 100 | 100 | 100 |
| `observations` | 7 ordered terms; scale, clip ±100, noise metadata | see §3 | same | same |
| `num_one_step_obs` | dims per frame | 60 | 60 | 60 |
| `history_size` / `history_length` | total frames / deprecated alias H−1 | 6 / 5 | 10 / 9 | 10 / 9 |
| `history_layout`, `history_backfill_first_frame` | enum, bool | `term_major_oldest_first`, true | same | same |
| `policy_dt` / `decimation` / `sim_dt` | s / int / s | 0.02 / 4 / 0.005 | same | same |
| `pose_command` | `nominal_height` m; height offset m, pitch and roll rad | 0.44049; −0.3..0.05, ±0.3, ±0.2 | same | same |
| `twist_command` | m/s, m/s, rad/s | x −1.0..0.5, y ±0.5, yaw ±0.5 | x −0.5..8.0, y ±0.5, yaw ±1.0 | same as shipped |
| `commands.vx_max` | m/s | absent | 8.0 | 8.0 |

Writer rules: a missing `history_layout` means legacy `step_major_newest_first` (a wrong layout is "silent garbage"); the pose
height is an offset from `nominal_height`. For `mirrored_p50` legs, saturation is the plateau and the velocity limit is the
zero-torque root of `tau(w) = min(38.71, 53.34 − 0.9759 w − 0.04997 w²)`, with `tau_j(w) = g·tau(g·w)` (law in D01). The
writer never emits `commands.vx_max`. That block is added by hand or by the xfarm export (§6).

## 3. What the policy sees and outputs

```
obs (B, 600), term-major, frames oldest -> newest, n1 = 60, H = 10 (shipped); missing history backfilled with the first frame
  velocity_commands 3 [0:30] | base_ang_vel 3 ×0.25 [30:60] | projected_gravity 3 [60:90] | joint_pos_rel 16, wheels zeroed
  [90:250] | joint_vel_rel 16 ×0.05 [250:410] | last_action 16 [410:570] | pose_commands 3 [570:600]
action (B, 16), clipped to ±raw_action_clip (100)
  legs:   q_target = default_joint_pos + [0.125, 0.25, 0.25] · a      (PD: kp 40, kd per deploy.yaml)
  wheels: w_target = clip(5.0 · a, −clip, +clip) rad/s                (±60 shipped, ±45 template)
```

The organiser PDF (p. 4) specifies 16 targets at 50 Hz from joint states and IMU (or history). The evaluator does not clip policy
output (Discord summary). At scale 0.25, ±100 raw is ±25 rad, so the raw clip never binds on legs.

## 4. Distribution across the 767 files

Top-level keys: `schema_version` and `history_size` are in all 767. Every other core key (joints, actions, gains, actuator,
observations, timing, history fields, `raw_action_clip`, `pose_command`, `twist_command`) is in 766. The exception is
`walkthrough/dummy-policy/deploy.yaml`, which holds only H 10 and `commands`. Optional keys: `stateful` 288, `commands` 281, `gait` 273,
top-level `vx_max` 159, `wheel_mode` 38 (all null), `cpg_prior` 38, `policy_state` 22, `history_init` 6 (5 `current`, 1 `standing`).

| Field | Values (file count) |
|---|---|
| `default_joint_pos` | INIT_STATE 759; stand pose (±0.1, 0.65/0.87, −1.33) 7 = `policies/pulsar_s3off_stage1f` + 6 `deep_arch/policies/*` (6 Dec 08:48, newer than D02's 760 count); none 1 |
| kp per leg | [40, 40, 40, 0] 760; [80, 227, 147, 0] 6 (GPU_Runner xterra_1151/1154/1172, train-speedv7/v7b/v8, 15 Nov, H 1) |
| kd per leg (all four legs equal in every file) | [1, 1, 1, 0.5] 649; [1.15, 0.2, 0.05, 0.9] 96; [1, 0.5, 0.3, 0.5] 12; [2, 7.2, 3.6, 0.6] 6; [1, 1, 1, 0.6] 3 (1106 policy) |
| `effort_limit` | [40, 40, 80, 14] 755; [38.71, 38.71, 77.42, 14] 11 |
| action scales | [0.125, 0.25, 0.25] + 5.0 in all 766 |
| wheel clip rad/s | ±45 635, ±60 52, ±36 38, ±40 28, ±35 7, ±50 3, ±34 2, ±38 1 |
| (`history_size`, `history_length`) | (6, 5) 579; (10, 9) 113; (25, 24) 38; (10, 10) 28; (1, 0) 6; (50, 49) 2; (10, none) 1 |
| `num_one_step_obs` | 60 in 572; 70 in 194 (8th term `gait`; GPU_Runner 160, emin_job- 11, part_train 9; none in a `submission/`) |
| input width n1 × H | 360 385, 420 194, 600 141, 1500 38, 60 6, 3000 2 |
| `decimation` @ `sim_dt` | 4 @ 0.005 712; 20 @ 0.001 54; `policy_dt` 0.02 in all 766 |
| `actuator.kind` | `dc_motor` only 764; with `mirrored_p50` 2 (local `dark/submission`, `ops_kit/.../org_shadow/submission`) |
| `twist_command.lin_vel_x` | [−0.5, 8.0] 263, [−0.5, 6.0] 172, [−0.5, 7.0] 37, [−1.0, 2.5] 34, [−0.5, 0.5] 32, [−0.5, 3.0] 28, [−1.5, 11.0] 22 |
| `ang_vel_z` / `lin_vel_y` | ±0.5 579, ±1.0 113, ±1.5 26, ±2.0 22 / ±0.5 653, ±1.0 67 |
| `vx_max` (commands or top level) | none 472; 8.0 167; 3.0 35; 3.5 32; 6.2 22; 6.0 12; 7.0 11; 11.0 7; 3.4 3; 2.35 2; 6.5 2; 1.0 1; 5.0 1 |

`vx_max` placement: both `commands` and top level in 145 files (all equal to the twist max); `commands` only in 136 (96 equal,
29 below, 11 above); top level only in 14 (10 above, 4 equal). `deepak_HIM-PPO` sets 8.0 against a trained 5.6; the rarl
`src/submission` sets 6.5 against 6.0. Most common hashes: `30381b2a5f8c` ×108, `b9c166ba141a` ×105, `1fbc8be36995` ×62.

Anomalies:
- **(10, 10) violates the v2 alias rule** in 28 files, including the organizer_kit/dark-alt GRU copies, Aux-PPO, `deepak_HIM-PPO`,
  `fast_aux` and pulsar `submission_2026-11-08`. envsuite reads only `history_size`, so these load as 10 frames.
- **P50 numbers under a `dc_motor` label** in 11 files: `dark/sf28_full/components/{stair_s8,sprint_H15b}`, their ops_kit
  org_shadow copies, and GPU_Runner xterra_1304–1310 `sf_*` (28–29 Nov), all with saturation 38.71/77.42 and velocity limit
  24.335/12.1675. A DC-law reader treats these as a linear droop.
- `stateful` reasons: "CPG phase, amplitude, speed reference, launch latch…" 252, "…bounded lunge…" 21, "blind proprioceptive
  afterburner…" 13, "speed-switch blend…" 2; `policy_state`: GRU `state_size` 256 (10), `v4_supervisor_4net_composite` (rest).

## 5. Shipped file vs template, and how it got there

Against the template, the shipped `c10f3a` changes kd (1.15/0.2/0.05/0.9), wheel clip ±45 → ±60, history 6 → 10 frames,
`lin_vel_x` −1.0..0.5 → −0.5..8.0, `ang_vel_z` ±0.5 → ±1.0, and adds `commands.vx_max` 8.0. Everything else is unchanged; the
local `fabbe21f` also replaces the actuator block. Organiser rules (Discord summary; `_aerofreak_extract/AEROFREAK_FILTERED.md`):
kp, kd and default positions may change, wheel kd ≤ 1.5; "Do not change action scales, limits, torques, velocities, or
observations"; history length may change, ordering may not (kit README). 18 Nov 10:42: "actuator blocks, effort limit, wheel vel
clip, policy_dt … will be fixed in the final eval". So the ±60 clip and both actuator blocks matter only to team tools.

`git log dark -- submission/deploy.yaml` (selected):

| Commit, date | Change |
|---|---|
| `b1f047f` 1 Nov | starter: H 6/5, x −1..0.5, kd 1/1/1/0.5, clip ±45 |
| `3b75aae`, `67f4447`, `1af6b85` 4 Nov | H 10/10 then 10/9, clip ±40, x −1..3.5, `vx_max` 3.5 added |
| `11c0ccc`, `9e9c04c` 8 Nov | H 10/10, `vx_max` 7.0 (sprint router, distilled GRU) |
| `e00c647` 12 Nov | 1106 policy: `vx_max` 3.4, x −0.5..6.0, wheel kd 0.6 |
| `2d8051d` 16 Nov, `62d9c6a` 20 Nov | H 6, x −0.5..6.5, `stateful` + `gait`; then kd 1.15/0.2/0.05/0.9, x 7.5 |
| `1f6ae92` 23 Nov, `c787840` 29 Nov | x to 11.0, then −1.5..11 with decimation 20 |
| `494e325`, `5ac16ed` 1 Dec | H 10/9, `vx_max` 8, clip ±60; then gear composite H 6, dec 20 (`16690f74bcf8`) |
| `93fb117` 4 Dec 00:59 | stateless MLP, `c10f3a` (the 3 Dec 6-network `53e0e01` kept `16690f74bcf8`) |
| `2c0aeb7` 6 Dec 08:27 (unpushed) | actuator block → `mirrored_p50` + `gear_mult` (`fabbe21f`) |

Organiser upstream: `b4336ec` (4 Nov 22:33) "Require TorchScript for final.pt, add the exporter"; at 4 Nov 23:28: "make sure your
deploy.yaml has the correct max speed your policy is trained to". The kit README (`eca3539`) ties "velocity limits" to the
actuator envelope ("replayed against a different actuator envelope"). The team read the Discord line as the command range. Which
meaning the organiser intended is unverified.

## 6. TorchScript export contract and who reads the files

Contract (`dark/scripts/export_final.py` docstring, organiser `b4336ec`): input `(B, obs_dim)` exactly as `deploy.yaml` describes;
output `(B, 16)` deterministic mean; "no side effects, no hidden state between calls unless your deploy.yaml says so". `--check`
fails if the output width ≠ 16; the team added 600 to its probe widths (`c910762`). Rules over time: 3 Nov, single policy, no
switching (conv log p. 48); 4 Nov, one actor, 16 targets, 50 Hz, privileged encoders outside the export, recurrent state inside
(p. 110); 16 Nov "Yes, Yes" to hand-written switching and learned gating (p. 200); 18 Nov "as long as your torchscript contains
everything, you can do whatever you want" (in force); 21 Nov "num_one_step_obs must be 60", no privileged fields.

Shipped modules, measured here (torch 2.15, `xfarm/.venv`):

| `final.pt` | Class | Params | Input | State across calls | `reset()` | Declared in `deploy.yaml` |
|---|---|---|---|---|---|---|
| `271feb8db788` (shipped) | `CleanRouterV30Polished`: MLP 600-768-512-256-16 ELU + command guard | 990,736 + 1×1 `wob_ema` buffer | 600 | **yes**: same input gave outputs up to 0.063 apart after 5 wobbly sprint calls | no; clears when `last_action` = 0 or `vx_cmd` < 2.5 | **no** |
| `43eb9758ef52` (local) | `Sequential` MLP | 990,736 | 600 | no | no | n/a |
| `c6f12bae609a` (hybrid_gait) | `GaitPolicy` (actor 420-512-256-128-16 + CPG) | 381,840 | 360 | yes | yes | yes (`stateful:`) |
| `30d4af60de99` (swarming_bots) | `FlatExactF13f`: 6 sub-networks + switching | 1,618,689 + 42 buffers | 360 | yes | yes | **no** |

Input columns 570:600 (`pose_commands`) carry zero first-layer weights. The `271feb8d` guard reads the newest command, gravity
window and `last_action`; above `vx_cmd` 5.2 m/s it can scale the command down (card: 4.8, 2.5, or 1.2 m/s on `|g_x|` > 0.34).
The organiser's `sim2sim_mujoco_dhav1w.py` calls only `estimator.reset()` on the first frame, never a top-level `reset()`. That
is a risk for `reset()`-based modules; the shipped guard avoids it because the backfilled first frame has `last_action` = 0.

| Reader | File | Reads | Notable behaviour |
|---|---|---|---|
| Organiser eval (public proxy) | `dark/scripts/sim2sim_mujoco_dhav1w.py`, `eval_policy_dhav1w.py`, `scripts/eval_hs_dhav1w.sh` | `deploy.yaml` next to the policy, else `params/` or the parent's `params/`; joints, actions, gains, obs order, n1/H, layout, backfill, raw clip, `init_pos_z`; `env.yaml`/`agent.yaml` from `params/` | ignores `twist_command` and `vx_max` (own command battery); hidden final script not shared |
| Actuator model | `dark/scripts/_actuator.py` | origin: `dc_motor` block, else fallback 40/19.0315, 80/9.5157, 14/45 | `mirrored_p50` + `gear_mult` honoured only in unpushed `2c0aeb7` |
| envsuite bench | `environments/envsuite/contract.py` (= `sim2real-bench/envsuite/contract.py`), `sim.py` | everything plus `history_init`; rejects other layouts; `resolve_command_limits`: explicit > `deploy.yaml` > config > default (`vx_max` 5.0 since v1.2.1, 3.0 before) | **ignores `actuator.kind`/`gear_mult`**: with `fabbe21f`, legs get a linear droop 38.71 → 0 at 24.33 rad/s (drive 22.80 vs P50 38.58 N·m at 10 rad/s; 6.90 vs 13.834 at 20) before any suite hardware cap |
| HIL | `ops_kit/hil/onboard.py`, `hil.py`, `rclink.py`, `sim2real_bench/s2r_plant.py` | `final.pt` + `deploy.yaml` beside it, both hashed into the handshake; stick span from `twist_command` (default −0.5..8, ±1, ±3), 11-bit | `S2R_PLANT=p50` (default) replaces the deploy law, wheels 34 rad/s |
| xfarm | `xfarm/xfarm/export.py`, `ship.py`, `checks.py` | export adds `commands` (deploy > speed curriculum > default) + `history_init`; ship checks schema 2, joint order, obs = n1 × H, trained velocity box from `env.yaml` | `checks.py` fails recurrent modules, which is stricter than the organiser (conv log p. 205); `_speed_params` swallows `yaml.YAMLError` on python tags (conv log p. 187, 204) |
| Isaac bench | `isaac-policy-bench/scripts/gen_robot_yaml.py`, `validate_configs.py` | history, layout, `twist_command` | — |

Command scaling: "Command is a 0 to 1 mapping, where 1 equals vx_max from deploy.yml" (conv log p. 48, 50). envsuite maps RC 1.0
to these limits and HIL maps the stick to `twist_command`; both are 8.0 when shipped. Measured peaks: 6.09 m/s (4 Dec card), 4.70 m/s flat (5 Dec card).

## 7. `agent.yaml` and `env.yaml`

`agent.yaml`: 579 rsl_rl `OnPolicyRunner` dumps (580 fail `yaml.safe_load` on `!!python/tuple`), 21 free-form descriptors (e.g.
`swarming_bots`, `stable_mk7/submission`, the organizer_kit copy), and `dark-alt/submission/agent.yaml`, which is invalid YAML.
Actors: MLPModel 525, RMAPrivilegedMLPModel 31, HIMActor 11, RNNModel (GRU) 6, GuessActor 5, TCNMLPModel 1; [512, 256, 128] in
572, ELU in 585. Readers: `export_final.py` (activation only), sim2sim, xfarm ship. **Mismatch:** local `194e04cb5a95` (also
bundle A/B) says actor 512-256-128, the net is 768-512-256, and the local card claims agent.yaml says "768-512-256". Origin
`15ffde0a6e3a` fixed `hidden_dims` but keeps `run_name: mlp_512_256_128_elu`.

`env.yaml` has two roles. (a) 249 mjlab run-config dumps (`params/env.yaml`: scene, observations, actions, events, rewards,
terminations, commands, curriculum; 242 at decimation 4, 7 at 20; all fail `safe_load`), read by sim2sim `_rewards.py`, xfarm ship
`trained_limits()` and export `_speed_params`; not part of the submission. (b) 997 envsuite farm scenario descriptors
(`envsuite/farms/<farm>/environments/<name>/env.yaml`: 946 `uses:`, 51 `course:`, 44 `driver: true`; median 23 B).

## 8. MODEL_CARD.md, SHIP.json, final bundle

The organiser example card (`5353213fff7c`, in xfarm starter copies) has the headings Overview, Interfaces, Training, Artifacts,
Evaluation, Known limitations, Reproducing, Provenance. `xfarm ship` asserts the same headings. The team cards are free-form.

| Card | Claims checked here | Verdict |
|---|---|---|
| origin `48995da008d7` | file hashes; 990,736 params; guard; `wob_ema` "auto-reset"; 0/255 falls on 3 official_bench corners; 0/390 self-collisions | hashes and params match; state verified (§6); bench numbers not rerun |
| local `9f2f110fe828` | hashes; "stateless"; `agent.yaml` "768-512-256" | hashes match; stateless verified; the agent.yaml claim is false |
| `hybrid_gait` `d99bf645fdb6` | 82/82 battery, 5.83 m/s mean dash | conv log p. 247–248: `final_weights.pt` expects 420 inputs, `final.pt` 360; `vx_max` 8.0 vs ~5.8 m/s |
| `swarming_bots` `dc11fb02bea8` | "single neural network", 7.95 m/s over 100 m, torque gate exceeded in 7/7 | single module of 6 sub-networks; internal state verified but undeclared |

Card latency figures are not Pi measurements: local "~0.13 ms x86; ~3–5 ms on Raspberry Pi 4" (also in
`final_benchmark_bundle/INSTRUCTIONS.md`); origin "0.165 ms x86; ~3.5–5.8 ms Pi 4"; hybrid_gait M4 0.52 ms mean × an assumed 10×
(A76; the Pi 4 is an A72); swarming "~4 ms p99 … estimate (6x)". The same MLP on the team Pi (D07, 4 Dec, finalist A): REAL
compute p50 6.18 / p99 6.51 ms (1 thread, daemons on); applied mean 12.3 ms = REAL 7.8 (compute ~7.4 + Pi I/O ~0.4) + MODEL 4.4
(CAN 2.0 + motor-frame wait; assumed until calibrated on the robot) + RIG 0.0. RIG reached the simulated robot in 0 of 41 runs;
RIG Ethernet + Mac p99 ~1.6 ms was measured, not applied. The guard's extra Pi cost is unmeasured.

`SHIP.json` does not exist (`ship/` is gitignored and absent). Per `xfarm/xfarm/ship.py` (`fdd78b0`, 4 Nov) it sits next to
`submission/` and holds schema 1, `created_utc`, run, iteration, suite, score, SHA-256 of the 5 files, source paths, the evaluated
policy hash, xfarm/envsuite commits, `velocity_fixed`, `forced`, warnings and checks. `final_benchmark_bundle/INSTRUCTIONS.md`
restates a "Strict Runtime & Physics Contract" with the pre-6-Dec actuator (40 N·m, 19.0315 rad/s).

## 9. `submit/config/`

Three JSON training configs from the pre-competition Unitree Go1 mock problem statement (30–31 Oct), not DHAV contracts:
`part_b_train_config.json` (1,383 B; SB3 PPO pi/vf [256, 256], 50 Hz, physics dt 0.002, action repeat 10, obs 48, act 12),
`part_c_train_config.json` (974 B; Go1 + 4 wheels, [128, 128], obs 14, act 4), `unified_slip_train_config.json` (2,658 B; obs
student 56 / teacher 66, act 16, reward weights, actuator 22 N·m / 28 rad/s, curriculum).

## 10. Consequences

- `origin/main` `f4859af` is the shipped package; local `dark/submission/` is the 4 Dec MLP plus an unpushed 6 Dec descriptor.
  Reconcile before any push, and take `deploy.yaml`, `agent.yaml` and the card from one commit.
- The shipped `final.pt` holds undeclared state (`wob_ema`), against the exporter's "no hidden state … unless your deploy.yaml
  says so". It is harmless if each run starts from a zero `last_action` frame; a `stateful:` entry would settle it.
- Actuator block, effort limit, wheel clip and `policy_dt` are fixed by the organiser. The 6 Dec P50 edit changes team tools only,
  and envsuite misapplies it as a linear droop until `contract.py` reads `kind`/`gear_mult`.
- `vx_max` is a team convention (absent from the template, ignored by the public eval). If full stick maps to it, 8.0 m/s is ~1.3×
  the best measured speed (6.09 m/s). Card Pi latencies are estimates; the Pi measured REAL compute p50 6.18 ms (D07).
- 28 files break the v2 history alias, 11 mislabel P50 numbers as `dc_motor`, 194 carry n1 = 70 (barred by the 21 Nov rule).

## 11. Corrections to D08 membership

| Entry | Problem | Moved to |
|---|---|---|
| `submit/config/` | Go1 mock-PS SB3 training configs, not DHAV deploy contracts | D19 (training configs), next to `go1_velocity_rl` (D02) |
| `**/env.yaml` (997 farm descriptors) | envsuite scenario definitions, not policy contracts | D04 |
| `hybrid_gait/submission/final.pt`, `submission/final.pt` | weights; only their interface facts (§6) belong here | D19 |
| `SHIP.json`, `deploy.yml`, `model.card` | no such files (except the xfarm `model.card` template); conv log and code only | stays as conv-only note |
| `_whatsapp_xterra_extract/organizer_kit/.../submission/*.yaml` | team GRU files (dark-alt, 8 Nov), not the organiser template | note in D13; contract facts here |
| `dark` `origin/main` submission (`f4859af`) | shipped package exists only in git, missing from names.txt | add to D08 |
| `dark/xterra_loco/deploy/mjlab_writer.py`, `dark/scripts/export_final.py`, `xfarm/xfarm/templates/model.card` | schema writer and export contract, not listed by name | add to D08 |
| `envsuite/contract.py` (D03), `xfarm/xfarm/` ship/export/checks (D09), `final_benchmark_bundle/INSTRUCTIONS.md` (D04) | deploy.yaml loaders and contract restatement owned elsewhere | keep there; cross-reference from D08 |
| other `*/MODEL_CARD.md` (30 besides `swarming_bots`), `final_benchmark_bundle/*/MANIFEST.txt` | same file kinds as the listed card and bundle yamls | add to D08 |

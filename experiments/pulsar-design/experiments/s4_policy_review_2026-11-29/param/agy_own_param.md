## Policy Groups, Ranking, and Lines of Work

### Policy Groups (FACT)
The 67 benchmarked policies (`bench/`), 6 board policies (`board/`), 8 early policies (`ball/r2/`), and 16 transition tests (`es/trans_*`) fall into 7 lines of work:

1. **Early RL baselines & teammate policies** (`ball/r2/summary.txt`, `board/o_*`, `bench/sub_*`): `sub_1700` / `o_limc1700` / `p1700`, `sub_fastaux` / `o_fast_aux`, `sub_policyfast`, `sub_sprint116`, `deepak_him` / `o_deepak`, `sai_mt_*`, `sai_x_*`, `sai_race_long`, `sai_a100_it1839`, `o_v5e_s51`, `o_v5e_s52`.
2. **ES high-speed tuning** (`board/o_es_a`, `es/trans_tunerA.txt`, `es/trans_aj_fast.txt`): evolutionary tuning of `fast_aux` in the organisers' physics to push speed past 7 m/s.
3. **Rule-based multi-policy routers** (`es/trans_router5*`, `es/trans_t6B..t6C4`, `bench/teacher_v6C5`): hard-switched composites combining sprint, agile/strafing, turning, and low-speed specialists.
4. **Iterative multi-teacher DAgger distillation** (`es/trans_dag2_r2`, `es/trans_dag3_r1..r4`, `bench/dag4A_r1..r8`, `bench/dag4C_r1..r8`, `bench/submitted`): distilling specialist teachers into one blind Conv+GRU+memory student (`sprint/pulsar/adapt/configs/bw_*.json`).
5. **Symmetry-enforced policies** (`bench/r8_sym`, `bench/sub_sym`): left-right mirrored/symmetrized variants.
6. **Stage-2 anchored PPO fine-tuning** (`bench/s2B_50..800`, `s2C_50..800`, `s2D_50..600`, `s2E_50..700`, `sprintB_50`): PPO fine-tuning of a sprint student to add robustness and safety.
7. **RL v9 fine-tuning** (`bench/rl9flat_0`, `rl9stairs_250..1000`, config `bw_rl9.json`): PPO fine-tuning of the submitted student with a raised 0.5 BC anchor floor on full disturbances and stairs.

### Ranking: Zero Falls First, Then Speed (FACT)

**Critical finding:** No policy in `bench/` achieves **both** zero falls across all stress tests (base + switch + payload + push) **and** speed above 3 m/s. Only 2 policies pass all four fall checks with zero falls, and both fail the envsuite gate (`self_collision`) and cannot finish a 100 m dash.

#### Tier 1: Zero falls across ALL four tested suites (base=0, switch=0/8, payload=0/6, push=0/5)
| Rank | Policy | Base Falls | Switch | Payload | Push | Leg Hits | Torque Breaks | Top (m/s) | Avg6+ (m/s) | Dash 100m | Gate (SC score) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `sub_1700` | 0 | 0/8 | 0/6 | 0/5 | 0 | 0 | 2.981 | 2.976 | null | FAIL (0.2671) |
| 2 | `s2E_200` | 0 | 0/8 | 0/6 | 0/5 | 0 | 5 | 2.878 | 2.871 | null | FAIL (0.1003) |

#### Tier 2: Zero base falls AND `gate: pass`, ranked by top speed (all fail payload; most fail push or switch)
| Rank | Policy | Base Falls | Switch | Payload | Push | Leg Hits | Top (m/s) | Avg6+ (m/s) | Dash 100m (side m) | Lat / Yaw Err | Suite Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `submitted` | 0 | 6/8 | 5/6 | 1/5 | 0 | 6.990 | 6.971 | 15.28 s (+5.19) | 0.900 / 1.158 | 59.0* |
| 2 | `dag4C_r7` | 0 | **0/0*** | 4/6 | 1/5 | 0 | 6.895 | 6.869 | 15.74 s (-22.57) | 0.405 / 0.397 | 74.102 |
| 3 | `dag4C_r5` | 0 | 1/8 | 6/6 | 1/5 | 0 | 6.894 | 6.875 | 15.78 s (-23.74) | 0.409 / 0.395 | 73.863 |
| 4 | **`dag4C_r8`** | 0 | **0/8** | 5/6 | 1/5 | 0 | 6.888 | 6.871 | 15.74 s (-22.47) | **0.397 / 0.394** | 73.849 |
| 5 | `dag4C_r6` | 0 | 1/8 | 6/6 | 1/5 | 0 | 6.879 | 6.855 | 15.84 s (-23.32) | 0.412 / 0.397 | 73.814 |
| 6 | `dag4A_r3` | 0 | 1/8 | 6/6 | 1/5 | 0 | 6.847 | 6.829 | 15.82 s (-21.77) | 0.900 / 1.159 | 73.882 |
| 7 | `dag4A_r4` | 0 | 6/8 | 6/6 | 2/5 | 0 | 6.847 | 6.826 | null | 0.900 / 1.159 | 73.870 |
| 8 | `dag4A_r6` | 0 | 1/8 | 6/6 | 1/5 | 0 | 6.846 | 6.825 | 15.82 s (-20.91) | 0.900 / 1.158 | 73.873 |
| 9 | `dag4A_r8` | 0 | 1/8 | 6/6 | **0/5** | 0 | 6.839 | 6.812 | 15.86 s (-21.98) | 0.900 / 1.158 | 73.851 |
| 10 | `dag4A_r7` | 0 | **0/8** | 6/6 | 1/5 | 0 | 6.834 | 6.694 | 15.84 s (-21.51) | 0.900 / 1.158 | 73.824 |

*\*Notes: `submitted` used an older `suite_score` formula without `domains`. `dag4C_r7` skipped switch tests (`0/0`). Among fully tested, gate-passing fast policies, **`dag4C_r8`** is the strongest overall: 0 base falls, 0 leg hits, 0/8 switch falls, 6.888 m/s top speed, 15.74 s dash, and full lat/yaw tracking.*

#### Tier 3: Zero base falls, `gate: FAIL`
- `rl9flat_0`: top 6.958 m/s, 1 leg hit, SC 0.7866, switch/payload/push all `0/0` (untested).
- `dag4C_r4`: top 6.882 m/s, dash 15.74 s, switch 2/8, payload 6/6, push 1/5, SC 0.9048.
- `s2C_400`: top 2.872 m/s, SC 0.0, switch/payload/push all `0/0` (untested).

#### Tier 4: Zero-fall standouts in other test suites (not in `bench/` or with base falls in `bench/`)
- `es/trans_sai_a100_it1839.txt`: **0/8** transition falls, **0** leg contacts, **6.02 m/s** sprint, clean stops and reverses.
- `es/trans_router5_fa.txt`: **0/8** transition falls, 14 leg contacts (`sprint7_turning`), **6.04 m/s**, clean stops and reverses.
- `board/o_fast_aux` and `board/o_es_a`: `alive_frac = 1.0` on 30 flat runs (progress 21.51 m and 20.14 m).
- `ball/r2` `deepak_him`: **0** falls (max 3.09 m/s), but **4** self-collisions.
- Notable `bench/` non-zero-fall specialists: `r8_sym` (1 base fall, **0/6** payload, **0/5** push, **0.01 m** dash drift, gate pass, 5.179 m/s) and `sub_policyfast` (2 base falls, **0/6** payload with **4/6 100 m payload finishes**, **0/5** push, 5.899 m/s, gate FAIL).

### What Each Line Tried and Learned
- **Early RL (`ball/r2`, `board/`, `sub_*`)**: Tried standard RL methods (`him`, `limc1700`, `fast_aux`, `policy_fast`). Learned that single RL policies specialize: `sub_1700` is smooth/safe up to 3 m/s; `sub_fastaux` tracks fwd/lat/yaw and climbs stairs; `sub_policyfast` handles 10 kg payload and pushes at ~5.9 m/s; none hit 7 m/s cleanly.
- **ES tuning (`o_es_a`, `tunerA`)**: Tried direct evolutionary optimization of `fast_aux` in organiser physics. Learned it can unlock 7.13 m/s, but breaks braking/reversing (4/8 transition falls) and keeps extreme torque chatter.
- **Hard-switched routers (`router5`, `t6B..C4`, `teacher_v6C5`)**: Tried stitching specialists by command thresholds. Learned `router5` fails 7/8 switches; `t6*`/`v6C5` cut that to 1–2/8 (still failing `3_to_sprint7` due to state jump across teachers) and still fail 6/6 payloads.
- **Multi-teacher DAgger (`dag2`, `dag3`, `dag4A`, `dag4C`)**: Tried distilling routed teachers into one recurrent blind student. Learned early DAgger (`dag2`/`dag3`) inherited braking falls (6–7/8), `dag4A` fixed base/switch falls and passed envsuite at 6.84 m/s without lat/yaw, and `dag4C` finally unified 6.89 m/s sprint, 0/8 switch falls, lat/yaw control, and `gate: pass` — but inherited the teachers' 10 kg payload failure, torque breaks, and -22 m dash drift.
- **Symmetry (`r8_sym`, `sub_sym`)**: Tried left-right symmetry. Learned `r8_sym` cuts 100 m dash lateral drift from ~22 m to **0.01 m** and survives 0/6 payload and 0/5 push, but halves sprint speed (5.18 m/s top, 27.08 s dash).
- **Stage-2 PPO fine-tuning (`s2B/C/D/E`, `sprintB_50`)**: Tried PPO fine-tuning a fast student for safety/robustness. Learned PPO trades away sprint speed for safety within 100–200 iterations (collapsing 6.9 → ~2.8 m/s) and breaks envsuite `self_collision`.
- **RL v9 (`rl9flat_0`, `rl9stairs_*`, `bw_rl9.json`)**: Tried raising the BC anchor floor to 0.5 while training under full disturbances and stairs. Learned even a 0.5 BC floor cannot prevent speed collapse on stairs (6.96 → 0.01 → 1.42 m/s), while causing 5–9 falls and failing stairs anyway.

---

## (1) Experiments, Hypotheses, and Exact Arm Differences

### A. `sprint/pulsar` Base RL Methods (FACT: `sprint/pulsar/README.md`)
- **Hypothesis**: Different proprioceptive history encoders extract latent terrain/velocity/dynamics better than plain MLP.
- **Arms (exact differences; all share MLP 512-256-128 head and 6-frame history except RMA's 25 frames)**:
  - `baseline`: plain network on 6-frame history.
  - `estimator`: regresses body velocity, wheel clearance, and wheel contact probability against sim truth (Ji et al. 2022).
  - `him`: regresses velocity + contrastive latent of next step's privileged state (Long et al. 2024).
  - `dreamwaq`: velocity + VAE latent reconstructing next frame + AdaBoot true velocity early (Nahrendra et al. 2023).
  - `rma_teacher` / `rma_adapt`: teacher encodes env params; student regresses them with temporal conv over 25 frames (0.5 s) (Kumar et al. 2021).
  - `cts`: concurrent teacher and student sharing one head.
  - `ppo_expert` / `mpc_expert`: privileged per-terrain specialists (`mpc_expert` learns residual on reduced-order MPC).
  - `dagger_ppo` / `dagger_mpc`: blind estimator student distilled by DAgger from per-terrain experts.
  - `distill/`: separate JAX track distilling full-body sampling MPC (annealed path-integral) via DAgger.

### B. Best-World Multi-Teacher DAgger + Anchored PPO Configs (FACT: `sprint/pulsar/adapt/configs/bw_*.json`)
- **Hypothesis**: Combine specialist teachers via command-routed DAgger (Stage A), then improve speed/robustness with teacher-anchored PPO (Stage B).
- **Exact differences across the 6 config arms**:

| Key | `bw_finetune` | `bw_ft_real` | `bw_full` | `bw_ft_v3` | `bw_full_v3` | `bw_rl9` |
| --- | --- | --- | --- | --- | --- | --- |
| Init (`actor.init_from`) | `${BW_INIT}` | `${BW_INIT}` | `""` (random) | `${BW_INIT}` | `""` (random) | `${BW_INIT}` |
| `init_std` | 0.15 | 0.2 | 0.5 | 0.2 | 0.5 | 0.12 |
| `aux_grad_scale` | 0.1 | 0.1 | 1.0 | 0.1 | 1.0 | 0.1 |
| `backbone_lr_scale` | 0.1 | 0.2 | 1.0 | 0.2 | 1.0 | 0.1 |
| Teachers (#) | 1 (`fast`) | 1 (`fast`) | 3 (`fast`, `him`, `aux`) | 5 (`speed`, `lat`, `mid`, `yaw`, `low`) | 5 (same as `ft_v3`) | 4 (`sprint`, `agile`, `side`, `low`) |
| Routing | none (all `fast`) | none (all `fast`) | `vx>=2.5->fast`, `wz>=0.25->him`, `vy>=0.25->him`, `vx<=2.5->aux` | `vy>=0.25->lat`, `wz>=0.25->yaw`, `vx>=5.5->speed`, `2..5.5->mid`, `<=2->low` | same as `ft_v3` | `vx>=4.5&wz>=0.25->agile`, `vy>=0.25->side`, `wz>=0.25->side`, `vx>=4.5->sprint`, `2..4.5->agile`, default `low` |
| `stage_a_iters` | 60 | 60 | 600 | 300 | 1500 | 100 |
| `beta0` / `beta_decay` | 0.0 / 1.0 | 0.0 / 1.0 | 1.0 / 0.997 | 0.3 / 0.99 | 1.0 / 0.998 | 0.0 / 0.99 |
| `bc_b0` → `bc_min` (`decay_iters`) | 1.0 → 0.1 (3000) | 0.7 → 0.05 (1500) | 0.5 → 0.05 (4000) | 0.7 → 0.3 (3000) | 0.7 → 0.3 (6000) | 1.0 → 0.5 (1500) |
| `ppo.learning_rate` | 1e-4 | 1.5e-4 | 5e-4 | 1.5e-4 | 5e-4 | 1e-4 |
| `ppo.desired_kl` | 0.01 | 0.01 | 0.012 | 0.01 | 0.012 | 0.01 |
| `ppo.entropy_coef` | 0.002 | 0.002 | 0.004 | 0.002 | 0.004 | 0.001 |
| Physics / extras (`_doc`) | standard fine-tune | full s2r + >6 m/s bonus (w=3) + CMA gait + torque hard stop @it300 | 3-teacher board routes | `evalphys` wheel contact + strong anchor | `evalphys` + from scratch | 250 N push, 10 kg payload+CoM, ±2 yaw, 2–10 cm bumps, torque stop, SC |

### C. DAgger Rounds (`dag4A` vs `dag4C`)
- **FACT**: Both run 8 rounds (`r1..r8`). `dag4A` produces `lat_err = 0.900`, `yaw_err = 1.158–1.159` on every round (forward-only capability). `dag4C` reduces `lat_err` from `0.576 → 0.397` and `yaw_err` from `0.768 → 0.394` across `r1..r8` while maintaining `6.85–6.90 m/s` top speed.
- **GUESS**: `dag4A` distilled forward-sprint + low-speed teachers (or omitted lateral/yaw command routing), whereas `dag4C` included the strafing/turning teachers (such as `teacher_v6C5` / `fast_aux` / `policy_fast` / HIM-mirror) and multi-command trajectories. Exact launch flags for `dag4A`/`dag4C` are not in the provided files.

### D. Stage-2 PPO Arms (`s2B`, `s2C`, `s2D`, `s2E`, `sprintB_50`)
- **FACT**: All five are checkpoint trajectories (iter 50 to 600–800) starting from a ~6.9 m/s policy with `lat_err ~0.9`, `yaw_err ~1.1`. Their exact training scripts/flags are NOT present in the provided files.
- **FACT (observed differences)**: `s2B` loses `robust_speed` by iter 200; `s2C` keeps `robust_speed ~2.0` and lowest `fwd_err (0.145–0.178)` across all iters; `s2D` passes `gate` at iter 50 (`mrs 0.5`) and reaches `self_collision 1.0` at iter 600 but still collapses speed by iter 200; `s2E` collapses fastest (by iter 100) and degrades `fwd_err` to `0.77` and `suite_score` to `24`.
- **GUESS**: `s2B–E` swept PPO fine-tune settings (likely BC anchor decay, reward penalties, or physics/DR severity, similar to `bw_finetune` / `bw_ft_real` / `bw_ft_v3`), with `s2E` applying the strongest safety/speed-suppressing penalty or weakest anchor.

### E. RL v9 (`rl9flat_0` vs `rl9stairs_250..1000`)
- **FACT**: `bw_rl9.json` documents fine-tuning the submitted 7 m/s student with `bc_min = 0.5` in the full disturbance world (250 N push, 10 kg payload + CoM, ±2 yaw, 2–10 cm bumps, torque hard stop, self-collision). `rl9flat_0` is the iter-0 baseline; `rl9stairs_250..1000` are iter 250–1000 checkpoints on stairs.
- **GUESS**: `rl9flat` was aborted or never saved past iter 0, while `rl9stairs` tested adding stairs to the `bw_rl9` fine-tune.

### F. Router / Transition Arms (`es/trans_*`)
- **FACT**: Tested 8 abrupt command switches (`sprint7_to_stop`, `sprint7_to_3`, `sprint7_to_reverse`, `sprint7_to_turn`, `sprint7_turning`, `3_to_sprint7`, `stop_go_stop`, `sprint65_to_stop`) across single policies (`p1700`, `fast_aux`, `aj_fast`, `sai_a100_it1839`, `tunerA`), routers (`router5`, `router5_fa`, `router5_sai`, `t6B`, `t6C`, `t6C2`, `t6C3`, `t6C4`), and earlier DAgger rounds (`dag2_r2`, `dag3_r1..r4`).
- **GUESS**: `t6B` through `t6C4` tested threshold/teacher tweaks on the composite router (notably `t6C3` changed `sprint7_turning` from 2.55 m/s with 12 leg hits to 5.98 m/s with 0 leg hits, likely swapping the high-speed turning teacher to `fast_aux` or similar).

---

## (2) Training Setup

### Algorithm, Iterations, and Environments (FACT)
- **Algorithms**:
  - RL: PPO (`clip_param: 0.2`, `gamma: 0.99`, `lam: 0.95`, `num_learning_epochs: 5`, `num_mini_batches: 4`, `max_grad_norm: 1.0`, `schedule: "adaptive"`).
  - Distillation / Best-World (`bw_*.json`): Stage A multi-teacher DAgger (`bc_a: 1.0`, action mixing `beta0` decaying by `beta_decay` to `beta_min`), followed by Stage B teacher-anchored PPO (BC loss decaying from `bc_b0` to `bc_min` over `bc_decay_iters`, `anchor_adv: 0.25`) plus auxiliary memory prediction (`mem_coef`).
  - ES (`o_es_a`, `tunerA`): evolutionary tuning (exact ES hyperparameters not in files).
- **Envs & rollouts**: `README.md` example uses `--num_envs 4096 --max_iterations 3000`. All 6 `bw_*.json` configs use `runner.num_steps_per_env: 32`, `runner.save_interval: 50`. Exact `num_envs` used on PARAM for `dag4`/`s2`/`rl9` is not in the files.
- **Iterations observed**: `stage_a_iters` = 60–1500; `bc_decay_iters` = 1500–6000; saved checkpoints go to iter 50 (`sprintB`), 600–800 (`s2B–E`), 1000 (`rl9stairs`), 1500–2000 (`sai_mt_*`), 1839 (`sai_a100`), 8 rounds (`dag4A/C`).

### Network, Observations, and History (FACT)
- **Control interface**: 50 Hz blind policy; 16-DoF (12 position-controlled leg joints, 4 velocity-controlled wheels); proprioception only (joint encoders + IMU).
- **Base `pulsar` actor**: MLP `512-256-128` + history encoder (`6` frames default; `25` frames = 0.5 s for RMA).
- **Best-World actor (`bw_*.json`)**: Conv + GRU (`gru_hidden: 256`) + leaky/long memory module (`leak_dim: 16`, `keep_max: 0.995`, `keep_state: 0.6`, `long_dim: 64`).
- **Teachers**: `conv_gru` (stateful), `jit` with `frames: 6, stateful: true` (`mid`/r8, `yaw`/HIM-mirror), `jit` with `frames: 10, stateful: true` (`side`/policy_fast), `jit` with `frames: 10` (`aux`, `low`/1700).
- **Asymmetric critic (`bw_*.json`)**: receives `["critic", "env_factors", "memory_targets", "aux_targets"]`.

### Visible Reward, Penalty, and Loss Terms (FACT)
*Note: The environment reward-definition file (`adapt/recipes.py` and base task config) is NOT included in the provided files. Only the weights/terms explicitly named in `README.md` and `bw_*.json` are listed below.*

| Term | Type | Value / Weight Seen | Source File |
| --- | --- | --- | --- |
| Speed bonus above 6 m/s | RL reward | `3` | `bw_ft_real.json` (`_doc`) |
| CMA gait reference | RL reward | present (weight not in files) | `bw_ft_real.json` (`_doc`) |
| Torque hard stop | RL penalty / term | phased in from iter `300` (weight not in files) | `bw_ft_real.json`, `bw_rl9.json` (`_doc`) |
| Self-collision penalty | RL penalty | present (weight not in files) | `README.md`, `bw_rl9.json` |
| Power & joint-limit penalties | RL penalty | present (weight not in files) | `README.md` (`target` recipe) |
| Tilt termination | Termination | `70°` | `README.md` (`target` recipe) |
| Stage A BC loss (`bc_a`) | DAgger loss | `1.0` | all 6 `bw_*.json` |
| Stage B BC anchor (`bc_b0 → bc_min`) | Anchor loss | `1.0→0.1`, `0.7→0.05`, `0.5→0.05`, `0.7→0.3`, `1.0→0.5` | all 6 `bw_*.json` |
| Anchor advantage weight (`anchor_adv`) | Anchor loss | `0.25` | all 6 `bw_*.json` |
| Aux memory: `vel`, `heading` | Aux supervision | `1.0`, `1.0` | all 6 `bw_*.json` (`mem_coef`) |
| Aux memory: `lateral`, `contact` | Aux supervision | `0.5`, `0.5` | all 6 `bw_*.json` (`mem_coef`) |
| Symmetry loss (`mirror_coef`) | Aux loss | `0.0` (disabled in all 6) | all 6 `bw_*.json` |
| PPO entropy (`entropy_coef`) | RL regularization | `0.001` (`bw_rl9`), `0.002` (ft), `0.004` (full) | all 6 `bw_*.json` |
| Aux gradient scale (`aux_grad_scale`) | Grad scaling | `0.1` (fine-tunes), `1.0` (from scratch) | all 6 `bw_*.json` |

### Domain Randomisation, Terrain, and Curriculum (FACT)
- **`target` recipe (`README.md`)**: speed `--vx_max`, lateral `--vy_max`, yaw `±2 rad/s`, lateral pushes (up to `250 N` in `bw_rl9.json`), payload `-1…+12 kg` (`10 kg` in `bw_rl9.json`) with CoM offsets, `70°` tilt termination, `2–10 cm` obstacles/bumps, self-collision, power & joint-limit penalties, non-finite physics reset.
- **`target_s2r` recipe (`README.md`, `bw_ft_real.json`, `bw_ft_v3.json`)**: sensor delay, motor envelope & battery voltage (motor sag), leg & wheel gains, joint friction, damping & rotor inertia, rolling & torsional friction, command delay, wheel radius, link masses, per-episode friction redraw, optional `imu_bias`, `power_cap`, and `evalphys` (evaluator-matched wheel contact).
- **Terrains**: `flat`, `rough`, `slopes`, `obstacles` (`README.md`), plus stairs (`rl9stairs_*`).
- **Curriculum**: `--vx_curriculum` grid-adaptive `(forward speed, yaw rate)` curriculum (Margolis et al. 2022); DAgger `beta` decay; BC anchor decay; torque hard stop phased in at iter 300 (`bw_ft_real.json`).

---

## (3) Results per Arm and Seed

### A. `bench/` Summary by Arm (FACT)
| Arm / Policy | N | Base Falls | Gate Pass | Top (m/s) | Dash 100m (side m) | Switch Falls | Payload Falls | Push Falls | Main Failing Scenarios |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `submitted` | 1 | 0 | 1/1 | 6.990 | 15.28 s (+5.19) | 6/8 | 5/6 | 1/5 | Braking/stop switches, payload, push, 5 torque breaks, no lat/yaw |
| `dag4A_r1..r8` | 8 | 0–1 (5×0) | 8/8 | 6.834–6.862 | 15.82–15.92 s (-20.6 to -23.7)* | 0/8–6/8 (r7: 0/8) | 4/6–6/6 | 0/5–2/5 (r8: 0/5) | Payload (6/6), `3_to_sprint7`, -22 m drift, no lat/yaw (0.90/1.16), 5 torque breaks |
| `dag4C_r1..r8` | 8 | 0–3 (5×0: r4–r8) | 4/8 (r5–r8) | 6.854–6.895 | 15.74–15.90 s (-21.9 to -24.7) | 0/8–4/8 (r8: 0/8; r7: 0/0) | 4/6–6/6 | 1/5–2/5 | Payload (4–6/6), push (1/5), -22.5 m drift, 5 torque breaks; r1–r4 fail gate |
| `teacher_v6C5` | 1 | 1 | 1/1 | 6.875 | 15.68 s (-19.54) | 2/8 | 6/6 | 1/5 | Payload (6/6), `3_to_sprint7`, `sprint65_to_stop`, push, 2.7 s torque break |
| `r8_sym` | 1 | 1 | 1/1 | 5.179 | 27.08 s (**+0.01**) | 2/8 | **0/6** | **0/5** | Slow sprint (`avg6+ 2.63`), 1 base fall, `3_to_sprint7`, `sprint65_to_stop`, payload dashes null |
| `sub_sym` | 1 | 1 | 1/1 | 2.945 | null | 0/0 | 0/0 | 0/0 | Caps at 2.95 m/s, 1 fall, 1 leg hit, stress suites untested |
| `sub_1700` | 1 | **0** | 0/1 | 2.981 | null | **0/8** | **0/6** | **0/5** | Slow (2.98 m/s), gate FAIL (`self_collision: 0.2671`), no lat/yaw |
| `sub_policyfast` | 1 | 2 | 0/1 | 5.899 | 17.96 s (-13.97) | 1/8 (`sprint7_turning`) | **0/6** (4/6 finish 100m: 22.7–26.3 s) | **0/5** | 2 base falls, gate FAIL (`self_collision: 0.0347`, `mrs: 0.0`), -14 m drift |
| `sub_fastaux` | 1 | 4 | 0/1 | 5.882 | null | 0/0 | 0/0 | 0/0 | 4 falls, 10 torque breaks, gate FAIL (`sc: 0.0032`); **only stair climber** `[0.49, 0.15, 0.58, 0.60]` |
| `sub_sprint116` | 1 | 4 | 0/1 | 6.886 | 15.68 s (-19.54) | 3/8 | 6/6 | 1/5 | 4 falls, **23 torque breaks**, payload (6/6), gate FAIL (`suite: 17.3`, `sc: 0.0026`) |
| `sprintB_50` | 1 | 7 | 0/1 | 6.846 | null | 7/8 | 5/6 | 1/5 | 7 falls, 5 leg hits, 7/8 switches, gate FAIL (`sc: 0.0314`) |
| `s2B_50..800` | 10 | 1–3 | 0/10 | 6.961 (it50) → 2.613 (it800) | 16.30 s (it50 only) | 6–7/8 (it50–100) → 0/8 (it400+) | 5/6 → 0/6 | 1–2/5 → 0/5 | Speed collapse by it150 (2.95 m/s), 1–3 falls always, gate FAIL (`sc: 0.05–0.41` late) |
| `s2C_50..800` | 10 | 0–3 (it400: 0) | 0/10 | 6.940 (it100) → 2.750 (it800) | 15.42 s (it50 only) | 7/8 → 0–1/8 (`stop_go_stop`) | 3–4/6 → 0/6 | 1–2/5 → 0/5 | Speed collapse at it200 (2.85 m/s), gate FAIL (`sc: 0.0–0.84`), `stop_go_stop` late |
| `s2D_50..600` | 8 | 1–3 | 1/8 (it50) | 6.962 (it50) → 2.778 (it600) | 15.64–16.12 s (it50,150) | 6–8/8 → 0/8 (it400+) | 4–5/6 → 0/6 | 1–2/5 → 0/5 | Speed collapse at it200 (2.72 m/s), 1–3 falls, `mrs: 0.0` from it100 |
| `s2E_50..700` | 9 | 0–5 (it200: 0) | 0/9 | 6.959 (it50) → 2.905 (it700) | null | 7/8 (it50) → 0/8 (it100+) | 4/6 → 0/6 | 1/5 → 0/5 | Fastest collapse (it100: 2.88 m/s), `fwd_err` blows up to 0.77, `suite_score` 23.6 |
| `rl9flat_0` | 1 | 0 | 0/1 | 6.958 | null | 0/0 | 0/0 | 0/0 | 1 leg hit, gate FAIL (`sc: 0.7866`), all stress suites `0/0` |
| `rl9stairs_250..1000` | 4 | 5–9 | 0/4 | 0.009 (it250) → 1.421 (it1000) | null | 6/8 → 0–2/8 | 6/6 → 0–2/6 | 2/5 → 0/5 | Total speed collapse, 5–9 falls, 3–6 leg hits, `sc: 0.0–0.03`, stairs <=0.18 m/s |

*\*`dag4A_r4` had `dash_100m_s: null`.*

### B. Other Suites (FACT)
- **`ball/r2/summary.txt` (8 policies)**: All cap at `<=3.16 m/s` and have `latE = 1.00`. `deepak_him` has 0 falls (max 3.09) but 4 self-collisions on `fwd(5.0–8.0)`. `sai_mt_*` fail `yaw(0,0,±2.0)` (2–3 falls). `sai_race_long` falls at `fwd(5.0, 5.5)`. `sai_x_combine` fails 12/12 forward commands.
- **`board/` (30 flat runs)**: `o_fast_aux` (alive 1.0, progress 21.51 m, vx_err 0.386, power 456 W, leg_tau_rate 240.1), `o_es_a` (alive 1.0, progress 20.14 m, vx_err 0.545, leg_tau_rate 235.6), `o_limc1700` (alive 1.0, progress 13.91 m, yaw_err 0.332, power 123 W, leg_tau_rate 0.89), `o_deepak` (alive 0.9976, progress 9.40 m), `o_v5e_s51` (alive 0.421, peak GRF 905 N), `o_v5e_s52` (alive 0.447, peak GRF 917 N).
- **`es/trans_*.txt` (8 switches)**: `sai_a100_it1839` (0/8 falls, 0 leg hits, 6.02 m/s), `p1700` (0/8, 0 hits, 2.97 m/s), `fast_aux` (0/8, 8 hits on `sprint7_turning`, poor braking), `router5_fa` (0/8, 14 hits, clean braking), `aj_fast` (1/8: `sprint7_turning`), `t6B/C/C2/C3/C4` (1/8: `3_to_sprint7`, 455 hits; `t6C3` cleans `sprint7_turning` to 0 hits at 5.98 m/s), `tunerA` (4/8 braking/stop falls, 7.13 m/s), `dag2_r2` & `dag3_r1..r3` (6/8 falls), `dag3_r4` & `router5` (7/8 falls), `router5_sai` (empty).

### C. Seed Spread (FACT)
- **Only one explicit multi-seed pair exists in the files**: `board/o_v5e_s51` vs `board/o_v5e_s52`. Both fail survival similarly (`alive_frac` 0.421 vs 0.447; `roll_err_rms` 1.452 vs 1.398; `grf_foot_peak` 905 vs 917 N), but show wide variance in effort and tracking (`vx_err` 0.834 vs 0.665, `leg_tau_rate` 84.1 vs 198.9, `power` 424 vs 589 W, `cot` 6.00 vs 9.40).
- **No multi-seed data exists** for `dag4A`, `dag4C`, `s2B–E`, or `rl9*`. Across DAgger rounds, however, stability is non-monotonic: `dag4A_r4` regressed from 1/8 to 6/8 switch falls and `null` dash despite identical top speed (6.847 m/s) to `r3` and `r6`.

---

## (4) What Worked and What Did Not

### What Worked (FACT)
- **Multi-teacher DAgger (`dag4C_r5..r8`)**: Combined 6.89 m/s sprint, 15.74 s dash, `0` base falls, `0` leg hits, `self_collision: 1.0`, `gate: pass`, and full lateral/yaw tracking (`0.397 / 0.394`). By `dag4C_r8`, switch falls dropped to `0/8` and `robust_leg_contact` fell to `2`.
- **Symmetry enforcement (`r8_sym`)**: Reduced 100 m dash lateral drift from `-20..-24 m` down to **`0.01 m`**, and achieved `0/6` payload falls, `0/5` push falls, and `gate: pass`.
- **`sub_policyfast` for payload + pushes**: The **only** policy in `bench/` to complete 100 m dashes under payload (`4/6` finished in 22.68–26.28 s) with `0/6` payload falls, `0/5` push falls, and `0` robust leg contacts at 5.90 m/s.
- **`sai_a100_it1839` for clean high-speed transitions**: Only >=6 m/s policy with `0/8` transition falls, `0` leg contacts, clean braking to `0.0 m/s`, and reverse to `-0.59 m/s`.
- **`dag4A_r8` push resistance at sprint speed**: Proved `0/5` push falls is achievable at 6.84 m/s (with `0` base falls and `gate: pass`).
- **`router5_fa` braking fix**: Replacing `fast_aux` at low/zero speed with a clean braking teacher fixed `sprint7_to_stop` (`1.60 → 0.00 m/s`) and `sprint7_to_reverse` (`1.11 → -0.54 m/s`).

### What Did Not Work (FACT)
- **Stage-2 PPO fine-tuning (`s2B/C/D/E`)**: Every arm collapsed from ~6.9 m/s to 2.6–2.9 m/s by iter 100–200 and failed `gate` on 36/37 checkpoints (`self_collision` dropped from ~0.9 to 0.0–0.4).
- **Stair RL fine-tuning with 0.5 BC floor (`rl9stairs_*`)**: Collapsed speed to 0.009 m/s (it250) and 1.42 m/s (it1000), caused 5–9 falls, destroyed `self_collision` (0.0–0.03), and still stalled on stairs (max 0.18 m/s).
- **Pure ES speed tuning (`tunerA`, `o_es_a`)**: Reached 7.13 m/s but fell on 4/8 braking/stop transitions (up to 1521 leg contacts) and kept 235.6 N·m/s leg torque chatter.
- **Hard-switched routers (`router5`, `t6*`)**: `router5` fell 7/8 transitions; `t6B..C4` all fell on `3_to_sprint7` (455 leg contacts) and `teacher_v6C5` failed 6/6 payloads.
- **Asymmetric high-speed policies on 100 m dash & 10 kg payload**: Every >6 m/s policy failed 4/6–6/6 payloads (0/6 payload 100 m finishes), broke torque limits (5–23 breaks, 1.5–2.7 s), and drifted 19.5–26.3 m laterally (except `submitted` at +5.19 m).
- **Early multi-task/combined runs**: `o_v5e_s51/s52` survived only 42–45% on flat; `sai_x_combine` failed 12/12 forward commands.

---

## (5) Reward Terms That Fight Each Other or Look Wrong

- **Safety/torque/survival penalties vs. sprint speed (FACT + GUESS)**:
  - *FACT*: `bw_rl9.json` (`_doc`) states the 8 Nov fine-tune traded speed away for safety when `bc_min` was 0.3; `s2B–E` all dropped from 6.9 to ~2.8 m/s. `bw_ft_real.json` (`_doc`) adds a `>6 m/s speed bonus (weight 3)` while phasing in a `torque hard stop` at iter 300, even though every >6 m/s policy breaks torque limits continuously for 1.5–2.7 s.
  - *GUESS*: When torque hard-stop, self-collision, and fall penalties dominate above 3 m/s, the easiest local optimum for PPO is to slow down to ~2.8 m/s (collecting tracking/alive rewards with zero risk) rather than learning a torque-compliant 6.5 m/s gait.
- **Strong BC anchor (`bc_min: 0.5`) vs. survival under new disturbances (FACT)**:
  - `bw_rl9.json` anchors heavily (`bc_min: 0.5`) to `teacher_v6C5`'s teachers, which themselves fail 6/6 payloads, 1/5 pushes, 5 torque breaks, and stairs (`[0.08, 0.02, 0, 0]`). PPO cannot fix payload/stairs/torque failures while forced to imitate teachers that crash on them.
- **Zero symmetry weight (`mirror_coef: 0.0`) vs. straight 100 m dash (FACT)**:
  - All 6 `bw_*.json` configs disable mirroring (`mirror_coef: 0.0`). Without symmetry pressure, fast policies lock into an asymmetric sprint gait that curves **20–25 m sideways** over 100 m.
- **Weak action-rate / torque-rate / slip regularization in fast teachers (FACT + GUESS)**:
  - *FACT*: On `board/`, `o_fast_aux` and `o_es_a` have `leg_tau_rate` of **240.1** and **235.6** (vs **0.89** for `o_limc1700`), `wheel_tau_rate` of **52.1 / 50.8** (vs **0.13**), and `wheel_slip > 1.0` (vs **0.06**).
  - *GUESS*: Fast teachers were trained with under-weighted torque-rate and wheel-slip penalties, causing high-frequency chatter that transfers poorly to real motors/grass and triggers torque breaks.
- **GPU training physics vs. evaluator physics (FACT)**:
  - `bw_ft_v3.json` (`_doc`) states: *"Stage B keeps a strong teacher anchor because the GPU world is not the evaluator."* Optimizing RL reward in a mismatched simulator actively degrades evaluator `self_collision` (seen in `s2B–E` and `rl9*`).

---

## (6) Bugs and Config Mistakes

1. **Silent skipped sub-suites (`"0/0"`) treated as valid results (FACT)**:
   - `bench/dag4C_r7/summary.json` (`switch_falls: "0/0"`, yet `gate: "pass"`), `bench/sub_sym/summary.json` (`switch_falls`, `payload_falls`, `push_falls` all `"0/0"`, yet `gate: "pass"`), `bench/rl9flat_0/summary.json`, `bench/sub_fastaux/summary.json`, `bench/s2B_500/summary.json`, `bench/s2C_400/summary.json` (all three `"0/0"`), `bench/s2B_200/summary.json`, `bench/s2B_400/summary.json`, `bench/s2C_500/summary.json` (`payload_falls`/`push_falls: "0/0"`), `bench/s2D_300/summary.json` (`switch_falls: "0/0"`).
2. **Empty evaluation output file (FACT)**:
   - `es/trans_router5_sai.txt` is 0 bytes.
3. **Inconsistent `suite_score` / schema across `bench/` runs (FACT)**:
   - `bench/submitted/summary.json` (`suite_score: 59.0`), `bench/dag4A_r1/summary.json` (`59.2`), and `bench/dag4C_r1/summary.json` (`63.7`) omit the `domains` key and score ~14 points lower than `dag4A_r2..r8` / `dag4C_r2..r8` (~73.8) despite identical `mrs: 3.5` and `robust_speed: 1.95`.
4. **`gate: "pass"` ignores falls, leg hits, payload, push, switch, and torque breaks (FACT)**:
   - `bench/s2D_50/summary.json` has `gate: "pass"` despite `falls: 3`, `leg_hits: 2`, `switch_falls: "7/8"`, `payload_falls: "4/6"`, `push_falls: "1/5"`. `dag4A_r1/r2/r5`, `r8_sym`, `sub_sym`, `teacher_v6C5` all have `gate: "pass"` with `falls: 1`.
5. **Route ordering bug in `bw_full.json` (FACT + GUESS)**:
   - `sprint/pulsar/adapt/configs/bw_full.json`, `bestworld.routes`: route 0 (`vx: [2.5, 100.0]` → `fast`) precedes `wz_abs: [0.25, 100.0]` → `him` and `vy_abs: [0.25, 100.0]` → `him`. *GUESS*: Under first-match routing, turning or strafing at `vx >= 2.5` is misrouted to `fast` instead of `him`.
6. **Missing `"stateful": true` on `him` teacher in `bw_full.json` (FACT + GUESS)**:
   - `sprint/pulsar/adapt/configs/bw_full.json`, `bestworld.teachers[1]` has `"kind": "jit", "frames": 6` with no `"stateful": true`, whereas `bw_ft_v3.json` and `bw_full_v3.json` (`bestworld.teachers[3]`, `yaw` = HIM-mirror) set `"stateful": true`. *GUESS*: If it is the same stateful JIT model, hidden state handling is broken in `bw_full`.
7. **High-speed turning routed to non-sprint `yaw` teacher in v3 configs (FACT)**:
   - `sprint/pulsar/adapt/configs/bw_ft_v3.json` and `bw_full_v3.json`, `bestworld.routes[0..1]`: `vy_abs` → `lat` and `wz_abs` → `yaw` come before `vx >= 5.5` → `speed`, so turning at sprint speed jumps abruptly to `yaw`. (`bw_rl9.json` fixed this for `wz_abs` via `routes[0]`, though `vx >= 4.5 && vy_abs >= 0.25` still jumps straight to `side`.)
8. **No-op `beta_decay` and inconsistent `beta_min` keys (FACT)**:
   - `bw_rl9.json` sets `bestworld.beta0: 0.0` alongside `bestworld.beta_decay: 0.99` (decaying 0 has no effect). `bw_finetune.json` and `bw_ft_real.json` omit `bestworld.beta_min` (present in the other 4 configs).
9. **Confusing env-var names in `bw_rl9.json` (FACT)**:
   - `sprint/pulsar/adapt/configs/bw_rl9.json`, `bestworld.teachers[1]` maps `"agile"` (2–4.5 m/s & fast turns) to `${BW_T_LAT}`, while `teachers[2]` maps `"side"` (strafing & turning) to `${BW_T_YAW}`.
10. **Symmetry left off in every Best-World config (FACT)**:
    - All 6 `sprint/pulsar/adapt/configs/bw_*.json` set `bestworld.mirror_coef: 0.0`.
11. **TorchScript (`.jit.pt`) export regression (FACT)**:
    - `ball/r2/summary.txt`: `sai_mt_canon1500` drops from `3.16 / 3.14` (max / avg6+) to `2.79 / 2.62` in `sai_mt_canon1500_jit`; `sai_mt_cand2000` drops from `3.07` to `2.73` in `sai_mt_cand2000_jit`.
12. **Stale claim that `1700` passes envsuite (FACT)**:
    - `bw_ft_v3.json` (`_doc`) calls 1700 "the 1700 gate-pass policy ... passes envsuite", but `bench/sub_1700/summary.json` reports `gate: "FAIL"` with `self_collision: 0.2671`.
13. **Duplicate transition outputs (FACT)**:
    - `es/trans_t6C.txt` and `es/trans_t6C4.txt` have identical values across all 8 tests (possible duplicate run or ignored parameter).

---

## (7) Recommendations for the New Learned Policy (S4)

### Reuse
- **Multi-teacher DAgger (`dag4C` pattern)** as the core consolidation mechanism: it is the only line that achieved 0 base falls, 0 leg hits, 0/8 switch falls, `self_collision: 1.0`, `gate: pass`, full lat/yaw tracking, and ~6.9 m/s speed (`dag4C_r8`).
- **Payload-capable and clean-braking specialists in the teacher set**: include `sub_policyfast` (0/6 payload falls, 4/6 100 m payload finishes, 0/5 push falls) and `sai_a100_it1839` (0/8 switch falls, 0 leg contacts, clean stops/reverses at 6 m/s) — or train new teachers *directly* with 10 kg payload + CoM shift, 250 N pushes, and torque limits before distilling.
- **Left-right symmetry (`mirror_coef > 0` or symmetric architecture)**: `r8_sym` proved symmetry eliminates the ~22 m lateral drift on the 100 m dash (`0.01 m`), which is critical for staying straight on a real football field (60% of score).
- **Full `target_s2r` + `evalphys` physics from day one**: rolling/torsional friction (grass), delays, motor sag, IMU bias, 10 kg payload + CoM shift, 250 N pushes, and self-collision must be active during **teacher** training, not added only in a post-hoc PPO fine-tune.
- **Smoothness and torque-limit compliance from `sub_1700`**: penalize leg/wheel torque rate and wheel slip continuously during training (aiming far closer to `sub_1700`'s `leg_tau_rate 0.89` and `0` torque breaks than `fast_aux`'s `240.1`), so 6.0–6.5 m/s runs do not saturate motors or trigger torque breaks.
- **Strict, multi-seed evaluation**: train >=3 seeds per arm; fix the harness so `0/0` aborted sub-suites fail loudly; require zero falls, zero self-collisions, zero torque breaks, 100 m straight drift bound, and verified `.jit.pt` parity before advancing any policy.

### Avoid
- **Post-hoc PPO fine-tuning on mismatched GPU physics (`s2B–E`, `rl9stairs`)**: consistently collapsed speed from ~6.9 m/s to <3 m/s (or <1.5 m/s) and broke envsuite `self_collision`.
- **Anchoring PPO to teachers that fail the target requirements**: `bw_rl9` anchored at `bc_min = 0.5` to `teacher_v6C5` teachers that fail 6/6 payloads and break torque limits.
- **Setting `mirror_coef: 0.0`**: guarantees severe lateral drift (~20–25 m) over 100 m.
- **Chasing 7.0+ m/s via ES (`tunerA`) or unregularized sprint (`sub_sprint116`)**: a clean, straight **6.0–6.5 m/s** policy with zero falls, zero torque breaks, and 0/6 payload survival beats a 7.0 m/s policy that drifts 22 m sideways, breaks torques, and fails 5/6 payloads on the hidden safety test.
- **Hard-switched multi-policy routers (`router5`, `t6*`)**: state discontinuities at command boundaries cause transition falls (`3_to_sprint7`).
- **Mixing stairs into the sprint fine-tune (`rl9stairs`)**: stairs are not part of the 100 m football-field dash and destroyed flat speed and safety.
- **Trusting `gate: "pass"` alone or unverified JIT exports**: `gate: "pass"` passed policies with 3 falls and 7/8 switch failures, and JIT export dropped 0.35 m/s in `ball/r2`.

# D08 TLDR — Deploy & runtime contracts

Source: `D08_deploy_contracts_writeup.md`. Main caveat: the local `dark/submission/` is not the shipped package. The shipped one
is `dark` `origin/main` `f4859af` (5 Dec). Its `final.pt` keeps one state value (`wob_ema`) across calls, and its `deploy.yaml`
does not declare it.

## Counts

| Kind | Files (distinct) | Note |
|---|---|---|
| `deploy.yaml` | 767 (89) | GPU_Runner 435; 108 `params/deploy.yaml`; 42 in `*/submission/` (all n1 = 60) |
| `agent.yaml` | 601 | 579 rsl_rl dumps, 21 free-form, 1 invalid (`dark-alt/submission`) |
| `env.yaml` | 1,246 | 249 mjlab run dumps; 997 envsuite farm descriptors |
| `MODEL_CARD.md` | 31 (20) | organiser example `5353213fff7c` in xfarm starter copies |
| `model.card` / `SHIP.json` / `deploy.yml` | 1 / 0 / 0 | xfarm template only; the others are code and conv log only |

## Which package is which

All hashes are SHA-256 prefixes.

| Package | `final.pt` | `deploy.yaml` | `agent.yaml` | Status |
|---|---|---|---|---|
| `dark` `origin/main` `f4859af`, 5 Dec | `271feb8db788` (router + MLP) | `c10f3a3879b6` | `15ffde0a6e3a` | shipped; only in `dark/.git` |
| `dark/submission/` local, 6 Dec | `43eb9758ef52` (4 Dec MLP) | `fabbe21fe147` (unpushed `2c0aeb7`) | `194e04cb5a95` | 1 ahead, 4 behind origin |
| `final_benchmark_bundle` A / B | `fd7f56f60f50` / `9912f2083044` | `c10f3a3879b6` | `194e04cb5a95` | A's weights shipped |
| `hybrid_gait/submission/` (22 Nov) | `c6f12bae609a` (`GaitPolicy`) | `b9c166ba141a` (105 copies) | `37a9d23e81cf` | packaged, not submitted |
| `swarming_bots/` (3 Dec) | `30d4af60de99` (6 sub-networks) | `16690f74bcf8` | `79eb06fa8a55` | = `dark@53e0e01` |

The MLP tensors in `271feb8d`, `43eb9758` and candidate A are identical (max difference 0.0).

## Schema v2: template vs shipped

The template is `dark@b9a62dc:submission/deploy.yaml` (`53cf4105e144`, 14 copies). The writer is `mjlab_writer.py`.

| Field | Template | Shipped `c10f3a` | Local `fabbe21f` |
|---|---|---|---|
| joint order | FL, FR, RL, RR × hip, thigh, calf, wheel | same (all 767) | same |
| `default_joint_pos` | INIT_STATE (D02 §4) | same | same |
| kp / kd per leg | 40,40,40,0 / 1,1,1,0.5 | 40,40,40,0 / 1.15,0.2,0.05,0.9 | same as shipped |
| `effort_limit` N·m | 40, 40, 80, 14 | same | same |
| actuator | `dc_motor` 40/40/80/14 N·m, 19.0315/9.51575/45 rad/s | same as template | `mirrored_p50` 38.71/77.42, 24.3349/12.1674, `gear_mult` 1/1/2 |
| action scale / wheel clip | [0.125, 0.25, 0.25] + 5.0 / ±45 | same / ±60 | same / ±60 |
| H (`history_size`/`length`) | 6 / 5 | 10 / 9 | 10 / 9 |
| n1, layout, backfill | 60, `term_major_oldest_first`, true | same | same |
| `policy_dt` / decimation / `sim_dt` | 0.02 / 4 / 0.005 | same | same |
| `twist_command` x / y / yaw | −1.0..0.5 / ±0.5 / ±0.5 | −0.5..8.0 / ±0.5 / ±1.0 | same as shipped |
| `commands.vx_max` | absent | 8.0 | 8.0 |
| `raw_action_clip`, `init_pos_z`, pose nominal | 100, 0.45, 0.44049 | same | same |

## Policy I/O (shipped)

| Item | Value |
|---|---|
| obs | `(B, 600)` = 7 terms × 10 frames, term-major oldest first; `pose_commands` [570:600] has zero first-layer weights |
| legs | `q = default + [0.125, 0.25, 0.25] · a` |
| wheels | `w = clip(5.0 · a, ±60)` rad/s |
| output | `(B, 16)`, raw clip ±100 (never binds on legs) |

## Distributions across 767 files

| Field | Values (files) |
|---|---|
| `default_joint_pos` | INIT_STATE 759; stand 7 (pulsar + 6 `deep_arch`, 6 Dec); none 1 |
| kd per leg | [1,1,1,0.5] 649; [1.15,0.2,0.05,0.9] 96; [1,0.5,0.3,0.5] 12; [2,7.2,3.6,0.6] 6; [1,1,1,0.6] 3 |
| kp per leg | [40,40,40,0] 760; [80,227,147,0] 6 |
| wheel clip | ±45 635, ±60 52, ±36 38, ±40 28, others 13 |
| (H, length) | (6,5) 579; (10,9) 113; (25,24) 38; (10,10) 28; (1,0) 6; (50,49) 2; (10, none) 1 |
| n1 | 60 in 572; 70 in 194 (none shipped) |
| `vx_max` | none 472; 8.0 167; 3.0 35; 3.5 32; 6.2 22; 6.0 12; 7.0 11; 11.0 7; others 9 |
| `lin_vel_x` | [−0.5, 8.0] 263; [−0.5, 6.0] 172; [−0.5, 7.0] 37; others 294 |
| decimation @ `sim_dt` | 4 @ 0.005 712; 20 @ 0.001 54 |

These files are anomalies to avoid as templates.

| Anomaly | Files |
|---|---|
| (10, 10) breaks the v2 alias H−1 | 28 |
| P50 numbers labelled `dc_motor` (sf28, xterra_1304–1310) | 11 |
| n1 = 70 `gait` term (barred by the 21 Nov rule) | 194 |

## TorchScript contract and shipped modules

The contract is input `(B, obs_dim)`, output `(B, 16)`, with no hidden state unless `deploy.yaml` says so (`export_final.py`).
Since 18 Nov anything inside the TorchScript is allowed.

| `final.pt` | Params | Input | State across calls | `reset()` | Declared |
|---|---|---|---|---|---|
| `271feb8d` shipped | 990,736 + `wob_ema` | 600 | yes (up to 0.063 output change) | no; clears at `last_action` = 0 or vx < 2.5 | **no** |
| `43eb9758` local | 990,736 | 600 | no | no | n/a |
| `c6f12bae` hybrid_gait | 381,840 | 360 | yes | yes | yes |
| `30d4af60` swarming_bots | 1,618,689 + 42 buffers | 360 | yes | yes | **no** |

## Who reads the files

| Reader | Key behaviour |
|---|---|
| organiser sim2sim/eval | reads `deploy.yaml` beside the policy or in `params/`; ignores `vx_max`/twist; calls only `estimator.reset()` |
| organiser final eval | fixes actuator block, effort limit, wheel clip, `policy_dt` (18 Nov) |
| `_actuator.py` | `mirrored_p50` honoured only in unpushed `2c0aeb7` |
| envsuite `contract.py` | ignores `kind`/`gear_mult`: P50 legs read as linear droop (20 rad/s: 6.90 vs 13.834 N·m); `vx_max` default 5.0 |
| HIL `rclink.py` | stick span from `twist_command`; `S2R_PLANT=p50` replaces deploy law |
| xfarm export/ship | adds `commands`; ship checks schema, joints, n1 × H; `SHIP.json` beside `submission/` |

## Claims vs measurements

Latency follows REAL / MODEL / RIG. MODEL is assumed until calibrated on the robot.

| Claim | Source | Measured |
|---|---|---|
| "~3–5 ms on Raspberry Pi 4" | local card, bundle INSTRUCTIONS | REAL compute p50 6.18 / p99 6.51 ms (finalist A, D07) |
| "~3.5–5.8 ms Pi 4" | origin card | guard cost unmeasured |
| applied latency | D07 finalist A | 12.3 ms = REAL 7.8 (compute ~7.4 + Pi I/O ~0.4) + MODEL 4.4 (CAN 2.0 + motor frame) + RIG 0.0; RIG reached robot 0/41 |
| `agent.yaml` "768-512-256" | local card | false: `194e04cb5a95` says 512-256-128 (origin fixed) |
| `vx_max` 8.0 | shipped `deploy.yaml` | peaks 6.09 m/s (4 Dec card), 4.70 m/s flat (5 Dec card) |

## Corrections to D08 membership

| Entry | Problem | Moved to |
|---|---|---|
| `submit/config/` | Go1 mock-PS training configs | D19 |
| `**/env.yaml` farm descriptors (997) | bench scenarios | D04 |
| `*/submission/final.pt` | weights | D19 |
| `SHIP.json`, `deploy.yml`, `model.card` | not present (except the xfarm template) | conv-only note |
| organizer_kit `submission/*.yaml` | team GRU files, not the template | note in D13 |
| `dark` `origin/main` package, `mjlab_writer.py`, `export_final.py`, other cards, MANIFESTs | missing contract files | add to D08 |
| `envsuite/contract.py` (D03), `xfarm/xfarm/` (D09), bundle INSTRUCTIONS (D04) | loaders owned elsewhere | cross-reference |

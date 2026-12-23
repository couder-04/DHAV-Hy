# D05 — Benchmark/eval results, metrics & leaderboard data

This division is the team's evaluation output. It covers the `benchmarks` leaderboard repo (70 envsuite runs), the farm and organiser-harness runs, and several one-off review bundles. The current team board is `benchmarks/` at HEAD `1e80e8a` (8 Nov). Most important caveat: every envsuite score in the workspace was produced on suite v1.2.2 or older. Those suites use linear DC legs (40/80 N·m, 19/9.5 rad/s) and a 40 rad/s wheel cap (3.44 m/s free-wheel). No result exists on v1.2.3, the measured P50 plant with a 34 rad/s wheel (about 2.9 m/s). The suite's sweeps also stop at 4.25 m/s, so its ranking could not see sprint policies and disagreed with the organiser board on all three dates that were checked.

## 1. What the listed paths hold

| Path | Size / files | What it is | Verdict |
|---|---|---|---|
| `benchmarks/` | 116 MB / 245 (`runs/` 104 MB) | git repo `energy-dust/benchmarks`, 99 commits 3–8 Nov; `LEADERBOARD.{csv,md}`, `runs/*/*/{results,meta}.json`, `site/` | Current team board (§5) |
| `ops_kit/runs/` | 647 MB / 3330 | HIL bench, cockpit, Pi timing, RARL ladder, `org_shadow` symlink farm | Mostly D06/D07 (§7.7, §12) |
| `Extreme-S2-S3/benchmarks/` | 4.3 MB / 39 | `upstream/` full suites, `matched/` partial suites, `flat-probe/` single env, S2/S3 report | Results (§7.2) |
| `fast_aux/results/official_eval/` | 524 KB / 11 | organiser official script, 5 policies × flat + terrain CSV, `SUMMARY.md` | Results (§7.1) |
| `dark-horse/analysis/` | 104 KB / 18 | `launch/*.py`, `*.sh` analysis scripts only | No results (§12) |
| `sim2real-policy/analysis/` | 8 KB / 1 | `envsuite_cpg_policy.py`, an envsuite policy wrapper | No results (§12) |
| `light-matter/V4_B1_FIX_EXACT_FAST_REVIEW_BUNDLE/review/` | 19 MB / 57 | `REVIEW.md`, Pi timing, single-run physics checks, two candidate exports | Mixed (§7.5) |
| `thou-shall-{climb,not-drift,not-fall}/xfarm_eval/` | 3.0–3.5 MB / 16 each | v1.2.2 `results.json/csv`, orgcheck flat sweep + PNGs | Results (§7.3) |
| `thou-shall-*/metrics/` | 2–3 CSVs each | own MuJoCo peak/payload/stairs tables, one training curve | Results, one training file |
| `h100_results/eval_g4_clock.txt` | 656 B | Rudra H100 dash-only grade | Partial suite (§7.4) |
| `h100_results/rudra_download/` | 25 MB / 31 | `sprint/h100/out/grade_g4_clock/` + checkpoints, `metrics.csv`, `train.log`, SLURM scripts | Mostly D19/D09 |
| `_whatsapp_xterra_extract/eval_analysis/` | 2.6 MB / 84 | V4_B1 review copy, V4_B1 fix analysis, Pi lane logs | Results + duplicates (§7.5) |
| `_whatsapp_xterra_extract/eval_runs_pulsar/` | 41 MB / 19 | two Isaac Sim dash runs of `pulsar-s3off-stage1f` | Results (§7.6) |

## 2. Result schema (envsuite `results.json`, `schema_version` 1)

The same format is used by `benchmarks/runs`, `GPU_Runner/results`, `hybrid_gait/runs`, `part_train/results`, `thou-shall-*/xfarm_eval`, `Extreme-S2-S3` and `h100_results`. Top-level keys: `suite_version`, `envsuite_version`, `manifest_sha256`, `seeds`, `episodes`, `created_utc`, `platform` (MuJoCo 3.10.0 everywhere checked), `policy` (`path`, `sha256`), `scenarios`, `aggregate`, `suite_config`, `timing`, `selection`. Farm runs add `farm`, `step_logs` and `plots`.

| Level | Fields (units) |
|---|---|
| `scenarios.<name>` | `fell`, `falls`, `trials`, `episodes`, `mean_vx` / `max_vx` (m/s), `rmse_vx`, `rmse_vy` (m/s), `rmse_yaw` (rad/s), `cot` (–), `progress` (0–1), `duration_s`, `leg_collision_steps`, `leg_collision_s` (s), `torque_within_limits`, `score` (0–100), `points` |
| per trial point | `survival`, `peak_tilt_deg`, `mean_vx_mps`, `rmse_wz`, `yaw_drift_deg`, `lateral_drift_m`, `energy_j`, `cot`, `mass_kg`, `sat80_max_run_s`, `sat80_gate_ok`, `sat95_share`, `leg/wheel_torque_rate_rms`, `action_rate_rms`, `slip_rms_mps`, `peak_contact_force_n`, `self_collision_s`, `trunk_contact`, `min_support_margin_m`, `reward_sums` |
| `scenarios.dash_*.dash` | `commanded_vx_mps`, `crossed`, `time_to_distance_s`, `avg_speed_mps`, `peak_speed_mps`, `yaw_drift_deg`, `lateral_offset_m`, `stop_time_s`, `stop_distance_m`, `lane_exit` |
| `aggregate` | `score`, `falls`, `mean_rmse_vx`, `mean_cot`, `scenarios_run`, `complete_suite`, `unscored_run`, `simple_sum`, `domains` |
| `selection` | `gate` (`pass`, `reasons` (first 50), `n_reasons`, `gate_points`), `robust_speed_mps`, `max_reliable_speed_mps`, `mrs_table`, `degradation`, `dash`, `dash_payload`, `hardware_load_index`, `hardware_load_parts`, `nominal_top_speed_mps`, `nominal_cot`, `rank_key`, `domains`, `simple_sum`, `scenario_scores`, `unscored_stress` |
| `suite_config` | `command_limits` (`vx_max` from `deploy.yaml`, `vy_max` 0.5, `wz_max` 1.0), `policy_hz` 50, `hw_torque_nm` `[40, 40, 80, 40]`, `hw_velocity_rads` `[19, 19, 9.5, 40]` |

CoT is `E / (m g d)` with `E = ∫ Σ|τ q̇| dt`, `m` including payload, `null` under 1 m. A fall is `|roll|` or `|pitch| ≥ 70°` (`environments/README.md`). v1.2.2 has 23 scenarios: 9 core (`cmd_sweep_flat`, `terrain_sweep_{flat,uneven,stairs}`, `top_speed_fine`, `dash_standing`, `dash_standing_payload`, `turn_at_speed`, `composite_60s`), 12 scored stress axes and 2 unscored ones (`stress_stairs`, `stress_drop`). Sweeps run 0.25–4.25 m/s (terrain) and 2.0–4.0 m/s in 0.1 m/s steps (`top_speed_fine`). Stress points run at a fixed 2.0 m/s (`STRESS_VX`). Only the dashes and the turn use the policy's own `vx_max`.

`benchmarks/LEADERBOARD.csv` has 96 columns: rank fields, `score`, `simple_sum`, 7 `d_*` domains, 16 `raw_*`, 26 `s_*` per-scenario scores (5 of them `s_course_*`), 14 `stress_*` unscored, 15 `org_*` from `xfarm orgcheck`, plus `envsuite`, `published`, `decided_by_vs_above`. `meta.json` carries `job_id`, `xfarm_version` 3.0.0 and `artifacts.videos`.

Other schemas here: the organiser eval-script `runs.csv` (51 columns: `vx_err_rms`, `track_lin_exp`, `leg_tau_peak`, `wheel_speed_peak`, `grf_foot_peak`, `ascent_m`, `alive_frac`, `fell`, …) and its `summary.csv` means. Isaac `summary.json` has cells with `success_rate`, `fall_rate`, `peak_vx`, `rmse_*`, `cost_of_transport`, `peak_tilt_deg`. The V4_B1 diag `results.json` is a list of runs with `passed`, `fail_reasons`, `peak_1s_m_s`, `self_contact_steps`, `t_100m_s`, `world.cmd_delay_ms`.

## 3. Leaderboard rank vs score vs simple sum

Rank, score and simple sum are three separate numbers (`environments/envsuite/selection.py`, `api.py`). Only the rank orders the board.

**Rank** is lexicographic over `rank_key`. Each criterion is quantised by its tolerance; a difference inside the tolerance falls through to the next criterion.

| # | Criterion | Better | Tolerance |
|---|---|---|---|
| 1 | Gate pass | pass | — |
| 2 | Robust speed = min over in-range stress points of mean over seeds of (survival × mean vx) | higher | 0.05 m/s |
| 3 | Max reliable speed (MRS): highest sweep command where every seed survives within 10 % error, all lower ones too | higher | 0.1 m/s |
| 4 | Degradation = 1 − mean retention beyond the training range | lower | 0.02 |
| 5 | 100 m dash time | lower | 0.5 s |
| 6 | Hardware load = mean of leg/wheel torque rate /500, action rate /1, slip /0.3 m/s, peak contact /500 N | lower | 5 % (log scale) |
| 7 | Nominal top speed, then nominal CoT | higher, lower | none |

The gate fails on any fall, self-collision or trunk contact, tilt ≥ 70°, or torque above 80 % of available for more than 0.1 s. It is checked at in-range stress points, sweep points inside the policy's own command limits, and the dashes. NaN or a second-simulator interface mismatch also fails it.

**Score** (0–100) is shown, not ranked. It is the mean of the 21 scored scenario scores:

```
normal  = 100·p·F·(0.6·exp(−(rmse_vx + rmse_vy + 0.5·rmse_yaw)) + 0.4/(1 + CoT))
dash    = 100·c·F·(0.6·min(1, v̄/5.0) + 0.25·exp(−(rmse_vy + 0.5·rmse_yaw + 2|ψ_drift| + |y_off|/2.5)) + 0.15·exp(−t_stop/2))
push    = 100·p·F·(0.5·mean exp(−t_rec/1) + 0.5·exp(−drift/0.5))
F = 1 − 0.5·falls/trials;  c = 1 if crossed else 0.5·progress;  every score × (1 − 0.5·min(1, t_leg_contact/1 s))
```

**Simple sum** (0–7) is the unweighted sum of seven 0–1 domains, for comparison only: speed `min(1, MRS/4)`, tracking `exp(−(rmse_vx+rmse_vy))`, controllability `exp(−(rmse_wz + heading drift))`, stability (mean survival), efficiency `1/(1+CoT)`, self-collision `exp(−seconds)`, robustness `0.5·min(1, robust/2.0) + 0.5·(1−degradation)`. Unscored stress and orgcheck never enter any of the three.

Verified on files: `router4_sprint` `cmd_sweep_flat` recomputes to 59.27 (file 59.272), and its 21-scenario mean is 73.923 (file 73.923). Rank and score disagree on the board: rank 1 `limc_1700` scores 73.238, rank 4 `router4_sprint` scores 73.923 (the highest) and loses on hardware load (0.399 vs 0.336). The top runs pass the gate with 1.32 s of self-collision (domain 0.267), because those contacts fall outside the gate points.

Why not a per-metric sum (conv log p. 64–65): Parth asked why not "max out each metric like simple sum". The answer: units differ (m/s, m, unitless); a sum lets falls trade against speed, while a hardware fall ends the run; equal weights do not match a judge who ranks speed first. The simple-sum column was added in v1.2 to show where the two disagree, with per-scenario and per-domain scores logged beside it. The 0.6/0.4 and 0.6/0.25/0.15 weights and the reference speed were the agent's design choices, not the organiser's. The organiser's judging weights (hidden sim 25 %, real test 60 %, presentation 5 %, report 10 %; organiser PDF p. 6) are not in the rank, and the rank is not dash-weighted (`LEADERBOARD.md` header). The v1.2.1 formula is explained at conv log p. 116–117.

**Farm scores** (`environments/envsuite/farms/*/scoring/`):

```
farm_base@1  score = mean(scenario scores)                                  # = suite v1.2.2 score
farm_real@3  score = 0.5·mean(scenario scores) + 0.5·min(scenario scores)   # scoring_v2; 50/50 is a judgement
farm_speed@1 score = mean 100 m time over 5 courses × 3 seeds, lower is better (scoring_v1)
farm_speed@2/@3 points = 100·(100 m / t)/5.54 per run, fall or no finish = 0; course = mean of 3; score = mean of 5
```

`farm_real@3` check: `xterra_5038` 0.5·59.488 + 0.5·32.987 (`stand_push_250n`) = 46.237, as in the file.

## 4. Suite and plant versions: what is superseded

| Suite | Physics | `results.json` in workspace | Status |
|---|---|---|---|
| v1 / v1.1 | 16 scenarios, no per-domain breakdown | 1 / 3 (`xfarm/runs` smokes) | superseded |
| v1.2 | 21 scored, 1 seed | 2 (`him-ppo-a3ba`, score 43.531) | superseded, 1 seed |
| v1.2.1 | wheel no-load = 40 rad/s cap: free wheel stopped at 35.9 rad/s (3.09 m/s) | 3 × 1 seed, 4 × 3 seeds (`Aux-PPO`, `draco-multi-teacher`) | superseded; not comparable with v1.2.2 |
| v1.2.2 | wheel curve no-load 45 rad/s, 40 rad/s velocity cap (3.44 m/s); legs 40/80 N·m, 19/9.5 rad/s | 143 × seeds 0–2; 28 × seeds 0–7; 12 on other seed sets; 3 × 1 seed | the only version with full results; plant superseded |
| v1.2.3 | P50 legs (38.71/77.42 N·m, 24.33/12.17 rad/s), wheel 14 N·m / 34 rad/s no-load (≈2.9 m/s) | **none** | defined in `sim2real-bench` only |

The organiser moved actual max wheel speed to 33–35 rad/s on 3 Dec (`_aerofreak_extract/KEY_FACTS.md`; leg and wheel laws: see D01). Every envsuite, farm, `fast_aux` and `hybrid_gait` number here predates that and allows 40 rad/s or more. The `fast_aux` official-script runs log wheel peaks of 35.6–36.9 rad/s. `RESULT_phase0.md` used wheel clips of 40 and ±45 rad/s. The only results at 33/35 rad/s are the V4_B1 diag dash matrix (`w33`/`w35`, §7.5). The 4 Dec finalist bench used the 14 N·m / 45 rad/s placeholder (its own report says so).

## 5. The `benchmarks` repo (team leaderboard)

All 70 runs (68 `eval-v122`, 1 `him-ppo`, 1 `dark-final`) are suite v1.2.2. They share seeds 0, 1, 2, 3 episodes, manifest `2bb613b6ca77` and MuJoCo 3.10.0. They were published 4, 7 and 8 Nov. `vx_max` read from each `deploy.yaml`: 5.0 ×62, 3.5 ×4, 7.0 ×2, 3.4 ×1, 3.0 ×1. The gate passes 18 and fails 52. All 70 fail both unscored stress tests (`stress_drop` and `stress_stairs`).

| Rank | Run | Gate | Robust m/s | MRS m/s | Dash 100 m s | HW load | Top m/s | Score | Simple sum |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `20261104-v122-limc_1700` | pass | 1.952 | 3.50 | 31.78 | 0.336 | 3.18 | 73.238 | 5.218 |
| 2 | `20261108-v122-router2_sprint` | pass | 1.952 | 3.50 | 31.78 | 0.336 | 3.18 | 73.238 | 5.218 |
| 3 | `dark-final/xterra_1044` | pass | 1.952 | 3.50 | 31.78 | 0.336 | 3.18 | 72.274 | 5.219 |
| 4 | `20261108-v122-router4_sprint` | pass | 1.952 | 3.50 | 31.78 | 0.399 | 3.18 | 73.923 | 5.951 |
| 5 | `20261108-v122-distilled_r1` | pass | 1.952 | 3.50 | 31.79 | 0.404 | 3.18 | 73.514 | 5.938 |
| 55 | `him-ppo/20261103-182909-him-ppo-a3ba` | FAIL | 0.000 | 1.25 | – | 0.342 | 2.62 | 43.906 | 3.587 |

- **Same policy, different rows.** `limc_1700` and `xterra_1044` are one policy (`035bbdc17ab0`). `xterra_1044` also ran 5 `course_*` farm scenarios, so its 26-scenario score is 72.274. `lime_800` and `limv_800` are one policy (`db4b56d1cb5a`). With `vx_max` 5.0 that policy fails the gate; with 3.5 it passes. The gate depends on the declared command range.
- **Blind to sprint.** `router2_sprint` (policy `550c64fe6afd`) matches `limc_1700` in every column (conv log p. 204).
- **Field extremes, all gate FAIL.** Fastest dash 30.69 s (`auxppo_v2`). Highest nominal top speed 5.17 m/s and highest orgcheck speed 4.96 m/s (both `r2_1000`). MRS never exceeds 3.5 m/s.
- **orgcheck** (organiser starter sweep, unscored): `limc_1700` reaches 2.98 m/s at a 4.0 command, 0/43 falls, 0/51 terrain falls. That 2.9784 matches the 10 Nov board speed of 2.98 m/s (conv log p. 204).
- **HIM a3ba history.** v1.2 1 seed: 43.531, 28 falls. v1.2.1 1 seed: 43.687, 25 falls. v1.2.2 3 seeds: 43.906, 72 falls (`xfarm/runs/him-ppo/…a3ba/eval*`). The `him-ppo-b04c` eval timed out at 7200 s, so it has no result.
- **History.** The CSV had 30 v1.2.2 rows on 4 Nov (conv log p. 173), now 70. Commit `132fa41` (7 Nov) briefly added a `farm` column (66 `farm_base@1` + 1 `farm_speed@1`). HEAD has the suite schema.
- **Site.** First Vercel at `xterra-leaderboard.vercel.app` (conv log p. 140), renamed `dark-leaderboard` (p. 166; `.vercel/project.json`). Commit `e41245f` (4 Nov) "Drop Vercel" moved it to a self-hosted lab server: cron + pm2, IP allow-list and password (`README.md`). The local `site/dist/data.json` is gitignored and stale (built 9 Nov). It holds a `farm_base@1` board of 68 runs and a speed board with `xterra_1044` at 54.21 points under `farm_speed@2`.
- **Conv-named per-run files do not exist.** No `metrics.json`, `summary.md` or `videos.txt` exists. Each run has `results.json` + `meta.json`. Videos are listed in `meta.json`; only `a3ba` has one (a Drive folder link).

## 6. Farm and organiser-harness reference runs (outside the listed paths)

One policy, `c6f12bae609a` (`C_field_s0`, Round C), was run on every farm on 21 Nov. All v1.2.2, seeds 0–2, `vx_max` 8.0. `part_train/results/{farm_base_v1,farm_real_v3,farm_speed_v3}/results.json` are byte-identical to GPU_Runner jobs 5031, 5038 and 5040.

| Job | Farm | Envs | Farm score | Suite score / falls | Gate |
|---|---|---|---|---|---|
| `xterra_5031` | `farm_base@1` | 23 | 57.086 | 57.086 / 7 | FAIL |
| `xterra_5038` | `farm_real@3` | 24 | 46.237 | 59.488 / 3 | – |
| `xterra_5037`, `xterra_5040` | `farm_speed@3` | 30 | 84.451 pts, 15/15 finished | 60.620 / 7 | FAIL |
| `xterra_1044` (`limc_1700` policy) | `farm_speed@1` | 28 | 33.455 s (31.78, 31.93, 31.87, 33.67, 38.02) | 72.274 | pass |
| `train_fast/results/farm_speed` (`51283f843715`) | `farm_speed@3` | 30 | 86.079 pts, 15/15 | 55.966 | FAIL |

`farm_speed@3` course points for `5040`: flat 99.74, grass 87.03, marble 100.80, bumps 5 cm 75.22, bumps 10 cm 59.46. `part_train/results/dark_eval_hs` (organiser `eval_hs` script, same policy): 101/101 runs without a fall. That is flat 31, terrain 51 (17 per terrain), +10 kg 10, 0–8 m/s sprint 9 (best mean vx 5.491 m/s).

Over all 137 complete v1.2.2 results in the workspace (114 distinct policies), 21 pass the gate. Every passing run dashes in 31.78 s or slower. All 8 runs that dash in 17.4–17.8 s fail with 111 gate reasons, and 47–50 of the 50 listed reasons are the 80 % torque rule. `combined_table.json` flags one: "E top speed 4.61 m/s > free-wheel speed 3.44" (40 rad/s × 0.086 m).

## 7. Other result sets in the listed paths

### 7.1 `fast_aux/results/official_eval/` (organiser official script, 20 Nov)

One rollout per command, no seeds, never reset. The flat battery is 46 runs (15 forward, 7 lateral, 9 yaw, 5 each height/pitch/roll). The terrain pass is 75 runs (25 each flat/uneven/stairs). Commands go up to 8 m/s.

| Policy | Falls flat / terrain | Best mean vx (m/s) | Wheel speed peak (rad/s) | Leg / wheel τ peak (N·m) |
|---|---|---|---|---|
| `fast` (`policy_fast`) | 0 / 6 | 5.91 | 36.9 | 78.8 / 14.0 |
| `ff` | 0 / 2 | 2.96 | 35.8 | 39.9 / 11.8 |
| `r1` | 3 / 8 | 5.92 | 36.8 | 80.0 / 14.0 |
| `r5` (v5) | 0 / 4 | 5.87 | 36.2 | 78.5 / 14.0 |
| `teacher_hybrid` | 0 / 0 | 5.91 | 36.0 | 76.7 / 14.0 |

`SUMMARY.md` lists only r1, r5 and teacher. `fast_aux/README.md` claims more: driven 100 m times of 17.86 s (fast), 18.04 s (v5) and 17.52 s (teacher). It also gives `farm_speed@1` 27.12 s for `policy_fast`, 15/15 runs, suite gate FAIL with 8 reasons. Those claims were not re-run here.

### 7.2 `Extreme-S2-S3/benchmarks/`

`upstream/agy-{auxppo,fixed}-suite.json` are full v1.2.2 runs on seeds 23001–23003. Scores 42.979 and 42.749, falls 19 and 8, gate FAIL with 115 reasons, MRS 0, robust speed 2.79 m/s, dash 30.7 s, `vx_max` 3.5. `matched/*` holds 3 scenarios on 2 seeds (`complete_suite` false). `flat-probe/*` is 8 of the 41 `cmd_sweep_flat` trials on 2 seeds: AuxPPO fell 4/8 per seed, the three bounded policies 0/8. That is the README's "8 of 8 falls removed". The S2/S3 report rates the best arm `s3_fixed_prior` as `research_only`.

### 7.3 `thou-shall-*`

| Tree | v1.2.2 score / falls | Gate (reasons) | Robust / MRS / top m/s | orgcheck flat (30 runs, cmd ≤ 5.0) |
|---|---|---|---|---|
| `climb` | 0.113 / 500 | FAIL (376) | 0 / 0 / – | best mean vx 0.20 m/s, 7 falls |
| `not-drift` | 47.615 / 60 | FAIL (137) | 0.171 / 0 / 3.81 | 0.35 m/s, 0 falls |
| `not-fall` | 49.267 / 77 | FAIL (157) | 0 / 1.75 / 4.29 | 0.08 m/s, 0 falls |

Each `xfarm_eval/results.json` has seeds 0–2 and was run 10–12 Nov. `metrics/peak.csv` and `payload.csv` are byte-identical in `not-drift` and `not-fall`. `peak.csv` holds 67 single runs with 0 falls. The best peak is 5.96 m/s (`r8load` k1400/k1600) and the best 100 m is 18.04 s. `payload.csv` holds 8 policies at 0 and 10 kg with a 7.0 m/s peak command: mean 5.10–5.40 m/s unloaded, 4.65–4.81 m/s loaded. `stairs_all_checkpoints.csv` is malformed (split "yes at" fields, a trailing `FINISHED`). Only `stairs1400` on 10 cm stairs did not fall. `climb/metrics/mujoco_k3900.csv` falls at flat commands 5 and 7. `training_per_checkpoint.csv` is a training curve.

### 7.4 `h100_results` (Rudra, 7 Nov)

`eval_g4_clock.txt` and `rudra_download/sprint/h100/out/grade_g4_clock/results.json` give score 74.849, gate pass, 0 falls. That covers one scenario (`dash_standing`, `complete_suite` false). It looks like the board leader but is not comparable with the 21-scenario scores. The dash takes 17.16 / 17.18 / 17.26 s over 3 seeds: mean 5.81 m/s, peak 6.52 m/s, `vx_max` 6.5. The rest of `rudra_download/` is training output and job scripts.

### 7.5 V4_B1 review and fix analysis (5–6 Dec, Mac MuJoCo, P50 plant)

`light-matter/…/review/REVIEW.md` is one run per scenario: "indications, not statistics". `phys/runs.json`: COM push passed; `B2_push_RL_hip_250N` fell at 7.94 s (roll 66.7°). `B4_slope_up25` failed on pitch 35.2°; with the patched supervisor it passed at 28.6°. The `_whatsapp…/V4_B1_FIX_EXACT_FAST_REVIEW` copy matches it except for 3 binaries (two `final.pt`, `traces.pt`). Pass counts from `V4_B1_fix_analysis/diag/out/*/results.json`, recounted (pass, falls, self-contact runs):

| Suite | V4_B1 | Fix r0 | Fix r1 |
|---|---|---|---|
| Dash matrix (24 cells, wheels 33/35 rad/s, fixed delay 0–30 ms) | 16/24, 1, 7 | 20/24, 0, 4 | 20/24, 0, 4 |
| Single-stressor envelope (60) | 39/60, 8, 15 | 50/60, 6, 6 | 52/60, 4, 5 |
| Organiser bench B1–B9 (26) | 18/26, 4, 2 | 19/26, 3, 2 | – |

`gates.py` says NO-GO for both. Latency, as each report's author broke it down (Pi timing is D07's):

```
V4_B1, Pi A, 1 thread:  predicted applied ≈ 38.8 ms = REAL 34.3 (compute p99; p50 32.4; Pi I/O not measured) + MODEL 4.5 (CAN 2.0 + motor frame wait 2.5) + RIG 0.0
V4_B1 sim cells:        applied = REAL 0.0 (no Pi in loop) + MODEL (fixed command delay 0/10/20/30 ms) + RIG 0.0
FIX_EXACT_FAST, xterra3 (Pi A unreachable): predicted applied p50 21.3 ms = REAL 16.8 (compute; Pi I/O not measured) + MODEL 4.5 + RIG 0.0; p99 24.7
                        slow ticks > 20 ms: 14/1350 (Pi compute 14, rig 0)
```

No RIG time reached a simulated robot in either report. MODEL parts are assumptions until calibrated on the robot. V4_B1's REAL compute exceeds the 20 ms tick, so every action would be at least one tick late. `out_mac_bench.json` (ROLL p50 2.0 ms) is Mac compute, not REAL.

### 7.6 `eval_runs_pulsar` (Isaac Sim, 5 Dec)

Two `dash_100m` runs of `pulsar-s3off-stage1f` (`fbead71a85c4`), 1 episode, 1 seed, `forward_command_max` 11.0, `actuator_law` p50. `dash_dry` peaks at 2.46 m/s (rmse vx 5.62, CoT 0.098). `dash_marble` peaks at 2.63 m/s (rmse vx 5.52, CoT 0.081). "Success 100 %" means no fall, not a finish. The `rpi4+nominal` profile adds an assumed (MODEL) delay; the values are in D07. No Pi or rig was in the loop. `pulsar/pulsar/pulsar_dash_dry/` is a broken duplicate: same `run_info.json` and video, but an empty `metrics.jsonl` (`e3b0c44298fc`) and no summary.

### 7.7 4 Dec finalist HIL bench (`ops_kit/runs/finalists_20261204/`; stack and detail: D06)

The bench is 23 cases × 5 seeds, profile `organiser`, on a Pi 4 at 1800 MHz. Same-gate total with the 10 rolling runs excluded: **A `candidate_A_v30_ppo_it030` 31/105, B `candidate_B_v27_r1` 27/105**. Falls: A 25, B 18. Self-collision runs: A 12, B 5. Both fail the plain dash (0/5) and both 25° ramp cases (0/10). Only the steered dash finished, once each: A in 25.56 s, B in 26.90 s. A's official markdown prints 19/115 because 41 runs were lost to a Pi reboot and rerun. `finalists_A_vs_B_report.zip` holds the same `REPORT.md` (`56d84335cb63`). Latency for A `dash100` seed 0:

```
applied mean 12.3 ms = REAL 7.8 (compute ~7.4 + Pi I/O ~0.4) + MODEL 4.4 (CAN 2.0 + motor frame) + RIG 0.0
RIG Ethernet + Mac p99 ~1.6 ms: measured, not applied.   (B: REAL 8.0, RIG p99 ~1.5)
```

Every completed run was rig-free, so the rig did not understate these counts.

## 8. Conv-named files

| Conv entry | In workspace? |
|---|---|
| `benchmarks/LEADERBOARD.csv`, `.md` | Yes; 70 rows now (30 on 4 Nov) |
| `benchmarks/runs/<policy>/<run-id>/metrics.json`, `summary.md`, `videos.txt` | No; runs hold `results.json` + `meta.json` |
| `results.json`, `metrics.json`, `job_result.json` (generic) | Yes: 347, 195 and 14 files under ROOT |
| `combined_table.json` | `part_train/results/combined_sprint/` (row `combined_cfields0`, score 43.5, gate FAIL) |
| `combined_cfields0/combined_table.json` | No such path; the row above is it |
| `B3s2_cap70`, `B3s2_cap75`, `B3s2_cap75_bmax50`, `F3v7_shipped` `results.json`; `stage1_summary.json` | `hybrid_gait/runs/stage1_clamp_ablation/eval_v122/` |
| `hybrid_gait/results/RESULT_phase0.md` | Yes; same bytes in `dark/hybrid_gait/results/` (`8f516dbbf59b`) |
| `round_c_summary.json`, `stage3_summary.json` | `hybrid_gait/runs/…`; same bytes in `part_train/results/summaries/` |
| `dark/analysis/hs_dhav1w/submission/final/flat/`, `official_sim_20261101_165733/flat/` | Only inside `xfarm/runs/{him-ppo/…a3ba,baseline/…372b}/xfarm/starter/dark/analysis/` (identical): starter policy, 41 runs, 2 falls, cmd ≤ 3.0 m/s, best mean 1.71 m/s |
| `R/eval/results.csv` | No `R/` directory |
| `GPU_Runner/results/xterra_5031`, `xterra_5038` `/out/reference/` | Yes (§6) |
| runs `a3ba`, `b04c`, baseline kernels | `xfarm/runs/`; `baseline-372b` failed on NaN critic observations; `b04c` eval timed out |

hybrid_gait clamp ablation (v1.2.2, seeds 0–2, 20 Nov): `F3v7_shipped` with the 5.0 fallback `vx_max` scores 53.683 and exits the lane on all 3 dashes. The conv log quotes 53.06 for the graded policy (p. 204); that is a different run. `F3v7_cap65`, `B3s2_cap70`, `B3s2_cap75` and `B3s2_cap75_bmax50` (`vx_max` 7.0) score 58.02–58.10 and dash in 31.89–31.95 s. All five fail the gate with 11 scored falls, MRS 0 and robust speed 1.764. Round C (3 arms × 3 training seeds) has 0 gate passes; the best, `C_full_s2`, scores 52.957 with a 17.43 s dash. Stage 3 (6 arms) has 0 gate passes, scores 51.4–55.9. In these summaries the suffix `_ms` means "mean ± sd", not milliseconds. `RESULT_phase0.md` is seed 0 only, with 40 / ±45 rad/s wheel clips. SPRINT ran 1.11–5.80 m/s and dashed in 18.58 / 18.60 s; SAFE plateaued at 2.7–2.9 m/s. Both fell 2/4 at a 250 N standing push.

## 9. Organiser board results (claims in chat and Discord, not files)

| Date | Team 5709 on the organiser board | Source |
|---|---|---|
| 10 Nov | fell and self-collided at 2.98 m/s (internal board ranked that policy 1st) | conv log p. 204 |
| 13 Nov | fell and self-collided at 6.05 m/s | conv log p. 204 |
| "17 Nov" | 6th of 15 ranked (22 evaluated), clean, 6.54 m/s; leader IIT_8511 at 8.43 | conv log p. 200, 204 |
| 1 Dec | board max vx: `combined_v2` 7.02 m/s; best IIT_8511 8.48 | `DHAV-Hy_project_knowledge.md` §10.1 |
| 30 Nov (private eval) | 9.18 m/s peak at cmd 8; cmd 9/10/11 peak 6.79/6.73/6.59; 5 falls (25° ramp 3, 10 kg 2) | `discord_summary.txt` verbatim |

The names.txt "15 Nov review update" is the conv log's update (p. 200–201). It overturned the 15 Nov "fell, not ranked, 6.05" verdict. Discord lists board updates on 5, 10, 13 and 21 Nov only, so "17 Nov" is unconfirmed. Self-contact rows on 30 Nov: the verbatim report says four; the Discord TL;DR says six. The verbatim report is in force. On the three checked dates, envsuite mispredicted the board each time (conv log p. 204–205). On 17 Nov it had failed the graded policy (53.06, MRS 0). Only `hybrid_gait`'s orgsim predicted the result: 0 falls in 39 runs and a 6.54 m/s peak. The organiser says the public board is a stability aid, not final scoring (`KEY_FACTS.md`).

## 10. Measured, assumed, missing

- **Measured in sim:** every score, fall count and speed above, on the stated plant. None is a hardware measurement; no real-robot result exists in the workspace.
- **Assumed:** scoring weights, the 5.0 m/s dash reference, the 5.54 m/s `farm_speed` reference, the 50/50 `farm_real` split, gate thresholds (80 %/0.1 s, 70°). In latency lines, CAN 2 ms and the motor-frame wait are MODEL assumptions.
- **Missing:** any v1.2.3 result; any eval at 33–35 rad/s except the V4_B1 diag; any multi-seed run on the organiser's own eval script (`official_eval` and `dark_eval_hs` are one rollout per command).

## 11. Consequences

- Rank only within one suite version; v1.2.1, v1.2.2 and v1.2.3 scores are not comparable. Every score here is on the superseded v1.2.2 plant, whose free-wheel limit (3.44 m/s) is about 0.5 m/s above the 34 rad/s plant's (≈2.9 m/s).
- Do not read `score` as rank. The board ranks gate → robust speed → MRS → degradation → dash → hardware load → top speed → CoT. Simple sum is display only.
- Passing this suite's gate meant being slow: every passing run dashes in 31.78 s or more, and every fast policy fails on the 80 % torque rule. The suite cannot judge sprinters, and the organiser board disagreed with it.
- Partial-suite scores (`g4_clock` 74.849, `matched/*`, smokes) and 1-seed results (v1.2, v1.2.1-1seed, `RESULT_phase0`, `official_eval`, `peak.csv`, pulsar) are indications only.
- The gate depends on the `vx_max` the policy declares (`lime_800` vs `limv_800`).
- The rig-free finalist bench shows 0/5 dash and 0/10 on the 25° ramp for both finalists.

## 12. Corrections to D05 membership

| Entry | Problem | Moved to |
|---|---|---|
| `dark-horse/analysis/` | 18 analysis scripts, no results | D04 |
| `sim2real-policy/analysis/` | one envsuite policy wrapper script | D04 |
| `ops_kit/runs/{hil,hil_cockpit,hil_finish_hw,hil_runtime,dhav_hy_rarl,finalists_20261204}/`, `finalists_A_vs_B_report.zip` | HIL outputs; the `ROOT/runs/hil*` dirs listed in D06 hold 1 file each | D06 |
| `ops_kit/runs/{pi_os_budget,policy_pi_bench3}/` | Pi timing | D07 |
| `ops_kit/runs/reports/` | HIL setup and report PDFs, checks note | D06 / D11 |
| `ops_kit/runs/org_shadow/` | 535-symlink organiser-layout shadow + eval scripts | D04 |
| `light-matter/V4_B1_*/review/{pi,tools,patches,candidates}` | Pi timing (already D07), scripts, training diffs, policy exports | D07, D04, D19, D19 |
| `_whatsapp…/eval_analysis/V4_B1_pi_lane_logs/` | byte-identical to `ops_kit/runs/hil_runtime/` logs | D07 (duplicate) |
| `h100_results/rudra_download/` except `sprint/h100/out/grade_g4_clock/`, `h100-eval_*.out` | checkpoints, training `metrics.csv`, SLURM scripts | D19 / D09 |
| `thou-shall-climb/metrics/training_per_checkpoint.csv` | training curve | D19 |
| `benchmarks/site/`, `.github/`, `.vercel/` | leaderboard website code and CI | D04 |
| conv: `R/eval/results.csv`, `combined_cfields0/combined_table.json`, `benchmarks/runs/*/*/{metrics.json,summary.md,videos.txt}` | do not exist | — |
| Add: `GPU_Runner/results/` (248 jobs, 6.0 GB) | eval outputs, farm reference runs | D05 |
| Add: `part_train/results/`, `train_fast/results/`, `hybrid_gait/runs/*/eval_v122` + summaries, `hybrid_gait/results/`, `xfarm/runs/*/*/eval*` | eval result sets named in conv | D05 |
| Add: `Aux-PPO/results/`, `draco-multi-teacher/release/*/results.json`, `dark-horse/*/metrics/xfarm_v122/`, `ops_kit/bench/runs/` | further eval result sets | D05 |

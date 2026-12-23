# D05 TLDR — benchmark results and leaderboard

Source: `D05_bench_results_writeup.md`. Every envsuite score in the workspace is suite v1.2.2 or older (40 rad/s wheel cap, linear 40/80 N·m legs); none is on v1.2.3 (P50 plant, 34 rad/s wheel), and none is a real-robot measurement.

## Result sets and versions

| Result set | Suite / sim | Seeds | Status |
|---|---|---|---|
| `benchmarks/` (70 runs, HEAD `1e80e8a`, 8 Nov), `GPU_Runner` farms, `hybrid_gait/runs`, `thou-shall-*/xfarm_eval`, Extreme `upstream` | envsuite v1.2.2, MuJoCo 3.10.0 | 0–2 (Extreme 23001–23003) | plant superseded |
| Extreme `matched`, `flat-probe` | v1.2.2, partial | 2 | partial |
| `h100_results/eval_g4_clock.txt` | v1.2.2, `dash_standing` only | 3 | partial, not comparable |
| `xfarm/runs/him-ppo/…a3ba` older evals | v1.2 / v1.2.1 | 1 | superseded, 1 seed |
| `fast_aux/results/official_eval/` (20 Nov) | organiser script | 1 rollout per command | ≥ 40 rad/s wheel |
| `RESULT_phase0.md` | orgsim | seed 0 | 40 / ±45 rad/s clips |
| V4_B1 fix analysis (6 Dec) | Mac MuJoCo, P50, wheel 33/35 rad/s | diag cells | current plant, sim only |
| `eval_runs_pulsar` (5 Dec) | Isaac Sim, p50 law | 1 episode, 1 seed | indication only |
| 4 Dec finalist HIL bench | Pi 4 + Mac MuJoCo | 5 | 14 N·m / 45 rad/s placeholder wheel |

| Suite | Wheel model | `results.json` count |
|---|---|---|
| v1 / v1.1 / v1.2 | — | 1 / 3 / 2 (1 seed) |
| v1.2.1 | no-load = 40 rad/s cap, free wheel 35.9 rad/s (3.09 m/s) | 3 × 1 seed, 4 × 3 seeds |
| v1.2.2 | 45 rad/s no-load, 40 rad/s cap (3.44 m/s) | 143 × 3 seeds, 28 × 8 seeds, 12 other seed sets, 3 × 1 seed |
| v1.2.3 | P50 legs 38.71/77.42 N·m; wheel 14 N·m / 34 rad/s (≈2.9 m/s) | **0** |
| Real robot (organiser, 3 Dec) | 33–35 rad/s actual | — |

## Three numbers per run

Only the rank orders the board. Score and simple sum are display only.

| Number | Range | How |
|---|---|---|
| Rank | lexicographic | gate → robust speed (0.05 m/s) → MRS (0.1 m/s) → degradation (0.02) → dash (0.5 s) → hardware load (5 %) → top speed → CoT |
| Score | 0–100 | mean of 21 scored scenario scores |
| Simple sum | 0–7 | sum of 7 domains: speed, tracking, controllability, stability, efficiency, self-collision, robustness |

The gate fails on any fall, self-collision, trunk contact, tilt ≥ 70°, torque > 80 % for > 0.1 s, NaN or interface mismatch.

```
normal = 100·p·F·(0.6·exp(−(rmse_vx + rmse_vy + 0.5·rmse_yaw)) + 0.4/(1 + CoT))
dash   = 100·c·F·(0.6·min(1, v̄/5.0) + 0.25·exp(−(rmse_vy + 0.5·rmse_yaw + 2|ψ| + |y|/2.5)) + 0.15·exp(−t_stop/2))
F = 1 − 0.5·falls/trials;  c = 1 if crossed else 0.5·progress;  × (1 − 0.5·min(1, t_leg_contact/1 s))
CoT = ∫Σ|τ q̇|dt / (m g d);  fall = |roll| or |pitch| ≥ 70°
farm_base@1 = mean;  farm_real@3 = 0.5·mean + 0.5·min;  farm_speed@1 = mean 100 m time (lower better)
farm_speed@2/@3 points = 100·(100/t)/5.54, fall = 0
```

Checks on files: `router4_sprint` `cmd_sweep_flat` recomputes to 59.27 (file 59.272) and its 21-scenario mean to 73.923; `xterra_5038` 0.5·59.488 + 0.5·32.987 = 46.237. The organiser's judging weights (sim 25 %, real 60 %, presentation 5 %, report 10 %) are not in the rank; the 0.6/0.4 weights were the agent's choices (conv log p. 64–65).

## Team leaderboard (`benchmarks/`) and all v1.2.2 runs

70 runs, published 4/7/8 Nov; gate 18 pass / 52 fail. `vx_max`: 5.0 ×62, 3.5 ×4, 7.0 ×2, 3.4 ×1, 3.0 ×1.

| Rank | Run | Gate | Robust | MRS | Dash s | HW load | Top m/s | Score | Simple |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `limc_1700` | pass | 1.952 | 3.50 | 31.78 | 0.336 | 3.18 | 73.238 | 5.218 |
| 2 | `router2_sprint` | pass | 1.952 | 3.50 | 31.78 | 0.336 | 3.18 | 73.238 | 5.218 |
| 3 | `xterra_1044` | pass | 1.952 | 3.50 | 31.78 | 0.336 | 3.18 | 72.274 | 5.219 |
| 4 | `router4_sprint` | pass | 1.952 | 3.50 | 31.78 | 0.399 | 3.18 | 73.923 | 5.951 |
| 5 | `distilled_r1` | pass | 1.952 | 3.50 | 31.79 | 0.404 | 3.18 | 73.514 | 5.938 |
| 55 | `him-ppo-a3ba` | FAIL | 0.000 | 1.25 | – | 0.342 | 2.62 | 43.906 | 3.587 |

| Fact | Value |
|---|---|
| Same policy | `limc_1700` = `xterra_1044` (`035bbdc17ab0`); `lime_800` = `limv_800`: FAIL at `vx_max` 5.0, pass at 3.5 |
| Sprint invisible | `router2_sprint` identical to `limc_1700` in every column |
| Extremes (all FAIL) | dash 30.69 s (`auxppo_v2`); top 5.17 m/s and orgcheck 4.96 m/s (`r2_1000`); MRS ≤ 3.5 |
| Top-run self-collision | 1.32 s (domain 0.267), still gate pass |
| Unscored stress | all 70 fail `stress_drop` and `stress_stairs` |
| `limc_1700` orgcheck | 2.98 m/s at cmd 4.0, 0/43, 0/51 = 10 Nov board speed |
| a3ba history | v1.2: 43.531 / 28 falls; v1.2.1: 43.687 / 25; v1.2.2: 43.906 / 72 |
| Rows; site | 30 on 4 Nov → 70; `xterra-leaderboard` → `dark-leaderboard` (Vercel) → self-hosted (4 Nov); local `data.json` stale (9 Nov) |
| All v1.2.2 complete results | 137 (114 policies); 21 gate passes, all dash ≥ 31.78 s |
| Runs dashing 17.4–17.8 s | 8, all FAIL with 111 reasons, mostly the 80 % torque rule |
| Free-wheel check | "E top speed 4.61 m/s > free-wheel 3.44" (`combined_table.json`) |

## Farm reference runs (policy `c6f12bae609a`, `vx_max` 8.0)

| Job | Farm | Score | Suite score / falls |
|---|---|---|---|
| `xterra_5031` | `farm_base@1` (23) | 57.086 | 57.086 / 7, FAIL |
| `xterra_5038` | `farm_real@3` (24) | 46.237 | 59.488 / 3 |
| `xterra_5037`, `5040` | `farm_speed@3` (30) | 84.451 pts, 15/15 | 60.620 / 7, FAIL |
| `xterra_1044` | `farm_speed@1` | 33.455 s | 72.274, pass |
| `train_fast` (`51283f843715`) | `farm_speed@3` | 86.079 pts, 15/15 | 55.966, FAIL |
| `dark_eval_hs` | organiser `eval_hs` | 101/101 no fall; sprint best 5.491 m/s | — |

`5040` course points: flat 99.74, grass 87.03, marble 100.80, bumps 5 cm 75.22, bumps 10 cm 59.46.

## Other result sets

| Set | Headline |
|---|---|
| `fast_aux` official eval | best mean vx 5.87–5.92 m/s (`ff` 2.96); falls flat/terrain: fast 0/6, ff 0/2, r1 3/8, r5 0/4, teacher 0/0; wheel peak 35.6–36.9 rad/s |
| `fast_aux/README.md` (claim, not re-run) | 100 m 17.86 / 18.04 / 17.52 s; `farm_speed@1` 27.12 s, gate FAIL |
| Extreme upstream / flat-probe | 42.979 (19 falls), 42.749 (8), gate FAIL 115 reasons, robust 2.79, dash 30.7 s / AuxPPO 4/8 falls per seed, bounded 0/8; best arm `research_only` |
| `thou-shall` climb / not-drift / not-fall | 0.113 (500 falls) / 47.615 (60) / 49.267 (77); all FAIL |
| `thou-shall` `peak.csv`, `payload.csv` | 67 runs, 0 falls, best 5.96 m/s, best 100 m 18.04 s; 5.10–5.40 m/s at 0 kg, 4.65–4.81 at 10 kg (cmd 7) |
| `g4_clock` | 74.849 on 1 scenario; dash 17.16–17.26 s, peak 6.52 m/s |
| Stage-1 clamp ablation | `F3v7_shipped` 53.683 (lane exits); caps 58.02–58.10, dash 31.89–31.95 s; all FAIL |
| Round C / stage 3 (`_ms` = mean ± sd) | 0 gate passes; best `C_full_s2` 52.957, dash 17.43 s; stage 3 51.4–55.9 |
| `RESULT_phase0.md` | SPRINT 1.11–5.80 m/s, dash 18.58 / 18.60 s; SAFE 2.7–2.9; both 2/4 falls at 250 N |
| Pulsar Isaac | peak 2.46 (dry) / 2.63 (marble) m/s at cmd 11; "success" = no fall |

## V4_B1 (both NO-GO) and finalists (current plant)

| Suite | V4_B1 | Fix r0 | Fix r1 |
|---|---|---|---|
| Dash matrix (24) | 16/24, 1 fall, 7 sc | 20/24, 0, 4 | 20/24, 0, 4 |
| Envelope (60) | 39/60, 8, 15 | 50/60, 6, 6 | 52/60, 4, 5 |
| Organiser B1–B9 (26) | 18/26, 4, 2 | 19/26, 3, 2 | – |

| Finalist bench (4 Dec, D06) | A `v30_ppo_it030` | B `v27_r1` |
|---|---|---|
| Pass (rolling excluded) | 31/105 | 27/105 |
| Falls / self-collision runs | 25 / 12 | 18 / 5 |
| Plain dash / 25° ramp | 0/5 / 0/10 | 0/5 / 0/10 |
| Steered dash finish | 25.56 s | 26.90 s |

```
Finalist A dash100 s0: applied mean 12.3 ms = REAL 7.8 (compute ~7.4 + Pi I/O ~0.4) + MODEL 4.4 (CAN 2.0 + motor frame) + RIG 0.0
                       RIG Ethernet + Mac p99 ~1.6 ms: measured, not applied. All completed runs rig-free.
V4_B1 Pi A:            predicted ≈ 38.8 ms = REAL 34.3 (compute p99; Pi I/O not measured) + MODEL 4.5 (CAN 2.0 + frame 2.5) + RIG 0.0
FIX_EXACT_FAST xterra3: predicted p50 21.3 ms = REAL 16.8 + MODEL 4.5 + RIG 0.0; slow ticks 14/1350 (Pi compute 14, rig 0)
V4_B1 sim cells:       REAL 0 + MODEL fixed delay 0/10/20/30 ms + RIG 0
```

MODEL parts are assumptions until calibrated on the robot. No RIG time reached a simulated robot.

## Organiser board (chat claims)

| Date | 5709 on board |
|---|---|
| 10 Nov | fell + self-collided, 2.98 m/s (internal rank 1) |
| 13 Nov | fell + self-collided, 6.05 m/s |
| "17 Nov" (unconfirmed date) | 6th of 15, clean, 6.54 m/s; leader 8.43 |
| 1 Dec | `combined_v2` 7.02 m/s; best 8.48 |
| 30 Nov private eval | peak 9.18 m/s; 5 falls; self-contact rows 4 (verbatim) vs 6 (TL;DR) |

envsuite mispredicted the board 3/3 times; only orgsim matched 6.54 m/s with 0 falls.

## Membership corrections

| Entry | Moved to |
|---|---|
| `dark-horse/analysis/`, `sim2real-policy/analysis/`, `ops_kit/runs/org_shadow/`, `benchmarks/site/` | D04 |
| `ops_kit/runs/{hil*,dhav_hy_rarl,finalists_20261204}/`, finalists zip, `reports/` | D06 (`reports/` also D11) |
| `ops_kit/runs/{pi_os_budget,policy_pi_bench3}/`, review `pi/`, `V4_B1_pi_lane_logs/` | D07 |
| `rudra_download/` training files, review `patches/`, `candidates/`, `training_per_checkpoint.csv` | D19 (SLURM scripts D09) |
| `R/eval/results.csv`, `combined_cfields0/combined_table.json`, per-run `metrics.json`/`summary.md`/`videos.txt` | do not exist |
| `GPU_Runner/results/`, `part_train/results/`, `train_fast/results/`, `hybrid_gait/runs/*`, `xfarm/runs/*/*/eval*`, `Aux-PPO/results/`, `draco-multi-teacher/release/` | add to D05 |

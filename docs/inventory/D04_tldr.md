# D04 TLDR — Bench & eval harnesses

Source: `D04_bench_harness_writeup.md`. Root `official_bench_package/` and its light-matter V1 twin give the legs NaN torque limits in 82 of 86 realistic scenarios since the 6 Dec p50 switch, so use `ops_kit/official_bench_package`. Only `dark/scripts/` (identical to the organiser kit apart from `_actuator.py`) is organiser-issued.

## Current copy of each harness

Six harness families; one current copy each.

| Harness | Current path | Version | Engine | Use |
|---|---|---|---|---|
| Organiser evaluator | `dark/scripts/` | dark 2c0aeb7 (6 Dec) | MuJoCo | sweep, report only |
| `official_bench_package` | `ops_kit/official_bench_package/` | bf6a910 (6 Dec), b55fbe3 (5 Dec) | MuJoCo, vendored dark-main | 42 edges + Monte-Carlo; `--realistic` 86 |
| envsuite | `sim2real-bench/` | 1.2.3, suite v1.2.3 (1167c37) | own MuJoCo, `mujoco==3.10.0` | leaderboard suite, 44-factor `real`, `judge` |
| s2r drive-world | `sim2real_bench/` | 11e4c18 (6 Dec) | MuJoCo via `copykit/orgsim` | tracks, gate, `bench_std.py` |
| Isaac bench | `isaac-policy-bench/` | 841dd7e (6 Dec) | `--backend isaac` (Isaac Sim 5.1.0) or `mujoco` | profiles, scorecard |
| ops_kit cases | `ops_kit/bench/` | bf6a910 | dark sim2sim subprocess | 78 cases |

`sim2real-bench/` (envsuite; older 1.2.2 lives in `environments/`, 5dab05d) and `sim2real_bench/` (s2r) share no code. No organiser source names `official_bench_package`: it arrived in a WhatsApp bundle on 3 Dec.

## `official_bench_package` copies (6)

All six share `hardware_filter.py` 74609505eb8a, `report.py`, `run_benchmark.py` and vendored sim2sim 2f7c87c92e33.

| Copy | `official_contract.py` | `_actuator.py` default | Leg law | Status |
|---|---|---|---|---|
| WhatsApp V1 and V2 bundles | e71f3b00e3c0 | `auto` (7bf762cbda23) | starter DC | 3 Dec original |
| root + `light-matter/FINAL_V3_ORIG_STAIR_BUNDLE` | 1beabaae84ef | `p50` (90c89293677a) | NaN when scaled | broken |
| `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE` | 5c39b5f496ca | `p50` | P50 × leg_kt·voltage·sag | = ops_kit code |
| `ops_kit/official_bench_package` | 5c39b5f496ca | `p50` | P50 × scaling; wheel 14 N·m, 34 rad/s (33–35) | current |

Test output at τ = 30 N·m, dq = [20, 20, 10, 30] rad/s (hip, thigh, knee, wheel):

| Case | Output |
|---|---|
| root, no scaling | 13.834, 13.834, 27.668, 4.667 |
| root, `MEDIUM_HW` | NaN, NaN, NaN, 5.04 |
| ops_kit, `MEDIUM_HW` | 11.759, 11.759, 23.518, 1.482 |
| WhatsApp `auto` | −2.036, −2.036, −4.072, 4.667 |

Scenario counts: edges 42 (41 without uneven), quick 28 (27) where the README says ~18, realistic 26 + 60 = 86 where the ops_kit README says 84.

## Organiser evaluator copies

The organiser kit's eval, sim2sim and `eval_hs` scripts are byte-identical to `dark/scripts/`.

| File | Copies | Distinct | Main hash |
|---|---|---|---|
| `eval_policy_dhav1w.py` | 142 | 3 | 1f7c11788744 ×135 |
| `sim2sim_mujoco_dhav1w.py` | 142 | 8 | 9efc2cfa5f0a ×62, 53534eb5ee3e ×59 |
| `_actuator.py` beside them | 142 | 2 + 1 none | 90c89293677a (p50) ×138; 7bf762cbda23 (`auto`) ×3 |
| `eval_hs_dhav1w.sh` | 75 | 2 | 82a3d48d8bf6 ×73 |

The 6 Dec sweep rewrote archived copies (`GPU_Runner/release-src/...`), so they need `--actuator-model auto` to reproduce old runs.

## What each harness scores

| Harness | Runs | Pass/fail | Score |
|---|---|---|---|
| Organiser | command sweeps × terrains, 6 s (2.5 s transient dropped) | none | none |
| `official_bench_package` | 42 edges / 86 realistic; Monte-Carlo seed 10 000 + index | hard: fell, self-contact > 0, knee < 0.08 m, roll > 35°, pitch > 30°; soft: hip splay > 0.15 rad, lane, creep, tracking, bounce | pass count |
| envsuite | 21 scored (+2 unscored) × seeds 0, 1, 2 | gate: survival < 1, self-collision, tilt ≥ 70°, torque > 80 % for > 0.10 s | lexicographic rank; 0–100 score reported only |
| s2r `bench_std.py` | `quick` 4 cases … `full`; seeds 0, 1, 2 | 0 self-contact steps, hold 1.5 s, regear 4 s | pass per case |
| Isaac `bench.py` | 108 episodes / 15 scenarios per profile and seed; nominal seeds 12 (MuJoCo) / 6 (Isaac) | fall rate ≤ 5 % pass, ≤ 20 % warn; margin ≥ 1.5 pass | scorecard (thresholds "ASSUMPTIONS") |

## envsuite 1.2.3 key rules

| Item | Value |
|---|---|
| Ranking | gate → robust speed (0.05) → MRS (0.1) → degradation (0.02) → dash time (0.5 s) → hardware load (5 %) → top speed, CoT |
| Speed domain | MRS / 4.0 m/s; sweep tops at 4.25 m/s, so it cannot separate sprint policies |
| Factors | 44 (pyproject still says 30); gates baseline ≥ 0.9, combined ≥ 0.8 |
| Plant | P50 legs, wheel 14 N·m / 34 rad/s; v1.2.2 scores not comparable |
| Chat claim (p. 204–205) | mispredicted boards of 10, 13, 17 Nov; orgsim matched 6.54 m/s, 0 falls (unverified) |

## Realism profiles

All timing below is MODEL except the Isaac `rpi4` range.

| Harness / profile | Action delay ms | Obs delay ms | Other |
|---|---|---|---|
| Isaac `rpi4` | U(5.5, 8.5), jitter 1.5 | — | dropout 0 |
| Isaac `nominal` | 0–20, jitter 2 | 0–10 (+IMU 0–5) | drop 1 %, overrun 0.5 %, 28 groups |
| s2r `realistic` / `standard` | 2–10 / 4–14 | 1–6 / 2–8 | drop 0.3 % / 1 % |
| s2r `nominal` / `hard` / `delay_x` | 0–20 / 0–30 / 20–45 | 0–10 / 0–20 / 10–25 | drop 1 % / 3 % / 4 % |
| official `MEDIUM` / `HARSH` | 15–30 / 30–60 | 0–20 / 20–40 | realistic cap cmd + obs ≤ 30 ms |

## Fall rule and plant per harness

| Harness | Fall | Leg law | Wheel |
|---|---|---|---|
| Organiser | alive < 0.95 (tilt ≥ 64.2°) or height < 0.1 m | default p50 (kit: `auto`) | deploy DC |
| official (ops_kit) | tilt ≥ 64.2° or z < 0.12 m | P50 × scaling | 34 rad/s |
| envsuite 1.2.3 | tilt ≥ 70°, trunk contact, z < 0.15 m | P50 | 34 rad/s |
| s2r | tilt > 70°, lane exit | `p50` / `legacy` | 34 / 45 rad/s |
| Isaac | tilt > 60° or z < 0.15 m | `p50` / `deploy` | 45 rad/s |

The organiser trips at 70° pitch or roll and also fails on joint limits, which no harness checks.

## Latency (REAL / MODEL / RIG)

No D04 harness has the Pi in the loop; RIG = 0 everywhere, so no RIG part reached any simulated robot.

| Source | Figure | Split |
|---|---|---|
| Isaac `rpi4` | 5.5–8.5 ms + 1.5 jitter | REAL Pi compute (p50 5.72–5.85, max 8.58 ms; D07); Pi overhead 0.94 ms and MODEL CAN 2 ms not split out |
| s2r, official, envsuite, Isaac `nominal` | ranges above | MODEL, uncalibrated |
| `bench_std.py` | profile delays | MODEL only |
| `xfarm check` | p99 ≤ 5 ms laptop | laptop compute; Pi ×4 assumed |
| `final_benchmark_bundle` | ~3–5 ms Pi | claimed, unverified |

## Wrappers and testers

| Path | Role |
|---|---|
| `xfarm` `evaluate.py`/`safe_eval.py` | envsuite wrapper, 3 seeds, child process, `ok/no_video/partial/failed` |
| `xfarm check` | 16 outputs, 50 Hz, no recurrent (fail); latency and action std > 0.5 (warn) |
| `xfarm orgcheck` / `render` | organiser sweep, unscored / videos to Drive |
| `fast_aux/tools/submission_gate.sh` | organiser check + organiser script to 8 m/s + envsuite gate |
| `Aux-PPO/tester`, `draco .../check_gate.py` | stale DC-law mirror / envsuite v1.2.1 gate, not organiser rules |

## History

| Date | Event |
|---|---|
| 4 Nov | xfarm orgcheck, safe eval, train/eval split (b2202e8) |
| 20 Nov | review: envsuite blind to sprints |
| 3 Dec | WhatsApp bench bundle (`auto` law) |
| 5 Dec | ops_kit real plant + creep fix (b55fbe3) |
| 6 Dec | P50 default everywhere (138 copies); root bench breaks; envsuite 1.2.3 |

## Consequences

- Rerun anything scored with root `official_bench_package` after 6 Dec 08:22.
- Never compare `auto`-law results with P50 results.
- Call only `dark/scripts/` "official"; state the fall rule (60° / 64.2° / 70°) with each result.
- Isaac wheels at 45 rad/s make its speeds optimistic against 33–35 rad/s.

## Membership corrections

| Entry | Moved to |
|---|---|
| `xfarm/nan_guard.py` (training guard) | D19 |
| `xfarm/kaggle_logs.py` | D09 |
| `score.py` (retrieval scorer) | D09 |
| `R/eval/scenarios.csv`, `ops_kit/bench/runs/`, `energy-dust/benchmarks` | D05 |
| `Extreme-S2-S3/verify.py` | D08 |
| `final_benchmark_bundle/candidate_*` | D19 |
| `_whatsapp_xterra_extract/final_v3_nontrain/` | D17 |

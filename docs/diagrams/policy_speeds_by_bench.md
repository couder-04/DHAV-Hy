# Policy speeds by bench

Generated from `benchmarks/LEADERBOARD.csv` (envsuite v1.2.2) plus curated final-opt / official_bench / Isaac / HIL results.

**Do not mix columns across benches.** Envsuite v1.2.2 uses a 40 rad/s wheel cap (~3.44 m/s free-wheel) and sweeps that stop at 4.25 m/s. Final-opt / official_bench / Isaac / HIL use the P50 plant and different scenarios.

---

## Newer / curated policies (other benches)

| Policy | Max m/s | Avg m/s | Suite | Benchmarks tested |
|---|---:|---:|---|---|
| V4_B1_FIX_EXACT_FAST | 7.77 | 2.05 | official_bench | official_bench_p50 (43 tags); max=peak_1s, avg=mean speed_mean |
| BASE (primary_BT2_20_R6_CBF_WTX) | 7.53 | 3.18 | final_opt P50 | MuJoCo final_opt: bench + sealed + dash battery; peak 1s @ cmd 11 / mean gallop |
| K2 (BT2_20_R6_CBF_BIAS_K2_WTX) | 7.33 | 3.12 | final_opt P50 | same MuJoCo final_opt suite as BASE |
| final_opt_F4 | 7.04 | 3.10 | final_opt P50 | same MuJoCo final_opt suite |
| FINAL_V3_ORIG_STAIR | 6.86 | 1.66 | official_bench | official_bench (43 tags) |
| BASE Isaac dashes | 6.76 | — | Isaac | Isaac Sim dash_100m across lab_flat / pitch / marble / mud |
| primary_KXB_R6_WTX | 6.62 | — | Isaac + HIL | Isaac dash dry/marble/wet (6.07/6.62/6.50); HIL kxb_s* |
| final_opt_J1 | 6.26 | 3.09 | final_opt P50 | max = B1_cmd_delay_20ms peak (dash peak N/A); mean gallop |
| K2 Isaac dashes | 6.11 | — | Isaac | Isaac Sim 5.1 dash_100m, rpi4+nominal, P50, wheel 35 rad/s |
| final_opt_F2 | 5.80 | 3.06 | final_opt P50 | max = B1_cmd_delay_20ms peak; mean gallop |
| pulsar_s3off_stage1f | 2.63 | — | Isaac + HIL | Isaac dash dry/marble cmd 11 p50 (2.46/2.63); HIL stage1_smoke |
| primary_KEXT5_M200_H5_100_WTX | — | — | HIL | HIL stage1_smoke / s1full (PASS/FAIL only — no speed logged) |

---

## envsuite v1.2.2 full suite (70 policies)

Sorted by **max** (nominal top speed), then avg. Max = `nominal_top_speed_mps`. Avg = `raw_avg_speed_mps`.

| # | Policy / run | Max m/s | Avg m/s | MRS | Robust | Gate | Score | Experiment |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 1 | `r2_1000` | 5.174 | 4.246 | 0.00 | 0.000 | FAIL | 29.5 | eval-v122 |
| 2 | `r6_1100` | 4.318 | 2.110 | 0.00 | 0.000 | FAIL | 48.5 | eval-v122 |
| 3 | `auxppo_v2` | 3.180 | 3.179 | 0.00 | 2.792 | FAIL | 43.1 | eval-v122 |
| 4 | `dreamwaq_s4` | 3.180 | 2.438 | 0.75 | 0.813 | FAIL | 46.7 | eval-v122 |
| 5 | `dq38` | 3.179 | 2.213 | 0.00 | 0.000 | FAIL | 62.2 | eval-v122 |
| 6 | `draco_control` | 3.178 | 2.230 | 0.75 | 0.000 | FAIL | 60.5 | eval-v122 |
| 7 | `aj_q38` | 3.178 | 1.924 | 3.50 | 1.388 | PASS | 62.9 | eval-v122 |
| 8 | `lim_500` | 3.178 | 2.086 | 2.50 | 1.890 | FAIL | 65.5 | eval-v122 |
| 9 | `pure_700` | 3.178 | 2.017 | 3.50 | 1.881 | FAIL | 67.2 | eval-v122 |
| 10 | `lim_600` | 3.178 | 2.012 | 3.50 | 1.844 | FAIL | 68.6 | eval-v122 |
| 11 | `lim_700` | 3.177 | 2.017 | 3.50 | 1.824 | FAIL | 71.7 | eval-v122 |
| 12 | `lime_900` | 3.177 | 2.014 | 3.50 | 1.914 | FAIL | 72.6 | eval-v122 |
| 13 | `lim_900` | 3.177 | 1.992 | 3.50 | 1.807 | FAIL | 68.2 | eval-v122 |
| 14 | `twl_700` | 3.177 | 2.017 | 3.50 | 1.824 | FAIL | 68.5 | eval-v122 |
| 15 | `ft_700` | 3.177 | 2.017 | 3.50 | 1.800 | FAIL | 71.1 | eval-v122 |
| 16 | `ftb_700` | 3.177 | 2.016 | 0.50 | 1.796 | FAIL | 62.1 | eval-v122 |
| 17 | `ftc_600` | 3.177 | 2.020 | 3.50 | 1.813 | FAIL | 71.8 | eval-v122 |
| 18 | `two_700` | 3.177 | 2.018 | 3.50 | 1.800 | PASS | 70.5 | eval-v122 |
| 19 | `lime_1000` | 3.177 | 1.999 | 3.50 | 1.902 | FAIL | 71.9 | eval-v122 |
| 20 | `limc_1700` | 3.176 | 2.027 | 3.50 | 1.952 | PASS | 73.2 | eval-v122 |
| 21 | `router2_sprint` | 3.176 | 2.027 | 3.50 | 1.952 | PASS | 73.2 | eval-v122 |
| 22 | `xterra_1044` | 3.176 | 2.027 | 3.50 | 1.952 | PASS | 72.3 | dark-final |
| 23 | `router4_sprint` | 3.176 | 2.027 | 3.50 | 1.952 | PASS | 73.9 | eval-v122 |
| 24 | `lime_400` | 3.176 | 1.950 | 0.00 | 1.830 | FAIL | 64.0 | eval-v122 |
| 25 | `distilled_r1` | 3.176 | 2.041 | 3.50 | 1.952 | PASS | 73.5 | eval-v122 |
| 26 | `limv_800` | 3.176 | 2.002 | 3.50 | 1.899 | PASS | 72.7 | eval-v122 |
| 27 | `lime_800` | 3.176 | 2.002 | 3.50 | 1.899 | FAIL | 72.7 | eval-v122 |
| 28 | `lim_800` | 3.175 | 2.015 | 3.50 | 1.817 | FAIL | 71.8 | eval-v122 |
| 29 | `lim_1000` | 3.174 | 2.027 | 2.70 | 1.839 | FAIL | 66.0 | eval-v122 |
| 30 | `two_m65` | 3.170 | 2.028 | 3.50 | 1.801 | PASS | 70.3 | eval-v122 |
| 31 | `two_1k18` | 3.170 | 2.028 | 3.50 | 1.801 | PASS | 71.3 | eval-v122 |
| 32 | `two_gs` | 3.170 | 2.028 | 3.50 | 1.801 | PASS | 71.1 | eval-v122 |
| 33 | `two_1000` | 3.170 | 2.028 | 3.50 | 1.801 | FAIL | 71.3 | eval-v122 |
| 34 | `ft_a1` | 3.169 | 2.027 | 3.50 | 1.800 | FAIL | 72.0 | eval-v122 |
| 35 | `him_s2` | 3.168 | 2.289 | 1.00 | 1.867 | FAIL | 58.4 | eval-v122 |
| 36 | `auxppo_stageA` | 3.164 | 2.044 | 3.40 | 0.769 | FAIL | 63.2 | eval-v122 |
| 37 | `dreamwaq_s1` | 3.147 | 2.558 | 0.50 | 0.657 | FAIL | 36.3 | eval-v122 |
| 38 | `him_s2_mirror` | 3.146 | 2.248 | 1.50 | 1.769 | FAIL | 57.3 | eval-v122 |
| 39 | `deepak_him_ppo` | 3.126 | 3.104 | 0.00 | 0.000 | FAIL | 21.1 | eval-v122 |
| 40 | `sai_5600` | 3.084 | 2.248 | 0.75 | 1.895 | FAIL | 58.8 | eval-v122 |
| 41 | `him_s2r_s11` | 3.045 | 2.124 | 0.00 | 1.860 | FAIL | 56.4 | eval-v122 |
| 42 | `him_s1_mirror` | 3.044 | 2.168 | 0.00 | 0.000 | FAIL | 55.7 | eval-v122 |
| 43 | `him_s2r_s5` | 3.002 | 2.161 | 0.00 | 0.000 | FAIL | 55.9 | eval-v122 |
| 44 | `him_s1` | 2.974 | 2.195 | 0.00 | 0.000 | FAIL | 49.0 | eval-v122 |
| 45 | `aj_x10` | 2.973 | 1.924 | 3.30 | 1.397 | PASS | 61.9 | eval-v122 |
| 46 | `aj_w347` | 2.973 | 1.924 | 3.30 | 0.000 | PASS | 60.5 | eval-v122 |
| 47 | `him_s2r_s10` | 2.961 | 2.255 | 0.00 | 0.000 | FAIL | 39.2 | eval-v122 |
| 48 | `baseline_s1` | 2.961 | 2.135 | 0.00 | 0.000 | FAIL | 48.7 | eval-v122 |
| 49 | `auxppo_champion` | 2.961 | 1.924 | 3.20 | 1.391 | PASS | 62.3 | eval-v122 |
| 50 | `rma_adapt_s4` | 2.956 | 2.327 | 0.75 | 2.035 | FAIL | 49.4 | eval-v122 |
| 51 | `draco_canonical_1500` | 2.941 | 2.295 | 0.75 | 1.993 | FAIL | 61.0 | eval-v122 |
| 52 | `aj_s20` | 2.922 | 1.924 | 3.20 | 0.172 | PASS | 60.4 | eval-v122 |
| 53 | `auxppo_v2_gate_pass` | 2.922 | 1.924 | 3.20 | 0.000 | PASS | 60.3 | eval-v122 |
| 54 | `dmaster_canonical_1500_gate_pass` | 2.916 | 2.290 | 0.50 | 1.018 | FAIL | 54.1 | eval-v122 |
| 55 | `dmaster_candidate_2000_uncapped` | 2.913 | 2.126 | 0.00 | 1.017 | FAIL | 63.6 | eval-v122 |
| 56 | `him_s2r_s8` | 2.909 | 2.392 | 0.50 | 0.000 | FAIL | 48.9 | eval-v122 |
| 57 | `him_s3_mirror` | 2.904 | 2.098 | 0.00 | 1.914 | FAIL | 62.3 | eval-v122 |
| 58 | `him_s3` | 2.892 | 2.124 | 0.00 | 1.823 | FAIL | 60.9 | eval-v122 |
| 59 | `dmaster_candidate_2000_gate_pass` | 2.883 | 2.126 | 0.00 | 1.017 | FAIL | 63.3 | eval-v122 |
| 60 | `dmaster_candidate_2000_governed_pass` | 2.871 | 2.126 | 0.00 | 1.017 | FAIL | 63.2 | eval-v122 |
| 61 | `cts_s4` | 2.865 | 2.362 | 1.50 | 0.000 | FAIL | 42.5 | eval-v122 |
| 62 | `him_s2r_s9` | 2.846 | 2.532 | 0.25 | 0.000 | FAIL | 39.1 | eval-v122 |
| 63 | `him_s2r_s6` | 2.841 | 2.133 | 2.70 | 0.000 | FAIL | 47.9 | eval-v122 |
| 64 | `estimator_s1` | 2.719 | 1.890 | 0.00 | 0.000 | FAIL | 46.4 | eval-v122 |
| 65 | `cts_s1` | 2.663 | 2.191 | 2.80 | 0.000 | FAIL | 53.0 | eval-v122 |
| 66 | `20261103-182909-him-ppo-a3ba` | 2.618 | 1.628 | 1.25 | 0.000 | FAIL | 43.9 | him-ppo |
| 67 | `draco_champion` | 2.616 | 2.223 | 0.00 | 1.538 | PASS | 63.9 | eval-v122 |
| 68 | `auxppo_gate_vx34` | 2.606 | 1.924 | 2.70 | 0.000 | PASS | 59.1 | eval-v122 |
| 69 | `draco_combine` | 2.087 | 1.787 | 0.00 | 0.000 | FAIL | 36.9 | eval-v122 |
| 70 | `rma4_2000` | — | -0.116 | 0.00 | 0.000 | FAIL | 2.0 | eval-v122 |

### Same table sorted by avg speed

| # | Policy / run | Avg m/s | Max m/s | MRS | Robust | Gate | Score |
|---:|---|---:|---:|---:|---:|---|---:|
| 1 | `r2_1000` | 4.246 | 5.174 | 0.00 | 0.000 | FAIL | 29.5 |
| 2 | `auxppo_v2` | 3.179 | 3.180 | 0.00 | 2.792 | FAIL | 43.1 |
| 3 | `deepak_him_ppo` | 3.104 | 3.126 | 0.00 | 0.000 | FAIL | 21.1 |
| 4 | `dreamwaq_s1` | 2.558 | 3.147 | 0.50 | 0.657 | FAIL | 36.3 |
| 5 | `him_s2r_s9` | 2.532 | 2.846 | 0.25 | 0.000 | FAIL | 39.1 |
| 6 | `dreamwaq_s4` | 2.438 | 3.180 | 0.75 | 0.813 | FAIL | 46.7 |
| 7 | `him_s2r_s8` | 2.392 | 2.909 | 0.50 | 0.000 | FAIL | 48.9 |
| 8 | `cts_s4` | 2.362 | 2.865 | 1.50 | 0.000 | FAIL | 42.5 |
| 9 | `rma_adapt_s4` | 2.327 | 2.956 | 0.75 | 2.035 | FAIL | 49.4 |
| 10 | `draco_canonical_1500` | 2.295 | 2.941 | 0.75 | 1.993 | FAIL | 61.0 |
| 11 | `dmaster_canonical_1500_gate_pass` | 2.290 | 2.916 | 0.50 | 1.018 | FAIL | 54.1 |
| 12 | `him_s2` | 2.289 | 3.168 | 1.00 | 1.867 | FAIL | 58.4 |
| 13 | `him_s2r_s10` | 2.255 | 2.961 | 0.00 | 0.000 | FAIL | 39.2 |
| 14 | `him_s2_mirror` | 2.248 | 3.146 | 1.50 | 1.769 | FAIL | 57.3 |
| 15 | `sai_5600` | 2.248 | 3.084 | 0.75 | 1.895 | FAIL | 58.8 |
| 16 | `draco_control` | 2.230 | 3.178 | 0.75 | 0.000 | FAIL | 60.5 |
| 17 | `draco_champion` | 2.223 | 2.616 | 0.00 | 1.538 | PASS | 63.9 |
| 18 | `dq38` | 2.213 | 3.179 | 0.00 | 0.000 | FAIL | 62.2 |
| 19 | `him_s1` | 2.195 | 2.974 | 0.00 | 0.000 | FAIL | 49.0 |
| 20 | `cts_s1` | 2.191 | 2.663 | 2.80 | 0.000 | FAIL | 53.0 |
| 21 | `him_s1_mirror` | 2.168 | 3.044 | 0.00 | 0.000 | FAIL | 55.7 |
| 22 | `him_s2r_s5` | 2.161 | 3.002 | 0.00 | 0.000 | FAIL | 55.9 |
| 23 | `baseline_s1` | 2.135 | 2.961 | 0.00 | 0.000 | FAIL | 48.7 |
| 24 | `him_s2r_s6` | 2.133 | 2.841 | 2.70 | 0.000 | FAIL | 47.9 |
| 25 | `dmaster_candidate_2000_uncapped` | 2.126 | 2.913 | 0.00 | 1.017 | FAIL | 63.6 |
| 26 | `dmaster_candidate_2000_gate_pass` | 2.126 | 2.883 | 0.00 | 1.017 | FAIL | 63.3 |
| 27 | `dmaster_candidate_2000_governed_pass` | 2.126 | 2.871 | 0.00 | 1.017 | FAIL | 63.2 |
| 28 | `him_s2r_s11` | 2.124 | 3.045 | 0.00 | 1.860 | FAIL | 56.4 |
| 29 | `him_s3` | 2.124 | 2.892 | 0.00 | 1.823 | FAIL | 60.9 |
| 30 | `r6_1100` | 2.110 | 4.318 | 0.00 | 0.000 | FAIL | 48.5 |
| 31 | `him_s3_mirror` | 2.098 | 2.904 | 0.00 | 1.914 | FAIL | 62.3 |
| 32 | `lim_500` | 2.086 | 3.178 | 2.50 | 1.890 | FAIL | 65.5 |
| 33 | `auxppo_stageA` | 2.044 | 3.164 | 3.40 | 0.769 | FAIL | 63.2 |
| 34 | `distilled_r1` | 2.041 | 3.176 | 3.50 | 1.952 | PASS | 73.5 |
| 35 | `two_m65` | 2.028 | 3.170 | 3.50 | 1.801 | PASS | 70.3 |
| 36 | `two_1k18` | 2.028 | 3.170 | 3.50 | 1.801 | PASS | 71.3 |
| 37 | `two_gs` | 2.028 | 3.170 | 3.50 | 1.801 | PASS | 71.1 |
| 38 | `two_1000` | 2.028 | 3.170 | 3.50 | 1.801 | FAIL | 71.3 |
| 39 | `ft_a1` | 2.027 | 3.169 | 3.50 | 1.800 | FAIL | 72.0 |
| 40 | `lim_1000` | 2.027 | 3.174 | 2.70 | 1.839 | FAIL | 66.0 |
| 41 | `limc_1700` | 2.027 | 3.176 | 3.50 | 1.952 | PASS | 73.2 |
| 42 | `router2_sprint` | 2.027 | 3.176 | 3.50 | 1.952 | PASS | 73.2 |
| 43 | `xterra_1044` | 2.027 | 3.176 | 3.50 | 1.952 | PASS | 72.3 |
| 44 | `router4_sprint` | 2.027 | 3.176 | 3.50 | 1.952 | PASS | 73.9 |
| 45 | `ftc_600` | 2.020 | 3.177 | 3.50 | 1.813 | FAIL | 71.8 |
| 46 | `two_700` | 2.018 | 3.177 | 3.50 | 1.800 | PASS | 70.5 |
| 47 | `twl_700` | 2.017 | 3.177 | 3.50 | 1.824 | FAIL | 68.5 |
| 48 | `ft_700` | 2.017 | 3.177 | 3.50 | 1.800 | FAIL | 71.1 |
| 49 | `pure_700` | 2.017 | 3.178 | 3.50 | 1.881 | FAIL | 67.2 |
| 50 | `lim_700` | 2.017 | 3.177 | 3.50 | 1.824 | FAIL | 71.7 |
| 51 | `ftb_700` | 2.016 | 3.177 | 0.50 | 1.796 | FAIL | 62.1 |
| 52 | `lim_800` | 2.015 | 3.175 | 3.50 | 1.817 | FAIL | 71.8 |
| 53 | `lime_900` | 2.014 | 3.177 | 3.50 | 1.914 | FAIL | 72.6 |
| 54 | `lim_600` | 2.012 | 3.178 | 3.50 | 1.844 | FAIL | 68.6 |
| 55 | `limv_800` | 2.002 | 3.176 | 3.50 | 1.899 | PASS | 72.7 |
| 56 | `lime_800` | 2.002 | 3.176 | 3.50 | 1.899 | FAIL | 72.7 |
| 57 | `lime_1000` | 1.999 | 3.177 | 3.50 | 1.902 | FAIL | 71.9 |
| 58 | `lim_900` | 1.992 | 3.177 | 3.50 | 1.807 | FAIL | 68.2 |
| 59 | `lime_400` | 1.950 | 3.176 | 0.00 | 1.830 | FAIL | 64.0 |
| 60 | `auxppo_champion` | 1.924 | 2.961 | 3.20 | 1.391 | PASS | 62.3 |
| 61 | `aj_q38` | 1.924 | 3.178 | 3.50 | 1.388 | PASS | 62.9 |
| 62 | `aj_x10` | 1.924 | 2.973 | 3.30 | 1.397 | PASS | 61.9 |
| 63 | `aj_w347` | 1.924 | 2.973 | 3.30 | 0.000 | PASS | 60.5 |
| 64 | `aj_s20` | 1.924 | 2.922 | 3.20 | 0.172 | PASS | 60.4 |
| 65 | `auxppo_v2_gate_pass` | 1.924 | 2.922 | 3.20 | 0.000 | PASS | 60.3 |
| 66 | `auxppo_gate_vx34` | 1.924 | 2.606 | 2.70 | 0.000 | PASS | 59.1 |
| 67 | `estimator_s1` | 1.890 | 2.719 | 0.00 | 0.000 | FAIL | 46.4 |
| 68 | `draco_combine` | 1.787 | 2.087 | 0.00 | 0.000 | FAIL | 36.9 |
| 69 | `20261103-182909-him-ppo-a3ba` | 1.628 | 2.618 | 1.25 | 0.000 | FAIL | 43.9 |
| 70 | `rma4_2000` | -0.116 | — | 0.00 | 0.000 | FAIL | 2.0 |

---

## Benchmarks on every envsuite v1.2.2 row

- `cmd_sweep_flat`
- `terrain_sweep_{flat,uneven,stairs}`
- `top_speed_fine`
- `dash_standing`, `dash_standing_payload`
- `turn_at_speed`, `composite_60s`
- stress: `payload_mass`, `payload_com`, `voltage`, `kt`, `kp`, `cmd_delay`, `obs_delay`, `friction`, `push`, `rolling`, `obstacle`, `slope`
- unscored: `stress_stairs`, `stress_drop`

Rank order (lexicographic): gate → robust speed → MRS → degradation → dash 100 m → hardware load → top speed → CoT.

## Notes

- Highest envsuite tops (`r2_1000` 5.17, `r6_1100` 4.32) all FAIL the gate.
- Best gated top speed is ≈3.18 m/s (MRS 3.5) for limc/router/dark-final.
- HIL farm reports for KEXT5 / KXB / pulsar log PASS/FAIL and latency only — no mean/max body speed.

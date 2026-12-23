# Complete Master Benchmark — All 97 Exported Policies + Team References (2026-12-06)

- **Total checkpoints inventoried:** `97` across GPU 1 (`51`) and GPU 2 (`46`) + Sai `BT2_20_R6_CBF_EXACT_WTX` / `BT2_20_R6_CBF_WIN35_WTX` + Stage 1F.
- **Hard Pi 4B / Torch 2.15 submission contract:** `params <= 1,000,000`, `has_conv1d = False`, `inference_mode + reset() = PASS`, `reset_vs_fresh = 0.0`, fast 1-thread CPU latency.

## 1. Tier A — Submission-Compliant Fast Policies (`<=1M`, `inf_mode=PASS`, `0.09–0.27 ms` EPYC / `~2.5–4.5 ms` Pi 4B)

| Policy | Host | Params | EPYC ms | Smoke (`25ms`) | Speed (`h5 / r6 / d100`) | Calf Slams / `Ek` | `OB --realistic` (86) | 65-Scen (`Core-37` / `B1–B9`) |
|---|---|---:|---:|---|---|---|---|---|
| `u11a_fast_gru_kxb/exported_dagger` | GPU1 | 597,328 | 0.18 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 mech>0=3/7 hip>0.15=2/7 stride<0.24=0/7 dwell>100ms=0/7 | 3.98 / 2.56 / 2.05 | 0 / 0.38 J | 61/86 pass, 80/86 safe, 6f, 3SC | eval_dagger_full:N=65 C=36/37(0f/0SC) B=15/28(6f/2SC) vpk=4.48 |
| `u11a_fast_gru_kxb/exported_dagger_stab` | GPU1 | 597,328 | 0.27 | — | — | 0 / 0.05 J | — | — |
| `u11a_fast_gru_kxb/exported_u30` | GPU1 | 597,328 | 0.18 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 mech>0=1/7 hip>0.15=3/7 stride<0.24=0/7 dwell>100ms=0/7 | 2.62 / 1.87 / 1.90 | 1 / 0.61 J | — | — |
| `u12a_fast_gru_kxb/exported_dagger` | GPU1 | 597,328 | 0.18 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 mech>0=1/7 hip>0.15=2/7 stride<0.24=0/7 dwell>100ms=0/7 | 1.99 / 4.62 / 2.20 | 1 / 0.84 J | 52/86 pass, 74/86 safe, 7f, 3SC | — |
| `u12a_fast_gru_kxb/exported_u30` | GPU1 | 597,328 | 0.18 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 mech>0=0/7 hip>0.15=1/7 stride<0.24=0/7 dwell>100ms=0/7 | 1.93 / 2.03 / 1.97 | 0 / 0.0 J | — | — |
| `u12a_fast_gru_kxb/exported_u60` | GPU1 | 597,328 | 0.18 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 mech>0=0/7 hip>0.15=1/7 stride<0.24=0/7 dwell>100ms=0/7 | 1.94 / 2.00 / 1.94 | 0 / 0.0 J | — | — |
| `u13a_fast_mlp_kxb/exported_dagger` | GPU1 | 806,416 | 0.12 | fell=0/7 sc_runs=2/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=7/7 stride<0.24=6/7 dwell>100ms=1/7 | 4.98 / 4.91 / 6.31 | 95 / 6.76 J | 41/86 pass, 60/86 safe, 17f, 5SC | eval_dagger_65:N=65 C=7/37(3f/7SC) B=17/28(3f/1SC) vpk=7.22 |
| `u13a_fast_mlp_kxb/exported_u30` | GPU1 | 806,416 | 0.12 | fell=1/7 sc_runs=2/7 knee<0.12=1/7 mech>0=7/7 hip>0.15=7/7 stride<0.24=7/7 dwell>100ms=5/7 | 4.97 / 4.81 / 5.72 | 85 / 9.35 J | — | — |
| `u13a_fast_mlp_kxb/exported_u60` | GPU1 | 806,416 | 0.12 | fell=0/7 sc_runs=3/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=7/7 stride<0.24=7/7 dwell>100ms=3/7 | 4.98 / 4.76 / 5.50 | 71 / 8.24 J | — | — |
| `u13a_fast_mlp_kxb/exported_u80` | GPU1 | 806,416 | 0.12 | fell=2/7 sc_runs=2/7 knee<0.12=1/7 mech>0=7/7 hip>0.15=7/7 stride<0.24=5/7 dwell>100ms=4/7 | 4.88 / 4.79 / 5.78 | 84 / 9.19 J | — | — |
| `u14a_polish_u13a/exported_u30` | GPU1 | 806,416 | 0.12 | fell=0/7 sc_runs=2/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=7/7 stride<0.24=5/7 dwell>100ms=4/7 | 4.81 / 4.89 / 5.85 | 67 / 8.56 J | — | — |
| `u14a_polish_u13a/exported_u60` | GPU1 | 806,416 | 0.12 | fell=1/7 sc_runs=3/7 knee<0.12=2/7 mech>0=7/7 hip>0.15=7/7 stride<0.24=6/7 dwell>100ms=7/7 | 4.85 / 4.78 / 6.15 | 66 / 7.5 J | — | — |
| `u9a_fast_kxb_hybrid_mlp/exported_dagger` | GPU1 | 458,832 | 0.09 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 dwell>100ms=3/7 | 4.37 / 4.85 / 2.74 | 19 / 8.41 J | 61/86 pass, 73/86 safe, 10f, 3SC | eval_dagger_full:N=65 C=36/37(0f/0SC) B=16/28(3f/1SC) vpk=4.89 |
| `u9a_fast_kxb_hybrid_mlp/exported_dagger_stab` | GPU1 | 458,832 | 0.19 | — | — | 36 / 8.65 J | — | — |
| `u9a_fast_kxb_hybrid_mlp/exported_v2_u25` | GPU1 | 458,832 | 0.09 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 dwell>100ms=2/7 | 4.51 / 2.57 / 2.78 | 17 / 4.22 J | 56/86 pass, 71/86 safe, 9f, 4SC | eval_v2_u25_full:N=65 C=36/37(0f/0SC) B=18/28(3f/2SC) vpk=4.70 |
| `u9a_fast_kxb_hybrid_mlp/exported_v2_u25_stab` | GPU1 | 458,832 | 0.19 | — | — | 25 / 5.63 J | — | — |
| `u9a_fast_kxb_hybrid_mlp/exported_v2_u50` | GPU1 | 458,832 | 0.09 | fell=1/7 sc_runs=0/7 knee<0.12=1/7 dwell>100ms=2/7 | 4.39 / 2.43 / 2.76 | 16 / 5.87 J | — | eval_v2_u50_triage:N=6 C=5/6(0f/0SC) B=0/0(0f/0SC) vpk=4.61 |
| `u9a_fast_kxb_hybrid_mlp/exported_v2_u75` | GPU1 | 458,832 | 0.09 | fell=0/7 sc_runs=0/7 knee<0.12=1/7 dwell>100ms=2/7 | 4.51 / 5.04 / 2.76 | 21 / 7.15 J | — | eval_v2_u75_triage:N=6 C=6/6(0f/0SC) B=0/0(0f/0SC) vpk=4.66 |
| `mujica_opt1_v3_fast/exported_policy` | GPU2 | 837,845 | 0.54 | fell=0/7 sc_runs=3/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=7/7 stride<0.24=7/7 dwell>100ms=6/7 | 6.30 / 6.83 / 7.31 | 455 / 16.91 J | — | eval_triage:N=6 C=5/6(1f/0SC) B=0/0(0f/0SC) vpk=7.96 |
| `mujica_opt1_v3_fast/exported_policy_raw` | GPU2 | 837,845 | 0.18 | — | — | — | — | eval_triage:N=6 C=5/6(1f/0SC) B=0/0(0f/0SC) vpk=7.96 |
| `u11b_fast_gru_u6b/exported_dagger` | GPU2 | 597,328 | 0.17 | fell=2/7 sc_runs=0/7 knee<0.12=0/7 mech>0=6/7 hip>0.15=5/7 stride<0.24=0/7 dwell>100ms=4/7 | 2.30 / 2.70 / 2.59 | 1 / 0.52 J | 41/86 pass, 55/86 safe, 25f, 3SC | — |
| `u11b_fast_gru_u6b/exported_u40` | GPU2 | 597,328 | 0.17 | fell=2/7 sc_runs=0/7 knee<0.12=0/7 mech>0=5/7 hip>0.15=5/7 stride<0.24=0/7 dwell>100ms=4/7 | 2.33 / 2.70 / 2.67 | 2 / 0.83 J | — | — |
| `u12b_fast_gru_u6b/exported_dagger` | GPU2 | 597,328 | 0.17 | fell=4/7 sc_runs=1/7 knee<0.12=1/7 mech>0=7/7 hip>0.15=6/7 stride<0.24=3/7 dwell>100ms=5/7 | 2.45 / 6.95 / 2.76 | 102 / 19.81 J | 30/86 pass, 44/86 safe, 25f, 13SC | — |
| `u12b_fast_gru_u6b/exported_u30` | GPU2 | 597,328 | 0.17 | fell=5/7 sc_runs=1/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=6/7 stride<0.24=1/7 dwell>100ms=5/7 | 2.55 / 5.90 / 2.78 | 28 / 8.58 J | — | — |
| `u12b_fast_gru_u6b/exported_u60` | GPU2 | 597,328 | 0.18 | fell=2/7 sc_runs=3/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=5/7 stride<0.24=4/7 dwell>100ms=4/7 | 2.31 / 2.56 / 6.86 | 224 / 16.61 J | — | — |
| `u12b_fast_gru_u6b/exported_u90` | GPU2 | 597,328 | 0.17 | fell=1/7 sc_runs=3/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=4/7 stride<0.24=3/7 dwell>100ms=3/7 | 2.27 / 2.51 / 6.92 | 191 / 10.56 J | — | — |
| `u13b_fast_mlp_u9b_ppo/exported_u40` | GPU2 | 458,832 | 0.09 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 mech>0=6/7 hip>0.15=2/7 stride<0.24=0/7 dwell>100ms=0/7 | 2.56 / 2.65 / 2.82 | 5 / 4.23 J | — | — |
| `u13b_fast_mlp_u9b_ppo/exported_u80` | GPU2 | 458,832 | 0.09 | fell=2/7 sc_runs=1/7 knee<0.12=0/7 mech>0=6/7 hip>0.15=4/7 stride<0.24=2/7 dwell>100ms=2/7 | 2.59 / 2.68 / 2.83 | 111 / 10.8 J | — | — |
| `u14b_speedup_u13b/exported_u100` | GPU2 | 458,832 | 0.09 | fell=4/7 sc_runs=3/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=5/7 stride<0.24=4/7 dwell>100ms=4/7 | 2.57 / 2.96 / 5.98 | 115 / 12.22 J | — | — |
| `u14b_speedup_u13b/exported_u30` | GPU2 | 458,832 | 0.09 | fell=0/7 sc_runs=0/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=2/7 stride<0.24=0/7 dwell>100ms=0/7 | 2.53 / 2.63 / 2.80 | 5 / 3.8 J | — | — |
| `u14b_speedup_u13b/exported_u60` | GPU2 | 458,832 | 0.09 | fell=2/7 sc_runs=4/7 knee<0.12=0/7 mech>0=7/7 hip>0.15=5/7 stride<0.24=4/7 dwell>100ms=4/7 | 2.54 / 2.65 / 6.22 | 261 / 12.88 J | — | — |
| `u9b_fast_u6b_mlp/exported_dagger` | GPU2 | 458,832 | 0.09 | — | — | 429 / 14.95 J | 40/86 pass, 59/86 safe, 16f, 6SC | eval_dagger_full:N=65 C=25/37(7f/5SC) B=12/28(8f/3SC) vpk=7.82 |
| `u9b_fast_u6b_mlp/exported_u40` | GPU2 | 458,832 | 0.09 | — | — | 0 / 0.17 J | — | eval_u40_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=2.51 |
| `u9b_fast_u6b_mlp/exported_v2_u30` | GPU2 | 458,832 | 0.09 | fell=2/7 sc_runs=5/7 knee<0.12=0/7 dwell>100ms=5/7 | 2.59 / 7.44 / 6.85 | 347 / 12.46 J | — | eval_v2_u30_triage:N=6 C=1/6(3f/1SC) B=0/0(0f/0SC) vpk=7.31 |
| `u9b_fast_u6b_mlp/exported_v2_u60` | GPU2 | 458,832 | 0.09 | fell=2/7 sc_runs=4/7 knee<0.12=0/7 dwell>100ms=5/7 | 2.61 / 6.90 / 7.76 | 290 / 15.93 J | — | eval_v2_u60_triage:N=6 C=2/6(2f/1SC) B=0/0(0f/0SC) vpk=7.04 |
| `u9b_fast_u6b_mlp/exported_v2_u90` | GPU2 | 458,832 | 0.09 | fell=1/7 sc_runs=3/7 knee<0.12=0/7 dwell>100ms=4/7 | 2.60 / 2.71 / 7.64 | 302 / 12.03 J | — | eval_v2_u90_triage:N=6 C=3/6(1f/0SC) B=0/0(0f/0SC) vpk=6.99 |

## 2. Tier B & C — Legacy Heavy `S3OffPipelinePolicy` (`19–32 ms` Pi 4B, `inf_mode=FAIL`) & Team References

| Policy | Host | Notes / Contract | Calf Slams / `Ek` | `OB --realistic` (86) | 65-Scen / Triage |
|---|---|---|---|---|---|
| `BT2_20_R6_CBF_EXACT_WTX` (Sai) | Local | `1,141,754` params (OVER 1M), `inf_mode=FAIL`, `calf kd=0.05`, smoke `1f/3SC/1knee/5str/3dw`, `h5=4.45 / d100=6.23` | `115 / 10.01 J` | — | — |
| `BT2_20_R6_CBF_WIN35_WTX` (Sai) | Local | `1,141,754` params (OVER 1M), `inf_mode=FAIL`, `calf kd=0.05`, `1.22 / 2.05 ms` local | — | — | — |
| `dark_compare/R4C_u280` | GPU1 | Team / Dark reference | — | — | — |
| `dark_compare/backup_KXB_R6_WTX` | GPU1 | Team / Dark reference | — | — | — |
| `dark_compare/omega1_93fb117` | GPU1 | Team / Dark reference | — | — | eval_omega1_93fb117:N=65 C=26/37(1f/1SC) B=20/28(2f/0SC) vpk=6.56 |
| `dark_compare/omega2_f4859af` | GPU1 | Team / Dark reference | — | — | eval_omega2_f4859af:N=65 C=33/37(1f/0SC) B=21/28(0f/0SC) vpk=4.38 |
| `dark_compare/primary_KEXT5_M200_H5_100_WTX` | GPU1 | Team / Dark reference | — | 66/86 pass, 70/86 safe, 13f, 5SC | — |
| `dark_compare/primary_KXB_R6_WTX` | GPU1 | Team / Dark reference | 106 / 8.61 J | 70/86 pass, 77/86 safe, 7f, 3SC | eval_primary_KXB_R6_WTX:N=65 C=36/37(0f/0SC) B=21/28(2f/3SC) vpk=8.01 |
| `round2a_zero_stop_ppo/triage_u240_policy` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `round3a_clamped_ppo/triage_u200_policy` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `round4a_s1g_turbo_ppo/exported_u40` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u40_triage:N=6 C=3/6(1f/1SC) B=0/0(0f/0SC) vpk=8.40 |
| `round4a_s1g_turbo_ppo/exported_u80` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u80_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.18 |
| `round4a_v2_unblocked_ppo/exported_u120` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | 38/86 pass, 53/86 safe, 20f, 5SC | eval_u120_full:N=65 C=30/37(0f/0SC) B=15/28(3f/2SC) vpk=8.69 |
| `round4a_v2_unblocked_ppo/exported_u120_raw` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `round4a_v2_unblocked_ppo/exported_u160` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u160_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.53 |
| `round4a_v2_unblocked_ppo/exported_u200` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u200_triage:N=6 C=3/6(1f/1SC) B=0/0(0f/0SC) vpk=8.06 |
| `round4a_v2_unblocked_ppo/exported_u80` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u80_triage:N=6 C=5/6(0f/0SC) B=0/0(0f/0SC) vpk=8.38 |
| `round5a_nomirror_ppo/exported_u200` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u200_triage:N=6 C=4/6(0f/1SC) B=0/0(0f/0SC) vpk=8.67 |
| `round5a_nomirror_ppo/exported_u240` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u240_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.57 |
| `s3off_pulsar_1g_ft_ppo/exported_policy` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo/exported_policy_raw` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo/exported_u080` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo/exported_u120` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo/live_u120` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_live_u120:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=8.63 |
| `ultimate1_kext5_r4_dagger/exported_u1` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u1_full:N=65 C=32/37(1f/3SC) B=13/28(8f/5SC) vpk=7.96 |
| `ultimate3a_r4a_anti_dwell_sc_ppo/exported_u160` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u160_triage:N=6 C=4/6(0f/1SC) B=0/0(0f/0SC) vpk=8.37 |
| `ultimate3a_r4a_anti_dwell_sc_ppo/exported_u200` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u200_triage:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=8.14 |
| `ultimate4a_r4a_pure_dwell_ppo/exported_u150` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | 38/86 pass, 50/86 safe, 20f, 7SC | eval_u150_full:N=65 C=29/37(0f/2SC) B=14/28(5f/3SC) vpk=8.97 |
| `ultimate4a_r4a_pure_dwell_ppo/exported_u180` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u180_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.59 |
| `ultimate4a_r4a_pure_dwell_ppo/exported_u210` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u210_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.59 |
| `ultimate4a_r4a_pure_dwell_ppo/exported_u240` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u240_triage:N=6 C=5/6(0f/0SC) B=0/0(0f/0SC) vpk=8.58 |
| `ultimate6a_r4a_zero_sc_ppo/exported_u160` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u160_triage:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=8.60 |
| `ultimate6a_r4a_zero_sc_ppo/exported_u200` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | 518 / 14.85 J | 44/86 pass, 55/86 safe, 16f, 5SC | eval_u200_full:N=65 C=27/37(1f/2SC) B=15/28(5f/2SC) vpk=8.85 |
| `ultimate6a_r4a_zero_sc_ppo/exported_u200_noyk` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `ultimate7a_kxb_low_u6_high_dagger/exported_u1` | GPU1 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | 2 / 5.32 J | — | eval_u1_triage:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=5.66 |
| `dark_compare/omega2_f4859af` | GPU2 | Team / Dark reference | — | — | — |
| `round2b_combo/triage_dag_policy` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `round4c_arm1_turbo_ppo/exported_u200` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u200_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.57 |
| `round4c_arm1_turbo_ppo/exported_u240` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u240_triage:N=6 C=5/6(0f/0SC) B=0/0(0f/0SC) vpk=8.64 |
| `round4c_arm1_turbo_ppo/exported_u280` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u280_full:N=65 C=27/37(0f/3SC) B=15/28(5f/2SC) vpk=8.93 |
| `round5b_fast_polish_ppo/exported_u320` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u320_triage:N=6 C=5/6(0f/0SC) B=0/0(0f/0SC) vpk=8.59 |
| `round5b_fast_polish_ppo/exported_u360` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u360_triage:N=6 C=5/6(1f/0SC) B=0/0(0f/0SC) vpk=8.51 |
| `round5b_fast_polish_ppo/exported_u400` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u400_triage:N=6 C=3/6(1f/0SC) B=0/0(0f/0SC) vpk=8.73 |
| `round5b_fast_polish_ppo/exported_u440` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u440_triage:N=6 C=2/6(3f/0SC) B=0/0(0f/0SC) vpk=2.90 |
| `s3off_pulsar_1g_ft_ppo_freer/exported_policy` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo_freer/exported_policy_raw` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo_freer/exported_u080` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo_freer/exported_u120` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo_freer/exported_u160` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | — |
| `s3off_pulsar_1g_ft_ppo_freer/live_u120` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_live_u120:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.33 |
| `ultimate2_r4c_surgical_ppo/exported_u300` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u300_triage:N=6 C=4/6(1f/0SC) B=0/0(0f/0SC) vpk=8.62 |
| `ultimate2_r4c_surgical_ppo/exported_u330` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | 46/86 pass, 55/86 safe, 19f, 5SC | eval_u330_full:N=65 C=28/37(0f/1SC) B=15/28(3f/1SC) vpk=8.59 |
| `ultimate2_r4c_surgical_ppo/exported_u360` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u360_triage:N=6 C=3/6(1f/1SC) B=0/0(0f/0SC) vpk=8.47 |
| `ultimate2_r4c_surgical_ppo/exported_u390` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u390_triage:N=6 C=3/6(1f/0SC) B=0/0(0f/0SC) vpk=8.58 |
| `ultimate3b_u2_anti_dwell_sc_ppo/exported_u360` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u360_triage:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=8.22 |
| `ultimate3b_u2_anti_dwell_sc_ppo/exported_u390` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u390_triage:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=8.20 |
| `ultimate4b_u2_pure_dwell_ppo/exported_u330` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u330_triage:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=8.63 |
| `ultimate4b_u2_pure_dwell_ppo/exported_u360` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | 43/86 pass, 53/86 safe, 15f, 7SC | eval_u360_full:N=65 C=30/37(0f/0SC) B=17/28(3f/1SC) vpk=8.62 |
| `ultimate4b_u2_pure_dwell_ppo/exported_u390` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u390_triage:N=6 C=3/6(2f/0SC) B=0/0(0f/0SC) vpk=8.52 |
| `ultimate4b_u2_pure_dwell_ppo/exported_u420` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u420_triage:N=6 C=3/6(1f/0SC) B=0/0(0f/0SC) vpk=8.58 |
| `ultimate6b_u4b_zero_sc_ppo/exported_u400` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | 515 / 13.08 J | 43/86 pass, 52/86 safe, 14f, 5SC | eval_u400_full:N=65 C=27/37(2f/1SC) B=16/28(3f/2SC) vpk=8.58 |
| `ultimate6b_u4b_zero_sc_ppo/exported_u440` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u440_triage:N=6 C=4/6(0f/0SC) B=0/0(0f/0SC) vpk=8.55 |
| `ultimate7b_u6b_zero_sc_deep_ppo/exported_u450` | GPU2 | Legacy `S3OffPipelinePolicy` (`inf_mode=FAIL`, `19–32 ms` Pi 4B) | — | — | eval_u450_triage:N=6 C=3/6(1f/1SC) B=0/0(0f/0SC) vpk=8.54 |

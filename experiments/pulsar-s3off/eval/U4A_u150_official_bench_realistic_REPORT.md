# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/ultimate4a_r4a_pure_dwell_ppo/exported_u150/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/ultimate4a_r4a_pure_dwell_ppo/exported_u150/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **38 / 86 full gate passed** | **Hard safety:** **50 / 86** | **Falls:** `20` | **Self-contact runs:** `7`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 0/2 | 2/2 | 0 | 0 | 0.187 | 12.6 | 14.4 |
| `B2_pushes` | 1/4 | 1/4 | 3 | 0 | 0.114 | 64.9 | 22.9 |
| `B3_compound` | 1/3 | 1/3 | 1 | 0 | 0.070 | 24.1 | 65.3 |
| `B4_slopes` | 3/5 | 4/5 | 0 | 0 | 0.120 | 22.2 | 33.0 |
| `B5_estop` | 0/1 | 1/1 | 0 | 0 | 0.206 | 11.5 | 11.9 |
| `B6_yaw` | 1/6 | 6/6 | 0 | 0 | 0.144 | 8.7 | 11.8 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.249 | 1.4 | 8.9 |
| `B8_mission` | 0/1 | 1/1 | 0 | 0 | 0.204 | 9.3 | 13.2 |
| `B9_starts` | 2/2 | 2/2 | 0 | 0 | 0.210 | 2.4 | 14.1 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.244 | 2.5 | 11.6 |
| `MC_medium` | 29/60 | 30/60 | 16 | 7 | 0.010 | 65.9 | 67.5 |

## Failed Cases (48)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B1_cmd_delay_20ms` | medium | lane_exit(3.01m) | 5.86 m/s | 0.187 m | 10.9° | 12.3° |
| `B1_cmd_delay_30ms` | medium | lane_exit(3.21m) | 5.15 m/s | 0.194 m | 12.6° | 14.4° |
| `B2_push_RL_hip_250N_medium` | medium | fell(t=8.28s), roll(64.9deg) | 2.30 m/s | 0.114 m | 64.9° | 22.9° |
| `B2_push_RR_hip_250N_medium` | medium | fell(t=8.16s), roll(63.9deg) | 2.33 m/s | 0.131 m | 63.9° | 17.3° |
| `B2_push_brake_RL_250N_medium` | medium | fell(t=13.78s), roll(63.7deg) | 2.31 m/s | 0.153 m | 63.7° | 15.6° |
| `B3_down10_pl10_b4_d25` | harsh | fell(t=14.78s), pitch(65.3deg) | 2.89 m/s | 0.151 m | 10.2° | 65.3° |
| `B3_side8_pl10_obs8_d30` | harsh | knee_low(0.070m), hip_splay(0.239rad) | 2.77 m/s | 0.070 m | 24.1° | 21.1° |
| `B4_slope_down15_side8` | harsh | hip_splay(0.168rad) | 0.58 m/s | 0.183 m | 8.7° | 15.0° |
| `B4_slope_up25` | harsh | pitch(33.0deg) | 0.74 m/s | 0.250 m | 6.3° | 33.0° |
| `B5_stop_mu04` | medium | hip_splay(0.152rad) | 4.90 m/s | 0.206 m | 11.5° | 11.9° |
| `B6_turn5_mu4` | harsh | yaw_ratio(0.17) | 2.35 m/s | 0.250 m | 1.5° | 11.8° |
| `B6_turn5_mu8` | medium | yaw_ratio(0.10) | 2.32 m/s | 0.250 m | 1.5° | 10.4° |
| `B6_spin_mu8` | medium | yaw_ratio(0.19) | 0.07 m/s | 0.144 m | 8.0° | 1.9° |
| `B6_turn5_mu12` | medium | yaw_ratio(0.15) | 2.29 m/s | 0.250 m | 1.2° | 9.7° |
| `B6_spin_mu12` | medium | yaw_ratio(0.17) | 0.07 m/s | 0.185 m | 8.7° | 3.1° |
| `B7_roll_rough_2ms` | medium | wheel_bounce(0.18) | 1.47 m/s | 0.249 m | 1.4° | 8.9° |
| `B8_long_mission_90s` | medium | hip_splay(0.585rad), creep(8.027m) | 5.09 m/s | 0.204 m | 9.3° | 13.2° |
| `MC_medium_dash_010` | medium | fell(t=8.81s), roll(53.3deg), pitch(49.3deg) | 4.25 m/s | 0.197 m | 53.3° | 49.3° |
| `MC_medium_dash_028` | medium | fell(t=6.41s), roll(43.6deg), pitch(56.2deg) | 4.54 m/s | 0.127 m | 43.6° | 56.2° |
| `MC_medium_mixed_035` | medium | pitch(33.5deg) | 5.32 m/s | 0.189 m | 16.2° | 33.5° |
| `MC_medium_mixed_043` | medium | knee_low(0.045m) | 2.24 m/s | 0.045 m | 34.8° | 19.3° |
| `MC_medium_mixed_051` | medium | self_contact(2) | 3.49 m/s | 0.107 m | 33.7° | 21.6° |
| `MC_medium_mixed_053` | medium | fell(t=5.99s), roll(63.0deg) | 2.05 m/s | 0.120 m | 63.0° | 24.0° |
| `MC_medium_mixed_065` | medium | pitch(48.3deg), hip_splay(0.165rad) | 4.90 m/s | 0.111 m | 22.3° | 48.3° |
| `MC_medium_mixed_077` | medium | self_contact(1), knee_low(0.018m), roll(47.8deg), pitch(54.2deg) | 5.18 m/s | 0.018 m | 47.8° | 54.2° |
| `MC_medium_dash_092` | medium | fell(t=6.92s), roll(64.9deg) | 2.41 m/s | 0.152 m | 64.9° | 24.3° |
| `MC_medium_mixed_135` | medium | knee_low(0.069m), pitch(32.4deg) | 5.53 m/s | 0.069 m | 14.2° | 32.4° |
| `MC_medium_mixed_155` | medium | fell(t=5.56s), pitch(65.3deg) | 4.03 m/s | 0.192 m | 12.8° | 65.3° |
| `MC_medium_mixed_165` | medium | fell(t=7.74s), roll(59.8deg), pitch(35.3deg) | 2.97 m/s | 0.150 m | 59.8° | 35.3° |
| `MC_medium_mixed_167` | medium | fell(t=8.79s), roll(64.8deg), hip_splay(0.162rad) | 2.08 m/s | 0.125 m | 64.8° | 20.3° |
| `MC_medium_mixed_177` | medium | fell(t=6.93s), roll(65.9deg) | 2.14 m/s | 0.129 m | 65.9° | 26.1° |
| `MC_medium_dash_200` | medium | fell(t=5.34s), roll(42.7deg), pitch(58.1deg) | 3.93 m/s | 0.178 m | 42.7° | 58.1° |
| `MC_medium_dash_206` | medium | fell(t=4.96s), pitch(67.5deg) | 3.38 m/s | 0.167 m | 20.6° | 67.5° |
| `MC_medium_dash_218` | medium | roll(37.9deg) | 4.05 m/s | 0.149 m | 37.9° | 28.8° |
| `MC_medium_dash_224` | medium | fell(t=9.82s), roll(60.5deg), pitch(37.0deg) | 2.86 m/s | 0.127 m | 60.5° | 37.0° |
| `MC_medium_mixed_237` | medium | knee_low(0.064m) | 4.66 m/s | 0.064 m | 16.2° | 25.0° |
| `MC_medium_dash_238` | medium | self_contact(1) | 6.29 m/s | 0.132 m | 26.1° | 24.8° |
| `MC_medium_dash_246` | medium | hip_splay(0.177rad) | 3.77 m/s | 0.165 m | 24.4° | 29.6° |
| `MC_medium_dash_258` | medium | fell(t=6.45s), self_contact(2), roll(62.2deg) | 3.13 m/s | 0.121 m | 62.2° | 27.9° |
| `MC_medium_mixed_259` | medium | knee_low(0.073m) | 2.51 m/s | 0.073 m | 9.7° | 24.6° |
| `MC_medium_mixed_267` | medium | fell(t=5.18s), self_contact(1), knee_low(0.031m), roll(57.0deg), pitch(37.0deg), hip_splay(0.164rad) | 1.61 m/s | 0.031 m | 57.0° | 37.0° |
| `MC_medium_mixed_269` | medium | fell(t=9.98s), self_contact(24), roll(63.5deg), hip_splay(0.156rad) | 2.13 m/s | 0.111 m | 63.5° | 18.9° |
| `MC_medium_dash_310` | medium | self_contact(5), knee_low(0.010m), roll(51.8deg), hip_splay(0.156rad) | 3.21 m/s | 0.010 m | 51.8° | 27.7° |
| `MC_medium_mixed_323` | medium | roll(38.3deg), pitch(61.6deg) | 4.51 m/s | 0.136 m | 38.3° | 61.6° |
| `MC_medium_dash_328` | medium | roll(35.3deg), hip_splay(0.170rad) | 2.57 m/s | 0.171 m | 35.3° | 25.9° |
| `MC_medium_dash_336` | medium | fell(t=8.3s), roll(59.6deg), pitch(33.1deg) | 4.63 m/s | 0.135 m | 59.6° | 33.1° |
| `MC_medium_mixed_363` | medium | fell(t=12.84s), roll(61.9deg) | 1.80 m/s | 0.144 m | 61.9° | 25.7° |
| `MC_medium_mixed_367` | medium | roll(44.2deg) | 2.75 m/s | 0.100 m | 44.2° | 27.0° |

# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/ultimate4b_u2_pure_dwell_ppo/exported_u360/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/ultimate4b_u2_pure_dwell_ppo/exported_u360/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **43 / 86 full gate passed** | **Hard safety:** **53 / 86** | **Falls:** `15` | **Self-contact runs:** `7`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 2/2 | 2/2 | 0 | 0 | 0.143 | 13.3 | 13.4 |
| `B2_pushes` | 3/4 | 3/4 | 1 | 0 | 0.104 | 65.9 | 19.7 |
| `B3_compound` | 1/3 | 1/3 | 2 | 0 | 0.115 | 66.7 | 53.8 |
| `B4_slopes` | 4/5 | 4/5 | 0 | 0 | 0.119 | 24.0 | 33.3 |
| `B5_estop` | 1/1 | 1/1 | 0 | 0 | 0.185 | 17.7 | 12.2 |
| `B6_yaw` | 1/6 | 6/6 | 0 | 0 | 0.176 | 3.7 | 12.2 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.149 | 5.0 | 8.5 |
| `B8_mission` | 0/1 | 1/1 | 0 | 0 | 0.183 | 14.9 | 12.4 |
| `B9_starts` | 2/2 | 2/2 | 0 | 0 | 0.185 | 15.9 | 11.8 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.234 | 2.2 | 11.8 |
| `MC_medium` | 28/60 | 31/60 | 12 | 7 | 0.012 | 67.0 | 63.0 |

## Failed Cases (43)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B2_push_RL_hip_250N_medium` | medium | fell(t=8.3s), roll(65.9deg) | 2.29 m/s | 0.104 m | 65.9° | 19.7° |
| `B3_down10_pl10_b4_d25` | harsh | fell(t=5.56s), roll(45.0deg), pitch(53.8deg), hip_splay(0.170rad) | 2.93 m/s | 0.201 m | 45.0° | 53.8° |
| `B3_side8_pl10_obs8_d30` | harsh | fell(t=4.64s), roll(66.7deg), hip_splay(0.160rad) | 2.37 m/s | 0.115 m | 66.7° | 14.2° |
| `B4_slope_up25` | harsh | pitch(33.3deg) | 0.70 m/s | 0.250 m | 6.7° | 33.3° |
| `B6_turn5_mu4` | harsh | yaw_ratio(0.15) | 2.32 m/s | 0.247 m | 0.8° | 12.2° |
| `B6_turn5_mu8` | medium | yaw_ratio(0.06) | 2.29 m/s | 0.247 m | 1.2° | 10.8° |
| `B6_spin_mu8` | medium | yaw_ratio(0.18) | 0.09 m/s | 0.221 m | 2.1° | 2.6° |
| `B6_turn5_mu12` | medium | yaw_ratio(0.10) | 2.26 m/s | 0.247 m | 1.4° | 10.3° |
| `B6_spin_mu12` | medium | yaw_ratio(0.10) | 0.06 m/s | 0.227 m | 3.7° | 2.3° |
| `B7_roll_rough_2ms` | medium | hip_splay(0.213rad), wheel_bounce(0.18) | 1.95 m/s | 0.149 m | 5.0° | 8.5° |
| `B8_long_mission_90s` | medium | hip_splay(0.403rad), creep(9.923m) | 4.93 m/s | 0.183 m | 14.9° | 12.4° |
| `MC_medium_dash_028` | medium | pitch(30.5deg) | 4.68 m/s | 0.146 m | 27.1° | 30.5° |
| `MC_medium_mixed_035` | medium | pitch(30.6deg) | 5.09 m/s | 0.187 m | 15.8° | 30.6° |
| `MC_medium_mixed_043` | medium | self_contact(2), knee_low(0.027m), roll(44.3deg) | 3.19 m/s | 0.027 m | 44.3° | 19.2° |
| `MC_medium_mixed_051` | medium | self_contact(2), knee_low(0.051m), roll(42.8deg) | 3.39 m/s | 0.051 m | 42.8° | 18.2° |
| `MC_medium_mixed_053` | medium | fell(t=5.89s), roll(65.3deg) | 2.01 m/s | 0.118 m | 65.3° | 20.3° |
| `MC_medium_mixed_065` | medium | roll(42.8deg), pitch(35.9deg), hip_splay(0.162rad) | 4.93 m/s | 0.097 m | 42.8° | 35.9° |
| `MC_medium_mixed_077` | medium | self_contact(1), knee_low(0.012m), roll(42.1deg), pitch(37.7deg) | 5.08 m/s | 0.012 m | 42.1° | 37.7° |
| `MC_medium_dash_088` | medium | pitch(32.1deg) | 3.52 m/s | 0.137 m | 13.5° | 32.1° |
| `MC_medium_dash_092` | medium | fell(t=7.04s), roll(56.5deg), pitch(38.4deg) | 2.40 m/s | 0.144 m | 56.5° | 38.4° |
| `MC_medium_mixed_135` | medium | knee_low(0.060m), pitch(37.0deg) | 5.49 m/s | 0.060 m | 16.8° | 37.0° |
| `MC_medium_mixed_155` | medium | fell(t=5.12s), pitch(63.0deg) | 3.65 m/s | 0.176 m | 28.3° | 63.0° |
| `MC_medium_mixed_167` | medium | fell(t=10.19s), roll(67.0deg), hip_splay(0.179rad) | 1.99 m/s | 0.202 m | 67.0° | 19.5° |
| `MC_medium_mixed_177` | medium | fell(t=6.4s), roll(64.6deg), pitch(33.9deg) | 2.13 m/s | 0.167 m | 64.6° | 33.9° |
| `MC_medium_dash_196` | medium | self_contact(1) | 4.82 m/s | 0.159 m | 16.2° | 15.3° |
| `MC_medium_mixed_199` | medium | knee_low(0.033m), roll(40.4deg) | 2.08 m/s | 0.033 m | 40.4° | 20.5° |
| `MC_medium_dash_200` | medium | fell(t=5.42s), roll(49.6deg), pitch(57.6deg) | 3.89 m/s | 0.203 m | 49.6° | 57.6° |
| `MC_medium_dash_218` | medium | roll(43.6deg) | 4.01 m/s | 0.155 m | 43.6° | 28.0° |
| `MC_medium_dash_224` | medium | hip_splay(0.172rad) | 3.88 m/s | 0.170 m | 14.6° | 20.5° |
| `MC_medium_mixed_237` | medium | fell(t=8.0s), knee_low(0.052m), roll(62.9deg), pitch(30.3deg) | 0.98 m/s | 0.052 m | 62.9° | 30.3° |
| `MC_medium_dash_238` | medium | roll(52.2deg), pitch(32.2deg) | 6.18 m/s | 0.134 m | 52.2° | 32.2° |
| `MC_medium_dash_246` | medium | knee_low(0.058m), roll(50.9deg), pitch(40.7deg), hip_splay(0.168rad) | 2.49 m/s | 0.058 m | 50.9° | 40.7° |
| `MC_medium_dash_258` | medium | fell(t=6.44s), self_contact(2), roll(65.4deg) | 3.47 m/s | 0.097 m | 65.4° | 28.1° |
| `MC_medium_mixed_259` | medium | knee_low(0.064m) | 2.51 m/s | 0.064 m | 9.3° | 24.9° |
| `MC_medium_mixed_267` | medium | knee_low(0.035m), hip_splay(0.167rad) | 1.48 m/s | 0.035 m | 12.9° | 18.5° |
| `MC_medium_dash_270` | medium | hip_splay(0.158rad) | 1.72 m/s | 0.166 m | 10.8° | 9.0° |
| `MC_medium_mixed_273` | medium | hip_splay(0.154rad) | 1.80 m/s | 0.189 m | 13.3° | 9.4° |
| `MC_medium_dash_310` | medium | fell(t=5.89s), roll(61.1deg), pitch(32.4deg) | 3.45 m/s | 0.130 m | 61.1° | 32.4° |
| `MC_medium_mixed_323` | medium | fell(t=6.15s), self_contact(2), knee_low(0.071m), roll(66.5deg) | 4.07 m/s | 0.071 m | 66.5° | 22.5° |
| `MC_medium_dash_328` | medium | self_contact(1), knee_low(0.077m), roll(53.1deg) | 2.47 m/s | 0.077 m | 53.1° | 28.5° |
| `MC_medium_dash_336` | medium | fell(t=8.1s), roll(63.1deg) | 4.38 m/s | 0.168 m | 63.1° | 20.3° |
| `MC_medium_mixed_363` | medium | fell(t=14.46s), roll(63.7deg) | 1.77 m/s | 0.139 m | 63.7° | 26.2° |
| `MC_medium_mixed_367` | medium | roll(42.3deg) | 2.52 m/s | 0.172 m | 42.3° | 27.3° |

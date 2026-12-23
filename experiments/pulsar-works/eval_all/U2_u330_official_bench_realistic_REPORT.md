# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/ultimate2_r4c_surgical_ppo/exported_u330/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/ultimate2_r4c_surgical_ppo/exported_u330/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **46 / 86 full gate passed** | **Hard safety:** **55 / 86** | **Falls:** `19` | **Self-contact runs:** `5`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 1/2 | 2/2 | 0 | 0 | 0.176 | 13.5 | 12.6 |
| `B2_pushes` | 2/4 | 3/4 | 1 | 0 | 0.081 | 64.8 | 16.5 |
| `B3_compound` | 1/3 | 1/3 | 2 | 0 | 0.107 | 66.4 | 58.9 |
| `B4_slopes` | 3/5 | 3/5 | 0 | 0 | 0.067 | 24.0 | 36.1 |
| `B5_estop` | 1/1 | 1/1 | 0 | 0 | 0.188 | 9.7 | 12.0 |
| `B6_yaw` | 1/6 | 6/6 | 0 | 0 | 0.163 | 3.7 | 12.2 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.155 | 5.0 | 8.8 |
| `B8_mission` | 0/1 | 1/1 | 0 | 0 | 0.183 | 16.2 | 12.1 |
| `B9_starts` | 2/2 | 2/2 | 0 | 0 | 0.186 | 15.7 | 11.9 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.242 | 1.9 | 11.9 |
| `MC_medium` | 34/60 | 34/60 | 16 | 5 | 0.008 | 67.8 | 66.2 |

## Failed Cases (40)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B1_cmd_delay_20ms` | medium | lane_exit(2.02m) | 6.83 m/s | 0.176 m | 11.6° | 11.2° |
| `B2_push_RL_hip_250N_medium` | medium | fell(t=8.34s), roll(64.8deg) | 2.28 m/s | 0.081 m | 64.8° | 16.5° |
| `B2_push_brake_RL_250N_medium` | medium | hip_splay(0.157rad) | 2.30 m/s | 0.165 m | 8.8° | 10.5° |
| `B3_down10_pl10_b4_d25` | harsh | fell(t=9.52s), pitch(58.9deg) | 4.64 m/s | 0.124 m | 34.9° | 58.9° |
| `B3_side8_pl10_obs8_d30` | harsh | fell(t=4.98s), roll(66.4deg), hip_splay(0.158rad) | 2.49 m/s | 0.107 m | 66.4° | 18.6° |
| `B4_slope_side8` | medium | knee_low(0.067m) | 6.43 m/s | 0.067 m | 24.0° | 28.8° |
| `B4_slope_up25` | harsh | pitch(36.1deg) | 0.35 m/s | 0.244 m | 14.2° | 36.1° |
| `B6_turn5_mu4` | harsh | yaw_ratio(0.15) | 2.32 m/s | 0.247 m | 1.1° | 12.2° |
| `B6_turn5_mu8` | medium | yaw_ratio(0.04) | 2.29 m/s | 0.247 m | 0.9° | 10.8° |
| `B6_spin_mu8` | medium | yaw_ratio(0.14) | 0.06 m/s | 0.224 m | 3.5° | 2.2° |
| `B6_turn5_mu12` | medium | yaw_ratio(0.08) | 2.27 m/s | 0.247 m | 0.8° | 10.5° |
| `B6_spin_mu12` | medium | yaw_ratio(0.07) | 0.04 m/s | 0.220 m | 3.7° | 2.2° |
| `B7_roll_rough_2ms` | medium | hip_splay(0.187rad), wheel_bounce(0.18) | 1.92 m/s | 0.155 m | 5.0° | 8.8° |
| `B8_long_mission_90s` | medium | hip_splay(0.286rad), creep(9.890m) | 5.95 m/s | 0.183 m | 16.2° | 12.1° |
| `MC_medium_dash_010` | medium | fell(t=9.86s), pitch(66.2deg) | 2.87 m/s | 0.101 m | 32.9° | 66.2° |
| `MC_medium_mixed_035` | medium | pitch(31.6deg) | 4.90 m/s | 0.181 m | 18.8° | 31.6° |
| `MC_medium_mixed_043` | medium | knee_low(0.028m), hip_splay(0.160rad) | 2.09 m/s | 0.028 m | 32.3° | 18.3° |
| `MC_medium_mixed_053` | medium | fell(t=5.7s), roll(64.0deg) | 2.05 m/s | 0.147 m | 64.0° | 27.1° |
| `MC_medium_mixed_065` | medium | knee_low(0.068m), roll(41.9deg), pitch(31.3deg) | 5.03 m/s | 0.068 m | 41.9° | 31.3° |
| `MC_medium_mixed_077` | medium | fell(t=13.9s), self_contact(1), knee_low(0.008m), roll(55.6deg), pitch(43.4deg) | 5.12 m/s | 0.008 m | 55.6° | 43.4° |
| `MC_medium_dash_092` | medium | fell(t=7.14s), roll(61.4deg), pitch(35.4deg) | 2.40 m/s | 0.188 m | 61.4° | 35.4° |
| `MC_medium_mixed_135` | medium | pitch(36.4deg) | 5.52 m/s | 0.085 m | 15.7° | 36.4° |
| `MC_medium_mixed_155` | medium | fell(t=5.02s), pitch(66.2deg) | 3.44 m/s | 0.128 m | 32.7° | 66.2° |
| `MC_medium_mixed_167` | medium | fell(t=8.61s), roll(67.8deg), hip_splay(0.173rad) | 1.89 m/s | 0.126 m | 67.8° | 18.4° |
| `MC_medium_mixed_177` | medium | fell(t=6.42s), roll(60.3deg), pitch(30.3deg) | 2.13 m/s | 0.163 m | 60.3° | 30.3° |
| `MC_medium_mixed_199` | medium | knee_low(0.033m), roll(43.3deg) | 2.08 m/s | 0.033 m | 43.3° | 20.6° |
| `MC_medium_dash_200` | medium | fell(t=6.27s), roll(45.5deg), pitch(55.8deg) | 4.20 m/s | 0.183 m | 45.5° | 55.8° |
| `MC_medium_dash_218` | medium | knee_low(0.069m), roll(39.0deg) | 4.03 m/s | 0.069 m | 39.0° | 27.8° |
| `MC_medium_mixed_237` | medium | knee_low(0.034m) | 4.65 m/s | 0.034 m | 15.5° | 23.9° |
| `MC_medium_dash_246` | medium | pitch(30.9deg) | 4.22 m/s | 0.119 m | 24.4° | 30.9° |
| `MC_medium_dash_258` | medium | fell(t=6.45s), self_contact(3), knee_low(0.071m), roll(64.8deg), pitch(34.6deg) | 4.13 m/s | 0.071 m | 64.8° | 34.6° |
| `MC_medium_mixed_259` | medium | knee_low(0.075m) | 2.52 m/s | 0.075 m | 10.4° | 24.7° |
| `MC_medium_mixed_267` | medium | fell(t=6.64s), roll(57.7deg), pitch(39.2deg), hip_splay(0.157rad) | 1.53 m/s | 0.094 m | 57.7° | 39.2° |
| `MC_medium_mixed_269` | medium | fell(t=9.77s), self_contact(7), roll(67.7deg) | 2.10 m/s | 0.096 m | 67.7° | 15.2° |
| `MC_medium_dash_310` | medium | fell(t=6.73s), self_contact(3), roll(66.6deg) | 3.33 m/s | 0.111 m | 66.6° | 20.3° |
| `MC_medium_mixed_323` | medium | fell(t=6.07s), self_contact(6), knee_low(0.047m), roll(67.3deg) | 4.11 m/s | 0.047 m | 67.3° | 19.7° |
| `MC_medium_dash_328` | medium | fell(t=6.56s), roll(62.1deg), pitch(31.6deg) | 2.59 m/s | 0.152 m | 62.1° | 31.6° |
| `MC_medium_dash_336` | medium | fell(t=8.52s), roll(60.8deg) | 2.55 m/s | 0.142 m | 60.8° | 28.5° |
| `MC_medium_mixed_367` | medium | knee_low(0.019m), roll(50.0deg) | 2.79 m/s | 0.019 m | 50.0° | 23.6° |
| `MC_medium_dash_392` | medium | fell(t=9.09s), pitch(62.4deg) | 3.99 m/s | 0.168 m | 30.8° | 62.4° |

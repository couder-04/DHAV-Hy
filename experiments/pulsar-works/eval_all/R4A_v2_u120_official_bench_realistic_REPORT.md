# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/round4a_v2_unblocked_ppo/exported_u120/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/round4a_v2_unblocked_ppo/exported_u120/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **38 / 86 full gate passed** | **Hard safety:** **53 / 86** | **Falls:** `20` | **Self-contact runs:** `5`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 1/2 | 2/2 | 0 | 0 | 0.199 | 12.0 | 14.4 |
| `B2_pushes` | 1/4 | 2/4 | 2 | 0 | 0.113 | 63.6 | 22.1 |
| `B3_compound` | 1/3 | 1/3 | 1 | 0 | 0.068 | 19.9 | 64.6 |
| `B4_slopes` | 1/5 | 3/5 | 1 | 0 | 0.125 | 27.7 | 61.1 |
| `B5_estop` | 0/1 | 1/1 | 0 | 0 | 0.209 | 8.7 | 12.7 |
| `B6_yaw` | 1/6 | 6/6 | 0 | 0 | 0.151 | 6.4 | 11.3 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.250 | 1.3 | 9.3 |
| `B8_mission` | 0/1 | 1/1 | 0 | 0 | 0.195 | 13.5 | 13.4 |
| `B9_starts` | 2/2 | 2/2 | 0 | 0 | 0.214 | 2.8 | 14.0 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.244 | 2.1 | 11.7 |
| `MC_medium` | 30/60 | 33/60 | 16 | 5 | 0.004 | 68.8 | 65.2 |

## Failed Cases (48)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B1_cmd_delay_20ms` | medium | lane_exit(4.41m) | 7.03 m/s | 0.201 m | 12.0° | 12.4° |
| `B2_push_RL_hip_250N_medium` | medium | fell(t=8.16s), roll(63.1deg) | 2.27 m/s | 0.134 m | 63.1° | 18.7° |
| `B2_push_RR_hip_250N_medium` | medium | fell(t=8.3s), roll(63.6deg) | 2.29 m/s | 0.113 m | 63.6° | 22.1° |
| `B2_push_brake_RL_250N_medium` | medium | hip_splay(0.171rad) | 2.27 m/s | 0.180 m | 8.1° | 10.2° |
| `B3_down10_pl10_b4_d25` | harsh | fell(t=2.58s), pitch(64.6deg), hip_splay(0.178rad) | 0.48 m/s | 0.180 m | 13.7° | 64.6° |
| `B3_side8_pl10_obs8_d30` | harsh | knee_low(0.068m), hip_splay(0.225rad) | 2.70 m/s | 0.068 m | 19.9° | 20.4° |
| `B4_slope_down10` | medium | fell(t=14.7s), pitch(61.1deg) | 6.59 m/s | 0.125 m | 27.7° | 61.1° |
| `B4_slope_side8` | medium | hip_splay(0.155rad) | 6.43 m/s | 0.164 m | 21.3° | 24.5° |
| `B4_slope_down15_side8` | harsh | hip_splay(0.152rad) | 0.58 m/s | 0.199 m | 8.6° | 15.0° |
| `B4_slope_up25` | harsh | pitch(31.9deg) | 0.72 m/s | 0.257 m | 5.5° | 31.9° |
| `B5_stop_mu04` | medium | hip_splay(0.158rad) | 4.95 m/s | 0.209 m | 8.7° | 12.7° |
| `B6_turn5_mu4` | harsh | yaw_ratio(0.15) | 2.31 m/s | 0.250 m | 1.1° | 11.3° |
| `B6_turn5_mu8` | medium | yaw_ratio(0.10) | 2.28 m/s | 0.250 m | 0.9° | 10.1° |
| `B6_spin_mu8` | medium | yaw_ratio(0.15) | 0.08 m/s | 0.180 m | 6.4° | 2.1° |
| `B6_turn5_mu12` | medium | yaw_ratio(0.11) | 2.27 m/s | 0.250 m | 1.1° | 10.0° |
| `B6_spin_mu12` | medium | yaw_ratio(0.15) | 0.24 m/s | 0.209 m | 4.9° | 2.9° |
| `B7_roll_rough_2ms` | medium | wheel_bounce(0.18) | 1.47 m/s | 0.250 m | 1.3° | 9.3° |
| `B8_long_mission_90s` | medium | hip_splay(0.338rad), creep(10.964m) | 4.97 m/s | 0.195 m | 13.5° | 13.4° |
| `MC_medium_dash_010` | medium | fell(t=9.51s), pitch(65.2deg) | 4.14 m/s | 0.160 m | 28.9° | 65.2° |
| `MC_medium_dash_028` | medium | fell(t=13.48s), roll(53.7deg), pitch(47.3deg) | 6.43 m/s | 0.098 m | 53.7° | 47.3° |
| `MC_medium_mixed_033` | medium | hip_splay(0.155rad) | 2.36 m/s | 0.220 m | 6.0° | 20.1° |
| `MC_medium_mixed_035` | medium | pitch(33.5deg) | 5.56 m/s | 0.177 m | 10.2° | 33.5° |
| `MC_medium_mixed_043` | medium | knee_low(0.070m) | 2.42 m/s | 0.070 m | 22.7° | 11.7° |
| `MC_medium_mixed_051` | medium | knee_low(0.004m), roll(42.5deg) | 3.81 m/s | 0.004 m | 42.5° | 28.5° |
| `MC_medium_mixed_053` | medium | fell(t=6.02s), roll(64.2deg) | 2.04 m/s | 0.126 m | 64.2° | 27.8° |
| `MC_medium_mixed_065` | medium | fell(t=5.88s), pitch(59.5deg), hip_splay(0.184rad) | 3.40 m/s | 0.167 m | 34.6° | 59.5° |
| `MC_medium_mixed_077` | medium | fell(t=13.16s), knee_low(0.042m), roll(55.3deg), pitch(45.1deg) | 5.04 m/s | 0.042 m | 55.3° | 45.1° |
| `MC_medium_dash_092` | medium | fell(t=8.54s), knee_low(0.015m), roll(58.7deg), pitch(35.5deg) | 2.39 m/s | 0.015 m | 58.7° | 35.5° |
| `MC_medium_mixed_135` | medium | knee_low(0.074m), pitch(30.6deg) | 5.56 m/s | 0.074 m | 12.9° | 30.6° |
| `MC_medium_mixed_155` | medium | self_contact(2), knee_low(0.008m), roll(58.3deg), pitch(52.1deg) | 3.84 m/s | 0.008 m | 58.3° | 52.1° |
| `MC_medium_mixed_167` | medium | fell(t=8.81s), roll(68.8deg), hip_splay(0.190rad) | 2.19 m/s | 0.116 m | 68.8° | 19.1° |
| `MC_medium_mixed_177` | medium | fell(t=6.54s), roll(61.4deg), pitch(32.5deg) | 2.11 m/s | 0.189 m | 61.4° | 32.5° |
| `MC_medium_dash_196` | medium | hip_splay(0.165rad) | 4.68 m/s | 0.172 m | 15.3° | 12.9° |
| `MC_medium_dash_200` | medium | hip_splay(0.175rad) | 4.50 m/s | 0.124 m | 30.1° | 28.7° |
| `MC_medium_dash_206` | medium | fell(t=13.28s), knee_low(0.077m), roll(56.3deg), pitch(46.4deg) | 3.51 m/s | 0.077 m | 56.3° | 46.4° |
| `MC_medium_dash_218` | medium | roll(47.5deg), hip_splay(0.175rad) | 3.09 m/s | 0.146 m | 47.5° | 28.1° |
| `MC_medium_mixed_237` | medium | knee_low(0.078m) | 4.70 m/s | 0.078 m | 14.4° | 28.1° |
| `MC_medium_dash_238` | medium | fell(t=14.31s), roll(57.0deg), pitch(38.6deg) | 6.31 m/s | 0.139 m | 57.0° | 38.6° |
| `MC_medium_dash_246` | medium | pitch(30.2deg) | 2.45 m/s | 0.221 m | 21.9° | 30.2° |
| `MC_medium_dash_258` | medium | fell(t=6.26s), self_contact(5), roll(63.3deg) | 4.17 m/s | 0.092 m | 63.3° | 26.5° |
| `MC_medium_mixed_259` | medium | knee_low(0.066m) | 2.50 m/s | 0.066 m | 9.5° | 24.6° |
| `MC_medium_mixed_267` | medium | fell(t=5.12s), self_contact(3), knee_low(0.040m), roll(51.3deg), pitch(46.0deg), hip_splay(0.162rad) | 1.58 m/s | 0.040 m | 51.3° | 46.0° |
| `MC_medium_mixed_269` | medium | fell(t=10.32s), self_contact(32), roll(65.0deg), hip_splay(0.164rad) | 2.16 m/s | 0.105 m | 65.0° | 19.7° |
| `MC_medium_dash_310` | medium | fell(t=14.59s), self_contact(2), knee_low(0.052m), roll(57.9deg), pitch(35.5deg) | 4.38 m/s | 0.052 m | 57.9° | 35.5° |
| `MC_medium_dash_328` | medium | roll(40.4deg), pitch(32.4deg) | 2.58 m/s | 0.192 m | 40.4° | 32.4° |
| `MC_medium_dash_336` | medium | fell(t=8.08s), roll(65.7deg) | 4.59 m/s | 0.158 m | 65.7° | 16.2° |
| `MC_medium_mixed_363` | medium | fell(t=13.88s), roll(61.5deg) | 1.76 m/s | 0.154 m | 61.5° | 29.1° |
| `MC_medium_mixed_367` | medium | roll(35.1deg) | 2.63 m/s | 0.193 m | 35.1° | 22.5° |

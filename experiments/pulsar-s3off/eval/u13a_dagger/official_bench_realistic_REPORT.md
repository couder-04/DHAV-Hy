# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/u13a_fast_mlp_kxb/exported_dagger/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/u13a_fast_mlp_kxb/exported_dagger/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **41 / 86 full gate passed** | **Hard safety:** **60 / 86** | **Falls:** `17` | **Self-contact runs:** `5`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 2/2 | 2/2 | 0 | 0 | 0.201 | 4.8 | 5.9 |
| `B2_pushes` | 1/4 | 1/4 | 3 | 2 | 0.157 | 66.1 | 20.6 |
| `B3_compound` | 0/3 | 2/3 | 1 | 0 | 0.082 | 61.9 | 27.4 |
| `B4_slopes` | 4/5 | 4/5 | 1 | 1 | 0.159 | 48.9 | 54.6 |
| `B5_estop` | 1/1 | 1/1 | 0 | 0 | 0.206 | 2.0 | 5.1 |
| `B6_yaw` | 3/6 | 6/6 | 0 | 0 | 0.207 | 6.1 | 5.0 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.207 | 4.8 | 4.7 |
| `B8_mission` | 0/1 | 0/1 | 1 | 0 | 0.201 | 36.6 | 58.2 |
| `B9_starts` | 1/2 | 1/2 | 1 | 0 | 0.177 | 10.1 | 65.3 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.112 | 11.0 | 10.1 |
| `MC_medium` | 28/60 | 41/60 | 10 | 2 | 0.007 | 68.2 | 65.1 |

## Failed Cases (45)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B2_push_RL_hip_250N_medium` | medium | fell(t=7.92s), roll(66.1deg) | 4.04 m/s | 0.157 m | 66.1° | 20.6° |
| `B2_push_RR_hip_250N_medium` | medium | fell(t=8.64s), self_contact(1), roll(66.1deg) | 4.03 m/s | 0.158 m | 66.1° | 13.8° |
| `B2_push_brake_RL_250N_medium` | medium | fell(t=13.2s), self_contact(2), roll(63.8deg) | 4.31 m/s | 0.168 m | 63.8° | 19.5° |
| `B3_up10_pl7_b3_d20` | medium | hip_splay(0.184rad) | 1.19 m/s | 0.185 m | 3.2° | 14.1° |
| `B3_down10_pl10_b4_d25` | harsh | hip_splay(0.179rad) | 1.50 m/s | 0.173 m | 10.0° | 16.5° |
| `B3_side8_pl10_obs8_d30` | harsh | fell(t=14.18s), roll(61.9deg) | 2.80 m/s | 0.082 m | 61.9° | 27.4° |
| `B4_slope_down25` | harsh | fell(t=10.58s), self_contact(1), roll(48.9deg), pitch(54.6deg), hip_splay(0.153rad) | 3.00 m/s | 0.159 m | 48.9° | 54.6° |
| `B6_spin_mu4` | harsh | yaw_ratio(0.11) | 0.24 m/s | 0.207 m | 1.9° | 1.7° |
| `B6_spin_mu8` | medium | yaw_ratio(0.06) | 0.23 m/s | 0.221 m | 2.1° | 1.6° |
| `B6_spin_mu12` | medium | yaw_ratio(0.04) | 0.08 m/s | 0.228 m | 2.0° | 1.0° |
| `B7_roll_rough_2ms` | medium | hip_splay(0.190rad), wheel_bounce(0.20) | 2.38 m/s | 0.207 m | 4.8° | 4.7° |
| `B8_long_mission_90s` | medium | fell(t=46.1s), roll(36.6deg), pitch(58.2deg), creep(4.347m) | 4.42 m/s | 0.201 m | 36.6° | 58.2° |
| `B9_start_kicked` | harsh | fell(t=11.44s), pitch(65.3deg) | 5.52 m/s | 0.180 m | 10.1° | 65.3° |
| `MC_medium_dash_016` | medium | knee_low(0.020m), roll(39.8deg), hip_splay(0.173rad) | 2.87 m/s | 0.020 m | 39.8° | 19.4° |
| `MC_medium_mixed_043` | medium | fell(t=15.15s), knee_low(0.031m), roll(68.2deg) | 1.61 m/s | 0.031 m | 68.2° | 16.4° |
| `MC_medium_mixed_053` | medium | hip_splay(0.188rad) | 2.16 m/s | 0.154 m | 13.5° | 9.4° |
| `MC_medium_dash_092` | medium | self_contact(2), pitch(51.1deg) | 3.43 m/s | 0.108 m | 25.3° | 51.1° |
| `MC_medium_mixed_149` | medium | hip_splay(0.207rad) | 1.51 m/s | 0.182 m | 5.0° | 6.2° |
| `MC_medium_dash_150` | medium | hip_splay(0.161rad) | 3.12 m/s | 0.217 m | 8.2° | 7.3° |
| `MC_medium_mixed_155` | medium | fell(t=5.7s), roll(42.6deg), pitch(57.7deg) | 3.45 m/s | 0.179 m | 42.6° | 57.7° |
| `MC_medium_mixed_167` | medium | hip_splay(0.213rad) | 1.47 m/s | 0.169 m | 14.7° | 15.6° |
| `MC_medium_dash_174` | medium | hip_splay(0.176rad) | 1.43 m/s | 0.187 m | 4.4° | 8.0° |
| `MC_medium_mixed_177` | medium | fell(t=7.01s), roll(66.1deg), hip_splay(0.170rad) | 1.93 m/s | 0.091 m | 66.1° | 20.6° |
| `MC_medium_dash_196` | medium | knee_low(0.007m) | 4.27 m/s | 0.007 m | 25.9° | 18.8° |
| `MC_medium_dash_200` | medium | fell(t=5.59s), roll(56.6deg), pitch(40.5deg) | 3.28 m/s | 0.186 m | 56.6° | 40.5° |
| `MC_medium_dash_218` | medium | knee_low(0.018m), roll(47.2deg) | 3.37 m/s | 0.018 m | 47.2° | 12.9° |
| `MC_medium_dash_236` | medium | hip_splay(0.184rad) | 1.47 m/s | 0.195 m | 8.1° | 16.1° |
| `MC_medium_dash_246` | medium | fell(t=9.12s), roll(57.0deg), pitch(40.8deg) | 3.77 m/s | 0.141 m | 57.0° | 40.8° |
| `MC_medium_dash_252` | medium | hip_splay(0.165rad) | 2.20 m/s | 0.160 m | 8.1° | 6.7° |
| `MC_medium_dash_258` | medium | hip_splay(0.206rad) | 1.98 m/s | 0.159 m | 17.3° | 28.8° |
| `MC_medium_mixed_267` | medium | pitch(48.4deg), hip_splay(0.167rad) | 1.74 m/s | 0.175 m | 27.3° | 48.4° |
| `MC_medium_mixed_269` | medium | knee_low(0.050m) | 2.21 m/s | 0.050 m | 14.8° | 11.8° |
| `MC_medium_mixed_273` | medium | hip_splay(0.221rad) | 2.60 m/s | 0.178 m | 18.2° | 9.7° |
| `MC_medium_mixed_275` | medium | fell(t=9.18s), roll(51.0deg), pitch(50.1deg), hip_splay(0.161rad) | 4.05 m/s | 0.177 m | 51.0° | 50.1° |
| `MC_medium_mixed_283` | medium | pitch(50.4deg) | 3.38 m/s | 0.213 m | 29.6° | 50.4° |
| `MC_medium_dash_288` | medium | hip_splay(0.187rad) | 3.02 m/s | 0.200 m | 9.9° | 8.6° |
| `MC_medium_dash_310` | medium | fell(t=6.42s), self_contact(1), roll(63.5deg) | 2.85 m/s | 0.162 m | 63.5° | 24.7° |
| `MC_medium_mixed_323` | medium | hip_splay(0.161rad) | 4.85 m/s | 0.163 m | 14.1° | 19.5° |
| `MC_medium_dash_336` | medium | pitch(46.2deg) | 3.71 m/s | 0.145 m | 24.7° | 46.2° |
| `MC_medium_dash_356` | medium | fell(t=7.28s), pitch(64.8deg), hip_splay(0.154rad) | 2.93 m/s | 0.155 m | 21.9° | 64.8° |
| `MC_medium_mixed_363` | medium | hip_splay(0.162rad) | 3.83 m/s | 0.188 m | 20.8° | 16.9° |
| `MC_medium_mixed_365` | medium | knee_low(0.072m), roll(42.9deg) | 2.54 m/s | 0.072 m | 42.9° | 25.3° |
| `MC_medium_mixed_367` | medium | hip_splay(0.236rad) | 2.91 m/s | 0.162 m | 14.1° | 10.2° |
| `MC_medium_mixed_369` | medium | fell(t=10.07s), roll(60.1deg), pitch(44.9deg) | 3.68 m/s | 0.141 m | 60.1° | 44.9° |
| `MC_medium_mixed_385` | medium | fell(t=10.7s), pitch(65.1deg) | 4.11 m/s | 0.166 m | 15.3° | 65.1° |

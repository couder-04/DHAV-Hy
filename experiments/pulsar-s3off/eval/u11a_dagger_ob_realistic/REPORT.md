# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/u11a_fast_gru_kxb/exported_dagger/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/u11a_fast_gru_kxb/exported_dagger/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **61 / 86 full gate passed** | **Hard safety:** **80 / 86** | **Falls:** `6` | **Self-contact runs:** `3`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 2/2 | 2/2 | 0 | 0 | 0.189 | 3.6 | 6.7 |
| `B2_pushes` | 3/4 | 3/4 | 1 | 0 | 0.100 | 63.8 | 31.8 |
| `B3_compound` | 2/3 | 3/3 | 0 | 0 | 0.141 | 13.6 | 16.9 |
| `B4_slopes` | 3/5 | 4/5 | 1 | 0 | 0.137 | 67.4 | 27.6 |
| `B5_estop` | 1/1 | 1/1 | 0 | 0 | 0.188 | 2.7 | 3.3 |
| `B6_yaw` | 0/6 | 6/6 | 0 | 0 | 0.154 | 6.1 | 7.9 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.202 | 3.8 | 6.1 |
| `B8_mission` | 0/1 | 1/1 | 0 | 0 | 0.192 | 4.1 | 6.0 |
| `B9_starts` | 2/2 | 2/2 | 0 | 0 | 0.188 | 5.1 | 5.1 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.196 | 5.6 | 9.7 |
| `MC_medium` | 47/60 | 56/60 | 4 | 3 | 0.073 | 68.0 | 26.4 |

## Failed Cases (25)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B2_push_RR_hip_250N_medium` | medium | fell(t=8.0s), roll(63.8deg), pitch(31.8deg) | 2.89 m/s | 0.158 m | 63.8° | 31.8° |
| `B3_down10_pl10_b4_d25` | harsh | hip_splay(0.158rad) | 1.43 m/s | 0.145 m | 7.3° | 16.9° |
| `B4_slope_down15_side8` | harsh | hip_splay(0.162rad) | 1.27 m/s | 0.158 m | 9.5° | 15.6° |
| `B4_slope_down25` | harsh | fell(t=14.06s), roll(67.4deg), hip_splay(0.206rad) | 1.39 m/s | 0.137 m | 67.4° | 25.3° |
| `B6_turn5_mu4` | harsh | yaw_ratio(0.17) | 1.78 m/s | 0.195 m | 2.5° | 5.9° |
| `B6_spin_mu4` | harsh | yaw_ratio(0.20) | 0.03 m/s | 0.227 m | 4.1° | 1.8° |
| `B6_turn5_mu8` | medium | yaw_ratio(0.24) | 3.19 m/s | 0.154 m | 6.1° | 7.8° |
| `B6_spin_mu8` | medium | yaw_ratio(0.10) | 0.03 m/s | 0.237 m | 1.9° | 3.6° |
| `B6_turn5_mu12` | medium | yaw_ratio(0.17) | 2.35 m/s | 0.194 m | 3.8° | 7.9° |
| `B6_spin_mu12` | medium | yaw_ratio(0.06) | 0.03 m/s | 0.237 m | 2.1° | 4.0° |
| `B7_roll_rough_2ms` | medium | hip_splay(0.159rad), wheel_bounce(0.19) | 1.75 m/s | 0.202 m | 3.8° | 6.1° |
| `B8_long_mission_90s` | medium | hip_splay(0.156rad), creep(52.008m) | 1.79 m/s | 0.192 m | 4.1° | 6.0° |
| `MC_medium_dash_028` | medium | hip_splay(0.154rad) | 1.37 m/s | 0.146 m | 6.2° | 12.0° |
| `MC_medium_dash_092` | medium | fell(t=6.59s), roll(63.6deg) | 2.42 m/s | 0.148 m | 63.6° | 26.2° |
| `MC_medium_mixed_135` | medium | hip_splay(0.154rad) | 2.49 m/s | 0.152 m | 6.9° | 19.6° |
| `MC_medium_mixed_165` | medium | hip_splay(0.152rad) | 2.40 m/s | 0.184 m | 8.9° | 13.5° |
| `MC_medium_mixed_167` | medium | hip_splay(0.231rad) | 1.56 m/s | 0.162 m | 11.5° | 13.0° |
| `MC_medium_dash_258` | medium | hip_splay(0.160rad) | 1.47 m/s | 0.181 m | 10.5° | 11.1° |
| `MC_medium_mixed_269` | medium | fell(t=9.24s), self_contact(5), roll(67.5deg) | 1.60 m/s | 0.082 m | 67.5° | 12.1° |
| `MC_medium_dash_270` | medium | fell(t=10.09s), self_contact(2), knee_low(0.073m), roll(62.9deg) | 1.31 m/s | 0.073 m | 62.9° | 26.4° |
| `MC_medium_mixed_273` | medium | hip_splay(0.169rad) | 1.04 m/s | 0.185 m | 6.7° | 10.0° |
| `MC_medium_dash_310` | medium | hip_splay(0.182rad) | 1.94 m/s | 0.164 m | 11.4° | 11.5° |
| `MC_medium_mixed_323` | medium | hip_splay(0.162rad) | 2.44 m/s | 0.176 m | 9.6° | 12.2° |
| `MC_medium_dash_336` | medium | fell(t=8.38s), self_contact(1), roll(68.0deg), hip_splay(0.152rad) | 2.15 m/s | 0.188 m | 68.0° | 18.6° |
| `MC_medium_mixed_363` | medium | hip_splay(0.166rad) | 0.78 m/s | 0.193 m | 10.8° | 14.3° |

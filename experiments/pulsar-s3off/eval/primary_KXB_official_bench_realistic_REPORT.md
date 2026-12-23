# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/dark_compare/primary_KXB_R6_WTX/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/dark_compare/primary_KXB_R6_WTX/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **70 / 86 full gate passed** | **Hard safety:** **77 / 86** | **Falls:** `7` | **Self-contact runs:** `3`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 0/2 | 2/2 | 0 | 0 | 0.196 | 8.8 | 9.7 |
| `B2_pushes` | 2/4 | 2/4 | 2 | 1 | 0.094 | 67.9 | 24.2 |
| `B3_compound` | 2/3 | 3/3 | 0 | 0 | 0.162 | 24.4 | 16.8 |
| `B4_slopes` | 5/5 | 5/5 | 0 | 0 | 0.145 | 24.1 | 28.2 |
| `B5_estop` | 1/1 | 1/1 | 0 | 0 | 0.189 | 9.7 | 9.3 |
| `B6_yaw` | 6/6 | 6/6 | 0 | 0 | 0.193 | 4.2 | 6.0 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.186 | 0.8 | 2.4 |
| `B8_mission` | 0/1 | 1/1 | 0 | 0 | 0.180 | 12.6 | 10.1 |
| `B9_starts` | 2/2 | 2/2 | 0 | 0 | 0.191 | 10.1 | 10.6 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.200 | 5.5 | 5.3 |
| `MC_medium` | 51/60 | 53/60 | 5 | 2 | 0.042 | 67.3 | 44.3 |

## Failed Cases (16)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B1_cmd_delay_20ms` | medium | lane_exit(3.05m) | 5.99 m/s | 0.200 m | 8.8° | 8.0° |
| `B1_cmd_delay_30ms` | medium | lane_exit(2.99m) | 5.39 m/s | 0.196 m | 7.4° | 9.7° |
| `B2_push_RL_hip_250N_medium` | medium | fell(t=8.16s), roll(62.4deg) | 3.78 m/s | 0.094 m | 62.4° | 24.2° |
| `B2_push_brake_RL_250N_medium` | medium | fell(t=13.06s), self_contact(1), roll(67.9deg) | 3.89 m/s | 0.182 m | 67.9° | 4.3° |
| `B3_down10_pl10_b4_d25` | harsh | hip_splay(0.177rad) | 1.52 m/s | 0.172 m | 5.7° | 16.3° |
| `B7_roll_rough_2ms` | medium | wheel_bounce(0.21) | 1.99 m/s | 0.186 m | 0.8° | 2.4° |
| `B8_long_mission_90s` | medium | creep(11.932m) | 4.64 m/s | 0.180 m | 12.6° | 10.1° |
| `MC_medium_dash_010` | medium | hip_splay(0.183rad) | 3.83 m/s | 0.188 m | 6.4° | 14.8° |
| `MC_medium_mixed_053` | medium | fell(t=5.7s), self_contact(1), roll(63.8deg) | 2.77 m/s | 0.143 m | 63.8° | 19.4° |
| `MC_medium_dash_174` | medium | fell(t=6.4s), roll(60.9deg), pitch(37.0deg) | 3.03 m/s | 0.121 m | 60.9° | 37.0° |
| `MC_medium_mixed_177` | medium | fell(t=6.42s), self_contact(2), roll(67.3deg) | 2.67 m/s | 0.174 m | 67.3° | 7.5° |
| `MC_medium_dash_200` | medium | fell(t=5.24s), roll(62.6deg) | 3.43 m/s | 0.120 m | 62.6° | 26.3° |
| `MC_medium_dash_252` | medium | knee_low(0.077m) | 2.54 m/s | 0.077 m | 18.0° | 13.3° |
| `MC_medium_dash_328` | medium | hip_splay(0.291rad) | 3.07 m/s | 0.138 m | 22.1° | 18.5° |
| `MC_medium_mixed_369` | medium | fell(t=6.71s), roll(53.9deg), pitch(44.3deg) | 3.25 m/s | 0.098 m | 53.9° | 44.3° |
| `MC_medium_mixed_385` | medium | knee_low(0.042m) | 3.80 m/s | 0.042 m | 23.6° | 20.7° |

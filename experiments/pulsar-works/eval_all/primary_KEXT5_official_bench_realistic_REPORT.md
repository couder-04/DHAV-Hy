# Official Organiser-Rule Benchmark Report

- **Policy:** `/workspace/xterra_s4/results/dark_compare/primary_KEXT5_M200_H5_100_WTX/final.pt`
- **Deploy contract:** `/workspace/xterra_s4/results/dark_compare/primary_KEXT5_M200_H5_100_WTX/deploy.yaml`
- **Max forward command (`vmax`):** `11.0 m/s`
- **Overall:** **66 / 86 full gate passed** | **Hard safety:** **70 / 86** | **Falls:** `13` | **Self-contact runs:** `5`

## Category Breakdown

| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_latency` | 0/2 | 2/2 | 0 | 0 | 0.200 | 10.7 | 11.1 |
| `B2_pushes` | 3/4 | 3/4 | 1 | 0 | 0.125 | 63.6 | 26.6 |
| `B3_compound` | 3/3 | 3/3 | 0 | 0 | 0.172 | 23.4 | 16.8 |
| `B4_slopes` | 5/5 | 5/5 | 0 | 0 | 0.147 | 25.3 | 28.2 |
| `B5_estop` | 1/1 | 1/1 | 0 | 0 | 0.195 | 11.1 | 11.0 |
| `B6_yaw` | 6/6 | 6/6 | 0 | 0 | 0.193 | 5.0 | 5.8 |
| `B7_rough_regear` | 0/1 | 1/1 | 0 | 0 | 0.186 | 0.8 | 2.4 |
| `B8_mission` | 0/1 | 1/1 | 0 | 0 | 0.189 | 12.9 | 10.8 |
| `B9_starts` | 2/2 | 2/2 | 0 | 0 | 0.191 | 10.9 | 9.8 |
| `B9_uneven` | 1/1 | 1/1 | 0 | 0 | 0.200 | 10.8 | 8.2 |
| `MC_medium` | 45/60 | 45/60 | 12 | 5 | 0.012 | 66.5 | 61.1 |

## Failed Cases (20)

| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |
|---|---|---|---:|---:|---:|---:|
| `B1_cmd_delay_20ms` | medium | lane_exit(3.69m) | 6.35 m/s | 0.200 m | 10.7° | 7.5° |
| `B1_cmd_delay_30ms` | medium | lane_exit(2.96m) | 6.03 m/s | 0.202 m | 10.6° | 11.1° |
| `B2_push_RL_hip_250N_medium` | medium | fell(t=8.06s), roll(63.6deg) | 3.91 m/s | 0.125 m | 63.6° | 26.6° |
| `B7_roll_rough_2ms` | medium | wheel_bounce(0.21) | 1.99 m/s | 0.186 m | 0.8° | 2.4° |
| `B8_long_mission_90s` | medium | creep(12.673m) | 4.95 m/s | 0.189 m | 12.9° | 10.8° |
| `MC_medium_mixed_033` | medium | fell(t=13.46s), roll(53.6deg), pitch(45.4deg) | 2.51 m/s | 0.165 m | 53.6° | 45.4° |
| `MC_medium_mixed_053` | medium | fell(t=5.72s), self_contact(3), roll(63.6deg) | 2.92 m/s | 0.137 m | 63.6° | 17.5° |
| `MC_medium_dash_064` | medium | self_contact(1) | 2.31 m/s | 0.195 m | 14.0° | 10.5° |
| `MC_medium_dash_092` | medium | self_contact(3), knee_low(0.012m), roll(44.9deg), pitch(36.1deg), hip_splay(0.261rad) | 3.24 m/s | 0.012 m | 44.9° | 36.1° |
| `MC_medium_mixed_155` | medium | fell(t=8.62s), self_contact(1), roll(63.1deg) | 4.38 m/s | 0.146 m | 63.1° | 27.7° |
| `MC_medium_dash_174` | medium | fell(t=5.53s), roll(40.1deg), pitch(61.1deg) | 3.15 m/s | 0.149 m | 40.1° | 61.1° |
| `MC_medium_mixed_177` | medium | fell(t=6.52s), roll(64.0deg) | 2.71 m/s | 0.170 m | 64.0° | 9.6° |
| `MC_medium_dash_200` | medium | fell(t=5.61s), roll(66.5deg) | 3.55 m/s | 0.158 m | 66.5° | 24.1° |
| `MC_medium_dash_206` | medium | fell(t=13.66s), pitch(59.5deg) | 3.73 m/s | 0.185 m | 32.8° | 59.5° |
| `MC_medium_mixed_237` | medium | roll(38.3deg) | 3.55 m/s | 0.171 m | 38.3° | 10.2° |
| `MC_medium_dash_246` | medium | fell(t=14.64s), roll(56.7deg), pitch(39.8deg), hip_splay(0.310rad) | 3.76 m/s | 0.133 m | 56.7° | 39.8° |
| `MC_medium_dash_336` | medium | fell(t=14.32s), roll(54.8deg), pitch(44.2deg) | 3.96 m/s | 0.160 m | 54.8° | 44.2° |
| `MC_medium_dash_360` | medium | fell(t=14.05s), roll(55.8deg), pitch(49.8deg) | 4.40 m/s | 0.158 m | 55.8° | 49.8° |
| `MC_medium_mixed_369` | medium | fell(t=10.34s), self_contact(1), knee_low(0.018m), roll(52.8deg), pitch(53.3deg) | 4.00 m/s | 0.018 m | 52.8° | 53.3° |
| `MC_medium_dash_392` | medium | fell(t=6.26s), roll(58.6deg), pitch(34.1deg) | 3.71 m/s | 0.153 m | 58.6° | 34.1° |

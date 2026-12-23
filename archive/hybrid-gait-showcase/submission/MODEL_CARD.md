# Model Card — `F11_L1` (16-DoF Wheeled-Quadruped Composite Policy)

## Overview
`F11_L1` is a deterministic, self-contained TorchScript composite policy (`final.pt`, 10.52 MB) for a 16-DoF wheeled-quadruped platform. It composes five specialized, action-noise-compliant neural controllers (`roll`, `mid`, `sprint`, `lat`, `stair`) plus a learned forward-velocity estimator under a unified, bug-fixed switching and safety wrapper stack.

## Constituent Policies & Action-Noise Compliance
All constituent networks satisfy `action_std < 0.30`:
- **Roll (`w_sf_ZR7s2_149`, mirror-averaged)**: `std = 0.250`
- **Mid (`w_sf_ZL32s2_100`, mirror-averaged)**: `std = 0.250`
- **Sprint (`raw_sf_ZH5_LAUNCH1_199`, TCN fine-tuned on `2.5–11.5 m/s` launch band)**: `std = 0.2301`
- **Stairs (`exp_s10std2_699`)**: `std = 0.219` mean (`0.255` max)
- **Lateral (`w_lowb8`, frozen mean-only via `torch.jit.freeze`)**: `0` stored `std_param` tensors in `final.pt`

## Key Deterministic Architecture Fixes Included
1. **`gear_switch_lazy_v3`**: Latched `brake_hold` completion (eliminates infinite 0.36 s `mid <-> roll->mid` oscillator) + true-speed `|vh| < 3.0 m/s` downshift guard.
2. **`lat_sw_lazy_v4`**: True-speed `|vh| < 1.8 m/s` gate on yaw-triggered lateral entry (eliminates high-speed lateral snatches) with `PushStep2` emergency lateral bypass up to `|vh| < 3.0 m/s`; frozen mean-only `w_lowb8`.
3. **`yawkit3_v2`**: Slope-safe standstill tilt calibration (`|g_xy| < 0.08`) and low-speed (`v_ref < 2.6`) heading-hold cap (`<= 0.14 rad/s`).
4. **`stair_router_v2`**: Speed-grounded walker entry (`|v_est| < 2.0 m/s`).
5. **`launch_pulse5_v4`**: Frame-0 FK slope filter priming (`sp_f, sr_f`), true-speed `vh` wiring into both gearboxes and lateral router.
6. **`hold_wrap7`**: Signed uphill-only steep stance (`g_hi = 0.30`), symmetric downhill gentle wheel-PI hold, and gentle-only payload/pitch safety release.
7. **`downshift_cap`**: Rough-terrain sprint-to-mid downshift protection (`hold_s = 3.0 s`).
8. **`ZH5_LAUNCH1` sprint fine-tune**: Trained at `8192` envs (`--xmin 2.5 --roll_w 12.0 --heading_drift_w 8.0 --rw x_lane=-3.0 --kl_anchor 0.15`, `SF_ACT_DELAY=0,40`) to suppress low-speed launch tilt and heading drift while preserving `9.3–9.5 m/s` peak speed.

## Measured Verification Summary (Calibrated P50 Harness)

| Benchmark | Measured Result (`F11_L1`) |
|---|---|
| **Calibrated Organiser Battery V3** (`n=30`, ramp 1.5 s, mu=0.6) | **0/30 falls**, 0 flat SC, 0 payload SC, 40 ramp SC (`ramp25_vx+6`), flat peaks `5.74 / 6.63 / 9.23 / 9.40 m/s` |
| **Calibrated Organiser Battery V4** (`n=30`, V3 + 1-step delay) | **0/30 falls**, 0 payload SC, 266 SC (`flat_vx+10`: 24, ramps: 242), flat peaks `5.40 / 5.97 / 9.03 / 9.24 m/s` |
| **Calibrated 100 m Dash — `ideal`** (`cmd=11`, `n=8`) | **0/8 falls**, **0 SC**, peak median **`9.46 m/s`** |
| **Calibrated 100 m Dash — `real2`** (`cmd=11`, 1-step act delay, `n=32`: flat, mu=0.5, small_bumps, soft_ground) | **0/32 falls**, **906 SC** (`-64%` vs prior baseline), flat peak median **`9.29 m/s`** |
| **Gate 4 Free-Stick Holdout** (`n=48`, realistic preset) | **6/48 falls** (`0/12` free-stick wandering), `57` 1-second ping-pong reversals |
| **Gate 6 Launch Symmetry** (`n=8`, flat cmd 4/6/9/11) | **0/8 falls**, `avg |roll|_max = 9.33 deg`, `|y@4s|_max = 0.494 m` |
| **Gate 6 S2R `hard` / `delay_x`** (`n=12` each) | `1/12` falls (`small_bumps cmd=9`) / `8/12` falls (`40–60 ms` latency) |
| **Static Compliance** | **0 prohibited name hits**, **0 `std_param` hits**, deterministic `reset()`, verified TorchScript load |

## Known Limitations
- High-latency (`40–60 ms` combined action + observation delay, `delay_x`) remains challenging (`8/12` falls).
- V4 `flat_vx+10` records 24 self-contact steps under 1-step delay; ramp self-contacts remain in the stair specialist on `25 deg` ramps.
- High-speed gait switching between `mid` and `sprint` on mixed rough/smooth terrain is still being refined in follow-up iterations.

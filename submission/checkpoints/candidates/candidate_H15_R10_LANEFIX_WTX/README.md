# candidate_H15_R10_LANEFIX_WTX — R9 + full-speed lane-drift fix (bench-identical to R9)

final.pt sha256 prefix `06846a3c8a753639` (full hashes in SHA256SUMS). Built on evalhost as `h13/XC50_AL4`.

## What it is
- Experts unchanged from R9/R7: MID `ULTRA_MID_XC/model_50.pt` (copy here), HIGH `ULTRA_HIGH_TERM_SC/model_50.pt`, ROLL/CLIMB from V5_MID100_WTX.
- Supervisor = R9 settings (R7 + ROLL odometry heading `yk_odo_f=1.0 yk_odo_a=0.0025 yk_odo_t0=100.0`) + **`yk_al_high=0.0085`**.
- Why: the sprint (HIGH) gait yaws at 5.6 Hz with impact harmonics above 25 Hz; the 50 Hz gyro samples alias this into a
  one-sided yaw-rate error, so the robot slowly turns left without seeing it (measured with an ideal gyro: true yaw +6.4 deg
  while the estimate stayed at -0.9 deg). Isaac Sim runs of KXB_R6 show the same left drift (lane violation, max|y| ~4 m).
  `yk_al_high` adds 0.0085 rad/s to the heading-hold rate estimate after 50 ticks of steady HIGH (not during push recovery).
  Calibrated on nominal worlds (alias.py: HIGH offset ~0.008 rad/s nominal, ~0 in medium worlds).

## Evidence (organiser MuJoCo engine, p50, wheel 33-35 rad/s; evalhost ./work/ultra/eval3/XC50_AL4, HELD/XC50_AL4, CLR2, DRIFT/AL4)
| check | R9 | R10 (this) |
|---|---|---|
| bench reps 0-2: pass / falls / SC runs | 224 / 5 / 16 | 224 / 5 / 16 (identical scenario events) |
| held-out reps 3-5 | 223 / 6 / 16 | 223 / 5 / 16 |
| payload 7/10/12 kg (40) / light 3.5/5 kg (28) | 0 / 0 falls | 0 / 0 falls, 0 SC |
| MID push grid, bad of 256 | 30 | 30 |
| dash100 18 cells | 0 falls 0 SC, cmd11 15.86-19.66 s | 0 falls 0 SC, cmd11 15.78-19.64 s (only cmd-11 cells change) |
| cmd 11, 100 m, nominal worlds (6 runs): mean abs lateral offset at 100 m | 5.1 m | 1.6 m |
| cmd 11, 100 m, medium worlds (6 runs) | 8.4 m | 11.1 m (worse: random gyro bias +-0.02 dominates; HIGH offset ~0 there) |
| cmd 11 min cross-leg clearance (8 runs) | 2.8-5.9 cm | 2.4-6.2 cm |

## Not fixed
- Medium-world drift (gyro bias, not observable while galloping). Legs at their limits at speed: calves tap the -0.86 stop
  (rear-right 17-19% of ticks at cmd 11, 2-4 tick stays), thigh/calf torque saturated 30-66% of the time at cmd 11 (lim.py).
- Remaining bench failures as R9: B8 creep, B7 wheel bounce, B3 CLIMB hip splay, MC_medium MID falls/SC.
- Not yet run in Isaac Sim.

## Rebuild (evalhost)
`python sup_h13/export_neon_v5.py --src V5_MID100_WTX/final.pt --deploy V5_MID100_WTX/deploy.yaml --mid_ckpt MID_XC_model_50.pt
 --high_ckpt ULTRA_HIGH_TERM_SC/model_50.pt --out h13/XC50_AL4 --wtx --set <R9 settings, see ../candidate_H14_R9_DRIFTFIX_WTX/README.md> yk_al_high=0.0085`
Builder copy: `build_neon_v5_sup_H15r10.py` (new params default off). Probes: drift100.py, drift100c.py, clr.py/clr2.py, alias.py, lim.py.

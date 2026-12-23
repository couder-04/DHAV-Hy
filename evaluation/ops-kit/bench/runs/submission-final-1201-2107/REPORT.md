# Benchmark: final.pt

Policy `/Users/par_04/code_playground/interiit_26/xTerra/dark/submission/final.pt`, 23 cases, full stick = 8 m/s, 2026-12-01 21:10. Physics: organisers' sim2sim (dark/scripts).

**0 falls · 0 self-contact rows · 0 near misses (< 3 cm) · 5 errors**


## Speed curve (flat)

| cmd vx | mean | peak | peak (0.5 s) | delivered | verdict |
|--:|--:|--:|--:|--:|--|
| -1 | -0.46 | 0.00 | -0.30 | 0.462 | ok |
| 0 | -0.00 | 0.00 | 0.00 |  | ok |

## Ramps (spawned on the slope, facing uphill)

| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |
|--|--:|--:|--:|--:|--:|--|
| om_ramp15_vx+0 | 0 | -0.00 | -0.00 | 0.00 | 15.59 | ok |
| om_ramp25_vx+0 | 0 | 0.00 | -0.00 | 0.00 | 25.78 | ok |
| om_ramp25_vx+6 | 6 | -0.08 | 0.00 | 0.06 | 26.02 | ok |
| om_ramp25_vx+11 | 11 | -0.08 | 0.00 | 0.06 | 26.02 | ok |

## 10 kg payload, CoM (+5,+5,+10) cm

| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |
|--|--:|--:|--:|--:|--:|--|
| om_pay10_vx+0 | 0 | -0.00 | 0.00 | 1.37 | 1.93 | ok |
| om_pay10_vx+8 | 8 | 2.71 | -0.01 | 1.59 | 3.13 | ok |
| om_pay10_vx+9 | 9 | 2.71 | -0.01 | 1.59 | 3.13 | ok |

## 10 kg payload, problem-statement CoM extremes (±7, ±7, +14) cm

| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |
|--|--:|--:|--:|--:|--:|--|
| ps_pay10_commp14_vx+6 | 6 | 2.73 | -0.00 | 2.19 | 1.96 | ok |

## Pushes (250 N x 0.1 s, lateral, CoM)

| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |
|--|--:|--:|--:|--:|--:|--|
| ps_push250_stand_L | 0 | -0.00 | 0.01 | 8.09 | 3.30 | ok |
| ps_push250_vx6_R | 6 | 5.21 | 0.00 | 10.24 | 9.06 | ok |

## Pushes (150 N at 5 m/s)

| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |
|--|--:|--:|--:|--:|--:|--|
| om_push150_vx5_L | 5 | 4.57 | -0.00 | 5.81 | 8.37 | ok |

## Yaw at speed (controllability)

| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |
|--|--:|--:|--:|--:|--:|--|
| ps_yaw_vx+6_wz+0.5 | 6 | 4.96 | 0.18 | 8.21 | 7.99 | ok |

## Friction

| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |
|--|--:|--:|--:|--:|--:|--|
| ps_mu0.4_vx6 | 6 | 5.42 | -0.00 | 3.19 | 7.31 | ok |

## 100 m dash from standing

| case | t100 (s) | avg (m/s) | peak | verdict |
|--|--:|--:|--:|--|
| dash_full | 18.50 | 5.41 | 6.74 | ok |
| dash_vx6 | 18.62 | 5.37 | 6.53 | ok |
| dash_full_pay10 |  |  | 2.72 | ok |

## Errors (see cases/<name>/log.txt)

- `om_flat_vx+3` rc=1
- `om_flat_vx+6` rc=1
- `om_flat_vx+8` rc=1
- `om_flat_vx+9` rc=1
- `om_flat_vx+11` rc=1

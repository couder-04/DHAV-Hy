# Round 1c analysis (24 Nov 2026)

Source: param_iuac `plan_round1c` (job 810788), 27 runs copied to the laptop (`~/InterIIT26/data_s2/round1c/runs`, 642 MB,
outside git). Numpy only, no training. Test split: 410 episodes, 33,093 samples. Per-run and per-guess numbers: `summary.json`.

## 1. Epochs
Layered fade runs (18): best val 1.81-1.88 at epoch 2-5, train at best 1.33-1.52, last train 1.04-1.13.
Sequence fade C (3): best val 1.71-1.75 at epoch 15-16. Curve 25 %: 2.24-2.29 (epoch 1); 50 %: 2.02-2.04 (epoch 1-2).

## 2. Per guess (median of 18 layered runs; R2 for amounts, AUC for yes/no)
- Fast state, learnable and data-limited: vx 0.81 (25 % data 0.67), slope 0.73, height 0.68, wheel use 0.68-0.72,
  slips 0.62-0.65 (0.29-0.34 at 25 %), side slope 0.52 (0.16), contacts AUC 0.79-0.80, saturated 0.91, push 0.90, drop 0.83.
- Leg load: hip use 0.60-0.65, thigh 0.47-0.53, calf 0.40-0.58, vy 0.37 (seq C 0.47), payload 0.45, vz 0.25.
- World constants, near the mean and flat with data: motor -0.09, battery_r -0.06, air_drag -0.05, rolling -0.03,
  resistance -0.03, tick_s -0.04, sinkage 0.00, stickiness -0.04 (no physics then: bug B8), obs delay 0.00, cmd delay 0.08,
  grip 0.21, payload_z 0.12.

## 3. Test predictions (run 004, fades 1.0/3.0, seed 1)
| guess | sd(pred)/sd(true) | r of episode means | r after 6 s |
|---|---:|---:|---:|
| vx | 0.91 | 0.92 | 0.90 |
| slope | 0.85 | 0.92 | 0.81 |
| payload | 0.65 | 0.70 | 0.70 |
| grip | 0.57 | 0.57 | 0.52 |
| cmd delay | 0.37 | 0.39 | 0.34 |
| obs delay | 0.21 | 0.27 | 0.26 |
| sinkage | 0.07 | 0.51 | 0.12 |
| motor | 0.36 | 0.15 | 0.01 |
| battery_r | 0.25 | 0.02 | 0.04 |
| air_drag | 0.20 | -0.07 | 0.02 |

Reading: the slow world constants are shrunk toward the mean, and the guess does not improve with time in the episode:
the network has no memory that collects evidence over seconds (history = ~1 s of frames + 2 fades). The gap train 1.1 vs
val 1.85 with best epoch 2-5 fits memorising 1,309 training worlds: each world constant has only 1,309 distinct values.

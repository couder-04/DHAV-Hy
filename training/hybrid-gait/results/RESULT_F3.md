# T19 candidate F3 = B3s2 + heading hold + hand-written input layer (16 Nov 2026, ~21:15)
Files: `work/runs/t19/arms/F3/{final.pt,deploy.yaml,agent.yaml}` (exporter copy `work/runs/t19/export_gait_cmd.py`, env in `exp_arm.sh`).
`deploy.yaml` is the exporter's output for the B3s2 checkpoint, **not edited by hand**. Its `gait:` block records the checkpoint's
original generator values, not the three overrides below (informational block; not checked whether the runtime reads it).
Hand-written, non-learned parts at test (A2 is still unconfirmed): heading hold (yaw_k 1.0, yaw_i 0.25); forward-command remap
above 5.0 (x1.5, saturating at 6.5); trained-range guards (vx >= -0.5, |vy| <= 0.5, |wz| <= 0.5); generator overrides
accel_launch 12 (was 7), accel 4.0 (was 2.5), v_release 3.2 (was 2.5).

## Measured (organisers' physics, one deterministic evaluator, so each row is one sample)
| Test | B3s2 plain | F3 |
|---|---|---|
| driven 100 m, no reset, 3 runs x 2 drivers, command 6.0 | 18.06-18.26 s | **17.74-17.90 s**; same at raw command 7.0 (cap works) |
| falls / lane exits in those dashes | 0 / 0 | 0 / 0 |
| organisers' battery (the organisers' check tool, 39 runs) | 1 fall (yaw 2.0 rad/s at standstill) | **0 falls**, vx_max 5.996 |
| turn/stop script (40 runs: stops 3 and 6 m/s, 0 and 10 kg) | not run on plain | 0 falls; 6 m/s stop 2.65 m (0 kg) 1.16 g, 0.80 m (10 kg) |
| full probe suite A B C D F G H I J L (78 rows) | - | falls only J 250 N standing push (2 of 4 J rows) |
| no-reset G I J, 3 consecutive seeds | - | falls only J 250 N; max pitch 11 deg |
| peak pitch over the suite | - | <= 11 deg (bumps 10 deg, payload 9 deg) |
| hands-off drift 100 m (A,F) | 122.7 m (0 kg) | 3.8 m (0 kg), 1.2 m (10 kg) |
| peak speed (A at 6.0, seed 0) | 6.38 | 6.54 |

## Not good / not done
- **Peak 6.68 m/s was not reproduced as a stable number**: plain B3s2 hit 6.68 once at command 7; F3 peaks 6.5 (cap 7.0 variant F3p: 6.48-6.52 and a slower dash, 17.86-18.34 s, so rejected).
- Sideways pushes: 150 N (0.2 s) fine, 200 N+ tips it, standing and at 3 m/s (push_scan, work/runs/t19/push_scan.py, plain hold-only export); 250 N is beyond anything trained.
- Hidden gate course not yet run; no extra seeds possible (evaluator deterministic).

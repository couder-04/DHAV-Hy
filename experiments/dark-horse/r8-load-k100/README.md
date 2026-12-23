# r8-load k100

DHAV-Hy policy from the round 8 load run (warm start lc5 k800, payload band up to ~11 kg, slopes, bumps), checkpoint 100. Best 100 m time and low drift in MuJoCo among the r7/r8 checkpoints.

- `policy/` TorchScript export (360 -> 16, 50 Hz). Gait params at export: CPG frequency scale 1.2, stroke 1.3, clearance 0.06.
- `checkpoint/` raw `model_100.pt` and training params.
- `metrics/mujoco/` MuJoCo speed results (SUMMARY.md, per-checkpoint CSV, run logs).
- `video/dash_min_drift.mp4` 25 s flat dash, command 7 m/s.

## MuJoCo flat dash (single run)
100 m in 18.04 s, mean 5.40 m/s, peak 5.94 m/s, +0.62 m sideways over 135 m, no fall.

## xfarm v1.2.2 (full suite, 23 scenarios x 3 episodes, local, not published)
Gate FAIL (50 reasons: torque above 80% for more than 0.1 s; survival, tilt and self-collision at reverse, lateral and yaw commands). Score 47.62, 60 falls, max reliable speed 0.0, nominal top speed 3.81 m/s, top_speed_fine 64.84 (no falls), dash_standing 0.0 (lane exit at 11.2 m), dash_standing_payload 0.0 (3/3 tilt falls at 33.7 m). Results in `metrics/xfarm_v122/`.

The MuJoCo dash and the xfarm dash disagree; this policy does not pass the xfarm gate. No robot assets are included.

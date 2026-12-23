# thou-shall-not-drift: DHAV-Hy fast, low-drift policy (r8-load k100)

Blind high-speed locomotion policy for DHAV-Hy (xTerra wheeled quadruped). Best combination of speed and lane keeping among the r7/r8 checkpoints in MuJoCo.

- Policy: `policy/export/final.pt` (TorchScript, 360 -> 16, 50 Hz), `deploy.yaml`, `agent.yaml`; training params in `policy/params/`.
- Gait params at export: CPG frequency scale 1.2, stroke 1.3, clearance 0.06.
- Video: `video/dash_min_drift.mp4` (25 s flat dash, command 7 m/s, no payload).

## MuJoCo flat dash (single run)
100 m in 18.04 s, mean 5.40 m/s, peak 5.94 m/s, 135.1 m forward / +0.62 m sideways in 25 s, base height 0.483 m, no fall.

## xfarm v1.2.2 (full suite, 23 scenarios x 3 episodes, local, not published)
- **Gate: FAIL** (50 reasons: torque above 80% for more than 0.1 s, plus survival/tilt/self-collision at reverse, lateral and yaw commands).
- Overall score 47.62, 60 falls, rmse_vx 0.399, CoT 0.506.
- **Max reliable speed 0.0** (fails the 0.25, 0.75 and 1.0 m/s steps on tracking error). Nominal top speed 3.81 m/s. top_speed_fine 64.84 (no falls).
- **dash_standing 0.0**: lane exit at 11.2 m, no 100 m time (peak 6.3 m/s, lateral -2.5 m). **dash_standing_payload 0.0**: 3/3 tilt falls at 33.7 m.
- stairs: terrain_sweep_stairs 24.7; stress_stairs (unscored) passes only 0.05 m.
- Files: `xfarm_eval/results.json`, `results.csv`, `scenarios.csv`, `orgcheck/`.

## Caveats
The MuJoCo dash and the xfarm dash disagree: xfarm launches at the max reliable speed (here a fallback) and this policy leaves the lane within metres. "Low drift" holds in the single MuJoCo run only. This policy does not pass the xfarm gate. `metrics/` has the flat-ground sweep over the r7/r8 checkpoints and the payload comparison.

No robot assets (xmls, meshes, urdf) are included.

# thou-shall-not-fall: DHAV-Hy payload policy (r7-sweep k2000)

Blind high-speed locomotion policy for DHAV-Hy (xTerra wheeled quadruped), best result carrying a 10 kg payload.

- Policy: `policy/export/final.pt` (TorchScript, 360 -> 16, 50 Hz), `deploy.yaml`, `agent.yaml`; training params in `policy/params/`; raw checkpoint `policy/model_2000.pt`.
- Gait params at export: CPG frequency scale 1.25, stroke 1.0, clearance 0.06.
- Video: `video/payload_10kg_dash.mp4` (25 s, command 7 m/s, 10 kg payload, COM +10 cm).

## MuJoCo payload dash (single run, flat ground)
mean 4.81 m/s, peak 5.45 m/s, 120.3 m forward / -0.18 m sideways in 25 s, base height 0.439 m, no fall. Unloaded the same policy averaged 5.24 m/s.

## xfarm v1.2.2 (full suite, 23 scenarios x 3 episodes, local, not published)
- **Gate: FAIL** (157 reasons: torque above 80% for more than 0.1 s in cmd_sweep_flat/terrain_sweep_flat; survival/tilt/self-collision at reverse and lateral commands).
- Overall score 49.27, 77 falls, rmse_vx 0.260, CoT 0.503.
- Max reliable speed 1.75 m/s (2.0 step failed). Nominal top speed 4.29 m/s. top_speed_fine 37.58.
- dash_standing 4.16: reached 96.2 m, lane exit, no 100 m time. dash_standing_payload 20.90: 100 m in 51.65 s, all 3 episodes ended in a tilt fall afterwards.
- terrain_sweep_stairs 20.31, stress_stairs (unscored) 9.6 (fails at 5 cm and above).
- Files: `xfarm_eval/results.json`, `results.csv`, `scenarios.csv`, `orgcheck/`.

## Caveats
The MuJoCo sim2sim run and the xfarm suite disagree strongly (the xfarm dash starts at the max reliable speed and exits the lane). This policy does not pass the xfarm gate. `metrics/` holds the flat-ground sweep over the r7/r8 checkpoints, the 0/10 kg payload comparison and the stairs tests (stairs: no checkpoint reliably climbed 10 cm).

No robot assets (xmls, meshes, urdf) are included.

# r11-robust-b k3400

DHAV-Hy policy from round 11 (job xterra_1120, track b, checkpoint 3400 of 4000), cold start with the full stair/terrain/payload curriculum advanced. Fastest policy we have in MuJoCo.

- `policy/` TorchScript export (360 -> 16, 50 Hz) with its `deploy.yaml` and `agent.yaml`.
- `checkpoint/` raw `model_3400.pt` and training params.
- `metrics/mujoco/` headless MuJoCo runs: flat sprint at command 7 (`flat_sprint_cmd7.log`) and command 1 (`flat_cmd1.log`).
- `metrics/xfarm_v122/` full xfarm v1.2.2 suite, run locally, not published.
- `metrics/r11_training_judge_progress.jsonl` the in-loop judge log for both r11 tracks (the judge ran at command 1.0, so its speed fields are low-speed tracking, not top speed).
- `video/r11_b_k3400_flat_sprint.mp4` rendered flat sprint, command 7 m/s.

## MuJoCo flat sprint (single run, command 7)
100 m in 18.46 s, peak 6.21 m/s, 2.8 m/s reached after 0.66 s, 10 m splits 2.78 1.94 1.86 1.84 1.76 1.68 1.62 1.66 1.66 1.66, +2.32 m sideways over 140 m, no fall (max tilt 9 deg), no internal contact.
Wheel load off the gait schedule FL 61%, FR 100%, RL 0%, RR 100%: not a clean trot.

## xfarm v1.2.2 (full suite, 23 scenarios x 3 episodes)
Gate FAIL. Score 50.07, 14 falls, max reliable speed 0.5 m/s, nominal top speed 4.67 m/s. Both dash scenarios score about 0 (all 6 episodes end by lane exit). Terrain scores: uneven 54.6, stairs sweep 39.8, slope 34.9, obstacle 57.5, push 51.4. Falls are 3 each in push, slope and drop, 1 on stairs.

The MuJoCo sprint and the xfarm dash disagree; this policy does not pass the xfarm gate. No robot assets are included.

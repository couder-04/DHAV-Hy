# thou-shall-climb: DHAV-Hy stair-climbing policy (r10 crawl, checkpoint 3900)

Blind stair-climbing policy for DHAV-Hy (xTerra wheeled quadruped). It uses a CPG crawl gait on stairs: the front legs step while the rear wheels are held still (after Chen 2026). Trained as job xterra_1104 (experiment `dhav-r10-crawl`) from scratch: 16,000 bots, 4,000 iterations, 32.9 h on an A100.

- Video: `video/stairs_6cm.mp4`, `video/stairs_10cm.mp4`.
- Policy: `policy/export/final.pt` (TorchScript, stateful CPG, 360 -> 16, 50 Hz), `deploy.yaml`, `agent.yaml`. Raw checkpoint `policy/model_3900.pt`. Params used for the export in `policy/params/`.
- Gait params at export: CPG frequency scale 1.0, stroke 1.3, clearance 0.06, crawl_v 1.2. The remaining gait parameters were taken from the r8-stairs run (not r10's own env file, which the job did not publish), so a small mismatch is possible.
- Selection: k3900 was chosen from the 39 saved checkpoints by its training statistics at full terrain difficulty (`metrics/training_per_checkpoint.csv`). The job's judge scored no checkpoint (0 judged), so this is not an evaluated best.

## MuJoCo (sim2sim, single runs; `metrics/mujoco_k3900.csv`)
- Climbs: 6 cm risers 9.9 m in 25 s (0.40 m/s at command 0.8), max tilt 21 deg; 10 cm risers 5.6 m (0.22 m/s), max tilt 38 deg. No falls.
- Flat: tracks 1 m/s (0.94) and 2 m/s (1.85); at command 3 it reaches 2.63 m/s with 7.4 m of sideways drift over 66 m.
- **Falls at high commands:** command 5 fell at 1.22 s, command 7 at 1.74 s (peak 3.36 m/s). It was not trained above 1.0 m/s in the stage curriculum, so it has no useful top speed.
- Not measured: body pitch and rear-wheel stillness (the viewer does not print them).

## Training (iteration 3999)
Episode length 500 (full), timeouts about 31 of 32 per step, tilt 0.54, no self-strike or base contact. Stage and speed caps reached 1.0, mean terrain level 9.45 of 20, stair pitch match 0.967.

## xfarm v1.2.2 (full suite, local, not published)
**Score 0.113, 500 falls, gate FAIL, max reliable speed 0.0.** Every episode ended at about 0.36 s, even at a command of 0.25 m/s. Files: `xfarm_eval/`.

## Caveats
- The xfarm collapse does **not** reproduce in MuJoCo: with a constant command from t=0 the policy stayed up at 0.25 m/s (1.29 m in 6 s) and 1.0 m/s (5.81 m). The cause is not isolated. A crawl-mode or start-state mismatch in xfarm's simulator is suspected, not confirmed. Do not read 0.113 as the policy's real quality.
- Stairs are slow (0.2 to 0.4 m/s against a 0.8 m/s command). This is a stair policy, not a speed policy; r7-sweep and r8-load are the fast ones.
- Videos: `video/stairs_6cm.mp4` (6 cm risers, 25 s, command 0.8 m/s, climbed 9.9 m, base rose to 3.10 m) and `video/stairs_10cm.mp4` (10 cm risers, same settings, 5.6 m, base rose to 2.77 m, max tilt 38 deg). MuJoCo, 960x480, chase view; the robot does not fall in either.
- No robot assets (xmls, meshes, urdf) are included; the robot files are licensed.

# Wheeled quadruped locomotion policy (job 1106)

One TorchScript network, `final.pt` (sha256 `50c92293ae8c15a0bd0cbfef37a5a9b24d4bc440b292d8af37e26c977711813c`):
600 observations in (10-frame history of command, gyro, gravity, joint positions and velocities, last action),
16 joint commands out, 50 Hz. No recurrent state, no switching, no hand-written logic at run time.
Trained with PPO in MJX on stairs, kerbs, speed bumps, rough ground and outdoor clutter, with physics randomisation;
this is the checkpoint the training run's own judge selected (stage 0, iteration 1250 of job 1106).

## Deploy settings (`deploy.yaml`)

| Setting | Value | Note |
|---|---|---|
| `commands.vx_max` (full stick) | 3.4 | the robot runs about 5.1 m/s at full stick (stepping gait above about 3.2 command) |
| wheel damping (kd) | 0.6 (was 0.5) | the only change from the trained configuration besides the cap |
| leg stiffness / damping | 40 / 1.0 | unchanged |

## Measured (simulation, MuJoCo)

With these settings (suite v1.2.1 harness, one run each):

| Test | Result |
|---|---|
| Standing-start 100 m dash, full stick | completed, mean 5.1 m/s, stayed in the lane, no fall, no self-collision; one torque flag (a joint above 80 % of available torque for more than 0.1 s) |
| Obstacles at full stick (3.4) with a lane-keeping driver, full collision physics: debris (rocks 2-7 cm, branches), 10 cm kerbs at 15 deg, 10 cm stairs (5 steps, 0.9 m treads), 10 deg ramp to a 0.3 m deck, wet tiles (friction 0.3), 250 N side push, 8 cm bump, cobblestones | **8 of 8 cleared, 0 falls, 0 self-collision**; entry speed 3.9-4.5 m/s; stops in 2.7-2.9 m (4.3 m on the wet tiles) |

With the trained wheel damping (0.5) and a 3.5 cap, the same network measured:

| Test | Result |
|---|---|
| farm_speed, 5 driver-steered courses (flat, marble, grass, 5 cm and 10 cm bumps) | 29.4 s, all five finished without a fall |
| Obstacles at full stick with a driver: debris, 10 cm kerbs, 10 cm stairs (deep treads), 10 degree ramp, wet tiles (friction 0.3), 250 N side push, 8 cm bump, cobblestones, S-turn | no falls |
| 230 m mixed route with a driver | completed, ended 0.1-0.6 m off the line |
| Starter evaluator, flat and uneven batteries | no falls in 58 runs |

## Known limits

- Drifts with the stick held straight and no steering at high speed; a driver keeps it on line.
- Weak turn response at speed; no response to sideways or on-the-spot turn commands.
- Narrow stairs (8 cm rise, 20 cm treads) are not climbed.
- Hard stops from about 4.6 m/s: the front knees brush the ground briefly.
- Fails the suite's torque-time rule; the falls and self-collision column is what the leaderboard ranks on.

## Alternatives (`alternatives/`)

| File | Full stick | Measured |
|---|---|---|
| `deploy_gatepass_cap3.1_wheelkd0.35.yaml` | about 3 m/s | passed the suite gate on the flat, uneven and stairs sweeps, the 25 degree slope and both standing dashes (100 m in 35.3 s) |
| `deploy_fastest_cap6.5_wheelkd0.6.yaml` | about 6.2 m/s mean, 6.3 peak | standing dash: no fall, no self-collision, but leaves the lane at 94 m |

## Training code (`training_code/`)

The code of the training run that produced `final.pt` (job 1106), as it was submitted to the GPU runner. Start with
`training_code/START_HERE.md`; the run entry point is `training_code/run_job.sh`. Job 1106 continued from the
checkpoint of an earlier run (job 1103) and `final.pt` is its stage 0, iteration 1250 checkpoint, exported by the
run's own judge.

Environment and command used for job 1106 (one GPU):

```bash
uv venv -q --python 3.12 .venv && uv pip install -q --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 && uv pip install -q --python .venv/bin/python jax==0.12.0.1 jaxlib==0.12.0.1 jax-cuda12-plugin==0.12.0.1 jax-cuda12-pjrt==0.12.0.1 mujoco>=4.0.0 mujoco-mjx>=4.0.0 numpy==2.5.4 PyYAML cma imageio imageio-ffmpeg pillow scipy matplotlib
ITERS=7000 BUDGET_H=14 ENVS=8192 STAGES=1:2000,2:5000 bash run_job.sh
```

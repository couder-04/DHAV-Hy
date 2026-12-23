# emin_job: DHAV-Hy round 6 training jobs

Six ready-to-queue training experiments for the DHAV-Hy wheeled quadruped (xTerra, xfarm v1.2.2 benchmark).
Each folder under `experiments/` is a complete `xterra` experiment: card, plan, training code, entry script and the
warm-start checkpoint (round 4 policy r8, iteration 1000).

Every job: **16000 bots in parallel, up to 1500 PPO iterations**, no time limit, warm start from r8.
Every 100th checkpoint is saved as it appears to `checkpoints/<tag>_model_<k>.pt` in the job's output (weights only, about 3 MB,
no optimizer state), with a `.log` beside it holding the last 150 lines of the training log at that point, so it comes back even if the in-loop judge fails or the job is stopped. Round 6's first run (8192 bots,
6 h limit) returned nothing because the judge failed and the checkpoints were deleted at the end.

| Experiment | Aim | Settings on top of r8's round 4 setup |
|---|---|---|
| `dhav-r6-x-gate` | xfarm score: pass the torque gate | commands up to 4.5 m/s, wheel target cap 36 rad/s, wheel torque reserve 1.0, leg reserve 0.3, relative tracking 2.0, lane 0.1, farm grounds (flat 0.5, grass 0.2, bumps 5 cm 0.2, bumps 10 cm 0.1) |
| `dhav-r6-x-gate-c2` | cap sensitivity | same, wheel cap 34 rad/s |
| `dhav-r6-x-gate-flat` | terrain effect | same as x-gate, on round 4's ground (flat 0.7, rough 0.3) |
| `dhav-r6-s-f11` | raw 6 m/s dash | r8's 6-8 m/s commands, CPG frequency x1.1, no gate terms |
| `dhav-r6-s-f12` | raw 6 m/s dash | CPG frequency x1.2 (flight-phase gait) |
| `dhav-r6-s-f12-loose` | raw 6 m/s dash | s-f12 with gait weight 0.5 |

The maths and the evidence behind these settings are in `round6_plan.md`.

## Run one

Needs the xfarm-cli (`xterra`) and GPU_Runner set up (see the xfarm-cli README), and a clone of the xfarm repo.

```bash
cp -r experiments/dhav-r6-x-gate ~/xfarm/experiments/
cd ~/xfarm
xterra train card dhav-r6-x-gate                                      # is the card complete?
xterra train run dhav-r6-x-gate --server rudra --plan-only            # fit, time, server
xterra train run dhav-r6-x-gate --server rudra --yes                  # push the job
```

Do not use `--now` (it starts the job from the bridge machine). The plan says the job needs about 20 GiB of GPU
memory and about 8 h at 16000 bots and 1500 iterations. The Rudra account allows 10 jobs at a time (shared by the
team); if it is full the job waits, or you can pass `--server a100` when that server has memory free.

## What a job does

`run_dhav.py` starts the training in `dark/` (mjlab / mujoco-warp, rsl_rl PPO, MLP 512-256-128) from the warm start.
`plan.json` sets the settings (`envs`, `max_iters`, `limit_h`, per-job `DARK_*` overrides) and the stop-loss
(mean reward negative for 100 iterations after iteration 150, or mean episode length under 375 steps).
Checkpoints every 100 iterations; an xfarm judge on `dash_standing`, `top_speed_fine` and `cmd_sweep_flat` every 300.

## Not verified

- Passing the xfarm torque gate. A zero-training test of r8 with the wheel cap still failed most trials.
- The 20 GiB memory and 8 h figures are the CLI's estimates, not measured at 16000 bots.
- The packaged code on the server's Python/mjlab, and the robot assets on the server (not included here).
  Robot meshes and URDF/XML files are deliberately not in this repository.

# Single-network training bundle

One plain network: 600 observations in, 16 joint commands out, 50 Hz, no memory, no switching, no hand-written rules at deploy.
This bundle continues training the fastest base we have, and teaches that one network the things that were failing. It is a training
bundle, **not a policy certified to meet any target**. The last step tells you plainly what the best network it found passes and fails.

## Where the base network stands (measured, simulation only)

Base: `sprint/pipeline/recovery_assets/d2m_model_1500.pt` (the stride network after 3,000 PPO iterations in total).

| Test | Base network on its own |
|---|---|
| Repo-like 100 m dash (standalone MuJoCo) | 5.63 m/s mean, 6.07 peak, no fall |
| Suite standing 100 m dash, full stick, 12 seeds | all 12 cross, about 17 s, 6.05 mean, 6.44 peak |
| Stop after the line (suite) | falls in 11 to 12 of 12 runs, and the torque rule is broken (0.4 to 0.5 s) |
| `farm_speed` (five surfaces, a driver steering the lane) | no score: 14 of 15 runs left the lane, because it does not follow turn commands at sprint speed |
| Suite gate | fails without the low-speed network (torque above 80% for over 0.1 s at commands 2.75 to 3.5) |

## What the training changes

All of it is in `sprint/pipeline/final_plan.py` and the opt-in switches in `sprint/constants.py`.

- **A lane-keeping driver in 60% of the sprint episodes** (`SPRINT_DRIVER_PROB`): the same rule the `farm_speed` score uses, plus a slow wander of its
  target line, so the network meets turn commands at 5 to 6.5 m/s and has to follow them.
- **Distillation of the low-speed network** (`DISTILL_COEF`, teacher `sprint/h100/g3_low.pt`): below 4.02 m/s, and only where the robot really is that slow,
  the single network copies the teacher's action, so no gearbox is needed at deploy. The teacher runs once per rollout on the CPU for a bounded set of samples
  (running it inside every GPU minibatch took minutes per iteration). The copy is released where PPO finds clearly better actions, and its weight fades over each stage.
- **A second teacher: the starting network itself**, frozen. It is copied on settled straight sprints so the base speed is not lost while the new skills are learned.
- **A wheel-braking bound of about 5.7 m/s^2** (`WHEEL_BRAKE_LIMIT` 0.2), in training and in the export, and a body-pitch penalty while stopping: a robot this shape
  pitches over above about 7.5 m/s^2 of braking.
- **Stops, downshifts and turns during sprints** (`SPRINT_TRANSITION_PROB` 0.2 to 0.4), with a wheel-braking bound and a stop-motion penalty.
- **No lane termination in training** (`SPRINT_LANE_HALF_WIDTH` 0). With it on, half of all sprint episodes ended for drift and learning stopped.
- Friction 0.45 to 1.0, lateral pushes, bumps and curbs in the later stages, stairs at low commands.

## Run it

Use a new unpacked folder, Python 3.12, and exactly one GPU you are allowed to use.

```bash
bash sprint/pipeline/SETUP_RECOVERY.sh                       # creates .venv_recovery (installs torch, jax, mujoco)
.venv_recovery/bin/python sprint/pipeline/run_final.py --out sprint/pipeline/out/my_run      # plan only, nothing starts
CUDA_VISIBLE_DEVICES=0 .venv_recovery/bin/python -u sprint/pipeline/run_final.py \
    --go --envs 8192 --iterations 7000 --out sprint/pipeline/out/my_run
```

`--smoke-only` runs every check and 20 real PPO iterations, then stops. `--workers N` sets the CPU processes used for evaluation.
The launcher needs about 17 GB of free VRAM for 8,192 robots (9 GB for 4,096). It will not start on a busy card and never stops another process.

With `--go` it runs, in order: the self-test (gait, export, environment, PPO, the driver, the distillation layout), the recovery tests, a checkpoint
preflight, 20 smoke iterations, then **7,000 PPO iterations in three stages (1,000 / 4,000 / 2,000)** with a checkpoint every 250.
It blocks the long run if the smoke test shows non-finite numbers, more than half the sprint episodes failing, or a cruise speed under 3.5 m/s.
Time, measured on the 2,000-iteration test of this same recipe (8,192 robots, a 20 GB slice of an H100): stage 0 about 13 seconds per iteration and stages 1 and 2 about 26 seconds
(stage 1 runs twice as slow as stage 0; the cause is not isolated). A full 7,000 iterations is therefore well over a day on a slice that size; a full A100 should be faster by an
amount I have not measured (1.5 to 3 times is my guess). Use `--hours H` to cap training: when the budget is reached the current stage is stopped, the checkpoints saved so far
(every 125 iterations) are judged, and `report.txt` is written. Without `--hours` the budget is 36 hours.

```bash
CUDA_VISIBLE_DEVICES=0 .venv_recovery/bin/python -u sprint/pipeline/run_final.py \
    --go --envs 8192 --iterations 7000 --hours 20 --workers 16 --out sprint/pipeline/out/my_run
```

What the 2,000-iteration test of this recipe showed at iteration 1,285 (stage 1 of 3, simulation only): sprint falls under 1%, top speed about 5.7 m/s, the standing 100 m dash at 6.07 m/s
mean but a lane exit at 72 m, no yaw response to turn commands at sprint speed, pushes of 1.5 and above tip it, and the critic error stays very large (about 1,000). Treat the long run as an
experiment, not a sure improvement.

## What you get at the end

`<out>/final_eval/final/final.pt` with `deploy.yaml`, `deploy_stick6.5.yaml` and `report.txt`. Every saved checkpoint is screened on the repo-like dash; the best few
and the stage endpoints are judged **as the single network they are** on:

- A: 12 full-stick suite dashes (all cross, no fall, torque run at most 0.1 s, drift within 2.5 m)
- B: the repo-like 100 m dash (finishes, no fall, end drift within 2.5 m)
- C: the repo's own evaluator at 3, 4, 5 and 6.5 m/s (no falls)
- D: the suite gate with `deploy.yaml`
- then the `farm_speed` score on the winner

`report.txt` says `ALL RULES PASSED`, or `BEST AVAILABLE, NOT ALL RULES PASSED. Failed: ...`, with every number. Always read it before using the file.

## Limits

- Everything is simulation. Nothing here has run on hardware.
- There is no guarantee the long run reaches 5.4 m/s mean together with a clean stop, a `farm_speed` score and a gate pass. Stairs above 10 cm, pushes and steep
  ramps at sprint speed are not claimed.
- `sprint/gearbox2.py` and `sprint/headinghold3.py` are kept only as an optional fallback (a switch between two networks, and a heading hold with one remembered
  number). Use them only if the rules you are held to allow that. They are not used by the training.
- Nothing in this bundle deletes files or touches other processes. A failed launch needs a new output folder.

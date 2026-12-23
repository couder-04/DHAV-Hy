# Wheeled-legged quadruped robot: six RMA locomotion policies

Trained reinforcement-learning policies for a wheeled-legged quadruped robot (4 legs with driven wheels, 16 actuated joints),
together with everything needed to **use, view, re-evaluate and retrain** them on another laptop or GPU.

* All policies are *blind* (no camera): they use the gyro, the gravity direction, joint encoders, their own last actions and the
  velocity command (vx, vy, yaw rate), over a 25-step history. They are **RMA** policies: a base policy plus an adaptation module that
  works out the robot's and terrain's properties from that history.
* Each folder in `models/` holds a TorchScript `final.pt` that runs standalone, plus the `deploy.yaml` contract the evaluator reads.
* A detailed, readable report with every number below is in [`report/report.pdf`](report/report.pdf).

> **Not trained for stairs.** Stair climbing was deliberately left out of training. Stair scenes are reported separately and excluded
> from the numbers on this page.
> **Status:** none of the six models passes the official gate completely (the gate fails if a motor is above 80 % of its available torque for more than 0.1 s, among other rules). See "Limitations".

## The six models

<!-- SUMMARY:BEGIN -->
| model | suite score | gate failures (no stairs, no dash) | falls (no stairs) | leg contacts (no stairs) | self-collision time (s) | peak speed (m/s) |
|---|---|---|---|---|---|---|
| `r10k_it399` | 61.3 | 6 | 0 | 0 steps | 0.0 | 2.95 |
| `r10j_it499` | 64.6 | 9 | 0 | 0 steps | 0.0 | 3.06 |
| `c4_r0` | 68.6 | 29 | 0 | 0 steps | 0.0 | 3.31 |
| `r10e_it499` | 65.6 | 9 | 0 | 0 steps | 0.0 | 3.05 |
| `d1_r0` | 64.8 | 15 | 0 | 0 steps | 0.0 | 3.16 |
| `r10b_it400` | 62.1 | 17 | 4 | 82 steps | 2.4 | 2.99 |
<!-- SUMMARY:END -->

Scored with the official evaluation suite `envsuite` v1.2.2 (commit pinned in `tools/setup_envsuite.sh`), commands up to 3.5 m/s.
"Gate failures" counts the suite's gate reasons outside the stair scenes and outside the 100 m dash scenes.
"Peak speed" is the highest instantaneous forward speed reached in any non-stair scene (not the "max reliable speed" the suite also reports).

| model | what it is | sim2real training |
|---|---|---|
| `r10k_it399` | Newest. Full sim2real set, sharper straight-line heading penalty. Fewest gate failures of the models trained on every factor. | all modelled factors |
| `r10j_it499` | Full sim2real set + low-speed tracking + trot-pattern rewards. Fastest of the full sim2real models. | all modelled factors |
| `c4_r0` | Earlier model: highest raw score, fastest peak speed, but many motor-torque gate failures. | standard randomisation only |
| `r10e_it499` | `d1_r0` plus heading-drift and torque-margin rewards and sensor biases; no actuator/drag realism. | partial |
| `d1_r0` | `c4_r0` retrained with the full benchmark randomisation (friction, delays, joint friction/damping, link mass, ...). | benchmark randomisation |
| `r10b_it400` | Early full-factor model (400 iterations) with weaker self-collision settings: the only one with falls and leg contacts. | all modelled factors |

Details, lineage and the per-factor sim2real table are in the report.

## Repository layout

```
models/<name>/       final.pt (TorchScript policy), deploy.yaml, agent.yaml, env.yaml, spec.json (training settings); SHA256SUMS
warmstarts/          the phase-1 checkpoints each training stage starts from (so one stage can be retrained alone)
recipes/             one script per model that re-runs its training chain; recipes/stages/*.json = exact settings of each stage
xterra_loco/, rma6/  the training code (mjlab task definitions, rewards, domain randomisation, RMA runner, CPG gait prior)
scripts/             train_rma9.py, train_rma10.py (phase 1), train_rma*_phase2.py (adaptation), export_rma_torchscript.py, suite_cand.py
analysis/            policy wrapper used by the TorchScript export
tools/               live_viewer.py, evaluate.sh, setup_envsuite.sh, extract_metrics.py, torque_attribution.py, build_summary.py
results/<name>/      official suite output (suite_results.json), metrics.json, torque_attribution.json, sim2real sweep (real_bench.json)
report/              report.tex, figures, report.pdf
```

## Quick start

Requirements: Linux, Python 3.12, an NVIDIA GPU for training (8 GB is enough; the viewer and evaluation run on CPU).

```bash
# 1. environment (uv recommended)
uv sync                                  # installs mjlab 1.5.3, torch, tensorboard from uv.lock/pyproject.toml
source .venv/bin/activate                # or use the python of any env that has the requirements
# 2. the official evaluation suite (read-only clone, pinned commit)
bash tools/setup_envsuite.sh
uv pip install -e environments
```

If `uv sync` pulls a PyTorch build that does not match your CUDA driver, install torch from <https://pytorch.org> first. `requirements.txt` lists the exact versions used.

### Watch and drive a model (live viewer)

```bash
python tools/live_viewer.py                       # opens r10k_it399
python tools/live_viewer.py --model c4_r0 --env stress_obstacle
python tools/live_viewer.py --headless --all      # no window: scripted drive of every model
```

Click the window, then **Up/Down** change forward speed (10 % of the limit per press), **Left/Right** turn, **`,` `.`** move sideways,
**Space** stops, **Home** resets, **N / B** switch to the next/previous model. Limits default to vx 6 m/s, vy 1 m/s, yaw 1.5 rad/s (override with
`--vx-max` etc.). The policies were trained for commands up to about 3.5 m/s; faster commands are out of range and may make the robot fall.
`python -m envsuite list` shows the available terrains/scenarios for `--env`.

### Re-score a model (about 20 minutes on 6 CPU cores)

```bash
bash tools/evaluate.sh models/r10k_it399/final.pt out/r10k            # official score, gate, falls, contacts
bash tools/evaluate.sh models/r10k_it399/final.pt out/r10k_real real  # sim2real factor sweeps (30 factors)
```

## Retraining

Training settings were: PPO (rsl_rl), 2048 parallel robots, 24 steps per iteration, 5 epochs / 8 minibatches, adaptive learning rate
(start 1.5e-4 or 3e-4, see the recipes), entropy 0.003 to 0.006, 25-step observation history. On an RTX 5050 Laptop GPU (8 GB) one phase-1 iteration takes about 2 s, so a
400 to 1500 iteration stage takes 12 to 45 minutes. Phase 2 (adaptation, 300 iterations, 512 robots) takes 10 to 70 minutes.

```bash
bash recipes/r10k_it399.sh          # last stage only, starting from the shipped warm start (about 12 min + phase 2 + export + suite)
bash recipes/r10k_it399.sh full     # the whole chain from d1_full_dr (several hours)
NUM_ENVS=1024 bash recipes/r10k_it399.sh   # smaller GPU
```

Each recipe: phase-1 PPO stage(s) -> phase-2 adaptation -> TorchScript export (soft-start ramp off) -> official suite run. The result lands in
`runs/<name>/export/final.pt` with the suite output in `runs/<name>/suite/`. Environment knobs for each stage are in `recipes/stages/<stage>.json`
(`R9_*`, `R10_*` variables; `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rma10_env_cfg.py` documents the `R10_*` ones).

**Reproducibility notes.** Training is stochastic and the suite scores differ by a few points between reruns; a retrained model will not be bit-identical.
Phase 2 occasionally hangs on some machines (the reference runs saw one hang in many); if `runs/<name>/phase2.log` stops updating for 7+ minutes, kill and rerun it.
`r10b_it400` was taken from a run planned for 1800 iterations and stopped when `model_400.pt` was written; the recipe does the same.
The `c1_selfcoll` stage starts from `warmstarts/rma4_stability_2000_it1999.pt`, an earlier model (RMA4 stability run) that is shipped here as a checkpoint only; its own training code is not re-run.

## Limitations (short version; the report has the details)

* None passes the gate. The common cause is **wheel-motor torque** staying above 80 % of what the motor can deliver for more than 0.1 s: at speeds above about 2 to 2.5 m/s on uneven ground, on obstacles, or with a payload.
* No policy uses a trot. They drive mostly by rolling on the wheels.
* Not trained for stairs.
* Not modelled in training: simulator timestep, solver iterations and tyre softness (they cannot be randomised per robot in mjlab), command jitter, frame drop and control-rate jitter, battery sag.
* `r10b_it400` has leg contacts and falls; do not use it where that matters.

## Licence

Code: Apache-2.0 (see `LICENSE`, `NOTICE`, `licenses/`). The robot description in `xterra_loco/mjlab/assets/dhav1w/` has its own, narrower licence
(see `NOTICE`); check it before making this repository public. The evaluation suite is cloned from <https://github.com/energy-dust/environments> and keeps its own licence;
nothing in this repository modifies or pushes to it. The live viewer adapts the keyboard/telemetry logic of the `xfarm teleop` tool (MIT).

# Wheel-legged robot: RMA locomotion policy ("auto8, iteration 1200")

A trained RMA (rapid motor adaptation) velocity-tracking policy for a wheel-legged quadruped,
with everything needed to evaluate it, view it live, and retrain it from the shipped checkpoints.

- Trained with PPO in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo-Warp) under full domain randomisation.
- Takes a body-frame command `(vx, vy, wz)` plus a held pose command, history of 25 observations, 16 joint actions
  (hip / thigh / calf / wheel per leg).
- Strongest on **lateral (sideways) control** and yaw; forward speed saturates near 2.5 m/s; it does **not** climb stairs
  (see [Limitations](#limitations)).

## Velocity tracking

Measured in CPU MuJoCo with `scripts/eval_policy_dhav1w.py` (8 s flat / 6 s uneven rollouts, first 2-2.5 s discarded).
Top row: measured vs commanded velocity (grey = perfect). Bottom row: RMS tracking error.

### Flat ground

![Flat ground velocity tracking](results/flat/tracking.png)

| Axis | Command to measured (mean) | Error RMS |
|---|---|---|
| Forward vx (m/s) | -2 to -2.21, -1 to -1.01, -0.5 to -0.45, 0.5 to 0.44, 1 to 1.00, 1.5 to 1.49, 2 to 1.95, 2.5 to 2.30, 3 to 2.53 | 0.00-0.06 up to 2 m/s, 0.20 at 2.5, 0.47 at 3 |
| Lateral vy (m/s) | -1.5 to -1.62, -1 to -1.01, -0.5 to -0.45, 0.5 to 0.48, 1 to 1.03, 1.5 to 1.57 | 0.03-0.13 |
| Yaw wz (rad/s) | -2 to -1.93, -1.5 to -1.46, -1 to -0.90, -0.5 to -0.30, 0.5 to 0.29, 1 to 0.84, 1.5 to 1.39, 2 to 2.02 | 0.05-0.24 (worst at +-0.5) |

All 41 flat runs stayed upright.

### Uneven ground

![Uneven ground velocity tracking](results/uneven/tracking.png)

| Axis | Command to measured (mean) | Error RMS |
|---|---|---|
| Forward vx (m/s) | -1.5 to -1.57, -0.5 to -0.46, 0.5 to 0.42, 1 to 0.94, 1.5 to 1.42, 2 to 1.83 | 0.05-0.18 |
| Lateral vy (m/s) | -1 to -1.00, -0.5 to -0.44, 0.5 to 0.48, 1 to 1.00 | 0.05-0.09 |
| Yaw wz (rad/s) | -1.5 to -1.46, -0.5 to -0.28, 0.5 to 0.35, 1.5 to 1.39 | 0.05-0.23 |

All 17 uneven runs stayed upright. Lateral tracking is essentially unchanged from flat ground.

Full figure sets (torque, effort, stability, survival, ground reaction force, wheel, smoothness) are in
`results/flat/`, `results/uneven/` and `results/all_terrains/` (flat + uneven + stairs together, with `runs.csv`).

**Reading these plots honestly.** Forward tracking is good below ~2 m/s and then saturates. Low-rate yaw
(+-0.5 rad/s) under-turns by about 40 %. The 0.5 m/s forward command reads 12 % low (a 10 % window would fail it).

## Quick start

Requirements: Linux, Python >= 3.11, a CUDA GPU for training (evaluation runs on CPU).

```bash
git clone <this repo> && cd thou_shall_move_laterally
python -m venv .venv && source .venv/bin/activate
# install torch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt     # mjlab 1.5.3, mujoco 3.10.0, mujoco-warp, rsl-rl-lib 5.4.0, ...
pip install -e .
```

### Evaluate the shipped policy

```bash
# flat ground, full command grid, writes figures + CSVs to analysis/hs_dhav1w/<run>/flat
bash scripts/eval_hs_dhav1w.sh policy/auto8_it1200/final.pt
# + terrain pass (flat / uneven / stairs)
TERRAIN=1 bash scripts/eval_hs_dhav1w.sh policy/auto8_it1200/final.pt

# uneven ground only
python scripts/eval_policy_dhav1w.py --policy policy/auto8_it1200/final.pt --terrain uneven \
  --axes forward lateral yaw --vx -1.5 -0.5 0 0.5 1 1.5 2 --vy -1 -0.5 0 0.5 1 --wz -1.5 -0.5 0 0.5 1.5 \
  --duration 6 --transient 2 --out analysis/uneven

# benchmark-style gate (63 cases: sweep, terrain, payload, friction, pushes, delays, hardware gaps)
python scripts/gate_score.py --policy policy/auto8_it1200/final.pt --out analysis/gate --workers 8
```

### Drive it live with the keyboard

```bash
python scripts/live_cmd_viewer.py        # click the viewer window first
```

| Key | Command |
|---|---|
| Up / Down | forward / backward vx +-0.25 m/s |
| Left / Right | lateral vy +-0.25 m/s (Left = +vy) |
| `,` / `.` | yaw rate wz +-0.25 rad/s |
| Backspace | zero all commands |

Commands clip to vx +-3.5, vy +-1.0, wz +-1.5. Flat floor only. On Wayland the passive viewer can close itself; run with
`PYGLFW_LIBRARY_VARIANT=x11 env -u WAYLAND_DISPLAY python scripts/live_cmd_viewer.py`.
To watch the evaluation grid live instead: `VIEWER=1 TERRAIN=1 bash scripts/eval_hs_dhav1w.sh policy/auto8_it1200/final.pt`.

## Retrain

The policy comes from a warm-started chain of four PPO stages. Each stage changes the task knobs (environment
variables `R7_*` / `R9_*`, see `configs/*.json` and the RMA9 environment config `rma9_env_cfg.py`) and warm-starts from the last.

| Stage | Warm start | Iterations | What it adds |
|---|---|---|---|
| base `rma4_2000` | (shipped checkpoint) | 2000 | RMA base policy (phase 1 + adaptation) |
| `c1_selfcoll` | base | 1500 | self-collision sensor, penalty and termination; lateral/yaw command mix |
| `c2_strong` | c1 | 800 | hard no-leg-crossing, track-width reward |
| `c4_lateral` | c2 | 1000 | vy reward x3, general-command-heavy mix, more entropy |
| `auto8` | c4 | 2250 | full benchmark domain randomisation (`R9_DR=1`), yaw x2.5, low-speed commands |

Shipped checkpoints are in `checkpoints/`, so you can start at any stage.

```bash
bash reproduce.sh              # whole chain, each stage warm-starts from the one you just trained
bash reproduce.sh auto8        # only the last stage, warm-starting from the shipped c4 checkpoint
```

`reproduce.sh` calls `scripts/run_stage.py configs/<stage>.json`, which runs phase 1 (PPO), phase 2 (adaptation
module), and exports a TorchScript policy to `stages/<name>/export/final.pt`. The last stage then keeps **iteration 1200**
and runs the gate scorer on it. Phase-1 runs go to `logs/`. Training took roughly 3-4 GPU-hours in total on an RTX 5050 laptop GPU
(2048 environments, from run timestamps).

To pick a different checkpoint of a run (see late-training drift below), use
`python scripts/ckpt_sweep.py --phase1_dir logs/.../<run> --iters 1000 1200 1500 --spec configs/auto8.json --name auto8`.

### What `auto8` was trained against (`R9_DR=1`)

Payload -1..12 kg, CoM offsets, supply voltage 0.85-1.05, torque constant 0.9-1.1, kp 0.9-1.1, kd 0.75-1.25, command delay
(legs 0-40 ms, wheels 0-20 ms), observation delay 0-20 ms, friction 0.04-1.5, pushes up to 1.2 m/s every 1-1.5 s,
joint friction / damping / rotor inertia, link mass, wheel radius, rolling resistance (emulated as wheel-joint friction),
terrain roughness 0.5-10 cm, slopes to 26.7 deg. Self-collision and leg-crossing are hard terminations.

## Repository layout

```
policy/auto8_it1200/   deployable TorchScript policy (final.pt) + deploy.yaml, env.yaml, agent.yaml, spec.json, MODEL_CARD.md, gate results
checkpoints/           phase-1 checkpoints of every stage in the chain (7 MB each)
configs/               per-stage training configs (env knobs, iterations, learning rate, warm start)
xterra_loco/           mjlab task definitions, rewards, observations, domain randomisation, robot asset
rma6/                  CPG / action-term helpers used by the RMA9 task
scripts/               train, evaluate, gate, export, live viewer, scene builders
third_party/envsuite/  minimal organiser-suite package needed by the TorchScript export (MIT)
results/               flat / uneven / all-terrain figures and CSVs, gate summary
reproduce.sh           chain runner
```

## Limitations

- **Stairs: not climbed.** The robot stands at the first 8 cm step. Lateral +1.0 on stairs fell once in the terrain pass.
- **Forward speed saturates near 2.4-2.5 m/s**; commands of 3-7 m/s are survivable but not followed.
- **Low-rate yaw (+-0.5 rad/s) under-turns by about 40 %**, and forward 0.5 m/s reads 12 % low.
- **Late-training drift.** Final checkpoints of long runs were worse than middle ones in every run. The shipped policy is
  auto8 **iteration 1200** (0/63 gate failures, 10/10 sideways+yaw commands tracked); iterations 1500 and 1800 scored
  worse (`results/sweep_auto8.md`). The intermediate phase-1 checkpoint at iteration 1200 was not kept, only the exported
  policy; `checkpoints/auto8_model_2249.pt` is the end of the run. Retraining will not reproduce the policy bit for bit
  (GPU nondeterminism, different RNG), so sweep checkpoints and pick by the gate score.
- All results are simulation only; nothing here has been run on hardware.
- Details of how the policy was judged are in `results/RESULTS.md`; the policy contract and training summary are in `MODEL_CARD.md`.

## Licensing

Code is Apache-2.0 (`LICENSE`), with third-party notices in `licenses/`. **The robot description (MJCF, meshes, URDF)
in the robot asset directory named in `NOTICE` is NOT Apache-2.0.** It is licensed for non-commercial research and
education or the associated competition only, and may be redistributed only as part of a derived repository with its own
`LICENSE` and the repository `NOTICE` kept unmodified. Read that directory's `LICENSE` and `NOTICE` before publishing or
reusing this repository. Do not publish it publicly if you are not entitled to redistribute the asset.
`third_party/envsuite/` carries its own MIT licence.

# train_fast — DHAV-Hy round 6 `s-f12` speed policy

A wheel-legged locomotion policy for the DHAV robot (4 legs × hip/thigh/calf + wheel, 16 actions), trained for top speed with a CPG-driven flight-phase gait, and its full test on the `**farm_speed` reference suite (release 3, 30 environments)**.

| | |
|---|---|
| Policy | [`policy/final.pt`](policy/final.pt) (TorchScript, 1.5 MB) + [`policy/deploy.yaml`](policy/deploy.yaml) |
| SHA-1 of `final.pt` | `b0749591d2983153952de53bb23d916346bcf346` |
| Training run | `dhav-r6-s-f12` / `20261115-222105`, stage `s-f12-b`, best checkpoint at iteration **1600** |
| Test | `envsuite 1.2.2` reference score, `farm_speed@3`, scoring `scoring_v2.md`, plain MuJoCo on CPU |

## Headline

| Metric | Result |
|---|---|
| **farm_speed score** | **86.08** |
| **Suite v1.2.2 score** | **55.97** |
| **Gate** | ❌ **FAIL** (robust speed 0.0 and self-collision 12.5 s) |
| 100 m on flat ground (`course_flat`) | **17.60 s** (≈ 5.7 m/s average, 3/3 runs) |
| 100 m standing dash (`dash_standing`, scored) | not awarded: 17.64 s in 1 run, the other 2 left the lane |
| Top speed on flat ground | 4.42 m/s nominal (`top_speed_fine`), peak 5.98 m/s in the dash |
| Survival (all runs) | 89.6 % |
| Falls | 56 (48 in scored environments + 8 in `stress_stairs`) |

## Domain scores

Each domain is scored 0–1.

| Domain | Score |
|---|---|
| Speed | **0.000** |
| Tracking | 0.769 |
| Controllability | 0.539 |
| Stability | 0.873 |
| Efficiency | 0.698 |
| Self-collision | **0.000** |
| Robustness | 0.399 |

## Raw metrics

| Metric | Value |
|---|---|
| Average speed | 2.047 m/s |
| Nominal top speed | 4.420 m/s |
| Robust speed / max reliable speed | 0.0 / 0.0 m/s |
| Speed tracking RMSE (vx / vy) | 0.143 / 0.120 m/s |
| Yaw-rate tracking RMSE | 0.603 rad/s |
| Yaw drift / lateral drift | 0.86° / 2.37 m |
| Cost of transport | 0.433 |
| Survival rate | 0.896 |
| Push survival | 0.60 |
| Self-collision time | 12.54 s |
| Degradation under stress | 0.201 |
| Hardware load | 1.213 |
| Scored points | 537 |

## 100 m dash

Every 100 m course was run 3 times, commanded at 5.0 m/s.

| Course | 100 m time | Runs finished | Notes |
|---|---|---|---|
| `course_flat` | **17.60 s** | 3/3 | reaches 5 m/s in about 1.2 s |
| `course_marble` | 17.88 s | 3/3 | |
| `course_grass` | 21.12 s | 3/3 | |
| `course_bumps_5cm` | 23.48 s | 3/3 | |
| `course_bumps_10cm` | 27.97 s | 3/3 | |
| `dash_standing` | 17.64 s (run 1 only) | 1/3 | runs 2 and 3 left the lane at 2.5 m sideways drift |
| `dash_standing_payload` | — | 0/3 | about 5.4 m/s, all 3 runs left the lane after about 77 m |

The dash runs at 5.8–6.0 m/s. All of its failures are sideways drift, always to the same side, not falls.

## Results per environment

The score is the per-environment score out of 100. `stress_drop` and `stress_stairs` are pass/fail tests. "Best mean vx" is the highest average forward speed of any run. CoT is the mean cost of transport.

| Environment | Score | Survived | Best mean vx (m/s) | CoT | How runs ended |
|---|---|---|---|---|---|
| `cmd_sweep_flat` | 20.7 | 90/123 (73%) | 3.08 | 0.73 | timeout 90, tilt 33 |
| `composite_60s` | 58.1 | 2/3 (67%) | 2.08 | 0.40 | completed 2, base_height 1 |
| `course_bumps_10cm` | 62.2 | 3/3 (100%) | 3.65 | 0.89 | completed 3 |
| `course_bumps_5cm` | 72.7 | 3/3 (100%) | 4.34 | 0.75 | completed 3 |
| `course_flat` | 83.0 | 3/3 (100%) | 5.86 | 0.49 | completed 3 |
| `course_grass` | 77.6 | 3/3 (100%) | 4.88 | 0.64 | completed 3 |
| `course_marble` | 82.2 | 3/3 (100%) | 5.82 | 0.48 | completed 3 |
| `cross_slope_5deg` | 25.7 | 0/3 (0%) | 1.97 | 0.67 | off_course 3 |
| `dash_standing` | 3.0 | 1/3 (33%) | 5.85 | 0.50 | lane_exit 2, completed 1 |
| `dash_standing_payload` | 2.6 | 0/3 (0%) | 5.38 | 0.40 | lane_exit 3 |
| `hard_stop_flat` | 55.8 | 3/3 (100%) | 0.29 | 0.61 | timeout 3 |
| `stress_cmd_delay` | 68.3 | 15/15 (100%) | 2.22 | 0.48 | timeout 15 |
| `stress_drop` | ❌ fail (passed up to 0.2) | 12/15 (80%) | 4.33 | 0.48 | timeout 12, tilt 3 |
| `stress_friction` | 73.3 | 15/15 (100%) | 2.07 | 0.44 | timeout 15 |
| `stress_kp` | 76.0 | 9/9 (100%) | 2.06 | 0.42 | timeout 9 |
| `stress_kt` | 76.3 | 9/9 (100%) | 2.05 | 0.45 | timeout 9 |
| `stress_obs_delay` | 69.6 | 9/9 (100%) | 2.25 | 0.47 | timeout 9 |
| `stress_obstacle` | 36.8 | 9/12 (75%) | 2.04 | 0.67 | timeout 9, tilt 3 |
| `stress_payload_com` | 77.2 | 24/24 (100%) | 2.19 | 0.32 | timeout 24 |
| `stress_payload_mass` | 77.0 | 15/15 (100%) | 2.14 | 0.33 | timeout 15 |
| `stress_push` | 38.8 | 9/15 (60%) | 2.08 | 0.57 | timeout 9, tilt 6 |
| `stress_rolling` | 76.2 | 12/12 (100%) | 2.04 | 0.45 | timeout 12 |
| `stress_slope` | 21.3 | 9/12 (75%) | 2.04 | 1.01 | timeout 9, tilt 3 |
| `stress_stairs` | ❌ fail (8 falls) | 4/12 (33%) | 2.05 | 1.63 | tilt 8, timeout 4 |
| `stress_voltage` | 76.8 | 12/12 (100%) | 2.04 | 0.42 | timeout 12 |
| `terrain_sweep_flat` | 66.5 | 51/51 (100%) | 4.80 | 0.49 | timeout 51 |
| `terrain_sweep_stairs` | 29.7 | 49/51 (96%) | 4.02 | 1.01 | timeout 49, tilt 2 |
| `terrain_sweep_uneven` | 46.6 | 51/51 (100%) | 3.73 | 0.79 | timeout 51 |
| `top_speed_fine` | 63.6 | 63/63 (100%) | 4.42 | 0.49 | timeout 63 |
| `turn_at_speed` | 49.4 | 9/9 (100%) | 4.53 | 0.49 | timeout 9 |

### Strengths and weaknesses

- **Strong:** steady running. All flat, grass, marble and bump courses finish every run at up to 5.9 m/s. Payload, friction, voltage, motor-gain, rolling and delay stress tests survive 100 %.
- **Weak, and why the gate fails:**
  - **Speed scores 0.** The policy falls under pushes (60 % survival), drops, stairs and slopes, so there is no speed it can hold reliably.
  - **Self-collision scores 0.** Almost all 12.5 s of self-collision happens in `cmd_sweep_flat`, at certain command combinations.
  - **Heading at speed.** Both standing-start dashes leave the lane at about 2.5 m sideways drift, and `cross_slope_5deg` runs off course in all 3 runs.

## Plots

| Forward velocity, `course_flat` | Forward velocity, `dash_standing` |
|---|---|
| ![course_flat](results/farm_speed/plots/course_flat_s0/01_forward_velocity.png) | ![dash_standing](results/farm_speed/plots/dash_standing_s0/01_forward_velocity.png) |

| Training rewards | Training speed |
|---|---|
| ![rewards](training/plots/rewards.png) | ![speed](training/plots/speed.png) |

Each environment has 10 plots in `results/farm_speed/plots/<environment>_s0/`: forward velocity, roll/pitch, support margin, torque heatmap, wheel slip, contact force, power/CoT, reward terms, leg joints and velocity estimate.

## Training

| | |
|---|---|
| Policy | DHAV-Hy round 6 `s-f12`: CPG frequency ×1.2 (duty about 0.25, 3.7 Hz), the flight-phase gait the leg model needs for 6 m/s |
| Network | MLP 512-256-128 ELU actor and critic, inside the CPG feed-forward wrapper; the network outputs a residual on the CPG leg trajectory |
| Warm start | round 8 checkpoint at iteration 1000 (`r8_1000.pt`) |
| Simulator | mjlab (MuJoCo Warp) |
| Algorithm | PPO (rsl_rl): clip 0.2, value loss 1.0, entropy 0.01, adaptive LR 1e-3 (desired KL 0.01), γ 0.99, λ 0.95, 5 epochs × 8 mini-batches, 24 steps/env |
| Environments | 16,000 parallel robots |
| Commanded speed | 5.0 m/s (target 6.0 m/s) |
| Hardware | PARAM Rudra, 2 × A100 80 GB, two tracks in parallel (`s-f12` and `s-f12-b`) |
| Wall time | 6.06 h job (3.47 h training per track), peak VRAM 39.7 GB |
| Selection | MuJoCo judge every 100 iterations and xfarm judge every 300; the lowest judge score `S` wins |
| Stop | `s-f12-b` stopped at iteration 3100 with no gain since 1600; that best checkpoint was exported as `final.pt` |

### Training judge, stage `s-f12-b`

`S` is the training judge score, where lower is better. `T` is the 100 m dash time in the training judge. "xfarm" is the score on the quick xfarm judge (dash, top speed and command sweep), which ran every 300 iterations.

| Iteration | Hours | S | T (s) | v (m/s) | Drift | xfarm | xfarm dash (s) |
|---|---|---|---|---|---|---|---|
| 100 | 0.16 | 24.66 | 21.77 | 4.74 | -0.9 | | |
| 600 | 0.80 | 52.15 | 20.85 | 4.98 | -0.3 | 41.6 | 17.74 |
| 1200 | 1.47 | 45.86 | 20.73 | 5.00 | -1.5 | 62.4 | 18.00 |
| 1500 | 1.80 | 57.27 | 20.33 | 5.11 | -4.3 | 52.6 | 17.38 |
| **1600** | **1.82** | **23.78** | **20.66** | **5.01** | **-0.7** | | |
| 2800 | 3.14 | 24.06 | 20.55 | 5.06 | -1.1 | | |
| 3100 | 3.47 | 32.90 | 22.24 | 4.66 | -2.8 | | |

The full curve for both tracks is in [`training/progress.jsonl`](training/progress.jsonl).

At the end of training, the training pipeline ran the full suite once on this checkpoint. That was suite v1.2.2's older 23-environment set, before `farm_speed` release 3. It scored **53.93** with 45 falls ([`training/run/runs/dhav-r6-s-f12/20261115-222105/s-f12-b/final/xfarm_full/`](training/run/runs/dhav-r6-s-f12/20261115-222105/s-f12-b/final/xfarm_full/)), in line with the 55.97 above.

## Everything in this repo

| What | Where |
|---|---|
| Deployable policy (TorchScript actor) | [`policy/final.pt`](policy/final.pt), [`policy/deploy.yaml`](policy/deploy.yaml), [`policy/agent.yaml`](policy/agent.yaml) |
| Full training checkpoint (actor, critic, optimizer), stage `s-f12-b` best | [`training/run/runs/dhav-r6-s-f12/20261115-222105/s-f12-b/best.pt`](training/run/runs/dhav-r6-s-f12/20261115-222105/s-f12-b/best.pt) |
| Sibling track `s-f12` (CPG ×1.2, best at iteration 1100) | [`training/run/runs/dhav-r6-s-f12/20261115-222105/best.pt`](training/run/runs/dhav-r6-s-f12/20261115-222105/best.pt), `final/` |
| Complete training source as run on the cluster: launcher, experiment, `dark` controller library, mjlab task, DHAV robot assets (URDF, MJCF, meshes), round 8 warm start `r8_1000.pt` | [`training/source/`](training/source/) |
| Complete training output: judge metrics, `metrics.jsonl`, `checkpoints.csv`, saturation report, stage logs, plots, docs, parameters, training-time full-suite results | [`training/run/`](training/run/) |
| Training job: card, sbatch script, run script, full `train.log`, slurm log, GPU usage every minute, result | [`training/job/`](training/job/) |
| Quick-read copies of the training docs, parameters, experiment config and curves | [`training/`](training/) top level |
| farm_speed test results: summary, every trial, per-environment details, 10 plots per environment | [`results/farm_speed/`](results/farm_speed/) |
| farm_speed test job: card, sbatch script, run script, `train.log`, full reference log, slurm log, GPU usage | [`results/farm_speed/job/`](results/farm_speed/job/) |
| Test bundle: `run_test.sh` and the exact `envsuite` (farm_speed release 3) used | [`results/farm_speed/test_bundle/`](results/farm_speed/test_bundle/) |
| GPU screen logs (quick GPU check, stopped before it finished; not part of the score) | [`results/farm_speed/gpu_screen_stopped/`](results/farm_speed/gpu_screen_stopped/) |
| Earlier test attempts that failed: `xterra_1175` (`python` missing on H100) and `xterra_1177` (server's envsuite lacked 2 environments), plus their cards | [`results/earlier_attempts/`](results/earlier_attempts/) |
| Per-step logs of every reference trial (`logs/<scenario>_s<seed>.npz`, 400 MB) | release [`farm_speed-reference-v1`](https://github.com/energy-dust/train_fast/releases/tag/farm_speed-reference-v1) (too big for git) |

Paths on the cluster are written as `~` and the account name as `<user>`.

## Reproduce the test

With `envsuite` 1.2.2 or later, which has `farm_speed` release 3 (30 environments), and the robot assets in `DHAV_ASSETS_DIR`:

```bash
PYTHONPATH=results/farm_speed/test_bundle python -m envsuite run --policy policy/final.pt --deploy policy/deploy.yaml \
  --farm farm_speed --no-video --workers 24 --plots first --out results/farm_speed
```

It takes about 9 minutes on 24 CPU cores. Putting the bundled `envsuite` on `PYTHONPATH` guarantees the same 30 environments. The robot assets are in `training/source/experiments/dhav-r6-s-f12/dark/xterra_loco/mjlab/assets/dhav1w/`.

## Reproduce the training

```bash
cd training/source
python train_job.py dhav-r6-s-f12      # 2 GPUs, 16,000 robots, about 3.5 h per track on 2 × A100
```

The job ran with `XTERRA_OUT` pointing at the output folder. [`training/job/run.sh`](training/job/run.sh) shows the exact environment.

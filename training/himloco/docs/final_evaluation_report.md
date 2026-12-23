# Final evaluation report — DHAV-Hy high-speed policy

**Date:** 2026-11-04
**Hardware:** 1× NVIDIA GeForce RTX 5050 Laptop (8 GB), CUDA 13.2
**Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`
**Run:** `hs_scratch_1024_20261104_191226`
**Packaged checkpoint:** `submission/final.pt` = `model_400.pt`

## Executive summary

The run completed 2000 iterations with 1024 parallel environments in about
42m44s. The policy did **not** converge. It stays essentially stationary at
every commanded speed, saturates its action clips, and settles into a collapsed
pose (~0.13 m base height vs the 0.44049 m nominal stance). It does not fall
over within the 8 s evaluation windows (0/41 falls), but it does not locomote.

On the available local proxies, the performance score is effectively zero.
The official hidden simulation evaluator is not distributed; the published
score split is 25% hidden simulation, 60% real 100 m dash, 5% novelty
presentation, and 10% technical report.

## Training

| Item | Value |
|---|---|
| Environments | 1024 |
| Iterations | 2000 |
| Steps per iteration | 24 |
| Total environment steps | 49,152,000 |
| Wall clock | 42m44s (~1.3 s/iteration) |
| Seed | 42 |
| Algorithm | HIMPPO (rsl-rl-lib 5.4.0) |
| Actor | HIM estimator 360→256→128→19 + actor MLP 79→256→128→16, ELU |
| Critic | MLP 414→512→256→128→1, ELU |

### Training-curve evidence of stagnation

| Metric | Iter 0 | Iter 400 | Iter 1999 |
|---|---:|---:|---:|
| Mean reward | -1.3 | -174 | -297 |
| Episode length | 12 | 545 | 527 (max 1400) |
| Speed cap | 0.5 | 0.5 | 0.5 |
| `rel_err_ema_x` | 1.00 | 1.04 | 1.01 |
| `speed_pass_count` | 0 | 0 | 0 |
| Action std | 1.01 | 1.11 | 1.40 |
| `action_rate` reward term | -0.03 | -3.5 | -8.1 |

The reward improved until roughly iteration 400 and then degraded. The speed
curriculum never advanced past its 0.5 m/s floor.

## Checkpoint comparison

Short forward sweep (`vx = -0.5, 0.0, 0.5, 1.0`, 6 s each, 2 s transient):

| Checkpoint | `vx_err_rms` | `track_lin_exp` | Observation |
|---|---:|---:|---|
| `model_400` | 0.50486 | 0.43785 | Marginal best; raw actions least saturated |
| `model_1000` | 0.50487 | 0.43780 | Rollout byte-identical to 1500/1999 |
| `model_1500` | 0.50487 | 0.43780 | Rollout byte-identical to 1000/1999 |
| `model_1999` | 0.50487 | 0.43780 | Rollout byte-identical to 1000/1500 |

Although the weights differ substantially, `model_1000`, `model_1500`, and
`model_1999` all produce actions that clip to the same per-joint targets, so
their simulated rollouts are identical to within measurement tolerance.
`model_400` is selected for submission because it is marginally the least
degenerate checkpoint and has the best mean reward of the candidates.

## Flat command battery

Full flat sweep: 41 commands, 8 s each, 2.5 s transient discarded. Source:
`analysis/hs_dhav1w/2026-11-04_19-12-30_hs_scratch_1024_20261104_191226/model_400/flat/summary.csv`.

| Metric | Value |
|---|---:|
| Runs | 41 |
| Falls | 0 |
| `vx_err_rms` | 0.34976 m/s |
| `yaw_err_rms` | 0.33437 rad/s |
| `track_lin_exp` | 0.6711 |
| `alive_frac` | 1.00 |
| `height_err_rms` | 0.31349 m |
| `progress_m` | -0.05066 m |
| `leg_tau_mean` | 53.328 |
| `wheel_tau_mean` | 2.599 |
| `wheel_speed_mean` | 36.645 |
| `cot` | nan |

The reported height error implies a steady-state base height of roughly
0.127 m, far below the nominal 0.44049 m. The robot is not standing.

## GPU speed sweep

Local GPU sweep (`scripts/mjlab/eval_speed_sweep.py`, 128 envs, mild-rough
play terrain). Source: `analysis/compare/speed_sweep_400.log`.

| cmd vx | achieved mean vx | p50 | p90 | err_mean | reach ≥90% | fell frac |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | -0.011 | -0.01 | 0.00 | 0.514 | 0.003 | 0.000 |
| 1.0 | -0.012 | -0.01 | 0.00 | 1.012 | 0.000 | 0.001 |
| 1.5 | -0.015 | -0.01 | 0.00 | 1.515 | 0.000 | 0.002 |
| 2.0 | -0.014 | -0.01 | 0.00 | 2.014 | 0.000 | 0.001 |
| 2.5 | -0.030 | -0.02 | 0.07 | 2.530 | 0.000 | 0.098 |
| 3.0 | -0.014 | -0.02 | 0.00 | 3.014 | 0.000 | 0.001 |

Torque saturation across the sweep: mean `|tau|/cap = 0.76`; 75% of samples
had at least one joint above 90% of its cap; p99 worst joint was 1.00. Wheel
speed was ~40 rad/s. This is a saturated, stationary policy.

## Live viewer

`model_400` was played live through
`scripts/eval_policy_dhav1w.py --viewer` at commands `vx = 0.0` and `0.5`.
Both rollouts completed without termination but showed the collapsed,
non-locomoting behaviour described above. Outputs:
`analysis/viewer/runs.csv`, `analysis/viewer/summary.csv`.

## Root-cause diagnosis

1. **Terrain curriculum froze at level 0.** `terrain_level_mean = 0` for the
   whole run, because the robot did not make the progress needed to promote.
2. **The speed cap is gated by terrain.** The allowed speed is
   `x_min + (x_max - x_min) * terrain_fraction`; at terrain level 0 it is
   pinned to `x_min = 0.5 m/s`.
3. **Tracking never met the promotion threshold.** Promotion requires
   `rel_err_ema_x < 0.10` for several consecutive measurements. The observed
   relative error stayed near 1.0, above even the 0.30 regression threshold, so
   the cap never advanced and could regress only to its 0.5 m/s floor.
4. **The policy collapsed into saturation.** Action-rate and smoothness
   penalties grew while the action standard deviation rose from 1.01 to 1.40.
   The actor converged to large, command-insensitive outputs that clip to the
   same targets, which is why late checkpoints produce identical rollouts.
5. **Interface gap.** The registered task builds a HIM actor whose MLP input is
   `60 + 19 = 79`, but the shipped evaluator reconstructed a stock MLP with a
   360-d input and rejected the checkpoint. The HIM-aware loader added in
   `scripts/sim2sim_mujoco_dhav1w.py` resolves this for local evaluation.

## Submission artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `submission/final.pt` | HIM actor-critic, iteration 400 | `ce1312c3574527d9a4e1d9dbf51ce770fcdc16f8c86e56ff8b636b503118b722` |
| `submission/deploy.yaml` | action/observation/gain contract | `e92744b0e2029d8aa691649650bd11a19817b005c75b554c8ed9be7c7d69a691` |
| `submission/agent.yaml` | runner config and HIM classes | `88918cb7031e4124d75d8c892a2c57e8d0279403dd76e19a89305a227e837bcc` |

## Reproduction

```bash
# Evaluate the packaged policy
scripts/eval_hs_dhav1w.sh submission/final.pt

# Local GPU speed sweep
python scripts/mjlab/eval_speed_sweep.py \
  xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 \
  submission/final.pt --device cuda:0 --num-envs 128

# Training run
NUM_ENVS=1024 MAX_ITER=2000 scripts/train_hs_dhav1w.sh
```

## Conclusion

The submission is complete and reproducible, but the policy is not usable for
the challenge's speed objective. Further training is required (the README
indicates far more than 2000 iterations from scratch, plus a curriculum that
can actually advance). This checkpoint is packaged to satisfy the submission
contract and to document the current state honestly.

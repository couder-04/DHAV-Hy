# Reproduction Scripts — Single-Network Policy (`768-512-256` ELU MLP)

This directory contains the complete, self-contained training, export, and evaluation pipeline used to produce `../submission/final.pt` and `../submission/final_weights.pt`.

## Pipeline Overview

1. **`collect_dagger.py` + `dual_teacher.py` + `wheel_physics.py`**
   - Collects zero-fall, zero-self-contact trajectories in `0.5 ms` RK4 CPU MuJoCo with cylindrical wheels (`r = 0.086 m`, `condim = 6`), randomized across `32–36 rad/s` actual max wheel speed (50% XML viscous damping / 50% lower motor `v_nl`), flipped dyno braking curves, and 50/50 clean-vs-noisy observations.
2. **`train_mlp.py` + `mirror.py`**
   - Trains a single stateless `768-512-256` ELU MLP (`600 → 16`) with left-right mirror symmetry regularization (`sym_coef = 0.07`), observation-normalization folding, and bit-identical export verification.
3. **`ppo_safety.py`**
   - Fine-tunes the unfolded Stage-1 student via CPU-parallel MuJoCo PPO (`30` iterations, `96` episodes/iter, `5`-iter critic warmup, `kl_coef = 0.85` with `2×` KL freeze on flat sprints, `sym_coef = 0.06`, and `-50` hard termination on any fall or self-contact via `SelfContactProbe`).
4. **`strip_policy.py` + `build_r7d_router.py`**
   - Strips debug metadata from the unfolded TorchScript MLP and wraps it with the lightweight `R7d` gravity/wobble command-shaping guard (`final.pt` + `final_weights.pt`), verifying `0.0` numerical parity.
5. **`eval_corners.py`**
   - Evaluates the final policy across all 3 `official_bench` wheel corners (`vnl_33`, `damp_33`, `base_40`).

## Usage

```bash
pip install -r requirements.txt

# Set paths to the robot simulation repository & teacher checkpoints
export REPO_ROOT=/path/to/workspace
export FAST_TEACHER=/path/to/fast_teacher.pt
export STAB_TEACHER=/path/to/stability_teacher.pt
export DEPLOY_YAML=../submission/deploy.yaml

bash run_pipeline.sh
```

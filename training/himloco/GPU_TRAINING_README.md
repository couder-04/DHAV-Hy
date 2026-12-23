# Agent instructions: local GPU training

Use this guide when an agent is asked to train the DHAV-1W high speed policy
on a local NVIDIA GPU. The required run uses **4,096 parallel environments**
for **2,000 iterations**.

## Before training

1. Work from the repository root and check `git status`. Preserve existing user
   changes and choose a unique run name so this run does not overwrite another.
2. Use the project's Python environment. The supported setup is Python 3.12.
   Install a CUDA-enabled PyTorch build that matches the local NVIDIA driver,
   then install the remaining pinned requirements without replacing that Torch
   build:

   ```bash
   python -m pip install -e . --no-deps
   sed '/^[[:space:]]*torch==/d' requirements.txt > /tmp/himloco-requirements-no-torch.txt
   python -m pip install -r /tmp/himloco-requirements-no-torch.txt
   ```

3. Confirm that PyTorch sees the GPU and that the task dependencies import:

   ```bash
   nvidia-smi
   python -c 'import torch, mujoco, mjlab, xterra_loco; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)'
   ```

   If CUDA is unavailable, stop and report the environment issue. Do not silently
   switch this run to CPU.

## Run the requested training job

From the repository root, launch:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 \
  --num_envs 4096 \
  --device cuda:0 \
  --max_iterations 2000 \
  --save_interval 25 \
  --experiment_name mjlab/dhav1w/highspeed_local \
  --run_name local_gpu_4096_2000 \
  --logger tensorboard \
  --headless
```

The task collects 24 steps per environment per iteration: 98,304 transitions
per iteration and 196,608,000 transitions over the full run. This starts a new
training run; do not add `--resume` unless continuation was explicitly
requested.

If the GPU runs out of memory, stop and report the GPU model, available VRAM,
and error. Keep `--num_envs 4096` unless the user approves a different count.

## Checkpoints and monitoring

The trainer saves checkpoints every 25 iterations under
`logs/him_rsl_rl/mjlab/dhav1w/phase1/`. The run directory includes its timestamp
and `local_gpu_4096_2000` name. It also contains `params/deploy.yaml` and
`params/agent.yaml`; keep these with the checkpoint from that same run.

Monitor training in another terminal with:

```bash
tensorboard --logdir logs/
```

Watch iteration progress, mean reward, mean episode length, value loss, and
`nonfinite_update_skips`. The environment and PPO code warn about non-finite
observations/rewards and skip bad PPO minibatches. If those warnings or skipped
updates persist, stop the run and report the log instead of treating it as a
successful training result.

After iteration 2,000 completes, report the run directory, final checkpoint
path, and whether the run finished without CUDA out-of-memory or persistent
non-finite warnings. Do not copy a checkpoint into `submission/` unless asked.

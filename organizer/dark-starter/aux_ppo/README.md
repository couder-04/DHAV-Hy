# Aux-PPO training code

Architecture, environment and training code of `submission/final.pt`. It trains in its own MJX environment.

Setup (Python 3.12, one NVIDIA GPU): install torch for your CUDA version, then `pip install -r requirements.txt`.
Run from this folder with `ROBOT_ROOT` set to the repository root.

## Reproducing the policy

Base policy: `checkpoints/model_1600.pt`.

1. Slope stage, result `checkpoints/ft_a_700.pt`. Use this code with `terrain.py` stairs replaced by the
   original curbs and platforms, uniform terrain types, and slow stairs commands removed from `env.py`:

       python train.py --num_envs 8192 --max_iterations 9000 --run_name ft_a --warm_start checkpoints/model_1600.pt \
         --anchor_path checkpoints/model_1600.pt --anchor_coef 1.0 --level_start 0.2 --save_interval 100 --seed 11

2. Stairs stage, result `submission/final_weights.pt` at iteration 1700:

       python train.py --num_envs 8192 --max_iterations 9000 --run_name ft_e --warm_start checkpoints/ft_a_700.pt \
         --anchor_path checkpoints/model_1600.pt --anchor_coef 0.5 --level_start 0.2 --save_interval 100 --seed 15

3. Export:

       python -c "import export; export.export('../submission/final_weights.pt', 'out')"

Both fine-tune stages use learning rate 1e-4 and keep the exploration noise of their starting checkpoint.
Training runs against the 40 rad/s motor curve and a 38 rad/s wheel clip in `constants.py`, a conservative
setting. `deploy.yaml` declares the robot's 45 rad/s no-load speed and a 40 rad/s wheel clip.

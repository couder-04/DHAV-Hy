"""Live MuJoCo viewer for Part C wheeled Go1 policy."""
from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from go1rl.wheeled_env import Go1WheeledEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts_partc/go1_wheeled_ppo.zip")
    p.add_argument("--stats", default="artifacts_partc/vecnormalize_wheeled.pkl")
    p.add_argument("--vx", type=float, default=1.2)
    p.add_argument("--seconds", type=float, default=18.0)
    args = p.parse_args()

    env = Go1WheeledEnv(max_episode_s=max(args.seconds + 2, 20), target_vx=args.vx)
    vec = DummyVecEnv([lambda: env])
    vec = VecNormalize.load(args.stats, vec)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(args.model, device="cpu")

    obs, _ = env.reset()
    env.command_vx = args.vx
    info = {}
    start = time.time()

    print(f"Wheeled viewer: command_vx={args.vx:.2f} m/s. Close the window to stop.")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running() and time.time() - start < args.seconds:
            env.command_vx = args.vx
            normalized = vec.normalize_obs(obs.reshape(1, -1))
            action, _ = model.predict(normalized, deterministic=True)
            obs, _, terminated, truncated, info = env.step(np.asarray(action).reshape(-1))
            if terminated or truncated:
                obs, _ = env.reset()
                env.command_vx = args.vx

            with viewer.lock():
                viewer.sync()
            time.sleep(max(0.0, env.policy_dt - 0.001))

    print(
        f"Done. final_x={env.data.qpos[0]:.2f} "
        f"speed={info.get('forward_speed', float('nan')):.2f} "
        f"upright={info.get('upright', float('nan')):.2f}"
    )
    vec.close()


if __name__ == "__main__":
    main()

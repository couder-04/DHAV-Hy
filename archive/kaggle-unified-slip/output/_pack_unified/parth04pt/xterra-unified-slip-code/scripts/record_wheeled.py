"""Record wheeled Go1 rolling forward for Part C video."""
from __future__ import annotations
import argparse
from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from go1rl.wheeled_env import Go1WheeledEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts_partc/go1_wheeled_ppo.zip")
    p.add_argument("--stats", default="artifacts_partc/vecnormalize_wheeled.pkl")
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--out", default="artifacts_partc/demo_wheeled_forward.mp4")
    p.add_argument("--vx", type=float, default=1.2)
    args = p.parse_args()

    env = Go1WheeledEnv(max_episode_s=args.seconds + 2, target_vx=args.vx)
    vec = DummyVecEnv([lambda: env])
    vec = VecNormalize.load(args.stats, vec)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(args.model, device="cpu")

    obs, _ = env.reset()
    env.command_vx = args.vx
    renderer = mujoco.Renderer(env.model, 480, 640)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.5
    cam.azimuth = 135
    cam.elevation = -20

    frames = []
    n = int(args.seconds / env.policy_dt)
    for _ in range(n):
        env.command_vx = args.vx
        obs = env._get_obs()
        a, _ = model.predict(vec.normalize_obs(obs.reshape(1, -1)), deterministic=True)
        obs, r, term, trunc, info = env.step(np.asarray(a).reshape(-1))
        cam.lookat[:2] = env.data.qpos[:2]
        cam.lookat[2] = 0.25
        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render().copy())
        if term:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=int(round(1 / env.policy_dt)))
    print(f"Wrote {out} frames={len(frames)} final_x={env.data.qpos[0]:.2f} "
          f"speed={info['forward_speed']:.2f} upright={info['upright']:.2f}")
    vec.close()


if __name__ == "__main__":
    main()

"""Headless MuJoCo demo recorder for B2 (forward / turn / optional push)."""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from go1rl.env import Go1VelocityEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/go1_ppo.zip")
    p.add_argument("--stats", default="artifacts/vecnormalize.pkl")
    p.add_argument("--push", action="store_true")
    p.add_argument("--seconds", type=float, default=18.0)
    p.add_argument("--out", type=str, default="artifacts/demo.mp4")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    args = p.parse_args()

    env = Go1VelocityEnv(push=args.push, max_episode_s=max(args.seconds + 2, 20))
    vec = DummyVecEnv([lambda: env])
    vec = VecNormalize.load(args.stats, vec)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(args.model, env=vec, device="cpu")

    env.reset()
    renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.0, 0.0, 0.25]
    camera.distance = 2.2
    camera.azimuth = 135
    camera.elevation = -20

    command_schedule = [
        (0.0, 0.65, 0.0, 0.0),
        (5.0, 0.45, 0.0, 0.55),
        (10.0, 0.60, 0.0, 0.0),
        (15.0, 0.25, 0.0, -0.5),
    ]

    n_steps = int(args.seconds / env.policy_dt)
    frames = []
    fell = False
    for step in range(n_steps):
        t = step * env.policy_dt
        selected = command_schedule[0]
        for item in command_schedule:
            if t >= item[0]:
                selected = item
        env.command[:] = selected[1:4]

        raw_obs = env._get_obs()
        normalized = vec.normalize_obs(raw_obs.reshape(1, -1))
        action, _ = model.predict(normalized, deterministic=True)
        env.prev_action = np.asarray(action).reshape(-1).copy()
        target = env.home_ctrl + 0.45 * env.prev_action
        env.data.ctrl[:] = np.clip(
            target,
            env.model.actuator_ctrlrange[:, 0],
            env.model.actuator_ctrlrange[:, 1],
        )

        if args.push and 3.0 <= t < 3.10:
            env.data.xfrc_applied[env.trunk_id, 1] = 45.0
        else:
            env.data.xfrc_applied[env.trunk_id, :] = 0.0

        for _ in range(env.frame_skip):
            mujoco.mj_step(env.model, env.data)

        if env.data.qpos[2] < 0.18 or env._upright_score() < 0.45:
            fell = True

        # Track the robot with the camera.
        camera.lookat[:2] = env.data.qpos[:2]
        renderer.update_scene(env.data, camera=camera)
        frames.append(renderer.render().copy())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=int(round(1.0 / env.policy_dt)))
    print(f"Wrote {out} ({len(frames)} frames, fell={fell}, push={args.push})")
    vec.close()


if __name__ == "__main__":
    main()

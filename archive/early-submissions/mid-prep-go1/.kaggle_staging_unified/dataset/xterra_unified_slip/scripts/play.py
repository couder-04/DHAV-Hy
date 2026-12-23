from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from go1rl.env import Go1VelocityEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/go1_ppo.zip")
    p.add_argument("--stats", default="artifacts/vecnormalize.pkl")
    p.add_argument("--push", action="store_true")
    p.add_argument("--seconds", type=float, default=18.0)
    args = p.parse_args()

    env = Go1VelocityEnv(push=args.push, max_episode_s=max(args.seconds + 2, 20))
    vec = DummyVecEnv([lambda: env])
    vec = VecNormalize.load(args.stats, vec)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(args.model, env=vec, device="cpu")

    obs, _ = env.reset()
    start = time.time()
    next_action_time = start
    command_schedule = [
        (0.0, 0.65, 0.0, 0.0),   # forward
        (5.0, 0.45, 0.0, 0.55),  # forward + turn
        (10.0, 0.60, 0.0, 0.0), # forward
        (15.0, 0.25, 0.0, -0.5),
    ]

    print("Viewer controls: close the window to stop. Scripted push:", args.push)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running() and time.time() - start < args.seconds:
            t = time.time() - start
            selected = command_schedule[0]
            for item in command_schedule:
                if t >= item[0]:
                    selected = item
            env.command[:] = selected[1:4]

            if time.time() >= next_action_time:
                raw_obs = env._get_obs()
                normalized = vec.normalize_obs(raw_obs.reshape(1, -1))
                action, _ = model.predict(normalized, deterministic=True)
                env.prev_action = np.asarray(action).reshape(-1).copy()
                target = env.home_ctrl + 0.45 * env.prev_action
                env.data.ctrl[:] = np.clip(
                    target, env.model.actuator_ctrlrange[:, 0],
                    env.model.actuator_ctrlrange[:, 1]
                )
                next_action_time += env.policy_dt

            if args.push and 3.0 <= t < 3.10:
                env.data.xfrc_applied[env.trunk_id, 1] = 45.0
            else:
                env.data.xfrc_applied[env.trunk_id, :] = 0.0

            for _ in range(env.frame_skip):
                mujoco.mj_step(env.model, env.data)

            with viewer.lock():
                viewer.sync()
            time.sleep(max(0.0, env.policy_dt - 0.001))

    vec.close()


if __name__ == "__main__":
    main()

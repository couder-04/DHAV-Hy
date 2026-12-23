"""Headless recorder for the unified slip-aware student policy."""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from go1rl.cts import StudentObsWrapper
from go1rl.unified_slip_env import Go1UnifiedSlipEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", default="artifacts_unified_slip/unified_slip_student.zip"
    )
    p.add_argument(
        "--stats", default="artifacts_unified_slip/vecnormalize_student.pkl"
    )
    p.add_argument("--seconds", type=float, default=14.0)
    p.add_argument(
        "--out",
        default="../videos/demo_unified_slip.mp4",
    )
    p.add_argument("--vx", type=float, default=0.8)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--low-mu", action="store_true")
    p.add_argument("--push", action="store_true")
    args = p.parse_args()

    raw = Go1UnifiedSlipEnv(
        max_episode_s=max(args.seconds + 2.0, 20.0),
        domain_rand=False,
        privileged=False,
        vx_range=(-2.0, 2.0),
        vy_range=(0.0, 0.0),
        yaw_range=(-1.2, 1.2),
        random_push_prob=0.0,
    )
    env = StudentObsWrapper(raw)

    # VecNormalize only for observation normalization helper.
    vec = DummyVecEnv(
        [
            lambda: StudentObsWrapper(
                Go1UnifiedSlipEnv(domain_rand=False, privileged=False)
            )
        ]
    )
    vec = VecNormalize.load(args.stats, vec)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(args.model, device="cpu")

    obs, _ = env.reset()
    if args.low_mu:
        raw.friction_scale = 0.40
        raw.model.geom_friction[:, 0] = raw._nom_geom_friction[:, 0] * 0.40
        mujoco.mj_setConst(raw.model, raw.data)

    # Forward → gentle turn → forward again (policy tracks ~0.8–1.1 m/s well).
    schedule = [
        (0.0, args.vx, 0.0, 0.0),
        (5.0, args.vx * 0.85, 0.0, 0.45),
        (9.0, args.vx, 0.0, 0.0),
        (11.5, args.vx * 0.7, 0.0, -0.40),
    ]

    renderer = mujoco.Renderer(raw.model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.6
    cam.azimuth = 135
    cam.elevation = -22

    n_steps = int(args.seconds / raw.policy_dt)
    frames = []
    fell = False
    info: dict = {}
    push_start = int(3.5 / raw.policy_dt)
    push_end = push_start + max(1, raw._push_duration_steps)

    for step in range(n_steps):
        t = step * raw.policy_dt
        selected = schedule[0]
        for item in schedule:
            if t >= item[0]:
                selected = item
        raw.set_command(selected[1], selected[2], selected[3])

        if args.push and push_start <= step < push_end:
            raw.data.xfrc_applied[raw.trunk_id, 1] = 35.0
        else:
            raw.data.xfrc_applied[raw.trunk_id, :] = 0.0

        normalized = vec.normalize_obs(obs.reshape(1, -1))
        action, _ = model.predict(normalized, deterministic=True)
        obs, _, terminated, truncated, info = env.step(np.asarray(action).reshape(-1))
        if terminated:
            fell = True

        cam.lookat[:2] = raw.data.qpos[:2]
        cam.lookat[2] = 0.28
        renderer.update_scene(raw.data, camera=cam)
        frames.append(renderer.render().copy())
        if terminated or truncated:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = int(round(1.0 / raw.policy_dt))
    imageio.mimsave(out, frames, fps=fps)
    print(
        f"Wrote {out.resolve()} frames={len(frames)} fps={fps} fell={fell} "
        f"final_x={raw.data.qpos[0]:.2f} "
        f"speed={info.get('forward_speed', float('nan')):.2f} "
        f"slip={info.get('mean_slip', float('nan')):.2f} "
        f"upright={info.get('upright', float('nan')):.2f}"
    )
    env.close()
    vec.close()


if __name__ == "__main__":
    main()

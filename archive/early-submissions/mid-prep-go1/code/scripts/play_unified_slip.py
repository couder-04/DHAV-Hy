"""Live MuJoCo viewer for the unified slip-aware student policy.

Keyboard (focus the MuJoCo window):
  Up / W      +forward speed
  Down / S    -forward speed (or reverse)
  Left / A    +yaw left
  Right / D   +yaw right
  Space       stop (vx=0, yaw=0)
  [ / ]       smaller / larger speed step
  R           reset robot
  P           lateral push impulse
  Q / Esc     quit (or close the window)
"""
from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from go1rl.cts import StudentObsWrapper
from go1rl.unified_slip_env import Go1UnifiedSlipEnv

# GLFW keycodes (mujoco viewer passes these to key_callback).
KEY_SPACE = 32
KEY_A = 65
KEY_D = 68
KEY_P = 80
KEY_Q = 81
KEY_R = 82
KEY_S = 83
KEY_W = 87
KEY_ESCAPE = 256
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_DOWN = 264
KEY_UP = 265
KEY_LEFT_BRACKET = 91
KEY_RIGHT_BRACKET = 93


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="artifacts_unified_slip/unified_slip_student.zip")
    p.add_argument(
        "--stats", default="artifacts_unified_slip/vecnormalize_student.pkl"
    )
    p.add_argument("--vx", type=float, default=0.6, help="Initial forward command (m/s)")
    p.add_argument("--yaw", type=float, default=0.0, help="Initial yaw command (rad/s)")
    p.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="Auto-quit after N seconds (0 = run until window closes)",
    )
    p.add_argument("--vx-max", type=float, default=2.0)
    p.add_argument("--yaw-max", type=float, default=1.2)
    p.add_argument("--push", action="store_true", help="Apply a mid-run lateral push once")
    p.add_argument(
        "--low-mu",
        action="store_true",
        help="Force low friction (slip patch) for the demo",
    )
    args = p.parse_args()

    cmd = {"vx": float(args.vx), "vy": 0.0, "yaw": float(args.yaw)}
    step_vx = 0.10
    step_yaw = 0.10
    quit_flag = {"stop": False}
    want_reset = {"flag": False}
    want_push = {"flag": False}

    def on_key(keycode: int):
        nonlocal step_vx, step_yaw
        if keycode in (KEY_UP, KEY_W):
            cmd["vx"] = float(np.clip(cmd["vx"] + step_vx, -args.vx_max, args.vx_max))
        elif keycode in (KEY_DOWN, KEY_S):
            cmd["vx"] = float(np.clip(cmd["vx"] - step_vx, -args.vx_max, args.vx_max))
        elif keycode in (KEY_LEFT, KEY_A):
            cmd["yaw"] = float(np.clip(cmd["yaw"] + step_yaw, -args.yaw_max, args.yaw_max))
        elif keycode in (KEY_RIGHT, KEY_D):
            cmd["yaw"] = float(np.clip(cmd["yaw"] - step_yaw, -args.yaw_max, args.yaw_max))
        elif keycode == KEY_SPACE:
            cmd["vx"] = 0.0
            cmd["yaw"] = 0.0
        elif keycode == KEY_LEFT_BRACKET:
            step_vx = max(0.05, step_vx * 0.5)
            step_yaw = max(0.05, step_yaw * 0.5)
            print(f"step_vx={step_vx:.2f} step_yaw={step_yaw:.2f}")
        elif keycode == KEY_RIGHT_BRACKET:
            step_vx = min(0.5, step_vx * 2.0)
            step_yaw = min(0.5, step_yaw * 2.0)
            print(f"step_vx={step_vx:.2f} step_yaw={step_yaw:.2f}")
        elif keycode == KEY_R:
            want_reset["flag"] = True
        elif keycode == KEY_P:
            want_push["flag"] = True
        elif keycode in (KEY_Q, KEY_ESCAPE):
            quit_flag["stop"] = True
        else:
            return
        print(f"cmd  vx={cmd['vx']:+.2f} m/s   yaw={cmd['yaw']:+.2f} rad/s")

    raw = Go1UnifiedSlipEnv(
        max_episode_s=1e9 if args.seconds <= 0 else max(args.seconds + 2.0, 20.0),
        domain_rand=False,
        privileged=False,
        vx_range=(-args.vx_max, args.vx_max),
        vy_range=(0.0, 0.0),
        yaw_range=(-args.yaw_max, args.yaw_max),
    )
    env = StudentObsWrapper(raw)

    vec = DummyVecEnv([lambda: env])
    vec = VecNormalize.load(args.stats, vec)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(args.model, device="cpu")

    obs, _ = env.reset()
    raw.set_command(cmd["vx"], cmd["vy"], cmd["yaw"])
    if args.low_mu:
        raw.friction_scale = 0.40
        raw.model.geom_friction[:, 0] = raw._nom_geom_friction[:, 0] * 0.40
        mujoco.mj_setConst(raw.model, raw.data)

    info: dict = {}
    start = time.time()
    push_step = int(5.0 / raw.policy_dt)
    push_until = -1
    step = 0
    last_print = -1.0

    print(
        "Unified slip viewer — click the MuJoCo window, then use arrow keys / WASD.\n"
        f"  start cmd: vx={cmd['vx']:.2f} yaw={cmd['yaw']:.2f}  "
        f"low_mu={args.low_mu}\n"
        "  Up/Down = speed, Left/Right = yaw, Space = stop, R = reset, P = push, Q = quit"
    )
    with mujoco.viewer.launch_passive(
        raw.model, raw.data, key_callback=on_key
    ) as viewer:
        while viewer.is_running() and not quit_flag["stop"]:
            if args.seconds > 0 and time.time() - start >= args.seconds:
                break

            if want_reset["flag"]:
                obs, _ = env.reset()
                if args.low_mu:
                    raw.friction_scale = 0.40
                    raw.model.geom_friction[:, 0] = raw._nom_geom_friction[:, 0] * 0.40
                    mujoco.mj_setConst(raw.model, raw.data)
                step = 0
                push_until = -1
                raw.data.xfrc_applied[raw.trunk_id, :] = 0.0
                want_reset["flag"] = False

            raw.set_command(cmd["vx"], cmd["vy"], cmd["yaw"])

            if want_push["flag"] or (args.push and step == push_step):
                raw.data.xfrc_applied[raw.trunk_id, 1] = 40.0
                push_until = step + raw._push_duration_steps
                want_push["flag"] = False
            if push_until >= 0 and step >= push_until:
                raw.data.xfrc_applied[raw.trunk_id, :] = 0.0
                push_until = -1

            normalized = vec.normalize_obs(obs.reshape(1, -1))
            action, _ = model.predict(normalized, deterministic=True)
            obs, _, terminated, truncated, info = env.step(
                np.asarray(action).reshape(-1)
            )
            step += 1
            if terminated or truncated:
                obs, _ = env.reset()
                raw.set_command(cmd["vx"], cmd["vy"], cmd["yaw"])
                step = 0
                push_until = -1
                raw.data.xfrc_applied[raw.trunk_id, :] = 0.0

            now = time.time()
            if now - last_print > 1.0:
                last_print = now
                print(
                    f"  live  cmd_vx={cmd['vx']:+.2f}  "
                    f"speed={info.get('forward_speed', 0.0):+.2f}  "
                    f"yaw_rate={info.get('yaw_rate', 0.0):+.2f}  "
                    f"slip={info.get('mean_slip', 0.0):.2f}",
                    end="\r",
                    flush=True,
                )

            with viewer.lock():
                viewer.sync()
            time.sleep(max(0.0, raw.policy_dt - 0.001))

    print()
    print(
        f"Done. x={raw.data.qpos[0]:.2f} "
        f"speed={info.get('forward_speed', float('nan')):.2f} "
        f"slip={info.get('mean_slip', float('nan')):.2f} "
        f"upright={info.get('upright', float('nan')):.2f}"
    )
    vec.close()


if __name__ == "__main__":
    main()

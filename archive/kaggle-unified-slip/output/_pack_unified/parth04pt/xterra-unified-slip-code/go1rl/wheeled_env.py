"""Wheeled quadruped env for Part C: Unitree Go1 + 4 driven foot wheels.

This is a hybrid wheeled-legged platform (legs held in a standing pose;
policy commands wheel angular velocities) — closer to Go2W-style rolling
than a car chassis.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

DEFAULT_MODEL = Path("models/go1_wheeled_scene.xml")


class Go1WheeledEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path: str | None = None,
        max_episode_s: float = 12.0,
        seed: int | None = None,
        target_vx: float = 0.8,
    ):
        super().__init__()
        self.model_path = str(model_path or DEFAULT_MODEL)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(self.model_path)

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        if self.model.nu != 16:
            raise ValueError(f"Expected 16 actuators (12 legs + 4 wheels), got {self.model.nu}")

        # Stiffen leg PD so stance holds while wheels drive.
        for i in range(12):
            self.model.actuator_gainprm[i, 0] = 250.0
            self.model.actuator_biasprm[i, 1] = -250.0

        self.physics_dt = float(self.model.opt.timestep)
        self.frame_skip = max(1, int(round(0.02 / self.physics_dt)))
        self.policy_dt = self.physics_dt * self.frame_skip
        self.max_episode_steps = int(max_episode_s / self.policy_dt)
        self.target_vx = float(target_vx)

        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.home_qpos = self.model.key_qpos[home_id].copy()
        self.home_ctrl = self.model.key_ctrl[home_id].copy()
        self.trunk_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk")

        # Wheel joint qvel addresses (last hinge on each leg).
        self.wheel_qvel_ids = []
        for name in ["FR_wheel_joint", "FL_wheel_joint", "RR_wheel_joint", "RL_wheel_joint"]:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.wheel_qvel_ids.append(int(self.model.jnt_dofadr[jid]))
        self.wheel_qvel_ids = np.asarray(self.wheel_qvel_ids, dtype=np.int32)

        # Obs: lin(3)+ang(3)+grav(3)+12 joint pos rel home legs + 4 wheel rates + cmd = 26
        # Keep compact: lin+ang+grav+wheel rates+cmd = 14
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(14,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        self.step_count = 0
        self.rng = np.random.default_rng(seed)
        self.prev_action = np.zeros(4, dtype=np.float64)
        self.command_vx = self.target_vx

    def _body_rotation(self):
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        return mat.reshape(3, 3)

    def _get_obs(self):
        R = self._body_rotation()
        body_lin = R.T @ self.data.qvel[0:3]
        body_ang = R.T @ self.data.qvel[3:6]
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        wheel_vel = self.data.qvel[self.wheel_qvel_ids]
        return np.concatenate([
            body_lin, body_ang, grav, wheel_vel, [self.command_vx]
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.qpos[0:2] += self.rng.uniform(-0.03, 0.03, size=2)
        self.data.ctrl[:] = self.home_ctrl
        mujoco.mj_forward(self.model, self.data)
        self.command_vx = float(self.rng.uniform(0.35, 1.0))
        self.step_count = 0
        self.prev_action[:] = 0.0
        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).clip(-1.0, 1.0)
        self.prev_action = action.copy()

        # Hold articulated legs at home standing pose; drive the 4 wheels.
        self.data.ctrl[:12] = self.home_ctrl[:12]
        self.data.ctrl[12:] = 10.0 * action  # rad/s

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        R = self._body_rotation()
        body_lin = R.T @ self.data.qvel[0:3]
        body_ang = R.T @ self.data.qvel[3:6]
        upright = float(R[2, 2])
        height = float(self.data.qpos[2])
        vx = float(body_lin[0])
        v_err = vx - self.command_vx

        reward = (
            2.5 * np.exp(-2.0 * v_err * v_err)
            + 1.0 * max(0.0, upright)
            + 0.5
            + 0.1 * max(0.0, vx)
            - 0.02 * float(np.mean(action ** 2))
            - 0.05 * abs(float(body_lin[1]))
            - 0.03 * float(np.sum(body_ang ** 2))
        )
        terminated = bool(height < 0.18 or upright < 0.55 or not np.isfinite(reward))
        truncated = bool(self.step_count >= self.max_episode_steps)
        if terminated:
            reward -= 4.0

        info = {
            "forward_speed": vx,
            "command_vx": self.command_vx,
            "upright": upright,
            "base_height": height,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

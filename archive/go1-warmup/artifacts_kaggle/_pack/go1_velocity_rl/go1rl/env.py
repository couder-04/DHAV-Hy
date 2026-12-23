from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


# scene.xml includes the floor plane; go1.xml alone has no ground contact.
DEFAULT_MODEL = Path("mujoco_menagerie/unitree_go1/scene.xml")


class Go1VelocityEnv(gym.Env):
    """Proprioceptive Go1 velocity tracking in MuJoCo.

    Actions are normalized joint-position offsets around the Go1 home pose.
    One policy action is held for 10 MuJoCo steps (50 Hz policy, 500 Hz physics).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path: str | None = None,
        command_resample_s: float = 2.0,
        max_episode_s: float = 12.0,
        push: bool = False,
        seed: int | None = None,
        # Improvement knobs (safe defaults preserve the original baseline).
        vx_range: tuple[float, float] = (0.25, 0.85),
        vy_range: tuple[float, float] = (-0.20, 0.20),
        yaw_range: tuple[float, float] = (-0.60, 0.60),
        domain_rand: bool = False,
        random_push_prob: float = 0.0,
        random_push_force: tuple[float, float] = (20.0, 55.0),
    ):
        super().__init__()
        self.model_path = str(model_path or DEFAULT_MODEL)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"Go1 model not found at {self.model_path}. Clone "
                "https://github.com/google-deepmind/mujoco_menagerie.git "
                "in the project root."
            )

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.physics_dt = float(self.model.opt.timestep)
        self.frame_skip = max(1, int(round(0.02 / self.physics_dt)))
        self.policy_dt = self.physics_dt * self.frame_skip
        self.max_episode_steps = int(max_episode_s / self.policy_dt)
        self.command_resample_steps = max(1, int(command_resample_s / self.policy_dt))
        self.use_push = push
        self.vx_range = tuple(vx_range)
        self.vy_range = tuple(vy_range)
        self.yaw_range = tuple(yaw_range)
        self.domain_rand = bool(domain_rand)
        self.random_push_prob = float(random_push_prob)
        self.random_push_force = tuple(random_push_force)

        if self.model.nu != 12:
            raise ValueError(f"Expected 12 Go1 position actuators, found {self.model.nu}")
        if self.model.nq < 19 or self.model.nv < 18:
            raise ValueError("Unexpected Go1 free-base model dimensions.")

        # Resolve joint qpos/qvel addresses in actuator order.
        self.joint_ids = self.model.actuator_trnid[:, 0].copy()
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids].copy()
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids].copy()

        home_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "home"
        )
        if home_id < 0:
            raise ValueError("The Go1 model must contain the 'home' keyframe.")
        self.home_qpos = self.model.key_qpos[home_id].copy()
        self.home_ctrl = self.model.key_ctrl[home_id].copy()

        trunk_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk"
        )
        if trunk_id < 0:
            raise ValueError("Could not find Go1 body named 'trunk'.")
        self.trunk_id = trunk_id

        # Cache nominal dynamics so domain randomization can be reset each episode.
        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._nom_actuator_biasprm = self.model.actuator_biasprm.copy()

        # Observation: 3 lin vel + 3 ang vel + 3 projected gravity
        # + 12 joint pos + 12 joint vel + 12 previous action + 3 command = 48.
        obs_dim = 48
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )

        self.command = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(12, dtype=np.float64)
        self.step_count = 0
        self.rng = np.random.default_rng(seed)
        self._push_step = int(3.0 / self.policy_dt)
        self._push_duration_steps = max(1, int(round(0.10 / self.policy_dt)))
        self._push_done = False
        self._rand_push_active = 0
        self._rand_push_vec = np.zeros(3, dtype=np.float64)

    def set_command_ranges(
        self,
        vx_range: tuple[float, float] | None = None,
        vy_range: tuple[float, float] | None = None,
        yaw_range: tuple[float, float] | None = None,
    ):
        """Update command sampling ranges (used by curriculum callbacks)."""
        if vx_range is not None:
            self.vx_range = tuple(vx_range)
        if vy_range is not None:
            self.vy_range = tuple(vy_range)
        if yaw_range is not None:
            self.yaw_range = tuple(yaw_range)

    def _sample_command(self):
        self.command = np.array([
            self.rng.uniform(*self.vx_range),
            self.rng.uniform(*self.vy_range),
            self.rng.uniform(*self.yaw_range),
        ], dtype=np.float64)

    def _apply_domain_randomization(self):
        self.model.body_mass[:] = self._nom_body_mass
        self.model.geom_friction[:] = self._nom_geom_friction
        self.model.actuator_gainprm[:] = self._nom_actuator_gainprm
        self.model.actuator_biasprm[:] = self._nom_actuator_biasprm
        if not self.domain_rand:
            return

        # Mild mass / friction / PD-gain noise for sim-to-real style robustness.
        mass_scale = self.rng.uniform(0.90, 1.10, size=self.model.nbody)
        self.model.body_mass[:] = self._nom_body_mass * mass_scale
        friction_scale = self.rng.uniform(0.80, 1.20)
        self.model.geom_friction[:, 0] = self._nom_geom_friction[:, 0] * friction_scale
        gain_scale = self.rng.uniform(0.85, 1.15, size=self.model.nu)
        self.model.actuator_gainprm[:, 0] = self._nom_actuator_gainprm[:, 0] * gain_scale
        self.model.actuator_biasprm[:, 1] = self._nom_actuator_biasprm[:, 1] * gain_scale
        mujoco.mj_setConst(self.model, self.data)

    def _body_rotation(self):
        quat = self.data.qpos[3:7]  # MuJoCo quaternion order: w, x, y, z
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, quat)
        return mat.reshape(3, 3)

    def _get_obs(self):
        R = self._body_rotation()
        world_lin = self.data.qvel[0:3]
        world_ang = self.data.qvel[3:6]
        body_lin = R.T @ world_lin
        body_ang = R.T @ world_ang
        projected_gravity = R.T @ np.array([0.0, 0.0, -1.0])

        joint_pos = self.data.qpos[self.qpos_ids] - self.home_qpos[self.qpos_ids]
        joint_vel = self.data.qvel[self.qvel_ids]
        obs = np.concatenate([
            body_lin,
            body_ang,
            projected_gravity,
            joint_pos,
            joint_vel,
            self.prev_action,
            self.command,
        ]).astype(np.float32)
        return obs

    def _upright_score(self):
        R = self._body_rotation()
        return float(R[2, 2])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._apply_domain_randomization()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.ctrl[:] = self.home_ctrl
        mujoco.mj_forward(self.model, self.data)

        # Small initial-state perturbations improve robustness without making
        # the first learning stage unnecessarily difficult.
        self.data.qpos[0:2] += self.rng.uniform(-0.03, 0.03, size=2)
        self.data.qpos[3:7] = self.home_qpos[3:7]
        self.data.qpos[self.qpos_ids] += self.rng.normal(0.0, 0.015, size=12)
        self.data.qvel[:] = self.rng.normal(0.0, 0.01, size=self.model.nv)
        self.data.ctrl[:] = self.home_ctrl
        mujoco.mj_forward(self.model, self.data)

        self._sample_command()
        self.prev_action[:] = 0.0
        self.step_count = 0
        self._push_done = False
        self._rand_push_active = 0
        self._rand_push_vec[:] = 0.0
        self._last_action = np.zeros(12, dtype=np.float64)
        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).clip(-1.0, 1.0)
        self.prev_action = action.copy()

        # Scale normalized actions into joint-angle offsets.
        target = self.home_ctrl + 0.45 * action
        # Keep all targets inside actuator control limits.
        for i in range(self.model.nu):
            lo, hi = self.model.actuator_ctrlrange[i]
            target[i] = np.clip(target[i], lo, hi)
        self.data.ctrl[:] = target

        # Optional reproducible lateral impulse for evaluation/demo.
        self.data.xfrc_applied[self.trunk_id, :] = 0.0
        if self.use_push and self._push_step <= self.step_count < self._push_step + self._push_duration_steps:
            self.data.xfrc_applied[self.trunk_id, 1] = 45.0
            self._push_done = True
        elif self.random_push_prob > 0.0:
            if self._rand_push_active > 0:
                self.data.xfrc_applied[self.trunk_id, :3] = self._rand_push_vec
                self._rand_push_active -= 1
                self._push_done = True
            elif self.rng.random() < self.random_push_prob:
                force = self.rng.uniform(*self.random_push_force)
                yaw = self.rng.uniform(0.0, 2.0 * np.pi)
                self._rand_push_vec[:] = [
                    force * np.cos(yaw),
                    force * np.sin(yaw),
                    self.rng.uniform(-5.0, 5.0),
                ]
                self._rand_push_active = self._push_duration_steps
                self.data.xfrc_applied[self.trunk_id, :3] = self._rand_push_vec
                self._push_done = True

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        if self.step_count % self.command_resample_steps == 0:
            self._sample_command()

        R = self._body_rotation()
        body_lin = R.T @ self.data.qvel[0:3]
        body_ang = R.T @ self.data.qvel[3:6]
        upright = float(R[2, 2])

        v_err = body_lin[0] - self.command[0]
        vy_err = body_lin[1] - self.command[1]
        yaw_err = body_ang[2] - self.command[2]

        # Reward terms: command tracking dominates; posture and smoothness
        # discourage exploiting the task by falling or thrashing.
        r_forward = np.exp(-2.0 * v_err * v_err)
        r_lateral = np.exp(-3.0 * vy_err * vy_err)
        r_yaw = np.exp(-1.5 * yaw_err * yaw_err)
        r_upright = max(0.0, upright)
        r_alive = 0.5
        cost_action = 0.015 * float(np.mean(action ** 2))
        cost_smooth = 0.025 * float(np.mean((action - self._last_action) ** 2)) if hasattr(self, "_last_action") else 0.0
        cost_ang = 0.015 * float(np.sum(body_ang ** 2))
        reward = (
            2.0 * r_forward
            + 0.5 * r_lateral
            + 0.6 * r_yaw
            + 0.8 * r_upright
            + r_alive
            - cost_action
            - cost_smooth
            - cost_ang
        )
        self._last_action = action.copy()

        height = float(self.data.qpos[2])
        terminated = bool(height < 0.18 or upright < 0.45 or not np.isfinite(reward))
        truncated = bool(self.step_count >= self.max_episode_steps)
        if terminated:
            reward -= 5.0

        info = {
            "forward_speed": float(body_lin[0]),
            "lateral_speed": float(body_lin[1]),
            "yaw_rate": float(body_ang[2]),
            "command_vx": float(self.command[0]),
            "command_vy": float(self.command[1]),
            "command_yaw": float(self.command[2]),
            "upright": upright,
            "base_height": height,
            "push_applied": self._push_done,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

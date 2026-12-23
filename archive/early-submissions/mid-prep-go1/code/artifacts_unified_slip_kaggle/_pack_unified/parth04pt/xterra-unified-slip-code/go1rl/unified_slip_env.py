"""Unified slip-aware hybrid wheeled-legged Go1 environment.

One policy (16-D: 12 leg offsets + 4 wheel velocities) learns roll / step /
slip recovery / safe speed — no separate mode networks.

Reward:
  R = w1 Rvel + w2 Rstab + w3 Rtraction + w4 Renergy + w5 Rsmooth
plus an optional dash-phase bonus. Yaw commands are gated by forward speed.
Wheel commands are clipped by a torque–speed actuator envelope before
Tao-scale speeds; actuator-aware domain randomization applies at reset.
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

DEFAULT_MODEL = Path("models/go1_wheeled_scene.xml")
WHEEL_RADIUS = 0.055
G = 9.81

# Student obs: lin3 + ang3 + grav3 + 12 joint pos + 12 joint vel
# + 4 wheel rates + 16 prev action + 3 command = 56
STUDENT_OBS_DIM = 56
# Privileged: 4 slip + 4 contact + friction_scale + payload_scale = 10
PRIVILEGED_DIM = 10
TEACHER_OBS_DIM = STUDENT_OBS_DIM + PRIVILEGED_DIM


class Go1UnifiedSlipEnv(gym.Env):
    """Hybrid Go1: legs + driven foot wheels, slip-aware reward, CTS-ready obs."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path: str | None = None,
        max_episode_s: float = 12.0,
        command_resample_s: float = 2.5,
        seed: int | None = None,
        vx_range: tuple[float, float] = (0.20, 0.70),
        vy_range: tuple[float, float] = (-0.10, 0.10),
        yaw_range: tuple[float, float] = (-0.35, 0.35),
        yaw_v_ref: float = 0.80,
        domain_rand: bool = False,
        privileged: bool = False,
        reward_weights: tuple[float, float, float, float, float] = (
            2.0,
            1.0,
            1.2,
            0.4,
            0.3,
        ),
        w_dash: float = 0.35,
        random_push_prob: float = 0.0,
        random_push_force: tuple[float, float] = (15.0, 40.0),
        # Actuator envelope (pre–Tao-scale safe defaults).
        tau0: float = 22.0,
        omega_max: float = 28.0,
        wheel_kv: float = 1.5,
        leg_action_scale: float = 0.30,
        wheel_action_scale: float = 18.0,
    ):
        super().__init__()
        self.model_path = str(model_path or DEFAULT_MODEL)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(self.model_path)

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        if self.model.nu != 16:
            raise ValueError(
                f"Expected 16 actuators (12 legs + 4 wheels), got {self.model.nu}"
            )

        self.physics_dt = float(self.model.opt.timestep)
        self.frame_skip = max(1, int(round(0.02 / self.physics_dt)))
        self.policy_dt = self.physics_dt * self.frame_skip
        self.max_episode_steps = int(max_episode_s / self.policy_dt)
        self.command_resample_steps = max(1, int(command_resample_s / self.policy_dt))

        self.vx_range = tuple(vx_range)
        self.vy_range = tuple(vy_range)
        self.yaw_range = tuple(yaw_range)
        self.yaw_v_ref = float(yaw_v_ref)
        self.domain_rand = bool(domain_rand)
        self.privileged = bool(privileged)
        self.w1, self.w2, self.w3, self.w4, self.w5 = reward_weights
        self.w_dash = float(w_dash)
        self.random_push_prob = float(random_push_prob)
        self.random_push_force = tuple(random_push_force)

        self.tau0_nom = float(tau0)
        self.omega_max_nom = float(omega_max)
        self.wheel_kv_nom = float(wheel_kv)
        self.leg_action_scale = float(leg_action_scale)
        self.wheel_action_scale = float(wheel_action_scale)
        self.tau0 = self.tau0_nom
        self.omega_max = self.omega_max_nom
        self.wheel_kv = self.wheel_kv_nom

        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_id < 0:
            raise ValueError("Missing 'home' keyframe.")
        self.home_qpos = self.model.key_qpos[home_id].copy()
        self.home_ctrl = self.model.key_ctrl[home_id].copy()
        self.trunk_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk"
        )

        # Leg actuators 0..11, wheel actuators 12..15.
        self.leg_joint_ids = self.model.actuator_trnid[:12, 0].copy()
        self.qpos_ids = self.model.jnt_qposadr[self.leg_joint_ids].copy()
        self.qvel_ids = self.model.jnt_dofadr[self.leg_joint_ids].copy()

        self.wheel_qvel_ids = []
        self.wheel_geom_ids = []
        for name in ["FR_wheel_joint", "FL_wheel_joint", "RR_wheel_joint", "RL_wheel_joint"]:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.wheel_qvel_ids.append(int(self.model.jnt_dofadr[jid]))
        for name in ["FR_wheel_geom", "FL_wheel_geom", "RR_wheel_geom", "RL_wheel_geom"]:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.wheel_geom_ids.append(int(gid))
        self.wheel_qvel_ids = np.asarray(self.wheel_qvel_ids, dtype=np.int32)
        self.wheel_geom_ids = np.asarray(self.wheel_geom_ids, dtype=np.int32)

        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._nom_actuator_biasprm = self.model.actuator_biasprm.copy()
        self._nom_actuator_forcerange = self.model.actuator_forcerange.copy()

        obs_dim = TEACHER_OBS_DIM if self.privileged else STUDENT_OBS_DIM
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(16,), dtype=np.float32
        )

        self.command = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(16, dtype=np.float64)
        self._last_action = np.zeros(16, dtype=np.float64)
        self.step_count = 0
        self.rng = np.random.default_rng(seed)
        self.friction_scale = 1.0
        self.payload_scale = 1.0
        self._dash_active = False
        self._phase = "roll"  # accelerate | hold | brake | roll
        self._push_duration_steps = max(1, int(round(0.10 / self.policy_dt)))
        self._rand_push_active = 0
        self._rand_push_vec = np.zeros(3, dtype=np.float64)
        self._envelope_clips = 0
        self._last_x = 0.0

    # ------------------------------------------------------------------ API
    def set_command_ranges(
        self,
        vx_range: tuple[float, float] | None = None,
        vy_range: tuple[float, float] | None = None,
        yaw_range: tuple[float, float] | None = None,
    ):
        if vx_range is not None:
            self.vx_range = tuple(vx_range)
        if vy_range is not None:
            self.vy_range = tuple(vy_range)
        if yaw_range is not None:
            self.yaw_range = tuple(yaw_range)

    def set_command(self, vx: float, vy: float = 0.0, yaw: float = 0.0):
        self.command = np.array([vx, vy, yaw], dtype=np.float64)

    # -------------------------------------------------------------- internals
    def _body_rotation(self):
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        return mat.reshape(3, 3)

    def _yaw_limit_for_vx(self, vx: float) -> float:
        yaw_hi = abs(self.yaw_range[1])
        scale = float(np.clip(abs(vx) / max(self.yaw_v_ref, 1e-3), 0.2, 1.0))
        return yaw_hi * scale

    def _sample_command(self, phase: str | None = None):
        vx = float(self.rng.uniform(*self.vx_range))
        vy = float(self.rng.uniform(*self.vy_range))
        yaw_lim = self._yaw_limit_for_vx(vx)
        yaw_lo = max(self.yaw_range[0], -yaw_lim)
        yaw_hi = min(self.yaw_range[1], yaw_lim)
        if yaw_hi < yaw_lo:
            # Degenerate range (e.g. play script pinned a single yaw cmd).
            yaw = float(np.clip(0.5 * (self.yaw_range[0] + self.yaw_range[1]), -yaw_lim, yaw_lim))
        else:
            yaw = float(self.rng.uniform(yaw_lo, yaw_hi))

        # Dash-phase schedule when high-speed band is unlocked.
        if phase is None:
            phase = self._phase
        if self.vx_range[1] >= 1.4 and phase in ("accelerate", "hold", "brake"):
            if phase == "accelerate":
                vx = float(self.rng.uniform(max(0.6, self.vx_range[0]), self.vx_range[1]))
                self._dash_active = True
            elif phase == "hold":
                vx = float(self.vx_range[1] * self.rng.uniform(0.85, 1.0))
                self._dash_active = True
            elif phase == "brake":
                vx = float(self.rng.uniform(0.15, 0.45))
                self._dash_active = False
        else:
            self._dash_active = self.vx_range[1] >= 1.4 and vx > 0.85 * self.vx_range[1]

        self.command = np.array([vx, vy, yaw], dtype=np.float64)

    def _apply_domain_randomization(self):
        self.model.body_mass[:] = self._nom_body_mass
        self.model.geom_friction[:] = self._nom_geom_friction
        self.model.actuator_gainprm[:] = self._nom_actuator_gainprm
        self.model.actuator_biasprm[:] = self._nom_actuator_biasprm
        self.model.actuator_forcerange[:] = self._nom_actuator_forcerange
        self.friction_scale = 1.0
        self.payload_scale = 1.0
        self.tau0 = self.tau0_nom
        self.omega_max = self.omega_max_nom
        self.wheel_kv = self.wheel_kv_nom

        if not self.domain_rand:
            # Still apply nominal wheel kv.
            for i in range(12, 16):
                self.model.actuator_gainprm[i, 0] = self.wheel_kv
            return

        # Mass / payload on trunk.
        mass_scale = self.rng.uniform(0.92, 1.08, size=self.model.nbody)
        self.payload_scale = float(self.rng.uniform(0.95, 1.20))
        self.model.body_mass[:] = self._nom_body_mass * mass_scale
        self.model.body_mass[self.trunk_id] *= self.payload_scale

        # Friction — include low-μ slip patches.
        self.friction_scale = float(self.rng.uniform(0.35, 1.25))
        self.model.geom_friction[:, 0] = (
            self._nom_geom_friction[:, 0] * self.friction_scale
        )

        # Leg PD gain noise.
        leg_gain = self.rng.uniform(0.85, 1.15, size=12)
        self.model.actuator_gainprm[:12, 0] = (
            self._nom_actuator_gainprm[:12, 0] * leg_gain
        )
        self.model.actuator_biasprm[:12, 1] = (
            self._nom_actuator_biasprm[:12, 1] * leg_gain
        )

        # Actuator-aware envelope DR.
        self.tau0 = float(self.tau0_nom * self.rng.uniform(0.80, 1.15))
        self.omega_max = float(self.omega_max_nom * self.rng.uniform(0.85, 1.10))
        self.wheel_kv = float(self.wheel_kv_nom * self.rng.uniform(0.85, 1.15))
        for i in range(12, 16):
            self.model.actuator_gainprm[i, 0] = self.wheel_kv
            self.model.actuator_forcerange[i, 0] = -self.tau0
            self.model.actuator_forcerange[i, 1] = self.tau0

        mujoco.mj_setConst(self.model, self.data)

    def _clip_wheel_envelope(self, omega_cmd: np.ndarray) -> np.ndarray:
        """Clip wheel velocity commands by a linear torque–speed envelope."""
        omega = self.data.qvel[self.wheel_qvel_ids]
        clipped = omega_cmd.copy()
        for i in range(4):
            # Available torque at current speed.
            speed_frac = min(1.0, abs(float(omega[i])) / max(self.omega_max, 1e-3))
            tau_avail = self.tau0 * max(0.0, 1.0 - speed_frac)
            # Velocity actuator: τ ≈ kv * (ω_des − ω). Cap |ω_des − ω|.
            max_delta = tau_avail / max(self.wheel_kv, 1e-3)
            lo = float(omega[i]) - max_delta
            hi = float(omega[i]) + max_delta
            # Also hard-cap absolute speed.
            lo = max(lo, -self.omega_max)
            hi = min(hi, self.omega_max)
            before = clipped[i]
            clipped[i] = float(np.clip(clipped[i], lo, hi))
            if abs(clipped[i] - before) > 1e-6:
                self._envelope_clips += 1
        return clipped

    def _slip_ratios(self, body_vx: float) -> np.ndarray:
        omega = self.data.qvel[self.wheel_qvel_ids]
        r_omega = WHEEL_RADIUS * omega
        denom = np.maximum(np.abs(r_omega), 0.15)
        slip = np.abs(r_omega - body_vx) / denom
        return np.clip(slip, 0.0, 3.0)

    def _contact_forces(self) -> np.ndarray:
        forces = np.zeros(4, dtype=np.float64)
        for i, gid in enumerate(self.wheel_geom_ids):
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                if c.geom1 == gid or c.geom2 == gid:
                    c_force = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(self.model, self.data, ci, c_force)
                    forces[i] += float(np.linalg.norm(c_force[:3]))
        return forces

    def _privileged_vec(self, body_vx: float) -> np.ndarray:
        slip = self._slip_ratios(body_vx)
        contact = self._contact_forces()
        # Normalize contact roughly.
        contact_n = np.clip(contact / 80.0, 0.0, 3.0)
        return np.concatenate([
            slip,
            contact_n,
            [self.friction_scale, self.payload_scale],
        ]).astype(np.float64)

    def _get_student_obs(self):
        R = self._body_rotation()
        body_lin = R.T @ self.data.qvel[0:3]
        body_ang = R.T @ self.data.qvel[3:6]
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        joint_pos = self.data.qpos[self.qpos_ids] - self.home_qpos[self.qpos_ids]
        joint_vel = self.data.qvel[self.qvel_ids]
        wheel_vel = self.data.qvel[self.wheel_qvel_ids]
        return np.concatenate([
            body_lin,
            body_ang,
            grav,
            joint_pos,
            joint_vel,
            wheel_vel,
            self.prev_action,
            self.command,
        ]).astype(np.float32)

    def _get_obs(self):
        student = self._get_student_obs()
        if not self.privileged:
            return student
        R = self._body_rotation()
        body_vx = float((R.T @ self.data.qvel[0:3])[0])
        priv = self._privileged_vec(body_vx).astype(np.float32)
        return np.concatenate([student, priv]).astype(np.float32)

    def _update_dash_phase(self):
        """Cycle accelerate → hold → brake within long episodes when unlocked."""
        if self.vx_range[1] < 1.4:
            self._phase = "roll"
            return
        frac = self.step_count / max(self.max_episode_steps, 1)
        if frac < 0.35:
            self._phase = "accelerate"
        elif frac < 0.70:
            self._phase = "hold"
        else:
            self._phase = "brake"

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._apply_domain_randomization()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.qpos[0:2] += self.rng.uniform(-0.03, 0.03, size=2)
        self.data.qpos[self.qpos_ids] += self.rng.normal(0.0, 0.01, size=12)
        self.data.ctrl[:] = self.home_ctrl
        self.data.qvel[:] = self.rng.normal(0.0, 0.01, size=self.model.nv)
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self._envelope_clips = 0
        self._last_action[:] = 0.0
        self.prev_action[:] = 0.0
        self._rand_push_active = 0
        self._rand_push_vec[:] = 0.0
        self._last_x = float(self.data.qpos[0])
        self._update_dash_phase()
        self._sample_command(self._phase)
        return self._get_obs(), {
            "friction_scale": self.friction_scale,
            "payload_scale": self.payload_scale,
            "tau0": self.tau0,
            "omega_max": self.omega_max,
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).clip(-1.0, 1.0)
        self.prev_action = action.copy()

        # Legs: position offsets around home stance (enables step / recovery).
        leg_target = self.home_ctrl[:12] + self.leg_action_scale * action[:12]
        for i in range(12):
            lo, hi = self.model.actuator_ctrlrange[i]
            leg_target[i] = np.clip(leg_target[i], lo, hi)
        self.data.ctrl[:12] = leg_target

        # Wheels: velocity cmds through actuator envelope.
        omega_cmd = self.wheel_action_scale * action[12:]
        omega_cmd = self._clip_wheel_envelope(omega_cmd)
        for i in range(4):
            lo, hi = self.model.actuator_ctrlrange[12 + i]
            omega_cmd[i] = np.clip(omega_cmd[i], lo, hi)
        self.data.ctrl[12:] = omega_cmd

        # Optional random pushes (slip / disturbance recovery).
        self.data.xfrc_applied[self.trunk_id, :] = 0.0
        if self.random_push_prob > 0.0:
            if self._rand_push_active > 0:
                self.data.xfrc_applied[self.trunk_id, :3] = self._rand_push_vec
                self._rand_push_active -= 1
            elif self.rng.random() < self.random_push_prob:
                force = self.rng.uniform(*self.random_push_force)
                yaw = self.rng.uniform(0.0, 2.0 * np.pi)
                self._rand_push_vec[:] = [
                    force * np.cos(yaw),
                    force * np.sin(yaw),
                    self.rng.uniform(-4.0, 4.0),
                ]
                self._rand_push_active = self._push_duration_steps
                self.data.xfrc_applied[self.trunk_id, :3] = self._rand_push_vec

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        self._update_dash_phase()
        if self.step_count % self.command_resample_steps == 0:
            self._sample_command(self._phase)

        R = self._body_rotation()
        body_lin = R.T @ self.data.qvel[0:3]
        body_ang = R.T @ self.data.qvel[3:6]
        upright = float(R[2, 2])
        height = float(self.data.qpos[2])
        vx = float(body_lin[0])
        vy = float(body_lin[1])
        yaw_rate = float(body_ang[2])

        # --- reward terms ---
        v_err = vx - self.command[0]
        vy_err = vy - self.command[1]
        yaw_err = yaw_rate - self.command[2]
        Rvel = float(
            0.55 * np.exp(-2.0 * v_err * v_err)
            + 0.20 * np.exp(-3.0 * vy_err * vy_err)
            + 0.25 * np.exp(-1.5 * yaw_err * yaw_err)
        )

        height_band = float(np.exp(-20.0 * (height - 0.34) ** 2))
        Rstab = float(
            0.55 * max(0.0, upright)
            + 0.25 * height_band
            + 0.20 * np.exp(-0.4 * float(np.sum(body_ang ** 2)))
        )

        slip = self._slip_ratios(vx)
        Rtraction = float(np.clip(1.0 - float(np.mean(slip)), -1.0, 1.0))

        # CoT proxy: mechanical power / (mg v).
        tau = self.data.actuator_force.copy()
        omega_all = np.zeros(16, dtype=np.float64)
        omega_all[:12] = self.data.qvel[self.qvel_ids]
        omega_all[12:] = self.data.qvel[self.wheel_qvel_ids]
        power = float(np.sum(np.abs(tau * omega_all)))
        mass = float(np.sum(self.model.body_mass))
        cot = power / max(mass * G * max(abs(vx), 0.15), 1e-3)
        Renergy = float(-np.clip(cot / 25.0, 0.0, 3.0))

        Rsmooth = float(
            -0.6 * float(np.mean((action - self._last_action) ** 2))
            - 0.4 * float(np.mean(action ** 2))
        )
        self._last_action = action.copy()

        reward = (
            self.w1 * Rvel
            + self.w2 * Rstab
            + self.w3 * Rtraction
            + self.w4 * Renergy
            + self.w5 * Rsmooth
        )

        # Dash-phase bonus: reward making progress near commanded sprint speed.
        x_now = float(self.data.qpos[0])
        progressing = x_now > self._last_x
        self._last_x = x_now
        dash_bonus = 0.0
        if self._dash_active and progressing and self.command[0] > 0.5:
            dash_bonus = self.w_dash * float(
                np.clip(vx / max(self.command[0], 1e-3), 0.0, 1.2)
            )
            reward += dash_bonus

        terminated = bool(height < 0.16 or upright < 0.40 or not np.isfinite(reward))
        truncated = bool(self.step_count >= self.max_episode_steps)
        if terminated:
            reward -= 5.0

        info = {
            "forward_speed": vx,
            "lateral_speed": vy,
            "yaw_rate": yaw_rate,
            "command_vx": float(self.command[0]),
            "command_vy": float(self.command[1]),
            "command_yaw": float(self.command[2]),
            "upright": upright,
            "base_height": height,
            "Rvel": Rvel,
            "Rstab": Rstab,
            "Rtraction": Rtraction,
            "Renergy": Renergy,
            "Rsmooth": Rsmooth,
            "dash_bonus": dash_bonus,
            "mean_slip": float(np.mean(slip)),
            "cot_proxy": cot,
            "phase": self._phase,
            "envelope_clips": self._envelope_clips,
            "friction_scale": self.friction_scale,
            "payload_scale": self.payload_scale,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

"""Policy observation, history and action mapping as pure numpy functions (no simulator calls).

Layout (derived in SPEC.md section 1): one-step frame of 60 numbers, six frames (5 past + current), stacked
TERM-MAJOR and oldest first, first frame copied to fill the history.
"""

from __future__ import annotations

import numpy as np

from .actuator import ActuatorLimits  # noqa: F401  (re-exported for convenience)


def quat_to_rot_wxyz(q):
    """Rotation matrix R (body -> world) from a (w, x, y, z) quaternion."""
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def projected_gravity(quat_wxyz):
    """Gravity unit vector in the body frame: R^T (0, 0, -1). Level robot -> (0, 0, -1)."""
    return quat_to_rot_wxyz(quat_wxyz).T @ np.array([0.0, 0.0, -1.0])


def world_to_body(quat_wxyz, v_world):
    """Express a world-frame vector (e.g. Isaac's angular velocity) in the body frame."""
    return quat_to_rot_wxyz(quat_wxyz).T @ np.asarray(v_world, dtype=np.float64)


class Contract:
    """Everything the observation and action maps need, read from configs/robot.yaml."""

    def __init__(self, robot: dict):
        o = robot["observation"]
        self.obs_order = tuple(o["order"])
        self.dims = dict(o["dims"])
        self.history = int(o["history_size"])
        self.deploy_noise = o.get("deploy_noise")
        self.ang_vel_scale = float(o["scales"]["base_ang_vel"])
        self.joint_vel_scale = float(o["scales"]["joint_vel_rel"])
        self.clip = float(o["clip"])
        self.backfill = bool(o["backfill_first_frame"])
        j = robot["joints"]
        self.names = list(j["names"])
        self.kind = list(j["kind"])
        self.default = np.asarray(j["default_pos"], dtype=np.float64)
        self.kp = np.asarray(j["kp"], dtype=np.float64)
        self.kd = np.asarray(j["kd"], dtype=np.float64)
        self.effort = np.asarray(j["effort"], dtype=np.float64)
        self.is_wheel = np.array([k == "wheel" for k in self.kind])
        self.passive_damping = np.array([j["mjcf_damping"][n] for n in self.names], dtype=np.float64)
        self.passive_friction = np.array([j["mjcf_frictionloss"][n] for n in self.names], dtype=np.float64)
        a = robot["action"]
        self.action_scale = np.asarray(a["scale"], dtype=np.float64)
        self.raw_clip = float(a["raw_clip"])
        self.wheel_clip = np.asarray(a["wheel_target_clip"], dtype=np.float64)   # (lo, hi) rad/s
        self.num_joints = len(self.names)
        self.one_step = sum(self.dims[n] for n in self.obs_order)
        self.num_obs = self.one_step * self.history


def build_frame(c: Contract, cmd_vel, ang_vel_b, proj_grav, q, dq, last_action, pose_cmd=(0.0, 0.0, 0.0)):
    """One 60-number observation frame in the policy's term order."""
    q_rel = np.asarray(q, dtype=np.float64) - c.default
    q_rel = np.where(c.is_wheel, 0.0, q_rel)                      # wheel slots are literal zeros
    terms = {
        "velocity_commands": np.asarray(cmd_vel, dtype=np.float64),
        "base_ang_vel": np.asarray(ang_vel_b, dtype=np.float64) * c.ang_vel_scale,
        "projected_gravity": np.asarray(proj_grav, dtype=np.float64),
        "joint_pos_rel": q_rel,
        "joint_vel_rel": np.asarray(dq, dtype=np.float64) * c.joint_vel_scale,
        "last_action": np.asarray(last_action, dtype=np.float64),
        "pose_commands": np.asarray(pose_cmd, dtype=np.float64),
    }
    for n in c.obs_order:
        assert terms[n].shape == (c.dims[n],), (n, terms[n].shape)
    return {n: np.clip(terms[n], -c.clip, c.clip) for n in c.obs_order}


class History:
    """Six-frame history, flattened term-major oldest-first."""

    def __init__(self, c: Contract):
        self.c = c
        self.frames: list[dict] = []

    def reset(self):
        self.frames = []

    def push(self, frame: dict) -> np.ndarray:
        c = self.c
        if not self.frames:
            self.frames = [frame] * c.history if c.backfill else \
                [{n: np.zeros_like(v) for n, v in frame.items()}] * (c.history - 1) + [frame]
        else:
            self.frames.append(frame)
            self.frames = self.frames[-c.history:]
        return np.concatenate([f[n] for n in c.obs_order for f in self.frames]).astype(np.float32)


def action_to_targets(c: Contract, raw):
    """Raw policy output -> per-joint targets: leg position targets (rad), wheel velocity targets (rad/s)."""
    a = np.clip(np.asarray(raw, dtype=np.float64), -c.raw_clip, c.raw_clip)
    tgt = np.where(c.is_wheel, c.action_scale * a, c.default + c.action_scale * a)
    return np.where(c.is_wheel, np.clip(tgt, c.wheel_clip[0], c.wheel_clip[1]), tgt)

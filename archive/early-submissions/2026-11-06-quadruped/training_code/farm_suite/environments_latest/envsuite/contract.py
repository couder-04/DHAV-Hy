"""Policy I/O contract, actuator model and observation builder.

These reproduce the starter kit's sim2sim deployment path so that its
checkpoints (and anything exported with the same ``deploy.yaml`` schema) run
unchanged:

* joint / action order: FL, FR, RL, RR legs, each (hip, thigh, calf, wheel);
* legs are position targets ``default + scale * a`` (scale 0.125 / 0.25 / 0.25),
  wheels are velocity targets ``scale * a`` (scale 5.0) clipped to +-45 rad/s;
* raw actions are clipped to +-100 before use and before being fed back;
* torque per physics step: legs ``kp (q* - q) - kd dq``, wheels ``kd (dq* - dq)``,
  then clipped by the DC-motor torque-speed curve;
* single-step observation (60): velocity_commands(3), base_ang_vel*0.25(3),
  projected_gravity(3), joint_pos_rel(16, wheels zeroed), joint_vel*0.05(16),
  last_action(16), pose_commands(3); 57 when the policy has no pose command;
* history of 6 frames, laid out term-major, oldest first. At reset the
  history is back-filled with the first frame (``backfill_first_frame``) or,
  with ``standing_fill`` (suite v1.2.1 default), filled with the nominal
  standing observation before the first frame. Total actor input 360 (or 342).

When a ``deploy.yaml`` is found next to a policy it overrides these defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

LEGS = ("FL", "FR", "RL", "RR")
PARTS = ("hip", "thigh", "calf", "wheel")
JOINT_NAMES = tuple(f"{leg}_{p}_joint" for leg in LEGS for p in PARTS)
NUM_JOINTS = len(JOINT_NAMES)
WHEEL_MASK = np.array([p == "wheel" for _ in LEGS for p in PARTS])

OBS_ORDER = (
    "velocity_commands", "base_ang_vel", "projected_gravity",
    "joint_pos_rel", "joint_vel_rel", "last_action", "pose_commands",
)
OBS_DIMS = {
    "velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3,
    "joint_pos_rel": NUM_JOINTS, "joint_vel_rel": NUM_JOINTS,
    "last_action": NUM_JOINTS, "pose_commands": 3,
}


def _per_leg(values) -> np.ndarray:
    return np.array([values[i] for _ in LEGS for i in range(4)], dtype=np.float64)


@dataclass
class Contract:
    joint_names: tuple[str, ...] = JOINT_NAMES
    action_joint_order: tuple[str, ...] = JOINT_NAMES
    default_joint_pos: np.ndarray = field(default_factory=lambda: np.array(
        [0.0, 0.65, -1.44, 0.0] * 2 + [0.0, 0.87, -1.37528, 0.0] * 2))
    kind: tuple[str, ...] = tuple(("velocity" if p == "wheel" else "position")
                                  for _ in LEGS for p in PARTS)
    action_scale: np.ndarray = field(default_factory=lambda: _per_leg([0.125, 0.25, 0.25, 5.0]))
    target_lo: np.ndarray = field(default_factory=lambda: np.where(WHEEL_MASK, -45.0, -np.inf))
    target_hi: np.ndarray = field(default_factory=lambda: np.where(WHEEL_MASK, 45.0, np.inf))
    stiffness: np.ndarray = field(default_factory=lambda: _per_leg([40.0, 40.0, 40.0, 0.0]))
    damping: np.ndarray = field(default_factory=lambda: _per_leg([1.0, 1.0, 1.0, 0.5]))
    effort_limit: np.ndarray = field(default_factory=lambda: _per_leg([40.0, 40.0, 80.0, 14.0]))
    saturation_effort: np.ndarray = field(default_factory=lambda: _per_leg([40.0, 40.0, 80.0, 14.0]))
    velocity_limit: np.ndarray = field(default_factory=lambda: _per_leg([19.0315, 19.0315, 9.51575, 45.0]))
    policy_dt: float = 0.02
    init_pos_z: float = 0.45
    ang_vel_scale: float = 0.25
    joint_vel_scale: float = 0.05
    obs_clip: float = 100.0
    raw_action_clip: float | None = 100.0
    history_size: int = 6
    backfill_first_frame: bool = True
    standing_fill: bool = False
    """Reset fill: H-1 nominal standing frames (``standing_frame``) then the first
    real frame. Takes precedence over ``backfill_first_frame``."""
    has_pose_cmd: bool = True
    nominal_height: float = 0.44049
    source: str = "built-in defaults (starter deploy.yaml schema v2)"
    deploy_raw: dict | None = field(default=None, repr=False, compare=False)
    """The parsed deploy.yaml (for optional keys such as vx_max), if any."""

    @property
    def num_one_step_obs(self) -> int:
        return sum(OBS_DIMS[n] for n in self.obs_order)

    @property
    def obs_order(self) -> tuple[str, ...]:
        return OBS_ORDER if self.has_pose_cmd else OBS_ORDER[:-1]

    @property
    def num_obs(self) -> int:
        return self.num_one_step_obs * self.history_size

    # ------------------------------------------------------------------
    @classmethod
    def from_deploy_yaml(cls, path: Path) -> "Contract":
        d: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        c = cls()
        names = tuple(d.get("joint_names") or c.joint_names)
        if set(names) != set(JOINT_NAMES):
            raise ValueError(f"{path}: joint_names do not match the DHAV-Hy joints")
        c.joint_names = names
        c.action_joint_order = tuple(d.get("action_joint_order") or names)

        def arr(key, default):
            v = d.get(key)
            return np.asarray(v, dtype=np.float64) if v is not None else default

        c.default_joint_pos = arr("default_joint_pos", c.default_joint_pos)
        c.stiffness = arr("stiffness", c.stiffness)
        c.damping = arr("damping", c.damping)
        c.effort_limit = arr("effort_limit", c.effort_limit)
        act = d.get("actuator") or {}
        c.saturation_effort = np.asarray(act.get("saturation_effort", c.saturation_effort), dtype=np.float64)
        c.velocity_limit = np.asarray(act.get("velocity_limit", c.velocity_limit), dtype=np.float64)

        # Per-joint kind / scale / clip from the `actions` groups.
        kind = list(c.kind)
        scale = c.action_scale.copy()
        lo, hi = np.full(NUM_JOINTS, -np.inf), np.full(NUM_JOINTS, np.inf)
        for grp in (d.get("actions") or {}).values():
            for k, jn in enumerate(grp.get("joint_names", [])):
                j = names.index(jn)
                kind[j] = grp.get("kind", kind[j])
                s = grp.get("scale", 1.0)
                scale[j] = float(s[k] if isinstance(s, (list, tuple)) else s)
                clip = (grp.get("clip") or {}).get(jn)
                if clip is not None:
                    lo[j], hi[j] = float(clip[0]), float(clip[1])
        if d.get("actions"):
            c.kind, c.action_scale, c.target_lo, c.target_hi = tuple(kind), scale, lo, hi

        c.policy_dt = float(d.get("policy_dt", c.policy_dt))
        c.init_pos_z = float(d.get("init_pos_z", c.init_pos_z))
        c.history_size = int(d.get("history_size", c.history_size))
        c.backfill_first_frame = bool(d.get("history_backfill_first_frame", c.backfill_first_frame))
        hi = d.get("history_init")
        if hi is not None:
            hi = str(hi).lower()
            if hi not in ("standing", "current", "zeros"):
                raise ValueError(f"{path}: history_init must be standing, current or zeros, got {hi!r}")
            c.standing_fill = hi == "standing"
            c.backfill_first_frame = hi == "current"
        if "raw_action_clip" in d:
            c.raw_action_clip = None if d["raw_action_clip"] is None else float(d["raw_action_clip"])
        layout = d.get("history_layout", "term_major_oldest_first")
        if layout != "term_major_oldest_first":
            raise ValueError(f"{path}: unsupported history_layout {layout!r}")
        obs_names = [o.get("name") for o in (d.get("observations") or [])]
        if obs_names:
            c.has_pose_cmd = "pose_commands" in obs_names
            for o in d["observations"]:
                if o.get("name") == "base_ang_vel" and "scale" in o:
                    c.ang_vel_scale = float(o["scale"])
                if o.get("name") == "joint_vel_rel" and "scale" in o:
                    c.joint_vel_scale = float(o["scale"])
            expected = list(c.obs_order)
            if obs_names != expected:
                raise ValueError(f"{path}: observation order {obs_names} != {expected}")
        pc = d.get("pose_command") or {}
        c.nominal_height = float(pc.get("nominal_height", c.nominal_height))
        c.source = str(path)
        c.deploy_raw = d
        return c


class DCMotor:
    """Joint-side DC-motor torque-speed limit (same law as the starter kit)."""

    def __init__(self, effort, saturation, v_nl):
        self.effort = np.asarray(effort, dtype=np.float64)
        self.sat = np.asarray(saturation, dtype=np.float64)
        self.v_nl = np.asarray(v_nl, dtype=np.float64)
        self.v_corner = self.v_nl * (1.0 + self.effort / self.sat)

    def clip(self, tau, dq):
        v = np.clip(dq, -self.v_corner, self.v_corner)
        hi = np.minimum(self.sat * (1.0 - v / self.v_nl), self.effort)
        lo = np.maximum(self.sat * (-1.0 - v / self.v_nl), -self.effort)
        return np.clip(tau, lo, hi)


class ObsBuilder:
    """Builds the actor input from robot state; keeps the 6-frame history."""

    def __init__(self, c: Contract):
        self.c = c
        self.frames: list[np.ndarray] = []  # oldest first

    def reset(self):
        self.frames = []

    def standing_frame(self) -> dict[str, np.ndarray]:
        """Nominal standing observation: zero command, angular velocity, joint
        offsets, joint velocities, last action and pose command; gravity straight
        down in the body frame."""
        c = self.c
        f = {n: np.zeros(OBS_DIMS[n]) for n in c.obs_order}
        f["projected_gravity"] = np.array([0.0, 0.0, -1.0])
        return {n: np.clip(v, -c.obs_clip, c.obs_clip) for n, v in f.items()}

    def push(self, cmd_vel, ang_vel_b, proj_grav, q_rel, dq, last_action, pose_cmd) -> np.ndarray:
        c = self.c
        terms = {
            "velocity_commands": np.asarray(cmd_vel, dtype=np.float64),
            "base_ang_vel": ang_vel_b * c.ang_vel_scale,
            "projected_gravity": proj_grav,
            "joint_pos_rel": q_rel,
            "joint_vel_rel": dq * c.joint_vel_scale,
            "last_action": last_action,
            "pose_commands": np.asarray(pose_cmd, dtype=np.float64),
        }
        frame = {n: np.clip(terms[n], -c.obs_clip, c.obs_clip) for n in c.obs_order}
        if not self.frames and c.standing_fill:
            self.frames = [self.standing_frame()] * (c.history_size - 1) + [frame]
        elif not self.frames and c.backfill_first_frame:
            self.frames = [frame] * c.history_size
        else:
            self.frames.append(frame)
            if len(self.frames) > c.history_size:
                self.frames.pop(0)
            while len(self.frames) < c.history_size:  # zero-fill (no backfill)
                self.frames.insert(0, {n: np.zeros_like(v) for n, v in frame.items()})
        # term-major, oldest -> newest within each term
        out = np.concatenate([f[n] for n in c.obs_order for f in self.frames])
        return out.astype(np.float32)


# ----------------------------------------------------------------------
# Public I/O contract (default policy interface, no deploy.yaml)
# ----------------------------------------------------------------------
HISTORY_SIZE = 6
ONE_STEP_OBS_DIM = sum(OBS_DIMS[n] for n in OBS_ORDER)   # 60
OBS_DIM = ONE_STEP_OBS_DIM * HISTORY_SIZE                # 360
ACT_DIM = NUM_JOINTS                                     # 16

_OBS_NOTES = {
    "velocity_commands": "commanded body-frame (vx [m/s], vy [m/s], yaw rate [rad/s])",
    "base_ang_vel": "IMU gyro, body frame [rad/s] x 0.25",
    "projected_gravity": "gravity unit vector in the body frame (from the IMU orientation)",
    "joint_pos_rel": "joint position - default stance [rad]; wheel entries are 0",
    "joint_vel_rel": "joint velocity [rad/s] x 0.05",
    "last_action": "previous raw action (after clipping to +-100)",
    "pose_commands": "pose command (always 0 in this suite)",
}


def obs_spec(contract: Contract | None = None) -> dict:
    """Layout of the policy input vector (``OBS_DIM`` floats).

    Each frame is the concatenation of ``terms`` in order. ``history`` frames
    are stacked term-major, oldest first: ``[term0(t-5..t), term1(t-5..t), ...]``.
    At reset the history holds H-1 nominal standing frames (zero command,
    angular velocity, joint offsets, joint velocities and actions; gravity
    (0, 0, -1)) followed by the first real observation (suite v1.2.1 default,
    ``history_init="standing"``). ``"current"`` (v1.1 / v1.2 default) copies the
    first observation into the whole history; ``"zeros"`` zero-fills. Values are
    clipped to +-``clip``. Joint-indexed terms use ``JOINT_NAMES`` order.
    """
    c = contract or Contract()
    terms, off = [], 0
    for n in c.obs_order:
        d = OBS_DIMS[n]
        terms.append({"name": n, "dim": d, "frame_offset": off, "description": _OBS_NOTES[n]})
        off += d
    return {"dim": c.num_obs, "frame_dim": c.num_one_step_obs, "history": c.history_size,
            "layout": "term_major_oldest_first", "backfill_first_frame": c.backfill_first_frame,
            "standing_fill": c.standing_fill,
            "clip": c.obs_clip, "dtype": "float32", "joint_names": list(c.joint_names),
            "terms": terms, "policy_dt": c.policy_dt}


def action_spec(contract: Contract | None = None) -> dict:
    """Meaning of each of the ``ACT_DIM`` action entries.

    Legs (hip/thigh/calf) are position targets ``default + scale * a`` [rad];
    wheels are velocity targets ``clip(scale * a, lo, hi)`` [rad/s]. Raw actions
    are clipped to +-``raw_clip`` first. A PD + DC-motor model turns targets into
    torques every 0.5 ms physics step; the policy runs every ``policy_dt`` s.
    """
    c = contract or Contract()
    joints = []
    for name in c.action_joint_order:
        j = c.joint_names.index(name)
        joints.append({"name": name, "kind": c.kind[j], "scale": float(c.action_scale[j]),
                       "default": float(c.default_joint_pos[j]) if c.kind[j] == "position" else 0.0,
                       "target_clip": [float(c.target_lo[j]), float(c.target_hi[j])]
                       if np.isfinite(c.target_lo[j]) else None,
                       "kp": float(c.stiffness[j]), "kd": float(c.damping[j])})
    return {"dim": len(joints), "dtype": "float32", "raw_clip": c.raw_action_clip,
            "policy_dt": c.policy_dt, "joints": joints}


__all__ = ["OBS_DIM", "ACT_DIM", "JOINT_NAMES", "OBS_ORDER", "OBS_DIMS", "HISTORY_SIZE",
           "Contract", "obs_spec", "action_spec"]

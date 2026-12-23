"""Policy runner that mirrors the OFFICIAL evaluator (the official evaluator script):

  * obs per policy tick: [cmd, ang_vel*0.25, proj_grav, joint_pos_rel (wheels 0),
    joint_vel*0.05, last_action, pose_cmd=0], 6 frames, TERM-MAJOR, first frame backfilled
  * action clipped to +-raw_action_clip; position target = default + a*scale (no clip),
    wheel velocity target = clip(a*scale, deploy.yaml clip)
  * PD / wheel damping evaluated at EVERY physics step, then the DC-motor torque-speed clip
  * base linear velocity = root-link (COM offset removed), body frame

Gains, scales, clips and actuator curves are read from the deploy.yaml next to the policy.
"""

from __future__ import annotations

import hashlib
import re
import sys
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

JOINTS = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
WHEELS = [3, 7, 11, 15]
TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)


def rot_from_quat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _import_model_class(code_dir: Path):
    """Import `ActorCritic` from <code_dir>/model.py without polluting (or reusing) sys.modules."""
    names = ("constants", "model", "terrain")
    saved = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    sys.path.insert(0, str(code_dir))
    try:
        import model as mod
        return mod.ActorCritic
    finally:
        sys.path.remove(str(code_dir))
        for k in names:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


class PolicyController:
    def __init__(self, model: mujoco.MjModel, policy_path: str | Path):
        policy_path = Path(policy_path).resolve()
        self.policy_path = policy_path
        deploy_path = policy_path.parent / "deploy.yaml"
        if not deploy_path.exists():
            raise FileNotFoundError(f"no deploy.yaml next to {policy_path}")
        d = yaml.safe_load(open(deploy_path))
        assert d["history_layout"] == "term_major_oldest_first", d["history_layout"]
        assert list(d["action_joint_order"]) == JOINTS

        self.model = model
        jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jid])
        self.act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", ""))
                             for n in JOINTS])
        assert (self.act >= 0).all(), "actuator names do not match joints"
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.wheel_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision")
                            for l in ("FL", "FR", "RL", "RR")]

        self.default = np.array(d["default_joint_pos"], dtype=np.float64)
        self.kp = np.array(d["stiffness"], dtype=np.float64)
        self.kd = np.array(d["damping"], dtype=np.float64)
        self.effort = np.array(d["effort_limit"], dtype=np.float64)
        self.sat = np.array(d["actuator"]["saturation_effort"], dtype=np.float64)
        self.vnl = np.array(d["actuator"]["velocity_limit"], dtype=np.float64)
        self.v_corner = self.vnl * (1.0 + self.effort / self.sat)
        self.scale = np.zeros(16)
        self.is_pos = np.zeros(16, dtype=bool)
        self.lo = np.full(16, -np.inf)
        self.hi = np.full(16, np.inf)
        for term in d["actions"].values():
            for k, jn in enumerate(term["joint_names"]):
                i = JOINTS.index(jn)
                self.scale[i] = term["scale"][k]
                self.is_pos[i] = term["kind"] == "position"
                clip = (term.get("clip") or {}).get(jn)
                if clip is not None:
                    self.lo[i], self.hi[i] = clip
        self.raw_clip = float(d.get("raw_action_clip", 100.0))
        self.hist_len = int(d["history_size"])
        self.ang_scale = 0.25
        self.jvel_scale = 0.05
        self.init_z = float(d["init_pos_z"])
        self.policy_dt = float(d["policy_dt"])
        self.decimation = max(1, int(round(self.policy_dt / model.opt.timestep)))

        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
        self.estimator = self._load_estimator(policy_path)

        self.cmd = np.zeros(3)
        self.reset()

    # ---------------------------------------------------------------- estimator
    def _load_estimator(self, policy_path: Path):
        """Find the training checkpoint that produced this policy, for the v_hat readout."""
        d = policy_path.parent
        m = re.match(r"policy_(\d+)\.pt$", policy_path.name)
        ckpt = None
        if m:
            ckpt = d / f"model_{m.group(1)}.pt"
        else:
            h = _sha(policy_path)
            for p in sorted(d.glob("policy_*.pt"), key=lambda p: -int(re.findall(r"\d+", p.name)[0])):
                if _sha(p) == h:
                    ckpt = d / p.name.replace("policy_", "model_")
                    break
            if ckpt is None:
                ms = sorted(d.glob("model_*.pt"), key=lambda p: -int(re.findall(r"\d+", p.name)[0]))
                if ms:
                    ckpt = ms[0]
        if ckpt is None or not ckpt.exists():
            print("[info] no matching model_<it>.pt found: estimator readout disabled")
            return None
        try:
            # The model class comes from the code folder that produced the run
            # (<code>/logs/<run>/policy_N.pt), so v1 and v2 policies each use their own model.py.
            code_dir = next((c for c in (policy_path.parents[2], policy_path.parents[2] / "train",
                                         Path(__file__).resolve().parents[1] / "train",
                                         Path(__file__).resolve().parents[1])
                             if (c / "model.py").exists()), None)
            if code_dir is None:
                raise FileNotFoundError("model.py not found")
            ActorCritic = _import_model_class(code_dir)
            ac = ActorCritic()
            ac.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
            print(f"[info] estimator readout from {ckpt.name} (model.py of {code_dir.name})")
            return ac.estimator.eval()
        except Exception as e:  # architecture changed etc.
            print(f"[info] estimator readout disabled ({e})")
            return None

    # --------------------------------------------------------------------- api
    def reset(self):
        self.frames: deque | None = None
        self.last_action = np.zeros(16, dtype=np.float32)
        self.targets = np.where(self.is_pos, self.default, 0.0)
        self.v_hat = np.full(3, np.nan)

    def spawn(self, data: mujoco.MjData, x: float, y: float, yaw: float = 0.0):
        mujoco.mj_resetData(self.model, data)
        data.qpos[0:3] = [x, y, self.init_z]
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        data.qpos[self.qadr] = self.default
        mujoco.mj_forward(self.model, data)
        self.reset()

    def base_state(self, data):
        rot = rot_from_quat(data.xquat[self.base_id])
        cvel = data.cvel[self.base_id]
        offset = data.subtree_com[self.base_id] - data.xpos[self.base_id]
        lin_w = cvel[3:6] - np.cross(cvel[0:3], offset)
        return rot, rot.T @ cvel[0:3], rot.T @ lin_w   # rot, ang_vel_b, lin_vel_b

    def policy_tick(self, data):
        """Build obs, run the policy, set new targets. Call once every `decimation` physics steps."""
        rot, ang_b, _ = self.base_state(data)
        grav = rot.T @ np.array([0.0, 0.0, -1.0])
        q = data.qpos[self.qadr]
        dq = data.qvel[self.dadr]
        qrel = q - self.default
        qrel[WHEELS] = 0.0
        frame = np.concatenate([self.cmd, ang_b * self.ang_scale, grav, qrel, dq * self.jvel_scale,
                                self.last_action, np.zeros(3)]).astype(np.float32)
        if self.frames is None:
            self.frames = deque([frame] * self.hist_len, maxlen=self.hist_len)
        else:
            self.frames.append(frame)
        fm = np.stack(self.frames)                     # (H, 60) oldest first
        parts, s = [], 0
        for dim in TERM_DIMS:
            parts.append(fm[:, s:s + dim].reshape(-1))
            s += dim
        obs = torch.from_numpy(np.concatenate(parts))[None]
        with torch.no_grad():
            a = self.policy(obs)[0].numpy()
            if self.estimator is not None:
                v_hat, _ = self.estimator(torch.from_numpy(fm.reshape(1, -1)))
                self.v_hat = v_hat[0].numpy()
        if not np.all(np.isfinite(a)):
            a = np.zeros(16, dtype=np.float32)
        a = np.clip(a, -self.raw_clip, self.raw_clip).astype(np.float32)
        self.last_action = a
        raw = np.where(self.is_pos, self.default + a * self.scale, a * self.scale)
        self.targets = np.clip(raw, self.lo, self.hi)
        return a

    def apply_torques(self, data):
        """PD + DC-motor clip. Call before EVERY mj_step."""
        q = data.qpos[self.qadr]
        dq = data.qvel[self.dadr]
        tau = np.where(self.is_pos, self.kp * (self.targets - q) - self.kd * dq, self.kd * (self.targets - dq))
        vc = np.clip(dq, -self.v_corner, self.v_corner)
        hi = np.minimum(self.sat * (1.0 - vc / self.vnl), self.effort)
        lo = np.maximum(self.sat * (-1.0 - vc / self.vnl), -self.effort)
        tau = np.clip(tau, lo, hi)
        data.ctrl[self.act] = tau
        return tau

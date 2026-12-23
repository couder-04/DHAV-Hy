"""Suite v1.2 per-step (50 Hz) logging.

``StepRecorder`` collects, at every policy step, the quantities of the
benchmark's section 2 ("per-step logging"). ``write_npz`` stores one file per
evaluation run (scenario x seed): every array has a leading step axis over all
trials of the run; ``trial_index`` says which trial a step belongs to and the
JSON ``meta`` entry carries the names, the per-trial randomised parameters,
the termination step and cause, and which quantities could not be computed.

Conventions:

* world frame: x forward along the course, z up; body frame: the trunk.
* "obs_*" are the values the policy saw (noise and delay applied), "true_*"
  the simulator state. The policy does not observe linear velocity or yaw.
* ``est_lin_vel`` / ``latent`` are filled only when the policy object exposes
  ``estimated_lin_vel`` / ``latent`` after ``act()``; otherwise NaN.
* ``tau_avail`` is the torque available in the direction of the applied torque
  at the current joint speed, from the DC-motor linear torque-speed curve
  (a placeholder until the measured motor curves exist).
* wheel slip = (rolling speed - ground speed of the wheel centre) along the
  wheel's rolling direction, sign-normalised so positive = spinning faster
  than moving.
* support margin: signed distance (m, positive inside) from the centre-of-mass
  ground projection to the convex hull of the wheel contact points; NaN with
  fewer than three wheels in contact.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .contract import WHEEL_MASK

WHEELS = ("FL", "FR", "RL", "RR")
NOT_COMPUTABLE = {
    "est_lin_vel": "the policy exposes no velocity estimate (attribute estimated_lin_vel)",
    "latent": "the policy exposes no latent (attribute latent)",
    "obs_rpy[yaw]": "yaw is not observable from projected gravity",
    "tau_avail": "linear DC-motor torque-speed curve placeholder, not a measured motor curve",
    "rolling_resistance": "MuJoCo rolling friction (Crr x wheel radius) at the contact, not a measured tyre",
}
LATENT_MAX = 64


def _hull(pts: np.ndarray) -> np.ndarray:
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def support_margin(points: np.ndarray, p: np.ndarray) -> float:
    """Signed distance from ``p`` to the hull of ``points`` (positive inside)."""
    if len(points) < 3:
        return float("nan")
    h = _hull(points)
    if len(h) < 3:
        return float("nan")
    best, inside = math.inf, True
    for i in range(len(h)):
        a, b = h[i], h[(i + 1) % len(h)]
        e = b - a
        L = float(np.hypot(*e))
        if L < 1e-9:
            continue
        s = (e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])) / L   # >0 left of the edge (inside for CCW)
        inside &= s >= 0
        t = np.clip(np.dot(p - a, e) / (L * L), 0, 1)
        best = min(best, float(np.hypot(*(a + t * e - p))))
    return best if inside else -best


class StepRecorder:
    def __init__(self, m: mujoco.MjModel, rb, c):
        self.m, self.rb, self.c = m, rb, c
        self.names = list(c.joint_names)
        self.wheel_idx = np.nonzero(WHEEL_MASK)[0]
        self.leg_idx = np.nonzero(~WHEEL_MASK)[0]
        self.wheel_body = []
        self.wheel_jnt = []
        self.wheel_r = []
        wheel_geoms = {}
        for i, w in enumerate(WHEELS):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{w}_wheel")
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{w}_wheel_joint")
            self.wheel_body.append(b)
            self.wheel_jnt.append(j)
            r = 0.086
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and (m.geom_contype[g] | m.geom_conaffinity[g]):
                    wheel_geoms[g] = i
                    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                        r = float(m.geom_size[g, 0])
            self.wheel_r.append(r)
        self.wheel_geoms = wheel_geoms
        # robot links only: the eval payload body (present only in some trials) would
        # change the body_pose width between trials of one run
        self.bodies = sorted(b for b in rb.robot_bodies | {rb.base_id}
                             if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) != "eval_payload")
        self.body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}" for b in self.bodies]
        self.rows: dict[str, list] = {}
        self.prev_action = None
        self.trial_rows: list[int] = []
        self._f6 = np.zeros(6)
        self._v6 = np.zeros(6)
        self.has_est = False
        self.has_latent = False

    def _add(self, k, v):
        self.rows.setdefault(k, []).append(v)

    def record(self, m, d, *, step, t, seg, measuring, cmd, obs_ang_vel, obs_proj_grav, obs_q, obs_dq,
               action, targets, tau, tau_avail, joint_energy, mass, policy, self_col, trunk_hit, leg_col,
               terrain, hag):
        rb, c = self.rb, self.c
        b = rb.base_id
        R = d.xmat[b].reshape(3, 3)
        cv = d.cvel[b]
        off = d.subtree_com[b] - d.xpos[b]
        lin_w = cv[3:6] - np.cross(cv[0:3], off)
        a = self._add
        a("t", t)
        a("step", step)
        a("seg", seg)
        a("measure", measuring)
        a("cmd", [cmd[0], cmd[1], cmd[2], c.nominal_height, 0.0, 0.0])
        a("true_lin_vel_w", lin_w)
        a("true_lin_vel_b", R.T @ lin_w)
        est = getattr(policy, "estimated_lin_vel", None)
        if est is not None:
            self.has_est = True
        a("est_lin_vel", np.full(3, np.nan) if est is None else np.asarray(est, dtype=float).reshape(-1)[:3])
        lat = getattr(policy, "latent", None)
        lv = np.full(LATENT_MAX, np.nan)
        if lat is not None:
            self.has_latent = True
            x = np.asarray(lat, dtype=float).reshape(-1)[:LATENT_MAX]
            lv[:len(x)] = x
        a("latent", lv)
        a("true_ang_vel_b", R.T @ cv[0:3])
        a("obs_ang_vel_b", obs_ang_vel)
        g_true = R.T @ np.array([0.0, 0.0, -1.0])
        a("true_proj_grav", g_true)
        a("obs_proj_grav", obs_proj_grav)
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        yaw = math.atan2(R[1, 0], R[0, 0])
        a("true_rpy", [roll, pitch, yaw])
        go = np.asarray(obs_proj_grav, dtype=float)
        a("obs_rpy", [math.atan2(-go[1], -go[2]), math.asin(max(-1.0, min(1.0, go[0]))), np.nan])
        a("base_pos", d.xpos[b].copy())
        a("base_quat", d.xquat[b].copy())
        a("height_above_ground", hag)
        mujoco.mj_subtreeVel(m, d)
        a("com_pos", d.subtree_com[b].copy())
        a("com_vel", d.subtree_linvel[b].copy())
        q = d.qpos[rb.qadr]
        dq = d.qvel[rb.dadr]
        a("true_q", q.copy())
        a("obs_q", obs_q)
        a("true_dq", dq.copy())
        a("obs_dq", obs_dq)
        li = self.leg_idx
        a("joint_limit_dist", np.where(rb.limited[li], np.minimum(q[li] - rb.lo[li], rb.hi[li] - q[li]), np.nan))
        a("tau", tau)
        a("tau_avail", tau_avail)
        a("tau_ratio", np.abs(tau) / np.maximum(tau_avail, 1e-6))
        act = np.asarray(action, dtype=float)
        a("action_raw", act)
        a("action_target", targets)
        pa = self.prev_action if self.prev_action is not None else act
        a("action_rate", float(np.linalg.norm(act - pa)))
        self.prev_action = act.copy()
        pw = tau * dq
        a("power_joint", pw)
        a("power_total", float(np.sum(np.abs(pw))))
        a("energy_cum", float(np.sum(joint_energy)))
        a("mass", mass)
        a("wheel_speed", dq[self.wheel_idx])
        # wheel contacts
        fn = np.zeros((4, 3))
        cpos = [[] for _ in range(4)]
        for i in range(d.ncon):
            con = d.contact[i]
            wi = self.wheel_geoms.get(con.geom1, self.wheel_geoms.get(con.geom2))
            if wi is None:
                continue
            other = con.geom2 if con.geom1 in self.wheel_geoms else con.geom1
            if m.geom_bodyid[other] in rb.robot_bodies:
                continue
            mujoco.mj_contactForce(m, d, i, self._f6)
            fn[wi] += self._f6[:3]
            cpos[wi].append(con.pos.copy())
        a("wheel_contact_force", fn)
        flag = np.array([len(p) > 0 for p in cpos])
        a("wheel_contact", flag)
        pts = np.array([np.mean(p, axis=0)[:2] for p in cpos if p]) if flag.any() else np.zeros((0, 2))
        a("support_margin", support_margin(pts, d.subtree_com[b][:2]))
        slip = np.full(4, np.nan)
        for i in range(4):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.wheel_body[i], self._v6, 0)
            w, vc = self._v6[:3], self._v6[3:]
            ax = d.xaxis[self.wheel_jnt[i]]
            f = np.cross(ax, [0.0, 0.0, 1.0])
            nf = np.linalg.norm(f)
            if nf < 1e-6:
                continue
            f /= nf
            roll_v = float(np.dot(np.cross(w, [0.0, 0.0, self.wheel_r[i]]), f))
            ground = float(np.dot(vc, f))
            s = roll_v - ground
            ref = roll_v if abs(roll_v) > 1e-6 else ground
            slip[i] = s * (1.0 if ref >= 0 else -1.0)
        a("wheel_slip", slip)
        a("self_collision", self_col)
        a("trunk_contact", trunk_hit)
        a("leg_collision", leg_col)
        poses = np.concatenate([d.xpos[self.bodies], d.xquat[self.bodies]], axis=1)
        a("body_pose", poses)

    def finish(self, termination: str) -> dict:
        out = {}
        for k, v in self.rows.items():
            arr = np.asarray(v)
            if arr.dtype == bool:
                out[k] = arr
            else:
                out[k] = arr.astype(np.float64)
        n = len(self.rows.get("t", []))
        out["_termination"] = termination
        out["_n"] = n
        from .rewards import reward_terms
        if n:
            for name, val in reward_terms(out, self.c, dt=self.c.policy_dt).items():
                out[f"reward/{name}"] = val
        self.rows = {}
        self.prev_action = None
        return out

    def meta(self) -> dict:
        return {"joint_names": self.names, "wheel_names": list(WHEELS), "body_names": self.body_names,
                "has_estimated_lin_vel": self.has_est, "has_latent": self.has_latent,
                "joint_range": [[float(lo), float(hi)] if lim else None
                                for lo, hi, lim in zip(self.rb.lo, self.rb.hi, self.rb.limited)]}


def write_npz(path: Path, trials: list[dict], meta: dict) -> Path:
    """One compressed file per run: arrays concatenated over trials (float32)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for tr in trials for k in tr["steps"] if not k.startswith("_")})
    arrays: dict[str, np.ndarray] = {}
    idx = []
    for i, tr in enumerate(trials):
        idx.append(np.full(tr["steps"].get("_n", 0), i, dtype=np.int16))
    arrays["trial_index"] = np.concatenate(idx) if idx else np.zeros(0, np.int16)
    for k in keys:
        parts = [tr["steps"][k] for tr in trials if k in tr["steps"] and tr["steps"].get("_n", 0)]
        if not parts:
            continue
        x = np.concatenate(_pad_tail(parts))
        if k in ("est_lin_vel", "latent") and x.dtype != bool and not np.isfinite(x).any():
            continue  # not exposed by the policy: listed in meta["not_computable"] instead
        arrays[k] = x if x.dtype == bool else x.astype(np.float32)
    meta = dict(meta)
    meta["not_computable"] = NOT_COMPUTABLE
    meta["trials"] = [{k: v for k, v in tr.items() if k != "steps"} for tr in trials]
    arrays["meta"] = np.array(json.dumps(meta, default=_jsonable))
    np.savez_compressed(path, **arrays)
    return path


def _pad_tail(parts: list) -> list:
    """NaN-pad 2-D+ arrays whose trailing dims differ between trials (defensive)."""
    arrs = [np.asarray(p) for p in parts]
    if len({a.shape[1:] for a in arrs}) <= 1 or any(a.dtype == bool or a.ndim < 2 for a in arrs):
        return arrs
    tail = tuple(max(a.shape[i] for a in arrs) for i in range(1, arrs[0].ndim))
    out = []
    for a in arrs:
        b = np.full((a.shape[0], *tail), np.nan)
        b[(slice(None), *(slice(0, n) for n in a.shape[1:]))] = a
        out.append(b)
    return out


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def load_npz(path) -> tuple[dict, dict]:
    z = np.load(path, allow_pickle=False)
    arrays = {k: z[k] for k in z.files if k != "meta"}
    return arrays, json.loads(str(z["meta"]))

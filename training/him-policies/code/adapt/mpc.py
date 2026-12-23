"""Reduced-order model-predictive controller: the prior under the residual experts.

The controller plans the base's forward speed and yaw rate over a short horizon
and turns the first step of the plan into wheel-velocity targets. The legs get
no prior (the default stance); the residual policy trained by PPO on top of it
(``AdaptActor`` mode ``expert``) adds whatever the reduced model cannot express:
leg motion, lateral motion, slip, rolling resistance, terrain.

Model (per environment, body frame, decoupled axes)::

    v_{k+1} = v_k + dt * a_k            forward speed, a = net acceleration
    w_{k+1} = w_k + dt * alpha_k        yaw rate

Quadratic program over the horizon N, one per axis::

    min_u  q * sum (v_k - v_ref)^2 + r * sum u_k^2 + s * sum (u_k - u_{k-1})^2
    s.t.   lo <= u_k <= hi

Forward-acceleration bounds come from the physics the expert can see:

    drive / brake   4 * tau(omega) / (r * m), tau from the DC-motor torque-speed
                    line at the current wheel speed and supply voltage
    traction        mu * g * cos(tilt), times a margin
    gravity         the slope's own acceleration, g * g_b[x], is added to both

The reference speed is clipped to the no-load wheel speed (a reference
governor), which is the speed constraint. The program is condensed and solved
with accelerated projected gradient (FISTA) for a fixed number of iterations,
batched over all environments, so the controller is a pure, differentiable-free
function of the ``mpc_state`` observation group and can be recomputed inside the
PPO update.

Wheel targets: the velocity loop is ``tau = kd * (omega_target - omega)``, so a
planned acceleration needs a lead of ``m * a_wheel * r / (4 * kd)`` on top of the
kinematic speed; yaw is a skid-steer speed difference between the two sides,
sized for the yaw rate the plan reaches ``yaw_lead_s`` ahead.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import torch.nn as nn
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from .privileged import _factor, _field

G = 9.81
MPC_STATE_KEY = "mpc_state"
# command 3, base linear velocity 3, base angular velocity 3, projected gravity 3,
# wheel speeds 4, wheel friction 1, robot mass / nominal 1, supply voltage factor 1
MPC_STATE_DIM = 19
# first planned acceleration, next planned speed, first yaw acceleration,
# acceleration bounds (2), governed reference speed
MPC_PLAN_DIM = 6

DEFAULTS = {
    "horizon": 25,          # plan steps
    "plan_dt": 0.04,        # seconds per plan step (1 s horizon)
    "q_v": 1.0,             # speed error weight
    "r_a": 0.02,            # acceleration weight
    "s_j": 0.2,             # acceleration-change weight (jerk)
    "q_w": 1.0,
    "r_alpha": 0.01,
    "s_alpha": 0.1,
    "alpha_max": 8.0,       # rad/s^2
    "mu_margin": 0.8,       # share of the friction cone the plan may use
    "speed_margin": 0.95,   # share of the no-load wheel speed the plan may use
    "skid": 1.5,            # skid-steer track expansion (effective / geometric)
    "yaw_lead_s": 0.2,      # the side-speed difference follows the yaw plan this far ahead
    "iters": 30,
}


# --- ROBOT PARAMETERS (read from the built env) ---
def _action_names(term) -> list[str]:
    for attr in ("_joint_names", "target_names", "_target_names"):
        names = getattr(term, attr, None)
        if names:
            return list(names)
    raise RuntimeError(f"cannot read the joint names of action term {term}")


def mpc_params(env) -> dict:
    """Wheel geometry, actuator and action-space facts the controller needs."""
    uenv = getattr(env, "unwrapped", env)
    am = uenv.action_manager
    names, scales, offsets = [], [], []
    for t in am.active_terms:
        term = am.get_term(t)
        n = _action_names(term)
        names += n
        scales += [float(x) for x in term._scale[0].reshape(-1).tolist()][: len(n)]
        offsets += [float(x) for x in term._offset[0].reshape(-1).tolist()][: len(n)]
    wheel_idx = [i for i, n in enumerate(names) if n.endswith("_wheel_joint")]
    wheel_names = [names[i] for i in wheel_idx]
    if len(wheel_idx) != 4:
        raise RuntimeError(f"expected 4 wheel actions, found {wheel_names}")

    robot = uenv.scene["robot"]
    act = next(a for a in robot.actuators if all(n.endswith("_wheel_joint") for n in a.target_names))
    order = [list(act.target_names).index(n) for n in wheel_names]

    m = uenv.sim.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base = int(robot.indexing.body_ids[0])
    side, direction, half = [], [], []
    for n in wheel_names:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid < 0:  # entity joints carry the entity prefix in the compiled model
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}")
        body = m.jnt_bodyid[jid]
        y = float(d.xpos[body][1] - d.xpos[base][1])
        side.append(1.0 if y > 0 else -1.0)
        half.append(abs(y))
        # Positive spin about +y rolls the wheel forward.
        direction.append(1.0 if d.xaxis[jid][1] > 0 else -1.0)
    radius = [float(m.geom_size[g][0]) for g in range(m.ngeom)
              if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith("_wheel_collision")]
    return {
        "num_actions": len(names),
        "wheel_idx": wheel_idx,
        "wheel_names": wheel_names,
        "wheel_scale": [scales[i] for i in wheel_idx],
        "wheel_offset": [offsets[i] for i in wheel_idx],
        "side": side,
        "direction": direction,
        "half_track": float(np.mean(half)),
        "radius": float(np.mean(radius)),
        "mass": float(m.body_subtreemass[base]),
        "wheel_kd": float(act.default_damping[0][order].mean()),
        "saturation": float(act.saturation_effort[0][order].mean()),
        "no_load_speed": float(act.velocity_limit_motor[0][order].mean()),
        "torque_cap": float(act.force_limit[0][order].mean()),
        "policy_dt": float(uenv.step_dt),
    }


# --- OBSERVATION GROUP ---
class mpc_state:
    """Privileged state the controller plans from (layout: ``MPC_STATE_DIM``)."""

    def __init__(self, cfg, env) -> None:
        robot = env.scene["robot"]
        idx = robot.indexing
        self.robot = robot
        names = list(robot.joint_names)
        self.wheel_ids = torch.tensor([i for i, n in enumerate(names) if n.endswith("_wheel_joint")],
                                      device=env.device)
        self.wheel_geoms = idx.geom_ids[cfg.params["wheel_cfg"].geom_ids]
        self.bodies = idx.body_ids
        self.mass0 = float(np.asarray(env.sim.mj_model.body_mass)[self.bodies.cpu().numpy()].sum())

    def __call__(self, env, wheel_cfg) -> torch.Tensor:
        data = self.robot.data
        cmd = env.command_manager.get_command("twist")[:, :3]
        mu = _field(env, "geom_friction", self.wheel_geoms)[..., 0].mean(1, keepdim=True)
        mass = _field(env, "body_mass", self.bodies).sum(1, keepdim=True) / self.mass0
        k_v = _factor(env, "k_v").unsqueeze(-1)
        return torch.cat([
            cmd, data.root_link_lin_vel_b, data.root_link_ang_vel_b, data.projected_gravity_b,
            data.joint_vel[:, self.wheel_ids], mu, mass, k_v,
        ], dim=-1)


def mpc_state_group() -> ObservationGroupCfg:
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from .privileged import WHEEL_GEOMS

    return ObservationGroupCfg(
        terms={"mpc_state": ObservationTermCfg(
            func=mpc_state, params={"wheel_cfg": SceneEntityCfg("robot", geom_names=(WHEEL_GEOMS,))})},
        concatenate_terms=True,
        enable_corruption=False,
    )


# --- CONTROLLER ---
def _condensed(n: int, dt: float, q: float, r: float, s: float):
    """Hessian of the condensed program and L^T 1 (speed = v0 + L u)."""
    L = dt * torch.tril(torch.ones(n, n))
    D = torch.eye(n) - torch.diag(torch.ones(n - 1), -1)
    D[0, 0] = 0.0  # no previous acceleration: the controller is stateless
    H = q * L.T @ L + r * torch.eye(n) + s * D.T @ D
    step = 1.0 / torch.linalg.eigvalsh(H).max()
    return H, L.T @ torch.ones(n), step


class WheelMPC(nn.Module):
    def __init__(self, params: dict, **cfg) -> None:
        super().__init__()
        c = {**DEFAULTS, **cfg}
        self.c = c
        self.p = params
        n, dt = int(c["horizon"]), float(c["plan_dt"])
        for name, (q, r, s) in (("v", (c["q_v"], c["r_a"], c["s_j"])),
                                ("w", (c["q_w"], c["r_alpha"], c["s_alpha"]))):
            H, lt1, step = _condensed(n, dt, q, r, s)
            self.register_buffer(f"H_{name}", H, persistent=False)
            self.register_buffer(f"lt1_{name}", lt1, persistent=False)
            setattr(self, f"step_{name}", float(step))
            setattr(self, f"q_{name}", float(q))
        f32 = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
        self.register_buffer("wheel_idx", torch.tensor(params["wheel_idx"]), persistent=False)
        self.register_buffer("side", f32(params["side"]), persistent=False)
        self.register_buffer("direction", f32(params["direction"]), persistent=False)
        self.register_buffer("scale", f32(params["wheel_scale"]), persistent=False)
        self.register_buffer("offset", f32(params["wheel_offset"]), persistent=False)

    def _solve(self, H, lt1, q, step, e0, lo, hi) -> torch.Tensor:
        """FISTA on min 0.5 u'Hu + q e0 (L'1)'u, lo <= u <= hi. e0 = v0 - v_ref."""
        n = H.shape[0]
        lo, hi = lo.unsqueeze(-1), hi.unsqueeze(-1)
        u = torch.clamp((-e0 / (n * self.c["plan_dt"])).unsqueeze(-1).expand(-1, n), lo, hi)
        y, t = u, 1.0
        lin = q * e0.unsqueeze(-1) * lt1
        for _ in range(int(self.c["iters"])):
            u_new = torch.clamp(y - step * (y @ H + lin), lo, hi)
            t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
            y = u_new + ((t - 1.0) / t_new) * (u_new - u)
            u, t = u_new, t_new
        return u

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """mpc_state [B, 19] -> (prior action [B, num_actions], plan features [B, 6])."""
        p, c = self.p, self.c
        cmd, v, w, g = state[:, 0:3], state[:, 3:6], state[:, 6:9], state[:, 9:12]
        wheel_vel, mu, mass_ratio, k_v = state[:, 12:16], state[:, 16], state[:, 17], state[:, 18]
        r, kd = p["radius"], p["wheel_kd"]
        m = p["mass"] * mass_ratio
        v_nl = p["no_load_speed"] * k_v

        # Forward axis: reference governor, then acceleration bounds.
        v_max = c["speed_margin"] * v_nl * r
        v_ref = torch.maximum(torch.minimum(cmd[:, 0], v_max), -v_max)
        omega = (wheel_vel * self.direction).mean(-1)  # forward wheel speed
        sat = p["saturation"] * k_v
        tau_drive = torch.clamp(sat * (1.0 - omega / v_nl), 0.0, p["torque_cap"])
        tau_brake = torch.clamp(sat * (1.0 + omega / v_nl), 0.0, p["torque_cap"])
        a_traction = c["mu_margin"] * mu * G * (-g[:, 2]).clamp(min=0.0)
        a_slope = G * g[:, 0]
        hi = torch.minimum(4.0 * tau_drive / (r * m), a_traction) + a_slope
        lo = -torch.minimum(4.0 * tau_brake / (r * m), a_traction) + a_slope
        lo = torch.minimum(lo, hi)
        u = self._solve(self.H_v, self.lt1_v, self.q_v, self.step_v, v[:, 0] - v_ref, lo, hi)

        # Yaw axis.
        am = float(c["alpha_max"])
        alpha_lim = torch.full_like(lo, am)
        ua = self._solve(self.H_w, self.lt1_w, self.q_w, self.step_w, w[:, 2] - cmd[:, 2],
                         -alpha_lim, alpha_lim)

        dt = p["policy_dt"]
        a0, alpha0 = u[:, 0], ua[:, 0]
        v_next = v[:, 0] + dt * a0
        # No yaw torque lead exists in the velocity loop, so steer toward the
        # yaw rate the plan reaches a little ahead instead of the next step's.
        lead = max(1, min(ua.shape[1], round(c["yaw_lead_s"] / c["plan_dt"])))
        w_next = w[:, 2] + c["plan_dt"] * ua[:, :lead].sum(-1)

        # Wheel targets: kinematic speed per side plus the torque lead.
        tau_ff = m * (a0 - a_slope) * r / 4.0
        ground = v_next.unsqueeze(-1) - self.side * c["skid"] * p["half_track"] * w_next.unsqueeze(-1)
        target = self.direction * (ground / r + (tau_ff / kd).unsqueeze(-1))
        target = torch.maximum(torch.minimum(target, v_nl.unsqueeze(-1)), -v_nl.unsqueeze(-1))

        prior = state.new_zeros(state.shape[0], p["num_actions"])
        prior[:, self.wheel_idx] = (target - self.offset) / self.scale
        plan = torch.stack([a0, v_next, alpha0, lo, hi, v_ref], dim=-1)
        return prior, plan

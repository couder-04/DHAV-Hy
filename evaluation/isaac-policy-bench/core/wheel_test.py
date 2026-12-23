"""Free-rolling wheel: how much does a rolling-resistance value in METRES slow it down?

Three ways to get the answer, which must agree (tests/test_rolling.py):
  analytic : a = - r * tau / (I + m r^2) with tau = rr_m * N, for a wheel of mass m, axle inertia I (rolling without
             slipping, Coulomb rolling torque). Derivation in the comment below.
  mujoco   : contact rolling friction, condim 6, friction = (mu, 0, rr_m). This is the MuJoCo convention the bench and
             the organisers' simulator use.
  explicit : condim 3 (no rolling friction in the contact, like training) plus the explicit axle drag torque
             tau = -rr_m * N * tanh(omega/omega0) from core.ground.rolling_resistance_torque. This is the method used
             in Isaac Sim, where PhysX has no rolling-friction contact parameter.

Derivation: friction force F (backward) at the contact point, rolling v = omega r, axle torque tau resisting spin:
    m dv/dt = -F,   I domega/dt = F r - tau,   dv/dt = r domega/dt   =>   F = m r tau / (I + m r^2),  a = -F/m.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import ground

R = ground.WHEEL_RADIUS_M
HALF_W = 0.027
G = 9.81


def _xml(mass: float, mu: float, rr_m: float, condim: int) -> str:
    return f"""
<mujoco><option timestep="0.0005" integrator="RK4" cone="elliptic" impratio="100"/>
<worldbody>
  <geom name="floor" type="plane" size="0 0 0.05" condim="{condim}" friction="{mu} 0 {rr_m if condim == 6 else 0}"/>
  <body name="wheel" pos="0 0 {R}">
    <freejoint/>
    <geom name="w" type="cylinder" size="{R} {HALF_W}" quat="0.707107 0.707107 0 0" mass="{mass}"
          condim="{condim}" friction="{mu} 0 {rr_m if condim == 6 else 0}"/>
  </body>
</worldbody></mujoco>"""


def wheel_inertia(mass: float):
    """(axle inertia I, mass m) of the test wheel as MuJoCo computes it from the cylinder geometry."""
    m = mujoco.MjModel.from_xml_string(_xml(mass, 0.6, 0.0, 3))
    b = m.body("wheel").id
    return float(m.body_inertia[b][1]), float(m.body_mass[b])    # cylinder axis is body y after the geom quat? see test


def analytic_decel(rr_m: float, load_n: float, mass: float, axle_inertia: float) -> float:
    tau = rr_m * load_n
    return -R * tau / (axle_inertia + mass * R * R)


def run(mode: str, rr_m: float, v0: float = 3.0, t_end: float = 1.0, mass: float = 5.73, mu: float = 0.6) -> dict:
    """Roll a wheel at v0 for t_end seconds; return the measured mean deceleration (m/s^2) and final speed."""
    assert mode in ("mujoco", "explicit")
    m = mujoco.MjModel.from_xml_string(_xml(mass, mu, rr_m, 6 if mode == "mujoco" else 3))
    d = mujoco.MjData(m)
    d.qpos[:3] = [0, 0, R]
    d.qvel[0] = v0
    d.qvel[4] = v0 / R                                       # free-joint angular velocity is body-frame; body y = axle
    mujoco.mj_forward(m, d)
    b = m.body("wheel").id
    load = mass * G
    t_meas0, v_meas0 = 0.2, None
    while d.time < t_end:
        if mode == "explicit":
            Rm = d.xmat[b].reshape(3, 3)
            w_world = d.cvel[b][0:3]
            d.xfrc_applied[b, 3:6] = ground.rolling_friction_torque_vec(rr_m, load, w_world)
        mujoco.mj_step(m, d)
        if v_meas0 is None and d.time >= t_meas0:
            v_meas0 = float(d.qvel[0])
    v1 = float(d.qvel[0])
    return {"decel": (v1 - v_meas0) / (d.time - t_meas0), "v_end": v1, "v_start": v_meas0}


def axle_inertia(mass: float = 5.73) -> float:
    m = mujoco.MjModel.from_xml_string(_xml(mass, 0.6, 0.0, 3))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = m.body("wheel").id
    # inertia about the body's own y axis (the axle): diag in the body inertial frame, rotated by body_iquat
    Ri = np.zeros(9)
    mujoco.mju_quat2Mat(Ri, m.body_iquat[b])
    Ri = Ri.reshape(3, 3)
    Iw = Ri @ np.diag(m.body_inertia[b]) @ Ri.T
    return float(Iw[1, 1])

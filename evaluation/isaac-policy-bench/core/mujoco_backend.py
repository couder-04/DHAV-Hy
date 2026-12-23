"""MuJoCo implementation of the Backend interface (core/episode.py).

Used on the laptop to check the whole pipeline (observation wiring, policy, action delay, torque law, P50 envelope,
metrics) with the real policy and the real robot model, because Isaac Sim cannot run there. It is NOT the Isaac Sim
physics; wheel contact is emulated with the training contact settings (friction mu, condim 3).
"""

from __future__ import annotations

import os
import tempfile

import mujoco
import numpy as np


def _terrain_scene(scene_xml: str, terrain) -> str:
    """Write a copy of the scene next to the original with the flat floor replaced by the terrain height field (data set later)."""
    txt = open(scene_xml).read()
    g = terrain.grid
    zmin, zmax = float(terrain.z.min()), float(terrain.z.max())
    old = '<geom name="floor" type="plane" size="0 0 0.05" material="groundplane" contype="1" conaffinity="1"/>'
    assert old in txt, "scene_xml floor geom not recognised"
    txt = txt.replace(old, f'<geom name="floor" type="hfield" hfield="terrain" pos="0 0 {zmin:.6f}" material="groundplane" contype="1" conaffinity="1"/>')
    hf = f'<hfield name="terrain" nrow="{g.ny}" ncol="{g.nx}" size="{(g.x1 - g.x0) / 2:.6f} {(g.y1 - g.y0) / 2:.6f} {zmax - zmin:.6f} 0.5"/>'
    txt = txt.replace("</asset>", hf + "</asset>")
    fd, path = tempfile.mkstemp(suffix=".xml", prefix="_terrain_", dir=os.path.dirname(os.path.abspath(scene_xml)))
    os.write(fd, txt.encode())
    os.close(fd)
    return path


class MujocoBackend:
    def __init__(self, scene_xml: str, joint_names, dt: float = 0.001, default_pos=None, init_z: float = 0.45,
                 contact: str = "training", contact_override: tuple | None = None, terrain=None):
        assert contact in ("training", "xml")
        self.contact = contact
        self.contact_override = contact_override      # (condim, torsional, rolling) for ablations
        self.native_rolling_friction = contact == "xml"   # condim 6: MuJoCo applies the rolling value itself
        self.rolling_m = 0.01                          # set per episode by set_rolling()
        self.terrain = terrain
        if terrain is not None:
            path = _terrain_scene(scene_xml, terrain)
            try:
                self.m = mujoco.MjModel.from_xml_path(path)
            finally:
                os.unlink(path)
            z = terrain.z
            self.m.hfield_data[:] = ((z - z.min()) / max(z.max() - z.min(), 1e-9)).ravel()
        else:
            self.m = mujoco.MjModel.from_xml_path(scene_xml)
        self.m.opt.timestep = dt
        self.d = mujoco.MjData(self.m)
        self.dt = dt
        self.names = list(joint_names)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in self.names])
        self.vadr = np.array([self.m.joint(n).dofadr[0] for n in self.names])
        # actuator index per policy joint: actuators are per-joint torque motors
        act = {int(self.m.actuator_trnid[i, 0]): i for i in range(self.m.nu)}
        self.aid = np.array([act[self.m.joint(n).id] for n in self.names])
        self.base = self.m.body("base").id
        self.wheel_bodies = [self.m.body(f"{p}_wheel").id for p in ("FL", "FR", "RL", "RR")]
        self.wheel_geoms = [self.m.geom(f"{p}_wheel_collision").id for p in ("FL", "FR", "RL", "RR")]
        self.floor = self.m.geom("floor").id
        self.default = np.asarray(default_pos, dtype=np.float64)
        self.init_z = init_z
        self.mass = float(sum(self.m.body_mass))
        self._m0 = self.m.body_mass.copy()
        self._i0 = self.m.body_inertia.copy()
        self._com0 = self.m.body_ipos.copy()
        self.d.qpos[:] = self.m.qpos0
        self.explicit_passive = False                    # joint damping / friction are MuJoCo's own
        self._solref0 = self.m.geom_solref[self.wheel_geoms].copy()
        self._contact_per_wheel = False

    @property
    def time(self) -> float:
        return float(self.d.time)

    def set_rolling(self, rr_m: float):
        """Episode's rolling-resistance value (metres), used as the contact rolling friction in condim-6 mode."""
        self.rolling_m = float(rr_m)

    def reset(self, spawn_xy, slope_deg, static_friction, dynamic_friction, restitution, mass_err_kg, com_err_m, ground_z=0.0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        m.geom_solref[self.wheel_geoms] = self._solref0
        # training contact: wheel condim 3, friction mu; floor friction equal so the pair combines to mu
        if self.contact == "training":
            for g in self.wheel_geoms + [self.floor]:
                m.geom_condim[g] = 3
                m.geom_friction[g] = [static_friction, 0.005, 0.0001]
        else:                                  # the MJCF's condim-6 contact, with mu following the episode (rolling 0.01 m as shipped)
            cd, tors, roll = self.contact_override or (6, 0.02, self.rolling_m)
            for g in self.wheel_geoms + [self.floor]:
                m.geom_condim[g] = cd
                m.geom_friction[g] = [static_friction, tors, roll]
        if self.terrain is None:                 # (with a height field the ground is the terrain; slope is not combined with it)
            a = np.radians(slope_deg)
            m.geom_quat[self.floor] = [np.cos(-a / 2), 0.0, np.sin(-a / 2), 0.0]    # +slope = uphill toward +x
            m.geom_pos[self.floor] = [spawn_xy[0], 0.0, 0.0]
        m.body_mass[:] = self._m0
        m.body_inertia[:] = self._i0
        m.body_ipos[:] = self._com0
        m_new = max(float(self._m0[self.base]) + float(mass_err_kg), 0.5)
        m.body_mass[self.base] = m_new
        if self._m0[self.base] > 0:
            m.body_inertia[self.base] = self._i0[self.base] * (m_new / float(self._m0[self.base]))
        m.body_ipos[self.base] = self._com0[self.base] + np.asarray(com_err_m)
        self.mass = float(sum(m.body_mass))
        d.qpos[:3] = [spawn_xy[0], spawn_xy[1], self.init_z + ground_z]
        if self.terrain is None and slope_deg:
            a = np.radians(-slope_deg)
            d.qpos[3:7] = [np.cos(a / 2), 0.0, np.sin(a / 2), 0.0]                  # match IsaacBackend slope spawn
        else:
            d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[self.qadr] = self.default
        mujoco.mj_forward(m, d)

    def state(self):
        d = self.d
        R = d.xmat[self.base].reshape(3, 3)
        w_world = R @ d.qvel[3:6]                        # free-joint angular velocity is in the body frame
        wp = np.array([d.xpos[b] for b in self.wheel_bodies])
        # world-frame velocity of each wheel body at its own centre. NOT cvel: that is relative to the robot's centre of mass, so its
        # linear part contained the wheel's spin x lever arm (5.5, -0.3, 15.9 m/s reported for a wheel really moving at 2.95, 0, 0.06)
        res = np.zeros((4, 6))
        for i, b in enumerate(self.wheel_bodies):
            mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, b, res[i], 0)
        wv, ww = res[:, 3:6].copy(), res[:, 0:3].copy()
        return {"q": d.qpos[self.qadr].copy(), "dq": d.qvel[self.vadr].copy(), "quat_wxyz": d.qpos[3:7].copy(),
                "ang_vel_world": w_world, "lin_vel_world": d.qvel[0:3].copy(), "pos": d.qpos[0:3].copy(),
                "wheel_pos": wp, "wheel_vel": wv, "wheel_angvel": ww}

    def wheel_normal_loads(self):
        loads = np.zeros(4)
        f = np.zeros(6)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            for wi, g in enumerate(self.wheel_geoms):
                if g in (con.geom1, con.geom2):
                    mujoco.mj_contactForce(self.m, self.d, i, f)
                    loads[wi] += abs(f[0])
        return loads

    def apply_torque(self, tau):
        self.d.ctrl[self.aid] = tau

    def set_wheel_contact(self, mu4, k4, c4):
        """Per-wheel contact of the ground under each wheel (core/environment.py): friction mu and, if k > 0, a spring-damper
        contact (MuJoCo's direct stiffness/damping form of solref, N/m and N s/m). The wheel geoms take priority so that their
        values are the ones used. MuJoCo reference only: the Isaac backend does the same with PhysX materials."""
        m = self.m
        if not self._contact_per_wheel:
            m.geom_priority[self.wheel_geoms] = 1
            self._contact_per_wheel = True
        for i, g in enumerate(self.wheel_geoms):
            m.geom_friction[g, 0] = mu4[i]
            m.geom_solref[g] = [-k4[i], -c4[i]] if k4[i] > 0 else self._solref0[i]

    def apply_base_force(self, f3):
        """Extra world-frame force on the trunk (air drag); call AFTER apply_wheel_wrench, which clears the array."""
        self.d.xfrc_applied[self.base, :3] = f3

    def apply_wheel_wrench(self, f43, t43):
        """World-frame force and torque on each wheel body for the next physics step (reaction goes to the world)."""
        self.d.xfrc_applied[:] = 0.0
        for b, f, t in zip(self.wheel_bodies, f43, t43):
            self.d.xfrc_applied[b, :3] = f
            self.d.xfrc_applied[b, 3:6] = t

    def step(self):
        mujoco.mj_step(self.m, self.d)

    def add_base_velocity(self, dv):
        self.d.qvel[0:3] += np.asarray(dv)

"""Builds an MJX-friendly MjModel from the robot XML, standing on the MK8 training heightfield (copied from MK7 unchanged).

Changes vs the official file (robot dynamics are untouched):
  * visual mesh geoms and mesh assets removed (no mass: every body has <inertial>)
  * all sensors removed, then gyro + velocimeter re-added on the official "imu" site
  * the big terrain heightfield (terrain.py) is added; there is no floor plane
  * WHEELS ARE SPHERES (r = 0.086) instead of cylinders. MJX has no heightfield-cylinder or
    box-cylinder collision; sphere-heightfield exists. On a plane the contact is identical, the
    only difference is that a sphere has no flat edges. Check final policies in the interactive
    tester, which uses the true cylinder.
  * collision: ONLY the 4 wheel spheres touch the terrain (contype=1, conaffinity=0, so the
    robot never collides with itself). Trunk and legs are disabled (cylinders cannot hit a
    heightfield in MJX, and the trunk-heightfield box test is slow); a collapsed robot ends
    the episode via the base-height and knee-height terminations.
  * wheels copy the official robot constants (full-collision setting): condim 3 / priority 1 / solimp
  * timestep 0.005, implicitfast integrator, pyramidal cone
"""

import mujoco
import numpy as np

import constants as C
import terrain as T


def build_mj_model() -> mujoco.MjModel:
    xml_path = C.OFFICIAL_XML or C.find_robot_xml(required=True)
    spec = mujoco.MjSpec.from_file(str(xml_path))

    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(g)
    for m in list(spec.meshes):
        spec.delete(m)

    for s in list(spec.sensors):
        spec.delete(s)
    gyro = spec.add_sensor()
    gyro.name = "imu_ang_vel"
    gyro.type = mujoco.mjtSensor.mjSENS_GYRO
    gyro.objtype = mujoco.mjtObj.mjOBJ_SITE
    gyro.objname = "imu"
    vel = spec.add_sensor()
    vel.name = "imu_lin_vel"
    vel.type = mujoco.mjtSensor.mjSENS_VELOCIMETER
    vel.objtype = mujoco.mjtObj.mjOBJ_SITE
    vel.objname = "imu"

    for g in spec.geoms:
        if g.name.endswith("_wheel_collision"):
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.size = [C.WHEEL_RADIUS, 0.0, 0.0]
            g.quat = [1.0, 0.0, 0.0, 0.0]
            g.contype = 1
            g.conaffinity = 0
            g.condim = C.WHEEL_CONDIM
            g.priority = 1
            g.friction = [C.WHEEL_FRICTION_NOMINAL, C.WHEEL_TORSION, C.WHEEL_ROLLING]
            g.solimp = [C.WHEEL_SOLIMP[0], C.WHEEL_SOLIMP[1], C.WHEEL_SOLIMP[2], 0.5, 2.0]
        else:
            # Trunk and legs never collide: the trunk bottom is ~0.38 m up while obstacles are
            # <= 12 cm, so it can only touch the ground after the robot has collapsed, and a
            # collapsed robot (base < 0.18 m above ground, or a knee < 3 cm) ends the episode
            # anyway. Box-heightfield contact was ~2x the cost of everything else combined.
            g.contype = 0
            g.conaffinity = 0

    # Terrain heightfield. Rows run along +y, columns along +x; data is normalised to [0, 1]
    # and scaled by size[2]. The geom is placed so that world (0, 0) is the tile-grid corner.
    hf = T.build_heightfield(seed=0)
    ex, ey = T.world_size()
    h = spec.add_hfield()
    h.name = "terrain"
    # MuJoCo normalises hfield data by its maximum at compile time, so the height scale
    # (size[2]) MUST equal the real maximum or every height is wrong by max/size[2].
    hmax = float(hf.max())
    h.size = [ex / 2, ey / 2, hmax, 0.1]
    h.nrow, h.ncol = hf.shape
    h.userdata = (hf / hmax).astype(np.float32).flatten().tolist()
    g = spec.worldbody.add_geom()
    g.name = "terrain_geom"
    g.type = mujoco.mjtGeom.mjGEOM_HFIELD
    g.hfieldname = "terrain"
    g.pos = [ex / 2, ey / 2, 0.0]
    g.contype = 1
    g.conaffinity = 1
    g.condim = 3
    g.friction = [1.0, 0.005, 0.0001]

    spec.option.timestep = C.SIM_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if C.MJX_ELLIPTIC else mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.impratio = 100.0 if C.MJX_ELLIPTIC else 1.0
    spec.option.iterations = C.MJX_ITERATIONS
    spec.option.ls_iterations = C.MJX_ITERATIONS
    if C.MJX_PLANE:
        pl = spec.worldbody.add_geom()
        pl.name = "parity_plane"
        pl.type = mujoco.mjtGeom.mjGEOM_PLANE
        pl.size = [0.0, 0.0, 0.05]
        pl.pos = [ex / 2, ey / 2, 0.001]
        pl.contype = 1
        pl.conaffinity = 1
        pl.condim = 3
        pl.friction = [1.0, 0.005, 0.0001]

    model = spec.compile()
    _check(model, hf)
    return model


def _check(model: mujoco.MjModel, hf: np.ndarray) -> None:
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, 17)]
    assert names == C.JOINT_NAMES, f"joint order changed: {names}"
    for i in range(1, 17):
        assert model.jnt_qposadr[i] == 6 + i, "unexpected qpos layout"
        assert model.jnt_dofadr[i] == 5 + i, "unexpected dof layout"
    acts = [model.actuator_trnid[a, 0] for a in range(model.nu)]
    assert acts == list(range(1, 17)), f"actuator order != joint order: {acts}"
    mass = float(model.body_mass.sum())
    assert abs(mass - 22.914) < 0.05, f"robot mass {mass} != 22.914 (did a geom carry mass?)"
    assert model.nsensordata == 6, model.nsensordata
    assert model.nhfield == 1 and model.hfield_nrow[0] == hf.shape[0] and model.hfield_ncol[0] == hf.shape[1]


if __name__ == "__main__":
    m = build_mj_model()
    print("ok: nbody", m.nbody, "ngeom", m.ngeom, "hfield", m.hfield_nrow[0], "x", m.hfield_ncol[0],
          "mass", round(float(m.body_mass.sum()), 3))

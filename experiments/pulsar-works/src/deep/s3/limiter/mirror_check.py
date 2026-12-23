"""Check S4 joint/action mirroring against a reflected CPU MuJoCo trajectory."""

from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np

from deep.s4.mirror_table import JOINT_NAMES, action_entries, build_table, swap_side

POLAR = np.array([1, -1, 1])
AXIAL = -POLAR


def mirror_check(xml_path: Path) -> dict:
    """Drive the evaluator's model off the ground with paired asymmetric actions."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data, reflected = mujoco.MjData(model), mujoco.MjData(model)
    joints = [model.joint(f"{name}_joint") for name in JOINT_NAMES]
    joint_ids = np.array([joint.id for joint in joints])
    actuator_ids = np.array([
        int(np.flatnonzero(model.actuator_trnid[:, 0] == joint_id).item())
        for joint_id in joint_ids
    ])
    qpos = np.array([int(joint.qposadr[0]) for joint in joints])
    qvel = np.array([int(joint.dofadr[0]) for joint in joints])
    partners = np.array([JOINT_NAMES.index(swap_side(name)) for name in JOINT_NAMES])
    model_axes = model.jnt_axis[joint_ids]
    axis_dot = (model_axes[partners] * AXIAL * model_axes).sum(1)
    if not np.allclose(np.abs(axis_dot), 1, atol=1e-6):
        raise ValueError("evaluator's paired joint axes do not map under lateral reflection")
    signs = np.sign(axis_dot)
    table = build_table(action_entries())
    p, s = np.asarray(table.permutation), np.asarray(table.signs)
    rng = np.random.default_rng(7)
    data.qpos[2] = 2.0
    data.qpos[qpos] += rng.uniform(-0.015, 0.015, len(joints))
    data.qvel[:] = rng.uniform(-0.05, 0.05, model.nv)
    reflected.qpos[:3] = data.qpos[:3] * POLAR
    reflected.qpos[3:7] = data.qpos[3:7] * np.r_[1, AXIAL]
    reflected.qpos[qpos] = data.qpos[qpos[partners]] * signs
    reflected.qvel[:3] = data.qvel[:3] * POLAR
    reflected.qvel[3:6] = data.qvel[3:6] * AXIAL
    reflected.qvel[qvel] = data.qvel[qvel[partners]] * signs
    mujoco.mj_forward(model, data)
    mujoco.mj_forward(model, reflected)
    max_error = np.zeros((3, len(joints)))
    for _ in range(8):
        command = rng.uniform(-0.7, 0.7, len(joints))
        data.ctrl[actuator_ids] = command
        reflected.ctrl[actuator_ids] = command[partners] * signs
        substeps = round(0.02 / model.opt.timestep)
        mujoco.mj_step(model, data, nstep=substeps)
        mujoco.mj_step(model, reflected, nstep=substeps)
        expected = np.stack((data.qpos[qpos[p]], data.qvel[qvel[p]], command[p])) * s
        actual = np.stack((
            reflected.qpos[qpos], reflected.qvel[qvel], reflected.ctrl[actuator_ids],
        ))
        max_error = np.maximum(max_error, np.abs(expected - actual))
    sign_errors = (signs != s) | (partners != p)
    return {
        "xml": str(xml_path.resolve()), "seed": 7, "ticks": 8, "period_s": 0.02,
        "xml_sha256": sha256(xml_path.read_bytes()).hexdigest(), "mujoco": mujoco.__version__,
        "method": "CPU MuJoCo reflected initial state and actuator trajectory; "
                  "physical signs from MJCF axial-vector reflection",
        "joint_sign_errors": int(sign_errors.sum()),
        "joints": {
            name: {
                "partner": JOINT_NAMES[partners[index]],
                "expected_sign": int(signs[index]),
                "table_sign": int(s[index]),
                "sign_error": bool(sign_errors[index]),
                "max_position_error_rad": float(max_error[0, index]),
                "max_velocity_error_rad_s": float(max_error[1, index]),
                "max_action_error": float(max_error[2, index]),
            }
            for index, name in enumerate(JOINT_NAMES)
        },
    }

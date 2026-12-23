"""Assemble and configure a MuJoCo scene for one sampled world."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.terrain import terrain_xml
from deep.s0 import physics
from deep.s1.frame_layout import KNEE_JOINTS, WHEEL_JOINTS

if TYPE_CHECKING:
    # MuJoCo re-exports its native attributes without type stubs.
    from mujoco import MjModel  # pyright: ignore[reportAttributeAccessIssue]

ARENA_BYTES = 512 << 20


class SceneBuilder(Protocol):
    """Expose the organisers' XML assembly and scene file helpers."""

    _SCENE_LIGHT: str

    def _scene_header(self, name: str, robot_name: str, /) -> str: ...

    def write_scene(self, xml: str, filename: str, /) -> str | Path:
        """Save scene XML and return its path."""
        ...


class JointIndex(Protocol):
    """Map policy joint positions to simulator degrees of freedom."""

    dof_idx: Sequence[int] | NDArray[np.integer]


def scene_xml(
    scene_builder: SceneBuilder,
    world_parameters: Mapping[str, float],
    surface: Mapping[str, float],
    rng: np.random.Generator,
    scene_name: str,
) -> tuple[str, float, dict[str, float]]:
    """Return the full scene XML, deck height and named field spacings in metres."""
    terrain_body, deck_height_m, spacing_by_field_m = terrain_xml(world_parameters, surface, rng)
    xml = (
        scene_builder._scene_header(scene_name, "dhav1w")
        + "  <worldbody>\n"
        + scene_builder._SCENE_LIGHT
        + terrain_body
        + "  </worldbody>\n</mujoco>\n"
    )
    return xml, deck_height_m, spacing_by_field_m


def compile_model(
    mujoco_api: ModuleType, scene_path: Path | str, world_parameters: Mapping[str, float]
) -> MjModel:
    """Compile a scene and apply payload mass in kilograms at the recorded base offset."""
    payload_kg = world_parameters["payload_kg"]
    spec = mujoco_api.MjSpec.from_file(str(scene_path))
    # Dense terrain can overflow the default contact arena.
    with suppress(AttributeError):
        spec.memory = ARENA_BYTES
    if payload_kg > 0:
        payload_body = spec.body("base").add_body(
            name="s2_payload",
            pos=[world_parameters[name] for name in ("payload_x", "payload_y", "payload_z")],
        )
        payload_geom = payload_body.add_geom(
            name="s2_payload_geom",
            type=mujoco_api.mjtGeom.mjGEOM_BOX,
            size=[0.05, 0.05, 0.03],
            contype=0,
            conaffinity=0,
        )
        payload_geom.mass = float(payload_kg)
    model = spec.compile()
    if payload_kg < 0:
        base_body_id = mujoco_api.mj_name2id(model, mujoco_api.mjtObj.mjOBJ_BODY, "base")
        model.body_mass[base_body_id] = max(1.0, model.body_mass[base_body_id] + payload_kg)
    return model


def apply_model(
    mujoco_api: ModuleType,
    model: MjModel,
    world_parameters: Mapping[str, float],
    surface: Mapping[str, float],
    wheel_geom_ids: Sequence[int],
) -> list[int]:
    """Apply episode-wide mass and contact settings and return robot body IDs."""
    terrain_body_id = mujoco_api.mj_name2id(model, mujoco_api.mjtObj.mjOBJ_BODY, "terrain")
    payload_body_id = mujoco_api.mj_name2id(model, mujoco_api.mjtObj.mjOBJ_BODY, "s2_payload")
    robot_body_ids = [
        body_id
        for body_id in range(1, model.nbody)
        if body_id not in (terrain_body_id, payload_body_id)
        and model.body_rootid[body_id] != terrain_body_id
    ]
    for body_id in robot_body_ids:
        model.body_mass[body_id] *= world_parameters["link_mass"]
        model.body_inertia[body_id] *= world_parameters["link_mass"]
    for geom_id in wheel_geom_ids:
        # Wheel geoms take priority over terrain when MuJoCo combines contact settings.
        model.geom_friction[geom_id, 0] = surface["mu"]
        model.geom_friction[geom_id, 2] = surface["c_r"] * physics.WHEEL_RADIUS_M
        model.geom_size[geom_id, 0] *= 1 + world_parameters["wheel_radius"]
        if surface["sink_m"] > 0:
            # Approximate static penetration from the contact time constant.
            model.geom_solref[geom_id, 0] = np.clip(
                np.sqrt(surface["sink_m"] / physics.GRAVITY_M_S2) / 0.95, 0.002, 0.2
            )
        else:
            model.geom_solref[geom_id, 0] = world_parameters["softness_s"]
    return robot_body_ids


def apply_joints(
    model: MjModel, joint_index: JointIndex, world_parameters: Mapping[str, float]
) -> None:
    """Apply joint damping, armature and friction in policy order."""
    for joint_position in range(16):
        dof_index = joint_index.dof_idx[joint_position]
        model.dof_damping[dof_index] *= world_parameters["damping"]
        model.dof_armature[dof_index] *= world_parameters["armature"]
        if joint_position not in WHEEL_JOINTS:
            model.dof_frictionloss[dof_index] = world_parameters["joint_friction"] * (
                2.0 if joint_position in KNEE_JOINTS else 1.0
            )

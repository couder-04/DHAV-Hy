"""Read support geometry from the compiled robot in its policy stance."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.episode_world import EpisodeScene


@dataclass(frozen=True)
class StanceGeometry:
    """CoM height, longitudinal support distances, track and mass in SI units."""

    height_m: float
    front_distance_m: float
    rear_distance_m: float
    track_width_m: float
    mass_kg: float
    base_clearance_m: float


class StanceRuntime(Protocol):
    """Expose the deploy stance and vertical spawn position."""

    spawn_z: float
    default_joint_pos: NDArray[np.floating]


def at_stance(scene: EpisodeScene, runtime: StanceRuntime) -> StanceGeometry:
    """Forward the compiled model at its deploy stance without stepping time."""
    model, data, index = scene.model, scene.data, scene.index
    scene.mujoco_api.mj_resetData(model, data)
    data.qpos[index.floating_base_qadr + 2] = runtime.spawn_z
    data.qpos[np.asarray(index.qpos_idx)] = runtime.default_joint_pos
    scene.mujoco_api.mj_forward(model, data)
    wheel_ids = scene.wheel_geom_ids
    wheels_m = data.geom_xpos[wheel_ids]
    center_m = data.subtree_com[index.base_id]
    support_z_m = np.mean(wheels_m[:, 2] - model.geom_size[wheel_ids, 0])
    front_m = np.mean(wheels_m[:2, 0])
    rear_m = np.mean(wheels_m[2:, 0])
    return StanceGeometry(
        height_m=float(center_m[2] - support_z_m),
        front_distance_m=float(front_m - center_m[0]),
        rear_distance_m=float(center_m[0] - rear_m),
        track_width_m=float(np.mean(wheels_m[::2, 1]) - np.mean(wheels_m[1::2, 1])),
        mass_kg=scene.mass_kg,
        base_clearance_m=float(data.xpos[index.base_id, 2] - support_z_m),
    )

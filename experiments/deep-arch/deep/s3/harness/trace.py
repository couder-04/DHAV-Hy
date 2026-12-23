"""Read the simulator fields absent from the collection truth row."""

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.episode_world import EpisodeScene


class GeometryTrace:
    """Measure base and inter-leg clearances on the current compiled scene."""

    def __init__(self, scene: EpisodeScene) -> None:
        self.scene = scene
        model, api = scene.model, scene.mujoco_api
        named_geoms = {}
        for geom_id in set(scene.wheel_geom_ids) | scene.leg_geom_ids:
            name = api.mj_id2name(model, api.mjtObj.mjOBJ_GEOM, geom_id)
            body_id = int(model.geom_bodyid[geom_id])
            body_name = api.mj_id2name(model, api.mjtObj.mjOBJ_BODY, body_id) or ""
            named_geoms[geom_id] = (name or str(geom_id), body_name[:2].upper())
        self.names = {geom: name for geom, (name, _) in named_geoms.items()}
        self.legs = [
            (geom, leg) for geom, (_, leg) in named_geoms.items() if leg in {"FL", "FR", "RL", "RR"}
        ]
        self.pairs = [
            (first, second)
            for index, (first, first_leg) in enumerate(self.legs)
            for second, second_leg in self.legs[index + 1 :]
            if first_leg != second_leg
        ]
        self.base_geoms = np.asarray(
            sorted(
                geom
                for geom in scene.leg_geom_ids
                if model.geom_bodyid[geom] == scene.index.base_id
            ),
            dtype=int,
        )

    def contacts(self) -> tuple[float, list[str]]:
        """Return the peak contact force in N and leg-ground geometry pairs."""
        scene, peak_n, leg_pairs = self.scene, 0.0, []
        force = np.empty(6)
        for index in range(scene.data.ncon):
            contact = scene.data.contact[index]
            scene.mujoco_api.mj_contactForce(scene.model, scene.data, index, force)
            peak_n = max(peak_n, float(np.linalg.norm(force[:3])))
            first, second = int(contact.geom1), int(contact.geom2)
            if second in scene.terrain_geom_ids:
                first, second = second, first
            if first in scene.terrain_geom_ids and second in scene.leg_geom_ids:
                terrain_name = scene.mujoco_api.mj_id2name(
                    scene.model, scene.mujoco_api.mjtObj.mjOBJ_GEOM, first
                )
                leg_pairs.append(f"{self.names[second]}:{terrain_name or first}")
        return peak_n, leg_pairs

    def clearances(self, rotation: NDArray) -> dict:
        """Return metre clearances along the current heading and terrain normal."""
        scene = self.scene
        data, model = scene.data, scene.model
        base_id = scene.index.base_id
        normal = scene.terrain_normal
        front_wheels_m = data.geom_xpos[scene.wheel_geom_ids[:2]]
        relative_com_m = front_wheels_m - data.subtree_com[base_id]
        # Use the compiled collision extents to locate the lower front of the base.
        front_clearance_m = float(data.xpos[base_id] @ normal)
        if self.base_geoms.size:
            for geom_id in self.base_geoms:
                axes = data.geom_xmat[geom_id].reshape(3, 3)
                center_m = data.geom_xpos[geom_id]
                bounds = model.geom_aabb[geom_id]
                center_m = center_m + axes @ bounds[:3]
                local_heading = axes.T @ rotation[:, 0]
                local_normal = axes.T @ normal
                front_axis = int(np.argmax(np.abs(local_heading)))
                offset_m = -np.sign(local_normal) * bounds[3:]
                offset_m[front_axis] = np.sign(local_heading[front_axis]) * bounds[3 + front_axis]
                front_clearance_m = min(
                    front_clearance_m, float(center_m @ normal + offset_m @ local_normal)
                )
        pair_distance_m = min(
            (
                scene.mujoco_api.mj_geomDistance(model, data, first, second, 10.0, None)
                for first, second in self.pairs
            ),
            default=float(np.linalg.norm(front_wheels_m[0] - front_wheels_m[1])),
        )
        return {
            "front_clearance_m": front_clearance_m,
            "front_wheel_minus_com_m": float(np.min(relative_com_m @ rotation[:, 0])),
            "pair_distance_m": float(pair_distance_m),
        }

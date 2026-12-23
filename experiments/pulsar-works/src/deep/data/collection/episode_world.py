"""Set up the per-episode model and apply forces and grip patches during a rollout."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.scene import SceneBuilder, apply_joints, apply_model, compile_model
from deep.data.collection.terrain import TERRAIN_GEOM_GROUP, terrain_rotation
from deep.s1.frame_layout import WHEEL_JOINTS

if TYPE_CHECKING:
    # MuJoCo re-exports its native attributes without type stubs.
    from mujoco import MjData, MjModel  # pyright: ignore[reportAttributeAccessIssue]

STICK_GAP_M = 0.02


@dataclass(frozen=True)
class SimulationStack:
    """Hold the organiser evaluator, driver helpers and scene builder modules."""

    evaluator: ModuleType
    driver_api: ModuleType
    scene_builder: SceneBuilder


@dataclass(frozen=True, kw_only=True)
class EpisodeScene:
    """Hold MuJoCo objects and terrain/contact indices for a compiled episode."""

    mujoco_api: ModuleType
    model: MjModel
    data: MjData
    index: Any  # Evaluator-provided indices for its robot.
    wheel_geom_ids: list[int]
    terrain_geom_ids: set[int]
    leg_geom_ids: set[int]
    wheel_joint_ids: list[int]
    wheel_body_ids: list[int]
    terrain_rotation: NDArray[np.float64]
    mass_kg: float
    deck_height_m: float

    @property
    def terrain_normal(self) -> NDArray[np.float64]:
        """Return the float64 (3,) terrain normal in world coordinates."""
        return self.terrain_rotation[:, 2]

    def joint_speed_rad_s(self) -> NDArray[np.float64]:
        """Read the float64 (16,) joint speeds in radians per second and policy order."""
        return np.array([self.data.qvel[self.index.dof_idx[index]] for index in range(16)])

    def joint_torque_nm(self) -> NDArray[np.float64]:
        """Read the float64 (16,) joint torques in N m and policy order."""
        return np.array(
            [self.data.actuator_force[self.index.act_idx[index]] for index in range(16)]
        )


def prepare_scene(
    stack: SimulationStack,
    scene_path: str | Path,
    world_parameters: Mapping[str, float],
    surface: Mapping[str, float],
    deck_height_m: float,
) -> EpisodeScene:
    """Compile the scene, apply fixed world settings and cache robot/terrain IDs."""
    mujoco = import_module("mujoco")
    driver_api = stack.driver_api
    model = compile_model(mujoco, scene_path, world_parameters)
    wheel_geom_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in driver_api.FOOT_GEOM_NAMES
    ]
    apply_model(mujoco, model, world_parameters, surface, wheel_geom_ids)
    data = mujoco.MjData(model)
    index = stack.evaluator.index_model(model)
    apply_joints(model, index, world_parameters)
    # MuJoCo caches quantities derived from the masses and inertias.
    mujoco.mj_setConst(model, data)
    terrain_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    terrain_geom_ids = set(
        int(geom_id) for geom_id in np.flatnonzero(model.geom_bodyid == terrain_body_id)
    )
    robot_geom_ids = {
        geom_id
        for geom_id in range(model.ngeom)
        if geom_id not in terrain_geom_ids and model.geom_contype[geom_id]
    }
    wheel_joint_ids = [
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, driver_api.POLICY_JOINT_NAMES[joint_position]
        )
        for joint_position in WHEEL_JOINTS
    ]
    return EpisodeScene(
        mujoco_api=mujoco,
        model=model,
        data=data,
        index=index,
        wheel_geom_ids=wheel_geom_ids,
        terrain_geom_ids=terrain_geom_ids,
        leg_geom_ids=robot_geom_ids - set(wheel_geom_ids),
        wheel_joint_ids=wheel_joint_ids,
        wheel_body_ids=[int(model.jnt_bodyid[joint_id]) for joint_id in wheel_joint_ids],
        terrain_rotation=terrain_rotation(world_parameters),
        # The trunk subtree includes the legs, wheels and payload. The total
        # model mass also includes the terrain body's density mass.
        mass_kg=float(model.body_subtreemass[index.base_id]),
        deck_height_m=deck_height_m,
    )


class EpisodeWorld:
    """Track disturbances, terrain grip and distance travelled in one episode."""

    def __init__(
        self,
        scene: EpisodeScene,
        world_parameters: Mapping[str, float],
        surface: Mapping[str, float],
        duration_s: float,
        rng: np.random.Generator,
    ) -> None:
        self.scene = scene
        self.world_parameters = world_parameters
        self.surface = surface
        self.pushes = [
            (
                rng.uniform(1.0, duration_s - 1.0),
                world_parameters["push_dv"],
                rng.uniform(0, 2 * np.pi),
            )
            for _ in range(int(world_parameters["push_count"]))
        ]
        if world_parameters["start"] == 3:
            self.pushes.append((0.1, rng.uniform(0, 2.2), rng.uniform(0, 2 * np.pi)))
        self.scripted_push: tuple[float, float, float, float] | None = None
        self._scripted_push_heading_rad: float | None = None
        self.patch_signs = rng.choice([-1.0, 1.0], max(1, int(world_parameters["patch_count"])))
        self._patch_ticks: tuple[int, ...] | None = None
        self.probe_start_s = (
            rng.uniform(2.0, max(2.5, duration_s - 4.0))
            if world_parameters["probe_on"] > 0.5
            else None
        )
        self.distance_m = 0.0
        self.grip = surface["mu"]
        self.velocity_world_m_s = np.zeros(3)
        self._down = np.array([0.0, 0.0, -1.0])
        self._ray_geom_id = np.zeros(1, np.int32)
        self._terrain_mask = np.zeros(6, np.uint8)
        self._terrain_mask[TERRAIN_GEOM_GROUP] = 1

    def is_probe_active(self, elapsed_s: float) -> bool:
        """Return whether the probe takes control of the commands at this time."""
        return (
            self.probe_start_s is not None
            and self.probe_start_s <= elapsed_s < self.probe_start_s + 3.0
        )

    def apply_forces(self, elapsed_s: float) -> bool:
        """Set forces for the next tick and return whether a push was recent."""
        scene = self.scene
        forces = scene.data.xfrc_applied
        base_id = scene.index.base_id
        forces[:] = 0.0
        for start_s, delta_speed_m_s, angle_rad in self.pushes:
            if start_s <= elapsed_s < start_s + 0.1:
                force_n = scene.mass_kg * delta_speed_m_s / 0.1
                forces[base_id, :3] += force_n * np.array(
                    [np.cos(angle_rad), np.sin(angle_rad), 0.0]
                )
        if self.scripted_push is not None:
            start_s, duration_s, delta_speed_m_s, angle_rad = self.scripted_push
            if start_s <= elapsed_s + 1e-9 < start_s + duration_s:
                if self._scripted_push_heading_rad is None:
                    forward = scene.data.xmat[base_id].reshape(3, 3)[:, 0]
                    self._scripted_push_heading_rad = float(np.arctan2(forward[1], forward[0]))
                heading_angle_rad = self._scripted_push_heading_rad + angle_rad
                forces[base_id, :3] += (
                    scene.mass_kg
                    * delta_speed_m_s
                    / duration_s
                    * np.array([np.cos(heading_angle_rad), np.sin(heading_angle_rad), 0.0])
                )
        if self.world_parameters["start"] == 2 and elapsed_s < 0.1:
            forces[base_id, 3] += 40.0
        speed_m_s = np.linalg.norm(self.velocity_world_m_s)
        forces[base_id, :3] += (
            -0.5 * 1.225 * self.world_parameters["air_cda"] * speed_m_s * self.velocity_world_m_s
        )
        if self.surface["stick_n"] > 0:
            self._apply_adhesion()
        if self.scripted_push is not None:
            start_s, duration_s, _, _ = self.scripted_push
            return start_s <= elapsed_s < start_s + duration_s + 0.5
        return any(start_s <= elapsed_s < start_s + 0.6 for start_s, _, _ in self.pushes)

    def set_wheel_grip(self, values: NDArray[np.float64]) -> None:
        """Set four sliding friction coefficients and record their mean."""
        self.scene.model.geom_friction[self.scene.wheel_geom_ids, 0] = values
        self.grip = float(np.mean(values))

    def _apply_adhesion(self) -> None:
        scene = self.scene
        for body_id, geom_id in zip(scene.wheel_body_ids, scene.wheel_geom_ids, strict=False):
            distance_m = scene.mujoco_api.mj_ray(
                scene.model,
                scene.data,
                scene.data.xpos[body_id].astype(np.float64),
                self._down,
                self._terrain_mask,
                1,
                body_id,
                self._ray_geom_id,
            )
            gap_m = distance_m - scene.model.geom_size[geom_id, 0] if distance_m >= 0 else np.inf
            if gap_m < STICK_GAP_M:
                # Approximate the loss of adhesion as linear above ground contact.
                scene.data.xfrc_applied[body_id, 2] -= self.surface["stick_n"] * (
                    1.0 - max(gap_m, 0.0) / STICK_GAP_M
                )

    def use_timed_patches(self, tick_count: int) -> None:
        """Place the requested changes at distinct interior policy ticks."""
        patch_count = int(self.world_parameters["patch_count"])
        if patch_count > 0 and patch_count >= tick_count:
            raise ValueError("patch_changes must be less than the episode's tick count")
        self._patch_ticks = tuple(
            change_number * tick_count // (patch_count + 1)
            for change_number in range(1, patch_count + 1)
        )

    def update_grip(
        self,
        velocity_world_m_s: NDArray[np.float64],
        period_s: float,
        *,
        next_tick_index: int = 0,
    ) -> None:
        """Advance distance using float64 world velocity (3,) and apply the next patch."""
        self.velocity_world_m_s = velocity_world_m_s
        self.distance_m += float(np.linalg.norm(velocity_world_m_s[:2])) * period_s
        if self._patch_ticks is not None:
            self._apply_timed_patch(next_tick_index)
        elif self.world_parameters["patch_count"] > 0:
            self._apply_distance_patch()

    def _apply_timed_patch(self, next_tick_index: int) -> None:
        change_count = bisect_right(self._patch_ticks or (), next_tick_index)
        if change_count:
            # Alternating signs gives a visible change at each scheduled tick.
            patch_sign = self.patch_signs[0] if change_count % 2 else -self.patch_signs[0]
            self._set_grip(
                self.surface["mu"] * (1 + patch_sign * self.world_parameters["patch_depth"])
            )

    def _apply_distance_patch(self) -> None:
        patch_index = int(self.distance_m // self.world_parameters["patch_len_m"])
        base_grip = self.surface["mu"]
        grip = (
            base_grip
            * (
                1
                + self.patch_signs[(patch_index - 1) % len(self.patch_signs)]
                * self.world_parameters["patch_depth"]
            )
            if 1 <= patch_index <= self.world_parameters["patch_count"]
            else base_grip
        )
        self._set_grip(grip)

    def _set_grip(self, grip: float) -> None:
        if grip != self.grip:
            for geom_id in self.scene.wheel_geom_ids:
                self.scene.model.geom_friction[geom_id, 0] = grip
            self.grip = grip

"""Install collector geoms in a fixed-shape mjlab / MuJoCo Warp scene."""

from typing import TYPE_CHECKING

import mujoco
import torch
import warp as wp
from mujoco_warp._src import math as warp_math
from mujoco_warp._src.types import vec6
from torch import Tensor

from deep.data.collection.terrain import TERRAIN_GEOM_GROUP
from deep.s4.worlds.terrain import (
    CELL_SIZE_M,
    GRID_ORIGIN_M,
    GRID_SHAPE,
    PARKED_POSITION_M,
    TerrainPool,
)

if TYPE_CHECKING:
    from deep.s4.env.mjlab_backend import MjlabBackend

TERRAIN_FIELDS = ("body_quat", "geom_pos", "geom_rbound", "geom_aabb")
GRID_X_MIN_M, GRID_Y_MIN_M = GRID_ORIGIN_M
GRID_X_CELLS, GRID_Y_CELLS = GRID_SHAPE
RAY_COUNT = 5
RAY_START_ABOVE_PLANE_M = 10.0


@wp.kernel
def _load_spheres(  # noqa: ANN202, PLR0913, PLR0917  # Warp kernels take flat arguments and cannot return.
    qpos: wp.array2d[float],
    body_quat: wp.array2d[wp.quat],
    terrain_body: int,
    first_geom: int,
    slot_count: int,
    terrain_ids: wp.array[int],
    cached_cell: wp.array[int],
    cell_offsets: wp.array2d[int],
    cell_spheres: wp.array[int],
    spheres: wp.array[wp.vec4],
    geom_pos: wp.array2d[wp.vec3],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_aabb: wp.array3d[wp.vec3],
):
    world = wp.tid()
    rotation = warp_math.quat_to_mat(body_quat[world, terrain_body])
    x_m, y_m = qpos[world, 0], qpos[world, 1]
    plane_z_m = -(rotation[0, 2] * x_m + rotation[1, 2] * y_m) / rotation[2, 2]
    local_m = wp.transpose(rotation) * wp.vec3(x_m, y_m, plane_z_m)
    x_cell = wp.clamp(int(wp.floor((local_m[0] - GRID_X_MIN_M) / CELL_SIZE_M)), 0, GRID_X_CELLS - 1)
    y_cell = wp.clamp(int(wp.floor((local_m[1] - GRID_Y_MIN_M) / CELL_SIZE_M)), 0, GRID_Y_CELLS - 1)
    cell = x_cell * GRID_Y_CELLS + y_cell
    if cached_cell[world] == cell:
        return
    cached_cell[world] = cell
    terrain = terrain_ids[world]
    start = cell_offsets[terrain, cell]
    count = cell_offsets[terrain, cell + 1] - start
    for slot in range(slot_count):
        sphere = wp.vec4(0.0, 0.0, PARKED_POSITION_M, 0.01)
        if slot < count:
            sphere = spheres[cell_spheres[start + slot]]
        geom = first_geom + slot
        radius_m = sphere[3]
        geom_pos[world, geom] = wp.vec3(sphere[0], sphere[1], sphere[2])
        geom_size[world, geom] = wp.vec3(radius_m, 0.0, 0.0)
        geom_rbound[world, geom] = radius_m
        geom_aabb[world, geom, 1] = wp.vec3(radius_m)


def add_terrain_geoms(spec: mujoco.MjSpec, pool: TerrainPool) -> None:
    """Reserve slots on the terrain body the existing contact sensors match."""
    terrain = spec.body("terrain")
    floor = spec.geom("terrain")
    floor.group = TERRAIN_GEOM_GROUP
    for geom in spec.geoms:
        if geom.name != "terrain" and geom.group == TERRAIN_GEOM_GROUP:
            geom.group = 0  # Reserve this group for terrain-only height rays.
    slots = (
        ("box", mujoco.mjtGeom.mjGEOM_BOX, pool.boxes.shape[1], (0.01, 0.01, 0.01)),
        ("capsule", mujoco.mjtGeom.mjGEOM_CAPSULE, pool.capsules.shape[1], (0.01, 0.01, 0)),
        ("sphere", mujoco.mjtGeom.mjGEOM_SPHERE, pool.sphere_slots, (0.01, 0, 0)),
    )
    for kind, geom_type, count, size_m in slots:
        for slot in range(count):
            geom = terrain.add_geom(
                name=f"s0_{kind}_{slot}",
                type=geom_type,
                size=size_m,
                pos=(0, 0, PARKED_POSITION_M),
                contype=floor.contype,
                conaffinity=floor.conaffinity,
                condim=floor.condim,
                friction=floor.friction,
                group=TERRAIN_GEOM_GROUP,
            )
            if kind == "capsule":
                # Collector wave axes run along y. A capsule is symmetric along its axis.
                geom.quat = (2**-0.5, 2**-0.5, 0, 0)


class MjlabTerrain:
    """Apply pooled terrain and query its loaded collision surface."""

    def __init__(self, backend: "MjlabBackend", pool: TerrainPool) -> None:
        self.sim = backend.sim
        self.mjwarp = backend.mjwarp
        count, device = backend.env_count, backend.device
        model = self.sim.mj_model
        self.body = model.body("terrain").id
        self.mocap = int(model.body_mocapid[self.body])  # The backend makes the terrain mocap.
        self.box_ids = [model.geom(f"s0_box_{i}").id for i in range(pool.boxes.shape[1])]
        self.capsule_ids = [model.geom(f"s0_capsule_{i}").id for i in range(pool.capsules.shape[1])]
        self.sphere_slots = pool.sphere_slots
        self.first_sphere = model.geom("s0_sphere_0").id if self.sphere_slots else 0
        self.boxes = torch.as_tensor(pool.boxes, device=device)
        self.capsules = torch.as_tensor(pool.capsules, device=device)
        self.deck_heights_m = torch.as_tensor(pool.deck_heights_m, device=device)
        self.indices = torch.zeros(count, dtype=torch.int32, device=device)
        self.cached_cell = torch.full_like(self.indices, -1)
        self._indices_wp = wp.from_torch(self.indices)
        self._cached_cell_wp = wp.from_torch(self.cached_cell)
        if self.sphere_slots:
            self._cell_offsets = wp.array(pool.cell_offsets, dtype=int, device=self.sim.wp_device)
            self._cell_spheres = wp.array(pool.cell_spheres, dtype=int, device=self.sim.wp_device)
            self._spheres = wp.array(pool.spheres, dtype=wp.vec4, device=self.sim.wp_device)
        shape = (count, RAY_COUNT)
        self.ray_points = torch.zeros((*shape, 3), device=device)
        self._ray_points_wp = wp.from_torch(self.ray_points, dtype=wp.vec3)
        self._ray_down = wp.full(shape, wp.vec3(0, 0, -1), device=self.sim.wp_device)
        self._ray_body_exclude = wp.full(RAY_COUNT, -1, dtype=int, device=self.sim.wp_device)
        self._ray_dist = wp.empty(shape, dtype=float, device=self.sim.wp_device)
        self._ray_geom = wp.empty(shape, dtype=int, device=self.sim.wp_device)
        self._ray_normal = wp.empty(shape, dtype=wp.vec3, device=self.sim.wp_device)
        self.ray_dist = wp.to_torch(self._ray_dist)
        self._ray_filter = vec6(*(int(i == TERRAIN_GEOM_GROUP) for i in range(6)))

    def select(self, mask: Tensor, indices: Tensor) -> None:
        """Change terrain rows only for the robots starting an episode."""
        self.indices.copy_(torch.where(mask, indices.to(torch.int32), self.indices))
        self.cached_cell.masked_fill_(mask, -1)

    def apply(self, mask: Tensor, quaternion_wxyz: Tensor) -> None:
        """Update the terrain frame and permanent primitives for the selected worlds."""
        model = self.sim.model
        model.body_quat[:, self.body] = torch.where(
            mask[:, None], quaternion_wxyz, model.body_quat[:, self.body]
        )
        # Kinematics poses a mocap body from mocap_quat; body_quat stays the sphere loader's copy.
        mocap_quat = self.sim.data.mocap_quat
        mocap_quat[:, self.mocap] = torch.where(
            mask[:, None], quaternion_wxyz, mocap_quat[:, self.mocap]
        )
        for ids, pool in ((self.box_ids, self.boxes), (self.capsule_ids, self.capsules)):
            if not ids:
                continue
            values = pool[self.indices.long()]
            size_m = values[:, :, 3:]
            half_extent_m = size_m
            if ids is self.capsule_ids:
                radius_m, half_length_m = size_m.unbind(dim=2)
                size_m = torch.stack((radius_m, half_length_m, torch.zeros_like(radius_m)), 2)
                half_extent_m = torch.stack((radius_m, radius_m, radius_m + half_length_m), 2)
                bound_m = radius_m + half_length_m
            else:
                bound_m = size_m.norm(dim=2)
            for field, new in (("geom_pos", values[:, :, :3]), ("geom_size", size_m)):
                target = getattr(model, field)
                target[:, ids] = torch.where(mask[:, None, None], new, target[:, ids])
            model.geom_aabb[:, ids, 1] = torch.where(
                mask[:, None, None], half_extent_m, model.geom_aabb[:, ids, 1]
            )
            model.geom_rbound[:, ids] = torch.where(
                mask[:, None], bound_m, model.geom_rbound[:, ids]
            )

    def refresh_spheres(self) -> None:
        """Load the new cell's spheres when a root crosses a cell boundary."""
        if self.sphere_slots:
            model, data = self.sim.wp_model, self.sim.wp_data
            wp.launch(
                _load_spheres,
                dim=data.nworld,
                inputs=[
                    data.qpos,
                    model.body_quat,
                    self.body,
                    self.first_sphere,
                    self.sphere_slots,
                    self._indices_wp,
                    self._cached_cell_wp,
                    self._cell_offsets,
                    self._cell_spheres,
                    self._spheres,
                    model.geom_pos,
                    model.geom_size,
                    model.geom_rbound,
                    model.geom_aabb,
                ],
                device=self.sim.wp_device,
            )

    def heights(self, positions_m: Tensor, normal_world: Tensor) -> Tensor:
        """Return float32 (world, ray) vertical ground elevations at base and wheels."""
        plane_m = -(positions_m[:, :, :2] * normal_world[:, None, :2]).sum(2)
        plane_m = plane_m / normal_world[:, 2:3]
        self.ray_points[:, :, :2].copy_(positions_m[:, :, :2])
        self.ray_points[:, :, 2].copy_(plane_m + RAY_START_ABOVE_PLANE_M)
        self.mjwarp.rays(
            self.sim.wp_model,
            self.sim.wp_data,
            self._ray_points_wp,
            self._ray_down,
            self._ray_filter,
            True,
            self._ray_body_exclude,
            self._ray_dist,
            self._ray_geom,
            self._ray_normal,
        )
        return torch.where(self.ray_dist >= 0, self.ray_points[:, :, 2] - self.ray_dist, plane_m)

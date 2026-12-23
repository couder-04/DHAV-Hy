"""Pack seeded collector terrain into per-world primitive and sphere lookup arrays."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.terrain import FIELD_X_RANGE_M, FIELD_Y_RANGE_M, terrain_xml
from deep.s0.physics import surface_properties

CELL_SIZE_M = 2.0
# Covers the robot footprint, ray parallax on the S0 slopes and clearance
# between the base and the lowest collision geom.
CONTACT_REACH_M = 2.0
# A small allowance at the floor preserves neighbouring caps around penetration.
FLOOR_ALLOWANCE_M = 0.001
PARKED_POSITION_M = -10000.0
GRID_ORIGIN_M = (FIELD_X_RANGE_M[0] - 8, FIELD_Y_RANGE_M[0] - 8)
GRID_SHAPE = (63, 14)
CELL_COUNT = GRID_SHAPE[0] * GRID_SHAPE[1]


@dataclass(frozen=True)
class TerrainRow:
    """Collector-frame positions and sizes from one S0 world, in metres."""

    # Rows are (x, y, z, half-widths) for boxes, (x, y, z, radius, half-length)
    # for capsules (axis +y), and (x, y, z, radius) for spheres.
    boxes: NDArray[np.float64]
    capsules: NDArray[np.float64]
    spheres: NDArray[np.float64]
    deck_height_m: float


def collector_terrain(world: Mapping[str, float]) -> TerrainRow:
    """Decode the rounded MJCF primitives emitted for this exact collector seed."""
    rng = np.random.default_rng(int(world["seed"]))
    xml, deck_height_m, _ = terrain_xml(world, surface_properties(world), rng)
    shapes: dict[str, list[tuple[float, ...]]] = {"box": [], "capsule": [], "sphere": []}
    for geom in ElementTree.fromstring(xml):
        if geom.attrib["name"] == "floor":
            continue
        kind = geom.attrib["type"]
        size_m = tuple(map(float, geom.attrib["size"].split()))
        if kind == "capsule":
            endpoints_m = np.fromstring(geom.attrib["fromto"], sep=" ").reshape(2, 3)
            center_m = endpoints_m.mean(axis=0)
            half_length_m = np.linalg.norm(endpoints_m[1] - endpoints_m[0]) / 2
            primitive = (*center_m, *size_m, half_length_m)
        else:
            primitive = (*map(float, geom.attrib["pos"].split()), *size_m)
        if all(value > 0 for value in primitive[3:]):
            shapes[kind].append(primitive)
    return TerrainRow(
        np.asarray(shapes["box"]).reshape(-1, 6),
        np.asarray(shapes["capsule"]).reshape(-1, 5),
        np.asarray(shapes["sphere"]).reshape(-1, 4),
        deck_height_m,
    )


def _sphere_cells(spheres: NDArray[np.float64]) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    # Intersect each sphere with the floor, or take its full lateral radius if
    # its centre is above the floor. The remaining sphere is mostly underground.
    depth_m = np.maximum(-FLOOR_ALLOWANCE_M - spheres[:, 2], 0)
    radius_m = spheres[:, 3]
    reach_m = np.sqrt(np.maximum((radius_m + depth_m) * (radius_m - depth_m), 0))
    padding_m = (reach_m + CONTACT_REACH_M)[:, None]
    center_m = spheres[:, :2] - GRID_ORIGIN_M
    first = np.floor((center_m - padding_m) / CELL_SIZE_M).astype(np.int32)
    last = np.floor((center_m + padding_m) / CELL_SIZE_M).astype(np.int32)
    first = np.clip(first, 0, np.asarray(GRID_SHAPE) - 1)
    last = np.clip(last, 0, np.asarray(GRID_SHAPE) - 1)
    span = last - first + 1
    area = span.prod(axis=1, dtype=np.int32)
    offsets = np.cumsum(area, dtype=np.int32) - area
    sphere_ids = np.repeat(np.arange(len(spheres), dtype=np.int32), area)
    offset_in_sphere = np.arange(len(sphere_ids), dtype=np.int32) - offsets[sphere_ids]
    width = span[sphere_ids, 1]
    cells = (first[sphere_ids, 0] + offset_in_sphere // width) * GRID_SHAPE[1]
    cells += first[sphere_ids, 1] + offset_in_sphere % width
    order = np.argsort(cells, kind="stable")
    counts = np.bincount(cells, minlength=CELL_COUNT)
    return np.cumsum(np.r_[0, counts], dtype=np.int32), sphere_ids[order]


def _pad_primitives(rows: list[NDArray[np.float64]], width: int) -> NDArray[np.float32]:
    padded = np.full((len(rows), max(map(len, rows)), width), 0.01, dtype=np.float32)
    padded[:, :, :2] = 0
    padded[:, :, 2] = PARKED_POSITION_M
    for index, row in enumerate(rows):
        padded[index, : len(row)] = row
    return padded


@dataclass(frozen=True)
class TerrainPool:
    """Array-backed terrain for the planner's world indices."""

    boxes: NDArray[np.float32]
    capsules: NDArray[np.float32]
    spheres: NDArray[np.float32]
    cell_offsets: NDArray[np.int32]
    cell_spheres: NDArray[np.int32]
    sphere_slots: int
    deck_heights_m: NDArray[np.float32]

    @classmethod
    def from_worlds(cls, worlds: Iterable[Mapping[str, float]]) -> "TerrainPool":
        """Generate each row once, then index sphere contacts by terrain-frame cell."""
        boxes, capsules, spheres, offsets, indices, deck_heights = [], [], [], [], [], []
        next_sphere, next_index, sphere_slots = 0, 0, 0
        for world in worlds:
            row = collector_terrain(world)
            row_offsets, row_indices = _sphere_cells(row.spheres)
            sphere_slots = max(sphere_slots, int(np.diff(row_offsets).max()))
            boxes.append(row.boxes)
            capsules.append(row.capsules)
            spheres.append(row.spheres.astype(np.float32))
            offsets.append(row_offsets + next_index)
            indices.append(row_indices + next_sphere)
            deck_heights.append(row.deck_height_m)
            next_sphere += len(row.spheres)
            next_index += len(row_indices)
        if not boxes:
            raise ValueError("terrain pool requires at least one world")
        return cls(
            _pad_primitives(boxes, 6),
            _pad_primitives(capsules, 5),
            np.concatenate(spheres),
            np.stack(offsets),
            np.concatenate(indices),
            sphere_slots,
            np.asarray(deck_heights, dtype=np.float32),
        )

"""Build MuJoCo terrain geometry in the tilted terrain frame."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module

import numpy as np
from numpy.typing import NDArray

from deep.s0 import physics

TERRAIN_GEOM_GROUP = 4  # Robot collision geoms use group 3.
MAX_SPHERE_COUNT = 4000
FIELD_X_RANGE_M, FIELD_Y_RANGE_M = (-10.0, 100.0), (-6.0, 6.0)
DROP_EDGE_X_M = 3.0
CONTACT_ATTRIBUTES = f'contype="1" conaffinity="1" group="{TERRAIN_GEOM_GROUP}"'


@dataclass(frozen=True)
class _SphereField:
    name: str
    height_m: float
    spacing_m: float
    radius_m: float


def terrain_rotation(world_parameters: Mapping[str, float]) -> NDArray[np.float64]:
    """Return the float64 (3, 3) terrain-to-world rotation matrix.

    Positive pitch raises the uphill side (+x). Positive roll raises the
    left side.
    """
    pitch_rad = np.radians(world_parameters["slope_deg"])
    roll_rad = np.radians(world_parameters["side_deg"])
    pitch_rotation = np.array(
        [
            [np.cos(-pitch_rad), 0, np.sin(-pitch_rad)],
            [0, 1, 0],
            [-np.sin(-pitch_rad), 0, np.cos(-pitch_rad)],
        ]
    )
    roll_rotation = np.array(
        [
            [1, 0, 0],
            [0, np.cos(roll_rad), -np.sin(roll_rad)],
            [0, np.sin(roll_rad), np.cos(roll_rad)],
        ]
    )
    return pitch_rotation @ roll_rotation


def rotation_quaternion(rotation: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a float64 (3, 3) rotation to a float64 (4,) quaternion (w, x, y, z)."""
    mujoco = import_module("mujoco")
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
    return quaternion


def _sphere_field(
    field: _SphereField,
    deck_height_m: float,
    free_start_x_m: float,
    first_index: int,
    rng: np.random.Generator,
) -> tuple[list[str], float]:
    field_area_m2 = (FIELD_X_RANGE_M[1] - FIELD_X_RANGE_M[0]) * (
        FIELD_Y_RANGE_M[1] - FIELD_Y_RANGE_M[0]
    )
    # Record the spacing after capping the number of collision geoms.
    spacing_m = max(field.spacing_m, np.sqrt(field_area_m2 / MAX_SPHERE_COUNT))
    geoms = []
    for grid_x_m in np.arange(*FIELD_X_RANGE_M, spacing_m):
        for grid_y_m in np.arange(*FIELD_Y_RANGE_M, spacing_m):
            position_x_m = grid_x_m + rng.uniform(-0.35, 0.35) * spacing_m
            position_y_m = grid_y_m + rng.uniform(-0.35, 0.35) * spacing_m
            if position_x_m * position_x_m + position_y_m * position_y_m < 0.8**2 or (
                deck_height_m > 0 and position_x_m < free_start_x_m
            ):
                continue
            height_m = rng.uniform(0.35, 1.0) * field.height_m
            radius_m = field.radius_m * rng.uniform(0.8, 1.4)
            geoms.append(
                f'<geom name="t_{field.name}{first_index + len(geoms)}" type="sphere" '
                f'size="{radius_m:.3f}" '
                f'pos="{position_x_m:.3f} {position_y_m:.3f} {height_m - radius_m:.4f}" '
                f'material="stair" {CONTACT_ATTRIBUTES}/>'
            )
    return geoms, spacing_m


def _obstacles(
    world_parameters: Mapping[str, float], free_start_x_m: float, rng: np.random.Generator
) -> list[str]:
    geoms = []
    for obstacle_index in range(int(world_parameters["obstacle_count"])):
        if world_parameters["obstacle_m"] <= 1e-4:
            break
        is_curb = rng.random() < 0.3
        half_length_m = rng.uniform(0.25, 0.5)
        half_width_m = FIELD_Y_RANGE_M[1] if is_curb else rng.uniform(0.25, 0.5)
        center_x_m = rng.uniform(free_start_x_m + 3, 80)
        center_y_m = 0.0 if is_curb else rng.uniform(-3, 3)
        half_height_m = world_parameters["obstacle_m"] / 2
        geoms.append(
            f'<geom name="t_obst{obstacle_index}" type="box" '
            f'size="{half_length_m:.3f} {half_width_m:.3f} {half_height_m:.4f}" '
            f'pos="{center_x_m:.3f} {center_y_m:.3f} {half_height_m:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
    return geoms


def _smooth_ground(
    world_parameters: Mapping[str, float],
    deck_height_m: float,
    free_start_x_m: float,
    rng: np.random.Generator,
) -> list[str]:
    # Shallow sphere caps give the wheels a curved contact surface.
    spacing_m = world_parameters["smooth_len_m"]
    geoms = []
    for grid_x_m in np.arange(*FIELD_X_RANGE_M, spacing_m):
        for grid_y_m in np.arange(*FIELD_Y_RANGE_M, spacing_m):
            position_x_m = grid_x_m + rng.uniform(-0.3, 0.3) * spacing_m
            position_y_m = grid_y_m + rng.uniform(-0.3, 0.3) * spacing_m
            if (
                position_x_m * position_x_m + position_y_m * position_y_m < 1.0
                or (deck_height_m > 0 and position_x_m < free_start_x_m)
                or len(geoms) >= MAX_SPHERE_COUNT // 4
            ):
                continue
            height_m = rng.uniform(0.3, 1.0) * world_parameters["smooth_noise_m"]
            radius_m = physics.cap_radius_m(spacing_m, height_m)
            geoms.append(
                f'<geom name="t_smooth{len(geoms)}" type="sphere" size="{radius_m:.3f}" '
                f'pos="{position_x_m:.3f} {position_y_m:.3f} {height_m - radius_m:.4f}" '
                f'material="stair" {CONTACT_ATTRIBUTES}/>'
            )
    return geoms


def _waves(world_parameters: Mapping[str, float], free_start_x_m: float) -> list[str]:
    if not (world_parameters["wave_m"] > 1e-4 and world_parameters["wave_count"] > 0):
        return []
    length_m = world_parameters["wave_len_m"]
    radius_m = physics.cap_radius_m(length_m, world_parameters["wave_m"])
    center_height_m = world_parameters["wave_m"] - radius_m
    geoms = []
    for wave_index in range(int(world_parameters["wave_count"])):
        position_x_m = free_start_x_m + 4.0 + wave_index * 2.0 * length_m
        geoms.append(
            f'<geom name="t_wave{wave_index}" type="capsule" size="{radius_m:.3f}" '
            f'fromto="{position_x_m:.3f} {FIELD_Y_RANGE_M[0]:.2f} {center_height_m:.4f} '
            f'{position_x_m:.3f} {FIELD_Y_RANGE_M[1]:.2f} {center_height_m:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
    return geoms


def _stairs(
    world_parameters: Mapping[str, float], free_start_x_m: float, rng: np.random.Generator
) -> list[str]:
    start_x_m, top_m = free_start_x_m + 2.0, 0.0
    step_count = int(world_parameters["step_count"]) if world_parameters["step_m"] > 1e-3 else 0
    geoms = []
    for step_index in range(step_count):
        top_m += world_parameters["step_m"] * (
            1 + rng.uniform(-1, 1) * world_parameters["step_random"]
        )
        length_m = world_parameters["step_tread_m"] if step_index < step_count - 1 else 6.0
        geoms.append(
            f'<geom name="t_step{step_index}" type="box" '
            f'size="{length_m / 2:.3f} {FIELD_Y_RANGE_M[1]:.2f} {top_m / 2:.4f}" '
            f'pos="{start_x_m + length_m / 2:.3f} 0 {top_m / 2:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
        start_x_m += world_parameters["step_tread_m"]
    return geoms


def terrain_xml(
    world_parameters: Mapping[str, float], surface: Mapping[str, float], rng: np.random.Generator
) -> tuple[str, float, dict[str, float]]:
    """Return the terrain body XML, deck height and named field spacings in metres."""
    geoms = [
        f'<geom name="floor" type="plane" size="0 0 0.05" material="groundplane" '
        f"{CONTACT_ATTRIBUTES}/>"
    ]
    if half_size_m := world_parameters.get("plane_half_size_m", 0):
        geoms[0] = (
            f'<geom name="floor" type="box" size="{half_size_m} {half_size_m} 0.05" '
            f'pos="0 0 -0.05" material="groundplane" {CONTACT_ATTRIBUTES}/>'
        )
    deck_height_m = 0.0
    if world_parameters["drop_on"] > 0.5:
        deck_height_m = world_parameters["drop_m"]
        geoms.append(
            f'<geom name="t_deck" type="box" size="4 3 {deck_height_m / 2:.4f}" '
            f'pos="{DROP_EDGE_X_M - 4:.3f} 0 {deck_height_m / 2:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
    free_start_x_m = DROP_EDGE_X_M if deck_height_m > 0 else 0.0
    spacing_by_field_m = {}
    sphere_count = 0
    fields = (
        _SphereField("bump", world_parameters["bump_m"], world_parameters["bump_spacing_m"], 0.28),
        _SphereField("turf", surface["turf_m"], 0.25, 0.10),
    )
    for field in fields:
        if field.height_m <= 1e-4:
            continue
        field_geoms, spacing_by_field_m[field.name] = _sphere_field(
            field, deck_height_m, free_start_x_m, sphere_count, rng
        )
        geoms.extend(field_geoms)
        sphere_count += len(field_geoms)
    geoms.extend(_obstacles(world_parameters, free_start_x_m, rng))
    if world_parameters["smooth_noise_m"] > 1e-4:
        geoms.extend(_smooth_ground(world_parameters, deck_height_m, free_start_x_m, rng))
        spacing_by_field_m["smooth"] = world_parameters["smooth_len_m"]
    geoms.extend(_waves(world_parameters, free_start_x_m))
    geoms.extend(_stairs(world_parameters, free_start_x_m, rng))
    scalar, axis_x, axis_y, axis_z = rotation_quaternion(terrain_rotation(world_parameters))
    body = (
        f'    <body name="terrain" quat="'
        f'{scalar:.6f} {axis_x:.6f} {axis_y:.6f} {axis_z:.6f}">\n      '
        + "\n      ".join(geoms)
        + "\n    </body>\n"
    )
    return body, deck_height_m, spacing_by_field_m

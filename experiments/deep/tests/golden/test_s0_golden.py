"""Check seeded world draws against the original S0 numerical outputs."""

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from deep.s0.commands import CommandSchedule
from deep.s0.parameters import WORLD_PARAMETERS
from deep.s0.physics import (
    BekkerSoil,
    bekker_wheel_response,
    bus_sag_factor,
    cap_radius_m,
    count_hard_settings,
    max_speed_m_s,
    surface_properties,
    world_feasibility_checks,
)
from deep.s0.sampler import WorldSampler, WorldSamplerConfig, worlds_to_matrix

GOLDEN_PATH = Path(__file__).with_name("s0.json")
WORLD_COUNT = 200
WORLD_SEEDS = (0, 17, 8675309)
DRAW_OPTIONS = {
    "default": {},
    "independent_delays": {
        "nominal_share": 0.3,
        "driver_count": 3,
        "probe_share": 0.2,
        "soil_share": 0.7,
        "errors_share": 0.35,
        "drop_share": 0.6,
        "always_draw_delays": True,
    },
    "budgeted": {"difficulty_budget": 16, "driver_count": 4, "probe_share": 0.1},
    "budgeted_delays": {
        "difficulty_budget": 16,
        "probe_share": 0.3,
        "always_draw_delays": True,
    },
}
COMMAND_MODES = ("independent", "conditional", "uniform", "driver")
COMMAND_HOLDS = ("exponential", "uniform")
DRIVER_RANGE = ([-3.0, -0.8, -1.2], [5.0, 2.0, 1.4])


def _json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _array_hash(values):
    array = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(json.dumps([array.shape, array.dtype.str]).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _command_hashes(drawn_worlds, seed):
    hashes = {}
    for mode, hold in product(COMMAND_MODES, COMMAND_HOLDS):
        rng = np.random.default_rng(seed)
        schedule = CommandSchedule(mode=mode, hold=hold, driver_range=DRIVER_RANGE)
        schedules = [schedule.build(world, 17.0, rng) for world in drawn_worlds]
        starts, raw_commands, driver_commands = zip(
            *(segment for schedule in schedules for segment in schedule), strict=True
        )
        hashes[f"{mode}/{hold}"] = {
            "segment_counts": _array_hash(np.array(list(map(len, schedules)), dtype="<i8")),
            "start_times": _array_hash(np.array(starts, dtype="<f8")),
            "raw_commands": _array_hash(np.array(raw_commands, dtype="<f8")),
            "driver_commands": _array_hash(np.array(driver_commands, dtype="<f8")),
        }
    return hashes


def _draw_hashes(seed, options):
    sampler = WorldSampler(WorldSamplerConfig.from_dict(options))
    drawn_worlds, report = sampler.draw_many(WORLD_COUNT, seed=seed)
    matrix, names = worlds_to_matrix(drawn_worlds)
    single_world_matrix, single_world_names = drawn_worlds[0].to_matrix()
    np.testing.assert_array_equal(single_world_matrix, matrix[:1])
    assert single_world_names == names
    return {
        "worlds": _json_hash([world.to_dict() for world in drawn_worlds]),
        "report": _json_hash(report),
        "checks": _json_hash(
            [
                {name: bool(value) for name, value in world_feasibility_checks(world).items()}
                for world in drawn_worlds
            ]
        ),
        "hard_setting_counts": _array_hash(
            np.array([count_hard_settings(world) for world in drawn_worlds], dtype="<i8")
        ),
        "matrix": _array_hash(matrix),
        "column_names": _json_hash(names),
        **_command_hashes(drawn_worlds, seed),
    }


def _physics_grid():
    nominal_world = {parameter.name: parameter.nominal_value for parameter in WORLD_PARAMETERS}
    surface_grid = (
        dict(nominal_world, soil_on=soil_on, grass=grass, payload_kg=payload_kg, turf_bump_m=0.015)
        for soil_on, grass, payload_kg in product((0, 1), (0.0, 0.4, 1.0), (-1.0, 0.0, 20.0))
    )
    return {
        "bekker": _array_hash(
            [
                bekker_wheel_response(
                    BekkerSoil(soil_exponent, 5.27, 1515.0, 1.72, angle_deg), load_n
                )
                for soil_exponent, angle_deg, load_n in product(
                    (0.5, 0.8, 1.1), (13.0, 29.0), (20.0, 56.0, 100.0)
                )
            ]
        ),
        "cap_radius": _array_hash(
            [cap_radius_m(*point) for point in product((0.3, 2.0, 6.0), (0.002, 0.03, 0.08))]
        ),
        "bus_sag": _array_hash(
            [
                bus_sag_factor(*point)
                for point in product((-200.0, 0.0, 2520.0, 1e5), (0.02, 0.05), (0.7, 1.05))
            ]
        ),
        "surface": _json_hash([surface_properties(world) for world in surface_grid]),
        "v_max": _array_hash(
            [
                max_speed_m_s(dict(nominal_world, voltage=voltage, kt=kt))
                for voltage, kt in product((0.7, 0.9, 1.05), (0.7, 1.0, 1.1))
            ]
        ),
    }


def _capture_hashes():
    hashes = {
        f"{mode}/{seed}": _draw_hashes(seed, options)
        for mode, options in DRAW_OPTIONS.items()
        for seed in WORLD_SEEDS
    }
    return {**hashes, "physics": _physics_grid()}


def run(out):
    with GOLDEN_PATH.open(encoding="utf-8") as golden_file:
        expected = json.load(golden_file)
    actual = _capture_hashes()
    results = []
    for section in sorted(expected.keys() | actual.keys()):
        expected_hashes = expected.get(section, {})
        actual_hashes = actual.get(section, {})
        differences = [
            name
            for name in sorted(expected_hashes.keys() | actual_hashes.keys())
            if expected_hashes.get(name) != actual_hashes.get(name)
        ]
        results.append((section, "FAIL" if differences else "pass", ", ".join(differences)))
    return results

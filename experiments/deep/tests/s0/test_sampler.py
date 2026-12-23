"""Exercise the world sampler's configuration and single-world API."""

import json
import multiprocessing
import pickle
import traceback
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import asdict

import numpy as np

from deep.s0.parameters import WORLD_PARAMETERS
from deep.s0.sampler import World, WorldSampler, WorldSamplerConfig

SAMPLER_CONFIG = WorldSamplerConfig(
    nominal_share=0.35,
    driver_count=3,
    probe_share=0.25,
    difficulty_budget=12,
    always_draw_delays=True,
)


def test_config_round_trip():
    settings = SAMPLER_CONFIG.to_dict()
    assert WorldSamplerConfig.from_dict(settings) == SAMPLER_CONFIG


def test_same_seed_draws_the_same_world():
    sampler = WorldSampler(SAMPLER_CONFIG)
    world = sampler.draw(seed=42)
    repeated = sampler.draw(seed=42)
    batch, _ = sampler.draw_many(3, seed=42)
    assert world == repeated == batch[0]
    assert world.to_dict() == repeated.to_dict()
    matrix, names = world.to_matrix()
    repeated_matrix, repeated_names = repeated.to_matrix()
    assert matrix.shape == (1, len(names))
    assert matrix.dtype == np.float64
    assert names == repeated_names
    np.testing.assert_array_equal(matrix, repeated_matrix)


def test_world_pickle_round_trip():
    world = WorldSampler(SAMPLER_CONFIG).draw(seed=42)
    restored = pickle.loads(pickle.dumps(world))
    assert restored == world
    assert hash(restored) == hash(world)
    assert list(restored) == list(world)
    assert restored.parameters == world.parameters


def test_world_spawn_process_pool_round_trip():
    world = WorldSampler(SAMPLER_CONFIG).draw(seed=42)
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        assert pool.submit(copy, world).result(timeout=30) == world


def test_world_dataclass_conversion_and_read_only_view():
    world = WorldSampler(SAMPLER_CONFIG).draw(seed=42)
    converted = asdict(world)
    assert dict(converted["parameter_items"]) == world.to_dict()
    assert World(converted["parameter_items"]) == world
    assert world != world.to_dict()
    try:
        world.parameters["mu"] = 0.0
    except TypeError:
        pass
    else:
        raise AssertionError("World.parameters must be read-only")


def test_unit_conversion_returns_python_float_for_every_distribution():
    sampler = WorldSampler(SAMPLER_CONFIG)
    unit_distributions = ("uniform", "loguniform", "int", "poisson")
    first_parameter_by_distribution = {}
    for parameter in WORLD_PARAMETERS:
        if parameter.distribution in unit_distributions:
            first_parameter_by_distribution.setdefault(parameter.distribution, parameter)
    assert set(first_parameter_by_distribution) == set(unit_distributions)
    for parameter in first_parameter_by_distribution.values():
        value = sampler._from_unit(parameter, np.float64(0.37))
        assert type(value) is float, parameter.distribution


def test_json_loaded_config_draws_the_same_worlds(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "sampler.json"
    with config_path.open("w", encoding="utf-8") as config_file:
        json.dump(SAMPLER_CONFIG.to_dict(), config_file)
    with config_path.open(encoding="utf-8") as config_file:
        restored = WorldSamplerConfig.from_dict(json.load(config_file))

    original_sampler = WorldSampler(SAMPLER_CONFIG)
    restored_sampler = WorldSampler(restored)
    assert original_sampler.draw_many(10, seed=17) == restored_sampler.draw_many(10, seed=17)


def run(out):
    results = []
    for test, args in (
        (test_config_round_trip, ()),
        (test_same_seed_draws_the_same_world, ()),
        (test_world_pickle_round_trip, ()),
        (test_world_spawn_process_pool_round_trip, ()),
        (test_world_dataclass_conversion_and_read_only_view, ()),
        (test_unit_conversion_returns_python_float_for_every_distribution, ()),
        (test_json_loaded_config_draws_the_same_worlds, (out,)),
    ):
        try:
            test(*args)
        except AssertionError:
            results.append((test.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((test.__name__, "pass", ""))
    return results

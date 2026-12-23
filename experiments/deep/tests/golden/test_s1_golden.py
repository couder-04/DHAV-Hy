"""Compare sensing outputs with hashes captured before the S1 refactor."""

import json
import traceback
from itertools import product
from pathlib import Path

import numpy as np

from deep.s1.fills import FILLS, FillStatistics, HistoryFill, MeanFill, RandomFill
from deep.s1.frame_layout import FRAME_SIZE, FRAME_SLICES
from deep.s1.history import (
    HistoryConfig,
    LayeredHistory,
    episode_started,
    history_features,
    layer_columns,
)
from deep.s1.physics_channels import (
    PhysicsCalibration,
    frame_channels,
    physics_channels,
    roll_from_gravity_rad,
)
from tests.golden.test_s0_golden import _array_hash

GOLDEN_PATH = Path(__file__).with_name("s1.json")
TICK_COUNT = 70
CHANNEL_COUNT = 6
FILL_NAMES = ("copies", "zeros", "zero_after_norm", "random")
HISTORY_FLAGS = tuple(product((False, True), repeat=2))


def _observation_hashes():
    frames = np.random.default_rng(23).normal(size=(TICK_COUNT, FRAME_SIZE))
    frames[:, FRAME_SLICES["joint_speeds"]] *= 2.0
    gravity = [[0.0, 0.0, -1.0], [0.3, -0.7, -0.6], [-1.2, 0.4, 1.4]]
    hashes = {
        f"commands={include_commands}/physics={include_physics}": _array_hash(
            frame_channels(
                frames, include_commands=include_commands, include_physics=include_physics
            )
        )
        for include_commands, include_physics in HISTORY_FLAGS
    }
    return {
        **hashes,
        "physics_channels": _array_hash(physics_channels(frames)),
        "physics_custom_calibration": _array_hash(
            physics_channels(
                frames, PhysicsCalibration(knee_kd=0.7, wheel_no_load_speed_rad_s=31.0)
            )
        ),
        "roll": _array_hash(roll_from_gravity_rad(gravity)),
    }


def _fill(fill_name: str, statistics: FillStatistics) -> HistoryFill:
    strategy = FILLS[fill_name]
    if strategy is RandomFill:
        return RandomFill(statistics, seed=7)
    if strategy is MeanFill:
        return MeanFill(statistics.mean)
    return strategy()


def _stream(channels, config, fill):
    history = LayeredHistory(config, channels.shape[1], fill)
    history.reset(channels[0])
    features = [history.features()]
    for frame in channels[1:]:
        history.push(frame)
        features.append(history.features())
    return np.stack(features)


def _history_hashes(fill_name, include_count, include_mask):
    channels = np.random.default_rng(5).normal(size=(TICK_COUNT, CHANNEL_COUNT))
    mean = np.linspace(-1.0, 2.0, CHANNEL_COUNT)
    std = np.linspace(0.25, 1.5, CHANNEL_COUNT)
    statistics = FillStatistics(mean, std)
    config = HistoryConfig(
        include_count=include_count, include_mask=include_mask, fill_name=fill_name
    )
    batch = history_features(channels, config, _fill(fill_name, statistics))
    stream = _stream(channels, config, _fill(fill_name, statistics))
    np.testing.assert_array_equal(stream, batch)
    columns = layer_columns(CHANNEL_COUNT, config)
    return {
        "batch": _array_hash(batch),
        "stream": _array_hash(stream),
        **{name: _array_hash(indices) for name, indices in columns.items()},
    }


def _layout_hashes():
    first_frame = np.arange(FRAME_SIZE, dtype=np.float64)
    policy_history = np.tile(first_frame, (10, 1))
    nearly_equal = policy_history.copy()
    nearly_equal[0, 0] += 0.5e-6
    later_history = policy_history.copy()
    later_history[-1, 0] += 1.5e-6
    return {
        "default_ages": _array_hash(HistoryConfig().frame_ages),
        "custom_ages": _array_hash(HistoryConfig(4, 3, 2).frame_ages),
        "episode_started": _array_hash(
            [
                episode_started(policy_history),
                episode_started(nearly_equal),
                episode_started(later_history),
                episode_started(policy_history[:1]),
                episode_started(nearly_equal, tolerance=0.25e-6),
            ]
        ),
    }


def _cases():
    yield "observations", _observation_hashes, ()
    yield "layout", _layout_hashes, ()
    for fill_name, (include_count, include_mask) in product(FILL_NAMES, HISTORY_FLAGS):
        name = f"{fill_name}/count={include_count}/mask={include_mask}"
        yield name, _history_hashes, (fill_name, include_count, include_mask)


def _capture_hashes():
    return {name: capture(*arguments) for name, capture, arguments in _cases()}


def run():
    with GOLDEN_PATH.open(encoding="utf-8") as golden_file:
        expected = json.load(golden_file)
    results = []
    for name, capture, arguments in _cases():
        try:
            actual = capture(*arguments)
            assert actual == expected.pop(name), f"golden hashes differ for {name}"
        except (AssertionError, KeyError, ValueError):
            results.append((name, "FAIL", traceback.format_exc()))
        else:
            results.append((name, "pass", ""))
    if expected:
        results.append(("unused fixtures", "FAIL", ", ".join(expected)))
    return results

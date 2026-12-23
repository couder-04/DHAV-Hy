"""Check Stage 1 serialization, random streams, and fill validation."""

import json
import traceback

import numpy as np

from deep.s1 import (
    FillStatistics,
    HistoryConfig,
    LayeredHistory,
    PhysicsCalibration,
    RandomFill,
    history_features,
)


def test_physics_calibration_round_trip():
    saved = {
        "kp_calf": 42.0,
        "kd_calf": 0.8,
        "scale_calf": 0.3,
        "kd_wheel": 0.4,
        "scale_wheel": 4.0,
        "r_wheel": 0.09,
        "wheel_stall": 13.0,
        "wheel_noload": 39.0,
    }
    calibration = PhysicsCalibration(42.0, 0.8, 0.3, 0.4, 4.0, 0.09, 13.0, 39.0)
    assert PhysicsCalibration.from_dict(saved) == calibration
    assert calibration.to_dict() == saved
    assert PhysicsCalibration.from_dict({"wheel_radius_m": 0.09}).wheel_radius_m == 0.09


def test_history_config_round_trip():
    saved = {
        "n_raw": 4,
        "n_thin": 3,
        "thin_every": 2,
        "fades_s": [0.5, 1.5, 3.0],
        "use_count": True,
        "use_mask": True,
        "fill": "zero_after_norm",
    }
    config = HistoryConfig.from_dict(saved)
    assert config == HistoryConfig(
        raw_frame_count=4,
        thinned_frame_count=3,
        thin_every_ticks=2,
        fade_times_s=(0.5, 1.5, 3.0),
        include_count=True,
        include_mask=True,
        fill_name="zero_after_norm",
    )
    assert json.loads(json.dumps(config.to_dict())) == saved
    assert config.depth_frames == 10
    assert config.feature_size(2) == 28


def test_fill_statistics_round_trip():
    saved = [[1.5, -2.0], [0.5, 2.0]]
    statistics = FillStatistics.from_dict(saved)
    np.testing.assert_array_equal(statistics.mean, saved[0])
    np.testing.assert_array_equal(statistics.std, saved[1])
    assert statistics.mean.dtype == statistics.std.dtype == np.float64
    assert statistics.to_dict() == saved


def test_random_fill_seeds():
    statistics = FillStatistics.from_dict([[1.5, -2.0], [0.5, 2.0]])
    first_frame = np.array([1.0, -1.0])
    first = RandomFill(statistics, seed=7)
    repeat = RandomFill(statistics, seed=7)
    different = RandomFill(statistics, seed=8)
    previous_frames = None
    for _ in range(2):
        frames = first.fill(first_frame, 10)
        np.testing.assert_array_equal(frames, repeat.fill(first_frame, 10))
        np.testing.assert_array_equal(frames[-1], first_frame)
        assert not np.array_equal(frames[:-1], different.fill(first_frame, 10)[:-1])
        assert not np.array_equal(frames, previous_frames)
        previous_frames = frames


def test_invalid_fill_rejected_by_both_history_builders():
    class InvalidFill:
        def fill(self, first_frame, depth):
            return np.tile(first_frame + 1.0, (depth, 1))

    config = HistoryConfig()
    frames = np.zeros((5, 3))
    fill = InvalidFill()
    history = LayeredHistory(config, 3, fill)
    for build, arguments in (
        (history.reset, (frames[0],)),
        (history_features, (frames, config, fill)),
    ):
        try:
            build(*arguments)
        except ValueError as error:
            assert "newest row must equal the first frame" in str(error)
        else:
            raise AssertionError("accepted a fill with an incorrect newest row")


def run():
    checks = (
        test_physics_calibration_round_trip,
        test_history_config_round_trip,
        test_fill_statistics_round_trip,
        test_random_fill_seeds,
        test_invalid_fill_rejected_by_both_history_builders,
    )
    results = []
    for check in checks:
        try:
            check()
        except (AssertionError, TypeError, ValueError):
            results.append((check.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((check.__name__, "pass", ""))
    return results

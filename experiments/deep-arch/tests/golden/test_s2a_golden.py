"""Check Stage 2 target and feature outputs captured before the split."""

import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import torch

from deep.s1 import HistoryConfig, history_fill
from deep.s2 import features, targets
from tests.s2.test_features import episode

GOLDEN_PATH = Path(__file__).with_name("s2a.json")
TICK_COUNT = 120
SAVED_CALIBRATION = {
    "kp_calf": 38.0,
    "kd_calf": 0.7,
    "scale_calf": 0.22,
    "kd_wheel": 0.8,
    "scale_wheel": 4.8,
    "r_wheel": 0.09,
    "wheel_stall": 15.0,
    "wheel_noload": 41.0,
    "kp_hip": 31.0,
    "effort_thigh": 37.0,
}


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _array_hash(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def _pair_hashes(pair):
    return {"values": _array_hash(pair[0]), "fill": _array_hash(pair[1])}


def _target_hashes():
    recorded_fields = {
        "NAMES": targets.RECORDED_HEAD_NAMES,
        "KIND": {name: head.kind for name, head in targets.HEAD_BY_NAME.items()},
        "READER": {name: " ".join(head.read_by) for name, head in targets.HEAD_BY_NAME.items()},
        "DERIVED": [
            (head.name, head.kind, " ".join(head.read_by)) for head in targets.DERIVED_HEADS
        ],
        "FALL_HORIZON_S": targets.FALL_HORIZON_S,
        "DEFAULT_GUESSES": targets.DEFAULT_GUESSES,
        "E13_GUESSES": targets.E13_GUESSES,
        "NEW_CANDIDATES": targets.NEW_CANDIDATES,
        "LABEL_MODES": targets.LABEL_MODES,
        "SIGMA_FLOOR": targets.SIGMA_FLOOR,
    }
    return {
        **{name: _json_hash(value) for name, value in recorded_fields.items()},
        "recorded_order": list(targets.RECORDED_HEAD_NAMES),
    }


def _check_parity(batch, torch_batch, streaming):
    for values, fill in (torch_batch, streaming):
        assert values.dtype == batch[0].dtype == np.float64
        assert fill.dtype == batch[1].dtype == np.bool_
        np.testing.assert_allclose(values, batch[0], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(fill, batch[1])


def _single_episode_hashes(frames, options):
    config = features.FeatureConfig.from_dict(options)
    builder = features.FeatureBuilder(config, SAVED_CALIBRATION)
    batch = builder.batch(frames)
    torch_batch = tuple(
        array.numpy() for array in builder.batch_torch(frames, dtype=torch.float64, device="cpu")
    )
    streaming = features.FeatureStream(config, SAVED_CALIBRATION).stream_episode(frames)
    _check_parity(batch, torch_batch, streaming)
    return {
        "names": _json_hash(config.names()),
        "columns": {name: _array_hash(indices) for name, indices in config.columns().items()},
        "size": _json_hash(config.size()),
        "batch": _pair_hashes(batch),
        "batch_torch": _pair_hashes(torch_batch),
        "stream_episode": _pair_hashes(streaming),
    }


def _stacked_episode_hashes():
    frames = np.stack([episode(TICK_COUNT, seed) for seed in (29, 41, 53)])
    frames[0, 0, (1, 13, 35)] = np.nan
    frames[1, 17, :] = np.nan
    frames[2, 26:28, 25:41] = np.nan
    calibration = [None, SAVED_CALIBRATION, {"kd_wheel": 0.6, "kp_thigh": 36.0}]
    config = features.FeatureConfig.from_dict(
        {**dict.fromkeys(features.FEATURE_GROUPS, True), "run_mean_of": ["frame", "phys_plus"]}
    )
    builder = features.FeatureBuilder(config, calibration)
    batch = builder.batch(frames)
    torch_batch = tuple(
        array.numpy() for array in builder.batch_torch(frames, dtype=torch.float64, device="cpu")
    )
    stream = features.FeatureStream(config, calibration)
    streaming = tuple(
        np.stack(rows, axis=1)
        for rows in zip(*(stream.step(frame) for frame in frames.swapaxes(0, 1)), strict=True)
    )
    _check_parity(batch, torch_batch, streaming)
    return {
        "hold_last": _array_hash(features.hold_last(frames)),
        "batch": _pair_hashes(batch),
        "batch_torch": _pair_hashes(torch_batch),
        "stream": _pair_hashes(streaming),
    }


def _normalisation_hashes(frames):
    config = features.FeatureConfig(thin_filter=True, age=True)
    values, fill = features.FeatureBuilder(config).batch(frames)
    normaliser = features.FeatureNormaliser.fit(values, fill)
    normalised = normaliser.normalise(values, fill)
    torch_normaliser = features.FeatureNormaliser(
        torch.from_numpy(normaliser.mean), torch.from_numpy(normaliser.std)
    )
    torch_normalised = torch_normaliser.normalise(torch.from_numpy(values), torch.from_numpy(fill))
    assert fill.any() and np.all(normalised[fill] == 0.0)
    return {
        "mean": _array_hash(normaliser.mean),
        "std": _array_hash(normaliser.std),
        "normalised": _array_hash(normalised),
        "torch_normalised": _array_hash(torch_normalised.numpy()),
    }


def _calibration_hashes():
    saved_fields = {
        "kp": "leg_kp",
        "kd": "leg_kd",
        "scale": "leg_action_scale_rad",
        "effort": "leg_effort_nm",
        "kd_w": "wheel_kd",
        "scale_w": "wheel_action_scale_rad_s",
        "r": "wheel_radius_m",
        "stall": "wheel_stall_torque_nm",
        "noload": "wheel_no_load_speed_rad_s",
    }
    return {
        name: {key: _array_hash(getattr(calibration, field)) for key, field in saved_fields.items()}
        for name, calibration in (
            ("default", features.FeatureCalibration.from_saved()),
            ("saved", features.FeatureCalibration.from_saved(SAVED_CALIBRATION)),
        )
    }


def _history_hashes():
    return {
        "default": _array_hash(history_fill(TICK_COUNT, 6)),
        "count_mask": _array_hash(
            history_fill(TICK_COUNT, 6, HistoryConfig(include_count=True, include_mask=True))
        ),
    }


def _cases():
    frames = episode(TICK_COUNT, seed=29)
    yield "targets", _target_hashes, ()
    for group_name in features.FEATURE_GROUPS:
        yield group_name, _single_episode_hashes, (frames, {group_name: True})
    all_groups = dict.fromkeys(features.FEATURE_GROUPS, True)
    yield "all", _single_episode_hashes, (frames, all_groups)
    yield "all_frame_stores_both_means", _single_episode_hashes, (
        frames,
        {**all_groups, "store_mode": "frame", "run_mean_of": ["frame", "phys_plus"]},
    )
    yield "stack_with_missing_frames", _stacked_episode_hashes, ()
    yield "normalisation", _normalisation_hashes, (frames,)
    yield "calibration", _calibration_hashes, ()
    yield "history_fill", _history_hashes, ()


def run():
    with GOLDEN_PATH.open(encoding="utf-8") as golden_file:
        expected = json.load(golden_file)
    results = []
    for name, capture, arguments in _cases():
        try:
            golden = expected.pop(name)
            actual = capture(*arguments)
            mismatched_fields = sorted(
                key for key in actual.keys() | golden.keys() if actual.get(key) != golden.get(key)
            )
            assert actual == golden, f"golden fields differ: {mismatched_fields}"
        except Exception:
            results.append((name, "FAIL", traceback.format_exc()))
        else:
            results.append((name, "pass", ""))
    if expected:
        results.append(("unused fixtures", "FAIL", ", ".join(expected)))
    return results

"""Check fall horizon boundaries on the recorded 50 Hz clock."""

import traceback

import numpy as np

from deep.data.labels import labels
from deep.s2.targets import HEAD_BY_NAME, RECORDED_COLUMN_BY_NAME, RECORDED_HEAD_NAMES

HEADS = ("fall_h05", "fall_h10")
PERIOD_S = 0.02


def test_fall_horizons_include_exact_boundary_and_fall_tick():
    clock_s = (np.arange(91) * PERIOD_S).astype(np.float32)
    truth = np.zeros((len(clock_s), len(RECORDED_HEAD_NAMES)), np.float32)
    fall_tick = 60
    truth[fall_tick, RECORDED_COLUMN_BY_NAME["fall"]] = 1
    expected = np.full((len(clock_s), len(HEADS)), np.nan)
    for column, horizon_ticks in enumerate((25, 50)):
        expected[: fall_tick - horizon_ticks, column] = 0
        expected[fall_tick - horizon_ticks : fall_tick + 1, column] = 1
    np.testing.assert_array_equal(labels(truth, HEADS, time_s=clock_s), expected)


def test_no_fall_masks_each_heads_own_horizon():
    clock_s = (np.arange(91) * PERIOD_S).astype(np.float32)
    truth = np.zeros((len(clock_s), len(RECORDED_HEAD_NAMES)), np.float32)
    expected = np.zeros((len(clock_s), len(HEADS)))
    expected[-25:, 0] = np.nan
    expected[-50:, 1] = np.nan
    np.testing.assert_array_equal(labels(truth, HEADS, time_s=clock_s), expected)


def test_blowup_masks_the_rollout_without_a_fall_label():
    clock_s = (np.arange(91) * PERIOD_S).astype(np.float32)
    truth = np.zeros((len(clock_s), len(RECORDED_HEAD_NAMES)), np.float32)
    truth[60, RECORDED_COLUMN_BY_NAME["vx"]] = np.inf
    assert np.isnan(labels(truth, HEADS, time_s=clock_s)).all()


def test_s3_and_s5_read_both_heads():
    assert all(HEAD_BY_NAME[head].read_by == ("S3", "S5") for head in HEADS)


def run():
    results = []
    for check in (
        test_fall_horizons_include_exact_boundary_and_fall_tick,
        test_no_fall_masks_each_heads_own_horizon,
        test_blowup_masks_the_rollout_without_a_fall_label,
        test_s3_and_s5_read_both_heads,
    ):
        try:
            check()
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    results = run()
    for name, status, note in results:
        print(status, name, note)
    raise SystemExit(int(any(status != "pass" for _, status, _ in results)))

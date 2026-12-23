"""Hand-computed checks for the round-4 report columns."""

import math
import traceback

import numpy as np

from deep.standard_report.checkpoint_calibration import sigma_floor_counts
from deep.standard_report.drop_detection import drop_detection
from deep.standard_report.slices_score import _spike_metrics
from deep.standard_report.spike_scoring import SpikeLayout, spike_score_totals


def spike_parts():
    """Check all added spike columns using one spike and two off-spike labels."""
    layout = SpikeLayout(*(np.array([value]) for value in (0, 0, 0.1, 0.5, 2, 1)))
    values = np.array([[0.0], [1.0], [3.0], [np.nan]])
    mean, sigma, probability = (np.full_like(values, value) for value in (2, 1, 0.5))
    extra = spike_score_totals(layout, values, (mean, sigma), probability)[:, 0].sum(0)
    totals = np.r_[[3, 0, 0, 0, -2, 6, 0], extra]
    report = _spike_metrics(totals)
    expected = {
        "spike_log_loss_nats": math.log(2),
        "off_spike_n_ticks": 2,
        "off_spike_nll_nats": 0.5 * (math.log(2 * math.pi) + 1),
        "off_spike_r2": 0,
        "off_spike_coverage_1sigma": 1,
        "mixture_r2": 1 - 5 / (14 / 3),
        "mixture_mean_sigma": math.sqrt(1.5),
        "mixture_coverage_1sigma": 2 / 3,
    }
    assert report.keys() == expected.keys()
    np.testing.assert_allclose(list(report.values()), list(expected.values()), atol=1e-12)


def drop_bins():
    """One of 100 controls alarms and large drops pass the same threshold."""
    controls = [[0.1]] * 98 + [[0.6], [0.95]]
    heights = [0.0] * 100 + [0.01, 0.02, 0.03, 0.05, 0.08]
    positives = [[0.6], [0.5], [0.2, 0.7], [0.8], [0.9]]
    report = drop_detection(controls + positives, heights)
    assert report["threshold"] == 0.6 and report["false_alarm_rate"] == 0.01
    assert [row["rate"] for row in report["bins"]] == [0, 0, 1, 1, 1]


def floor_occupancy():
    """Check valid counts independently of floor occupancy for each head."""
    values = np.array([[1, np.nan], [1, 2], [1, 2]])
    sigma = np.array([[1, 2], [1.009, 1.99], [1.02, np.nan]])
    np.testing.assert_array_equal(
        sigma_floor_counts(values, sigma, np.array([1, 2])), [[3, 1], [2, 1]]
    )


def run():
    """Run the CPU report checks."""
    results = []
    for test in (spike_parts, drop_bins, floor_occupancy):
        try:
            test()
        except Exception:
            results.append((test.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((test.__name__, "pass", ""))
    return results

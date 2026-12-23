"""Summarize label quality and dependence from a packed view.

Inputs are sample arrays or a PackedView. Outputs are numeric statistics
or a JSON-ready summary. ACF accumulates within-episode correlations.

Examples
--------
>>> accumulator = ACF(1)
>>> accumulator.add(episode_values)
>>> report = summary(packed_view, heads=["vx"], seed=0)
"""

from deep.data.analysis.coverage import command_entropy, coverage
from deep.data.analysis.information import (
    STRIDE,
    InformationOptions,
    feature_target_mi,
    head_label,
    mutual_info,
)
from deep.data.analysis.statistics import ACF, distribution, entropy_ratio, icc, round_report
from deep.data.analysis.summary import summary

__all__ = [
    "ACF",
    "InformationOptions",
    "STRIDE",
    "command_entropy",
    "coverage",
    "distribution",
    "entropy_ratio",
    "feature_target_mi",
    "head_label",
    "icc",
    "mutual_info",
    "round_report",
    "summary",
]

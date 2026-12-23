"""Check episode labels, clocks, and coverage in a packed view."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from deep.data import analysis, pack, split
from deep.data.cleaning.filters import filters
from deep.data.cleaning.masks import head_masks
from deep.data.cleaning.measurements import PackedMeasurements
from deep.data.cleaning.raw import raw_checks
from deep.data.cleaning.rules import CLOCK_TOL_S, COVER_MIN_OFF, SIGNS, check_status, sign_check


def _check_coverage(
    view: pack.PackedView, expect_push: Sequence[int] | None, push_labels: dict[str, int]
) -> dict[str, Any]:
    coverage = analysis.coverage(
        np.asarray(view.arrays["world"][view.episode_indices]), view.world_names
    )
    empty_bins = sorted(
        key
        for key, parameter_report in coverage.items()
        if parameter_report.get("empty_bins") and parameter_report["n_off"] >= COVER_MIN_OFF
    )
    thin_bins = sorted(
        key
        for key, parameter_report in coverage.items()
        if parameter_report.get("empty_bins") and parameter_report["n_off"] < COVER_MIN_OFF
    )
    push_counts = dict(view.manifest.get("push_counts_all_worlds", {}))
    is_push_count_expected = True
    if expect_push is not None:
        is_push_count_expected = (
            push_counts.get("push_count_gt0_dv_gt0"),
            push_counts.get("kicked_start"),
        ) == tuple(expect_push)
    return dict(
        status=check_status(not empty_bins and is_push_count_expected, bool(thin_bins)),
        empty_bins=empty_bins,
        empty_bins_few_samples=thin_bins,
        push_counts_all_worlds=push_counts,
        expect_push=list(expect_push) if expect_push else None,
        push_labels=push_labels,
        coverage=coverage,
    )


def _measurement_report(
    measurements: PackedMeasurements, rules: dict[str, Any] | None
) -> dict[str, Any]:
    failed_labels = sorted(
        name for name, counts in measurements.label_errors.items() if counts["bad"]
    )
    nonfinite_counts = measurements.nonfinite_counts
    tag_errors = measurements.tag_errors
    clock_errors = measurements.clock_errors
    signs = {
        name: sign_check(world_values, outcomes, SIGNS[name][2])
        for name, (world_values, outcomes) in measurements.sign_samples.items()
    }
    sign_statuses = [statistics["status"] for statistics in signs.values()]
    return {
        "L2.2": dict(
            status=check_status(not failed_labels),
            labels=measurements.label_errors,
            failed=failed_labels,
        ),
        "L2.3": measurements.icc_report(rules),
        "L2.4": dict(
            status=check_status(
                nonfinite_counts["frames_nonfinite_rows"] == 0
                and nonfinite_counts["truth_inf_rows"] == 0
            ),
            inf_labels=measurements.infinite_labels,
            **nonfinite_counts,
        ),
        "L2.5": dict(
            status=check_status(
                all(
                    tag_errors[name] == 0
                    for name in (
                        "mismatch_events",
                        "mismatch_derived",
                        "nonbinary",
                        "nonmonotone",
                        "nonfinite_age",
                    )
                )
            ),
            **tag_errors,
        ),
        "clocks": dict(
            status=check_status(
                max(value for name, value in clock_errors.items() if name.startswith("max"))
                <= CLOCK_TOL_S
            ),
            tol_s=CLOCK_TOL_S,
            **clock_errors,
        ),
        "L2.6": dict(
            status=check_status("FAIL" not in sign_statuses, "warn" in sign_statuses), signs=signs
        ),
    }


def packed_checks(
    source: str | Path | pack.PackedView,
    *,
    rules: dict[str, Any] | None = None,
    expect_push: Sequence[int] | None = None,
    sets: Sequence[str] = split.SETS,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Run packed data checks, including row filters and head masks.

    Rules map within-episode label names to rule text. Expected push
    counts give the numbers of active pushes and kicked starts.
    """
    view = (
        source
        if isinstance(source, pack.PackedView)
        else pack.open_packed(source, sets, verify_hashes=verify_hashes)
    )
    measurements = PackedMeasurements(view)
    for episode in view.episodes():
        measurements.add(episode)
    report = _measurement_report(measurements, rules)
    report["L2.7"] = _check_coverage(view, expect_push, measurements.push_labels)
    filter_values = filters(view, episode_filters=measurements.episode_filters)
    report["filters"] = dict(status="pass", **filter_values["counts"])
    report["masks"] = head_masks(view, report, filter_values)
    report["_filters"] = filter_values
    report["fell_episodes"] = int(measurements.fallen_episodes[view.episode_indices].sum())
    return report


def checks(
    source: str | Path | Sequence[str | Path] | pack.PackedView, **options: object
) -> dict[str, Any]:
    """Run raw or packed checks according to the source type."""
    check_options = cast("dict[str, Any]", options)
    if isinstance(source, pack.PackedView) or (
        isinstance(source, (str, Path)) and (Path(source) / "manifest.json").exists()
    ):
        return packed_checks(source, **check_options)
    directories = [source] if isinstance(source, (str, Path)) else list(source)
    return raw_checks(directories, **check_options)

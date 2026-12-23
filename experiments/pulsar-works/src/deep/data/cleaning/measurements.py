"""Accumulate per-episode measurements for the packed checks."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import analysis, labels, pack
from deep.data.cleaning.filters import EpisodeFilters
from deep.data.cleaning.rules import (
    CLOCK_TOL_S,
    CONSTANTS,
    POLICY_DT,
    SIGNS,
    check_status,
    effective_world,
    episode_cut,
    expected_surface,
    grip_error,
    truth_tolerance,
    world_rules,
)
from deep.s2 import targets

GAUSSIAN_HEADS = [
    name for name in targets.RECORDED_HEAD_NAMES if targets.HEAD_BY_NAME[name].kind == "gauss"
]
GAUSSIAN_COLUMNS = [targets.RECORDED_COLUMN_BY_NAME[name] for name in GAUSSIAN_HEADS]


@dataclass(frozen=True)
class _Episode:
    record: dict[str, Any]
    truth: NDArray
    time_s: NDArray[np.float64]
    period_s: float
    stop_tick: int

    @property
    def before_cut(self) -> NDArray:
        """Include the first row for comparison to world-fixed values."""
        return self.truth[: max(self.stop_tick, 1)]


class PackedMeasurements:
    """Accumulate checks in pack order so ties identify the first episode."""

    def __init__(self, view: pack.PackedView) -> None:
        self.view = view
        self.settings = view.manifest.get("folder_settings", {})
        self.episode_filters = EpisodeFilters.empty(view)
        self.fallen_episodes = np.zeros(len(view.offsets) - 1, bool)
        self.label_errors: dict[str, dict[str, Any]] = {}
        self.clock_errors: dict[str, Any] = dict(
            max_t_vs_tick=0.0,
            max_dt_vs_tick=0.0,
            max_tag_vs_t=0.0,
            max_period_vs_tick=0.0,
            worst=None,
        )
        self.tag_errors = dict(
            mismatch_events=0,
            mismatch_derived=0,
            nonbinary=0,
            nonmonotone=0,
            rows=0,
            nonfinite_age=0,
        )
        self.nonfinite_counts = dict(frames_nonfinite_rows=0, truth_inf_rows=0)
        self.infinite_labels: dict[str, int] = {}
        self.icc_rows: list[NDArray] = []
        self.icc_episode_ids: list[NDArray] = []
        self.sign_samples: dict[str, tuple[list[float], list[float]]] = {
            name: ([], []) for name in SIGNS
        }
        self.push_labels = dict(
            episodes_raw_push=0,
            episodes_relabelled_push=0,
            episodes_zero_force_push_label=0,
        )

    def add(self, episode: dict[str, Any]) -> None:
        """Measure one selected episode against the recorded labels and world."""
        episode_index = episode["e"]
        truth = np.asarray(episode["truth"])
        time_s = np.asarray(episode["t"], np.float64)
        stop_tick, is_blowup, is_fall = episode_cut(truth)
        self.fallen_episodes[episode_index] = is_fall
        bad_rows = self.episode_filters.record(episode, stop_tick, is_blowup=is_blowup)
        self._measure_nonfinite(truth[:stop_tick], bad_rows)
        world = episode["world"]
        timed_world = effective_world(world, self.settings.get(self.view.folder(episode_index)))
        period_s = episode["period"]
        if not np.isfinite(period_s):
            period_s = POLICY_DT * (1 + timed_world["loop_rate"])
        values = _Episode(episode, truth, time_s, period_s, stop_tick)
        self._measure_world(values, timed_world)
        self._measure_clock(values)
        self._measure_tags(values)
        kept_ticks = np.arange(0, stop_tick, analysis.STRIDE)
        self.icc_rows.append(truth[kept_ticks][:, GAUSSIAN_COLUMNS])
        self.icc_episode_ids.append(np.full(len(kept_ticks), episode_index))
        self._measure_signs(values)
        self._measure_pushes(values)

    def _measure_nonfinite(self, truth: NDArray, bad_rows: NDArray[np.bool_]) -> None:
        self.nonfinite_counts["frames_nonfinite_rows"] += int(bad_rows.sum())
        infinite_truth = np.isinf(truth)
        self.nonfinite_counts["truth_inf_rows"] += int(infinite_truth.any(1).sum())
        for column_index in np.flatnonzero(infinite_truth.any(0)):
            name = targets.RECORDED_HEAD_NAMES[column_index]
            self.infinite_labels[name] = self.infinite_labels.get(name, 0) + 1

    def _measure_world(self, values: _Episode, timed_world: dict[str, float]) -> None:
        episode = values.record
        world = episode["world"]
        before_cut = values.before_cut
        period_s = values.period_s
        for label_name, expected in world_rules(world, timed_world, period_s).items():
            label_values = before_cut[:, targets.RECORDED_COLUMN_BY_NAME[label_name]].astype(
                np.float64
            )
            if not np.isfinite(label_values).any():
                continue  # not recorded in this folder
            error = float(np.nanmax(np.abs(label_values - expected)))
            counts = self.label_errors.setdefault(
                label_name, dict(episodes=0, bad=0, max_err=0.0, worst=None)
            )
            counts["episodes"] += 1
            if error > truth_tolerance(expected):
                counts["bad"] += 1
            if error > counts["max_err"]:
                counts["max_err"], counts["worst"] = error, episode["key"]
        if np.isfinite(before_cut[:, targets.RECORDED_COLUMN_BY_NAME["grip"]]).any():
            error, surface_friction = grip_error(before_cut, world)
            counts = self.label_errors.setdefault(
                "grip", dict(episodes=0, bad=0, max_err=0.0, worst=None)
            )
            counts["episodes"] += 1
            counts["bad"] += int(error > truth_tolerance(surface_friction))
            if error > counts["max_err"]:
                counts["max_err"], counts["worst"] = error, episode["key"]

    def _measure_clock(self, values: _Episode) -> None:
        episode, truth, time_s = values.record, values.truth, values.time_s
        period_s = values.period_s
        tick_count = len(time_s)
        if tick_count:
            label_time_s = labels._clock_s(truth, None)
            deviations_s = [
                float(np.max(np.abs((time_s - time_s[0]) - label_time_s))),
                (
                    float(
                        np.max(
                            np.abs(
                                np.diff(time_s)
                                - truth[:-1, targets.RECORDED_COLUMN_BY_NAME["tick_s"]]
                            )
                        )
                    )
                    if tick_count > 1
                    else 0.0
                ),
                float(
                    np.max(
                        np.abs(
                            np.asarray(episode["events"][:, 0], np.float64) - (time_s - time_s[0])
                        )
                    )
                ),
                float(
                    np.nanmax(
                        np.abs(truth[:, targets.RECORDED_COLUMN_BY_NAME["tick_s"]] - period_s)
                    )
                ),
            ]
            for key, deviation_s in zip(
                ("max_t_vs_tick", "max_dt_vs_tick", "max_tag_vs_t", "max_period_vs_tick"),
                deviations_s,
                strict=False,
            ):
                if deviation_s > self.clock_errors[key]:
                    self.clock_errors[key] = deviation_s
                    if deviation_s > CLOCK_TOL_S:
                        self.clock_errors["worst"] = (episode["key"], key)

    def _measure_tags(self, values: _Episode) -> None:
        episode, truth, time_s = values.record, values.truth, values.time_s
        world = episode["world"]
        tick_count = len(time_s)
        event_values = np.asarray(episode["events"], np.float64)
        expected_events, _ = labels.event_tags(truth, time_s)
        self.tag_errors["rows"] += tick_count
        self.tag_errors["mismatch_events"] += int(
            (~np.isclose(event_values, expected_events, atol=1e-5, equal_nan=True)).any(1).sum()
        )
        derived_values = np.asarray(episode["derived"], np.float64)
        expected_derived = pack.derived(truth, episode["t"], world)
        self.tag_errors["mismatch_derived"] += int(
            (~np.isclose(derived_values, expected_derived, atol=1e-6, equal_nan=True)).any(1).sum()
        )
        self.tag_errors["nonfinite_age"] += int((~np.isfinite(event_values[:, 0])).sum())
        for column_index in (1, 2):
            self.tag_errors["nonbinary"] += int(
                (~np.isin(event_values[:, column_index], (0.0, 1.0))).sum()
            )
            self.tag_errors["nonmonotone"] += int(
                (np.diff(event_values[:, column_index]) < 0).sum()
            )

    def _measure_signs(self, values: _Episode) -> None:
        before_cut, stop_tick = values.before_cut, values.stop_tick
        world = values.record["world"]
        if stop_tick >= 10:
            knee_use = labels.use_label(
                before_cut[
                    :,
                    [
                        targets.RECORDED_COLUMN_BY_NAME[f"use_{wheel}_calf"]
                        for wheel in targets.WHEEL_NAMES
                    ],
                ].astype(np.float64)
            )
            outcomes = dict(
                knee_use=float(np.nanmean(knee_use)) if np.isfinite(knee_use).any() else np.nan,
                slip_rate=float(
                    (
                        before_cut[
                            :,
                            [
                                targets.RECORDED_COLUMN_BY_NAME[f"slip_flag_{wheel}"]
                                for wheel in targets.WHEEL_NAMES
                            ],
                        ]
                        > 0.5
                    )
                    .any(1)
                    .mean()
                ),
                sat_share=float(
                    (before_cut[:, targets.RECORDED_COLUMN_BY_NAME["saturated"]] > 0.5).mean()
                ),
            )
            world_values = dict(
                payload_kg=world["payload_kg"],
                surf_mu=expected_surface(world)["mu"],
                motor=world["kt"] * world["voltage"],
            )
            for name, (world_name, outcome_name, _) in SIGNS.items():
                self.sign_samples[name][0].append(world_values[world_name])
                self.sign_samples[name][1].append(outcomes[outcome_name])

    def _measure_pushes(self, values: _Episode) -> None:
        truth, stop_tick = values.truth, values.stop_tick
        derived_values = np.asarray(values.record["derived"], np.float64)
        raw_push = truth[:stop_tick, targets.RECORDED_COLUMN_BY_NAME["push_recent"]] > 0.5
        relabelled_push = derived_values[:stop_tick, pack.DERIVED_NAMES.index("push_recent")] > 0.5
        self.push_labels["episodes_raw_push"] += int(raw_push.any())
        self.push_labels["episodes_relabelled_push"] += int(relabelled_push.any())
        self.push_labels["episodes_zero_force_push_label"] += int(
            raw_push.any() and not relabelled_push.any()
        )

    def icc_report(self, rules: dict[str, Any] | None) -> dict[str, Any]:
        """Report how constant labels vary within episodes."""
        values_by_head = (
            np.concatenate(self.icc_rows) if self.icc_rows else np.zeros((0, len(GAUSSIAN_HEADS)))
        )
        episode_ids = (
            np.concatenate(self.icc_episode_ids) if self.icc_episode_ids else np.zeros(0, int)
        )
        icc_by_head = {}
        for column_index, name in enumerate(GAUSSIAN_HEADS):
            values = (
                labels.use_label(values_by_head[:, column_index].astype(np.float64))
                if name.startswith("use_")
                else values_by_head[:, column_index]
            )
            icc_by_head[name] = analysis.icc(values, episode_ids)
        rules = rules or {}
        moving_constants = sorted(
            name
            for name in CONSTANTS
            if name in icc_by_head and (icc_by_head[name].get("episodes_varying") or 0) > 0
        )
        no_rule = [name for name in moving_constants if name not in rules]
        return dict(
            status=check_status(True, bool(no_rule)),
            icc=icc_by_head,
            moving_constants=moving_constants,
            rules=rules,
            no_rule=no_rule,
        )

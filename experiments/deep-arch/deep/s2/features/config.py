"""Read saved feature options and describe their ordered output columns."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from deep.s1.history import HistoryConfig
from deep.s2.targets import JOINT_NAMES, WHEEL_NAMES

FEATURE_GROUPS = ("phys_plus", "run_mean", "stores", "events", "delay_lags", "thin_filter", "age")
ROUND2_FEATURE_GROUPS = ("physics_inputs",)  # W6, apart so the screen group list is unchanged
EVIDENCE_STORE_NAMES = ("grip", "motor", "payload")
EVENT_NAMES = ("slip", "sat")
STORE_OUTPUT_NAMES = ("P", "b", "mean", "inv_sqrt_P", "count")
EVENT_OUTPUT_NAMES = ("peak", "count", "since")


@dataclass(frozen=True)
class FeatureConfig:
    """Configure feature groups using the field names saved under features."""

    phys_plus: bool = False
    run_mean: bool = False
    stores: bool = False
    events: bool = False
    delay_lags: bool = False
    thin_filter: bool = False
    age: bool = False
    fill: str = "zero_after_norm"
    run_mean_of: tuple[str, ...] = ("frame",)
    clip_legs: bool = True
    store_mode: str = "event"
    store_p0: float = 1.0
    store_y0: tuple[float, ...] = (0.0, 0.0, 0.0)
    slip_thr: float = 0.3
    quiet_gyro: float = 0.3
    quiet_qd: float = 0.5
    knee_min: float = 1.0
    peak_keep: float = 1.0
    lag_k: int = 5
    lag_fade_s: float = 1.0
    n_raw: int = 10
    n_thin: int = 8
    thin_every: int = 5
    thin_box: int = 5
    thin_mask: bool = True
    physics_inputs: bool = False
    fast_signals: bool = False

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None = None) -> "FeatureConfig":
        """Read persisted feature options, defaulting any omitted field."""
        options = dict(values or {})
        unknown = set(options) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown features keys: {sorted(unknown)}")
        for sequence_name in ("run_mean_of", "store_y0"):
            if sequence_name in options:
                options[sequence_name] = tuple(options[sequence_name])
        return cls(**options).validate()

    def to_dict(self) -> dict[str, Any]:
        """Write feature options under the existing run-config keys."""
        saved = asdict(self)
        if not self.physics_inputs:
            saved.pop("physics_inputs")
        if not self.fast_signals:
            saved.pop("fast_signals")
        return saved

    def validate(self) -> "FeatureConfig":
        """Check the fill rule, evidence prior, and running mean inputs."""
        if self.fill != "zero_after_norm":
            raise ValueError(f"features fill {self.fill!r}: only 'zero_after_norm' is defined")
        if self.store_mode not in ("event", "frame"):
            raise ValueError(f"store_mode {self.store_mode!r}")
        if not self.store_p0 > 0:
            raise ValueError("store_p0 must be > 0 (the prior weight)")
        if len(self.store_y0) != len(EVIDENCE_STORE_NAMES) or set(self.run_mean_of) - {
            "frame",
            "phys_plus",
        }:
            raise ValueError("store_y0 needs 3 values; run_mean_of takes 'frame' and 'phys_plus'")
        return self

    def thinned_ages_ticks(self) -> list[int]:
        """Return the Stage 1 F2 ages in column order, in ticks."""
        history_config = HistoryConfig(
            raw_frame_count=self.n_raw,
            thinned_frame_count=self.n_thin,
            thin_every_ticks=self.thin_every,
        )
        return history_config.frame_ages[self.n_raw :]

    def group_names(self) -> dict[str, list[str]]:
        """Return enabled groups and their channel names in output order."""
        source_names = {"frame": frame_channel_names(), "phys_plus": physics_channel_names()}
        names_by_group = {}
        if self.phys_plus:
            names_by_group["phys_plus"] = source_names["phys_plus"]
        if self.run_mean:
            names_by_group["run_mean"] = [
                f"mean_{name}" for source in self.run_mean_of for name in source_names[source]
            ]
        if self.stores:
            names_by_group["stores"] = [
                f"store_{store}_{output}"
                for store in EVIDENCE_STORE_NAMES
                for output in STORE_OUTPUT_NAMES
            ]
        if self.events:
            names_by_group["events"] = [
                f"event_{event}_{output}" for event in EVENT_NAMES for output in EVENT_OUTPUT_NAMES
            ]
        if self.delay_lags:
            names_by_group["delay_lags"] = [
                f"lag{lag_ticks}_{wheel}"
                for lag_ticks in range(self.lag_k + 1)
                for wheel in WHEEL_NAMES
            ]
        if self.thin_filter:
            ages_ticks = self.thinned_ages_ticks()
            names_by_group["thin_filter"] = [
                f"thin{age_ticks}_{name}"
                for age_ticks in ages_ticks
                for name in source_names["frame"]
            ] + ([f"thin{age_ticks}_mask" for age_ticks in ages_ticks] if self.thin_mask else [])
        if self.age:
            names_by_group["age"] = ["age_t", "age_log1p_t"]
        if self.physics_inputs:
            names_by_group["physics_inputs"] = [
                *(f"fk_speed_{wheel}_m_s" for wheel in WHEEL_NAMES),
                *(f"fk_slip_{wheel}_m_s" for wheel in WHEEL_NAMES),
                "step_front_rear_m",
                "step_left_right_m",
            ]
        if self.fast_signals:
            names_by_group["fast_signals"] = [
                f"wheel_speed_jump_{wheel}_rad_s" for wheel in WHEEL_NAMES
            ]
        return names_by_group

    def names(self) -> list[str]:
        """Return the names of the output columns in order."""
        return [name for group_names in self.group_names().values() for name in group_names]

    def columns(self) -> dict[str, np.ndarray]:
        """Return one int64 index array (group_width,) per enabled group."""
        columns_by_group = {}
        start = 0
        for group, group_names in self.group_names().items():
            columns_by_group[group] = np.arange(start, start + len(group_names))
            start += len(group_names)
        return columns_by_group

    def size(self) -> int:
        """Return the number of output columns."""
        return sum(map(len, self.group_names().values()))


def frame_channel_names() -> list[str]:
    """Return the names of the 60 evaluator frame columns in order."""
    return (
        ["cmd_vx", "cmd_vy", "cmd_wz", "gyro_x", "gyro_y", "gyro_z", "grav_x", "grav_y", "grav_z"]
        + [f"q_{joint}" for joint in JOINT_NAMES]
        + [f"qdot_{joint}" for joint in JOINT_NAMES]
        + [f"act_{joint}" for joint in JOINT_NAMES]
        + ["pose_height", "pose_pitch", "pose_roll"]
    )


def physics_channel_names() -> list[str]:
    """Return the names of the 26 enhanced physics columns in order."""
    return (
        [f"tau_{joint}" for joint in JOINT_NAMES]
        + [f"f_wheel_{wheel}" for wheel in WHEEL_NAMES]
        + [f"rim_{wheel}" for wheel in WHEEL_NAMES]
        + ["pitch", "roll"]
    )

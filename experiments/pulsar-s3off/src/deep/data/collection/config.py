"""Define the worker settings carried from the collection CLI."""

import argparse
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

from deep.data.collection.actuators import ACTUATOR_MODEL_VERSIONS, LEGACY_ACTUATOR_MODELS
from deep.data.collection.event_truth import LEGACY_DROP_WINDOW_S, EventTruthConfig
from deep.data.collection.excitation import ExcitingSegment, ExcitingSegmentOptions
from deep.data.collection.motor_changes import MotorChangeConfig
from deep.data.collection.self_contact_truth import SELF_CONTACT_NAMES

DEFAULT_ACTION_NOISE_OU_SIGMA = 0.1
DEFAULT_ACTION_NOISE_OU_TAU_S = 0.2


@dataclass(frozen=True, kw_only=True)
class CollectionConfig:
    """Configure driver loading, episode modes and the worker output directory."""

    scripts_dir: str
    driver_dirs: tuple[str, ...]
    output_dir: Path
    duration_s: float
    command_mode: str
    hold: str
    episode_timeout_s: float
    is_raw: bool = False
    is_fixed_command: bool = False
    is_delay_always_enabled: bool = False
    actuator_model: str = "sim"
    matched_worlds: int = 0
    is_exciting_segments_enabled: bool = False
    exciting_segment_options: ExcitingSegmentOptions = ExcitingSegmentOptions()
    is_action_noise_ou_enabled: bool = False
    action_noise_ou_sigma: float = DEFAULT_ACTION_NOISE_OU_SIGMA
    action_noise_ou_tau_s: float = DEFAULT_ACTION_NOISE_OU_TAU_S
    patch_changes: int | None = None
    is_carry_robot_values_enabled: bool = False
    is_fall_context_recorded: bool = False
    event_truth: EventTruthConfig = EventTruthConfig()
    motor_changes: MotorChangeConfig = MotorChangeConfig()
    driver_shim: tuple[str, ...] = ()
    wheel_shim: str = "none"
    guaranteed_axis_shares: dict[str, float] | None = None
    is_self_contact_label_enabled: bool = False

    def __post_init__(self) -> None:
        """Check the round 3 settings before workers or output files are created."""
        if not 0 <= self.matched_worlds <= len(self.driver_dirs):
            raise ValueError("matched_worlds must be between zero and the number of drivers")
        if self.matched_worlds and len(set(self.driver_dirs)) != len(self.driver_dirs):
            raise ValueError("matched_worlds requires distinct driver directories")
        if self.is_carry_robot_values_enabled and self.matched_worlds == 0:
            raise ValueError("carry_robot_values requires matched_worlds")
        if self.patch_changes is not None and self.patch_changes < 0:
            raise ValueError("patch_changes must be nonnegative")
        if (
            not math.isfinite(self.action_noise_ou_sigma)
            or self.action_noise_ou_sigma < 0
            or not math.isfinite(self.action_noise_ou_tau_s)
            or self.action_noise_ou_tau_s <= 0
        ):
            raise ValueError("action noise requires finite sigma >= 0 and tau_s > 0")
        if self.is_raw and (self.round3_metadata() or self.round4_settings()):
            raise ValueError("round 3 flags require the wrapped collector, without raw mode")

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> Self:
        """Read the collector's worker setting keys."""
        return cls(
            scripts_dir=settings["scripts"],
            driver_dirs=tuple(settings["drivers"]),
            output_dir=Path(settings["out"]),
            duration_s=settings["duration"],
            command_mode=settings["cmd_mode"],
            hold=settings["hold"],
            episode_timeout_s=settings["episode_timeout"],
            is_raw=settings.get("raw", False),
            is_fixed_command=settings.get("fixed_cmd", False),
            is_delay_always_enabled=settings.get("delays_always", False),
            actuator_model=settings.get("actuator", "sim"),
            matched_worlds=settings.get("matched_worlds", 0),
            is_exciting_segments_enabled=settings.get("exciting_segments", False),
            exciting_segment_options=ExcitingSegmentOptions(
                **settings.get("exciting_segment_options", {})
            ),
            is_action_noise_ou_enabled=settings.get("action_noise_ou", False),
            action_noise_ou_sigma=settings.get(
                "action_noise_ou_sigma", DEFAULT_ACTION_NOISE_OU_SIGMA
            ),
            action_noise_ou_tau_s=settings.get(
                "action_noise_ou_tau_s", DEFAULT_ACTION_NOISE_OU_TAU_S
            ),
            patch_changes=settings.get("patch_changes"),
            is_carry_robot_values_enabled=settings.get("carry_robot_values", False),
            is_fall_context_recorded=settings.get("record_fall_context", False),
            driver_shim=tuple(settings.get("driver_shim", ())),
            wheel_shim=settings.get("wheel_shim", "none"),
            guaranteed_axis_shares=settings.get("guaranteed_axis_shares"),
            is_self_contact_label_enabled=settings.get("self_contact_label", False),
            motor_changes=MotorChangeConfig(
                **{name: settings[name] for name in asdict(MotorChangeConfig()) if name in settings}
            ),
            event_truth=EventTruthConfig(
                **{name: settings[name] for name in asdict(EventTruthConfig()) if name in settings}
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Write JSON-compatible worker settings, omitting unused round 3 keys."""
        return (
            {
                "scripts": self.scripts_dir,
                "drivers": list(self.driver_dirs),
                "out": str(self.output_dir),
                "duration": self.duration_s,
                "cmd_mode": self.command_mode,
                "hold": self.hold,
                "raw": self.is_raw,
                "fixed_cmd": self.is_fixed_command,
                "episode_timeout": self.episode_timeout_s,
                "delays_always": self.is_delay_always_enabled,
                "actuator": self.actuator_model,
            }
            | self._actuator_version_setting()
            | self._round3_settings()
            | self.round4_settings()
        )

    def round4_settings(self) -> dict[str, Any]:
        """Return enabled round 4 worker settings."""
        settings = {
            name: value
            for active, default in (
                (self.event_truth, EventTruthConfig()),
                (self.motor_changes, MotorChangeConfig()),
            )
            for name, value in asdict(active).items()
            if value != getattr(default, name)
        }
        if self.driver_shim:
            settings["driver_shim"] = self.driver_shim
        if self.wheel_shim != "none":
            settings["wheel_shim"] = self.wheel_shim
        if self.guaranteed_axis_shares:
            settings["guaranteed_axis_shares"] = self.guaranteed_axis_shares
        if self.is_self_contact_label_enabled:
            settings["self_contact_label"] = True
        return settings

    def extra_truth_names(self) -> list[str]:
        """Return the optional truth columns in the order the episode truth writes them."""
        names = self.event_truth.extra_names()
        if self.is_self_contact_label_enabled:
            names += list(SELF_CONTACT_NAMES)
        return names

    @property
    def self_contact_window_s(self) -> float:
        """Seconds a self contact stays "recent": the event window, else 1 s like drop (Q10)."""
        return self.event_truth.event_window_s or LEGACY_DROP_WINDOW_S

    def _actuator_version_setting(self) -> dict[str, int]:
        # Data made before 28 Nov has no version key ("sim" and "measured" are version 1 there).
        # Newer models write it; old paths stay byte-equal for the golden tests.
        if self.actuator_model in LEGACY_ACTUATOR_MODELS:
            return {}
        return {"actuator_version": ACTUATOR_MODEL_VERSIONS[self.actuator_model]}

    def _round3_settings(self) -> dict[str, Any]:
        settings = {
            "matched_worlds": self.matched_worlds,
            "exciting_segments": self.is_exciting_segments_enabled,
            "action_noise_ou": self.is_action_noise_ou_enabled,
            "patch_changes": self.patch_changes,
            "carry_robot_values": self.is_carry_robot_values_enabled,
        }
        defaults = {
            "exciting_segment_options": asdict(ExcitingSegmentOptions()),
            "action_noise_ou_sigma": DEFAULT_ACTION_NOISE_OU_SIGMA,
            "action_noise_ou_tau_s": DEFAULT_ACTION_NOISE_OU_TAU_S,
        }
        tunables = {
            "exciting_segment_options": asdict(self.exciting_segment_options),
            "action_noise_ou_sigma": self.action_noise_ou_sigma,
            "action_noise_ou_tau_s": self.action_noise_ou_tau_s,
        }
        if self.is_fall_context_recorded:
            settings["record_fall_context"] = True
        if any(
            (
                self.matched_worlds,
                self.is_exciting_segments_enabled,
                self.is_action_noise_ou_enabled,
                self.patch_changes is not None,
                self.is_carry_robot_values_enabled,
                self.is_fall_context_recorded,
            )
        ):
            return settings | tunables
        return {name: value for name, value in tunables.items() if value != defaults[name]}

    def round3_metadata(self) -> dict[str, Any]:
        """Describe the configured round 3 features and any stored segment codes."""
        metadata = self._round3_settings()
        if self.is_exciting_segments_enabled:
            metadata["segment_codes"] = {
                segment.name.lower(): int(segment) for segment in ExcitingSegment
            }
        return metadata


def add_round3_arguments(parser: argparse.ArgumentParser, *, is_help_requested: bool) -> None:
    """Register round 3 options while keeping the legacy help flag list stable."""
    group = parser.add_argument_group("round 3 options")
    group.add_argument(
        "--help-round3",
        action="help",
        help="show round 3 options" if is_help_requested else argparse.SUPPRESS,
    )
    group.add_argument(
        "--matched-worlds",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "distinct drivers per world (0 uses the legacy draw)"
            if is_help_requested
            else argparse.SUPPRESS
        ),
    )
    group.add_argument(
        "--exciting-segments",
        action="store_true",
        default=argparse.SUPPRESS,
        help="overlay command and action excitation" if is_help_requested else argparse.SUPPRESS,
    )
    group.add_argument(
        "--action-noise-ou",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "add seeded Ornstein–Uhlenbeck action offsets"
            if is_help_requested
            else argparse.SUPPRESS
        ),
    )
    group.add_argument(
        "--record-fall-context",
        action="store_true",
        default=argparse.SUPPRESS,
        help="record fall and terrain exit timing" if is_help_requested else argparse.SUPPRESS,
    )
    group.add_argument(
        "--patch-changes",
        type=int,
        default=argparse.SUPPRESS,
        help="set the number of timed grip changes" if is_help_requested else argparse.SUPPRESS,
    )
    group.add_argument(
        "--carry-robot-values",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "mark shared robot values and carry the bus sag at matched episode seams"
            if is_help_requested
            else argparse.SUPPRESS
        ),
    )

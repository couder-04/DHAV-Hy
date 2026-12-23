"""Define the worker settings carried from the collection CLI."""

import argparse
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

from deep.data.collection.excitation import ExcitingSegment, ExcitingSegmentOptions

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
        if self.is_raw and self.round3_metadata():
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
        )

    def to_dict(self) -> dict[str, Any]:
        """Write JSON-compatible worker settings, omitting unused round 3 keys."""
        return {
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
        } | self._round3_settings()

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
        if any(
            (
                self.matched_worlds,
                self.is_exciting_segments_enabled,
                self.is_action_noise_ou_enabled,
                self.patch_changes is not None,
                self.is_carry_robot_values_enabled,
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

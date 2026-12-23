"""S3 run options that leave the v6 plan and episode JSON unchanged at their defaults."""

import math
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from deep.s3.harness.grid import DEFAULT_GRID_SPEEDS, GridSpeeds

# Official actuator values (G16, D86; Pipeline page "s4-rules"): leg kp 40 and
# kd 1, wheel kd 0.5, wheel velocity target clip 45 rad/s. No damping shim.
OFFICIAL_LEG_KP = 40.0
OFFICIAL_LEG_KD = 1.0
OFFICIAL_WHEEL_KD = 0.5
OFFICIAL_WHEEL_TARGET_CLIP_RAD_S = 45.0
WHEEL_SLICE = slice(3, 16, 4)
LEG_INDICES = [index for index in range(16) if index % 4 != 3]
V6_ACTUATOR_MODEL = "measured_mirrored"


class GainRuntime(Protocol):
    """Organiser runtime fields that hold the per-joint PD gains and clips."""

    kp: NDArray[np.floating]
    kd: NDArray[np.floating]


@dataclass(frozen=True, kw_only=True)
class EpisodeRecordingOptions:
    """Extra per-episode measurements; all off keep the v6 JSON layout.

    ``is_self_contact_physics_rate`` (D109 Q20, needs ``is_self_contact_recorded``)
    reads self contacts at every physics step and gates on the whole run, as the
    organisers count; off keeps the policy-tick, test-phase gate.
    """

    is_self_contact_recorded: bool = False
    is_smoothness_recorded: bool = False
    is_self_contact_physics_rate: bool = False
    is_wheel_physics_peak_recorded: bool = False

    def __post_init__(self) -> None:
        """Reject a physics-rate request without self-contact recording."""
        if self.is_self_contact_physics_rate and not self.is_self_contact_recorded:
            raise ValueError("is_self_contact_physics_rate needs is_self_contact_recorded")

    def plan_record(self) -> dict:
        """Return the plan.json entry; optional fields appear only when on (M0 hashes kept)."""
        values = asdict(self)
        if not self.is_self_contact_physics_rate:
            del values["is_self_contact_physics_rate"]
        if not self.is_wheel_physics_peak_recorded:
            del values["is_wheel_physics_peak_recorded"]
        return values


@dataclass(frozen=True, kw_only=True)
class HarnessOptions:
    """Gains, actuator law, cell plan and recording options of one S3 run."""

    gains: Literal["policy", "official"] = "policy"
    actuator_model: str = V6_ACTUATOR_MODEL
    is_all_cells: bool = False
    speeds: GridSpeeds = DEFAULT_GRID_SPEEDS
    recording: EpisodeRecordingOptions = field(default_factory=EpisodeRecordingOptions)

    def plan_entries(self) -> dict:
        """Return only the non-default options, so a default run keeps the v6 plan hash."""
        entries: dict = {}
        if self.gains != "policy":
            entries["gains"] = self.gains
            entries["official_gains"] = official_gain_values()
        if self.is_all_cells:
            entries["all_cells"] = True
        if not self.speeds.is_default:
            entries["grid_speeds"] = self.speeds.plan_record()
        if self.recording != EpisodeRecordingOptions():
            entries["recording"] = self.recording.plan_record()
        return entries


def official_gain_values() -> dict[str, float]:
    """Return the official gains and wheel clip recorded in plan.json."""
    return {
        "leg_kp": OFFICIAL_LEG_KP,
        "leg_kd": OFFICIAL_LEG_KD,
        "wheel_kd": OFFICIAL_WHEEL_KD,
        "wheel_target_clip_rad_s": OFFICIAL_WHEEL_TARGET_CLIP_RAD_S,
    }


def apply_official_gains(
    runtime: GainRuntime, wheel_target_clip_rad_s: float = OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
) -> dict[str, list[float]]:
    """Overwrite a loaded runtime's (16,) gains and wheel clip with the official values.

    Parameters
    ----------
    runtime
        Loaded organiser runtime exposing ``kp``, ``kd``, ``target_lo`` and ``target_hi``.
    wheel_target_clip_rad_s
        Positive wheel velocity target clip (rad/s) applied to ``WHEEL_SLICE``.

    Returns
    -------
    dict
        Applied (16,) ``kp`` and ``kd`` in policy order and (4,) wheel clips in rad/s.
    """
    proportional_gain = np.array(runtime.kp, dtype=np.float64)
    derivative_gain = np.array(runtime.kd, dtype=np.float64)
    proportional_gain[LEG_INDICES] = OFFICIAL_LEG_KP
    derivative_gain[LEG_INDICES] = OFFICIAL_LEG_KD
    derivative_gain[WHEEL_SLICE] = OFFICIAL_WHEEL_KD
    runtime.kp = proportional_gain.astype(np.asarray(runtime.kp).dtype)
    runtime.kd = derivative_gain.astype(np.asarray(runtime.kd).dtype)
    return {
        "kp": proportional_gain.tolist(),
        "kd": derivative_gain.tolist(),
        **apply_wheel_target_clip(runtime, wheel_target_clip_rad_s),
    }


def read_wheel_target_clip_rad_s(runtime: GainRuntime) -> float | None:
    """Return the runtime's finite positive wheel target clip in rad/s, or None if unbounded."""
    bounds = []
    for attribute in ("target_lo", "target_hi"):
        clip_rad_s = getattr(runtime, attribute, None)
        if clip_rad_s is None:
            return None
        wheel_bounds = np.abs(np.asarray(clip_rad_s, dtype=np.float64)[WHEEL_SLICE])
        if not np.all(np.isfinite(wheel_bounds)):
            return None
        bounds.append(float(wheel_bounds.max()))
    clip_rad_s = max(bounds)
    return clip_rad_s if clip_rad_s > 0.0 else None


def save_wheel_target_bounds(
    runtime: GainRuntime,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return copies of ``(target_lo, target_hi)`` (shape ``(16,)``, rad/s) for later restore."""
    saved = []
    for attribute in ("target_lo", "target_hi"):
        clip_rad_s = getattr(runtime, attribute, None)
        if clip_rad_s is None:
            raise ValueError(f"runtime has no {attribute}; cannot save wheel target bounds")
        saved.append(np.array(clip_rad_s, dtype=np.float64, copy=True))
    return saved[0], saved[1]


def restore_wheel_target_clip(
    runtime: GainRuntime,
    previous_bounds_rad_s: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    """Restore ``target_lo`` and ``target_hi`` saved by ``save_wheel_target_bounds``."""
    runtime.target_lo = np.array(previous_bounds_rad_s[0], dtype=np.float64, copy=True)  # type: ignore[attr-defined]
    runtime.target_hi = np.array(previous_bounds_rad_s[1], dtype=np.float64, copy=True)  # type: ignore[attr-defined]


def apply_wheel_target_clip(
    runtime: GainRuntime, wheel_target_clip_rad_s: float
) -> dict[str, list[float]]:
    """Set and return the evaluator target bounds of the four wheels in rad/s."""
    if not math.isfinite(wheel_target_clip_rad_s) or wheel_target_clip_rad_s <= 0:
        raise ValueError("wheel_target_clip_rad_s must be positive and finite")
    applied = {}
    for attribute, sign in (("target_lo", -1.0), ("target_hi", 1.0)):
        clip_rad_s = getattr(runtime, attribute, None)
        if clip_rad_s is None:
            raise ValueError(f"runtime has no {attribute}; cannot set the official wheel clip")
        clip_rad_s = np.array(clip_rad_s, dtype=np.float64)
        clip_rad_s[WHEEL_SLICE] = sign * wheel_target_clip_rad_s
        setattr(runtime, attribute, clip_rad_s)
        # Only the (4,) wheel clips: leg targets may be unbounded (inf), which JSON rejects.
        applied[f"wheel_{attribute}"] = clip_rad_s[WHEEL_SLICE].tolist()
    return applied

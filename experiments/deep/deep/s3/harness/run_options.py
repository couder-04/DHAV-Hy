"""S3 run options that leave the v6 plan and episode JSON unchanged at their defaults."""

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
    """Extra per-episode measurements; both off keep the v6 JSON layout."""

    is_self_contact_recorded: bool = False
    is_smoothness_recorded: bool = False


@dataclass(frozen=True, kw_only=True)
class HarnessOptions:
    """Gains, actuator law, cell plan and recording options of one S3 run.

    ``gains`` "policy" keeps each policy's deploy.yaml gains (v6);
    "official" applies the official values above. ``actuator_model`` is the
    collection actuator model: "measured_mirrored" (v6, dyno leg curve with
    mirrored braking) or "sim" (the organisers' own DC-motor law).
    """

    gains: Literal["policy", "official"] = "policy"
    actuator_model: str = V6_ACTUATOR_MODEL
    is_all_cells: bool = False
    speeds: GridSpeeds = DEFAULT_GRID_SPEEDS
    recording: EpisodeRecordingOptions = field(default_factory=EpisodeRecordingOptions)

    def plan_entries(self) -> dict:
        """Return only the non-default options, so a default run keeps the v6 plan hash.

        The actuator model is recorded by the plan's existing ``actuator`` key.
        """
        entries: dict = {}
        if self.gains != "policy":
            entries["gains"] = self.gains
            entries["official_gains"] = official_gain_values()
        if self.is_all_cells:
            entries["all_cells"] = True
        if not self.speeds.is_default:
            entries["grid_speeds"] = asdict(self.speeds)
        if self.recording != EpisodeRecordingOptions():
            entries["recording"] = asdict(self.recording)
        return entries


def official_gain_values() -> dict[str, float]:
    """Return the official gains and wheel clip recorded in plan.json."""
    return {
        "leg_kp": OFFICIAL_LEG_KP,
        "leg_kd": OFFICIAL_LEG_KD,
        "wheel_kd": OFFICIAL_WHEEL_KD,
        "wheel_target_clip_rad_s": OFFICIAL_WHEEL_TARGET_CLIP_RAD_S,
    }


def apply_official_gains(runtime: GainRuntime) -> dict[str, list[float]]:
    """Overwrite a loaded runtime's (16,) gains and wheel clip with the official values.

    Wheel kp is left as declared (0 on velocity joints). The episode
    actuator later scales these by the world's kp / kd factors, as for
    declared gains.

    Returns
    -------
    dict
        The applied (16,) kp and kd in policy order and the (4,) wheel
        target clips in rad/s.
    """
    proportional_gain = np.array(runtime.kp, dtype=np.float64)
    derivative_gain = np.array(runtime.kd, dtype=np.float64)
    proportional_gain[LEG_INDICES] = OFFICIAL_LEG_KP
    derivative_gain[LEG_INDICES] = OFFICIAL_LEG_KD
    derivative_gain[WHEEL_SLICE] = OFFICIAL_WHEEL_KD
    runtime.kp = proportional_gain.astype(np.asarray(runtime.kp).dtype)
    runtime.kd = derivative_gain.astype(np.asarray(runtime.kd).dtype)
    applied = {"kp": proportional_gain.tolist(), "kd": derivative_gain.tolist()}
    for attribute, sign in (("target_lo", -1.0), ("target_hi", 1.0)):
        clip_rad_s = getattr(runtime, attribute, None)
        if clip_rad_s is None:
            raise ValueError(f"runtime has no {attribute}; cannot set the official wheel clip")
        clip_rad_s = np.array(clip_rad_s, dtype=np.float64)
        clip_rad_s[WHEEL_SLICE] = sign * OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
        setattr(runtime, attribute, clip_rad_s)
        # Only the (4,) wheel clips: leg targets may be unbounded (inf), which JSON rejects.
        applied[f"wheel_{attribute}"] = clip_rad_s[WHEEL_SLICE].tolist()
    return applied

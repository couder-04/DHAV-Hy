"""Score wheel-lock and leg-kinematics speed and slip forecasts."""

import numpy as np
from deep.s0.physics import WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s2.baselines import (
    CALF_COLUMNS,
    CALF_LENGTH_M,
    CALF_REST_ANGLES_RAD,
    THIGH_COLUMNS,
    THIGH_LENGTH_M,
    THIGH_REST_ANGLES_RAD,
)
from deep.s2.features import hold_last
from deep.s2.targets import WHEEL_NAMES

from baseline_scoring import evaluate_guesses
from priors import Prior
from reference_data import Episode, Source, arguments, fit_screen_scalers
from reference_output import write_csv, write_summary

HEADS = ["vx", "vx_com", *(f"slip_{wheel}" for wheel in WHEEL_NAMES)]
WHEEL_LOCK_M_S = 0.3


def locked_wheel_speed(rim_m_s: np.ndarray) -> np.ndarray:
    """Mean rim speed in the largest mutually consistent wheel group.

    A group is a contiguous stretch in sorted rim speed with range at most
    0.3 m/s. Ties favor the group center nearest the four-wheel median.
    Use the four-wheel median when no two wheels lock.
    """
    ordered = np.sort(rim_m_s, axis=1)
    median_m_s = np.median(ordered, axis=1)
    estimate_m_s = median_m_s.copy()
    for width in range(2, 5):
        lock = ordered[:, width - 1 :] - ordered[:, : 5 - width] <= WHEEL_LOCK_M_S
        groups = np.lib.stride_tricks.sliding_window_view(ordered, width, axis=1)
        centers_m_s = groups.mean(2)
        distance_m_s = np.where(lock, np.abs(centers_m_s - median_m_s[:, None]), np.inf)
        locked = lock.any(1)
        picks = distance_m_s.argmin(1)
        estimate_m_s[locked] = centers_m_s[np.flatnonzero(locked), picks[locked]]
    return estimate_m_s


def leg_speed(frames: np.ndarray, speeds_rad_s: np.ndarray, rim_m_s: np.ndarray) -> np.ndarray:
    """Return the maximum longitudinal speed from the four leg Jacobians."""
    positions_rad = frames[:, FRAME_SLICES["joint_positions"]]
    thigh_rad = positions_rad[:, THIGH_COLUMNS] + THIGH_REST_ANGLES_RAD
    calf_rad = positions_rad[:, CALF_COLUMNS] + CALF_REST_ANGLES_RAD
    thigh_speed_rad_s = speeds_rad_s[:, THIGH_COLUMNS]
    calf_speed_rad_s = speeds_rad_s[:, CALF_COLUMNS]
    leg_m_s = (
        rim_m_s
        + THIGH_LENGTH_M * np.cos(thigh_rad) * thigh_speed_rad_s
        + CALF_LENGTH_M * np.cos(thigh_rad + calf_rad) * (thigh_speed_rad_s + calf_speed_rad_s)
    )
    return leg_m_s.max(1)


def predict(episode: Episode) -> dict[str, np.ndarray]:
    """Forecast both longitudinal heads and four slip heads from the seen frames."""
    frames = hold_last(episode.raw["seen"]).astype(np.float64)
    speeds_rad_s = frames[:, FRAME_SLICES["joint_speeds"]] / JOINT_SPEED_SCALE
    rim_m_s = WHEEL_RADIUS_M * speeds_rad_s[:, WHEEL_JOINTS]
    speeds = {
        "wheel_lock": locked_wheel_speed(rim_m_s),
        "leg_jacobian": leg_speed(frames, speeds_rad_s, rim_m_s),
    }
    return {
        method: np.column_stack((speed, speed, rim_m_s - speed[:, None]))
        for method, speed in speeds.items()
    }


def main() -> None:
    """Fit uncertainty on val_fit and score the two frame-based methods."""
    args = arguments(__doc__)
    source = Source(args)
    prior = Prior(HEADS, fit_screen_scalers(source, HEADS))
    counts = source.summary()
    rows = evaluate_guesses(source, prior, HEADS, predict)
    write_csv(args.out / "kinematic_baselines.csv", rows)
    write_summary(
        args.out,
        "kinematic_baselines",
        counts,
        wheel_lock_range_m_s=WHEEL_LOCK_M_S,
        wheel_radius_m=WHEEL_RADIUS_M,
        thigh_length_m=THIGH_LENGTH_M,
        calf_length_m=CALF_LENGTH_M,
        sigma_fit_set="val_fit",
        gain_definition="baseline NLL minus prior NLL",
    )


if __name__ == "__main__":
    main()

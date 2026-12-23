"""Table kinematic_baselines.csv: wheel-lock and leg-Jacobian speed and slip estimates.

Both methods use their longitudinal speed estimate for ``vx`` and ``vx_com``
and subtract it from each rim speed for the four slip heads.
"""

from pathlib import Path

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
from deep.standard_report.baseline_scoring import evaluate_guesses
from deep.standard_report.episode_source import Episode, EpisodeSource
from deep.standard_report.prior_model import Prior, fit_prior_scalers
from deep.standard_report.tables_io import write_csv, write_summary

KINEMATIC_HEADS = ["vx", "vx_com", *(f"slip_{wheel}" for wheel in WHEEL_NAMES)]
WHEEL_LOCK_RANGE_M_S = 0.3


def locked_wheel_speed(rim_speed_m_s: np.ndarray) -> np.ndarray:
    """Mean rim speed of the largest wheel group whose speeds span at most 0.3 m/s.

    Parameters
    ----------
    rim_speed_m_s : ndarray
        Float64 (tick_count, 4) wheel rim speeds in m/s.

    Returns
    -------
    ndarray
        Float64 (tick_count,) speed in m/s. Ties favor the group mean nearest
        the four-wheel median; the median is used when no two wheels lock.
    """
    ordered = np.sort(rim_speed_m_s, axis=1)
    median_m_s = np.median(ordered, axis=1)
    estimate_m_s = median_m_s.copy()
    # Wider groups overwrite narrower ones, so the largest locked group wins.
    for width in range(2, 5):
        is_locked_group = ordered[:, width - 1 :] - ordered[:, : 5 - width] <= WHEEL_LOCK_RANGE_M_S
        groups = np.lib.stride_tricks.sliding_window_view(ordered, width, axis=1)
        group_mean_m_s = groups.mean(2)
        distance_m_s = np.where(
            is_locked_group, np.abs(group_mean_m_s - median_m_s[:, None]), np.inf
        )
        has_lock = is_locked_group.any(1)
        picks = distance_m_s.argmin(1)
        estimate_m_s[has_lock] = group_mean_m_s[np.flatnonzero(has_lock), picks[has_lock]]
    return estimate_m_s


def leg_speed(
    frames: np.ndarray, joint_speed_rad_s: np.ndarray, rim_speed_m_s: np.ndarray
) -> np.ndarray:
    """Return float64 (tick_count,) maximum longitudinal speed in m/s over the four legs.

    Each leg's speed comes from its Jacobian.
    """
    joint_position_rad = frames[:, FRAME_SLICES["joint_positions"]]
    thigh_rad = joint_position_rad[:, THIGH_COLUMNS] + THIGH_REST_ANGLES_RAD
    calf_rad = joint_position_rad[:, CALF_COLUMNS] + CALF_REST_ANGLES_RAD
    thigh_speed_rad_s = joint_speed_rad_s[:, THIGH_COLUMNS]
    calf_speed_rad_s = joint_speed_rad_s[:, CALF_COLUMNS]
    leg_speed_m_s = (
        rim_speed_m_s
        + THIGH_LENGTH_M * np.cos(thigh_rad) * thigh_speed_rad_s
        + CALF_LENGTH_M * np.cos(thigh_rad + calf_rad) * (thigh_speed_rad_s + calf_speed_rad_s)
    )
    return leg_speed_m_s.max(1)


def predict_kinematic(episode: Episode) -> dict[str, np.ndarray]:
    """Return ``{method: float64 (tick_count, 6)}`` guesses for KINEMATIC_HEADS from seen frames."""
    frames = hold_last(episode.raw["seen"]).astype(np.float64)
    joint_speed_rad_s = frames[:, FRAME_SLICES["joint_speeds"]] / JOINT_SPEED_SCALE
    rim_speed_m_s = WHEEL_RADIUS_M * joint_speed_rad_s[:, WHEEL_JOINTS]
    speed_by_method = {
        "wheel_lock": locked_wheel_speed(rim_speed_m_s),
        "leg_jacobian": leg_speed(frames, joint_speed_rad_s, rim_speed_m_s),
    }
    return {
        method: np.column_stack((speed_m_s, speed_m_s, rim_speed_m_s - speed_m_s[:, None]))
        for method, speed_m_s in speed_by_method.items()
    }


def write_kinematic(source: EpisodeSource, out_dir: Path) -> None:
    """Write kinematic_baselines.csv and its summary (one pass over train, val_fit, score sets)."""
    prior = Prior(KINEMATIC_HEADS, fit_prior_scalers(source, KINEMATIC_HEADS))
    counts = source.summary()
    rows = evaluate_guesses(source, prior, KINEMATIC_HEADS, predict_kinematic)
    write_csv(out_dir / "kinematic_baselines.csv", rows)
    write_summary(
        out_dir,
        "kinematic_baselines",
        counts,
        wheel_lock_range_m_s=WHEEL_LOCK_RANGE_M_S,
        wheel_radius_m=WHEEL_RADIUS_M,
        thigh_length_m=THIGH_LENGTH_M,
        calf_length_m=CALF_LENGTH_M,
        sigma_fit_set="val_fit",
        gain_definition="baseline NLL minus prior NLL",
    )

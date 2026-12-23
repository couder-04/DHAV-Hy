"""Table hand_stores.csv: the causal grip bound and the standstill knee-torque payload store.

The grip bound uses the recorded per-driver ``kd_wheel`` and ``scale_wheel``,
the 0.086 m wheel radius and the nominal robot mass; wheel torque is the
unclipped PD request. The payload store keeps the last completed 1.5 s
standstill mean knee torque, mapped to kg by a line fitted on train.
"""

from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from deep.s0.physics import GRAVITY_M_S2, ROBOT_MASS_KG, WHEEL_COUNT, WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s1.physics_channels import PhysicsCalibration, physics_channels
from deep.s2.features import hold_last
from deep.standard_report.baseline_scoring import evaluate_guesses
from deep.standard_report.episode_source import Episode, EpisodeSource
from deep.standard_report.prior_model import Prior, fit_prior_scalers
from deep.standard_report.tables_io import write_csv, write_summary

HAND_STORE_HEADS = ["grip", "payload"]
STANDSTILL_S = 1.5
STILL_WHEEL_SPEED_M_S = 0.3
STILL_LINEAR_COMMAND_M_S = 0.05
STILL_YAW_COMMAND_RAD_S = 0.05
MIN_SLOPE_NM_KG = 1e-12


def rolling_knee_torque(
    time_s: np.ndarray, is_still: np.ndarray, torque_nm: np.ndarray
) -> np.ndarray:
    """Average knee torque over completed contiguous standstill windows.

    Parameters
    ----------
    time_s : ndarray
        Float64 (tick_count,) sorted tick times in seconds.
    is_still : ndarray
        Bool (tick_count,) ticks meeting the standstill conditions.
    torque_nm : ndarray
        Float64 (tick_count,) mean signed knee torque in N m.

    Returns
    -------
    ndarray
        Float64 (tick_count,) window mean torque in N m, NaN until a
        contiguous standstill run spans STANDSTILL_S.
    """
    ticks = np.arange(len(time_s))
    run_start = np.maximum.accumulate(np.where(is_still, 0, ticks + 1))
    window_start = np.searchsorted(time_s, time_s - STANDSTILL_S, side="right") - 1
    has_window = (window_start >= run_start) & is_still
    torque_cumsum_nm = np.r_[0, np.cumsum(torque_nm)]
    average_nm = np.full(len(time_s), np.nan)
    starts, ends = window_start[has_window], ticks[has_window] + 1
    average_nm[has_window] = (torque_cumsum_nm[ends] - torque_cumsum_nm[starts]) / (ends - starts)
    return average_nm


def frame_signals(episode: Episode) -> tuple[np.ndarray, np.ndarray]:
    """Return float64 (tick_count,) grip lower bound and standstill-window knee torque in N m."""
    all_calibrations = episode.raw["phys"]
    driver_index = episode.raw["driver_idx"]
    calibration = PhysicsCalibration.from_dict(
        all_calibrations[driver_index] if driver_index < len(all_calibrations) else {}
    )
    frames = hold_last(episode.raw["seen"]).astype(np.float64)
    wheel_speed_rad_s = frames[:, FRAME_SLICES["joint_speeds"]][:, WHEEL_JOINTS] / JOINT_SPEED_SCALE
    previous_action = frames[:, FRAME_SLICES["last_action"]][:, WHEEL_JOINTS]
    target_speed_rad_s = calibration.wheel_action_scale * previous_action
    wheel_torque_nm = calibration.wheel_kd * (target_speed_rad_s - wheel_speed_rad_s)
    normal_load_n = ROBOT_MASS_KG * GRAVITY_M_S2 / WHEEL_COUNT
    grip_bound = np.maximum.accumulate(
        np.max(np.abs(wheel_torque_nm), axis=1) / (WHEEL_RADIUS_M * normal_load_n)
    )

    command = frames[:, FRAME_SLICES["command"]]
    is_still = (
        (np.abs(command[:, :2]).max(1) < STILL_LINEAR_COMMAND_M_S)
        & (np.abs(command[:, 2]) < STILL_YAW_COMMAND_RAD_S)
        & (np.abs(wheel_speed_rad_s * WHEEL_RADIUS_M).max(1) < STILL_WHEEL_SPEED_M_S)
        & np.isfinite(episode.raw["seen"]).all(1)
    )
    knee_torque_nm = physics_channels(frames, calibration)[:, :4].mean(1)
    return grip_bound, rolling_knee_torque(episode.time_s, is_still, knee_torque_nm)


@dataclass
class LoadFit:
    """Least-squares line ``torque = empty_torque_nm + slope_nm_kg * payload_kg`` on train."""

    window_count: int
    empty_torque_nm: float | None
    slope_nm_kg: float | None


def fit_payload(source: EpisodeSource) -> LoadFit:
    """Fit the load line on completed standstill windows of supervised train ticks."""
    sums = np.zeros(5)
    for episode in source.episodes(("train",)):
        _, torque_nm = frame_signals(episode)
        truth_kg = episode.get_labels(["payload"])[:, 0].astype(np.float64)
        is_kept = episode.is_supervised & np.isfinite(torque_nm) & np.isfinite(truth_kg)
        torque_nm, payload_kg = torque_nm[is_kept], truth_kg[is_kept]
        sums += [
            len(payload_kg),
            payload_kg.sum(),
            torque_nm.sum(),
            payload_kg @ payload_kg,
            payload_kg @ torque_nm,
        ]
    count, mass_sum, torque_sum, mass_square_sum, cross_sum = sums
    if count == 0 or mass_square_sum <= mass_sum**2 / count:
        return LoadFit(int(count), None, None)
    slope_nm_kg = (cross_sum - mass_sum * torque_sum / count) / (
        mass_square_sum - mass_sum**2 / count
    )
    if abs(slope_nm_kg) < MIN_SLOPE_NM_KG:
        return LoadFit(int(count), None, None)
    empty_torque_nm = (torque_sum - slope_nm_kg * mass_sum) / count
    return LoadFit(int(count), float(empty_torque_nm), float(slope_nm_kg))


def predict_hand_stores(episode: Episode, load: LoadFit) -> dict[str, np.ndarray]:
    """Return ``{"causal_store": float64 (tick_count, 2)}`` grip bound and held payload in kg."""
    grip_bound, torque_nm = frame_signals(episode)
    last_valid_tick = np.maximum.accumulate(
        np.where(np.isfinite(torque_nm), episode.tick_indices, -1)
    )
    payload_kg = np.full(len(torque_nm), np.nan)
    if load.empty_torque_nm is not None and load.slope_nm_kg is not None:
        has_estimate = last_valid_tick >= 0
        payload_kg[has_estimate] = (
            torque_nm[last_valid_tick[has_estimate]] - load.empty_torque_nm
        ) / load.slope_nm_kg
    return {"causal_store": np.column_stack((grip_bound, payload_kg))}


def write_hand_stores(source: EpisodeSource, out_dir: Path) -> None:
    """Write hand_stores.csv and its summary (train streamed twice, then fit and score sets)."""
    prior = Prior(HAND_STORE_HEADS, fit_prior_scalers(source, HAND_STORE_HEADS))
    counts = source.summary()
    load = fit_payload(source)
    rows = evaluate_guesses(
        source, prior, HAND_STORE_HEADS, partial(predict_hand_stores, load=load)
    )
    write_csv(out_dir / "hand_stores.csv", rows)
    write_summary(
        out_dir,
        "hand_stores",
        counts,
        load_fit=asdict(load),
        payload_fit_available=load.slope_nm_kg is not None,
        standstill_s=STANDSTILL_S,
        wheel_threshold_m_s=STILL_WHEEL_SPEED_M_S,
        nominal_mass_kg=ROBOT_MASS_KG,
        linear_command_threshold_m_s=STILL_LINEAR_COMMAND_M_S,
        yaw_command_threshold_rad_s=STILL_YAW_COMMAND_RAD_S,
        sigma_fit_set="val_fit",
        gain_definition="baseline NLL minus matched prior NLL",
    )

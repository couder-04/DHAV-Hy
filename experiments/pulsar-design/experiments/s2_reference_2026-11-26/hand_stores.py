"""Score causal grip bounds and standstill knee-torque payload estimates."""

from dataclasses import dataclass
from functools import partial

import numpy as np
from deep.s0.physics import GRAVITY_M_S2, ROBOT_MASS_KG, WHEEL_COUNT, WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s1.physics_channels import PhysicsCalibration, physics_channels
from deep.s2.features import hold_last

from baseline_scoring import evaluate_guesses
from priors import Prior
from reference_data import Episode, Source, arguments, fit_screen_scalers
from reference_output import write_csv, write_summary

HEADS = ["grip", "payload"]
STANDSTILL_S = 1.5
STILL_WHEEL_SPEED_M_S = 0.3
STILL_LINEAR_COMMAND_M_S = 0.05
STILL_YAW_COMMAND_RAD_S = 0.05


def rolling_knee_torque(
    time_s: np.ndarray, is_still: np.ndarray, torque_nm: np.ndarray
) -> np.ndarray:
    """Average knee torque over completed contiguous standstill windows.

    Parameters
    ----------
    time_s : ndarray
        Sorted tick timestamps in seconds.
    is_still : ndarray
        Boolean mask of ticks satisfying the standstill conditions.
    torque_nm : ndarray
        Mean signed knee torque in N m, one value per tick.

    Returns
    -------
    ndarray
        Float64 mean torque in N m per tick, with NaN until a contiguous
        standstill run spans the required duration.
    """
    ticks = np.arange(len(time_s))
    run_start = np.maximum.accumulate(np.where(is_still, 0, ticks + 1))
    window_start = np.searchsorted(time_s, time_s - STANDSTILL_S, side="right") - 1
    has_window = (window_start >= run_start) & is_still
    sum_nm = np.r_[0, np.cumsum(torque_nm)]
    average_nm = np.full(len(time_s), np.nan)
    starts, ends = window_start[has_window], ticks[has_window] + 1
    average_nm[has_window] = (sum_nm[ends] - sum_nm[starts]) / (ends - starts)
    return average_nm


def frame_signals(episode: Episode) -> tuple[np.ndarray, np.ndarray]:
    """Return the episode grip lower bound and qualified mean knee torque in N m."""
    all_calibrations = episode.raw["phys"]
    driver_index = episode.raw["driver_idx"]
    calibration = PhysicsCalibration.from_dict(
        all_calibrations[driver_index] if driver_index < len(all_calibrations) else {}
    )
    frames = hold_last(episode.raw["seen"]).astype(np.float64)
    omega_rad_s = frames[:, FRAME_SLICES["joint_speeds"]][:, WHEEL_JOINTS] / JOINT_SPEED_SCALE
    previous_action = frames[:, FRAME_SLICES["last_action"]][:, WHEEL_JOINTS]
    target_rad_s = calibration.wheel_action_scale * previous_action
    wheel_torque_nm = calibration.wheel_kd * (target_rad_s - omega_rad_s)
    normal_load_n = ROBOT_MASS_KG * GRAVITY_M_S2 / WHEEL_COUNT
    grip_bound = np.maximum.accumulate(
        np.max(np.abs(wheel_torque_nm), axis=1) / (WHEEL_RADIUS_M * normal_load_n)
    )
    command = frames[:, FRAME_SLICES["command"]]
    is_still = (
        (np.abs(command[:, :2]).max(1) < STILL_LINEAR_COMMAND_M_S)
        & (np.abs(command[:, 2]) < STILL_YAW_COMMAND_RAD_S)
        & (np.abs(omega_rad_s * WHEEL_RADIUS_M).max(1) < STILL_WHEEL_SPEED_M_S)
        & np.isfinite(episode.raw["seen"]).all(1)
    )
    torque_nm = physics_channels(frames, calibration)[:, :4].mean(1)
    return grip_bound, rolling_knee_torque(episode.time_s, is_still, torque_nm)


@dataclass
class LoadFit:
    """Least-squares fit of knee torque against signed payload in kg."""

    window_count: int
    empty_torque_nm: float | None
    slope_nm_kg: float | None


def fit_payload(source: Source) -> LoadFit:
    """Fit torque = empty torque + slope times payload on completed train windows."""
    sums = np.zeros(5)
    for episode in source.episodes(("train",)):
        _, torque_nm = frame_signals(episode)
        truth_kg = episode.get_labels(["payload"])[:, 0].astype(np.float64)
        keep = episode.mask & np.isfinite(torque_nm) & np.isfinite(truth_kg)
        torque_nm, payload_kg = torque_nm[keep], truth_kg[keep]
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
    if abs(slope_nm_kg) < 1e-12:
        return LoadFit(int(count), None, None)
    return LoadFit(
        int(count), float((torque_sum - slope_nm_kg * mass_sum) / count), float(slope_nm_kg)
    )


def predict(episode: Episode, load: LoadFit) -> dict[str, np.ndarray]:
    """Hold the most recent qualified standstill payload estimate causally."""
    grip_bound, torque_nm = frame_signals(episode)
    valid_ticks = np.maximum.accumulate(np.where(np.isfinite(torque_nm), episode.ticks, -1))
    payload_kg = np.full(len(torque_nm), np.nan)
    if load.empty_torque_nm is not None and load.slope_nm_kg is not None:
        has_estimate = valid_ticks >= 0
        payload_kg[has_estimate] = (
            torque_nm[valid_ticks[has_estimate]] - load.empty_torque_nm
        ) / load.slope_nm_kg
    return {"causal_store": np.column_stack((grip_bound, payload_kg))}


def main() -> None:
    """Fit the load store, calibrate RMS on val_fit and write scored gains."""
    args = arguments(__doc__)
    source = Source(args)
    prior = Prior(HEADS, fit_screen_scalers(source, HEADS))
    counts = source.summary()
    load = fit_payload(source)
    rows = evaluate_guesses(source, prior, HEADS, partial(predict, load=load))
    write_csv(args.out / "hand_stores.csv", rows)
    write_summary(
        args.out,
        "hand_stores",
        counts,
        load_fit=vars(load),
        payload_fit_available=load.slope_nm_kg is not None,
        standstill_s=STANDSTILL_S,
        wheel_threshold_m_s=STILL_WHEEL_SPEED_M_S,
        nominal_mass_kg=ROBOT_MASS_KG,
        linear_command_threshold_m_s=STILL_LINEAR_COMMAND_M_S,
        yaw_command_threshold_rad_s=STILL_YAW_COMMAND_RAD_S,
        sigma_fit_set="val_fit",
        gain_definition="baseline NLL minus matched prior NLL",
    )


if __name__ == "__main__":
    main()

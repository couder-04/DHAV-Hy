"""Score frame-only speed and payload baselines on unseen episodes.

The CLI reads collected datasets and emits the original baseline report JSON.
Usage is python -m deep.s2.baselines --data <dir>[,<dir>...] [--out FILE] [--final].
"""

import argparse
import json
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import episodes, split
from deep.data.episodes import Data
from deep.s1.physics_channels import PhysicsCalibration, physics_channels
from deep.s2 import targets

WHEEL_RADIUS_M, THIGH_LENGTH_M, CALF_LENGTH_M = 0.086, 0.25, 0.221
THIGH_REST_ANGLES_RAD = np.array([0.65, 0.65, 0.87, 0.87])
CALF_REST_ANGLES_RAD = np.array([-1.44, -1.44, -1.37528, -1.37528])
THIGH_COLUMNS, CALF_COLUMNS, WHEEL_COLUMNS = [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
SMOOTHING_ALPHA = 0.04


def exponential_average(values: np.ndarray, alpha: float = SMOOTHING_ALPHA) -> np.ndarray:
    """Smooth a floating (tick_count,) series and preserve its dtype."""
    averages, average = np.empty_like(values), values[0]
    for index, value in enumerate(values):
        average = average + alpha * (value - average)
        averages[index] = average
    return averages


def estimate_leg_speed(frames: np.ndarray) -> np.ndarray:
    """Estimate the smoothed maximum leg speed in m/s.

    Frames are floating (tick_count, 60) observations from one episode.
    The floating result has shape (tick_count,).
    """
    positions_rad, speeds_rad_s = frames[:, 9:25], frames[:, 25:41] / 0.05
    thigh_rad, calf_rad = (
        positions_rad[:, THIGH_COLUMNS] + THIGH_REST_ANGLES_RAD,
        positions_rad[:, CALF_COLUMNS] + CALF_REST_ANGLES_RAD,
    )
    leg_speeds_m_s = (
        WHEEL_RADIUS_M * speeds_rad_s[:, WHEEL_COLUMNS]
        + THIGH_LENGTH_M * np.cos(thigh_rad) * speeds_rad_s[:, THIGH_COLUMNS]
        + CALF_LENGTH_M
        * np.cos(thigh_rad + calf_rad)
        * (speeds_rad_s[:, THIGH_COLUMNS] + speeds_rad_s[:, CALF_COLUMNS])
    )
    return exponential_average(leg_speeds_m_s.max(1))


def estimate_knee_load(frames: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
    """Estimate mean absolute knee torque in N m during standing steps.

    Frames are floating (tick_count, 60) observations. The float64 result
    has shape (tick_count,) and is NaN until the first standing step.
    """
    mean_torque_nm = np.abs(
        physics_channels(frames, PhysicsCalibration.from_dict(calibration))[:, :4]
    ).mean(1)
    is_still = (np.abs(frames[:, 0:3]).max(1) < 0.05) & (
        np.abs(frames[:, 25:41] / 0.05).max(1) < 0.5
    )
    loads_nm, average_nm = np.full(len(frames), np.nan), np.nan
    for tick_index in range(len(frames)):
        if is_still[tick_index]:
            average_nm = (
                mean_torque_nm[tick_index]
                if np.isnan(average_nm)
                else average_nm + SMOOTHING_ALPHA * (mean_torque_nm[tick_index] - average_nm)
            )
        loads_nm[tick_index] = average_nm
    return loads_nm


def _episode_samples(
    data: Data, episode_ids: Collection[int], stride: int = 4
) -> Iterator[tuple[int, int, int, np.ndarray]]:
    """Yield episode bounds and every stride-th tick before the first fall."""
    for start, stop in episodes.episode_slices(data.epi):
        episode_id = int(data.epi[start])
        if episode_id not in episode_ids:
            continue
        kept_ticks = np.arange(0, stop - start, stride)
        fall_ticks = np.flatnonzero(episodes.bad_tick_mask(data.truth[start:stop]))
        if len(fall_ticks):
            kept_ticks = kept_ticks[kept_ticks < fall_ticks[0]]
        yield episode_id, start, stop, kept_ticks


def baseline_r2(truths: np.ndarray, predictions: np.ndarray) -> float | None:
    """Score finite floating vectors of shape (sample_count,) in target units."""
    has_pair = np.isfinite(truths) & np.isfinite(predictions)
    if has_pair.sum() < 3:
        return None
    truths, predictions = truths[has_pair], predictions[has_pair]
    return float(
        1 - np.sum((truths - predictions) ** 2) / max(np.sum((truths - truths.mean()) ** 2), 1e-12)
    )


def _collect(data: Data, episode_ids: Collection[int]) -> dict[str, np.ndarray]:
    rows: dict[str, list[np.ndarray]] = {
        "speed": [],
        "load": [],
        "vx": [],
        "vx_com": [],
        "payload": [],
    }
    for episode_id, start, stop, ticks in _episode_samples(data, episode_ids):
        frames = data.seen[start:stop].astype(np.float64)
        calibration = data.phys.get(episodes.driver_of(data, episode_id), {})
        rows["speed"].append(estimate_leg_speed(frames)[ticks])
        rows["load"].append(estimate_knee_load(frames, calibration)[ticks])
        for name in ("vx", "vx_com", "payload"):
            rows[name].append(data.truth[start:stop][ticks, targets.RECORDED_COLUMN_BY_NAME[name]])
    return {name: np.concatenate(values) for name, values in rows.items()}


def _speed_scores(
    train: dict[str, np.ndarray], evaluation: dict[str, np.ndarray], target: str
) -> dict[str, Any]:
    has_pair = np.isfinite(train["speed"]) & np.isfinite(train[target])
    if has_pair.sum() < 10:
        return {"r2": None, "samples": 0, "note": "no labels (older data)"}
    slope, offset_m_s = np.polyfit(train["speed"][has_pair], train[target][has_pair], 1)
    return {
        "r2_raw": baseline_r2(evaluation[target], evaluation["speed"]),
        "r2": baseline_r2(evaluation[target], slope * evaluation["speed"] + offset_m_s),
        "bias_raw_m_s": float(np.nanmean(evaluation["speed"] - evaluation[target])),
        "k": float(slope),
        "c_m_s": float(offset_m_s),
        "samples": int(np.isfinite(evaluation[target]).sum()),
    }


def _payload_scores(
    train: dict[str, np.ndarray], evaluation: dict[str, np.ndarray]
) -> dict[str, Any] | None:
    has_pair = np.isfinite(train["load"]) & np.isfinite(train["payload"])
    if has_pair.sum() <= 10:
        return None
    slope_kg_per_nm, offset_kg = np.polyfit(train["load"][has_pair], train["payload"][has_pair], 1)
    predictions_kg = slope_kg_per_nm * evaluation["load"] + offset_kg
    return {
        "r2": baseline_r2(evaluation["payload"], predictions_kg),
        "kg_per_Nm": float(slope_kg_per_nm),
        "offset_kg": float(offset_kg),
        "covered": float(np.isfinite(evaluation["load"]).mean()),
        "samples": int(
            (np.isfinite(evaluation["load"]) & np.isfinite(evaluation["payload"])).sum()
        ),
    }


def score_baselines(data: Data, seed: int = 0, *, is_final: bool = False) -> dict[str, Any]:
    """Fit on train episodes and score on the requested held-out split."""
    episode_splits = split.split_episode_ids(data.epi, seed=seed)
    scored_split = "test" if is_final else "val"
    train = _collect(data, episode_splits["train"])
    evaluation = _collect(data, episode_splits[scored_split])
    report: dict[str, Any] = {
        f"{name}_from_leg_speed": _speed_scores(train, evaluation, name)
        for name in ("vx", "vx_com")
    }
    payload = _payload_scores(train, evaluation)
    if payload is not None:
        report["payload_from_knee_load"] = payload
    report["split"] = {name: len(episodes) for name, episodes in episode_splits.items()}
    report["scored_split"] = scored_split
    return report


def main() -> None:
    """Run the baseline scoring CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--final", action="store_true", help="score the test split (frozen picks only)"
    )
    args = parser.parse_args()
    result = score_baselines(episodes.load(args.data.split(",")), is_final=args.final)
    print(json.dumps(result, indent=1))
    if args.out:
        with Path(args.out).open("w", encoding="utf-8") as output_file:
            json.dump(result, output_file, indent=1)


if __name__ == "__main__":
    main()

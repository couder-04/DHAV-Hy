"""World, episode and event slices for evaluation."""

import numpy as np

from deep.data import episodes
from deep.data.bundles import Bundle
from deep.data.episodes import Data


def slice_masks(data: Data, bundle: Bundle) -> dict[str, np.ndarray]:
    """Return boolean (sample_count,) masks for world conditions and events."""
    worlds_by_episode = {
        episode_id: episodes.world_of(data, episode_id) for episode_id in np.unique(bundle.epi)
    }

    def world_field(field: str) -> np.ndarray:
        return np.array(
            [worlds_by_episode[episode_id].get(field, np.nan) for episode_id in bundle.epi]
        )

    sensor_errors, soft_soil, slope_deg, surface_friction = (
        world_field("errors_on"),
        world_field("soil_on"),
        np.abs(world_field("slope_deg")),
        world_field("surf_mu"),
    )
    speed_m_s = (
        np.abs(bundle.Y[:, bundle.guesses.index("vx")])
        if "vx" in bundle.guesses
        else np.full(len(bundle.epi), np.nan)
    )
    # Events: full-rate tags by name (labels.EVENT_NAMES); old bundles had slip and saturation in
    # columns 0 and 1.
    event_names = list(getattr(bundle, "event_names", None) or ["slip_seen", "sat_seen"])

    def event_column(event_name: str) -> np.ndarray:
        return (
            bundle.events[:, event_names.index(event_name)]
            if event_name in event_names
            else np.full(len(bundle.epi), np.nan)
        )

    has_slipped = np.zeros(len(bundle.epi), bool)
    has_saturated = np.zeros(len(bundle.epi), bool)
    for episode_id in np.unique(bundle.epi):
        rows = np.flatnonzero(bundle.epi == episode_id)
        has_slipped[rows] = np.maximum.accumulate(event_column("slip_seen")[rows] > 0.5)
        has_saturated[rows] = np.maximum.accumulate(event_column("sat_seen")[rows] > 0.5)
    time_to_fall_s = event_column("t_to_fall")  # NaN = never falls; < 0 after the first bad step
    age_s = (
        event_column("t_since_start")
        if "t_since_start" in event_names
        else np.asarray(bundle.t, float)
    )
    is_near_fall = np.isfinite(time_to_fall_s) & (time_to_fall_s >= 0) & (time_to_fall_s <= 1.0)
    # "No fall within 1 s" only where that second was seen: a fall more than 1 s away, or no fall
    # and >= 1 s of the episode still to come (the last kept row bounds the end). Censored ends and
    # old bundles go in neither slice.
    remaining_s = np.zeros(len(bundle.epi))
    for episode_id in np.unique(bundle.epi):
        rows = bundle.epi == episode_id
        remaining_s[rows] = age_s[rows].max() - age_s[rows]
    is_far_from_fall = (np.isfinite(time_to_fall_s) & (time_to_fall_s > 1.0)) | (
        np.isnan(time_to_fall_s) & ("t_to_fall" in event_names) & (remaining_s >= 1.0)
    )
    return {
        "age_0_1": age_s < 1,
        "age_1_3": (age_s >= 1) & (age_s < 3),
        "age_3_6": (age_s >= 3) & (age_s < 6),
        "age_6_12": age_s >= 6,
        "fall_within_1s": is_near_fall,
        "fall_not_within_1s": is_far_from_fall,
        "all": np.ones(len(bundle.epi), bool),
        "errors_on": sensor_errors > 0.5,
        "errors_off": sensor_errors < 0.5,
        "hard_ground": soft_soil < 0.5,
        "soft_ground": soft_soil > 0.5,
        "slope_lt5": slope_deg < 5,
        "slope_5_15": (slope_deg >= 5) & (slope_deg < 15),
        "slope_ge15": slope_deg >= 15,
        "mu_lt0.2": surface_friction < 0.2,
        "mu_0.2_0.6": (surface_friction >= 0.2) & (surface_friction < 0.6),
        "mu_ge0.6": surface_friction >= 0.6,
        "speed_lt2": speed_m_s < 2,
        "speed_2_5": (speed_m_s >= 2) & (speed_m_s < 5),
        "speed_ge5": speed_m_s >= 5,
        "first_second": age_s < 1.0,
        "after_first_second": age_s >= 1.0,
        "slip_seen": has_slipped,
        "slip_not_seen": ~has_slipped,
        "saturation_seen": has_saturated,
        "saturation_not_seen": ~has_saturated,
    }

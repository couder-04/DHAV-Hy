"""The D77 forward-speed bands that tracking heads, floors and band shares are counted in."""

import torch
from torch import Tensor

# D77: bands 0-1, 1-3, 3-5, 5-8, 8-9, 9+ m/s. The top band has no upper edge in the design;
# samplers take it from a required config value (`CommandConfig.top_speed_m_s`).
SPEED_BAND_LOWER_EDGES_M_S = (0.0, 1.0, 3.0, 5.0, 8.0, 9.0)
SPEED_BAND_NAMES = ("0-1", "1-3", "3-5", "5-8", "8-9", "9+")
SPEED_BAND_COUNT = len(SPEED_BAND_LOWER_EDGES_M_S)


def speed_band_index(speed_m_s: Tensor) -> Tensor:
    """Return int64 band indices for float speeds of any shape (m/s; negatives use |speed|).

    A speed on an edge belongs to the band above it (1.0 m/s is in "1-3").
    """
    inner_edges = torch.tensor(
        SPEED_BAND_LOWER_EDGES_M_S[1:], dtype=speed_m_s.dtype, device=speed_m_s.device
    )
    return torch.bucketize(speed_m_s.abs(), inner_edges, right=True)


def band_bounds_m_s(band_index: int, top_speed_m_s: float) -> tuple[float, float]:
    """Return the (lower, upper) speed of one band (m/s), closing the top band at the top speed."""
    lower_m_s = SPEED_BAND_LOWER_EDGES_M_S[band_index]
    is_top_band = band_index == SPEED_BAND_COUNT - 1
    upper_m_s = top_speed_m_s if is_top_band else SPEED_BAND_LOWER_EDGES_M_S[band_index + 1]
    if upper_m_s <= lower_m_s:
        raise ValueError(f"top_speed_m_s {top_speed_m_s} must exceed the 9+ band edge")
    return lower_m_s, upper_m_s

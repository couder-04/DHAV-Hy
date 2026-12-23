"""Summarize distributions and dependence across ticks and episodes."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

LAGS = np.array([1, 2, 5, 10, 25, 50, 100, 250])


def round_report(values: object, significant_digits: int = 4) -> object:
    """Round for a compact JSON (significant digits); non-finite -> None."""
    if isinstance(values, dict):
        return {key: round_report(item, significant_digits) for key, item in values.items()}
    if isinstance(values, (list, tuple)):
        return [round_report(item, significant_digits) for item in values]
    if isinstance(values, (bool, np.bool_)):
        return bool(values)
    if isinstance(values, (float, np.floating)):
        values = float(values)
        return float(f"{values:.{significant_digits}g}") if np.isfinite(values) else None
    if isinstance(values, np.ndarray):
        return round_report(values.tolist(), significant_digits)
    return int(values) if isinstance(values, np.integer) else values


def entropy_ratio(
    values: ArrayLike,
    bin_count: int = 20,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> float | None:
    """Return normalized histogram entropy of finite values, or None for an empty sample."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    histogram_min = values.min() if lower_bound is None else lower_bound
    histogram_max = values.max() if upper_bound is None else upper_bound
    if histogram_max <= histogram_min:
        return 0.0
    histogram = np.histogram(
        np.clip(values, histogram_min, histogram_max),
        np.linspace(histogram_min, histogram_max, bin_count + 1),
    )[0]
    probabilities = histogram[histogram > 0] / histogram.sum()
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(bin_count))


def distribution(values: ArrayLike, kind: str = "gauss", bin_count: int = 40) -> dict[str, Any]:
    """Summarize one label or channel, including its finite share and quantiles.

    Gaussian heads also include kurtosis, tail and mode shares, and a histogram
    over the 0.1–99.9 percentile range. Bernoulli heads include the positive rate.
    """
    values = np.asarray(values, np.float64)
    is_finite = np.isfinite(values)
    report: dict[str, Any] = dict(
        kind=kind,
        n=int(len(values)),
        nan_share=float(1 - is_finite.mean()) if len(values) else None,
    )
    finite_values = values[is_finite]
    if not len(finite_values):
        return report
    quantiles = np.quantile(
        finite_values, [0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1]
    )
    standard_deviation = finite_values.std()
    report.update(
        n_finite=int(len(finite_values)),
        mean=finite_values.mean(),
        sd=standard_deviation,
        q=quantiles.tolist(),
    )
    if kind == "bern":
        report["pos_rate"] = float((finite_values > 0.5).mean())
        return report
    median_absolute_deviation = np.median(np.abs(finite_values - quantiles[5])) + 1e-12
    report.update(
        kurtosis=((finite_values - finite_values.mean()) ** 4).mean()
        / (standard_deviation**4 + 1e-30)
        - 3,
        share_beyond_6mad=float(
            (np.abs(finite_values - quantiles[5]) > 6 * 1.4826 * median_absolute_deviation).mean()
        ),
        share_at_mode=float(
            np.max(np.unique(np.round(finite_values, 6), return_counts=True)[1])
            / len(finite_values)
        ),
        entropy_ratio=entropy_ratio(finite_values, bin_count, quantiles[1], quantiles[9]),
    )
    if quantiles[9] > quantiles[1]:
        report["hist40"] = np.histogram(
            np.clip(finite_values, quantiles[1], quantiles[9]),
            np.linspace(quantiles[1], quantiles[9], bin_count + 1),
        )[0].tolist()
        report["hist_range"] = [quantiles[1], quantiles[9]]
    return report


def icc(values: ArrayLike, episode_ids: ArrayLike) -> dict[str, float | int | None]:
    """Return the share of finite-row variance explained by episode membership.

    Also report counts of episodes with internal variation and distinct means.
    """
    values, episode_ids = np.asarray(values, np.float64), np.asarray(episode_ids)
    is_finite = np.isfinite(values)
    values, episode_ids = values[is_finite], episode_ids[is_finite]
    if len(values) < 2:
        return dict(icc=None, n=int(len(values)))
    _, episode_indices = np.unique(episode_ids, return_inverse=True)
    counts = np.bincount(episode_indices)
    episode_means = np.bincount(episode_indices, values) / counts
    variance = values.var()
    between = (counts * (episode_means - values.mean()) ** 2).sum() / counts.sum()
    within = np.bincount(episode_indices, (values - episode_means[episode_indices]) ** 2)
    return dict(
        icc=float(between / variance) if variance > 1e-30 else None,
        n=int(len(values)),
        episodes=int(len(counts)),
        episodes_varying=int((within > 1e-12).sum()),
        episodes_distinct_mean=int(len(np.unique(np.round(episode_means, 5)))),
    )


class ACF:
    """Accumulate within-episode autocorrelation after removing episode means."""

    def __init__(self, channel_count: int, lags: ArrayLike = LAGS) -> None:
        self.lags = np.asarray(lags)
        self._numerators = np.zeros((len(self.lags), channel_count))
        self._denominators = np.zeros(channel_count)

    def add(self, values: ArrayLike) -> None:
        """Add one episode's rows before its cut.

        Parameters
        ----------
        values : array_like of float64, shape (tick_count, channel_count)
            Observations in each channel's units. Nonfinite or out-of-range
            values contribute zero after centering.
        """
        values = np.asarray(values, np.float64)
        values = np.where(np.isfinite(values) & (np.abs(values) < 1e5), values, np.nan)
        if len(values) < 2:
            return
        with np.errstate(all="ignore"):
            means = np.nanmean(values, 0)
        centered_values = np.nan_to_num(values - means)
        self._denominators += (centered_values**2).sum(0)
        for lag_index, lag_ticks in enumerate(self.lags):
            if lag_ticks < len(values):
                self._numerators[lag_index] += (
                    centered_values[:-lag_ticks] * centered_values[lag_ticks:]
                ).sum(0)

    def result(self) -> tuple[NDArray[np.float64], list[float | None]]:
        """Return pooled correlations and the first lag below 1/e per channel.

        Returns
        -------
        correlations : ndarray of float64, shape (lag_count, channel_count)
            Unitless within-episode correlations.
        correlation_ticks : list of float or None
            Lag in ticks, None for a constant channel, or 999 when no lag crosses.
        """
        with np.errstate(all="ignore"):
            correlations = np.where(
                self._denominators > 0,
                self._numerators / np.where(self._denominators > 0, self._denominators, 1),
                np.nan,
            )
        correlation_ticks: list[float | None] = []
        for channel_index in range(len(self._denominators)):
            if self._denominators[channel_index] == 0:
                correlation_ticks.append(None)
                continue
            below = np.flatnonzero(correlations[:, channel_index] < np.exp(-1))
            correlation_ticks.append(float(self.lags[below[0]]) if len(below) else 999.0)
        return correlations, correlation_ticks

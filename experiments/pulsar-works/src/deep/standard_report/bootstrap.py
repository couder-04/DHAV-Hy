"""Episode resampling and ratio estimates for Step 4."""

import numpy as np

DRAWS = 1000


def weights(episode_count: int) -> np.ndarray:
    """Return (draw, episode) multiplicities for the shared paired draws."""
    generator = np.random.default_rng(812102)
    if not episode_count:
        return np.zeros((DRAWS, 0), np.float32)
    probabilities = np.full(episode_count, 1.0 / episode_count)
    return generator.multinomial(episode_count, probabilities, size=DRAWS).astype(np.float32)


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide where the denominator is positive, returning NaN elsewhere."""
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(
        numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0
    )


def interval(draws: np.ndarray) -> tuple[float, float]:
    """Return a percentile interval over defined draws, or two NaNs."""
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        return np.nan, np.nan
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return float(lower), float(upper)


def interval_columns(draws: np.ndarray, name: str) -> dict[str, float]:
    """Return labeled interval bounds for a CSV row."""
    low, high = interval(draws)
    return {f"{name}_lo95": low, f"{name}_hi95": high}

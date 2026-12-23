"""Measure how sampled worlds and commands cover their ranges."""

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deep.data.analysis.statistics import entropy_ratio
from deep.s0.commands import COMMAND_LOWER_BOUNDS, COMMAND_UPPER_BOUNDS
from deep.s0.parameters import WORLD_PARAMETERS, WorldParameter


def to_unit(parameter: WorldParameter, values: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Return the cumulative probability for a uniform or log-uniform draw."""
    lower_bound, upper_bound = parameter.lower_bound, parameter.upper_bound
    if parameter.distribution == "uniform":
        return (values - lower_bound) / (upper_bound - lower_bound)
    if parameter.distribution == "loguniform":
        log_lower, log_upper = np.log(lower_bound), np.log(upper_bound)
        return (np.log(values) - log_lower) / (log_upper - log_lower)
    return None


def coverage(
    world: ArrayLike, names: Iterable[str], min_n: int = 20, bins: int = 20
) -> dict[str, dict[str, Any]]:
    """Summarize how often each world parameter varies from nominal.

    For uniform and log-uniform draws, summarize the histogram of
    off-nominal values in cumulative-probability space. For discrete
    draws, report value counts.

    Parameters
    ----------
    world : array_like
        Numeric world table of shape (world_count, column_count) in
        persisted parameter units.
    names : Iterable[str]
        Parameter names in column order.
    min_n : int
        Minimum off-nominal sample count for a continuous histogram.
    bins : int
        Number of equally spaced bins in cumulative-probability space.

    Returns
    -------
    dict[str, dict[str, Any]]
        Per-parameter coverage statistics keyed by saved parameter name.
    """
    world_values = np.asarray(world, np.float64)
    column_indices = {name: index for index, name in enumerate(names)}
    coverage_by_parameter: dict[str, dict[str, Any]] = {}
    for parameter in WORLD_PARAMETERS:
        if parameter.name not in column_indices:
            coverage_by_parameter[parameter.name] = dict(missing=True)
            continue
        values = world_values[:, column_indices[parameter.name]]
        values = values[np.isfinite(values)]
        is_off_nominal = np.abs(values - parameter.nominal_value) > 1e-9
        parameter_coverage: dict[str, Any] = {
            "law": parameter.distribution,
            "n": int(values.size),
            "n_off": int(is_off_nominal.sum()),
            "share_off_nominal": float(is_off_nominal.mean()) if values.size > 0 else None,
        }
        unit_values = to_unit(parameter, values[is_off_nominal]) if is_off_nominal.any() else None
        if unit_values is not None and unit_values.size >= min_n:
            sorted_values = np.sort(np.clip(unit_values, 0, 1))
            histogram = np.histogram(sorted_values, np.linspace(0, 1, bins + 1))[0]
            sample_count = sorted_values.size
            uniform_quantiles = (np.arange(1, sample_count + 1) - 0.5) / sample_count
            parameter_coverage.update(
                hist=histogram.tolist(),
                empty_bins=int((histogram == 0).sum()),
                min_bin=int(histogram.min()),
                ks=float(np.max(np.abs(sorted_values - uniform_quantiles))),
                ks_crit=1.36 / np.sqrt(sample_count),
                entropy_ratio=entropy_ratio(sorted_values, bins, 0.0, 1.0),
            )
        elif parameter.distribution in ("int", "poisson", "bernoulli"):
            unique_values, counts = np.unique(values, return_counts=True)
            parameter_coverage.update(values=unique_values.tolist(), counts=counts.tolist())
        else:
            parameter_coverage["insufficient"] = True
        coverage_by_parameter[parameter.name] = parameter_coverage
    return coverage_by_parameter


def command_entropy(
    commands: NDArray[np.float64],
    lower_bounds: NDArray[np.float64] = COMMAND_LOWER_BOUNDS,
    upper_bounds: NDArray[np.float64] = COMMAND_UPPER_BOUNDS,
    bin_count: int = 40,
) -> list[float | None]:
    """Entropy ratio of each command axis over its box (cmd: (N, 3) seen command rows)."""
    return [
        entropy_ratio(commands[:, axis], bin_count, lower_bounds[axis], upper_bounds[axis])
        for axis in range(3)
    ]

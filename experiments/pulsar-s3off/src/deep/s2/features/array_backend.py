"""Define the common array API used by the Stage 2 feature kernels."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import torch

# The shared kernels use tensor arithmetic and broadcasting. NumPy and
# Torch implement those operators with different type overloads.
type FeatureArray = Any
type ArrayInput = ArrayLike | torch.Tensor


class ArrayBackend(Protocol):
    """Define the array operations used by the shared feature kernels."""

    def as_float_array(self, values: ArrayInput) -> FeatureArray:
        """Convert inputs to the backend's floating dtype."""
        ...

    def constant_like(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        """Place constants in the reference dtype and device."""
        ...

    def clip(self, values: FeatureArray, lower: ArrayInput, upper: ArrayInput) -> FeatureArray:
        """Clip values between broadcastable bounds."""
        ...

    def where(
        self, condition: FeatureArray, when_true: ArrayInput, when_false: ArrayInput
    ) -> FeatureArray:
        """Select values according to a broadcastable mask."""
        ...

    def maximum(self, left: FeatureArray, right: ArrayInput) -> FeatureArray:
        """Compare arrays elementwise and keep the larger value."""
        ...

    def sort_channels(self, values: FeatureArray) -> FeatureArray:
        """Sort values along the last axis."""
        ...

    def max_channel(self, values: FeatureArray) -> FeatureArray:
        """Reduce the last axis to its maximum."""
        ...

    def concatenate(self, arrays: Sequence[FeatureArray], axis: int = -1) -> FeatureArray:
        """Join arrays along one existing axis."""
        ...

    def stack(self, arrays: Sequence[FeatureArray], axis: int) -> FeatureArray:
        """Join arrays along a new axis."""
        ...

    def cumulative_sum(self, values: FeatureArray, axis: int) -> FeatureArray:
        """Sum the prefix ending at each entry."""
        ...

    def cumulative_max(self, values: FeatureArray, axis: int) -> FeatureArray:
        """Find the maximum of the prefix ending at each entry."""
        ...

    def gather_last(self, values: FeatureArray, indices: FeatureArray) -> FeatureArray:
        """Gather per-element indices along the last axis."""
        ...

    def take_ticks(self, values: FeatureArray, indices: np.ndarray) -> FeatureArray:
        """Select the same tick indices across all episodes."""
        ...

    def float_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        """Make floating tick indices starting from zero."""
        ...

    def integer_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        """Make integer tick indices starting from zero."""
        ...

    def zeros_like_shape(self, shape: Sequence[int], reference: FeatureArray) -> FeatureArray:
        """Make zeros with the given shape."""
        ...

    def to_float(self, values: FeatureArray) -> FeatureArray:
        """Convert an array to the backend's floating dtype."""
        ...

    def false_like(self, values: FeatureArray) -> FeatureArray:
        """Make an all-false mask with the array's shape."""
        ...

    def to_integer(self, values: FeatureArray) -> FeatureArray:
        """Convert indices to int64."""
        ...

    def exponential_moving_sum(self, values: FeatureArray, decay: float) -> FeatureArray:
        """Apply the zero-start exponential filter along the tick axis."""
        ...

    def square_root(self, values: FeatureArray) -> FeatureArray:
        """Compute the elementwise square root."""
        ...

    def exponential(self, values: FeatureArray) -> FeatureArray:
        """Compute the elementwise exponential."""
        ...

    def natural_log(self, values: FeatureArray) -> FeatureArray:
        """Compute the elementwise natural logarithm."""
        ...

    def log_one_plus(self, values: FeatureArray) -> FeatureArray:
        """Compute the natural logarithm of one plus each value."""
        ...

    def absolute(self, values: FeatureArray) -> FeatureArray:
        """Return the elementwise absolute value."""
        ...

    def is_finite(self, values: FeatureArray) -> FeatureArray:
        """Mark finite entries with a Boolean mask."""
        ...

    def arctan2(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        """Return the four-quadrant angle in radians."""
        ...

    def hypotenuse(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        """Return the elementwise length of the two components."""
        ...

    def sine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise sine of angles in radians."""
        ...

    def cosine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise cosine of angles in radians."""
        ...


def shift_ticks(
    values: FeatureArray, delay_ticks: int, backend: ArrayBackend, *, axis: int = -1
) -> FeatureArray:
    """Delay a tick axis by the specified count and fill the prefix with 0."""
    if delay_ticks == 0:
        return values
    if values.shape[axis] <= delay_ticks:
        return backend.zeros_like_shape(values.shape, values)
    if axis == -1:
        prefix_shape = tuple(values.shape[:-1]) + (delay_ticks,)
        return backend.concatenate(
            [backend.zeros_like_shape(prefix_shape, values), values[..., :-delay_ticks]]
        )
    prefix_shape = tuple(values.shape[:-2]) + (delay_ticks,) + tuple(values.shape[-1:])
    return backend.concatenate(
        [backend.zeros_like_shape(prefix_shape, values), values[..., :-delay_ticks, :]], -2
    )

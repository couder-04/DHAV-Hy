"""Implement the feature array API for NumPy and Torch."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, override

import numpy as np
from scipy.signal import lfilter

from deep.s2.features.array_backend import ArrayBackend, ArrayInput, FeatureArray

if TYPE_CHECKING:
    import torch


class NumpyBackend(ArrayBackend):
    """Build feature arrays with NumPy float64 and boolean masks."""

    @override
    def as_float_array(self, values: ArrayInput) -> FeatureArray:
        return np.asarray(values, dtype=np.float64)

    @override
    def constant_like(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        return np.asarray(values, dtype=np.float64)

    @override
    def clip(self, values: FeatureArray, lower: ArrayInput, upper: ArrayInput) -> FeatureArray:
        return np.minimum(np.maximum(values, lower), upper)

    @override
    def where(
        self, condition: FeatureArray, when_true: ArrayInput, when_false: ArrayInput
    ) -> FeatureArray:
        return np.where(condition, when_true, when_false)

    @override
    def maximum(self, left: FeatureArray, right: ArrayInput) -> FeatureArray:
        return np.maximum(left, right)

    @override
    def sort_channels(self, values: FeatureArray) -> FeatureArray:
        return np.sort(values, axis=-1)

    @override
    def max_channel(self, values: FeatureArray) -> FeatureArray:
        return values.max(-1)

    @override
    def concatenate(self, arrays: Sequence[FeatureArray], axis: int = -1) -> FeatureArray:
        return np.concatenate(arrays, axis)

    @override
    def stack(self, arrays: Sequence[FeatureArray], axis: int) -> FeatureArray:
        return np.stack(arrays, axis)

    @override
    def cumulative_sum(self, values: FeatureArray, axis: int) -> FeatureArray:
        return np.cumsum(values, axis=axis)

    @override
    def cumulative_max(self, values: FeatureArray, axis: int) -> FeatureArray:
        return np.maximum.accumulate(values, axis=axis)

    @override
    def gather_last(self, values: FeatureArray, indices: FeatureArray) -> FeatureArray:
        return np.take_along_axis(values, indices, axis=-1)

    @override
    def take_ticks(self, values: FeatureArray, indices: np.ndarray) -> FeatureArray:
        return np.take(values, indices, axis=-2)

    @override
    def float_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return np.arange(length, dtype=np.float64)

    @override
    def integer_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return np.arange(length)

    @override
    def zeros_like_shape(self, shape: Sequence[int], reference: FeatureArray) -> FeatureArray:
        return np.zeros(shape)

    @override
    def to_float(self, values: FeatureArray) -> FeatureArray:
        return values.astype(np.float64)

    @override
    def false_like(self, values: FeatureArray) -> FeatureArray:
        return np.zeros(values.shape, bool)

    @override
    def to_integer(self, values: FeatureArray) -> FeatureArray:
        return values.astype(np.int64)

    @override
    def exponential_moving_sum(self, values: FeatureArray, decay: float) -> FeatureArray:
        return lfilter([1 - decay], [1, -decay], values, axis=-2)

    @override
    def square_root(self, values: FeatureArray) -> FeatureArray:
        return np.sqrt(values)

    @override
    def exponential(self, values: FeatureArray) -> FeatureArray:
        return np.exp(values)

    @override
    def natural_log(self, values: FeatureArray) -> FeatureArray:
        return np.log(values)

    @override
    def log_one_plus(self, values: FeatureArray) -> FeatureArray:
        return np.log1p(values)

    @override
    def absolute(self, values: FeatureArray) -> FeatureArray:
        return np.abs(values)

    @override
    def is_finite(self, values: FeatureArray) -> FeatureArray:
        return np.isfinite(values)

    @override
    def arctan2(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return np.arctan2(left, right)

    @override
    def sine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise sine of angles in radians."""
        return np.sin(angles_rad)

    @override
    def cosine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise cosine of angles in radians."""
        return np.cos(angles_rad)

    @override
    def hypotenuse(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return np.hypot(left, right)


class TorchBackend(ArrayBackend):
    """Build feature tensors at a requested floating dtype and device."""

    def __init__(
        self, dtype: "torch.dtype | None" = None, device: "torch.device | str | int | None" = None
    ) -> None:
        # NumPy callers do not need to load Torch.
        import torch  # noqa: PLC0415

        self._torch = torch
        self.dtype = dtype or torch.float64
        self.device = device

    def _as_operand(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        if isinstance(values, self._torch.Tensor):
            return values
        return self._torch.as_tensor(values, dtype=reference.dtype, device=reference.device)

    @override
    def as_float_array(self, values: ArrayInput) -> FeatureArray:
        tensor = (
            values
            if isinstance(values, self._torch.Tensor)
            else self._torch.as_tensor(np.asarray(values))
        )
        return tensor.to(
            dtype=self.dtype, device=self.device if self.device is not None else tensor.device
        )

    @override
    def constant_like(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        return self._torch.as_tensor(
            np.asarray(values, dtype=np.float64), dtype=reference.dtype, device=reference.device
        )

    @override
    def clip(self, values: FeatureArray, lower: ArrayInput, upper: ArrayInput) -> FeatureArray:
        return self._torch.minimum(
            self._torch.maximum(values, self._as_operand(lower, values)),
            self._as_operand(upper, values),
        )

    @override
    def where(
        self, condition: FeatureArray, when_true: ArrayInput, when_false: ArrayInput
    ) -> FeatureArray:
        reference = next(
            (value for value in (when_true, when_false) if isinstance(value, self._torch.Tensor)),
            None,
        )
        dtype = reference.dtype if reference is not None else self.dtype
        return self._torch.where(
            condition,
            self._torch.as_tensor(when_true, dtype=dtype, device=condition.device),
            self._torch.as_tensor(when_false, dtype=dtype, device=condition.device),
        )

    @override
    def maximum(self, left: FeatureArray, right: ArrayInput) -> FeatureArray:
        return self._torch.maximum(left, self._as_operand(right, left))

    @override
    def sort_channels(self, values: FeatureArray) -> FeatureArray:
        return self._torch.sort(values, dim=-1).values

    @override
    def max_channel(self, values: FeatureArray) -> FeatureArray:
        return values.amax(-1)

    @override
    def concatenate(self, arrays: Sequence[FeatureArray], axis: int = -1) -> FeatureArray:
        return self._torch.cat(tuple(arrays), axis)

    @override
    def stack(self, arrays: Sequence[FeatureArray], axis: int) -> FeatureArray:
        return self._torch.stack(tuple(arrays), axis)

    @override
    def cumulative_sum(self, values: FeatureArray, axis: int) -> FeatureArray:
        return values.cumsum(dim=axis)

    @override
    def cumulative_max(self, values: FeatureArray, axis: int) -> FeatureArray:
        return values.cummax(dim=axis).values

    @override
    def gather_last(self, values: FeatureArray, indices: FeatureArray) -> FeatureArray:
        return self._torch.gather(values, -1, indices)

    @override
    def take_ticks(self, values: FeatureArray, indices: np.ndarray) -> FeatureArray:
        return self._torch.index_select(
            values, values.dim() - 2, self._torch.as_tensor(indices, device=values.device)
        )

    @override
    def float_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return self._torch.arange(length, dtype=reference.dtype, device=reference.device)

    @override
    def integer_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return self._torch.arange(length, device=reference.device)

    @override
    def zeros_like_shape(self, shape: Sequence[int], reference: FeatureArray) -> FeatureArray:
        return self._torch.zeros(tuple(shape), dtype=reference.dtype, device=reference.device)

    @override
    def to_float(self, values: FeatureArray) -> FeatureArray:
        return values.to(self.dtype)

    @override
    def false_like(self, values: FeatureArray) -> FeatureArray:
        return self._torch.zeros(values.shape, dtype=self._torch.bool, device=values.device)

    @override
    def to_integer(self, values: FeatureArray) -> FeatureArray:
        return values.long()

    @override
    def exponential_moving_sum(self, values: FeatureArray, decay: float) -> FeatureArray:
        running_sum = self._torch.zeros_like(values[..., 0, :])
        rows = []
        for tick_index in range(values.shape[-2]):
            running_sum = decay * running_sum + (1 - decay) * values[..., tick_index, :]
            rows.append(running_sum)
        return self._torch.stack(rows, -2)

    @override
    def square_root(self, values: FeatureArray) -> FeatureArray:
        return self._torch.sqrt(values)

    @override
    def exponential(self, values: FeatureArray) -> FeatureArray:
        return self._torch.exp(values)

    @override
    def natural_log(self, values: FeatureArray) -> FeatureArray:
        return self._torch.log(values)

    @override
    def log_one_plus(self, values: FeatureArray) -> FeatureArray:
        return self._torch.log1p(values)

    @override
    def absolute(self, values: FeatureArray) -> FeatureArray:
        return self._torch.abs(values)

    @override
    def is_finite(self, values: FeatureArray) -> FeatureArray:
        return self._torch.isfinite(values)

    @override
    def arctan2(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return self._torch.atan2(left, right)

    @override
    def sine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise sine of angles in radians."""
        return self._torch.sin(angles_rad)

    @override
    def cosine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise cosine of angles in radians."""
        return self._torch.cos(angles_rad)

    @override
    def hypotenuse(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return self._torch.hypot(left, right)

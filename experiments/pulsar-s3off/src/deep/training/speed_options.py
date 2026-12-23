"""Training speed switches: host-to-device copies, TF32 matmuls, and torch.compile.

`train.async_index_copies` changes no number (the same index arrays reach the device through
pinned memory without blocking the host). `train.matmul_precision = "tf32"` and `train.compile`
change the numbers against round 3 and are off unless a config turns them on (user decides;
bf16 autocast is the existing `train.precision = "bf16"`).
"""

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

LOG = logging.getLogger(__name__)
COMPILED_METHODS = ("forward", "forward_chunk")


def to_device(
    values: np.ndarray,
    device: "torch.device",
    dtype: "torch.dtype | None" = None,
    *,
    is_async: bool,
) -> "torch.Tensor":
    """Return a host array as a device tensor; pinned and non-blocking when is_async on CUDA.

    The values are the same either way; the pinned buffer is a private copy, so the caller may
    reuse its array at once (the CUDA host allocator keeps the buffer until the copy has run).
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    tensor = torch.as_tensor(values, dtype=dtype)
    if is_async and device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


def set_matmul_precision(device: object, matmul_precision: str) -> None:
    """Allow TF32 on CUDA only for "tf32"; "highest" keeps the fp32 reference (round 3)."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    if torch.device(device).type == "cuda":
        is_tf32 = matmul_precision == "tf32"
        torch.backends.cuda.matmul.allow_tf32 = is_tf32
        torch.backends.cudnn.allow_tf32 = is_tf32


class _EagerFallback:
    """Call the compiled function; after its first failure log it and run the eager one."""

    def __init__(self, compiled: Callable, eager: Callable, name: str) -> None:
        self.compiled, self.eager, self.name = compiled, eager, name
        self.is_compiled = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - network outputs
        if self.is_compiled:
            try:
                return self.compiled(*args, **kwargs)
            except Exception:
                LOG.exception("torch.compile of %s failed: running it eagerly", self.name)
                self.is_compiled = False
        return self.eager(*args, **kwargs)


def compile_forward(model: "torch.nn.Module") -> list[str]:
    """Compile the network's forward methods in place, each with an eager fallback.

    Returns the names of the methods wrapped. The parameters and state_dict are unchanged, so
    checkpoints stay compatible with eager runs.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    wrapped = []
    for name in COMPILED_METHODS:
        eager = getattr(model, name, None)
        if eager is None:
            continue
        try:
            compiled = torch.compile(eager, dynamic=True)
        except Exception:
            LOG.exception("torch.compile unavailable for %s: running it eagerly", name)
            continue
        setattr(model, name, _EagerFallback(compiled, eager, name))
        wrapped.append(name)
    return wrapped

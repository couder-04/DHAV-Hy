"""What a GPU worker runs: its options and spec, "module:function" resolution, one run."""

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

TRAINER = os.environ.get("S2_TRAINER", "deep.training.trainer:train_run")
LOADER = os.environ.get("S2_LOADER", "deep.jobs.gpu_worker:default_loader")


@dataclass(frozen=True)
class WorkerOptions:
    """What every worker of a pool runs: device (None: the card as cuda:0), trainer, loader.

    trainer and loader are "module:function" specs (picklable for spawned workers) or callables.
    """

    device: str | None = None
    trainer: str | Callable = TRAINER
    loader: str | Callable = LOADER


@dataclass(frozen=True)
class WorkerSpec:
    """One worker: its card, the data it loads once, its options and extra environment."""

    gpu: int
    data: Any
    options: WorkerOptions
    env: dict[str, str] = field(default_factory=dict)


def resolve(spec: str | Callable) -> Callable:
    """Return the function of a "module:function" spec (callables pass through)."""
    if callable(spec):
        return spec
    module_name, function_name = spec.split(":")
    return getattr(importlib.import_module(module_name), function_name)


def cuda_stream(device: str) -> Any:  # noqa: ANN401 - torch.cuda.Stream or None
    """Return a new CUDA stream on device (None on CPU)."""
    if not str(device).startswith("cuda"):
        return None
    import torch  # noqa: PLC0415 - CPU runs never load torch.cuda

    return torch.cuda.Stream(device=device)


def run_one(
    trainer: Callable, config: dict, view: Any, out_dir: str, device: str  # noqa: ANN401
) -> Any:  # noqa: ANN401 - the trainer's run dir
    """Run one training on its own stream (CUDA) or plainly (CPU); return the trainer's result."""
    stream = cuda_stream(device)
    if stream is None:
        return trainer(config, view, out_dir, device, stream=None)
    import torch  # noqa: PLC0415 - only on CUDA

    with torch.cuda.stream(stream):
        result = trainer(config, view, out_dir, device, stream=stream)
    stream.synchronize()
    return result

"""Training-only modules and the export guard (D86 K2: a shimmed teacher is never submitted).

A module marked training-only (a live teacher behind the driver-side damping shim, an
auxiliary head, a critic) must never reach the submitted TorchScript. `script_for_export`
is the S4 export entry point; it refuses any module that is, or contains, a marked module.
"""

from pathlib import Path

import torch
from torch import Tensor, nn

TRAINING_ONLY_ATTRIBUTE = "is_training_only"


class TrainingOnlyExportError(RuntimeError):
    """An export was asked for a module that holds a training-only part."""


def mark_training_only(module: nn.Module) -> nn.Module:
    """Mark ``module`` as training-only and return it."""
    setattr(module, TRAINING_ONLY_ATTRIBUTE, True)
    return module


def training_only_parts(module: nn.Module) -> list[str]:
    """Return the names of marked parts of ``module`` ("" is the module itself)."""
    return [
        name
        for name, part in module.named_modules()
        if getattr(part, TRAINING_ONLY_ATTRIBUTE, False)
    ]


def script_for_export(module: nn.Module) -> torch.jit.ScriptModule:
    """Return the TorchScript of ``module``; refuse if any part is training-only."""
    marked = training_only_parts(module)
    if marked:
        shown = ", ".join(name or "<root>" for name in marked)
        raise TrainingOnlyExportError(f"training-only parts cannot be exported: {shown}")
    return torch.jit.script(module)


class ShimmedTeacher(nn.Module):
    """Interface for a live c787840 teacher run through the K2 damping shim (arm 4-4 only).

    Only built if the user adds arm 4-4 (D86: K2 is training-time only, never submitted).
    The shim moves each leg target by (kd_file - kd_trained) qdot / kp, so the official PD
    law reproduces the teacher's trained damping when qdot is constant over the tick
    (Pipeline page s4-st-rest). The teacher's network and the shim belong to the driver
    side; this class fixes the interface and is marked training-only.

    Parameters
    ----------
    teacher_path : Path
        The teacher's TorchScript, read in place at run time (never copied into the repo).
    """

    def __init__(self, teacher_path: Path) -> None:
        super().__init__()
        self.teacher_path = teacher_path
        mark_training_only(self)

    def forward(self, teacher_observations: Tensor) -> Tensor:
        """Return float32 (num_envs, 16) shimmed teacher actions (arm 4-4, not built)."""
        raise NotImplementedError("arm 4-4 (c787840 teacher through the K2 shim) is not added")

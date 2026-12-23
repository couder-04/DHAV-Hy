"""Script, save and load the S3 limiter as TorchScript (D35, D56)."""

from pathlib import Path

import torch

from deep.s3.limiter.limiter import S3Limiter
from deep.s3.limiter.values_from_data import read_values


def script_limiter(limiter: S3Limiter) -> torch.jit.ScriptModule:
    """Return the scripted limiter in eval mode (state buffers included)."""
    limiter.eval()
    return torch.jit.script(limiter)


def save_limiter(limiter: S3Limiter, path: Path, *, values_path: Path | None = None) -> None:
    """Script the limiter and write it to ``path`` (a .pt TorchScript file)."""
    scripted = script_limiter(limiter)
    if values_path is not None:
        apply_measured_margin(scripted, read_values(values_path)["torque_headroom_margin"])
    scripted.save(str(path))


def has_torque_speed_cap(limiter: torch.jit.ScriptModule) -> bool:
    """Return True when the scripted limiter carries the B0 A6 cap a measured margin tunes."""
    return hasattr(getattr(limiter, "torque_margin_speed", None), "margin")


def apply_measured_margin(limiter: torch.jit.ScriptModule, margin: float | None) -> None:
    """Apply the measured reserve to a scripted B0 A6 speed cap, when available."""
    if margin is None:
        return
    cap = limiter.torque_margin_speed
    if not hasattr(cap, "margin"):
        raise ValueError("measured torque headroom requires a limiter with the B0 A6 cap")
    cap.margin = float(margin)


def load_limiter(path: Path) -> torch.jit.ScriptModule:
    """Load a scripted limiter on the CPU."""
    return torch.jit.load(str(path), map_location="cpu")

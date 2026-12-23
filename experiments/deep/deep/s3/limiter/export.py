"""Script, save and load the S3 limiter as TorchScript (D35, D56)."""

from pathlib import Path

import torch

from deep.s3.limiter.limiter import S3Limiter


def script_limiter(limiter: S3Limiter) -> torch.jit.ScriptModule:
    """Return the scripted limiter in eval mode (state buffers included)."""
    limiter.eval()
    return torch.jit.script(limiter)


def save_limiter(limiter: S3Limiter, path: Path) -> None:
    """Script the limiter and write it to ``path`` (a .pt TorchScript file)."""
    script_limiter(limiter).save(str(path))


def load_limiter(path: Path) -> torch.jit.ScriptModule:
    """Load a scripted limiter on the CPU."""
    return torch.jit.load(str(path), map_location="cpu")

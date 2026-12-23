"""Compute targets. Each runner implements submit / poll / fetch for one job."""

from __future__ import annotations

from .base import Runner


def get_runner(target: str, cfg) -> Runner:
    if target == "kaggle":
        from .kaggle import KaggleRunner
        return KaggleRunner(cfg)
    if target == "colab":
        from .colab import ColabRunner
        return ColabRunner(cfg)
    if target == "param":
        from .param import ParamRunner
        return ParamRunner(cfg)
    if target == "local":
        from .local import LocalRunner
        return LocalRunner(cfg)
    raise ValueError(f"unknown target {target!r}")


__all__ = ["Runner", "get_runner"]

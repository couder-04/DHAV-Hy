"""Realistic gyro error model (plan file 06, D4), applied to the raw body angular velocity (rad/s) before scaling.

  reading = true rate + white + bias + walk
    white  Gaussian, std `sigma` per control step
    bias   constant for the whole episode, uniform in [-bias, bias] per axis (a real gyro's turn-on bias)
    walk   random walk, step std `walk` per control step, clamped to +-walk_max; restarts at 0 each episode

The stock term used +-0.2 rad/s uniform white noise per step: larger than the drift a lane run must notice
(0.0025-0.01 rad/s), so it teaches "ignore small yaw readings", and it has no bias, which is what a real gyro
has and what a driver, not the network, has to correct.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.noise.noise_cfg import ConstantNoiseCfg, NoiseModelCfg
from mjlab.utils.noise.noise_model import NoiseModel


class GyroNoiseModel(NoiseModel):
    def __init__(self, cfg: "GyroNoiseModelCfg", num_envs: int, device: str):
        super().__init__(cfg, num_envs, device)
        self._c = cfg
        self._bias = None
        self._walk = None

    def _ensure(self, data: torch.Tensor) -> None:
        if self._bias is None or self._bias.shape != data.shape:
            self._bias = (torch.rand_like(data) * 2.0 - 1.0) * self._c.bias
            self._walk = torch.zeros_like(data)

    def reset(self, env_ids=None) -> None:
        if self._bias is None:
            return
        idx = slice(None) if env_ids is None else env_ids
        self._bias[idx] = (torch.rand_like(self._bias[idx]) * 2.0 - 1.0) * self._c.bias
        self._walk[idx] = 0.0

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        self._ensure(data)
        c = self._c
        if c.walk > 0.0:
            self._walk = (self._walk + torch.randn_like(data) * c.walk).clamp(-c.walk_max, c.walk_max)
        return data + torch.randn_like(data) * c.sigma + self._bias + self._walk


@dataclass(kw_only=True)
class GyroNoiseModelCfg(NoiseModelCfg, class_type=GyroNoiseModel):
    noise_cfg: ConstantNoiseCfg = None  # unused; the base class requires a value
    sigma: float = 0.015
    bias: float = 0.01
    walk: float = 0.0003
    walk_max: float = 0.02

    def __post_init__(self):
        if self.noise_cfg is None:
            self.noise_cfg = ConstantNoiseCfg(bias=0.0)

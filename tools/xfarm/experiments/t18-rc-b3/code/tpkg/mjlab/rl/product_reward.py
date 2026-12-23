"""Product-form reward from Shin et al., IEEE RAM 2025 (KAIST Hound).

    r_total = r_positive * exp(k * r_negative)        (paper: k = 0.2)

``r_positive`` is the sum of positively-weighted terms and ``r_negative`` the
sum of negatively-weighted terms, both as rates (weight x value, before the dt
scale). The product keeps penalties that grow with speed (torque, joint speed)
from cancelling the tracking reward: the reward stays >= 0 and the penalty
acts as a multiplicative discount in (0, 1].

Opt-in: set env var ``DARK_PRODUCT_K`` (e.g. 0.2). Unset = stock summed reward.
The paper's k is tied to its own term scales, so calibrate k so the mean
discount exp(k * r_negative) sits around 0.5-0.9 early in training; a discount
near 0 deletes the positive gradient. ``DARK_PRODUCT_LOG=1`` prints it.
"""
from __future__ import annotations

import os

import torch
from mjlab.managers.reward_manager import RewardManager


class ProductRewardManager(RewardManager):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.k = float(os.environ["DARK_PRODUCT_K"])
        self._log = bool(os.environ.get("DARK_PRODUCT_LOG"))
        self._n = 0

    def compute(self, dt: float) -> torch.Tensor:
        scale = dt if self._scale_by_dt else 1.0
        pos = torch.zeros_like(self._reward_buf)
        neg = torch.zeros_like(self._reward_buf)
        for i, (name, cfg) in enumerate(zip(self._term_names, self._term_cfgs, strict=False)):
            if cfg.weight == 0.0:
                self._step_reward[:, i] = 0.0
                continue
            v = self._term_cfgs[i].func(self._env, **cfg.params)
            self._check_term_shape(name, v)
            v = torch.nan_to_num(v * cfg.weight, nan=0.0, posinf=0.0, neginf=0.0)
            (pos if cfg.weight > 0 else neg).add_(v)
            self._episode_sums[name] += v * scale   # per-term log stays raw
            self._step_reward[:, i] = v
        disc = torch.exp(self.k * neg.clamp(max=0.0))
        self._reward_buf[:] = pos * disc * scale
        if self._log and self._n % 50 == 0:
            print(f"[product] pos={pos.mean():.3f} neg={neg.mean():.3f} discount={disc.mean():.3f}", flush=True)
        self._n += 1
        return self._reward_buf


def maybe_install() -> None:
    if "DARK_PRODUCT_K" in os.environ:
        import mjlab.envs.manager_based_rl_env as m
        m.RewardManager = ProductRewardManager

"""Synthetic limiter configs and beliefs for tests (test values, not design numbers)."""

import torch

from deep.s3.limiter.belief_layout import (
    BERN_HEAD_COUNT,
    GAUSS_HEAD_COUNT,
    bern_column,
    gauss_column,
)
from deep.s3.limiter.config import (
    BeliefBounds,
    DeclaredRange,
    GovernorConfig,
    LimiterConfig,
    PushHoldConfig,
    RiskSelectionConfig,
    SafeModeConfig,
    StanceConfig,
    StandConfig,
    TorqueMarginConfig,
)


def make_config(*, stop_distance_budget_m: float | None = 10.0) -> LimiterConfig:
    """Return a full config with test values in plausible ranges."""
    spread_threshold = [float("inf")] * GAUSS_HEAD_COUNT
    spread_threshold[gauss_column("grip")] = 0.2
    return LimiterConfig(
        declared=DeclaredRange(-1.0, 10.0, 1.0, 2.0),
        bounds=BeliefBounds(conformal_k=(2.0,) * GAUSS_HEAD_COUNT),
        stance=StanceConfig(0.354, 0.27, 0.27, 0.395),
        governor=GovernorConfig(accel_max=(4.0, 2.0, 4.0), jerk_max=(10.0, 10.0, 20.0)),
        stand=StandConfig(deadband=(0.05, 0.05, 0.05)),
        push_hold=PushHoldConfig(0.5, 0.4, 1.5),
        safe_mode=SafeModeConfig(tuple(spread_threshold), 0.2, 0.5, 0.3, 0.3, 2.0),
        torque_margin=TorqueMarginConfig((0.9, 0.9, 0.9, 0.9), (0.5, 0.5, 0.5, 0.2)),
        risk_selection=RiskSelectionConfig(risk_budget_per_s=0.05, candidate_count=9),
        lean_max_rad=0.1745,
        stop_distance_budget_m=stop_distance_budget_m,
        is_gravity_pitch_used=True,
    )


def nominal_belief(batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (mean, sigma, probability) for flat ground, grip 0.8 +- 0.05, motor 1."""
    mean = torch.zeros(batch_size, GAUSS_HEAD_COUNT)
    sigma = torch.full((batch_size, GAUSS_HEAD_COUNT), 0.01)
    mean[:, gauss_column("grip")] = 0.8
    sigma[:, gauss_column("grip")] = 0.05
    mean[:, gauss_column("motor")] = 1.0
    mean[:, gauss_column("height")] = 0.354
    mean[:, gauss_column("cmd_delay_ms")] = 20.0
    mean[:, gauss_column("obs_delay_ms")] = 10.0
    probability = torch.zeros(batch_size, BERN_HEAD_COUNT)
    probability[:, bern_column("push_recent")] = 0.0
    return mean, sigma, probability


def level_frame(batch_size: int) -> torch.Tensor:
    """Return S1 frames (batch, 60) standing level: gravity (0, 0, -1), joints still."""
    frame = torch.zeros(batch_size, 60)
    frame[:, 8] = -1.0
    return frame

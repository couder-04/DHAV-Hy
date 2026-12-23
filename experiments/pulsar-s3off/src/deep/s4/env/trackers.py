"""Per-environment running counters the step state needs (pure torch, any device)."""

import torch
from torch import Tensor


class OverloadRunTracker:
    """Time each joint has stayed above a fraction of its available torque (C3).

    Parameters
    ----------
    env_count : int
        Number of environments.
    overload_fraction : float
        Fraction of tau_avail(w) that counts as overload (0.8 in s4-st-spec C3).
    """

    def __init__(self, env_count: int, overload_fraction: float, *, device: str = "cpu") -> None:
        self.overload_fraction = overload_fraction
        self.run_s = torch.zeros(env_count, 16, device=device)

    def update(
        self, torques_nm: Tensor, lower_nm: Tensor, upper_nm: Tensor, period_s: float | Tensor
    ) -> Tensor:
        """Advance by one tick of float (num_envs, 16) torques and limits; return run times."""
        # Clamp: past no-load speed the available torque turns negative (as costs/safety.py).
        available_nm = torch.where(torques_nm >= 0, upper_nm, -lower_nm).clamp(min=1e-6)
        is_overloaded = torques_nm.abs() > self.overload_fraction * available_nm
        self.run_s = torch.where(is_overloaded, self.run_s + period_s, 0.0)
        return self.run_s

    def reset(self, env_mask: Tensor) -> None:
        """Clear the runs of the environments in the bool (num_envs,) mask."""
        self.run_s.masked_fill_(env_mask[:, None], 0.0)

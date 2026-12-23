"""A per-environment gait phase oscillator for reference priors (G2 / X6 rhythm, D71, D84).

phi_t+1 = phi_t + 2 pi f(c_t) dt, wrapped to [0, 2 pi), with f set by the forward command (G2)
or fixed (Deepak's stepping reference, 1.6 Hz). The phase restarts at 0 when an environment
starts a new episode, detected from the state's episode clock going backwards, so the
environment adapter needs no extra reset hook.
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor

TWO_PI = 2.0 * math.pi


class PhaseOscillator:
    """Gait phase of every environment, advanced once per policy tick.

    Parameters
    ----------
    frequency_hz : Callable[[Tensor], Tensor]
        Maps float (num_envs,) forward commands (m/s) to float (num_envs,) frequencies (Hz).
    tick_period_s : float
        Policy tick (s), the dt of one advance.
    """

    def __init__(
        self,
        frequency_hz: Callable[[Tensor], Tensor],
        tick_period_s: float,
        *,
        reset_on_equal_episode_time: bool = True,
    ) -> None:
        if tick_period_s <= 0.0:
            raise ValueError("tick_period_s must be positive")
        self.frequency_hz = frequency_hz
        self.tick_period_s = tick_period_s
        self.reset_on_equal_episode_time = reset_on_equal_episode_time
        self.phase_rad: Tensor | None = None
        self.last_episode_time_s: Tensor | None = None

    def advance(self, forward_command_m_s: Tensor, episode_time_s: Tensor) -> Tensor:
        """Advance one tick and return float32 (num_envs,) phases in [0, 2 pi) (rad).

        Parameters
        ----------
        forward_command_m_s : Tensor
            float (num_envs,) commanded forward speed (m/s).
        episode_time_s : Tensor
            float (num_envs,) time since each episode started (s); a drop marks a reset.
        """
        if (
            self.phase_rad is None
            or self.last_episode_time_s is None
            or self.phase_rad.shape != episode_time_s.shape
            or self.phase_rad.device != episode_time_s.device
        ):
            self.phase_rad = torch.zeros_like(episode_time_s, dtype=torch.float32)
            self.last_episode_time_s = episode_time_s.clone()
            return self.phase_rad.clone()
        is_new_episode = episode_time_s < self.last_episode_time_s
        if self.reset_on_equal_episode_time:
            is_new_episode |= episode_time_s == self.last_episode_time_s
        step_rad = TWO_PI * self.frequency_hz(forward_command_m_s) * self.tick_period_s
        advanced = torch.remainder(self.phase_rad + step_rad, TWO_PI)
        self.phase_rad = torch.where(is_new_episode, torch.zeros_like(advanced), advanced)
        self.last_episode_time_s = episode_time_s.clone()
        return self.phase_rad.clone()

"""A 1-D point mass that tracks a target speed: the CPU stand-in for the robot environment.

Used by the PPO tests and the dry mode of `deep.s4.train`. It has two reward terms and one
cost term, so per-term GAE, the advantage mix and the barrier all run as on the robot.
"""

import torch
from torch import Tensor

from deep.s4.ppo.environment import EnvironmentStep

TOY_TERM_NAMES = ("tracking", "precision", "effort")
TOY_REWARD_TERM_COUNT = 2
TICK_PERIOD_S = 0.05
ACTUATION_GAIN_M_S2 = 4.0  # speed change per second at full action
DRAG_PER_S = 0.5


class PointMassEnvironment:
    """Batch of point masses: v <- v + (gain a - drag v) dt, target speed drawn per episode.

    Parameters
    ----------
    env_count : int
        Number of point masses.
    episode_ticks : int
        Ticks per episode; every episode ends by time-out.
    seed : int
        Seed of the target-speed draws.
    """

    term_names = TOY_TERM_NAMES
    reward_term_count = TOY_REWARD_TERM_COUNT
    actor_observation_size = 2
    critic_observation_size = 3

    def __init__(self, env_count: int, episode_ticks: int, *, seed: int) -> None:
        self.env_count = env_count
        self.episode_ticks = episode_ticks
        self.generator = torch.Generator().manual_seed(seed)
        self.speed_m_s = torch.zeros(env_count)
        self.target_speed_m_s = torch.zeros(env_count)
        self.tick_index = torch.zeros(env_count, dtype=torch.int64)

    def _draw_targets(self, is_reset: Tensor) -> None:
        targets = torch.rand(self.env_count, generator=self.generator) * 2.0 - 1.0
        self.target_speed_m_s = torch.where(is_reset, targets, self.target_speed_m_s)
        self.speed_m_s = torch.where(is_reset, 0.0, self.speed_m_s)
        self.tick_index = torch.where(is_reset, 0, self.tick_index)

    def _observations(self) -> tuple[Tensor, Tensor]:
        actor = torch.stack((self.speed_m_s, self.target_speed_m_s), dim=1)
        time_fraction = self.tick_index.float() / self.episode_ticks
        return actor, torch.cat((actor, time_fraction.unsqueeze(1)), dim=1)

    def reset(self) -> tuple[Tensor, Tensor]:
        """Reset every point mass; return (actor_observations, critic_observations)."""
        self._draw_targets(torch.ones(self.env_count, dtype=torch.bool))
        return self._observations()

    def step(self, actions: Tensor, action_std: Tensor) -> EnvironmentStep:
        """Apply float (env_count, 1) actions in (-1, 1); the spread is not used here."""
        del action_std
        force = actions[:, 0]
        self.speed_m_s = (
            self.speed_m_s
            + (ACTUATION_GAIN_M_S2 * force - DRAG_PER_S * self.speed_m_s) * TICK_PERIOD_S
        )
        error_m_s = self.speed_m_s - self.target_speed_m_s
        term_values = torch.stack(
            (
                torch.exp(-(error_m_s / 0.25).square()),
                -error_m_s.abs(),
                force.square(),
            ),
            dim=1,
        )
        self.tick_index += 1
        time_outs = self.tick_index >= self.episode_ticks
        self._draw_targets(time_outs)
        actor, critic = self._observations()
        return EnvironmentStep(actor, critic, term_values, time_outs.clone(), time_outs)

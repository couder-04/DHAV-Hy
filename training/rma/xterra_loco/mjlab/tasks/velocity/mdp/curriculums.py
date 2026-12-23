"""Speed curriculum keyed on terrain difficulty."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def speed_from_terrain_level(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float,
    x_max: float,
) -> dict[str, torch.Tensor]:
    """Raise the forward speed ceiling as the fleet earns harder terrain.

    One ceiling for the whole fleet, linear in the mean terrain level:
    ``cap = x_min + (x_max - x_min) * mean_level / (max_level - 1)``. Terrain
    levels are promoted per environment by the ``terrain_levels`` curriculum,
    so this ties "how fast may I be asked to go" to "how rough a surface the
    fleet has shown it can cross".
    """
    del env_ids  # fleet-wide

    terrain = env.scene.terrain
    assert terrain is not None
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None

    levels = terrain.terrain_levels.float()
    span = max(int(terrain.max_terrain_level) - 1, 1)
    frac = (levels.mean() / span).clamp(0.0, 1.0)
    cap = x_min + (x_max - x_min) * float(frac)

    command_term.cfg.ranges.lin_vel_x = (-cap, cap)

    return {
        "speed_cap_x": torch.tensor(cap),
        "terrain_level_mean": levels.mean(),
    }


def speed_from_step(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float,
    x_max: float,
    ramp_steps: int = 48000,
) -> dict[str, torch.Tensor]:
    """Raise the forward command cap linearly over environment steps.

    ``env.common_step_counter`` increments once per control step (not per env),
    so with 24 steps/iteration a 48,000-step ramp is ~2,000 iterations.
    """
    del env_ids
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None
    frac = min(1.0, float(env.common_step_counter) / max(int(ramp_steps), 1))
    cap = float(x_min) + (float(x_max) - float(x_min)) * frac
    command_term.cfg.ranges.lin_vel_x = (-min(cap, 1.0), cap)
    return {
        "speed_cap_x": torch.tensor(cap, device=env.device),
        "speed_ramp_frac": torch.tensor(frac, device=env.device),
    }

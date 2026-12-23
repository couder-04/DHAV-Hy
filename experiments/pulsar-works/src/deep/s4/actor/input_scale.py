"""Fit the actor's per-input scale from the inputs the current policy actually sees (5 Dec 2026).

S2 passes some estimates to the actor in raw units (delays in ms, payload in kg, slopes in deg,
stickiness in N), next to inputs of order one. A few robots with large values then make one Adam
step move their actions far more than the rest, which showed as a heavy KL tail in step 1. The fit
divides every input whose 99th-percentile magnitude exceeds 1 down to about 1 and compensates the
first layer, so the policy's actions do not change.
"""

import torch
from torch import Tensor

from deep.s4.actor.network import SquashedGaussianActor

INPUT_SCALE_QUANTILE = 0.99


def input_scale_from_samples(
    observations: Tensor, quantile: float = INPUT_SCALE_QUANTILE
) -> Tensor:
    """Return float32 (observation_size,) factors 1 / max(1, q-quantile of |x|) per input column.

    Parameters
    ----------
    observations : Tensor
        float32 (samples, observation_size) actor inputs as the actor currently receives them.
    quantile : float
        Magnitude quantile that is mapped to 1. Inputs already below 1 keep factor 1.
    """
    magnitude = observations.abs().float()
    level = torch.quantile(magnitude, quantile, dim=0)
    return 1.0 / level.clamp_min(1.0)


@torch.no_grad()
def fit_input_scale(environment: object, actor: SquashedGaussianActor, ticks: int) -> Tensor:
    """Drive ``actor`` deterministically for ``ticks`` ticks, fit and apply the input scale.

    Parameters
    ----------
    environment
        RobotEnvironment-like object with ``reset() -> (observations, _)`` and
        ``step(actions, action_std)`` returning an object with ``actor_observations``.
    actor : SquashedGaussianActor
        Actor to rescale in place (outputs unchanged).
    ticks : int
        Policy ticks to sample; every robot contributes one input row per tick.

    Returns
    -------
    Tensor
        float32 (observation_size,) factors applied on top of the previous input scale.
    """
    observations, _ = environment.reset()
    action_std = actor.action_std()
    seen = []
    for _ in range(ticks):
        seen.append(observations.detach().cpu())
        actions = actor.act_deterministic(observations)
        step = environment.step(actions, action_std.expand_as(actions))
        observations = step.actor_observations
    # The actor sees x * input_scale; fit on what reaches the trunk, so a refit only shrinks more.
    reaching = torch.cat(seen) * actor.input_scale.detach().cpu()
    scale = input_scale_from_samples(reaching)
    actor.rescale_inputs(scale)
    return scale

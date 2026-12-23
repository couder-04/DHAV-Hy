"""S4 critic: shared trunk, one PopArt value head per term, exact group sums (D70, D72)."""

from deep.s4.critic.network import (
    CRITIC_HIDDEN_SIZES,
    CriticConfig,
    PerTermCritic,
    build_mlp,
    group_values,
)
from deep.s4.critic.popart import PopArtHeads

__all__ = [
    "CRITIC_HIDDEN_SIZES",
    "CriticConfig",
    "PerTermCritic",
    "PopArtHeads",
    "build_mlp",
    "group_values",
]

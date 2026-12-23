"""Left-right mirror augmentation hook (D97, D100; Deepak's code mirrors as well).

The sign and permutation tables are inputs: which S2 guesses and S3 contract entries flip
sign or swap sides is a design question (S3's mirror tags come from its contract module).
A mirrored sample keeps the original advantage, return and old log-probability, as in the
usual symmetry augmentation for PPO; the tanh squash is odd, so mirroring z mirrors a.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class MirrorTable:
    """Index permutation and sign per entry of one vector (observation or action).

    Attributes
    ----------
    permutation : tuple[int, ...]
        mirrored[i] = signs[i] * original[permutation[i]].
    signs : tuple[float, ...]
        +1 or -1 per entry.
    """

    permutation: tuple[int, ...]
    signs: tuple[float, ...]

    def __post_init__(self) -> None:
        """Check that the table is a permutation with one sign per entry."""
        size = len(self.permutation)
        if sorted(self.permutation) != list(range(size)) or len(self.signs) != size:
            raise ValueError("a mirror table needs a full permutation and one sign per entry")

    def apply(self, vectors: Tensor) -> Tensor:
        """Mirror float (..., size) vectors along the last axis."""
        index = torch.tensor(self.permutation, device=vectors.device)
        signs = torch.tensor(self.signs, dtype=vectors.dtype, device=vectors.device)
        return vectors.index_select(-1, index) * signs


@dataclass(frozen=True)
class MirrorTables:
    """The three tables the augmentation needs: actor inputs, critic inputs, actions."""

    actor_observations: MirrorTable
    critic_observations: MirrorTable
    actions: MirrorTable


def mirror_minibatch(batch: dict[str, Tensor], tables: MirrorTables) -> dict[str, Tensor]:
    """Return the minibatch with its mirrored copy appended along the batch axis.

    ``batch`` holds "actor_observations", "critic_observations" and "pre_squash" to mirror;
    every other entry (advantages, returns, old log-probabilities, old values) is repeated.
    """
    mirrored = {
        "actor_observations": tables.actor_observations.apply(batch["actor_observations"]),
        "critic_observations": tables.critic_observations.apply(batch["critic_observations"]),
        "pre_squash": tables.actions.apply(batch["pre_squash"]),
    }
    return {
        name: torch.cat((values, mirrored.get(name, values)), dim=0)
        for name, values in batch.items()
    }

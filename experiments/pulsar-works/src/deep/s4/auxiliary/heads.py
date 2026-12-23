"""Aux-PPO: heads on the actor's latent that predict privileged values (D97 arm 4-1).

L_aux = lambda_aux sum_k w_k l_k(head_k(h(o)), y_k), h the actor trunk, so the gradient of
the auxiliary losses shapes the trunk the policy uses. This is the D97 arm, and it differs
from the team's aux_ppo, whose estimator is trained by the auxiliary loss alone and feeds the
actor detached. The heads are linear on the latent (no hidden layer: no design value for one).
The heads are training-only and are never exported.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s4.actor.distribution import TanhGaussian
from deep.s4.actor.network import SquashedGaussianActor
from deep.s4.auxiliary.targets import AuxiliaryTarget
from deep.s4.training_only import mark_training_only


@dataclass(frozen=True, kw_only=True)
class AuxiliaryConfig:
    """Arm 4-1 settings.

    Attributes
    ----------
    targets : tuple[AuxiliaryTarget, ...]
        What the heads predict. Required (see `deep.s4.auxiliary.targets` for the team's list).
    loss_weight : float
        lambda_aux, weight of the auxiliary loss in the PPO loss. Required.
    """

    targets: tuple[AuxiliaryTarget, ...]
    loss_weight: float

    def __post_init__(self) -> None:
        """Reject an empty target list and duplicate names."""
        names = [target.name for target in self.targets]
        if not names or len(set(names)) != len(names) or self.loss_weight < 0.0:
            raise ValueError("need unique, non-empty targets and loss_weight >= 0")


class AuxiliaryHeads(nn.Module):
    """One linear head per target on the actor latent."""

    def __init__(self, latent_width: int, targets: tuple[AuxiliaryTarget, ...]) -> None:
        super().__init__()
        self.target_names = tuple(target.name for target in targets)
        self.heads = nn.ModuleList(
            nn.Linear(latent_width, len(target.critic_columns)) for target in targets
        )
        mark_training_only(self)

    def forward(self, latent: Tensor) -> dict[str, Tensor]:
        """Return float32 (batch, width_k) predictions (logits for "bce") per target name."""
        return {
            name: head(latent) for name, head in zip(self.target_names, self.heads, strict=True)
        }


class RunningStandardiser(nn.Module):
    """Running mean and std per column over every sample seen (Welford / Chan merge)."""

    count: Tensor
    mean: Tensor
    squared_deviation_sum: Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("squared_deviation_sum", torch.zeros(width))

    @torch.no_grad()
    def update(self, values: Tensor) -> None:
        """Merge float (batch, width) values into the running moments."""
        batch_count = values.shape[0]
        batch_mean = values.mean(dim=0)
        batch_squares = (values - batch_mean).square().sum(dim=0)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * batch_count / total
        self.squared_deviation_sum += (
            batch_squares + delta.square() * self.count * batch_count / total
        )
        self.count.copy_(total)

    def standardise(self, values: Tensor) -> Tensor:
        """Return (values - mean) / std; a constant column (std 0) is only centred."""
        std = (self.squared_deviation_sum / self.count.clamp_min(1.0)).sqrt()
        return (values - self.mean) / torch.where(std > 0, std, torch.ones_like(std))


def target_loss(
    prediction: Tensor,
    critic_observations: Tensor,
    target: AuxiliaryTarget,
    standardiser: RunningStandardiser | None = None,
) -> Tensor:
    """Return the scalar loss of one target against its critic columns."""
    columns = torch.tensor(target.critic_columns, device=critic_observations.device)
    truth = critic_observations.index_select(1, columns)
    if target.loss_kind == "bce":
        return functional.binary_cross_entropy_with_logits(prediction, truth.float())
    if standardiser is not None:
        standardiser.update(truth.float())
        return functional.mse_loss(prediction, standardiser.standardise(truth.float()))
    return functional.mse_loss(prediction, truth / target.scale)


class AuxiliaryLoss(nn.Module):
    """The arm 4-1 extra loss for `PpoLearner` (an `ExtraLoss`)."""

    def __init__(self, config: AuxiliaryConfig, latent_width: int) -> None:
        super().__init__()
        self.config = config
        self.heads = AuxiliaryHeads(latent_width, config.targets)
        self.standardisers = nn.ModuleDict(
            {
                target.name: RunningStandardiser(len(target.critic_columns))
                for target in config.targets
                if target.is_standardised and target.loss_kind == "mse"
            }
        )
        self.last_target_losses: dict[str, float] = {}

    def _standardiser(self, name: str) -> RunningStandardiser | None:
        if name not in self.standardisers:
            return None
        standardiser = self.standardisers[name]
        assert isinstance(standardiser, RunningStandardiser)
        return standardiser

    def unweighted_losses(
        self, actor: SquashedGaussianActor, actor_observations: Tensor, critic_observations: Tensor
    ) -> dict[str, Tensor]:
        """Return the scalar loss per target name (the prediction-error metric of D97)."""
        predictions = self.heads(actor.latent(actor_observations))
        return {
            target.name: target_loss(
                predictions[target.name],
                critic_observations,
                target,
                self._standardiser(target.name),
            )
            for target in self.config.targets
        }

    def forward(
        self,
        minibatch: dict[str, Tensor],
        distribution: TanhGaussian,
        actor: SquashedGaussianActor,
    ) -> dict[str, Tensor]:
        """Return {"auxiliary": lambda_aux sum_k w_k l_k} for one minibatch."""
        del distribution
        losses = self.unweighted_losses(
            actor, minibatch["actor_observations"], minibatch["critic_observations"]
        )
        self.last_target_losses = {name: float(value.detach()) for name, value in losses.items()}
        weighted = sum(
            (target.weight * losses[target.name] for target in self.config.targets),
            next(iter(losses.values())).new_zeros(()),
        )
        return {"auxiliary": self.config.loss_weight * weighted}

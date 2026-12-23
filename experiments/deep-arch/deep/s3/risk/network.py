"""p_fall(belief, u): an ensemble of small MLPs, non-decreasing in every |u| axis (D39).

Monotone by construction: the command enters only as its positive and
negative parts (relu(u), relu(-u), 6 numbers), through non-negative weights
(softplus) and non-decreasing activations (ReLU, then the sigmoid). Along any
ray u = lambda d, lambda >= 0, each part is non-decreasing in lambda, so for a
fixed belief and direction more speed never lowers the risk. The belief forms a
free context that only shifts the biases.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s3.limiter.belief_layout import LIMITER_FEATURE_COUNT

COMMAND_SIZE = 3


@dataclass(frozen=True)
class RiskHeadConfig:
    """Ensemble size (M1.3 brief: 5, D39: >= 3) and the widths of each member (open)."""

    context_width: int
    monotone_width: int
    member_count: int = 5  # M1.3 brief, D39


class MonotoneRiskMember(nn.Module):
    """One member: logit = c(h) + sum_j softplus(v_j) relu(softplus(W) s(u) + b(h))_j.

    s(u) = (relu(u), relu(-u)), h = context(belief).
    """

    def __init__(self, feature_count: int, config: RiskHeadConfig) -> None:
        super().__init__()
        self.context = nn.Sequential(
            nn.Linear(feature_count, config.context_width),
            nn.Tanh(),
            nn.Linear(config.context_width, config.context_width),
            nn.Tanh(),
        )
        self.speed_weight_raw = nn.Parameter(
            torch.randn(config.monotone_width, 2 * COMMAND_SIZE) * 0.1
        )
        self.speed_bias = nn.Linear(config.context_width, config.monotone_width)
        self.output_weight_raw = nn.Parameter(torch.randn(config.monotone_width) * 0.1)
        self.output_bias = nn.Linear(config.context_width, 1)

    def forward(self, features: Tensor, command: Tensor) -> Tensor:
        """Return the fall logit (n,) for standardised features (n, F) and command u (n, 3)."""
        context = self.context(features)
        command_parts = torch.cat((torch.relu(command), torch.relu(-command)), dim=1)
        speed_weight = functional.softplus(self.speed_weight_raw)
        hidden = torch.relu(command_parts @ speed_weight.t() + self.speed_bias(context))
        output_weight = functional.softplus(self.output_weight_raw)
        return hidden @ output_weight + self.output_bias(context)[:, 0]


class RiskEnsemble(nn.Module):
    """Mean and spread of p_fall over the members, with frozen input standardisation."""

    feature_mean: Tensor
    feature_scale: Tensor

    def __init__(self, config: RiskHeadConfig, feature_count: int = LIMITER_FEATURE_COUNT) -> None:
        super().__init__()
        self.feature_count = feature_count
        self.members = nn.ModuleList(
            MonotoneRiskMember(feature_count, config) for _ in range(config.member_count)
        )
        self.register_buffer("feature_mean", torch.zeros(feature_count))
        self.register_buffer("feature_scale", torch.ones(feature_count))

    def set_standardisation(self, features: Tensor) -> None:
        """Freeze per-feature mean and scale from training features (n, F)."""
        if features.shape[0] == 0:
            raise ValueError("risk standardisation needs at least one feature row")
        self.feature_mean.copy_(features.mean(dim=0))
        correction = int(features.shape[0] > 1)
        self.feature_scale.copy_(features.std(dim=0, correction=correction).clamp_min(1e-6))

    def standardise(self, features: Tensor) -> Tensor:
        """Return (features - mean) / scale, shape (n, F)."""
        return (features - self.feature_mean) / self.feature_scale

    def member_logits(self, features: Tensor, command: Tensor) -> Tensor:
        """Return logits (member, n) for raw belief features (n, F) and command (n, 3)."""
        standardised = self.standardise(features)
        logits: list[Tensor] = []
        for member in self.members:
            logits.append(member(standardised, command))
        return torch.stack(logits, dim=0)

    def forward(self, features: Tensor, command: Tensor) -> tuple[Tensor, Tensor]:
        """Return (mean p_fall, spread) each (n,): spread = std over members (D39)."""
        probability = torch.sigmoid(self.member_logits(features, command))
        mean = probability.mean(dim=0)
        spread = torch.sqrt(((probability - mean) ** 2).mean(dim=0))
        return mean, spread


class NoRiskHead(nn.Module):
    """Stand-in when no risk head is given: p_fall and spread are 0 (limiter flag records it)."""

    def forward(self, features: Tensor, command: Tensor) -> tuple[Tensor, Tensor]:
        """Return zeros (n,), (n,)."""
        zeros = torch.zeros(command.shape[0], dtype=command.dtype, device=command.device)
        return zeros, zeros.clone()

"""Learned writes and reads for the TCN evidence stores."""

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.blocks import no_amp
from deep.s2.networks.store_updates import EvidenceState, StoreState, StoreUpdates, evidence_sums

_DEFAULT_UPDATES = StoreUpdates()


class EvidenceStore(nn.Module):
    """Accumulate precision and precision-weighted readings in float32."""

    leak_columns: Tensor

    def __init__(
        self, input_width: int, store_count: int, settings: StoreUpdates = _DEFAULT_UPDATES
    ) -> None:
        super().__init__()
        self.settings = settings
        self.register_buffer(
            "leak_columns", torch.tensor(settings.leak_columns, dtype=torch.bool), persistent=False
        )
        self.w, self.z = nn.Linear(input_width, store_count), nn.Linear(input_width, store_count)
        with torch.no_grad():
            self.w.bias.fill_(-4.0)  # Start with roughly one unit of precision per second.

    def _evidence(self, features: Tensor) -> EvidenceState:
        weight = functional.softplus(self.w(features.float()))
        return weight, weight * self.z(features.float())

    @staticmethod
    def _read(precision: Tensor, weighted_sum: Tensor) -> Tensor:
        return torch.cat([weighted_sum / precision, precision.rsqrt(), precision.log()], -1)

    @property
    def has_updated_rule(self) -> bool:
        """Whether any switch changes the state update."""
        return any(
            value is not None
            for value in (self.settings.leak_s, self.settings.surprise_k, self.settings.fast_s)
        )

    def forward(self, features: Tensor, *, periods_s: Tensor | None = None) -> Tensor:
        """Read float32 (episode, tick, 3 * store) from (episode, tick, feature)."""
        if self.has_updated_rule:
            return self.updated_chunk(features, None, periods_s)[0]
        with no_amp(features):
            weight, weighted_reading = self._evidence(features)
            return self._read(1.0 + weight.cumsum(1), weighted_reading.cumsum(1))

    def step(self, features: Tensor, state: EvidenceState | None) -> tuple[Tensor, EvidenceState]:
        """Read float32 (episode, 3 * store) and update both (episode, store) sums."""
        with no_amp(features):
            weight, weighted_reading = self._evidence(features)
            precision, weighted_sum = (
                (1.0 + weight, weighted_reading)
                if state is None
                else (state[0] + weight, state[1] + weighted_reading)
            )
            return self._read(precision, weighted_sum), (precision, weighted_sum)

    def chunk(self, features: Tensor, state: EvidenceState | None) -> tuple[Tensor, EvidenceState]:
        """Read float32 (episode, tick, 3 * store) and carry the final evidence sums."""
        with no_amp(features):
            weight, weighted_reading = self._evidence(features)
            precision = weight.cumsum(1)
            weighted_sum = weighted_reading.cumsum(1)
            if state is None:
                precision = 1.0 + precision
            else:
                precision = state[0].unsqueeze(1) + precision
                weighted_sum = state[1].unsqueeze(1) + weighted_sum
            return self._read(precision, weighted_sum), (
                precision[:, -1].detach().clone(),
                weighted_sum[:, -1].detach().clone(),
            )

    def updated_chunk(
        self, features: Tensor, state: StoreState | None, periods_s: Tensor | None
    ) -> tuple[Tensor, StoreState]:
        """Read slow then fast float32 (episode, tick, 3 * store) features."""
        with no_amp(features):
            features = features.float()
            weight, reading = functional.softplus(self.w(features)), self.z(features)
            slow = evidence_sums(
                weight,
                reading,
                None if state is None else state[0],
                periods_s,
                self.settings,
                leak_columns=self.leak_columns,
            )
            reads = self._read(*slow)
            fast_state = None
            if self.settings.fast_s is not None:
                fast_settings = replace(self.settings, leak_s=self.settings.fast_s, leak_columns=())
                fast = evidence_sums(
                    weight, reading, None if state is None else state[1], periods_s, fast_settings
                )
                reads = torch.cat((reads, self._read(*fast)), -1)
                fast_state = self._carry(fast)
            return reads, (self._carry(slow), fast_state)

    @staticmethod
    def _carry(sums: EvidenceState) -> EvidenceState:
        precision, weighted_sum = sums
        return precision[:, -1].detach().clone(), weighted_sum[:, -1].detach().clone()

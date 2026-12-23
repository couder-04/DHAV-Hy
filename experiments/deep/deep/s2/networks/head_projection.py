"""Shared Gaussian, mixture and Bernoulli projections for Stage 2 networks."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from deep.s2.networks.config import LOG_SIGMA_RANGE

type HeadOutputs = dict[str, Tensor]


def head_indices(kinds: Sequence[str], kind: str) -> list[int]:
    """Return the indices of heads of the requested kind, in config order."""
    return [index for index, head_kind in enumerate(kinds) if head_kind == kind]


class Heads(nn.Module):
    """Project the trunk to Gaussian parameters and Bernoulli logits."""

    def __init__(
        self, input_width: int, kinds: Sequence[str], mixture_count: int, *, spike_count: int = 0
    ) -> None:
        super().__init__()
        self.gauss_indices = head_indices(kinds, "gauss")
        self.bern_indices = head_indices(kinds, "bern")
        self.mixture_count = mixture_count
        self.spike_count = spike_count
        if spike_count and mixture_count:
            raise ValueError("net.mdn cannot be combined with spike heads")
        fields_per_gaussian = 3 * mixture_count if mixture_count else 2
        self.lin = nn.Linear(
            input_width,
            fields_per_gaussian * len(self.gauss_indices) + len(self.bern_indices) + spike_count,
        )

    def add_store_reads(self, gauss_indices: list[int], read_width: int) -> None:
        """Give each routed Gaussian its own weights for its store's float readings."""
        store_count = len(gauss_indices)
        self.store_head_indices = gauss_indices
        self.store_read_width = read_width
        self.store_projections = nn.ModuleList(
            nn.Linear(read_width // store_count, 3 * self.mixture_count or 2, bias=False)
            for _ in gauss_indices
        )

    def _project(self, features: Tensor) -> Tensor:
        if not hasattr(self, "store_projections"):
            return self.lin(features)
        shared, reads = features.split((self.lin.in_features, self.store_read_width), -1)
        projected = self.lin(shared)
        store_count = len(self.store_head_indices)
        store_reads = reads.reshape(*reads.shape[:-1], -1, store_count)
        additions = []
        output_columns = []
        for store_index, (gauss_index, projection) in enumerate(
            zip(self.store_head_indices, self.store_projections, strict=True)
        ):
            additions.append(projection(store_reads[..., store_index]))
            if self.mixture_count:
                field_count = 3 * self.mixture_count
                output_columns.extend(
                    range(gauss_index * field_count, (gauss_index + 1) * field_count)
                )
            else:
                output_columns.extend((gauss_index, gauss_index + len(self.gauss_indices)))
        columns = torch.tensor(output_columns, device=features.device)
        return projected.index_add(-1, columns, torch.cat(additions, -1))

    def forward(self, features: Tensor) -> HeadOutputs:
        """Return float head tensors (..., head), in standardised units.

        Mixture components have shape (..., Gaussian head, component).
        The leading axes match the float input (..., trunk feature).
        """
        projected = self._project(features)
        gauss_count = len(self.gauss_indices)
        if self.mixture_count:
            mixture_width = 3 * self.mixture_count * gauss_count
            mixture = projected[..., :mixture_width].reshape(
                *projected.shape[:-1], gauss_count, 3, self.mixture_count
            )
            logits, means, raw_log_sigma = (
                mixture[..., 0, :],
                mixture[..., 1, :],
                mixture[..., 2, :],
            )
            log_sigma = raw_log_sigma.clamp(*LOG_SIGMA_RANGE)
            probability = logits.softmax(-1)
            mean = (probability * means).sum(-1)
            variance = (probability * (log_sigma.exp() ** 2 + means**2)).sum(-1) - mean**2
            return {
                "logit_pi": logits,
                "mu_m": means,
                "logsig_m_raw": raw_log_sigma,
                "logsig_m": log_sigma,
                "mu": mean,
                "logsig": 0.5 * variance.clamp_min(1e-12).log(),
                "logit": projected[..., mixture_width:],
            }
        raw_log_sigma = projected[..., gauss_count : 2 * gauss_count]
        bern_stop = 2 * gauss_count + len(self.bern_indices)
        output = {
            "mu": projected[..., :gauss_count],
            "logsig": raw_log_sigma.clamp(*LOG_SIGMA_RANGE),
            "logsig_raw": raw_log_sigma,
            "logit": projected[..., 2 * gauss_count : bern_stop],
        }
        if self.spike_count:
            output["spike_logit"] = projected[..., bern_stop:]
        return output

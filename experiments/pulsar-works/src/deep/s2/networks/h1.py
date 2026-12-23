"""H1 feature models with time filters, learned fill and next-frame decoding."""

from collections.abc import Iterable
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_attention import Attention
from deep.s2.networks.h1_parts import (
    HeadOutputs,
    Heads,
    Predictions,
    Scalers,
    head_indices,
    mlp,
    to_units,
)


class Core(nn.Module):
    """Project normalised features through the H1 MLP and its optional H2 and H5 paths."""

    def __init__(self, config: GuesserConfig) -> None:
        super().__init__()
        self.config = config
        input_width = config.n_in
        self.raw_slice = config.slices.get("F1")
        if config.h2_filters and self.raw_slice:
            self.convs = nn.ModuleList(
                nn.Conv1d(config.n_ch, config.h2_filters, kernel) for kernel in config.h2_kernels
            )
            input_width += sum(
                config.h2_filters * (config.n_raw - kernel + 1) for kernel in config.h2_kernels
            )
        else:
            self.convs = None
        self.trunk = mlp(
            (input_width,) + tuple(config.hidden), config.act, include_last_activation=True
        )
        self.heads = Heads(config.hidden[-1], config.kinds, config.mdn)
        if config.h5_summary:
            self.summary = nn.Linear(config.hidden[-1], config.h5_summary)
            gauss_count = config.kinds.count("gauss")
            decoder_width = (
                (config.n_ch if self.raw_slice else 0)
                + config.n_act
                + gauss_count
                + config.h5_summary
            )
            self.decoder = mlp((decoder_width, config.h5_hidden, config.n_next), config.act)
        else:
            self.summary = None

    def _filtered_features(self, features: Tensor) -> Iterable[Tensor]:
        if self.convs is None:
            return [features]
        raw_start, raw_stop = cast(tuple[int, int], self.raw_slice)
        frames = (
            features[..., raw_start:raw_stop]
            .reshape(-1, self.config.n_raw, self.config.n_ch)
            .transpose(1, 2)
        )
        return [features.reshape(-1, features.shape[-1])] + [
            functional.elu(convolution(frames)).flatten(1) for convolution in self.convs
        ]

    def _decode(
        self, features: Tensor, summary: Tensor, means: Tensor, actions: Tensor | None
    ) -> Tensor:
        parts = [summary, means]
        if self.raw_slice:
            raw_stop = self.raw_slice[1]
            newest = features.reshape(-1, features.shape[-1])[
                :, raw_stop - self.config.n_ch : raw_stop
            ]
            parts.insert(0, newest)
        if actions is None:
            actions = torch.zeros(summary.shape[0], self.config.n_act, device=summary.device)
        parts.insert(1, actions.reshape(summary.shape[0], -1))
        return self.decoder(torch.cat(parts, -1))

    def forward(self, features: Tensor, actions: Tensor | None = None) -> HeadOutputs:
        """Return float heads and optional summary and next frame from (sample, feature).

        Inputs and outputs are standardised. The action input is (sample, action).
        """
        hidden = self.trunk(torch.cat(tuple(self._filtered_features(features)), -1))
        output = self.heads(hidden)
        if self.summary is not None:
            summary = self.summary(hidden)
            output["summary"] = summary
            output["next"] = self._decode(features, summary, output["mu"], actions)
        return output


class Guesser(nn.Module):
    """Scale physical features and run the H1 MLP or cross-attention model."""

    def __init__(self, config: GuesserConfig) -> None:
        super().__init__()
        self.config = config
        self.sc = Scalers(config.n_in, len(config.kinds), config.n_next, config.n_act)
        self.gauss_indices = head_indices(config.kinds, "gauss")
        self.bern_indices = head_indices(config.kinds, "bern")
        if config.learned_fill:
            if not {"mask", "F1", "F2"}.issubset(config.slices):
                raise ValueError("learned_fill needs use_mask and both F1 and F2")
            mask_start, mask_stop = config.slices["mask"]
            self.fill_param = nn.Parameter(torch.zeros(mask_stop - mask_start, config.n_ch))
        self.core: Core | Attention
        if config.arch == "mlp":
            self.core = Core(config)
        elif config.arch == "attention":
            self.core = Attention(config)
        else:
            raise ValueError(config.arch)

    def normalise_features(self, features: Tensor) -> Tensor:
        """Return standardised float (sample, feature), preserving binary mask values."""
        normalised = ((features - self.sc.x_m) / self.sc.x_s).clamp(-10, 10)
        mask_slice = self.config.slices.get("mask")
        if mask_slice is not None:
            mask_start, mask_stop = mask_slice
            mask = features[:, mask_start:mask_stop]
            normalised = torch.cat(
                [normalised[:, :mask_start], mask, normalised[:, mask_stop:]], -1
            )
            if self.config.learned_fill:
                normalised = self._learned_fill(normalised, mask)
        return normalised

    def _learned_fill(self, features: Tensor, mask: Tensor) -> Tensor:
        row_start = self.config.slices["F1"][0]
        row_count = mask.shape[1]
        row_stop = row_start + row_count * self.config.n_ch
        rows = features[:, row_start:row_stop].reshape(-1, row_count, self.config.n_ch)
        mask = mask.unsqueeze(-1)
        rows = mask * rows + (1 - mask) * self.fill_param
        return torch.cat([features[:, :row_start], rows.flatten(1), features[:, row_stop:]], -1)

    def forward(self, features: Tensor, actions: Tensor | None = None) -> HeadOutputs:
        """Predict standardised float heads from float (sample, feature) in physical units."""
        normalised_actions = None if actions is None else (actions - self.sc.a_m) / self.sc.a_s
        return self.core(self.normalise_features(features), normalised_actions)

    @torch.no_grad()
    def predict(self, features: Tensor, actions: Tensor | None = None) -> Predictions:
        """Predict float (sample, head) in physical units and unitless probabilities."""
        return to_units(self, self.forward(features, actions))

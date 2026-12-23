"""Extract the screen H1 trunk inputs (before its MLP) as ridge and logistic features."""

from collections.abc import Iterator

import numpy as np
import torch

from deep.s2.networks import H1Sequence
from deep.s2.targets import HEAD_BY_NAME
from deep.standard_report.episode_source import SCREEN_HEADS, Episode, head_indices
from deep.training.preparation import Prepared, build_model
from deep.training.raw_sets import Scalers, StoreLayout, build_set_store
from deep.training.sources import packed_inputs

TRAIN_STRIDE = 4
ROW_BATCH = 2048
GAUSS = head_indices(SCREEN_HEADS, "gauss")
BERN = head_indices(SCREEN_HEADS, "bern")

type FeatureBatch = tuple[np.ndarray, np.ndarray]


class H1Features:
    """The trainer's H1 model with an empty MLP, so its output is the normalized trunk input."""

    def __init__(self, scalers: Scalers) -> None:
        self.build_inputs, input_names = packed_inputs({})
        prepared = Prepared()
        prepared.__dict__.update(
            guesses=SCREEN_HEADS,
            kinds=[HEAD_BY_NAME[head].kind for head in SCREEN_HEADS],
            names=input_names,
            device="cpu",
            ch_m=scalers.channel_mean.astype(np.float32),
            ch_s=scalers.channel_sd.astype(np.float32),
            y_m=scalers.label_mean,
            y_s=scalers.label_sd,
            base=scalers.base_rate,
        )
        model, _, _ = build_model(prepared, {"arch": "h1"})
        if not isinstance(model, H1Sequence):
            raise TypeError("The trainer did not build the requested H1Sequence")
        self.model = model
        self.model.net = torch.nn.Sequential()
        self.model.eval()
        self.layout = StoreLayout(np.arange(len(SCREEN_HEADS)), scalers.channel_mean, GAUSS, BERN)
        with torch.inference_mode():
            trunk_width = self.model.trunk(torch.zeros((1, 1, len(input_names)))).shape[-1]
        self.width = trunk_width + 1

    @torch.inference_mode()
    def rows(self, episode: Episode, ticks: np.ndarray) -> FeatureBatch:
        """Return H1 inputs and labels at the requested ticks.

        Returns
        -------
        features : ndarray
            Float32 (selected_tick_count, width); the last column is the intercept 1.
        labels : ndarray
            Float32 (selected_tick_count, screen_head_count), physical units, NaN missing.
        """
        record = episode.trainer_record()
        inputs, fill = self.build_inputs(record)
        labels = episode.get_labels(SCREEN_HEADS)
        raw_row = record, inputs, fill, labels, episode.is_supervised
        store = build_set_store([raw_row], self.layout, "cpu", is_resident=True)
        channels = store.x[: len(episode.tick_indices)][None]
        trunk_inputs = self.model.trunk(self.model.normalise_channels(channels))[0].numpy()
        features = np.ones((len(ticks), self.width), np.float32)
        features[:, :-1] = trunk_inputs[ticks]
        return features, labels[ticks]


def bounded_batches(rows: Iterator[FeatureBatch]) -> Iterator[FeatureBatch]:
    """Join episode chunks up to ROW_BATCH rows to amortize BLAS calls."""
    features, labels = [], []
    row_count = 0
    for episode_features, episode_labels in rows:
        features.append(episode_features)
        labels.append(episode_labels)
        row_count += len(episode_features)
        if row_count >= ROW_BATCH:
            yield np.concatenate(features), np.concatenate(labels)
            features, labels, row_count = [], [], 0
    if row_count:
        yield np.concatenate(features), np.concatenate(labels)

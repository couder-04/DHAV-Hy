"""Extract the screen H1 trunk inputs before its MLP."""

from collections.abc import Iterator

import numpy as np
import torch
from deep.s2.networks import H1Sequence
from deep.s2.targets import HEAD_BY_NAME
from deep.training.preparation import Prepared, build_model
from deep.training.raw_sets import Scalers, StoreLayout, build_set_store
from deep.training.sources import packed_inputs

from reference_data import SCREEN_HEADS, Episode, head_indices

TRAIN_STRIDE = 4
ROW_BATCH = 2048
GAUSS = head_indices(SCREEN_HEADS, "gauss")
BERN = head_indices(SCREEN_HEADS, "bern")


class H1Features:
    """Use the packed input builder and expose the trainer model's pre-MLP features."""

    def __init__(self, scalers: Scalers) -> None:
        self.build, names = packed_inputs({})
        prepared = Prepared()
        prepared.__dict__.update(
            guesses=SCREEN_HEADS,
            kinds=[HEAD_BY_NAME[head].kind for head in SCREEN_HEADS],
            names=names,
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
            self.width = self.model.trunk(torch.zeros((1, 1, len(names)))).shape[-1] + 1

    @torch.inference_mode()
    def rows(self, episode: Episode, ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract H1 inputs and labels at the requested ticks.

        Returns
        -------
        features : ndarray
            Float32 CPU array of shape (selected ticks, H1 width + 1),
            with a final intercept column.
        labels : ndarray
            Float32 array of shape (selected ticks, screen heads) in
            physical units, with NaN for missing labels.
        """
        record = episode.trainer_record()
        inputs, fill = self.build(record)
        labels = episode.get_labels(SCREEN_HEADS)
        raw_row = record, inputs, fill, labels, episode.mask
        store = build_set_store([raw_row], self.layout, "cpu", is_resident=True)
        channels = store.x[: len(episode.ticks)][None]
        features = self.model.trunk(self.model.normalise_channels(channels))[0].numpy()
        rows = np.ones((len(ticks), self.width), np.float32)
        rows[:, :-1] = features[ticks]
        return rows, labels[ticks]


def bounded_batches(
    rows: Iterator[tuple[np.ndarray, np.ndarray]],
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Join episode chunks up to a fixed row budget to amortize BLAS calls."""
    features, labels = [], []
    count = 0
    for episode_features, episode_labels in rows:
        features.append(episode_features)
        labels.append(episode_labels)
        count += len(episode_features)
        if count >= ROW_BATCH:
            yield np.concatenate(features), np.concatenate(labels)
            features, labels, count = [], [], 0
    if count:
        yield np.concatenate(features), np.concatenate(labels)

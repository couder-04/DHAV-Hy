"""Reading a source's sets for prepare: raw episodes, labelled guesses, scalers, a Store per set."""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deep.data import labels
from deep.s2 import features
from deep.training.label_controls import donor_indices, donor_labels, oracle_columns
from deep.training.mapped_rows import flat_array, spill_episodes
from deep.training.sources import LegacySource, PackedSource
from deep.training.store import Store, StoreRows

LOG = logging.getLogger("s2.trainer")
LABEL_SD_FLOOR = 1e-6

# One read episode: (episode dict, inputs (ticks, C) float32, fill (ticks, C) bool,
# labels (ticks, K) float32, supervised (ticks,) bool).
RawEpisode = tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class LabelSpec:
    """Which labels a run reads: the guesses and their label modes."""

    guesses: list[str]
    modes: dict | None
    event_tick_weight: float | None = None
    mmap_dir: Path | None = None


@dataclass(frozen=True)
class Scalers:
    """Channel mean / sd (float64) and label mean / sd, base rates of the yes/no heads."""

    channel_mean: np.ndarray
    channel_sd: np.ndarray
    label_mean: np.ndarray
    label_sd: np.ndarray
    base_rate: np.ndarray


@dataclass(frozen=True)
class StoreLayout:
    """How raw episodes become a store: kept guess columns, fill value, gauss / bern columns."""

    keep: np.ndarray
    channel_mean: np.ndarray
    gauss_indices: list[int]
    bern_indices: list[int]
    oracle_scaler: tuple[np.ndarray, np.ndarray] | None = None
    shuffle_seed: int | None = None
    mmap_prefix: Path | None = None


def read_sets(
    src: PackedSource | LegacySource,
    sets: tuple[str, ...],
    build: Callable,
    label_spec: "LabelSpec",
    max_len: int | None,
) -> dict[str, list[RawEpisode]]:
    """Return the raw episodes of every set (train cut to max_len ticks when set)."""
    raw = {}
    for set_name in sets:
        episodes = _read_set(src, set_name, build, label_spec, max_len)
        raw[set_name] = (
            list(episodes)
            if label_spec.mmap_dir is None
            else spill_episodes(label_spec.mmap_dir / f"{set_name}.raw", episodes)
        )
    return raw


def _read_set(
    src: PackedSource | LegacySource,
    set_name: str,
    build: Callable,
    label_spec: LabelSpec,
    max_len: int | None,
) -> Iterator[RawEpisode]:
    for episode_index in src.sets.get(set_name, []):
        episode = src.episode(set_name, episode_index)
        inputs, fill = build(episode)
        episode_labels = labels.labels(
            episode["truth"], label_spec.guesses, label_spec.modes, episode["t"], episode["world"]
        ).astype(np.float32)
        supervised = episode["ok"]
        if label_spec.event_tick_weight is not None and set_name == "train":
            # Same label windows as the targets (modes), and only the training loss is weighted.
            event_labels = labels.labels(
                episode["truth"],
                ("drop_recent", "push_recent"),
                label_spec.modes,
                time_s=episode["t"],
                world=episode["world"],
            )
            episode["loss_weight"] = np.where(
                (event_labels > 0.5).any(axis=1), label_spec.event_tick_weight, 1.0
            ).astype(np.float32)
        if set_name == "train" and max_len:
            tick_count = int(max_len)
            inputs, fill = inputs[:tick_count], fill[:tick_count]
            episode_labels, supervised = episode_labels[:tick_count], supervised[:tick_count]
            cut_fields = {
                name: episode[name][:tick_count]
                for name in ("tick", "t", "events", "loss_weight")
                if name in episode
            }
            episode = {**episode, **cut_fields}
        yield (
            episode,
            np.asarray(inputs, np.float32),
            np.asarray(fill, bool),
            episode_labels,
            np.asarray(supervised, bool),
        )


def labelled_guesses(train_rows: list[RawEpisode], guesses: list[str]) -> np.ndarray:
    """Return the indices of the guesses with a label on the supervised train rows.

    Guesses without one (older data) are dropped, as train.resolve does.
    """
    has_label = np.zeros(len(guesses), bool)
    for _, _, _, episode_labels, supervised in train_rows:
        has_label |= np.isfinite(episode_labels[supervised]).any(0)
    if not has_label.all():
        LOG.warning(
            "guesses without labels in the training episodes, dropped: %s",
            [guess for guess, has in zip(guesses, has_label, strict=True) if not has],
        )
    return np.flatnonzero(has_label)


def fit_scalers(
    train_rows: list[RawEpisode], keep: np.ndarray, channel_count: int, layout_indices: tuple
) -> Scalers:
    """Fit the scalers with float64 sums over the supervised train rows (chunked by episode).

    layout_indices: (gauss indices, bern indices) of the kept guesses. A bern head's mean is its
    base rate on the train rows.
    """
    gauss_indices, bern_indices = layout_indices
    label_count = len(keep)
    sum_x, sum_xx, count_x = (
        np.zeros(channel_count),
        np.zeros(channel_count),
        np.zeros(channel_count),
    )
    sum_y, sum_yy, count_y = np.zeros(label_count), np.zeros(label_count), np.zeros(label_count)
    for _, inputs, fill, episode_labels, supervised in train_rows:
        is_used = supervised[:, None] & ~fill & np.isfinite(inputs)
        used_inputs = np.where(is_used, inputs.astype(np.float64), 0.0)
        sum_x += used_inputs.sum(0)
        sum_xx += (used_inputs**2).sum(0)
        count_x += is_used.sum(0)
        kept_labels = episode_labels[:, keep][supervised]
        is_finite = np.isfinite(kept_labels)
        finite_labels = np.where(is_finite, kept_labels, 0.0).astype(np.float64)
        sum_y += finite_labels.sum(0)
        sum_yy += (finite_labels**2).sum(0)
        count_y += is_finite.sum(0)
    with np.errstate(all="ignore"):
        channel_mean = np.nan_to_num(sum_x / count_x)
        channel_sd = np.maximum(
            np.nan_to_num(np.sqrt(np.maximum(sum_xx / count_x - channel_mean**2, 0)), nan=1.0),
            features.MINIMUM_FEATURE_STD,
        )
        label_mean_all = np.nan_to_num(sum_y / count_y)
        label_sd_all = np.nan_to_num(
            np.sqrt(np.maximum(sum_yy / count_y - label_mean_all**2, 0)), nan=1.0
        )
    channel_sd = np.where(count_x > 0, channel_sd, 1.0)
    label_mean, label_sd = np.zeros(label_count), np.ones(label_count)
    label_mean[gauss_indices] = label_mean_all[gauss_indices]
    label_sd[gauss_indices] = np.maximum(label_sd_all[gauss_indices], LABEL_SD_FLOOR)
    if bern_indices:
        base_rate = np.nan_to_num(label_mean_all[bern_indices], nan=0.5)
    else:
        base_rate = np.zeros(0)
    return Scalers(channel_mean, channel_sd, label_mean, label_sd, base_rate)


def build_set_store(
    raw_rows: list[RawEpisode],
    layout: StoreLayout,
    device: object,
    is_resident: bool,
    *,
    is_on_device: bool = False,
) -> Store:
    """Return one set's Store: fill entries and the rows after the cut set to the channel mean.

    The store also gets per-episode label counts (cnt_g, cnt_b) and supervised ticks (n_sup).
    is_on_device (train.data_residency "all_on_device") copies even memory-mapped rows to the
    device, so the host keeps only the mapped file (page cache), not private copies.
    """
    inputs_list, labels_list, lengths, supervised_list, meta = [], [], [], [], []
    channel_mean = layout.channel_mean
    prefix = layout.mmap_prefix
    if prefix is not None:
        total = sum(len(row[1]) for row in raw_rows) + 1
        flat_inputs = flat_array(prefix.with_suffix(".inputs"), (total, len(channel_mean)))
        flat_labels = flat_array(prefix.with_suffix(".labels"), (total, len(layout.keep)))
        first = 0
    donors = (
        None if layout.shuffle_seed is None else donor_indices(len(raw_rows), layout.shuffle_seed)
    )
    for row_index, (episode, raw_inputs, fill, recipient_truth, recipient_mask) in enumerate(
        raw_rows
    ):
        sensor_mean = channel_mean[: raw_inputs.shape[1]]
        inputs = np.where(fill | ~np.isfinite(raw_inputs), sensor_mean[None], raw_inputs)
        cut = episode.get("cut", -1)
        if cut >= 0:
            inputs[cut:] = sensor_mean  # 0 after scaling from the known cut onward
        if layout.oracle_scaler is not None:
            truths = oracle_columns(recipient_truth[:, layout.keep], layout.oracle_scaler)
            inputs = np.concatenate((inputs, truths), axis=-1)
        episode_labels, supervised = recipient_truth, recipient_mask
        if donors is not None:
            _, _, _, donor_truth, donor_mask = raw_rows[donors[row_index]]
            episode_labels, supervised = donor_labels(donor_truth, donor_mask, len(inputs))
        kept_labels = episode_labels[:, layout.keep]
        kept_labels = np.where(supervised[:, None], kept_labels, np.nan).astype(np.float32)
        if prefix is None:
            inputs_list.append(inputs.astype(np.float32))
            labels_list.append(kept_labels)
        else:
            stop = first + len(inputs)
            flat_inputs[first:stop] = inputs
            flat_labels[first:stop] = kept_labels
            first = stop
        lengths.append(len(inputs))
        supervised_list.append(supervised)
        meta.append(
            dict(
                key=episode["key"],
                epi=int(episode["epi"]),
                tick=episode["tick"],
                t=episode["t"],
                events=episode["events"],
                period_s=episode.get("period_s", np.nan),
                epi_driver=episode.get("epi_driver"),
                **({"loss_weight": episode["loss_weight"]} if "loss_weight" in episode else {}),
            )
        )
    padding = channel_mean.astype(np.float32)
    if layout.oracle_scaler is not None and len(layout.keep):
        padding[-len(layout.keep) :] = 1.0
    if prefix is None:
        inputs_list.append(padding[None])
        labels_list.append(np.full((1, len(layout.keep)), np.nan, np.float32))
        flat_inputs = np.concatenate(inputs_list)
        flat_labels = np.concatenate(labels_list)
    else:
        flat_inputs[-1] = padding
        flat_labels[-1] = np.nan
    rows = StoreRows(
        [record["epi"] for record in meta],
        flat_inputs,
        flat_labels,
        supervised_list,
        lengths,
        meta,
    )
    is_mapped = prefix is not None and not is_on_device
    store = Store(rows, device, is_resident=is_resident, is_mapped=is_mapped)
    _store_counts(store, layout, prefix is not None and all(lengths))
    return store


def _store_counts(store: Store, layout: StoreLayout, by_episode: bool) -> None:
    store.n_sup = np.array([int(rows_on.sum()) for rows_on in store.sup], np.int64)
    if by_episode:
        for name, indices in (("cnt_g", layout.gauss_indices), ("cnt_b", layout.bern_indices)):
            counts = [
                np.isfinite(store.Y_host[start:stop, indices]).sum()
                for start, stop in zip(store.off[:-1], store.off[1:], strict=True)
            ]
            setattr(store, name, np.asarray(counts, dtype=np.int64 if indices else np.float64))
        return
    host_labels = store.Y_host[:-1]
    gauss_count, bern_count = layout.gauss_indices, layout.bern_indices
    finite_gauss = (
        np.isfinite(host_labels[:, gauss_count]).sum(1)
        if gauss_count
        else np.zeros(len(host_labels))
    )
    finite_bern = (
        np.isfinite(host_labels[:, bern_count]).sum(1) if bern_count else np.zeros(len(host_labels))
    )
    store.cnt_g = np.add.reduceat(finite_gauss, store.off[:-1]) if len(store) else np.zeros(0)
    store.cnt_b = np.add.reduceat(finite_bern, store.off[:-1]) if len(store) else np.zeros(0)

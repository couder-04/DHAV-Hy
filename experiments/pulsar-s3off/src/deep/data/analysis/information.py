"""Estimate mutual information between observations and training labels."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deep.data.episodes import first_bad
from deep.data.labels import use_label
from deep.data.pack.format import DERIVED_NAMES
from deep.data.pack.view import PackedView
from deep.s1.frame_layout import FRAME_SIZE
from deep.s2 import targets

STRIDE = 4  # the training feature path keeps every 4th step


CHANNELS = (
    [f"cmd_{axis}" for axis in ("vx", "vy", "wz")]
    + [f"gyro_{axis}" for axis in "xyz"]
    + [f"grav_{axis}" for axis in "xyz"]
    + [f"q_{joint}" for joint in targets.JOINT_NAMES]
    + [f"qdot_{joint}" for joint in targets.JOINT_NAMES]
    + [f"act_{joint}" for joint in targets.JOINT_NAMES]
    + ["pose_h", "pose_pitch", "pose_roll"]
)
# Catch drift between these names and the evaluator frame layout at import.
assert len(CHANNELS) == FRAME_SIZE


def _quantile_bins(first_values: NDArray, bin_count: int) -> tuple[NDArray, int]:
    """Quantile bin index 0..b-1 of each value (ties kept in one bin)."""
    edges = np.unique(np.quantile(first_values, np.linspace(0, 1, bin_count + 1)[1:-1]))
    return np.searchsorted(edges, first_values, side="right"), len(edges) + 1


def mutual_info(
    first_values: ArrayLike,
    second_values: ArrayLike,
    bin_count: int = 16,
    *,
    is_second_discrete: bool = False,
) -> float | None:
    """Estimate mutual information in nats using finite pairs.

    Use quantile bins, or class indices when the second variable is discrete.
    Apply the Miller–Madow bias correction and floor the result at zero.
    """
    first_values, second_values = np.asarray(first_values, np.float64), np.asarray(
        second_values, np.float64
    )
    is_finite = np.isfinite(first_values) & np.isfinite(second_values)
    first_values, second_values = first_values[is_finite], second_values[is_finite]
    pair_count = len(first_values)
    if pair_count < 2 * bin_count:
        return None
    first_indices, first_bin_count = _quantile_bins(first_values, bin_count)
    if is_second_discrete:
        _, second_indices = np.unique(np.round(second_values), return_inverse=True)
        second_bin_count = int(second_indices.max()) + 1
    else:
        second_indices, second_bin_count = _quantile_bins(second_values, bin_count)
    joint = (
        np.bincount(
            first_indices * second_bin_count + second_indices,
            minlength=first_bin_count * second_bin_count,
        )
        .reshape(first_bin_count, second_bin_count)
        .astype(np.float64)
    )
    joint_probability = joint / pair_count
    first_probability, second_probability = joint_probability.sum(
        1, keepdims=True
    ), joint_probability.sum(0, keepdims=True)
    is_nonzero = joint_probability > 0
    information = float(
        (
            joint_probability[is_nonzero]
            * np.log(
                joint_probability[is_nonzero] / (first_probability @ second_probability)[is_nonzero]
            )
        ).sum()
    )
    cells, populated_first, populated_second = (
        int(is_nonzero.sum()),
        int((first_probability > 0).sum()),
        int((second_probability > 0).sum()),
    )
    return max(
        0.0, information - (cells - populated_first - populated_second + 1) / (2 * pair_count)
    )


def head_label(episode: dict[str, Any], head_name: str) -> NDArray[np.float64]:
    """Return a head's training labels from recorded or derived pack arrays."""
    if head_name in ("fall_h05", "fall_h10", "push_recent"):
        return np.asarray(episode["derived"][:, DERIVED_NAMES.index(head_name)], np.float64)
    label_values = np.asarray(
        episode["truth"][:, targets.RECORDED_COLUMN_BY_NAME[head_name]], np.float64
    )
    return use_label(label_values) if head_name.startswith("use_") else label_values


def training_rows(episode: dict[str, Any], stride: int = STRIDE) -> NDArray[np.int64]:
    """Select every stride-th tick before the episode's first bad tick."""
    first_bad_tick, _ = first_bad(np.asarray(episode["truth"]))
    stop_tick = len(episode["t"]) if first_bad_tick is None else first_bad_tick
    return np.arange(0, stop_tick, stride)


@dataclass(frozen=True, kw_only=True)
class InformationOptions:
    """Sampling and histogram settings for the feature-target report."""

    channels: Sequence[int] | None = None
    stride: int = STRIDE
    max_rows: int = 200_000
    bin_count: int = 16
    seed: int = 0
    frames: str = "seen"


_DEFAULT_INFORMATION_OPTIONS = InformationOptions()


def feature_target_mi(
    view: PackedView,
    heads: Sequence[str],
    *,
    options: InformationOptions = _DEFAULT_INFORMATION_OPTIONS,
) -> dict[str, Any]:
    """Estimate channel-to-head mutual information on sampled training rows.

    Sample whole episodes with the configured seed, using rows before each cut.
    Return measured and shuffled-label scores in nats, with row and episode counts.
    """
    channel_indices = (
        list(range(FRAME_SIZE)) if options.channels is None else list(options.channels)
    )
    generator = np.random.default_rng(options.seed)
    order = generator.permutation(view.episode_indices)
    frame_blocks, label_blocks, pair_count, episode_count = [], [], 0, 0
    for episode_index in order:
        episode = view.episode(episode_index, names=(options.frames, "truth", "derived", "t"))
        kept_ticks = training_rows(episode, options.stride)
        if not len(kept_ticks):
            continue
        frame_blocks.append(
            np.asarray(episode[options.frames][kept_ticks][:, channel_indices], np.float64)
        )
        label_blocks.append(
            np.stack([head_label(episode, head_name)[kept_ticks] for head_name in heads], 1)
        )
        pair_count += len(kept_ticks)
        episode_count += 1
        if pair_count >= options.max_rows:
            break
    if not frame_blocks:
        return {"_rows": 0, "_episodes": 0}
    frame_blocks, label_blocks = np.concatenate(frame_blocks), np.concatenate(label_blocks)
    report: dict[str, Any] = {"_rows": int(len(frame_blocks)), "_episodes": episode_count}
    for head_index, head_name in enumerate(heads):
        is_discrete = (
            head_name in targets.HEAD_BY_NAME and targets.HEAD_BY_NAME[head_name].kind == "bern"
        )
        shuffled_label = np.roll(label_blocks[:, head_index], len(label_blocks) // 2)
        report[head_name] = {
            CHANNELS[channel_index]: dict(
                mi=mutual_info(
                    frame_blocks[:, column_index],
                    label_blocks[:, head_index],
                    options.bin_count,
                    is_second_discrete=is_discrete,
                ),
                mi_null=mutual_info(
                    frame_blocks[:, column_index],
                    shuffled_label,
                    options.bin_count,
                    is_second_discrete=is_discrete,
                ),
            )
            for column_index, channel_index in enumerate(channel_indices)
        }
    return report

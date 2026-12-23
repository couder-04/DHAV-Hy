"""Summarize training label quality from a packed view."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.analysis.coverage import command_entropy, coverage
from deep.data.analysis.information import (
    STRIDE,
    InformationOptions,
    feature_target_mi,
    head_label,
    training_rows,
)
from deep.data.analysis.statistics import ACF, LAGS, distribution, icc
from deep.data.episodes import first_bad
from deep.data.pack.view import PackedView
from deep.s2 import targets


def summary(
    view: PackedView,
    heads: Sequence[str] | None = None,
    *,
    mi_rows: int = 100_000,
    mi_heads: Sequence[str] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarize label distributions, episode dependence and world coverage.

    Include command entropy and the five most informative channels per MI head.
    """
    heads = list(heads or (targets.DEFAULT_GUESSES + targets.FALL_HEAD_NAMES))
    gaussian_heads = [
        head_name for head_name in heads if targets.HEAD_BY_NAME[head_name].kind == "gauss"
    ]
    acf = ACF(len(gaussian_heads))
    label_blocks: dict[str, list[NDArray]] = {head_name: [] for head_name in heads}
    episode_blocks, command_blocks = [], []
    for episode in view.episodes(names=("seen", "truth", "derived", "t")):
        kept_ticks = training_rows(episode)
        first_bad_tick, _ = first_bad(np.asarray(episode["truth"]))
        stop_tick = len(episode["t"]) if first_bad_tick is None else first_bad_tick
        for head_name in heads:
            label_blocks[head_name].append(head_label(episode, head_name)[kept_ticks])
        episode_blocks.append(np.full(len(kept_ticks), episode["e"]))
        command_blocks.append(np.asarray(episode["seen"][kept_ticks, 0:3], np.float64))
        if gaussian_heads and stop_tick > 1:
            acf.add(
                np.stack(
                    [head_label(episode, head_name)[:stop_tick] for head_name in gaussian_heads], 1
                )
            )
    episode_ids = np.concatenate(episode_blocks) if episode_blocks else np.zeros(0, int)
    correlations, correlation_ticks = acf.result()
    report: dict[str, Any] = dict(
        rows=int(len(episode_ids)), episodes=len(view), stride=STRIDE, lags=LAGS.tolist(), labels={}
    )
    for head_name in heads:
        label_values = (
            np.concatenate(label_blocks[head_name]) if label_blocks[head_name] else np.zeros(0)
        )
        distribution_report = distribution(label_values, targets.HEAD_BY_NAME[head_name].kind)
        if targets.HEAD_BY_NAME[head_name].kind == "gauss":
            distribution_report.update(icc(label_values, episode_ids))
            gaussian_index = gaussian_heads.index(head_name)
            distribution_report.update(
                acf=correlations[:, gaussian_index].tolist(),
                tau_steps=correlation_ticks[gaussian_index],
            )
        report["labels"][head_name] = distribution_report
    commands = np.concatenate(command_blocks) if command_blocks else np.zeros((0, 3))
    report["command_entropy"] = command_entropy(commands)
    report["coverage"] = coverage(
        np.asarray(view.arrays["world"][view.episode_indices]), view.world_names
    )
    information_report = feature_target_mi(
        view, list(mi_heads or heads), options=InformationOptions(max_rows=mi_rows, seed=seed)
    )
    report["mi_top"] = _rank_information(information_report)
    report["mi_rows"] = information_report.get("_rows", 0)
    return report


def _rank_information(information_report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    top = {}
    for head_name, channel_report in information_report.items():
        if head_name.startswith("_"):
            continue
        ranked = sorted(
            (
                (statistics["mi"] - (statistics["mi_null"] or 0.0), channel, statistics)
                for channel, statistics in channel_report.items()
                if statistics["mi"] is not None
            ),
            reverse=True,
        )[:5]
        top[head_name] = [
            dict(channel=channel, mi=statistics["mi"], mi_null=statistics["mi_null"])
            for _, channel, statistics in ranked
        ]
    return top

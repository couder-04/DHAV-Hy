"""Build training head masks from packed check results."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from deep.data.analysis.information import head_label
from deep.data.pack.view import PackedView
from deep.s2 import targets

HEADS = list(targets.DEFAULT_GUESSES) + list(targets.FALL_HEAD_NAMES)


def head_masks(
    view: PackedView,
    report: Mapping[str, Any],
    filter_values: Mapping[str, Any],
    heads: Sequence[str] = HEADS,
) -> list[dict[str, str]]:
    """masks.json entries for heads that fail a data check (scope HEAD, task D1)."""
    masks: list[dict[str, str]] = []

    def add(head_name: str, check: str, reason: str) -> None:
        masks.append(dict(scope="HEAD", head=head_name, task="D1", check=check, reason=reason))

    for head_name in report["L2.2"]["failed"]:
        if head_name in heads:
            failure = report["L2.2"]["labels"][head_name]
            add(
                head_name,
                "L2.2",
                f"label differs from its world rule in {failure['bad']} of "
                f"{failure['episodes']} episodes "
                f"(max error {failure['max_err']:.3g}, e.g. {failure['worst']})",
            )
    for head_name in report["L2.4"]["inf_labels"]:
        if head_name in heads:
            add(
                head_name,
                "L2.4",
                f"inf before the cut in {report['L2.4']['inf_labels'][head_name]} episodes",
            )
    train_rows = filter_values["train_rows"]
    label_statistics = {
        head_name: [0, 0, 0.0, 0.0] for head_name in heads
    }  # finite, positive, sum, sum of squares
    for episode_index in view.episode_indices:
        start_row, stop_row = int(view.offsets[episode_index]), int(view.offsets[episode_index + 1])
        use_rows = train_rows[start_row:stop_row]
        if not use_rows.any():
            continue
        episode = view.episode(episode_index, names=("truth", "derived", "t"))
        for head_name in heads:
            label_values = head_label(episode, head_name)[use_rows]
            label_values = label_values[np.isfinite(label_values)]
            totals = label_statistics[head_name]
            totals[0] += len(label_values)
            totals[1] += int((label_values > 0.5).sum())
            totals[2] += float(label_values.sum())
            totals[3] += float((label_values**2).sum())
    for head_name, (count, positives, value_sum, squared_sum) in label_statistics.items():
        kind = targets.HEAD_BY_NAME_WITH_OPTIONAL[head_name].kind
        if count == 0:
            add(head_name, "train_rows", "never finite on the training rows (not recorded?)")
        elif kind == "bern" and positives == 0:
            add(head_name, "train_rows", f"no positive on {count} training rows")
        elif kind == "gauss" and squared_sum / count - (value_sum / count) ** 2 <= 1e-12 * max(
            1.0, (value_sum / count) ** 2
        ):
            add(head_name, "train_rows", f"constant on {count} training rows")
    return masks

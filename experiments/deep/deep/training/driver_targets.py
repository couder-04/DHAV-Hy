"""Training driver ids and the per-real-tick cross-entropy objective."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional


def driver_classes(metadata: list[dict]) -> dict[int, int]:
    """Map packed training driver IDs to dense classifier indices."""
    drivers = {record.get("epi_driver") for record in metadata}
    if None in drivers or not drivers:
        raise ValueError("train.driver_adversary requires packed epi_driver values")
    return {driver: index for index, driver in enumerate(sorted(drivers))}


def driver_targets(
    metadata: list[dict], members: np.ndarray, classes: dict[int, int]
) -> np.ndarray:
    """Return int64 (episode,) classifier indices in episode-batch order."""
    return np.array([classes[metadata[member]["epi_driver"]] for member in members], dtype=np.int64)


def driver_loss(logits: Tensor, targets: Tensor, tick_count: int) -> Tensor:
    """Return the float32 CE sum for real ticks divided by the logical batch's tick count."""
    return (
        functional.cross_entropy(
            logits.flatten(0, -2).float(), targets.flatten(), ignore_index=-1, reduction="sum"
        )
        / tick_count
    )


def padded_targets(classes: Tensor, lengths: Tensor, ticks: int) -> Tensor:
    """Return int64 (episode, tick) driver indices, with -1 on padded ticks."""
    real_ticks = torch.arange(ticks, device=classes.device) < lengths.unsqueeze(-1)
    return torch.where(real_ticks, classes.unsqueeze(-1), -1)

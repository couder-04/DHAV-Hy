"""Learning-rate schedule and the number of updates of a run."""

import math
from typing import Any


def lr_at(
    update: int, update_count: int, lr: float, warmup: float = 0.05, end: float = 0.05
) -> float:
    """Return the learning rate of one update.

    Linear warm-up over round(warmup x update_count) updates (at least 1), then a cosine from lr
    down to end x lr.
    """
    warmup_updates = max(1, int(round(warmup * update_count)))
    if update < warmup_updates:
        return lr * (update + 1) / warmup_updates
    progress = (update - warmup_updates) / max(1, update_count - warmup_updates)
    return lr * (end + (1 - end) * 0.5 * (1 + math.cos(math.pi * progress)))


def n_updates(train_settings: dict[str, Any], train_episode_count: int) -> int:
    """Return the fixed update budget: `updates`, or `passes` over the train episodes."""
    if train_settings["updates"]:
        return int(train_settings["updates"])
    if train_settings["passes"]:
        episodes_seen = train_settings["passes"] * train_episode_count
        return int(math.ceil(episodes_seen / train_settings["batch_episodes"]))
    raise ValueError(
        "train needs `updates` (or `passes`): the budget is fixed, the same for every arm"
    )

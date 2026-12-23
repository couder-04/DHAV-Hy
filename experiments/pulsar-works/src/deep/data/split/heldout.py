"""Select the held-out driver using the recorded fall rates."""

from collections import Counter
from collections.abc import Collection, Mapping

# This description is part of the persisted split hash.
HELDOUT_RULE = (
    "among drivers whose gait family has >= 2 drivers: the median fall rate (sort by fall rate, "
    "then name; index (n - 1) // 2); fall = the first bad step is a fall flag (dataset.first_bad)"
)


def heldout_driver(
    statistics: Mapping[str, tuple[int, int]], family_by_driver: Mapping[str, str]
) -> str:
    """Select the lower median fall rate among drivers in represented families."""
    missing = sorted(set(statistics) - set(family_by_driver))
    if missing:
        raise ValueError(
            f"gait_family has no family for drivers {missing} (the family map is the user's)"
        )
    family_sizes = Counter(family_by_driver[name] for name in statistics)
    candidates = sorted(
        (fall_count / max(episode_count, 1), name)
        for name, (episode_count, fall_count) in statistics.items()
        if family_sizes[family_by_driver[name]] >= 2
    )
    if not candidates:
        raise ValueError(
            "no gait family has >= 2 drivers: the held-out driver rule has no candidate"
        )
    return candidates[(len(candidates) - 1) // 2][1]


SECOND_HELDOUT_RULE = (
    "Q9 / D109 [WA]: the training driver with the fewest training episodes (ties by name), "
    "excluding the first held-out driver and the never-held-out drivers"
)


def second_heldout_candidates(
    training_counts: Mapping[str, int], excluded: Collection[str]
) -> list[str]:
    """Return training drivers ordered by (training episodes, name), the Q9 pick first."""
    return [
        name
        for count, name in sorted((count, name) for name, count in training_counts.items())
        if name not in excluded and count > 0
    ]

"""Round 4 on the existing round-3 data (user, 1 Dec: start S2 training without new data).

Reference: the round-3 designs N1-N4 x seeds 0-2 with the round-3 guesses (no C2 heads: the
round-3 pack has no drop / push size labels) and C3 only when switched on (D109 Q2: decided
after the floor diagnostic), on a NEW split of the same episodes holding out a second driver
(D109 Q9). Arms on N1 x 3 seeds against that reference: S2-3, S2-5a/b, S2-4a, and S2-2 only
when the pack carries the grip-change labels rebuilt offline.
S2-4b needs full-rate measurements beyond the stored policy-rate frames.
C2 drop heights can be recovered, but the label floors and push schedule are unavailable.
C4, S2-1, S2-6 and S2-4c need new data.
"""

from dataclasses import dataclass
from typing import Any

from deep.experiments import round3
from deep.experiments.round4 import (
    ARM_DESIGN,
    C3_FRACTION_ONLY_HEADS,
    GRIP_CHANGE_GUESSES,
    SEEDS,
    Round4Values,
    _arm_changes,
    _config,
)

OLD_PREFIX = "r4o"
OLD_DATA_ARMS = ("S2-3", "S2-5a", "S2-5b", "S2-4a")
GRIP_CHANGE_ARM = "S2-2"


@dataclass(frozen=True)
class OldDataOptions:
    """Switches of the old-data plan.

    ``is_c3_enabled``: the fraction-only sigma floors of C3 (off by default,
    D109 Q2). ``has_grip_change_labels``: the pack holds the offline
    grip-change labels, so S2-2 runs.
    """

    is_c3_enabled: bool = False
    has_grip_change_labels: bool = False


def _old_config(
    run_name: str, values: Round4Values, run_seed: int, change: dict | None, *, design: str
) -> dict[str, Any]:
    config = _config(run_name, design, run_seed, values, change)
    guesses = list(round3.GUESSES)
    if change is not None and "guesses" in change:
        guesses += list(GRIP_CHANGE_GUESSES)
    config["guesses"] = guesses
    return config


def _without_c3(config: dict[str, Any]) -> dict[str, Any]:
    config["net"].pop("sigma_floor_fraction_only_heads", None)
    return config


def old_data_configs(values: Round4Values, options: OldDataOptions) -> list[dict[str, Any]]:
    """Return the old-data reference (seed-major) and then the N1 arms."""
    arms = OLD_DATA_ARMS + ((GRIP_CHANGE_ARM,) if options.has_grip_change_labels else ())
    changes = _arm_changes(values, tuple(round3.GUESSES))
    configs = [
        _old_config(f"{OLD_PREFIX}_{design}_s{seed}", values, seed, None, design=design)
        for seed in SEEDS
        for design, _, _ in round3.CANDIDATES
    ]
    configs += [
        _old_config(
            f"{OLD_PREFIX}_{ARM_DESIGN}_{arm}_s{seed}",
            values,
            seed,
            changes[arm],
            design=ARM_DESIGN,
        )
        for arm in arms
        for seed in SEEDS
    ]
    if options.is_c3_enabled:
        for config in configs:
            config["net"]["sigma_floor_fraction_only_heads"] = list(C3_FRACTION_ONLY_HEADS)
        return configs
    return [_without_c3(config) for config in configs]


def old_data_cohort_configs(
    values: Round4Values, options: OldDataOptions, source: str
) -> list[dict[str, Any]]:
    """Change only the cohort, retaining the old-data training and label baseline."""
    designs = round3.CANDIDATES if source == "C4" else round3.CANDIDATES[:1]
    configs = [
        _old_config(f"{OLD_PREFIX}_{design}_{source}_s{seed}", values, seed, None, design=design)
        for seed in SEEDS
        for design, _, _ in designs
    ]
    if options.is_c3_enabled:
        for config in configs:
            config["net"]["sigma_floor_fraction_only_heads"] = list(C3_FRACTION_ONLY_HEADS)
        return configs
    return [_without_c3(config) for config in configs]


def is_reference(run_name: str) -> bool:
    """Return whether an old-data run is a reference run (the rest are arms)."""
    return run_name.count("_") == 2

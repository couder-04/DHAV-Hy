"""Group episodes by world identity and assign groups by hash."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from deep.data.split.keys import sha

SPLIT_VERSION = "sp-2026-11-25"


def world_groups(records: Sequence[dict[str, Any]]) -> list[str]:
    """Group episodes transitively by equal world seeds or parameter rows."""
    parents = list(range(len(records)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first_by_tag = {}
    for index, record in enumerate(records):
        tags = [("world", record["world"])]
        if record["seed"] is not None:
            tags.insert(0, ("seed", int(record["seed"])))
        for tag in tags:
            previous_index = first_by_tag.setdefault(tag, index)
            current_root, previous_root = root(index), root(previous_index)
            if current_root != previous_root:
                parents[current_root] = previous_root
    keys_by_root: dict[int, list[str]] = {}
    for index, record in enumerate(records):
        keys_by_root.setdefault(root(index), []).append(record["key"])
    group_by_key = {}
    for keys in keys_by_root.values():
        # The hash keeps the group stable without exposing a sealed key.
        group = sha("group:" + min(keys))[:16]
        group_by_key.update(dict.fromkeys(keys, group))
    return [group_by_key[record["key"]] for record in records]


@dataclass(frozen=True)
class GroupPlacement:
    """Cumulative set fractions and deterministic hash inputs."""

    fractions: Sequence[float]
    sets: Sequence[str]
    seed: int
    salt: str


def place_groups(
    group_ids: Sequence[str], sizes: Mapping[str, int], placement: GroupPlacement
) -> dict[str, str]:
    """Assign world groups by the cumulative episode count in hash order."""
    order = sorted(
        group_ids,
        key=lambda group: sha(f"{SPLIT_VERSION}:{placement.seed}:{placement.salt}:{group}"),
    )
    edges = np.cumsum(placement.fractions) * sum(sizes[group] for group in group_ids)
    assigned, episode_count = {}, 0
    for group in order:
        index = int(np.searchsorted(edges, episode_count, side="right"))
        assigned[group] = placement.sets[min(index, len(placement.sets) - 1)]
        episode_count += sizes[group]
    return assigned


def split_episode_ids(
    episode_ids: ArrayLike, seed: int = 0, frac: Sequence[float] = (0.64, 0.16, 0.20)
) -> dict[str, set[int]]:
    """Shuffle individual episode IDs into the Phase 1 sets."""
    unique_ids = np.unique(episode_ids)
    generator = np.random.default_rng(seed)
    generator.shuffle(unique_ids)
    validation_start = int(frac[0] * len(unique_ids))
    test_start = int((frac[0] + frac[1]) * len(unique_ids))
    return {
        "train": set(unique_ids[:validation_start].tolist()),
        "val": set(unique_ids[validation_start:test_start].tolist()),
        "test": set(unique_ids[test_start:].tolist()),
    }

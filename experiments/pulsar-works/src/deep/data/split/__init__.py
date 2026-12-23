"""Group collect folders into a reproducible split with sealed test keys.

Inputs are collect directories and a driver-to-gait map. Outputs are a
split manifest and in-memory set indices. The public API uses functions.

Examples
--------
>>> manifest = make_split(directories, path, gait_family=driver_families)
>>> partition = load_split(path)
>>> set_name = set_of(partition, episode_key)
"""

from deep.data.split.builder import (
    SETS,
    SplitOptions,
    build,
    check_split,
    load_split,
    make_split,
    set_of,
    training_driver_counts,
)
from deep.data.split.groups import split_episode_ids
from deep.data.split.keys import (
    driver_name,
    fingerprint,
    folder_meta,
    folder_names,
    iter_episodes,
    key_hash,
    map_truth,
    parts,
    scan,
    truth_cols,
)

__all__ = [
    "SETS",
    "SplitOptions",
    "build",
    "check_split",
    "driver_name",
    "fingerprint",
    "folder_meta",
    "folder_names",
    "iter_episodes",
    "key_hash",
    "load_split",
    "make_split",
    "map_truth",
    "parts",
    "scan",
    "set_of",
    "split_episode_ids",
    "training_driver_counts",
    "truth_cols",
]

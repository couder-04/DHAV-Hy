"""Prepare collect output for Stage 2 training and analysis.

Inputs are collect directories containing episode metadata and arrays.
The data modules build reproducible splits, pack manifests and sealed
test shards, check episode quality, and construct training arrays.
Data holds recorded arrays, Bundle holds sampled features and targets,
and PackWriter and PackedView handle the on-disk pack.

Examples
--------
>>> from deep.data import episodes, pack
>>> data = episodes.load(collect_directories)
>>> view = pack.open_packed(pack_directory, sets="train")
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deep.data import (
        analysis,
        bundles,
        cleaning,
        collection,
        episodes,
        labels,
        pack,
        sequence_bundles,
        split,
    )

__all__ = [
    "analysis",
    "bundles",
    "cleaning",
    "collection",
    "episodes",
    "labels",
    "pack",
    "sequence_bundles",
    "split",
]

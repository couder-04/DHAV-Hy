"""Feature bundles of the legacy path, cached on disk by content key."""

import fcntl
import logging
import os
import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from deep.data import bundles, episodes, labels
from deep.training.legacy.run_inputs import BundleRequest

LOG = logging.getLogger("s2.train")


class _BundleUnpickler(pickle.Unpickler):
    """Resolve feature-cache records written before the data module split."""

    def find_class(self, module: str, name: str) -> type:
        """Map the original bundle class and delegate all other globals."""
        if (module, name) == ("deep.data.dataset", "Bundle"):
            return bundles.Bundle
        return super().find_class(module, name)


def features(
    data: Any,  # noqa: ANN401 - the loaded episodes
    request: BundleRequest,
    ids: Iterable[int],
    dirs: list[str] | None = None,
) -> bundles.Bundle:
    """Build features or read them from the cache set by S2_FEATURE_CACHE.

    Runs that differ only in seed or model share the bundle. The first run builds it under a lock.
    The key covers data files, the loader version and the settings that shape the bundle.
    """
    fc, guesses, modes, stats = request.fc, request.guesses, request.modes, request.stats
    options = bundles.BundleOptions(modes=modes, statistics=stats)
    root = os.environ.get("S2_FEATURE_CACHE")
    if not root or dirs is None:
        return bundles.features(data, fc, guesses, ids, options=options)
    if episodes.cache_key(dirs)[:16] != data.digest:  # the key must name the bytes this run loaded
        raise RuntimeError(
            f"data on disk changed since it was loaded ({data.digest}): the cache key would lie"
        )
    key = episodes.cache_key(
        dirs,
        {
            "fc": fc.to_dict(),
            "guesses": list(guesses),
            "modes": modes,
            "use": [labels.USE_UNDEFINED, labels.USE_CLIP],
            "ids": sorted(int(index) for index in ids),
            "stats": None if stats is None else stats.to_dict(),
        },
    )
    path = Path(root) / f"{key[:24]}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if path.exists():
            LOG.info("features from cache %s", path.name)
            with path.open("rb") as cache_file:
                return _BundleUnpickler(cache_file).load()
        bundle = bundles.features(data, fc, guesses, ids, options=options)
        temporary_path = path.with_suffix(".tmp")
        with temporary_path.open("wb") as cache_file:
            pickle.dump(bundle, cache_file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.rename(path)
        LOG.info("features built and cached %s", path.name)
        return bundle

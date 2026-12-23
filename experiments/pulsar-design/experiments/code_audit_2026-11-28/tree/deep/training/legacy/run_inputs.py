"""What one legacy run reads: its config, features, guesses, data, split; the feature bundles."""

from dataclasses import dataclass
from typing import Any

from deep.data import bundles
from deep.s1.fills import FillStatistics


@dataclass(frozen=True)
class LegacyRun:
    """One train.py run on Phase 1 collect folders.

    cfg: the run config; fc: the bundle FeatureConfig; guesses: the resolved guesses; data: the
    loaded episodes; sp: {split: episode ids}; dirs: the collect folders (cache key); is_final:
    the test split is open (--final).
    """

    cfg: dict[str, Any]
    fc: bundles.FeatureConfig
    guesses: list[str]
    data: Any
    sp: dict[str, set]
    dirs: list[str] | None = None
    is_final: bool = False

    @property
    def score_splits(self) -> tuple[str, ...]:
        """Return the scored splits: val, and test with --final."""
        return ("val", "test") if self.is_final else ("val",)


@dataclass(frozen=True)
class BundleRequest:
    """What shapes a feature bundle: features, guesses, label modes, fill statistics."""

    fc: bundles.FeatureConfig
    guesses: list[str]
    modes: dict | None = None
    stats: FillStatistics | None = None


def run_bundles(run: LegacyRun) -> tuple[FillStatistics | None, dict[str, Any]]:
    """Return (fill statistics, {split: feature bundle}) for train and the scored splits.

    Fill statistics come from the train episodes for the random and zero_after_norm fills.
    """
    # feature_cache imports the bundles module only; imported here to keep this module light.
    from deep.training.legacy.feature_cache import features  # noqa: PLC0415

    fc = run.fc
    is_filled = fc.fill in ("random", "zero_after_norm")
    stats = bundles.fill_stats(run.data, fc, run.sp["train"]) if is_filled else None
    request = BundleRequest(fc, run.guesses, run.cfg.get("modes"), stats)
    feature_bundles = {
        split: features(run.data, request, run.sp[split], run.dirs)
        for split in ("train",) + run.score_splits
    }
    return stats, feature_bundles

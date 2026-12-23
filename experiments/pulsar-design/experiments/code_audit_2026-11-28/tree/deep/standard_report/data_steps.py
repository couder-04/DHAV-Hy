"""The report steps that read only collect data and the split (no run folder).

Ridge is the heavy step: it holds one float64 Gram matrix per mask group per
worker plus a memory-mapped logistic sample of at most 300,000 rows.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from deep.standard_report.episode_source import EpisodeSource
from deep.standard_report.hand_stores import write_hand_stores
from deep.standard_report.kinematic import write_kinematic
from deep.standard_report.label_stats import write_label_stats
from deep.standard_report.priors import write_priors
from deep.standard_report.ridge import write_ridge


@dataclass(frozen=True)
class DataStepOptions:
    """Options shared by the data steps.

    Attributes
    ----------
    worker_count : int
        Spawned processes for the ridge Gram accumulation.
    has_episode_table : bool
        Also write label_stats_episodes.csv (one row per episode).
    """

    worker_count: int = 4
    has_episode_table: bool = True


def _priors(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_priors(source, out_dir)


def _label_stats(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_label_stats(source, out_dir, include_episodes=options.has_episode_table)


def _kinematic(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_kinematic(source, out_dir)


def _hand_stores(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_hand_stores(source, out_dir)


def _ridge(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_ridge(source, out_dir, worker_count=options.worker_count)


DataStep = Callable[[EpisodeSource, Path, DataStepOptions], None]

DATA_STEPS: dict[str, DataStep] = {
    "priors": _priors,
    "label_stats": _label_stats,
    "kinematic": _kinematic,
    "hand_stores": _hand_stores,
    "ridge": _ridge,
}

# Table files each data step writes, used by check_reference to know what to diff.
DATA_STEP_TABLES: dict[str, tuple[str, ...]] = {
    "priors": ("priors.csv",),
    "label_stats": ("label_stats.csv", "label_stats_episodes.csv"),
    "kinematic": ("kinematic_baselines.csv",),
    "hand_stores": ("hand_stores.csv",),
    "ridge": ("ridge_baseline.csv",),
}


def run_data_steps(
    source: EpisodeSource, out_dir: Path, step_names: list[str], options: DataStepOptions
) -> None:
    """Run the named data steps in the given order, writing their tables into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for step_name in step_names:
        DATA_STEPS[step_name](source, out_dir, options)

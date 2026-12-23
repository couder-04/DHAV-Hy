"""Stream legacy checkpoint rows and verify trainer calibration and fit gain."""

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from deep.standard_report.checkpoint_calibration import (
    Calibration,
    compare,
    fit_gain,
    fit_keys,
    fit_totals_by_prior,
)
from deep.standard_report.episode_source import FIT_SET, Episode, EpisodeSource
from deep.standard_report.prediction_rows import HeadRows
from deep.standard_report.repredict import CheckpointRun, batches
from deep.training.prediction import PRED_SETS

VALIDATION_SETS = (FIT_SET, *PRED_SETS)


@dataclass
class CheckpointScoring:
    """Hold only fit-subset episodes and additive validation statistics."""

    source: EpisodeSource
    checkpoint: CheckpointRun
    is_floor_counted: bool = False
    is_independent_fit_prior: bool = False
    counts: dict = field(init=False)
    diagnostics: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize observed validation counts."""
        self.counts = {name: {"episodes": 0, "rows": 0} for name in VALIDATION_SETS}

    def rows(self, missing_sets: set[str]) -> Iterator[HeadRows]:
        """Feed requested scored sets and compute the checkpoint diagnostics."""
        run = self.checkpoint
        calibration = Calibration(run, is_floor_counted=self.is_floor_counted)
        selected = set(fit_keys(self.source.manifest["set_of"]))
        subset = []
        size = run.batch_size(run.options.batch_size)
        for batch_index, batch in enumerate(batches(self.source.episodes(VALIDATION_SETS), size)):
            if batch_index == 0:
                run.verify_forward(batch[:4])
            subset.extend(_fit_episode(episode) for episode in batch if episode.key in selected)
            should_score = any(episode.set_name in missing_sets for episode in batch)
            for rows in run.predict(batch, is_scoring=should_score):
                split = rows.episode.set_name
                self.counts[split]["episodes"] += 1
                self.counts[split]["rows"] += len(rows.ticks)
                calibration.add(rows)
                if split in missing_sets:
                    yield rows
        self._finish(calibration, subset, selected)

    def _finish(self, calibration: Calibration, subset: list[Episode], keys: set[str]) -> None:
        run = self.checkpoint
        by_prior = fit_totals_by_prior(
            run, subset, is_independent_prior=self.is_independent_fit_prior
        )
        totals = by_prior["trainer"]
        local = calibration.report()
        self.diagnostics = {
            "counts": self.counts,
            "calibration": local,
            "fit_gain": fit_gain(run, totals),
            "fit_totals": totals.tolist(),
            "fit_keys": [episode.key for episode in subset],
        }
        if self.is_independent_fit_prior:
            # Q14: the gain against the independent prior; the trainer-prior gain stays,
            # labelled, so the change is visible (and is what the trainer's log is checked on).
            independent = by_prior["independent"]
            self.diagnostics["fit_gain_trainer_prior"] = self.diagnostics["fit_gain"]
            self.diagnostics["fit_gain"] = fit_gain(run, independent)
            self.diagnostics["fit_totals_independent_prior"] = independent.tolist()
            self.diagnostics["fit_prior"] = "independent --prior scalers (Q14)"
        if self.is_floor_counted:
            self.diagnostics["sigma_floor"] = calibration.floor_report()
        if run.options.best_checkpoint is not None:
            self.diagnostics["checkpoint"] = run.options.best_checkpoint
            self.diagnostics["checkpoint_update"] = run.checkpoint_update
            self.diagnostics["round3_logged_fit_gain_trainer_prior"] = run.last_metrics.get(
                "head_gain"
            )
        if self.source.is_full:
            if keys != {episode.key for episode in subset}:
                raise ValueError(f"{run.name}: could not recover the trainer's fit subset")
            if run.options.best_checkpoint is None:
                self._verify(local)
        else:
            self.diagnostics["comparisons"] = {"status": "partial split"}

    def _verify(self, calibration: dict) -> None:
        run = self.checkpoint
        comparisons = {}
        comparisons["calibration"], errors = compare(calibration, run.calibration)
        if errors:
            raise ValueError(f"{run.name}: calibration mismatch: {errors[:10]}")
        if run.last_metrics["update"] == run.done["updates"]:
            trainer_gain = self.diagnostics.get(
                "fit_gain_trainer_prior", self.diagnostics["fit_gain"]
            )
            comparisons["fit_gain"], errors = compare(
                trainer_gain, run.last_metrics["head_gain"], gain=True
            )
            if errors:
                raise ValueError(f"{run.name}: fit gain mismatch: {errors[:10]}")
        else:
            comparisons["fit_gain"] = {"status": "last metrics update differs from checkpoint"}
        self.diagnostics["comparisons"] = comparisons


def _fit_episode(episode: Episode) -> Episode:
    """Detach retained frame and label arrays from the source shard."""
    from dataclasses import replace  # noqa: PLC0415

    raw = {**episode.raw}
    for name in ("seen", "truth"):
        raw[name] = np.array(raw[name], copy=True)
    return replace(episode, raw=raw)

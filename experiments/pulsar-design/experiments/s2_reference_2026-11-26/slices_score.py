"""Reduce Step 4 tick predictions to episode sums and sliced scores."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from reference_output import write_csv, write_summary
from step4_bootstrap import DRAWS, interval_columns, ratio, weights
from step4_precision_recall import PrecisionRecall
from step4_slices import COMMON_SLICES, FIRST_EVENTS, cells, common_masks, tick_slices

if TYPE_CHECKING:
    from repredict import HeadRows, Run

SUM_FIELDS = (
    "count",
    "model_loss",
    "prior_loss",
    "squared_error",
    "label_sum",
    "label_square_sum",
    "covered_count",
)


class SliceScorer:
    """Retain additive metrics per episode and Bernoulli data for PR-AUC."""

    def __init__(self, run: "Run") -> None:
        self.run = run
        self.cells = cells(run.guesses)
        self.keys: list[str] = []
        self.moments: list[np.ndarray] = []
        self.ranking = PrecisionRecall(run)
        self.common_columns = np.array(
            [index for index, cell in enumerate(self.cells) if cell.family != "first_event"]
        )
        self.first_event_columns = [
            (index, cell) for index, cell in enumerate(self.cells) if cell.family == "first_event"
        ]

    def add(self, rows: "HeadRows") -> None:
        """Reduce one episode's sufficient statistics in checkpoint guess order."""
        codes, events = tick_slices(rows.episode, rows.ticks)
        self.keys.append(rows.episode.raw["key"])
        self.ranking.add(rows, codes)
        valid = np.isfinite(rows.values)
        tick_totals = self._tick_totals(rows, valid)
        grouped = common_masks(codes).astype(np.float64) @ tick_totals.reshape(
            len(rows.ticks), len(self.run.guesses) * len(SUM_FIELDS)
        )
        grouped = grouped.reshape(len(COMMON_SLICES), len(self.run.guesses), len(SUM_FIELDS))
        moments = np.zeros((len(self.cells), len(SUM_FIELDS)))
        moments[self.common_columns] = grouped.transpose((1, 0, 2)).reshape(-1, len(SUM_FIELDS))
        event_codes = {"before": 0, "after": 1, "no_event": 2}
        for index, cell in self.first_event_columns:
            if cell.name == "none":
                moments[index] = grouped[0, cell.head_index]
            else:
                selected = events[FIRST_EVENTS[cell.head]] == event_codes[cell.name]
                moments[index] = tick_totals[selected, cell.head_index].sum(0)
        self.moments.append(moments)

    def _tick_totals(self, rows: "HeadRows", valid: np.ndarray) -> np.ndarray:
        gauss = self.run.gauss
        if not (
            np.isfinite(rows.model_loss[valid]).all() and np.isfinite(rows.prior_loss[valid]).all()
        ):
            raise ValueError(f"{rows.episode.raw['key']}: nonfinite loss on a finite label")
        totals = np.zeros((*rows.values.shape, len(SUM_FIELDS)))
        totals[:, :, 0] = valid
        totals[:, :, 1] = np.where(valid, rows.model_loss, 0)
        totals[:, :, 2] = np.where(valid, rows.prior_loss, 0)
        truth = rows.values[:, gauss].astype(np.float64)
        error = truth - rows.mean
        centered = truth - self.run.prior.scalers.label_mean[gauss]
        totals[:, gauss, 3] = np.where(valid[:, gauss], error**2, 0)
        totals[:, gauss, 4] = np.where(valid[:, gauss], centered, 0)
        totals[:, gauss, 5] = np.where(valid[:, gauss], centered**2, 0)
        totals[:, gauss, 6] = np.abs(error) <= rows.sigma
        return totals

    def results(self, directory: Path, split: str) -> tuple[list[dict], list[dict], list[dict]]:
        """Write sufficient statistics and return tabular metric results."""
        moments = np.asarray(self.moments).reshape(-1, len(self.cells), len(SUM_FIELDS))
        order = np.argsort(self.keys)
        moments = moments[order]
        self.moments.clear()
        bootstrap = weights(len(order))
        # Ranking takes the same episode draw weights in raw collection order.
        ranking, events, event_details = self.ranking.results(bootstrap[:, np.argsort(order)])
        del self.ranking
        self._archive(directory, split, moments, order)
        counts = moments[:, :, 0]
        totals = moments.sum(0)
        draws = bootstrap @ moments.reshape(len(order), len(self.cells) * len(SUM_FIELDS))
        draws = draws.reshape(len(bootstrap), len(self.cells), len(SUM_FIELDS))
        return self._rows(split, totals, draws, counts, ranking), events, event_details

    def _archive(self, directory: Path, split: str, moments: np.ndarray, order: np.ndarray) -> None:
        np.savez_compressed(
            directory / f"{split}_episode_sums.npz",
            keys=np.asarray(self.keys, dtype=str)[order],
            heads=np.array([cell.head for cell in self.cells]),
            families=np.array([cell.family for cell in self.cells]),
            slices=np.array([cell.name for cell in self.cells]),
            n_ticks=moments[:, :, 0].astype(np.uint32),
            gain_sum=moments[:, :, 1] - moments[:, :, 2],
            sum_fields=np.array(SUM_FIELDS[1:]),
            sums=moments[:, :, 1:],
        )

    def _rows(
        self, split: str, totals: np.ndarray, draws: np.ndarray, counts: np.ndarray, ranking: dict
    ) -> list[dict]:
        result = []
        total_metrics = _metrics(totals)
        draw_metrics = _metrics(draws)
        for index, cell in enumerate(self.cells):
            row = dict(
                split=split,
                head=cell.head,
                family=cell.family,
                slice=cell.name,
                n_episodes=int(np.count_nonzero(counts[:, index])),
                n_ticks=int(totals[index, 0]),
                gain_nats=total_metrics["gain_nats"][index],
                model_loss_nats=ratio(totals[index, 1], totals[index, 0]).item(),
                prior_loss_nats=ratio(totals[index, 2], totals[index, 0]).item(),
                **interval_columns(draw_metrics["gain_nats"][:, index], "gain_nats"),
            )
            if cell.head_index in self.run.gauss:
                for name in ("r2", "coverage_1sigma"):
                    row[name] = total_metrics[name][index]
                    row.update(interval_columns(draw_metrics[name][:, index], name))
            elif (key := (cell.head, cell.family, cell.name)) in ranking:
                point, low, high, bin_error = ranking[key]
                row.update(
                    pr_auc=point,
                    pr_auc_lo95=low,
                    pr_auc_hi95=high,
                    pr_auc_binning_abs_error=bin_error,
                )
            result.append(row)
        return result


def _metrics(totals: np.ndarray) -> dict[str, np.ndarray]:
    count, model, prior, squared_error, centered, centered_square, covered = np.moveaxis(
        totals, -1, 0
    )
    variance_sum = centered_square - ratio(centered**2, count)
    tolerance = np.finfo(np.float64).eps * 32 * centered_square
    variance_sum = np.where(variance_sum > tolerance, variance_sum, np.nan)
    return {
        "gain_nats": ratio(model - prior, count),
        "r2": 1 - ratio(squared_error, variance_sum),
        "coverage_1sigma": ratio(covered, count),
    }


def write_scores(directory: Path, scorers: dict[str, SliceScorer], run: "Run") -> None:
    """Write one run's slice metrics, event metrics and event details."""
    slice_rows = []
    event_rows = []
    windows = []
    arm, seed = run.name.rsplit("_s", 1)
    identity = {"arm": arm, "seed": int(seed), "run": run.name}
    for split, scorer in scorers.items():
        slices, events, details = scorer.results(directory, split)
        slice_rows.extend({**identity, **row} for row in slices)
        event_rows.extend({**identity, "split": split, **row} for row in events)
        windows.extend({**identity, "split": split, **row} for row in details)
    for name, records in (
        ("slices_score", slice_rows),
        ("events_score", event_rows),
        ("event_windows", windows),
    ):
        write_csv(directory / f"{name}.csv", records)
    write_summary(
        directory,
        "slices_score",
        {},
        **identity,
        bootstrap_draws=DRAWS,
        slice_rows=len(slice_rows),
        scored_episodes={split: len(scorer.keys) for split, scorer in scorers.items()},
    )
    write_summary(
        directory,
        "events_score",
        {},
        **identity,
        maximum_false_alarm_rate=0.01,
        event_counts={
            split: {row["head"]: row["n_events"] for row in event_rows if row["split"] == split}
            for split in scorers
        },
    )

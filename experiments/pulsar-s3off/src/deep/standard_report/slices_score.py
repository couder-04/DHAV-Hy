"""Reduce Step 4 tick predictions to episode sums and sliced scores."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from deep.standard_report.bootstrap import interval_columns, ratio, weights
from deep.standard_report.precision_recall import PrecisionRecall
from deep.standard_report.slice_layout import (
    FIRST_EVENTS,
    common_masks,
    slice_cells,
    stitched_codes,
    tick_slices,
)
from deep.standard_report.spike_scoring import SPIKE_SUM_FIELDS, spike_score_totals

if TYPE_CHECKING:
    from deep.standard_report.prediction_rows import HeadRows, ScoreHeads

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

    def __init__(self, run: "ScoreHeads", *, is_stitched: bool = False) -> None:
        self.run = run
        self.cells = slice_cells(run.guesses, is_stitched=is_stitched)
        self.keys: list[str] = []
        self.moments: list[np.ndarray] = []
        self.ranking = PrecisionRecall(run)
        self.spike_columns = (
            [] if run.spike is None else [run.gauss[position] for position in run.spike.positions]
        )
        self.sum_fields = SUM_FIELDS + (SPIKE_SUM_FIELDS if self.spike_columns else ())
        self.common_columns = np.array(
            [index for index, cell in enumerate(self.cells) if cell.family != "first_event"]
        )
        self.first_event_columns = [
            (index, cell) for index, cell in enumerate(self.cells) if cell.family == "first_event"
        ]

    def add(self, rows: "HeadRows") -> None:
        """Reduce one episode's sufficient statistics in checkpoint guess order."""
        codes, events = tick_slices(rows.episode, rows.ticks)
        if rows.stitched is not None:
            codes = np.concatenate(
                (codes, stitched_codes(rows.stitched.seam_age_s, rows.stitched.sequence_time_s))
            )
        self.keys.append(rows.episode.key)
        self.ranking.add(rows, codes)
        valid = np.isfinite(rows.values)
        tick_totals = self._tick_totals(rows, valid)
        masks = common_masks(codes)
        grouped = masks.astype(np.float64) @ tick_totals.reshape(
            len(rows.ticks), len(self.run.guesses) * len(self.sum_fields)
        )
        grouped = grouped.reshape(len(masks), len(self.run.guesses), len(self.sum_fields))
        moments = np.zeros((len(self.cells), len(self.sum_fields)))
        moments[self.common_columns] = grouped.transpose((1, 0, 2)).reshape(
            -1, len(self.sum_fields)
        )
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
        assert rows.model_loss is not None and rows.prior_loss is not None
        if not (
            np.isfinite(rows.model_loss[valid]).all() and np.isfinite(rows.prior_loss[valid]).all()
        ):
            raise ValueError(f"{rows.episode.key}: nonfinite loss on a finite label")
        totals = np.zeros((*rows.values.shape, len(self.sum_fields)))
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
        if self.spike_columns:
            if rows.spike_p is None:
                raise ValueError(f"{rows.episode.key}: missing spike probabilities")
            positions = self.run.spike.positions
            totals[:, self.spike_columns, len(SUM_FIELDS) :] = spike_score_totals(
                self.run.spike,
                rows.values[:, self.spike_columns],
                (rows.mean[:, positions], rows.sigma[:, positions]),
                rows.spike_p,
            )
        return totals

    def results(self, directory: Path, split: str) -> tuple[list[dict], list[dict], list[dict]]:
        """Write sufficient statistics and return tabular metric results."""
        moments = np.asarray(self.moments).reshape(-1, len(self.cells), len(self.sum_fields))
        keys, episode_indices = np.unique(np.asarray(self.keys, dtype=str), return_inverse=True)
        episode_moments = np.zeros((len(keys), len(self.cells), len(self.sum_fields)))
        np.add.at(episode_moments, episode_indices, moments)
        moments = episode_moments
        self.moments.clear()
        bootstrap = weights(len(keys))
        ranking, events, event_details = self.ranking.results(bootstrap, episode_indices)
        del self.ranking
        self._archive(directory, split, moments[:, :, : len(SUM_FIELDS)], keys)
        counts = moments[:, :, 0]
        totals = moments.sum(0)
        draws = bootstrap @ moments.reshape(len(keys), len(self.cells) * len(self.sum_fields))
        draws = draws.reshape(len(bootstrap), len(self.cells), len(self.sum_fields))
        return self._rows(split, totals, draws, counts, ranking), events, event_details

    def _archive(self, directory: Path, split: str, moments: np.ndarray, keys: np.ndarray) -> None:
        np.savez_compressed(
            directory / f"{split}_episode_sums.npz",
            keys=keys,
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
            if cell.head == "grip_lower_bound" and self.run.quantile is not None:
                row["quantile_tau"] = self.run.quantile["tau"]
                for name in ("gain", "model_loss", "prior_loss"):
                    row[f"{name}_pinball"] = row.pop(f"{name}_nats")
                row.update(interval_columns(draw_metrics["gain_nats"][:, index], "gain_pinball"))
                for name in interval_columns(draw_metrics["gain_nats"][:, index], "gain_nats"):
                    row.pop(name)
            elif cell.head_index in self.run.gauss:
                if cell.head_index in self.spike_columns:
                    row.update(_spike_metrics(totals[index]))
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
        totals[..., : len(SUM_FIELDS)], -1, 0
    )
    return {
        "gain_nats": ratio(model - prior, count),
        "r2": _r2(squared_error, centered, centered_square, count),
        "coverage_1sigma": ratio(covered, count),
    }


def _spike_metrics(totals: np.ndarray) -> dict[str, float | int]:
    count, _, _, _, centered, centered_square, _ = totals[: len(SUM_FIELDS)]
    gate, off_count, nll, error, off_sum, off_square, covered, mix_error, spread, mix_cover = (
        totals[len(SUM_FIELDS) :]
    )
    return {
        "spike_log_loss_nats": ratio(gate, count).item(),
        "off_spike_n_ticks": int(off_count),
        "off_spike_nll_nats": ratio(nll, off_count).item(),
        "off_spike_r2": _r2(error, off_sum, off_square, off_count).item(),
        "off_spike_coverage_1sigma": ratio(covered, off_count).item(),
        "mixture_r2": _r2(mix_error, centered, centered_square, count).item(),
        "mixture_mean_sigma": ratio(spread, count).item(),
        "mixture_coverage_1sigma": ratio(mix_cover, count).item(),
    }


def _r2(
    error: np.ndarray, centered: np.ndarray, square: np.ndarray, count: np.ndarray
) -> np.ndarray:
    variance = square - ratio(centered**2, count)
    tolerance = np.finfo(np.float64).eps * 32 * square
    return 1 - ratio(error, np.where(variance > tolerance, variance, np.nan))

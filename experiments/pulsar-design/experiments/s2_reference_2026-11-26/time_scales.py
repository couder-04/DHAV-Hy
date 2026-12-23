"""Measure train-label variation, autocorrelation and episode event timing."""

import csv
from dataclasses import dataclass

import numpy as np
from deep.s2.targets import RECORDED_COLUMN_BY_NAME

from baseline_scoring import divide
from reference_data import STATS_HEADS, Episode, Source, arguments
from reference_output import csv_row, make_writer, write_csv, write_summary


@dataclass
class TimeMoments:
    """Additive per-head moments for variation, adjacent pairs and derivatives."""

    label_count: np.ndarray
    label_mean: np.ndarray
    between_sum: np.ndarray
    within_sum: np.ndarray
    pair_count: np.ndarray
    pair_moments: np.ndarray
    elapsed_sum_s: np.ndarray
    derivative_sum: np.ndarray

    @classmethod
    def empty(cls, width: int) -> "TimeMoments":
        """Allocate all per-head sums."""
        return cls(
            label_count=np.zeros(width, np.int64),
            label_mean=np.zeros(width),
            between_sum=np.zeros(width),
            within_sum=np.zeros(width),
            pair_count=np.zeros(width, np.int64),
            pair_moments=np.zeros((5, width)),
            elapsed_sum_s=np.zeros(width),
            derivative_sum=np.zeros(width),
        )

    def update(self, episode: Episode, heads: list[str]) -> None:
        """Add one episode without joining adjacent samples across gaps."""
        labels = episode.get_labels(heads).astype(np.float64)
        finite = np.isfinite(labels) & episode.mask[:, None]
        values = np.where(finite, labels, 0.0)
        count = finite.sum(0)
        sums = values.sum(0)
        means = np.nan_to_num(divide(sums, count))
        centered = np.where(finite, values - means, 0.0)
        new_count = self.label_count + count
        mean_difference = means - self.label_mean
        weight = np.nan_to_num(divide(count, new_count))
        self.between_sum += np.square(mean_difference) * self.label_count * weight
        self.label_mean += weight * mean_difference
        self.label_count = new_count
        self.within_sum += np.square(centered).sum(0)
        elapsed_s = np.diff(episode.time_s)
        is_pair = finite[1:] & finite[:-1] & (elapsed_s[:, None] > 0)
        self.pair_count += is_pair.sum(0)
        left = np.where(is_pair, centered[:-1], 0.0)
        right = np.where(is_pair, centered[1:], 0.0)
        self.pair_moments += np.stack(
            [left.sum(0), right.sum(0), (left**2).sum(0), (right**2).sum(0), (left * right).sum(0)]
        )
        self.elapsed_sum_s += np.where(is_pair, elapsed_s[:, None], 0.0).sum(0)
        self.derivative_sum += np.divide(
            np.abs(right - left), elapsed_s[:, None], out=np.zeros_like(left), where=is_pair
        ).sum(0)

    def rows(self, heads: list[str]) -> list[dict]:
        """Compute within share, pooled lag-1 Pearson rho and e-folding time."""
        sum_left, sum_right, square_left, square_right, cross = self.pair_moments
        left_var = square_left - divide(sum_left**2, self.pair_count)
        right_var = square_right - divide(sum_right**2, self.pair_count)
        correlation = divide(
            cross - divide(sum_left * sum_right, self.pair_count),
            np.sqrt(np.maximum(left_var, 0) * np.maximum(right_var, 0)),
        )
        correlation = np.clip(correlation, -1, 1)
        mean_period_s = divide(self.elapsed_sum_s, self.pair_count)
        decay_s = np.full(len(heads), np.nan)
        decays = (correlation > 0) & (correlation < 1)
        decay_s[decays] = -mean_period_s[decays] / np.log(correlation[decays])
        decay_s[correlation <= 0] = 0.0
        within_share = divide(self.within_sum, self.within_sum + self.between_sum)
        derivative = divide(self.derivative_sum, self.pair_count)
        return [
            dict(
                head=head,
                n=int(self.label_count[index]),
                adjacent_pairs=int(self.pair_count[index]),
                within_variance_share=within_share[index],
                lag1_correlation=correlation[index],
                autocorrelation_time_s=decay_s[index],
                mean_pair_period_s=mean_period_s[index],
                mean_abs_dy_dt_per_s=derivative[index],
            )
            for index, head in enumerate(heads)
        ]


def episode_events(episode: Episode) -> dict:
    """Count recorded event ticks and adjacent grip changes on supervised rows."""
    truth = episode.raw["truth"]
    clock_s = episode.time_s - episode.time_s[0]
    events = {
        name: episode.mask & (truth[:, RECORDED_COLUMN_BY_NAME[f"event_{name}"]] > 0.5)
        for name in ("slip", "saturation", "action_step")
    }
    slip_ticks = np.flatnonzero(events["slip"])
    grip = episode.get_labels(["grip"])[:, 0]
    grip_known = np.isfinite(grip) & episode.mask
    grip_changes = grip_known[1:] & grip_known[:-1] & (grip[1:] != grip[:-1])
    row = {
        "episode": episode.raw["key"],
        "supervised_rows": int(episode.mask.sum()),
        "first_slip_s": float(clock_s[slip_ticks[0]]) if len(slip_ticks) else None,
        "saturation_ticks": int(events["saturation"].sum()),
        "action_steps": int(events["action_step"].sum()),
        "grip_changes": int(grip_changes.sum()),
    }
    for name, times_s in (
        ("saturation_times_s", clock_s[events["saturation"]]),
        ("action_step_times_s", clock_s[events["action_step"]]),
        ("grip_change_times_s", clock_s[1:][grip_changes]),
    ):
        row[name] = " ".join(f"{value:.9g}" for value in times_s)
    return row


def main() -> None:
    """Write train-head statistics and the per-episode event table."""
    args = arguments(__doc__)
    source = Source(args)
    moments = TimeMoments.empty(len(STATS_HEADS))
    with (args.out / "time_scales_episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer: csv.DictWriter | None = None
        for episode in source.episodes(("train",), count=True):
            moments.update(episode, STATS_HEADS)
            row = episode_events(episode)
            if writer is None:
                writer = make_writer(file, list(row))
            writer.writerow(csv_row(row))
    counts = source.summary()
    write_csv(args.out / "time_scales.csv", moments.rows(STATS_HEADS))
    write_summary(
        args.out,
        "time_scales",
        counts,
        lag1="pooled adjacent pairs after episode demeaning",
        within_variance_share="within-episode sum of squares divided by total sum of squares",
        autocorrelation_time="e-folding time from lag-1 Pearson rho and mean adjacent dt",
        event_clock="elapsed seconds from first recorded tick",
    )


if __name__ == "__main__":
    main()

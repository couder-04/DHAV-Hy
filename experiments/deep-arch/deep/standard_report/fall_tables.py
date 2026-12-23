"""Collect aligned fall predictions and write the per-run Step 4 tables."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deep.data.episodes import first_bad
from deep.s2.targets import FALL_HORIZON_S
from deep.standard_report.fall_scoring import FallScore, FallTicks, grouped_fall_scores
from deep.standard_report.prediction_rows import HeadRows, ScoreHeads
from deep.standard_report.tables_io import write_csv
from deep.training.prediction import PRED_SETS


@dataclass(frozen=True)
class FallEpisodeRows:
    """One episode's scored clock (tick_count,) and outputs (tick_count, head_count)."""

    time_s: np.ndarray
    probability: np.ndarray
    label: np.ndarray
    fall_time_s: float
    driver: str


class FallTables:
    """Gather only the fall heads from ordinary validation predictions."""

    def __init__(self, heads: ScoreHeads) -> None:
        self.heads = tuple(head for head in heads.bernoulli_heads if head in FALL_HORIZON_S)
        self._label_columns = [heads.guesses.index(head) for head in self.heads]
        self._probability_columns = [heads.bernoulli_heads.index(head) for head in self.heads]
        self._splits: dict[str, dict[str, FallEpisodeRows]] = {split: {} for split in PRED_SETS}

    def add(self, split: str, rows: HeadRows) -> None:
        """Store observed ticks with the fall time from the original episode."""
        if not self.heads or split not in self._splits or not len(rows.ticks):
            return
        episode = rows.episode
        episodes = self._splits[split]
        if episode.key in episodes:
            raise ValueError(f"{split}: duplicate fall predictions for {episode.key}")
        first_bad_tick, is_fall = first_bad(episode.raw["truth"])
        fall_time_s = (
            float(episode.time_s[first_bad_tick])
            if is_fall and first_bad_tick is not None
            else np.nan
        )
        driver = episode.raw.get("driver")
        episodes[episode.key] = FallEpisodeRows(
            episode.time_s[rows.ticks],
            rows.probability[:, self._probability_columns],
            rows.values[:, self._label_columns],
            fall_time_s,
            str(driver) if driver is not None else "unknown",
        )

    def write(self, out_dir: Path, identity: dict[str, str | int]) -> None:
        """Write scalar and reliability metrics for each validation set and driver."""
        if not self.heads:
            return
        scores, reliability = [], []
        for split, episodes in self._splits.items():
            if not episodes:
                continue
            for head, split_name, group, score in self._scores(split, list(episodes.values())):
                keys = {**identity, "head": head, "split": split_name, "group": group}
                scores.append({**keys, **score.csv_row()})
                for kind, bins in (
                    ("all", score.reliability),
                    ("low_tail", score.low_tail_reliability),
                ):
                    reliability.extend({**keys, "kind": kind, **asdict(item)} for item in bins)
        write_csv(out_dir / "fall_scores.csv", scores)
        write_csv(out_dir / "fall_reliability.csv", reliability)

    def _scores(
        self, split: str, episodes: list[FallEpisodeRows]
    ) -> Iterator[tuple[str, str, FallScore]]:
        tick_counts = [len(episode.time_s) for episode in episodes]
        time_s = np.concatenate([episode.time_s for episode in episodes])
        episode_index = np.repeat(np.arange(len(episodes)), tick_counts)
        fall_time_s = np.array([episode.fall_time_s for episode in episodes])
        driver = np.repeat([episode.driver for episode in episodes], tick_counts)
        probability = np.concatenate([episode.probability for episode in episodes])
        label = np.concatenate([episode.label for episode in episodes])
        for column, head in enumerate(self.heads):
            ticks = FallTicks(
                probability[:, column],
                label[:, column],
                episode_index,
                time_s,
                fall_time_s,
                driver,
            )
            for split_name, group, score in grouped_fall_scores({split: ticks}):
                yield head, split_name, group, score

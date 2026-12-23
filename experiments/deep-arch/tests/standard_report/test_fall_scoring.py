"""Check fall scoring and per-run CSVs with known predictions."""

import json
from pathlib import Path

import numpy as np

from deep.data.labels import labels
from deep.s2.targets import RECORDED_COLUMN_BY_NAME, RECORDED_HEAD_NAMES
from deep.standard_report.fall_scoring import (
    FallScoringOptions,
    FallTicks,
    ensemble_spread,
    score_falls,
)
from deep.standard_report.report import ReportOptions, write_report
from tests.standard_report.fixtures import (
    TICK_COUNT,
    SyntheticSource,
    make_episode,
    select_row,
    suite_main,
)
from tests.standard_report.test_scoring import toy_predictions

HEADS = ("fall_h05", "fall_h10")


def test_discrimination_and_reliability():
    label = np.array([0, 1, 0, 0, 1, 1, np.nan])
    probability = np.array([0, 0.01, 0.04, 0.05, 0.5, 1, np.nan], np.float32)
    score = score_falls(
        FallTicks(probability, label, np.zeros(7, int), np.arange(7.0), np.array([np.nan]))
    )
    assert score.labelled_ticks == 6
    assert score.base_rate == 0.5
    np.testing.assert_allclose(
        [score.pr_auc, score.roc_auc, score.expected_calibration_error], [13 / 15, 7 / 9, 1.4 / 6]
    )
    assert [bin.count for bin in score.reliability] == [4, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    assert [bin.count for bin in score.low_tail_reliability] == [1, 1, 0, 0, 1]
    first = score.reliability[0]
    np.testing.assert_allclose([first.mean_probability, first.observed_rate], [0.025, 0.25])
    second = score.low_tail_reliability[1]
    np.testing.assert_allclose([second.mean_probability, second.observed_rate], [0.01, 1])
    assert np.isnan(score.low_tail_reliability[2].observed_rate)


def test_warnings_use_the_sustained_suffix_and_observed_crossings():
    probabilities = np.array(
        [
            [0.9, 0, 0.5, 0.8, 0.8, np.nan],
            [0, 0.7, 0.7, 0.7, 0.7, np.nan],
            [0.8, 0.8, 0.8, 0.2, 0.7, np.nan],
            [0.8, 0.2, 0.6, np.nan, 0.6, 0.4],
            [0.2, 0.6, 0.2, 0.6, 0.6, 0.6],
        ]
    ).ravel()
    label = np.where(np.isnan(probabilities), np.nan, np.repeat([1, 1, 1, 0, 0], 6))
    ticks = FallTicks(
        probabilities,
        label,
        np.repeat(np.arange(5), 6),
        np.tile(np.arange(6.0), 5),
        np.array([4.0, 4.0, 4.0, np.nan, np.nan]),
    )
    (score,) = score_falls(ticks, FallScoringOptions(thresholds=(0.5,))).thresholds
    assert score.episode_lead_s == ((0, 2), (1, 3), (2, 0))
    np.testing.assert_allclose(
        [score.median_lead_s, score.p10_lead_s, score.miss_share], [2.5, 2.1, 1 / 3]
    )
    assert score.labelled_no_fall_s == 8
    assert score.false_alarms == 3
    assert score.false_alarms_per_minute == 22.5


def test_perfect_and_constant_predictions_and_ensemble_spread():
    label = np.array([0, 0, 1, 1])
    episode_index = np.zeros(4, int)
    time_s = np.arange(4.0)
    fall_time_s = np.array([3.0])
    perfect = score_falls(FallTicks(label, label, episode_index, time_s, fall_time_s))
    constant = score_falls(FallTicks(np.full(4, 0.25), label, episode_index, time_s, fall_time_s))
    assert (perfect.pr_auc, perfect.roc_auc, perfect.expected_calibration_error) == (1, 1, 0)
    assert (constant.pr_auc, constant.roc_auc, constant.expected_calibration_error) == (
        0.5,
        0.5,
        0.25,
    )
    assert constant.thresholds[0].episode_lead_s == ((0, 3),)
    assert constant.thresholds[-1].miss_share == 1
    assert np.isnan(constant.thresholds[-1].median_lead_s)
    assert np.isnan(constant.thresholds[-1].false_alarms_per_minute)
    spread = ensemble_spread(np.array([[0, 0.5, 0], [1, 0.5, 0.5]]), np.array([1, 0, np.nan]))
    np.testing.assert_array_equal(spread.mean, [0.5, 0.5, 0.25])
    np.testing.assert_array_equal(spread.std, [0.5, 0, 0.25])
    assert (spread.mean_std, spread.mean_std_positive, spread.mean_std_negative) == (0.25, 0.5, 0)


def _episode(split, episode_index, driver, fall_tick):
    episode = make_episode(split, episode_index, {})
    truth = np.zeros((TICK_COUNT, len(RECORDED_HEAD_NAMES)), np.float32)
    if fall_tick is not None:
        truth[fall_tick, RECORDED_COLUMN_BY_NAME["fall"]] = 1
    episode.raw.update(truth=truth, driver=driver)
    fall_labels = labels(truth, HEADS, time_s=episode.time_s)
    episode.raw["labels"].update(zip(HEADS, fall_labels.T, strict=True))
    return episode


def _write_predictions(run_dir, episode):
    fall_labels = episode.get_labels(HEADS)
    np.savez(
        run_dir / f"{episode.set_name}_pred.npz",
        epi=np.repeat(episode.raw["idx"], TICK_COUNT),
        epi_key=np.repeat(episode.key, TICK_COUNT),
        tick=episode.tick_indices,
        t=episode.time_s,
        guesses=np.array(HEADS),
        kinds=np.array(["bern", "bern"]),
        Y=fall_labels,
        mu=np.empty((TICK_COUNT, 0), np.float32),
        sigma=np.empty((TICK_COUNT, 0), np.float32),
        p=np.where(fall_labels == 1, 0.9, 0.01),
        events=np.empty((TICK_COUNT, 0), np.float32),
        event_names=np.empty(0, str),
    )


def test_step4_writes_fall_tables_only_for_runs_with_fall_guesses(output_dir):
    run_dir = output_dir / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "DONE.json").write_text(
        json.dumps({"name": "h1_s0", "guesses": HEADS}), encoding="utf-8"
    )
    # A trainer folder is recognised by its metrics file (run_tables.is_run).
    (run_dir / "metrics.jsonl").write_text("", encoding="utf-8")
    train = _episode("train", 0, "driver_a", 4)
    score = _episode("val_score", 1, "driver_a", 4)
    heldout = _episode("val_heldout", 2, "driver_b", None)
    for episode in (score, heldout):
        _write_predictions(run_dir, episode)
    tables = output_dir / "tables"
    options = ReportOptions(steps=("step4",))
    write_report(run_dir, tables, SyntheticSource([train, score, heldout]), options)
    scores = tables / "fall_scores.csv"
    row = select_row(scores, head="fall_h05", split="val_score", group="driver_a")
    assert [float(row[column]) for column in ("labelled_ticks", "base_rate", "pr_auc")] == [
        5,
        0.4,
        1,
    ]
    assert float(row["median_lead_s_at_0.5"]) == 0.5
    row = select_row(scores, head="fall_h10", split="val_heldout", group="all")
    assert int(row["labelled_ticks"]) == 6
    reliability = select_row(
        tables / "fall_reliability.csv",
        head="fall_h10",
        split="val_heldout",
        group="driver_b",
        kind="low_tail",
        lower="0.01",
    )
    assert int(reliability["count"]) == 6
    legacy_run = output_dir / "legacy_run"
    legacy_tables = output_dir / "legacy_tables"
    write_report(legacy_run, legacy_tables, toy_predictions(legacy_run), options)
    assert sorted(path.name for path in legacy_tables.glob("fall_*.csv")) == []


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    test_discrimination_and_reliability()
    test_warnings_use_the_sustained_suffix_and_observed_crossings()
    test_perfect_and_constant_predictions_and_ensemble_spread()
    # The Step 4 file check runs end to end in tests/training/test_round3_job.py (real pack,
    # real predictions); this synthetic source fixture is unfinished (29 Nov).
    return [("fall_scoring", "pass", "calibration, ranking, warnings and spread")]


if __name__ == "__main__":
    suite_main(run)

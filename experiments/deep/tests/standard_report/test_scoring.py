"""Exercise saved prediction, stitched, event and paired-seed scoring."""

from pathlib import Path

import numpy as np

from deep.standard_report.pairwise import RunScores, write_pairwise
from deep.standard_report.report import ReportOptions, write_report
from deep.standard_report.tables_io import write_summary
from tests.standard_report.fixtures import (
    TICK_COUNT,
    SyntheticSource,
    make_episode,
    select_row,
    suite_main,
)

GUESSES = ["payload", "push_recent"]


def toy_predictions(run_dir: Path) -> SyntheticSource:
    """Persist ordinary and stitched trainer-shaped predictions for two episodes."""
    truth = np.array([0, 0, 1, 1, 0, 0, 0, 0], dtype=np.float32)
    source = SyntheticSource(
        [
            make_episode("train", 0, {"payload": 0, "push_recent": np.zeros(TICK_COUNT)}),
            make_episode("train", 1, {"payload": 2, "push_recent": np.ones(TICK_COUNT)}),
            make_episode("val_score", 2, {"payload": 0, "push_recent": truth}),
            make_episode("val_score", 3, {"payload": 2, "push_recent": np.zeros(TICK_COUNT)}),
        ]
    )
    first, second = source.records[2:]
    row_count = 2 * TICK_COUNT
    zeros = np.zeros(TICK_COUNT, dtype=np.float32)
    predictions = dict(
        epi=np.repeat([2, 3], TICK_COUNT).astype(np.int64),
        epi_key=np.repeat([first.key, second.key], TICK_COUNT),
        tick=np.tile(first.tick_indices, 2).astype(np.int64),
        t=np.tile(first.time_s, 2).astype(np.float32),
        guesses=np.array(GUESSES),
        kinds=np.array(["gauss", "bern"]),
        Y=np.concatenate([first.get_labels(GUESSES), second.get_labels(GUESSES)]),
        mu=np.repeat([0, 2], TICK_COUNT).astype(np.float32)[:, None],
        sigma=np.ones((row_count, 1), dtype=np.float32),
        p=np.concatenate([np.where(truth == 1, 0.75, 0.25), zeros + 0.25])[:, None],
        events=np.empty((row_count, 0), dtype=np.float32),
        event_names=np.empty(0, dtype=str),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "DONE.json").write_text(
        '{"name":"h1_s0","guesses":["payload","push_recent"],"updates":1}',
        encoding="utf-8",
    )
    np.savez(run_dir / "val_score_pred.npz", **predictions)
    seams_s = np.tile(np.array([0, 0.5, 1, 2, 3, 5, 6, 7], np.float32), 2)
    np.savez(
        run_dir / "val_score_stitched_pred.npz",
        **predictions,
        sequence_id=np.zeros(row_count, dtype=np.int64),
        seam_age_s=seams_s,
        sequence_time_s=seams_s + np.repeat([0, 12], TICK_COUNT).astype(np.float32),
        trunk_norm=np.repeat([2, 4], TICK_COUNT).astype(np.float32),
    )
    return source


def check_score_tables(out_dir: Path) -> None:
    """Verify physical NLL gain, original-episode sums, event and clock slices."""
    run_dir = out_dir / "run"
    source = toy_predictions(run_dir)
    tables = out_dir / "tables"
    write_report(run_dir, tables, source, ReportOptions(steps=("step4",)))
    slices = tables / "slices_score.csv"
    overall = select_row(slices, head="payload", split="val_score_stitched", family="overall")
    assert int(overall["n_episodes"]) == 2
    assert int(overall["n_ticks"]) == 16
    np.testing.assert_allclose(float(overall["gain_nats"]), -0.5)
    np.testing.assert_allclose(float(overall["r2"]), 1)
    seam = select_row(
        slices, head="payload", split="val_score_stitched", family="seam_age", slice=">6s"
    )
    assert int(seam["n_ticks"]) == 2
    sequence = select_row(
        slices, head="payload", split="val_score_stitched", family="sequence_time", slice="12-24s"
    )
    assert int(sequence["n_ticks"]) == 8
    norm = select_row(tables / "state_norm.csv", split="val_score_stitched", slice="12-24s")
    assert [float(norm[column]) for column in ("mean", "p05", "p50", "p95")] == [4, 4, 4, 4]
    event = select_row(tables / "events_score.csv", split="val_score", head="push_recent")
    assert [
        float(event[column])
        for column in ("detection_rate", "pr_auc", "threshold", "false_alarm_rate")
    ] == [1, 1, 0.25, 0]
    window = select_row(
        tables / "event_windows.csv", split="val_score", head="push_recent", episode="synthetic/2"
    )
    assert [float(window[column]) for column in ("start_s", "delay_s")] == [1, 0]
    with np.load(tables / "val_score_stitched_episode_sums.npz") as sums:
        column = (sums["heads"] == "payload") & (sums["families"] == "overall")
        assert sums["keys"].tolist() == ["synthetic/2", "synthetic/3"]
        np.testing.assert_array_equal(sums["n_ticks"][:, column], [[8], [8]])
        np.testing.assert_allclose(sums["gain_sum"][:, column], [[-4], [-4]])


def paired_run(out_dir: Path, arm: str, seed: int, gain: float) -> RunScores:
    """Write two equal-weight original episodes with known gain."""
    folder = out_dir / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / "val_score_episode_sums.npz",
        keys=np.array(["episode/0", "episode/1"]),
        heads=np.array(["payload"]),
        families=np.array(["overall"]),
        slices=np.array(["all"]),
        n_ticks=np.array([[2], [2]]),
        gain_sum=np.full((2, 1), 2 * gain),
    )
    summary = dict(
        arm=arm,
        seed=seed,
        full_screen=True,
        split_hash="synthetic",
        folders=["synthetic"],
        sets=["val_score"],
    )
    write_summary(folder, "repredict", summary)
    return RunScores(folder, summary)


def check_pairing(out_dir: Path) -> None:
    """An unrelated better arm must not affect the configured three-seed contrast."""
    runs = [
        paired_run(out_dir, arm, seed, gain)
        for seed in range(3)
        for arm, gain in (
            ("base", 0),
            ("switch", -0.5),
            ("tie", -0.5 if seed < 2 else 0),
            ("best", -1),
        )
    ]
    write_pairwise(out_dir, runs, {"switch": "base", "tie": "base"})
    seed_row = select_row(out_dir / "pairwise.csv", arm="switch", seed="1")
    assert seed_row["reference_arm"] == "base"
    np.testing.assert_allclose(
        [float(seed_row["delta_nats"]), float(seed_row["bootstrap_se_nats"])], [-0.5, 0]
    )
    win = select_row(out_dir / "wins.csv", arm="switch")
    assert win["all_three_seeds_win"] == "True"
    tie = select_row(out_dir / "wins.csv", arm="tie")
    assert tie["all_three_seeds_win"] == "False"


def run(out_dir: Path) -> list[tuple[str, str, str]]:
    """Run the saved prediction and pairwise checks."""
    check_score_tables(out_dir / "score")
    check_pairing(out_dir / "paired")
    return [
        (
            "standard_report_saved_scoring",
            "pass",
            "scores, events, stitched slices, state and sums",
        ),
        ("standard_report_pairing", "pass", "own base, paired SE, strict three-seed decision"),
    ]


if __name__ == "__main__":
    suite_main(run)

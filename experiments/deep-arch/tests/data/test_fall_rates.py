"""Check collected fall-rate tables against small, known episode clocks."""

import csv
import json
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np

from deep.data.analysis.fall_rates import OUTPUT_NAMES, main, write_fall_rates

TRUTH_NAMES = ["fall", "vx", "vy", "vz", "tick_s", "probe_active"]
EXCITATION = {
    "exciting_segments": True,
    "duration": 4.0,
    "exciting_segment_options": {
        "placeholder_interval_s": 1.0,
        "placeholder_wheel_spin_duration_s": 0.5,
        "standstill_duration_s": 0.5,
    },
}


def _folder(directory, args, *, fall_tick=None, sidecar=None):
    directory.mkdir(parents=True)
    collect = {"args": args, "drivers": ["drivers/fast"], "truth_names": TRUTH_NAMES}
    (directory / "collect.json").write_text(json.dumps(collect), encoding="utf-8")
    np.savez(directory / "worlds.npz", worlds=[[0]], names=["driver"])
    time_s = np.arange(8, dtype=np.float32) / 2
    truth = np.zeros((time_s.size, len(TRUTH_NAMES)), np.float32)
    truth[:, TRUTH_NAMES.index("tick_s")] = 0.5
    if fall_tick is not None:
        truth[fall_tick, TRUTH_NAMES.index("fall")] = 1
    np.savez(directory / "part_000.npz", epi=np.zeros(len(time_s), int), t=time_s, truth=truth)
    info = {"episode": 0, "period_s": 0.5, **(sidecar or {})}
    (directory / "part_000.json").write_text(json.dumps({"episodes": [info]}), encoding="utf-8")
    return directory


def test_parallel_rates_use_sidecar_and_legacy_exposure(output_dir):
    dataset = output_dir / "board"
    recorded = _folder(
        dataset / "collect_on",
        EXCITATION,
        fall_tick=4,
        sidecar={
            "t_fall": 2.0,
            "t_off_terrain": 1.0,
            "fall_after_off_terrain": True,
            "fall_segment": "WHEEL_SPIN",
            "segment_seconds": {
                "NONE": 2.5,
                "HARD_BRAKE": 0.5,
                "WHEEL_SPIN": 0.5,
                "ACTION_STEP": 0.5,
            },
        },
    )
    legacy = _folder(dataset / "collect_legacy", EXCITATION, fall_tick=4)
    no_fall = _folder(dataset / "collect_idle", {"duration": 4.0})
    destination = output_dir / "fall_report"
    report = write_fall_rates([recorded, legacy, no_fall], destination, workers=2)
    (driver,) = report["by_driver"]
    assert (driver["dataset"], driver["driver"]) == ("board", "fast")
    assert (driver["episodes"], driver["exposure_s"], driver["falls"]) == (3, 12, 2)
    assert driver["falls_per_minute"] == 10
    assert driver["episodes_fallen_share"] == 2 / 3
    assert driver["fall_h05_labelled_ticks"] == 17
    assert driver["fall_h05_positive_tick_share"] == 4 / 17
    assert driver["fall_h10_labelled_ticks"] == 16
    assert driver["fall_h10_positive_tick_share"] == 6 / 16
    assert driver["off_terrain_observed_episodes"] == 1
    assert driver["off_terrain_episodes"] == driver["falls_after_off_terrain"] == 1
    by_segment = {row["segment"]: row for row in report["by_segment"]}
    spin, brake, idle = (by_segment[name] for name in ("WHEEL_SPIN", "HARD_BRAKE", "NONE"))
    assert (spin["episodes"], spin["exposure_s"], spin["falls_per_minute"]) == (2, 1, 120)
    assert spin["fall_h05_positive_tick_share"] == spin["fall_h10_positive_tick_share"] == 1
    assert spin["falls_after_off_terrain"] == brake["off_terrain_episodes"] == 1
    assert brake["fall_h05_positive_tick_share"] == 0
    assert brake["fall_h10_positive_tick_share"] == 1
    assert (idle["episodes"], idle["exposure_s"], idle["fall_h05_labelled_ticks"]) == (3, 9, 13)
    assert json.loads((destination / OUTPUT_NAMES[0]).read_text(encoding="utf-8")) == report
    for filename, group_name in zip(OUTPUT_NAMES[1:], ("driver", "segment"), strict=True):
        with (destination / filename).open(encoding="utf-8", newline="") as table_file:
            assert len(list(csv.DictReader(table_file))) == len(report[f"by_{group_name}"])


def test_cli_marks_unknown_segments_and_refuses_to_overwrite(output_dir):
    source = _folder(output_dir / "forest" / "collect", {"exciting_segments": True})
    directories_file = output_dir / "dirs.txt"
    directories_file.write_text(f"{source}\n", encoding="utf-8")
    destination = output_dir / "unknown_report"
    arguments = ["fall_rates", "--dirs-file", str(directories_file), "--out", str(destination)]
    with patch.object(sys, "argv", arguments):
        assert main() == 0
    json_path = destination / OUTPUT_NAMES[0]
    before = json_path.read_bytes()
    report = json.loads(before)
    (segment,) = report["by_segment"]
    assert segment["segment"] == "unknown"
    assert segment["exposure_s"] == 4
    assert segment["off_terrain_episodes"] is None
    assert str(source.resolve()) in report["unknown_segments"]
    try:
        write_fall_rates([source], destination)
    except FileExistsError:
        assert json_path.read_bytes() == before
    else:
        raise AssertionError("fall analysis overwrote an existing report")


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for check in (
        test_parallel_rates_use_sidecar_and_legacy_exposure,
        test_cli_marks_unknown_segments_and_refuses_to_overwrite,
    ):
        try:
            check(output_dir)
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as scratch:
        results = run(Path(scratch))
    for name, status, note in results:
        print(status, name, note)
    raise SystemExit(int(any(status != "pass" for _, status, _ in results)))

"""D109 data items on CPU: self-contact labels, shim saturation + report, offline grip labels,
the Q9 second held-out driver."""

import json
import math
import os
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deep.data import pack, split
from deep.data.cleaning.partition import check_partition
from deep.data.collection.config import CollectionConfig
from deep.data.collection.damping_shim import DriverShim
from deep.data.collection.event_truth import EventTruth, EventTruthConfig
from deep.data.collection.self_contact_truth import SELF_CONTACT_NAMES, SelfContactTracker
from deep.data.collection.shim_report import shim_report
from deep.data.collection.shim_saturation import ShimSaturation, speed_band_of
from deep.data.pack.offline_labels import grip_change_columns
from deep.s2.targets.heads import EXTENDED_HEAD_NAMES, RECORDED_COLUMN_BY_NAME
from tests.data import test_s2data

FAMILY_WITH_ROOM = {"drvA": "f1", "drvB": "f1", "drvC": "f1", "drvD": "f2"}


def _contact(first: int, second: int) -> SimpleNamespace:
    return SimpleNamespace(geom1=first, geom2=second)


def self_contact_labels():
    """Physics-rate contact sets "recent" for the window; clearance comes from the tick probe."""
    probe = SimpleNamespace(
        robot_geoms={1, 2, 3}, read=lambda data: SimpleNamespace(min_clearance_m=0.04)
    )
    tracker = SelfContactTracker(probe, window_s=1.0)
    data = SimpleNamespace(time=0.10, ncon=2, contact=[_contact(0, 1), _contact(5, 2)])
    tracker.read(None, data)  # terrain-robot only: no self contact
    assert tracker.columns(data) == {"self_contact_recent": 0.0, "min_self_clearance_m": 0.04}
    data.contact = [_contact(1, 3)]
    data.time = 0.205
    normal, _, _ = tracker.read(None, data)
    assert normal.shape == (1,) and tracker.metadata()["first_self_contact_s"] == 0.205
    data.ncon, data.time = 0, 1.2
    assert tracker.columns(data)["self_contact_recent"] == 1.0
    data.time = 1.21
    assert tracker.columns(data)["self_contact_recent"] == 0.0
    off = CollectionConfig.from_dict(
        dict(scripts="s", drivers=["d"], out="o", duration=1, cmd_mode="x", hold="x")
        | {"episode_timeout": 1}
    )
    on = CollectionConfig.from_dict(off.to_dict() | {"self_contact_label": True})
    assert off.extra_truth_names() == [] and "self_contact_label" not in off.to_dict()
    assert on.extra_truth_names() == list(SELF_CONTACT_NAMES) and on.self_contact_window_s == 1.0
    assert EXTENDED_HEAD_NAMES[-2:] == list(SELF_CONTACT_NAMES)


def _shim_runtime() -> SimpleNamespace:
    wheel = np.tile([False, False, False, True], 4)
    return SimpleNamespace(
        raw_action_clip=1.0,
        per_joint_kind=np.where(wheel, "velocity", "position"),
        action_to_joint=np.arange(16),
        per_joint_scale=np.full(16, 0.5),
        default_joint_pos=np.zeros(16),
        target_lo=np.full(16, -0.4),
        target_hi=np.full(16, 0.4),
        actuator=SimpleNamespace(limits=lambda speed: (np.full(16, -20.0), np.full(16, 20.0))),
    )


def shim_saturation():
    """A shifted leg target past the clamp or a torque past the limit flags the tick."""
    assert [speed_band_of(speed) for speed in (0.5, 1.0, -4.0, 9.0, 11.0)] == [0, 1, 2, 5, 5]
    runtime = _shim_runtime()
    runtime.kp, runtime.kd = np.full(16, 40.0), np.full(16, 1.0)
    saturation = ShimSaturation()
    state = (np.zeros(16), np.zeros(16))
    saturation.check(runtime, np.full(16, 0.1), state, 2.0)  # 4 N m: inside
    saturation.check(runtime, np.full(16, 0.45), state, 6.0)  # past the 0.4 rad clamp
    saturation.check(runtime, np.full(16, 0.39), (np.full(16, -0.2), np.zeros(16)), 9.5)
    record = saturation.metadata()
    assert record["shim_saturated"] and record["shim_saturated_ticks"] == 2
    assert record["shim_target_clamp_ticks"] == 1 and record["shim_torque_clip_ticks"] == 1
    assert record["shim_saturated_ticks_by_band"]["5-8"] == 1
    assert record["shim_saturated_ticks_by_band"]["9+"] == 1
    assert record["shim_max_command_m_s"] == 9.5
    shim = DriverShim(runtime, np.full(16, 1.0), "velocity_ratio")
    shim.install()
    shim.apply(np.zeros(16), np.zeros(16))  # no position given: nothing counted
    assert shim.saturation.saturated_ticks == 0
    shim.apply(np.full(16, 0.95), np.zeros(16), joint_position_rad=np.zeros(16))
    assert shim.saturation.saturated_ticks == 1  # 0.475 rad target is clamped
    report = shim_report([{**record, "driver_shim": True}, {**ShimSaturation().metadata()}])
    assert report["bands"]["8-9"]["episodes"] == 0 and report["bands"]["9+"]["episodes"] == 1
    assert report["bands"]["0-1"]["episodes"] == 1 and report["saturated_episodes"] == 1
    assert report["bands"]["9+"]["saturated_share"] == 1.0


def offline_grip_labels():
    """The rebuilt columns equal the collector's EventTruth.grip_change tick by tick."""
    time_s = np.arange(12) * 0.1
    grip = np.array([0.8] * 3 + [0.4] * 5 + [0.6] * 4)
    columns = grip_change_columns(grip, time_s)
    events = EventTruth(EventTruthConfig(grip_change_heads=True), float(grip[0]))
    for tick, (elapsed_s, value) in enumerate(zip(time_s, grip, strict=True)):
        expected = events.grip_change(float(elapsed_s), float(value))
        for name, number in expected.items():
            observed = columns[name][tick]
            assert (math.isnan(number) and math.isnan(observed)) or observed == number, name


def offline_pack(directory: Path):
    """A pack with offline grip labels has the extended width and the rebuilt columns."""
    folder, *_ = test_s2data.write_folder(directory / "raw", 0, 21)
    split_path = directory / "split.json"
    split.make_split([folder], split_path, gait_family=test_s2data.FAMILY)
    writer = pack.PackWriter(
        [folder], split_path, directory / "pack", offline_labels=["grip_change"]
    )
    manifest = writer.write()
    assert manifest["truth_names"] == EXTENDED_HEAD_NAMES
    assert manifest["offline_labels"]["sets"] == ["grip_change"]
    view = pack.open_packed(directory / "pack")
    grip_column = RECORDED_COLUMN_BY_NAME["grip"]
    for episode in view.episodes(("truth", "t")):
        truth = np.asarray(episode["truth"])
        rebuilt = grip_change_columns(truth[:, grip_column], np.asarray(episode["t"]))
        np.testing.assert_array_equal(
            truth[:, RECORDED_COLUMN_BY_NAME["grip_lower_bound"]],
            rebuilt["grip_lower_bound"].astype(np.float32),
        )
    try:
        pack.PackWriter([folder], split_path, directory / "pack").write()
    except ValueError as error:
        assert "offline labels" in str(error)
    else:
        raise AssertionError("a pack with other offline labels was accepted")


def second_heldout(directory: Path):
    """The Q9 rule holds out the training driver with the fewest episodes, reported."""
    from deep.data.split.cli import main as split_main  # noqa: PLC0415

    folders = [
        str(test_s2data.write_folder(directory / f"raw{index}", 0, 30 + index)[0])
        for index in range(2)
    ]
    family_path = directory / "family.json"
    family_path.write_text(json.dumps(FAMILY_WITH_ROOM))
    os.environ["GAIT_FAMILY"] = str(family_path)
    source_path = directory / "round3.json"
    base_args = ["--dirs", ",".join(folders)]
    assert split_main([*base_args, "--out", str(source_path), "--heldout", "drvA"]) == 0
    out = directory / "split.json"
    assert (
        split_main(
            [
                *base_args,
                "--out",
                str(out),
                "--source-split",
                str(source_path),
                "--second-heldout",
                "fewest-training",
                "--never-heldout",
                "drvD",
            ]
        )
        == 0
    )
    choice = json.loads((directory / "split_heldout_choice.json").read_text())
    counts = choice["training_driver_counts"]
    candidates = [name for name in ("drvB", "drvC") if counts[name]]
    assert choice["first"] == "drvA"
    assert choice["second"] == min(candidates, key=lambda name: (counts[name], name))
    manifest = split.load_split(out)
    assert manifest["heldout_drivers"] == [choice["first"], choice["second"]]
    assert manifest["test_hashes"] == split.load_split(source_path)["test_hashes"]


def collection_cohorts(directory: Path):
    """S2-1 replaces train while C4 adds validation and the sealed test stays fixed."""
    from deep.data.split.cli import main as split_main  # noqa: PLC0415

    second_heldout(directory)
    source = directory / "split.json"
    original = split.load_split(source)
    validation, *_ = test_s2data.write_folder(directory / "c4", 0, 761)
    training, *_ = test_s2data.write_folder(directory / "s2-1", 0, 762)
    for path in validation.glob("part_*.json"):
        part = json.loads(path.read_text())
        for episode in part["episodes"]:
            episode["motor_change_times_s"] = [0.1]
        path.write_text(json.dumps(part))
    dirs = [directory / "raw0", directory / "raw1", validation, training]
    out = directory / "cohorts.json"
    assert (
        split_main(
            [
                "--dirs",
                ",".join(map(str, dirs)),
                "--out",
                str(out),
                "--source-split",
                str(source),
                "--preserve-source-sets",
                "--replace-source-training",
                "--heldout-drivers",
                *original["heldout_drivers"],
                "--train-dirs",
                str(training),
                "--validation-dirs",
                str(validation),
            ]
        )
        == 0
    )
    cohort_split = split.load_split(out)
    assert cohort_split["test_hashes"] == original["test_hashes"]
    for key, name in original["set_of"].items():
        if name == "train":
            assert key in cohort_split["excluded"]
        else:
            assert cohort_split["set_of"][key] == name
    for folder, expected in ((validation, "val_score"), (training, "train")):
        added_sets = {
            name
            for key, name in cohort_split["set_of"].items()
            if key.startswith(folder.name + "/")
        }
        assert added_sets == {expected}
    problems = []
    rebuilt = check_partition(cohort_split, dirs, split.folder_names(dirs), problems)
    assert not problems and rebuilt["status"] == "pass", (problems, rebuilt)


def run(directory):
    """Run every check with files in the given scratch directory."""
    directory = Path(directory)
    results = []
    for test, args in (
        (self_contact_labels, ()),
        (shim_saturation, ()),
        (offline_grip_labels, ()),
        (offline_pack, (directory / "offline",)),
        (second_heldout, (directory / "heldout",)),
        (collection_cohorts, (directory / "cohorts",)),
    ):
        try:
            test(*args)
        except Exception:
            results.append((test.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((test.__name__, "pass", ""))
    return results

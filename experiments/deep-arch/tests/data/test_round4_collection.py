"""CPU checks for event collection, driver holdout, motor scheduling, and damping."""

import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deep.data import labels, pack, split
from deep.data.collection.damping_shim import OFFICIAL_LEG_KP, DriverShim
from deep.data.collection.event_truth import EventTruth, EventTruthConfig
from deep.data.collection.motor_changes import MotorChangeConfig
from deep.s2.targets.heads import RECORDED_COLUMN_BY_NAME
from tests.data import test_s2data


def event_labels():
    """Check the legacy drop label, the height floor, push window, and grip transition."""
    legacy = EventTruth(EventTruthConfig(), 0.8)
    recent = EventTruth(EventTruthConfig(0.03, 2.0, True, 0.3), 0.8)
    assert legacy.config.extra_names() == []
    for height_m, expected in ((0.01, 0), (0.05, 1)):
        assert legacy.drop(0.1, height_m)["drop_recent"] == 1
        row = recent.drop(0.1, height_m)
        assert row["drop_recent"] == expected and row["drop_recent_v3"] == 1
        assert row["drop_height_log"] == math.log(height_m)
    assert math.isnan(recent.drop(0.4, 0.05)["drop_height_log"])
    assert recent.drop(0.4, 0.05)["drop_recent_v3"] == 1
    world = SimpleNamespace(
        pushes=[(0.1, 0.1, 0), (1.0, 0.5, 0)],
        scripted_push=None,
        scene=SimpleNamespace(mass_kg=10),
    )
    assert recent.push(world, 0.2, True)["push_recent"] == 0
    assert recent.push(world, 1.2, True)["push_impulse_log"] == math.log(5)
    # The window runs from the end of the 0.1 s push: 1.0 + 0.1 + 0.3 s.
    assert recent.push(world, 1.35, True)["push_recent"] == 1
    assert recent.push(world, 1.45, True)["push_recent"] == 0
    before = recent.grip_change(0.0, 0.8)
    assert math.isnan(before["grip_ratio_log"])
    assert math.isnan(before["time_since_grip_change_s"])
    assert before["grip_changed_recent"] == 0
    changed = recent.grip_change(1.0, 0.4)
    assert changed["grip_changed_recent"] == 1
    assert changed["grip_ratio_log"] == math.log(0.5)
    assert changed["grip_lower_bound"] == 0.4
    elapsed = recent.grip_change(1.5, 0.4)
    assert elapsed["grip_changed_recent"] == 0
    assert elapsed["time_since_grip_change_s"] == 0.5


def extended_pack(directory: Path):
    """Preserve a configured push window in a pack containing old episodes."""
    folder, *_ = test_s2data.write_folder(directory / "extended", 0, 11)
    old_folder, *_ = test_s2data.write_folder(directory / "old", 1, 12, old=True)
    metadata_path = folder / "collect.json"
    metadata = json.loads(metadata_path.read_text())
    options = EventTruthConfig(drop_min_height_m=0.03, event_window_s=0.3)
    names = options.extra_names()
    metadata["truth_names"] += names
    metadata_path.write_text(json.dumps(metadata))
    for path in folder.glob("part_*.npz"):
        with np.load(path) as saved:
            arrays = dict(saved)
        columns = {name: np.zeros(len(arrays["t"])) for name in names}
        columns["drop_recent_v3"][:] = 1
        columns["drop_height_log"][:] = math.log(0.01)
        arrays["truth"] = np.column_stack([arrays["truth"], *columns.values()])
        np.savez_compressed(path, **arrays)
    folders = [folder, old_folder]
    split_path = directory / "split.json"
    split.make_split(folders, split_path, gait_family=test_s2data.FAMILY)
    output = directory / "pack"
    pack.PackWriter(folders, split_path, output).write()
    view = pack.open_packed(output)
    assert view.arrays["truth"].shape[1] == len(RECORDED_COLUMN_BY_NAME)
    seen = set()
    for episode in view.episodes(("truth", "t")):
        is_extended = episode["key"].startswith("extended/")
        seen.add(is_extended)
        values = labels.labels(
            episode["truth"],
            ["push_recent", "drop_recent_v3"],
            time_s=episode["t"],
            world=episode["world"],
        )
        if is_extended:
            assert (values[:, 0] == 0).all() and (values[:, 1] == 1).all()
        else:
            np.testing.assert_array_equal(
                values[:, 1], episode["truth"][:, RECORDED_COLUMN_BY_NAME["drop_recent"]]
            )
    assert seen == {False, True}


def heldout_drivers(directory: Path):
    """Keep the legacy hash stable and withhold two explicitly named drivers."""
    folder, *_ = test_s2data.write_folder(directory / "dual", 0, 13)
    records, metadata = split.scan([folder])
    families = dict.fromkeys(test_s2data.DRIVERS, "walk")
    default = split.build(records, metadata, families)
    explicit = split.build(
        records,
        metadata,
        families,
        options=split.SplitOptions(heldout_drivers=[default["heldout_driver"]]),
    )
    assert default["split_hash"] == explicit["split_hash"]
    heldout = ["drvA", "drvC"]
    path = directory / "split.json"
    split.make_split(
        [folder], path, gait_family=families, options=split.SplitOptions(heldout_drivers=heldout)
    )
    dual = split.load_split(path)
    assert split.check_split(dual, records) == []
    assert dual["heldout_drivers"] == heldout and dual["split_hash"] != default["split_hash"]
    by_key = {record["key"]: record["driver"] for record in records}
    assert {by_key[key] for key in dual["sets"]["val_heldout"]} == set(heldout)
    for name in ("train", "val_fit", "val_score"):
        assert set(heldout).isdisjoint(by_key[key] for key in dual["sets"][name])

    counts = split.training_driver_counts(dual, records)
    assert sum(counts.values()) == len(dual["sets"]["train"])
    assert all(counts[driver] == 0 for driver in heldout)


def motor_change_schedule():
    """A disabled schedule consumes no randomness. Enabled ticks are interior and distinct."""
    rng = np.random.default_rng(4)
    assert MotorChangeConfig().ticks(20, rng) == ()
    assert rng.random() == np.random.default_rng(4).random()
    ticks = MotorChangeConfig(1.0, 3, 0.8).ticks(20, rng)
    assert len(set(ticks)) == 3 and tuple(sorted(ticks)) == ticks
    assert min(ticks) > 0 and max(ticks) < 20


def damping_shim():
    """The evaluator target mapping produces torque equal to the driver's gains."""
    wheel = np.tile([False, False, False, True], 4)
    gains = np.tile([1.15, 0.2, 0.05, 0.9], 4)
    # Not its own inverse, so a gather / scatter mix-up fails (evaluator scatters).
    order = np.roll(np.arange(16), 1)
    runtime = SimpleNamespace(
        raw_action_clip=1.0,
        per_joint_kind=np.where(wheel, "velocity", "position"),
        action_to_joint=order,
        per_joint_scale=np.linspace(0.2, 0.7, 16),
        actuator=SimpleNamespace(),
    )
    speed_rad_s = np.linspace(-6, 8, 16)
    positions_rad = np.linspace(-0.1, 0.1, 16)
    action = np.linspace(-1.2, 1.2, 16)

    def to_joint_targets(actions):
        # sim2sim_mujoco_dhav1w.py:1578-1587: targets[action_to_joint[a]] = action[a] * scale[j]
        joint_targets = np.zeros(16)
        joint_targets[order] = actions * runtime.per_joint_scale[order]
        return joint_targets

    targets = to_joint_targets(np.clip(action, -1, 1))
    for mode in ("none", "velocity_ratio"):
        for kp_factor, kd_factor in ((1.0, 1.0), (0.9, 1.3)):
            runtime.raw_action_clip = 1.0
            shim = DriverShim(runtime, gains, mode)
            shim.install(kp_factor=kp_factor, kd_factor=kd_factor)
            assert runtime.raw_action_clip is None
            corrected = to_joint_targets(shim.apply(action, speed_rad_s))
            torque = np.where(
                wheel,
                runtime.kd * (corrected - speed_rad_s),
                runtime.kp * (corrected - positions_rad) - runtime.kd * speed_rad_s,
            )
            # Expected: the plant with the driver's own damping, both scaled by the world.
            expected = np.where(
                wheel,
                gains * kd_factor * (targets - speed_rad_s),
                OFFICIAL_LEG_KP * kp_factor * (targets - positions_rad)
                - gains * kd_factor * speed_rad_s,
            )
            np.testing.assert_allclose(torque[~wheel], expected[~wheel], rtol=0, atol=1e-6)
            if mode == "velocity_ratio":
                np.testing.assert_allclose(torque[wheel], expected[wheel], rtol=0, atol=1e-6)
            else:
                np.testing.assert_allclose(corrected[wheel], targets[wheel], rtol=0, atol=1e-6)


def run(directory):
    """Run collection logic with files in the given scratch directory."""
    directory = Path(directory)
    results = []
    for test, args in (
        (event_labels, ()),
        (extended_pack, (directory / "labels",)),
        (heldout_drivers, (directory / "heldout",)),
        (motor_change_schedule, ()),
        (damping_shim, ()),
    ):
        try:
            test(*args)
        except Exception:
            results.append((test.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((test.__name__, "pass", ""))
    return results

"""D53 resistance corrections and push exclusions on synthetic collect folders."""

import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from deep.data import cleaning, pack, split
from deep.data.cleaning.mass_fix import (
    DROP_REASON,
    build_mass_fix,
    load_mass_fix,
    recompute_resistance,
    write_mass_fix,
)
from deep.data.cleaning.mass_scene_check import world_rows
from deep.s2.targets import RECORDED_COLUMN_BY_NAME
from tests.data.test_s2data import FAMILY, write_folder

WRONG_MASS_EPISODES = {0, 1, 2, 3, 4, 5, 6}
PUSH_COUNT_BY_EPISODE = {0: 1, 2: 1, 4: 1, 8: 1}
PUSH_SPEED_BY_EPISODE_M_S = {0: 0.8, 4: 0.8, 8: 0.8}
PUSH_TICK_BY_EPISODE = {0: 10, 2: 10, 3: 5, 8: 10}
FALL_TICK_BY_EPISODE = {0: 40, 8: 5}
# Captured from the split builder before D53 (git HEAD builder.py), seed 1, drvA held out,
# on this fixture with link_mass 1.1 on episode 8 (29 Nov).
BASELINE_SPLIT_SHA256 = "23367dcf0c31302ec9544859ad7ef654f096230fb9f7aa283df36ee260ff5e93"


def _write_worlds(directory):
    world_path = directory / "worlds.npz"
    with np.load(world_path) as archive:
        worlds, names = archive["worlds"], archive["names"]
    columns = {name: index for index, name in enumerate(names)}
    for name in ("start", "push_count", "push_dv"):
        worlds[:, columns[name]] = 0.0
    worlds[3, columns["start"]] = 3.0
    for episode_index, count in PUSH_COUNT_BY_EPISODE.items():
        worlds[episode_index, columns["push_count"]] = count
    for episode_index, speed_m_s in PUSH_SPEED_BY_EPISODE_M_S.items():
        worlds[episode_index, columns["push_dv"]] = speed_m_s
    # The collector scales the robot bodies by link_mass: 22.91 kg x link_mass + payload.
    worlds[:, columns["link_mass"]] = 1.0
    worlds[8, columns["link_mass"]] = 1.1
    np.savez_compressed(world_path, worlds=worlds, names=names)
    return worlds[:, columns["payload_kg"]], worlds[:, columns["link_mass"]]


def _collector_resistance(truth, mass_kg):
    columns = RECORDED_COLUMN_BY_NAME
    rolling = truth[:, columns["rolling"]].astype(np.float64)
    air_drag_m2 = truth[:, columns["air_drag"]].astype(np.float64)
    velocity_body_m_s = truth[:, [columns[name] for name in ("vx", "vy", "vz")]].astype(np.float64)
    speed_m_s = np.linalg.norm(velocity_body_m_s, axis=1)
    return rolling + 0.5 * 1.225 * air_drag_m2 * speed_m_s**2 / (mass_kg * 9.81)


def _write_episode_truth(truth, episode_index, mass_kg):
    columns = RECORDED_COLUMN_BY_NAME
    truth[:, columns["air_drag"]] = 0.2
    truth[:, columns["vz"]] = 0.4
    truth[:, columns["push_recent"]] = 0
    truth[:, columns["fall"]] = 0
    if episode_index in PUSH_TICK_BY_EPISODE:
        truth[PUSH_TICK_BY_EPISODE[episode_index] :, columns["push_recent"]] = 1
    if episode_index in FALL_TICK_BY_EPISODE:
        truth[FALL_TICK_BY_EPISODE[episode_index] :, columns["fall"]] = 1
    truth[:, columns["resistance"]] = _collector_resistance(truth, mass_kg)


def _write_parts(directory, world_masses):
    payloads_kg, link_masses = world_masses
    for part_path in sorted(directory.glob("part_*.npz")):
        sidecar_path = part_path.with_suffix(".json")
        with np.load(part_path) as archive:
            arrays = dict(archive)
        metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))
        for episode in metadata["episodes"]:
            episode_index = episode["episode"]
            episode_rows = np.flatnonzero(arrays["epi"] == episode_index)
            if not episode_rows.size:
                continue
            mass_kg = 22.91 * float(link_masses[episode_index]) + float(payloads_kg[episode_index])
            if episode_index in WRONG_MASS_EPISODES:
                mass_kg += 100.0
            if episode_index != 9:
                episode["mass_kg"] = mass_kg
            truth = arrays["truth"][episode_rows]
            _write_episode_truth(truth, episode_index, mass_kg)
            arrays["truth"][episode_rows] = truth
        sidecar_path.write_text(json.dumps(metadata), encoding="utf-8")
        np.savez_compressed(part_path, **arrays)


def _directories(output_directory):
    first, *_ = write_folder(output_directory / "synthetic_alpha" / "collect_1", 0, 11)
    second, *_ = write_folder(output_directory / "synthetic_beta" / "collect_2", 1, 12)
    _write_parts(first, _write_worlds(first))
    return [first, second]


def _assert_rejected(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected ValueError containing {message!r}")


def _split_case(directories, output_directory, fix):
    records, folders = split.scan(directories)
    placement = split.SplitOptions(seed=1, heldout="drvA")
    baseline = split.build(records, folders, FAMILY, options=placement)
    split_path = output_directory / "split.json"
    split.make_split(
        directories,
        split_path,
        gait_family=FAMILY,
        options=split.SplitOptions(
            seed=placement.seed,
            heldout=placement.heldout,
            drop=fix["drop"],
            drop_source_sha256=fix["sha256"],
        ),
    )
    return baseline, split_path, split.load_split(split_path)


def test_recompute_right_mass(output_directory):
    directories = _directories(output_directory)
    episode = next(
        episode
        for episode in split.iter_episodes(directories[0], "collect_1", arrays=("truth",))
        if episode["idx"] == 8
    )
    truth = episode["truth"]
    assert episode["world"]["link_mass"] == 1.1
    resistance = recompute_resistance(
        truth, episode["world"]["payload_kg"], episode["world"]["link_mass"]
    )
    assert resistance.dtype == np.float64
    np.testing.assert_allclose(
        resistance, truth[:, RECORDED_COLUMN_BY_NAME["resistance"]], atol=1e-6
    )


def test_scan_push_and_mass_rules(output_directory):
    directories = _directories(output_directory)
    fix = build_mass_fix(directories, 2)
    assert fix == build_mass_fix(directories[::-1], 1)
    expected_relabel = [f"collect_1/part_000/{index}" for index in sorted(WRONG_MASS_EPISODES)]
    assert fix["relabel"] == expected_relabel
    assert fix["drop"] == {expected_relabel[index]: DROP_REASON for index in (0, 3)}
    assert fix["folders"] == {
        directory.name: split.fingerprint(directory) for directory in directories
    }
    overall = fix["stats"]["overall"]
    data_set = fix["stats"]["by_data_set"]["synthetic_alpha"]
    assert overall["episodes"] == 27
    assert overall["missing_mass"] == 14
    assert data_set["wrong_mass"] == {"count": 7, "share": 0.5}
    assert data_set["pushed"] == {"wrong": 2, "right": 1}
    assert data_set["push_count_without_label"] == 1
    assert data_set["falls"]["wrong"]["fall_within_1s_of_first_push"] == 0.5
    assert data_set["falls"]["right"]["fall_within_1s_of_first_push"] == 0.0
    assert data_set["right_mass_equality"]["episodes_above_tolerance"] == 0
    assert data_set["relabel_shift"]["max"] > 0


def test_split_applies_drops_after_placement(output_directory):
    directories = _directories(output_directory)
    fix = build_mass_fix(directories, 1)
    baseline, split_path, partition = _split_case(directories, output_directory, fix)
    assert baseline["split_hash"] == BASELINE_SPLIT_SHA256
    assert "dropped" not in baseline and "drop_source_sha256" not in baseline
    assert partition["drop_source_sha256"] == fix["sha256"]
    for name, keys in baseline["sets"].items():
        assert partition["sets"][name] == sorted(set(keys) - fix["drop"].keys())
        assert partition["dropped"][name] == len(keys) - len(partition["sets"][name])
    dropped_hashes = {split.key_hash(key) for key in fix["drop"]}
    remaining_hashes = sorted(set(baseline["test"]["sha256"]) - dropped_hashes)
    assert partition["test"] == {"n": len(remaining_hashes), "sha256": remaining_hashes}
    assert partition["dropped"]["test"] == partition["dropped"]["val_heldout"] == 1
    for key, reason in fix["drop"].items():
        assert partition["excluded"][key] == reason
        assert split.set_of(partition, key) == "excluded"
    records, folders = split.scan(directories)
    assert split.check_split(partition, records) == []
    assert (
        cleaning.raw_checks(directories, split_json=split_path)["split_rebuild"]["status"] == "pass"
    )
    _assert_rejected(
        lambda: split.build(
            records, folders, FAMILY, options=split.SplitOptions(drop={"absent": "x"})
        ),
        "absent from the scan",
    )


def _assert_corrected_shard(directory, key_column, raw, fix):
    with (directory / "manifest.json").open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    packed_truth = np.load(directory / "truth.npy")
    offsets = np.load(directory / "epi_offsets.npy")
    resistance_column = RECORDED_COLUMN_BY_NAME["resistance"]
    corrected_count = 0
    for index, key in enumerate(np.load(directory / f"{key_column}.npy")):
        episode = raw[key]
        truth = episode["truth"]
        stored = packed_truth[offsets[index] : offsets[index + 1], resistance_column]
        if episode["key"] in fix["relabel"]:
            corrected_count += 1
            payload_kg = episode["world"]["payload_kg"]
            link_mass = episode["world"].get("link_mass", 1.0)
            expected = _collector_resistance(truth, 22.91 * link_mass + payload_kg).astype(
                np.float32
            )
            assert np.any(stored != truth[:, resistance_column])
        else:
            expected = truth[:, resistance_column]
        np.testing.assert_array_equal(stored, expected)
    assert manifest["label_fix"] == dict(
        rule=fix["rule"], sha256=fix["sha256"], relabelled_episodes=corrected_count
    )
    return corrected_count


def test_pack_relabels_and_records_provenance(output_directory):
    directories = _directories(output_directory)
    fix = build_mass_fix(directories, 1)
    _, split_path, partition = _split_case(directories, output_directory, fix)
    fix_path = output_directory / "fix.json"
    write_mass_fix(fix_path, fix)
    assert load_mass_fix(fix_path) == fix
    pack_path = output_directory / "pack"
    writer = pack.PackWriter(directories, split_path, pack_path, label_fix=fix_path)
    manifest = writer.write()
    assert writer.write() == manifest
    raw = {
        episode["key"]: episode
        for directory in directories
        for episode in split.iter_episodes(directory, directory.name, arrays=("truth",))
    }
    raw_with_hashed_keys = {split.key_hash(key): episode for key, episode in raw.items()}
    corrected_main = _assert_corrected_shard(pack_path, "epi_key", raw, fix)
    corrected_test = _assert_corrected_shard(
        pack_path / manifest["sealed"]["dir"], "epi_key_sha256", raw_with_hashed_keys, fix
    )
    expected_count = sum(split.set_of(partition, key) != "excluded" for key in fix["relabel"])
    assert corrected_main > 0
    assert corrected_main + corrected_test == expected_count
    _assert_rejected(
        pack.PackWriter(directories, split_path, pack_path).write, "different label fix"
    )
    fix_path.write_text(json.dumps(dict(fix, version=99)), encoding="utf-8")
    _assert_rejected(writer.write, "mass fix sha256")
    write_mass_fix(fix_path, build_mass_fix(directories[:1], 1))
    _assert_rejected(writer.write, "label fix fingerprint for collect_2")


def test_mass_scene_world_rows(_output_directory):
    rows = list(world_rows())
    families = {row.family for row in rows}
    assert {
        "flat",
        "slope",
        "side_slope",
        "soil",
        "turf",
        "bump",
        "obstacle",
        "smooth",
        "wave",
        "stairs",
        "drop_deck",
    } == families
    assert len(rows) == 3 * 3 * len(families)  # payloads x link_mass factors
    for family in families:
        assert {row.parameters["payload_kg"] for row in rows if row.family == family} == {0, 5, 20}


def run(output_directory):
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check(output_directory / name)
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


def main():
    scratch_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="mass-fix-", dir=scratch_root) as directory:
        results = run(Path(directory))
    for name, status, note in results:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    return int(any(status != "pass" for _, status, _ in results))


if __name__ == "__main__":
    raise SystemExit(main())

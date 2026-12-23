"""Build, persist, and validate grouped episode splits."""

import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep.data.split.groups import (
    SPLIT_VERSION,
    GroupPlacement,
    place_groups,
    world_groups,
)
from deep.data.split.heldout import HELDOUT_RULE, heldout_driver
from deep.data.split.keys import key_hash, scan, sha

FRAC = (0.64, 0.16, 0.20)
SETS = ("train", "val_fit", "val_score", "val_heldout")


@dataclass(frozen=True, kw_only=True)
class SplitOptions:
    """Set placement options and optional episode exclusions."""

    seed: int = 0
    frac: Sequence[float] = FRAC
    heldout: str | None = None
    heldout_drivers: Sequence[str] | None = None
    drop: Mapping[str, str] | None = None
    drop_source_sha256: str | None = None
    sealed_test_hashes: frozenset[str] | None = None
    anchor_sets: Mapping[str, str] | None = None
    source_folders: Mapping[str, Any] | None = None
    train_folders: frozenset[str] = frozenset()
    validation_folders: frozenset[str] = frozenset()


def _canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _driver_counts(records: Sequence[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    statistics: dict[str, tuple[int, int]] = {}
    for record in records:
        name = record["driver"]
        episode_count, falls = statistics.get(name, (0, 0))
        statistics[name] = (episode_count + 1, falls + int(record["fell"]))
    return statistics


def _allocate_sets(
    records_by_group: dict[str, list[dict[str, Any]]],
    heldout: tuple[str, ...],
    options: SplitOptions,
) -> tuple[dict[str, list[str]], list[str], dict[str, str]]:
    sets: dict[str, list[str]] = {name: [] for name in SETS}
    excluded, test_keys = {}, []
    reserved = _reserve_groups(records_by_group, options, heldout, (sets, test_keys, excluded))
    remaining = {
        group: len(records)
        for group, records in records_by_group.items()
        if group not in reserved and all(record["driver"] not in heldout for record in records)
    }
    for group, records in records_by_group.items():
        if group in remaining or group in reserved:
            continue
        for record in records:
            if record["driver"] in heldout:
                sets["val_heldout"].append(record["key"])
            else:
                excluded[record["key"]] = f"shares world group {group} with the held-out driver"
    assigned = place_groups(
        sorted(remaining),
        remaining,
        GroupPlacement(
            options.frac if options.sealed_test_hashes is None else options.frac[:2],
            ("train", "val", "test") if options.sealed_test_hashes is None else ("train", "val"),
            options.seed,
            "sets",
        ),
    )
    validation_groups = sorted(group for group, name in assigned.items() if name == "val")
    validation_sets = place_groups(
        validation_groups,
        remaining,
        GroupPlacement((0.5, 0.5), ("val_fit", "val_score"), options.seed, "half"),
    )
    for group, assigned_name in assigned.items():
        set_name = validation_sets.get(group, assigned_name)
        destination = test_keys if set_name == "test" else sets[set_name]
        destination.extend(record["key"] for record in records_by_group[group])
    return sets, test_keys, excluded


def _reserve_groups(
    groups: dict[str, list[dict[str, Any]]],
    options: SplitOptions,
    heldout: tuple[str, ...],
    destinations: tuple[dict[str, list[str]], list[str], dict[str, str]],
) -> set[str]:
    sets, test_keys, excluded = destinations
    reserved = set()
    for group, records in groups.items():
        sealed = (
            {row["key"] for row in records if key_hash(row["key"]) in options.sealed_test_hashes}
            if options.sealed_test_hashes is not None
            else set()
        )
        forced_val = options.validation_folders & {row["folder"] for row in records}
        forced_train = options.train_folders & {row["folder"] for row in records}
        if sealed:
            test_keys.extend(sealed)
            excluded.update(
                (row["key"], "shares a sealed world group")
                for row in records
                if row["key"] not in sealed
            )
        elif options.anchor_sets is not None and any(
            row["key"] in options.anchor_sets for row in records
        ):
            _reserve_anchored(group, records, options.anchor_sets, sets, excluded)
        elif any(row["driver"] in heldout for row in records):
            if options.anchor_sets is None:
                continue
            excluded.update(
                (row["key"], "new episode shares a world group with a held-out driver")
                for row in records
            )
        elif forced_val or forced_train:
            target, folders = ("val_score", forced_val) if forced_val else ("train", forced_train)
            for row in records:
                if row["folder"] in folders:
                    sets[target].append(row["key"])
                else:
                    excluded[row["key"]] = f"shares a world group with a reserved {target} folder"
        else:
            continue
        reserved.add(group)
    return reserved


def _reserve_anchored(
    group: str,
    records: list[dict[str, Any]],
    anchors: Mapping[str, str],
    sets: dict[str, list[str]],
    excluded: dict[str, str],
) -> None:
    placements = {anchors[row["key"]] for row in records if row["key"] in anchors}
    if len(placements - {"excluded"}) > 1:
        raise ValueError(f"new folders join different existing sets in world group {group}")
    for row in records:
        key = row["key"]
        target = anchors.get(key, "excluded")
        if target == "excluded":
            excluded[key] = f"excluded in source split or shares its world group {group}"
        else:
            sets[target].append(key)


def _drop_episodes(
    sets: dict[str, list[str]],
    test_keys: list[str],
    excluded: dict[str, str],
    drop: Mapping[str, str],
) -> dict[str, int]:
    assigned = {**sets, "test": test_keys}
    unknown = drop.keys() - (excluded.keys() | {key for keys in assigned.values() for key in keys})
    if unknown:
        raise ValueError(f"drop list contains keys absent from the scan: {sorted(unknown)[:5]}")
    dropped = {}
    for name, keys in assigned.items():
        previous_count = len(keys)
        keys[:] = [key for key in keys if key not in drop]
        dropped[name] = previous_count - len(keys)
    excluded.update(drop)
    return dropped


_DEFAULT_SPLIT_OPTIONS = SplitOptions()


def build(
    records: Sequence[dict[str, Any]],
    folders: dict[str, Any],
    gait_family: Mapping[str, str],
    *,
    options: SplitOptions = _DEFAULT_SPLIT_OPTIONS,
) -> dict[str, Any]:
    """Build a reproducible split manifest from collect scan results."""
    if options.source_folders is not None and any(
        folders.get(name) != folder for name, folder in options.source_folders.items()
    ):
        raise ValueError("new split must contain all source folders with their original keys")
    groups = world_groups(records)
    statistics = _driver_counts(records)
    rule_choice = heldout_driver(statistics, gait_family)
    heldout = _resolve_heldout(options, rule_choice, statistics)
    families = {gait_family[name] for name in statistics}
    remaining_families = {gait_family[name] for name in statistics if name not in heldout}
    if remaining_families != families:
        raise ValueError(
            f"holding out {', '.join(heldout)} removes gait family "
            f"{', '.join(sorted(families - remaining_families))} from train"
        )
    records_by_group: dict[str, list[dict[str, Any]]] = {}
    for record, group in zip(records, groups, strict=False):
        records_by_group.setdefault(group, []).append(record)
    sets, test_keys, excluded = _allocate_sets(records_by_group, heldout, options)
    dropped = None
    if options.drop is not None:
        dropped = _drop_episodes(sets, test_keys, excluded, options.drop)
    if (
        options.sealed_test_hashes is not None
        and {key_hash(key) for key in test_keys} != options.sealed_test_hashes
    ):
        raise ValueError("raw folders and exclusions do not preserve the source sealed test")
    visible = {key for keys in sets.values() for key in keys} | excluded.keys()
    manifest: dict[str, Any] = dict(
        version=SPLIT_VERSION,
        seed=int(options.seed),
        frac=list(options.frac),
        key_format="<folder>/<part>/<idx>: folder = shortest unique path suffix, "
        "part = part file stem, idx = episode number in its folder",
        folders=folders,
        gait_family=dict(sorted(gait_family.items())),
        drivers={
            name: dict(
                family=gait_family[name],
                episodes=count,
                falls=falls,
                fall_rate=falls / max(count, 1),
            )
            for name, (count, falls) in sorted(statistics.items())
        },
        heldout_driver=heldout[0],
        heldout_rule=HELDOUT_RULE,
        heldout_rule_pick=rule_choice,
        sets={name: sorted(keys) for name, keys in sets.items()},
        excluded=dict(sorted(excluded.items())),
        test=dict(n=len(test_keys), sha256=sorted(key_hash(key) for key in test_keys)),
        world_group={
            record["key"]: group
            for record, group in zip(records, groups, strict=False)
            if record["key"] in visible
        },
        world_seed={
            record["key"]: record["seed"] for record in records if record["key"] in visible
        },
        counts={
            **{name: len(keys) for name, keys in sets.items()},
            "test": len(test_keys),
            "excluded": len(excluded),
            "total": len(records),
        },
    )
    if options.sealed_test_hashes is not None:
        manifest["preserved_test"] = True
    if options.source_folders is not None:
        manifest["source_folders"] = sorted(options.source_folders)
    if options.train_folders or options.validation_folders:
        manifest["cohort_folders"] = {
            "train": sorted(options.train_folders),
            "val_score": sorted(options.validation_folders),
        }
    if len(heldout) > 1:
        manifest["heldout_drivers"] = list(heldout)
    if dropped is not None:
        manifest.update(dropped=dropped, drop_source_sha256=options.drop_source_sha256)
        if options.sealed_test_hashes is not None:
            manifest["fixed_exclusions"] = dict(sorted(options.drop.items()))
    manifest["split_hash"] = sha(_canonical_json(manifest))
    return manifest


def _resolve_heldout(
    options: SplitOptions, rule_choice: str, statistics: dict[str, tuple[int, int]]
) -> tuple[str, ...]:
    requested = options.heldout_drivers
    if requested is None:
        requested = (options.heldout or rule_choice,)
    elif options.heldout is not None:
        raise ValueError("select either heldout or heldout_drivers")
    if isinstance(requested, str) or not requested or len(set(requested)) != len(requested):
        raise ValueError("heldout_drivers must be a nonempty list of distinct driver names")
    missing = sorted(set(requested) - statistics.keys())
    if missing:
        raise ValueError(f"held-out drivers have no episodes: {missing}")
    return tuple(requested)


def training_driver_counts(
    manifest: dict[str, Any], records: Sequence[dict[str, Any]]
) -> dict[str, int]:
    """Return training episode counts per scanned driver, including zero counts."""
    train_keys = set(manifest["sets"]["train"])
    counts = dict.fromkeys(sorted({record["driver"] for record in records}), 0)
    for record in records:
        counts[record["driver"]] += int(record["key"] in train_keys)
    return counts


def _gait_map(gait_family: Mapping[str, str] | str | Path | None) -> dict[str, str]:
    if gait_family is None:
        raise ValueError(
            "make_split needs gait_family {driver name: family}: the family map is the user's"
        )
    if isinstance(gait_family, (str, Path)):
        with Path(gait_family).open(encoding="utf-8") as family_file:
            stored_family = json.load(family_file)
    else:
        stored_family = gait_family
    return {str(name): str(family) for name, family in stored_family.items()}


def make_split(
    directories: Sequence[str | Path],
    output_path: str | Path,
    *,
    gait_family: Mapping[str, str] | str | Path | None = None,
    options: SplitOptions = _DEFAULT_SPLIT_OPTIONS,
) -> dict[str, Any]:
    """Scan collect folders, atomically write split.json and return it."""
    manifest, _ = _make_split(directories, output_path, gait_family, options)
    return manifest


def _make_split(
    directories: Sequence[str | Path],
    output_path: str | Path,
    gait_family: Mapping[str, str] | str | Path | None,
    options: SplitOptions,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    family_map = _gait_map(gait_family)
    records, folders = scan(directories)
    manifest = build(records, folders, family_map, options=options)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(manifest, output_file, indent=1, sort_keys=True)
    os.replace(temporary_path, output_path)
    return manifest, records


def load_split(path: str | Path) -> dict[str, Any]:
    """Verify a split manifest and add indices for set membership."""
    with Path(path).open(encoding="utf-8") as split_file:
        manifest = json.load(split_file)
    digest = manifest.pop("split_hash", None)
    if digest != sha(_canonical_json(manifest)):
        raise ValueError(f"{path}: split_hash does not match the content (edited by hand?)")
    manifest["split_hash"] = digest
    manifest["set_of"] = {key: name for name, keys in manifest["sets"].items() for key in keys}
    manifest["test_hashes"] = set(manifest["test"]["sha256"])
    return manifest


def set_of(manifest: dict[str, Any], episode_key: str) -> str | None:
    """Find the set of a key, including excluded and sealed episodes."""
    if episode_key in manifest["set_of"]:
        return manifest["set_of"][episode_key]
    if key_hash(episode_key) in manifest["test_hashes"]:
        return "test"
    return "excluded" if episode_key in manifest["excluded"] else None


def _check_placement(
    manifest: dict[str, Any], records: Sequence[dict[str, Any]]
) -> tuple[dict[str, str], list[str]]:
    problems, placement, sets_by_group = [], {}, {}
    heldout = manifest.get("heldout_drivers", [manifest["heldout_driver"]])
    for record, group in zip(records, world_groups(records), strict=False):
        key = record["key"]
        set_name = set_of(manifest, key)
        if set_name is None:
            problems.append(f"{key}: in no set")
            continue
        placement[key] = set_name
        if set_name != "excluded":
            sets_by_group.setdefault(group, set()).add(set_name)
        is_heldout = record["driver"] in heldout
        is_dropped = set_name == "excluded" and (
            "dropped" in manifest or "source_folders" in manifest
        )
        is_sealed = manifest.get("preserved_test") and (
            set_name == "test" or manifest["excluded"].get(key) == "shares a sealed world group"
        )
        if is_heldout and set_name != "val_heldout" and not (is_dropped or is_sealed):
            problems.append(f"{key}: held-out driver episode in {set_name}")
        if set_name == "val_heldout" and not is_heldout:
            problems.append(f"{key}: other driver in val_heldout")
    for group, sets in sets_by_group.items():
        if len(sets) > 1:
            problems.append(f"world group {group} crosses sets {sorted(sets)}")
    return placement, problems


def check_split(manifest: dict[str, Any], records: Sequence[dict[str, Any]]) -> list[str]:
    """Check exclusive membership, world groups, held-out driver and gait coverage."""
    placement, problems = _check_placement(manifest, records)
    counts = Counter(key for keys in manifest["sets"].values() for key in keys)
    problems.extend(f"{key}: in {count} sets" for key, count in counts.items() if count > 1)
    problems.extend(
        f"{key}: in a set and in test" for key in counts if key_hash(key) in manifest["test_hashes"]
    )
    if len(placement) != len(records):
        problems.append(f"{len(records) - len(placement)} episodes not placed")
    family = manifest["gait_family"]
    train_families = {
        family[record["driver"]] for record in records if placement.get(record["key"]) == "train"
    }
    if train_families != {family[name] for name in manifest["drivers"]}:
        problems.append(f"gait families in train {sorted(train_families)}, not all")
    return problems

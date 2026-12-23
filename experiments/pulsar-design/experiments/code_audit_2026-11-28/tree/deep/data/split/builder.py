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
    """Seed, set fractions and optional held-out driver for a split."""

    seed: int = 0
    frac: Sequence[float] = FRAC
    heldout: str | None = None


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
    records_by_group: dict[str, list[dict[str, Any]]], heldout: str, options: SplitOptions
) -> tuple[dict[str, list[str]], list[str], dict[str, str]]:
    sets: dict[str, list[str]] = {name: [] for name in SETS}
    excluded, test_keys = {}, []
    remaining = {
        group: len(records)
        for group, records in records_by_group.items()
        if all(record["driver"] != heldout for record in records)
    }
    for group, records in records_by_group.items():
        if group in remaining:
            continue
        for record in records:
            if record["driver"] == heldout:
                sets["val_heldout"].append(record["key"])
            else:
                excluded[record["key"]] = f"shares world group {group} with the held-out driver"
    assigned = place_groups(
        sorted(remaining),
        remaining,
        GroupPlacement(options.frac, ("train", "val", "test"), options.seed, "sets"),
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


_DEFAULT_SPLIT_OPTIONS = SplitOptions()


def build(
    records: Sequence[dict[str, Any]],
    folders: dict[str, Any],
    gait_family: Mapping[str, str],
    *,
    options: SplitOptions = _DEFAULT_SPLIT_OPTIONS,
) -> dict[str, Any]:
    """Build a reproducible split manifest from collect scan results."""
    groups = world_groups(records)
    statistics = _driver_counts(records)
    rule_choice = heldout_driver(statistics, gait_family)
    heldout = options.heldout or rule_choice
    if heldout not in statistics:
        raise ValueError(f"held-out driver {heldout} has no episodes")
    families = {gait_family[name] for name in statistics}
    remaining_families = {gait_family[name] for name in statistics if name != heldout}
    if remaining_families != families:
        raise ValueError(
            f"holding out {heldout} removes gait family {gait_family[heldout]} from train"
        )
    records_by_group: dict[str, list[dict[str, Any]]] = {}
    for record, group in zip(records, groups, strict=False):
        records_by_group.setdefault(group, []).append(record)
    sets, test_keys, excluded = _allocate_sets(records_by_group, heldout, options)
    visible = {key for keys in sets.values() for key in keys} | excluded.keys()
    manifest = dict(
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
        heldout_driver=heldout,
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
    manifest["split_hash"] = sha(_canonical_json(manifest))
    return manifest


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
    for record, group in zip(records, world_groups(records), strict=False):
        key = record["key"]
        set_name = set_of(manifest, key)
        if set_name is None:
            problems.append(f"{key}: in no set")
            continue
        placement[key] = set_name
        if set_name != "excluded":
            sets_by_group.setdefault(group, set()).add(set_name)
        is_heldout = record["driver"] == manifest["heldout_driver"]
        if is_heldout and set_name != "val_heldout":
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

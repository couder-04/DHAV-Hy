"""Check split membership and reproduce the partition in reverse folder order."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from deep.data import split
from deep.data.cleaning.rules import check_status


def check_partition(
    partition: dict[str, Any],
    directories: Sequence[str | Path],
    names: list[str],
    split_problems: list[str],
) -> dict[str, Any]:
    """Check the partition against the collected records and reproduce it."""
    for directory, name in zip(directories, names, strict=False):
        if name not in partition["folders"]:
            split_problems.append(f"{name}: not in the split")
        elif split.fingerprint(directory) != partition["folders"][name]["fingerprint"]:
            split_problems.append(f"{name}: fingerprint differs from the split's")
    split_records, folders = split.scan(directories)
    split_problems += split.check_split(partition, split_records)
    for name, folder in folders.items():
        if (
            name in partition["folders"]
            and partition["folders"][name]["episodes"] != folder["episodes"]
        ):
            split_problems.append(
                f"{name}: {folder['episodes']} episodes, split has "
                f"{partition['folders'][name]['episodes']}"
            )
    return _rebuild(partition, split_records, folders, directories)


def _rebuild(
    partition: dict[str, Any],
    split_records: list[dict[str, Any]],
    folders: dict[str, Any],
    directories: Sequence[str | Path],
) -> dict[str, Any]:
    """Check whether rebuilt keys and sets are independent of folder order."""
    heldout = (
        partition["heldout_driver"]
        if partition["heldout_driver"] != partition["heldout_rule_pick"]
        else None
    )
    reversed_names = split.folder_names(list(directories)[::-1])[::-1]
    same_names = reversed_names == split.folder_names(directories)
    reversed_records = sorted(split_records, key=lambda record: record["folder"], reverse=True)
    source_names = partition.get("source_folders")
    source_folders = (
        None if source_names is None else {name: folders[name] for name in source_names}
    )
    anchor_sets = None
    if source_folders is not None:
        anchor_sets = {
            key: set_name
            for key, set_name in (
                partition["set_of"] | dict.fromkeys(partition["excluded"], "excluded")
            ).items()
            if key.rsplit("/", 2)[0] in source_folders
        }
    cohorts = partition.get("cohort_folders", {})
    options = split.SplitOptions(
        seed=partition["seed"],
        frac=tuple(partition["frac"]),
        heldout=heldout if "heldout_drivers" not in partition else None,
        heldout_drivers=partition.get("heldout_drivers"),
        drop=partition.get("fixed_exclusions"),
        drop_source_sha256=partition.get("drop_source_sha256"),
        sealed_test_hashes=(
            frozenset(partition["test_hashes"]) if partition.get("preserved_test") else None
        ),
        source_folders=source_folders,
        anchor_sets=anchor_sets,
        train_folders=frozenset(cohorts.get("train", ())),
        validation_folders=frozenset(cohorts.get("val_score", ())),
    )
    if "dropped" in partition and options.drop is None:
        rebuilt = split.build(reversed_records, folders, partition["gait_family"], options=options)
        # Original exclusions can be derived from the world groups and driver.
        drop = {
            key: reason
            for key, reason in partition["excluded"].items()
            if rebuilt["excluded"].get(key) != reason
        }
        options = replace(options, drop=drop, drop_source_sha256=partition["drop_source_sha256"])
    rebuilt = split.build(reversed_records, folders, partition["gait_family"], options=options)
    is_stable = rebuilt["split_hash"] == partition["split_hash"] and same_names
    return dict(
        status=check_status(is_stable),
        same_names=same_names,
        split_hash=partition["split_hash"],
        rebuilt_hash=rebuilt["split_hash"],
    )

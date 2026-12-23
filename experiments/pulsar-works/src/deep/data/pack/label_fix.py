"""Validate and apply a mass fix when writing pack shards."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deep.data.pack.offline_labels import OfflineLabels as OfflineLabels  # noqa: PLC0414
from deep.s2.targets import RECORDED_COLUMN_BY_NAME


@dataclass(frozen=True)
class PackLabelFix:
    """Pack provenance and the episode keys whose resistance should change."""

    rule: str
    sha256: str
    relabel: frozenset[str]

    def apply(self, episode: dict[str, Any]) -> None:
        """Correct the in-memory float32 resistance before labels are derived."""
        if episode["key"] not in self.relabel:
            return
        # Cleaning imports the pack for its checks.
        from deep.data.cleaning.mass_fix import recompute_resistance  # noqa: PLC0415

        truth = episode["truth"]
        truth[:, RECORDED_COLUMN_BY_NAME["resistance"]] = recompute_resistance(
            truth,
            float(episode["world"]["payload_kg"]),
            float(episode["world"].get("link_mass", 1.0)),
        ).astype(np.float32)

    def metadata(self, episode_keys: Sequence[str]) -> dict[str, Any]:
        """Return label fix provenance and the relabel count for a shard."""
        return dict(
            rule=self.rule,
            sha256=self.sha256,
            relabelled_episodes=sum(key in self.relabel for key in episode_keys),
        )


def load_label_fix(path: str | Path, partition: dict[str, Any]) -> PackLabelFix:
    """Verify the fix and its fingerprint for every folder in the split."""
    from deep.data.cleaning.mass_fix import load_mass_fix  # noqa: PLC0415

    fix = load_mass_fix(path)
    fingerprints = fix["folders"]
    for name, folder in partition["folders"].items():
        if "source_folders" in partition and name not in partition["source_folders"]:
            continue
        if fingerprints.get(name) != folder["fingerprint"]:
            raise ValueError(f"{path}: label fix fingerprint for {name} differs from the split")
    return PackLabelFix(fix["rule"], fix["sha256"], frozenset(fix["relabel"]))

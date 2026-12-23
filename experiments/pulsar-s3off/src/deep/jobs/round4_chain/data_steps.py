"""Data steps of the round 4 node chain: collection plan, split + clean + pack, job inputs.

Every step writes into a fresh folder under the chain's OUT and is skipped when its output
manifest is complete (resume). Raw collect folders and the round-3 pack are only read.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep.data.split import load_split
from deep.data.split.keys import folder_meta
from deep.jobs.round2.collection import collected_episodes
from deep.s0.share_axes import AXIS_PARAMETERS

SIDE_BATCH_PREFIX = "s2_round4_batch"  # side_collection's default batch folder prefix
LINE_SEED_STRIDE = 1_000_000  # distinct world seeds per plan line (batches step by 10,000)
# Above every earlier collection seed: round 3 used batch seeds 300,000-1,750,000 (PARAM
# s2_round3_20261127_c, checked 1 Dec), so 400,000 would redraw round-3 worlds.
FIRST_SIDE_SEED = 20_000_000
COHORT_NAMES = ("C4", "S2-1", "S2-6")
EXTRA_DRIVER = "dark_c787840"  # D107, canonical driver name in deep/data/drivers.json


@dataclass(frozen=True)
class CollectionLine:
    """One line of the collection plan: "<name> <target episodes> <collector args...>"."""

    name: str
    target_episodes: int
    collector_arguments: tuple[str, ...]
    first_seed: int

    @property
    def batch_prefix(self) -> str:
        """Keep batch basenames unique across the controlled collection cohorts."""
        return (
            f"{SIDE_BATCH_PREFIX}_{self.name}" if self.name in COHORT_NAMES else SIDE_BATCH_PREFIX
        )


def read_collection_plan(path: Path) -> list[CollectionLine]:
    """Parse the plan file; blank lines and lines starting with # are skipped."""
    lines = []
    for text in path.read_text(encoding="utf-8").splitlines():
        words = text.split()
        if not words or words[0].startswith("#"):
            continue
        if len(words) < 3 or not words[1].isdigit() or int(words[1]) < 1:
            raise ValueError(f"{path}: bad plan line {text!r}")
        line_index = len(lines)
        lines.append(
            CollectionLine(
                words[0],
                int(words[1]),
                tuple(words[2:]),
                FIRST_SIDE_SEED + LINE_SEED_STRIDE * line_index,
            )
        )
    if len({line.name for line in lines}) != len(lines):
        raise ValueError(f"{path}: collection names must be unique")
    return lines


def collection_counts(root: Path, lines: list[CollectionLine]) -> dict[str, dict[str, int]]:
    """Return collected and target episodes per plan line."""
    return {
        line.name: {
            "collected": collected_episodes(root / line.name, line.batch_prefix),
            "target": line.target_episodes,
        }
        for line in lines
    }


def is_collection_complete(counts: dict[str, dict[str, int]]) -> bool:
    """Return whether every plan line reached its target."""
    return all(count["collected"] >= count["target"] for count in counts.values())


def check_collection_plan(lines: list[CollectionLine]) -> None:
    """Verify the D68 quotas and matched K before any controlled collection starts."""
    if {line.name for line in lines} != set(COHORT_NAMES):
        raise ValueError("expected C4, S2-1 and S2-6 collection lines")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--guaranteed-axis-shares", type=json.loads, default={})
    parser.add_argument("--budget", type=int)
    parser.add_argument("--matched-grip-pairs", type=int, default=0)
    controls = {
        line.name: parser.parse_known_args(line.collector_arguments)[0]
        for line in lines
        if line.name in {"S2-1", "S2-6"}
    }
    base, extra = controls["S2-1"], controls["S2-6"]
    shares = base.guaranteed_axis_shares
    if not isinstance(shares, dict) or any(
        type(shares.get(axis)) not in (float, int) or not 0.50 <= shares[axis] <= 1  # D68
        for axis in AXIS_PARAMETERS
    ):
        raise ValueError("S2-1 requires D68 guaranteed-axis shares of at least 0.50")
    if base.budget is None or base.matched_grip_pairs < 1:
        raise ValueError("S2-1 requires an explicit --budget and positive --matched-grip-pairs")
    if base.budget != extra.budget or shares != extra.guaranteed_axis_shares:
        raise ValueError("S2-6 must use S2-1's --budget and --guaranteed-axis-shares (D107)")


def collected_folders(root: Path, lines: list[CollectionLine]) -> list[Path]:
    """Return every batch folder that holds a collect.json, in plan and batch order."""
    return [
        folder
        for line in lines
        for folder in sorted((root / line.name).glob(f"{line.batch_prefix}_*"))
        if (folder / "collect.json").is_file() and any(folder.glob("part_*.npz"))
    ]


def check_cohort_drivers(folders: dict[str, tuple[Path, ...]]) -> None:
    """Keep the D107 driver exclusive to S2-6's incremental training cohort."""
    for cohort, paths in folders.items():
        for path in paths:
            drivers = set(folder_meta(path)["drivers"])
            is_valid = (
                drivers == {EXTRA_DRIVER} if cohort == "S2-6" else EXTRA_DRIVER not in drivers
            )
            if not is_valid:
                raise ValueError(f"{cohort}: {path} has unexpected drivers {sorted(drivers)}")


@dataclass(frozen=True)
class PackInputs:
    """Raw folders, the gait-family map and the split / pack options of one data stage."""

    folders: tuple[Path, ...]
    gait_family: Path
    never_heldout: tuple[str, ...] = ()
    offline_labels: tuple[str, ...] = ()
    source_split: Path | None = None
    label_fix: Path | None = None
    cohorts: "CohortPlacement | None" = None


@dataclass(frozen=True)
class CohortPlacement:
    """New folders forced to train or validation with the source held-out list."""

    heldout: tuple[str, ...]
    train: tuple[Path, ...] = ()
    validation: tuple[Path, ...] = ()


def pack_commands(python: str, inputs: PackInputs, out: Path) -> list[list[str]]:
    """Return the split (second held-out driver, Q9), clean and pack commands into ``out``."""
    directories = ",".join(str(folder) for folder in inputs.folders)
    split_command = [
        python,
        "-m",
        "deep.data.split",
        "--dirs",
        directories,
        "--out",
        str(out / "split.json"),
        "--driver-counts",
    ]
    if inputs.source_split:
        split_command += ["--source-split", str(inputs.source_split)]
    if inputs.cohorts is None:
        split_command += ["--second-heldout", "fewest-training"]
        if inputs.never_heldout:
            split_command += ["--never-heldout", *inputs.never_heldout]
        if inputs.label_fix:
            split_command += ["--drop-list", str(inputs.label_fix)]
    else:
        split_command += ["--preserve-source-sets", "--heldout-drivers", *inputs.cohorts.heldout]
        if inputs.cohorts.train:
            split_command += ["--replace-source-training"]
        for flag, paths in (
            ("--train-dirs", inputs.cohorts.train),
            ("--validation-dirs", inputs.cohorts.validation),
        ):
            if paths:
                split_command += [flag, *map(str, paths)]
    clean = [python, "-m", "deep.data.clean", "--dirs", directories]
    clean += ["--split", str(out / "split.json"), "--out", str(out / "checks.json")]
    pack = [python, "-m", "deep.data.pack", "--dirs", directories]
    pack += ["--split", str(out / "split.json"), "--out", str(out / "pack")]
    if inputs.offline_labels:
        for command in (clean, pack):
            command += ["--offline-labels", *inputs.offline_labels]
    if inputs.label_fix:
        for command in (clean, pack):
            command += ["--label-fix", str(inputs.label_fix)]
    return [split_command, clean, pack]


def pack_outputs(out: Path) -> dict[str, Path]:
    """Return the files whose existence marks each pack step done."""
    return {
        "split": out / "split.json",
        "clean": out / "checks.json",
        "pack": out / "pack" / "manifest.json",
    }


def is_step_complete(step: str, output: Path, out: Path) -> bool:
    """Check that an existing stage receipt belongs to the current split."""
    if not output.is_file():
        return False
    split = load_split(out / "split.json")
    if step == "split":
        return len(split.get("heldout_drivers", ())) == 2
    receipt = json.loads(output.read_text(encoding="utf-8"))
    if step == "clean":
        return (
            receipt["verdict"] in {"pass", "warn"}
            and receipt["DRAW"]["split_rebuild"]["rebuilt_hash"] == split["split_hash"]
        )
    return receipt["split_hash"] == split["split_hash"]


def heldout_choice(out: Path) -> dict[str, Any]:
    """Return the Q9 choice written by the split step."""
    choice_path = out / "split_heldout_choice.json"
    if choice_path.is_file():
        return json.loads(choice_path.read_text(encoding="utf-8"))
    heldout = json.loads((out / "split.json").read_text(encoding="utf-8"))["heldout_drivers"]
    return {"first": heldout[0], "second": heldout[1]}


def expected_counts(pack: Path) -> dict[str, int]:
    """Return the per-set episode counts of a written pack (the job's count check)."""
    with (pack / "manifest.json").open(encoding="utf-8") as manifest_file:
        counts = json.load(manifest_file)["counts"]
    return {
        name: value["episodes"] if isinstance(value, dict) else value
        for name, value in counts.items()
    }


def values_with_heldout(values: dict[str, Any], second_driver: str) -> dict[str, Any]:
    """Return the round 4 values with the Q9 driver; a different preset value is refused."""
    preset = values.get("heldout_driver_2")
    if preset not in (None, second_driver):
        raise ValueError(
            f"round 4 values name heldout_driver_2={preset!r}, the Q9 rule chose {second_driver!r}"
        )
    return {**values, "heldout_driver_2": second_driver}

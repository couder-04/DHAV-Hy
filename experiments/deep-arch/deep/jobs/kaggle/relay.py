"""Create, version and download a PRIVATE Kaggle dataset with the ``kaggle`` CLI (D108).

Every command is built as an argument list and printed; it runs only when
the runner executes (``--execute``). Safety rules:

- never ``--public`` / ``-u``; dataset-metadata.json always has ``isPrivate: true``;
- visibility is read back (``kaggle datasets metadata``) and anything but
  ``isPrivate is True`` stops the flow (fail closed: a missing field stops it);
- ``kaggle datasets metadata --update`` is never used (the CLI would publish a
  dataset whose metadata file lacks ``isPrivate``);
- credentials stay in the Kaggle CLI's own config or environment and are
  never part of a command line.
"""

import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from deep.jobs.kaggle.archive import PAYLOAD_FILE, pack_payload, unpack_payload
from deep.jobs.kaggle.manifest import MANIFEST_FILE, METADATA_FILE, verify_manifest, write_manifest

FORBIDDEN_ARGUMENTS = {"--public", "-u", "--update"}
DATASET_LICENSE = "other"  # private data: the least permissive Kaggle choice

CommandRunner = Callable[[Sequence[str]], None]


class DatasetNotPrivateError(RuntimeError):
    """The dataset's read-back visibility is not private: stop before any further step."""


@dataclass(frozen=True)
class DatasetRef:
    """A Kaggle dataset ``owner/slug``."""

    owner: str
    slug: str

    @classmethod
    def parse(cls, text: str) -> "DatasetRef":
        """Parse "owner/slug"."""
        owner, _, slug = text.partition("/")
        if not owner or not slug or "/" in slug:
            raise ValueError(f"dataset must be owner/slug: {text!r}")
        return cls(owner, slug)

    def __str__(self) -> str:
        """Return "owner/slug"."""
        return f"{self.owner}/{self.slug}"


def checked(command: list[str]) -> list[str]:
    """Return the command after refusing any argument that could publish data."""
    bad = FORBIDDEN_ARGUMENTS.intersection(command)
    if bad:
        raise ValueError(f"refusing a Kaggle command with {sorted(bad)}")
    return command


def create_command(folder: Path) -> list[str]:
    """Return ``kaggle datasets create`` for a folder (private: no --public)."""
    return checked(["kaggle", "datasets", "create", "-p", str(folder), "-r", "zip", "-q"])


def version_command(folder: Path, message: str) -> list[str]:
    """Return ``kaggle datasets version`` with a version message."""
    return checked(
        ["kaggle", "datasets", "version", "-p", str(folder), "-m", message, "-r", "zip", "-q"]
    )


def download_command(dataset: DatasetRef, destination: Path) -> list[str]:
    """Return ``kaggle datasets download --unzip`` into ``destination``."""
    return checked(
        ["kaggle", "datasets", "download", str(dataset), "-p", str(destination), "--unzip", "-q"]
    )


def metadata_command(dataset: DatasetRef, destination: Path) -> list[str]:
    """Return ``kaggle datasets metadata`` (read only) into ``destination``."""
    return checked(["kaggle", "datasets", "metadata", str(dataset), "-p", str(destination)])


def write_dataset_metadata(folder: Path, dataset: DatasetRef, title: str) -> Path:
    """Write dataset-metadata.json with ``isPrivate: true``."""
    metadata = {
        "title": title,
        "id": str(dataset),
        "licenses": [{"name": DATASET_LICENSE}],
        "isPrivate": True,
    }
    path = folder / METADATA_FILE
    with path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=1)
    return path


def require_private(metadata_path: Path) -> None:
    """Raise ``DatasetNotPrivateError`` unless the read-back metadata says isPrivate is True."""
    with metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    info = metadata.get("info", metadata) if isinstance(metadata, dict) else {}
    if not isinstance(info, dict):
        info = {}
    if info.get("isPrivate") is not True:
        raise DatasetNotPrivateError(
            f"dataset visibility is {info.get('isPrivate')!r}, not private: stopping"
        )


def print_runner(command: Sequence[str]) -> None:
    """Dry run: print the command only."""
    print("DRY RUN:", " ".join(command))


def subprocess_runner(command: Sequence[str]) -> None:
    """Execute: print, then run the command and raise on a non-zero exit."""
    print("RUN:", " ".join(command))
    subprocess.run(list(command), check=True)


class KaggleRelay:
    """Push / pull flows; ``is_executed`` False prints the commands and skips read-backs."""

    def __init__(self, runner: CommandRunner, scratch: Path, *, is_executed: bool) -> None:
        self.runner, self.scratch, self.is_executed = runner, scratch, is_executed

    def check_visibility(self, dataset: DatasetRef) -> None:
        """Read the dataset's metadata back and stop unless it is private."""
        if self.is_executed:
            self.scratch.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="metadata_", dir=self.scratch) as directory:
                destination = Path(directory)
                self.runner(metadata_command(dataset, destination))
                require_private(destination / METADATA_FILE)
        else:
            destination = self.scratch / f"metadata_{dataset.owner}_{dataset.slug}"
            self.runner(metadata_command(dataset, destination))
            print(f"DRY RUN: then require isPrivate == true in {destination / METADATA_FILE}")

    def push(self, folder: Path, dataset: DatasetRef, *, version_message: str | None) -> None:
        """Write manifest + metadata, create (message None) or version, then check visibility."""
        hashes = write_manifest(folder)
        write_dataset_metadata(folder, dataset, title=dataset.slug)
        if version_message is not None:
            self.check_visibility(dataset)  # never add a version to a public dataset
        if self.is_executed and any("/" in name for name in hashes):
            if PAYLOAD_FILE in hashes:
                raise ValueError(f"nested relay folders reserve the name {PAYLOAD_FILE!r}")
            self.scratch.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="payload_", dir=self.scratch) as directory:
                staging = Path(directory)
                pack_payload(folder, staging / PAYLOAD_FILE, hashes)
                for name in (MANIFEST_FILE, METADATA_FILE):
                    copyfile(folder / name, staging / name)
                self._upload(staging, version_message)
        else:
            self._upload(folder, version_message)
        self.check_visibility(dataset)

    def _upload(self, folder: Path, version_message: str | None) -> None:
        if version_message is None:
            self.runner(create_command(folder))
        else:
            self.runner(version_command(folder, version_message))

    def pull(self, dataset: DatasetRef, destination: Path) -> None:
        """Check visibility, download, then verify every file against the manifest."""
        self.check_visibility(dataset)
        self.runner(download_command(dataset, destination))
        if self.is_executed:
            unpack_payload(destination)
            verify_manifest(destination)
        else:
            print(f"DRY RUN: then verify {destination} against its SHA-256 manifest")

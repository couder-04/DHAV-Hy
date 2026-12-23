"""Persist S3 rows, traces and plan metadata with atomic publication."""

import json
import os
from collections.abc import Callable, Mapping
from hashlib import file_digest
from pathlib import Path
from tempfile import mkstemp
from typing import BinaryIO

import numpy as np


def atomic_write(
    path: Path, write: Callable[[BinaryIO], object], *, exclusive: bool = False
) -> None:
    """Publish one complete file and clean up any failed private temporary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    """Read a published UTF-8 JSON object."""
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _plain_python(value: object) -> object:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {_plain_python(key): _plain_python(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_python(item) for item in value]
    return value


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a persisted file."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict, *, exclusive: bool = False) -> None:
    """Publish strict JSON, raising if any numeric value is nonfinite."""
    data = (
        json.dumps(_plain_python(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    atomic_write(path, lambda stream: stream.write(data), exclusive=exclusive)


class EpisodeStore:
    """Verify both episode artifacts against their final publication receipt."""

    def __init__(self, output_dir: Path, plan_hash: str) -> None:
        self.output_dir, self.plan_hash = output_dir, plan_hash

    def _receipt_path(self, directory: Path, key: str) -> Path:
        return self.output_dir / directory / f"{key}.receipt.json"

    def matches(self, artifacts: dict[str, str]) -> bool:
        """Check that each artifact still exists and has its recorded content."""
        try:
            return all(
                file_sha256(self.output_dir / path) == digest for path, digest in artifacts.items()
            )
        except FileNotFoundError:
            return False

    def artifacts(self, directory: Path, key: str) -> dict[str, str] | None:
        """Read the receipt for one verified JSON and NPZ pair."""
        try:
            receipt = read_json(self._receipt_path(directory, key))
            artifacts = receipt["artifacts"]
        except (FileNotFoundError, KeyError, ValueError):
            return None
        if receipt.get("cell_plan_sha256") != self.plan_hash:
            raise ValueError(f"episode has a different cell plan: {directory / key}")
        paths = {(directory / f"{key}{suffix}").as_posix() for suffix in (".json", ".npz")}
        return artifacts if artifacts.keys() == paths and self.matches(artifacts) else None

    def read(self, directory: Path, key: str) -> dict | None:
        """Read a complete episode for the current plan, or request a retry."""
        if self.artifacts(directory, key) is None:
            return None
        return read_json(self.output_dir / directory / f"{key}.json")

    def publish(self, directory: Path, key: str, row: dict, trace: dict) -> None:
        """Publish the trace and row, then commit their hashes together."""
        relative_trace = directory / f"{key}.npz"
        relative_row = directory / f"{key}.json"
        atomic_write(
            self.output_dir / relative_trace, lambda stream: np.savez_compressed(stream, **trace)
        )
        row = row | {"cell_plan_sha256": self.plan_hash, "trace": relative_trace.as_posix()}
        write_json(self.output_dir / relative_row, row)
        write_json(
            self._receipt_path(directory, key),
            {
                "cell_plan_sha256": self.plan_hash,
                "artifacts": {
                    path.as_posix(): file_sha256(self.output_dir / path)
                    for path in (relative_row, relative_trace)
                },
            },
        )

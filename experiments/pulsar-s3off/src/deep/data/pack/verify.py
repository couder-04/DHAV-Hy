"""Verify array files against the saved pack manifest."""

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any, cast

from deep.data.episodes import file_sha256


def verify(
    directory: str | Path,
    manifest: dict[str, Any] | None = None,
    names: Collection[str] | None = None,
) -> bool:
    """Check every selected array file against its saved SHA-256."""
    directory = Path(directory)
    if not manifest:
        with (directory / "manifest.json").open(encoding="utf-8") as manifest_file:
            manifest = cast("dict[str, Any]", json.load(manifest_file))
    mismatches = []
    for name, entry in manifest["files"].items():
        if names is not None and name not in names:
            continue
        digest = file_sha256(directory / entry["file"])
        if digest != entry["sha256"]:
            mismatches.append(f"{entry['file']}: {digest[:12]} != manifest {entry['sha256'][:12]}")
    if mismatches:
        raise ValueError(f"{directory}: files changed since packing: {mismatches}")
    return True

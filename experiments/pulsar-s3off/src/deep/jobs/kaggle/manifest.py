"""SHA-256 manifest of a relay folder: written before upload, checked after download."""

import hashlib
import json
from pathlib import Path

MANIFEST_FILE = "relay_manifest.sha256.json"
METADATA_FILE = "dataset-metadata.json"  # Kaggle's own descriptor, not part of the data
EXCLUDED_FILES = {MANIFEST_FILE, METADATA_FILE}


class ManifestMismatchError(ValueError):
    """Downloaded files differ from the manifest written before upload."""


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def folder_hashes(folder: Path) -> dict[str, str]:
    """Return {relative POSIX path: SHA-256} of every regular file except the excluded ones."""
    hashes = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in relay folder: {path}")
        relative = path.relative_to(folder).as_posix()
        if path.is_file() and relative not in EXCLUDED_FILES:
            hashes[relative] = file_sha256(path)
    return hashes


def write_manifest(folder: Path) -> dict[str, str]:
    """Write the manifest of ``folder`` into it and return the hashes."""
    hashes = folder_hashes(folder)
    if not hashes:
        raise ValueError(f"relay folder has no files: {folder}")
    with (folder / MANIFEST_FILE).open("w", encoding="utf-8") as stream:
        json.dump(hashes, stream, indent=1, sort_keys=True)
        stream.write("\n")
    return hashes


def verify_manifest(folder: Path) -> dict[str, str]:
    """Raise unless every manifest file is present with its hash and no file is extra."""
    with (folder / MANIFEST_FILE).open(encoding="utf-8") as stream:
        expected = json.load(stream)
    actual = folder_hashes(folder)
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(name for name in set(expected) & set(actual) if expected[name] != actual[name])
    if missing or extra or changed:
        raise ManifestMismatchError(f"missing {missing}, extra {extra}, changed {changed}")
    return actual

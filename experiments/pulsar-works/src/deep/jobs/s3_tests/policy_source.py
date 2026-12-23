"""Record and verify the provenance of a pinned policy export."""

from __future__ import annotations

import json
import sys
from hashlib import md5
from pathlib import Path
from re import fullmatch

SOURCE_FILE = "SOURCE.json"
SOURCE_KEYS = ("repo", "commit", "path")


def find_export(root: Path, name: str) -> Path | None:
    """Find an export that has a provenance record."""
    for directory in (root / name, *sorted(root.glob(f"{name}.*"))):
        if (directory / SOURCE_FILE).is_file():
            return directory
    return None


def _source(entry: dict) -> dict:
    source = {key: entry[key] for key in SOURCE_KEYS}
    if not fullmatch(r"[0-9a-f]{40}", source["commit"]):
        raise ValueError(f"a full pinned commit is required for {source['repo']}")
    return source


def _hash_files(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in policy export: {path}")
        if path.is_file() and path != directory / SOURCE_FILE:
            digest = md5()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            hashes[path.relative_to(directory).as_posix()] = digest.hexdigest()
    return hashes


def verify_export(directory: Path, entry: dict) -> dict[str, str]:
    """Require exact pinned identity and the recorded MD5 of every export file."""
    source_path = directory / SOURCE_FILE
    if source_path.is_symlink():
        raise ValueError(f"symlink policy provenance: {source_path}")
    with source_path.open(encoding="utf-8") as stream:
        recorded = json.load(stream)
    for key, expected in _source(entry).items():
        if recorded.get(key) != expected:
            raise ValueError(f"policy SOURCE.json {key} mismatch: {source_path}")
    hashes = _hash_files(directory)
    if not hashes or hashes != recorded.get("md5"):
        raise ValueError(f"policy export MD5 mismatch: {directory}")
    return hashes


def write_source(directory: Path, entry: dict) -> None:
    """Record a freshly extracted export without replacing an existing record."""
    source = _source(entry) | {"md5": _hash_files(directory)}
    with (directory / SOURCE_FILE).open("x", encoding="utf-8") as stream:
        json.dump(source, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> int:
    """Support the garuda fetch script with only the Python standard library."""
    action, root, name, repo, commit, path = sys.argv[1:]
    entry = {"repo": repo, "commit": commit, "path": path}
    if action == "write":
        write_source(Path(root), entry)
    elif action == "find":
        directory = find_export(Path(root), name)
        if directory is not None:
            verify_export(directory, entry)
            print(directory)
    else:
        raise ValueError(f"unknown policy provenance action: {action}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

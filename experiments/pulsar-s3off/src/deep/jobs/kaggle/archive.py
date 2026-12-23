"""Carry nested relay data in one file through Kaggle's directory processing."""

import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

from deep.jobs.kaggle.manifest import MANIFEST_FILE, ManifestMismatchError

PAYLOAD_FILE = "relay_payload.zip"


def pack_payload(source: Path, archive_path: Path, hashes: dict[str, str]) -> None:
    """Archive exactly the files in the original, path-based manifest."""
    with ZipFile(archive_path, "w") as archive:
        for name in sorted(hashes):
            archive.write(source / name, name)


def unpack_payload(folder: Path) -> None:
    """Expand a packed relay payload before checking the original hashes."""
    expected = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    paths = {name: PurePosixPath(name) for name in expected}
    for name, path in paths.items():
        if path.is_absolute() or ".." in path.parts or name != path.as_posix() or name == ".":
            raise ManifestMismatchError(f"invalid packed relay path: {name!r}")
    archive_path = folder / PAYLOAD_FILE
    if archive_path.is_file() and PAYLOAD_FILE not in expected:
        _unpack(archive_path, folder, paths)
    else:
        _unpack_legacy(folder, paths)


def _unpack_legacy(folder: Path, paths: dict[str, PurePosixPath]) -> None:
    """Restore the top-level directory zips created by older relay uploads."""
    directories: dict[str, dict[str, PurePosixPath]] = {}
    for name, path in paths.items():
        if len(path.parts) > 1:
            directories.setdefault(path.parts[0], {})[name] = path
    for directory, members in directories.items():
        archive_name = f"{directory}.zip"
        archive_path = folder / archive_name
        if archive_name not in paths and archive_path.is_file():
            relative = {str(path.relative_to(directory)): path for path in members.values()}
            _unpack(archive_path, folder, members, relative)


def _unpack(
    archive_path: Path,
    folder: Path,
    targets: dict[str, PurePosixPath],
    relative_targets: dict[str, PurePosixPath] | None = None,
) -> None:
    if archive_path.is_symlink():
        raise ManifestMismatchError(f"symlink at packed relay file: {archive_path.name!r}")
    with ZipFile(archive_path) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        if relative_targets is not None and set(names) == relative_targets.keys():
            targets = relative_targets
        if len(names) != len(targets) or set(names) != targets.keys():
            raise ManifestMismatchError("packed relay file list differs from the manifest")
        for name, path in targets.items():
            target = folder / path
            if any((folder / parent).is_symlink() for parent in path.parents):
                raise ManifestMismatchError(f"symlink in packed relay path: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("xb") as stream:
                copyfileobj(source, stream)
    archive_path.unlink()

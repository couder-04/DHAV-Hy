"""Fingerprint the simulator inputs that affect a resumable S3 plan."""

import re
from hashlib import sha256
from pathlib import Path

from deep.jobs.s3_tests.storage import file_sha256

MUJOCO_VERSION = "3.10.0"


def require_mujoco_version(version: str) -> None:
    """Require the exact simulator version specified by the S3 brief."""
    if version != MUJOCO_VERSION:
        raise ValueError(f"S3 requires MuJoCo {MUJOCO_VERSION}; found {version}")


def scripts_sha256(scripts: Path) -> str:
    """Hash the evaluator tree by relative filename and file contents."""
    if not scripts.is_dir():
        raise FileNotFoundError(f"evaluator scripts directory missing: {scripts}")
    digest = sha256()
    for path in sorted(scripts.rglob("*")):
        relative = path.relative_to(scripts)
        if (
            path.is_file()
            and not {"__pycache__", ".git"}.intersection(relative.parts)
            and path.suffix not in {".pyc", ".pyo"}
        ):
            digest.update(f"{relative.as_posix()}\0{file_sha256(path)}\n".encode())
    return digest.hexdigest()


def xml_hashes(scene_xml: str, asset_directory: Path) -> dict[str, str]:
    """Identify the generated scene XML and each included robot XML."""
    hashes = {"generated_scene_sha256": sha256(scene_xml.encode()).hexdigest()}
    visited = set()
    pending = _included_files(scene_xml)
    while pending:
        path = (asset_directory / pending.pop()).resolve()
        if path in visited:
            continue
        visited.add(path)
        hashes[f"xml:{path.relative_to(asset_directory.resolve()).as_posix()}"] = file_sha256(path)
        pending.extend(_included_files(path.read_text(encoding="utf-8")))
    return hashes


def _included_files(mujoco_xml: str) -> list[str]:
    """Return the include file names of a MuJoCo XML text.

    MuJoCo's parser accepts comments that strict XML rejects (the organisers' dhav1w.xml has
    "--" inside a comment), so comments are removed and the include tags are matched directly.
    """
    without_comments = re.sub(r"<!--.*?-->", "", mujoco_xml, flags=re.DOTALL)
    return re.findall(r"<include\s[^>]*?file\s*=\s*[\"']([^\"']+)[\"']", without_comments)

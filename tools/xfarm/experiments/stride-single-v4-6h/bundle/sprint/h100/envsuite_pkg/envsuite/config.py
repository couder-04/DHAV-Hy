"""Locate the (non-vendored) DHAV-Hy robot assets and suite settings.

There is no built-in default path. The asset folder (holding
``xmls/dhav1w.xml`` and ``meshes/``) is taken from, in order:

1. an explicit ``assets_dir`` argument / ``--assets-dir``;
2. the ``DHAV_ASSETS_DIR`` environment variable;
3. ``robot.assets_dir`` in ``config.yaml`` (repo root or current folder,
   git-ignored) or in the file named by ``DHAV_SUITE_CONFIG``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUITE_ROOT = Path(__file__).resolve().parent.parent
"""Repository root when installed editable (holds README.md, config.yaml)."""

DEFAULT_ROBOT_XML = "xmls/dhav1w.xml"

HOW_TO_SET = (
    "The robot model is not shipped with this suite. Point it at your local copy\n"
    "of the DHAV-Hy asset folder (the one containing xmls/dhav1w.xml and meshes/):\n"
    "  macOS/Linux:  export DHAV_ASSETS_DIR=/path/to/dhav1w\n"
    "  Windows:      $env:DHAV_ASSETS_DIR = \"C:\\path\\to\\dhav1w\"\n"
    "or copy config.example.yaml to config.yaml and set robot.assets_dir,\n"
    "or pass --assets-dir on the command line."
)


class AssetsNotFoundError(FileNotFoundError):
    """Raised when the robot assets cannot be located."""


@dataclass(frozen=True)
class SuiteConfig:
    assets_dir: Path
    robot_xml: Path
    source: str
    video: dict[str, Any]
    commands: dict[str, Any] = field(default_factory=dict)
    """Optional ``commands:`` block (vx_max / vy_max / wz_max fallbacks for RC envs)."""
    history_init: str | None = None
    """Optional ``eval.history_init`` ("standing", "current", "zeros" or "deploy")."""
    config_path: Path | None = None


def config_file() -> Path | None:
    env = os.environ.get("DHAV_SUITE_CONFIG")
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"DHAV_SUITE_CONFIG points at {p}, which does not exist")
        return p
    for p in (Path.cwd() / "config.yaml", SUITE_ROOT / "config.yaml"):
        if p.is_file():
            return p
    return None


def _read_cfg(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    robot = dict(cfg.get("robot") or {})
    # accept the flat legacy keys too
    robot.setdefault("assets_dir", cfg.get("assets_dir"))
    robot.setdefault("xml", cfg.get("robot_xml"))
    cfg["robot"] = robot
    return cfg


def load_config(assets_dir: str | os.PathLike | None = None) -> SuiteConfig:
    """Resolve the asset folder: argument > DHAV_ASSETS_DIR > config.yaml."""
    cfg_path = config_file()
    cfg = _read_cfg(cfg_path)
    robot = cfg.get("robot", {})

    if assets_dir is not None:
        root, source, base = Path(assets_dir).expanduser(), "--assets-dir", Path.cwd()
    elif os.environ.get("DHAV_ASSETS_DIR"):
        root, source, base = Path(os.environ["DHAV_ASSETS_DIR"]).expanduser(), "DHAV_ASSETS_DIR", Path.cwd()
    elif robot.get("assets_dir"):
        root, source, base = Path(str(robot["assets_dir"])).expanduser(), f"config ({cfg_path})", cfg_path.parent  # type: ignore[union-attr]
    else:
        raise AssetsNotFoundError("DHAV-Hy robot assets are not configured.\n" + HOW_TO_SET)

    if not root.is_absolute():
        root = base / root
    root = root.resolve()
    xml = root / (robot.get("xml") or DEFAULT_ROBOT_XML)
    if not xml.is_file():
        raise AssetsNotFoundError(f"Robot MJCF not found at {xml} (assets dir from {source}).\n" + HOW_TO_SET)
    video = {"width": 640, "height": 360, "fps": 25}
    video.update(cfg.get("video") or {})
    ev = cfg.get("eval") or {}
    return SuiteConfig(assets_dir=root, robot_xml=xml, source=source, video=video,
                       commands=dict(cfg.get("commands") or {}),
                       history_init=ev.get("history_init"), config_path=cfg_path)

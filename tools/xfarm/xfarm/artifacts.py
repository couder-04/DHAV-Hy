"""Big files (videos, checkpoints) go to the shared Drive folder; git only stores links.

With Google Drive for desktop, set ``drive.local_path`` to the synced folder and
xfarm copies artifacts there. Otherwise copy ``runs/<exp>/<run>/`` up by hand.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import Config, is_placeholder

MAX_GIT_BYTES = 50 * 1024 * 1024


def drive_rel(exp: str, run_id: str) -> str:
    return f"runs/{exp}/{run_id}"


def stash(cfg: Config, run_dir: Path, exp: str, run_id: str, colab_dir: str | None = None) -> dict:
    """Copy videos/policy/last checkpoint to Drive (if mounted locally); return link metadata."""
    d = cfg["drive"]
    rel = colab_dir or drive_rel(exp, run_id)
    links: dict = {"folder": None if is_placeholder(d.get("folder_link")) else d["folder_link"], "path": rel,
                   "videos": {}, "policy": f"{rel}/policy", "copied": False}
    vids = sorted((run_dir / "eval" / "videos").glob("*.mp4"))
    for v in vids:
        links["videos"][v.stem] = f"{rel}/eval/videos/{v.name}"
    lp = d.get("local_path")
    if colab_dir or is_placeholder(lp):
        return links
    dest = Path(lp).expanduser() / rel
    dest.mkdir(parents=True, exist_ok=True)
    for sub in ("policy", "eval"):
        if (run_dir / sub).is_dir():
            shutil.copytree(run_dir / sub, dest / sub, dirs_exist_ok=True)
    ckpts = sorted((run_dir / "train").glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if ckpts:
        (dest / "train").mkdir(exist_ok=True)
        shutil.copy2(ckpts[-1], dest / "train" / ckpts[-1].name)
        links["checkpoint"] = f"{rel}/train/{ckpts[-1].name}"
    links["copied"] = True
    return links

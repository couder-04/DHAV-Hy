"""Private settings live outside the repo, in ~/.xterra (see templates/servers.example.yaml)."""
import os
from pathlib import Path

import yaml


def home() -> Path:
    return Path(os.environ.get("XTERRA_HOME") or Path.home() / ".xterra")


def load_servers(path=None) -> dict:
    """{name: settings}. Empty on a teammate's machine, which only talks to GitHub."""
    p = Path(path) if path else home() / "servers.yaml"
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    servers = data.get("servers") or {}
    for name, s in servers.items():
        s["name"] = name
        s.setdefault("root", "IITM15/xterra")
        s.setdefault("margin_gib", 2.0)
        s.setdefault("min_disk_gib", 50)
        s.setdefault("speed", 1.0)
    return servers


def load_names(path=None) -> list[str]:
    """Names that must never appear in anything published. Kept local: a list in a repo would publish them."""
    p = Path(path) if path else home() / "redact.txt"
    if not p.exists():
        return []
    lines = (line.strip() for line in p.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def runnable(servers: dict) -> dict:
    """Servers jobs can run on. `estimate` entries (Kaggle) only appear in time estimates."""
    return {n: s for n, s in servers.items() if s.get("kind") in ("direct", "slurm")}

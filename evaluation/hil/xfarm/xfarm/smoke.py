"""``xfarm smoke <name>``: a few PPO iterations on CPU + eval on 2 scenarios (minutes)."""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

from .config import Config
from .experiment import load
from .runjob import execute


def smoke(cfg: Config, name: str, out: Path | None = None, iterations: int | None = None,
          scenarios: list[str] | None = None, device: str = "cpu") -> dict:
    exp, files = load(cfg, name)
    if iterations or scenarios:
        import yaml
        data = yaml.safe_load(files["config.yaml"])
        data.setdefault("smoke", {})
        if iterations:
            data["smoke"]["iterations"] = int(iterations)
        if scenarios:
            data["smoke"]["scenarios"] = list(scenarios)
        files = {**files, "config.yaml": yaml.safe_dump(data, sort_keys=False)}
    out = out or cfg.runs_dir / name / f"smoke-{dt.datetime.now():%Y%m%d-%H%M%S}"
    t0 = time.time()
    res = execute(cfg, {"id": out.name, "files": files, "profile": "smoke"}, out, device=device)
    res["smoke_wall_s"] = round(time.time() - t0, 1)
    res["out_dir"] = str(out)
    return res

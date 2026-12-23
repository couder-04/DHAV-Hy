"""Real CPU smoke: needs mjlab, envsuite, the starter kit and assets.

    XFARM_E2E=1 pytest -m slow     (uses your config/xfarm.yaml)
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("XFARM_E2E") != "1", reason="set XFARM_E2E=1")
@pytest.mark.skipif(not (importlib.util.find_spec("mjlab") and importlib.util.find_spec("envsuite")),
                    reason="mjlab/envsuite not installed")
def test_new_and_smoke():
    name = "e2e-tmp"
    run = lambda *a: subprocess.run([sys.executable, "-m", "xfarm", *a], cwd=ROOT, capture_output=True,  # noqa: E731
                                    text=True, timeout=1800, encoding="utf-8")
    try:
        assert run("new", name, "--force").returncode == 0
        p = run("smoke", name, "--iterations", "1")
        assert p.returncode == 0, p.stdout + p.stderr
        out = json.loads(p.stdout[p.stdout.rfind("{\n  \"status\""):])
        assert out["status"] == "done" and out["obs_dim"] == 360 and out["score"] is not None
    finally:
        shutil.rmtree(ROOT / "experiments" / name, ignore_errors=True)
        shutil.rmtree(ROOT / "runs" / name, ignore_errors=True)

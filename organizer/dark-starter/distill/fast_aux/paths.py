"""Where the external pieces live.

fast_aux needs two repositories it does not contain:
  * SIM_REPO   the organisers' repository (robot model, eval scripts, the official eval script)
  * SUITE_REPO the test-suite repository (the `envsuite` package, farms and scoring)
Set these environment variables, or place the repositories next to this one as ../dark and ../environments.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM_REPO = Path(os.environ.get("SIM_REPO", ROOT.parent / "dark")).resolve()
SUITE_REPO = Path(os.environ.get("SUITE_REPO", ROOT.parent / "environments")).resolve()


def assets_dir() -> str:
    """The robot asset folder (the one that contains xmls/ and meshes/) inside SIM_REPO."""
    xm = next(SIM_REPO.glob("**/xmls"), None)
    if xm is None:
        raise FileNotFoundError(f"no robot xmls/ folder under SIM_REPO={SIM_REPO}; set SIM_REPO")
    return str(xm.parent)


def eval_module_name() -> str:
    """Name of the organisers' per-robot eval module in SIM_REPO/scripts (eval_policy*.py)."""
    found = sorted(p.stem for p in (SIM_REPO / "scripts").glob("eval_policy*.py"))
    if not found:
        raise FileNotFoundError(f"no scripts/eval_policy*.py under SIM_REPO={SIM_REPO}; set SIM_REPO")
    return found[0]

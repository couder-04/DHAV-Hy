#!/usr/bin/env python3
"""Build the training package used by the trainers: starter-kit package + this folder's overlay.

usage: make_teacher_src.py [OUT_DIR]      (default: training/teacher_src next to this file)

The trainers import a modified copy of the starter kit's training package. Only the files that were changed or
added are shipped, in teacher_overlay/, with package and robot names written as tokens so no name is stored here.
This script copies the starter kit's package (ORG_STARTER/TEACHER_PKG) to OUT_DIR/TEACHER_PKG, then writes every
overlay file on top with the tokens filled in from your local settings (sim/local.env):

  __PKG__   TEACHER_PKG                       (import name of the package)
  __PKGL__  first word of TEACHER_PKG         __PKGU__  same, upper case
  __PKGC__  prefix of the package's PPO runner class (<prefix>OnPolicyRunner), read from the package
  __PKGN__  prefix of the package's registered task ids (<prefix>-Mjlab-Velocity-...), read from the package
  __RB__    ORG_ROBOT_TAG (robot module name)  __RBU__ upper case   __RBC__ capitalised
"""
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OVERLAY = HERE / "teacher_overlay"


def need(name):
    v = os.environ.get(name, "").strip()
    if not v:
        sys.exit(f"{name} is not set: source sim/local.env first")
    return v


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "teacher_src"
    pkg, starter, robot = need("TEACHER_PKG"), Path(need("ORG_STARTER")), need("ORG_ROBOT_TAG")
    up = starter / pkg
    if not (up / "mjlab").is_dir():
        sys.exit(f"{up} does not look like the starter kit's training package")
    rl_init = (up / "mjlab" / "rl" / "__init__.py").read_text()
    m = re.search(r"\b([A-Za-z]+)OnPolicyRunner\b", rl_init.replace("RslRlOnPolicyRunner", ""))
    if not m:
        sys.exit("could not find the package's OnPolicyRunner class")
    task_txt = "\n".join(p.read_text() for p in (up / "mjlab" / "tasks").rglob("__init__.py"))
    n = re.search(r"[\"']([A-Za-z]+)-Mjlab-Velocity", task_txt)
    if not n:
        sys.exit("could not find the package's task id prefix")
    first = pkg.split("_")[0]
    tok = {"__PKGU__": first.upper(), "__PKGC__": m.group(1), "__PKGN__": n.group(1), "__PKGL__": first,
           "__PKG__": pkg, "__RBU__": robot.upper(), "__RBC__": robot.capitalize(), "__RB__": robot}

    def fill(s):
        for k in sorted(tok, key=len, reverse=True):   # longest token first (__PKGU__ before __PKG__)
            s = s.replace(k, tok[k])
        return s

    dst = out / pkg
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(up, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    nfile = 0
    for f in sorted(OVERLAY.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            t = dst / fill(str(f.relative_to(OVERLAY)))
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(fill(f.read_text()))
            nfile += 1
    print(f"built {dst} ({nfile} overlay files)")


if __name__ == "__main__":
    main()

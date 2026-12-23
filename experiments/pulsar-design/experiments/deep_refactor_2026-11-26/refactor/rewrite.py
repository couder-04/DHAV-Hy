"""Rewrite flat-folder imports of the pulsar pipeline into deep package imports."""
import re, sys
from pathlib import Path
PKG = {}
for pkg, names in {"deep.s0": "worlds", "deep.s1": "sense",
                   "deep.s2": "targets features importance guesser nets baselines rivals fades metrics evaluate plots",
                   "deep.data": "collect dataset split pack clean analysis validate falls_summary",
                   "deep.training": "trainer train experiments",
                   "deep.training.job": "scheduler tasks gpu_worker telemetry report run dry screen",
                   "tests": "run_tests test_mutations test_fix_p1 e2e_dry",
                   "tests.s2": "test_compare test_guesser_p1 test_features test_nets",
                   "tests.data": "test_dataset_p1 test_s2data",
                   "tests.training": "test_train_p1 test_trainer test_s2job"}.items():
    for n in names.split():
        PKG[n] = pkg
FLAT_OK = set(PKG) - {"split", "pack", "clean", "analysis", "scheduler", "tasks", "gpu_worker", "telemetry",
                      "report", "run", "dry", "screen"}   # these were only ever imported through s2data / s2job
ALIAS = {"s2job": "deep.training.job", "s2data": "deep.data"}
r_imp = re.compile(r"^(\s*)import (\w+)((?: as \w+)?)(\s*(?:#.*)?)$")
r_imp_dot = re.compile(r"^(\s*)import (s2job|s2data)\.(\w+)((?: as \w+)?)(\s*(?:#.*)?)$")
r_from = re.compile(r"^(\s*)from (\w+)((?:\.\w+)*) import (.*)$")
changed = 0
for f in sys.argv[1:]:
    p = Path(f); src = p.read_text().split("\n"); out = []
    for ln in src:
        m = r_imp.match(ln)
        if m and m.group(2) in FLAT_OK:
            ln = f"{m.group(1)}from {PKG[m.group(2)]} import {m.group(2)}{m.group(3)}{m.group(4)}"
        elif (m := r_imp_dot.match(ln)):
            ln = f"{m.group(1)}from {ALIAS[m.group(2)]} import {m.group(3)}{m.group(4)}{m.group(5)}"
        elif (m := r_from.match(ln)):
            base, rest = m.group(2), m.group(3)
            if base in ALIAS:
                ln = f"{m.group(1)}from {ALIAS[base]}{rest} import {m.group(4)}"
            elif base in FLAT_OK and not rest:
                ln = f"{m.group(1)}from {PKG[base]}.{base} import {m.group(4)}"
        if ln != out and ln not in src[len(out):len(out)+1]:
            changed += 1
        out.append(ln)
    p.write_text("\n".join(out))
print("lines changed", changed)

#!/usr/bin/env python3
"""Compare two or more benchmark runs case by case.

  python compare.py runs/combined_v2 runs/new_policy [runs/third ...]

Prints a table of verdict / mean vx / peak / t100 per case and a summary line per run, and marks
regressions (new FALL or SELF-CONTACT where the first run was clean) with '!!'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(d):
    j = json.loads((Path(d) / "results.json").read_text())
    return Path(d).name, {r["case"]: r for r in j["rows"]}


def cell(r):
    if r is None:
        return "-"
    v = r.get("vx_mean")
    s = f"{r['verdict'][:5]:<5s} {v:5.2f}" if isinstance(v, (int, float)) else f"{r['verdict'][:5]:<5s}   -  "
    if r.get("t100_s"):
        s += f" t100={r['t100_s']:.2f}"
    return s


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    runs = [load(d) for d in sys.argv[1:]]
    names = list(dict.fromkeys(k for _, rows in runs for k in rows))
    w = 26
    print(f"{'case':<30s}" + "".join(f"{n[:w]:<{w+2}s}" for n, _ in runs))
    for c in names:
        base = runs[0][1].get(c)
        line = f"{c:<30s}"
        for i, (_, rows) in enumerate(runs):
            r = rows.get(c)
            mark = ""
            if i and r and base and base["verdict"] == "ok" and r["verdict"] in ("FALL", "SELF-CONTACT"):
                mark = "!!"
            line += f"{(cell(r) + mark)[:w]:<{w+2}s}"
        print(line)
    print()
    for n, rows in runs:
        rs = list(rows.values())
        falls = sum(r["verdict"] == "FALL" for r in rs)
        sc = sum((r.get("sc_steps_frac") or 0) > 0 for r in rs)
        dash = [r.get("t100_s") for r in rs if r["case"] == "dash_full"]
        print(f"{n}: {len(rs)} cases, {falls} falls, {sc} self-contact rows, "
              f"dash_full t100 = {dash[0] if dash and dash[0] else '-'}")


if __name__ == "__main__":
    main()

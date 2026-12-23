#!/usr/bin/env python3
"""Summarise an Isaac suite folder (one <case>.json per case) and, optionally, put it next to the MuJoCo benchmark
of the same policy so engine disagreements stand out.

  python summarize_isaac.py ~/xterra/isaac_runs/suite-submission-1201-1200
  python summarize_isaac.py <isaac_suite_dir> --mujoco ops_kit/bench/runs/<run>     # cross-engine table

A case where one engine falls and the other does not, or where mean speed differs by more than 15 %, is marked
'<>': the policy relies on details of one contact model there, which is a sim2real risk worth a look.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("isaac_dir")
    ap.add_argument("--mujoco", default=None, help="bench/suite.py output folder for the same policy")
    a = ap.parse_args()
    rows = {}
    for f in sorted(Path(a.isaac_dir).glob("*.json")):
        try:
            m = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(m, dict) or m.get("skipped") or "cmd" not in m:
            continue
        rows[m.get("case") or f.stem] = m
    mj = {}
    if a.mujoco:
        mj = {r["case"]: r for r in json.loads((Path(a.mujoco) / "results.json").read_text())["rows"]}
    falls = [k for k, m in rows.items() if m.get("fell")]
    print(f"# Isaac Sim (PhysX) results: {Path(a.isaac_dir).name}\n")
    print(f"{len(rows)} cases, {len(falls)} falls" + (f": {', '.join(falls)}" if falls else "") + "\n")
    hdr = "| case | cmd vx | Isaac vx mean | Isaac peak | Isaac fell | roll max | pitch max |"
    sep = "|--|--:|--:|--:|--|--:|--:|"
    if mj:
        hdr += " MuJoCo vx mean | MuJoCo verdict | |"
        sep += "--:|--|--|"
    print(hdr)
    print(sep)
    nd = 0
    for k, m in rows.items():
        v = m.get("vx_mean")
        line = (f"| {k} | {m['cmd'][0]:g} | {'' if v is None else f'{v:.2f}'} | {m.get('vx_peak', 0):.2f} | "
                f"{'FALL @%.1fs' % m['fell_at_s'] if m.get('fell') else 'no'} | {m['roll_max_deg']:.1f} | {m['pitch_max_deg']:.1f} |")
        if mj:
            r = mj.get(k)
            if r:
                mv = r.get("vx_mean")
                diff = (r["verdict"] == "FALL") != bool(m.get("fell"))
                if v is not None and mv is not None and abs(m["cmd"][0]) > 0.5:
                    diff = diff or abs(v - mv) > 0.15 * max(abs(mv), 0.5)
                nd += diff
                line += f" {'' if mv is None else f'{mv:.2f}'} | {r['verdict']} | {'<>' if diff else ''} |"
            else:
                line += " | | |"
        print(line)
    if mj:
        print(f"\n{nd} case(s) where MuJoCo and PhysX disagree (marked <>).")


if __name__ == "__main__":
    main()

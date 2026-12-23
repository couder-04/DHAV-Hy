#!/usr/bin/env python3
"""Collect results/<model>/metrics.json into results/SUMMARY.md + results/summary.json and refresh the table in README.md."""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["r10k_it399", "r10j_it499", "c4_r0", "r10e_it499", "d1_r0", "r10b_it400"]


def load(n):
    m = json.loads((ROOT / "results" / n / "metrics.json").read_text())
    reasons = m["gate_reasons"]
    ns = [r for r in reasons if not r["stairs"]]
    nsd = [r for r in ns if not r["scenario"].startswith("dash_standing")]
    m["gate_no_stairs"], m["gate_no_stairs_no_dash"] = len(ns), len(nsd)
    m["torque_no_stairs_no_dash"] = sum("torque" in r["kind"] for r in nsd)
    m["other_no_stairs_no_dash"] = len(nsd) - m["torque_no_stairs_no_dash"]
    return m


def main():
    rows = {n: load(n) for n in MODELS}
    (ROOT / "results" / "summary.json").write_text(json.dumps({n: {k: v for k, v in m.items() if k not in ("scenarios", "cmd_sweep", "gate_reasons")} for n, m in rows.items()}, indent=1))
    hdr = ("| model | suite score | gate failures (no stairs, no dash) | falls (no stairs) | leg contacts (no stairs) | self-collision time (s) | peak speed (m/s) |\n"
           "|---|---|---|---|---|---|---|\n")
    body = "".join(f"| `{n}` | {m['score']:.1f} | {m['gate_no_stairs_no_dash']} | {m['falls_no_stairs']} | {m['leg_no_stairs']} steps | {m['self_collision_s_no_stairs']:.1f} | {m['peak_speed_mps']:.2f} |\n" for n, m in rows.items())
    table = hdr + body
    (ROOT / "results" / "SUMMARY.md").write_text(table)
    rd = ROOT / "README.md"
    if rd.exists():
        t = rd.read_text()
        t = re.sub(r"(<!-- SUMMARY:BEGIN -->\n).*?(<!-- SUMMARY:END -->)", lambda m: m.group(1) + table + m.group(2), t, flags=re.S)
        rd.write_text(t)
    print(table)


if __name__ == "__main__":
    main()

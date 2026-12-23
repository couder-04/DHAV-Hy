#!/usr/bin/env python3
"""Turns results/<run>/metrics.jsonl into summary.json and summary.md (per scenario and profile).

    python scripts/summarize.py results/<run>

Per scenario x profile: episodes, success rate (no fall), fall rate, velocity-tracking error (RMSE vx, vy, wz), peak
speed, cost of transport (energy proxy), and for the rolling-resistance scenarios every value in BOTH units (metres,
the MuJoCo convention used internally, and the unitless coefficient = metres / 0.086 m). Pure Python; also works on
metrics written by scripts/mujoco_selfcheck.py.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import ground, metrics  # noqa: E402


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["scenario"], r["profile"], r["label"])].append(r)
    cells = []
    for (sc, prof, label), rs in sorted(groups.items()):
        agg = metrics.aggregate(rs)
        ov = rs[0].get("overrides") or {}
        cell = {"scenario": sc, "profile": prof, "label": label, "material": rs[0].get("material"),
                "slope_deg": rs[0].get("slope_deg"), "ground_models": rs[0].get("ground_models"), **agg}
        rr = ov.get("rolling_resistance_m")
        if rr is None and rs[0].get("material") in ("training_conditions", "bench_assumption"):
            rr = {"training_conditions": 0.0, "bench_assumption": 0.01}[rs[0]["material"]]
        if rr is not None:
            cell["rolling_resistance_m"] = rr
            cell["rolling_resistance_coeff"] = ground.rr_to_coeff(rr)
        if "static_friction" in ov:
            cell["mu"] = ov["static_friction"]
        dash = [r["dash_time_s"] for r in rs if r.get("dash_time_s") is not None]
        if dash:
            cell["dash_time_s_mean"] = sum(dash) / len(dash)
        cells.append(cell)
    by_scenario = defaultdict(lambda: {"episodes": 0, "falls": 0})
    for r in rows:
        k = f"{r['scenario']}|{r['profile']}"
        by_scenario[k]["episodes"] += 1
        by_scenario[k]["falls"] += int(r["fell"])
    return {"cells": cells, "totals": dict(by_scenario), "episodes": len(rows)}


def markdown(s: dict) -> str:
    L = ["# Isaac Sim evaluation summary", "",
         "One block per scenario, ideal physics and the policy's nominal noise/delay profile reported separately. "
         "Rolling resistance is shown in metres (MuJoCo convention, internal unit) and as the unitless coefficient "
         "(metres / 0.086 m).", ""]
    scen = sorted({c["scenario"] for c in s["cells"]})
    for sc in scen:
        L += [f"## {sc}", ""]
        cells = [c for c in s["cells"] if c["scenario"] == sc]
        has_rr = any("rolling_resistance_m" in c for c in cells)
        has_mu = any("mu" in c for c in cells)
        head = ["profile", "case"] + (["mu"] if has_mu else []) + (["rr [m]", "Crr [unitless]"] if has_rr else []) + \
               ["episodes", "success", "falls", "peak vx", "rmse vx", "rmse vy", "rmse wz", "CoT"]
        L.append("| " + " | ".join(head) + " |")
        L.append("|" + "---|" * len(head))
        for c in sorted(cells, key=lambda c: (c["profile"], c["label"])):
            row = [c["profile"], c["label"]]
            if has_mu:
                row.append(fmt(c.get("mu")))
            if has_rr:
                row += [fmt(c.get("rolling_resistance_m"), 5), fmt(c.get("rolling_resistance_coeff"), 4)]
            row += [str(c["episodes"]), f"{c['success_rate']:.0%}", f"{c['fall_rate']:.0%}", fmt(c["peak_vx"]),
                    fmt(c["rmse_vx"]), fmt(c["rmse_vy"]), fmt(c["rmse_wz"]), fmt(c["cost_of_transport"], 3)]
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    L += ["Success = no fall (tilt > 60 deg or base lower than 0.15 m) before the scenario ends or the robot reaches the "
          "far end of the field. RMSE is over the time after the first second. CoT = positive mechanical work / "
          "(m g distance), an energy proxy, not a measured battery figure. Peak speed is body-frame vx.", ""]
    return "\n".join(L)


def main():
    if len(sys.argv) != 2:
        print(__doc__); return 2
    d = Path(sys.argv[1])
    rows = load(d / "metrics.jsonl")
    s = summarize(rows)
    (d / "summary.json").write_text(json.dumps(s, indent=2, default=float))
    (d / "summary.md").write_text(markdown(s))
    print(f"wrote {d / 'summary.json'} and {d / 'summary.md'} ({s['episodes']} episodes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

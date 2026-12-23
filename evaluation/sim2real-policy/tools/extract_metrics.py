#!/usr/bin/env python3
"""Condense an `envsuite run` results.json into the numbers used in the report (one JSON per model).

    python tools/extract_metrics.py results/<model>/suite_results.json > results/<model>/metrics.json
Stairs scenes and `stress_drop` are reported separately: these policies were NOT trained to climb stairs.
"""
import json, re, sys, collections
from pathlib import Path


def is_stairs(name):
    return "stairs" in name or name == "stress_drop"


def parse_reason(r):
    m = re.match(r"(torque>80% of available for >0.1 s|survival<1|self-collision[^@]*|[^@]*?) at ([^/]+)/(.*)", r)
    return (m.group(1).strip(), m.group(2), m.group(3)) if m else (r, "", "")


def main(path):
    d = json.loads(Path(path).read_text())
    sc, agg, gate = d["scenarios"], d["aggregate"], d["selection"]["gate"]
    out = dict(suite_version=d.get("suite_version"), envsuite_version=d.get("envsuite_version"),
               score=agg["score"], domains=agg["domains"], gate_pass=bool(gate["pass"]))
    peak, peak_where, peak_any, self_s, trunk = 0.0, "", 0.0, 0.0, 0
    per = {}
    for name, s in sc.items():
        pk, sf, tr, nfall, nleg = 0.0, 0.0, 0, 0, 0
        for pts in s.get("points", []):
            for p in pts:
                pk = max(pk, p.get("peak_vx_mps") or 0.0)
                sf += p.get("self_collision_s") or 0.0
                tr += int(bool(p.get("trunk_contact")))
        per[name] = dict(falls=s.get("falls", 0), leg_collision_steps=s.get("leg_collision_steps", 0), peak_vx=pk, self_collision_s=sf,
                         trunk_contact=tr, score=s.get("score"), torque_within_limits=s.get("torque_within_limits"))
        peak_any = max(peak_any, pk)
        if pk > peak and not is_stairs(name):
            peak, peak_where = pk, name
    out["scenarios"] = per
    tot = lambda f, ns: sum(v[f] for k, v in per.items() if (not ns or not is_stairs(k)))
    out["falls_all"], out["falls_no_stairs"] = tot("falls", False), tot("falls", True)
    out["leg_all"], out["leg_no_stairs"] = tot("leg_collision_steps", False), tot("leg_collision_steps", True)
    out["self_collision_s_all"], out["self_collision_s_no_stairs"] = tot("self_collision_s", False), tot("self_collision_s", True)
    out["trunk_contact_trials"] = tot("trunk_contact", False)
    out["peak_speed_mps"], out["peak_speed_where"] = peak, peak_where
    out["peak_speed_any_scene_mps"] = peak_any
    ts = per.get("top_speed_fine", {})
    out["top_speed_fine_peak"] = ts.get("peak_vx")
    rs = collections.Counter(); rows = []
    for r in gate["reasons"]:
        kind, scn, case = parse_reason(r)
        rows.append(dict(kind=kind, scenario=scn, case=case, stairs=is_stairs(scn)))
    out["gate_reasons"] = rows
    out["gate_reasons_total"] = len(rows)
    out["gate_reasons_no_stairs"] = sum(1 for r in rows if not r["stairs"])
    # max reliable speed (benchmark speed-domain input)
    out["speed_domain"] = agg["domains"].get("speed")
    # tracking error at selected commands on flat ground
    flat = sc.get("cmd_sweep_flat", {})
    trk = []
    for pts in flat.get("points", []):
        for p in pts:
            c = p.get("cmd") or [0, 0, 0]
            trk.append(dict(cmd=c, mean_vx=p.get("mean_vx_mps"), mean_vy=p.get("mean_vy_mps"), mean_wz=p.get("mean_wz_rads"), peak_vx=p.get("peak_vx_mps"),
                            survival=p.get("survival"), sat80_ok=p.get("sat80_gate_ok")))
    out["cmd_sweep"] = trk
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])

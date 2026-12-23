#!/usr/bin/env python3
"""Summarize Stage 1 23-scenario envsuite v1.2.2 results across all variants."""
import json
import math
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = REPO_ROOT / "hybrid_gait/runs/stage1_clamp_ablation/eval_v122"

VARIANTS = [
    ("F3v7_shipped", "Original F3v7 as-shipped (cap=6.5, B_MAX=3.5, vx_max fallback=5.0)"),
    ("F3v7_cap65", "Original F3v7 (cap=6.5, B_MAX=3.5, vx_max=7.0)"),
    ("B3s2_cap70", "B3s2 cap=7.0 (cap=7.0, B_MAX=3.5, vx_max=7.0)"),
    ("B3s2_cap75", "B3s2 cap=7.5 (cap=7.5, B_MAX=3.5, vx_max=7.0)"),
    ("B3s2_cap75_bmax50", "B3s2 cap=7.5 + B_MAX=5.0 (vx_max=7.0)"),
]


def _fmt_ms(vals):
    vals = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not vals:
        return "None"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f} +/- {statistics.stdev(vals):.3f}"


def main() -> None:
    rows = []
    for key, label in VARIANTS:
        p = EVAL_ROOT / key / "results.json"
        if not p.is_file():
            print(f"[missing] {p}")
            continue
        res = json.loads(p.read_text(encoding="utf-8"))
        agg = res["aggregate"]
        sel = res["selection"]
        scens = res["scenarios"]

        # Count falls & self-collisions across ALL 23 scenarios (scored + unscored)
        falls_by_scen = {}
        selfcol_trials = 0
        selfcol_total_s = 0.0
        selfcol_by_scen = {}
        leg_col_steps_all = 0
        max_mean_vx = 0.0
        max_peak_vx = 0.0
        max_mean_vx_where = ""
        max_peak_vx_where = ""

        for sname, sdoc in scens.items():
            leg_col_steps_all += int(sdoc.get("leg_collision_steps") or 0)
            pts_seeds = sdoc.get("points") or []
            s_falls = 0
            s_sc = 0
            for seed_idx, seed_pts in enumerate(pts_seeds):
                for pt in seed_pts:
                    if int(pt.get("survival", 0)) != 1:
                        s_falls += 1
                    scs = float(pt.get("self_collision_s") or 0.0)
                    if scs > 0.0 or bool(pt.get("trunk_contact")):
                        selfcol_trials += 1
                        selfcol_total_s += scs
                        s_sc += 1
                    mvx = pt.get("mean_vx_mps")
                    pvx = pt.get("peak_vx_mps")
                    if mvx is not None and float(mvx) > max_mean_vx:
                        max_mean_vx = float(mvx)
                        max_mean_vx_where = f"{sname}/{pt.get('trial')}[s{seed_idx}]"
                    if pvx is not None and float(pvx) > max_peak_vx:
                        max_peak_vx = float(pvx)
                        max_peak_vx_where = f"{sname}/{pt.get('trial')}[s{seed_idx}]"
            if s_falls:
                falls_by_scen[sname] = s_falls
            if s_sc:
                selfcol_by_scen[sname] = s_sc

        # Dash standing per-seed details
        dash_pts = [seed_pts[0] for seed_pts in scens["dash_standing"]["points"]]
        dash_pl_pts = [seed_pts[0] for seed_pts in scens["dash_standing_payload"]["points"]]
        dash_crossed = sum(1 for pt in dash_pts if (pt.get("dash") or {}).get("crossed"))
        dash_t100 = [(pt.get("dash") or {}).get("time_100m_s") for pt in dash_pts if (pt.get("dash") or {}).get("time_100m_s") is not None]
        dash_lat_signed = [pt.get("lateral_drift_m") for pt in dash_pts]
        dash_lat_abs = [abs(float(x)) for x in dash_lat_signed if x is not None]
        dash_yaw = [pt.get("yaw_drift_deg") for pt in dash_pts]
        dash_hdrift = [(pt.get("dash") or {}).get("heading_drift_deg") for pt in dash_pts if (pt.get("dash") or {}).get("heading_drift_deg") is not None]
        dash_mvx = [pt.get("mean_vx_mps") for pt in dash_pts]
        dash_pvx = [pt.get("peak_vx_mps") for pt in dash_pts]
        dash_terms = [pt.get("termination_reason") for pt in dash_pts]

        dash_pl_crossed = sum(1 for pt in dash_pl_pts if (pt.get("dash") or {}).get("crossed"))
        dash_pl_t100 = [(pt.get("dash") or {}).get("time_100m_s") for pt in dash_pl_pts if (pt.get("dash") or {}).get("time_100m_s") is not None]
        dash_pl_lat_abs = [abs(float(pt.get("lateral_drift_m"))) for pt in dash_pl_pts if pt.get("lateral_drift_m") is not None]
        dash_pl_yaw = [pt.get("yaw_drift_deg") for pt in dash_pl_pts if pt.get("yaw_drift_deg") is not None]

        row = {
            "key": key,
            "label": label,
            "scenarios_count": len(scens),
            "vx_max_used": (res.get("suite_config") or {}).get("command_limits", {}).get("vx_max"),
            "score": agg["score"],
            "gate_pass": sel["gate"]["pass"],
            "falls_scored_21": agg["falls"],
            "non_survivals_all_23": sum(falls_by_scen.values()),
            "falls_by_scenario": falls_by_scen,
            "self_col_trials_all_23": selfcol_trials,
            "self_col_total_s_all_23": round(selfcol_total_s, 4),
            "leg_col_steps_all_23": leg_col_steps_all,
            "self_col_by_scenario": selfcol_by_scen,
            "robust_speed_mps": sel["robust_speed_mps"],
            "nominal_top_speed_mps": sel["nominal_top_speed_mps"],
            "max_mean_vx_mps": round(max_mean_vx, 4),
            "max_mean_vx_where": max_mean_vx_where,
            "max_peak_vx_mps": round(max_peak_vx, 4),
            "max_peak_vx_where": max_peak_vx_where,
            "mrs_mps": sel["max_reliable_speed_mps"],
            "dash_selection": sel["dash"],
            "dash_crossed": f"{dash_crossed}/3",
            "dash_terms": dash_terms,
            "dash_t100_ms": _fmt_ms(dash_t100),
            "dash_mean_vx_ms": _fmt_ms(dash_mvx),
            "dash_peak_vx_ms": _fmt_ms(dash_pvx),
            "dash_lat_signed": dash_lat_signed,
            "dash_lat_abs_ms": _fmt_ms(dash_lat_abs),
            "dash_yaw_deg_ms": _fmt_ms(dash_yaw),
            "dash_heading_drift_deg_ms": _fmt_ms(dash_hdrift),
            "dash_payload_selection": sel["dash_payload"],
            "dash_payload_crossed": f"{dash_pl_crossed}/3",
            "dash_payload_t100_ms": _fmt_ms(dash_pl_t100),
            "dash_payload_lat_abs_ms": _fmt_ms(dash_pl_lat_abs),
            "dash_payload_yaw_deg_ms": _fmt_ms(dash_pl_yaw),
        }
        rows.append(row)
        print(json.dumps(row, indent=2))

    out_json = EVAL_ROOT / "stage1_summary.json"
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()

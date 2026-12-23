#!/usr/bin/env python3
"""Summarize Stage 3 23-scenario envsuite v1.2.2 results across all 6 arms x 3 seeds,
and rank candidates under the Stage 4 selection gate:
  - Hard safety filter: ZERO falls across ALL 23 scenarios AND ZERO self-collisions
    (`self_col_trials_all_23 == 0` and `leg_col_steps_all_23 == 0`) across ALL 23 scenarios.
  - Ranked by: `robust_speed_mps`, `nominal_top_speed_mps` (`max_mean_vx_mps`), `mrs_mps`,
    and `100 m dash` time & `|lateral_drift_m|`.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS = ["A0", "A1", "A2a", "A2b", "A3", "A123"]
SEEDS = [0, 1, 2]


def _finite(vals):
    return [float(x) for x in vals if x is not None and math.isfinite(float(x))]


def _fmt_ms(vals, nd: int = 3) -> str:
    v = _finite(vals)
    if not v:
        return "None"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{statistics.mean(v):.{nd}f} +/- {statistics.stdev(v):.{nd}f}"


def parse_one(key: str, res_path: Path) -> dict:
    res = json.loads(res_path.read_text(encoding="utf-8"))
    agg = res["aggregate"]
    sel = res["selection"]
    scens = res["scenarios"]

    falls_by_scen: dict[str, int] = {}
    selfcol_trials = 0
    selfcol_total_s = 0.0
    selfcol_by_scen: dict[str, int] = {}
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

    dash_pts = [seed_pts[0] for seed_pts in scens["dash_standing"]["points"]]
    dash_pl_pts = [seed_pts[0] for seed_pts in scens["dash_standing_payload"]["points"]]
    dash_crossed = sum(1 for pt in dash_pts if (pt.get("dash") or {}).get("crossed"))
    dash_t100 = _finite([(pt.get("dash") or {}).get("time_100m_s") for pt in dash_pts])
    dash_lat_signed = [pt.get("lateral_drift_m") for pt in dash_pts]
    dash_lat_abs = _finite([abs(float(x)) for x in dash_lat_signed if x is not None])
    dash_yaw = _finite([pt.get("yaw_drift_deg") for pt in dash_pts])
    dash_hdrift = _finite([(pt.get("dash") or {}).get("heading_drift_deg") for pt in dash_pts])
    dash_mvx = _finite([pt.get("mean_vx_mps") for pt in dash_pts])
    dash_pvx = _finite([pt.get("peak_vx_mps") for pt in dash_pts])

    dash_pl_crossed = sum(1 for pt in dash_pl_pts if (pt.get("dash") or {}).get("crossed"))
    dash_pl_t100 = _finite([(pt.get("dash") or {}).get("time_100m_s") for pt in dash_pl_pts])
    dash_pl_lat_abs = _finite([abs(float(pt.get("lateral_drift_m"))) for pt in dash_pl_pts if pt.get("lateral_drift_m") is not None])

    non_survivals_all_23 = sum(falls_by_scen.values())
    strict_zero_falls_and_sc = (
        non_survivals_all_23 == 0
        and int(agg["falls"]) == 0
        and selfcol_trials == 0
        and leg_col_steps_all == 0
    )

    return {
        "key": key,
        "arm": key.rsplit("_s", 1)[0],
        "seed": int(key.rsplit("_s", 1)[1]),
        "scenarios_count": len(scens),
        "vx_max_used": (res.get("suite_config") or {}).get("command_limits", {}).get("vx_max"),
        "score": agg["score"],
        "gate_pass": bool(sel["gate"]["pass"]),
        "gate_reasons": sel["gate"].get("reasons", []),
        "strict_zero_falls_and_self_col_all_23": strict_zero_falls_and_sc,
        "falls_scored_21": int(agg["falls"]),
        "non_survivals_all_23": non_survivals_all_23,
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
        "degradation": sel.get("degradation"),
        "hardware_load_index": sel.get("hardware_load_index"),
        "nominal_cot": sel.get("nominal_cot"),
        "dash_crossed": dash_crossed,
        "dash_t100_mean_s": round(statistics.mean(dash_t100), 3) if len(dash_t100) == 3 else None,
        "dash_t100_ms": _fmt_ms(dash_t100),
        "dash_mean_vx_mps": round(statistics.mean(dash_mvx), 3) if dash_mvx else None,
        "dash_peak_vx_mps": round(statistics.mean(dash_pvx), 3) if dash_pvx else None,
        "dash_lat_signed": dash_lat_signed,
        "dash_lat_abs_mean_m": round(statistics.mean(dash_lat_abs), 3) if dash_lat_abs else None,
        "dash_lat_abs_ms": _fmt_ms(dash_lat_abs),
        "dash_yaw_deg_ms": _fmt_ms(dash_yaw),
        "dash_heading_drift_deg_ms": _fmt_ms(dash_hdrift),
        "dash_payload_crossed": dash_pl_crossed,
        "dash_payload_t100_mean_s": round(statistics.mean(dash_pl_t100), 3) if len(dash_pl_t100) == 3 else None,
        "dash_payload_lat_abs_mean_m": round(statistics.mean(dash_pl_lat_abs), 3) if dash_pl_lat_abs else None,
        "rank_key": sel.get("rank_key"),
    }


def stage4_sort_key(row: dict) -> tuple:
    t100 = row["dash_t100_mean_s"]
    lat = row["dash_lat_abs_mean_m"]
    return (
        1 if row["strict_zero_falls_and_self_col_all_23"] else 0,
        1 if row["gate_pass"] else 0,
        -row["non_survivals_all_23"],
        -(row["self_col_trials_all_23"] + row["leg_col_steps_all_23"]),
        float(row["robust_speed_mps"] or 0.0),
        float(row["nominal_top_speed_mps"] or 0.0),
        float(row["max_mean_vx_mps"] or 0.0),
        float(row["mrs_mps"] or 0.0),
        -(float(t100) if t100 is not None else 1e9),
        -(float(lat) if lat is not None else 1e9),
        float(row["score"] or 0.0),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--eval-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="Directories containing eval_v122/<arm>_s<seed>/results.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "hybrid_gait/runs/stage3_speed_fixes/stage3_summary.json",
    )
    ap.add_argument(
        "--arms",
        nargs="+",
        default=ARMS,
        help="Arm names to summarize",
    )
    args = ap.parse_args()

    found: dict[str, Path] = {}
    for d in args.eval_dirs:
        for p in d.rglob("results.json"):
            found[p.parent.name] = p

    per_run = []
    for arm in args.arms:
        for seed in SEEDS:
            key = f"{arm}_s{seed}"
            if key not in found:
                print(f"[missing] {key}")
                continue
            per_run.append(parse_one(key, found[key]))

    by_arm = {}
    for arm in args.arms:
        rs = [r for r in per_run if r["arm"] == arm]
        if not rs:
            continue
        by_arm[arm] = {
            "n_seeds": len(rs),
            "strict_pass_count": sum(1 for r in rs if r["strict_zero_falls_and_self_col_all_23"]),
            "gate_pass_count": sum(1 for r in rs if r["gate_pass"]),
            "score_ms": _fmt_ms([r["score"] for r in rs]),
            "falls_scored_21_ms": _fmt_ms([r["falls_scored_21"] for r in rs], 2),
            "non_survivals_all_23_ms": _fmt_ms([r["non_survivals_all_23"] for r in rs], 2),
            "self_col_trials_all_23_ms": _fmt_ms([r["self_col_trials_all_23"] for r in rs], 2),
            "leg_col_steps_all_23_ms": _fmt_ms([r["leg_col_steps_all_23"] for r in rs], 2),
            "robust_speed_ms": _fmt_ms([r["robust_speed_mps"] for r in rs]),
            "nominal_top_speed_ms": _fmt_ms([r["nominal_top_speed_mps"] for r in rs]),
            "max_mean_vx_ms": _fmt_ms([r["max_mean_vx_mps"] for r in rs]),
            "max_peak_vx_ms": _fmt_ms([r["max_peak_vx_mps"] for r in rs]),
            "mrs_ms": _fmt_ms([r["mrs_mps"] for r in rs]),
            "dash_t100_ms": _fmt_ms([r["dash_t100_mean_s"] for r in rs]),
            "dash_mean_vx_ms": _fmt_ms([r["dash_mean_vx_mps"] for r in rs]),
            "dash_lat_abs_ms": _fmt_ms([r["dash_lat_abs_mean_m"] for r in rs]),
        }

    ranked = sorted(per_run, key=stage4_sort_key, reverse=True)
    strict_winners = [r for r in ranked if r["strict_zero_falls_and_self_col_all_23"]]
    summary = {
        "by_arm": by_arm,
        "ranked_runs": ranked,
        "strict_winner": strict_winners[0]["key"] if strict_winners else None,
        "top_overall": ranked[0]["key"] if ranked else None,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"by_arm": by_arm, "strict_winner": summary["strict_winner"], "top_overall": summary["top_overall"]}, indent=2))
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()

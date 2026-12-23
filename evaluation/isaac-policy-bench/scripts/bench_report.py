#!/usr/bin/env python3
"""Builds scorecard.md / scorecard.json from a bench output directory; --compare prints two policies side by side.

  python scripts/bench_report.py results/bench/new/mujoco            # (re)build the scorecard
  python scripts/bench_report.py --compare results/bench/old/mujoco results/bench/new/mujoco"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from core import benchmark as B  # noqa: E402
import factor_sweep as FS  # noqa: E402

RANK = {"PASS": 0, "N/A": 0, "WARN": 1, "FAIL": 2}


def collect(out: Path, cfg: dict) -> dict:
    meta = json.loads((out / "meta.json").read_text())
    crit = cfg["criteria"]
    S = {"name": meta["name"], "backend": meta["backend"], "sha256": meta["sha256"], "envs": {}, "verdicts": []}
    intake = out / "intake.json"
    S["intake"] = json.loads(intake.read_text()) if intake.exists() else None
    rows = B.load_rows(out / "jobs") if (out / "jobs").exists() else []
    hw = json.loads((out / "hardware.json").read_text()) if (out / "hardware.json").exists() else {}
    for env in cfg["environments"]:
        E = {}
        def sel(prefix, **kw):
            return [r for r in rows if r["_job"].startswith(f"{prefix}/{env}/") and all(r.get(k) == v for k, v in kw.items())]
        probe_n = [r for r in sel("realistic", profile="nominal") if r["scenario"] == "factor_probe"]
        probe_i = [r for r in sel("realistic", profile="ideal") if r["scenario"] == "factor_probe"]
        dash_n = [r for r in sel("realistic", profile="nominal") if r["scenario"] == "dash_100m"]
        dash_i = [r for r in sel("realistic", profile="ideal") if r["scenario"] == "dash_100m"]
        E["nominal_probe"] = B.fall_stats(probe_n); E["ideal_probe"] = B.fall_stats(probe_i)
        E["nominal_dash"] = B.fall_stats(dash_n); E["ideal_dash"] = B.fall_stats(dash_i)
        E["dash"] = {"ideal": [(r["finished_course"], r.get("duration_s"), r["peak_vx"]) for r in dash_i],
                     "nominal": [(r["finished_course"], r.get("duration_s"), r["peak_vx"]) for r in dash_n]}
        att = [r for r in sel("attribution")]
        E["attribution"] = B.attribution(att)
        sw = [r for r in sel("sweep")]
        E["sweep"] = B.sweep_thresholds(sw, FS.FACTORS, FS.NEUTRAL, FS.NOMINAL_DELTA) if sw else {}
        E["hardware"] = hw.get(env)
        S["envs"][env] = E
        # verdicts
        allnom = probe_n + dash_n
        if allnom:
            fr = sum(bool(r["fell"]) for r in allnom) / len(allnom)
            v = B.verdict(fr, crit["nominal_fall_rate_pass"], crit["nominal_fall_rate_warn"], higher_is_better=False)
            S["verdicts"].append((env, f"nominal-hardware fall rate {fr:.0%} ({sum(bool(r['fell']) for r in allnom)}/{len(allnom)})", v))
        if probe_i + dash_i:
            fr = sum(bool(r["fell"]) for r in probe_i + dash_i) / len(probe_i + dash_i)
            S["verdicts"].append((env, f"ideal-hardware fall rate {fr:.0%}", B.verdict(fr, 0.0, 0.0, False)))
        if E["sweep"]:
            ms = [(k, d["margin_x_nominal"]) for k, d in E["sweep"].items() if d["margin_x_nominal"] is not None]
            if ms:
                k, m_ = min(ms, key=lambda x: x[1])
                S["verdicts"].append((env, f"smallest margin: {k} falls at {m_:.2f}x the authors' nominal range",
                                      B.verdict(m_, crit["min_margin_pass"], crit["min_margin_warn"])))
        h = E["hardware"]
        if h and "far_min_distance_m" in h:
            gap = h["far_min_distance_m"] * 1000
            S["verdicts"].append((env, f"min gap between non-adjacent parts {gap:.1f} mm ({h.get('source', '')})",
                                  B.verdict(gap, cfg["hardware"]["min_gap_mm_pass"], 0.0)))
            if cfg["criteria"].get("joint_limit_touch_warn") and h.get("joints_touching_limit"):
                S["verdicts"].append((env, "joints within 1 deg of a limit: " + ", ".join(h["joints_touching_limit"]), "WARN"))
    S["overall"] = max((v[2] for v in S["verdicts"]), key=lambda x: RANK[x], default="N/A")
    return S


def md(S: dict) -> str:
    L = [f"# Benchmark scorecard: {S['name']} ({S['backend']})", "",
         f"Policy SHA-256 `{S['sha256']}`. Thresholds are assumptions in `configs/bench.yaml`. **Overall: {S['overall']}**", ""]
    if S["intake"]:
        L += [f"Interface check: {'OK' if S['intake']['ok'] else 'FAILED'} {S['intake']['checks']}", ""]
    L += ["## Verdicts", "", "| environment | check | verdict |", "|---|---|---|"] + [f"| {e} | {t} | {v} |" for e, t, v in S["verdicts"]] + [""]
    for env, E in S["envs"].items():
        L += [f"## {env}", ""]
        for k, t in (("ideal_probe", "Ideal hardware, speeds 2/5/9 m/s"), ("nominal_probe", "Nominal hardware, speeds 2/5/9 m/s")):
            s = E[k]
            if s["episodes"]:
                L.append(f"* {t}: {s['falls']}/{s['episodes']} fell; by speed {s['by_label']}; median fall time {s['median_fall_time_s']}")
        for k, t in (("ideal_dash", "Ideal 100 m dash"), ("nominal_dash", "Nominal 100 m dash")):
            s = E[k]
            if s["episodes"]:
                L.append(f"* {t}: {s['falls']}/{s['episodes']} fell")
        d = E["dash"]
        for who in ("ideal", "nominal"):
            for fin, dur, pk in d[who]:
                L.append(f"  * {who} dash: finished={fin} duration={None if dur is None else round(dur, 1)} s peak_vx={pk:.2f} m/s")
        L.append("")
        if E["attribution"]:
            L += ["### Which parameter group causes each nominal failure", "",
                  "| episode | fell at | verdict | removing it alone prevents the fall | this group alone reproduces the fall |", "|---|---|---|---|---|"]
            for x in E["attribution"]:
                L.append(f"| {x['scenario']} {x['label']} seed {x['seed']} | {x['fall_time_s']} | {x['verdict']} | "
                         f"{', '.join(x['removing_this_group_alone_prevents_the_fall']) or '-'} | {', '.join(x['this_group_alone_causes_a_fall']) or '-'} |")
            L.append("")
        if E["sweep"]:
            L += ["### One-knob thresholds (all other knobs ideal)", "",
                  "| knob | authors' nominal range | first value that falls | margin (x nominal) | all episodes fall from | levels falls/episodes |", "|---|---|---|---|---|---|"]
            for k, d in E["sweep"].items():
                fv = "none up to " + format(d["no_fall_up_to"], "g") + f" from neutral (>= {d['no_fall_margin_at_least_x_nominal']:.1f}x)" if d["first_fall_value"] is None else f"{d['first_fall_value']:g} (vx {','.join(x.split('=')[1] for x in d['first_fall_speeds'])})"
                mg = "-" if d["margin_x_nominal"] is None else f"{d['margin_x_nominal']:.2f}"
                L.append(f"| {k} | {d['nominal_range']} | {fv} | {mg} | {d['all_episodes_fall_from'] if d['all_episodes_fall_from'] is not None else '-'} | {d['levels']} |")
            L.append("")
        h = E["hardware"]
        if h and "far_min_distance_m" in h:
            L += ["### Hardware checks (first nominal dash)", "",
                  f"* Smallest gap between non-adjacent parts: {h['far_min_distance_m'] * 1000:.1f} mm ({h['far_min_pair'][0]} / {h['far_min_pair'][1]}) at t={h['far_min_at_t']:.2f} s; steps overlapping: {h['far_steps_with_overlap']}; source: {h.get('source', '')}; analysed until the fall at {h.get('analysed_until_fall_s')} s (None = no fall)",
                  f"* Moving-part overlap with a neighbouring link grew by {h['adjacent_overlap_growth_m'] * 1000:.1f} mm beyond the built-in overlap",
                  f"* Joints within 1 deg of a limit: {', '.join(h['joints_touching_limit']) or 'none'}", ""]
    return "\n".join(L)


def write(out: Path, cfg: dict):
    S = collect(out, cfg)
    (out / "scorecard.json").write_text(json.dumps(S, indent=1, default=str))
    (out / "scorecard.md").write_text(md(S))
    return S


def compare(a: Path, b: Path):
    cfg = yaml.safe_load(open(ROOT / "configs/bench.yaml"))
    A, Bs = collect(a, cfg), collect(b, cfg)
    print(f"| | {A['name']} ({A['backend']}) | {Bs['name']} ({Bs['backend']}) |\n|---|---|---|")
    print(f"| sha256 | {A['sha256'][:12]} | {Bs['sha256'][:12]} |\n| overall | {A['overall']} | {Bs['overall']} |")
    ka = {(e, t.split(' ')[0] if False else t): v for e, t, v in A["verdicts"]}
    for (e, t, v), (e2, t2, v2) in zip(A["verdicts"], Bs["verdicts"]):
        print(f"| {e} | {t} -> {v} | {t2} -> {v2} |")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        out = Path(sys.argv[1])
        cfg = yaml.safe_load(open(ROOT / "configs/bench.yaml"))
        write(out, cfg); print(out / "scorecard.md")

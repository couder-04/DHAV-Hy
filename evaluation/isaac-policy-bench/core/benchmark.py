"""Pure-Python aggregation for the policy benchmark (no simulator needed): reads the metrics.jsonl files that run_policy.py writes,
and turns them into per-environment statistics, attribution of failures to parameter groups, margins per knob and verdicts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

NEUTRAL_ONE = ("strength", "kp_scale", "kd_scale", "ground_friction_scale", "rolling_scale")


def load_rows(root) -> list[dict]:
    rows = []
    for f in sorted(Path(root).rglob("metrics.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["_job"] = str(f.parent.relative_to(root))
                rows.append(r)
    return rows


def fall_stats(rows: list[dict]) -> dict:
    n = len(rows)
    f = [r for r in rows if r["fell"]]
    by_label = defaultdict(lambda: [0, 0])
    for r in rows:
        by_label[r["label"]][1] += 1
        by_label[r["label"]][0] += bool(r["fell"])
    return {"episodes": n, "falls": len(f), "fall_rate": (len(f) / n) if n else None,
            "by_label": {k: f"{a}/{b}" for k, (a, b) in sorted(by_label.items())},
            "median_fall_time_s": sorted(r["fall_time_s"] for r in f)[len(f) // 2] if f else None}


def attribution(rows: list[dict]) -> list[dict]:
    """rows = the attribution jobs' episodes. One entry per failing episode (scenario, label, seed): which single groups,
    when dropped, remove the fall (necessary) and which, kept alone, reproduce it (sufficient)."""
    by = defaultdict(list)
    for r in rows:
        by[(r["scenario"], r["label"], r["seed"])].append(r)
    out = []
    for (sc, lab, seed), rs in sorted(by.items()):
        P = {r["profile"]: r for r in rs}
        ctrl = P.get("nomdrop:")
        if ctrl is None:
            continue
        drop = {p.split(":", 1)[1]: r for p, r in P.items() if p.startswith("nomdrop:") and p != "nomdrop:"}
        only = {p.split(":", 1)[1]: r for p, r in P.items() if p.startswith("nomonly:")}
        base_t = ctrl["fall_time_s"] if ctrl["fell"] else None
        necessary = sorted(g for g, r in drop.items() if ctrl["fell"] and not r["fell"])
        delays = sorted((g, round(r["fall_time_s"] - base_t, 2)) for g, r in drop.items()
                        if ctrl["fell"] and r["fell"] and r["fall_time_s"] - base_t > 1.0)
        sufficient = sorted(g for g, r in only.items() if r["fell"])
        out.append({"scenario": sc, "label": lab, "seed": seed, "reproduced_fall": bool(ctrl["fell"]), "fall_time_s": base_t,
                    "removing_this_group_alone_prevents_the_fall": necessary,
                    "removing_this_group_alone_delays_fall_by_>1s": delays,
                    "this_group_alone_causes_a_fall": sufficient,
                    "verdict": ("not reproduced" if not ctrl["fell"] else
                                f"caused by {', '.join(necessary)}" if necessary else
                                f"caused by {', '.join(sufficient)} alone" if sufficient else
                                "interaction of several groups (no single group is necessary or sufficient)")})
    return out


def sweep_thresholds(rows: list[dict], factors: dict, neutral: dict, delta: dict) -> dict:
    """factors = scripts/factor_sweep.FACTORS. For each knob: the value nearest to neutral at which any episode fell, and the margin."""
    by = defaultdict(list)
    for r in rows:
        by[r["profile"]].append(r)
    res = {}
    for k, (levels, nom_txt) in factors.items():
        pts = []
        for v in levels:
            rs = by.get(f"one:{k}={v}", [])
            if rs:
                pts.append((v, sum(bool(r["fell"]) for r in rs), len(rs), sorted({r["label"] for r in rs if r["fell"]})))
        if not pts:
            continue
        fails = [p for p in pts if p[1] > 0]
        first = min(fails, key=lambda p: abs(p[0] - neutral[k])) if fails else None
        all_fail = [p for p in pts if p[1] == p[2]]
        res[k] = {"nominal_range": nom_txt, "tested": [p[0] for p in pts],
                  "first_fall_value": None if first is None else first[0],
                  "first_fall_speeds": None if first is None else first[3],
                  "all_episodes_fall_from": None if not all_fail else min(all_fail, key=lambda p: abs(p[0] - neutral[k]))[0],
                  "margin_x_nominal": None if first is None else abs(first[0] - neutral[k]) / delta[k],
                  "no_fall_up_to": None if first is not None else max(abs(p[0] - neutral[k]) for p in pts) + 0.0,
                  "no_fall_margin_at_least_x_nominal": None if first is not None else max(abs(p[0] - neutral[k]) for p in pts) / delta[k],
                  "levels": {f"{p[0]:g}": f"{p[1]}/{p[2]}" for p in sorted(pts)}}
    return res


def verdict(value, pass_at, warn_at, higher_is_better=True):
    if value is None:
        return "N/A"
    if higher_is_better:
        return "PASS" if value >= pass_at else "WARN" if value >= warn_at else "FAIL"
    return "PASS" if value <= pass_at else "WARN" if value <= warn_at else "FAIL"

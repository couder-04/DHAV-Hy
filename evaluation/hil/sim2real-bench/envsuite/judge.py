"""``envsuite judge``: one command that takes any policy and writes a judgement with graphs.

It runs two stages and then reads their results:

1. **Performance** (``envsuite run`` on a set of suite scenarios): did the policy fall, where, when, how fast did it go,
   did the legs hit each other.
2. **Robustness** (``envsuite real``): how much of each of the 44 real-world factors it tolerates, the combined stress
   and the worst case found.

Output folder::

    judgement.md        the written judgement (plain text, readable in a terminal or on GitHub)
    judgement.html      the same text with the graphs embedded
    judgement.json      every number the judgement quotes
    graphs/*.png        the graphs
    performance/        results.json and logs of stage 1
    robustness/         bench.json and report.html of stage 2 (with its ideal-vs-real graphs)

Everything is simulation under **assumed** factor ranges, see README. The judgement says so at the top.
"""

from __future__ import annotations

import base64
import html as _html
import json
from pathlib import Path

# scenario sets for the performance stage
PROFILES = {
    "quick": ["cmd_sweep_flat", "stress_slope", "stress_payload_com", "stress_push"],
    "standard": ["cmd_sweep_flat", "top_speed_fine", "dash_standing", "dash_standing_payload", "stress_slope",
                 "stress_payload_com", "stress_push", "stress_friction", "stress_voltage", "stress_cmd_delay",
                 "turn_at_speed"],
    "full": None,  # every scenario of the suite
}
# robustness scenario sets (envsuite real --scenarios)
ROBUST = {"quick": "quick", "standard": "default", "full": "default"}

OK_END = {"timeout", "goal", "success", "time_limit"}


def _f(x, nd=2, unit=""):
    return "n/a" if x is None else f"{x:.{nd}f}{unit}"


# ----------------------------------------------------------------------
# reading results.json
# ----------------------------------------------------------------------
def collect_trials(results: dict) -> list[dict]:
    """One row per trial (worst episode wins), with the fields the judgement needs."""
    rows: dict[tuple, dict] = {}
    for scen, s in results.get("scenarios", {}).items():
        for ep in s.get("points", []) or []:
            for p in ep:
                meta = p.get("meta") or {}
                key = (scen, p.get("trial"))
                tm = (p.get("episode_length_s") or 0.0)
                row = {
                    "scenario": scen, "trial": p.get("trial"),
                    "axis": meta.get("axis"), "value": meta.get("value"), "unit": meta.get("unit"),
                    "nominal": bool(meta.get("nominal")), "in_range": meta.get("inside_training_range"),
                    "fell": (p.get("survival") == 0) or (p.get("termination_reason") not in OK_END and
                                                         p.get("termination_reason") in
                                                         ("tilt", "base_height", "trunk_contact", "sim_unstable")),
                    "end": p.get("termination_reason"), "t_end": tm,
                    "tilt": p.get("peak_tilt_deg"), "cmd": p.get("cmd"),
                    "mean_vx": p.get("mean_vx_mps"), "peak_vx": p.get("peak_vx_mps"),
                    "self_col_s": p.get("self_collision_s") or 0.0, "trunk_contact": bool(p.get("trunk_contact")),
                    "peak_force": p.get("peak_contact_force_n"), "slip": p.get("slip_rms_mps"),
                    "sat": p.get("sat95_share"), "nan": bool(p.get("nan")),
                }
                old = rows.get(key)
                if old is None or (row["fell"], row["self_col_s"]) > (old["fell"], old["self_col_s"]):
                    rows[key] = row
    return list(rows.values())


def _label(r) -> str:
    if r["axis"] is None:
        return r["trial"] or "?"
    v = r["value"]
    if isinstance(v, (list, tuple)):
        v = "(" + ", ".join(f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in v) + ")"
    elif isinstance(v, (int, float)):
        v = f"{v:g}"
    return f"{r['axis']} {v}{(' ' + str(r['unit'])) if r['unit'] else ''}"


def analyse(results: dict | None, bench: dict | None) -> dict:
    """Turn the two result files into findings (plain data)."""
    out: dict = {"performance": None, "robustness": None}
    if results:
        rows = collect_trials(results)
        falls = [r for r in rows if r["fell"]]
        clean = [r for r in rows if not r["fell"] and r["peak_vx"] is not None]
        best = max(clean, key=lambda r: r["peak_vx"]) if clean else None
        col = [r for r in rows if r["self_col_s"] > 0]
        # speed response on a command sweep: commanded vx vs best speed reached
        resp = []
        for scen in ("cmd_sweep_flat", "top_speed_fine"):
            pts = [r for r in rows if r["scenario"] == scen and r["cmd"] and r["peak_vx"] is not None]
            for r in sorted(pts, key=lambda r: r["cmd"][0]):
                resp.append({"scenario": scen, "cmd_vx": r["cmd"][0], "peak_vx": r["peak_vx"],
                             "mean_vx": r["mean_vx"], "fell": r["fell"]})
        collapse = None
        best_so_far = 0.0
        for p in sorted(resp, key=lambda p: p["cmd_vx"]):
            if p["cmd_vx"] <= 0:
                continue
            if best_so_far and p["peak_vx"] < 0.8 * best_so_far and p["cmd_vx"] > 0:
                collapse = {"from_cmd": p["cmd_vx"], "peak_before": best_so_far, "peak_after": p["peak_vx"]}
                break
            best_so_far = max(best_so_far, p["peak_vx"])
        out["performance"] = {
            "trials": len(rows), "falls": falls, "fastest_clean": best, "self_collision": col,
            "response": resp, "collapse": collapse, "rows": rows,
            "by_scenario": {s: {"trials": sum(1 for r in rows if r["scenario"] == s),
                                "falls": sum(1 for r in rows if r["scenario"] == s and r["fell"])}
                            for s in sorted({r["scenario"] for r in rows})},
            "aggregate": results.get("aggregate"),
        }
    if bench:
        fac = bench["sweep"]["factors"]
        weak = sorted(((n, f["margin"]) for n, f in fac.items()), key=lambda kv: kv[1]["passed_levels"])
        out["robustness"] = {
            "gates": bench["gates"], "weak": [(n, m) for n, m in weak if m["passed_levels"] < m["of"]],
            "strong": [n for n, m in weak if m["passed_levels"] == m["of"]],
            "combined": bench.get("combined"), "adversarial": bench.get("adversarial"),
            "baseline": bench["sweep"].get("nominal_rate"), "parity": bench.get("parity"),
            "history_start": bench.get("history_start"), "layout": bench.get("layout"),
            "factors": fac, "scenarios": bench.get("scenarios"),
        }
    return out


def verdict(an: dict) -> tuple[str, list[str]]:
    """READY / CONDITIONAL / NOT READY and the reasons, from the findings (no hidden thresholds)."""
    why: list[str] = []
    bad = False
    soft = False
    p, r = an["performance"], an["robustness"]
    if p:
        # nominal = the trial marked nominal; "in range" = not marked as outside the training range
        nominal_falls = [x for x in p["falls"] if x["nominal"]]
        core = [x for x in p["falls"] if x["in_range"] is not False and not x["scenario"].startswith("stress_")]
        stress_in = [x for x in p["falls"] if x["in_range"] is not False and x["scenario"].startswith("stress_")
                     and not x["nominal"]]
        outside = [x for x in p["falls"] if x["in_range"] is False]
        if nominal_falls:
            bad = True
            why.append(f"falls in {len(nominal_falls)} nominal trial(s): "
                       + ", ".join(f"{x['scenario']}/{_label(x)}" for x in nominal_falls[:4]))
        if core:
            bad = True
            why.append(f"falls in {len(core)} ordinary command/terrain trial(s), e.g. "
                       + ", ".join(f"{x['scenario']}/{_label(x)}" for x in core[:3]))
        if stress_in:
            soft = True
            why.append(f"{len(stress_in)} fall(s) under stress inside the stated operating range, e.g. "
                       + ", ".join(f"{x['scenario']}/{_label(x)}" for x in stress_in[:3]))
        if outside:
            soft = True
            why.append(f"{len(outside)} fall(s) outside the stated operating range")
        if p["self_collision"]:
            soft = True
            why.append(f"legs touch each other in {len(p['self_collision'])} trial(s)")
    if r:
        g = r["gates"]
        failed = [k for k, v in g.items() if k != "overall" and not v.get("pass", True)]
        if failed:
            bad = bad or any(k in ("baseline", "parity", "history_start", "history_layout") for k in failed)
            soft = True
            why.append("failed gate(s): " + ", ".join(failed))
    label = "NOT READY" if bad else ("CONDITIONAL" if soft else "PASS")
    return label, why


# ----------------------------------------------------------------------
# graphs (matplotlib optional)
# ----------------------------------------------------------------------
def draw_graphs(an: dict, out: Path) -> dict[str, str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return {}
    gd = out / "graphs"
    gd.mkdir(parents=True, exist_ok=True)
    made: dict[str, str] = {}
    C = {"ok": "#2a9d8f", "fell": "#d62828", "hit": "#f4a261", "grid": "#cccccc"}
    p, r = an["performance"], an["robustness"]

    if p and p["rows"]:
        rows = p["rows"]
        scens = sorted({x["scenario"] for x in rows})
        fig, axes = plt.subplots(len(scens), 1, figsize=(9, 1.6 + 1.9 * len(scens)), squeeze=False)
        for ax, s in zip(axes[:, 0], scens):
            rs = [x for x in rows if x["scenario"] == s]
            rs.sort(key=lambda x: (not isinstance(x["value"], (int, float)),
                                   x["value"] if isinstance(x["value"], (int, float)) else 0, x["trial"] or ""))
            xs = range(len(rs))
            cols = [C["fell"] if x["fell"] else (C["hit"] if x["self_col_s"] > 0 else C["ok"]) for x in rs]
            ax.bar(xs, [x["tilt"] or 0 for x in rs], color=cols)
            for i, x in enumerate(rs):
                if x["fell"]:
                    ax.text(i, (x["tilt"] or 0) + 2, f"fell {x['t_end']:.1f}s", ha="center", fontsize=7, rotation=90,
                            va="bottom")
            ax.set_xticks(list(xs))
            ax.set_xticklabels([_label(x) for x in rs], rotation=35, ha="right", fontsize=7)
            ax.set_ylabel("peak tilt (deg)")
            ax.set_ylim(0, max(60, max((x["tilt"] or 0) for x in rs) * 1.35))
            ax.set_title(s, fontsize=9, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.01, 0.005, "red = fell (with time of fall)   orange = legs touched   green = clean", fontsize=8)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        made["where_it_fell"] = _save(fig, gd / "where_it_fell.png", plt)

        if p["response"]:
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            for scen, mk in (("cmd_sweep_flat", "o"), ("top_speed_fine", "s")):
                pts = [q for q in p["response"] if q["scenario"] == scen]
                if pts:
                    ax.plot([q["cmd_vx"] for q in pts], [q["peak_vx"] for q in pts], mk + "-", label=f"peak ({scen})")
                    ax.plot([q["cmd_vx"] for q in pts], [q["mean_vx"] for q in pts], mk + "--", alpha=.5,
                            label=f"mean ({scen})")
                    for q in pts:
                        if q["fell"]:
                            ax.plot(q["cmd_vx"], q["peak_vx"], "x", color=C["fell"], ms=10, mew=2)
            lim = max(q["cmd_vx"] for q in p["response"])
            ax.plot([0, lim], [0, lim], ":", color="grey", label="ideal")
            ax.set_xlabel("commanded forward speed (m/s)")
            ax.set_ylabel("delivered speed (m/s)")
            ax.legend(fontsize=7)
            ax.set_title("Speed response (red x = fell)", fontsize=10, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            made["speed_response"] = _save(fig, gd / "speed_response.png", plt)

        col = [x for x in rows if x["self_col_s"] > 0]
        if col:
            col.sort(key=lambda x: -x["self_col_s"])
            col = col[:20]
            fig, ax = plt.subplots(figsize=(8, 0.9 + 0.35 * len(col)))
            ax.barh(range(len(col)), [x["self_col_s"] for x in col], color=C["hit"])
            ax.set_yticks(range(len(col)))
            ax.set_yticklabels([f"{x['scenario']} / {_label(x)}" for x in col], fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel("seconds with leg-on-leg contact")
            ax.set_title("Self-collision", fontsize=10, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            made["self_collision"] = _save(fig, gd / "self_collision.png", plt)

    if r and r["factors"]:
        items = sorted(r["factors"].items(), key=lambda kv: (kv[1]["margin"]["passed_levels"], kv[0]))
        fig, ax = plt.subplots(figsize=(8, 0.8 + 0.22 * len(items)))
        for i, (n, f) in enumerate(items):
            m = f["margin"]
            ax.barh(i, m["passed_levels"], color=C["ok"] if m["passed_levels"] == m["of"] else
                    (C["fell"] if m["passed_levels"] == 0 else C["hit"]))
            ax.barh(i, m["of"], color="none", edgecolor=C["grid"])
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([n for n, _ in items], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 4)
        ax.set_xlabel("levels passed (of 4; the 4 levels run mild to severe)")
        ax.set_title("Robustness margin per factor (weakest at the top)", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        made["factor_margin"] = _save(fig, gd / "factor_margin.png", plt)

        scens = list(r["factors"][items[0][0]]["levels"][0]["per_scenario"])
        # which scenario breaks first for the weak factors
        weak = [n for n, f in items if f["margin"]["passed_levels"] < f["margin"]["of"]][:25]
        if weak and scens:
            import numpy as np
            M = np.zeros((len(weak), len(scens)))
            for i, n in enumerate(weak):
                for j, s in enumerate(scens):
                    bad = 0
                    for lv in r["factors"][n]["levels"]:
                        o = lv["per_scenario"].get(s, "")
                        if "fail" in o or o.split(" ")[0] in ("tilt", "base_height", "trunk_contact", "sim_unstable"):
                            bad += 1
                    M[i, j] = bad
            fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(scens), 0.8 + 0.28 * len(weak)))
            im = ax.imshow(M, cmap="Reds", vmin=0, vmax=4, aspect="auto")
            ax.set_xticks(range(len(scens)))
            ax.set_xticklabels(scens, rotation=30, ha="right", fontsize=7)
            ax.set_yticks(range(len(weak)))
            ax.set_yticklabels(weak, fontsize=7)
            for i in range(len(weak)):
                for j in range(len(scens)):
                    if M[i, j]:
                        ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=7)
            ax.set_title("Where each weak factor breaks it (levels failed, of 4)", fontsize=10, loc="left")
            fig.colorbar(im, ax=ax, fraction=.03)
            fig.tight_layout()
            made["factor_by_scenario"] = _save(fig, gd / "factor_by_scenario.png", plt)
    return made


def _save(fig, path: Path, plt) -> str:
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return f"graphs/{path.name}"


# ----------------------------------------------------------------------
# writing the judgement
# ----------------------------------------------------------------------
def write_markdown(an: dict, policy: str, profile: str, graphs: dict[str, str]) -> str:
    lab, why = verdict(an)
    p, r = an["performance"], an["robustness"]
    L: list[str] = []
    L.append(f"# Sim-to-real judgement: `{policy}`")
    L.append("")
    L.append("> Simulation only, and every real-world factor range is an **assumed** value, not a measurement of the "
             "robot. A good result means the policy tolerates those assumptions, not that it will work on hardware. "
             "See `docs/RANGE_EVIDENCE.md` for how far each range is backed by sources.")
    L.append("")
    L.append(f"**Verdict: {lab}** (profile `{profile}`)")
    for w in why:
        L.append(f"- {w}")
    if not why:
        L.append("- no falls, no failed gates in the scenarios that were run")
    L.append("")
    if p:
        L.append("## Performance")
        n_f = len(p["falls"])
        head = f"Fell in **{n_f}** of {p['trials']} trials"
        if n_f:
            per = [f"{s} {v['falls']}" for s, v in p["by_scenario"].items() if v["falls"]]
            head += " (" + ", ".join(per) + ")"
        b = p["fastest_clean"]
        if b:
            head += f". Fastest clean run: **{b['peak_vx']:.2f} m/s peak** ({b['scenario']}, {_label(b)})"
        L.append(head + ".")
        L.append("")
        if p["falls"]:
            L.append("**Where it fell**")
            L.append("")
            L.append("| scenario | trial | ended | at | peak tilt | note |")
            L.append("|---|---|---|---|---|---|")
            for x in sorted(p["falls"], key=lambda x: (x["scenario"], x["value"] if isinstance(x["value"], (int, float)) else 0)):
                note = "leg-on-leg contact" if x["self_col_s"] > 0 else ("trunk touched ground" if x["trunk_contact"] else "")
                L.append(f"| {x['scenario']} | {_label(x)} | {x['end']} | {x['t_end']:.1f} s | "
                         f"{_f(x['tilt'], 0, ' deg')} | {note} |")
            L.append("")
        if p["self_collision"]:
            L.append("**Self-collision** (seconds with leg-on-leg contact; the suite does not report clearance, so "
                     "near misses without contact are not visible here)")
            L.append("")
            for x in sorted(p["self_collision"], key=lambda x: -x["self_col_s"])[:12]:
                L.append(f"- {x['scenario']} / {_label(x)}: {x['self_col_s']:.2f} s"
                         + (", fell" if x["fell"] else ""))
            L.append("")
        if p["response"]:
            L.append("**Speed response (command → delivered peak)**")
            L.append("")
            L.append("| command vx | peak vx | mean vx | |")
            L.append("|---|---|---|---|")
            seen = set()
            for q in p["response"]:
                k = (q["scenario"], q["cmd_vx"])
                if k in seen:
                    continue
                seen.add(k)
                L.append(f"| {q['cmd_vx']:g} | {q['peak_vx']:.2f} | {_f(q['mean_vx'])} | {'fell' if q['fell'] else ''} |")
            L.append("")
            if p["collapse"]:
                c = p["collapse"]
                L.append(f"**The speed is not consistent:** from a {c['from_cmd']:g} m/s command the delivered peak "
                         f"drops to {c['peak_after']:.2f} m/s, after reaching {c['peak_before']:.2f} m/s at lower "
                         f"commands.")
                L.append("")
        agg = p.get("aggregate") or {}
        if agg.get("score") is not None:
            L.append(f"Suite score {agg['score']}, mean tracking error (vx) {agg.get('mean_rmse_vx')}.")
            L.append("")
    if r:
        g = r["gates"]
        L.append("## Robustness to real-world factors")
        L.append("")
        L.append("| gate | result | detail |")
        L.append("|---|---|---|")
        for k, v in g.items():
            if k == "overall":
                continue
            det = ", ".join(f"{a}={b}" for a, b in v.items() if a != "pass")
            L.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {det[:140]} |")
        L.append("")
        if r["weak"]:
            L.append("**Weakest factors** (levels passed of 4, mild to severe; the table of ranges and units is in "
                     "`robustness/report.html`)")
            L.append("")
            L.append("| factor | group | levels passed | largest tolerated |")
            L.append("|---|---|---|---|")
            for n, m in r["weak"][:20]:
                f = r["factors"][n]
                mv = "none" if m["max_value"] is None else f"{m['max_value']:g} {f['unit']}"
                L.append(f"| {n} | {f['group']} | {m['passed_levels']}/{m['of']} | {mv} |")
            L.append("")
        L.append(f"{len(r['strong'])} of {len(r['factors'])} factors passed all four levels.")
        L.append("")
        c = r["combined"]
        if c:
            L.append(f"**All factors at once (level {c['severity_level']+1}):** {c['success']}/{c['runs']} runs "
                     f"succeeded ({c['success_rate']:.0%}), {c['falls']} falls.")
        a = r["adversarial"]
        if a:
            L.append(f"**Worst case the search found:** {'fell' if a['worst_case_fell'] else 'did not fall'}; "
                     f"strongest contributors: {', '.join(a.get('strongest_factors', [])[:6])}.")
        L.append("")
    if graphs:
        L.append("## Graphs")
        L.append("")
        for k, v in graphs.items():
            L.append(f"![{k}]({v})")
            L.append("")
        L.append("The ideal-vs-real graphs for each factor are in `robustness/report.html`.")
    return "\n".join(L) + "\n"


def write_html(md: str, out: Path, graphs: dict[str, str]) -> Path:
    body = []
    in_table = False
    for line in md.split("\n"):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                body.append("<tr>" + "".join(f"<th>{_html.escape(c)}</th>" for c in cells) + "</tr>")
            else:
                body.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("!["):
            name = line[line.index("(") + 1:-1]
            data = base64.b64encode((out / name).read_bytes()).decode()
            body.append(f'<p><img src="data:image/png;base64,{data}" style="max-width:100%"></p>')
        elif line.startswith("# "):
            body.append(f"<h1>{_html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{_html.escape(line[3:])}</h2>")
        elif line.startswith("> "):
            body.append(f"<blockquote>{_html.escape(line[2:])}</blockquote>")
        elif line.startswith("- "):
            body.append(f"<p>&bull; {_html.escape(line[2:])}</p>")
        elif line.strip():
            t = _html.escape(line)
            while "**" in t and t.count("**") >= 2:
                t = t.replace("**", "<b>", 1).replace("**", "</b>", 1)
            body.append(f"<p>{t}</p>")
    if in_table:
        body.append("</table>")
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Sim-to-real judgement</title><style>"
            "body{font:14px system-ui;margin:24px auto;max-width:980px;padding:0 12px}"
            "table{border-collapse:collapse;margin:8px 0}td,th{border-bottom:1px solid #ccc;padding:3px 8px;"
            "text-align:left}blockquote{border-left:4px solid #f4a261;margin:8px 0;padding:4px 12px;color:#444}"
            "</style></head><body>" + "\n".join(body) + "</body></html>")
    p = out / "judgement.html"
    p.write_text(page, encoding="utf-8")
    return p


# ----------------------------------------------------------------------
# the pipeline
# ----------------------------------------------------------------------
def run_judge(policy, out_dir, *, profile: str = "standard", workers: int = 1, assets_dir=None, deploy=None,
              suite=None, seed: int = 0, combined: int | None = None, adversarial: int | None = None,
              skip_performance: bool = False, skip_robustness: bool = False, vx_max=None, vy_max=None, wz_max=None,
              log=print) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = bench = None
    if not skip_performance:
        from .api import evaluate
        log(f"[judge] stage 1/2: performance ({profile}) ...")
        results = evaluate(policy, scenarios=PROFILES[profile], out_dir=out / "performance", seed=seed, video=False,
                           assets_dir=assets_dir, quiet=True, suite=suite, deploy=deploy, vx_max=vx_max,
                           vy_max=vy_max, wz_max=wz_max, workers=workers, plots="none")
    else:
        pj = out / "performance" / "results.json"
        if pj.exists():
            results = json.loads(pj.read_text())
    if not skip_robustness:
        from . import real_bench as rb
        log("[judge] stage 2/2: robustness ...")
        n_c = combined if combined is not None else (8 if profile == "quick" else 24)
        n_a = adversarial if adversarial is not None else (8 if profile == "quick" else 24)
        bench = rb.run_benchmark(policy, out / "robustness", scenarios=ROBUST[profile], workers=workers,
                                 n_combined=n_c, n_adversarial=n_a, deploy=deploy, assets_dir=assets_dir,
                                 suite=suite, vx_max=vx_max, vy_max=vy_max, wz_max=wz_max)
    else:
        bj = out / "robustness" / "bench.json"
        if bj.exists():
            bench = json.loads(bj.read_text())
    an = analyse(results, bench)
    graphs = draw_graphs(an, out)
    name = str(policy)
    md = write_markdown(an, name, profile, graphs)
    (out / "judgement.md").write_text(md, encoding="utf-8")
    write_html(md, out, graphs)
    lab, why = verdict(an)
    slim = {"verdict": lab, "reasons": why, "profile": profile, "graphs": graphs,
            "performance": None if not an["performance"] else {k: v for k, v in an["performance"].items() if k != "rows"},
            "robustness": None if not an["robustness"] else {k: v for k, v in an["robustness"].items() if k != "factors"}}
    (out / "judgement.json").write_text(json.dumps(slim, indent=2, default=float), encoding="utf-8")
    log(f"[judge] verdict: {lab} -> {out / 'judgement.md'} and {out / 'judgement.html'}")
    return slim

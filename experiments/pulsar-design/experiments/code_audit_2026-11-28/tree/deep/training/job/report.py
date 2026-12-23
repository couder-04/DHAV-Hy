"""Reports of S2 job 1 (contract E, test plan 22): the live status page and the final report (task R).

write_status(ctx)  status.html (refreshes itself), status.json, status/graph.png, status/gpu_timeline.png,
                   status/gpu_hours.png. Called by the scheduler every status_every_s seconds.
final(ctx)         report/report.html + report.json: every gate and test with its numbers, per-run curves, guess x
                   arm heatmaps per cell, gain vs time since the start, before / after the first event, calibration,
                   memory-probe retention, ceilings, seed spread, theory vs outcome, GPU timeline and GPU-hours used vs
                   idle by cause. Every figure has its CSV and JSON next to it (plots._table). Also partial, on SIGTERM.

Comparisons use complete seed rounds only (tasks.complete_rounds); when none is complete the figures say so and
show what finished.
"""
import html
import json
import math
import time
from pathlib import Path

import numpy as np

from deep.training.job import tasks as TK
from deep.training.job import telemetry as TL

STATES = ("PASS", "FAIL", "RUNNING", "PENDING", "BLOCKED", "MASKED", "CANCELLED")


def _clean(r):
    """A result without traces and big blobs, for the tables."""
    if not isinstance(r, dict):
        return r
    return {k: v for k, v in r.items() if k not in ("trace", "score")}


def _num(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return "nan" if not math.isfinite(x) else f"{x:.{nd}g}"
    return str(x)


def _counts(ctx):
    c = {s: 0 for s in STATES}
    for s in ctx.state.values():
        c[s] = c.get(s, 0) + 1
    return c


def _tasks(ctx):
    return [ctx.sched.tasks[k] for k in ctx.sched.order] if ctx.sched else []


def _note(ctx, k):
    r = ctx.results.get(k) or {}
    if r.get("error"):
        return r["error"][:160]
    if r.get("reason"):
        return r["reason"][:160]
    for f in ("verdict", "problems", "heads", "arms", "skipped", "pack"):
        if r.get(f):
            return f"{f}: {r[f]}"[:160]
    return ""


def write_status(ctx):
    """The live page: counts, projected finish, masks, the graph coloured by state, GPU timeline and use."""
    from deep.s2 import plots
    out = ctx.out
    sd = out / "status"
    sd.mkdir(parents=True, exist_ok=True)
    sch = ctx.sched
    prog = sch.progress() if sch else {}
    use = sch.gpu_use() if sch else {}
    tel = TL.read(out / "telemetry.csv")
    figs = []
    try:
        figs.append(plots.job_graph(_tasks(ctx), ctx.state, sd / "graph.png"))
        figs.append(plots.gpu_timeline(use, sd / "gpu_timeline.png", tel[-2000:] or None))
        figs.append(plots.gpu_hours(use, sd / "gpu_hours.png"))
    except Exception as e:                            # noqa: BLE001 - the page still shows the tables
        figs.append(f"figure error: {e!r}")
    js = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - ctx.t0, 1),
          "counts": _counts(ctx), "progress": prog, "masks": ctx.masks, "pack": ctx.pack,
          "stop": sch.stop_reason if sch else None, "telemetry_last": tel[-len(ctx.gpus):] if tel else []}
    TK_json(sd / "status.json", js)
    rows = "".join(
        f"<tr class='{html.escape(ctx.state.get(t.key, ''))}'><td>{html.escape(t.key)}</td><td>{t.resource}</td>"
        f"<td>{t.scope}</td><td>{ctx.state.get(t.key)}</td><td>{_num((ctx.results.get(t.key) or {}).get('_s'))}</td>"
        f"<td>{html.escape(_note(ctx, t.key))}</td></tr>" for t in _tasks(ctx))
    imgs = "".join(f"<img src='status/{Path(f).name}' style='max-width:100%'><br>" for f in figs if f.endswith(".png"))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>S2 job status</title>
<style>body{{font:13px sans-serif;margin:16px;background:#fff;color:#111}} table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:2px 6px;font-size:12px}} .PASS td:nth-child(4){{background:#cfe9dd}}
.FAIL td:nth-child(4){{background:#f6c9b5}} .RUNNING td:nth-child(4){{background:#cde7f6}}
.BLOCKED td:nth-child(4),.MASKED td:nth-child(4){{background:#f3d9e8}}</style></head><body>
<h1>S2 job 1: status</h1>
<p>{js['time']} · elapsed {js['elapsed_s'] / 3600:.2f} h · {' · '.join(f'{k} {v}' for k, v in js['counts'].items() if v)}
{' · STOP: ' + html.escape(str(js['stop'])) if js['stop'] else ''}</p>
<p>GPU work left {_num(prog.get('gpu_work_left_s'))} s at solo speed · projected finish in
{_num(prog.get('projected_finish_s'))} s · live updates/s {_num(prog.get('ups'))} · packing {ctx.pack.get('per_gpu')}
per card</p>
<p>masks: {html.escape(json.dumps({k: sorted(v) for k, v in ctx.masks.items() if v}))}</p>
{imgs}
<table><tr><th>task</th><th>resource</th><th>scope</th><th>state</th><th>s</th><th>note</th></tr>{rows}</table>
<p>Numbers: status/status.json, state.json, masks.json, gpu_use.json, telemetry.csv, events.jsonl.</p>
</body></html>"""
    (out / "status.html").write_text(page)
    return out / "status.html"


def TK_json(path, obj):
    from deep.training.job.scheduler import atomic_json
    atomic_json(path, obj)


# ----------------------------------------------------------------------------- collecting the scores
def _score(ctx, run_key):
    return ctx.result(TK.key("SC", run_key.replace("[", ":").rstrip("]"))).get("score")


def _runs_by_round(ctx, arms):
    """{arm: {round: score}} from E1 (rounds 0..S-1) and EX extra rounds; plus the rounds that are complete."""
    S = int(ctx.rules["rounds"])
    X = int(ctx.rules["ex"].get("rounds", 0))
    out = {}
    for a in arms:
        for s in range(S + X):
            rk = TK.key("E1" if s < S else "EX", a, f"s{s}")
            sc = _score(ctx, rk)
            if sc:
                out.setdefault(a, {})[s] = sc
    return out, TK.complete_rounds(ctx, arms)


def _mean_over(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else None


def final(ctx):
    """Task R: the whole report (also partial: ctx.partial after a stop). Returns {report, partial, figures}."""
    from deep.s2 import plots
    rd = ctx.out / "report"
    (rd / "runs").mkdir(parents=True, exist_ok=True)
    rules = ctx.rules
    groups = rules["guess_groups"]
    ranked = TK.arms_with(rules, *rules.get("rank_roles", ["reference", "candidate", "baseline"]))
    all_arms = list(rules["arms"])
    by, complete = _runs_by_round(ctx, all_arms)
    use_rounds = complete if complete else sorted({s for a in by for s in by[a]})
    tag = f"complete rounds {complete}" if complete else f"NO complete round (shown: rounds {use_rounds})"
    masked_heads = set(ctx.masks["heads"]) | set(ctx.result("K5").get("ceiling_masks", []))
    figs, sections = [], []

    def fig(name, fn, *a, **kw):
        try:
            p = fn(*a, **kw)
            figs.append(p)
            return p
        except Exception as e:                        # noqa: BLE001 - one broken figure never stops R
            figs.append(f"{name}: error {e!r}")
            return None

    # per-run curves
    want = tuple(rules.get("run_curves_for", ["E1", "EX", "L6", "GAIT", "K5", "S1R"]))
    for k, p in sorted(ctx.sched.run_dirs.items() if ctx.sched else []):
        if k.split("[")[0] not in want:
            continue
        rows = TK.metrics(p)
        if rows:
            fig(k, plots.run_curves, rows, rd / "runs" / f"{TK.safe(k)}.png", title=k)
    # guess x arm heatmaps per cell (mean over the rounds used)
    cells = sorted({c for a in by for s in by[a] for c in by[a][s]["cells"]})
    for cell in cells:
        tab = {}
        for a in all_arms:
            if a not in by:
                continue
            gs = {}
            for s in use_rounds:
                sc = by[a].get(s)
                for g, v in (sc["cells"].get(cell, {}) if sc else {}).items():
                    gs.setdefault(g, []).append(v["gain"])
            tab[a] = {g: _mean_over(v) for g, v in gs.items()}
        if tab:
            fig(f"heat_{cell}", plots.guess_arm_heat, tab, rd / f"heat_{cell}.png",
                f"Gain over prior, cell '{cell}' (nats/tick), {tag}")
    # gain vs time, before / after, seed spread, calibration (per group, mean over the group's heads not masked)
    series, ba, seeds, cal = {}, {}, {}, {}
    edges = None
    for gname, heads in groups.items():
        hs = [h for h in heads if h not in masked_heads]
        for a in all_arms:
            if a not in by:
                continue
            bins, b4, af, per = [], [], [], []
            for s in use_rounds:
                sc = by[a].get(s)
                if not sc:
                    continue
                edges = sc["time"]["edges_s"]
                rows = [sc["time"][h] for h in hs if h in sc["time"]]
                if rows:
                    bins.append([_mean_over([r[i] for r in rows]) for i in range(len(edges) - 1)])
                b4.append(_mean_over([sc["before_after"].get(h, {}).get("before") for h in hs]))
                af.append(_mean_over([sc["before_after"].get(h, {}).get("after") for h in hs]))
                gg, _ = TK.group_gain(sc, hs)
                per.append(gg)
            if bins:
                series.setdefault(gname, {})[a] = [_mean_over([b[i] for b in bins]) for i in range(len(bins[0]))]
            ba.setdefault(gname, {})[a] = (_mean_over(b4), _mean_over(af))
            seeds.setdefault(gname, {})[a] = per
    for a in all_arms:
        vals = {k: [] for k in ("cover1", "cover95", "slope", "intercept")}
        for s in use_rounds:
            sc = by.get(a, {}).get(s)
            for g, c in (sc["calib"].items() if sc else []):
                for k in vals:
                    if k in c:
                        vals[k].append(c[k])
        if any(vals.values()):
            cal[a] = {k: _mean_over(v) for k, v in vals.items()}
    if series and edges:
        fig("gain_vs_time", plots.gain_vs_time, series, edges, rd / "gain_vs_time.png")
    if ba:
        fig("before_after", plots.before_after, ba, rd / "before_after.png")
    if seeds:
        fig("seed_bars", plots.seed_bars, seeds, rd / "seed_bars.png")
    if cal:
        fig("calibration", plots.calibration, cal, rd / "calibration.png")
    # memory probe (K4), ceilings (K5)
    probe = {a: ctx.result(TK.key("K4", a)).get("probe") for a in all_arms if ctx.result(TK.key("K4", a)).get("probe")}
    if probe:
        fig("probe", plots.probe_retention, probe, rd / "probe_retention.png")
    ceil = ctx.result("K5").get("ceiling") or {}
    if ceil:
        best = {}
        for a in ranked:
            for s in use_rounds:
                sc = by.get(a, {}).get(s)
                for h, v in (sc["cells"].get("all", {}).items() if sc else []):
                    if h in ceil and (h not in best or v["gain"] > best[h]["gain"]):
                        best[h] = {"arm": a, "gain": v["gain"]}
        fig("ceilings", plots.ceilings, ceil, best, rd / "ceilings.png")
    # theory vs outcome (19.2)
    claims = TK.theory_claims(ctx)
    tv = []
    for gname in groups:
        g4 = ctx.result(TK.key("GATE4", gname))
        z = float(g4.get("z", rules.get("win_z", 2.0)))
        for a in ranked:
            pa = (g4.get("per_arm") or {}).get(a)
            th = claims.get(a, {}).get(gname)
            if pa is None:
                outc = "no data"
            else:
                outc = "does" if pa["gain"] is not None and pa["se"] is not None and pa["gain"] > z * pa["se"] \
                    else "does not"
            tv.append({"arm": a, "group": gname, "theory": th, "outcome": outc, "reading": reading(th, outc)})
    if tv:
        fig("theory", plots.theory_vs_outcome, tv, rd / "theory_vs_outcome.png")
    # GPU use, graph
    use = ctx.sched.gpu_use() if ctx.sched else {}
    tel = TL.read(ctx.out / "telemetry.csv")
    fig("gpu_timeline", plots.gpu_timeline, use, rd / "gpu_timeline.png", tel or None)
    fig("gpu_hours", plots.gpu_hours, use, rd / "gpu_hours.png")
    fig("graph", plots.job_graph, _tasks(ctx), ctx.state, rd / "graph.png")
    # report.json
    gates = {k: _clean(ctx.results.get(k)) for k in ctx.state if k.startswith("GATE")}
    body = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "partial": bool(getattr(ctx, "partial", False)),
            "stop": ctx.sched.stop_reason if ctx.sched else None, "counts": _counts(ctx), "rules_sha256":
            rules.get("_sha256"), "complete_rounds": complete, "rounds_used": use_rounds, "gates": gates,
            "masks": ctx.masks, "pack": ctx.pack, "measured_ups": ctx.measured_ups,
            "tasks": {k: {"state": ctx.state[k], **(_clean(ctx.results.get(k)) or {})} for k in ctx.state},
            "theory_vs_outcome": tv, "gpu_use": {k: v for k, v in use.items() if k != "intervals"},
            "figures": [str(Path(f).relative_to(rd)) if str(f).startswith(str(rd)) else f for f in figs]}
    TK_json(rd / "report.json", body)
    _html(ctx, rd, body, figs, tag)
    return {"report": str(rd / "report.html"), "partial": body["partial"], "figures": len(figs)}


def reading(theory, outcome):
    """Test plan 19.2: theory x outcome -> what it means."""
    if theory is None or outcome == "no data":
        return "no claim" if theory is None else "no data"
    if theory == "partly":
        return "partly"
    return {("can", "does"): "strong", ("can", "does not"): "check training",
            ("cannot", "does not"): "confirmed no", ("cannot", "does"): "suspect leak"}.get((theory, outcome), "?")


def _html(ctx, rd, body, figs, tag):
    g4 = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v.get('verdict')))}</td><td>{html.escape(str(v.get('winner')))}"
        f"</td><td>{html.escape(str(v.get('tie_set')))}</td><td>{html.escape(str(v.get('top_arms')))}</td>"
        f"<td>{html.escape(str(v.get('rounds')))}</td></tr>"
        for k, v in sorted(body["gates"].items()) if k.startswith("GATE4") and isinstance(v, dict))
    tasks = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['state']}</td><td>{html.escape(_note(ctx, k))}</td></tr>"
        for k, v in body["tasks"].items())
    imgs = []
    for f in figs:
        if str(f).endswith(".png"):
            rel = Path(f).relative_to(rd)
            imgs.append(f"<figure><img src='{rel}' style='max-width:100%'><figcaption>{rel} · "
                        f"<a href='{rel.with_suffix('.csv')}'>CSV</a> · <a href='{rel.with_suffix('.json')}'>JSON</a>"
                        f"</figcaption></figure>")
        else:
            imgs.append(f"<p>{html.escape(str(f))}</p>")
    use = body["gpu_use"]
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>S2 job report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font:13px sans-serif;margin:16px;background:#fff;color:#111;max-width:1100px}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:2px 6px;font-size:12px}}</style></head><body>
<h1>S2 job 1: report{' (PARTIAL: ' + html.escape(str(body['stop'])) + ')' if body['partial'] else ''}</h1>
<p>{body['time']} · {' · '.join(f'{k} {v}' for k, v in body['counts'].items() if v)} · {html.escape(tag)}</p>
<p>GPU: used {use.get('used_card_s', 0) / 3600:.2f} card-hours of {use.get('wall_card_s', 0) / 3600:.2f};
idle by cause {html.escape(json.dumps({k: round(v / 3600, 3) for k, v in use.get('idle_card_s', {}).items()}))}</p>
<h2>GATE4 per guess group</h2>
<table><tr><th>group</th><th>verdict</th><th>winner</th><th>tie set</th><th>top arms (L6)</th><th>rounds</th></tr>{g4}</table>
<p>The win rule here is the job's stand-in until the frozen rule is wired; the user chooses from this page.</p>
<h2>Figures</h2>{''.join(imgs)}
<h2>Every task</h2><table><tr><th>task</th><th>state</th><th>note</th></tr>{tasks}</table>
<p>All numbers: report.json; masks.json, state.json, gpu_use.json, telemetry.csv, events.jsonl in the job folder.</p>
</body></html>"""
    (rd / "report.html").write_text(page)

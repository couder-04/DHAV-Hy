"""Graphs for every step of Stage 2 (user, 23 Nov: "log everything and draw graphs ... graphs for all").

worlds  draws per parameter (histograms with the range), rejection by check, command coverage near v_max
data    true-value distributions, speed reached vs commanded, events and falls per episode
run     training curves; per-guess R2 / AUC with episode-bootstrap bars; coverage and calibration curves;
        R2 by slice; mixing (partial correlation); memory profile; permutation (layer test 2)
compare paired R2 of two runs with the win-rule verdict
study   every finished run of a plan on one chart per study

Colours: Okabe-Ito (colour-blind safe) for categories, one blue ramp for amounts, red-blue for signed values.
Every figure is saved as PNG next to the JSON it was drawn from.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.ticker          # noqa: E402,F401

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9, "axes.titlesize": 10})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return str(path)


# ----------------------------------------------------------------------------- worlds
def worlds(mat, names, report, out, params=None):
    """One small histogram per drawn parameter, its range shaded; then rejection by check."""
    from deep.s0 import worlds as W
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cols = [n for n in names if n not in ("seed",)]
    n = len(cols)
    k = 6
    fig, axs = plt.subplots(int(np.ceil(n / k)), k, figsize=(2.2 * k, 1.6 * np.ceil(n / k)))
    for ax, name in zip(axs.flat, cols):
        v = mat[:, names.index(name)]
        p = W.PARAMS[W.INDEX[name]] if name in W.INDEX else None
        log = p is not None and p.law == "loguniform"
        ax.hist(v, bins=np.geomspace(p.lo, p.hi, 30) if log else 30, color=OI[0], alpha=0.85)
        if p is not None:
            ax.axvspan(p.lo, p.hi, color=OI[1], alpha=0.08)
            if log:
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_xticks([p.lo, p.hi], [f"{p.lo:g}", f"{p.hi:g}"])
            ax.set_title(f"{name} [{p.status}]", fontsize=7)
        else:
            ax.set_title(name, fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    paths = [_save(fig, out / "worlds_draws.png")]
    fig, ax = plt.subplots(figsize=(5, 2.5))
    f = report.get("failed_by_check", {})
    ax.barh(list(f), [v / report["drawn"] for v in f.values()], color=OI[3])
    ax.set_xlabel(f"share of draws failing (kept {report['kept']} of {report['drawn']})")
    ax.set_title("Feasibility checks: why draws were rejected")
    paths.append(_save(fig, out / "worlds_rejection.png"))
    if "v_max" in names:
        rng = np.random.default_rng(0)
        vm = mat[:, names.index("v_max")]
        share = []
        for mode in ("independent", "conditional"):
            hits = []
            for row in mat[: min(len(mat), 500)]:
                w = dict(zip(names, row))
                sch = W.command_schedule(w, 60.0, rng, mode=mode)
                u = np.array([s[2][0] for s in sch])
                hits.append(np.mean(u >= W.TOP_FROM * w["v_max"]))
            share.append(hits)
        fig, ax = plt.subplots(figsize=(5, 2.5))
        ax.hist(share, bins=20, color=OI[:2], label=["independent (23 Nov)", "conditional (22 Nov)"])
        ax.set_xlabel("share of command segments near the limit, u >= 0.8 v_max(w), per world")
        ax.legend()
        ax.set_title(f"Command coverage near the limit (v_max median {np.median(vm):.1f} m/s)")
        paths.append(_save(fig, out / "commands_coverage.png"))
    return paths


# ----------------------------------------------------------------------------- data
def data(d, out, guesses=None):
    """What the collected data holds: truth distributions, speed reached vs asked, events and falls."""
    from deep.s2 import targets as TG
    from deep.data import dataset as DS
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = guesses or [g for g in TG.DEFAULT_GUESSES if not g.startswith("use_")]
    k = 6
    fig, axs = plt.subplots(int(np.ceil(len(names) / k)), k, figsize=(2.2 * k, 1.6 * np.ceil(len(names) / k)))
    for ax, g in zip(axs.flat, names):
        v = d.truth[:, TG.INDEX[g]]
        v = v[np.isfinite(v)]
        ax.hist(v, bins=30, color=OI[0] if TG.KIND[g] == "gauss" else OI[2])
        ax.set_title(g, fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[len(names):]:
        ax.axis("off")
    paths = [_save(fig, out / "data_truths.png")]
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sel = np.random.default_rng(0).choice(len(d.seen), min(20000, len(d.seen)), replace=False)
    ax.scatter(d.seen[sel, 0], d.truth[sel, TG.INDEX["vx"]], s=2, alpha=0.2, color=OI[0])
    ax.plot([-2, 8], [-2, 8], color=OI[7], lw=1)
    ax.set_xlabel("commanded vx in the frame (m/s)")
    ax.set_ylabel("true vx (m/s)")
    ax.set_title("Speed reached vs commanded")
    paths.append(_save(fig, out / "data_speed.png"))
    rows = []
    for a, b in DS.episode_slices(d.epi):
        tr = d.truth[a:b]
        rows.append([tr[:, TG.INDEX[c]].max() for c in ("fall", "leg_hit", "event_slip", "event_saturation", "push_recent")])
    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(5, 2.5))
    labels = ["fall", "leg hit", "slip seen", "saturation seen", "push"]
    ax.bar(labels, rows.mean(0), color=OI[3])
    ax.set_ylabel("share of episodes")
    ax.set_title(f"Events per episode ({len(rows)} episodes)")
    paths.append(_save(fig, out / "data_events.png"))
    # per driver: does each driver hold up on the worlds it gets? (driver qualification)
    drv = np.array([DS.world_of(d, int(d.epi[a])).get("driver", 0) for a, _ in DS.episode_slices(d.epi)])
    vmax = np.array([np.nanmax(np.abs(d.truth[a:b, TG.INDEX["vx"]])) for a, b in DS.episode_slices(d.epi)])
    ids = np.unique(drv)
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
    axs[0].bar([str(int(i)) for i in ids], [rows[drv == i, 0].mean() for i in ids], color=OI[3])
    axs[0].set_xlabel("driver index")
    axs[0].set_ylabel("share of episodes with a fall")
    axs[1].bar([str(int(i)) for i in ids], [np.median(vmax[drv == i]) for i in ids], color=OI[0])
    axs[1].set_xlabel("driver index")
    axs[1].set_ylabel("median top |vx| (m/s)")
    fig.suptitle("Per driver: falls and speed reached")
    paths.append(_save(fig, out / "data_per_driver.png"))
    return paths


# ----------------------------------------------------------------------------- one run
def run(report, history, out):
    out = Path(out)
    paths = []
    if history:
        fig, ax = plt.subplots(figsize=(4.5, 2.8))
        e = [h["epoch"] for h in history]
        ax.plot(e, [h["train"] for h in history], color=OI[0], lw=2, label="train")
        ax.plot(e, [h["val"] for h in history], color=OI[1], lw=2, label="validation episodes")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend()
        ax.set_title(f"Training: {report['run']['name']}")
        paths.append(_save(fig, out / "train_curve.png"))
    G = report["guesses"]
    gauss = [g for g in G if G[g]["kind"] == "gauss"]
    bern = [g for g in G if G[g]["kind"] == "bern"]
    if gauss:
        r2 = [G[g]["r2_boot"]["est"] if G[g]["r2_boot"]["est"] is not None else np.nan for g in gauss]
        lo = [G[g]["r2_boot"]["lo"] if G[g]["r2_boot"]["lo"] is not None else np.nan for g in gauss]
        hi = [G[g]["r2_boot"]["hi"] if G[g]["r2_boot"]["hi"] is not None else np.nan for g in gauss]
        fig, ax = plt.subplots(figsize=(4.5, 0.22 * len(gauss) + 1))
        y = np.arange(len(gauss))
        ax.barh(y, np.clip(r2, -0.2, 1), color=OI[0])
        ax.errorbar(np.clip(r2, -0.2, 1), y, xerr=[np.clip(np.array(r2) - lo, 0, None), np.clip(np.array(hi) - r2, 0, None)],
                    fmt="none", color=OI[7], lw=1)
        ax.set_yticks(y, gauss, fontsize=7)
        ax.set_xlim(-0.2, 1)
        ax.set_xlabel(f"R2 on unseen episodes (95 % episode bootstrap, {report['episodes']} episodes)")
        ax.set_title("Amounts: how much of each truth the guess explains")
        paths.append(_save(fig, out / "r2_per_guess.png"))
        c1 = [G[g]["slices"]["all"].get("cover_1sigma", np.nan) for g in gauss]
        c2 = [G[g]["slices"]["all"].get("cover_2sigma", np.nan) for g in gauss]
        fig, ax = plt.subplots(figsize=(4.5, 0.22 * len(gauss) + 1))
        ax.scatter(c1, y, color=OI[0], label="inside 1 sigma", zorder=3)
        ax.scatter(c2, y, color=OI[1], label="inside 2 sigma", zorder=3)
        ax.axvline(0.683, color=OI[0], lw=1, ls="--")
        ax.axvline(0.954, color=OI[1], lw=1, ls="--")
        ax.set_yticks(y, gauss, fontsize=7)
        ax.set_xlim(0, 1)
        ax.legend(loc="lower left", fontsize=7)
        ax.set_title("Is the spread honest?\n(dashed: 68 % and 95 %, what an honest spread gives)")
        paths.append(_save(fig, out / "coverage.png"))
        fig, ax = plt.subplots(figsize=(4, 3.5))
        for i, g in enumerate(gauss[:8]):
            cc = G[g]["slices"]["all"].get("calibration_curve", {})
            if cc:
                ax.plot([float(k) for k in cc], list(cc.values()), color=OI[i % len(OI)], lw=1.5, label=g)
        ax.plot([0, 1], [0, 1], color=OI[7], lw=1, ls="--")
        ax.set_xlabel("nominal interval")
        ax.set_ylabel("share of truths inside")
        ax.legend(fontsize=6)
        ax.set_title("Calibration curves (first 8 amounts)")
        paths.append(_save(fig, out / "calibration.png"))
        sl = [s for s in G[gauss[0]]["slices"]]
        M = np.array([[G[g]["slices"].get(s, {}).get("r2", np.nan) if G[g]["slices"].get(s, {}).get("r2") is not None
                       else np.nan for s in sl] for g in gauss], dtype=float)
        paths.append(_heat(M, gauss, sl, "R2 by slice", out / "r2_by_slice.png", vmin=-0.2, vmax=1, cmap="Blues"))
    if bern:
        auc = [G[g]["auc_boot"]["est"] if G[g]["auc_boot"]["est"] is not None else np.nan for g in bern]
        pr = [G[g]["prauc_boot"]["est"] if G[g]["prauc_boot"]["est"] is not None else np.nan for g in bern]
        base = [G[g]["slices"]["all"].get("base_rate", np.nan) for g in bern]
        fig, ax = plt.subplots(figsize=(4.5, 0.3 * len(bern) + 1))
        y = np.arange(len(bern))
        ax.barh(y - 0.2, auc, height=0.4, color=OI[0], label="ROC-AUC")
        ax.barh(y + 0.2, pr, height=0.4, color=OI[1], label="PR-AUC")
        ax.scatter(base, y + 0.2, marker="|", s=120, color=OI[7], label="base rate (PR-AUC of a coin)")
        ax.set_yticks(y, bern, fontsize=7)
        ax.set_xlim(0, 1)
        ax.legend(fontsize=6, loc="lower right")
        ax.set_title("Yes/no guesses")
        paths.append(_save(fig, out / "yes_no.png"))
    mix = report.get("mixing")
    if mix:
        P = np.array([[mix["partial_corr_error_vs_truth"][g][t] if mix["partial_corr_error_vs_truth"][g][t] is not None
                       else np.nan for t in mix["truth_names"]] for g in mix["names"]], dtype=float)
        paths.append(_heat(P, mix["names"], mix["truth_names"], "Mixing: partial corr(error of guess, true world value)",
                           out / "mixing.png", vmin=-0.5, vmax=0.5, cmap="RdBu_r"))
    lt = report.get("layer_tests", {})
    if lt.get("memory"):
        mem = lt["memory"]
        names = list(mem["profile"])
        A = np.array([mem["profile"][g] for g in names])
        A = A / np.maximum(A.max(1, keepdims=True), 1e-12)
        paths.append(_heat(A, names, mem["rows"], "Memory profile: |d mu / d input| by age (row max = 1)",
                           out / "memory_profile.png", vmin=0, vmax=1, cmap="Blues"))
    if lt.get("permutation"):
        per = lt["permutation"]
        layers = list(per)
        names = list(per[layers[0]])
        A = np.array([[per[l][g] for l in layers] for g in names])
        paths.append(_heat(A, names, layers, "Layer test 2: NLL rise when a layer is shuffled",
                           out / "permutation.png", vmin=0, vmax=np.nanpercentile(A, 95) or 1, cmap="Blues"))
    return paths


def _heat(A, rows, cols, title, path, vmin, vmax, cmap):
    fig, ax = plt.subplots(figsize=(0.35 * len(cols) + 2.5, 0.22 * len(rows) + 1.2))
    im = ax.imshow(A, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(rows)), rows, fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title)
    return _save(fig, path)


# ----------------------------------------------------------------------------- two runs, a study
def compare(res, name_a, name_b, path):
    per = res["per_guess"]
    names = list(per)
    est = np.array([per[g]["est"] if per[g]["est"] is not None else np.nan for g in names])
    se = np.array([per[g]["se"] if per[g]["se"] is not None else np.nan for g in names])
    col = [OI[0] if per[g]["verdict"] == "A" else OI[3] if per[g]["verdict"] == "B" else "#999999" for g in names]
    fig, ax = plt.subplots(figsize=(4.5, 0.22 * len(names) + 1.2))
    y = np.arange(len(names))
    ax.barh(y, est, color=col)
    ax.errorbar(est, y, xerr=2 * se, fmt="none", color=OI[7], lw=1)
    ax.axvline(0, color=OI[7], lw=1)
    ax.set_yticks(y, names, fontsize=7)
    t = res["tally"]
    ax.set_title(f"R2({name_a}) - R2({name_b}), bars = 2 SE\n{name_a} wins {t['A']} · tie {t['tie']} · {name_b} wins {t['B']}")
    return _save(fig, path)


def study(plan_dir, out=None):
    """Every finished run in a plan: mean R2 over amounts and mean AUC over yes/no, one bar per run, by study."""
    plan_dir = Path(plan_dir)
    out = Path(out or plan_dir / "figures")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rp in sorted((plan_dir / "runs").glob("*/report.json")):
        r = json.load(open(rp))
        G = r["guesses"]
        r2 = [G[g]["r2_boot"]["est"] for g in G if G[g]["kind"] == "gauss" and G[g]["r2_boot"]["est"] is not None]
        auc = [G[g]["auc_boot"]["est"] for g in G if G[g]["kind"] == "bern" and G[g]["auc_boot"]["est"] is not None]
        rows.append((rp.parent.name, np.mean(r2) if r2 else np.nan, np.mean(auc) if auc else np.nan, r["run"]["n_params"]))
    paths = []
    for prefix in ("fades", "curve", "switch", "layers", "rival", "fill", "cmd", "labels"):
        sel = [r for r in rows if r[0].split("_", 1)[1].startswith(prefix)]
        if not sel:
            continue
        fig, ax = plt.subplots(figsize=(5, 0.3 * len(sel) + 1.2))
        y = np.arange(len(sel))
        ax.barh(y - 0.2, [r[1] for r in sel], height=0.4, color=OI[0], label="mean R2 (amounts)")
        ax.barh(y + 0.2, [r[2] for r in sel], height=0.4, color=OI[1], label="mean ROC-AUC (yes/no)")
        ax.set_yticks(y, [f"{r[0].split('_', 1)[1]}  ({r[3] or '-'} w)" for r in sel], fontsize=7)
        ax.set_xlim(0, 1)
        ax.legend(fontsize=6, loc="lower right")
        ax.set_title(f"Study '{prefix}': one bar per run (the win rule decides, not these means)")
        paths.append(_save(fig, out / f"study_{prefix}.png"))
    json.dump([{"run": r[0], "mean_r2": r[1], "mean_auc": r[2], "n_params": r[3]} for r in rows],
              open(out / "study_summary.json", "w"), indent=1, default=float)
    return paths


# ----------------------------------------------------------------------------- S2 job 1 (contract E, Phase 3b)
# Every figure below also writes its numbers next to the PNG: <name>.csv (flat rows) and <name>.json.
JOB_STATE_COL = {"PASS": OI[2], "FAIL": OI[3], "RUNNING": OI[4], "PENDING": "#DDDDDD", "BLOCKED": OI[5],
                 "MASKED": OI[1], "CANCELLED": "#888888"}


def _table(rows, path):
    """rows (list of flat dicts) -> path.csv and path.json (path without suffix, or the PNG path)."""
    import csv
    p = Path(path).with_suffix("")
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(p.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(p.with_suffix(".json"), "w"), indent=1, default=float)
    return str(p.with_suffix(".csv"))


def _nan(x):
    return np.nan if x is None else float(x)


def job_graph(tasks, state, path):
    """Graph v2 by task ID (instances pooled: 'E1 21/30'), coloured by state: FAIL if any failed, RUNNING if any
    runs, PASS when all passed, else the commonest state. Layers = longest need chain from the roots."""
    ids, members, edges = [], {}, set()
    of = {t.key: t.id for t in tasks}
    for t in tasks:
        if t.id not in members:
            ids.append(t.id)
            members[t.id] = []
        members[t.id].append(t.key)
        for d in list(t.needs) + list(t.after):
            if d in of and of[d] != t.id:
                edges.add((of[d], t.id, d in t.after))
    depth = {i: 0 for i in ids}
    for _ in range(len(ids)):
        for a, b, _s in edges:
            depth[b] = max(depth[b], depth[a] + 1)
    layers = {}
    for i in ids:
        layers.setdefault(depth[i], []).append(i)
    pos = {}
    for dpt, row in layers.items():
        for j, i in enumerate(row):
            pos[i] = (j - (len(row) - 1) / 2, -dpt)
    agg, rows = {}, []
    for i in ids:
        st = [state.get(k, "PENDING") for k in members[i]]
        n_pass = st.count("PASS")
        if "FAIL" in st:
            a = "FAIL"
        elif "RUNNING" in st:
            a = "RUNNING"
        elif n_pass == len(st):
            a = "PASS"
        else:
            a = max(set(st), key=st.count)
        agg[i] = a
        rows.append({"id": i, "state": a, "n": len(st), **{s: st.count(s) for s in JOB_STATE_COL}})
    w = max(len(r) for r in layers.values())
    fig, ax = plt.subplots(figsize=(max(6, 1.25 * w), 0.75 * len(layers) + 1))
    for a, b, soft in edges:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0, x1], [y0, y1], color="#999999", lw=0.6, ls=":" if soft else "-", zorder=1)
    for i in ids:
        x, y = pos[i]
        n = len(members[i])
        lab = i if n == 1 else f"{i} {sum(state.get(k) == 'PASS' for k in members[i])}/{n}"
        ax.text(x, y, lab, ha="center", va="center", fontsize=6.5, zorder=2,
                bbox=dict(boxstyle="round,pad=0.25", fc=JOB_STATE_COL.get(agg[i], "#FFFFFF"), ec="#444444", lw=0.5))
    for j, (s, c) in enumerate(JOB_STATE_COL.items()):
        ax.scatter([], [], color=c, label=s, s=30)
    ax.legend(fontsize=6, loc="upper right", ncol=4, frameon=False)
    ax.set_xlim(-w / 2 - 0.5, w / 2 + 0.5)
    ax.set_ylim(-len(layers), 0.8)
    ax.axis("off")
    ax.set_title("S2 job 1: graph v2 by task (solid = needs pass, dotted = finished in any state)")
    _table(rows, path)
    return _save(fig, path)


def gpu_timeline(use, path, tel=None):
    """Busy intervals per card (one thin lane per run sharing the card), coloured by task ID; utilisation from
    telemetry.csv under it when it has real nvidia-smi rows."""
    from matplotlib.patches import Patch
    iv = use.get("intervals", [])
    n = int(use.get("n_gpus", 1))
    ids = sorted({k.split("[")[0] for _, k, _, _, _ in iv})
    pal = OI if len(ids) <= len(OI) else [plt.cm.tab20(i % 20) for i in range(len(ids))]
    col = {i: pal[j % len(pal)] for j, i in enumerate(ids)}
    t_end = max([b or a for _, _, a, b, _ in iv] + [1.0])
    div, unit = (1, "s") if t_end < 600 else (60, "min") if t_end < 3 * 3600 else (3600, "h")
    tel = [r for r in (tel or []) if r.get("source") == "nvidia-smi"]
    fig, axs = plt.subplots(2 if tel else 1, 1, figsize=(8, 1.0 * n + (2.6 if tel else 1.4)), squeeze=False)
    ax = axs[0, 0]
    lanes, rows = {}, []
    for g, k, a, b, w in sorted(iv, key=lambda x: x[2]):
        b = t_end if b is None else b
        free = [ln for ln in range(8) if lanes.get((g, ln), -1.0) <= a]
        ln = free[0] if free else 0
        lanes[(g, ln)] = b
        ax.barh(g + 0.1 * ln - 0.35, (b - a) / div, left=a / div, height=0.09, color=col[k.split("[")[0]],
                edgecolor="none")
        rows.append({"gpu": g, "task": k, "start_s": a, "end_s": b, "share": w})
    ax.set_yticks(range(n), [f"GPU {g}" for g in range(n)])
    ax.set_xlabel(f"{unit} since start")
    if ids:
        ax.legend(handles=[Patch(color=col[i], label=i) for i in ids], fontsize=6, ncol=min(10, len(ids)),
                  loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False)
    ax.set_title("GPU timeline: one thin lane per run sharing a card")
    if tel:
        ax2 = axs[1, 0]
        for g in sorted({int(r["gpu"]) for r in tel}):
            rr = [r for r in tel if int(r["gpu"]) == g]
            ax2.plot([r["t_s"] / div for r in rr], [r["util_pct"] for r in rr], lw=0.8, color=OI[g % 8],
                     label=f"GPU {g} util %")
            ax2.plot([r["t_s"] / div for r in rr], [100 * r["mem_used_mib"] / max(r["mem_total_mib"], 1) for r in rr],
                     lw=0.8, ls="--", color=OI[g % 8], label=f"GPU {g} memory %")
        ax2.set_ylim(0, 105)
        ax2.set_xlabel(f"{unit} since start")
        ax2.legend(fontsize=6, ncol=4)
    _table(rows, path)
    return _save(fig, path)


def gpu_hours(use, path):
    """GPU-hours: used, and idle by cause (card-hours of free capacity)."""
    rows = [{"what": "used", "card_hours": use.get("used_card_s", 0) / 3600}]
    rows += [{"what": f"idle: {k}", "card_hours": v / 3600} for k, v in sorted(use.get("idle_card_s", {}).items(),
                                                                               key=lambda x: -x[1])]
    fig, ax = plt.subplots(figsize=(5.5, 0.3 * len(rows) + 1.2))
    y = np.arange(len(rows))
    ax.barh(y, [r["card_hours"] for r in rows], color=[OI[2]] + [OI[3]] * (len(rows) - 1))
    ax.set_yticks(y, [r["what"] for r in rows], fontsize=7)
    ax.invert_yaxis()
    tot = use.get("wall_card_s", 0) / 3600
    ax.set_xlabel("card-hours")
    ax.set_title(f"GPU-hours used vs idle (wall x cards = {tot:.2f} card-hours)")
    _table(rows, path)
    return _save(fig, path)


def run_curves(rows, path, title=""):
    """One run's metrics.jsonl: loss (and its parts), per-head gain on val_fit (mean, min, max), lr, grad norm."""
    x = [r.get("update", i) for i, r in enumerate(rows)]
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.6))
    flat = []
    for i, r in enumerate(rows):
        gain = r.get("gain") or {}
        gv = [v for v in gain.values() if v is not None]
        flat.append({"update": x[i], "loss": r.get("loss"), "lr": r.get("lr"), "grad_norm": r.get("grad_norm"),
                     "ups": r.get("ups"), "gain_mean": float(np.mean(gv)) if gv else None,
                     **{f"part_{k}": v for k, v in (r.get("loss_parts") or {}).items()}})
    axs[0].plot(x, [_nan(r.get("loss")) for r in rows], color=OI[0], label="loss")
    parts = sorted({k for r in rows for k in (r.get("loss_parts") or {})})
    for j, k in enumerate(parts[:6]):
        axs[0].plot(x, [_nan((r.get("loss_parts") or {}).get(k)) for r in rows], lw=0.7, color=OI[(j + 1) % 8], label=k)
    axs[0].legend(fontsize=5)
    axs[0].set_title("train loss")
    g = [[v for v in (r.get("gain") or {}).values() if v is not None] for r in rows]
    axs[1].plot(x, [np.mean(v) if v else np.nan for v in g], color=OI[2], label="mean")
    axs[1].fill_between(x, [min(v) if v else np.nan for v in g], [max(v) if v else np.nan for v in g], color=OI[2],
                        alpha=0.2, label="min-max over heads")
    axs[1].axhline(0, color=OI[7], lw=0.6)
    axs[1].legend(fontsize=5)
    axs[1].set_title("gain over prior on val_fit (nats/tick)")
    axs[2].plot(x, [_nan(r.get("lr")) for r in rows], color=OI[1])
    axs[2].set_title("learning rate")
    axs[3].plot(x, [_nan(r.get("grad_norm")) for r in rows], color=OI[3])
    axs[3].set_title("grad norm")
    for a in axs:
        a.set_xlabel("update")
    fig.suptitle(title, fontsize=9)
    _table(flat, path)
    return _save(fig, path)


def guess_arm_heat(table, path, title, se=None):
    """table {arm: {guess: gain}} -> heatmap, guesses down, arms across, red-blue around 0 (nats/tick)."""
    arms = list(table)
    guesses = sorted({g for a in arms for g in table[a]})
    A = np.array([[_nan(table[a].get(g)) for a in arms] for g in guesses]) if guesses else np.zeros((0, len(arms)))
    v = float(np.nanmax(np.abs(A))) if A.size and np.isfinite(A).any() else 1.0
    rows = [{"guess": g, "arm": a, "gain": _nan(table[a].get(g)),
             "se": _nan((se or {}).get(a, {}).get(g))} for g in guesses for a in arms]
    _table(rows, path)
    return _heat(A, guesses, arms, title, path, -v, v, "RdBu")


def gain_vs_time(series, edges, path):
    """series {group: {arm: [gain per time bin]}}, edges in s since the start: one panel per guess group."""
    groups = list(series)
    fig, axs = plt.subplots(1, max(1, len(groups)), figsize=(3.2 * max(1, len(groups)), 2.6), squeeze=False)
    mid = [0.5 * (a + min(b, 2 * max(a, 1))) for a, b in zip(edges[:-1], edges[1:])]
    rows = []
    for ax, gname in zip(axs[0], groups):
        for j, (arm, ys) in enumerate(series[gname].items()):
            ax.plot(mid[:len(ys)], [_nan(y) for y in ys], marker="o", ms=2.5, lw=0.9, color=OI[j % 8], label=arm)
            rows += [{"group": gname, "arm": arm, "t_lo_s": edges[i], "t_hi_s": edges[i + 1], "gain": _nan(y)}
                     for i, y in enumerate(ys)]
        ax.axhline(0, color=OI[7], lw=0.6)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("s since the episode start")
        ax.set_title(gname)
    axs[0, 0].set_ylabel("gain over prior (nats/tick)")
    axs[0, -1].legend(fontsize=5)
    _table(rows, path)
    return _save(fig, path)


def before_after(table, path):
    """table {group: {arm: (before, after)}}: gain before and after the first event (slip or saturation seen)."""
    groups = list(table)
    fig, axs = plt.subplots(1, max(1, len(groups)), figsize=(3.2 * max(1, len(groups)), 2.8), squeeze=False)
    rows = []
    for ax, gname in zip(axs[0], groups):
        arms = list(table[gname])
        y = np.arange(len(arms))
        b = [_nan(table[gname][a][0]) for a in arms]
        af = [_nan(table[gname][a][1]) for a in arms]
        ax.barh(y - 0.2, b, height=0.4, color=OI[4], label="before")
        ax.barh(y + 0.2, af, height=0.4, color=OI[0], label="after")
        ax.set_yticks(y, arms, fontsize=6)
        ax.axvline(0, color=OI[7], lw=0.6)
        ax.set_title(gname)
        rows += [{"group": gname, "arm": a, "before": b[i], "after": af[i]} for i, a in enumerate(arms)]
    axs[0, -1].legend(fontsize=6)
    fig.suptitle("Gain before vs after the first event (nats/tick)", fontsize=9)
    _table(rows, path)
    return _save(fig, path)


def calibration(table, path):
    """table {arm: {cover1, cover95, slope, intercept}} (means over heads): coverage vs 68 / 95 %, p slope vs 1."""
    arms = list(table)
    fig, axs = plt.subplots(1, 2, figsize=(8, 0.25 * len(arms) + 1.6))
    y = np.arange(len(arms))
    c1 = [_nan(table[a].get("cover1")) for a in arms]
    c95 = [_nan(table[a].get("cover95")) for a in arms]
    axs[0].scatter(c1, y, color=OI[0], label="1 sigma")
    axs[0].scatter(c95, y, color=OI[1], label="95 %")
    for v, lo, hi in ((0.683, 0.63, 0.73), (0.95, 0.90, 0.98)):
        axs[0].axvline(v, color=OI[7], lw=0.6)
        axs[0].axvspan(lo, hi, color=OI[2], alpha=0.08)
    axs[0].set_yticks(y, arms, fontsize=6)
    axs[0].set_title("Gaussian coverage (bands = pass ranges)")
    axs[0].legend(fontsize=6)
    sl = [_nan(table[a].get("slope")) for a in arms]
    ic = [_nan(table[a].get("intercept")) for a in arms]
    axs[1].scatter(sl, y, color=OI[3], label="p slope")
    axs[1].scatter(ic, y, color=OI[5], label="logit intercept")
    axs[1].axvspan(0.8, 1.2, color=OI[2], alpha=0.08)
    axs[1].axvspan(-0.2, 0.2, color=OI[2], alpha=0.08)
    axs[1].set_yticks(y, arms, fontsize=6)
    axs[1].set_title("p calibration (ideal slope 1, intercept 0)")
    axs[1].legend(fontsize=6)
    _table([{"arm": a, "cover1": c1[i], "cover95": c95[i], "slope": sl[i], "intercept": ic[i]}
            for i, a in enumerate(arms)], path)
    return _save(fig, path)


def probe_retention(table, path):
    """K4: table {arm: {rmse_4s, rmse_8s, nopulse_mu, nopulse_sigma}}; the L4.5 line is RMSE 0.2."""
    arms = list(table)
    y = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(5, 0.25 * len(arms) + 1.4))
    r4 = [_nan(table[a].get("rmse_4s")) for a in arms]
    r8 = [_nan(table[a].get("rmse_8s")) for a in arms]
    ax.barh(y - 0.2, r4, height=0.4, color=OI[0], label="4 s after the pulse")
    ax.barh(y + 0.2, r8, height=0.4, color=OI[1], label="8 s after")
    ax.axvline(0.2, color=OI[3], lw=1, ls="--", label="0.2 (L4.5)")
    ax.set_yticks(y, arms, fontsize=6)
    ax.legend(fontsize=6)
    ax.set_title("Memory probe: RMSE of the recalled pulse (report only)")
    _table([{"arm": a, **{k: _nan(table[a].get(k)) for k in ("rmse_4s", "rmse_8s", "nopulse_mu", "nopulse_sigma")}}
            for a in arms], path)
    return _save(fig, path)


def ceilings(ceil, best, path):
    """K5 offline ceiling per head vs the best screen arm's gain on the same head (nats/tick)."""
    heads = sorted(ceil)
    y = np.arange(len(heads))
    fig, ax = plt.subplots(figsize=(5, 0.2 * len(heads) + 1.4))
    ax.barh(y, [_nan(ceil[h]) for h in heads], color="#CCCCCC", label="offline ceiling (K5)")
    ax.scatter([_nan(best.get(h, {}).get("gain")) for h in heads], y, color=OI[0], s=12, label="best screen arm")
    ax.set_yticks(y, heads, fontsize=6)
    ax.axvline(0, color=OI[7], lw=0.6)
    ax.legend(fontsize=6)
    ax.set_title("Ceilings: how much of the reachable gain the screen arms take")
    _table([{"head": h, "ceiling": _nan(ceil[h]), "best_arm": best.get(h, {}).get("arm"),
             "best_gain": _nan(best.get(h, {}).get("gain"))} for h in heads], path)
    return _save(fig, path)


def seed_bars(per, path):
    """per {group: {arm: [group gain per complete round]}}: mean, +- 1 SE over rounds, each round a dot."""
    groups = list(per)
    fig, axs = plt.subplots(1, max(1, len(groups)), figsize=(3.2 * max(1, len(groups)), 2.8), squeeze=False)
    rows = []
    for ax, gname in zip(axs[0], groups):
        arms = list(per[gname])
        for j, a in enumerate(arms):
            v = np.array([_nan(x) for x in per[gname][a]])
            m = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            se = float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum())) if np.isfinite(v).sum() > 1 else np.nan
            ax.errorbar([m], [j], xerr=[[se], [se]] if np.isfinite(se) else None, fmt="o", color=OI[j % 8], ms=4)
            ax.scatter(v, [j] * len(v), color=OI[j % 8], s=6, alpha=0.6)
            rows.append({"group": gname, "arm": a, "mean": m, "se_rounds": se, "rounds": len(v),
                         **{f"round_{i}": float(x) for i, x in enumerate(v)}})
        ax.set_yticks(range(len(arms)), arms, fontsize=6)
        ax.axvline(0, color=OI[7], lw=0.6)
        ax.set_title(gname)
    fig.suptitle("Group gain per seed round (dots), mean +- 1 SE over complete rounds", fontsize=9)
    _table(rows, path)
    return _save(fig, path)


TV_COL = {"strong": OI[2], "check training": OI[1], "confirmed no": "#BBBBBB", "suspect leak": OI[3],
          "partly": OI[4], "no claim": "#FFFFFF"}


def theory_vs_outcome(rows, path):
    """rows [{arm, group, theory, outcome, reading}] (test plan 19.2) as a coloured table."""
    arms = sorted({r["arm"] for r in rows})
    groups = sorted({r["group"] for r in rows})
    fig, ax = plt.subplots(figsize=(1.9 * len(groups) + 1.5, 0.32 * len(arms) + 1.0))
    for r in rows:
        x, y = groups.index(r["group"]), arms.index(r["arm"])
        ax.add_patch(plt.Rectangle((x, y), 1, 1, fc=TV_COL.get(r["reading"], "#FFFFFF"), ec="#666666", lw=0.4))
        ax.text(x + 0.5, y + 0.5, f"{r['theory'] or '-'} / {r['outcome']}\n{r['reading']}", ha="center", va="center",
                fontsize=5.5)
    ax.set_xlim(0, len(groups))
    ax.set_ylim(len(arms), 0)
    ax.set_xticks(np.arange(len(groups)) + 0.5, groups, fontsize=7)
    ax.set_yticks(np.arange(len(arms)) + 0.5, arms, fontsize=7)
    ax.grid(False)
    ax.set_title("Theory says / outcome says (test plan 19.2)")
    _table(rows, path)
    return _save(fig, path)

"""Build the tabbed report page from quality.json + projection.json + the story text (story.json).
    python build_page.py quality.json projection.json story.json OUT.html
Charts are inline SVG drawn here (no libraries); colours come from the page tokens so both themes read."""
import html
import json
import sys

Q = json.load(open(sys.argv[1]))
PR = json.load(open(sys.argv[2]))
ST = json.load(open(sys.argv[3]))
OUT = sys.argv[4]
esc = html.escape


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f} %"


def num(x, d=2):
    if x is None:
        return "–"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.{d}f}"


def table(head, rows, cls=""):
    h = "".join(f"<th>{esc(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def bars(labels, values, title, ref=None, fmt=lambda v: f"{v:.0%}", w=640, h=220, ymax=None, note=""):
    """Vertical bars on one linear scale; ref = an optional horizontal reference value (dashed)."""
    n = len(values)
    vals = [v if v is not None else 0 for v in values]
    top = ymax or max(vals + ([ref] if ref else [])) * 1.15 or 1
    L, R, T, B = 48, 10, 26, 46
    bw = (w - L - R) / n
    y = lambda v: T + (h - T - B) * (1 - v / top)  # noqa: E731
    s = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}"><text x="{L}" y="16" class="ct">{esc(title)}</text>']
    for k in range(5):
        v = top * k / 4
        s.append(f'<line x1="{L}" x2="{w - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{y(v) + 4:.1f}" class="ax" text-anchor="end">{fmt(v)}</text>')
    for i, (lab, v) in enumerate(zip(labels, vals)):
        x = L + i * bw
        s.append(f'<rect x="{x + bw * 0.15:.1f}" y="{y(v):.1f}" width="{bw * 0.7:.1f}" height="{max(0, y(0) - y(v)):.1f}" class="bar"/>')
        s.append(f'<text x="{x + bw / 2:.1f}" y="{h - B + 14}" class="ax" text-anchor="middle">{esc(str(lab))}</text>')
    if ref is not None:
        s.append(f'<line x1="{L}" x2="{w - R}" y1="{y(ref):.1f}" y2="{y(ref):.1f}" class="ref"/>')
    if note:
        s.append(f'<text x="{L}" y="{h - 8}" class="ax">{esc(note)}</text>')
    s.append("</svg>")
    return '<div class="chart">' + "".join(s) + "</div>"


def line(xs, ys, title, xlab, fmt=lambda v: f"{v:.2f}", w=640, h=220, ref=None, refnote=""):
    ok = [(a, b) for a, b in zip(xs, ys) if b is not None]
    xs, ys = [a for a, _ in ok], [b for _, b in ok]
    L, R, T, B = 48, 10, 26, 40
    x0, x1 = min(xs), max(xs)
    top = max(ys + ([ref] if ref else [])) * 1.1
    X = lambda v: L + (w - L - R) * (v - x0) / (x1 - x0)  # noqa: E731
    Y = lambda v: T + (h - T - B) * (1 - v / top)  # noqa: E731
    s = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}"><text x="{L}" y="16" class="ct">{esc(title)}</text>']
    for k in range(5):
        v = top * k / 4
        s.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="ax" text-anchor="end">{fmt(v)}</text>')
    for k in range(6):
        v = x0 + (x1 - x0) * k / 5
        s.append(f'<text x="{X(v):.1f}" y="{h - B + 16}" class="ax" text-anchor="middle">{v:.1f}</text>')
    s.append(f'<text x="{w - R}" y="{h - 6}" class="ax" text-anchor="end">{esc(xlab)}</text>')
    pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
    s.append(f'<polyline points="{pts}" class="ln"/>')
    if ref is not None:
        s.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(ref):.1f}" y2="{Y(ref):.1f}" class="ref"/>'
                 f'<text x="{w - R}" y="{Y(ref) - 5:.1f}" class="ax" text-anchor="end">{esc(refnote)}</text>')
    s.append("</svg>")
    return '<div class="chart">' + "".join(s) + "</div>"


def heat(names, M, title, vmax, w=660):
    n = len(names)
    L, T = 110, 110
    c = (w - L - 10) / n
    h = T + c * n + 10
    s = [f'<svg viewBox="0 0 {w} {h:.0f}" role="img" aria-label="{esc(title)}"><text x="0" y="16" class="ct">{esc(title)}</text>']
    for i, a in enumerate(names):
        s.append(f'<text x="{L - 4}" y="{T + c * i + c * 0.7:.1f}" class="ax" text-anchor="end">{esc(a)}</text>')
        s.append(f'<text transform="translate({L + c * i + c * 0.65:.1f},{T - 4}) rotate(-60)" class="ax">{esc(a)}</text>')
        for j in range(n):
            v = M[i][j]
            if i == j:
                cls, op, t = "cell-d", 1, ""
            elif v is None or v < 0:
                cls, op, t = "cell-na", 1, ""
            else:
                cls, op, t = "cell", max(0.04, min(1, v / vmax)), str(v)
            s.append(f'<rect x="{L + c * j:.1f}" y="{T + c * i:.1f}" width="{c - 1:.1f}" height="{c - 1:.1f}" class="{cls}" fill-opacity="{op:.2f}"/>')
            if t:
                s.append(f'<text x="{L + c * j + c / 2:.1f}" y="{T + c * i + c * 0.66:.1f}" class="cv" text-anchor="middle">{t}</text>')
    s.append("</svg>")
    return '<div class="chart wide">' + "".join(s) + "</div>"


CSS = """
:root{--bg:#f7f6f2;--card:#ffffff;--fg:#1e2124;--muted:#5d6268;--line:#dcd9d1;--accent:#1f5f8b;--ok:#2d6a3e;--warn:#9a5b00;--bad:#a3302a;--hl:#fff3c4;--hlfg:#3a2f00;--code:#f0eee8}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#15181b;--card:#1d2125;--fg:#e6e4df;--muted:#a3a7ac;--line:#33383d;--accent:#7fb6dd;--ok:#7cc48f;--warn:#e0a84a;--bad:#ee8a82;--hl:#3a3218;--hlfg:#f3e2a6;--code:#24292e;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#15181b;--card:#1d2125;--fg:#e6e4df;--muted:#a3a7ac;--line:#33383d;--accent:#7fb6dd;--ok:#7cc48f;--warn:#e0a84a;--bad:#ee8a82;--hl:#3a3218;--hlfg:#f3e2a6;--code:#24292e;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:16px/1.6 "IBM Plex Sans",system-ui,sans-serif;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:28px 64px}
main{max-width:820px;margin:0 auto;display:flex;flex-direction:column;gap:22px}
h1,h2,h3{font-family:"Source Serif 4",Georgia,serif;text-wrap:balance;margin:0;line-height:1.25}
h1{font-size:1.9rem}h2{font-size:1.35rem}h3{font-size:1.05rem}
p,ul,ol{margin:0}section{display:flex;flex-direction:column;gap:14px;min-width:0}
ul,ol{padding-left:1.3em;display:flex;flex-direction:column;gap:4px}
.lede{color:var(--muted)}
code,.mono{font-family:"IBM Plex Mono",monospace;font-size:.86em}
code{background:var(--code);border-radius:4px;padding:0 4px}
pre{font:13px/1.5 "IBM Plex Mono",monospace;background:var(--code);border:1px solid var(--line);border-radius:8px;padding:12px 14px;overflow-x:auto;margin:0;white-space:pre-wrap}
.remember{background:var(--hl);color:var(--hlfg);border-radius:8px;padding:14px 18px;display:flex;flex-direction:column;gap:8px}
.remember h3{font:600 .8rem "IBM Plex Sans",sans-serif;letter-spacing:.08em;text-transform:uppercase}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.tw{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 9px;border-bottom:1px solid var(--line);vertical-align:top;white-space:nowrap}
td:first-child{white-space:normal;min-width:9em}
th{font-weight:600;background:var(--code);position:sticky;top:0}
tbody tr:last-child td{border-bottom:0}
.tabs{display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid var(--line);padding-bottom:8px}
.tabs button{font:500 .9rem "IBM Plex Sans",sans-serif;color:var(--muted);background:transparent;border:1px solid var(--line);border-radius:6px;padding:5px 11px;cursor:pointer}
.tabs button[aria-selected="true"]{color:var(--bg);background:var(--accent);border-color:var(--accent)}
.tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.chart{overflow-x:auto}.chart svg{width:100%;min-width:480px;height:auto;display:block}
.chart.wide svg{min-width:620px}
svg text{fill:var(--fg)}.ct{font:600 13px "IBM Plex Sans",sans-serif}.ax{font:11px "IBM Plex Mono",monospace;fill:var(--muted)}
.cv{font:9px "IBM Plex Mono",monospace}
.grid{stroke:var(--line);stroke-width:1}.bar{fill:var(--accent)}.ref{stroke:var(--bad);stroke-dasharray:5 4;stroke-width:1.5}
.ln{fill:none;stroke:var(--accent);stroke-width:2}
.cell{fill:var(--accent)}.cell-d{fill:var(--line)}.cell-na{fill:var(--code)}
.eq{font-family:"IBM Plex Mono",monospace;font-size:.88rem;background:var(--code);border-radius:6px;padding:8px 12px;overflow-x:auto;white-space:pre}
.src{font-size:.82rem;color:var(--muted)}
"""

JS = """
const tabs=[...document.querySelectorAll('.tabs button')],pages=[...document.querySelectorAll('.page')];
function show(id){tabs.forEach(b=>b.setAttribute('aria-selected',b.dataset.t===id));pages.forEach(p=>p.hidden=p.id!==id);}
tabs.forEach(b=>b.addEventListener('click',()=>{show(b.dataset.t);try{localStorage.setItem('tab',b.dataset.t)}catch(e){}}));
let start=location.hash.slice(1);if(!pages.some(p=>p.id===start)){try{start=localStorage.getItem('tab')}catch(e){}}
show(pages.some(p=>p.id===start)?start:pages[0].id);
"""


def page(pid, label, body):
    return pid, label, f'<section class="page" id="{pid}">{body}</section>'


def story(key):
    return ST.get(key, "")


def build():
    E = Q["n_episodes"]
    parts = []
    # ---------------------------------------------------------------- summary
    parts.append(page("summary", "Summary", story("summary")))
    # ---------------------------------------------------------------- Q1 coverage
    cov = Q["coverage"]
    rows = []
    for n, c in cov.items():
        if n == "driver":
            continue
        flag = ""
        if c.get("ks") is not None and c["ks"] > c["ks_crit"]:
            flag = '<span class="warn">KS fails</span>'
        if c.get("empty_bins"):
            flag += ' <span class="bad">empty bins</span>'
        eff = c.get("share_off_effective")
        rows.append([f'<span class="mono">{esc(n)}</span>', esc(c["law"]), f'{num(c["lo"], 3)} – {num(c["hi"], 3)}',
                     num(c["nominal"], 3), pct(c["share_off_nominal"]), pct(eff) if eff != c["share_off_nominal"] else "same",
                     pct(c.get("expected_off")), f'{c["n_off"]:,}',
                     num(c.get("ks"), 3), num(c.get("entropy_ratio"), 3), str(c.get("min_bin", "–")), flag])
    kh = Q["k_hard"]
    body = story("q1") + bars(list(range(17)), kh["counts"], f"Worlds per k_hard (n = {E:,}); dashed = uniform {E / 17:.0f}",
                              ref=E / 17, fmt=lambda v: f"{v:.0f}")
    body += "<h3>Every world parameter</h3>" + story("q1_table") + table(
        ["parameter", "law", "range", "nominal", "off nominal", "effective", "expected", "episodes off", "KS (u)", "H / Hmax", "min of 20 bins", ""], rows)
    act = Q["active"]
    body += "<h3>Child effects and parent/child pairs</h3>" + story("q1_active") + table(
        ["effect (rule)", "share of worlds", "episodes", "fell", "median usable s"],
        [[esc(k), pct(v["share"], 2), f'{v["n"]:,}', pct(v["fell"]), num(v["usable_med"], 1)] for k, v in act.items()])
    sa = Q["active_seen"]
    body += f'<p class="src">Seen before the cut: a push in {sa["push_before_cut"]["n"]:,} episodes ({pct(sa["push_before_cut"]["share"], 2)}), a deck drop in {sa["drop_before_cut"]["n"]:,} ({pct(sa["drop_before_cut"]["share"], 2)}), a changed tick in {sa["tick_changed"]["n"]:,} ({pct(sa["tick_changed"]["share"], 2)}).</p>'
    rj = Q["rejection"]
    body += "<h3>Rejected worlds</h3>" + story("q1_reject") + table(["drawn", "kept", "rejected", "by check", "smallest kept margin mu_low − tan(slope)"],
                                                                    [[f'{rj["drawn"]:,}', f'{rj["kept"]:,}', pct(rj["rate"], 2), esc(json.dumps(rj["failed_by_check"])), num(rj["kept_min_margin"], 3)]])
    parts.append(page("coverage", "1 Coverage", body))
    # ---------------------------------------------------------------- Q2 entropy, pairs, commands, gait, labels
    pa = Q["pairs"]
    body = story("q2") + heat(pa["names"], pa["both_off"], "Episodes with BOTH settings off nominal (delays always drawn)", vmax=max(
        max(r[i] for i in range(len(r)) if i != j) for j, r in enumerate(pa["both_off"])) or 1)
    body += heat(pa["names"], pa["cells_ge3_of25"], "Of 25 joint cells (5 x 5 in u-space, both off nominal): cells with >= 3 episodes", vmax=25)
    body += "<h3>Commands (mode B)</h3>" + story("q2_cmd")
    crow = []
    for dv, axes in Q["commands"]["per_driver"].items():
        nm = Q["drivers"][int(dv)]
        crow.append([esc(nm)] + [f'{num(a["lo"], 1)} … {num(a["hi"], 1)} · H {num(a["entropy_ratio"], 2)} · 0-bin {pct(a["share_zero_bin"], 0)}' for a in axes])
    body += table(["driver", "vx range · entropy · zero share", "vy", "wz"], crow)
    g = Q["gait"]
    body += "<h3>Gait diversity</h3>" + story("q2_gait")
    gi = {n: i for i, n in enumerate(g["names"])}
    gr = []
    for k, d in g["per_driver"].items():
        m = d["mean"]
        gr.append([esc(Q["drivers"][int(k)]), f'{d["n"]:,}', num(m[gi["thigh_freq_hz"]], 2), num(m[gi["vx_mean"]], 2),
                   num(sum(m[gi[f"duty_{w}"]] for w in ("FL", "FR", "RL", "RR")) / 4, 2),
                   num(sum(m[gi[f"wheel_speed_{w}"]] for w in ("FL", "FR", "RL", "RR")) / 4, 1),
                   num(sum(m[i] for i in range(12)) / 12, 3)])
    body += table(["driver", "episodes", "thigh freq Hz", "mean vx m/s", "wheel contact share", "mean |wheel speed| (frame units)", "mean leg-angle sd rad"], gr)
    body += "<h3>Labels (truths) per guess</h3>" + story("q2_labels")
    lr = []
    for n, d in Q["labels"].items():
        if d.get("n") is None:
            lr.append([f'<span class="mono">{esc(n)}</span>', d["kind"], pct(d["nan_share"]), "–", "–", "–", "–", "–", "–"])
            continue
        if d["kind"] == "gauss":
            extra = f'use>5 {pct(d.get("share_gt5"), 2)}, 2–5 {pct(d.get("share_2_5"), 2)}' if n.startswith("use_") else ""
            tau = d.get("tau_steps")
            lr.append([f'<span class="mono">{esc(n)}</span>', "amount", pct(d["nan_share"], 2) + (f' → {pct(d["nan_share_after_rule"], 2)}' if "nan_share_after_rule" in d else ""),
                       f'{num(d["q"][1], 3)} / {num(d["q"][5], 3)} / {num(d["q"][9], 3)}', num(d.get("kurtosis"), 1), pct(d.get("share_beyond_6mad"), 2),
                       num(d.get("icc"), 2), "const" if tau is None else (">5 s" if tau >= 999 else f"{tau / 50:.2f} s"), extra])
        else:
            lr.append([f'<span class="mono">{esc(n)}</span>', "yes/no" if d["kind"] == "bern" else "aux", pct(d["nan_share"], 2),
                       f'pos {pct(d.get("pos_rate"), 2)}', f'{d.get("episodes_with_pos", "–"):,}' if d.get("episodes_with_pos") is not None else "–", "–", "–", "–", ""])
    body += table(["truth", "kind", "NaN", "q0.1 / median / q99.9 (or positive rate)", "excess kurtosis (or episodes with a yes)", "beyond 6 MAD", "ICC", "tau", "use_* rule"], lr)
    lrng = Q["label_range"]
    body += "<h3>Label range coverage (episodes per tenth of the intended range)</h3>" + story("q2_range") + table(
        ["guess", "range"] + [f"{i + 1}" for i in range(10)],
        [[f'<span class="mono">{esc(n)}</span>', f'{num(d["range"][0], 3)} – {num(d["range"][1], 3)}'] + [f"{v:,}" for v in d["episodes_per_decile"]] for n, d in lrng.items()])
    parts.append(page("entropy", "2 Diversity", body))
    # ---------------------------------------------------------------- Q3 behaviour
    F = Q["falls"]
    body = story("q3")
    dr = F["by_driver"]
    body += bars(list(range(len(dr))), [d["fell"] for d in dr.values()], "Fall share by driver (index = row below)")
    body += table(["#", "driver", "episodes", "fell (95 % CI)", "median fall time s", "median usable s", "leg hit before cut"],
                  [[str(i), esc(k), f'{d["n"]:,}', f'{pct(d["fell"])} ({pct(d["ci"][0], 0)}–{pct(d["ci"][1], 0)})', num(d["t_fall_med"], 1),
                    num(d["usable_med"], 1), pct(d["leg_hit_pre"], 1)] for i, (k, d) in enumerate(dr.items())])
    bk = F["by_k"]
    body += bars(list(bk.keys()), [bk[k]["fell"] for k in bk], "Fall share by k_hard (number of hard settings)")
    dl = F["by_delay"]
    body += "<h3>Delays (always drawn)</h3>" + table(["delay", "quintile edges", "fell per quintile", "episodes"],
                                                     [[esc(n), " / ".join(num(v, 1) for v in d["edges"]), " / ".join(pct(v, 0) for v in d["fell"]), " / ".join(str(v) for v in d["n"])]
                                                      for n, d in dl.items() if "edges" in d]
                                                     + [["obs_delay_ms (whole frames)", ", ".join(dl["obs_delay_ms"].keys()), " / ".join(pct(v["fell"], 0) for v in dl["obs_delay_ms"].values()),
                                                         " / ".join(str(v["n"]) for v in dl["obs_delay_ms"].values())]])
    lg = F["logit"]
    order = sorted(range(1, len(lg["names"])), key=lambda i: -abs(lg["beta"][i] / lg["se"][i]))[:18]
    body += "<h3>Which settings go with falls (logistic regression, all at once)</h3>" + story("q3_logit") + table(
        ["term", "log-odds", "SE", "z", "odds ×"], [[esc(lg["names"][i]), num(lg["beta"][i], 2), num(lg["se"][i], 2), num(lg["beta"][i] / lg["se"][i], 1),
                                                     num(2.718281828 ** lg["beta"][i], 2)] for i in order])
    fp = F["by_param"]
    top = sorted([(n, d) for n, d in fp.items() if d["fell_off"] is not None and d["n_off"] >= 200],
                 key=lambda nd: -abs(nd[1]["fell_off"] - nd[1]["fell_nom"]))[:14]
    body += "<h3>Fall share with one setting off nominal vs at nominal</h3>" + table(
        ["setting", "episodes off", "fell off (95 % CI)", "fell at nominal", "by quintile of the drawn value"],
        [[f'<span class="mono">{esc(n)}</span>', f'{d["n_off"]:,}', f'{pct(d["fell_off"])} ({pct(d["ci_off"][0], 0)}–{pct(d["ci_off"][1], 0)})', pct(d["fell_nom"]),
          " / ".join(pct(v, 0) for v in d.get("fell_quintile", []))] for n, d in top])
    U = Q["usable"]
    body += "<h3>Usable seconds</h3>" + story("q3_usable") + bars([f"{i * 0.5:.0f}" if i % 2 == 0 else "" for i in range(25)], U["hist"],
                                                                 "Episodes by usable seconds (0.5 s bins; last bar = full 12 s)", fmt=lambda v: f"{v:.0f}")
    body += bars([f"{i * 0.5:.0f}" if i % 2 == 0 else "" for i in range(24)], F["t_fall_hist"], "Falls by time of the cut (0.5 s bins)", fmt=lambda v: f"{v:.0f}")
    ev = Q["evidence"]
    body += "<h3>Seconds of evidence per slow constant</h3>" + story("q3_evidence") + table(
        ["constant (episodes where it varies)", "episodes", "share", "fell", "median usable s", "10 % have < s", "< 2 s", "< 4 s", "hours", "event s (median)", "no event"],
        [[esc(k), f'{d["n"]:,}', pct(d["share"]), pct(d["fell"]), num(d["usable_med"], 1), num(d["usable_q10"], 1), pct(d["share_lt2"]), pct(d["share_lt4"]),
          num(d["hours"], 1), num(d.get("event_s_med"), 2), pct(d.get("share_no_event"))] for k, d in ev.items()])
    parts.append(page("behaviour", "3 Behaviour", body))
    # ---------------------------------------------------------------- Q4 falls as data
    P = Q["precursor"]
    lead = [-(100 - i) / 50 for i in range(100)]
    body = story("q4")
    body += line(lead, P["tilt_med_by_lead"], f"Median tilt seen by the robot before the cut (n = {P['n_fallen']:,} falls)", "seconds before the cut",
                 ref=P["nonfall_tilt_q"][2], refnote="99th percentile, episodes that never fall")
    body += table(["horizon H", "rows with fall within H", "share of rows", "AUC tilt", "AUC gyro", "AUC tilt+gyro", "AUC tilt vs rows of later fallers"],
                  [[f"{h} s", f'{d["pos_rows"]:,}', pct(d["pos_share"], 2), num(d["auc_tilt"], 3), num(d["auc_gyro"], 3), num(d["auc_sum"], 3), num(d["auc_tilt_vs_later_fallers"], 3)]
                   for h, d in P["by_horizon"].items()])
    body += story("q4_options")
    parts.append(page("falls", "4 Falls as data", body))
    # ---------------------------------------------------------------- Q5 good enough
    pg = PR["per_guess"]
    body = story("q5") + table(["guess", "metric", "old 25 / 50 / 100 %", "projected at new size", "at 2×", "limit", "flag"],
                               [[f'<span class="mono">{esc(g)}</span>', d["metric"], " / ".join(num(v, 2) for v in d["old"]), num(d["at_new"], 2), num(d["at_2x"], 2),
                                 num(d["m_inf"], 2), ("flat " if d["flat"] else "") + ("weak" if d["weak"] else "")] for g, d in pg.items()])
    body += story("q5_verdict")
    parts.append(page("enough", "5 Good enough?", body))
    parts.append(page("method", "Method", story("method")))
    tabs = "".join(f'<button type="button" data-t="{pid}" aria-selected="false">{esc(lab)}</button>' for pid, lab, _ in parts)
    doc = (f'<title>S2 Data Quality 32k</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
           '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;600&display=swap">\n'
           f"<style>{CSS}</style>\n<main><header><h1>Stage 2 data: is it good enough?</h1><p class=\"lede\">{story('lede')}</p></header>"
           f'<nav class="tabs" role="tablist">{tabs}</nav>' + "".join(b for _, _, b in parts) + f"</main><script>{JS}</script>")
    open(OUT, "w").write(doc)
    print("wrote", OUT, len(doc))


build()

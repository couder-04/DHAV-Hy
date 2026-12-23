"""Leaderboard rendering + the promotion gate (pure functions over results.json dicts).

Suite v1.2 results carry ``selection`` with a lexicographic ``rank_key`` (spec
section 5 order: gate, robust speed, max reliable speed, degradation, dash 100 m,
hardware load, nominal top speed, CoT). v1.2 entries are ranked by that key and
promoted when they rank above the baseline; v1.0/v1.1 entries keep the 0-100
score order. Suites are never mixed. Neither order is weighted by the judging
weights (25/60/5/10), and the leaderboard is not dash-weighted.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

RANK_FIELDS = ("gate", "robust_speed", "max_reliable_speed", "degradation", "dash_100m",
               "hardware_load", "nominal_top_speed", "cot")
DOMAINS = ("speed", "tracking", "controllability", "stability", "efficiency", "self_collision", "robustness")


def load_entries(bench: Path) -> list[dict]:
    """All runs in a benchmarks clone: runs/<experiment>/<run_id>/{results.json, meta.json}."""
    out = []
    for r in sorted((Path(bench) / "runs").glob("*/*/results.json")):
        meta_p = r.parent / "meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        res = json.loads(r.read_text(encoding="utf-8"))
        out.append({"experiment": r.parent.parent.name, "run_id": r.parent.name, "results": res, "meta": meta})
    return out


def score(e: dict) -> float:
    return float(e["results"]["aggregate"]["score"])


def falls(e: dict) -> int:
    return int(e["results"]["aggregate"].get("falls") or 0)


def full_suite(e: dict) -> bool:
    return bool(e["results"]["aggregate"].get("complete_suite", True))


def suite_of(e: dict) -> str | None:
    return e["results"].get("suite_version")


def board_of(res: dict) -> str | None:
    """The leaderboard a result belongs to. Suite v1.2.2 is farm_base's first release."""
    farm = res.get("farm")
    if isinstance(farm, dict):
        return f"{farm['name']}@{farm['release']}"
    sv = res.get("suite_version")
    return "farm_base@1" if sv == "v1.2.2" else sv


def scoring_of(res: dict) -> str | None:
    farm = res.get("farm")
    if isinstance(farm, dict):
        return farm.get("scoring")
    return "scoring_v1.md" if res.get("suite_version") == "v1.2.2" else None


def _farm(e: dict) -> dict | None:
    farm = e["results"].get("farm")
    return farm if isinstance(farm, dict) else None


def selection(res: dict) -> dict | None:
    sel = res.get("selection")
    return sel if isinstance(sel, dict) and sel.get("rank_key") is not None else None


def rank_key(res: dict) -> list | None:
    """The stored v1.2 key (larger is better); None for v1.0/v1.1 results."""
    sel = selection(res)
    return [float(x) for x in sel["rank_key"]] if sel else None


def compare(a: dict, b: dict) -> int:
    """1 if results ``a`` rank above ``b`` (v1.2 key), -1 below, 0 tie."""
    ka, kb = rank_key(a), rank_key(b)
    if ka is None or kb is None:
        raise ValueError("compare needs two suite v1.2 results")
    return (ka > kb) - (ka < kb)


def deciding_criterion(a: dict, b: dict) -> str | None:
    for name, x, y in zip(RANK_FIELDS, rank_key(a) or [], rank_key(b) or []):
        if x != y:
            return name
    return None


def dash_time(res: dict, scenario: str = "dash_100m") -> float | None:
    """Time to the 100 m mark (s); v1.2: ``selection.dash.time_100m_s`` (mean over seeds),
    v1.1: the ``dash_100m`` scenario. None if not run or not crossed."""
    sel = selection(res)
    if sel is not None:
        return (sel.get("dash") or {}).get("time_100m_s")
    d = ((res.get("scenarios") or {}).get(scenario) or {}).get("dash") or {}
    return d.get("time_to_distance_s") if d.get("crossed") else None


def ranked(entries: list[dict], suite_version: str | None = None) -> list[dict]:
    es = [e for e in entries if full_suite(e)
          and (suite_version is None or e["results"].get("suite_version") == suite_version)]

    def key(e):
        k = rank_key(e["results"])
        return (0, [-x for x in k], 0, e["run_id"]) if k is not None else (1, [-score(e)], falls(e), e["run_id"])

    def farm_key(e):
        f = _farm(e)
        value = f.get("score")
        if value is None:
            return (board_of(e["results"]), 1, 0.0, e["run_id"])    # no score: last
        return (board_of(e["results"]), 0, value if f.get("lower_is_better") else -value, e["run_id"])
    return sorted((e for e in es if not _farm(e)), key=key) + sorted((e for e in es if _farm(e)), key=farm_key)


def flat_row(res: dict) -> dict:
    """One CSV row (same columns as ``envsuite.selection.flat_row``)."""
    sel = res.get("selection") or {}
    agg = res.get("aggregate") or {}
    farm = res.get("farm") if isinstance(res.get("farm"), dict) else None
    row = {"farm": board_of(res), "scoring": scoring_of(res), "suite": res.get("suite_version"),
           "gate": (sel.get("gate") or {}).get("pass"),
           "robust_speed_mps": sel.get("robust_speed_mps"), "mrs_mps": sel.get("max_reliable_speed_mps"),
           "degradation": sel.get("degradation"), "dash_100m_s": (sel.get("dash") or {}).get("time_100m_s"),
           "dash_payload_100m_s": (sel.get("dash_payload") or {}).get("time_100m_s"),
           "hardware_load": sel.get("hardware_load_index"), "nominal_top_speed_mps": sel.get("nominal_top_speed_mps"),
           "cot": sel.get("nominal_cot"), "score": farm.get("score") if farm else agg.get("score"),
           "cmd_rmse_vy": ((res.get("scenarios") or {}).get("cmd_sweep_flat") or {}).get("rmse_vy"),
           "simple_sum": sel.get("simple_sum", agg.get("simple_sum"))}
    dom = sel.get("domains") or agg.get("domains") or {}
    for k in DOMAINS:
        row[f"d_{k}"] = (dom.get("scores") or {}).get(k)
    for k, v in (dom.get("raw") or {}).items():
        row[f"raw_{k}"] = v
    for k, m in sorted((res.get("scenarios") or {}).items()):
        if not (m or {}).get("unscored"):
            row[f"s_{k}"] = m.get("score")
    row.update(unscored_columns(res))
    return row


UNSCORED_STRESS_FIELDS = ("pass", "falls", "runs", "max_value_passed", "progress", "rmse_vx", "cot")


def unscored_columns(res: dict) -> dict:
    """Reported-only columns: envsuite v1.2.1 unscored stress scenarios (``<scenario>_<field>``)
    and the organiser's starter-kit sweep (``org_*``, from ``xfarm orgcheck``). None of these
    enter the score, ``rank_key``, the gate or promote."""
    from .orgcheck import FIELDS
    row: dict = {}
    for env, u in sorted(((res.get("selection") or {}).get("unscored_stress") or {}).items()):
        for k in UNSCORED_STRESS_FIELDS:
            row[f"{env}_{k}"] = u.get(k)
    org = res.get("orgcheck")
    if isinstance(org, dict):
        for k in FIELDS:
            row[k] = org.get(k)
    return row


def leaderboard_rows(entries: list[dict], suite_version: str | None = None) -> list[dict]:
    rows, last, rank, prev = [], None, 0, None
    for e in ranked(_not_speed(entries), suite_version):
        sv = board_of(e["results"])
        if sv != last:
            last, rank, prev = sv, 0, None
        rank += 1
        dec = deciding_criterion(prev["results"], e["results"]) if (prev and rank_key(e["results"]) and rank_key(prev["results"])) else None
        rows.append({"rank": rank, "experiment": e["experiment"], "run_id": e["run_id"],
                     **flat_row(e["results"]), "decided_by_vs_above": dec,
                     "envsuite": e["results"].get("envsuite_version"),
                     "published": str((e.get("meta") or {}).get("published", ""))[:10]})
        prev = e
    return rows


def leaderboard_csv(entries: list[dict], suite_version: str | None = None) -> str:
    rows = leaderboard_rows(entries, suite_version)
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    return buf.getvalue()


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _not_speed(entries: list[dict]) -> list[dict]:
    """farm_speed has its own board (LEADERBOARD_SPEED.md): see speedboard.py."""
    return [e for e in entries if _farm(e) is None or _farm(e).get("name") != "farm_speed"]


def render_leaderboard(entries: list[dict], suite_version: str | None = None) -> str:
    all_rows = ranked(_not_speed(entries), suite_version)
    farm_rows = [e for e in all_rows if _farm(e)]
    rows = [e for e in all_rows if not _farm(e)]
    lines = ["# Leaderboard", "",
             "Generated by `xfarm publish` from `runs/*/*/results.json`. Do not edit by hand.",
             "Score: 0-100 from the frozen eval suite (higher is better). Full-suite runs only.",
             "Each suite version is ranked separately: scores from different suites are not comparable.",
             "Speed (farm_speed) has its own board: `LEADERBOARD_SPEED.md`.", ""]
    by_suite: dict[str, list[dict]] = {}
    for e in rows:
        by_suite.setdefault(e["results"].get("suite_version", "?"), []).append(e)
    if not all_rows:
        lines.append("_No full-suite runs yet._")
    for board in sorted({board_of(e["results"]) for e in farm_rows}):
        es = [e for e in farm_rows if board_of(e["results"]) == board]
        lines += [f"## {board}", "", f"Scoring: `{scoring_of(es[0]['results'])}`"
                  + (". Lower is better." if _farm(es[0]).get("lower_is_better") else ". Higher is better."), "",
                  "| # | Experiment | Run | Score | Note |", "|---|---|---|---|---|"]
        for i, e in enumerate(es, 1):
            f = _farm(e)
            lines.append(f"| {i} | {e['experiment']} | {e['run_id']} | {_fmt(f.get('score'))} | {f.get('note') or ''} |")
        lines.append("")
    for sv, es in sorted(by_suite.items(), reverse=True):
        board = board_of(es[0]["results"])
        if board != sv:
            lines += [f"`{sv}` is `{board}`, scored by `{scoring_of(es[0]['results'])}`.", ""]
        if all(rank_key(e["results"]) is not None for e in es):
            lines += _v12_section(sv, es)
            continue
        dash = any("dash_100m" in (e["results"].get("scenarios") or {}) for e in es)
        lines += [f"## Suite {sv}", "",
                  "| # | Experiment | Run | Score | Falls | " + ("Dash 100 m | " if dash else "")
                  + "RMSE vx | CoT | Compute | envsuite | Date | Videos |",
                  "|---|---|---|---|---|" + ("---|" if dash else "") + "---|---|---|---|---|---|"]
        for i, e in enumerate(es, 1):
            a, m = e["results"]["aggregate"], e["meta"]
            link = (m.get("artifacts") or {}).get("folder")
            vids = f"[drive]({link})" if link else "-"
            dt = dash_time(e["results"])
            dcol = (f"{dt:.2f} s | " if dt is not None else "- | ") if dash else ""
            lines.append(f"| {i} | {e['experiment']} | `{e['run_id']}` | {_fmt(a.get('score'))} | {a.get('falls')} | "
                         f"{dcol}{_fmt(a.get('mean_rmse_vx'))} | {_fmt(a.get('mean_cot'))} | {m.get('compute', '-')} | "
                         f"{e['results'].get('envsuite_version', '-')} | {str(m.get('published', '-'))[:10]} | {vids} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _v12_section(sv: str, es: list[dict]) -> list[str]:
    def f(v, nd=3):
        return _fmt(float(v), nd) if isinstance(v, (int, float)) and not isinstance(v, bool) else _fmt(v)
    out = [f"## Suite {sv}", "",
           ("Ranked lexicographically in spec section 5 order (gate, robust speed, max reliable speed, "
            "degradation, dash 100 m, hardware load, top speed, CoT), each quantised by its tolerance. "
            "Not weighted by the judging weights (25/60/5/10) and not dash-weighted. "
            "`Simple sum` is the unweighted sum of the 7 domain subscores (0-7), shown for reference only."), "",
           ("| # | Experiment | Run | Gate | Robust speed m/s | MRS m/s | Degradation | Dash 100 m s | HW load | "
            "Top speed m/s | CoT | Simple sum | Decided by | envsuite | Date | Videos |"),
           "|" + "---|" * 16]
    prev = None
    for i, e in enumerate(es, 1):
        r, m = flat_row(e["results"]), e["meta"]
        link = (m.get("artifacts") or {}).get("folder")
        dec = deciding_criterion(prev["results"], e["results"]) if prev else None
        out.append(f"| {i} | {e['experiment']} | `{e['run_id']}` | {'pass' if r['gate'] else 'FAIL'} | "
                   f"{f(r['robust_speed_mps'])} | {f(r['mrs_mps'], 2)} | {f(r['degradation'])} | "
                   f"{f(r['dash_100m_s'], 2)} | {f(r['hardware_load'])} | {f(r['nominal_top_speed_mps'], 2)} | "
                   f"{f(r['cot'])} | {f(r['simple_sum'])} | {dec or '-'} | "
                   f"{e['results'].get('envsuite_version', '-')} | {str(m.get('published', '-'))[:10]} | "
                   f"{f'[drive]({link})' if link else '-'} |")
        prev = e
    out += ["", "Domain subscores (0-1):", "",
            "| # | Run | " + " | ".join(DOMAINS) + " |", "|" + "---|" * (len(DOMAINS) + 2)]
    for i, e in enumerate(es, 1):
        r = flat_row(e["results"])
        out.append(f"| {i} | `{e['run_id']}` | " + " | ".join(f(r[f'd_{k}']) for k in DOMAINS) + " |")
    scen = sorted({k for e in es for k in (e["results"].get("scenarios") or {})})
    if scen:
        out += ["", "Per-scenario scores:", "", "| # | Run | " + " | ".join(scen) + " |",
                "|" + "---|" * (len(scen) + 2)]
        for i, e in enumerate(es, 1):
            sc = e["results"].get("scenarios") or {}
            out.append(f"| {i} | `{e['run_id']}` | " + " | ".join(f((sc.get(k) or {}).get("score")) for k in scen) + " |")
    out += _unscored_section(es)
    out += ["", "Raw metrics, every column: `LEADERBOARD.csv`.", ""]
    return out


def _unscored_section(es: list[dict]) -> list[str]:
    """Reported-only tables (never ranked): unscored stress scenarios + organiser sweep."""
    def f(v, nd=3):
        return _fmt(float(v), nd) if isinstance(v, (int, float)) and not isinstance(v, bool) else _fmt(v)
    out: list[str] = []
    envs = sorted({k for e in es for k in ((e["results"].get("selection") or {}).get("unscored_stress") or {})})
    if envs:
        out += ["", "Unscored stress scenarios (reported only, not in the rank or the gate): "
                "pass / falls / largest value passed / progress:", "",
                "| # | Run | " + " | ".join(envs) + " |", "|" + "---|" * (len(envs) + 2)]
        for i, e in enumerate(es, 1):
            us = (e["results"].get("selection") or {}).get("unscored_stress") or {}
            cells = []
            for env in envs:
                u = us.get(env)
                cells.append("-" if not u else
                             f"{'pass' if u.get('pass') else 'FAIL'} / {u.get('falls')} / "
                             f"{f(u.get('max_value_passed'), 2)} / {f(u.get('progress'), 2)}")
            out.append(f"| {i} | `{e['run_id']}` | " + " | ".join(cells) + " |")
    if any(isinstance(e["results"].get("orgcheck"), dict) for e in es):
        out += ["", "Organiser starter-kit sweep (`xfarm orgcheck`, reported only, not in the rank or the gate):", "",
                "| # | Run | Status | vx max cmd | vx max achieved | vx err RMS | vy err RMS | yaw err RMS | "
                "Track lin exp | CoT | Alive | Falls / runs | Terrain falls / runs |",
                "|" + "---|" * 13]
        for i, e in enumerate(es, 1):
            o = e["results"].get("orgcheck") or {}
            ter = (f"{o.get('org_terrain_falls')} / {o.get('org_terrain_runs')}"
                   if o.get("org_terrain_runs") is not None else "-")
            out.append(f"| {i} | `{e['run_id']}` | {o.get('org_status', '-')} | {f(o.get('org_vx_max_cmd'), 2)} | "
                       f"{f(o.get('org_vx_max_achieved'), 2)} | {f(o.get('org_vx_err_rms'))} | "
                       f"{f(o.get('org_vy_err_rms'))} | {f(o.get('org_yaw_err_rms'))} | "
                       f"{f(o.get('org_track_lin_exp'))} | {f(o.get('org_cot'))} | {f(o.get('org_alive_frac'))} | "
                       f"{o.get('org_falls', '-') if o else '-'} / {o.get('org_runs', '-') if o else '-'} | {ter} |")
    return out


def baseline_entry(entries: list[dict], exclude_experiment: str | None = None,
                   suite_version: str | None = None) -> dict | None:
    rows = [e for e in ranked(entries, suite_version) if e["experiment"] != exclude_experiment]
    return rows[0] if rows else None


def gate(candidate: dict, baseline: dict | None, margin_abs: float = 0.0, margin_rel: float = 0.02,
         allow_extra_falls: int = 0, require_suite_gate: bool = True) -> tuple[bool, str]:
    """``candidate``/``baseline`` are results.json dicts. Pass iff score beats baseline by the
    margin and there are no extra falls. No baseline -> pass (first entry).
    Suite v1.2 candidates use ``gate_v12`` (rank order; the margins do not apply)."""
    if selection(candidate) is not None:
        return gate_v12(candidate, baseline, require_suite_gate)
    ca = candidate["aggregate"]
    if baseline is None:
        return True, f"no baseline yet; score {ca['score']:.3f} becomes the first entry"
    if candidate.get("suite_version") != baseline.get("suite_version"):
        return False, f"suite mismatch: {candidate.get('suite_version')} vs {baseline.get('suite_version')}"
    ba = baseline["aggregate"]
    need = float(ba["score"]) + max(float(margin_abs), float(margin_rel) * abs(float(ba["score"])))
    cf, bf = int(ca.get("falls") or 0), int(ba.get("falls") or 0)
    if float(ca["score"]) < need:
        return False, f"score {ca['score']:.3f} < required {need:.3f} (baseline {ba['score']:.3f})"
    if cf > bf + int(allow_extra_falls):
        return False, f"falls {cf} > baseline {bf} + {allow_extra_falls}"
    return True, f"score {ca['score']:.3f} >= {need:.3f}, falls {cf} <= {bf + int(allow_extra_falls)}"


def gate_v12(candidate: dict, baseline: dict | None, require_suite_gate: bool = True) -> tuple[bool, str]:
    """Suite v1.2: pass iff the candidate passes the suite's safety gate (unless disabled)
    and ranks strictly above the baseline in section 5 order."""
    sel = selection(candidate)
    gp = bool((sel.get("gate") or {}).get("pass"))
    if require_suite_gate and not gp:
        rs = (sel.get("gate") or {}).get("reasons") or []
        return False, "suite gate failed: " + "; ".join(rs[:3]) + (f" (+{len(rs) - 3} more)" if len(rs) > 3 else "")
    if baseline is None:
        return True, "no baseline yet; becomes the first entry"
    if candidate.get("suite_version") != baseline.get("suite_version"):
        return False, f"suite mismatch: {candidate.get('suite_version')} vs {baseline.get('suite_version')}"
    if selection(baseline) is None:
        return False, "baseline has no v1.2 selection block"
    c = compare(candidate, baseline)
    crit = deciding_criterion(candidate, baseline)
    if c > 0:
        return True, f"ranks above the baseline (decided by {crit})"
    return False, ("ties the baseline on every criterion" if c == 0
                   else f"ranks below the baseline (decided by {crit})")


def local_runs(runs_dir: Path, experiment: str | None = None) -> list[dict]:
    out = []
    pat = f"{experiment}/*/job_result.json" if experiment else "*/*/job_result.json"
    for p in sorted(Path(runs_dir).glob(pat)):
        if p.parts[-3].startswith("_"):
            continue
        jr = json.loads(p.read_text(encoding="utf-8"))
        out.append({"experiment": p.parent.parent.name, "run_id": p.parent.name, "dir": p.parent,
                    "status": jr.get("status"), "profile": jr.get("profile"), "aggregate": jr.get("aggregate") or {},
                    "suite": jr.get("suite_version") or "-", "orgcheck": jr.get("orgcheck") or {}})
    return out

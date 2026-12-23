#!/usr/bin/env python3
"""Multi-profile sim2real evaluation matrix and Pareto/Minimax scorecard.

Wraps ``bench/bench_std.py`` without modifying it to evaluate any exported
TorchScript policy (``POLICY.pt`` + sibling ``deploy.yaml``) across S2R profiles.

Examples:
    python eval_matrix.py POLICY.pt --mode screen --profiles off,standard,nominal,hard,delay_x --workers 2
    python eval_matrix.py POLICY.pt --mode full --seeds 0,1,2 --workers 3
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

V2_DIR = Path(__file__).resolve().parent
BENCH_DIR = (V2_DIR / "bench") if (V2_DIR / "bench").is_dir() else (V2_DIR.parent / "bench")
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_std as B  # noqa: E402
import s2r as S2R  # noqa: E402

DEFAULT_PROFILES = ("off", "standard", "nominal", "hard", "delay_x")
SCREEN_CASES = (
    "dash100",
    "hold_5",
    "hold_7",
    "regear_7",
    "rough_full",
    "roll_flat_2",
    "roll_rough_2",
    "turn_5",
    "push_5",
)


def _mean_or_none(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if isinstance(v, (int, float)) and v is not None and np.isfinite(v)]
    return float(np.mean(xs)) if xs else None


def _max_or_none(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if isinstance(v, (int, float)) and v is not None and np.isfinite(v)]
    return float(np.max(xs)) if xs else None


def _min_or_none(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if isinstance(v, (int, float)) and v is not None and np.isfinite(v)]
    return float(np.min(xs)) if xs else None


def _fmt(v: float | None, digits: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:.{digits}f}"


def _filter_cases(
    base_names: list[str],
    only_arg: str,
    all_cases: dict[str, Any] | None = None,
) -> list[str]:
    if not only_arg:
        return base_names
    tokens = [t.strip() for t in only_arg.split(",") if t.strip()]
    pool = list(all_cases.keys()) if all_cases else base_names
    if tokens and all(t in pool for t in tokens):
        return tokens
    exact = [n for n in base_names if n in tokens]
    if exact and all(t in base_names for t in tokens):
        return exact
    return [n for n in base_names if any(n.startswith(t) for t in tokens)]


def prepare_wheel_vel_dir(pol: str | Path, wheel_vel_max: float, tmp_root: str | Path) -> Path:
    """Create a temp directory with symlinked policy and deploy.yaml with overridden wheel velocity_limit."""
    src_pol = Path(pol).resolve()
    src_deploy = src_pol.parent / "deploy.yaml"
    wdir = Path(tmp_root) / f"wvm_{wheel_vel_max:g}"
    wdir.mkdir(parents=True, exist_ok=True)
    dst_pol = wdir / src_pol.name
    if not dst_pol.exists():
        try:
            os.symlink(src_pol, dst_pol)
        except OSError:
            shutil.copy2(src_pol, dst_pol)

    dep = copy.deepcopy(yaml.safe_load(src_deploy.read_text(encoding="utf-8")) or {})
    jnames = dep.get("joint_names") or []
    wheel_idxs = [i for i, n in enumerate(jnames) if str(n).endswith("_wheel_joint")]
    if not wheel_idxs:
        wheel_idxs = [3, 7, 11, 15]

    act = dep.setdefault("actuator", {})
    vlim = list(act.get("velocity_limit") or [])
    if len(vlim) < max(wheel_idxs) + 1:
        base_v = [19.0315, 19.0315, 9.51575, float(wheel_vel_max)] * 4
        vlim = base_v[: max(16, max(wheel_idxs) + 1)]
    for idx in wheel_idxs:
        vlim[idx] = float(wheel_vel_max)
    act["velocity_limit"] = vlim

    (wdir / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
    return dst_pol


def summarize_profile(
    profile: str,
    out: dict[str, dict[str, Any]],
    names: list[str],
    seeds: list[int],
    key_prefix: str = "",
) -> dict[str, Any]:
    """Aggregate per-profile metrics for the Pareto & Minimax Scorecard."""
    runs_total = 0
    runs_ok = 0
    runs_pass = 0
    falls = 0
    lane_exits = 0
    self_contact_runs = 0
    errors = 0
    failed_runs: list[str] = []

    by_case: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    for n in names:
        for s in seeds:
            key = f"{key_prefix}{profile}/s{s}/{n}"
            r = out.get(key, {"error": "missing"})
            runs_total += 1
            if "error" in r:
                errors += 1
                failed_runs.append(f"{n}@s{s}(ERR)")
                continue
            runs_ok += 1
            by_case[n].append(r)
            passed = bool(r.get("pass", False))
            if passed:
                runs_pass += 1
            else:
                reasons = [c[0] for c in r.get("checks", []) if not c[1]]
                failed_runs.append(f"{n}@s{s}({','.join(reasons) or 'fail'})")
            if r.get("fell", False):
                falls += 1
            if r.get("lane_exit", False):
                lane_exits += 1
            if r.get("self_contact_steps", 0) > B.CRIT["self_contact_steps"]:
                self_contact_runs += 1

    pass_rate = (runs_pass / runs_total) if runs_total > 0 else 0.0

    dash_rs = by_case.get("dash100") or by_case.get("dash100_steer") or []
    dash_peak_vx = _mean_or_none([r.get("peak_vx") for r in dash_rs])
    dash_t100 = _mean_or_none([r.get("t100") for r in dash_rs])

    hold5_rs = by_case.get("hold_5", [])
    hold5_dwell = _max_or_none([r.get("stuck_dwell_s") for r in hold5_rs])
    hold5_dwell_mean = _mean_or_none([r.get("stuck_dwell_s") for r in hold5_rs])

    hold7_rs = by_case.get("hold_7", [])
    hold7_dwell = _max_or_none([r.get("stuck_dwell_s") for r in hold7_rs])
    hold7_dwell_mean = _mean_or_none([r.get("stuck_dwell_s") for r in hold7_rs])

    roll_flat_rs = by_case.get("roll_flat_2", [])
    roll_flat_c4 = _min_or_none([r.get("contact_all") for r in roll_flat_rs])
    roll_flat_c4_mean = _mean_or_none([r.get("contact_all") for r in roll_flat_rs])

    roll_rough_rs = by_case.get("roll_rough_2", [])
    roll_rough_c4 = _min_or_none([r.get("contact_all") for r in roll_rough_rs])
    roll_rough_c4_mean = _mean_or_none([r.get("contact_all") for r in roll_rough_rs])

    regear_rs = by_case.get("regear_7", [])
    regear_rec = _mean_or_none([r.get("recover_s") for r in regear_rs])

    return {
        "profile": profile,
        "runs_total": runs_total,
        "runs_ok": runs_ok,
        "runs_pass": runs_pass,
        "pass_rate": round(pass_rate, 4),
        "falls": falls,
        "lane_exits": lane_exits,
        "self_contact_runs": self_contact_runs,
        "errors": errors,
        "dash100_peak_vx": round(dash_peak_vx, 3) if dash_peak_vx is not None else None,
        "dash100_t100": round(dash_t100, 3) if dash_t100 is not None else None,
        "hold5_dwell_mean": round(hold5_dwell_mean, 3) if hold5_dwell_mean is not None else None,
        "hold5_dwell_max": round(hold5_dwell, 3) if hold5_dwell is not None else None,
        "hold7_dwell_mean": round(hold7_dwell_mean, 3) if hold7_dwell_mean is not None else None,
        "hold7_dwell_max": round(hold7_dwell, 3) if hold7_dwell is not None else None,
        "roll_flat2_contact4_mean": round(roll_flat_c4_mean, 4) if roll_flat_c4_mean is not None else None,
        "roll_flat2_contact4_min": round(roll_flat_c4, 4) if roll_flat_c4 is not None else None,
        "roll_rough2_contact4_mean": round(roll_rough_c4_mean, 4) if roll_rough_c4_mean is not None else None,
        "roll_rough2_contact4_min": round(roll_rough_c4, 4) if roll_rough_c4 is not None else None,
        "regear7_recover_s": round(regear_rec, 3) if regear_rec is not None else None,
        "failed_runs": failed_runs,
    }


def _minimax_sort_key(row: dict[str, Any]) -> tuple[float, int, int, int, float, float]:
    """Lower key = worse profile (minimax worst-case first)."""
    worst_dwell = max(
        row.get("hold5_dwell_max") or 0.0,
        row.get("hold7_dwell_max") or 0.0,
    )
    worst_t100 = row.get("dash100_t100") if row.get("dash100_t100") is not None else 999.0
    return (
        row["pass_rate"],
        -row["falls"],
        -row["self_contact_runs"],
        -row["errors"],
        -worst_dwell,
        -worst_t100,
    )


def build_scorecard(
    out: dict[str, dict[str, Any]],
    names: list[str],
    cases_map: dict[str, dict[str, Any]],
    profiles: list[str],
    seeds: list[int],
    head: str,
    wheel_vels: list[float] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build Pareto & Minimax Scorecard markdown + structured JSON payload."""
    wvals = list(wheel_vels or [])
    if not wvals:
        rows = [summarize_profile(p, out, names, seeds) for p in profiles]
        sorted_rows = sorted(rows, key=_minimax_sort_key)
        worst = sorted_rows[0]
        best = sorted_rows[-1]

        lines = [
            head,
            "",
            "## Pareto & Minimax Scorecard",
            "",
            "| profile | pass | falls | self-contact | dash100 peak_vx | dash100 t100 | hold_5 dwell (max) | hold_7 dwell (max) | roll_flat_2 4w | roll_rough_2 4w |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            tag = " **(MINIMAX WORST)**" if r["profile"] == worst["profile"] and len(rows) > 1 else ""
            pass_str = f"{r['runs_pass']}/{r['runs_total']} ({100.0 * r['pass_rate']:.1f}%)"
            lines.append(
                f"| {r['profile']}{tag} | {pass_str} | {r['falls']} | {r['self_contact_runs']} | "
                f"{_fmt(r['dash100_peak_vx'])} | {_fmt(r['dash100_t100'], 3)} | "
                f"{_fmt(r['hold5_dwell_max'])} | {_fmt(r['hold7_dwell_max'])} | "
                f"{_fmt(r['roll_flat2_contact4_mean'], 3)} | {_fmt(r['roll_rough2_contact4_mean'], 3)} |"
            )

        lines += [
            "",
            "### Worst-Case (Minimax) Summary",
            f"- **Worst-case profile**: `{worst['profile']}` — "
            f"pass `{worst['runs_pass']}/{worst['runs_total']}` ({100.0 * worst['pass_rate']:.1f}%), "
            f"falls `{worst['falls']}`, self-contact runs `{worst['self_contact_runs']}`, errors `{worst['errors']}`.",
        ]
        if worst["failed_runs"]:
            lines.append(f"- **Minimax failing runs**: {', '.join(worst['failed_runs'])}")
        if len(rows) > 1:
            gap_pp = 100.0 * (best["pass_rate"] - worst["pass_rate"])
            lines.append(
                f"- **Best vs worst pass-rate spread**: `{best['profile']}` ({100.0 * best['pass_rate']:.1f}%) "
                f"vs `{worst['profile']}` ({100.0 * worst['pass_rate']:.1f}%), gap `{gap_pp:.1f} pp`."
            )

        detail_md, tot = B.report(out, names, cases_map, profiles, seeds, "## Detailed Case Breakdown")
        lines += ["", detail_md]

        pareto_summary = {
            "worst_profile": worst["profile"],
            "best_profile": best["profile"],
            "minimax_pass_rate": worst["pass_rate"],
            "best_pass_rate": best["pass_rate"],
            "pass_rate_spread": round(best["pass_rate"] - worst["pass_rate"], 4),
            "total_runs": tot["runs"],
            "total_pass": tot["pass"],
            "total_falls": tot["falls"],
            "total_lane_exits": tot["lane"],
            "total_self_contact_runs": tot.get("self", 0),
            "total_errors": tot["err"],
        }
        return "\n".join(lines), {"profiles": rows, "minimax": pareto_summary}

    # Multi-wheel-vel-max scorecard with explicit per-w columns (e.g. 33.0 & 35.0)
    by_w: dict[str, list[dict[str, Any]]] = {}
    all_cells: list[dict[str, Any]] = []
    for w in wvals:
        wkey = f"{w:g}"
        w_rows = []
        for p in profiles:
            r = summarize_profile(p, out, names, seeds, key_prefix=f"w{wkey}/")
            r["wheel_vel_max"] = float(w)
            w_rows.append(r)
            all_cells.append(r)
        by_w[wkey] = w_rows

    sorted_cells = sorted(all_cells, key=_minimax_sort_key)
    worst_cell = sorted_cells[0]
    best_cell = sorted_cells[-1]

    hdr_cols = ["profile"]
    for w in wvals:
        wlbl = f"{w:.1f}"
        hdr_cols.extend([f"w={wlbl} pass (f/sc)", f"w={wlbl} peak_vx", f"w={wlbl} t100"])
    hdr_cols.extend(["hold_5 dwell (max)", "hold_7 dwell (max)", "roll_flat_2 4w", "roll_rough_2 4w"])

    lines = [
        head,
        "",
        "## Pareto & Minimax Scorecard",
        "",
        "| " + " | ".join(hdr_cols) + " |",
        "|" + "|".join(["---"] * len(hdr_cols)) + "|",
    ]
    for pi, p in enumerate(profiles):
        is_worst = p == worst_cell["profile"] and len(profiles) > 1
        row_cells = [f"{p} **(MINIMAX WORST)**" if is_worst else p]
        h5_vals, h7_vals, rf_vals, rr_vals = [], [], [], []
        for w in wvals:
            r = by_w[f"{w:g}"][pi]
            row_cells.append(
                f"{r['runs_pass']}/{r['runs_total']} ({100.0 * r['pass_rate']:.1f}%; f={r['falls']}, sc={r['self_contact_runs']})"
            )
            row_cells.append(_fmt(r["dash100_peak_vx"]))
            row_cells.append(_fmt(r["dash100_t100"], 3))
            if r["hold5_dwell_max"] is not None:
                h5_vals.append(r["hold5_dwell_max"])
            if r["hold7_dwell_max"] is not None:
                h7_vals.append(r["hold7_dwell_max"])
            if r["roll_flat2_contact4_mean"] is not None:
                rf_vals.append(r["roll_flat2_contact4_mean"])
            if r["roll_rough2_contact4_mean"] is not None:
                rr_vals.append(r["roll_rough2_contact4_mean"])
        row_cells.extend(
            [
                _fmt(max(h5_vals) if h5_vals else None),
                _fmt(max(h7_vals) if h7_vals else None),
                _fmt(_mean_or_none(rf_vals), 3),
                _fmt(_mean_or_none(rr_vals), 3),
            ]
        )
        lines.append("| " + " | ".join(row_cells) + " |")

    lines += [
        "",
        "### Worst-Case (Minimax) Summary",
        f"- **Worst-case cell**: `{worst_cell['profile']}` @ `w={worst_cell['wheel_vel_max']:.1f}` — "
        f"pass `{worst_cell['runs_pass']}/{worst_cell['runs_total']}` ({100.0 * worst_cell['pass_rate']:.1f}%), "
        f"falls `{worst_cell['falls']}`, self-contact runs `{worst_cell['self_contact_runs']}`, errors `{worst_cell['errors']}`.",
    ]
    if worst_cell["failed_runs"]:
        lines.append(f"- **Minimax failing runs**: {', '.join(worst_cell['failed_runs'])}")
    if len(all_cells) > 1:
        gap_pp = 100.0 * (best_cell["pass_rate"] - worst_cell["pass_rate"])
        lines.append(
            f"- **Best vs worst pass-rate spread**: `{best_cell['profile']}@w={best_cell['wheel_vel_max']:.1f}` "
            f"({100.0 * best_cell['pass_rate']:.1f}%) vs `{worst_cell['profile']}@w={worst_cell['wheel_vel_max']:.1f}` "
            f"({100.0 * worst_cell['pass_rate']:.1f}%), gap `{gap_pp:.1f} pp`."
        )

    tot_all = {"runs": 0, "pass": 0, "falls": 0, "lane": 0, "self": 0, "err": 0}
    for w in wvals:
        wkey = f"{w:g}"
        sub_out = {k[len(f"w{wkey}/") :]: v for k, v in out.items() if k.startswith(f"w{wkey}/")}
        detail_md, tot = B.report(
            sub_out, names, cases_map, profiles, seeds, f"## Detailed Case Breakdown (wheel_vel_max={w:.1f})"
        )
        lines += ["", detail_md]
        for tk in ("runs", "pass", "falls", "lane", "err"):
            tot_all[tk] += tot.get(tk, 0)
        tot_all["self"] += tot.get("self", 0)

    pareto_summary = {
        "worst_profile": worst_cell["profile"],
        "worst_wheel_vel_max": worst_cell["wheel_vel_max"],
        "best_profile": best_cell["profile"],
        "best_wheel_vel_max": best_cell["wheel_vel_max"],
        "minimax_pass_rate": worst_cell["pass_rate"],
        "best_pass_rate": best_cell["pass_rate"],
        "pass_rate_spread": round(best_cell["pass_rate"] - worst_cell["pass_rate"], 4),
        "total_runs": tot_all["runs"],
        "total_pass": tot_all["pass"],
        "total_falls": tot_all["falls"],
        "total_lane_exits": tot_all["lane"],
        "total_self_contact_runs": tot_all["self"],
        "total_errors": tot_all["err"],
    }
    return "\n".join(lines), {"profiles": all_cells, "by_wheel_vel": by_w, "minimax": pareto_summary}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Multi-profile sim2real evaluation matrix & Pareto/Minimax scorecard wrapper around bench_std.py."
    )
    ap.add_argument("policy", help="Path to exported TorchScript POLICY.pt (must have sibling deploy.yaml)")
    ap.add_argument(
        "--mode",
        default="screen",
        choices=("screen", "full"),
        help="screen = 9 balanced diagnostic cases; full = full bench_std standard suite (16 cases)",
    )
    ap.add_argument(
        "--profiles",
        default=",".join(DEFAULT_PROFILES),
        help=f"Comma-separated S2R profiles from {S2R.PROFILES} (default: {','.join(DEFAULT_PROFILES)})",
    )
    ap.add_argument(
        "--seeds",
        default="",
        help="Comma-separated seeds (default: 0,1 for screen; 0,1,2 for full)",
    )
    ap.add_argument("--workers", type=int, default=2, help="Parallel simulation workers (clamped to 1..max_workers)")
    ap.add_argument(
        "--max-workers", type=int, default=0, help="Upper worker clamp (default 3 locally or EVAL_MATRIX_MAX_WORKERS)"
    )
    ap.add_argument("--only", default="", help="Comma-separated case name or prefix filter")
    ap.add_argument("--vxmax", type=float, default=None, help="Override deploy.yaml lin_vel_x max")
    ap.add_argument(
        "--wheel-vel-max",
        default="",
        help="Comma-separated wheel velocity_limit overrides (e.g. '33.0,35.0'); empty uses policy deploy.yaml",
    )
    ap.add_argument(
        "--out",
        default=str(V2_DIR / "runs" / "eval_matrix"),
        help="Output directory for markdown and JSON scorecard reports",
    )
    ap.add_argument("--tag", default="", help="Label in output filename (default: policy parent directory name)")
    ap.add_argument(
        "--dry-run", action="store_true", help="Prepare temp wheel-vel dirs and print plan without simulating"
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    max_w = int(args.max_workers) if int(args.max_workers) > 0 else int(os.environ.get("EVAL_MATRIX_MAX_WORKERS", "3"))
    max_w = max(1, min(32, max_w))
    workers = max(1, min(max_w, int(args.workers)))
    pol = os.path.abspath(args.policy)
    deploy_path = Path(pol).parent / "deploy.yaml"
    if not os.path.exists(pol):
        raise FileNotFoundError(f"Policy not found: {pol}")
    if not deploy_path.exists():
        raise FileNotFoundError(f"Sibling deploy.yaml not found next to {pol}")

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for p in profiles:
        if p not in S2R.PROFILES:
            raise ValueError(f"Unknown S2R profile '{p}'. Must be one of {S2R.PROFILES}")

    seeds_str = args.seeds.strip() or ("0,1" if args.mode == "screen" else "0,1,2")
    seeds = [int(s.strip()) for s in seeds_str.split(",") if s.strip()]

    with open(deploy_path, "r") as fh:
        tw = yaml.safe_load(fh)["twist_command"]
    vmax = float(args.vxmax if args.vxmax is not None else tw["lin_vel_x"][1])
    wzmax = float(tw["ang_vel_z"][1])
    cases_map = B.cases(vmax, wzmax)

    base_names = list(SCREEN_CASES) if args.mode == "screen" else list(B.SUITES["standard"])
    names = _filter_cases(base_names, args.only, all_cases=cases_map)
    if not names:
        raise ValueError(f"No cases matched mode='{args.mode}', only='{args.only}'")

    wheel_vels = [float(x.strip()) for x in args.wheel_vel_max.split(",") if x.strip()]
    tmp = tempfile.mkdtemp(prefix="evalmat_")
    tag = args.tag or Path(pol).parent.name
    w_str = ",".join(f"{w:g}" for w in wheel_vels) if wheel_vels else "default"
    head = (
        f"# Eval Matrix ({B.BENCH_VERSION}): {tag}/{Path(pol).name}\n\n"
        f"mode `{args.mode}`, cases `{','.join(names)}`, profiles `{','.join(profiles)}`, "
        f"seeds `{','.join(str(s) for s in seeds)}`, wheel_vel_max `{w_str}`, "
        f"vx_max `{vmax:g}`, wz_max `{wzmax:g}`, started `{time.strftime('%Y-%m-%d %H:%M')}`"
    )

    if wheel_vels:
        pol_entries = [(w, str(prepare_wheel_vel_dir(pol, w, tmp)), f"w{w:g}/") for w in wheel_vels]
    else:
        pol_entries = [(None, pol, "")]

    jobs = []
    for w, w_pol, w_pfx in pol_entries:
        w_tmp = os.path.join(tmp, f"logs_{w:g}" if w is not None else "logs_default")
        os.makedirs(w_tmp, exist_ok=True)
        for p in profiles:
            for n in names:
                for s in seeds:
                    jobs.append((w, w_pol, w_pfx, p, s, n, w_tmp))
    print(
        f"[eval_matrix] {len(jobs)} runs ({len(pol_entries)} wheel_vel x {len(profiles)} profiles x "
        f"{len(names)} cases x {len(seeds)} seeds), {workers} workers",
        flush=True,
    )

    if args.dry_run:
        for w, w_pol, _w_pfx in pol_entries:
            dep_check = yaml.safe_load((Path(w_pol).parent / "deploy.yaml").read_text(encoding="utf-8"))
            vlim = (dep_check.get("actuator") or {}).get("velocity_limit")
            print(
                f"[dry_run] wheel_vel_max={w} policy={w_pol} actuator.velocity_limit_wheels={[vlim[i] for i in (3, 7, 11, 15)] if vlim and len(vlim) >= 16 else vlim}",
                flush=True,
            )
        shutil.rmtree(tmp, ignore_errors=True)
        return

    out: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(workers) as ex:
        for (w, _w_pol, w_pfx, p, s, n, _w_tmp), r in zip(
            jobs,
            ex.map(lambda j: B.run_case(j[1], vmax, j[5], cases_map[j[5]], j[3], j[4], j[6]), jobs),
        ):
            out[f"{w_pfx}{p}/s{s}/{n}"] = r
            w_tag = f" w={w:g}" if w is not None else ""
            if "error" in r:
                print(f"[run]{w_tag} {p} s{s} {n} ERROR {r['error'][-200:]!r}", flush=True)
                continue
            bad = [c for c in r["checks"] if not c[1]]
            txt = "; ".join(f"{c[0]}: {c[2]}" for c in (bad or [c for c in r["checks"] if c[2]]))
            print(f"[run]{w_tag} {p} s{s} {n} {'PASS' if r['pass'] else 'FAIL'} {txt}", flush=True)

    md, scorecard = build_scorecard(out, names, cases_map, profiles, seeds, head, wheel_vels=wheel_vels or None)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{tag}_{args.mode}_{'+'.join(profiles)}_{time.strftime('%m%d_%H%M')}"
    Path(f"{stem}.md").write_text(md + "\n")
    payload = {
        "bench_version": B.BENCH_VERSION,
        "policy": pol,
        "mode": args.mode,
        "cases": names,
        "profiles": profiles,
        "seeds": seeds,
        "wheel_vel_max": wheel_vels,
        "vmax": vmax,
        "wzmax": wzmax,
        "crit": B.CRIT,
        "scorecard": scorecard,
        "runs": out,
    }
    Path(f"{stem}.json").write_text(
        json.dumps(payload, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    )
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + md, flush=True)
    print(f"[eval_matrix] saved {stem}.md and {stem}.json", flush=True)


if __name__ == "__main__":
    main()

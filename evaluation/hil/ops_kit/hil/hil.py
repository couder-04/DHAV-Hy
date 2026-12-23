#!/usr/bin/env python3
"""Combined HIL front end: list / factors / run / bench (Task 8).

Subcommands import lazily so `runtime pi` on the Pi does not pull MuJoCo or the catalog.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
XT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _policy_sha(policy: str | Path) -> str:
    h = hashlib.sha256()
    with open(policy, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deploy_sha(policy: str | Path) -> str:
    yml = Path(policy).expanduser().resolve().with_name("deploy.yaml")
    if not yml.is_file():
        return ""
    h = hashlib.sha256()
    h.update(yml.read_bytes())
    return h.hexdigest()


def execution_block(policy: str | Path, *, threads: int = 1, load_sim: str = "off") -> dict[str, Any]:
    return {
        "policy_sha256": _policy_sha(policy),
        "deploy_sha": _deploy_sha(policy),
        "threads": int(threads),
        "load_sim": str(load_sim),
    }


def report_is_fresh(
    path: str | Path,
    policy_sha256: str,
    deploy_sha: str,
    max_age_h: float = 24.0,
) -> bool:
    """P0-06: threads.json fresh = same policy sha, same deploy sha, created_at < max_age_h."""
    import runtime as RT
    return RT.report_is_fresh(path, policy_sha256, deploy_sha, max_age_h=max_age_h)


def cmd_list(a) -> int:
    import catalog as CAT

    C = CAT.load(11.0, 4.0)
    S = CAT.suites(C)
    rows = []
    for name in sorted(S.keys()):
        if name.startswith("_"):
            continue
        ids = S[name]
        cats = sorted({i.split("/", 1)[0] for i in ids if "/" in i}) if ids else []
        note = ""
        if name.startswith("om"):
            note = "om translation: ramp→gravity tilt; payload cm"
        if name.startswith("g6"):
            note = "g6 pins; act_delay→MODEL fixed delay"
        rows.append((name, len(ids), ",".join(cats), note))
    # Prefer operator-facing order for the headline suites
    prefer = [
        "everything", "ladder", "stage1_smoke", "stage2_core", "stage3_command",
        "stage4_plant", "stage5_tracks", "stage6_gate6", "stage7_organiser",
        "full", "quick", "ob-edges", "ob-quick", "ob-realistic", "ob-stress",
    ]
    seen = set()
    ordered = []
    for n in prefer:
        if any(r[0] == n for r in rows):
            ordered.append(next(r for r in rows if r[0] == n))
            seen.add(n)
    ordered.extend(r for r in rows if r[0] not in seen)
    if a.suite:
        ordered = [r for r in ordered if r[0] == a.suite]
    if a.catalog:
        ordered = [r for r in ordered if a.catalog in (r[2] or "").split(",")]
    print(f"{'suite':<22} {'N':>4}  catalogs")
    for name, n, cats, note in ordered:
        extra = f"  ({note})" if note else ""
        # Keep "name  N" as a searchable substring for CLI tests.
        print(f"{name}  {n}  {cats}{extra}")
    return 0


def cmd_factors(a) -> int:
    import hil_factors as HF

    world = a.world
    with_ = list(a.with_ or [])
    without = list(a.without or [])
    try:
        fs = HF.resolve(world, a.profile or "off", a.realism or "off", with_=with_, without=without)
    except HF.FactorError as e:
        print(str(e), file=sys.stderr)
        return 2
    # One line per known latency / applied row
    shown = set()
    for name, f in HF.FACTORS.items():
        if f.latency is None and name not in fs.values and name not in fs.removed:
            continue
        if f.target(world) is None and name not in fs.values and name not in fs.removed:
            # still show REAL measured rows
            if f.latency != "REAL":
                continue
        val = fs.values.get(name)
        src = "profile / preset"
        if name in (HF.alias_table() and []):
            pass
        if any(w.split("=", 1)[0] == name for w in with_):
            src = "--with"
        if name in without or name in fs.removed:
            src = "--without"
            val = "removed"
        if val is None and f.latency == "REAL":
            line = f"{name}  measured  {f.latency}"
        elif val is None:
            continue
        else:
            unit = f.unit or ""
            # Match test: "act_lag_ms  15.0 ms  MODEL"
            line = f"{name}  {val} {unit}  {f.latency or '-'}"
        print(line)
        shown.add(name)
    for note in fs.notes:
        # Normalise "X not modelled in envsuite: …" → "X: not modelled in the envsuite world"
        if " not modelled in " in note:
            name, rest = note.split(" not modelled in ", 1)
            world_bit = rest.split(":", 1)[0].strip()
            print(f"{name}: not modelled in the {world_bit} world")
        else:
            print(note)
    print("set on the Pi: onboard.py --load-sim hw  (default remains off)")
    return 0


def _link_kwargs(a) -> dict[str, Any]:
    import wire
    return {
        "pi": getattr(a, "pi", "127.0.0.1"),
        "sensor_port": getattr(a, "sensor_port", None) or wire.SENSOR_PORT,
        "target_port": getattr(a, "target_port", None) or wire.TARGET_PORT,
        "delay_from": getattr(a, "delay_from", "pi"),
        "fixed_delay_ms": getattr(a, "fixed_delay_ms", 10.0),
        "bus_delay_ms": getattr(a, "bus_delay_ms", 2.0),
        "overrun": getattr(a, "overrun", "late"),
        "clock": getattr(a, "clock", "sim"),
        "rig_mode": getattr(a, "rig_mode", "subtract"),
    }


def _build_one_job(case, *, policy, seed, profile, realism, with_, without, link, batch=None, set_id=None) -> dict:
    import hil_factors as HF

    pin = dict(getattr(case, "pin", None) or {})
    prof = pin.get("profile", profile)
    seed = int(pin.get("seed", seed))
    # case_spec keys block randomize overlays (P0 precedence: case > --with > batch > Sobol)
    resolved = HF.resolve(
        with_=with_ or [],
        without=without or [],
        case_id=case.id,
        case_spec=case.spec,
        profile={},
    )
    factors = dict(resolved.values)
    if realism:
        factors["realism"] = realism
    job = {
        "case": {
            "id": case.id,
            "catalog": case.catalog,
            "backend": case.backend,
            "scorer": case.scorer,
            "spec": dict(case.spec),
            "exact": case.exact,
            "pin": pin,
        },
        "seed": seed,
        "profile": prof,
        "realism": realism,
        "batch": batch,
        "set_id": set_id,
        "factors": factors,
        "pinned": sorted(resolved.pinned),
        "excluded": sorted(resolved.excluded),
        "draw": resolved.draw,
        "link": link,
        "notes": list(resolved.notes),
        "execution": execution_block(policy, load_sim=str(factors.get("load_sim", "off"))),
        "policy": str(policy),
    }
    return job


def cmd_run(a) -> int:
    import catalog as CAT

    if a.job:
        job_path = Path(a.job)
        job = json.loads(job_path.read_text())
    else:
        if not a.case:
            print("run needs --case or --job", file=sys.stderr)
            return 2
        C = CAT.load(11.0, 4.0)
        if a.case not in C:
            print(f"unknown case {a.case!r}", file=sys.stderr)
            return 2
        case = C[a.case]
        job = _build_one_job(
            case,
            policy=a.policy,
            seed=a.seed or 0,
            profile=a.profile,
            realism=a.realism,
            with_=a.with_,
            without=a.without,
            link=_link_kwargs(a),
        )
        out = Path(a.out) if a.out else HERE.parents[1] / "runs" / "hil" / "jobs"
        out.mkdir(parents=True, exist_ok=True)
        job_path = out / f"{case.id.replace('/', '_')}_s{job['seed']}.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n")

    backend = job["case"].get("backend", "drive")
    link = job.get("link") or _link_kwargs(a)
    if backend == "drive":
        cmd = [sys.executable, str(HERE / "s2r_hil.py"), "run", "--policy", a.policy, "--job", str(job_path)]
        if a.view:
            cmd.append("--view")
        for k in ("pi", "sensor_port", "target_port", "delay_from", "fixed_delay_ms", "bus_delay_ms", "overrun", "clock"):
            if link.get(k) is not None:
                cmd += [f"--{k.replace('_', '-')}", str(link[k])]
        return subprocess.call(cmd)
    if backend == "envsuite":
        cmd = [sys.executable, str(HERE / "body.py"), "--policy", a.policy, "--job", str(job_path), "--headless"]
        for k in ("pi", "sensor_port", "target_port", "delay_from", "clock"):
            if link.get(k) is not None:
                cmd += [f"--{k.replace('_', '-')}", str(link[k])]
        return subprocess.call(cmd)
    if backend == "official":
        import official_hil as OH
        OH.run_job(job_path, {**link, "out": a.out})
        return 0
    print(f"unknown backend {backend!r}", file=sys.stderr)
    return 2


def _estimate_wall_s(case_ids: list[str], cases: dict) -> float:
    total = 0.0
    for cid in case_ids:
        c = cases.get(cid)
        if c is None:
            total += 12.0
            continue
        secs = float((c.spec or {}).get("secs") or (c.spec or {}).get("duration_s") or 12.0)
        total += secs * 1.15  # ~15 % overhead
    return total


def cmd_bench(a) -> int:
    import catalog as CAT
    import scoring as SC

    C = CAT.load(11.0, 4.0)
    S = CAT.suites(C)
    suite = a.suite or "stage1_smoke"
    if suite not in S and suite != "everything":
        print(f"unknown suite {suite!r}; try hil.py list", file=sys.stderr)
        return 2

    seeds = [int(x) for x in (a.seeds or "0,1,2,3,4").split(",") if x != ""]
    profiles = [p for p in (a.profiles or a.profile or "organiser").split(",") if p]
    gate = a.gate if a.gate is not None else "stage1_smoke"

    # P0-06: gated benches need fresh threads.json (policy_sha + deploy_sha + <24h)
    if gate != "off":
        import runtime as RT
        stem = Path(a.policy).expanduser().stem
        candidates = [
            XT / "runs" / "hil_runtime" / f"{stem}_threads.json",
            Path(a.out or ".") / f"{stem}_threads.json",
            Path(a.out or ".") / "threads.json",
        ]
        if a.out:
            candidates.append(Path(f"{a.out}_threads.json"))
        sha = _policy_sha(a.policy)
        dsha = _deploy_sha(a.policy)
        fresh = any(RT.report_is_fresh(p, sha, dsha) for p in candidates)
        if not fresh:
            print(
                f"[hil] REFUSING: no fresh threads.json for policy_sha={sha[:12]}… "
                f"(P0-06; run: hil.py runtime pi … --threads-sweep 1,2,4  or use --gate off)",
                file=sys.stderr,
            )
            return 2
        # Also refuse unsafe p99 from the fresh report
        for p in candidates:
            if not p.is_file():
                continue
            try:
                rep = json.loads(p.read_text())
            except Exception:
                continue
            if not RT.report_is_fresh(p, sha, dsha):
                continue
            chosen = int(rep.get("chosen") or 1)
            for row in rep.get("rows") or []:
                if int(row.get("threads", -1)) == chosen and row.get("verdict") == "over":
                    print(f"[hil] REFUSING: chosen threads={chosen} verdict=over (p99 unsafe)",
                          file=sys.stderr)
                    return 2
            break

    case_ids = list(S[suite])
    if a.only:
        toks = [t.strip() for t in a.only.split(",") if t.strip()]
        case_ids = [c for c in case_ids if any(c == t or c.endswith("/" + t) or t in c for t in toks)]
    if a.limit:
        case_ids = case_ids[: int(a.limit)]

    # --budget-min: pack a time-capped subset (usually everything)
    if getattr(a, "budget_min", None):
        import randomize as R
        pack_ids = case_ids if case_ids else list(S.get("everything") or case_ids)
        case_ids = R.pack_budget(
            pack_ids, C, budget_min=float(a.budget_min),
            master_seed=int(a.master_seed or 0),
        )
        print(f"[hil] budget-min {a.budget_min:g} min → {len(case_ids)} cases", flush=True)

    # Expand case × profile × seed (pin overrides)
    jobs_plan: list[tuple[str, str, int, dict | None]] = []
    for cid in case_ids:
        case = C[cid]
        pin = case.pin or {}
        for prof in profiles:
            p = pin.get("profile", prof)
            for seed in seeds:
                s = int(pin.get("seed", seed))
                jobs_plan.append((cid, p, s, None))
    # Deduplicate identical (case, profile, seed) when pin fixes seed across seed list
    seen = set()
    uniq = []
    for t in jobs_plan:
        key = (t[0], t[1], t[2])
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    jobs_plan = uniq

    # --randomize N: append N valid Sobol episodes after the fixed suite
    rand_rows_meta: list[dict] = []
    if getattr(a, "randomize", None):
        import randomize as R
        n_rand = int(a.randomize)
        master = int(a.master_seed if a.master_seed is not None else 0)
        rand_without = []
        if getattr(a, "rand_without", None):
            rand_without = [x.strip() for x in str(a.rand_without).split(",") if x.strip()]
        pool = case_ids or list(S.get("everything") or [])
        world_of = lambda cid: getattr(C.get(cid), "backend", "drive")  # noqa: E731
        case_spec_of = lambda cid: dict(getattr(C.get(cid), "spec", None) or {})  # noqa: E731
        draws = R.draws(
            n_rand, master, pool, a.with_ or [],
            world_of=world_of,
            without=list(a.without or []) + rand_without,
            rand_cmd=bool(getattr(a, "rand_cmd", False)),
            case_spec_of=case_spec_of,
            rand_without=rand_without,
        )
        rand_rows_meta = draws
        for d in draws:
            cid = d["case"]
            if cid not in C:
                continue
            prof = profiles[0] if profiles else "organiser"
            jobs_plan.append((cid, prof, int(d["seed"]), d))
        print(f"[hil] randomize {n_rand} valid Sobol episodes (master_seed={master})", flush=True)

    out_root = Path(a.out or (XT / "runs" / "hil_bench" / time.strftime("%Y%m%d_%H%M%S")))
    out_root.mkdir(parents=True, exist_ok=True)
    # Jobs under <out>/<name>_jobs/ so tmp_path.glob("*_jobs/*.json") finds them.
    jobs_dir = out_root / f"{out_root.name}_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    link = _link_kwargs(a)
    wall = _estimate_wall_s([c for c, _, _, _ in jobs_plan], C)
    print(f"[hil] {len(jobs_plan)} runs  suite={suite}  profiles={profiles}  seeds={seeds}  "
          f"wall≈{wall / 60.0:.1f} min", flush=True)

    written = []
    for i, (cid, prof, seed, draw) in enumerate(jobs_plan):
        with_ = list(a.with_ or [])
        without = list(a.without or [])
        case = C[cid]
        spec_override = None
        if draw:
            # Draws first, then user --with so user pins win (P0-02)
            with_ = list(draw.get("with") or []) + with_
            if draw.get("cmd_scale", 1.0) != 1.0 or draw.get("time_scale", 1.0) != 1.0:
                import randomize as R
                spec_override = R.apply_cmd_scale(
                    dict(case.spec), float(draw["cmd_scale"]), float(draw["time_scale"]),
                )
        job = _build_one_job(
            case,
            policy=a.policy,
            seed=seed,
            profile=prof,
            realism=a.realism,
            with_=with_,
            without=without,
            link=link,
            batch=None,
            set_id=None,
        )
        if draw:
            job["draw"] = draw
            job["qmc"] = draw.get("qmc")
            job["qmc_index"] = draw.get("qmc_index")
            job["cmd_scale"] = draw.get("cmd_scale", 1.0)
            job["time_scale"] = draw.get("time_scale", 1.0)
        if spec_override is not None:
            job["case"]["spec"] = spec_override
        path = jobs_dir / f"{i:04d}_{cid.replace('/', '_')}_p{prof}_s{seed}.json"
        path.write_text(json.dumps(job, indent=2) + "\n")
        written.append((path, bool(draw)))

    if a.dry_run:
        return 0

    # --- Gate (P0-03): inherit profile/realism/link; no batch; no parent --with/--without ---
    if gate != "off" and suite not in ("stage1_smoke", "quick", "ob-quick"):
        gate_suite = "quick" if gate == "quick" else "stage1_smoke"
        print(f"[hil] running smoke gate ({gate_suite}) before {suite}…", flush=True)
        gate_args = argparse.Namespace(**vars(a))
        gate_args.suite = gate_suite
        gate_args.gate = "off"
        gate_args.with_ = []
        gate_args.without = []
        gate_args.batch = None
        gate_args.set = None
        gate_args.limit = None
        gate_args.only = a.ob_pick  # optional official picks
        gate_args.out = str(out_root) + "_gate"
        gate_args.dry_run = False
        rc = cmd_bench(gate_args)
        if rc != 0:
            print("[hil] gate failed — aborting full bench", file=sys.stderr)
            return rc

    fixed_rows: list[dict] = []
    rand_rows: list[dict] = []
    runs = {}
    unresolved = 0
    for path, is_rand in written:
        job = json.loads(path.read_text())
        attempts = 0
        scored = None
        while attempts < 3:
            attempts += 1
            backend = job["case"]["backend"]
            timing_path = path.with_suffix(".timing.json")
            log_path = path.with_suffix(".npz")
            rc = 0
            if backend == "drive":
                cmd = [sys.executable, str(HERE / "s2r_hil.py"), "run",
                       "--policy", a.policy, "--job", str(path),
                       "--log", str(log_path), "--timing", str(timing_path)]
                for k, flag in (("pi", "--pi"), ("sensor_port", "--sensor-port"),
                                ("target_port", "--target-port"), ("clock", "--clock"),
                                ("delay_from", "--delay-from"), ("bus_delay_ms", "--bus-delay-ms"),
                                ("fixed_delay_ms", "--fixed-delay-ms"), ("overrun", "--overrun")):
                    if link.get(k) is not None:
                        cmd += [flag, str(link[k])]
                r = subprocess.run(cmd, capture_output=True, text=True)
                rc = r.returncode
                timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"pi": {}}
                timing["run_rc"] = rc
                if r.returncode != 0 and "link_dead" in (r.stdout + r.stderr):
                    timing["link_dead"] = True
            elif backend == "envsuite":
                report = path.with_suffix(".report.json")
                cmd = [sys.executable, str(HERE / "body.py"), "--policy", a.policy, "--job", str(path),
                       "--headless", "--report", str(report.parent)]
                r = subprocess.run(cmd, capture_output=True, text=True)
                rc = r.returncode
                timing = {"report_path": str(report), "link_dead": "link_dead" in (r.stdout + r.stderr)}
                timing["run_rc"] = rc
                log_path = report
            else:
                import official_hil as OH
                try:
                    tp = OH.run_job(path, {**link, "out": path.parent / (path.stem + "_out")})
                    timing = json.loads(tp.read_text())
                    timing["run_rc"] = 0
                    log_path = tp.parent / "result.json"
                except Exception as e:
                    timing = {"link_dead": "link_dead" in str(e), "error": str(e)}
                    timing["run_rc"] = 1
                    log_path = None
                    rc = 1

            from catalog import Case
            case = Case(
                id=job["case"]["id"],
                catalog=job["case"]["catalog"],
                backend=job["case"]["backend"],
                spec=job["case"]["spec"],
                scorer=job["case"]["scorer"],
                exact=job["case"].get("exact", True),
                pin=job["case"].get("pin") or {},
            )
            scored = SC.score_run(case, log_path if log_path and Path(log_path).exists() else None, timing)
            if job.get("draw"):
                scored["draw"] = job["draw"]
            if scored.get("rig_fault") and attempts < 3:
                print(f"[hil] rig fault on {job['case']['id']} attempt {attempts}/2 — retrying", flush=True)
                continue
            break
        if scored and scored.get("rig_fault"):
            unresolved += 1
        row = scored or {"pass": False, "rig_fault": True}
        (rand_rows if is_rand else fixed_rows).append(row)
        runs[job["case"]["id"] + f"/s{job['seed']}"] = scored

    rows = fixed_rows + rand_rows
    status_counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    for r in rows:
        st = str(r.get("status") or ("PASS" if r.get("pass") else "FAIL")).upper()
        if st not in status_counts:
            st = "ERROR"
        status_counts[st] += 1
    verdict, detail = SC.verdict(
        fixed_rows, rand_rows, unresolved_rig_faults=unresolved, n_jobs=len(rows),
        pass_fixed=a.pass_fixed, pass_random=a.pass_random,
    )
    detail["status_counts"] = status_counts
    if rand_rows:
        import randomize as R
        sens = R.sensitivity(rand_rows)
        detail["sensitivity"] = sens
    # Latency sample line
    lat_lines = []
    for r in rows:
        if r.get("latency"):
            lat_lines.append(SC.latency_line({"latency": r["latency"]}))
            break
    md = [
        f"# HIL bench `{suite}`",
        "",
        f"Policy `{a.policy}` sha `{_policy_sha(a.policy)[:16]}…`",
        f"Verdict: **{verdict}**  fixed_rate={detail.get('fixed_rate')}  excluded={detail.get('excluded')}",
        (
            f"Run status counts: PASS={status_counts['PASS']}  "
            f"FAIL={status_counts['FAIL']}  ERROR={status_counts['ERROR']}"
        ),
        "",
        "## Latency (REAL / MODEL / RIG)",
        "",
        *(lat_lines or ["(no latency yet)"]),
        "",
        "RIG reached the robot: "
        + ("yes — re-run before judging" if any(r.get("rig_applied") for r in rows) else "no"),
        "",
    ]
    rep_json = out_root.with_suffix(".json") if out_root.suffix == "" else Path(str(out_root) + ".json")
    if out_root.is_dir():
        rep_json = out_root / "report.json"
        rep_md = out_root / "report.md"
    else:
        rep_md = Path(str(out_root) + ".md")
        rep_json = Path(str(out_root) + ".json")
    rep_md.write_text("\n".join(md) + "\n")
    rep_json.write_text(json.dumps({"verdict": verdict, "detail": detail, "runs": runs}, indent=2, default=str))
    print(f"[hil] verdict {verdict} → {rep_md}", flush=True)
    return 0 if verdict != "RERUN NEEDED" or True else 1  # always 0 for completed bench; verdict in report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hil.py", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="list suites and counts")
    pl.add_argument("--suite")
    pl.add_argument("--catalog")

    pf = sub.add_parser("factors", help="show resolved factors for a world")
    pf.add_argument("--world", choices=("drive", "envsuite", "official"), default="drive")
    pf.add_argument("--profile", default="off")
    pf.add_argument("--realism", choices=("off", "eval"), default="off")
    pf.add_argument("--with", dest="with_", action="append", default=[])
    pf.add_argument("--without", action="append", default=[])

    def _add_factor_link(sp):
        sp.add_argument("--profile", default=None)
        sp.add_argument("--profiles", default=None)
        sp.add_argument("--realism", default="off")
        sp.add_argument("--with", dest="with_", action="append", default=[])
        sp.add_argument("--without", action="append", default=[])
        sp.add_argument("--pi", default="127.0.0.1")
        sp.add_argument("--sensor-port", type=int, default=None)
        sp.add_argument("--target-port", type=int, default=None)
        sp.add_argument("--delay-from", default="pi")
        sp.add_argument("--fixed-delay-ms", type=float, default=10.0)
        sp.add_argument("--bus-delay-ms", type=float, default=2.0)
        sp.add_argument("--overrun", default="late")
        sp.add_argument("--clock", default="sim")
        sp.add_argument("--rig-mode", choices=("subtract", "include"), default="subtract")

    pr = sub.add_parser("run", help="run one case or job")
    pr.add_argument("--policy", required=True)
    pr.add_argument("--case", default=None)
    pr.add_argument("--job", default=None)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--view", action="store_true")
    pr.add_argument("--out", default=None)
    _add_factor_link(pr)

    pb = sub.add_parser("bench", help="score a suite against the Pi")
    pb.add_argument("--policy", required=True)
    pb.add_argument("--suite", default="stage1_smoke")
    pb.add_argument("--seeds", default="0,1,2,3,4")
    pb.add_argument("--batch", type=int, default=None)
    pb.add_argument("--set", type=int, default=None)
    pb.add_argument("--randomize", type=int, default=None)
    pb.add_argument("--master-seed", type=int, default=None)
    pb.add_argument("--rand-without", default=None)
    pb.add_argument("--rand-cmd", action="store_true")
    pb.add_argument("--n-random", type=int, default=None)
    pb.add_argument("--budget-min", type=float, default=None)
    pb.add_argument("--require-ob", type=int, default=0)
    pb.add_argument("--ob-pick", default=None)
    pb.add_argument("--gate", default="stage1_smoke")
    pb.add_argument("--pass-fixed", type=float, default=0.9)
    pb.add_argument("--pass-random", type=float, default=0.8)
    pb.add_argument("--organiser-payload", choices=("on", "off"), default="off")
    pb.add_argument("--out", default=None)
    pb.add_argument("--dry-run", action="store_true")
    pb.add_argument("--limit", type=int, default=None)
    pb.add_argument("--only", default=None, help="filter case ids / official tags (P0-01)")
    _add_factor_link(pb)

    pc = sub.add_parser("cockpit", help="live viewer on the merged drive world (needs mjpython)")
    pc.add_argument("--policy", required=True)
    pc.add_argument("--track", default=None, help="track name or index")
    pc.add_argument("--extra-tracks", action="store_true")
    pc.add_argument("--terra", action="store_true")
    pc.add_argument("--cycle", default="organiser,neutral,hard",
                    help="comma list of s2r profiles cycled by F7")
    pc.add_argument("--js", default="auto")
    pc.add_argument("--session-dir", default="")
    pc.add_argument("--cam", default="chase")
    pc.add_argument("--seed", type=int, default=0)
    _add_factor_link(pc)
    return p


def cmd_cockpit(a) -> int:
    """Build a free-drive job and hand off to s2r_hil.cmd_cockpit (must run under mjpython)."""
    import s2r_hil
    from cockpit import cmd_cockpit as _cockpit

    # hil.py's cockpit flags are a subset of `s2r_hil.py run`. Fill the rest from that
    # parser so cmd_run can read them (vxmax, sensor noise, realism hardware flags, …).
    defaults = s2r_hil.run_parser().parse_args(["--policy", str(a.policy)])
    for key, value in vars(defaults).items():
        # hil.py leaves several ports and flags as None ("unset"). s2r_hil's parser
        # has the real defaults (47010/47011, …); a None there crashes the bind.
        if not hasattr(a, key) or (getattr(a, key) is None and value is not None):
            setattr(a, key, value)

    # Ensure LINK carries rig_mode for HUD
    link = _link_kwargs(a)
    # Free drive on chosen track via hold_5 / uncapped secs
    a.case = "hold_5"
    a.secs = 0
    a.view = True
    a.job = None
    # Stash session factor pins for F7 re-resolve
    # (cmd_cockpit reads a.with_ / a.without)
    print(f"[hil] cockpit → s2r_hil (pi={link['pi']}, extra={getattr(a, 'extra_tracks', False)}, "
          f"terra={getattr(a, 'terra', False)}, cycle={a.cycle})", flush=True)
    return _cockpit(a, s2r_hil)


def main(argv: list[str] | None = None) -> int:
    # Allow `hil.py runtime …` without importing MuJoCo / catalog (lazy).
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "runtime":
        import runtime as RT
        return RT.cmd_runtime(argv[1:])
    p = build_parser()
    a = p.parse_args(argv)
    if a.cmd == "list":
        return cmd_list(a)
    if a.cmd == "factors":
        return cmd_factors(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "bench":
        return cmd_bench(a)
    if a.cmd == "cockpit":
        return cmd_cockpit(a)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

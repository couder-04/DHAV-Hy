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


def execution_block(policy: str | Path, *, threads: int = 1, load_sim: str | None = None) -> dict[str, Any]:
    """What the Pi must be running for this job (checked against its handshake). load_sim is only in the block
    when the job pins it (a factor set or --with load_sim): a job that does not care runs on the brain as it is,
    and the report states what the Pi had."""
    out = {
        "policy_sha256": _policy_sha(policy),
        "deploy_sha": _deploy_sha(policy),
        "threads": int(threads),
    }
    if load_sim not in (None, ""):
        out["load_sim"] = str(load_sim)
    return out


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
    if getattr(a, "removed", False):
        return _list_removed(CAT, C)
    if getattr(a, "limits", False):
        import physical_limits as PL
        print("What the real robot can meet (physical_limits.py). Outside it = a stress run, never a verdict.")
        for name, val, src in PL.table():
            print(f"{name:<20} {val:>7g}  {src}")
        return 0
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
    removed, stress = CAT.out_of_catalog()
    unscored = sum(1 for c in C.values() if c.unscored and not c.stress)
    print(f"\nEvery suite above holds only cases the real robot can meet. Kept apart: {len(stress)} stress cases "
          f"(suite `stress`, official ones in `ob-stress`; need --allow-stress), {len(removed)} removed "
          f"(ideal worlds, duplicates), {unscored} unscored (stairs / drops: run and reported, in no pass rate). "
          "`hil.py list --removed` names each with its reason; `hil.py list --limits` prints the limits.")
    return 0


def _list_removed(CAT, C) -> int:
    removed, stress = CAT.out_of_catalog()
    print(f"REMOVED from the catalog ({len(removed)}): not a physical robot or a second copy of another case")
    for cid, why in sorted(removed.items()):
        print(f"  {cid}  --  {why}")
    print(f"\nSTRESS ({len(stress)}): the real robot cannot meet them. In no stage, not in the ladder, not in "
          "`everything`; run with --allow-stress, never a readiness verdict")
    for cid, why in sorted(stress.items()):
        print(f"  {cid}  --  {why}")
    uns = {cid: c.unscored for cid, c in C.items() if c.unscored and not c.stress}
    print(f"\nUNSCORED ({len(uns)}): run and reported, left out of every pass rate")
    for cid, why in sorted(uns.items()):
        print(f"  {cid}  --  {why}")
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
        "allow_emu": bool(getattr(a, "allow_emu", False)),
    }


def _resolve_job_factors(case, prof, realism, with_, without, *, allow_stress=False, strict=False) -> dict:
    """Factor values for one job and the PLAN that carries each one into the case's world.

    Two tables meet here. factor_registry (Part B) owns the physical ranges and the rule that a case which defines
    its own payload / push / ramp keeps it. factors.yaml owns where each factor lands in each world (a flag, an s2r
    override, a realism field, an event, the official world dict). A value that has no target in the case's world
    is NOT simulated, so it is taken out of `factors` and listed in `not_applied` with the reason: a job file never
    claims a factor the physics did not get. strict (one explicit case) turns that into an error.
    """
    import hil_factors as HF

    world = case.backend
    part_b, yaml_only = [], []
    not_applied: dict[str, str] = {}
    # A case built from an s2r profile's action delay (gate 6) already carries its command-to-torque delay as
    # the MODEL fixed delay. A second controller lag or CAN write on top would count the same wait twice.
    owns_delay = (case.spec or {}).get("model_fixed_delay_ms") is not None
    for tok in with_ or []:
        name = tok.split("=", 1)[0].strip()
        if owns_delay and name in OWNED_DELAY_FACTORS:
            if strict:
                raise HF.FactorError(f"{case.id} defines its own action delay (MODEL fixed "
                                     f"{float(case.spec['model_fixed_delay_ms']):g} ms); {name} would count it twice")
            not_applied[name] = (f"{case.id} defines its own action delay (MODEL fixed "
                                 f"{float(case.spec['model_fixed_delay_ms']):g} ms); the case keeps it")
            continue
        (part_b if name in HF.REGISTRY else yaml_only).append(tok)
    wo = [w.strip() for w in (without or [])]
    resolved = HF.resolve_part_b(
        with_=part_b,
        without=[w for w in wo if w == "model" or w in HF.REGISTRY],
        case_id=case.id,
        case_spec=case.spec,
        profile={},
        allow_stress=allow_stress,
    )
    notes = list(resolved.notes)
    for name in sorted(resolved.pinned - set(resolved.values)):
        not_applied[name] = f"{case.id} defines its own {name}; the case keeps it"

    values: dict[str, Any] = {}
    removed: list[str] = []
    if wo:
        fs = HF.resolve_world(world, str(prof), realism or "off", without=wo)
        values.update(fs.values)
        removed += list(fs.removed)
        notes += list(fs.notes)
    for tok in yaml_only:
        name = tok.split("=", 1)[0].strip()
        try:
            fs = HF.resolve_world(world, str(prof), realism or "off", with_=[tok])
        except HF.FactorError as e:
            # only "this world does not model it" is tolerated in a bench (a suite mixes worlds); an unknown
            # name, a double-counted delay or a missing profile is always a usage error
            if strict or "is not modelled in the" not in str(e):
                raise
            not_applied[name] = str(e)
            continue
        values.update(fs.values)
        notes += list(fs.notes)
    for name, val in resolved.values.items():
        f = HF.FACTORS.get(name)
        tgt = f.target(world) if f is not None else None
        if tgt is None:
            why = f"{name} is not modelled in the {world} world" + (f": {f.why}" if f is not None else "")
            if strict and name in resolved.pinned:
                raise HF.FactorError(why)
            not_applied[name] = why
            continue
        if tgt[0] == "s2r" and str(prof) in ("off", "None", ""):
            raise HF.FactorError(f"{name} needs an s2r profile; use --profile neutral (not off)")
        values[name] = val

    plan = HF.plan_for(HF.FactorSet(world=world, profile=str(prof), realism=str(realism or "off"),
                                    values=values, removed=removed, notes=notes))
    if owns_delay:
        import physical_limits as PL
        plan["flag"]["act_lag_ms"] = 0.0      # the run only tops the fixed delay up to the command-to-motor minimum
        fixed = float(case.spec["model_fixed_delay_ms"])
        lag = PL.controller_lag_ms(0.0, 0.0, fixed)
        notes.append(f"{case.id}: action delay is the case's MODEL fixed {fixed:g} ms"
                     + (f" + {lag:g} ms controller lag (a command reaches the motor no sooner than "
                        f"{PL.COMMAND_TO_MOTOR_MS:g} ms after it is sent)" if lag else "; no extra controller lag"))
    return {"values": values, "plan": plan, "pinned": sorted(resolved.pinned), "excluded": sorted(resolved.excluded),
            "notes": notes, "not_applied": not_applied, "draw": resolved.draw}


OWNED_DELAY_FACTORS = ("act_lag_ms", "can_write_ms")
ENVSUITE_OBS_DELAY_MS = 4.0     # body.py --obs-delay-ms default: the sensor age an envsuite run models


def _model_delays(job: dict, case) -> tuple[dict, float]:
    """(the MODEL delays the job would really apply, its fixed delay or 0): CAN write (or the case's fixed delay),
    controller lag (the factor, else the realism preset; the run raises it to the command-to-motor minimum) and
    sensor age (the factor, else the most the profile can draw once the run clips it to the delay cap).
    REAL Pi time is measured, not assumed."""
    import physical_limits as PL
    import realism as RZ

    link = job.get("link") or {}
    plan_flag = (job.get("plan") or {}).get("flag") or {}
    eff = {k: v for k, v in (job.get("factors") or {}).items() if k != "realism"}
    preset = RZ.PRESETS.get(str(job.get("realism") or "off"), RZ.OFF)
    eff.setdefault("act_lag_ms", plan_flag.get("act_lag_ms", preset.get("act_lag_ms", 0.0)))
    fixed = float(link.get("fixed_delay_ms") or 0.0) if link.get("delay_from") == "fixed" else 0.0
    if fixed:
        eff.pop("can_write_ms", None)          # the fixed delay stands for CAN write + motor frame
    else:
        eff.setdefault("can_write_ms", float(link.get("bus_delay_ms", 2.0) or 0.0))
    if case.backend == "drive":
        can = eff.get("can_write_ms", 0.0)
        cap = PL.sensor_age_cap_ms(can, PL.controller_lag_ms(eff["act_lag_ms"], can, fixed), fixed)
        eff.setdefault("obs_delay_ms",
                       min(PL._hi(PL.profile_ranges(str(job.get("profile"))) or {}, "obs_delay_ms"), cap))
    elif case.backend == "envsuite":
        eff.setdefault("obs_delay_ms", ENVSUITE_OBS_DELAY_MS)
    else:
        eff.setdefault("obs_delay_ms", 0.0)
    return eff, fixed


def _job_checks(job: dict, case) -> tuple[list[str], str]:
    """(reasons this job is a stress run, why it is an ideal-world run or '').

    The case's own stress reason, the s2r profile, and the MODEL delay the job would really apply (_model_delays,
    with the command-to-motor minimum). REAL Pi time is measured, not assumed, so it is not part of this sum."""
    import physical_limits as PL

    stress = [case.stress] if getattr(case, "stress", "") else []
    ideal = ""
    if case.backend == "drive":
        kind, why = PL.check_profile(job.get("profile"))
        if kind == "stress" and not any(why in s for s in stress):
            stress.append(why)
        elif kind == "ideal":
            ideal = why
    eff, fixed = _model_delays(job, case)
    for why in PL.check_factors(eff, fixed_delay_ms=fixed):
        if not any(why in s for s in stress):
            stress.append(why)
    return stress, ideal


def _build_one_job(case, *, policy, seed, profile, realism, with_, without, link, batch=None, set_id=None,
                   set_name=None, allow_stress=False, strict=False, organiser_payload=False) -> dict:
    pin = dict(getattr(case, "pin", None) or {})
    # only the drive world has s2r profiles; "organiser" is the same default `s2r_hil.py run` uses
    prof = (pin.get("profile", profile) or "organiser") if case.backend == "drive" else None
    seed = int(pin.get("seed", seed))
    link = dict(link or {})
    if (case.spec or {}).get("model_fixed_delay_ms") is not None:
        # gate 6: the profile's mean action delay becomes the MODEL fixed delay of this run (longer only when
        # the Pi's own compute + CAN write is: the robot cannot beat its own compute)
        link["delay_from"] = "fixed"
        link["fixed_delay_ms"] = float(case.spec["model_fixed_delay_ms"])
    # precedence: case spec > --with > factor set > Sobol draw (the caller orders with_ that way)
    res = _resolve_job_factors(case, prof, realism, with_, without, allow_stress=allow_stress, strict=strict)
    factors = dict(res["values"])
    if realism:
        factors["realism"] = realism
    load_sim = (res["plan"].get("pi") or {}).get("load_sim")
    job = {
        "case": {
            "id": case.id,
            "catalog": case.catalog,
            "backend": case.backend,
            "scorer": case.scorer,
            "spec": dict(case.spec),
            "exact": case.exact,
            "pin": pin,
            "stress": getattr(case, "stress", ""),
            "unscored": getattr(case, "unscored", ""),
        },
        "seed": seed,
        "profile": prof,
        "realism": realism,
        "batch": batch,
        "set_id": set_id,
        "set_name": set_name,
        "factors": factors,
        "plan": res["plan"],
        "not_applied": res["not_applied"],
        "pinned": res["pinned"],
        "excluded": res["excluded"],
        "draw": res["draw"],
        "link": link,
        "notes": res["notes"],
        "organiser_payload": bool(organiser_payload),
        "execution": execution_block(policy, load_sim=load_sim),
        "policy": str(policy),
    }
    job["stress"], job["ideal"] = _job_checks(job, case)
    if factors.get("act_lag_ms") is not None:
        import physical_limits as PL
        eff, fixed = _model_delays(job, case)
        lag = PL.controller_lag_ms(factors["act_lag_ms"], eff.get("can_write_ms", 0.0), fixed)
        if lag > float(factors["act_lag_ms"]) + 1e-9:
            job["notes"].append(f"act_lag_ms {float(factors['act_lag_ms']):g} runs as {lag:g}: a command reaches the "
                                f"motor no sooner than {PL.COMMAND_TO_MOTOR_MS:g} ms after it is sent")
    return job


def _count_by(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[it] = out.get(it, 0) + 1
    return out


def _lane_field(rows: list[dict], key: str, default: str) -> str:
    """One value of `key` across the lane's scored rows, or `default` when they do not have one.

    A lane answered by two brains has no single answer, and saying so beats picking one: the merge refuses a
    value it does not recognise, which is the right end for a lane whose brain changed under it."""
    seen = {str(r.get(key) or "") for r in rows if r.get("status") != "ERROR"}
    seen.discard("")
    if not seen:
        return default
    return next(iter(seen)) if len(seen) == 1 else "mixed:" + ",".join(sorted(s[:12] for s in seen))


def _refuse_stress(job: dict) -> str:
    return (f"{job['case']['id']} is a STRESS run, outside what the real robot can meet: "
            + "; ".join(job["stress"]) + ". Pass --allow-stress to run it; it is never a readiness verdict.")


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
        import hil_factors as HF
        try:
            job = _build_one_job(
                case,
                policy=a.policy,
                seed=a.seed or 0,
                profile=a.profile,
                realism=a.realism or "off",
                with_=a.with_,
                without=a.without,
                link=_link_kwargs(a),
                allow_stress=bool(getattr(a, "allow_stress", False)),
                strict=True,
            )
        except HF.FactorError as e:
            print(f"[hil] {e}", file=sys.stderr)
            return 2
        if job["stress"] and not getattr(a, "allow_stress", False):
            print(f"[hil] REFUSING: {_refuse_stress(job)}", file=sys.stderr)
            return 2
        for kind, why in (("STRESS", "; ".join(job["stress"])), ("IDEAL WORLD", job["ideal"]),
                          ("SCREENING", "--allow-emu: the brain may be a laptop replaying a board's timing card"
                                        if getattr(a, "allow_emu", False) else "")):
            if why:
                print(f"[hil] {kind} run, not a readiness result: {why}", flush=True)
        out = Path(a.out) if a.out else HERE.parents[1] / "runs" / "hil" / "jobs"
        out.mkdir(parents=True, exist_ok=True)
        job_path = out / f"{case.id.replace('/', '_').replace(':', '-')}_s{job['seed']}.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n")

    backend = job["case"].get("backend", "drive")
    link = job.get("link") or _link_kwargs(a)
    if backend == "drive":
        cmd = _drive_cmd(a.policy, job_path, link)
        if a.view:
            cmd.append("--view")
        return subprocess.call(cmd)
    if backend == "envsuite":
        cmd = _envsuite_cmd(a.policy, job_path, link, job_path.parent / (job_path.stem + "_out"))
        if a.view:
            cmd.remove("--headless")
        return subprocess.call(cmd)
    if backend == "official":
        import official_hil as OH
        OH.run_job(job_path, {**link, "out": a.out})
        return 0
    print(f"unknown backend {backend!r}", file=sys.stderr)
    return 2


def _drive_cmd(policy, job_path, link: dict) -> list[str]:
    cmd = [sys.executable, str(HERE / "s2r_hil.py"), "run", "--policy", str(policy), "--job", str(job_path)]
    for k in ("pi", "sensor_port", "target_port", "clock", "delay_from", "bus_delay_ms", "fixed_delay_ms",
              "overrun"):
        if link.get(k) is not None:
            cmd += [f"--{k.replace('_', '-')}", str(link[k])]
    if link.get("allow_emu"):
        cmd.append("--allow-emu")
    return cmd


def _envsuite_cmd(policy, job_path, link: dict, out_dir) -> list[str]:
    """body.py on the same link as the drive world: the lane's Pi and ports, the same delay source and clock.
    Each job gets its own report folder (report.json, latency.csv), so one run never overwrites another."""
    cmd = [sys.executable, str(HERE / "body.py"), "--policy", str(policy), "--job", str(job_path), "--headless",
           "--report", str(out_dir)]
    for k in ("pi", "sensor_port", "target_port", "clock", "delay_from", "bus_delay_ms", "fixed_delay_ms",
              "overrun"):
        if link.get(k) is not None:
            cmd += [f"--{k.replace('_', '-')}", str(link[k])]
    return cmd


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
    import lanes as LN
    import scoring as SC

    C = CAT.load(11.0, 4.0)
    S = CAT.suites(C)
    suite = a.suite or "stage1_smoke"

    # --jobs-file: a hand-picked bench, one lane per board. The lane is never implied (P0-1): without it every
    # board would run every row, which is three copies of the bench, not a three-way split.
    bench = lane = lane_rows = None
    if getattr(a, "jobs_file", None):
        try:
            bench = LN.load_jobs_file(a.jobs_file)
            if not getattr(a, "lane", None):
                raise LN.LaneError(
                    f"--jobs-file needs --lane ({'|'.join(bench['lanes'])}): without it this board would run "
                    f"all {len(bench['rows'])} jobs instead of its share")
            lane = str(a.lane).strip().upper()
            lane_rows = LN.rows_for_lane(bench, lane)
            if not a.out:
                raise LN.LaneError("--lane needs its own --out: two lanes must never write one directory")
            unknown = sorted({r["case"] for r in bench["rows"] if r["case"] not in C})
            if unknown:
                raise LN.LaneError(f"{bench['path']}: unknown case(s) {unknown[:4]}")
        except LN.LaneError as e:
            print(f"[hil] REFUSING: {e}", file=sys.stderr)
            return 2
        suite = bench["name"]
    elif getattr(a, "lane", None):
        print("[hil] REFUSING: --lane only applies to --jobs-file (a sharded suite uses --shard k/n)",
              file=sys.stderr)
        return 2

    if bench is None and suite not in S and suite != "everything":
        print(f"unknown suite {suite!r}; try hil.py list", file=sys.stderr)
        return 2

    import factor_sets as FS
    import hil_factors as HF

    allow_stress = bool(getattr(a, "allow_stress", False))
    seeds = [int(x) for x in (a.seeds or "0,1,2,3,4").split(",") if x != ""]
    profiles = [p for p in (a.profiles or a.profile or "organiser").split(",") if p]
    gate = a.gate if a.gate is not None else "stage1_smoke"

    # --set N: one named factor set. --batch B: the ten sets of batch B. --batch stage: the batch that belongs
    # to the stage being run (factor_sets.STAGE_BATCH). Neither: the suite as it is, no factor set.
    sets: list[tuple | None] = [None]
    stage_of: dict[str, str] = {}            # --batch stage on the ladder: each case takes its own stage's batch
    if bench is not None and (getattr(a, "set", None) is not None
                              or getattr(a, "batch", None) not in (None, "", "none", "0", 0)):
        print("[hil] REFUSING: --jobs-file already names a factor set per job; drop --batch / --set",
              file=sys.stderr)
        return 2
    try:
        if bench is not None:
            sets = [None]
        elif getattr(a, "set", None) is not None:
            sets = [FS.get_set(int(a.set))]
        elif getattr(a, "batch", None) not in (None, "", "none", "0", 0):
            if str(a.batch) == "stage":
                if suite == "ladder":
                    stage_of = {cid: st for st, ids in CAT.stage_membership().items() for cid in ids}
                elif suite in FS.STAGE_BATCH:
                    sets = list(FS.batch_sets(FS.STAGE_BATCH[suite]))
                else:
                    print(f"[hil] --batch stage needs a stage suite or the ladder; got {suite!r}", file=sys.stderr)
                    return 2
            else:
                sets = list(FS.batch_sets(int(a.batch)))
    except (KeyError, ValueError) as e:
        print(f"[hil] unknown factor set / batch: {e}", file=sys.stderr)
        return 2

    def _sets_for(cid: str) -> list:
        if stage_of:
            return list(FS.batch_sets(FS.STAGE_BATCH[stage_of[cid]])) if cid in stage_of else [None]
        return sets

    def _batch_of(fs_row) -> int | None:
        if fs_row is None:
            return None
        return next((b for b, rows in FS.BATCHES.items() if any(r[0] == fs_row[0] for r in rows)), None)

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
                f"(P0-06; run: hil.py runtime pi … --threads-sweep 1  or use --gate off)",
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

    case_ids = [r["case"] for r in lane_rows] if bench is not None else list(S[suite])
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

    # --require-ob K: append K official cases (--ob-pick tags, else the quick list). Independent of the suite's
    # factor sets and of --randomize: an official case runs the organisers' package as it is.
    ob_ids: list[str] = []
    if int(getattr(a, "require_ob", 0) or 0) > 0:
        picks = [t.strip() for t in str(a.ob_pick or "").split(",") if t.strip()]
        pool_ob = [f"ob/{t}" for t in picks] if picks else list(S.get("ob-quick") or [])
        missing = [c for c in pool_ob if c not in C]
        if missing:
            print(f"[hil] --ob-pick: unknown official case(s) {missing}", file=sys.stderr)
            return 2
        ob_ids = [c for c in pool_ob if c not in case_ids][: int(a.require_ob)]
        if len(ob_ids) < int(a.require_ob):
            print(f"[hil] --require-ob {a.require_ob}: only {len(ob_ids)} official case(s) to add", file=sys.stderr)
            return 2

    # Expand case × factor set × profile × seed (pin overrides). Only the drive world has profiles.
    jobs_plan: list[tuple[str, str | None, int, dict | None, tuple | None]] = []
    if bench is not None:
        # One row of the jobs file = one job: the row names the case, its factor set and its seed. The rows of
        # the other lanes are not expanded here at all, so this board cannot run them by accident.
        try:
            for r in lane_rows:
                case = C[r["case"]]
                pin = case.pin or {}
                prof = pin.get("profile", profiles[0] if case.backend == "drive" else None)
                jobs_plan.append((r["case"], prof, int(pin.get("seed", r["seed"])), None,
                                  FS.get_set(int(r["set_id"]))))
        except KeyError as e:
            print(f"[hil] REFUSING: {bench['path']} names an unknown factor set ({e})", file=sys.stderr)
            return 2
    else:
        for cid in case_ids:
            case = C[cid]
            pin = case.pin or {}
            for fs_row in _sets_for(cid):
                for prof in (profiles if case.backend == "drive" else [None]):
                    p = pin.get("profile", prof)
                    for seed in seeds:
                        s = int(pin.get("seed", seed))
                        jobs_plan.append((cid, p, s, None, fs_row))
    for cid in ob_ids:
        jobs_plan.append((cid, None, seeds[0] if seeds else 0, None, None))
    # Deduplicate identical (case, set, profile, seed) when pin fixes seed across seed list
    seen = set()
    uniq = []
    for t in jobs_plan:
        key = (t[0], t[1], t[2], t[4][0] if t[4] else None)
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    jobs_plan = uniq

    # --shard k/n (farm lanes): parsed here, applied once every job is built (see below). With a jobs file the
    # lane IS the shard; a second split would drop two thirds of the lane's own rows.
    shard = getattr(a, "shard", None)
    shard_k, shard_n = 0, 1
    if shard and bench is not None:
        print("[hil] REFUSING: --jobs-file splits by --lane; --shard would cut the lane again", file=sys.stderr)
        return 2
    if shard:
        try:
            k_str, n_str = str(shard).split("/", 1)
            shard_k, shard_n = int(k_str), int(n_str)
        except ValueError:
            print(f"[hil] --shard must be k/n (e.g. 0/3); got {shard!r}", file=sys.stderr)
            return 2
        if shard_n < 1 or not (0 <= shard_k < shard_n):
            print(f"[hil] --shard k/n needs n>=1 and 0<=k<n; got {shard!r}", file=sys.stderr)
            return 2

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
            prof = (profiles[0] if profiles else "organiser") if C[cid].backend == "drive" else None
            jobs_plan.append((cid, prof, int(d["seed"]), d, None))
        print(f"[hil] randomize {n_rand} valid Sobol episodes (master_seed={master})", flush=True)

    out_root = Path(a.out or (XT / "runs" / "hil_bench" / time.strftime("%Y%m%d_%H%M%S")))
    out_root.mkdir(parents=True, exist_ok=True)
    # Jobs under <out>/<name>_jobs/ so tmp_path.glob("*_jobs/*.json") finds them.
    jobs_dir = out_root / f"{out_root.name}_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    link = _link_kwargs(a)

    # Which brain this lane will be answered by. Learned once, before any job, because a lane keyed on a board
    # must not resume from rows a replayed card produced (or from another card). The handshake is run_id 0, so
    # it never steps the policy or the sensor RNG.
    #
    # Not a gate: a board that does not answer here is a link that may still come back, and ending the lane on
    # it would turn P0-3's resumable INTERRUPTED into a usage error. The run itself refuses what it must. The
    # cost of an unanswered probe is this wait, so keep it short.
    lane_rig, lane_card = "pi", ""
    if not a.dry_run and (bench is not None or getattr(a, "allow_emu", False)):
        import preflight as PF
        probe = PF.probe_pi(str(link.get("pi")), int(link["target_port"]), int(link["sensor_port"]),
                            timeout_s=min(20.0, float(os.environ.get("HIL_PI_WAIT_S", 20.0))))
        if probe.get("policy_sha256"):
            lane_rig, lane_card = str(probe.get("rig") or "pi"), str(probe.get("card_sha256") or "")
            print(f"[hil] brain {probe.get('brain_machine') or '?'} "
                  f"(py {probe.get('brain_python') or '?'}, torch {probe.get('brain_torch') or '?'}, "
                  f"rig {lane_rig}" + (f", card {lane_card[:12]}…" if lane_card else "") + ")", flush=True)
        else:
            print(f"[hil] note: no handshake from {link.get('pi')}:{link.get('sensor_port')} yet "
                  f"({probe.get('error') or 'no answer'}); the jobs will say whether it comes back", flush=True)

    # The lane's claim on this directory (P0-2) and the stamp every lane is merged on (P1-6/7, P2-12).
    stamp: dict[str, Any] = {}
    shard_label = str(getattr(a, "shard", None) or "")
    if bench is not None:
        shard_label = LN.lane_shard(lane, bench)
        pol_sha, dep_sha = _policy_sha(a.policy), _deploy_sha(a.policy)
        exp_id = str(getattr(a, "experiment_id", "") or "") or LN.experiment_id(
            bench["name"], jobs_sha=bench["sha256"], policy_sha=pol_sha)
        code_sha = LN.git_sha(XT)
        stamp = LN.build_stamp(
            experiment_id=exp_id, lane=lane, bench_name=bench["name"], jobs_sha=bench["sha256"],
            policy=str(a.policy), policy_sha=pol_sha, deploy_sha=dep_sha, code_sha=code_sha,
            code_dirty=LN.git_dirty(XT), pi=f"{link.get('pi')}:{link.get('target_port')}",
            n_jobs=len(lane_rows), rig=lane_rig, card_sha=lane_card,
        )
        try:
            stamp = LN.claim_dir(out_root, stamp, fresh=bool(getattr(a, "fresh", False)))
        except LN.LaneError as e:
            print(f"[hil] REFUSING: {e}", file=sys.stderr)
            return 2
        LN.write_experiment(out_root, stamp)
        est = LN.wall_minutes(lane_rows, C, bench["wall_factor"])
        print(f"[hil] lane {lane} of {bench['name']} ({shard_label}): {len(lane_rows)} jobs, "
              f"≈{est:.1f} min at the assumed wall factor {bench['wall_factor']:g} (an estimate, not a budget)",
              flush=True)
        print(f"[hil] experiment {stamp['experiment_id']}  jobs-file sha {bench['sha256'][:12]}…  "
              f"code {(code_sha or 'not a checkout')[:12]}" + ("  (UNCOMMITTED CHANGES)" if stamp["code_dirty"] else ""),
              flush=True)

    # Build every job first: a factor the robot cannot have is a usage error before anything runs, and a job
    # outside physical_limits (a stress case, an ideal profile) is left out unless --allow-stress asks for it.
    built: list[tuple[dict, bool, str]] = []
    skipped: list[dict] = []
    for cid, prof, seed, draw, fs_row in jobs_plan:
        user_with = list(a.with_ or [])
        without = list(a.without or [])
        case = C[cid]
        realism_name = a.realism          # None = not given: the factor set's own realism, else off
        set_with: list[str] = []
        official_plain = case.backend == "official" and cid in ob_ids
        if official_plain:
            user_with, without, fs_row = [], [], None
        if fs_row is not None:
            _sid, _sname, set_with, set_without, set_realism = fs_row
            # the set fills in what the caller left open; --with / --without of the caller still win
            pinned = {t.split("=", 1)[0].strip() for t in user_with}
            set_with = [t for t in set_with if t.split("=", 1)[0].strip() not in pinned
                        and t.split("=", 1)[0].strip() not in without]
            without = [w for w in set_without if w not in pinned] + without
            if realism_name is None:
                realism_name = set_realism
        spec_override = None
        draw_with: list[str] = []
        if draw:
            pinned = {t.split("=", 1)[0].strip() for t in user_with}
            draw_with = [t for t in (draw.get("with") or []) if t.split("=", 1)[0].strip() not in pinned]
            if draw.get("cmd_scale", 1.0) != 1.0 or draw.get("time_scale", 1.0) != 1.0:
                import randomize as R
                spec_override = R.apply_cmd_scale(
                    dict(case.spec), float(draw["cmd_scale"]), float(draw["time_scale"]),
                )
        try:
            job = _build_one_job(
                case,
                policy=a.policy,
                seed=seed,
                profile=prof,
                realism=realism_name or "off",
                # later tokens win inside the resolver: Sobol draw < factor set < the caller's --with
                with_=draw_with + set_with + user_with,
                without=without,
                link=link,
                batch=_batch_of(fs_row),
                set_id=fs_row[0] if fs_row else None,
                set_name=fs_row[1] if fs_row else None,
                allow_stress=allow_stress,
                organiser_payload=getattr(a, "organiser_payload", "off") == "on",
            )
        except HF.FactorError as e:
            print(f"[hil] {cid}" + (f" set {fs_row[0]:02d} {fs_row[1]}" if fs_row else "") + f": {e}",
                  file=sys.stderr)
            return 2
        if draw:
            job["draw"] = draw
            job["qmc"] = draw.get("qmc")
            job["qmc_index"] = draw.get("qmc_index")
            job["cmd_scale"] = draw.get("cmd_scale", 1.0)
            job["time_scale"] = draw.get("time_scale", 1.0)
        if spec_override is not None:
            job["case"]["spec"] = spec_override
        stem = (cid.replace("/", "_").replace(":", "-") + (f"_p{job['profile']}" if job["profile"] else "")
                + f"_s{job['seed']}" + (f"_set{fs_row[0]:02d}" if fs_row else "")
                + (f"_r{int(draw.get('i', 0)):03d}" if draw else ""))
        why_out = "; ".join(job["stress"]) or job["ideal"]
        if why_out and not allow_stress:
            skipped.append({"id": cid, "job": stem, "kind": "stress" if job["stress"] else "ideal", "why": why_out})
            continue
        built.append((job, bool(draw), stem))

    if skipped:
        n_st = sum(1 for s in skipped if s["kind"] == "stress")
        print(f"[hil] left out {len(skipped)} run(s) the real robot cannot meet "
              f"({n_st} stress, {len(skipped) - n_st} ideal-world); --allow-stress runs them as a diagnostic:",
              flush=True)
        for why, n in sorted(_count_by(s["why"] for s in skipped).items(), key=lambda kv: -kv[1])[:8]:
            print(f"[hil]   {n:>4} x {why}", flush=True)
    if not built:
        print(f"[hil] nothing to run in suite {suite!r}"
              + (" (every run is a stress run; pass --allow-stress)" if skipped else ""), file=sys.stderr)
        return 2

    # --shard k/n: farm lanes. Keep every n-th job so N Pis split one bench into disjoint slices (lane k runs
    # indices i where i % n == k). Every lane must be given the same suite / seeds / batch / --with, or the
    # slices are not one bench. Applied to the full job list: fixed runs, factor sets and Sobol draws alike.
    n_all = len(built)
    if shard:
        built = [t for i, t in enumerate(built) if i % shard_n == shard_k]
        print(f"[hil] shard {shard_k}/{shard_n}: {len(built)} of {n_all} runs", flush=True)

    wall = _estimate_wall_s([j["case"]["id"] for j, _, _ in built], C)
    n_not = sum(1 for j, _, _ in built if j.get("not_applied"))
    seeds_shown = sorted({int(r["seed"]) for r in lane_rows}) if bench is not None else seeds
    print(f"[hil] {len(built)} runs  suite={suite}  profiles={profiles}  seeds={seeds_shown}  "
          + (f"factor sets={len({j['set_id'] for j, _, _ in built if j['set_id']})}  " if any(
              j["set_id"] for j, _, _ in built) else "")
          + f"wall≈{wall / 60.0:.1f} min", flush=True)
    if n_not:
        print(f"[hil] {n_not} run(s) carry a factor their world does not model; each job file lists it under "
              "not_applied (it is not simulated and not claimed)", flush=True)

    written = []
    for i, (job, is_rand, stem) in enumerate(built):
        # the index is the job's place in the WHOLE bench, so shard files from different lanes never collide
        idx = i * shard_n + shard_k if shard else i
        path = jobs_dir / f"{idx:04d}_{stem}.json"
        path.write_text(json.dumps(job, indent=2) + "\n")
        written.append((path, is_rand))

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
        gate_args.only = None
        gate_args.require_ob = 0
        gate_args.randomize = None
        gate_args.budget_min = None
        gate_args.shard = None
        gate_args.allow_stress = False
        gate_args.out = str(out_root) + "_gate"
        gate_args.dry_run = False
        rc = cmd_bench(gate_args)
        if rc != 0:
            print("[hil] gate failed — aborting full bench", file=sys.stderr)
            return rc

    from catalog import Case

    rows: list[dict] = []
    unresolved = 0
    started_at, t_first = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    interrupted: dict | None = None     # P0-3: the lane stopped on a link the rig could not bring back
    dead_streak = 0                     # consecutive jobs that could not reach the board at all
    resumed = 0
    pol_sha_run = _policy_sha(a.policy)
    for n_done, (path, is_rand) in enumerate(written, 1):
        job = json.loads(path.read_text())
        jlink = job.get("link") or link
        backend = job["case"]["backend"]
        # P0-4: a job that already produced a scored result under this policy is not run again. Restarting an
        # interrupted lane costs only the jobs that never finished.
        if not getattr(a, "fresh", False):
            prev = LN.load_done(path, pol_sha_run, rig=lane_rig, card_sha=lane_card)
            if prev is not None:
                prev = dict(prev, resumed=True)
                rows.append(prev)
                resumed += 1
                print(f"[hil] {n_done}/{len(written)} {path.stem}: {prev.get('status')} (already done, kept)",
                      flush=True)
                continue
        case = Case(
            id=job["case"]["id"],
            catalog=job["case"]["catalog"],
            backend=backend,
            spec=job["case"]["spec"],
            scorer=job["case"]["scorer"],
            exact=job["case"].get("exact", True),
            pin=job["case"].get("pin") or {},
            stress=job["case"].get("stress", ""),
            unscored=job["case"].get("unscored", ""),
        )
        scored = None
        timing: dict[str, Any] = {}
        for attempt in range(1, RIG_ATTEMPTS + 1):
            timing_path = path.with_suffix(".timing.json")
            log_path = path.with_suffix(".npz")
            if backend == "drive":
                cmd = _drive_cmd(a.policy, path, jlink) + ["--log", str(log_path), "--timing", str(timing_path)]
                r = subprocess.run(cmd, capture_output=True, text=True)
                _write_job_log(path, attempt, cmd, r)
                timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"pi": {}}
                timing["run_rc"] = r.returncode
                # "no answer from the Pi" is the board never answering the handshake: the same dead link as
                # link_dead, only before the first step instead of during the run.
                if r.returncode != 0 and ("link_dead" in (r.stdout + r.stderr)
                                          or "no answer from the Pi" in (r.stdout + r.stderr)):
                    timing["link_dead"] = True
                elif r.returncode != 0 or not Path(log_path).exists():
                    # Without this a drive run that dies is scored ERROR (missing_npz) and nothing says why:
                    # its output went to the pipe and was dropped. Keep the tail on the row.
                    timing["error"] = (r.stderr or r.stdout or "")[-400:]
            elif backend == "envsuite":
                out_dir = path.parent / (path.stem + "_out")
                report = out_dir / "report.json"
                if report.exists():
                    report.unlink()                      # never score a previous attempt's report
                cmd = _envsuite_cmd(a.policy, path, jlink, out_dir)
                r = subprocess.run(cmd, capture_output=True, text=True)
                _write_job_log(path, attempt, cmd, r)
                timing = {"report_path": str(report), "run_rc": r.returncode}
                if "link_dead" in (r.stdout + r.stderr) or (r.returncode != 0 and "no answer from" in r.stdout):
                    timing["link_dead"] = True
                elif r.returncode != 0:
                    timing["error"] = (r.stderr or r.stdout)[-400:]
                log_path = report
            else:
                import official_hil as OH
                try:
                    tp = OH.run_job(path, {**jlink, "out": path.parent / (path.stem + "_out")})
                    timing = json.loads(tp.read_text())
                    timing["run_rc"] = 0
                    log_path = tp.parent / "result.json"
                except Exception as e:
                    # the runner raised before grading: not a result of the policy (scored ERROR, re-run asked)
                    import traceback
                    timing = {"link_dead": "link_dead" in str(e) or "no answer from the Pi" in str(e),
                              "error": f"{type(e).__name__}: {e}", "run_rc": 1}
                    log_path = None
                    _write_job_log(path, attempt, ["official_hil.run_job", str(path)], None,
                                   text=traceback.format_exc())
            scored = SC.score_run(case, log_path if log_path and Path(log_path).exists() else None, timing)
            if timing.get("error") and not scored.get("pass"):
                scored["error"] = str(timing["error"])[-400:]
            if scored.get("rig_fault") and attempt < RIG_ATTEMPTS:
                print(f"[hil] rig fault on {case.id} (attempt {attempt}/{RIG_ATTEMPTS}) — retrying", flush=True)
                continue
            break
        row = scored or {"id": case.id, "pass": False, "rig_fault": True, "status": "ERROR"}
        if row.get("rig_fault"):
            unresolved += 1
        if row.get("status") == "ERROR" and row.get("error"):
            print(f"[hil]   error: {str(row['error'])[-300:]}", flush=True)
        # Which brain answered is the run's own report, not the job's: a lane pointed at a board can still be
        # answered by an emulator, and that is what decides whether this row can carry a readiness verdict.
        row.update(job=path.stem, backend=backend, seed=job.get("seed"), profile=job.get("profile"),
                   set_id=job.get("set_id"), set_name=job.get("set_name"), is_rand=bool(is_rand),
                   stress="; ".join(job.get("stress") or []), ideal=job.get("ideal") or "",
                   not_applied=job.get("not_applied") or {}, lane=shard_label,
                   rig=str(timing.get("rig") or "pi"), card_sha=str(timing.get("brain_card_sha") or ""),
                   pi=f"{jlink.get('pi')}:{jlink.get('target_port')}")
        if job.get("draw"):
            row["draw"] = job["draw"]
        rows.append(row)
        print(f"[hil] {n_done}/{len(written)} {path.stem}: {row.get('status')}"
              + (f" ({row.get('reason')})" if row.get("reason") not in (None, "", "ok") else "")
              + (" [unscored]" if row.get("unscored") else ""), flush=True)
        if not row.get("rig_fault") and row.get("status") != "ERROR":
            LN.save_done(path, row, policy_sha=pol_sha_run,
                         experiment_id=str(stamp.get("experiment_id") or ""),
                         log_path=log_path if log_path and Path(log_path).exists() else None,
                         timing_path=timing_path if Path(timing_path).exists() else None,
                         rig=str(row.get("rig") or "pi"), card_sha=str(row.get("card_sha") or ""))
        # P0-3: a Pi that is still unreachable after the retries ends the lane. Walking on would spend the rest
        # of the bench scoring ERROR rows against a board that is not there. One such job is not enough: on a
        # busy laptop a handshake can time out while the brain is merely late, and killing a bench for that
        # costs more than the job. Two jobs in a row — six attempts — is a board that is gone.
        dead_streak = dead_streak + 1 if (timing.get("link_dead") and row.get("rig_fault")) else 0
        if dead_streak >= DEAD_JOBS_TO_STOP:
            interrupted = {"job": path.stem, "case": case.id, "after": n_done, "of": len(written),
                           "why": f"{dead_streak} job(s) in a row link_dead after {RIG_ATTEMPTS} attempts each "
                                  f"(Pi {jlink.get('pi')}:{jlink.get('target_port')})"}
            print(f"[hil] STOPPING the lane: {interrupted['why']}. {len(written) - n_done} job(s) not run; "
                  f"re-run the same command to resume from here.", file=sys.stderr, flush=True)
            break

    meta = {"suite": suite, "policy": str(a.policy), "policy_sha256": _policy_sha(a.policy),
            "shard": shard_label, "pass_fixed": a.pass_fixed, "pass_random": a.pass_random,
            "skipped": skipped, "allow_stress": allow_stress,
            "started_at": started_at, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "wall_s": round(time.time() - t_first, 1), "n_jobs_planned": len(written),
            "n_jobs_run": len(rows), "n_resumed": resumed,
            # What answered this lane, so a merge can refuse mixing a board's lane with a replayed one. Taken
            # from the scored rows, not from the opening probe: the rows are what the report rests on, and a
            # brain that only came up after the probe would otherwise be recorded as the wrong one.
            "rig": _lane_field(rows, "rig", lane_rig), "card_sha": _lane_field(rows, "card_sha", lane_card)}
    if interrupted:
        meta["interrupted"] = interrupted
    if bench is not None:
        meta.update({k: stamp.get(k) for k in ("experiment_id", "lane", "bench", "jobs_sha256", "code_sha",
                                               "code_dirty", "rig", "card_sha")})
        meta["wall_estimate_min"] = round(LN.wall_minutes(lane_rows, C, bench["wall_factor"]), 1)
        meta["manifest"] = [f"{r['case']}|set{r['set_id']}|s{r['seed']}" for r in lane_rows]
    verdict, _detail = write_report(out_root, rows, meta, unresolved=unresolved)
    if bench is not None:
        print(f"[hil] lane {lane} wall {meta['wall_s'] / 60.0:.1f} min measured "
              f"(estimate was {meta['wall_estimate_min']:.1f} min at factor {bench['wall_factor']:g}"
              + (f", {resumed} job(s) kept from an earlier run" if resumed else "") + ")", flush=True)
    return VERDICT_RC.get(verdict, 1)


RIG_ATTEMPTS = 3
# How many consecutive jobs may fail to reach the board before the lane stops (P0-3). Each has already had
# RIG_ATTEMPTS tries, so two is six attempts: a hiccup survives, a board that was unplugged does not.
DEAD_JOBS_TO_STOP = 2
# what `hil.py bench` exits with: scripts and the farm read the verdict from it, the smoke gate depends on it.
# INTERRUPTED is a lane that stopped on a dead link: like RERUN NEEDED it is not a result of the policy.
VERDICT_RC = {"PASS": 0, "NOT SCORED": 0, "FAIL": 1, "RERUN NEEDED": 3, "INTERRUPTED": 3}


def _write_job_log(job_path: Path, attempt: int, cmd: list[str], r, *, text: str = "") -> None:
    """Everything a job's runner printed, per attempt (P2-11). The row keeps 400 characters; the fault that
    ended a lane is usually longer than that, and by then the pipe is gone."""
    body = text if r is None else ((r.stdout or "") + (r.stderr or ""))
    head = (f"\n===== attempt {attempt} =====\n$ {' '.join(str(c) for c in cmd)}\n"
            + ("" if r is None else f"rc={r.returncode}\n"))
    try:
        with open(job_path.with_suffix(".log"), "a") as f:
            f.write(head + body + "\n")
            f.flush()
    except OSError:
        pass


def _latency_table(rows: list[dict]) -> list[str]:
    """REAL / MODEL / RIG for every run (workspace latency rule): one line each, then the bench totals."""
    import scoring as SC

    out: list[str] = []
    have = [r for r in rows if isinstance(r.get("latency"), dict) and r["latency"].get("mean_ms")]
    if not have:
        return ["(no latency data: no run answered a tick)"]

    def _parts(lat: dict) -> tuple[float, float, float, float, float]:
        m = lat.get("mean_ms") or {}
        parts = lat.get("model_parts_ms") or {}
        model = float(sum(float(v) for v in parts.values())) if parts else float(m.get("model", 0.0))
        c, io, rig = float(m.get("pi_compute", 0.0)), float(m.get("pi_io", 0.0)), float(m.get("rig", 0.0))
        return c, io, model, rig, float(lat.get("applied_mean_ms", c + io + model + rig))

    n = len(have)
    tot = [sum(_parts(r["latency"])[k] for r in have) / n for k in range(5)]
    applied_rig = [r for r in have if r.get("rig_applied")]
    out.append(f"All {n} run(s) with timing: applied mean {tot[4]:.1f} ms = REAL {tot[0] + tot[1]:.1f} "
               f"(compute {tot[0]:.1f} + Pi I/O {tot[1]:.1f}) + MODEL {tot[2]:.1f} + RIG {tot[3]:.1f}")
    lanes = sorted({str(r.get("lane") or "") for r in have})
    if len(lanes) > 1:
        # a farm: each lane is its own Pi, so REAL is reported per board, never averaged away
        for lane in lanes:
            rs = [r for r in have if str(r.get("lane") or "") == lane]
            t = [sum(_parts(r["latency"])[k] for r in rs) / len(rs) for k in range(5)]
            out.append(f"- lane {lane} ({rs[0].get('pi')}, {len(rs)} runs): applied mean {t[4]:.1f} ms = REAL "
                       f"{t[0] + t[1]:.1f} (compute {t[0]:.1f} + Pi I/O {t[1]:.1f}) + MODEL {t[2]:.1f} + RIG {t[3]:.1f}")
    out.append("")
    out.append("REAL is measured on the Pi and the robot has it too. MODEL is assumed robot hardware (CAN write, "
               "motor frame, controller lag, sensor age): an assumption until calibrated on the robot. RIG is this "
               "bench only (Ethernet hop, Mac scheduling) and must stay out of the simulated robot.")
    out.append("")
    out.append("RIG reached the robot: " + (
        f"yes, in {len(applied_rig)} run(s) — those runs understate the policy; re-run before judging, "
        "never count them against it" if applied_rig else "no"))
    out.append("")
    out.append("Per run:")
    out.append("")
    for r in rows:
        if isinstance(r.get("latency"), dict) and r["latency"].get("mean_ms"):
            out.append(f"- `{r.get('job')}`: {SC.latency_line({'latency': r['latency']})}")
        else:
            out.append(f"- `{r.get('job')}`: no timing ({r.get('reason') or 'run did not answer'})")
    return out


def write_report(out_root: Path, rows: list[dict], meta: dict, *, unresolved: int = 0) -> tuple[str, dict]:
    """Verdict + report.md + report.json for a list of scored rows (one bench, or the lanes of a farm merged)."""
    import scoring as SC

    out_root = Path(out_root)
    fixed_rows = [r for r in rows if not r.get("is_rand")]
    rand_rows = [r for r in rows if r.get("is_rand")]
    status_counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    for r in rows:
        st = str(r.get("status") or ("PASS" if r.get("pass") else "FAIL")).upper()
        status_counts[st if st in status_counts else "ERROR"] += 1
    verdict, detail = SC.verdict(
        fixed_rows, rand_rows, unresolved_rig_faults=unresolved, n_jobs=len(rows),
        pass_fixed=float(meta.get("pass_fixed", 0.9)), pass_random=float(meta.get("pass_random", 0.8)),
    )
    if verdict == "PASS" and detail["fixed_n"] + detail["rand_n"] == 0:
        verdict = "NOT SCORED"            # nothing countable ran (only unscored cases): not a pass
    missing_shards = list(meta.get("missing_shards") or [])
    if missing_shards:
        # a --partial merge: some lanes of the bench are not in it, so whatever the rest scored is not the bench
        detail["scores_of_the_lanes_present"] = verdict
        detail["missing_shards"] = missing_shards
        detail["partial"] = True
        verdict = "RERUN NEEDED"
    missing_jobs = list(meta.get("missing_jobs") or [])
    if missing_jobs:
        # the manifest names jobs no lane reported: the bench is not complete, whatever the rest scored
        detail.setdefault("scores_of_the_lanes_present", verdict)
        detail["missing_jobs"] = missing_jobs[:20]
        detail["n_missing_jobs"] = len(missing_jobs)
        detail["partial"] = True
        verdict = "RERUN NEEDED"
    interrupted = meta.get("interrupted")
    if interrupted:
        # P0-3 / P2-14: the lane stopped on a dead link. What it scored is not a verdict on the policy.
        detail["scores_of_the_jobs_that_ran"] = verdict
        detail["interrupted"] = interrupted
        detail["partial"] = True
        verdict = "INTERRUPTED"
    detail["status_counts"] = status_counts
    detail["unscored"] = sum(1 for r in rows if r.get("unscored") and not r.get("rig_fault"))
    if rand_rows:
        import randomize as R
        detail["sensitivity"] = R.sensitivity(rand_rows)
    # A replayed brain joins stress and ideal worlds as a reason this bench cannot be a readiness verdict: the
    # compute it was scored against is a board's past measurement, not a measurement of these runs.
    emu_rows = [r for r in rows if str(r.get("rig") or "pi") == "emu"]
    diagnostic = [r for r in rows if r.get("stress") or r.get("ideal") or str(r.get("rig") or "pi") == "emu"]
    readiness = not diagnostic
    detail["readiness"] = readiness
    detail["emu_runs"] = len(emu_rows)
    detail["emu_cards"] = sorted({str(r.get("card_sha") or "")[:12] for r in emu_rows if r.get("card_sha")})
    skipped = list(meta.get("skipped") or [])

    md = [f"# HIL bench `{meta.get('suite')}`" + (f" (lane {meta['shard']})" if meta.get("shard") else ""), ""]
    md.append(f"Policy `{meta.get('policy')}` sha `{str(meta.get('policy_sha256', ''))[:16]}…`")
    if readiness:
        md.append(f"Verdict: **{verdict}**  fixed_rate={detail.get('fixed_rate')}  "
                  f"({detail['fixed_pass']}/{detail['fixed_n']} scored fixed runs)  excluded={detail.get('excluded')}")
    elif emu_rows and len(emu_rows) == len(diagnostic):
        md.append(f"Verdict: **SCREENING — not a readiness verdict** (scores: {verdict}, "
                  f"fixed_rate={detail.get('fixed_rate')}; {len(emu_rows)} of {len(rows)} run(s) were answered "
                  f"by an EMULATED brain replaying card(s) {', '.join(detail['emu_cards']) or '?'}, so their "
                  f"compute is a board's earlier measurement rather than a measurement of these runs). "
                  f"Use this to pick finalists, then re-run them on a board.")
    else:
        md.append(f"Verdict: **STRESS / DIAGNOSTIC — not a readiness verdict** (scores: {verdict}, "
                  f"fixed_rate={detail.get('fixed_rate')}, {len(diagnostic)} of {len(rows)} run(s) are outside what "
                  "the real robot can meet"
                  + (f", {len(emu_rows)} answered by an EMULATED brain" if emu_rows else "") + ")")
    if missing_shards:
        md.append(f"**PARTIAL — lane(s) {missing_shards} of the bench are missing.** The lanes present score "
                  f"{detail['scores_of_the_lanes_present']}; that is not the bench's verdict. Run the missing lanes.")
    if missing_jobs:
        md.append(f"**PARTIAL — {len(missing_jobs)} job(s) of the manifest were never reported**, e.g. "
                  f"`{missing_jobs[0]}`. A verdict needs every job of the bench.")
    if interrupted:
        md.append(f"**INTERRUPTED — the lane stopped after {interrupted.get('after')} of "
                  f"{interrupted.get('of')} jobs: {interrupted.get('why')}.** What ran scores "
                  f"{detail['scores_of_the_jobs_that_ran']}; that is a rig fault, not a result of the policy. "
                  f"Re-run the same command to resume.")
    if meta.get("wall_s") is not None:
        md.append(f"Wall time measured: {float(meta['wall_s']) / 60.0:.1f} min"
                  + (f" (estimate {meta['wall_estimate_min']:.1f} min at the assumed factor)"
                     if meta.get("wall_estimate_min") else "")
                  + (f", {meta['n_resumed']} job(s) kept from an earlier run" if meta.get("n_resumed") else ""))
    md.append(f"Run status counts: PASS={status_counts['PASS']}  FAIL={status_counts['FAIL']}  "
              f"ERROR={status_counts['ERROR']}  (unscored, reported only: {detail['unscored']})")
    if rand_rows:
        md.append(f"Random episodes: {detail['rand_pass']}/{detail['rand_n']}"
                  + (f", Wilson 95 % low {detail['wilson_lo']:.3f}" if detail.get("wilson_lo") is not None else "")
                  + ("" if detail.get("rand_gated") else " (fewer than 16: reported, not gated)"))
    if skipped:
        md.append(f"Left out (the real robot cannot meet them; `--allow-stress` runs them): {len(skipped)}")
    md += ["", f"## Latency ({'EMU' if emu_rows else 'REAL'} / MODEL / RIG)", ""]
    if emu_rows:
        md.append(f"The Pi columns are REPLAYED from timing card(s) {', '.join(detail['emu_cards']) or '?'}, "
                  f"measured on a board earlier. Nothing here measured them.")
        md.append("")
    md += [*_latency_table(rows), ""]
    md += ["## Runs", "", "| run | status | reason | world | set | note |", "|---|---|---|---|---|---|"]
    for r in rows:
        note = []
        if r.get("unscored"):
            note.append("unscored: " + str(r["unscored"]))
        if r.get("stress"):
            note.append("STRESS: " + str(r["stress"]))
        if r.get("ideal"):
            note.append("IDEAL: " + str(r["ideal"]))
        if r.get("not_applied"):
            note.append("not applied: " + ", ".join(sorted(r["not_applied"])))
        if r.get("rig_applied"):
            note.append("RIG in the applied delay: re-run")
        md.append(f"| `{r.get('job')}` | {r.get('status')} | {r.get('reason') or ''} | {r.get('backend') or ''} | "
                  f"{r.get('set_name') or ''} | {'; '.join(note)} |")
    md.append("")
    if skipped:
        md += ["## Left out", ""]
        for why, n in sorted(_count_by(s["why"] for s in skipped).items(), key=lambda kv: -kv[1]):
            md.append(f"- {n} x {why}")
        md.append("")
    if out_root.is_dir() or out_root.suffix == "":
        out_root.mkdir(parents=True, exist_ok=True)
        rep_json, rep_md = out_root / "report.json", out_root / "report.md"
    else:
        rep_md, rep_json = Path(str(out_root) + ".md"), Path(str(out_root) + ".json")
    rep_md.write_text("\n".join(md) + "\n")
    runs = {str(r.get("job") or f"{r.get('id')}/{i}"): r for i, r in enumerate(rows)}
    rep_json.write_text(json.dumps({"verdict": verdict, "readiness": readiness, "detail": detail, "meta": meta,
                                    "unresolved_rig_faults": unresolved, "runs": runs}, indent=2, default=str))
    why = ("" if readiness else
           (f" (SCREENING on an EMULATED brain, card {', '.join(detail['emu_cards']) or '?'}: not a readiness "
            f"verdict; re-run the finalists on a board)" if emu_rows and len(emu_rows) == len(diagnostic)
            else " (STRESS / DIAGNOSTIC: not a readiness verdict)"))
    print(f"[hil] verdict {verdict}{why} → {rep_md}", flush=True)
    return verdict, detail


def cmd_merge(a) -> int:
    """One verdict for a farm: read each lane's report.json and score all runs together.

    A lane's own verdict covers one shard of the bench; the pass rate, the rig-fault budget and the Wilson gate
    only mean something over all of it. Latency stays per run (and so per lane / per Pi) in the merged report."""
    rows: list[dict] = []
    unresolved = 0
    metas: list[dict] = []
    for lane in a.lanes:
        p = Path(lane)
        p = p / "report.json" if p.is_dir() else p
        if not p.is_file():
            print(f"[hil] merge: no report at {p} (lane did not finish)", file=sys.stderr)
            return 2
        rep = json.loads(p.read_text())
        metas.append(rep.get("meta") or {})
        unresolved += int(rep.get("unresolved_rig_faults") or 0)
        for key, r in (rep.get("runs") or {}).items():
            r = dict(r or {})
            r.setdefault("job", key)
            r["lane"] = r.get("lane") or (rep.get("meta") or {}).get("shard") or p.parent.name
            # a report written before the rig was recorded per run still knows what its lane was
            r.setdefault("rig", str((rep.get("meta") or {}).get("rig") or "pi"))
            r.setdefault("card_sha", str((rep.get("meta") or {}).get("card_sha") or ""))
            rows.append(r)
    if not rows:
        print("[hil] merge: the lanes hold no runs", file=sys.stderr)
        return 2
    shas = {m.get("policy_sha256") for m in metas}
    suites = {m.get("suite") for m in metas}
    if len(shas) > 1 or len(suites) > 1:
        print(f"[hil] merge REFUSED: lanes ran different policies or suites ({sorted(map(str, suites))}); "
              "they are not one bench", file=sys.stderr)
        return 2
    # every shard of the bench must be there: some of the lanes are only part of a verdict
    shards = [str(m.get("shard") or "") for m in metas]
    missing: list[int] = []
    if any(shards):
        ns = {s.split("/", 1)[1] for s in shards if "/" in s}
        ks = sorted(int(s.split("/", 1)[0]) for s in shards if "/" in s)
        if len(ns) != 1 or any(not s for s in shards):
            print(f"[hil] merge REFUSED: the lanes were not cut from one bench (shards {shards})", file=sys.stderr)
            return 2
        n_sh = int(next(iter(ns)))
        missing = sorted(set(range(n_sh)) - set(ks))
        if missing and not getattr(a, "partial", False):
            print(f"[hil] merge REFUSED: shard(s) {missing} of {n_sh} are missing; a verdict needs every lane "
                  "(--partial merges what is there, as a diagnostic)", file=sys.stderr)
            return 2
    dupes = [j for j, n in _count_by(str(r.get("job")) for r in rows).items() if n > 1]
    if dupes:
        print(f"[hil] merge REFUSED: {len(dupes)} run(s) appear in more than one lane (e.g. {dupes[0]}); "
              "the shards overlap", file=sys.stderr)
        return 2

    # P1-6/7/8: the lanes must be the same experiment, the same jobs file and the same code. Different boards,
    # different laptops and (for lane C) a copied tree are exactly where these quietly drift apart.
    for key, what in (("experiment_id", "experiment"), ("jobs_sha256", "jobs file"), ("code_sha", "code sha"),
                      ("bench", "bench")):
        seen = {str(m.get(key) or "") for m in metas}
        if len(seen) > 1:
            print(f"[hil] merge REFUSED: the lanes disagree on {what} ({sorted(seen)}); they are not one bench",
                  file=sys.stderr)
            return 2
    # A board's lane and a replayed lane are not one bench. The replayed one's compute is a card's, the
    # board's is its own, and a merged verdict would rest on both without saying which runs came from where.
    # Lanes replaying DIFFERENT cards are the same problem: two unlike boards.
    rigs = {str(m.get("rig") or "pi") for m in metas}
    mixed = [str(m.get("lane") or m.get("shard") or "?") for m in metas if str(m.get("rig") or "").startswith("mixed:")]
    if mixed:
        print(f"[hil] merge REFUSED: lane(s) {mixed} were answered by more than one brain part-way through; "
              f"re-run them on one brain (--fresh) before merging", file=sys.stderr)
        return 2
    if len(rigs) > 1:
        by = {str(m.get("lane") or m.get("shard") or "?"): str(m.get("rig") or "pi") for m in metas}
        print(f"[hil] merge REFUSED: some lanes were answered by a board and some by an EMULATOR replaying a "
              f"timing card ({by}). Their compute came from different places, so merging them would hide which "
              f"runs were screened. Merge the boards' lanes, and the emulated lanes, separately.",
              file=sys.stderr)
        return 2
    cards = {str(m.get("card_sha") or "") for m in metas}
    if len(cards) > 1:
        print(f"[hil] merge REFUSED: the emulated lanes replayed different timing cards "
              f"({sorted(c[:12] for c in cards)}); that is two unlike boards, not one bench", file=sys.stderr)
        return 2
    dirty = [str(m.get("lane") or m.get("shard") or "?") for m in metas if m.get("code_dirty")]
    if dirty:
        print(f"[hil] note: lane(s) {dirty} ran a tree with uncommitted changes; the code sha does not "
              "describe what ran", flush=True)
    interrupted_lanes = [str(m.get("lane") or m.get("shard") or "?") for m in metas if m.get("interrupted")]

    # Every job the manifest names must be in exactly one lane's report (a lane that stopped early reports
    # fewer rows than it planned, and the shard check above cannot see that).
    manifest: list[str] = []
    for m in metas:
        manifest.extend(str(x) for x in (m.get("manifest") or []))
    missing_jobs: list[str] = []
    if manifest:
        have = {f"{r.get('id')}|set{r.get('set_id')}|s{r.get('seed')}" for r in rows}
        missing_jobs = [j for j in manifest if j not in have]
        extra = sorted(have - set(manifest))
        if extra:
            print(f"[hil] merge REFUSED: {len(extra)} run(s) are not in the manifest (e.g. {extra[0]}); "
                  "a lane ran something this bench did not ask for", file=sys.stderr)
            return 2
        if missing_jobs and not getattr(a, "partial", False):
            print(f"[hil] merge REFUSED: {len(missing_jobs)} job(s) of the manifest were never reported "
                  f"(e.g. {missing_jobs[0]}); --partial merges what is there, as a diagnostic", file=sys.stderr)
            return 2
    if interrupted_lanes and not getattr(a, "partial", False):
        print(f"[hil] merge REFUSED: lane(s) {interrupted_lanes} stopped on a dead link; finish or resume them "
              "(--partial merges what is there, as a diagnostic)", file=sys.stderr)
        return 2

    rows.sort(key=lambda r: str(r.get("job")))
    meta = dict(metas[0], shard="", lanes=[str(x) for x in a.lanes], missing_shards=missing,
                missing_jobs=missing_jobs, interrupted_lanes=interrupted_lanes,
                wall_s=max((float(m.get("wall_s") or 0.0) for m in metas), default=0.0),
                lane_wall_s={str(m.get("lane") or m.get("shard") or i): m.get("wall_s")
                             for i, m in enumerate(metas)},
                skipped=[s for m in metas[:1] for s in (m.get("skipped") or [])])
    meta.pop("manifest", None)
    meta.pop("interrupted", None)
    if interrupted_lanes:
        meta["interrupted"] = {"why": f"lane(s) {interrupted_lanes} stopped on a dead link",
                               "after": len(rows), "of": len(rows) + len(missing_jobs)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    verdict, detail = write_report(out, rows, meta, unresolved=unresolved)
    by_lane: dict[str, list[dict]] = {}
    for r in rows:
        by_lane.setdefault(str(r.get("lane")), []).append(r)
    for lane, rs in sorted(by_lane.items()):
        ok = sum(1 for r in rs if r.get("pass"))
        print(f"[hil] lane {lane} ({rs[0].get('pi')}): {len(rs)} runs, {ok} pass, "
              f"{sum(1 for r in rs if r.get('rig_fault'))} rig fault", flush=True)
    return VERDICT_RC.get(verdict, 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hil.py", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="list suites and counts")
    pl.add_argument("--suite")
    pl.add_argument("--catalog")
    pl.add_argument("--removed", action="store_true",
                    help="name every removed, stress and unscored case with its reason")
    pl.add_argument("--limits", action="store_true", help="print the physical limits and where each comes from")

    pf = sub.add_parser("factors", help="show resolved factors for a world")
    pf.add_argument("--world", choices=("drive", "envsuite", "official"), default="drive")
    pf.add_argument("--profile", default="off")
    pf.add_argument("--realism", choices=("off", "eval"), default="off")
    pf.add_argument("--with", dest="with_", action="append", default=[])
    pf.add_argument("--without", action="append", default=[])

    def _add_factor_link(sp):
        sp.add_argument("--profile", default=None)
        sp.add_argument("--profiles", default=None)
        sp.add_argument("--realism", choices=("off", "eval"), default=None,
                        help="off | eval (default: off, or the factor set's own with --batch / --set)")
        sp.add_argument("--with", dest="with_", action="append", default=[])
        sp.add_argument("--without", action="append", default=[])
        sp.add_argument("--allow-stress", action="store_true",
                        help="also run what the real robot cannot meet (stress cases, ideal profiles, factor "
                             "values outside physical_limits.py). The result is a diagnostic, never a readiness "
                             "verdict")
        sp.add_argument("--pi", default="127.0.0.1")
        sp.add_argument("--sensor-port", type=int, default=None)
        sp.add_argument("--target-port", type=int, default=None)
        sp.add_argument("--delay-from", default="pi")
        sp.add_argument("--fixed-delay-ms", type=float, default=10.0)
        sp.add_argument("--bus-delay-ms", type=float, default=2.0)
        sp.add_argument("--overrun", default="late")
        sp.add_argument("--clock", default="sim")
        sp.add_argument("--rig-mode", choices=("subtract", "include"), default="subtract")
        sp.add_argument("--allow-emu", action="store_true",
                        help="let a lane's brain be an EMULATOR (onboard.py --emulate) replaying a board's "
                             "timing card on a laptop. The result SCREENS policies and is never a readiness "
                             "verdict: re-run the finalists on a board")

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
    pb.add_argument("--batch", default=None,
                    help="run every case under the ten factor sets of batch 1-5, or `stage` for the batch that "
                         "belongs to the stage (on the ladder: each case's own stage). Default: no factor set")
    pb.add_argument("--set", type=int, default=None, help="run every case under one named factor set (1-50)")
    pb.add_argument("--randomize", "--n-random", dest="randomize", type=int, default=None,
                    help="append N valid Sobol episodes drawn inside the physical limits")
    pb.add_argument("--master-seed", type=int, default=None)
    pb.add_argument("--rand-without", default=None)
    pb.add_argument("--rand-cmd", action="store_true")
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
    pb.add_argument("--shard", default=None,
                    help="farm lane k/n: run only every n-th job (lane k). Split one ladder "
                         "across N Pis with the same suite/seeds/batch (e.g. --shard 0/3)")
    pb.add_argument("--jobs-file", default=None,
                    help="a hand-picked bench (YAML: jobs of case/set/lane). Needs --lane and --out")
    pb.add_argument("--lane", default=None,
                    help="which lane of --jobs-file this board runs (A|B|C). Never implied: without it a "
                         "board would run every lane's jobs")
    pb.add_argument("--experiment-id", default=None,
                    help="tie this lane to the other boards' run (default: derived from the jobs file + policy)")
    pb.add_argument("--fresh", action="store_true",
                    help="ignore results already in --out and run every job again (default: resume)")
    _add_factor_link(pb)

    pm = sub.add_parser("merge", help="one verdict for a farm: score the lanes of a sharded bench together")
    pm.add_argument("lanes", nargs="+", help="lane output folders (or their report.json)")
    pm.add_argument("--out", required=True)
    pm.add_argument("--partial", action="store_true",
                    help="merge even when a shard, a manifest job or a whole lane is missing "
                         "(diagnostic: not the whole bench)")

    pp = sub.add_parser("preflight", help="prove a lane can be scored: Pi handshake, policy, threads, code")
    pp.add_argument("--policy", default=None)
    pp.add_argument("--lane", default="A")
    pp.add_argument("--pi", default="127.0.0.1")
    pp.add_argument("--sensor-port", type=int, default=47010)
    pp.add_argument("--target-port", type=int, default=47011)
    pp.add_argument("--threads", type=int, default=1)
    pp.add_argument("--timeout-s", type=float, default=20.0)
    pp.add_argument("--expect-code-sha", default=None,
                    help="refuse unless this tree is that commit (the sha the bench was packaged for)")
    pp.add_argument("--emu-card", default=None,
                    help="the compute card an emulator lane replays: checked against the policy and against "
                         "the card the brain says it loaded. Required when the brain is an emulator")
    pp.add_argument("--emu-any-board", action="store_true",
                    help="accept a card not measured on an ARM Linux board (for checking the replay against "
                         "the machine that recorded it; a laptop's card is not the robot's computer)")
    pp.add_argument("--out", default=None)
    pp.add_argument("--compare", nargs="+", default=None,
                    help="compare preflight_ok.json of several lanes instead of probing a board")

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
    # Allow `hil.py runtime …` / `hil.py card …` without importing MuJoCo / catalog (lazy). Both run on a
    # board, where neither is installed.
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "runtime":
        import runtime as RT
        return RT.cmd_runtime(argv[1:])
    if argv and argv[0] == "card":
        import emulate as EMU
        return EMU.cmd_card(argv[1:])
    if argv and argv[0] == "ab":
        import ab_emu as AB
        return AB.cmd_ab(argv[1:])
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
    if a.cmd == "merge":
        return cmd_merge(a)
    if a.cmd == "preflight":
        import preflight as PF
        if not a.compare and not a.policy:
            print("[preflight] --policy is required when probing a board", file=sys.stderr)
            return 2
        return PF.cmd_preflight(a)
    if a.cmd == "cockpit":
        return cmd_cockpit(a)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

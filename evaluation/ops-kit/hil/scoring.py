"""Score HIL runs and aggregate PASS / FAIL / RERUN NEEDED (Task 7).

Scorers: bench_std, gate_s2r, battery, om (drive-npz adapter), envsuite, official.
Verdict: fixed rate (stairs out), Wilson random gate only if N≥16, rig faults excluded.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HIL = Path(__file__).resolve().parent
ROOT = HIL.parents[1]
OPS = HIL.parent

NEAR_MISS_M = 0.02  # ops_kit/bench/suite.py
TRANSIENT_S = 2.0
WILSON_Z = 1.96
WILSON_GATE_N = 16


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score 95 % CI for k successes in n trials. Returns (lo, hi)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    rad = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return (max(0.0, (centre - rad) / den), min(1.0, (centre + rad) / den))


def latency_line(timing: dict[str, Any]) -> str:
    """One-line REAL / MODEL / RIG breakdown (workspace latency rule shape).

    MODEL = sum of applied MODEL parts when `model_parts_ms` is present (#11);
    never hard-code 4.5.
    """
    lat = timing.get("latency") if isinstance(timing.get("latency"), dict) else timing
    if not lat:
        return "latency: no data"
    m = dict(lat.get("mean_ms") or {})
    parts = dict(lat.get("model_parts_ms") or {})
    if parts:
        model = float(sum(float(v) for v in parts.values()))
    else:
        model = float(m.get("model", 0.0))
    pi_c = float(m.get("pi_compute", 0.0))
    pi_io = float(m.get("pi_io", 0.0))
    real = pi_c + pi_io
    rig = float(m.get("rig", 0.0))
    applied = float(lat.get("applied_mean_ms", real + model + rig))
    can = float(parts.get("can", parts.get("can_write_ms", 0.0)))
    frame = float(parts.get("motor_frame", parts.get("motor_frame_wait_ms", 0.0)))
    # Prefer explicit parts for the parenthetical; fall back to assumed CAN + residual
    if not parts and "assumed" in lat:
        can = float((lat.get("assumed") or {}).get("can_write_ms") or 0.0)
        frame = max(0.0, model - can)
        parts = {"can": can, "motor_frame": frame}
    part_txt = ""
    if parts:
        labels = []
        if "can" in parts or can:
            labels.append(f"CAN {can:.1f}")
        if "motor_frame" in parts or frame:
            labels.append(f"motor frame {frame:.1f}")
        for k, v in parts.items():
            if k in ("can", "motor_frame", "can_write_ms", "motor_frame_wait_ms"):
                continue
            labels.append(f"{k} {float(v):.1f}")
        part_txt = f" ({' + '.join(labels)})" if labels else ""
    s = (
        f"applied mean {applied:.1f} ms = REAL {real:.1f} (compute {pi_c:.1f} + Pi I/O {pi_io:.1f}) "
        f"+ MODEL {model:.1f}{part_txt} + RIG {rig:.1f}"
    )
    rig_free = bool(lat.get("rig_free", True))
    rig_p99 = lat.get("rig_p99_ms")
    if rig_p99 is None:
        em = (lat.get("rig") or {}).get("ethernet_mac_ms") if isinstance(lat.get("rig"), dict) else None
        if isinstance(em, dict):
            rig_p99 = em.get("p99")
    if rig_p99 is not None:
        s += f". RIG Ethernet + Mac p99 {float(rig_p99):.1f} ms: "
        s += "measured, not applied" if rig_free else "APPLIED"
    slow = lat.get("slow_ticks")
    if isinstance(slow, dict):
        pi_slow = int(slow.get("pi", slow.get("pi_compute", 0)) or 0)
        rig_slow = int(slow.get("rig", 0) or 0)
        total_slow = pi_slow + rig_slow
    else:
        total_slow = int(slow or 0)
        by = lat.get("slow_by") or {}
        pi_slow = int(by.get("pi_compute", 0) or 0) + int(by.get("pi_io", 0) or 0)
        rig_slow = int(by.get("rig", 0) or 0)
    dropped = lat.get("dropped", 0)
    if isinstance(dropped, dict):
        dropped = int(dropped.get("total", 0) or 0)
    s += f". Slow ticks {total_slow} (Pi compute {pi_slow}, rig {rig_slow}); dropped {int(dropped)}."
    return s


def om_row_from_log(
    L: np.ndarray,
    *,
    cmd: tuple[float, float, float] | list[float],
    name: str = "",
    selfcol_steps: int = 0,
    min_clearance_m: float | None = None,
    wall_s: float = 0.0,
) -> dict[str, Any]:
    """Thin adapter: drive-world HIL log → ops_kit/bench score_case-compatible row (P0)."""
    L = np.asarray(L, float)
    if L.ndim != 2 or L.shape[0] == 0:
        return {"case": name, "ok": False, "fell": True, "sc_steps_frac": 0.0, "min_clearance_m": min_clearance_m}
    t = L[:, 0]
    fell = bool(L[:, 1].max() > 0.5) if L.shape[1] > 1 else False
    fell_at = float(t[int(np.argmax(L[:, 1] > 0.5))]) if fell else None
    roll = np.degrees(L[:, 5]) if L.shape[1] > 5 else np.zeros(len(t))
    pitch = np.degrees(L[:, 6]) if L.shape[1] > 6 else np.zeros(len(t))
    x = L[:, 2] if L.shape[1] > 2 else np.zeros(len(t))
    vfwd = L[:, 8] if L.shape[1] > 8 else np.zeros(len(t))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    n_steps = max(1, len(t))
    sc_frac = float(selfcol_steps) / float(n_steps) if selfcol_steps else 0.0
    steady = vfwd[t >= TRANSIENT_S] if (t >= TRANSIENT_S).any() else vfwd
    alive = t < (fell_at if fell_at is not None else 1e9)
    row = {
        "case": name,
        "ok": True,
        "fell": fell,
        "fell_at_s": fell_at,
        "roll_max_deg": float(np.max(np.abs(roll))) if len(roll) else 0.0,
        "pitch_max_deg": float(np.max(np.abs(pitch))) if len(pitch) else 0.0,
        "sc_steps_frac": sc_frac,
        "sc_max_force_n": 0.0,
        "sc_pairs": "",
        "min_clearance_m": min_clearance_m,
        "vx_mean": float(steady.mean()) if len(steady) else 0.0,
        "vx_peak": float(vfwd[alive].max()) if alive.any() else 0.0,
        "dist_x": float(x[-1] - x[0]),
        "cmd_vx": float(cmd[0]),
        "cmd_vy": float(cmd[1]),
        "cmd_wz": float(cmd[2]),
        "wall_s": wall_s,
        "dur_s": float(t[-1] - t[0]) if len(t) > 1 else 0.0,
    }
    if abs(float(cmd[0])) > 0.05:
        row["delivered"] = round(row["vx_mean"] / float(cmd[0]), 3)
    return row


def om_verdict(r: dict[str, Any]) -> str:
    """ops_kit/bench/suite.verdict mirror."""
    if not r.get("ok"):
        return "ERROR"
    if r.get("fell"):
        return "FALL"
    if (r.get("sc_steps_frac") or 0) > 0:
        return "SELF-CONTACT"
    mc = r.get("min_clearance_m")
    if mc is not None and mc < NEAR_MISS_M:
        return "NEAR-MISS"
    return "ok"


def _ensure_track_y(B, G, track: int, y: float | None = None) -> None:
    """Register track index on bench TRACK_Y maps so scorers do not KeyError."""
    if y is None:
        # Conventional 10 m lane spacing used by the drive world
        y = float(track) * 10.0
    for m in (B, G):
        ty = getattr(m, "TRACK_Y", None)
        if ty is not None and track not in ty:
            ty[track] = y


def score_run(case: Any, npz_path: str | Path | None, timing: dict[str, Any]) -> dict[str, Any]:
    """Score one HIL run. `case` is a catalog.Case (or duck-typed with .id/.scorer/.spec)."""
    timing = dict(timing or {})
    cid = getattr(case, "id", None) or timing.get("case_id") or "?"
    scorer = getattr(case, "scorer", "") or ""
    spec = dict(getattr(case, "spec", None) or {})
    report: dict[str, Any] = {}
    if scorer == "envsuite":
        # body.py's report.json carries the world result AND the Pi block (validity, latency split); read it
        # first so an envsuite run is held to the same validity / rig rules as a drive-world run
        report = dict(timing.get("report") or {})
        for cand in (timing.get("report_path"), npz_path):
            if cand and Path(cand).is_file() and Path(cand).suffix == ".json":
                try:
                    report = json.loads(Path(cand).read_text())
                    break
                except Exception:
                    pass
        rpi = report.get("pi") if isinstance(report.get("pi"), dict) else None
        if rpi:
            timing.setdefault("pi", rpi)
            if rpi.get("latency"):
                timing.setdefault("latency", rpi["latency"])
            if rpi.get("rx_timeouts"):
                timing["link_dead"] = True
    lat = timing.get("latency") or {}
    # stairs and drops are run and reported but never counted: the case says so (physical_limits), the id is
    # only the fallback for callers that build a bare Case
    unscored = str(getattr(case, "unscored", "") or "")
    if not unscored and ("temple" in cid.lower() or "obstacles" in cid.lower() or "stair" in cid.lower()
                         or spec.get("kind") == "stairs"):
        unscored = "stairs"
    rig_fault = bool(
        timing.get("link_dead")
        or timing.get("rig_fault")
        or timing.get("abort_reason") == "link_dead"
        or (timing.get("pi") or {}).get("abort_reason") == "link_dead"
        or (timing.get("pi") or {}).get("rig_fault")
    )
    rig_applied = bool(lat.get("rig_free") is False) if lat else bool(timing.get("rig_applied"))
    torque = timing.get("torque_dwell") or (timing.get("pi") or {}).get("torque_dwell") or {
        "measured": False,                 # this run carried no torque record: the rule was not checked
        "fail": False,
        "longest_s": 0.0,
        "joint": None,
        "group": None,
    }
    out: dict[str, Any] = {
        "id": cid,
        "pass": False,
        "pass_std2": False,
        "status": "ERROR",
        "reason": "",
        "rig_fault": rig_fault,
        "rig_applied": rig_applied,
        "torque_dwell": torque,
        "selfcol": False,
        "metrics": {},
        "latency": lat,
        "stairs": bool(unscored),          # historic name: "run and reported, left out of every pass rate"
        "unscored": unscored,
        "stress": str(getattr(case, "stress", "") or ""),
    }
    if rig_fault:
        out["reason"] = "rig_fault"
        out["pass"] = False
        out["pass_std2"] = False
        out["status"] = "ERROR"
        return out

    hil_valid = True
    pi = timing.get("pi") or {}
    if pi and not pi.get("valid", True):
        hil_valid = False
        out["reason"] = "hil_invalid:" + ";".join(pi.get("invalid_reasons") or [])

    pass_std2 = False
    reason_bits: list[str] = []
    if not hil_valid:
        reason_bits.append(out["reason"])      # kept in the final reason, not overwritten by "fail"

    if scorer == "envsuite":
        if not report:
            out["reason"] = "missing_report"
            out["status"] = "ERROR"
            return out
        world = report.get("world") or report
        if "pass" in world:
            ok = bool(world["pass"])
        else:
            # a report written before envworld.summary() carried the verdict: apply the suite's own rule
            # (envsuite.real_bench._summarise) rather than failing every run
            ok = bool(world.get("termination") in ("timeout", "completed")
                      and float(world.get("progress") or 0.0) >= float(world.get("progress_min", 0.5)))
        scol = (report.get("hardware") or {}).get("self_collision") or {}
        if scol.get("self_collided"):
            out["selfcol"] = True
            reason_bits.append("self_collision")
        pass_std2 = ok and hil_valid and not out["selfcol"]
        out["metrics"] = world
        if isinstance(world.get("torque_dwell"), dict):
            torque = world["torque_dwell"]
            out["torque_dwell"] = torque
        if not ok:
            reason_bits.append(f"envsuite_{world.get('termination', 'fail')}"
                               + ("" if world.get("termination") not in ("timeout", "completed")
                                  else f"_progress_{world.get('progress')}"))

    elif scorer == "official":
        res = timing.get("result") or timing.get("official") or {}
        if npz_path and Path(npz_path).exists() and Path(npz_path).suffix == ".json":
            res = json.loads(Path(npz_path).read_text())
        if not res:
            # the runner raised before it graded anything (import error, refused handshake): that is not a
            # result of the policy, so it is an ERROR, never a FAIL
            out["reason"] = "missing_result"
            out["status"] = "ERROR"
            return out
        pi_o = timing.get("pi") or {}
        out["plant"] = (timing.get("hardware") or {}).get("plant") or (res.get("plant") or {}).get("model")
        if pi_o.get("handshake"):
            out["handshake"] = pi_o["handshake"]
        ok = bool(res.get("passed", res.get("pass", False)))
        pass_std2 = ok and hil_valid and not bool(res.get("fell"))
        out["metrics"] = res
        if not ok:
            reason_bits.extend(res.get("fail_reasons") or ["official_fail"])

    elif scorer == "om":
        if not npz_path or not Path(npz_path).exists():
            out["reason"] = "missing_npz"
            out["status"] = "ERROR"
            return out
        z = np.load(npz_path)
        L = z["log"] if "log" in z.files else z[z.files[0]]
        # Prefer structured HIL log if present (dict saved as object arrays) — else column layout
        selfcol_steps = 0
        min_clear = None
        if "selfcol" in z.files:
            sc = np.asarray(z["selfcol"])
            selfcol_steps = int(np.sum(sc > 0)) if sc.size else 0
            out["selfcol"] = selfcol_steps > 0
        cmd = spec.get("cmd", "0:0,0")
        if isinstance(cmd, str):
            # "0:vx,vy,wz" or "0:vx,0" — take last segment's speeds
            last = cmd.split(";")[-1]
            body = last.split(":", 1)[-1]
            parts = [float(x) for x in body.split(",")[:3]]
            while len(parts) < 3:
                parts.append(0.0)
            cmd_t = (parts[0], parts[1], parts[2])
        elif isinstance(cmd, (list, tuple)):
            cmd_t = (float(cmd[0]), float(cmd[1]) if len(cmd) > 1 else 0.0, float(cmd[2]) if len(cmd) > 2 else 0.0)
        else:
            cmd_t = (float(spec.get("v") or 0.0), 0.0, 0.0)
        if isinstance(L, np.ndarray) and L.dtype == object:
            # Structured dict log from s2r_hil — convert
            L = _structured_to_columns(L)
        if not _is_valid_drive_log(L):
            out["reason"] = "invalid_log_shape"
            out["status"] = "ERROR"
            return out
        row = om_row_from_log(
            np.asarray(L, float),
            cmd=cmd_t,
            name=cid,
            selfcol_steps=selfcol_steps,
            min_clearance_m=min_clear,
        )
        verd = om_verdict(row)
        out["metrics"] = {**row, "verdict": verd}
        pass_std2 = verd == "ok" and hil_valid and not out["selfcol"]
        if verd != "ok":
            reason_bits.append(verd)

    else:
        # bench_std / gate_s2r / battery — need the drive-world column log
        if not npz_path or not Path(npz_path).exists():
            out["reason"] = "missing_npz"
            out["status"] = "ERROR"
            return out
        if str(ROOT / "sim2real_bench") not in sys.path:
            sys.path.insert(0, str(ROOT / "sim2real_bench"))
        if str(HIL) not in sys.path:
            sys.path.insert(0, str(HIL))
        import bench_std as B  # noqa: WPS433
        import gate_s2r as G  # noqa: WPS433

        z = np.load(npz_path)
        L = z["log"]
        if not _is_valid_drive_log(L):
            out["reason"] = "invalid_log_shape"
            out["status"] = "ERROR"
            return out
        # The npz mass is a build-time number (it counts the payload box even when the box is off); the run's
        # timing JSON carries the mass the robot really had.
        mass = float(timing.get("mass_kg") or (z["mass"] if "mass" in z.files else 23.0))
        out["mass_kg"] = round(mass, 3)
        s2r_json = str(z["s2r"]) if "s2r" in z.files else "{}"
        track = int(spec.get("track", z["track"] if "track" in z.files else 0))
        _ensure_track_y(B, G, track)

        try:
            if scorer == "battery":
                bat = _load_battery()
                kind = spec.get("kind", "run")
                cmds = spec.get("cmd", "")
                res = bat.score(L, kind, cmds)
                ok = not bool(res.get("fell")) and hil_valid
                if "selfcol" in z.files:
                    # battery does not always set pass; apply selfcol
                    pass
                pass_std2 = ok
                out["metrics"] = res
                if res.get("fell"):
                    reason_bits.append("fell")
            elif scorer == "gate_s2r":
                res = G.score(L, spec, s2r_json)
                pass_std2 = bool(res.get("pass")) and hil_valid
                out["metrics"] = res
                if not res.get("pass"):
                    reason_bits.append("gate_fail")
            else:  # bench_std
                kind = spec.get("kind", "hold")
                if kind in ("dash", "hold", "regear", "course"):
                    res = B.score(L, spec, s2r_json, mass)
                    if kind == "hold" and float(spec.get("v") or 0.0) == 0.0:
                        _stand_check(B, res, L, spec, track)
                else:
                    res = G.score(L, spec, s2r_json)
                pass_std2 = bool(res.get("pass")) and hil_valid
                out["metrics"] = res
                if not res.get("pass"):
                    reason_bits.append("bench_fail")
        except Exception as exc:
            out["reason"] = f"scorer_exception:{type(exc).__name__}"
            out["metrics"] = {"error": str(exc)}
            out["status"] = "ERROR"
            return out

        if "selfcol" in z.files:
            # check_self_collision redoes metrics["pass"] over every check, so a run that failed for any other
            # reason used to be reported as a self-collision. Only its own answer counts here.
            m = out["metrics"] if isinstance(out["metrics"], dict) else {}
            m.setdefault("checks", [])                       # the battery scorer has no checks list
            try:
                B.check_self_collision(m, L, track, z["selfcol"],
                                       str(z["selfcol_pairs"]) if "selfcol_pairs" in z.files else "")
                hit = m.get("self_collided")
            except Exception:
                hit = None
            if hit is None:                                  # no usable per-row record: the run's own count
                scol = timing.get("self_collision") or (timing.get("pi") or {}).get("self_collision") or {}
                hit = bool(scol.get("self_collided"))
            if hit:
                pass_std2 = False
                out["selfcol"] = True
                reason_bits.append("self_collision")

    out["pass_std2"] = bool(pass_std2)
    # The official backend's verdict is the organisers' package's, and the package has no torque rule: there the
    # dwell is measured and shown, not applied. The drive world and the envsuite apply it.
    dwell_fail = bool(torque.get("fail")) and scorer != "official"
    if scorer == "official" and torque.get("fail"):
        out["torque_dwell"] = {**torque, "applied": False}
    out["pass"] = bool(pass_std2) and not dwell_fail
    if dwell_fail:
        reason_bits.append(
            f"torque_dwell({torque.get('group')}/{torque.get('joint')},{torque.get('longest_s')}s)"
        )
    out["reason"] = ";".join(reason_bits) if reason_bits else ("ok" if out["pass"] else "fail")
    run_rc = timing.get("run_rc")
    if isinstance(run_rc, (int, float)) and int(run_rc) != 0 and out["reason"] in ("fail", ""):
        out["reason"] = f"runner_rc_{int(run_rc)}"
    out["status"] = "PASS" if out["pass"] else "FAIL"
    return out


STAND_CREEP_M = 0.25      # organisers' standstill limit (official scenarios: checks max_creep_m 0.25)


def _stand_check(B, res: dict, L, spec: dict, track: int) -> None:
    """A commanded standstill is judged by how far the robot crept, not by bench_std's speed dwell.

    bench_std's hold rule is "not slower than 0.6 x the commanded speed for 1.5 s". At a commanded 0 m/s that
    reads "never below 0.0 m/s": drifting back at 1 mm/s fails and rolling forward at any speed passes. The
    organisers' own standstill rule is distance crept (path length of |vx| while standing) within 0.25 m."""
    L = np.asarray(L, float)
    t, vx = L[:, 0], L[:, 8]
    k_end = B._cut(L, track)[0]
    counted = (np.arange(len(t)) < k_end) & (t >= float(spec.get("t_cmd") or 0.0))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    creep = float(np.abs(vx[counted]).sum() * dt)
    res["standstill_creep_m"] = round(creep, 3)
    checks = [c for c in res.get("checks", []) if c[0] != "no low-speed dwell"]
    checks.append(("holds position", creep <= STAND_CREEP_M,
                   f"crept {creep:.2f} m while standing (<= {STAND_CREEP_M:g})"))
    res["checks"] = checks
    res["pass"] = all(c[1] for c in checks)


def _structured_to_columns(obj_arr) -> np.ndarray:
    """Best-effort: if log was saved oddly, return empty."""
    return np.zeros((0, 50))


def _load_battery():
    import importlib.util

    path = ROOT / "dark" / "sf28_full" / "bench" / "battery.py"
    spec = importlib.util.spec_from_file_location("_hil_battery", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _is_valid_drive_log(L: Any) -> bool:
    arr = np.asarray(L)
    return arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 14


def verdict(
    fixed_rows: list[dict],
    rand_rows: list[dict] | None = None,
    pass_fixed: float = 0.9,
    pass_random: float = 0.8,
    unresolved_rig_faults: int = 0,
    n_jobs: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Aggregate PASS / FAIL / RERUN NEEDED.

    - Drop `rig_fault` rows from rates (`excluded`).
    - Fixed rate leaves out stairs.
    - Random Wilson gate only if len(rand_rows) ≥ 16; else informational.
    - RERUN NEEDED if unresolved_rig_faults > 0, or excluded > max(3, 0.05*n_jobs),
      or any non-excluded row still has rig_applied.
    """
    rand_rows = list(rand_rows or [])
    all_rows = list(fixed_rows) + list(rand_rows)
    n_jobs = int(n_jobs) if n_jobs is not None else len(all_rows)

    # A run the harness could not finish or score (status ERROR: no log, no report, the scorer raised) says
    # nothing about the policy. It is left out of every rate like a rig fault, and the bench asks for a re-run.
    def _void(r: dict) -> bool:
        return bool(r.get("rig_fault")) or r.get("status") == "ERROR"

    excluded = sum(1 for r in all_rows if _void(r))
    errors = sum(1 for r in all_rows if r.get("status") == "ERROR" and not r.get("rig_fault"))
    fixed_scored = [r for r in fixed_rows if not _void(r) and not r.get("stairs")]
    rand_scored = [r for r in rand_rows if not _void(r)]

    fixed_pass = sum(1 for r in fixed_scored if r.get("pass"))
    fixed_n = len(fixed_scored)
    fixed_rate = (fixed_pass / fixed_n) if fixed_n else 1.0

    rand_pass = sum(1 for r in rand_scored if r.get("pass"))
    rand_n = len(rand_scored)
    rand_rate = (rand_pass / rand_n) if rand_n else None
    wilson_lo = wilson_hi = None
    rand_gated = rand_n >= WILSON_GATE_N
    if rand_n > 0:
        wilson_lo, wilson_hi = wilson_interval(rand_pass, rand_n)

    detail = {
        "fixed_rate": fixed_rate,
        "fixed_pass": fixed_pass,
        "fixed_n": fixed_n,
        "rand_rate": rand_rate,
        "rand_pass": rand_pass,
        "rand_n": rand_n,
        "wilson_lo": wilson_lo,
        "wilson_hi": wilson_hi,
        "rand_gated": rand_gated,
        "excluded": excluded,
        "errors": errors,
        "unresolved_rig_faults": unresolved_rig_faults,
        "n_jobs": n_jobs,
    }

    threshold = max(3, int(math.ceil(0.05 * n_jobs))) if n_jobs else 3
    remaining_applied = any((not _void(r)) and r.get("rig_applied") for r in all_rows)
    if unresolved_rig_faults > 0 or errors > 0 or excluded > threshold or remaining_applied:
        return "RERUN NEEDED", detail

    if fixed_n and fixed_rate < pass_fixed:
        return "FAIL", detail
    if rand_gated and wilson_lo is not None and wilson_lo < pass_random:
        return "FAIL", detail
    return "PASS", detail


def fisher_sensitivity(
    rows: list[dict],
    factor_key: str = "draw",
    *,
    min_n: int = 100,
    min_half: int = 20,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Observational sensitivity (Task 7/9): Fisher exact + Holm; flag only if N≥100.

    Each row may carry `factors` / `draw` dict. Splits each numeric factor at its median.
    """
    from math import comb

    n = len(rows)
    if n < min_n:
        return [{"note": f"N={n} < {min_n}: rates only, no flag", "n": n, "flagged": []}]

    # Collect factor names
    names: set[str] = set()
    for r in rows:
        d = r.get("draw") or r.get("factors") or {}
        if isinstance(d, dict):
            names.update(k for k, v in d.items() if isinstance(v, (int, float)))

    raw: list[tuple[str, float, float, float, int, int, int, int]] = []
    # (name, p, rate_lo, rate_hi, a,b,c,d)
    for name in sorted(names):
        vals = []
        for r in rows:
            d = r.get("draw") or r.get("factors") or {}
            if name in d and isinstance(d[name], (int, float)):
                vals.append((float(d[name]), bool(r.get("pass"))))
        if len(vals) < min_n:
            continue
        med = float(np.median([v for v, _ in vals]))
        lo = [(v, p) for v, p in vals if v <= med]
        hi = [(v, p) for v, p in vals if v > med]
        if len(lo) < min_half or len(hi) < min_half:
            continue
        a = sum(1 for _, p in lo if p)       # pass lo
        b = sum(1 for _, p in lo if not p)   # fail lo
        c = sum(1 for _, p in hi if p)
        d = sum(1 for _, p in hi if not p)
        pval = _fisher_two_sided(a, b, c, d)
        raw.append((name, pval, a / max(1, a + b), c / max(1, c + d), a, b, c, d))

    # Holm correction
    raw.sort(key=lambda t: t[1])
    m = len(raw)
    flagged = []
    results = []
    for i, (name, pval, rlo, rhi, a, b, c, d) in enumerate(raw):
        adj = min(1.0, pval * (m - i))
        item = {
            "factor": name,
            "p": pval,
            "p_holm": adj,
            "rate_lo": rlo,
            "rate_hi": rhi,
            "flag": adj <= alpha,
        }
        results.append(item)
        if item["flag"]:
            flagged.append(name)
    return [{"n": n, "flagged": flagged, "factors": results}]


def _fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for 2x2 table [[a,b],[c,d]]."""
    from math import comb

    n = a + b + c + d
    if n == 0:
        return 1.0
    row1, row2 = a + b, c + d
    col1 = a + c

    def _prob(x):
        y = col1 - x
        if y < 0 or x > row1 or y > row2:
            return 0.0
        return comb(row1, x) * comb(row2, y) / comb(n, col1)

    p_obs = _prob(a)
    total = 0.0
    lo = max(0, col1 - row2)
    hi = min(col1, row1)
    for x in range(lo, hi + 1):
        p = _prob(x)
        if p <= p_obs + 1e-15:
            total += p
    return min(1.0, total)


__all__ = [
    "score_run",
    "verdict",
    "latency_line",
    "wilson_interval",
    "om_row_from_log",
    "om_verdict",
    "fisher_sensitivity",
    "NEAR_MISS_M",
]

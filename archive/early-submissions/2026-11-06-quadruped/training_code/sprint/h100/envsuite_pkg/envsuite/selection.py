"""Suite v1.2 selection criteria (benchmark section 5) and domain subscores.

``selection(...)`` turns the per-point metrics of every scenario and seed into
the ``selection`` block of results.json:

1. **gate** - fails on any of: survival < 1 at a gate point; any self-collision
   or trunk contact at a gate point; tilt >= 70 deg at a gate point; torque above
   80% of the available torque for more than 0.1 s at a gate point; any NaN /
   unstable simulation anywhere; an interface mismatch in the second-simulator
   check. Gate points: stress points inside the training range, command-sweep
   and terrain-sweep points whose command is within the policy's command limits
   (vx_max / vy_max / wz_max), and the dash runs. Training ranges are the
   benchmark document's ranges, not the policy's own randomisation.
2. **robust_speed** - min over in-range stress points of mean over seeds of
   (survival x mean forward speed).
3. **max_reliable_speed** (MRS) - highest fine-sweep command (extended below
   2.0 m/s by the command-sweep forward points) where every seed survives and
   |mean speed - command| <= 10% of the command, with every lower command
   also passing.
4. **degradation** - 1 - mean over axes of the mean retention on points beyond
   the training range; retention = (survival x speed) / (nominal survival x
   speed), clamped to [0, 1] (the step-function area under the curve). If the
   nominal point moves slower than 0.1 m/s the survival ratio is used.
5. **dash** - 100 m time (mean over seeds; not crossing counts as missing),
   heading and lateral drift; the 10 kg variant is reported separately.
6. **hardware_load** - mean of normalised leg / wheel torque rate, action rate,
   slip and peak contact force over the gate points (lower is better).
7. **tie-break** - nominal top speed, then cost of transport.

``rank_key`` quantises each criterion (tolerances in ``TOL``) so that
differences inside the tolerance fall through to the next criterion;
``compare(a, b)`` orders two selection blocks.

The domain subscores (0..1, higher is better) and their simple sum are a
side-by-side summary only; they do not enter the ranking.

The unscored stress scenarios (``envsuite.UNSCORED_ENV_IDS``, v1.2.1
``stress_stairs`` / ``stress_drop``) are split off before any of the above and
reported on their own in ``unscored_stress`` (and ``stress_*`` result columns).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TOL = {"robust_speed": 0.05, "mrs": 0.1, "degradation": 0.02, "dash_s": 0.5, "hardware_rel": 0.05}
MRS_ERR = 0.10
HW_REF = {"leg_torque_rate_rms": 500.0, "wheel_torque_rate_rms": 500.0, "action_rate_rms": 1.0,
          "slip_rms_mps": 0.3, "peak_contact_force_n": 500.0}
SPEED_REF = 4.0
DOMAINS = ("speed", "tracking", "controllability", "stability", "efficiency", "self_collision", "robustness")
GATE_ENVS_CMD = ("cmd_sweep_flat", "terrain_sweep_flat", "terrain_sweep_uneven", "terrain_sweep_stairs")
DASH_ENVS = ("dash_standing", "dash_standing_payload")


def _mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def by_trial(points: dict[str, list[list[dict]]]) -> dict[str, dict[str, list[dict]]]:
    """{env: {trial: [per-seed point dicts]}}."""
    out: dict = {}
    for env, seeds in points.items():
        d: dict = {}
        for seed_pts in seeds:
            for p in seed_pts:
                d.setdefault(p["trial"], []).append(p)
        out[env] = d
    return out


def _sv(p) -> float:
    """survival x forward speed (negative speeds count as 0)."""
    return p.get("survival", 0) * max(0.0, p.get("mean_vx_mps") or 0.0)


MIN_NOMINAL_SPEED = 0.1


def _retention(ps, nom) -> float:
    base = float(np.mean([_sv(p) for p in nom]))
    if base >= MIN_NOMINAL_SPEED:
        return min(1.0, max(0.0, float(np.mean([_sv(p) for p in ps])) / base))
    # nominal point does not move: fall back to the survival ratio
    bs = float(np.mean([p.get("survival", 0) for p in nom]))
    return min(1.0, float(np.mean([p.get("survival", 0) for p in ps])) / bs) if bs > 0 else 0.0


def _in_cmd_range(cmd, lim) -> bool:
    vx, vy, wz = cmd
    return abs(vx) <= lim["vx_max"] + 1e-9 and abs(vy) <= lim["vy_max"] + 1e-9 and abs(wz) <= lim["wz_max"] + 1e-9


def mrs_from(points_bt: dict, cmd_limits: dict | None = None) -> dict:
    cands: dict[float, list[dict]] = {}
    for env in ("cmd_sweep_flat", "top_speed_fine"):
        for ps in points_bt.get(env, {}).values():
            c = ps[0].get("cmd") or [0, 0, 0]
            if c[0] > 0 and c[1] == 0 and c[2] == 0 and (env == "top_speed_fine" or c[0] < 2.0 - 1e-9):
                cands.setdefault(round(c[0], 3), []).extend(ps)
    if "top_speed_fine" not in points_bt:
        return {"mrs_mps": None, "source": "top_speed_fine not run", "points": {}}
    table, mrs, ok_chain = {}, 0.0, True
    for c in sorted(cands):
        ps = cands[c]
        surv = all(p.get("survival", 0) == 1 for p in ps)
        mv = _mean([p.get("mean_vx_mps") for p in ps])
        err = abs((mv or 0.0) - c) / c
        passed = surv and mv is not None and err <= MRS_ERR
        table[f"{c:g}"] = {"pass": passed, "mean_vx_mps": _r(mv), "rel_err": _r(err), "survival": surv}
        if passed and ok_chain:
            mrs = c
        else:
            ok_chain = False
    return {"mrs_mps": mrs, "source": "cmd_sweep_flat (<2.0) + top_speed_fine", "points": table}


def _commanded_path(env_id: str, trial: str) -> float | None:
    from .scenarios import get_env
    try:
        env = get_env(env_id)
    except KeyError:
        return None
    for t in env.trials:
        if t.name == trial:
            return sum(s.duration * math.hypot(s.vx, s.vy) for s in t.schedule)
    return None


def unscored_stress(points: dict[str, list[list[dict]]]) -> dict:
    """Report block of the unscored stress scenarios (v1.2.1 ``stress_stairs`` /
    ``stress_drop``): per point and per scenario pass / falls, progress, forward
    tracking error and CoT (mean over seeds). Never enters ranking or scores."""
    out: dict = {}
    for env, trials in by_trial(points).items():
        rows, all_ps = {}, []
        for tn, ps in trials.items():
            meta = ps[0].get("meta") or {}
            cmd_path = _commanded_path(env, tn)
            prog = [min(1.0, max(0.0, (p.get("path_length_m") or 0.0) / cmd_path)) if cmd_path else None
                    for p in ps]
            rows[tn] = {"value": meta.get("value"), "unit": meta.get("unit"),
                        "nominal": bool(meta.get("nominal")),
                        "pass": all(p.get("survival", 0) == 1
                                    and (p.get("path_length_m") or 0.0) >= (meta.get("pass_path_m") or 0.0)
                                    for p in ps),
                        "falls": sum(1 for p in ps if p.get("survival", 0) != 1), "runs": len(ps),
                        "progress": _r(_mean(prog)), "mean_vx_mps": _r(_mean([p.get("mean_vx_mps") for p in ps])),
                        "rmse_vx": _r(_mean([p.get("rmse_vx") for p in ps])),
                        "cot": _r(_mean([p.get("cot") for p in ps]))}
            all_ps.append((rows[tn], ps))
        worst = [r for r, _ in all_ps if not r["nominal"]]
        passed = [r["value"] for r in worst if r["pass"]]
        out[env] = {
            "pass": all(r["pass"] for r in rows.values()),
            "falls": sum(r["falls"] for r in rows.values()),
            "runs": sum(r["runs"] for r in rows.values()),
            "max_value_passed": max(passed) if passed else None,
            "progress": _r(_mean([r["progress"] for r in rows.values()])),
            "rmse_vx": _r(_mean([r["rmse_vx"] for r in rows.values()])),
            "cot": _r(_mean([r["cot"] for r in rows.values()])),
            "points": rows,
        }
    return out


def selection(points: dict[str, list[list[dict]]], cmd_limits: dict, second_sim: dict,
              scenario_scores: dict[str, float] | None = None, legacy: dict | None = None) -> dict:
    from . import UNSCORED_ENV_IDS
    unscored = {k: v for k, v in points.items() if k in UNSCORED_ENV_IDS}
    points = {k: v for k, v in points.items() if k not in UNSCORED_ENV_IDS}
    if scenario_scores is not None:
        scenario_scores = {k: v for k, v in scenario_scores.items() if k not in UNSCORED_ENV_IDS}
    bt = by_trial(points)
    lim = cmd_limits
    fails: list[str] = []
    gate_pts: list[tuple[str, str, list[dict]]] = []
    for env, trials in bt.items():
        for tn, ps in trials.items():
            meta = ps[0].get("meta") or {}
            if env.startswith("stress_") and meta.get("inside_training_range") or env in GATE_ENVS_CMD and _in_cmd_range(ps[0].get("cmd", [0, 0, 0]), lim) or env in DASH_ENVS:
                gate_pts.append((env, tn, ps))
    for env, tn, ps in gate_pts:
        tag = f"{env}/{tn}"
        if any(p.get("survival", 0) < 1 for p in ps):
            fails.append(f"survival<1 at {tag}")
        if any((p.get("self_collision_s") or 0) > 0 or p.get("trunk_contact") for p in ps):
            fails.append(f"self-collision/trunk contact at {tag}")
        if any((p.get("peak_tilt_deg") or 0) >= 70.0 for p in ps):
            fails.append(f"tilt>=70deg at {tag}")
        if any(not p.get("sat80_gate_ok", True) for p in ps):
            fails.append(f"torque>80% of available for >0.1 s at {tag}")
    if any(p.get("nan") for trials in bt.values() for ps in trials.values() for p in ps):
        fails.append("NaN / unstable simulation")
    if second_sim.get("interface_check") == "fail":
        fails.append("second-simulator interface mismatch")
    gate = {"pass": not fails, "reasons": fails[:50], "n_reasons": len(fails), "gate_points": len(gate_pts)}

    # robust speed
    stress_in = [ps for env, tn, ps in gate_pts if env.startswith("stress_")]
    robust = min((float(np.mean([_sv(p) for p in ps])) for ps in stress_in), default=None)

    mrs = mrs_from(bt, lim)

    # degradation
    axes = {}
    for env, trials in bt.items():
        if not env.startswith("stress_"):
            continue
        nom = [ps for ps in trials.values() if (ps[0].get("meta") or {}).get("nominal")]
        beyond = [ps for ps in trials.values() if not (ps[0].get("meta") or {}).get("inside_training_range")]
        if not nom or not beyond:
            continue
        rs = [_retention(ps, nom[0]) for ps in beyond]
        axes[env[7:]] = _r(float(np.mean(rs)))
    degradation = _r(1.0 - float(np.mean(list(axes.values())))) if axes else None

    # dash
    def dash_of(env):
        ps = bt.get(env, {}).get("dash")
        if not ps:
            return None
        ds = [p.get("dash") or {} for p in ps]
        t = [d.get("time_100m_s") for d in ds]
        return {"time_100m_s": _r(float(np.mean(t)), 3) if all(x is not None for x in t) else None,
                "crossed_all": all(d.get("crossed") for d in ds),
                "time_to_speed_s": _r(_mean([d.get("time_to_speed_s") for d in ds]), 3),
                "heading_drift_deg": _r(_mean([d.get("heading_drift_deg") for d in ds]), 2),
                "lateral_drift_m": _r(_mean([d.get("lateral_drift_m") for d in ds]), 3),
                "cot": _r(_mean([d.get("cot_go") for d in ds])),
                "go_speed_mps": _r(_mean([d.get("go_speed_mps") for d in ds]), 3)}
    dash, dash_pl = dash_of("dash_standing"), dash_of("dash_standing_payload")

    # hardware load
    hw_parts = {}
    for k in HW_REF:
        v = _mean([p.get(k) for _, _, ps in gate_pts for p in ps])
        hw_parts[k] = _r(v)
    norm = [hw_parts[k] / HW_REF[k] for k in HW_REF if hw_parts[k] is not None]
    hw = _r(float(np.mean(norm))) if norm else None

    # tie-break
    top = None
    for tn, ps in bt.get("top_speed_fine", {}).items():
        if all(p.get("survival") == 1 for p in ps):
            mv = _mean([p.get("mean_vx_mps") for p in ps])
            top = mv if top is None or (mv is not None and mv > top) else top
    nom_cot = _mean([p.get("cot") for env, trials in bt.items() if env.startswith("stress_")
                     for ps in trials.values() if (ps[0].get("meta") or {}).get("nominal") for p in ps])
    sel = {
        "gate": gate,
        "robust_speed_mps": _r(robust),
        "max_reliable_speed_mps": mrs["mrs_mps"],
        "mrs_table": mrs["points"],
        "degradation": degradation,
        "degradation_by_axis_retention": axes,
        "dash": dash,
        "dash_payload": dash_pl,
        "hardware_load_index": hw,
        "hardware_load_parts": hw_parts,
        "nominal_top_speed_mps": _r(top),
        "nominal_cot": _r(nom_cot),
        "second_sim": second_sim,
        "training_seeds": None,
    }
    sel["rank_key"] = rank_key(sel)
    sel["domains"] = domain_scores(bt, sel, lim, legacy or {})
    sel["simple_sum"] = simple_sum(sel["domains"]["scores"])
    if scenario_scores is not None:
        sel["scenario_scores"] = scenario_scores
    if unscored:
        sel["unscored_stress"] = unscored_stress(unscored)
    return sel


def simple_sum(scores: dict) -> float:
    """Unweighted sum of the 0..1 domain subscores (missing counts as 0), 0..7."""
    return _r(sum((scores.get(k) or 0.0) for k in DOMAINS))


def _q(x, step, sign=1.0):
    if x is None:
        return -1e9
    return math.floor(sign * x / step + 1e-9)


def rank_key(sel: dict) -> list:
    """Lexicographic key, larger is better."""
    T = TOL
    dash_t = (sel.get("dash") or {}).get("time_100m_s")
    hw = sel.get("hardware_load_index")
    return [
        1 if sel["gate"]["pass"] else 0,
        _q(sel.get("robust_speed_mps"), T["robust_speed"]),
        _q(sel.get("max_reliable_speed_mps"), T["mrs"]),
        _q(sel.get("degradation"), T["degradation"], -1.0) if sel.get("degradation") is not None else -1e9,
        _q(dash_t, T["dash_s"], -1.0) if dash_t is not None else -1e9,
        -math.ceil(math.log(max(hw, 1e-6)) / math.log(1 + T["hardware_rel"])) if hw is not None else -1e9,
        sel.get("nominal_top_speed_mps") if sel.get("nominal_top_speed_mps") is not None else -1e9,
        -sel["nominal_cot"] if sel.get("nominal_cot") is not None else -1e9,
    ]


RANK_FIELDS = ("gate", "robust_speed", "max_reliable_speed", "degradation", "dash_100m",
               "hardware_load", "nominal_top_speed", "cot")


def compare(a: dict, b: dict) -> int:
    """1 if selection block ``a`` ranks above ``b``, -1 below, 0 tie."""
    ka, kb = rank_key(a), rank_key(b)
    return (ka > kb) - (ka < kb)


def deciding_criterion(a: dict, b: dict) -> str | None:
    for name, x, y in zip(RANK_FIELDS, rank_key(a), rank_key(b)):
        if x != y:
            return name
    return None


def domain_scores(bt: dict, sel: dict, lim: dict, legacy: dict) -> dict:
    """Normalised 0..1 domain subscores and the raw metrics behind them."""
    cs = bt.get("cmd_sweep_flat", {})
    inr = [p for ps in cs.values() if _in_cmd_range(ps[0].get("cmd", [0, 0, 0]), lim) for p in ps]
    yawp = [p for ps in cs.values() if (ps[0].get("cmd") or [0, 0, 0])[2] != 0 for p in ps]
    yawp += [p for ps in bt.get("turn_at_speed", {}).values() for p in ps]
    nonstress = [p for env, trials in bt.items() if not env.startswith("stress_")
                 for ps in trials.values() for p in ps]
    allp = [p for trials in bt.values() for ps in trials.values() for p in ps]
    rmse_vx = _mean([p.get("rmse_vx") for p in inr])
    rmse_vy = _mean([p.get("rmse_vy") for p in inr])
    rmse_wz = _mean([p.get("rmse_wz") for p in yawp])
    dash = sel.get("dash") or {}
    falls = sum(1 for p in allp if p.get("survival", 1) == 0)
    coll = sum((p.get("self_collision_s") or 0.0) for p in allp)
    nom_speed = _mean([p.get("mean_vx_mps") for env, trials in bt.items() if env.startswith("stress_")
                       for ps in trials.values() if (ps[0].get("meta") or {}).get("nominal") for p in ps])
    stop_t = ((legacy.get("dash_standing") or {}).get("dash") or {}).get("stop_time_s")
    push = [p for ps in bt.get("stress_push", {}).values() for p in ps]
    raw = {
        "avg_speed_mps": _r(nom_speed),
        "max_reliable_speed_mps": sel.get("max_reliable_speed_mps"),
        "rmse_vx": _r(rmse_vx), "rmse_vy": _r(rmse_vy), "rmse_yaw_rate": _r(rmse_wz),
        "yaw_drift_deg": dash.get("heading_drift_deg"), "lateral_drift_m": dash.get("lateral_drift_m"),
        "stop_time_s": stop_t, "cot": sel.get("nominal_cot"),
        "fall_count": falls, "points": len(allp),
        "survival_rate": _r(1 - falls / len(allp)) if allp else None,
        "push_survival": _r(_mean([p.get("survival") for p in push])),
        "self_collision_s": _r(coll, 3),
        "robust_speed_mps": sel.get("robust_speed_mps"), "degradation": sel.get("degradation"),
    }
    spd = sel.get("max_reliable_speed_mps")
    if spd is None:
        spd = sel.get("nominal_top_speed_mps")
    yaw_term = None
    if rmse_wz is not None:
        hd = math.radians(dash.get("heading_drift_deg") or 0.0)
        yaw_term = math.exp(-(rmse_wz + hd))
    rob = None
    if sel.get("robust_speed_mps") is not None or sel.get("degradation") is not None:
        from .scenarios_v12 import STRESS_VX
        a = min(1.0, (sel.get("robust_speed_mps") or 0.0) / STRESS_VX)
        b = 1.0 - (sel.get("degradation") if sel.get("degradation") is not None else 1.0)
        rob = 0.5 * a + 0.5 * b
    stab = _mean([p.get("survival") for p in nonstress + push])
    scores = {
        "speed": _r(min(1.0, spd / SPEED_REF)) if spd is not None else None,
        "tracking": _r(math.exp(-(rmse_vx + rmse_vy))) if rmse_vx is not None and rmse_vy is not None else None,
        "controllability": _r(yaw_term),
        "stability": _r(stab),
        "efficiency": _r(1.0 / (1.0 + sel["nominal_cot"])) if sel.get("nominal_cot") is not None else None,
        "self_collision": _r(math.exp(-coll)) if allp else None,
        "robustness": _r(rob),
    }
    return {"scores": scores, "raw": raw,
            "definitions": {
                "speed": "MRS (else nominal top speed) / 4.0 m/s, capped at 1",
                "tracking": "exp(-(RMSE vx + RMSE vy)) over in-range command-sweep points",
                "controllability": "exp(-(yaw-rate RMSE over yaw sweep points and turning + dash heading drift in rad))",
                "stability": "mean survival over all non-stress points and the push axis",
                "efficiency": "1 / (1 + CoT at the nominal stress point)",
                "self_collision": "exp(-total self-collision seconds)",
                "robustness": "0.5 x robust speed / stress command + 0.5 x (1 - degradation)",
            }}


def flat_row(res: dict) -> dict[str, Any]:
    """One CSV / leaderboard row: ranking, domains, raw metrics, per-scenario scores."""
    sel = res.get("selection") or {}
    row: dict[str, Any] = {
        "suite": res.get("suite_version"), "gate": (sel.get("gate") or {}).get("pass"),
        "robust_speed_mps": sel.get("robust_speed_mps"), "mrs_mps": sel.get("max_reliable_speed_mps"),
        "degradation": sel.get("degradation"),
        "dash_100m_s": (sel.get("dash") or {}).get("time_100m_s"),
        "dash_payload_100m_s": (sel.get("dash_payload") or {}).get("time_100m_s"),
        "hardware_load": sel.get("hardware_load_index"),
        "nominal_top_speed_mps": sel.get("nominal_top_speed_mps"), "cot": sel.get("nominal_cot"),
        "score": (res.get("aggregate") or {}).get("score"), "simple_sum": sel.get("simple_sum"),
    }
    dom = sel.get("domains") or {}
    for k in DOMAINS:
        row[f"d_{k}"] = (dom.get("scores") or {}).get(k)
    for k, v in (dom.get("raw") or {}).items():
        row[f"raw_{k}"] = v
    from . import UNSCORED_ENV_IDS
    for k, m in (res.get("scenarios") or {}).items():
        if k not in UNSCORED_ENV_IDS:
            row[f"s_{k}"] = m.get("score")
    for env, u in (sel.get("unscored_stress") or {}).items():
        for f in UNSCORED_COLUMNS:
            row[f"{env}_{f}"] = u.get(f)
    return row


UNSCORED_COLUMNS = ("pass", "falls", "runs", "max_value_passed", "progress", "rmse_vx", "cot")
"""Per unscored stress scenario: ``<scenario>_<field>`` columns of results.csv / leaderboards."""
